"""
MPC Vehicle Controller for the UVMS simulator
=============================================
"""

from __future__ import annotations

import numpy as np
import casadi as ca

try:
    from simlab.controllers.base import ControllerTemplate
except ImportError:  # pragma: no cover - test-only fallback
     from controller_template_stub import ControllerTemplate


# -----------------------------------------------------------------------------
# BlueROV2 Heavy parameters
# -----------------------------------------------------------------------------
DEFAULT_VEHICLE_PARAMS = {
    # Rigid body
    "m":   13.5,                     # mass [kg]
    "I":   np.diag([0.26, 0.23, 0.37]),   # body inertia about CG [kg m^2]
    "rg":  np.array([0.0, 0.0, 0.0]),     # CG offset from origin [m]
    "rb":  np.array([0.0, 0.0, -0.01]),   # CB offset from origin [m]  (slightly above CG -> stable)
    "W":   13.5 * 9.81,              # weight [N]
    "B":   13.5 * 9.81 + 1.0,        # buoyancy [N] (slightly positive -> floats)

    # Added mass (diagonal, Fossen Table 6.2 style; signs absorbed into M_A)
    "X_du": -6.36, "Y_dv": -7.12, "Z_dw": -18.68,
    "K_dp": -0.189, "M_dq": -0.135, "N_dr": -0.222,

    # Linear damping (D_L)
    "X_u": -13.7, "Y_v": -0.0, "Z_w": -33.0,
    "K_p": -0.0,  "M_q": -0.8,  "N_r": -0.0,

    # Quadratic damping (D_NL, applied as -d_nl * |nu_i| * nu_i)
    "X_uu": -141.0, "Y_vv": -217.0, "Z_ww": -190.0,
    "K_pp": -1.19,  "M_qq": -0.47,  "N_rr": -1.5,
}

DEFAULT_INPUT_BOUNDS = {
    "tau_min": np.array([-100., -100., -100., -20., -20., -20.]),
    "tau_max": np.array([ 100.,  100.,  100.,  20.,  20.,  20.]),
}


# -----------------------------------------------------------------------------
# Utility: Euler-angle wrapping for the cost function
# -----------------------------------------------------------------------------
def _ca_wrap(angle):
    """Wrap a CasADi scalar into (-pi, pi] using arctan2(sin, cos)."""
    return ca.atan2(ca.sin(angle), ca.cos(angle))


# -----------------------------------------------------------------------------
# Symbolic Fossen model
# -----------------------------------------------------------------------------
def _build_dynamics(p):
    """
    Return CasADi Function f: (x, tau) -> xdot for a 6-DOF underwater vehicle.

    x   = [x, y, z, phi, theta, psi, u, v, w, p, q, r]      (12,)
    tau = [X, Y, Z, K, M, N]                                 (6,)
    """
    x_sym = ca.SX.sym("x", 12)
    tau   = ca.SX.sym("tau", 6)

    eta = x_sym[0:6]
    nu  = x_sym[6:12]

    phi, theta, psi = eta[3], eta[4], eta[5]

    # ----------------------- Kinematics: eta_dot = J(eta) nu ----------------
    # Position transformation (NED to body)
    cph, sph = ca.cos(phi),   ca.sin(phi)
    cth, sth = ca.cos(theta), ca.sin(theta)
    cps, sps = ca.cos(psi),   ca.sin(psi)

    cth_safe = cth + 1e-6

    R = ca.vertcat(
        ca.horzcat(cps*cth, -sps*cph + cps*sth*sph,  sps*sph + cps*cph*sth),
        ca.horzcat(sps*cth,  cps*cph + sph*sth*sps, -cps*sph + sth*sps*cph),
        ca.horzcat(   -sth,                cth*sph,                cth*cph),
    )
    T = ca.vertcat(
        ca.horzcat(1, sph*sth/cth_safe, cph*sth/cth_safe),
        ca.horzcat(0,              cph,             -sph),
        ca.horzcat(0,    sph/cth_safe,    cph/cth_safe),
    )
    J = ca.vertcat(
        ca.horzcat(R, ca.SX.zeros(3, 3)),
        ca.horzcat(ca.SX.zeros(3, 3), T),
    )
    eta_dot = J @ nu

    # ----------------------- Inertia matrix M = M_RB + M_A ------------------
    m   = p["m"]
    Ib  = p["I"]
    rg  = p["rg"]
    S_rg = ca.SX(np.array([
        [   0,    -rg[2],  rg[1]],
        [ rg[2],     0,   -rg[0]],
        [-rg[1],  rg[0],     0  ],
    ]))
    M_RB = ca.vertcat(
        ca.horzcat(m * ca.SX.eye(3), -m * S_rg),
        ca.horzcat(m * S_rg,          ca.SX(Ib)),
    )
    M_A = -ca.diag(ca.SX(np.array([
        p["X_du"], p["Y_dv"], p["Z_dw"], p["K_dp"], p["M_dq"], p["N_dr"]
    ])))
    M = M_RB + M_A

    # ----------------------- Coriolis/centripetal C(nu) ---------------------
    nu1 = nu[0:3]   # linear velocity
    nu2 = nu[3:6]   # angular velocity

    def skew(v):
        return ca.vertcat(
            ca.horzcat( 0,    -v[2],  v[1]),
            ca.horzcat( v[2],   0,   -v[0]),
            ca.horzcat(-v[1],  v[0],   0  ),
        )

    # C_RB (Fossen eq. 3.57, with rg = 0 simplification)
    C_RB = ca.vertcat(
        ca.horzcat(ca.SX.zeros(3, 3), -m * skew(nu1)),
        ca.horzcat(-m * skew(nu1),    -skew(Ib @ nu2)),
    )

    # C_A from added mass (Fossen eq. 6.43)
    a1 = ca.vertcat(p["X_du"]*nu[0], p["Y_dv"]*nu[1], p["Z_dw"]*nu[2])
    a2 = ca.vertcat(p["K_dp"]*nu[3], p["M_dq"]*nu[4], p["N_dr"]*nu[5])
    C_A = ca.vertcat(
        ca.horzcat(ca.SX.zeros(3, 3), -skew(a1)),
        ca.horzcat(-skew(a1),         -skew(a2)),
    )
    C = C_RB + C_A

    # ----------------------- Damping D(nu) = D_L + D_NL(nu) -----------------
    D_L = -ca.diag(ca.SX(np.array([
        p["X_u"], p["Y_v"], p["Z_w"], p["K_p"], p["M_q"], p["N_r"]
    ])))
    d_nl = ca.SX(np.array([
        p["X_uu"], p["Y_vv"], p["Z_ww"], p["K_pp"], p["M_qq"], p["N_rr"]
    ]))
    D_NL = -ca.diag(d_nl * ca.fabs(nu))   # nonlinear damping diag
    D = D_L + D_NL

    # ----------------------- Restoring g(eta) -------------------------------
    W, B = p["W"], p["B"]
    rg_v, rb_v = p["rg"], p["rb"]
    g_vec = ca.vertcat(
        (W - B) * sth,
        -(W - B) * cth * sph,
        -(W - B) * cth * cph,
        -(rg_v[1]*W - rb_v[1]*B) * cth*cph + (rg_v[2]*W - rb_v[2]*B) * cth*sph,
         (rg_v[2]*W - rb_v[2]*B) * sth     + (rg_v[0]*W - rb_v[0]*B) * cth*cph,
        -(rg_v[0]*W - rb_v[0]*B) * cth*sph - (rg_v[1]*W - rb_v[1]*B) * sth,
    )

    # ----------------------- Forward dynamics -------------------------------
    nu_dot = ca.solve(M, tau - C @ nu - D @ nu - g_vec)
    xdot = ca.vertcat(eta_dot, nu_dot)

    return ca.Function("f_dyn", [x_sym, tau], [xdot], ["x", "tau"], ["xdot"])


def _rk4_step(f, x, tau, dt):
    """One classical RK4 step of xdot = f(x, tau)."""
    k1 = f(x, tau)
    k2 = f(x + 0.5 * dt * k1, tau)
    k3 = f(x + 0.5 * dt * k2, tau)
    k4 = f(x + dt * k3, tau)
    return x + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)


# -----------------------------------------------------------------------------
# Controller class
# -----------------------------------------------------------------------------
class MPCVehicleController(ControllerTemplate):
    """Nonlinear MPC for the BlueROV2 Heavy vehicle"""

    name = "MPC Vehicle"
    registry_name = "MPCVehicleController"

    def __init__(
        self,
        node=None,
        arm_dof: int = 4,
        robot_prefix: str = "",
        N: int = 20,
        dt_mpc: float = 0.1,
        Q_diag=None,
        R_diag=None,
        Rd_diag=None,
        P_diag=None,
        vehicle_params: dict | None = None,
        input_bounds: dict | None = None,
    ):
        super().__init__(node, arm_dof, robot_prefix)

        # ------------------ Tuning ------------------
        self.N = int(N)                 # prediction horizon (steps)
        self.dt_mpc = float(dt_mpc)     # MPC discretization (s)

        # Default cost weights.
        Q_diag  = Q_diag  if Q_diag  is not None else \
            np.array([50, 50, 50,  20, 20, 20,   2, 2, 2,  0.5, 0.5, 0.5])
        R_diag  = R_diag  if R_diag  is not None else \
            np.array([0.01]*3 + [0.05]*3)
        Rd_diag = Rd_diag if Rd_diag is not None else \
            np.array([0.05]*3 + [0.1]*3)
        P_diag  = P_diag  if P_diag  is not None else 5.0 * Q_diag

        self.Q  = np.diag(Q_diag)
        self.R  = np.diag(R_diag)
        self.Rd = np.diag(Rd_diag)
        self.P  = np.diag(P_diag)

        # ------------------ Model ------------------
        self.params = dict(DEFAULT_VEHICLE_PARAMS)
        if vehicle_params:
            self.params.update(vehicle_params)
        self.f_dyn = _build_dynamics(self.params)

        bounds = dict(DEFAULT_INPUT_BOUNDS)
        if input_bounds:
            bounds.update(input_bounds)
        self.tau_min = np.asarray(bounds["tau_min"], dtype=float)
        self.tau_max = np.asarray(bounds["tau_max"], dtype=float)

        # ------------------ Build NLP once ------------------
        self._build_nlp()

        # ------------------ Warm-start state ------------------
        self._w_prev = None     # previous decision-vector solution
        self._tau_prev = np.zeros(6)   # for the rate-of-change cost

    # ---------------------------------------------------------------
    # NLP construction
    # ---------------------------------------------------------------
    def _build_nlp(self):
        nx, nu_, N = 12, 6, self.N

        X    = ca.SX.sym("X",   nx, N + 1)        # state nodes
        U    = ca.SX.sym("U",   nu_, N)           # control nodes
        P_p  = ca.SX.sym("P", nx + nx*(N+1) + nu_)  # x0 | x_d (per step) | tau_prev

        x0       = P_p[0:nx]
        x_d_flat = P_p[nx : nx + nx*(N+1)]
        tau_prev = P_p[nx + nx*(N+1):]

        x_d = ca.reshape(x_d_flat, nx, N + 1)

        # ---- Build cost J and constraints g ----
        J = 0
        g = [X[:, 0] - x0]                # initial-state constraint

        Q_sx  = ca.SX(self.Q)
        R_sx  = ca.SX(self.R)
        Rd_sx = ca.SX(self.Rd)
        P_sx  = ca.SX(self.P)

        for k in range(N):
            xk   = X[:, k]
            xd_k = x_d[:, k]
            uk   = U[:, k]
            uk_prev = tau_prev if k == 0 else U[:, k-1]

            # State error (with Euler wrap on roll/pitch/yaw)
            e = xk - xd_k
            for ang_idx in (3, 4, 5):
                e[ang_idx] = _ca_wrap(xk[ang_idx] - xd_k[ang_idx])

            J += e.T @ Q_sx @ e + uk.T @ R_sx @ uk \
                 + (uk - uk_prev).T @ Rd_sx @ (uk - uk_prev)

            # Multiple-shooting dynamics constraint
            x_next = _rk4_step(self.f_dyn, xk, uk, self.dt_mpc)
            g.append(X[:, k+1] - x_next)

        # Terminal cost
        eN = X[:, N] - x_d[:, N]
        for ang_idx in (3, 4, 5):
            eN[ang_idx] = _ca_wrap(X[ang_idx, N] - x_d[ang_idx, N])
        J += eN.T @ P_sx @ eN

        g = ca.vertcat(*g)
        w = ca.vertcat(ca.reshape(X, -1, 1), ca.reshape(U, -1, 1))

        nlp = {"x": w, "f": J, "g": g, "p": P_p}
        opts = {
            "print_time": False,
            "ipopt.print_level": 0,
            "ipopt.max_iter": 80,
            "ipopt.tol": 1e-4,
            "ipopt.acceptable_tol": 1e-3,
            "ipopt.warm_start_init_point": "yes",
        }
        self.solver = ca.nlpsol("mpc_solver", "ipopt", nlp, opts)

        # ---- Bounds on decision variables and constraints ----
        x_lb_one = np.array([-1e3, -1e3, -1e3,  -np.pi, -np.pi/2, -np.pi,
                             -5, -5, -5, -3, -3, -3])
        x_ub_one = np.array([ 1e3,  1e3,  1e3,   np.pi,  np.pi/2,  np.pi,
                              5,  5,  5,  3,  3,  3])

        self.lbw = np.concatenate([
            np.tile(x_lb_one, N + 1),
            np.tile(self.tau_min, N),
        ])
        self.ubw = np.concatenate([
            np.tile(x_ub_one, N + 1),
            np.tile(self.tau_max, N),
        ])
        self.lbg = np.zeros(g.shape[0])
        self.ubg = np.zeros(g.shape[0])

        self._n_w = w.shape[0]
        self._nx, self._nu, self._N = nx, nu_, N

    # ---------------------------------------------------------------
    # Public API
    # ---------------------------------------------------------------
    def reset_controller_state(self) -> None:
        """Clear warm-start. Called when entering a new control segment."""
        self._w_prev = None
        self._tau_prev = np.zeros(6)

    def vehicle_controller(
        self,
        state: np.ndarray,
        target_pos: np.ndarray,
        target_vel: np.ndarray,
        target_acc: np.ndarray,
        dt: float,
    ) -> np.ndarray:
        # ---- Validate inputs ----
        x_meas     = self.vector(state,      12, "state")
        eta_d      = self.vector(target_pos,  6, "target_pos")
        nu_d       = self.vector(target_vel,  6, "target_vel")
        _ = self.vector(target_acc, 6, "target_acc")

        # ---- Build reference trajectory over the horizon ----
        x_d_step = np.concatenate([eta_d, nu_d])
        x_d_traj = np.tile(x_d_step, self._N + 1)

        # ---- Build parameter vector ----
        p_val = np.concatenate([x_meas, x_d_traj, self._tau_prev])

        # ---- Initial guess ----
        if self._w_prev is None:
            X0 = np.tile(x_meas, self._N + 1)
            U0 = np.zeros(self._nu * self._N)
            w0 = np.concatenate([X0, U0])
        else:
            w0 = self._shift_warmstart(self._w_prev, x_meas)

        # ---- Solve ----
        try:
            sol = self.solver(
                x0=w0, p=p_val,
                lbx=self.lbw, ubx=self.ubw,
                lbg=self.lbg, ubg=self.ubg,
            )
            w_opt = np.array(sol["x"]).flatten()

            # First control move
            tau_offset = self._nx * (self._N + 1)
            tau0 = w_opt[tau_offset : tau_offset + self._nu]

            # Save for next call
            self._w_prev = w_opt
            self._tau_prev = tau0
            return np.clip(tau0, self.tau_min, self.tau_max)

        except Exception as exc:           # solver failure -> safe fallback
            if self.node is not None:
                self.node.get_logger().warn(f"[MPC] solve failed: {exc}")
            self._w_prev = None             # force cold start next tick
            return np.zeros(6)

    def arm_controller(self, q, q_dot, q_ref, dq_ref, ddq_ref, dt):
        """Stub: the arm is out of scope for this project."""
        return np.zeros(self.arm_dof + 1, dtype=float)

    # ---------------------------------------------------------------
    # Helpers
    # ---------------------------------------------------------------
    def _shift_warmstart(self, w_prev: np.ndarray, x_meas: np.ndarray) -> np.ndarray:
        """Shift previous solution by one step and append a duplicate tail."""
        nx, nu_, N = self._nx, self._nu, self._N

        X_prev = w_prev[: nx*(N+1)].reshape((N+1, nx))
        U_prev = w_prev[nx*(N+1) :].reshape((N, nu_))

        X_new = np.vstack([X_prev[1:], X_prev[-1]])
        X_new[0] = x_meas       # anchor first node at current measurement
        U_new = np.vstack([U_prev[1:], U_prev[-1]])

        return np.concatenate([X_new.flatten(), U_new.flatten()])
