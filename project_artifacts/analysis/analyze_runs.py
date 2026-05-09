"""
Compare PID and MPC runs across the four scenarios.

Expected layout under --runs-root:
    A/PID.csv  A/MPC.csv
    B/PID.csv  B/MPC.csv
    C/PID.csv  C/MPC.csv
    D/PID.csv  D/MPC.csv

Outputs:
    - metrics.csv     (one row per (scenario, controller) with all 6 metrics)
    - comparison.tex  
    - figures/        (per-scenario overlay plots)
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


SCENARIOS = ["A", "B", "C", "D"]
SCENARIO_TITLES = {
    "A": "Single-axis surge step",
    "B": "Coupled diagonal step",
    "C": "Helical descent",
    "D": "Step with payload disturbance",
}

# Scenario-specific x-axis upper limits (in replay seconds)
SCENARIO_TMAX = {"A": 15.0, "B": 18.0, "C": 24.0, "D": 15.0}

# Skip the first N samples per run (controller warmup, recording artifacts)
WARMUP_SAMPLES = 3


def load_run(csv_path: Path) -> dict:
    data = np.genfromtxt(csv_path, delimiter=",", names=True, dtype=float)
    out = {}
    for name in data.dtype.names:
        arr = np.asarray(data[name]).reshape(-1)
        out[name] = arr[WARMUP_SAMPLES:]   # drop warmup
    return out


def get_time(run: dict) -> np.ndarray:
    if "replay_time_sec" in run:
        t = run["replay_time_sec"]
    else:
        t = run["sim_time_sec"]
    return t - t[0]


def wrap_pi(a):
    return np.arctan2(np.sin(a), np.cos(a))

def unwrap_for_plot(angles_rad: np.ndarray) -> np.ndarray:
    return np.unwrap(angles_rad)


def trim_to_replay(run: dict, t_max: float) -> dict:
    t = get_time(run)
    keep = t <= t_max
    return {k: v[keep] for k, v in run.items()}


def metrics_from_run(run: dict) -> dict:
    t = get_time(run)

    pos = np.stack([run["vehicle_x"], run["vehicle_y"], run["vehicle_z"]], axis=1)
    rpy = np.stack([run["vehicle_roll"], run["vehicle_pitch"], run["vehicle_yaw"]], axis=1)
    pos_d = np.stack([run["target_vehicle_x"], run["target_vehicle_y"], run["target_vehicle_z"]], axis=1)
    rpy_d = np.stack([run["target_vehicle_roll"], run["target_vehicle_pitch"], run["target_vehicle_yaw"]], axis=1)

    e_pos = pos - pos_d
    e_rpy = wrap_pi(rpy - rpy_d)

    tau = np.stack([run[f"cmd_vehicle_{c}"] for c in ("fx","fy","fz","tx","ty","tz")], axis=1)
    R = np.diag([1, 1, 1, 5, 5, 5])

    pos_rmse = float(np.sqrt(np.mean(np.sum(e_pos**2, axis=1))))
    rpy_rmse_deg = float(np.degrees(np.sqrt(np.mean(np.sum(e_rpy**2, axis=1)))))

    err_pos_norm = np.linalg.norm(e_pos, axis=1)
    err_rpy_norm = np.degrees(np.linalg.norm(e_rpy, axis=1))
    settled = (err_pos_norm < 0.05) & (err_rpy_norm < 5.0)
    settle_t = float("nan")
    for i in range(len(t)):
        if np.all(settled[i:]):
            settle_t = float(t[i])
            break

    delta = pos_d[-1] - pos_d[0]
    if np.linalg.norm(delta) < 1e-3:
        overshoot = 0.0
    else:
        ax = int(np.argmax(np.abs(delta)))
        sign = np.sign(delta[ax])
        progress = sign * (pos[:, ax] - pos_d[-1, ax])
        overshoot = float(max(0.0, np.max(progress)))

    dt_mean = float(np.mean(np.diff(t))) if len(t) > 1 else 0.05
    eff = float(np.sum(np.einsum("ij,jk,ik->i", tau, R, tau)) * dt_mean)

    peak_tau = float(np.max(np.abs(tau)))

    return {
        "pos_rmse_m": pos_rmse,
        "rpy_rmse_deg": rpy_rmse_deg,
        "settle_s": settle_t,
        "overshoot_m": overshoot,
        "control_effort": eff,
        "peak_tau_inf": peak_tau,
    }


def overlay_plot(scenario: str, runs: dict, out_path: Path, t_max: float):
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), sharex=True)
    panel = [("vehicle_x", "x [m]", "target_vehicle_x"),
             ("vehicle_y", "y [m]", "target_vehicle_y"),
             ("vehicle_z", "z [m]", "target_vehicle_z"),
             ("vehicle_yaw", "yaw [deg]", "target_vehicle_yaw")]
    colors = {"PID": "C0", "MPC": "C1"}
    for ax, (col, lab, tcol) in zip(axes.flat, panel):
        ref_drawn = False
        # Plot in fixed order so colors are consistent
        for ctrl in ("PID", "MPC"):
            if ctrl not in runs:
                continue
            run = runs[ctrl]
            t = get_time(run)
            v = run[col]
            v_d = run[tcol]
            if "yaw" in col:
                v = np.degrees(unwrap_for_plot(v))
                v_d = np.degrees(unwrap_for_plot(v_d))
            ax.plot(t, v, color=colors[ctrl], label=ctrl, linewidth=1.6)
            if not ref_drawn:
                ax.plot(t, v_d, "k:", label="ref", linewidth=1.2, alpha=0.6)
                ref_drawn = True
        ax.set_ylabel(lab)
        ax.grid(alpha=0.3)
        ax.set_xlim(0, t_max)
        ax.legend(fontsize=8, loc="lower right")   # CONSISTENT LEGEND
    axes[1,0].set_xlabel("t [s]"); axes[1,1].set_xlabel("t [s]")
    fig.suptitle(f"Scenario {scenario}: {SCENARIO_TITLES[scenario]}")
    fig.tight_layout()
    fig.savefig(out_path, dpi=140); plt.close(fig)


def write_latex_table(metrics, out_path: Path):
    headers = ["Scenario", "Ctrl",
               "Pos RMSE [m]", "Ori RMSE [deg]",
               "Settle [s]", "Overshoot [m]",
               "Effort", "Peak $|\\tau|_\\infty$"]

    by_sc = {}
    for m in metrics:
        by_sc.setdefault(m["scenario"], []).append(m)

    def is_better(a, b):
        if np.isnan(a): return False
        if np.isnan(b): return True
        return a < b

    lines = []
    lines.append("\\begin{table}[ht]\\centering\\small")
    lines.append("\\caption{PID vs MPC across four scenarios. Bold = better per metric.}")
    lines.append("\\begin{tabular}{ll" + "r"*6 + "}")
    lines.append("\\toprule")
    lines.append(" & ".join(headers) + " \\\\")
    lines.append("\\midrule")
    for sc, rows in by_sc.items():
        keys = ["pos_rmse_m","rpy_rmse_deg","settle_s","overshoot_m","control_effort","peak_tau_inf"]
        winners = {}
        if len(rows) == 2:
            for k in keys:
                a, b = rows[0][k], rows[1][k]
                if is_better(a, b): winners[k] = rows[0]["controller"]
                else:               winners[k] = rows[1]["controller"]
        for r in rows:
            cells = [f"{sc}", r["controller"]]
            for k in keys:
                v = r[k]
                txt = f"{v:.3f}" if not np.isnan(v) else "--"
                if winners.get(k) == r["controller"]:
                    txt = "\\textbf{" + txt + "}"
                cells.append(txt)
            lines.append(" & ".join(cells) + " \\\\")
        lines.append("\\midrule")
    lines = lines[:-1]
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}\\label{tab:compare}")
    lines.append("\\end{table}")
    out_path.write_text("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", required=True,
                    help="Directory with subfolders A/, B/, C/, D/ each containing PID.csv and MPC.csv")
    ap.add_argument("--out", default="./compare_out", help="Output directory")
    args = ap.parse_args()

    runs_root = Path(args.runs_root)
    out = Path(args.out); (out / "figures").mkdir(parents=True, exist_ok=True)

    metrics = []
    for sc in SCENARIOS:
        runs = {}
        t_max = SCENARIO_TMAX[sc]
        for ctrl in ("PID", "MPC"):
            csv_path = runs_root / sc / f"{ctrl}.csv"
            if not csv_path.exists():
                print(f"  [skip] missing {csv_path}")
                continue
            run = load_run(csv_path)
            run = trim_to_replay(run, t_max)   # crop to scenario window
            runs[ctrl] = run
            m = metrics_from_run(run)
            m["scenario"] = sc; m["controller"] = ctrl
            metrics.append(m)
            print(f"  loaded {sc}/{ctrl}: pos_rmse={m['pos_rmse_m']:.3f} m, "
                  f"settle={m['settle_s']:.2f} s, peak_tau={m['peak_tau_inf']:.1f}, "
                  f"samples={len(get_time(run))}")
        if len(runs) >= 1:
            overlay_plot(sc, runs, out / "figures" / f"compare_{sc}.png", t_max)

    if metrics:
        keys = list(metrics[0].keys())
        with (out / "metrics.csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys); w.writeheader()
            w.writerows(metrics)
        write_latex_table(metrics, out / "comparison.tex")
        print(f"\nWrote {out/'metrics.csv'}")
        print(f"Wrote {out/'comparison.tex'}")
        print(f"Wrote {out/'figures'}/compare_*.png")


if __name__ == "__main__":
    main()