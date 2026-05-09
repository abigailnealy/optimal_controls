# Nonlinear MPC for the BlueROV2 Heavy

ME 7953 - Optimal Control, Spring 2026 - Course Project
Abigail Nealy, Louisiana State University

A nonlinear model predictive controller (NMPC) for the 6-DOF BlueROV2
Heavy underwater vehicle, implemented as a drop-in `ControllerTemplate`
subclass for the [uvms-simulator](https://github.com/edxmorgan/uvms-simulator)
ROS 2 stack, and benchmarked against the simulator's reference PID
controller across four scenarios.

---

## What's in this repo

```
optimal_controls/
├── ros2_ws/src/                          # The simulator workspace, with my modifications
│   ├── uvms-simulator/                   # Upstream uvms-simulator (lightly modified)
│   └── uvms-simlab/                      # Upstream uvms-simlab WITH:
│       ├── simlab/controllers/
│       │   └── mpc_vehicle_controller.py # ← My MPC controller
│       ├── simlab/controllers/__init__.py # ← Modified to register MPC
│       ├── simlab/bag_recorder.py        # ← Modified (output dir paths)
│       ├── playback_profile/
│       │   └── compare_*/                # ← My 8 PID-vs-MPC comparison profiles
│       └── (everything else: upstream)
└── project_artifacts/
    ├── analysis/
    │   ├── analyze_runs.py               # Reads recorded CSVs → metrics + figures
    │   └── runs/A,B,C,D/{PID,MPC}.csv    # The 8 recorded runs from my experiments
```

---

## Missing binaries (Git LFS files)

For repository size reasons, three large precompiled binaries from the
upstream simulator are **not committed** to this repo:

| File | Size | Source |
|---|---|---|
| `ros2_ws/src/uvms-simlab/resource/whole_body/ik.so` | 571 MB | upstream uvms-simlab (LFS) |
| `ros2_ws/src/uvms-simulator/casadi_lib/libMnext.so` | 46 MB | upstream uvms-simulator |
| `ros2_ws/src/uvms-simulator/casadi_lib/libmodelbasedEKF_next.so` | 8 MB | upstream uvms-simulator |

You will need to fetch these from the upstream repos before building.
**See "Setup" below.**

---

## Setup (Ubuntu 24.04 + ROS 2 Jazzy)

### Prerequisites

```bash
# ROS 2 Jazzy is assumed installed and sourced.
# If not, follow https://docs.ros.org/en/jazzy/Installation.html

# Python deps for the controller and analysis
pip install casadi numpy matplotlib --break-system-packages

# Git LFS — REQUIRED to fetch the upstream binaries
sudo apt update && sudo apt install -y git-lfs
git lfs install
```

### Step 1 — Clone this repo

```bash
git clone https://github.com/abigailnealy/optimal_controls.git
cd optimal_controls
```

### Step 2 — Fetch the missing binaries from upstream

The two upstream packages use Git LFS for their large binaries. Clone
them to a scratch location and copy the binaries into this repo's
`ros2_ws/src/`:

```bash
# Pick a scratch location
SCRATCH=/tmp/uvms_upstream
mkdir -p $SCRATCH && cd $SCRATCH

# Clone upstream (will pull LFS binaries automatically since you ran `git lfs install` above)
git clone https://github.com/edxmorgan/uvms-simulator.git
git clone https://github.com/edxmorgan/uvms-simlab.git

# Copy the three large binaries into this repo's workspace
REPO=$HOME/optimal_controls   # adjust to where you cloned this repo
cp $SCRATCH/uvms-simlab/resource/whole_body/ik.so \
   $REPO/ros2_ws/src/uvms-simlab/resource/whole_body/ik.so
cp $SCRATCH/uvms-simulator/casadi_lib/libMnext.so \
   $REPO/ros2_ws/src/uvms-simulator/casadi_lib/libMnext.so
cp $SCRATCH/uvms-simulator/casadi_lib/libmodelbasedEKF_next.so \
   $REPO/ros2_ws/src/uvms-simulator/casadi_lib/libmodelbasedEKF_next.so

# Verify
ls -lh $REPO/ros2_ws/src/uvms-simlab/resource/whole_body/ik.so
ls -lh $REPO/ros2_ws/src/uvms-simulator/casadi_lib/*.so
```

### Step 3 — Build the workspace

```bash
cd ~/optimal_controls/ros2_ws
colcon build --symlink-install
source install/setup.bash
```

If `colcon` complains about missing ROS dependencies, run
`rosdep install --from-paths src --ignore-src -r -y` first.

---

## Running the simulator

Launch the simulator and select the MPC controller:

```bash
cd ~/optimal_controls/ros2_ws
source install/setup.bash
ros2 launch ros2_control_blue_reach_5 robot_system_multi_interface.launch.py \
    sim_robot_count:=1 task:=interactive
```

In RViz: right-click → **Robot Control → Controller** → check
`MPCVehicleController`. Drag the interactive marker to set a target;
the vehicle will follow it.

The PID controller (the simulator's reference implementation) is also
available in the same menu, for comparison.

---

## Reproducing the comparison experiments

The four scenarios used in the report each have their own playback
profile. Both PID and MPC are exercised on identical references.

### Run all 8 profiles

In RViz: **Robot Control → Cmd Replay → Profile**, then select each of
the eight `compare_*` profiles in turn and click play. The simulator
auto-records each run to `~/optimal_controls/ros2_ws/recordings/replay_sessions/`.

The eight profiles are:

| Profile | Reference | Controller |
|---|---|---|
| `compare_A_step_surge_PID` | 1 m surge step | PID |
| `compare_A_step_surge_MPC` | 1 m surge step | MPC |
| `compare_B_coupled_step_PID` | Coupled diagonal step | PID |
| `compare_B_coupled_step_MPC` | Coupled diagonal step | MPC |
| `compare_C_helix_PID` | Helical descent | PID |
| `compare_C_helix_MPC` | Helical descent | MPC |
| `compare_D_disturbance_PID` | Step + 0.19 kg payload | PID |
| `compare_D_disturbance_MPC` | Step + 0.19 kg payload | MPC |

The recorded runs from my own experiments are already in
`project_artifacts/analysis/runs/` if you prefer to skip the simulator
runs and analyze the existing data.

### Generate metrics and figures

```bash
cd ~/optimal_controls/project_artifacts/analysis
python3 analyze_runs.py --runs-root ./runs --out ./compare_out
```

Outputs:

- `compare_out/metrics.csv` — six metrics for every (scenario, controller) row
- `compare_out/comparison.tex` — LaTeX table of metrics with per-metric winners bolded
- `compare_out/figures/compare_{A,B,C,D}.png` — overlay plots

The figures in the report were built using the
recordings included in this repo, so running the analysis above
reproduces the figures in the report exactly.

---

## Files I added or modified vs upstream

For transparency about what's mine versus the upstream simulator code:

**New files (mine):**
- `ros2_ws/src/uvms-simlab/simlab/controllers/mpc_vehicle_controller.py` — the MPC controller (~400 lines)
- `ros2_ws/src/uvms-simlab/playback_profile/compare_*/` — eight comparison playback profiles
- All of `project_artifacts/`

**Modified upstream files:**
- `ros2_ws/src/uvms-simlab/simlab/controllers/__init__.py` — registered `MPCVehicleController` in `DEFAULT_CONTROLLER_CLASSES`
- `ros2_ws/src/uvms-simlab/simlab/bag_recorder.py` — adjusted output directory paths

Everything else under `ros2_ws/src/` is unmodified upstream code from
`edxmorgan/uvms-simulator` and `edxmorgan/uvms-simlab`.

---

## Contact

[anealy3@lsu.edu]
