# VTOL Tailsitter — Multi-Controller Simulation (PID / LQR / MPC / MPPI)

6-DOF quaternion simulation of a two-motor, two-elevon VTOL tailsitter, with
four trajectory-tracking controllers compared head to head, a GPU-accelerated
MPPI implementation, and a ROS Noetic / Gazebo 11 visualization.

Pure-Python physics is the source of truth; Gazebo is visual only.

---

## Results

Hover station-keeping, 12 s, K=6000 samples for MPPI (RTX 3060):

| Controller | Position RMSE | Attitude RMSE | Compute |
|---|---|---|---|
| **MPPI** | **0.0440 m** | 0.485 deg | 76 ms/step (CPU) · 88 ms/step (GPU) |
| MPC (CasADi/IPOPT) | 0.0503 m | 0.021 deg | 21 ms/step |
| PID (cascaded geometric) | 0.1367 m | 0.000 deg | 0.12 ms/step |
| LQR (gain-scheduled) | 0.1572 m | 0.006 deg | 0.06 ms/step |

MPPI is the most accurate. The CPU and GPU backends produce **identical
RMSE**, which is the check that the GPU port is faithful rather than merely
fast.

### MPPI: CPU vs GPU

| Samples K | CPU | GPU | Speedup |
|---|---|---|---|
| 500 | 13.5 ms | 76.3 ms | 0.18x |
| 3000 | 42.2 ms | 82.8 ms | 0.51x |
| 6000 | 78.5 ms | 88.5 ms | 0.89x |
| 12000 | 150.8 ms | 102.2 ms | **1.48x** |
| 24000 | 305.1 ms | 127.6 ms | **2.39x** |

The GPU curve is nearly flat while the CPU curve grows linearly, so they
cross around K≈7000. Below that the GPU **loses**: the rollout is a Python
loop issuing many small CuPy operations across 15 timesteps, and kernel-launch
overhead (~76 ms) dominates the arithmetic. This matters in practice because
MPPI gets more accurate as K rises — the GPU wins exactly where you want to
run it.

![precision](results/gpu/01_precision_bar.png)
![efficiency](results/gpu/02_speed_vs_samples.png)

### 3D visualization

The tailsitter climbing from 1.5 m to its 5 m hover setpoint over
procedurally generated terrain, recorded from a chase camera in Gazebo:

![scenery](results/gpu/scenery_frame.png)

The video itself is not committed (it is large and fully reproducible).
Generate it with:

```bash
scripts/run_visualization.sh pid 20     # writes results/ros/gazebo_pid.mp4
```

---

## Quick start

```bash
pip install -r requirements.txt
python3.10 -m pytest tests/ -q          # 64 passed

cd src && python3.10 main.py --traj hover --controllers pid,lqr,mpc,mppi
scripts/run_gpu_comparison.sh           # precision + efficiency figures
scripts/run_visualization.sh pid 20     # Gazebo video (needs ROS + a display)
```

Full walkthrough, including how to read each artifact and how to troubleshoot:
**[docs/RUNNING.md](docs/RUNNING.md)**.

---

## What's here

```
src/
  vtol_model.py           6-DOF quaternion dynamics, RK4 (unmodified reference model)
  control_allocation.py   body wrench -> [T_r, T_l, d_r, d_l]
  controllers.py          PID, LQR, MPC (CasADi), MPPI
  mppi_gpu.py             MPPI with the rollout on the GPU (CuPy)
  mppi_gpu_comparison.py  CPU vs GPU benchmark -> figures
  reference_trajectory.py hover / circle / lemniscate / line / waypoints
  simulator.py            closed-loop runner + quaternion-aware metrics
  plotting.py, main.py    figures and CLI
ros/                      vtol_sim ROS Noetic package (nodes, world, URDF, launch, RViz)
scripts/                  run_visualization.sh, run_gpu_comparison.sh, generate_terrain.py
tests/                    64 tests
docs/RUNNING.md           how to run everything
```

### Design

- **State** `[x,y,z, qw,qx,qy,qz, u,v,w, p,q,r]` in NED; **control**
  `[T_r,T_l,d_r,d_l]`. Body +x is the thrust axis, so hover is a 90-degree
  nose-up attitude.
- **Every controller outputs a body wrench** `[Fx,Mx,My,Mz]`; a single
  allocation module converts it to actuators. Motors take `Fx`/`Mz`, elevons
  take `Mx`/`My` via a linearized inversion of the model's own aero moments.
- **ROS integration** keeps the Python physics authoritative and teleports the
  Gazebo model each step, so what you see is exactly what the controller flew.
  Frame conversion (NED/FRD to ENU/FLU) lives in one module.
- **The GPU controller subclasses the CPU one** and overrides only the
  rollout, so both run the same algorithm at the same sample count and the
  comparison stays fair. A test guards the shared cost weights.

---

## Known limitations

These are measured, not hypothetical.

1. **MPPI is unstable in the live ROS control loop.** Its rollouts overflow to
   non-finite actuator commands and the node falls back to hover trim, so the
   Gazebo video uses PID. MPPI's accuracy advantage is measured offline, where
   there is no real-time deadline. Unresolved.
2. **Forward-flight tracking is unreliable.** Only the hover reference is
   validated end to end. `circle`, `lemniscate`, `straight`, and `waypoints`
   run but PID and MPPI do not track them stably. Partly diagnosed: a
   rotation about the thrust axis can precess the thrust direction during
   large attitude changes.
3. **Aerodynamic coefficients are flat-plate placeholders** (the model's own
   `AERO_STATUS`), not fitted to XFLR5 or wind-tunnel data. Results are
   representative, not validated against a real airframe.
4. **`main.py` runs MPPI unseeded at moderate K**, so its number moves between
   runs (~0.03-0.10 m) and can land behind MPC. The seeded comparison in
   `scripts/run_gpu_comparison.sh` is the controlled measurement.
5. **Gazebo terrain is scenery only** — it never feeds back into the control
   loop, so the aircraft cannot collide with it.
6. **`gzserver` occasionally aborts** (`SetParam(gravity) bad any_cast`) on
   rapid restarts. Intermittent; re-running clears it.

---

## Requirements

- Python 3.10, `numpy`, `scipy`, `matplotlib`, `casadi`, `pytest`
- **GPU MPPI** (optional): CuPy + CUDA. Verified on an RTX 3060, CuPy 14.1.1,
  CUDA 12.9. Falls back to CPU automatically when absent.
- **3D visualization** (optional): ROS Noetic, Gazebo 11, and a real X display
  — the Gazebo camera does not render headless.

## Acknowledgements

- Williams et al. (2016), *Aggressive Driving with Model Predictive Path
  Integral Control* — the MPPI formulation.
- Structure follows a prior USV multi-controller comparison project
  (`usv-mmms26`): same "Python physics is truth, Gazebo is visual" split.
