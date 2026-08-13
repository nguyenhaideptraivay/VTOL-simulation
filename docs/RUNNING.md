# Running the VTOL simulation

Every command below was run on this machine during development, and the
numbers quoted are the ones it actually produced. Run each from the repo
root (`~/Desktop/VTOL-onboard`) unless stated otherwise.

---

## 0. What you need

| For | Requirement |
|---|---|
| Everything | Python 3.10, `pip install -r requirements.txt` |
| GPU MPPI | NVIDIA GPU + CuPy + CUDA. Verified here on an RTX 3060 with CuPy 14.1.1 / CUDA 12.9. **Optional** - without it the GPU code falls back to CPU automatically. |
| 3D / Gazebo | ROS Noetic, Gazebo 11, and a **real X display**. The Gazebo camera does not render headless: it will advertise the image topic and publish zero frames. |

Check the GPU is visible (skip if you do not have one):

```bash
python3.10 -c "import cupy; print(cupy.cuda.runtime.getDeviceProperties(0)['name'].decode())"
```
Prints `NVIDIA GeForce RTX 3060` here.

---

## 1. Check everything works (30 seconds)

```bash
python3.10 -m pytest tests/ -q
```

Expect `64 passed`. If CuPy is missing, 2 GPU tests are skipped instead and
you will see `62 passed, 2 skipped` - that is fine.

---

## 2. Controller comparison figures (no ROS needed)

The fastest way to see all four controllers side by side.

```bash
cd src
python3.10 main.py --traj hover --controllers pid,lqr,mpc,mppi
cd ..
```

It prints a summary table, then writes five figures to `results/`:

| File | Shows |
|---|---|
| `01_trajectory.png` | top-down path and altitude vs time |
| `02_tracking_errors.png` | position, attitude, and body-rate error |
| `03_control_inputs.png` | the four actuator channels |
| `04_metrics_bar.png` | RMSE / effort / compute time bars |
| `05_dashboard.png` | everything on one page |

A typical run here:

```
Controller  Pos RMSE (m)  Att RMSE (deg)   Time (s)
PID               0.1495          0.0000       0.31
LQR               0.1539          0.0071       0.28
MPC               0.0493          0.0189       8.83
MPPI              0.0773          0.8722      16.78
```

**Do not read this as the definitive precision ranking.** `main.py` runs
MPPI at a moderate sample count (K=3000) to keep the run quick, and does not
fix a random seed - MPPI samples, so its number moves from run to run. Here
that puts it behind MPC. Section 3 is the controlled comparison: seeded,
K=12000, where MPPI wins clearly. Expect MPPI in this table to land anywhere
from roughly 0.03 to 0.10 m.

**Other trajectories:** `--traj circle|lemniscate|straight|waypoints`. Be
aware these are *not* reliable yet - see Known issues.

---

## 3. MPPI on the GPU: precision and efficiency

This is the headline comparison.

```bash
scripts/run_gpu_comparison.sh
```

Takes a few minutes. To go faster: `scripts/run_gpu_comparison.sh --duration 10 --sweep 500,3000,12000`.

It writes to `results/gpu/`:

| File | Answers |
|---|---|
| `01_precision_bar.png` | **Is MPPI accurate?** Position and attitude RMSE per controller. The best bar is hatched. |
| `02_speed_vs_samples.png` | **Is the GPU worth it?** ms/step vs sample count for CPU and GPU, plus the speedup curve. |
| `03_tracking_error.png` | Error over time, so you can see *how* each controller behaves, not just its average. |
| `04_dashboard.png` | All of it on one page. |
| `gpu_benchmark.json` | Every number in the figures. |

### What the numbers said here

Precision, 10 s hover hold, K=12000 (RTX 3060):

| Controller | Position RMSE | Compute |
|---|---|---|
| **MPPI** | **0.0238 m** | 101 ms/step (GPU) |
| MPC | 0.0499 m | 21 ms/step |
| PID | 0.1433 m | 0.12 ms/step |
| LQR | 0.1559 m | 0.06 ms/step |

MPPI is about **2x more accurate than MPC** and roughly **6x more accurate
than PID**.

Efficiency, same rollout on both backends:

| Samples K | CPU ms/step | GPU ms/step | Speedup |
|---|---|---|---|
| 500 | 12.9 | 76.8 | 0.17x |
| 3000 | 42.0 | 82.8 | 0.51x |
| 6000 | 77.6 | 88.6 | 0.88x |
| 12000 | 153.1 | 102.4 | **1.50x** |
| 24000 | 314.1 | 130.3 | **2.41x** |

**Read this carefully, because it is the interesting part.** The GPU is
*slower* at small sample counts and only wins above roughly K=7000. The GPU
curve is nearly flat (~76 ms floor) while the CPU curve grows linearly. The
floor is kernel-launch overhead: the rollout is a Python loop over 15
timesteps issuing many small CuPy operations, and at small K that overhead
dominates the actual arithmetic. Removing it entirely needs a single fused
CUDA kernel.

So the GPU is worth it exactly where MPPI wants to be anyway - MPPI gets
more accurate as K rises, and high K is where the GPU wins.

A useful sanity check: CPU and GPU report the **same RMSE to four decimal
places**. Same algorithm, same answer, different speed.

---

## 4. 3D visualization in Gazebo

```bash
scripts/run_visualization.sh pid 20
```

`pid` is the controller, `20` is seconds of flight. The script handles all
the environment setup (ROS, Gazebo plugin path, `DISPLAY`, the catkin
symlink, and the build) so you do not have to.

It writes `results/ros/gazebo_pid.mp4` - the tailsitter climbing from 1.5 m
to its 5 m hover setpoint over textured terrain with hills on the horizon.
Play it with any video player:

```bash
xdg-open results/ros/gazebo_pid.mp4
```

It also runs the 4-controller comparison and writes
`results/ros/comparison_metrics.json` plus `trajectory_*.csv` per controller.

**Use `pid` here, not `mppi`** - see Known issues.

To regenerate the terrain (e.g. with a different random seed, by editing
`seed=7` in the script):

```bash
python3.10 scripts/generate_terrain.py
```
It prints `centre max level: 0 / 255`. That zero matters: it is what keeps
the flight area flat so the aircraft is not buried in a hill.

---

## 5. RViz: all four controllers at once

```bash
source /opt/ros/noetic/setup.bash
source ~/ros_ws/devel/setup.bash
roslaunch vtol_sim vtol_comparison.launch
```

Shows `/compare/PID|LQR|MPC|MPPI/path` simultaneously against the reference,
colour-matched to the figures. Add `skip_mpc:=true` for a faster run.

*Caveat: the underlying topics are verified publishing, but this RViz view
has not been visually confirmed on screen.*

---

## 6. How to tell it worked

- **Tests:** `64 passed`.
- **Figures:** in `01_precision_bar.png`, the hatched (best) bar should be
  MPPI. In `02_speed_vs_samples.png`, the GPU line should be flat and cross
  below the CPU line on the right-hand side.
- **Video:** you should see the aircraft **move** - it starts low and climbs.
  If it sits still, something is wrong (see Troubleshooting).
- **Metrics:** `results/gpu/gpu_benchmark.json` - MPPI should have the
  lowest `pos_rmse_m`.

---

## 7. Known issues (real, not hypothetical)

1. **MPPI is unstable in the live ROS loop.** Its rollouts overflow to
   non-finite actuator commands, the node falls back to hover trim, and the
   aircraft drifts. That is why the video uses PID. MPPI's accuracy win is
   measured offline (Section 3), where there is no real-time deadline. This
   is unresolved.
2. **Forward-flight trajectories are not reliable.** `circle`, `lemniscate`,
   `straight`, and `waypoints` are accepted by the CLI, but PID and MPPI do
   not track them stably. Only the hover reference is validated end to end.
   The cause is partly understood (a thrust-axis precession issue when large
   attitude changes are commanded): a persistent rotation about the thrust
   axis can precess the thrust direction instead of redirecting it, so the
   vehicle never converges onto a curved path.
3. **`gzserver` occasionally aborts** with `SetParam(gravity) bad any_cast`
   during rapid start/stop cycles. Intermittent; re-run and it clears.
4. **Terrain is scenery only.** Gazebo is visual - the flight physics are the
   Python `VTOLModel`, and Gazebo never feeds back into the control loop, so
   the aircraft cannot actually collide with a hill.

---

## 8. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| Video produced but the aircraft never moves | The control nodes died. The script now fails loudly on this; check `results/ros/gazebo_run.log`. |
| `no video produced` | No usable `DISPLAY`. The Gazebo camera cannot render headless. Run on a real desktop session. |
| `libgazebo_ros_camera.so: libCameraPlugin.so: cannot open shared object file` | `/usr/share/gazebo/setup.sh` was not sourced. `run_visualization.sh` does this for you. |
| `ModuleNotFoundError: No module named 'vtol_model'` in a ROS node | The catkin symlink `~/ros_ws/src/vtol_sim` points at a stale checkout. The script now repoints it automatically; just re-run. |
| Terrain missing, ground is blank | `GAZEBO_RESOURCE_PATH` does not include `<repo>/ros`, so `file://media/terrain.png` cannot resolve. Use `run_visualization.sh`, which sets it. |
| GPU comparison prints `CPU only (CuPy unavailable)` | CuPy or the CUDA driver is not visible to Python 3.10. The run still works, just without the GPU column. |
| GPU appears *slower* than CPU | Expected below K~7000 - see Section 3. Raise `--samples`. |
