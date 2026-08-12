"""
Closed-loop simulation runner: controller.compute() -> control_allocation
.allocate() -> VTOLModel.step(), with quaternion-aware tracking/effort
metrics logged at every step.
"""

import time
import numpy as np

from control_allocation import allocate


def quat_geodesic_angle_deg(q1, q2):
    """Geodesic angle (degrees) between two unit quaternions, handling the
    double-cover (q and -q represent the same rotation)."""
    dot = abs(float(np.dot(q1, q2)))
    dot = min(1.0, max(-1.0, dot))
    return float(np.degrees(2.0 * np.arccos(dot)))


def run_simulation(model, controller, trajectory, dt=0.02,
                    controller_name='', verbose=True):
    """
    Run closed-loop simulation. Returns a dict of per-step arrays plus
    scalar summary metrics (see Task 8 Interfaces for the full key list).
    """
    t_end = trajectory.t[-1]
    n_steps = int(t_end / dt)

    log = {
        't': np.zeros(n_steps+1),
        'pos': np.zeros((n_steps+1, 3)),
        'quat': np.zeros((n_steps+1, 4)),
        'vel_body': np.zeros((n_steps+1, 3)),
        'omega': np.zeros((n_steps+1, 3)),
        'u': np.zeros((n_steps+1, 4)),
        'pos_ref': np.zeros((n_steps+1, 3)),
        'yaw_ref': np.zeros(n_steps+1),
        'quat_ref': np.zeros((n_steps+1, 4)),
        'pos_error': np.zeros((n_steps+1, 3)),
        'pos_error_norm': np.zeros(n_steps+1),
        'att_error_deg': np.zeros(n_steps+1),
        'rate_error_deg_s': np.zeros(n_steps+1),
    }

    pos0, yaw0, airspeed0 = trajectory.at(0.0)
    if airspeed0 < 1e-3:
        state = model.hover_state(position=pos0, yaw=yaw0)
    else:
        state = model.level_state(position=pos0, airspeed=0.7*airspeed0, yaw=yaw0)

    controller.reset()
    uses_full_trajectory = 'ref_trajectory' in controller.compute.__code__.co_varnames[
        :controller.compute.__code__.co_argcount]

    step_times = []
    wall_start = time.time()

    for i in range(n_steps+1):
        t = i * dt
        pos_ref, yaw_ref, airspeed_ref = trajectory.at(t)
        if airspeed_ref < 1e-3:
            quat_ref = model.hover_state(yaw=yaw_ref)[3:7]
        else:
            quat_ref = model.level_state(yaw=yaw_ref)[3:7]

        log['t'][i] = t
        log['pos'][i] = state[0:3]
        log['quat'][i] = state[3:7]
        log['vel_body'][i] = state[7:10]
        log['omega'][i] = state[10:13]
        log['pos_ref'][i] = pos_ref
        log['yaw_ref'][i] = yaw_ref
        log['quat_ref'][i] = quat_ref
        log['pos_error'][i] = state[0:3] - pos_ref
        log['pos_error_norm'][i] = np.linalg.norm(log['pos_error'][i])
        log['att_error_deg'][i] = quat_geodesic_angle_deg(state[3:7], quat_ref)
        log['rate_error_deg_s'][i] = np.degrees(np.linalg.norm(state[10:13]))

        if i >= n_steps:
            break

        step_t0 = time.time()
        if uses_full_trajectory:
            wrench = controller.compute(state, trajectory, t, dt)
        else:
            wrench = controller.compute(state, pos_ref, yaw_ref, airspeed_ref, dt)
        step_times.append(time.time() - step_t0)

        u = allocate(model, wrench, state[7:10])
        log['u'][i] = u

        state = model.step(state, u, t, dt)

    elapsed = time.time() - wall_start

    log['pos_rmse'] = float(np.sqrt(np.mean(log['pos_error_norm']**2)))
    log['pos_max_error'] = float(log['pos_error_norm'].max())
    log['att_rmse_deg'] = float(np.sqrt(np.mean(log['att_error_deg']**2)))
    log['att_max_deg'] = float(log['att_error_deg'].max())
    log['rate_rmse_deg_s'] = float(np.sqrt(np.mean(log['rate_error_deg_s']**2)))
    log['rate_max_deg_s'] = float(log['rate_error_deg_s'].max())

    actuator_names = ['T_r', 'T_l', 'd_r', 'd_l']
    log['effort_rms'] = {
        name: float(np.sqrt(np.mean(log['u'][:-1, j]**2)))
        for j, name in enumerate(actuator_names)
    }
    log['effort_combined_rms'] = float(
        np.sqrt(np.mean(np.sum(log['u'][:-1]**2, axis=1))))

    log['computation_time'] = elapsed
    log['compute_time_per_step_mean'] = float(np.mean(step_times)) if step_times else 0.0

    if verbose:
        print(f"  [{controller_name:>6}]  pos_RMSE={log['pos_rmse']:.3f}m  "
              f"att_RMSE={log['att_rmse_deg']:.2f}deg  wall={elapsed:.1f}s")

    return log
