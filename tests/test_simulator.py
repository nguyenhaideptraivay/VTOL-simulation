import numpy as np
from vtol_model import VTOLModel
from controllers import PIDController
from reference_trajectory import make_hover_hold
from simulator import run_simulation, quat_geodesic_angle_deg


def test_quat_geodesic_angle_deg_identity_is_zero():
    q = np.array([1.0, 0.0, 0.0, 0.0])
    assert quat_geodesic_angle_deg(q, q) == 0.0


def test_quat_geodesic_angle_deg_double_cover_is_zero():
    """arccos's slope is steep near 1.0, so machine-precision round-off in
    the dot product amplifies into a small but nonzero angle; atol reflects
    that, not a real discrepancy."""
    q = np.array([0.6, 0.5, -0.3, 0.4])
    q = q / np.linalg.norm(q)
    assert np.isclose(quat_geodesic_angle_deg(q, -q), 0.0, atol=1e-4)


def test_quat_geodesic_angle_deg_180_degree_rotation():
    q1 = np.array([1.0, 0.0, 0.0, 0.0])
    q2 = np.array([0.0, 1.0, 0.0, 0.0])
    assert np.isclose(quat_geodesic_angle_deg(q1, q2), 180.0, atol=1e-6)


def test_run_simulation_log_shapes_and_keys():
    model = VTOLModel()
    pid = PIDController(model)
    traj = make_hover_hold(position=np.array([1.0, 0.0, -5.0]), duration=2.0, dt=0.02)

    log = run_simulation(model, pid, traj, dt=0.02, controller_name='PID', verbose=False)

    n_expected = int(traj.t[-1] / 0.02) + 1
    for key in ('t', 'pos_error_norm', 'att_error_deg', 'rate_error_deg_s'):
        assert log[key].shape == (n_expected,)
    assert log['pos'].shape == (n_expected, 3)
    assert log['quat'].shape == (n_expected, 4)
    assert log['u'].shape == (n_expected, 4)

    assert np.allclose(np.linalg.norm(log['quat'], axis=1), 1.0, atol=1e-6)
    assert np.isfinite(log['pos']).all()

    for key in ('pos_rmse', 'pos_max_error', 'att_rmse_deg', 'att_max_deg',
                'rate_rmse_deg_s', 'rate_max_deg_s', 'effort_combined_rms',
                'computation_time', 'compute_time_per_step_mean'):
        assert np.isfinite(log[key])

    assert set(log['effort_rms'].keys()) == {'T_r', 'T_l', 'd_r', 'd_l'}


def test_run_simulation_holds_position_near_reference():
    """run_simulation seeds the initial state exactly on the trajectory's
    t=0 point, so a hover-hold reference starts with zero tracking error by
    construction (offset recovery is already covered by the
    controller-level closed-loop tests in Tasks 4-7). This test instead
    checks the wired-up closed loop keeps a stabilizing controller close to
    the target throughout (station-keeping)."""
    model = VTOLModel()
    pid = PIDController(model)
    traj = make_hover_hold(position=np.array([3.0, 0.0, -5.0]), duration=8.0, dt=0.02)

    log = run_simulation(model, pid, traj, dt=0.02, controller_name='PID', verbose=False)
    assert log['pos_error_norm'].max() < 1.0
    assert log['pos_rmse'] < 0.5
