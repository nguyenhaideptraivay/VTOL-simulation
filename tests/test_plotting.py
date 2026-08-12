import numpy as np
import matplotlib
matplotlib.use('Agg')

from reference_trajectory import make_circle
import plotting


def _synthetic_log(n=50, seed=0):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 5, n)
    pos = np.cumsum(rng.normal(0, 0.1, size=(n, 3)), axis=0)
    quat = np.tile([1.0, 0.0, 0.0, 0.0], (n, 1))
    u = rng.uniform(-1, 1, size=(n, 4))
    log = {
        't': t,
        'pos': pos,
        'quat': quat,
        'vel_body': rng.normal(0, 1, size=(n, 3)),
        'omega': rng.normal(0, 0.1, size=(n, 3)),
        'u': u,
        'pos_ref': np.zeros((n, 3)),
        'yaw_ref': np.zeros(n),
        'pos_error': pos,
        'pos_error_norm': np.linalg.norm(pos, axis=1),
        'att_error_deg': np.abs(rng.normal(0, 2, size=n)),
        'rate_error_deg_s': np.abs(rng.normal(0, 5, size=n)),
        'pos_rmse': 0.5, 'pos_max_error': 1.2,
        'att_rmse_deg': 3.0, 'att_max_deg': 8.0,
        'rate_rmse_deg_s': 4.0, 'rate_max_deg_s': 10.0,
        'effort_rms': {'T_r': 10.0, 'T_l': 10.0, 'd_r': 0.05, 'd_l': 0.05},
        'effort_combined_rms': 14.2,
        'computation_time': 1.5,
        'compute_time_per_step_mean': 0.001,
    }
    return log


def _synthetic_results():
    return {'PID': _synthetic_log(seed=1), 'MPPI': _synthetic_log(seed=2)}


def test_plot_trajectory_saves_file(tmp_path):
    results = _synthetic_results()
    traj = make_circle(radius=10.0, speed=8.0, altitude=15.0, dt=0.1)
    out = tmp_path / "traj.png"
    fig = plotting.plot_trajectory(results, traj, save_path=str(out))
    assert out.exists() and out.stat().st_size > 0
    assert fig is not None


def test_plot_tracking_errors_saves_file(tmp_path):
    results = _synthetic_results()
    out = tmp_path / "errors.png"
    plotting.plot_tracking_errors(results, save_path=str(out))
    assert out.exists() and out.stat().st_size > 0


def test_plot_control_inputs_saves_file(tmp_path):
    results = _synthetic_results()
    out = tmp_path / "inputs.png"
    plotting.plot_control_inputs(results, save_path=str(out))
    assert out.exists() and out.stat().st_size > 0


def test_plot_metrics_bar_saves_file(tmp_path):
    results = _synthetic_results()
    out = tmp_path / "metrics.png"
    plotting.plot_metrics_bar(results, save_path=str(out))
    assert out.exists() and out.stat().st_size > 0


def test_plot_dashboard_saves_file(tmp_path):
    results = _synthetic_results()
    traj = make_circle(radius=10.0, speed=8.0, altitude=15.0, dt=0.1)
    out = tmp_path / "dashboard.png"
    plotting.plot_dashboard(results, traj, save_path=str(out))
    assert out.exists() and out.stat().st_size > 0


def test_plot_all_creates_all_expected_files(tmp_path):
    results = _synthetic_results()
    traj = make_circle(radius=10.0, speed=8.0, altitude=15.0, dt=0.1)
    plotting.plot_all(results, traj, out_dir=str(tmp_path))
    for name in ('01_trajectory.png', '02_tracking_errors.png',
                 '03_control_inputs.png', '04_metrics_bar.png',
                 '05_dashboard.png'):
        assert (tmp_path / name).exists()
