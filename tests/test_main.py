import os
import numpy as np
from vtol_model import VTOLModel
import main as main_module


def test_parse_args_defaults():
    args = main_module.parse_args([])
    assert args.traj == 'lemniscate'
    assert args.controllers == 'pid,lqr,mpc,mppi'
    assert args.dt == 0.02
    assert args.animate is False
    assert args.show is False


def test_build_trajectory_all_choices_return_trajectory3d():
    from reference_trajectory import Trajectory3D
    for name in ('circle', 'lemniscate', 'straight', 'waypoints', 'hover'):
        traj = main_module.build_trajectory(name, dt=0.05)
        assert isinstance(traj, Trajectory3D)
        assert len(traj.t) > 1


def test_build_controllers_pid_only():
    model = VTOLModel()
    ctrls = main_module.build_controllers(['pid'], model)
    assert set(ctrls.keys()) == {'PID'}
    assert hasattr(ctrls['PID'], 'compute')


def test_main_runs_end_to_end_with_pid_on_hover(tmp_path):
    argv = ['--traj', 'hover', '--controllers', 'pid', '--dt', '0.05']
    results = main_module.main(argv=argv, out_dir=str(tmp_path))

    assert 'PID' in results
    log = results['PID']
    assert np.isfinite(log['pos_rmse'])

    assert (tmp_path / '01_trajectory.png').exists()
    assert (tmp_path / '05_dashboard.png').exists()
