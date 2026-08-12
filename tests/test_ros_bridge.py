import importlib.util
import os
import sys

import numpy as np
import pytest

ROS_SCRIPTS = os.path.join(os.path.dirname(__file__), '..', 'ros', 'scripts')
if ROS_SCRIPTS not in sys.path:
    sys.path.insert(0, ROS_SCRIPTS)

from vtol_model import VTOLModel
import vtol_ros_bridge as bridge


def test_position_ned_to_enu_swaps_and_flips():
    # NED (north=1, east=2, down=3) -> ENU (east=2, north=1, up=-3)
    out = bridge.ned_pos_to_enu(np.array([1.0, 2.0, 3.0]))
    assert np.allclose(out, [2.0, 1.0, -3.0])


def test_hover_thrust_axis_points_up_in_enu():
    """Hover means body +x (thrust axis) is straight up: ENU [0,0,+1]."""
    model = VTOLModel()
    for yaw in (0.0, np.pi/2, -1.3):
        R_ned = model.rotation_matrix(model.hover_state(yaw=yaw)[3:7])
        R_enu = bridge.ned_rotation_to_enu(R_ned)
        assert np.allclose(R_enu[:, 0], [0.0, 0.0, 1.0], atol=1e-9)


def test_level_flight_thrust_axis_points_along_heading_in_enu():
    """Level yaw=0 is North -> ENU [0,1,0]; yaw=90deg is East -> ENU [1,0,0]."""
    model = VTOLModel()
    R0 = bridge.ned_rotation_to_enu(
        model.rotation_matrix(model.level_state(yaw=0.0)[3:7]))
    assert np.allclose(R0[:, 0], [0.0, 1.0, 0.0], atol=1e-9)

    R90 = bridge.ned_rotation_to_enu(
        model.rotation_matrix(model.level_state(yaw=np.pi/2)[3:7]))
    assert np.allclose(R90[:, 0], [1.0, 0.0, 0.0], atol=1e-9)


def test_converted_rotation_stays_a_proper_rotation():
    model = VTOLModel()
    rng = np.random.default_rng(0)
    for _ in range(20):
        q = model.normalize_quat(rng.normal(size=4))
        R_enu = bridge.ned_rotation_to_enu(model.rotation_matrix(q))
        assert np.allclose(R_enu @ R_enu.T, np.eye(3), atol=1e-9)
        assert np.isclose(np.linalg.det(R_enu), 1.0, atol=1e-9)


def test_quat_conversion_is_xyzw_and_matches_rotation_matrix():
    """ned_quat_to_enu returns ROS [x,y,z,w]; rebuilding a rotation from it
    must reproduce ned_rotation_to_enu."""
    model = VTOLModel()
    rng = np.random.default_rng(1)
    for _ in range(10):
        q_ned = model.normalize_quat(rng.normal(size=4))
        q_ros = bridge.ned_quat_to_enu(model, q_ned)
        assert q_ros.shape == (4,)
        assert np.isclose(np.linalg.norm(q_ros), 1.0, atol=1e-9)
        # rebuild wxyz for the model's own rotation_matrix
        q_wxyz = np.array([q_ros[3], q_ros[0], q_ros[1], q_ros[2]])
        R_from_quat = model.rotation_matrix(q_wxyz)
        R_expected = bridge.ned_rotation_to_enu(model.rotation_matrix(q_ned))
        assert np.allclose(R_from_quat, R_expected, atol=1e-8)


def test_body_vector_frd_to_flu_flips_y_and_z():
    assert np.allclose(bridge.ned_vel_body_to_flu(np.array([1.0, 2.0, 3.0])),
                       [1.0, -2.0, -3.0])
    assert np.allclose(bridge.ned_omega_to_flu(np.array([1.0, 2.0, 3.0])),
                       [1.0, -2.0, -3.0])


def test_repo_src_path_points_at_the_simulation_core():
    p = bridge.repo_src_path()
    assert os.path.isdir(p)
    assert os.path.isfile(os.path.join(p, 'vtol_model.py'))


def test_repo_src_path_resolves_through_a_symlinked_package(tmp_path):
    """catkin exposes this package as a symlink and execs the script with
    __file__ pointing at the symlinked path. If repo_src_path() used abspath
    instead of realpath it would walk up the symlink's parent tree instead of
    the real repo, and every ROS node would die at import with
    'ModuleNotFoundError: No module named vtol_model'. Reproduce that layout.
    """
    real_pkg = os.path.dirname(os.path.abspath(bridge.__file__))   # <repo>/ros/scripts
    link_pkg = tmp_path / 'vtol_sim'
    os.symlink(os.path.dirname(real_pkg), str(link_pkg))           # -> <repo>/ros

    src = importlib.util.spec_from_file_location(
        'bridge_via_symlink', str(link_pkg / 'scripts' / 'vtol_ros_bridge.py'))
    mod = importlib.util.module_from_spec(src)
    src.loader.exec_module(mod)

    resolved = mod.repo_src_path()
    assert os.path.isfile(os.path.join(resolved, 'vtol_model.py')), (
        f"repo_src_path() must resolve through the symlink to the real repo, "
        f"got {resolved}")
