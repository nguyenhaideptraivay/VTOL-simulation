import numpy as np
from vtol_model import VTOLModel


def test_state_and_control_shapes():
    model = VTOLModel()
    state = model.hover_state()
    u = model.hover_control()
    assert state.shape == (13,)
    assert u.shape == (4,)


def test_hover_control_is_approximately_trimmed():
    """hover_control() balances hover_state() to within the model's own
    documented approximation (it ignores propwash parasitic drag on the
    wing, so there is a small residual along body +x; every other axis
    is exactly zero by symmetry)."""
    model = VTOLModel()
    state = model.hover_state()
    u = model.hover_control()
    sdot = model.dynamics(state, u)
    v_dot = sdot[7:10]
    omega_dot = sdot[10:13]

    assert abs(v_dot[0]) < 1.0
    assert abs(v_dot[1]) < 1e-9
    assert abs(v_dot[2]) < 1e-9
    assert np.allclose(omega_dot, 0.0, atol=1e-9)


def test_hover_state_thrust_axis_points_up_in_ned():
    """Body +x (thrust axis) should map to world -z (up) at yaw=0 hover."""
    model = VTOLModel()
    state = model.hover_state(yaw=0.0)
    R = model.rotation_matrix(state[3:7])
    body_x_in_world = R[:, 0]
    assert np.allclose(body_x_in_world, [0.0, 0.0, -1.0], atol=1e-9)


def test_level_state_body_x_is_world_x_at_zero_yaw():
    model = VTOLModel()
    state = model.level_state(airspeed=10.0, yaw=0.0)
    R = model.rotation_matrix(state[3:7])
    body_x_in_world = R[:, 0]
    assert np.allclose(body_x_in_world, [1.0, 0.0, 0.0], atol=1e-9)
    assert state[7] == 10.0
