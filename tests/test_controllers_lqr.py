import numpy as np
from vtol_model import VTOLModel
from control_allocation import allocate
from controllers import (
    LQRController, _hover_wrench_trim, _cruise_thrust_trim,
    _cruise_wrench_trim, _error_state_linearize,
)


def test_hover_wrench_trim_matches_mass_times_gravity():
    model = VTOLModel()
    w = _hover_wrench_trim(model)
    assert np.isclose(w[0], model.m*model.g, atol=1e-6)
    assert np.allclose(w[1:], 0.0)


def test_cruise_thrust_trim_zeroes_drag_acceleration():
    model = VTOLModel()
    T = _cruise_thrust_trim(model, airspeed=12.0)
    state = model.level_state(airspeed=12.0)
    u = np.array([T/2, T/2, 0.0, 0.0])
    v_dot_x = model.dynamics(state, u)[7]
    assert abs(v_dot_x) < 1e-4
    assert 0.0 < T < 2*model.thrust_max


def test_error_state_linearize_shapes():
    model = VTOLModel()
    s = model.hover_state()
    w = _hover_wrench_trim(model)
    A, B = _error_state_linearize(model, s, w)
    assert A.shape == (12, 12)
    assert B.shape == (12, 4)
    assert np.isfinite(A).all() and np.isfinite(B).all()


def test_lqr_hover_gain_is_stabilizing():
    model = VTOLModel()
    lqr = LQRController(model, cruise_airspeed=12.0)
    eigvals = np.linalg.eigvals(lqr.A_hover - lqr.B_hover @ lqr.K_hover)
    assert np.all(eigvals.real < 0.0)


def test_lqr_cruise_gain_is_stabilizing():
    model = VTOLModel()
    lqr = LQRController(model, cruise_airspeed=12.0)
    eigvals = np.linalg.eigvals(lqr.A_cruise - lqr.B_cruise @ lqr.K_cruise)
    assert np.all(eigvals.real < 0.0)


def test_lqr_schedule_weight_blends_from_hover_to_cruise():
    model = VTOLModel()
    lqr = LQRController(model, cruise_airspeed=12.0)
    assert lqr._schedule_weight(0.0) == 0.0
    assert lqr._schedule_weight(12.0) == 1.0
    assert lqr._schedule_weight(100.0) == 1.0
    assert np.isclose(lqr._schedule_weight(6.0), 0.5)


def test_lqr_closed_loop_hover_convergence():
    model = VTOLModel()
    lqr = LQRController(model, cruise_airspeed=12.0)
    lqr.reset()

    state = model.hover_state(position=np.array([1.0, -0.7, -5.0]))
    ref_pos = np.array([0.0, 0.0, -5.0])
    dt = 0.02
    initial_error = np.linalg.norm(state[0:3] - ref_pos)

    for i in range(500):
        t = i * dt
        wrench = lqr.compute(state, ref_pos, ref_yaw=0.0, ref_airspeed=0.0, dt=dt)
        u = allocate(model, wrench, state[7:10])
        state = model.step(state, u, t, dt)
        assert np.isfinite(state).all()

    final_error = np.linalg.norm(state[0:3] - ref_pos)
    assert final_error < 0.3 * initial_error
