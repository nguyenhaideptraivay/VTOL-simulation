import numpy as np
from vtol_model import VTOLModel
from control_allocation import allocate


def test_allocate_pure_hover_trim_gives_neutral_elevons():
    model = VTOLModel()
    wrench = np.array([model.m*model.g, 0.0, 0.0, 0.0])
    u = allocate(model, wrench, v_body=np.zeros(3))
    assert np.isclose(u[0], model.thrust_hover, atol=1e-6)
    assert np.isclose(u[1], model.thrust_hover, atol=1e-6)
    assert np.isclose(u[2], 0.0, atol=1e-6)
    assert np.isclose(u[3], 0.0, atol=1e-6)


def test_allocate_motor_block_matches_thruster_allocation():
    model = VTOLModel()
    wrench = np.array([15.0, 0.0, 0.0, 3.0])
    u = allocate(model, wrench, v_body=np.array([5.0, 0.0, 0.0]))
    T_r_expected, T_l_expected = model.thruster_allocation(
        [wrench[0], wrench[2], wrench[3]])
    assert np.isclose(u[0], np.clip(T_r_expected, model.thrust_min, model.thrust_max))
    assert np.isclose(u[1], np.clip(T_l_expected, model.thrust_min, model.thrust_max))


def test_allocate_elevon_inversion_reproduces_commanded_moments():
    """The commanded (Mx, My) should be (approximately) reproduced by
    plugging the resulting elevons back through the model's own aero
    equations, before actuator clipping distorts the result."""
    model = VTOLModel()
    v_body = np.array([12.0, 0.0, 1.0])   # nonzero forward speed + small AoA
    wrench = np.array([20.0, 0.3, -0.5, 0.0])
    u = allocate(model, wrench, v_body)
    T_r, T_l, d_r, d_l = u
    thrust_total = T_r + T_l
    F_aero, M_aero = model.aero_forces_moments(v_body, thrust_total, d_l, d_r)
    assert np.isclose(M_aero[0], wrench[1], atol=1e-3)   # Mx (roll)
    assert np.isclose(M_aero[1], wrench[2], atol=1e-3)   # My (pitch)


def test_allocate_clips_to_actuator_limits():
    model = VTOLModel()
    wrench = np.array([1000.0, 50.0, -50.0, 0.0])
    u = allocate(model, wrench, v_body=np.array([10.0, 0.0, 0.0]))
    assert model.thrust_min <= u[0] <= model.thrust_max
    assert model.thrust_min <= u[1] <= model.thrust_max
    assert model.elevon_min <= u[2] <= model.elevon_max
    assert model.elevon_min <= u[3] <= model.elevon_max


def test_allocate_zero_flow_returns_zero_elevons_without_error():
    model = VTOLModel()
    wrench = np.array([0.0, 0.0, 5.0, 0.0])
    u = allocate(model, wrench, v_body=np.zeros(3))
    assert np.isfinite(u).all()
    assert u[2] == 0.0 and u[3] == 0.0
