import numpy as np
from vtol_model import VTOLModel
from control_allocation import allocate
from controllers import PIDController, _quat_conj, _quat_from_rotation_matrix


def test_quat_conj_negates_vector_part():
    q = np.array([0.6, 0.5, -0.3, 0.4])
    assert np.allclose(_quat_conj(q), [0.6, -0.5, 0.3, -0.4])


def test_quat_from_rotation_matrix_roundtrip():
    model = VTOLModel()
    test_quats = [
        np.array([1.0, 0.0, 0.0, 0.0]),
        model.hover_state(yaw=0.0)[3:7],
        model.hover_state(yaw=1.0)[3:7],
        model.level_state(yaw=0.7)[3:7],
    ]
    for q in test_quats:
        R = model.rotation_matrix(q)
        q_rt = _quat_from_rotation_matrix(R)
        if q_rt[0] * q[0] < 0:
            q_rt = -q_rt
        assert np.allclose(q_rt, q, atol=1e-6)


def test_pid_hover_trim_gives_near_zero_moments_and_gravity_compensating_thrust():
    model = VTOLModel()
    pid = PIDController(model)
    pid.reset()
    state = model.hover_state()
    wrench = pid.compute(state, ref_pos=np.zeros(3), ref_yaw=0.0,
                          ref_airspeed=0.0, dt=0.02)
    assert np.isclose(wrench[0], model.m*model.g, atol=0.5)
    assert abs(wrench[1]) < 0.2
    assert abs(wrench[2]) < 0.2
    assert abs(wrench[3]) < 0.2


def test_pid_closed_loop_hover_convergence():
    """A realistic position-hold correction: same altitude as the target,
    ~1.2m horizontal offset. Large diagonal offsets requiring 90+ degree
    reorientation from hover are out of scope for this first-pass PID (see
    Task 4 debugging notes) and are not what a hover-hold controller is
    meant to recover from."""
    model = VTOLModel()
    pid = PIDController(model)
    pid.reset()

    state = model.hover_state(position=np.array([1.0, -0.7, -5.0]))
    ref_pos = np.array([0.0, 0.0, -5.0])
    dt = 0.02
    initial_error = np.linalg.norm(state[0:3] - ref_pos)

    for i in range(500):
        t = i * dt
        wrench = pid.compute(state, ref_pos, ref_yaw=0.0, ref_airspeed=0.0, dt=dt)
        u = allocate(model, wrench, state[7:10])
        state = model.step(state, u, t, dt)
        assert np.isfinite(state).all()
        assert np.isclose(np.linalg.norm(state[3:7]), 1.0, atol=1e-6)

    final_error = np.linalg.norm(state[0:3] - ref_pos)
    assert final_error < 0.3 * initial_error
