import numpy as np
import pytest

from vtol_model import VTOLModel
from control_allocation import allocate
from reference_trajectory import make_hover_hold

casadi = pytest.importorskip("casadi")
from controllers import MPCController


def test_mpc_returns_finite_wrench_at_hover_trim():
    model = VTOLModel()
    mpc = MPCController(model, horizon=8, dt=0.05)
    mpc.reset()
    traj = make_hover_hold(position=np.zeros(3), duration=2.0, dt=0.05)
    state = model.hover_state()
    wrench = mpc.compute(state, traj, t_current=0.0, dt=0.05)
    assert wrench.shape == (4,)
    assert np.isfinite(wrench).all()
    assert np.isclose(wrench[0], model.m*model.g, atol=3.0)


def test_mpc_closed_loop_reduces_hover_offset():
    model = VTOLModel()
    mpc = MPCController(model, horizon=8, dt=0.05)
    mpc.reset()

    traj = make_hover_hold(position=np.array([0.0, 0.0, -5.0]), duration=5.0, dt=0.05)
    state = model.hover_state(position=np.array([1.0, -0.7, -5.0]))
    ref_pos = np.array([0.0, 0.0, -5.0])
    dt = 0.05
    initial_error = np.linalg.norm(state[0:3] - ref_pos)

    for i in range(60):
        t = i * dt
        wrench = mpc.compute(state, traj, t_current=t, dt=dt)
        u = allocate(model, wrench, state[7:10])
        state = model.step(state, u, t, dt)
        assert np.isfinite(state).all()

    final_error = np.linalg.norm(state[0:3] - ref_pos)
    assert final_error < 0.5 * initial_error
