import numpy as np
import pytest

from vtol_model import VTOLModel
from reference_trajectory import make_hover_hold
from simulator import run_simulation
from controllers import MPPIController
import mppi_gpu


def _traj(duration=4.0):
    return make_hover_hold(position=np.array([0.0, 0.0, -5.0]), yaw=0.0,
                           duration=duration, dt=0.02)


def test_module_reports_backend_availability():
    assert isinstance(mppi_gpu.GPU_AVAILABLE, bool)


def test_cpu_fallback_backend_is_selectable():
    model = VTOLModel()
    c = mppi_gpu.MPPIControllerGPU(model, horizon=10, dt=0.05, K=64,
                                   use_gpu=False)
    assert c.backend == 'cpu'


def test_shares_the_cpu_controllers_cost_weights():
    """The GPU version must be the SAME algorithm, or the comparison is
    meaningless. Guard the weights against drift."""
    model = VTOLModel()
    cpu = MPPIController(model, horizon=10, dt=0.05, K=64)
    gpu = mppi_gpu.MPPIControllerGPU(model, horizon=10, dt=0.05, K=64,
                                     use_gpu=False)
    for attr in ('q_pos', 'q_att', 'q_rate', 'q_vel', 'r_ctrl', 'lam'):
        assert getattr(gpu, attr) == getattr(cpu, attr), attr
    assert np.allclose(gpu.sigma, cpu.sigma)
    assert np.allclose(gpu.wrench_min, cpu.wrench_min)
    assert np.allclose(gpu.wrench_max, cpu.wrench_max)


def test_compute_returns_a_finite_wrench_within_limits():
    model = VTOLModel()
    c = mppi_gpu.MPPIControllerGPU(model, horizon=10, dt=0.05, K=128,
                                   use_gpu=False)
    c.reset()
    np.random.seed(0)
    w = c.compute(model.hover_state(position=np.array([0.0, 0.0, -5.0])),
                  _traj(), 0.0, 0.02)
    assert w.shape == (4,)
    assert np.isfinite(w).all()
    assert (w >= c.wrench_min - 1e-6).all() and (w <= c.wrench_max + 1e-6).all()


def test_rollout_cost_matches_the_cpu_implementation():
    """Same states, same wrenches, same costs (float32 tolerance)."""
    model = VTOLModel()
    K, N = 96, 8
    cpu = MPPIController(model, horizon=N, dt=0.05, K=K)
    gpu = mppi_gpu.MPPIControllerGPU(model, horizon=N, dt=0.05, K=K,
                                     use_gpu=False)
    rng = np.random.default_rng(3)
    state0 = model.hover_state(position=np.array([0.4, -0.3, -5.0]))
    wrenches = np.clip(
        np.tile(cpu.U[np.newaxis, :, :], (K, 1, 1))
        + rng.normal(0, 0.4, size=(K, N, 4)),
        cpu.wrench_min, cpu.wrench_max)

    c_cpu = cpu._rollout_cost(state0.copy(), wrenches, _traj(), 0.0)
    c_gpu = gpu._rollout_cost(state0.copy(), wrenches, _traj(), 0.0)

    assert c_gpu.shape == c_cpu.shape
    rel = np.abs(c_gpu - c_cpu) / np.maximum(np.abs(c_cpu), 1.0)
    assert rel.max() < 1e-3, f"max relative cost error {rel.max()}"


@pytest.mark.skipif(not mppi_gpu.GPU_AVAILABLE, reason='no CuPy/CUDA')
def test_gpu_backend_agrees_with_cpu_backend_on_cost():
    model = VTOLModel()
    K, N = 256, 8
    gpu = mppi_gpu.MPPIControllerGPU(model, horizon=N, dt=0.05, K=K, use_gpu=True)
    cpu = mppi_gpu.MPPIControllerGPU(model, horizon=N, dt=0.05, K=K, use_gpu=False)
    assert gpu.backend == 'gpu'

    rng = np.random.default_rng(5)
    state0 = model.hover_state(position=np.array([0.2, 0.1, -5.0]))
    wrenches = np.clip(
        np.tile(cpu.U[np.newaxis, :, :], (K, 1, 1))
        + rng.normal(0, 0.4, size=(K, N, 4)),
        cpu.wrench_min, cpu.wrench_max)

    c_gpu = gpu._rollout_cost(state0.copy(), wrenches, _traj(), 0.0)
    c_cpu = cpu._rollout_cost(state0.copy(), wrenches, _traj(), 0.0)
    rel = np.abs(c_gpu - c_cpu) / np.maximum(np.abs(c_cpu), 1.0)
    assert rel.max() < 5e-3, f"max relative cost error {rel.max()}"


@pytest.mark.skipif(not mppi_gpu.GPU_AVAILABLE, reason='no CuPy/CUDA')
def test_gpu_closed_loop_holds_hover():
    model = VTOLModel()
    np.random.seed(0)
    c = mppi_gpu.MPPIControllerGPU(model, horizon=15, dt=0.05, K=1500,
                                   sigma=np.array([2.5, 0.09, 0.09, 0.09]),
                                   use_gpu=True)
    log = run_simulation(model, c, _traj(duration=6.0), dt=0.02,
                         controller_name='MPPI-GPU', verbose=False)
    assert np.isfinite(log['pos_rmse'])
    assert log['pos_rmse'] < 0.5
