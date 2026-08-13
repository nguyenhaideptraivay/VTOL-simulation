"""
GPU-accelerated MPPI via CuPy.

The control law is unchanged from controllers.MPPIController - only the
rollout moves to the GPU. That matters: a CPU-vs-GPU comparison is only
meaningful if both run the SAME algorithm at the SAME sample count, so this
class subclasses the CPU controller and overrides exactly one method,
`_rollout_cost`.

Rollouts use float32. The RTX 3060 (and consumer NVIDIA parts generally)
runs float64 at a small fraction of float32 throughput, so float64 would
throw away most of the speedup this module exists to provide. Costs agree
with the CPU path to ~1e-3 relative, which is far below the differences
between MPPI seeds.

Falls back to numpy transparently when CuPy or a CUDA device is unavailable;
`GPU_AVAILABLE` reports which.
"""

import numpy as np

from controllers import MPPIController, _hover_wrench_trim

try:
    import cupy as _cp
    _cp.cuda.runtime.getDeviceCount()
    GPU_AVAILABLE = True
except Exception:          # no cupy, no driver, no device
    _cp = None
    GPU_AVAILABLE = False


def gpu_device_name():
    """Human-readable device name, or None when running on CPU."""
    if not GPU_AVAILABLE:
        return None
    try:
        return _cp.cuda.runtime.getDeviceProperties(0)['name'].decode()
    except Exception:
        return 'unknown CUDA device'


def synchronize():
    """Block until queued GPU work finishes.

    CUDA kernel launches are asynchronous. Timing a GPU section without this
    measures how long it took to QUEUE the work, not to do it, which produces
    impressive and completely fake speedups.
    """
    if GPU_AVAILABLE:
        _cp.cuda.Stream.null.synchronize()


class _Consts(object):
    """Model constants materialised on the target device."""

    def __init__(self, model, xp, dtype):
        self.m = float(model.m)
        self.g = float(model.g)
        self.rho = float(model.rho)
        self.S = float(model.S)
        self.b = float(model.b)
        self.c = float(model.c)
        self.lx = float(model.lx)
        self.prop_area = float(model.prop_area)
        self.slipstream = float(model.slipstream_factor)
        self.thrust_min = float(model.thrust_min)
        self.thrust_max = float(model.thrust_max)
        self.elevon_min = float(model.elevon_min)
        self.elevon_max = float(model.elevon_max)
        self.CL0 = float(model.CL0)
        self.CL_alpha = float(model.CL_alpha)
        self.CL_delta = float(model.CL_delta)
        self.CD0 = float(model.CD0)
        self.CD_k = float(model.CD_k)
        self.Cm0 = float(model.Cm0)
        self.Cm_alpha = float(model.Cm_alpha)
        self.Cm_delta = float(model.Cm_delta)
        self.Cl_delta = float(model.Cl_delta)
        self.CY_beta = float(model.CY_beta)
        self.Cn_beta = float(model.Cn_beta)
        self.alpha_stall = float(model.alpha_stall)
        self.blend_rate = float(model.blend_rate)
        self.J = xp.asarray(model.J, dtype=dtype)
        self.J_inv = xp.asarray(model.J_inv, dtype=dtype)


def _allocate(cn, wrench, v_body, xp):
    """Vectorised wrench -> actuator, mirroring control_allocation.allocate."""
    Fx, Mx, My, Mz = wrench[:, 0], wrench[:, 1], wrench[:, 2], wrench[:, 3]
    T_r = xp.clip(0.5*Fx + Mz/(2.0*cn.lx), cn.thrust_min, cn.thrust_max)
    T_l = xp.clip(0.5*Fx - Mz/(2.0*cn.lx), cn.thrust_min, cn.thrust_max)
    thrust_total = T_r + T_l

    vi = xp.sqrt(xp.maximum(2.0*xp.maximum(thrust_total, 0.0)
                            / (cn.rho*cn.prop_area), 0.0)) * cn.slipstream
    v_air = v_body.copy()
    v_air[:, 0] = v_air[:, 0] + vi
    V = xp.sqrt(xp.sum(v_air*v_air, axis=1))
    alpha = xp.arctan2(v_air[:, 2], v_air[:, 0])
    qS = 0.5*cn.rho*V*V*cn.S

    safe = qS > 1e-9
    qS_safe = xp.where(safe, qS, 1.0)
    delta_sum = xp.where(
        safe, (My/(qS_safe*cn.c) - cn.Cm0 - cn.Cm_alpha*alpha)/cn.Cm_delta, 0.0)
    delta_diff = xp.where(safe, Mx/(qS_safe*cn.b*cn.Cl_delta), 0.0)
    d_r = xp.clip(0.5*(delta_sum+delta_diff), cn.elevon_min, cn.elevon_max)
    d_l = xp.clip(0.5*(delta_sum-delta_diff), cn.elevon_min, cn.elevon_max)
    return xp.stack([T_r, T_l, d_r, d_l], axis=1)


def _dynamics(cn, states, u, xp):
    """Vectorised VTOLModel.dynamics over K samples."""
    K = states.shape[0]
    q = states[:, 3:7]
    q = q / xp.maximum(xp.sqrt(xp.sum(q*q, axis=1))[:, None], 1e-12)
    v_body = states[:, 7:10]
    omega = states[:, 10:13]

    T_r, T_l, d_r, d_l = u[:, 0], u[:, 1], u[:, 2], u[:, 3]
    thrust_total = T_r + T_l

    # Build the rotation matrix with a single stack rather than nine strided
    # assignments. Each `R[:, i, j] = ...` is its own CUDA kernel launch, and
    # at these array sizes launch overhead - not arithmetic - dominates.
    w_, x_, y_, z_ = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    r00 = 1-2*(y_*y_+z_*z_); r01 = 2*(x_*y_-w_*z_); r02 = 2*(x_*z_+w_*y_)
    r10 = 2*(x_*y_+w_*z_);   r11 = 1-2*(x_*x_+z_*z_); r12 = 2*(y_*z_-w_*x_)
    r20 = 2*(x_*z_-w_*y_);   r21 = 2*(y_*z_+w_*x_);   r22 = 1-2*(x_*x_+y_*y_)
    R = xp.stack([r00, r01, r02, r10, r11, r12, r20, r21, r22],
                 axis=1).reshape(K, 3, 3)

    # gravity is [0, 0, m*g] in world, so R.T @ gravity is just m*g times the
    # third ROW of R - no matmul or einsum needed.
    mg = cn.m*cn.g
    F_gravity = xp.stack([mg*r20, mg*r21, mg*r22], axis=1)

    zero = xp.zeros_like(thrust_total)
    F_thrust = xp.stack([thrust_total, zero, zero], axis=1)

    vi = xp.sqrt(xp.maximum(2.0*xp.maximum(thrust_total, 0.0)
                            / (cn.rho*cn.prop_area), 0.0)) * cn.slipstream
    v_air = v_body.copy()
    v_air[:, 0] = v_air[:, 0] + vi
    V = xp.sqrt(xp.sum(v_air*v_air, axis=1))
    valid = V > 1e-6
    V_safe = xp.maximum(V, 1e-9)
    ax_denom = xp.where(v_air[:, 0] == 0, 1e-9, v_air[:, 0])
    alpha = xp.where(valid, xp.arctan2(v_air[:, 2], ax_denom), 0.0)
    beta = xp.where(valid, xp.arcsin(xp.clip(v_air[:, 1]/V_safe, -1.0, 1.0)), 0.0)
    qS = xp.where(valid, 0.5*cn.rho*V*V*cn.S, 0.0)

    delta_sum = d_l + d_r
    delta_diff = d_r - d_l
    stall_w = 1.0/(1.0+xp.exp(-cn.blend_rate*(xp.abs(alpha)-cn.alpha_stall)))
    CL_lin = cn.CL0 + cn.CL_alpha*alpha + cn.CL_delta*delta_sum
    CL_plate = 2.0*xp.sin(alpha)*xp.cos(alpha)
    CL = (1-stall_w)*CL_lin + stall_w*CL_plate
    CD_lin = cn.CD0 + cn.CD_k*CL*CL
    CD_plate = 2.0*xp.sin(alpha)**2
    CD = (1-stall_w)*CD_lin + stall_w*CD_plate
    CY = cn.CY_beta*beta
    Cm = cn.Cm0 + cn.Cm_alpha*alpha + cn.Cm_delta*delta_sum
    Cl = cn.Cl_delta*delta_diff
    Cn = cn.Cn_beta*beta

    ca_, sa_ = xp.cos(alpha), xp.sin(alpha)
    F_aero = xp.stack([qS*(-CD*ca_ + CL*sa_), qS*CY, qS*(-CD*sa_ - CL*ca_)],
                      axis=1)
    M_aero = xp.stack([qS*cn.b*Cl, qS*cn.c*Cm, qS*cn.b*Cn], axis=1)
    M_thrust = xp.stack([zero, zero, (T_r - T_l)*cn.lx], axis=1)

    F_total = F_aero + F_gravity + F_thrust
    M_total = M_aero + M_thrust

    vx, vy, vz = v_body[:, 0], v_body[:, 1], v_body[:, 2]
    pos_dot = xp.stack([r00*vx + r01*vy + r02*vz,
                        r10*vx + r11*vy + r12*vz,
                        r20*vx + r21*vy + r22*vz], axis=1)

    # 0.5 * T(q) @ omega written out, rather than materialising the (K,4,3)
    # T matrix and contracting it. Same result, far fewer kernel launches.
    p_, qq_, r_ = omega[:, 0], omega[:, 1], omega[:, 2]
    q_dot = 0.5 * xp.stack([-x_*p_ - y_*qq_ - z_*r_,
                            w_*p_ - z_*qq_ + y_*r_,
                            z_*p_ + w_*qq_ - x_*r_,
                            -y_*p_ + x_*qq_ + w_*r_], axis=1)

    cross_ov = xp.cross(omega, v_body)
    v_dot = -cross_ov + F_total/cn.m

    Jw = omega @ cn.J.T
    cross_wJw = xp.cross(omega, Jw)
    omega_dot = (M_total - cross_wJw) @ cn.J_inv.T

    return xp.concatenate([pos_dot, q_dot, v_dot, omega_dot], axis=1)


def _step(cn, states, wrench, dt, xp):
    u = _allocate(cn, wrench, states[:, 7:10], xp)
    sdot = _dynamics(cn, states, u, xp)
    new_states = states + dt*sdot
    q = new_states[:, 3:7]
    norm = xp.maximum(xp.sqrt(xp.sum(q*q, axis=1))[:, None], 1e-12)
    q = q / norm
    sign = xp.where(q[:, 0:1] < 0.0, -1.0, 1.0)
    new_states[:, 3:7] = q * sign
    return new_states


class MPPIControllerGPU(MPPIController):
    """MPPI with the rollout executed on the GPU (CuPy) when available.

    Identical control law and weights to MPPIController; only `_rollout_cost`
    is overridden.
    """

    def __init__(self, vtol_model, horizon=20, dt=0.05, K=400, lam=1.0,
                 sigma=None, use_gpu=True):
        super(MPPIControllerGPU, self).__init__(
            vtol_model, horizon=horizon, dt=dt, K=K, lam=lam, sigma=sigma)

        self.use_gpu = bool(use_gpu and GPU_AVAILABLE)
        self.backend = 'gpu' if self.use_gpu else 'cpu'
        self._xp = _cp if self.use_gpu else np
        self._dtype = np.float32 if self.use_gpu else np.float64
        self._consts = _Consts(vtol_model, self._xp, self._dtype)

    def _reference_arrays(self, ref_trajectory, t0):
        """Host-side reference sequence for N+1 stages.

        `ref_trajectory.at()` is Python, so it cannot run inside a GPU
        rollout. Evaluate it once per compute() call and ship the result to
        the device in a single transfer.
        """
        model = self.model
        N, dt = self.N, self.dt
        pos = np.zeros((N+1, 3))
        quat = np.zeros((N+1, 4))
        vel = np.zeros((N+1, 3))
        for n in range(N+1):
            p, yaw, airspeed = ref_trajectory.at(t0 + n*dt)
            pos[n] = p
            if airspeed < 1e-3:
                quat[n] = model.hover_state(yaw=yaw)[3:7]
                vel[n] = 0.0
            else:
                quat[n] = model.level_state(yaw=yaw)[3:7]
                vel[n] = np.array([airspeed, 0.0, 0.0])
        return pos, quat, vel

    def _rollout_cost(self, state0, wrenches, ref_trajectory, t0):
        xp, dtype, cn = self._xp, self._dtype, self._consts
        K, N, dt = self.K, self.N, self.dt

        pos_ref, quat_ref, vel_ref = self._reference_arrays(ref_trajectory, t0)
        pos_ref = xp.asarray(pos_ref, dtype=dtype)
        quat_ref = xp.asarray(quat_ref, dtype=dtype)
        vel_ref = xp.asarray(vel_ref, dtype=dtype)

        states = xp.asarray(np.tile(state0, (K, 1)), dtype=dtype)
        w_dev = xp.asarray(wrenches, dtype=dtype)
        cost = xp.zeros(K, dtype=dtype)

        for n in range(N):
            e_pos = states[:, 0:3] - pos_ref[n]
            cost = cost + self.q_pos * xp.sum(e_pos*e_pos, axis=1)

            dot = xp.abs(states[:, 3:7] @ quat_ref[n])
            att_err = 2.0*xp.arccos(xp.clip(dot, -1.0, 1.0))
            cost = cost + self.q_att * att_err*att_err

            cost = cost + self.q_rate * xp.sum(
                states[:, 10:13]*states[:, 10:13], axis=1)

            e_vel = states[:, 7:10] - vel_ref[n]
            cost = cost + self.q_vel * xp.sum(e_vel*e_vel, axis=1)

            wn = w_dev[:, n, :]
            cost = cost + self.r_ctrl * xp.sum(wn*wn, axis=1)

            states = _step(cn, states, wn, dt, xp)

        e_pos = states[:, 0:3] - pos_ref[N]
        dot = xp.abs(states[:, 3:7] @ quat_ref[N])
        att_err = 2.0*xp.arccos(xp.clip(dot, -1.0, 1.0))
        e_vel = states[:, 7:10] - vel_ref[N]
        cost = cost + 10.0*(self.q_pos*xp.sum(e_pos*e_pos, axis=1)
                            + self.q_att*att_err*att_err
                            + self.q_vel*xp.sum(e_vel*e_vel, axis=1))

        if self.use_gpu:
            return _cp.asnumpy(cost).astype(np.float64)
        return np.asarray(cost, dtype=np.float64)
