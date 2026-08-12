"""
Controllers for VTOL trajectory tracking:
  - PIDController   cascaded geometric (position -> attitude -> rate -> moment)
  - LQRController    gain-scheduled error-state LQR (hover trim <-> cruise trim)
  - MPCController     nonlinear MPC (CasADi/IPOPT) over the quaternion dynamics
  - MPPIController    sampling-based stochastic optimal control

All four controllers implement compute(...) -> wrench([Fx, Mx, My, Mz]).
control_allocation.allocate() converts that wrench to actuator commands.
"""

import numpy as np

from control_allocation import allocate


# =====================================================================
# Shared quaternion helpers
# =====================================================================

def _quat_conj(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])


def _quat_from_rotation_matrix(R):
    """Rotation matrix (body->inertial) to unit quaternion [w,x,y,z]
    (Shepperd's method)."""
    tr = np.trace(R)
    if tr > 0:
        S = np.sqrt(tr + 1.0) * 2
        w = 0.25 * S
        x = (R[2, 1] - R[1, 2]) / S
        y = (R[0, 2] - R[2, 0]) / S
        z = (R[1, 0] - R[0, 1]) / S
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        S = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w = (R[2, 1] - R[1, 2]) / S
        x = 0.25 * S
        y = (R[0, 1] + R[1, 0]) / S
        z = (R[0, 2] + R[2, 0]) / S
    elif R[1, 1] > R[2, 2]:
        S = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w = (R[0, 2] - R[2, 0]) / S
        x = (R[0, 1] + R[1, 0]) / S
        y = 0.25 * S
        z = (R[1, 2] + R[2, 1]) / S
    else:
        S = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w = (R[1, 0] - R[0, 1]) / S
        x = (R[0, 2] + R[2, 0]) / S
        y = (R[1, 2] + R[2, 1]) / S
        z = 0.25 * S
    q = np.array([w, x, y, z])
    return q / np.linalg.norm(q)


# =====================================================================
# PID Controller
# =====================================================================

class PIDController:
    """
    Cascaded geometric controller:
      1. Position-error PID -> desired world-frame specific force F_desired
         (gravity-compensated).
      2. Desired body +x axis = normalize(F_desired); combined with a free
         yaw reference to build the desired quaternion.
      3. Quaternion error (q_desired^-1 (x) q_current, vector part) -> PD ->
         desired body rate.
      4. Body-rate error -> PD -> desired moments [Mx, My, Mz].
      5. |F_desired| -> Fx.
    """

    def __init__(self, vtol_model):
        self.model = vtol_model

        self.Kp_pos = np.array([3.0, 3.0, 4.0])
        self.Ki_pos = np.array([0.2, 0.2, 0.3])
        self.Kd_pos = np.array([3.5, 3.5, 4.0])
        self.int_pos_max = 5.0

        self.Kp_att = 8.0
        self.max_body_rate = 3.0   # rad/s cap on the commanded rate

        self.Kp_rate = np.array([0.25, 0.15, 0.20])
        self.Kd_rate = np.array([0.02, 0.015, 0.02])

        self._int_pos = np.zeros(3)
        self._prev_omega_err = np.zeros(3)

    def reset(self):
        self._int_pos = np.zeros(3)
        self._prev_omega_err = np.zeros(3)

    def compute(self, state, ref_pos, ref_yaw, ref_airspeed, dt):
        model = self.model
        pos = state[0:3]
        q = state[3:7]
        v_body = state[7:10]
        omega = state[10:13]

        R = model.rotation_matrix(q)
        vel_world = R @ v_body

        e_pos = ref_pos - pos
        e_vel = -vel_world
        self._int_pos = np.clip(self._int_pos + e_pos*dt,
                                 -self.int_pos_max, self.int_pos_max)

        a_cmd = self.Kp_pos*e_pos + self.Ki_pos*self._int_pos + self.Kd_pos*e_vel

        g_vec = np.array([0.0, 0.0, model.g])
        F_desired = model.m * (a_cmd - g_vec)

        thrust_mag = np.linalg.norm(F_desired)
        if thrust_mag < 1e-6:
            x_b = np.array([0.0, 0.0, -1.0])
        else:
            x_b = F_desired / thrust_mag

        y_ref = np.array([-np.sin(ref_yaw), np.cos(ref_yaw), 0.0])
        z_b = np.cross(x_b, y_ref)
        n = np.linalg.norm(z_b)
        if n < 1e-6:
            fallback = np.array([0.0, 0.0, 1.0]) if abs(x_b[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
            z_b = fallback - x_b*np.dot(fallback, x_b)
            z_b = z_b / np.linalg.norm(z_b)
        else:
            z_b = z_b / n
        y_b = np.cross(z_b, x_b)

        R_des = np.column_stack([x_b, y_b, z_b])
        q_des = _quat_from_rotation_matrix(R_des)

        q_err = model._quat_mul(_quat_conj(q_des), q)
        if q_err[0] < 0.0:
            q_err = -q_err
        omega_des = -self.Kp_att * 2.0 * q_err[1:4]
        omega_des_norm = np.linalg.norm(omega_des)
        if omega_des_norm > self.max_body_rate:
            omega_des = omega_des * (self.max_body_rate / omega_des_norm)

        e_omega = omega_des - omega
        d_e_omega = (e_omega - self._prev_omega_err) / (dt + 1e-9)
        self._prev_omega_err = e_omega

        M = self.Kp_rate*e_omega + self.Kd_rate*d_e_omega
        Mx, My, Mz = M[0], M[1], M[2]

        return np.array([thrust_mag, Mx, My, Mz])


# =====================================================================
# LQR Controller
# =====================================================================

def _xi_matrix(model, q):
    """4x3 matrix mapping a small body-frame rotation vector to the
    corresponding quaternion perturbation direction (reuses the model's own
    quat_derivative, since Xi(q) @ omega == 2 * quat_derivative(q, omega)).
    Satisfies Xi(q).T @ Xi(q) == I_3 for unit q."""
    cols = [2.0 * model.quat_derivative(q, e) for e in np.eye(3)]
    return np.column_stack(cols)


def _f_wrench(model, state, wrench):
    u = allocate(model, wrench, state[7:10])
    return model.dynamics(state, u)


def _error_state_linearize(model, state, wrench, eps=1e-6):
    """12-dim error-state (A, B) about (state, wrench), via finite
    differences of the full 13-state dynamics composed with allocate(),
    reduced through the quaternion tangent-space projection Xi(q)."""
    f0 = _f_wrench(model, state, wrench)

    n = 13
    A_full = np.zeros((n, n))
    for i in range(n):
        sp = state.copy(); sp[i] += eps
        A_full[:, i] = (_f_wrench(model, sp, wrench) - f0) / eps

    B_full = np.zeros((n, 4))
    for j in range(4):
        wp = wrench.copy(); wp[j] += eps
        B_full[:, j] = (_f_wrench(model, state, wp) - f0) / eps

    q = model.normalize_quat(state[3:7])
    Xi = _xi_matrix(model, q)

    G_right = np.zeros((13, 12))
    G_right[0:3, 0:3] = np.eye(3)
    G_right[3:7, 3:6] = 0.5 * Xi
    G_right[7:10, 6:9] = np.eye(3)
    G_right[10:13, 9:12] = np.eye(3)

    G_left = np.zeros((12, 13))
    G_left[0:3, 0:3] = np.eye(3)
    G_left[3:6, 3:7] = 2.0 * Xi.T
    G_left[6:9, 7:10] = np.eye(3)
    G_left[9:12, 10:13] = np.eye(3)

    A_err = G_left @ A_full @ G_right
    B_err = G_left @ B_full
    return A_err, B_err


def _solve_care_gain(A, B, Q, R, tol=1e-8, max_iter=2000):
    """Continuous-time algebraic Riccati via Hamiltonian eigenvalue method,
    falling back to discrete value iteration if the Hamiltonian split fails."""
    n = A.shape[0]
    R_inv = np.linalg.inv(R)
    H = np.block([[A,  -B @ R_inv @ B.T],
                  [-Q, -A.T            ]])
    eigvals, eigvecs = np.linalg.eig(H)
    stable = eigvals.real < 0
    if stable.sum() < n:
        dt = 0.01
        Ad = np.eye(n) + A*dt
        Bd = B*dt
        P = Q.copy()
        for _ in range(max_iter):
            P_new = (Q + Ad.T @ P @ Ad
                     - Ad.T @ P @ Bd @ np.linalg.inv(R + Bd.T @ P @ Bd) @ Bd.T @ P @ Ad)
            if np.max(np.abs(P_new - P)) < tol:
                break
            P = P_new
        return np.linalg.inv(R + Bd.T @ P @ Bd) @ Bd.T @ P @ Ad
    V1 = eigvecs[:n, stable]
    V2 = eigvecs[n:, stable]
    P = (V2 @ np.linalg.inv(V1)).real
    return R_inv @ B.T @ P


def _hover_wrench_trim(model):
    u = model.hover_control()
    return np.array([u[0] + u[1], 0.0, 0.0, 0.0])


def _cruise_thrust_trim(model, airspeed):
    """Total thrust that balances drag at level attitude, zero AoA, zero
    elevons (an approximate translational trim; pitching-moment balance is
    not enforced — consistent with the LQR gain-scheduling simplification
    noted in the design spec)."""
    from scipy.optimize import brentq

    state = model.level_state(airspeed=airspeed)

    def v_dot_x(T_total):
        u = np.array([T_total/2.0, T_total/2.0, 0.0, 0.0])
        return model.dynamics(state, u)[7]

    return brentq(v_dot_x, 0.0, 2*model.thrust_max)


def _cruise_wrench_trim(model, airspeed):
    T = _cruise_thrust_trim(model, airspeed)
    return np.array([T, 0.0, 0.0, 0.0])


class LQRController:
    """
    Gain-scheduled LQR: precomputes (A, B, K) at hover trim and at cruise
    trim, and blends the gain by current airspeed (from flow_state()).
    Operates on the 12-dim error state [pos_err(3), att_err(3) (quaternion
    tangent space), body_vel_err(3), body_rate_err(3)].
    """

    def __init__(self, vtol_model, cruise_airspeed=12.0, Q=None, R=None):
        self.model = vtol_model
        self.cruise_airspeed = cruise_airspeed

        if Q is None:
            Q = np.diag([4., 4., 6.,  8., 8., 4.,  2., 2., 2.,  0.5, 0.5, 0.5])
        if R is None:
            R = np.diag([0.05, 0.05, 0.3, 0.3])
        self.Q, self.R = Q, R

        self.wrench_hover = _hover_wrench_trim(vtol_model)
        s_hover = vtol_model.hover_state()
        self.A_hover, self.B_hover = _error_state_linearize(vtol_model, s_hover, self.wrench_hover)
        self.K_hover = _solve_care_gain(self.A_hover, self.B_hover, Q, R)

        self.wrench_cruise = _cruise_wrench_trim(vtol_model, cruise_airspeed)
        s_cruise = vtol_model.level_state(airspeed=cruise_airspeed)
        self.A_cruise, self.B_cruise = _error_state_linearize(vtol_model, s_cruise, self.wrench_cruise)
        self.K_cruise = _solve_care_gain(self.A_cruise, self.B_cruise, Q, R)

    def reset(self):
        pass

    def _schedule_weight(self, V):
        """0 at hover (V=0) -> 1 at/above cruise airspeed, linear blend."""
        return float(np.clip(V / self.cruise_airspeed, 0.0, 1.0))

    def compute(self, state, ref_pos, ref_yaw, ref_airspeed, dt):
        model = self.model
        pos, q = state[0:3], state[3:7]
        v_body, omega = state[7:10], state[10:13]

        V, _alpha, _beta = model.flow_state(v_body, 0.0)
        w = self._schedule_weight(V)
        K = (1-w)*self.K_hover + w*self.K_cruise
        wrench_trim = (1-w)*self.wrench_hover + w*self.wrench_cruise

        if ref_airspeed < 1e-3:
            ref_state = model.hover_state(position=ref_pos, yaw=ref_yaw)
            v_ref = np.zeros(3)
        else:
            ref_state = model.level_state(position=ref_pos, airspeed=ref_airspeed, yaw=ref_yaw)
            v_ref = np.array([ref_airspeed, 0.0, 0.0])
        q_ref = ref_state[3:7]

        e_pos = pos - ref_pos
        q_err = model._quat_mul(_quat_conj(q_ref), q)
        if q_err[0] < 0.0:
            q_err = -q_err
        e_att = 2.0 * q_err[1:4]
        e_vel = v_body - v_ref
        e_rate = omega
        err = np.concatenate([e_pos, e_att, e_vel, e_rate])

        return wrench_trim - K @ err
