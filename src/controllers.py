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
