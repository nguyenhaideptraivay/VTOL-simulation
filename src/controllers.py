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
        self.thrust_ceiling = 1.7 * vtol_model.thrust_max   # leaves yaw headroom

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
        # Feedforward toward the reference's own velocity (approximated as
        # airspeed along its heading) rather than pure damping to zero --
        # without this, a moving/cruising reference is treated as something
        # to brake against, which can flip the commanded thrust direction
        # ~180 degrees from the vehicle's actual (already-correct) attitude.
        vel_ref_world = ref_airspeed * np.array([np.cos(ref_yaw), np.sin(ref_yaw), 0.0])
        e_vel = vel_ref_world - vel_world
        self._int_pos = np.clip(self._int_pos + e_pos*dt,
                                 -self.int_pos_max, self.int_pos_max)

        a_cmd = self.Kp_pos*e_pos + self.Ki_pos*self._int_pos + self.Kd_pos*e_vel

        g_vec = np.array([0.0, 0.0, model.g])
        F_desired = model.m * (a_cmd - g_vec)
        F_desired_norm = np.linalg.norm(F_desired)

        # Cap commanded thrust to a realistic, achievable ceiling (below
        # 2*thrust_max so yaw differential still has headroom). Without
        # this, actuator saturation feeds back into ever-growing position
        # error with no anti-windup, since the P+D terms have no awareness
        # that the correction they're demanding is physically unreachable.
        if F_desired_norm < 1e-6:
            x_b = np.array([0.0, 0.0, -1.0])
            thrust_mag = 0.0
        else:
            x_b = F_desired / F_desired_norm
            thrust_mag = min(F_desired_norm, self.thrust_ceiling)

        # Roll-about-thrust-axis disambiguation: stay close to the
        # vehicle's CURRENT z-axis (projected orthogonal to the new x_b)
        # rather than snapping to a fresh target built from ref_yaw each
        # step. During a fast heading change, ref_yaw itself sweeps
        # quickly, and rebuilding the disambiguation axis from it every
        # step injects large, unnecessary roll-about-thrust commands that
        # don't help translation but do steal rate authority from actually
        # redirecting thrust.
        z_b_prev = R[:, 2]
        z_b = z_b_prev - x_b * np.dot(z_b_prev, x_b)
        n = np.linalg.norm(z_b)
        if n < 1e-3:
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


# =====================================================================
# MPC Controller
# =====================================================================

def _ca_quat_error_vec(ca, q_ref, q):
    """2*vector-part of quat_mul(conjugate(q_ref), q) -- small-angle
    attitude error, CasADi symbols. Mirrors _quat_conj + VTOLModel._quat_mul."""
    a, b, c, d = q_ref[0], q_ref[1], q_ref[2], q_ref[3]
    p, r, s, t = q[0], q[1], q[2], q[3]
    x = a*r - b*p - c*t + d*s
    y = a*s + b*t - c*p - d*r
    z = a*t - b*s + c*r - d*p
    return 2.0 * ca.vertcat(x, y, z)


class MPCController:
    """Nonlinear MPC via CasADi multiple-shooting over the VTOL's quaternion
    dynamics (Euler-discretized per stage), with a unit-quaternion-norm
    penalty. The internal predictive model omits time-varying disturbances
    (wind/gust): it assumes a nominal, disturbance-free plant over the
    horizon, matching standard MPC practice."""

    def __init__(self, vtol_model, horizon=15, dt=0.05):
        try:
            import casadi as ca
        except ImportError:
            raise ImportError("CasADi required for MPC: pip install casadi")

        self.ca = ca
        self.model = vtol_model
        self.N = horizon
        self.dt = dt

        self.Q = np.diag([6., 6., 8.,  6., 6., 6.,  1., 1., 1.,  0.3, 0.3, 0.3])
        self.R = np.diag([0.01, 0.05, 0.05, 0.05])
        self.q_norm_weight = 50.0

        self.wrench_min = np.array([0.0, -3.0, -3.0, -3.0])
        self.wrench_max = np.array([2*vtol_model.thrust_max, 3.0, 3.0, 3.0])

        self._build_solver()
        self._prev_W = np.tile(_hover_wrench_trim(vtol_model), (horizon, 1))

    def _stage_dynamics(self, x, wrench):
        ca = self.ca
        model = self.model
        Fx, Mx, My, Mz = wrench[0], wrench[1], wrench[2], wrench[3]

        T_r = 0.5*Fx + Mz/(2.0*model.lx)
        T_l = 0.5*Fx - Mz/(2.0*model.lx)
        thrust_total = T_r + T_l

        pos = x[0:3]; q = x[3:7]; v_body = x[7:10]; omega = x[10:13]
        w_, xq, yq, zq = q[0], q[1], q[2], q[3]

        R = ca.vertcat(
            ca.horzcat(1-2*(yq*yq+zq*zq), 2*(xq*yq-w_*zq), 2*(xq*zq+w_*yq)),
            ca.horzcat(2*(xq*yq+w_*zq), 1-2*(xq*xq+zq*zq), 2*(yq*zq-w_*xq)),
            ca.horzcat(2*(xq*zq-w_*yq), 2*(yq*zq+w_*xq), 1-2*(xq*xq+yq*yq)))

        vi = ca.sqrt(ca.fmax(2.0*ca.fmax(thrust_total, 0.0)/(model.rho*model.prop_area), 0.0) + 1e-9) \
             * model.slipstream_factor
        v_air = ca.vertcat(v_body[0]+vi, v_body[1], v_body[2])
        V = ca.sqrt(v_air[0]**2 + v_air[1]**2 + v_air[2]**2 + 1e-9)
        alpha = ca.atan2(v_air[2], v_air[0])
        beta = ca.asin(ca.fmin(ca.fmax(v_air[1]/V, -1.0), 1.0))
        qS = 0.5*model.rho*V*V*model.S

        delta_sum = (My/(qS*model.c + 1e-6) - model.Cm0 - model.Cm_alpha*alpha) / model.Cm_delta
        delta_diff = Mx / (qS*model.b*model.Cl_delta + 1e-6)
        d_r = 0.5*(delta_sum + delta_diff)
        d_l = 0.5*(delta_sum - delta_diff)

        stall_w = 1.0/(1.0+ca.exp(-model.blend_rate*(ca.fabs(alpha)-model.alpha_stall)))
        CL_lin = model.CL0 + model.CL_alpha*alpha + model.CL_delta*delta_sum
        CL_plate = 2.0*ca.sin(alpha)*ca.cos(alpha)
        CL = (1-stall_w)*CL_lin + stall_w*CL_plate
        CD_lin = model.CD0 + model.CD_k*CL*CL
        CD_plate = 2.0*ca.sin(alpha)**2
        CD = (1-stall_w)*CD_lin + stall_w*CD_plate
        CY = model.CY_beta*beta
        Cm = model.Cm0 + model.Cm_alpha*alpha + model.Cm_delta*delta_sum
        Cl = model.Cl_delta*delta_diff
        Cn = model.Cn_beta*beta

        ca_a, sa_a = ca.cos(alpha), ca.sin(alpha)
        F_aero = ca.vertcat(qS*(-CD*ca_a+CL*sa_a), qS*CY, qS*(-CD*sa_a-CL*ca_a))
        M_aero = ca.vertcat(qS*model.b*Cl, qS*model.c*Cm, qS*model.b*Cn)

        F_gravity = R.T @ ca.vertcat(0.0, 0.0, model.m*model.g)
        F_thrust = ca.vertcat(thrust_total, 0.0, 0.0)
        M_thrust = ca.vertcat(0.0, 0.0, (T_r-T_l)*model.lx)

        F_total = F_aero + F_gravity + F_thrust
        M_total = M_aero + M_thrust

        pos_dot = R @ v_body
        T_mat = ca.vertcat(
            ca.horzcat(-xq, -yq, -zq),
            ca.horzcat(w_, -zq, yq),
            ca.horzcat(zq, w_, -xq),
            ca.horzcat(-yq, xq, w_))
        q_dot = 0.5 * (T_mat @ omega)

        omega_cross_v = ca.cross(omega, v_body)
        v_dot = -omega_cross_v + F_total/model.m
        Jomega = ca.DM(model.J) @ omega
        omega_cross_J = ca.cross(omega, Jomega)
        omega_dot = ca.DM(model.J_inv) @ (M_total - omega_cross_J)

        xdot = ca.vertcat(pos_dot, q_dot, v_dot, omega_dot)
        return x + self.dt * xdot

    def _build_solver(self):
        ca = self.ca
        N = self.N
        nx, nu = 13, 4

        X = ca.SX.sym('X', nx, N+1)
        W = ca.SX.sym('W', nu, N)
        P = ca.SX.sym('P', nx + nx*(N+1))

        Qd = ca.diag(ca.DM(np.diag(self.Q)))
        Rd = ca.diag(ca.DM(np.diag(self.R)))

        obj = ca.SX(0)
        g = [X[:, 0] - P[:nx]]

        for k in range(N):
            xk, wk = X[:, k], W[:, k]
            xk_ref = P[nx+k*nx: nx+(k+1)*nx]

            e_pos = xk[0:3] - xk_ref[0:3]
            att_err = _ca_quat_error_vec(ca, xk_ref[3:7], xk[3:7])
            e_v = xk[7:10] - xk_ref[7:10]
            e_w = xk[10:13] - xk_ref[10:13]
            e = ca.vertcat(e_pos, att_err, e_v, e_w)

            obj += ca.mtimes([e.T, Qd, e]) + ca.mtimes([wk.T, Rd, wk])
            obj += self.q_norm_weight * (xk[3]**2+xk[4]**2+xk[5]**2+xk[6]**2 - 1.0)**2

            x_next = self._stage_dynamics(xk, wk)
            g.append(X[:, k+1] - x_next)

        xN_ref = P[nx+N*nx: nx+(N+1)*nx]
        e_pos_T = X[0:3, N] - xN_ref[0:3]
        att_err_T = _ca_quat_error_vec(ca, xN_ref[3:7], X[3:7, N])
        e_v_T = X[7:10, N] - xN_ref[7:10]
        e_w_T = X[10:13, N] - xN_ref[10:13]
        e_T = ca.vertcat(e_pos_T, att_err_T, e_v_T, e_w_T)
        obj += 5.0 * ca.mtimes([e_T.T, Qd, e_T])

        opt_vars = ca.vertcat(ca.reshape(X, -1, 1), ca.reshape(W, -1, 1))
        g_all = ca.vertcat(*g)

        nlp = {'x': opt_vars, 'f': obj, 'g': g_all, 'p': P}
        opts = {'ipopt.print_level': 0, 'ipopt.max_iter': 150,
                'ipopt.tol': 1e-4, 'print_time': 0}
        self.solver = ca.nlpsol('solver', 'ipopt', nlp, opts)
        self.nx, self.nu = nx, nu

    def reset(self):
        self._prev_W = np.tile(_hover_wrench_trim(self.model), (self.N, 1))

    def compute(self, state, ref_trajectory, t_current, dt):
        N, nx, nu = self.N, self.nx, self.nu
        model = self.model

        ref_seq = np.zeros(nx + nx*(N+1))
        ref_seq[:nx] = state
        for k in range(N+1):
            t_k = t_current + k*self.dt
            pos_ref, yaw_ref, airspeed_ref = ref_trajectory.at(t_k)
            if airspeed_ref < 1e-3:
                ref_state = model.hover_state(position=pos_ref, yaw=yaw_ref)
            else:
                ref_state = model.level_state(position=pos_ref, airspeed=airspeed_ref, yaw=yaw_ref)
            ref_seq[nx+k*nx: nx+(k+1)*nx] = ref_state

        x_init = np.zeros((nx, N+1))
        x_init[:, 0] = state
        w_init = np.vstack([self._prev_W[1:], self._prev_W[-1:]])
        s = state.copy()
        for k in range(N):
            u_k = allocate(model, w_init[k], s[7:10])
            s = model.step(s, u_k, t_current + k*self.dt, self.dt)
            x_init[:, k+1] = s

        opt_init = np.concatenate([x_init.flatten('F'), w_init.flatten()])

        lbg = np.zeros(nx*(N+1)); ubg = np.zeros(nx*(N+1))
        lbx = np.full(nx*(N+1) + nu*N, -1e9)
        ubx = np.full(nx*(N+1) + nu*N, 1e9)
        for k in range(N):
            off = nx*(N+1) + k*nu
            lbx[off:off+nu] = self.wrench_min
            ubx[off:off+nu] = self.wrench_max

        try:
            sol = self.solver(x0=opt_init, lbx=lbx, ubx=ubx, lbg=lbg, ubg=ubg, p=ref_seq)
            opt_val = np.array(sol['x']).flatten()
            w_opt = opt_val[nx*(N+1):].reshape(N, nu)
            self._prev_W = w_opt
            return w_opt[0]
        except Exception:
            return self._prev_W[0]


# =====================================================================
# MPPI Controller
# =====================================================================

def _batched_allocate(model, wrench, v_body):
    """Vectorized control_allocation.allocate() over K samples.
    wrench: (K,4), v_body: (K,3). Returns u: (K,4)."""
    Fx, Mx, My, Mz = wrench[:, 0], wrench[:, 1], wrench[:, 2], wrench[:, 3]
    T_r = np.clip(0.5*Fx + Mz/(2.0*model.lx), model.thrust_min, model.thrust_max)
    T_l = np.clip(0.5*Fx - Mz/(2.0*model.lx), model.thrust_min, model.thrust_max)
    thrust_total = T_r + T_l

    vi = np.sqrt(np.maximum(2.0*np.maximum(thrust_total, 0.0)/(model.rho*model.prop_area), 0.0)) \
         * model.slipstream_factor
    v_air = v_body.copy()
    v_air[:, 0] += vi
    V = np.linalg.norm(v_air, axis=1)
    alpha = np.arctan2(v_air[:, 2], v_air[:, 0])
    qS = 0.5*model.rho*V*V*model.S

    safe = qS > 1e-9
    qS_safe = np.where(safe, qS, 1.0)
    delta_sum = np.where(safe, (My/(qS_safe*model.c) - model.Cm0 - model.Cm_alpha*alpha)/model.Cm_delta, 0.0)
    delta_diff = np.where(safe, Mx/(qS_safe*model.b*model.Cl_delta), 0.0)
    d_r = np.clip(0.5*(delta_sum+delta_diff), model.elevon_min, model.elevon_max)
    d_l = np.clip(0.5*(delta_sum-delta_diff), model.elevon_min, model.elevon_max)

    return np.stack([T_r, T_l, d_r, d_l], axis=1)


def _batched_dynamics(model, states, u):
    """Vectorized VTOLModel.dynamics() over K samples.
    states: (K,13), u: (K,4). Returns sdot: (K,13)."""
    K = states.shape[0]
    q = states[:, 3:7]
    q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    v_body = states[:, 7:10]
    omega = states[:, 10:13]

    T_r, T_l, d_r, d_l = u[:, 0], u[:, 1], u[:, 2], u[:, 3]
    thrust_total = T_r + T_l

    w_, x_, y_, z_ = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R = np.zeros((K, 3, 3))
    R[:, 0, 0] = 1-2*(y_*y_+z_*z_); R[:, 0, 1] = 2*(x_*y_-w_*z_); R[:, 0, 2] = 2*(x_*z_+w_*y_)
    R[:, 1, 0] = 2*(x_*y_+w_*z_);   R[:, 1, 1] = 1-2*(x_*x_+z_*z_); R[:, 1, 2] = 2*(y_*z_-w_*x_)
    R[:, 2, 0] = 2*(x_*z_-w_*y_);   R[:, 2, 1] = 2*(y_*z_+w_*x_);   R[:, 2, 2] = 1-2*(x_*x_+y_*y_)

    F_gravity = np.einsum('kji,j->ki', R, np.array([0., 0., model.m*model.g]))
    F_thrust = np.zeros((K, 3)); F_thrust[:, 0] = thrust_total

    vi = np.sqrt(np.maximum(2.0*np.maximum(thrust_total, 0.0)/(model.rho*model.prop_area), 0.0)) \
         * model.slipstream_factor
    v_air = v_body.copy(); v_air[:, 0] += vi
    V = np.linalg.norm(v_air, axis=1)
    valid = V > 1e-6
    V_safe = np.maximum(V, 1e-9)
    alpha = np.where(valid, np.arctan2(v_air[:, 2], np.where(v_air[:, 0] == 0, 1e-9, v_air[:, 0])), 0.0)
    beta = np.where(valid, np.arcsin(np.clip(v_air[:, 1]/V_safe, -1., 1.)), 0.0)
    qS = np.where(valid, 0.5*model.rho*V*V*model.S, 0.0)

    delta_sum = d_l + d_r
    delta_diff = d_r - d_l
    stall_w = 1.0/(1.0+np.exp(-model.blend_rate*(np.abs(alpha)-model.alpha_stall)))
    CL_lin = model.CL0 + model.CL_alpha*alpha + model.CL_delta*delta_sum
    CL_plate = 2.0*np.sin(alpha)*np.cos(alpha)
    CL = (1-stall_w)*CL_lin + stall_w*CL_plate
    CD_lin = model.CD0 + model.CD_k*CL*CL
    CD_plate = 2.0*np.sin(alpha)**2
    CD = (1-stall_w)*CD_lin + stall_w*CD_plate
    CY = model.CY_beta*beta
    Cm = model.Cm0 + model.Cm_alpha*alpha + model.Cm_delta*delta_sum
    Cl = model.Cl_delta*delta_diff
    Cn = model.Cn_beta*beta

    ca_, sa_ = np.cos(alpha), np.sin(alpha)
    F_aero = np.zeros((K, 3))
    F_aero[:, 0] = qS*(-CD*ca_ + CL*sa_)
    F_aero[:, 1] = qS*CY
    F_aero[:, 2] = qS*(-CD*sa_ - CL*ca_)
    M_aero = np.zeros((K, 3))
    M_aero[:, 0] = qS*model.b*Cl
    M_aero[:, 1] = qS*model.c*Cm
    M_aero[:, 2] = qS*model.b*Cn

    M_thrust = np.zeros((K, 3)); M_thrust[:, 2] = (T_r - T_l)*model.lx

    F_total = F_aero + F_gravity + F_thrust
    M_total = M_aero + M_thrust

    pos_dot = np.einsum('kij,kj->ki', R, v_body)

    T_mat = np.zeros((K, 4, 3))
    T_mat[:, 0, 0] = -x_; T_mat[:, 0, 1] = -y_; T_mat[:, 0, 2] = -z_
    T_mat[:, 1, 0] = w_;  T_mat[:, 1, 1] = -z_; T_mat[:, 1, 2] = y_
    T_mat[:, 2, 0] = z_;  T_mat[:, 2, 1] = w_;  T_mat[:, 2, 2] = -x_
    T_mat[:, 3, 0] = -y_; T_mat[:, 3, 1] = x_;  T_mat[:, 3, 2] = w_
    q_dot = 0.5 * np.einsum('kij,kj->ki', T_mat, omega)

    cross_ov = np.cross(omega, v_body)
    v_dot = -cross_ov + F_total/model.m

    Jw = omega @ model.J.T
    cross_wJw = np.cross(omega, Jw)
    omega_dot = (M_total - cross_wJw) @ model.J_inv.T

    return np.concatenate([pos_dot, q_dot, v_dot, omega_dot], axis=1)


def _batched_step(model, states, wrench, dt):
    """wrench (K,4) -> allocate -> Euler-integrate -> renormalize quaternions,
    vectorized over K samples (matches control_allocation.allocate + a
    single Euler step of model.dynamics; MPPI uses Euler, not RK4, for
    rollout speed, matching the USV project's MPPI precedent)."""
    v_body = states[:, 7:10]
    u = _batched_allocate(model, wrench, v_body)
    sdot = _batched_dynamics(model, states, u)
    new_states = states + dt*sdot
    q = new_states[:, 3:7]
    norm = np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    q = q / norm
    flip = q[:, 0] < 0.0
    q[flip] *= -1.0
    new_states[:, 3:7] = q
    return new_states


class MPPIController:
    """Model Predictive Path Integral control (Williams et al., 2016),
    sampling directly in wrench space and rolling out the nonlinear
    dynamics via _batched_step (no linearization)."""

    def __init__(self, vtol_model, horizon=20, dt=0.05, K=400, lam=1.0, sigma=None):
        self.model = vtol_model
        self.N = horizon
        self.dt = dt
        self.K = K
        self.lam = lam

        if sigma is None:
            sigma = np.array([6.0, 0.15, 0.15, 0.15])
        self.sigma = sigma

        self.q_pos = 6.0
        self.q_att = 4.0
        self.q_rate = 0.5   # body-rate penalty, prevents unchecked spin-up
        # Linear-velocity penalty. Without it, position and attitude error can
        # both be near zero while the vehicle coasts through the setpoint, so
        # drift costs almost nothing and station-keeping error stays ~0.45 m.
        # Penalizing deviation from the reference velocity damps that directly
        # (~0.45 m -> ~0.04 m RMSE on hover hold).
        self.q_vel = 2.0
        self.r_ctrl = 0.002

        # Fx floor well above zero: unlike a pure force channel, Fx=0 here
        # removes elevon authority entirely (no propwash), so a sampled or
        # drifted zero-thrust rollout can tumble with no way back.
        self.wrench_min = np.array([0.4*vtol_model.m*vtol_model.g, -3.0, -3.0, -3.0])
        self.wrench_max = np.array([2*vtol_model.thrust_max, 3.0, 3.0, 3.0])

        self.U = np.tile(_hover_wrench_trim(vtol_model), (horizon, 1))

    def reset(self):
        self.U = np.tile(_hover_wrench_trim(self.model), (self.N, 1))

    def _rollout_cost(self, state0, wrenches, ref_trajectory, t0):
        model = self.model
        K, N, dt = self.K, self.N, self.dt
        states = np.tile(state0, (K, 1))
        cost = np.zeros(K)

        for n in range(N):
            t_n = t0 + n*dt
            pos_ref, yaw_ref, airspeed_ref = ref_trajectory.at(t_n)
            if airspeed_ref < 1e-3:
                q_ref = model.hover_state(yaw=yaw_ref)[3:7]
                v_ref_body = np.zeros(3)
            else:
                q_ref = model.level_state(yaw=yaw_ref)[3:7]
                v_ref_body = np.array([airspeed_ref, 0.0, 0.0])

            e_pos = states[:, 0:3] - pos_ref
            cost += self.q_pos * np.sum(e_pos**2, axis=1)

            dot = np.abs(states[:, 3:7] @ q_ref)
            att_err = 2.0*np.arccos(np.clip(dot, -1.0, 1.0))
            cost += self.q_att * att_err**2
            cost += self.q_rate * np.sum(states[:, 10:13]**2, axis=1)
            cost += self.q_vel * np.sum((states[:, 7:10] - v_ref_body)**2, axis=1)

            wn = wrenches[:, n, :]
            cost += self.r_ctrl * np.sum(wn**2, axis=1)

            states = _batched_step(model, states, wn, dt)

        pos_ref, yaw_ref, airspeed_ref = ref_trajectory.at(t0 + N*dt)
        if airspeed_ref < 1e-3:
            q_ref = model.hover_state(yaw=yaw_ref)[3:7]
            v_ref_body = np.zeros(3)
        else:
            q_ref = model.level_state(yaw=yaw_ref)[3:7]
            v_ref_body = np.array([airspeed_ref, 0.0, 0.0])
        e_pos = states[:, 0:3] - pos_ref
        dot = np.abs(states[:, 3:7] @ q_ref)
        att_err = 2.0*np.arccos(np.clip(dot, -1.0, 1.0))
        e_vel = states[:, 7:10] - v_ref_body
        cost += 10.0*(self.q_pos*np.sum(e_pos**2, axis=1) + self.q_att*att_err**2
                      + self.q_vel*np.sum(e_vel**2, axis=1))

        return cost

    def compute(self, state, ref_trajectory, t_current, dt):
        K, N = self.K, self.N
        eps = np.random.randn(K, N, 4) * self.sigma[np.newaxis, np.newaxis, :]
        wrenches = np.clip(self.U[np.newaxis, :, :] + eps, self.wrench_min, self.wrench_max)

        S = self._rollout_cost(state.copy(), wrenches, ref_trajectory, t_current)

        beta = S.min()
        w = np.exp(-(S-beta)/self.lam)
        w /= (w.sum() + 1e-12)

        delta_U = np.einsum('k,knj->nj', w, eps)
        self.U = np.clip(self.U + delta_U, self.wrench_min, self.wrench_max)

        action = self.U[0].copy()
        self.U[:-1] = self.U[1:]
        self.U[-1] = self.U[-2]

        return action
