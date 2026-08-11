"""
VTOL Tailsitter 6-DOF Dynamic Model (quaternion attitude)
Two-motor, two-elevon flying-wing configuration

State (13):
  eta = [x, y, z, qw, qx, qy, qz]   pose
  nu  = [u, v, w, p, q, r]          body-frame velocity and rate
    x, y, z : inertial position (m), NED (z down)
    q*      : unit quaternion, body -> inertial, scalar first
    u, v, w : body-frame linear velocity (m/s)
    p, q, r : body-frame angular velocity (rad/s)

Control (4):
  u = [T_r, T_l, d_r, d_l]
    T_r, T_l : right / left motor thrust (N)
    d_r, d_l : right / left elevon deflection (rad)

Parameters follow Table I of the manuscript. Aerodynamic coefficients are
PLACEHOLDER flat-plate estimates; replace with the XFLR5 fits used for
Fig. 3 before reporting results. See AERO_STATUS.

FRAME: NED, z DOWN. Gravity is +z in the inertial frame. Hover requires the
thrust axis (body +x) to point up, i.e. a +90 deg pitch from level.
"""

import numpy as np


class VTOLModel:
    def __init__(self):
        # --- Environment ---
        self.g   = 9.81       # m/s^2
        self.rho = 1.2251     # kg/m^3  (ISA sea level)

        # --- Mass & inertia (manuscript Table I) ---
        self.m   = 2.23       # kg
        self.Ixx = 0.16017    # kg·m^2  roll
        self.Iyy = 0.04085    # kg·m^2  pitch
        self.Izz = 0.19866    # kg·m^2  yaw
        self.Ixz = 0.00008    # kg·m^2  product of inertia

        # --- Geometry (manuscript Table I) ---
        self.b     = 1.2      # m   wingspan
        self.c     = 0.438    # m   mean chord
        self.S     = 0.478    # m^2 wing area
        self.lx    = 0.2      # m   motor lateral offset from CG (l_y)
        self.prop_radius = 0.2   # m
        # NOTE: Table I lists prop DIAMETER 0.2 m (radius 0.1 m). The MATLAB
        # used radius 0.2 m with a separate hardcoded disk area. Reconcile
        # and document before publishing.
        self.prop_area = np.pi * self.prop_radius**2   # m^2
        self.slipstream_factor = 1.0   # fraction of wing in propeller wash

        # --- Actuator limits (manuscript Sec. IV-B) ---
        self.thrust_min = 0.0
        self.thrust_max = 25.0                 # N   TODO: from motor data
        self.elevon_min = np.deg2rad(-15.0)
        self.elevon_max = np.deg2rad(+15.0)
        self.thrust_hover = self.m * self.g / 2.0   # per motor, level

        # --- Aerodynamic coefficients (PLACEHOLDER: flat-plate estimates) ---
        # Structure follows manuscript Eq. (11):
        #   CL = CL0 + CL_alpha*alpha + CL_delta*(dL+dR)
        #   Cm = Cm0 + Cm_alpha*alpha + Cm_delta*(dL+dR)
        #   Cl = Cl_delta*(dR-dL)
        self.CL0      = 0.0
        self.CL_alpha = 4.0      # 1/rad  lift-curve slope
        self.CL_delta = 0.30     # 1/rad  elevon lift effectiveness
        self.CD0      = 0.02     # parasitic drag
        self.CD_k     = 0.06     # induced drag factor: CD = CD0 + k*CL^2
        self.Cm0      = 0.0
        self.Cm_alpha = -0.35    # 1/rad  MUST be < 0 for static stability
        self.Cm_delta = -0.55    # 1/rad  elevon pitch effectiveness
        self.Cl_delta = 0.18     # 1/rad  differential elevon -> roll
        self.CY_beta  = -0.15    # 1/rad  side force from sideslip
        self.Cn_beta  = 0.05     # 1/rad  yaw stiffness

        # Post-stall blending
        self.alpha_stall = np.deg2rad(15.0)   # rad
        self.blend_rate  = 20.0               # sigmoid sharpness

        self.AERO_STATUS = ("PLACEHOLDER - replace CL_alpha, Cm_alpha, "
                            "Cm_delta, CD* with XFLR5 fits")

        # --- Environmental disturbance parameters ---
        self.wind_body   = np.zeros(3)   # steady wind in body frame (m/s)
        self.gust_amp    = 0.0           # sinusoidal gust force amplitude (N)
        self.gust_omega  = 0.8           # gust frequency (rad/s)

        # --- System matrices ---
        self._build_matrices()

    def _build_matrices(self):
        self.J = np.array([
            [self.Ixx, 0.0,     -self.Ixz],
            [0.0,      self.Iyy, 0.0     ],
            [-self.Ixz, 0.0,     self.Izz]
        ])
        self.J_inv = np.linalg.inv(self.J)

    # ------------------------------------------------------------------
    # Attitude
    # ------------------------------------------------------------------
    def normalize_quat(self, q):
        n = np.linalg.norm(q)
        if n < 1e-12:
            return np.array([1.0, 0.0, 0.0, 0.0])
        q = q / n
        return -q if q[0] < 0.0 else q

    def rotation_matrix(self, q):
        """Body-to-inertial rotation matrix from quaternion [w,x,y,z]."""
        w, x, y, z = q
        return np.array([
            [1 - 2*(y*y + z*z), 2*(x*y - w*z),     2*(x*z + w*y)    ],
            [2*(x*y + w*z),     1 - 2*(x*x + z*z), 2*(y*z - w*x)    ],
            [2*(x*z - w*y),     2*(y*z + w*x),     1 - 2*(x*x + y*y)]
        ])

    def quat_derivative(self, q, omega):
        """qdot = 0.5 T(q) omega, omega in body frame (manuscript Eq. 2)."""
        w, x, y, z = q
        T = np.array([
            [-x, -y, -z],
            [ w, -z,  y],
            [ z,  w, -x],
            [-y,  x,  w]
        ])
        return 0.5 * T @ omega

    # ------------------------------------------------------------------
    # Aerodynamics
    # ------------------------------------------------------------------
    def induced_velocity(self, thrust_total):
        """Momentum-theory induced velocity along the thrust axis (body +x)."""
        T = max(float(thrust_total), 0.0)
        if T <= 0.0:
            return 0.0
        return np.sqrt(2.0 * T / (self.rho * self.prop_area))

    def flow_state(self, v_body, thrust_total):
        """
        Local airflow seen by the wing.
        Returns (V, alpha, beta): airspeed, angle of attack, sideslip.

        The propeller induced velocity acts along body +x (the thrust axis),
        and the SAME airflow vector feeds both the dynamic pressure and the
        flow angles.
        """
        v = np.array(v_body, dtype=float) - self.wind_body
        vi = self.induced_velocity(thrust_total) * self.slipstream_factor
        v_air = v + np.array([vi, 0.0, 0.0])

        V = float(np.linalg.norm(v_air))
        if V < 1e-6:
            return 0.0, 0.0, 0.0
        alpha = np.arctan2(v_air[2], v_air[0])
        beta = np.arcsin(np.clip(v_air[1] / V, -1.0, 1.0))
        return V, alpha, beta

    def _stall_blend(self, alpha):
        """0 in attached flow, 1 when fully stalled. Symmetric in alpha."""
        return 1.0 / (1.0 + np.exp(-self.blend_rate *
                                   (abs(alpha) - self.alpha_stall)))

    def lift_coefficient(self, alpha, delta_sum):
        cl_lin = self.CL0 + self.CL_alpha*alpha + self.CL_delta*delta_sum
        cl_plate = 2.0 * np.sin(alpha) * np.cos(alpha)
        w = self._stall_blend(alpha)
        return (1.0 - w)*cl_lin + w*cl_plate

    def drag_coefficient(self, alpha, cl):
        cd_lin = self.CD0 + self.CD_k * cl*cl
        cd_plate = 2.0 * np.sin(alpha)**2
        w = self._stall_blend(alpha)
        return (1.0 - w)*cd_lin + w*cd_plate

    def pitch_moment_coefficient(self, alpha, delta_sum):
        return self.Cm0 + self.Cm_alpha*alpha + self.Cm_delta*delta_sum

    def aero_forces_moments(self, v_body, thrust_total, d_l, d_r):
        """
        Aerodynamic force and moment in the body frame.
        Returns (F_aero (3,), M_aero (3,)).
        """
        V, alpha, beta = self.flow_state(v_body, thrust_total)
        if V < 1e-6:
            return np.zeros(3), np.zeros(3)

        qS = 0.5 * self.rho * V*V * self.S     # dynamic pressure * area
        delta_sum = d_l + d_r
        delta_diff = d_r - d_l

        CL = self.lift_coefficient(alpha, delta_sum)
        CD = self.drag_coefficient(alpha, CL)
        CY = self.CY_beta * beta
        Cm = self.pitch_moment_coefficient(alpha, delta_sum)
        Cl = self.Cl_delta * delta_diff
        Cn = self.Cn_beta * beta

        ca, sa = np.cos(alpha), np.sin(alpha)
        F_aero = np.array([
            qS * (-CD*ca + CL*sa),
            qS * CY,
            qS * (-CD*sa - CL*ca)
        ])
        M_aero = np.array([
            qS * self.b * Cl,
            qS * self.c * Cm,
            qS * self.b * Cn
        ])
        return F_aero, M_aero

    def thruster_allocation(self, tau):
        """
        Convert a desired [Fx, My, Mz] to [T_r, T_l] where a pure thrust /
        yaw pair is realizable by the two motors:
            Fx = T_r + T_l
            Mz = (T_r - T_l) * lx
        (Pitch/roll come from the elevons, not the motors.)
        """
        Fx, Mz = tau[0], tau[2]
        T_r = 0.5*Fx + Mz/(2.0*self.lx)
        T_l = 0.5*Fx - Mz/(2.0*self.lx)
        return T_r, T_l

    def environmental_forces(self, q, t):
        """
        Body-frame disturbance force/moment. Steady wind is handled inside
        flow_state via self.wind_body; this adds a simple sinusoidal gust so
        that time-varying disturbances have a hook for the step() t argument.
        Returns (F_env (3,), M_env (3,)).
        """
        if self.gust_amp == 0.0:
            return np.zeros(3), np.zeros(3)
        a, w = self.gust_amp, self.gust_omega
        F_env = np.array([a*np.sin(w*t), a*np.cos(w*t + 1.2), 0.0])
        M_env = np.array([0.0, 0.0, a*0.3*np.sin(w*t + 2.4)])
        return F_env, M_env

    # ------------------------------------------------------------------
    def clip_control(self, u):
        """Enforce actuator limits (manuscript Sec. IV-B)."""
        u = np.array(u, dtype=float)
        u[0] = np.clip(u[0], self.thrust_min, self.thrust_max)
        u[1] = np.clip(u[1], self.thrust_min, self.thrust_max)
        u[2] = np.clip(u[2], self.elevon_min, self.elevon_max)
        u[3] = np.clip(u[3], self.elevon_min, self.elevon_max)
        return u

    def dynamics(self, state, u, t=0.0):
        """
        State derivative sdot = f(state, u, t).
        state = [x, y, z, qw, qx, qy, qz, u, v, w, p, q, r]
        Control is NOT clipped here; clip before calling.
        """
        q = self.normalize_quat(state[3:7])
        v_body = state[7:10]
        omega = state[10:13]

        T_r, T_l, d_r, d_l = u[0], u[1], u[2], u[3]
        thrust_total = T_r + T_l

        R = self.rotation_matrix(q)                       # body -> inertial

        F_gravity = R.T @ np.array([0.0, 0.0, self.m*self.g])   # NED, z down
        F_thrust = np.array([thrust_total, 0.0, 0.0])           # body +x
        F_aero, M_aero = self.aero_forces_moments(
            v_body, thrust_total, d_l, d_r)
        M_thrust = np.array([0.0, 0.0, (T_r - T_l)*self.lx])
        F_env, M_env = self.environmental_forces(q, t)

        F_total = F_aero + F_gravity + F_thrust + F_env
        M_total = M_aero + M_thrust + M_env

        eta_pos_dot = R @ v_body
        q_dot = self.quat_derivative(q, omega)
        v_dot = -np.cross(omega, v_body) + F_total / self.m
        omega_dot = self.J_inv @ (M_total - np.cross(omega, self.J @ omega))

        return np.concatenate([eta_pos_dot, q_dot, v_dot, omega_dot])

    def step(self, state, u, t, dt):
        """
        Integrate one step using RK4, with quaternion renormalization.
        state = [x, y, z, qw, qx, qy, qz, u, v, w, p, q, r]
        u     = [T_r, T_l, d_r, d_l]
        Returns new state.
        """
        def f(s):
            return self.dynamics(s, u, t)

        k1 = f(state)
        k2 = f(state + 0.5*dt*k1)
        k3 = f(state + 0.5*dt*k2)
        k4 = f(state +     dt*k3)
        s_new = state + (dt/6.0) * (k1 + 2*k2 + 2*k3 + k4)
        s_new[3:7] = self.normalize_quat(s_new[3:7])
        return s_new

    def linearize(self, state=None, u=None, eps=1e-6):
        """
        Return (A, B) of the CONTINUOUS dynamics, finite-differenced about
        the given operating point. Defaults to hover.
        A is 13x13, B is 13x4.

        NOTE: this uses the raw 13-state quaternion, so A has a redundant
        direction along the quaternion norm. For controller synthesis prefer
        the 12-dimensional error-state linearization in the iLQR module.
        """
        if state is None:
            state = self.hover_state()
        if u is None:
            u = self.hover_control()

        f0 = self.dynamics(state, u)
        n, p = 13, 4
        A = np.zeros((n, n))
        B = np.zeros((n, p))
        for i in range(n):
            sp = state.copy(); sp[i] += eps
            A[:, i] = (self.dynamics(sp, u) - f0) / eps
        for j in range(p):
            up = np.array(u, dtype=float); up[j] += eps
            B[:, j] = (self.dynamics(state, up) - f0) / eps
        return A, B

    # ------------------------------------------------------------------
    # Reference states
    # ------------------------------------------------------------------
    def hover_state(self, position=None, yaw=0.0):
        """Nose-up hover: thrust axis (body +x) opposes gravity (+90 pitch)."""
        if position is None:
            position = np.zeros(3)
        cp, sp = np.cos(np.pi/4), np.sin(np.pi/4)   # +90 deg pitch -> half-angle 45
        cy, sy = np.cos(yaw/2), np.sin(yaw/2)
        # Pitch about body y by +90, then yaw: q = q_yaw * q_pitch
        q_pitch = np.array([cp, 0.0, sp, 0.0])
        q_yaw = np.array([cy, 0.0, 0.0, sy])
        q = self._quat_mul(q_yaw, q_pitch)
        s = np.zeros(13)
        s[0:3] = position
        s[3:7] = self.normalize_quat(q)
        return s

    def level_state(self, position=None, airspeed=0.0, yaw=0.0):
        """Level forward flight: body x forward, wings level."""
        if position is None:
            position = np.zeros(3)
        cy, sy = np.cos(yaw/2), np.sin(yaw/2)
        s = np.zeros(13)
        s[0:3] = position
        s[3:7] = self.normalize_quat(np.array([cy, 0.0, 0.0, sy]))
        s[7] = airspeed
        return s

    def hover_control(self):
        """Trim control for hover: equal thrust, neutral elevons."""
        return np.array([self.thrust_hover, self.thrust_hover, 0.0, 0.0])

    @staticmethod
    def _quat_mul(q1, q2):
        w1, x1, y1, z1 = q1
        w2, x2, y2, z2 = q2
        return np.array([
            w1*w2 - x1*x2 - y1*y2 - z1*z2,
            w1*x2 + x1*w2 + y1*z2 - z1*y2,
            w1*y2 - x1*z2 + y1*w2 + z1*x2,
            w1*z2 + x1*y2 - y1*x2 + z1*w2
        ])
