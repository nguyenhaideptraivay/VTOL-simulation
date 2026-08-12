#!/usr/bin/env python3
"""
Node: vtol_controller_node

Closes the loop: reads state and reference, runs the selected controller in
the simulation core's native NED frame, converts the resulting wrench to
actuator commands with control_allocation.allocate().

Subscribes: /vtol/odom (ENU), /vtol/reference (ENU)
Publishes:  /vtol/actuators [T_r,T_l,d_r,d_l], /vtol/active_algorithm
Param ~algorithm: pid | lqr | mpc | mppi
"""

import os
import sys
import threading

import numpy as np
import rospy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from std_msgs.msg import Float64MultiArray, String

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vtol_ros_bridge as bridge

sys.path.insert(0, bridge.repo_src_path())
from vtol_model import VTOLModel
from control_allocation import allocate
from controllers import (PIDController, LQRController, MPCController,
                         MPPIController)
from reference_trajectory import make_hover_hold


def enu_pos_to_ned(p):
    """Inverse of bridge.ned_pos_to_enu: (east,north,up) -> (north,east,down)."""
    return np.array([p[1], p[0], -p[2]])


class VTOLControllerNode(object):

    def __init__(self):
        rospy.init_node('vtol_controller_node', anonymous=False)

        self.algorithm = str(rospy.get_param('~algorithm', 'mppi')).lower()
        self.dt = float(rospy.get_param('~dt', 0.02))
        altitude = float(rospy.get_param('~altitude', 5.0))
        duration = float(rospy.get_param('~duration', 30.0))

        self.model = VTOLModel()
        # MPC/MPPI need a trajectory object, not just the latest setpoint.
        self.traj = make_hover_hold(
            position=np.array([0.0, 0.0, -altitude]), yaw=0.0,
            duration=duration, dt=self.dt)

        self.ctrl = self._build_controller(self.algorithm)
        self.ctrl.reset()
        self._uses_traj = 'ref_trajectory' in self.ctrl.compute.__code__.co_varnames[
            :self.ctrl.compute.__code__.co_argcount]

        self.state_ned = self.model.hover_state(
            position=np.array([0.0, 0.0, -altitude]))
        self.state_ok = False
        self.ref_pos_ned = np.array([0.0, 0.0, -altitude])
        self.ref_yaw = 0.0
        self.ref_airspeed = 0.0
        self.t_start = None
        self._lock = threading.Lock()

        rospy.Subscriber('/vtol/odom', Odometry, self._odom_cb, queue_size=5)
        rospy.Subscriber('/vtol/reference', PoseStamped, self._ref_cb, queue_size=5)

        self.pub_act = rospy.Publisher('/vtol/actuators', Float64MultiArray,
                                       queue_size=10)
        self.pub_alg = rospy.Publisher('/vtol/active_algorithm', String,
                                       queue_size=1, latch=True)
        self.pub_alg.publish(String(data=self.algorithm.upper()))

        self.timer = rospy.Timer(rospy.Duration(self.dt), self._control_loop)
        rospy.loginfo('vtol_controller_node ready | algorithm=%s | dt=%.3f',
                      self.algorithm.upper(), self.dt)

    def _build_controller(self, name):
        if name == 'pid':
            return PIDController(self.model)
        if name == 'lqr':
            return LQRController(self.model, cruise_airspeed=12.0)
        if name == 'mpc':
            rospy.loginfo('Building MPC (CasADi, horizon=15) ...')
            return MPCController(self.model, horizon=15, dt=0.05)
        if name == 'mppi':
            # Live loop runs in wall clock, so K trades accuracy for the
            # ability to hit the control period. Configurable via
            # ~mppi_samples; the offline comparison uses a far larger K.
            K = int(rospy.get_param('~mppi_samples', 600))
            rospy.loginfo('Building MPPI (K=%d, horizon=15) ...', K)
            return MPPIController(self.model, horizon=15, dt=0.05, K=K,
                                  lam=1.0,
                                  sigma=np.array([2.5, 0.09, 0.09, 0.09]))
        rospy.logwarn("Unknown algorithm '%s' - falling back to PID", name)
        return PIDController(self.model)

    def _odom_cb(self, msg):
        p = msg.pose.pose.position
        o = msg.pose.pose.orientation
        pos_ned = enu_pos_to_ned(np.array([p.x, p.y, p.z]))

        # ENU/FLU quaternion -> NED/FRD rotation -> NED quaternion.
        q_wxyz = np.array([o.w, o.x, o.y, o.z])
        R_enu = self.model.rotation_matrix(q_wxyz)
        R_ned = bridge.T_WORLD.T @ R_enu @ bridge.T_BODY

        t = msg.twist.twist
        # ned_vel_body_to_flu and ned_omega_to_flu are self-inverse (negate y,z);
        # calling them here converts FLU body-frame velocity to FRD body-frame velocity.
        v_body = bridge.ned_vel_body_to_flu(np.array([t.linear.x, t.linear.y,
                                                      t.linear.z]))
        omega = bridge.ned_omega_to_flu(np.array([t.angular.x, t.angular.y,
                                                  t.angular.z]))

        state = np.zeros(13)
        state[0:3] = pos_ned
        state[3:7] = self._quat_from_R_ned(R_ned)
        state[7:10] = v_body
        state[10:13] = omega

        with self._lock:
            self.state_ned = state
            self.state_ok = True
            if self.t_start is None:
                self.t_start = rospy.Time.now().to_sec()

    def _quat_from_R_ned(self, R):
        """NED rotation matrix -> model-order quaternion [w,x,y,z]."""
        q_xyzw = bridge._quat_from_rotation_matrix_xyzw(R)
        q = np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]])
        return self.model.normalize_quat(q)

    def _ref_cb(self, msg):
        p = msg.pose.position
        o = msg.pose.orientation
        pos_ned = enu_pos_to_ned(np.array([p.x, p.y, p.z]))

        # Extract yaw from reference orientation using the same ENU->NED conversion
        # as used in _odom_cb.
        q_wxyz = np.array([o.w, o.x, o.y, o.z])
        R_enu = self.model.rotation_matrix(q_wxyz)
        R_ned = bridge.T_WORLD.T @ R_enu @ bridge.T_BODY

        # Robustly extract yaw from NED rotation matrix. For a tailsitter with thrust
        # along body +x, the horizontal projection of body +x may be degenerate in hover
        # (when thrust axis is vertical). Fall back to body +z direction instead, which
        # stays horizontal and well-defined in all flight regimes.
        hx, hy = R_ned[0, 0], R_ned[1, 0]
        if np.hypot(hx, hy) > 1e-6:
            yaw = np.arctan2(hy, hx)
        else:
            # Hover: use body +z direction (points horizontally in hover).
            yaw = np.arctan2(R_ned[1, 2], R_ned[0, 2])

        with self._lock:
            self.ref_pos_ned = pos_ned
            self.ref_yaw = float(yaw)

    def _control_loop(self, _event):
        with self._lock:
            if not self.state_ok:
                return
            state = self.state_ned.copy()
            ref_pos = self.ref_pos_ned.copy()
            ref_yaw = self.ref_yaw
            ref_airspeed = self.ref_airspeed
            t_start = self.t_start

        t_sim = (rospy.Time.now().to_sec() - t_start) if t_start else 0.0

        try:
            if self._uses_traj:
                wrench = self.ctrl.compute(state, self.traj, t_sim, self.dt)
            else:
                wrench = self.ctrl.compute(state, ref_pos, ref_yaw,
                                           ref_airspeed, self.dt)
            u = allocate(self.model, wrench, state[7:10])
        except Exception as exc:                      # keep the node alive
            rospy.logwarn_throttle(5.0, 'Controller error: %s', str(exc))
            u = self.model.hover_control()

        if not np.all(np.isfinite(u)):
            rospy.logwarn_throttle(2.0, 'Non-finite actuator command - using hover trim')
            u = self.model.hover_control()

        msg = Float64MultiArray()
        msg.data = [float(v) for v in u]
        self.pub_act.publish(msg)

    def run(self):
        rospy.spin()


if __name__ == '__main__':
    try:
        VTOLControllerNode().run()
    except rospy.ROSInterruptException:
        pass
