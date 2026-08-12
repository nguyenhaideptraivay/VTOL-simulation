#!/usr/bin/env python3
"""
Node: vtol_state_publisher

Owns the VTOLModel physics. Integrates one RK4 step per tick using the most
recent actuator command, and publishes the state in ROS ENU convention.

Subscribes: /vtol/actuators (std_msgs/Float64MultiArray) [T_r,T_l,d_r,d_l]
Publishes:  /vtol/odom (nav_msgs/Odometry), /vtol/actual_path (nav_msgs/Path)
            TF: world -> base_link
"""

import os
import sys
import threading

import numpy as np
import rospy
import tf2_ros
from geometry_msgs.msg import Quaternion, TransformStamped, PoseStamped
from nav_msgs.msg import Odometry, Path
from std_msgs.msg import Float64MultiArray

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vtol_ros_bridge as bridge

sys.path.insert(0, bridge.repo_src_path())
from vtol_model import VTOLModel


class VTOLStatePublisher(object):

    def __init__(self):
        rospy.init_node('vtol_state_publisher', anonymous=False)

        self.dt = float(rospy.get_param('~dt', 0.02))
        self.frame = rospy.get_param('~frame_id', 'world')
        start_alt = float(rospy.get_param('~start_altitude', 5.0))
        start_yaw = float(rospy.get_param('~start_yaw', 0.0))
        # Starting offset from the hover setpoint. Non-zero values make the
        # vehicle visibly fly to the setpoint instead of sitting on it, which
        # is what makes the recorded video actually show the controller
        # working. This is the offset-recovery regime the controllers were
        # validated against.
        start_north = float(rospy.get_param('~start_north', 0.0))
        start_east = float(rospy.get_param('~start_east', 0.0))

        self.model = VTOLModel()
        # NED: altitude above ground is -z
        self.state = self.model.hover_state(
            position=np.array([start_north, start_east, -start_alt]),
            yaw=start_yaw)
        self.u = self.model.hover_control()
        self.t = 0.0
        self._lock = threading.Lock()

        self.pub_odom = rospy.Publisher('/vtol/odom', Odometry, queue_size=10)
        self.pub_path = rospy.Publisher('/vtol/actual_path', Path, queue_size=1,
                                        latch=True)
        rospy.Subscriber('/vtol/actuators', Float64MultiArray,
                         self._actuator_cb, queue_size=5)

        self.tf_broadcaster = tf2_ros.TransformBroadcaster()

        self.path = Path()
        self.path.header.frame_id = self.frame
        self._path_decim = 0

        self.timer = rospy.Timer(rospy.Duration(self.dt), self._update)
        rospy.loginfo('vtol_state_publisher started | dt=%.3f | start_alt=%.1f m',
                      self.dt, start_alt)

    def _actuator_cb(self, msg):
        if len(msg.data) >= 4:
            with self._lock:
                self.u = self.model.clip_control(np.array(msg.data[:4], dtype=float))

    def _update(self, _event):
        with self._lock:
            u = self.u.copy()
            state = self.state.copy()
            t = self.t

        new_state = self.model.step(state, u, t, self.dt)

        if not np.all(np.isfinite(new_state)):
            rospy.logwarn_throttle(
                2.0, 'Non-finite state from physics step - holding position, zeroing rates')
            new_state = state.copy()
            new_state[7:13] = 0.0

        with self._lock:
            self.state = new_state
            self.t = t + self.dt
            state_out = new_state.copy()

        self._publish(state_out)

    def _publish(self, state):
        now = rospy.Time.now()

        pos_enu = bridge.ned_pos_to_enu(state[0:3])
        q_ros = bridge.ned_quat_to_enu(self.model, state[3:7])
        v_flu = bridge.ned_vel_body_to_flu(state[7:10])
        w_flu = bridge.ned_omega_to_flu(state[10:13])

        odom = Odometry()
        odom.header.stamp = now
        odom.header.frame_id = self.frame
        odom.child_frame_id = 'base_link'
        odom.pose.pose.position.x = float(pos_enu[0])
        odom.pose.pose.position.y = float(pos_enu[1])
        odom.pose.pose.position.z = float(pos_enu[2])
        odom.pose.pose.orientation = Quaternion(*[float(v) for v in q_ros])
        odom.twist.twist.linear.x = float(v_flu[0])
        odom.twist.twist.linear.y = float(v_flu[1])
        odom.twist.twist.linear.z = float(v_flu[2])
        odom.twist.twist.angular.x = float(w_flu[0])
        odom.twist.twist.angular.y = float(w_flu[1])
        odom.twist.twist.angular.z = float(w_flu[2])
        self.pub_odom.publish(odom)

        tf_msg = TransformStamped()
        tf_msg.header.stamp = now
        tf_msg.header.frame_id = self.frame
        tf_msg.child_frame_id = 'base_link'
        tf_msg.transform.translation.x = float(pos_enu[0])
        tf_msg.transform.translation.y = float(pos_enu[1])
        tf_msg.transform.translation.z = float(pos_enu[2])
        tf_msg.transform.rotation = odom.pose.pose.orientation
        self.tf_broadcaster.sendTransform(tf_msg)

        # Trail, decimated to keep RViz responsive
        self._path_decim += 1
        if self._path_decim % 5 == 0:
            ps = PoseStamped()
            ps.header.stamp = now
            ps.header.frame_id = self.frame
            ps.pose = odom.pose.pose
            self.path.poses.append(ps)
            if len(self.path.poses) > 3000:
                self.path.poses.pop(0)
            self.path.header.stamp = now
            self.pub_path.publish(self.path)

    def run(self):
        rospy.spin()


if __name__ == '__main__':
    try:
        VTOLStatePublisher().run()
    except rospy.ROSInterruptException:
        pass
