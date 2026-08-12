#!/usr/bin/env python3
"""
Node: reference_publisher

Publishes the reference trajectory: the whole path once (latched, for RViz)
and the current setpoint continuously (for the controller).

Publishes: /vtol/reference (geometry_msgs/PoseStamped, ENU)
           /vtol/reference_path (nav_msgs/Path, ENU, latched)
"""

import os
import sys

import numpy as np
import rospy
from geometry_msgs.msg import PoseStamped, Quaternion
from nav_msgs.msg import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vtol_ros_bridge as bridge

sys.path.insert(0, bridge.repo_src_path())
from vtol_model import VTOLModel
from reference_trajectory import make_hover_hold


class ReferencePublisher(object):

    def __init__(self):
        rospy.init_node('reference_publisher', anonymous=False)

        self.dt = float(rospy.get_param('~dt', 0.02))
        self.frame = rospy.get_param('~frame_id', 'world')
        altitude = float(rospy.get_param('~altitude', 5.0))
        duration = float(rospy.get_param('~duration', 30.0))
        self.yaw = float(rospy.get_param('~yaw', 0.0))

        self.model = VTOLModel()
        self.traj = make_hover_hold(
            position=np.array([0.0, 0.0, -altitude]),
            yaw=self.yaw, duration=duration, dt=self.dt)

        self.pub_ref = rospy.Publisher('/vtol/reference', PoseStamped,
                                       queue_size=10)
        self.pub_path = rospy.Publisher('/vtol/reference_path', Path,
                                        queue_size=1, latch=True)

        self._publish_path()

        self.t0 = rospy.Time.now().to_sec()
        self.timer = rospy.Timer(rospy.Duration(self.dt), self._tick)
        rospy.loginfo('reference_publisher started | hover hold at %.1f m | %.1f s',
                      altitude, duration)

    def _ref_pose(self, pos_ned, yaw):
        q_ned = self.model.hover_state(yaw=yaw)[3:7]
        pos_enu = bridge.ned_pos_to_enu(pos_ned)
        q_ros = bridge.ned_quat_to_enu(self.model, q_ned)
        ps = PoseStamped()
        ps.header.frame_id = self.frame
        ps.pose.position.x = float(pos_enu[0])
        ps.pose.position.y = float(pos_enu[1])
        ps.pose.position.z = float(pos_enu[2])
        ps.pose.orientation = Quaternion(*[float(v) for v in q_ros])
        return ps

    def _publish_path(self):
        msg = Path()
        msg.header.frame_id = self.frame
        msg.header.stamp = rospy.Time.now()
        step = max(1, len(self.traj.t) // 500)
        for i in range(0, len(self.traj.t), step):
            ps = self._ref_pose(
                np.array([self.traj.x[i], self.traj.y[i], self.traj.z[i]]),
                float(self.traj.yaw[i]))
            ps.header.stamp = msg.header.stamp
            msg.poses.append(ps)
        self.pub_path.publish(msg)

    def _tick(self, _event):
        t = rospy.Time.now().to_sec() - self.t0
        t = min(max(t, 0.0), float(self.traj.t[-1]))
        pos_ned, yaw, _airspeed = self.traj.at(t)
        ps = self._ref_pose(pos_ned, yaw)
        ps.header.stamp = rospy.Time.now()
        self.pub_ref.publish(ps)

    def run(self):
        rospy.spin()


if __name__ == '__main__':
    try:
        ReferencePublisher().run()
    except rospy.ROSInterruptException:
        pass
