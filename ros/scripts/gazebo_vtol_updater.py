#!/usr/bin/env python3
"""
Node: gazebo_vtol_updater

Mirrors the Python-simulated state into Gazebo for 3D visualization.
Gazebo is visual-only: it never feeds back into the control loop.

Subscribes:   /vtol/odom (nav_msgs/Odometry, ENU)
Uses service: /gazebo/set_model_state
"""

import rospy
from gazebo_msgs.msg import ModelState
from gazebo_msgs.srv import SetModelState
from nav_msgs.msg import Odometry


class GazeboVTOLUpdater(object):

    def __init__(self):
        rospy.init_node('gazebo_vtol_updater', anonymous=False)

        self.model_name = rospy.get_param('~model_name', 'vtol')

        rospy.loginfo('Waiting for /gazebo/set_model_state ...')
        rospy.wait_for_service('/gazebo/set_model_state', timeout=60.0)
        self.set_state = rospy.ServiceProxy('/gazebo/set_model_state', SetModelState)
        rospy.loginfo('Gazebo service ready - VTOL updater active')

        rospy.Subscriber('/vtol/odom', Odometry, self._odom_cb, queue_size=5)

    def _odom_cb(self, msg):
        state = ModelState()
        state.model_name = self.model_name
        state.reference_frame = 'world'
        state.pose = msg.pose.pose
        state.twist = msg.twist.twist
        try:
            self.set_state(state)
        except rospy.ServiceException as exc:
            rospy.logwarn_throttle(5.0, 'set_model_state failed: %s', str(exc))

    def run(self):
        rospy.spin()


if __name__ == '__main__':
    try:
        GazeboVTOLUpdater().run()
    except rospy.ROSInterruptException:
        pass
