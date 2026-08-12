#!/usr/bin/env python3
"""
Node: video_recorder

Subscribes to a Gazebo camera image topic and writes an .mp4 with OpenCV.
(There is no ffmpeg binary on this machine; cv2.VideoWriter with the mp4v
fourcc is the working path.)

Subscribes: ~image_topic (default /chase/image_raw)
Params: ~output, ~fps, ~duration
"""

import os
import threading

import cv2
import rospy
from cv_bridge import CvBridge
from sensor_msgs.msg import Image


class VideoRecorder(object):

    def __init__(self):
        rospy.init_node('video_recorder', anonymous=False)

        self.topic = rospy.get_param('~image_topic', '/chase/image_raw')
        self.output = os.path.expanduser(
            rospy.get_param('~output', '/tmp/vtol_gazebo.mp4'))
        self.fps = float(rospy.get_param('~fps', 30.0))
        self.duration = float(rospy.get_param('~duration', 30.0))

        out_dir = os.path.dirname(self.output)
        if out_dir:
            try:
                os.makedirs(out_dir)
            except OSError:
                pass

        self.bridge = CvBridge()
        self.writer = None
        self.frames = 0
        self.t_first = None
        self._lock = threading.Lock()
        self._done = False

        rospy.Subscriber(self.topic, Image, self._image_cb, queue_size=10)
        rospy.on_shutdown(self._finish)
        rospy.loginfo('video_recorder: %s -> %s (%.0f s @ %.0f fps)',
                      self.topic, self.output, self.duration, self.fps)

    def _image_cb(self, msg):
        with self._lock:
            if self._done:
                return
            try:
                frame = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
            except Exception as exc:
                rospy.logwarn_throttle(5.0, 'cv_bridge failed: %s', str(exc))
                return

            if self.writer is None:
                h, w = frame.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                self.writer = cv2.VideoWriter(self.output, fourcc, self.fps, (w, h))
                if not self.writer.isOpened():
                    rospy.logerr('Could not open VideoWriter for %s', self.output)
                    self._done = True
                    return
                self.t_first = rospy.Time.now().to_sec()
                rospy.loginfo('Recording started: %dx%d', w, h)

            self.writer.write(frame)
            self.frames += 1

            if rospy.Time.now().to_sec() - self.t_first >= self.duration:
                rospy.loginfo('Recording duration reached')
                self._done = True
                self._close_writer()

    def _close_writer(self):
        if self.writer is not None:
            self.writer.release()
            self.writer = None
            rospy.loginfo('Wrote %d frames to %s', self.frames, self.output)

    def _finish(self):
        with self._lock:
            self._done = True
            self._close_writer()

    def run(self):
        rospy.spin()


if __name__ == '__main__':
    try:
        VideoRecorder().run()
    except rospy.ROSInterruptException:
        pass
