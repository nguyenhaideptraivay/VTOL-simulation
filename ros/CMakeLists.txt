cmake_minimum_required(VERSION 3.0.2)
project(vtol_sim)

find_package(catkin REQUIRED COMPONENTS
  gazebo_ros
  geometry_msgs
  nav_msgs
  rospy
  sensor_msgs
  std_msgs
  visualization_msgs
)

catkin_package()

include_directories(${catkin_INCLUDE_DIRS})

catkin_install_python(PROGRAMS
  scripts/vtol_state_publisher.py
  scripts/vtol_controller_node.py
  scripts/reference_publisher.py
  scripts/gazebo_vtol_updater.py
  scripts/comparison_publisher.py
  scripts/video_recorder.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(DIRECTORY launch urdf worlds rviz
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)
