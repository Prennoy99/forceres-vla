cmake_minimum_required(VERSION 3.16)
project(forceres_msgs)

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(std_msgs REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  msg/ObjectObservation.msg
  msg/ObjectStateEstimate.msg
  msg/ResidualAction.msg
  msg/VlaAction.msg
  DEPENDENCIES std_msgs
)
ament_export_dependencies(rosidl_default_runtime)
ament_package()
