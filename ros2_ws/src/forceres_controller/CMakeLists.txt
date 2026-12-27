cmake_minimum_required(VERSION 3.16)
project(forceres_controller)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
add_compile_options(-Wall -Wextra -Wpedantic)

find_package(ament_cmake REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(yaml-cpp REQUIRED)
find_library(ONNXRUNTIME onnxruntime REQUIRED HINTS /opt/onnxruntime/lib)
find_path(ONNXRUNTIME_INCLUDE onnxruntime_cxx_api.h REQUIRED HINTS /opt/onnxruntime/include
  PATH_SUFFIXES onnxruntime)

add_library(residual_core STATIC
  src/force_torque.cpp
  src/fusion_layer.cpp
  src/kinematics.cpp
  src/object_ekf.cpp
  src/residual_policy.cpp
)
target_include_directories(residual_core PUBLIC include)
target_include_directories(residual_core SYSTEM PUBLIC ${ONNXRUNTIME_INCLUDE})
target_link_libraries(residual_core PUBLIC Eigen3::Eigen yaml-cpp::yaml-cpp ${ONNXRUNTIME})

find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(forceres_msgs REQUIRED)
add_executable(residual_controller src/residual_controller.cpp)
target_link_libraries(residual_controller residual_core rclcpp::rclcpp
  ${sensor_msgs_TARGETS} ${geometry_msgs_TARGETS} ${forceres_msgs_TARGETS})
install(TARGETS residual_controller DESTINATION lib/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_parity test/test_parity.cpp)
  target_link_libraries(test_parity residual_core)
  get_filename_component(REPO_CONFIGS ${CMAKE_CURRENT_SOURCE_DIR}/../../../configs ABSOLUTE)
  target_compile_definitions(test_parity PRIVATE
    TEST_DATA="${CMAKE_CURRENT_SOURCE_DIR}/test/data" CONFIGS="${REPO_CONFIGS}")
endif()

ament_package()
