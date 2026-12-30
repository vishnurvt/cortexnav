cmake_minimum_required(VERSION 3.8)
project(mri_robot_bridge)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
endif()
if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)
find_package(action_msgs REQUIRED)
find_package(controller_manager_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(moveit_core REQUIRED)
find_package(moveit_msgs REQUIRED)
find_package(moveit_ros_planning REQUIRED)
find_package(moveit_ros_planning_interface REQUIRED)
find_package(mri_robot_msgs REQUIRED)
find_package(rcl_interfaces REQUIRED)
find_package(rclcpp REQUIRED)
find_package(random_numbers REQUIRED)
find_package(rclcpp_action REQUIRED)
find_package(rosgraph_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(shape_msgs REQUIRED)
find_package(srdfdom REQUIRED)
find_package(tf2_eigen REQUIRED)
find_package(tinyxml2_vendor REQUIRED)
find_package(TinyXML2 REQUIRED)
find_package(trajectory_msgs REQUIRED)
find_package(urdf REQUIRED)
find_package(visualization_msgs REQUIRED)

# Small library without ROS graph dependencies, so that it can be unit tested.
add_library(mri_robot_bridge_support STATIC
  src/backend_identity.cpp
  src/json_writer.cpp
)
target_include_directories(mri_robot_bridge_support PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)
target_link_libraries(mri_robot_bridge_support PUBLIC tinyxml2::tinyxml2)
set_target_properties(mri_robot_bridge_support PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_executable(bridge_node src/bridge_node.cpp)
target_include_directories(bridge_node PRIVATE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)
target_link_libraries(bridge_node mri_robot_bridge_support)
ament_target_dependencies(bridge_node
  action_msgs
  controller_manager_msgs
  geometry_msgs
  moveit_core
  moveit_msgs
  moveit_ros_planning
  moveit_ros_planning_interface
  mri_robot_msgs
  rcl_interfaces
  rclcpp
  rclcpp_action
  sensor_msgs
  shape_msgs
  tf2_eigen
  trajectory_msgs
  visualization_msgs
)

# Command-line survey of colliding link pairs, used to maintain the disabled-collision
# list of the semantic robot description.
add_executable(collision_pair_survey src/collision_pair_survey.cpp)
target_link_libraries(collision_pair_survey mri_robot_bridge_support)
ament_target_dependencies(collision_pair_survey moveit_core random_numbers srdfdom urdf)

# ROS time source of the stack: /clock from CLOCK_MONOTONIC_RAW.
add_executable(raw_clock_publisher src/raw_clock_publisher.cpp)
ament_target_dependencies(raw_clock_publisher rclcpp rosgraph_msgs)

install(TARGETS bridge_node collision_pair_survey raw_clock_publisher
  RUNTIME DESTINATION lib/${PROJECT_NAME})

ament_python_install_package(${PROJECT_NAME})
install(PROGRAMS scripts/http_adapter DESTINATION lib/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_bridge_support test/test_bridge_support.cpp)
  target_link_libraries(test_bridge_support mri_robot_bridge_support)
endif()

ament_package()
