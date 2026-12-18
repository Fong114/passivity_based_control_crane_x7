cmake_minimum_required(VERSION 3.8)
project(crane_x7_adaptive_energy_ros2)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -O3 -Wno-dangling-reference -Wno-array-bounds)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(EXISTS "/opt/openrobots")
  list(PREPEND CMAKE_PREFIX_PATH "/opt/openrobots")
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(pinocchio REQUIRED)

set(REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/..")

add_library(adaptive_energy_core STATIC
  ${REPO_ROOT}/src/controller/adaptive_energy_controller.cpp
  ${REPO_ROOT}/src/controller/lstm_approximator.cpp
  ${REPO_ROOT}/src/robot/robot_model.cpp
)

target_include_directories(adaptive_energy_core
  PUBLIC
    ${REPO_ROOT}/include
)
if(EXISTS "/opt/openrobots/include")
  target_include_directories(adaptive_energy_core PUBLIC "/opt/openrobots/include")
endif()

target_link_libraries(adaptive_energy_core
  PUBLIC
    Eigen3::Eigen
    pinocchio::pinocchio
)

set_target_properties(adaptive_energy_core PROPERTIES
  POSITION_INDEPENDENT_CODE ON
)

function(add_crane_x7_node target_name source_file)
  add_executable(${target_name} ${source_file})
  ament_target_dependencies(${target_name}
    rclcpp
    sensor_msgs
    std_msgs
    geometry_msgs
  )
  target_link_libraries(${target_name} adaptive_energy_core)
  if(EXISTS "/opt/openrobots/lib")
    set_target_properties(${target_name} PROPERTIES
      BUILD_RPATH "/opt/openrobots/lib"
      INSTALL_RPATH "/opt/openrobots/lib"
    )
  endif()
endfunction()

add_crane_x7_node(energy_based_controller src/energy_based_controller.cpp)
add_crane_x7_node(varying_admittance_controller src/varying_admittance_controller.cpp)

install(TARGETS
  energy_based_controller
  varying_admittance_controller
  DESTINATION lib/${PROJECT_NAME}
)

install(PROGRAMS
  nodes/test_robot_comm.py
  DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY
  launch
  config
  DESTINATION share/${PROJECT_NAME}
)

install(FILES
  ${REPO_ROOT}/config/crane_x7_adaptive_energy.urdf
  DESTINATION share/${PROJECT_NAME}/config
)

ament_package()
