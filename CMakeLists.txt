cmake_minimum_required(VERSION 3.16)

project(adaptive_energy_control LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_PREFIX_PATH "/opt/openrobots" ${CMAKE_PREFIX_PATH})

find_package(Eigen3 REQUIRED)
find_package(pinocchio REQUIRED)
find_package(OpenGL REQUIRED)
find_package(glfw3 REQUIRED)

if(DEFINED ENV{MUJOCO_ROOT})
  set(MUJOCO_ROOT $ENV{MUJOCO_ROOT})
elseif(EXISTS "$ENV{HOME}/.mujoco/mujoco-3.4.0/include/mujoco/mujoco.h")
  set(MUJOCO_ROOT "$ENV{HOME}/.mujoco/mujoco-3.4.0")
elseif(EXISTS "/opt/mujoco/include/mujoco/mujoco.h")
  set(MUJOCO_ROOT "/opt/mujoco")
elseif(EXISTS "/usr/local/include/mujoco/mujoco.h")
  set(MUJOCO_ROOT "/usr/local")
else()
  set(MUJOCO_ROOT "$ENV{HOME}/.mujoco/mujoco-3.4.0"
      CACHE PATH "Path to MuJoCo installation root")
endif()

if(EXISTS "${MUJOCO_ROOT}/include/mujoco/mujoco.h")
  set(MUJOCO_INCLUDE_DIR "${MUJOCO_ROOT}/include")
  set(MUJOCO_LIB "${MUJOCO_ROOT}/lib/libmujoco.so")
else()
  message(FATAL_ERROR "MuJoCo not found at ${MUJOCO_ROOT}. Set -DMUJOCO_ROOT=<path>.")
endif()

add_library(adaptive_energy_core STATIC
  src/controller/adaptive_energy_controller.cpp
  src/controller/lstm_approximator.cpp
  src/robot/robot_model.cpp
)

target_include_directories(adaptive_energy_core
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(adaptive_energy_core
  PUBLIC
    Eigen3::Eigen
    pinocchio::pinocchio
)

add_executable(adaptive_energy_sim
  sim/main.cpp
  src/mujoco/mujoco_interface.cpp
)

target_include_directories(adaptive_energy_sim
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/sim
    ${MUJOCO_INCLUDE_DIR}
)

target_link_libraries(adaptive_energy_sim
  PRIVATE
    adaptive_energy_core
    ${MUJOCO_LIB}
    glfw
    OpenGL::GL
)

target_compile_options(adaptive_energy_sim PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(adaptive_energy_sim PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
)
