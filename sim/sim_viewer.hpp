#pragma once

#include <Eigen/Dense>
#include <GLFW/glfw3.h>
#include <atomic>
#include <iostream>
#include <mujoco/mujoco.h>
#include <string>

namespace sim {

class MujocoViewer {
public:
  MujocoViewer(mjModel *model, mjData *data, bool headless,
               const std::string &title)
      : model_(model), data_(data), headless_(headless) {
    if (headless_) return;
    if (!glfwInit()) {
      std::cerr << "[WARN] glfwInit failed; running headless.\n";
      headless_ = true;
      return;
    }

    window_ = glfwCreateWindow(1280, 720, title.c_str(), nullptr, nullptr);
    if (!window_) {
      glfwTerminate();
      headless_ = true;
      return;
    }
    glfwMakeContextCurrent(window_);
    glfwSwapInterval(1);
    glfwSetWindowUserPointer(window_, this);
    glfwSetKeyCallback(window_, &MujocoViewer::onKey);
    glfwSetMouseButtonCallback(window_, &MujocoViewer::onMouseButton);
    glfwSetCursorPosCallback(window_, &MujocoViewer::onMouseMove);
    glfwSetScrollCallback(window_, &MujocoViewer::onScroll);

    mjv_defaultCamera(&cam_);
    mjv_defaultOption(&opt_);
    mjv_defaultScene(&scn_);
    mjr_defaultContext(&con_);
    mjv_makeScene(model_, &scn_, 2000);
    mjr_makeContext(model_, &con_, mjFONTSCALE_150);

    cam_.lookat[0] = 0.30;
    cam_.lookat[1] = 0.00;
    cam_.lookat[2] = 0.10;
    cam_.distance = 1.20;
    cam_.azimuth = 90.0;
    cam_.elevation = -45.0;
    initialized_ = true;
  }

  ~MujocoViewer() {
    if (!initialized_) return;
    mjv_freeScene(&scn_);
    mjr_freeContext(&con_);
    if (window_) glfwDestroyWindow(window_);
    glfwTerminate();
  }

  bool isHeadless() const { return headless_; }
  bool isPaused() const { return paused_.load(); }
  bool shouldClose() const {
    return !headless_ && initialized_ &&
           (should_close_.load() || glfwWindowShouldClose(window_));
  }
  bool consumeResetRequest() { return reset_requested_.exchange(false); }
  double simSpeed() const { return sim_speed_; }

  Eigen::Vector2d externalForce(double dt) {
    Eigen::Vector2d total = ext_force_ + drag_force_;
    if (pulse_remaining_ > 0.0) {
      pulse_remaining_ -= dt;
      total += Eigen::Vector2d(10.0, 10.0);
    }
    return total;
  }

  void clearForces() {
    ext_force_.setZero();
    drag_force_.setZero();
    pulse_remaining_ = 0.0;
  }

  void render(const Eigen::Vector2d &target_xy) {
    if (headless_ || !initialized_) return;
    mjv_updateScene(model_, data_, &opt_, nullptr, &cam_, mjCAT_ALL, &scn_);

    if (scn_.ngeom < scn_.maxgeom) {
      mjtNum size[3] = {0.015, 0.015, 0.015};
      mjtNum pos[3] = {target_xy(0), target_xy(1), 0.12};
      float rgba[4] = {0.1f, 0.85f, 1.0f, 0.85f};
      mjv_initGeom(scn_.geoms + scn_.ngeom++, mjGEOM_SPHERE, size, pos, nullptr,
                   rgba);
    }

    int w = 0, h = 0;
    glfwGetFramebufferSize(window_, &w, &h);
    mjrRect viewport{0, 0, w, h};
    mjr_render(viewport, &scn_, &con_);
    glfwSwapBuffers(window_);
    glfwPollEvents();
  }

private:
  static void onKey(GLFWwindow *win, int key, int, int act, int) {
    if (act != GLFW_PRESS && act != GLFW_REPEAT) return;
    auto *self = static_cast<MujocoViewer *>(glfwGetWindowUserPointer(win));
    switch (key) {
    case GLFW_KEY_ESCAPE:
      self->should_close_ = true;
      glfwSetWindowShouldClose(win, GLFW_TRUE);
      break;
    case GLFW_KEY_BACKSPACE:
      self->reset_requested_ = true;
      break;
    case GLFW_KEY_SPACE:
      self->paused_ = !self->paused_;
      break;
    case GLFW_KEY_1: self->sim_speed_ = 1.0; break;
    case GLFW_KEY_2: self->sim_speed_ = 2.0; break;
    case GLFW_KEY_3: self->sim_speed_ = 3.0; break;
    case GLFW_KEY_I: self->ext_force_(0) += 5.0; break;
    case GLFW_KEY_K: self->ext_force_(0) -= 5.0; break;
    case GLFW_KEY_J: self->ext_force_(1) += 5.0; break;
    case GLFW_KEY_L: self->ext_force_(1) -= 5.0; break;
    case GLFW_KEY_C: self->clearForces(); break;
    case GLFW_KEY_F: self->pulse_remaining_ = 0.5; break;
    default: break;
    }
  }

  static void onMouseButton(GLFWwindow *win, int, int act, int) {
    auto *self = static_cast<MujocoViewer *>(glfwGetWindowUserPointer(win));
    self->btn_l_ = glfwGetMouseButton(win, GLFW_MOUSE_BUTTON_LEFT) == GLFW_PRESS;
    self->btn_m_ = glfwGetMouseButton(win, GLFW_MOUSE_BUTTON_MIDDLE) == GLFW_PRESS;
    self->btn_r_ = glfwGetMouseButton(win, GLFW_MOUSE_BUTTON_RIGHT) == GLFW_PRESS;
    glfwGetCursorPos(win, &self->last_x_, &self->last_y_);
    if (act == GLFW_RELEASE) self->drag_force_.setZero();
  }

  static void onMouseMove(GLFWwindow *win, double xpos, double ypos) {
    auto *self = static_cast<MujocoViewer *>(glfwGetWindowUserPointer(win));
    if (!self->btn_l_ && !self->btn_m_ && !self->btn_r_) return;
    const double dx = xpos - self->last_x_;
    const double dy = ypos - self->last_y_;
    self->last_x_ = xpos;
    self->last_y_ = ypos;

    const bool ctrl = glfwGetKey(win, GLFW_KEY_LEFT_CONTROL) == GLFW_PRESS ||
                      glfwGetKey(win, GLFW_KEY_RIGHT_CONTROL) == GLFW_PRESS;
    if (ctrl && self->btn_l_) {
      self->drag_force_ = Eigen::Vector2d(-dy * 0.25, dx * 0.25);
      const double norm = self->drag_force_.norm();
      if (norm > 25.0) self->drag_force_ *= (25.0 / norm);
      return;
    }

    int w = 1, h = 1;
    glfwGetWindowSize(win, &w, &h);
    const bool shift = glfwGetKey(win, GLFW_KEY_LEFT_SHIFT) == GLFW_PRESS ||
                       glfwGetKey(win, GLFW_KEY_RIGHT_SHIFT) == GLFW_PRESS;
    mjtMouse action = self->btn_r_ ? (shift ? mjMOUSE_MOVE_H : mjMOUSE_MOVE_V)
                                   : (self->btn_l_ && shift ? mjMOUSE_MOVE_H
                                      : (self->btn_l_ ? mjMOUSE_ROTATE_V
                                                      : mjMOUSE_ZOOM));
    mjv_moveCamera(self->model_, action, dx / h, dy / h, &self->scn_,
                   &self->cam_);
  }

  static void onScroll(GLFWwindow *win, double, double dy) {
    auto *self = static_cast<MujocoViewer *>(glfwGetWindowUserPointer(win));
    mjv_moveCamera(self->model_, mjMOUSE_ZOOM, 0.0, -0.05 * dy, &self->scn_,
                   &self->cam_);
  }

  mjModel *model_{nullptr};
  mjData *data_{nullptr};
  bool headless_{true};
  bool initialized_{false};
  GLFWwindow *window_{nullptr};
  mjvCamera cam_{};
  mjvOption opt_{};
  mjvScene scn_{};
  mjrContext con_{};

  std::atomic<bool> paused_{false};
  std::atomic<bool> should_close_{false};
  std::atomic<bool> reset_requested_{false};
  double sim_speed_{1.0};
  double pulse_remaining_{0.0};
  Eigen::Vector2d ext_force_{Eigen::Vector2d::Zero()};
  Eigen::Vector2d drag_force_{Eigen::Vector2d::Zero()};
  bool btn_l_{false}, btn_m_{false}, btn_r_{false};
  double last_x_{0.0}, last_y_{0.0};
};

} // namespace sim

