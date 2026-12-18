#pragma once

#include <Eigen/Dense>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <deque>
#include <mutex>
#include <thread>
#include <vector>

#include "crane_x7/lstm_approximator.hpp"
#include "crane_x7/planar_2link.hpp"

namespace crane_x7 {

struct LstmPredictionSnapshot {
  Eigen::Vector2d pos{Eigen::Vector2d::Zero()};
  Eigen::Vector2d vel{Eigen::Vector2d::Zero()};
  std::chrono::steady_clock::time_point timestamp{};
  uint64_t sequence_id{0};
  double elapsed_us{0.0};
  bool valid{false};
};

class AsyncLstm {
 public:
  AsyncLstm() = default;
  ~AsyncLstm() { stop(); }

  void setModel(LSTMApproximator *model) {
    model_ = model;
    loaded_.store(model_ != nullptr && model_->isLoaded(),
                  std::memory_order_release);
  }

  bool loaded() const { return loaded_.load(std::memory_order_acquire); }

  void start() {
    if (!loaded()) {
      return;
    }
    stop_.store(false, std::memory_order_release);
    if (worker_.joinable()) {
      worker_.join();
    }
    worker_ = std::thread(&AsyncLstm::workerLoop, this);
  }

  void stop() {
    stop_.store(true, std::memory_order_release);
    if (worker_.joinable()) {
      worker_.join();
    }
  }

  bool latest(LstmPredictionSnapshot &snapshot) {
    std::lock_guard<std::mutex> lock(pred_mutex_);
    if (!pred_.valid) {
      return false;
    }
    const auto now = std::chrono::steady_clock::now();
    const double stale_ms =
        std::chrono::duration<double, std::milli>(now - pred_.timestamp).count();
    if (stale_ms > 25.0) {
      stale_drop_count_.fetch_add(1, std::memory_order_relaxed);
      pred_.valid = false;
      return false;
    }
    snapshot = pred_;
    return true;
  }

  uint64_t staleCount() const {
    return stale_drop_count_.load(std::memory_order_relaxed);
  }

  void setSample(const Eigen::Vector2d &q, const Eigen::Vector2d &dq) {
    std::lock_guard<std::mutex> lock(sample_mutex_);
    q_ = q;
    dq_ = dq;

    const Eigen::Vector2d pose = Planar2LinkKinematics::fk(q(0), q(1));
    const Eigen::Matrix2d J = Planar2LinkKinematics::jacobian(q(0), q(1));
    const Eigen::Vector2d vel = J * dq;

    Eigen::VectorXd state(4);
    state << pose(0), pose(1), vel(0), vel(1);
    state_hist_.push_back(state);
    while (state_hist_.size() > kSeqLen) {
      state_hist_.pop_front();
    }
  }

 private:
  void workerLoop() {
    while (!stop_.load(std::memory_order_acquire)) {
      if (!loaded() || model_ == nullptr) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        continue;
      }

      std::vector<Eigen::VectorXd> recent_states;
      Eigen::Vector2d pose = Eigen::Vector2d::Zero();
      {
        std::lock_guard<std::mutex> lock(sample_mutex_);
        if (state_hist_.empty()) {
          std::this_thread::sleep_for(std::chrono::milliseconds(1));
          continue;
        }
        recent_states.assign(state_hist_.begin(), state_hist_.end());
        pose = Planar2LinkKinematics::fk(q_(0), q_(1));
      }

      const auto t_start = std::chrono::high_resolution_clock::now();
      Eigen::VectorXd pred = Eigen::VectorXd::Zero(model_->outputDim());
      if (recent_states.size() >= 2) {
        pred = model_->stepSequence(recent_states, true);
      }
      const auto t_end = std::chrono::high_resolution_clock::now();
      const double elapsed_us =
          std::chrono::duration<double, std::micro>(t_end - t_start).count();

      LstmPredictionSnapshot snap;
      snap.valid = pred.size() >= 4;
      if (snap.valid) {
        snap.pos = pred.head(2);
        snap.vel = pred.tail(2);
      } else {
        snap.pos = pose;
        snap.vel = Eigen::Vector2d::Zero();
      }
      snap.sequence_id = ++seq_counter_;
      snap.timestamp = std::chrono::steady_clock::now();
      snap.elapsed_us = elapsed_us;

      {
        std::lock_guard<std::mutex> lock(pred_mutex_);
        pred_ = snap;
      }

      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  }

  static constexpr std::size_t kSeqLen{20};

  LSTMApproximator *model_{nullptr};
  std::thread worker_;
  std::atomic<bool> stop_{false};
  std::atomic<bool> loaded_{false};
  std::atomic<uint64_t> stale_drop_count_{0};
  uint64_t seq_counter_{0};

  std::mutex sample_mutex_;
  std::mutex pred_mutex_;
  Eigen::Vector2d q_{Eigen::Vector2d::Zero()};
  Eigen::Vector2d dq_{Eigen::Vector2d::Zero()};
  std::deque<Eigen::VectorXd> state_hist_;
  LstmPredictionSnapshot pred_;
};

}  // namespace crane_x7
