#include "crane_x7/lstm_approximator.hpp"

#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>

namespace crane_x7 {

LSTMApproximator::LSTMApproximator(int input_dim, int hidden_dim,
                                   int output_dim)
    : input_dim_(input_dim),
      hidden_dim_(hidden_dim),
      output_dim_(output_dim),
      weights_loaded_(false),
      use_two_layer_fc_(false) {
  reset();
}

void LSTMApproximator::reset() {
  h0_ = VectorXd::Zero(hidden_dim_);
  c0_ = VectorXd::Zero(hidden_dim_);
  h1_ = VectorXd::Zero(hidden_dim_);
  c1_ = VectorXd::Zero(hidden_dim_);
}

bool LSTMApproximator::loadWeights(const std::string &filepath) {
  std::ifstream f(filepath, std::ios::binary);
  if (!f.is_open()) {
    std::cerr << "[LSTMApproximator] Failed to open weights file: " << filepath
              << "\n";
    return false;
  }

  int32_t num_tensors = 0;
  f.read(reinterpret_cast<char *>(&num_tensors), sizeof(int32_t));
  if (num_tensors != 10 && num_tensors != 12) {
    std::cerr << "[LSTMApproximator] Invalid tensor count in " << filepath
              << " (expected 10 or 12, got " << num_tensors << ")\n";
    return false;
  }

  auto read_matrix = [&f](MatrixXd &mat) -> bool {
    int32_t num_dims = 0;
    f.read(reinterpret_cast<char *>(&num_dims), sizeof(int32_t));
    if (num_dims != 2) return false;
    int32_t rows = 0;
    int32_t cols = 0;
    f.read(reinterpret_cast<char *>(&rows), sizeof(int32_t));
    f.read(reinterpret_cast<char *>(&cols), sizeof(int32_t));
    mat.resize(rows, cols);
    std::vector<float> buf(static_cast<size_t>(rows) * cols);
    f.read(reinterpret_cast<char *>(buf.data()),
           static_cast<std::streamsize>(buf.size() * sizeof(float)));
    for (int r = 0; r < rows; ++r) {
      for (int c = 0; c < cols; ++c) {
        mat(r, c) = static_cast<double>(buf[r * cols + c]);
      }
    }
    return true;
  };

  auto read_vector = [&f](VectorXd &vec) -> bool {
    int32_t num_dims = 0;
    f.read(reinterpret_cast<char *>(&num_dims), sizeof(int32_t));
    if (num_dims != 1) return false;
    int32_t size = 0;
    f.read(reinterpret_cast<char *>(&size), sizeof(int32_t));
    vec.resize(size);
    std::vector<float> buf(static_cast<size_t>(size));
    f.read(reinterpret_cast<char *>(buf.data()),
           static_cast<std::streamsize>(buf.size() * sizeof(float)));
    for (int i = 0; i < size; ++i) {
      vec(i) = static_cast<double>(buf[i]);
    }
    return true;
  };

  bool ok = true;
  ok &= read_matrix(W_ih_l0_);
  ok &= read_matrix(W_hh_l0_);
  ok &= read_vector(b_ih_l0_);
  ok &= read_vector(b_hh_l0_);

  ok &= read_matrix(W_ih_l1_);
  ok &= read_matrix(W_hh_l1_);
  ok &= read_vector(b_ih_l1_);
  ok &= read_vector(b_hh_l1_);

  if (num_tensors == 10) {
    use_two_layer_fc_ = false;
    ok &= read_matrix(W_fc1_);
    ok &= read_vector(b_fc1_);
    output_dim_ = static_cast<int>(W_fc1_.rows());
  } else {
    use_two_layer_fc_ = true;
    ok &= read_matrix(W_fc1_);
    ok &= read_vector(b_fc1_);
    ok &= read_matrix(W_fc2_);
    ok &= read_vector(b_fc2_);
    output_dim_ = static_cast<int>(W_fc2_.rows());
  }

  if (!ok) {
    std::cerr << "[LSTMApproximator] Error reading tensor shapes from "
              << filepath << "\n";
    return false;
  }

  input_dim_ = static_cast<int>(W_ih_l0_.cols());
  hidden_dim_ = static_cast<int>(W_hh_l0_.cols());
  reset();
  weights_loaded_ = true;
  std::cout << "[LSTMApproximator] Loaded weights from: " << filepath
            << " (in=" << input_dim_ << ", hidden=" << hidden_dim_
            << ", out=" << output_dim_ << ")\n";
  return true;
}

LSTMApproximator::VectorXd LSTMApproximator::step(const VectorXd &x_t) {
  if (!weights_loaded_) {
    return VectorXd::Zero(output_dim_);
  }

  const int H = hidden_dim_;

  const VectorXd gates0 =
      W_ih_l0_ * x_t + b_ih_l0_ + W_hh_l0_ * h0_ + b_hh_l0_;
  for (int i = 0; i < H; ++i) {
    const double i_t = sigmoid(gates0(i));
    const double f_t = sigmoid(gates0(H + i));
    const double g_t = std::tanh(gates0(2 * H + i));
    const double o_t = sigmoid(gates0(3 * H + i));
    c0_(i) = f_t * c0_(i) + i_t * g_t;
    h0_(i) = o_t * std::tanh(c0_(i));
  }

  const VectorXd gates1 =
      W_ih_l1_ * h0_ + b_ih_l1_ + W_hh_l1_ * h1_ + b_hh_l1_;
  for (int i = 0; i < H; ++i) {
    const double i_t = sigmoid(gates1(i));
    const double f_t = sigmoid(gates1(H + i));
    const double g_t = std::tanh(gates1(2 * H + i));
    const double o_t = sigmoid(gates1(3 * H + i));
    c1_(i) = f_t * c1_(i) + i_t * g_t;
    h1_(i) = o_t * std::tanh(c1_(i));
  }

  if (use_two_layer_fc_) {
    const VectorXd fc1_out = (W_fc1_ * h1_ + b_fc1_).array().tanh();
    return W_fc2_ * fc1_out + b_fc2_;
  }
  return W_fc1_ * h1_ + b_fc1_;
}

LSTMApproximator::VectorXd LSTMApproximator::stepSequence(
    const std::vector<VectorXd> &sequence, bool reset_state) {
  if (!weights_loaded_ || sequence.empty()) {
    return VectorXd::Zero(output_dim_);
  }
  if (reset_state) {
    reset();
  }
  VectorXd pred = VectorXd::Zero(output_dim_);
  for (const auto &state : sequence) {
    pred = step(state);
  }
  return pred;
}

}  // namespace crane_x7
