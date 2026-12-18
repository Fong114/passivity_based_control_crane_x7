#pragma once

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

namespace crane_x7 {

class LSTMApproximator {
 public:
  using VectorXd = Eigen::VectorXd;
  using MatrixXd = Eigen::MatrixXd;

  LSTMApproximator(int input_dim = 4, int hidden_dim = 64, int output_dim = 4);

  bool loadWeights(const std::string &filepath);

  VectorXd step(const VectorXd &current_state);
  VectorXd stepSequence(const std::vector<VectorXd> &sequence,
                        bool reset_state = true);
  void reset();

  bool isLoaded() const { return weights_loaded_; }
  int inputDim() const { return input_dim_; }
  int outputDim() const { return output_dim_; }
  int hiddenDim() const { return hidden_dim_; }

 private:
  static inline double sigmoid(double x) {
    return 1.0 / (1.0 + std::exp(-std::clamp(x, -15.0, 15.0)));
  }

  int input_dim_{4};
  int hidden_dim_{64};
  int output_dim_{4};
  bool weights_loaded_{false};
  bool use_two_layer_fc_{false};

  VectorXd h0_;
  VectorXd c0_;
  VectorXd h1_;
  VectorXd c1_;

  MatrixXd W_ih_l0_;
  MatrixXd W_hh_l0_;
  VectorXd b_ih_l0_;
  VectorXd b_hh_l0_;
  MatrixXd W_ih_l1_;
  MatrixXd W_hh_l1_;
  VectorXd b_ih_l1_;
  VectorXd b_hh_l1_;

  MatrixXd W_fc1_;
  VectorXd b_fc1_;
  MatrixXd W_fc2_;
  VectorXd b_fc2_;
};

}  // namespace crane_x7
