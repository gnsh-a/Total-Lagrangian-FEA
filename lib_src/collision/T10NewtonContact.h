#pragma once

#include <Eigen/Core>
#include <vector>

namespace tlfea::contact {

struct ContactEntry {
  int row, col;
  double value;
};

// Host-side input to the existing velocity Newton solver. Derivatives are
// with respect to FE positions in node-major xyz order. Each nonzero of the
// full symmetric position Hessian is returned once, without timestep scaling.
class T10NewtonContact {
 public:
  virtual ~T10NewtonContact()                                      = default;
  virtual Eigen::VectorXd Evaluate(const Eigen::MatrixXd& positions,
                                   std::vector<ContactEntry>* hessian,
                                   double* energy = nullptr) const = 0;
};

}  // namespace tlfea::contact
