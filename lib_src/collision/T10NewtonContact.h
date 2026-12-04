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
  virtual ~T10NewtonContact() = default;
  virtual bool IntersectionFree(const Eigen::MatrixXd& positions) const = 0;
  virtual double MaxStep(const Eigen::MatrixXd& from,
                         const Eigen::MatrixXd& to) const               = 0;
  virtual bool CollisionFree(const Eigen::MatrixXd& from,
                             const Eigen::MatrixXd& to) const           = 0;
  virtual Eigen::VectorXd Evaluate(const Eigen::MatrixXd& positions,
                                   std::vector<ContactEntry>* hessian,
                                   double* energy = nullptr) const      = 0;
};

}  // namespace tlfea::contact
