#pragma once

#include <map>
#include <span>
#include <string>
#include <vector>

#include "expr/scalar.hpp"
#include "rules/insert.hpp"
#include "tensor/tensor_sum.hpp"
#include "trace/form_runner.hpp"

namespace FunKit
{
  struct Theory;

  /**
   * @brief The propagators of a set of diagrams, as sums of tensors.
   *
   * A rule gives the two-point function Gamma = sum_k d_k tau_k. Its inverse is P = sum_j c_j tau_j in the same
   * tensors, the kept elements of the basis. The c_j are found once per rule, for symbols d_k and a general momentum,
   * and a propagator of a diagram is that with its own dressings and momentum put in.
   *
   * P is the inverse on what the kept elements span, Gamma P Gamma = Gamma. For a quark this is P Gamma = 1; for a
   * gluon with a transverse element only, P Gamma is the transverse projector.
   */
  class Propagators
  {
  public:
    /**
     * @brief Inverts the two-point functions of all propagators of the diagrams.
     * @param diagrams the diagrams
     * @param theory the theory of their rules
     * @param form runs FORM
     * @param pool the pool of the diagrams, which takes the c_j
     * @throws InputError if a two-point function has no inverse in the kept elements
     */
    Propagators(std::span<const InsertedDiagram> diagrams, const Theory &theory, const FormRunner &form,
                ScalarPool &pool);

    /**
     * @brief A propagator as a sum of tensors, with its labels as free labels.
     * @param propagator a propagator of one of the diagrams
     * @param momentum_names the names its momentum is written in
     * @param pool the pool given to the constructor, or a copy grown from it
     */
    TensorSum operator()(const PropagatorRef &propagator, const std::vector<std::string> &momentum_names,
                         ScalarPool &pool) const;

  private:
    /// Per rule and term j of it, c_j as a function of the momentum of the first leg and the symbols d$1, d$2, ...
    std::map<const Rule *, std::vector<TensorSum>> coefficients_;
  };
} // namespace FunKit
