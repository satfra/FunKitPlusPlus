#pragma once

#include <string>
#include <vector>

#include "expr/scalar.hpp"
#include "tensor/momentum.hpp"
#include "tensor/tensor_sum.hpp"
#include "theory/macros.hpp"

namespace FunKit
{
  /**
   * @brief What a template is instantiated with: a momentum for each of its momenta and a label for each of its free
   * labels, e.g. for a vertex in a diagram its routed leg momenta and the labels of the lines it connects to.
   */
  struct Binding {
    std::vector<std::string> momentum_names; ///< the momentum names of the result, e.g. {"p", "l1"}
    std::vector<Momentum> momenta; ///< one per momentum name of the template, over momentum_names, e.g. l1 - p
    std::vector<Label> labels;     ///< one per free label of the template, of the same type
  };

  /**
   * @brief The template with the binding substituted.
   *
   * Momenta are substituted all at once, in momentum slots and in the scalar products of the coefficients, which
   * are normalised again (see scalar_product()), so a swap p1 <-> p2 is safe. Terms whose coefficient becomes 0
   * are dropped. Free labels are replaced by the labels of the binding; dummies get fresh names from the given
   * FreshLabels (rho becomes rho$3), the same in every term, so that instantiations sharing one FreshLabels cannot
   * clash.
   * @param sum the template
   * @param binding what to substitute
   * @param pool the pool the template's coefficients live in, or a copy grown from it; results are stored here
   * @param fresh the source of dummy names, e.g. one per diagram
   * @throws std::runtime_error if the binding does not fit the template (counts, label types, label names given
   * twice), or if a scalar product in a denominator becomes 0.
   */
  TensorSum instantiate(const TensorSum &sum, const Binding &binding, ScalarPool &pool, FreshLabels &fresh);

  /**
   * @brief The sum with its momenta replaced by combinations of others, e.g. p3 by -p1 - p2; all labels stay.
   *
   * Otherwise as instantiate().
   * @param sum the sum
   * @param momenta one per momentum name of the sum, over `names`
   * @param names the momentum names of the result
   * @param pool the pool the sum's coefficients live in
   * @throws std::runtime_error if a scalar product in a denominator becomes 0
   */
  TensorSum replace_momenta(const TensorSum &sum, const std::vector<Momentum> &momenta,
                            const std::vector<std::string> &names, ScalarPool &pool);

  /**
   * @brief A scalar with its momenta replaced by combinations of others.
   * @param scalar the scalar
   * @param names the momentum names it may contain
   * @param momenta one per name, over `new_names`
   * @param new_names the momentum names of the result
   * @param pool the pool of the scalar
   * @throws std::runtime_error if a scalar product in a denominator becomes 0
   */
  ScalarId replace_momenta(ScalarId scalar, const std::vector<std::string> &names, const std::vector<Momentum> &momenta,
                           const std::vector<std::string> &new_names, ScalarPool &pool);
} // namespace FunKit
