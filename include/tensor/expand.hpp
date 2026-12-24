#pragma once

#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <utility>

#include "expr/scalar.hpp"
#include "tensor/tensor_sum.hpp"
#include "theory/macros.hpp"

namespace FunKit
{
  struct Theory;

  /**
   * @brief Replaces tensors that have a definition (transProj, longProj, sigma, ...) by it, except those kept.
   *
   * Elaboration keeps these tensors, since some backends handle them natively; which ones to expand is the choice of
   * whoever consumes a sum, e.g. a backend that lists the tensors it knows. Each definition is elaborated once, as a
   * template over its parameters, and instantiated at every call.
   */
  class Expander
  {
  public:
    /**
     * @brief Prepares the expansion of every tensor with a definition whose name is not in keep.
     * @param theory the theory whose tensors to expand
     * @param keep the names of the tensors to keep
     * @param pool where the definitions are elaborated, as for an Elaborator: the pool templates are loaded into
     * @throws std::runtime_error if a name in keep is not a tensor with a definition
     */
    Expander(const Theory &theory, const std::set<std::string> &keep, ScalarPool &pool);

    /**
     * @brief The sum with each tensor that is not kept replaced by its definition, multiplied out.
     *
     * The definition is instantiated with the momenta and labels of the call and put in its place, so its scalar
     * products are normalised and its dummies get fresh names; a name that clashes with a label of the term is drawn
     * again.
     * @param sum the sum to expand
     * @param pool the pool given to the constructor, or a copy grown from it; results are stored here
     * @param fresh the source of dummy names, e.g. that of the diagram
     */
    TensorSum apply(const TensorSum &sum, ScalarPool &pool, FreshLabels &fresh) const;

  private:
    std::map<std::pair<const Head *, PosIdx>, TensorSum> definitions_; // by head and form

    void expand(TensorTerm term, const TensorSum &sum, ScalarPool &pool, FreshLabels &fresh,
                std::vector<TensorTerm> &out) const;
  };
} // namespace FunKit
