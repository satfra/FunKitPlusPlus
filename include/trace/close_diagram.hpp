#pragma once

#include <span>
#include <vector>

#include "expr/scalar.hpp"
#include "rules/insert.hpp"
#include "tensor/tensor_sum.hpp"
#include "trace/closed_term.hpp"
#include "trace/propagators.hpp"

namespace FunKit
{
  struct Theory;

  /**
   * @brief A diagram contracted with a product of tensors on its open indices, as closed terms (see close()).
   * @param diagram the diagram
   * @param tensors the factors of the product, e.g. one of contraction_tensors(); their momentum names must be the
   * first of the diagram's
   * @param propagators the inverted two-point functions of the diagram
   * @param theory the theory of the diagram
   * @param pool the pool of the diagram and the tensors
   * @throws InputError if an index is left open
   */
  std::vector<ClosedTerm> close(const InsertedDiagram &diagram, std::span<const TensorSum> tensors,
                                const Propagators &propagators, const Theory &theory, ScalarPool &pool);
} // namespace FunKit
