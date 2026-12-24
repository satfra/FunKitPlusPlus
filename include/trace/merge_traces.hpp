#pragma once

#include <span>
#include <vector>

#include "expr/scalar.hpp"
#include "trace/closed_term.hpp"
#include "trace/traced_kernel.hpp"

namespace FunKit
{
  /**
   * @brief Joins traces that always come together, so that terms can cancel between them.
   *
   * E.g. a diagram with two four-gluon vertices is a sum of products with the same dressings in front. With
   * 2 D #0 - 3 D #1 as the only output, the result is the one trace 2 #0 - 3 #1 with the coefficient D. Traces are
   * joined if their coefficients agree up to a number, the same one in all outputs.
   * @param traces the traces, with coefficient 1, e.g. TraceTable::traces()
   * @param outputs sums of these; afterwards KernelOutput::Term::trace counts the joined traces
   * @param pool the pool of the coefficients
   * @return per joined trace its terms, with a number as ClosedTerm::coefficient; traces that no output uses are left
   * out
   */
  std::vector<std::vector<ClosedTerm>> merge_traces(std::span<const ClosedTerm> traces,
                                                    std::vector<KernelOutput> &outputs, ScalarPool &pool);
} // namespace FunKit
