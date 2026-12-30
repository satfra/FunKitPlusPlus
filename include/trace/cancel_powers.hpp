#pragma once

#include <set>

#include "expr/scalar.hpp"
#include "trace/traced_kernel.hpp"

namespace FunKit
{
  /**
   * @brief Cancels what a coefficient divides by, where the trace has it as a factor.
   *
   * E.g. in 1/sqrt(rho) #0 with the trace #0 = 4 (sqrt(rho) h) a, the coefficient becomes 1 and the trace 4 h a. So the
   * kernel is finite at rho = 0. Sums are not factored: a power is only found if each term of a sum has it.
   * @param kernel its coefficients, traces, tables and inputs are changed, but not its values
   * @param kept divisions by these scalars stay, e.g. the length of a momentum: a trace has it in several inputs, such
   * as P^2 and L P cosL, so that cancelling it would only add more of them
   */
  void cancel_powers(TracedKernel &kernel, const std::set<ScalarId> &kept = {});
} // namespace FunKit
