#pragma once

// Private header: reading what FORM writes

#include <functional>
#include <string>
#include <string_view>

#include "trace/traced_kernel.hpp"

namespace FunKit
{
  /**
   * @brief Reads assignments of sums, products and integer powers, as FORM's `Format O2` writes them.
   *
   * E.g. "Z1_=x1^2; Z1_=Z1_ + 1/2*x2; real=3*Z1_; imaginary=0;". A name on the left can be assigned again. The last
   * values of `real` and `imaginary` are the result. Equal operations are listed once.
   * @param text the assignments
   * @param input the position in TracedKernel::inputs of a name that is not assigned; called at each use
   * @throws std::runtime_error if the text has anything else, or does not assign `real` and `imaginary`
   */
  TraceResult read_form_output(std::string_view text, const std::function<PosIdx(const std::string &)> &input);

  /**
   * @brief Reads one sum, product or integer power that FORM wrote as a scalar.
   * @param text the expression
   * @param symbol the scalar a name stands for; called at each use
   * @param pool where the result is stored
   * @throws std::runtime_error if the text has anything else, or a number that does not fit a Rational
   */
  ScalarId read_form_polynomial(std::string_view text, const std::function<ScalarId(const std::string &)> &symbol,
                                ScalarPool &pool);
} // namespace FunKit
