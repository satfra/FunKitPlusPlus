#pragma once

#include <span>
#include <string>
#include <utility>
#include <vector>

#include "expr/rational.hpp"
#include "theory/frame.hpp"
#include "trace/closed_term.hpp"
#include "trace/traced_kernel.hpp"

namespace FunKit
{
  struct Theory;

  /// @brief The variables among which the Lengths of a frame are looked for, both in the order of preference.
  struct LengthCandidates {
    std::vector<std::string> integrated; ///< for the length of the loop momentum: the variables of integration
    std::vector<std::string> external;   ///< for the length of the external momenta
    /// Whether the kernel computes in single precision. Then all traces get a table, not only those that are shorter
    /// with one: a trace from a table has one term per power of the lengths, so that terms of different size do not
    /// cancel each other. Without tables, the high powers of momenta in long traces would leave the range of numbers,
    /// so these are computed for momenta divided by a common length, such as Sqrt[L^2 + P^2].
    bool single_precision = false;
  };

  /**
   * @brief Computes the Lorentz and Dirac traces of a kernel with NumTracer, component by component in a frame.
   *
   * Appends one trace per sum of products to TracedKernel::traces, in their order, and the scalars these use to
   * TracedKernel::inputs, each once. Other than with trace_with_form(), the results hold only for the momenta of the
   * frame. The inputs are
   * - what the components of the momenta are made of: variables, and functions of them such as Sqrt[1 - cosL^2],
   * - the components of a momentum divided by its length, such as Sqrt[1 - cos1^2] cos2,
   * - scalar products and cosines between momenta, and squares, as expressions in these,
   * - the inverse squares of momenta, 1/sp[k, k] and 1/sps[k, k], unless they cancel. Of several that are equal in the
   *   frame, the first is used,
   * - functions, symbols and all other scalars in front of the tensors, unexpanded, see NamedScalars.
   *
   * A trace is written in those of them that need the fewest operations without losing digits: terms that nearly cancel
   * where one momentum is much smaller or larger than another are avoided if possible. If it depends on variables only
   * through a sum, such as x + 2 Pi T + I mu, the sum is computed first, and not multiplied out.
   *
   * If the frame has Lengths among the candidates, TracedKernel::tables gets an entry for each trace that is shorter to
   * compute from a table, or for all with LengthCandidates::single_precision.
   *
   * The conventions for the Dirac matrices are those of trace_with_form().
   * @param sums the sums of products, e.g. from merge_traces(). ClosedTerm::coefficient must be a number, and there
   * must be no group tensors
   * @param theory the theory they belong to
   * @param frame the components of all momenta of the products
   * @param values numbers for symbols in these components, as KernelSpec::values
   * @param lengths the candidates for the lengths, empty for a kernel without tables
   * @param kernel takes the results; TracedKernel::scalars is the pool of the products
   * @throws InputError
   * - if this library was built without NumTracer,
   * - outside four dimensions, or for spinors with other than four components,
   * - if the frame lacks a momentum, has a component that is not real, or a square is 0 there that a trace divides by,
   * - for the errors of matrix_products()
   */
  void trace_with_numtracer(std::span<const std::vector<ClosedTerm>> sums, const Theory &theory, const Frame &frame,
                            std::span<const std::pair<std::string, Rational>> values, const LengthCandidates &lengths,
                            TracedKernel &kernel);
} // namespace FunKit
