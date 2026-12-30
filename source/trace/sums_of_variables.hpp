#pragma once

// Private header, only with NumTracer: traces that depend on a sum of variables

#include <cstddef>
#include <map>
#include <utility>
#include <vector>

#include "numtracer/poly/dressed_poly.hpp"

#include "expr/scalar.hpp"

namespace FunKit
{
  /// @brief A sum of variables with numbers in front, such as omega + 3.14 T + I mu.
  struct SumOfVariables {
    std::vector<std::pair<ScalarId, numtracer::Cx>> terms; ///< the first one has the number 1
  };

  /// @brief The real part of a power of a SumOfVariables, or the factor of I in it.
  struct PowerOfSum {
    std::size_t sum;        ///< the number of the sum
    int power = 1;          ///< the power
    bool imaginary = false; ///< whether it is the imaginary part
  };

  /// @brief A trace in which some symbols and dressings stand for sums of variables.
  struct TraceInSums {
    numtracer::DressedPoly trace;
    std::vector<SumOfVariables> sums;
    std::vector<PowerOfSum> symbols;   ///< what the symbols after the ones of the original trace stand for
    std::vector<PowerOfSum> dressings; ///< the same for the dressings
  };

  /**
   * @brief Writes a trace in sums of variables, where it depends on nothing but these.
   *
   * E.g. a loop of fermions at a temperature T and with a chemical potential mu depends on w = omega + Pi T + I mu,
   * and not on omega, T and mu separately. Multiplied out, w^4 alone has 15 terms.
   *
   * A real sum becomes a new symbol. For a complex one, the real and the imaginary parts of its powers become
   * dressings, such that the trace stays a polynomial in real quantities. Terms with different dressings can have
   * different sums, e.g. for quarks of different colours in a background field.
   * @param trace the trace
   * @param symbols the symbols of the trace that are variables, or sums such as omega + Pi T, by number
   * @param variables those of them that are single variables. Only these are combined with each other
   * @param dressings those dressings of the trace that are single variables
   * @param first_dressing the number of the first new dressing, larger than all in the trace
   */
  TraceInSums in_sums_of_variables(const numtracer::DressedPoly &trace, const std::map<int, ScalarId> &symbols,
                                   const std::map<int, ScalarId> &variables, const std::map<int, ScalarId> &dressings,
                                   int first_dressing);
} // namespace FunKit
