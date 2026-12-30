#pragma once

// Private header: the C++ function of a trace, used by write_kernel().

#include <cstddef>
#include <span>
#include <string>
#include <vector>

#include "emit/diffrg_settings.hpp"
#include "expr/scalar.hpp"
#include "trace/traced_kernel.hpp"

namespace FunKit
{
  /// @brief A trace as C++ code.
  struct TraceFunction {
    /// @brief The real or the imaginary part of the trace: a number, or a result of the function.
    struct Part {
      bool computed = false; ///< whether it is a result of the function
      double number = 0;     ///< its value otherwise
    };
    Part real;                       ///< the real part
    Part imaginary;                  ///< the factor of I
    std::vector<ScalarId> arguments; ///< what to call the function with; each once
    /// The lines of the function's body. It returns the computed part, or {real, imaginary} if both are.
    std::vector<std::string> body;
    std::size_t operations = 0; ///< additions and multiplications in the body
  };

  /**
   * @brief Writes the operations of a trace as a function of its inputs, which are x_1, x_2, ... there.
   *
   * Inputs that are numbers are put in, and equal ones and equal operations are merged.
   * @param trace the trace
   * @param inputs TracedKernel::inputs
   * @param real whether the real part is needed; if not, it is 0 in the result
   * @param imaginary the same for the imaginary part
   * @param pool the pool of the inputs
   * @param type what the function computes with
   * @param with_derivatives whether an input can be a number with derivatives. Then the body does not name the types.
   */
  TraceFunction write_trace(const TraceResult &trace, std::span<const ScalarId> inputs, bool real, bool imaginary,
                            const ScalarPool &pool, NumberType type, bool with_derivatives = false);

  /// @brief How a trace gets its value from a table, as C++ code, see TraceFromTable.
  struct TableFunctions {
    /// The body of a function that writes coefficient i to out[i * stride], in double
    std::vector<std::string> coefficients;
    std::vector<ScalarId> coefficient_arguments; ///< its arguments x_1, x_2, ..., each once
    std::size_t entries = 0;                     ///< the number of coefficients
    /// The body of a function that returns the trace, from the coefficients a[i * stride] and the lengths l and s.
    /// It calls polynomial<n>(a, stride, r), which is a[0] + a[stride] r + ... + a[(n - 1) stride] r^(n - 1).
    std::vector<std::string> trace;
    std::vector<ScalarId> trace_arguments;  ///< its arguments x_1, x_2, ..., each once
    std::size_t coefficient_operations = 0; ///< additions and multiplications in `coefficients`
    std::size_t trace_operations = 0;       ///< about how many there are in `trace`, with those of polynomial()
  };

  /**
   * @brief Writes one part of a trace that has a table.
   *
   * The powers of the lengths are taken apart such that no factor is much larger than the result: a float would
   * overflow otherwise.
   * @param table the trace
   * @param imaginary whether to write the imaginary part, and not the real one
   * @param lengths the lengths
   * @param inputs TracedKernel::inputs
   * @param pool the pool of the inputs
   * @param type what the function that returns the trace computes with
   */
  TableFunctions write_table_functions(const TraceFromTable &table, bool imaginary, const Lengths &lengths,
                                       std::span<const ScalarId> inputs, const ScalarPool &pool, NumberType type);
} // namespace FunKit
