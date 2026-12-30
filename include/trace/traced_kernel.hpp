#pragma once

#include <complex>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "expr/scalar.hpp"
#include "trace/scalar_value.hpp"

namespace FunKit
{
  /// @brief One arithmetic operation of a trace, e.g. "multiply results 3 and 7".
  struct Operation {
    /// @brief What it computes from its operands a, b, c.
    enum class Kind : std::uint8_t {
      Constant,    ///< the number TraceResult::constants[a]
      Input,       ///< the scalar TracedKernel::inputs[a]
      Add,         ///< a + b
      Subtract,    ///< a - b
      Multiply,    ///< a b
      MultiplyAdd, ///< a b + c
      Negate,      ///< -a
    };
    Kind kind;    ///< what it computes
    PosIdx a = 0; ///< a position in constants or inputs, else that of an earlier operation
    PosIdx b = 0; ///< the position of an earlier operation, where used
    PosIdx c = 0; ///< the position of an earlier operation, where used
  };

  /**
   * @brief The value of one trace, as a list of operations to run in order.
   *
   * It is kept apart from the ScalarPool, which would flatten nested sums and products and so undo a backend's
   * optimisation.
   */
  struct TraceResult {
    std::vector<double> constants;     ///< the numbers it uses
    std::vector<Operation> operations; ///< each uses only results of earlier ones
    std::optional<PosIdx> real;        ///< the operation whose result is the real part, none if that is 0
    std::optional<PosIdx> imaginary;   ///< the operation whose result is the factor of I, none if that is 0
    /// Whether these are products of matrices, which need many results at the same time, and not a polynomial
    bool matrix_products = false;
  };

  /**
   * @brief The variables of a frame that are lengths of its momenta: each momentum is one of them times a vector that
   * depends on angles and ratios only.
   */
  struct Lengths {
    ScalarId loop;                    ///< that of the loop momentum, an integration variable
    std::optional<ScalarId> external; ///< that of the external momenta, none if they vanish
  };

  /**
   * @brief How a trace is computed from a few numbers that do not depend on the lengths of the momenta.
   *
   * Over a common denominator, a trace is a polynomial in the lengths L and S of Lengths. It is the sum of the parts
   *   f_1 f_2 ... (1/q_1^2)^m_1 (1/q_2^2)^m_2 ... (a_0 L^n S^(D - n) + a_1 L^(n + 1) S^(D - n - 1) + ...),
   * with dressings f_i and coefficients a_i that depend on angles and ratios. As those only take the values of the
   * grids, the a_i can be computed once and kept in a table.
   *
   * E.g. sp[l, p]^2 (1/sp[l + p, l + p]) with l.p = L S x has m_1 = 1, D = 4, n = 2 and a_0 = x^2.
   */
  struct TraceFromTable {
    /// @brief The inverse square of a momentum, to some power.
    struct InverseSquare {
      PosIdx input; ///< the inverse square, a position in TracedKernel::inputs
      int power;    ///< m, at least 1
    };
    /// @brief One of the terms above.
    struct Part {
      bool imaginary = false;              ///< whether it is multiplied with I
      std::vector<PosIdx> factors;         ///< the f, positions in TracedKernel::inputs; a power is repeated
      std::vector<InverseSquare> inverses; ///< each once
      int degree = 0;                      ///< D
      int lowest = 0;                      ///< n
      /// The operations whose results are a_0, a_1, ..., none for one that is 0
      std::vector<std::optional<PosIdx>> coefficients;
    };
    std::vector<double> constants;     ///< the numbers that the coefficients use
    std::vector<Operation> operations; ///< computes the coefficients of all parts, as in TraceResult
    std::vector<Part> parts;           ///< the trace is their sum
    /// Some 1/q^2, positions in TracedKernel::inputs. Where L^2/q^2 > limit for one of them, the parts cancel up to a
    /// small rest, and the trace is computed without the table. None if the table is always exact enough.
    std::vector<PosIdx> limited_inverses{};
    int limit = 0;
  };

  /// @brief One result of a kernel: a sum of traces with coefficients.
  struct KernelOutput {
    /// @brief A trace times a scalar, or the real part of this product.
    struct Term {
      ScalarId coefficient;   ///< in TracedKernel::scalars; it may contain I
      PosIdx trace;           ///< the position in TracedKernel::traces
      bool real_part = false; ///< whether it is only the real part
    };
    std::string name;        ///< e.g. the contraction and the basis element
    std::vector<Term> terms; ///< none for 0
    /// What is added after the integration over the loop momentum, in TracedKernel::scalars; none for 0
    std::optional<ScalarId> constant = {};
  };

  /**
   * @brief A kernel whose traces are done, but which is not C++ text yet: what a backend hands to the emitter.
   *
   * E.g. for the trace 4 a^2 sp[l1, p] + 4 b^2, `inputs` are a, b and sp[l1, p], and the trace has the constant 4 and
   * the operations a*a, _*sp[l1, p], b*b, _+_, 4*_.
   */
  struct TracedKernel {
    ScalarPool scalars;                ///< the dressings, regulators, propagator coefficients, scalar products, ...
    std::vector<ScalarId> inputs;      ///< the scalars the traces use, by number
    std::vector<TraceResult> traces;   ///< each distinct trace once
    std::vector<KernelOutput> outputs; ///< the results of the kernel
    std::optional<Lengths> lengths{};  ///< if traces can have tables
    /// Per trace, a second way to compute it, if that takes fewer operations once the table is there. Empty if no
    /// trace has one.
    std::vector<std::optional<TraceFromTable>> tables{};
  };

  /**
   * @brief The values of a kernel's outputs at a point, in their order, without KernelOutput::constant.
   * @param kernel the kernel
   * @param point the values of its symbols, momenta and functions
   * @param with_tables whether traces that have a table are computed with it
   * @throws std::runtime_error for the errors of ScalarEvaluator, and if an operation uses a result that is not there
   * yet or a position is out of range
   */
  std::vector<std::complex<double>> evaluate(const TracedKernel &kernel, const EvaluationPoint &point,
                                             bool with_tables = false);
} // namespace FunKit
