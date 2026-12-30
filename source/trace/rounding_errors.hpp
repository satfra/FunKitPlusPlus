#pragma once

// Private header: how many digits a trace loses, measured at sample points of a frame

#include <complex>
#include <span>
#include <unordered_map>
#include <vector>

#include "numtracer/codegen/gen.hpp"

#include "expr/scalar.hpp"
#include "theory/frame.hpp"
#include "trace/scalar_value.hpp"

namespace FunKit
{
  /**
   * @brief Measures the rounding errors of traces at sample points of a frame.
   *
   * Terms such as 1 - (k.l)^2/(k^2 l^2) with k = l + p cancel up to a rest of the order p^2/l^2. For p much smaller
   * than l, nothing but rounding errors is left. Written over the common denominator, the large terms are gone, and the
   * same trace is exact.
   */
  class RoundingErrors
  {
  public:
    /// @brief Takes points with external momenta from much smaller to larger than the loop momentum, always the same
    /// ones. The pool must outlive the object.
    RoundingErrors(const Frame &frame, ScalarPool &pool);
    /**
     * @brief Takes points where momenta k of the lines are small, k^2 = small l^2.
     *
     * There, a trace such as (l^2 p^2 - (l.p)^2)/(k^2 k^2) with k = l + p is a small number divided by a small number.
     * @param frame the frame
     * @param inverse_squares the 1/k^2, those that do not become large are left out
     * @param loop the length of the loop momentum l
     * @param small e.g. 10^-3
     * @param pool the pool of the frame's scalars, which must outlive the object
     */
    RoundingErrors(const Frame &frame, std::span<const ScalarId> inverse_squares, ScalarId loop, double small,
                   ScalarPool &pool);

    /// @brief The values of a scalar at all sample points. One with functions or symbols that the frame does not have
    /// gets the same number everywhere. The reference stays valid.
    const std::vector<double> &values(ScalarId scalar);

    /// @brief The results of a program at all sample points.
    struct Results {
      std::vector<std::complex<double>> exact;   ///< in double precision
      std::vector<std::complex<double>> rounded; ///< in single precision
    };
    /**
     * @brief Runs a program in both precisions. Can be called in parallel.
     * @param program the program
     * @param inputs the values() of its inputs
     */
    Results run(const numtracer::GenProg &program, std::span<const std::vector<double> *const> inputs) const;
    /**
     * @brief The largest relative error of a program in single precision.
     *
     * At each choice of the lengths, the error is compared to the largest result among some directions, so that a
     * direction where the trace is 0 does not count.
     * @return e.g. 1e-7 if no digits are lost, and 1 or more if none is left
     */
    double of(const Results &results) const { return difference(results.rounded, results.exact); }
    /**
     * @brief The largest relative difference of two programs for the same trace, apart from rounding errors.
     * @param results of the one program
     * @param reference of the other one. Points where it loses its digits in single precision are left out, so its
     * results in double precision are exact enough at the others
     */
    double difference(const Results &results, const Results &reference) const;

    /**
     * @brief The results of a program in double precision.
     * @param instructions the program
     * @param roots the positions of the results, negative for one that is 0
     * @param inputs the values() of its inputs
     * @return for each root, the values at all sample points
     */
    std::vector<std::vector<double>> results(const std::vector<numtracer::RInstr> &instructions,
                                             std::span<const int> roots,
                                             std::span<const std::vector<double> *const> inputs) const;
    /// @brief The largest relative difference of two quantities, given at all sample points, where the reference is the
    /// largest value of `exact` among some points that are similar.
    double difference(std::span<const std::complex<double>> values, std::span<const std::complex<double>> exact) const;
    /// @brief The number of sample points.
    std::size_t size() const { return points_.size(); }

  private:
    const ScalarPool &pool_;
    std::vector<EvaluationPoint> points_;
    std::size_t similar_; // so many consecutive points have the same lengths, or the same small momentum
    std::unordered_map<ScalarId, std::vector<double>> values_;
  };
} // namespace FunKit
