#pragma once

#include <complex>
#include <functional>
#include <map>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

#include "expr/scalar.hpp"

namespace FunKit
{
  /// @brief Numbers for everything a scalar may contain: what a kernel is evaluated at.
  struct EvaluationPoint {
    /// A function of real arguments, e.g. a dressing
    using Function = std::function<std::complex<double>(std::span<const double>)>;

    std::map<std::string, std::complex<double>> symbols; ///< the parameters, e.g. k
    std::map<std::string, Function> functions;           ///< the functions from [symbols], e.g. ZA
    /// The components of the momenta, e.g. p and l1, all in the same dimension; component 0 is that of the heat bath
    std::map<std::string, std::vector<double>> momenta;
  };

  /**
   * @brief Computes the values of a pool's scalars at a point, each node once.
   *
   * I, Pi and the built-in functions (Sqrt, Exp, ...) have their usual meaning. sp[p, q] is the scalar product of the
   * given momenta, sps[p, q] the one without component 0, and vec[p, 0] is component 0 of p.
   */
  class ScalarEvaluator
  {
  public:
    /// @brief An evaluator for this pool and point, which must outlive it.
    ScalarEvaluator(const ScalarPool &pool, const EvaluationPoint &point) : pool_(pool), point_(point) {}

    /**
     * @brief The value of a scalar.
     * @throws InputError if it contains a symbol, function or momentum the point does not have; the message names it
     * @throws std::runtime_error if a function has a complex argument, or two momenta differ in dimension
     */
    std::complex<double> operator()(ScalarId scalar);

  private:
    const ScalarPool &pool_;
    const EvaluationPoint &point_;
    std::unordered_map<ScalarId, std::complex<double>> known_;

    std::complex<double> compute(ScalarId scalar);
    std::complex<double> call(const ScalarNode &node);
    std::vector<double> momentum(ScalarId argument) const;
  };
} // namespace FunKit
