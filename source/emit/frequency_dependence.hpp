#pragma once

// Private header: what a kernel is as a function of the Matsubara frequency or an angle, used by write_diffrg_kernel().

#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "expr/scalar.hpp"
#include "trace/traced_kernel.hpp"

namespace FunKit
{
  /**
   * @brief What keeps scalars from being rational functions of a variable.
   *
   * E.g. for the variable w, it is RB[k^2, L^2 + w^2] in RB[k^2, L^2 + w^2]/(L^2 + w^2), and Sqrt[L^2 + w^2] in
   * k/(k + Sqrt[L^2 + w^2]). ZA[L]/(L^2 + w^2) is rational.
   * @param scalars the scalars
   * @param variable the name of the variable
   * @param pool the pool of the scalars
   * @return the first function or root that contains the variable, none if all scalars are rational
   */
  std::optional<ScalarId> irrational_part(std::span<const ScalarId> scalars, std::string_view variable,
                                          ScalarPool &pool);

  /**
   * @brief Whether a regulator cuts off a scalar at frequencies w above its scale k.
   *
   * All terms of the scalar need a factor that is one of the regulator_functions of k^2 and of a square (w + s)^2 + ...
   * E.g. RBdot[k^2, L^2 + w^2]/(L^2 + w^2) is cut off, but neither RBdot[k^2, L^2]/(L^2 + w^2) nor
   * 1/(L^2 + w^2 + RB[k^2, L^2 + w^2]). DiFfRG allows for a shift s of up to 2 Pi T. The parameters are called k and T.
   * @param scalar the scalar
   * @param variable the name of the frequency
   * @param pool the pool of the scalar
   */
  bool is_cut_off(ScalarId scalar, std::string_view variable, ScalarPool &pool);

  /**
   * @brief What may grow faster with a variable than a regulator falls off: exponentials, and what has a regulator in
   * the denominator.
   * @param scalars the scalars
   * @param variable the name of the variable
   * @param pool the pool of the scalars
   * @return the first such part, e.g. Exp[w] or 1/RB[k^2, L^2 + w^2], none if there is none
   */
  std::optional<ScalarId> fast_growing_part(std::span<const ScalarId> scalars, std::string_view variable,
                                            ScalarPool &pool);

  /// @brief What a function f(w) does when w changes its sign.
  enum class Parity {
    Even,   ///< f(-w) = f(w), e.g. if it does not depend on w
    Odd,    ///< f(-w) = -f(w)
    Neither ///< neither of them, or it is not known
  };

  /**
   * @brief Finds the parity of scalars and traces in a variable.
   *
   * It follows from that of their parts: w^2 ZA[Sqrt[L^2 + w^2]] is even in w, as w^2 is. Nothing is expanded, so
   * (w + k) (w - k) counts as Neither.
   */
  class ParityFinder
  {
  public:
    /// @brief For the variable of this name. The pool must outlive the object.
    ParityFinder(std::string variable, const ScalarPool &pool) : variable_(std::move(variable)), pool_(pool) {}

    /// @brief The parity of a scalar.
    Parity of(ScalarId scalar);
    /// @brief The parities of the results of all operations of a trace; `inputs` are TracedKernel::inputs.
    std::vector<Parity> of(const TraceResult &trace, std::span<const ScalarId> inputs);
    /// @brief Sets the parity of a symbol that stands for something else, before a scalar that contains it is asked
    /// for.
    void set(ScalarId symbol, Parity parity) { known_.insert_or_assign(symbol, parity); }
    /// @brief The first scalar found that is Neither although its parts are Even or Odd, e.g. w + Pi T.
    std::optional<ScalarId> mixed() const { return mixed_; }

  private:
    std::string variable_;
    const ScalarPool &pool_;
    std::unordered_map<ScalarId, Parity> known_;
    std::optional<ScalarId> mixed_;
  };
} // namespace FunKit
