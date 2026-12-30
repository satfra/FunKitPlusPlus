#pragma once

#include <array>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "gch/small_vector.hpp"

#include "expr/rational.hpp"
#include "expr/scalar.hpp"

namespace FunKit
{
  /// @brief A linear combination of named momenta, e.g. p2 - p3 over the names {p1, p2, p3}.
  struct Momentum {
    /// One per momentum name, in the order of the names (e.g. ElaborationContext::momenta)
    gch::small_vector<Rational, 4> coefficients;

    /// @brief Equal if all coefficients are.
    friend bool operator==(const Momentum &, const Momentum &) = default;
  };

  /// @brief The heads of scalar products, whose arguments are momenta: sp, and its spatial part sps.
  inline constexpr std::array<std::string_view, 2> scalar_product_heads{"sp", "sps"};

  /**
   * @brief Splits p = weight * normalised.
   *
   * The normalised momentum has integer coefficients without a common divisor, the first nonzero one positive. For
   * p = 0 the weight is 0 and p is returned unchanged.
   * @throws std::runtime_error if the common denominator overflows
   */
  std::pair<Rational, Momentum> normalise(Momentum p);

  /**
   * @brief A scalar product as stored in a pool, e.g. -1/2 sp[p1 - p2, p3] for sp[(p2 - p1)/2, p3].
   *
   * Each argument becomes a sum of momentum symbols after normalise() pulled its weight out; the weights multiply
   * the call, and the two arguments are put in id order. Equal products thus share an id.
   * @param pool the pool to store it in
   * @param head one of scalar_product_heads
   * @param a the first momentum
   * @param b the second momentum
   * @param names the momentum names the coefficients of a and b refer to
   * @return the product, 0 if a or b is 0
   */
  ScalarId scalar_product(ScalarPool &pool, std::string_view head, const Momentum &a, const Momentum &b,
                          const std::vector<std::string> &names);

  /**
   * @brief The Matsubara frequency of a momentum as stored in a pool, e.g. vec[p1, 0] - 2 vec[p2, 0] for p1 - 2 p2.
   * @param pool the pool to store it in
   * @param p the momentum
   * @param names the momentum names its coefficients refer to
   */
  ScalarId frequency_of(ScalarPool &pool, const Momentum &p, const std::vector<std::string> &names);

  /**
   * @brief The momentum an argument of a stored scalar product stands for, the inverse of how scalar_product()
   * stores it.
   * @param pool the pool it is stored in
   * @param id the argument
   * @param names the momentum names its symbols refer to
   * @throws std::runtime_error if it is not a linear combination of these names
   */
  Momentum momentum_from(const ScalarPool &pool, ScalarId id, const std::vector<std::string> &names);

  /**
   * @brief A momentum as an expression, e.g. p2 - p3 or 0, the terms in the order of the names.
   * @param p the momentum
   * @param names the momentum names its coefficients refer to
   */
  Ast momentum_ast(const Momentum &p, const std::vector<std::string> &names);
} // namespace FunKit
