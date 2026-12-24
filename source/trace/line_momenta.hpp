#pragma once

// Private header: the momenta of the lines of a loop as variables of a trace

#include <compare>
#include <map>
#include <span>
#include <string>
#include <vector>

#include "expr/rational.hpp"
#include "expr/scalar.hpp"
#include "tensor/tensor_sum.hpp"

namespace FunKit
{
  /// @brief The momentum of a line, e.g. l1 + p - q: a loop momentum plus other momenta.
  struct LineMomentum {
    std::string loop;                      ///< the loop momentum
    std::map<std::string, Rational> added; ///< the other momenta with their factors, none of which is 0

    /// @brief Its text, which is also its name where it takes the place of the loop momentum.
    std::string name() const;
    /// @brief By name and factors.
    friend std::strong_ordering operator<=>(const LineMomentum &, const LineMomentum &) = default;
  };

  /**
   * @brief The momentum of a line that makes the tensors shortest if it takes the place of the loop momentum.
   *
   * E.g. l1 - q for lines with l1 - q, l1 - q + p1 and l1 - q + p1 + p2: with k = l1 - q, these are k, k + p1 and
   * k + p1 + p2. A trace over such lines is shorter in k. It also has smaller rounding errors where l1 is close to q,
   * since powers of k need not be computed as differences of much larger products of l1 and q.
   * @param loop the name of the loop momentum
   * @param sums the tensors of a trace
   * @return the momentum, the loop momentum itself if no other is better or if the tensors do not contain it
   */
  LineMomentum shortest_line(const std::string &loop, std::span<const TensorSum *const> sums);

  /// @brief A sum of tensors with the loop momentum l1 replaced by k - `added`, where k has the name of the line.
  TensorSum with_line(const TensorSum &sum, const LineMomentum &line, ScalarPool &pool);

  /**
   * @brief The inverse of with_line() for scalars.
   * @param scalar the scalar
   * @param lines the lines it may contain
   * @param names all momenta that lines are made of
   * @param pool the pool of the scalar
   */
  ScalarId without_lines(ScalarId scalar, std::span<const LineMomentum> lines, const std::vector<std::string> &names,
                         ScalarPool &pool);
} // namespace FunKit
