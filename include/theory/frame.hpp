#pragma once

#include <string>
#include <string_view>
#include <vector>

#include "expr/scalar.hpp"
#include "tensor/momentum.hpp"

namespace FunKit
{
  /**
   * @brief The components of all momenta of a kernel as functions of its variables: a [frame.\<name\>] table.
   *
   * E.g. with L and cosL for the loop and P for the external momentum: p = (P, 0, 0, 0) and
   * l1 = (L cosL, L Sqrt[1 - cosL^2], 0, 0).
   */
  struct Frame {
    /// @brief A momentum and its components.
    struct Entry {
      std::string momentum;             ///< an external momentum of an equation, or a loop momentum: l1, lf1, ...
      std::vector<ScalarId> components; ///< in Theory::pool; component 0 is that of the heat bath
    };
    std::string name;                    ///< as in [frame.\<name\>]
    std::vector<std::string> loop;       ///< the variables to integrate over, in the order of the integrator
    std::vector<std::string> external;   ///< the variables of the external momenta, such as their length
    std::vector<std::string> parameters; ///< variables that are neither, such as a temperature
    /// In the order given, all with the same number of components; at least one. In vacuum, with l1 there is also lf1.
    std::vector<Entry> momenta;

    /// @brief All variables, the first arguments of a kernel: `loop`, `external` and `parameters`, in this order.
    std::vector<std::string> variables() const;

    /// @brief The entry of this momentum, or nullptr.
    const Entry *find(std::string_view momentum) const;

    /**
     * @brief Momenta without those that are combinations of others in this frame, e.g. p3 = -p1 - p2 for three momenta
     * that add up to zero.
     *
     * This follows from the components, so it does not matter whether the input gives p3 as a sum.
     * @param names the momenta to consider, all in the frame
     * @param pool the pool of the components
     * @return one per name: itself, or the combination of others with rational coefficients that it is equal to. Which
     * ones are replaced depends on the order in the frame: those that are combinations of earlier ones.
     */
    std::vector<Momentum> combinations(const std::vector<std::string> &names, ScalarPool &pool) const;
  };
} // namespace FunKit
