#pragma once

#include <map>
#include <span>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "core.hpp"
#include "expr/rational.hpp"
#include "expr/scalar.hpp"
#include "route/routing.hpp"
#include "rules/rules.hpp"
#include "tensor/momentum.hpp"
#include "tensor/tensor_sum.hpp"

namespace FunKit
{
  /**
   * @brief A propagator of a diagram, as the inverse of the two-point function its rule gives.
   *
   * Inverting needs the basis' contractions, so a backend does it. With Γ = Σ_k d_k τ_k the two-point function, the
   * reference stands for P with P^{ij} Γ_{jk} = δ^i_k, expanded in the basis' tensors τ_k as well; its basis leg 1 is
   * the propagator leg not contracted with Γ, so for a rule (qb, q) the propagator legs are (q, qb), as in TensorBases'
   * TBMakePropagator. The propagator is G = ±P, with the sign in InsertedDiagram::coefficient (see insert()).
   */
  struct PropagatorRef {
    const Rule *rule = nullptr;      ///< the rule: basis, kept elements and the two-point function's dressings
    std::vector<ScalarId> dressings; ///< per term of the rule, its dressing at the routed momenta
    Momentum momentum;               ///< the momentum at basis leg 1, which is that of the two-point function's leg 1
    std::vector<Label> labels;       ///< per free label of the rule's terms, the label it binds to
  };

  /// @brief A factor of a diagram: a tensor sum, or a placeholder for a propagator that is still to be inverted.
  using Factor = std::variant<TensorSum, PropagatorRef>;

  /// @brief A routed term with every object replaced by its rule.
  struct InsertedDiagram {
    Rational coefficient;        ///< the term's coefficient times the signs of matching its objects to rules
    RoutedTerm routed;           ///< the routed term the diagram is made from
    std::vector<Factor> factors; ///< one per object, in the term's order; the diagram is their product
    /// Per factor: its rule, for each leg of the object the basis leg it takes, and the sign the factor contributes
    /// to the coefficient (for a propagator, with legs and sign as described at insert())
    std::vector<RuleMatch> matches;
    /// Per entry of RoutedTerm::externals, the index labels it stands for
    std::vector<std::vector<Label>> externals;
    /// Per superindex of the term, without its sign: the index labels it stands for
    std::map<Idx, std::vector<Label>> labels = {};
  };

  /**
   * @brief The index labels of a diagram, each name once: those of its term's superindices (InsertedDiagram::labels, in
   * its order), then the dummies of its factors, factor by factor.
   */
  std::vector<Label> index_labels(const InsertedDiagram &diagram);

  /// @brief The index labels of open superindices: per open superindex, one per index of its field, in the field's
  /// order.
  using ExternalLabels = std::vector<std::pair<Idx, std::vector<Label>>>;

  /**
   * @brief Replaces every object of a routed term by its rule.
   *
   * Each superindex of the term stands for one index label per index of its field. Those of external leg k are named
   * after the index type and k (v1, a1; a second index of the same type is v1b), as projectors find them; those of
   * a line are fresh (v$3), as are the dummies of the rules, so no two labels of the diagram clash.
   *
   * An object becomes the sum of its rule's terms, each a dressing times a tensor, at the routed momenta and the
   * labels of its legs; so does a propagator whose rule is an expression. A propagator G whose rule has a basis
   * becomes a PropagatorRef to the inverse P of its rule's two-point function Γ:
   * G^{bc} Γ_{ca} = γ^b_a contracts G's leg 2 with Γ's leg 1, so G with its legs reversed is matched to the rule,
   * and γ^b_a = (-1)^b δ^b_a makes G = -P if its field b at basis leg 1 is Grassmann. Every match contributes its
   * sign to the coefficient (RuleTable::match).
   * @param setup the setup, whose theory holds the rules; those in no set are used
   * @param routed the routed term
   * @param pool where the instantiated dressings and tensors are stored: a copy of the theory's pool
   * @throws std::runtime_error if no rule applies to an object, or two do (RuleTable::match), or the legs of a
   * two-point function to invert have different index types.
   */
  InsertedDiagram insert(const Setup &setup, const RoutedTerm &routed, ScalarPool &pool);

  /**
   * @brief Replaces every object of a routed term by its rule, with the external index labels given.
   *
   * As insert(const Setup &, const RoutedTerm &, ScalarPool &), but each open superindex stands for the index labels
   * given for it, e.g. the names of an equation's legs. They must not contain '$', which the fresh labels of lines and
   * dummies carry. `rule_sets` are the sets of rules to use besides the rules in none.
   * @throws std::runtime_error for the errors of insert(const Setup &, const RoutedTerm &, ScalarPool &), and if an
   * open superindex has no given index labels, or not one per index of its field with that index's type.
   */
  InsertedDiagram insert(const Setup &setup, const RoutedTerm &routed, ScalarPool &pool,
                         const ExternalLabels &externals, std::span<const std::string> rule_sets = {});
} // namespace FunKit
