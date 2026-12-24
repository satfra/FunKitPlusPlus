#pragma once

#include <cstdint>
#include <string>
#include <variant>
#include <vector>

#include "gch/small_vector.hpp"

#include "expr/scalar.hpp"
#include "tensor/momentum.hpp"
#include "theory/symbols.hpp"

namespace FunKit
{
  struct Theory;

  /// @brief An index label with its type.
  struct Label {
    std::string name; ///< as written, or made by FreshLabels for the dummies of a macro
    IndexKey type;    ///< what it ranges over

    /// @brief Equal if name and type are.
    friend bool operator==(const Label &, const Label &) = default;
  };

  /// @brief Position of a label: the free labels of the TensorSum first, then the dummies of the TensorTerm.
  using LabelId = std::uint32_t;

  /// @brief A fixed component in an index slot: 0 for the heat-bath direction, 1..dim in an explicit group.
  struct Component {
    std::int64_t value; ///< the component number

    /// @brief Equal if the numbers are.
    friend bool operator==(const Component &, const Component &) = default;
  };

  /// @brief Position of a momentum in TensorTerm::momenta.
  struct MomentumId {
    PosIdx value; ///< the position

    /// @brief Equal if the positions are.
    friend bool operator==(const MomentumId &, const MomentumId &) = default;
  };

  /**
   * @brief An argument of a tensor factor: a label or a component in an index slot, a momentum in a momentum slot.
   *
   * Momenta are kept in the term (TensorTerm::momenta), so that an argument stays as small as a label.
   */
  using Argument = std::variant<LabelId, Component, MomentumId>;

  /// @brief The arguments of a factor; most heads have at most four, which are stored inline.
  using Arguments = gch::small_vector<Argument, 4>;

  /// @brief A tensor head applied to arguments, e.g. T[colour, a, i, j] or vec[p1 - p2, mu].
  struct TensorFactor {
    const Head *head;    ///< in the theory's SymbolTable, which outlives the factor
    PosIdx form;         ///< position in Head::forms; it fixes the type of each slot
    Arguments arguments; ///< one per slot of the form; a group named in front is not repeated here
  };

  /**
   * @brief One term of a TensorSum: a scalar coefficient times a product of tensor factors.
   *
   * The containers hold their first few elements inline, since terms are made for every vertex of every diagram.
   */
  struct TensorTerm {
    ScalarId coefficient;                       ///< in the pool of the Elaborator that made the sum
    gch::small_vector<TensorFactor, 4> factors; ///< in the order written
    gch::small_vector<Label, 4> dummies;        ///< the contracted labels, LabelId TensorSum::free.size() + i
    gch::small_vector<Momentum, 4> momenta;     ///< the momenta of the factors, each once, see MomentumId
  };

  /**
   * @brief A sum of terms with the same free labels, each a coefficient times a product of tensors.
   *
   * Every term carries each free label exactly once and each dummy exactly twice. Momenta, also those in the
   * scalar products of the coefficients, are combinations of the named momenta, so a sum over the leg momenta
   * p1..pn of a vertex is a template that instantiate() fills with routed momenta.
   */
  struct TensorSum {
    std::vector<std::string> momenta; ///< the momentum names, e.g. from the context; see Momentum
    std::vector<Label> free;          ///< the free labels, e.g. from the context, LabelId 0, 1, ...
    std::vector<TensorTerm> terms;    ///< none for 0
  };

  /**
   * @brief Readable text, e.g. "I T[colour, a1, A2, A3] gamma[rho, d2, d3] transProj[p1, mu, rho]".
   *
   * Groups of group heads are always written in front. The text parses back to an equal sum.
   * @param sum the sum
   * @param pool the pool its coefficients live in
   * @param theory the theory the heads and groups belong to
   */
  std::string to_text(const TensorSum &sum, const ScalarPool &pool, const Theory &theory);
} // namespace FunKit
