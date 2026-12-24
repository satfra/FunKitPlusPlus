#pragma once

#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "theory/algebra.hpp"
#include "theory/symbols.hpp"

// Private header: the built-in algebras, registered on the first use of the registry (source/theory/algebra.cpp)
namespace FunKit
{
  /// @brief The algebra of SU(N).
  std::unique_ptr<Algebra> make_su_algebra();
  /// @brief The algebra of SO(N).
  std::unique_ptr<Algebra> make_so_algebra();
  /// @brief The algebra of Sp(N).
  std::unique_ptr<Algebra> make_sp_algebra();
  /// @brief The algebra of U(1), which has charges instead of indices.
  std::unique_ptr<Algebra> make_u1_algebra();

  /// @brief Adds a tensor head of the group whose slots range over the named representations, e.g. T with
  /// {"adj", "fund", "fund"}.
  void add_group_tensor(SymbolTable &symbols, const Group &group, GroupId id, const std::string &head,
                        const std::vector<std::string_view> &representations);

  /// @brief Adds the heads T[adj, fund, fund], f[adj, adj, adj] and d[adj, adj, adj], which SU, SO and Sp share (d
  /// vanishes for SO and Sp), and eps with one fundamental index per dimension if the rank is an integer
  void add_generator_tensors(SymbolTable &symbols, const Group &group, GroupId id, bool with_eps);

  /**
   * @brief Algebra::form_reduction for a group whose f and d are traces of generators T with tr(T^a T^b) = TF delta^ab.
   * @param TF the normalisation
   * @param fierz the sum over a of T(a,j1,j2)*T(a,j3,j4), in FORM
   * @param finish the statements after all T are gone
   */
  std::string form_generator_reduction(const Rational &TF, const std::string &fierz, const std::string &finish);

  /// @brief The FORM statements that remove eps, which exists for an integer rank only.
  std::string form_eps_reduction(const Group &group);
} // namespace FunKit
