#pragma once

#include <cstdint>
#include <map>
#include <span>
#include <string>
#include <vector>

#include "core.hpp"
#include "expr/scalar.hpp"
#include "tensor/tensor_sum.hpp"
#include "theory/algebra.hpp"
#include "theory/basis.hpp"

namespace FunKit
{
  struct Theory;

  /// @brief How a basis fits the fields at its legs: the groups its formal groups stand for and how indices match.
  struct BasisFit {
    std::vector<GroupId> groups; ///< one per Basis::groups: the theory group the formal group stands for
    /// Per leg, per index of the leg: the position of the index of the leg's field it stands for
    std::vector<std::vector<PosIdx>> indices;
  };

  /**
   * @brief Fits a basis to the fields at its legs, e.g. AqbqSimple to (A, sb, s).
   *
   * The fields named in the basis are documentation only: any field whose index types fit a leg may sit there.
   * Indices are matched by type: Lorentz to Lorentz, Dirac to Dirac, a representation of a formal group to the same
   * representation of a theory group of the same algebra. Indices of the same type keep their order. Formal groups
   * are worked out from the legs: an adj(color) index facing adj(colour) binds color to colour. Where a leg has the
   * same representation of several formal groups, as fund(color) and fund(flavor) on a quark, the binding must come
   * from another leg or from `given`. What is still open then is bound by name: to the group in Theory::basis_groups,
   * else to the theory's group with the same name.
   * @param basis the basis
   * @param setup the fields and the theory
   * @param fields the field at each leg
   * @param given formal group name -> theory group name, which the legs must agree with
   * @throws std::runtime_error if the number of fields is not the number of legs, a field's index types do not fit
   * its leg, the legs bind a formal group to two groups or to another one than its name, a formal group stays
   * undetermined, `given` names an unknown group, or a group is bound to one of another algebra.
   */
  BasisFit fit_basis(const Basis &basis, const Setup &setup, std::span<const FieldIdx> fields,
                     const std::map<std::string, std::string> &given = {});

  /**
   * @brief A basis with its formal groups bound to groups of a theory, and its elements elaborated as templates.
   *
   * It depends on the basis and the groups only, so rules that use one basis with the same groups can share it.
   */
  struct BoundBasis {
    const Basis *basis = nullptr; ///< the basis, which must outlive this
    std::vector<GroupId> groups;  ///< one per Basis::groups: the theory group the formal group stands for
    /// One per element, with the momenta of the legs (in leg order) and their indices (leg by leg) as free labels.
    /// The dependent momentum of the momentum conservation is replaced by minus the sum of the others.
    std::vector<TensorSum> elements;
  };

  /**
   * @brief Binds the formal groups of a basis to groups of a theory and elaborates its elements.
   *
   * Elements may only use built-in heads and values, and the formal groups, so that a basis means the same in every
   * theory.
   * @param basis the basis, which must outlive the result
   * @param theory the theory
   * @param groups one per Basis::groups, e.g. BasisFit::groups
   * @param pool where the elements are stored: a copy of theory.pool, possibly grown since
   * @throws std::runtime_error if `groups` does not fit the formal groups, a leg momentum is a value of the theory, a
   * leg label is a group of the theory, or an element names a group of the theory, uses a head or value that is not
   * built in, or does not elaborate.
   */
  BoundBasis bind_basis(const Basis &basis, const Theory &theory, std::vector<GroupId> groups, ScalarPool &pool);

  /**
   * @brief The vertex of a basis element, as functional derivatives make it (TBGetVertex in TensorBases).
   *
   * It is the element summed over all orders s of the legs that keep every leg's field and the fixed legs: element leg
   * r goes to leg s(r), with its momentum and labels, and each order has its Grassmann sign. A dependent momentum stays
   * minus the sum of the others. The elements of a Basis::vertex_basis are the vertices themselves.
   * @param element an element of the bound basis
   * @param basis the basis it belongs to
   * @param fields the field at each leg
   * @param fixed_legs how many legs at the end are not from derivatives and keep their place, see Setup::fixed_legs()
   * @param setup the setup, which says which fields are Grassmann
   * @param pool the pool of the element's scalars
   */
  TensorSum vertex_of(const TensorSum &element, const Basis &basis, std::span<const FieldIdx> fields, PosIdx fixed_legs,
                      const Setup &setup, ScalarPool &pool);
} // namespace FunKit
