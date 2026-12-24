#include "theory/bound_basis.hpp"

#include <algorithm>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <variant>

#include "../text.hpp"
#include "exceptions.hpp"
#include "tensor/instantiate.hpp"
#include "theory/elaborate.hpp"
#include "theory/theory.hpp"

namespace FunKit
{
  namespace
  {
    std::string list(const std::vector<std::string> &names) { return names.empty() ? "none" : join(names, ", "); }

    PosIdx formal_group(const Basis &basis, const std::string &name)
    {
      for (PosIdx g = 0; g < basis.groups.size(); ++g)
        if (basis.groups[g].name == name) return g;
      loud_throw("Internal error: basis '" + basis.name + "' has no group '" + name + "'.");
    }

    // That a theory group may stand for a formal group: the same algebra, and what the basis requires of it
    void check_group(const Basis &basis, PosIdx formal, const Theory &theory, GroupId id)
    {
      const FormalGroup &wanted = basis.groups[formal];
      const Group &group = theory.groups.at(id);
      const std::string kind(wanted.algebra->kind());
      const std::string of_group = "The group '" + wanted.name + "' of basis '" + basis.name + "'";
      if (group.algebra->kind() != kind)
        throw InputError(of_group + " is an " + kind + " group, but '" + group.name + "' is " +
                         std::string(group.algebra->kind()) + ".");
      if (wanted.rank && group.integer_rank != wanted.rank)
        throw InputError(of_group + " must be " + kind + "(" + std::to_string(*wanted.rank) + "), but '" + group.name +
                         "' is " + kind + "(" + theory.pool.to_text(group.rank) + ").");
      if (wanted.explicit_components && !group.explicit_components)
        throw InputError(of_group + " needs explicit components (explicit = true), which '" + group.name + "' lacks.");
    }

    std::string describe(const BasisIndexType &type)
    {
      switch (type.space) {
      case IndexSpace::Lorentz:
        return "Lorentz";
      case IndexSpace::Dirac:
        return "Dirac";
      case IndexSpace::Group:
        return type.representation + "(" + type.group + ")";
      }
      loud_throw("Unknown index space.");
    }

    // What an index ranges over, up to which group of an algebra kind: what basis and field indices must share
    // before the formal groups are known
    using IndexClass = std::tuple<IndexSpace, std::string_view, std::string_view>; // space, algebra kind, rep

    IndexClass class_of(const Basis &basis, const BasisIndexType &type)
    {
      if (type.space != IndexSpace::Group) return {type.space, {}, {}};
      return {type.space, basis.groups[formal_group(basis, type.group)].algebra->kind(), type.representation};
    }

    IndexClass class_of(const Theory &theory, const IndexKey &type)
    {
      if (type.space != IndexSpace::Group) return {type.space, {}, {}};
      const Group &group = theory.groups[type.group];
      return {type.space, group.algebra->kind(), group.representations[type.representation].name};
    }

    // The index key a basis index type stands for, once its formal group is bound
    IndexKey key_of(const Basis &basis, const Theory &theory, const BasisIndexType &type,
                    std::span<const GroupId> groups)
    {
      if (type.space != IndexSpace::Group) return {type.space};
      const GroupId group = groups[formal_group(basis, type.group)];
      const auto &representations = theory.groups[group].representations;
      for (PosIdx r = 0; r < representations.size(); ++r)
        if (representations[r].name == type.representation) return {IndexSpace::Group, group, r};
      loud_throw("Internal error: group '" + theory.groups[group].name + "' has no representation '" +
                 type.representation + "'.");
    }

    // The leg's indices and the field's must agree in their classes, counted with multiplicity
    void check_classes(const Basis &basis, const Setup &setup, std::size_t leg, FieldIdx field)
    {
      const Theory &theory = *setup.theory;
      const std::span<const IndexKey> types = theory.field_index_types(field);
      std::vector<IndexClass> wanted, given;
      std::vector<std::string> wanted_names, given_names;
      for (const BasisIndex &index : basis.legs[leg].indices) {
        wanted.push_back(class_of(basis, index.type));
        wanted_names.push_back(describe(index.type));
      }
      for (const IndexKey &type : types) {
        given.push_back(class_of(theory, type));
        given_names.push_back(theory.describe(type));
      }
      std::ranges::sort(wanted);
      std::ranges::sort(given);
      if (wanted != given)
        throw InputError("Leg " + std::to_string(leg + 1) + " of basis '" + basis.name + "' has indices of types " +
                         list(wanted_names) + ", but its field '" + setup.idx_to_field(field) + "' has " +
                         list(given_names) + ".");
    }

    // Binds what one leg determines: within each class of group indices, the formal groups not bound yet, if they
    // are a single one facing a single theory group. Returns whether anything was bound.
    bool bind_from_leg(const Basis &basis, const Setup &setup, std::size_t leg, FieldIdx field,
                       std::vector<std::optional<GroupId>> &bound)
    {
      const Theory &theory = *setup.theory;
      const std::span<const IndexKey> types = theory.field_index_types(field);
      bool changed = false;
      std::vector<IndexClass> done;
      for (const BasisIndex &index : basis.legs[leg].indices) {
        if (index.type.space != IndexSpace::Group) continue;
        const IndexClass cls = class_of(basis, index.type);
        if (std::ranges::find(done, cls) != done.end()) continue;
        done.push_back(cls);

        // The theory groups of the field's indices of this class, less those the bound formal groups take
        std::vector<GroupId> free_groups;
        for (const IndexKey &type : types)
          if (class_of(theory, type) == cls) free_groups.push_back(type.group);
        std::vector<PosIdx> unbound;
        for (const BasisIndex &other : basis.legs[leg].indices) {
          if (other.type.space != IndexSpace::Group || class_of(basis, other.type) != cls) continue;
          const PosIdx formal = formal_group(basis, other.type.group);
          if (!bound[formal]) {
            unbound.push_back(formal);
            continue;
          }
          const auto it = std::ranges::find(free_groups, *bound[formal]);
          if (it == free_groups.end())
            throw InputError("At leg " + std::to_string(leg + 1) + " of basis '" + basis.name + "', '" +
                             basis.groups[formal].name + "' is bound to '" + theory.groups[*bound[formal]].name +
                             "', but the field '" + setup.idx_to_field(field) + "' has no " +
                             other.type.representation + "(" + theory.groups[*bound[formal]].name + ") index.");
          free_groups.erase(it);
        }

        std::ranges::sort(unbound);
        std::ranges::sort(free_groups);
        if (unbound.empty() || unbound.front() != unbound.back()) continue;
        if (free_groups.front() != free_groups.back())
          throw InputError("At leg " + std::to_string(leg + 1) + " of basis '" + basis.name + "', '" +
                           basis.groups[unbound.front()].name + "' would stand for several groups of the field '" +
                           setup.idx_to_field(field) + "'.");
        check_group(basis, unbound.front(), theory, free_groups.front());
        bound[unbound.front()] = free_groups.front();
        changed = true;
      }
      return changed;
    }
  } // namespace

  BasisFit fit_basis(const Basis &basis, const Setup &setup, std::span<const FieldIdx> fields,
                     const std::map<std::string, std::string> &given)
  {
    const Theory &theory = *setup.theory;
    if (fields.size() != basis.legs.size())
      throw InputError("Basis '" + basis.name + "' has " + std::to_string(basis.legs.size()) + " legs, but " +
                       std::to_string(fields.size()) + " fields were given.");

    std::vector<std::optional<GroupId>> bound(basis.groups.size());
    for (const auto &[formal_name, group_name] : given) {
      const auto formal = std::ranges::find(basis.groups, formal_name, &FormalGroup::name);
      if (formal == basis.groups.end()) {
        std::vector<std::string> names;
        for (const FormalGroup &group : basis.groups)
          names.push_back(group.name);
        throw InputError("Basis '" + basis.name + "' has no group '" + formal_name + "' (its groups: " + list(names) +
                         ").");
      }
      const auto group = theory.find_group(group_name);
      if (!group) throw InputError("'" + group_name + "' is not a group of the theory.");
      const auto f = PosIdx(formal - basis.groups.begin());
      check_group(basis, f, theory, *group);
      bound[f] = *group;
    }

    for (std::size_t leg = 0; leg < fields.size(); ++leg)
      check_classes(basis, setup, leg, fields[leg]);
    const auto bind_from_legs = [&] {
      for (bool changed = true; changed;) {
        changed = false;
        for (std::size_t leg = 0; leg < fields.size(); ++leg)
          changed = bind_from_leg(basis, setup, leg, fields[leg], bound) || changed;
      }
    };
    bind_from_legs();
    for (PosIdx g = 0; g < bound.size(); ++g) {
      if (bound[g]) continue;
      const std::string &name = basis.groups[g].name;
      const auto translated = theory.basis_groups.find(name);
      bound[g] = translated != theory.basis_groups.end() ? translated->second : theory.find_group(name);
      if (bound[g]) check_group(basis, g, theory, *bound[g]);
    }
    bind_from_legs(); // a group bound by name may settle another one, and must fit the legs

    BasisFit fit;
    for (PosIdx g = 0; g < bound.size(); ++g) {
      if (!bound[g]) {
        std::vector<std::string> names;
        for (const FieldIdx field : fields)
          names.push_back(setup.idx_to_field(field));
        throw InputError("Basis '" + basis.name + "' cannot tell which group '" + basis.groups[g].name +
                         "' stands for from the fields " + list(names) +
                         "; name it in 'groups', there or in [basis_groups].");
      }
      fit.groups.push_back(*bound[g]);
    }

    // Each basis index takes the first field index of its type not taken yet, so equal types keep their order
    for (std::size_t leg = 0; leg < fields.size(); ++leg) {
      const std::span<const IndexKey> types = theory.field_index_types(fields[leg]);
      std::vector<bool> taken(types.size(), false);
      std::vector<PosIdx> &positions = fit.indices.emplace_back();
      for (const BasisIndex &index : basis.legs[leg].indices) {
        const IndexKey key = key_of(basis, theory, index.type, fit.groups);
        PosIdx i = 0;
        while (i < types.size() && (taken[i] || types[i] != key))
          ++i;
        if (i == types.size())
          throw InputError("At leg " + std::to_string(leg + 1) + " of basis '" + basis.name + "', the field '" +
                           setup.idx_to_field(fields[leg]) + "' has no index of type " + theory.describe(key) +
                           " left for '" + index.label + "'.");
        taken[i] = true;
        positions.push_back(i);
      }
    }
    return fit;
  }

  namespace
  {
    // Rewrites elements: formal groups renamed, the dependent momentum replaced, and checked to use only what every
    // theory has
    class ElementRewrite
    {
    public:
      ElementRewrite(const Basis &basis, const Theory &theory, std::span<const GroupId> groups)
          : basis_(basis), theory_(theory), groups_(groups)
      {
        if (!basis.dependent_momentum) return;
        // -(sum of the other leg momenta)
        Ast others{AstKind::Plus, "", {}, 0};
        for (std::size_t leg = 0; leg < basis.legs.size(); ++leg)
          if (leg != *basis.dependent_momentum)
            others.children.push_back({AstKind::Symbol, basis.legs[leg].momentum, {}, 0});
        dependent_ = Ast{AstKind::Neg, "", {others.children.size() == 1 ? others.children[0] : others}, 0};
      }

      /// The rewritten element; `where` names it in error messages
      Ast operator()(const Ast &element, std::string where)
      {
        where_ = std::move(where);
        return visit(element, false);
      }

    private:
      const Basis &basis_;
      const Theory &theory_;
      std::span<const GroupId> groups_;
      std::optional<Ast> dependent_;
      std::string where_;

      Ast visit(const Ast &node, bool label_position) const
      {
        if (node.kind == AstKind::Symbol) return symbol(node, label_position);
        Ast result{node.kind, node.text, {}, node.offset};
        if (node.kind == AstKind::Call) {
          const Ast &head_ast = node.children.front();
          const Head *head = head_ast.kind == AstKind::Symbol ? theory_.symbols.find_head(head_ast.text) : nullptr;
          if (head && !head->builtin)
            throw InputError(where_ + " uses '" + head_ast.text + "', which is not built in.");
          // Bare arguments of tensors, macros, scalar products and constants may be labels, momenta or groups
          const bool labels = head && head->kind != HeadKind::Function;
          result.children.push_back(head_ast);
          for (std::size_t i = 1; i < node.children.size(); ++i)
            result.children.push_back(visit(node.children[i], labels));
          return result;
        }
        for (const Ast &child : node.children)
          result.children.push_back(visit(child, false));
        return result;
      }

      Ast symbol(const Ast &node, bool label_position) const
      {
        for (std::size_t g = 0; g < basis_.groups.size(); ++g)
          if (node.text == basis_.groups[g].name)
            return {AstKind::Symbol, theory_.groups[groups_[g]].name, {}, node.offset};
        if (theory_.find_group(node.text))
          throw InputError(where_ + " names the group '" + node.text +
                           "' of the theory; elements name the basis' own groups.");
        if (dependent_ && node.text == basis_.legs[*basis_.dependent_momentum].momentum) return *dependent_;
        if (!label_position && theory_.symbols.find_value(node.text) && !theory_.symbols.is_builtin_value(node.text))
          throw InputError(where_ + " uses '" + node.text + "', which is not built in.");
        return node;
      }
    };
  } // namespace

  BoundBasis bind_basis(const Basis &basis, const Theory &theory, std::vector<GroupId> groups, ScalarPool &pool)
  {
    if (groups.size() != basis.groups.size())
      throw InputError("Basis '" + basis.name + "' has " + std::to_string(basis.groups.size()) + " groups, but " +
                       std::to_string(groups.size()) + " were given.");
    for (PosIdx g = 0; g < groups.size(); ++g)
      check_group(basis, g, theory, groups[g]);

    if (basis.heat_bath && !theory.spacetime.heat_bath)
      throw InputError("Basis '" + basis.name + "' needs a heat bath (heat_bath = true in [spacetime]).");

    ElaborationContext context;
    for (const BasisLeg &leg : basis.legs) {
      if (theory.symbols.find_value(leg.momentum))
        throw InputError("Basis '" + basis.name + "' uses the momentum '" + leg.momentum +
                         "', which is a value of the theory.");
      context.momenta.push_back(leg.momentum);
      for (const BasisIndex &index : leg.indices) {
        if (theory.find_group(index.label))
          throw InputError("Basis '" + basis.name + "' uses the label '" + index.label +
                           "', which is a group of the theory.");
        context.labels.push_back({index.label, key_of(basis, theory, index.type, groups)});
      }
    }

    BoundBasis bound{&basis, std::move(groups), {}};
    Elaborator elaborator(theory, std::move(context), pool);
    ElementRewrite rewrite(basis, theory, bound.groups);
    for (std::size_t k = 0; k < basis.elements.size(); ++k) {
      const std::string where = "Element " + std::to_string(k + 1) + " of basis '" + basis.name + "'";
      const Ast element = rewrite(basis.elements[k], where);
      try {
        bound.elements.push_back(elaborator.tensor(element));
      } catch (const InputError &error) {
        throw InputError(where + ": " + error.what());
      }
    }
    return bound;
  }

  TensorSum vertex_of(const TensorSum &element, const Basis &basis, std::span<const FieldIdx> fields, PosIdx fixed_legs,
                      const Setup &setup, ScalarPool &pool)
  {
    if (basis.vertex_basis) return element;
    const std::size_t n = fields.size();
    const std::size_t n_free = n - std::min<std::size_t>(n, fixed_legs); // the legs whose order may change
    std::vector<FieldIdx> sorted(fields.begin(), fields.begin() + n_free);
    std::ranges::sort(sorted);
    if (std::ranges::adjacent_find(sorted) == sorted.end()) return element; // only the identity keeps the fields

    std::vector<PosIdx> order(n);
    std::iota(order.begin(), order.end(), PosIdx(0));
    const auto keeps_fields = [&] {
      for (std::size_t r = 0; r < n; ++r)
        if (fields[order[r]] != fields[r]) return false;
      return true;
    };

    std::vector<LabelId> first_label(n + 1, 0); // of each leg among the free labels
    for (std::size_t r = 0; r < n; ++r)
      first_label[r + 1] = first_label[r] + static_cast<LabelId>(basis.legs[r].indices.size());
    const auto leg_momentum = [&](PosIdx leg) {
      Momentum p{decltype(Momentum::coefficients)(n)};
      for (PosIdx j = 0; j < n; ++j)
        if (basis.dependent_momentum == leg ? j != leg : j == leg)
          p.coefficients[j] = Rational(basis.dependent_momentum == leg ? -1 : 1);
      return p;
    };

    TensorSum vertex{element.momenta, element.free, {}};
    FreshLabels fresh; // the dummies are named afresh at every instantiation
    do {
      if (!keeps_fields()) continue;
      bool odd = false;
      for (std::size_t r = 0; r < n; ++r)
        for (std::size_t t = r + 1; t < n; ++t)
          if (setup.field_props(fields[r]).grassmann && setup.field_props(fields[t]).grassmann && order[r] > order[t])
            odd = !odd;
      Binding binding{element.momenta, {}, element.free};
      for (std::size_t r = 0; r < n; ++r)
        binding.momenta.push_back(leg_momentum(order[r]));
      std::vector<LabelId> relabel(element.free.size());
      for (std::size_t r = 0; r < n; ++r)
        for (LabelId j = 0; j < first_label[r + 1] - first_label[r]; ++j)
          relabel[first_label[r] + j] = first_label[order[r]] + j;

      for (TensorTerm &term : instantiate(element, binding, pool, fresh).terms) {
        for (TensorFactor &factor : term.factors)
          for (Argument &argument : factor.arguments)
            if (auto *id = std::get_if<LabelId>(&argument); id && *id < relabel.size()) *id = relabel[*id];
        if (odd) term.coefficient = pool.mul(pool.number(Rational(-1)), term.coefficient);
        vertex.terms.push_back(std::move(term));
      }
    } while (std::next_permutation(order.begin(), order.begin() + n_free));
    return vertex;
  }
} // namespace FunKit
