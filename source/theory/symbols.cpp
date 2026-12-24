#include "theory/symbols.hpp"

#include "exceptions.hpp"
#include "theory/macros.hpp"
#include "theory/theory.hpp"

namespace FunKit
{
  bool operator==(const IndexKey &a, const IndexKey &b)
  {
    if (a.space != b.space) return false;
    return a.space != IndexSpace::Group || (a.group == b.group && a.representation == b.representation);
  }

  void SymbolTable::add_builtin(const std::string &name, HeadKind kind, HeadForm form, const std::string &origin)
  {
    auto it = heads_.find(name);
    if (it == heads_.end()) {
      heads_.emplace(name, Head{name, kind, {std::move(form)}, origin, true});
      return;
    }
    Head &head = it->second;
    if (!head.builtin || head.kind != kind)
      throw InputError("The head '" + name + "' of " + origin + " is already defined by " + head.origin + ".");
    head.forms.push_back(std::move(form));
  }

  void SymbolTable::check_new_head(const std::string &name, const std::string &origin) const
  {
    if (const Head *head = find_head(name))
      throw InputError("The head '" + name + "' of " + origin + " is already defined by " + head->origin + ".");
  }

  void SymbolTable::add_user(const std::string &name, HeadKind kind, HeadForm form, const std::string &origin)
  {
    check_new_head(name, origin);
    heads_.emplace(name, Head{name, kind, {std::move(form)}, origin, false});
  }

  void SymbolTable::add_value(const std::string &name, ScalarId value, const std::string &origin, bool builtin)
  {
    auto it = values_.find(name);
    if (it == values_.end()) {
      values_.emplace(name, Value{value, origin, builtin});
      return;
    }
    if (it->second.builtin || builtin || it->second.id != value)
      throw InputError("The value '" + name + "' of " + origin + " is already defined by " + it->second.origin + ".");
  }

  void SymbolTable::add_macro(const std::string &name, HeadDefinition macro, const std::string &origin, bool builtin)
  {
    if (const Head *head = find_head(name)) {
      if (head->kind != HeadKind::Macro || head->builtin != builtin) check_new_head(name, origin);
      const std::size_t count = macro.parameters.size();
      for (const HeadDefinition &existing : macros_.at(name))
        if (existing.parameters.size() == count)
          throw InputError("The macro '" + name + "' with " + std::to_string(count) +
                           (count == 1 ? " argument" : " arguments") + " of " + origin + " is already defined by " +
                           head->origin + ".");
    } else
      heads_.emplace(name, Head{name, HeadKind::Macro, {}, origin, builtin});
    macros_[name].push_back(std::move(macro));
  }

  std::span<const HeadDefinition> SymbolTable::find_macros(std::string_view name) const
  {
    auto it = macros_.find(name);
    if (it == macros_.end()) return {};
    return it->second;
  }

  const Head *SymbolTable::find_head(std::string_view name) const
  {
    auto it = heads_.find(name);
    return it == heads_.end() ? nullptr : &it->second;
  }

  std::optional<ScalarId> SymbolTable::find_value(std::string_view name) const
  {
    auto it = values_.find(name);
    if (it == values_.end()) return std::nullopt;
    return it->second.id;
  }

  bool SymbolTable::is_builtin_value(std::string_view name) const
  {
    auto it = values_.find(name);
    return it != values_.end() && it->second.builtin;
  }

  std::vector<std::string> SymbolTable::user_values() const
  {
    std::vector<std::string> names;
    for (const auto &[name, value] : values_)
      if (!value.builtin) names.push_back(name);
    return names;
  }

  const std::map<std::string, std::size_t, std::less<>> &builtin_functions()
  {
    static const std::map<std::string, std::size_t, std::less<>> functions{
        {"Sqrt", 1}, {"Exp", 1}, {"Log", 1}, {"Sin", 1}, {"Cos", 1}, {"Tan", 1}, {"ArcTan", 2}, {"Abs", 1}};
    return functions;
  }

  namespace
  {
    // The dimension as a count of slots, if it is an integer
    std::optional<std::size_t> integer_dimension(const ScalarPool &pool, ScalarId dimension)
    {
      const ScalarNode node = pool.node(dimension);
      if (node.kind != ScalarKind::Number || !node.number.is_integer()) return std::nullopt;
      return static_cast<std::size_t>(node.number.num());
    }

    // A dimension or rank that is a symbol becomes a value of that name
    void add_symbolic_value(Theory &theory, ScalarId scalar, const std::string &origin)
    {
      const ScalarNode node = theory.pool.node(scalar);
      if (node.kind == ScalarKind::Symbol) theory.symbols.add_value(theory.pool.name(node), scalar, origin);
    }

    void declare_spacetime(Theory &theory)
    {
      SymbolTable &symbols = theory.symbols;
      const std::string origin = "the spacetime";
      const Slot lorentz = Slot::of_index({IndexSpace::Lorentz}), dirac = Slot::of_index({IndexSpace::Dirac});
      const Slot momentum = Slot::of_momentum();

      add_symbolic_value(theory, theory.spacetime.dimension, "[spacetime]");
      add_symbolic_value(theory, theory.spacetime.dirac_dimension, "[spacetime]");

      symbols.add_builtin("delta", HeadKind::Tensor, {{lorentz, lorentz}}, origin);
      symbols.add_builtin("delta", HeadKind::Tensor, {{dirac, dirac}}, origin);
      symbols.add_builtin("vec", HeadKind::Tensor, {{momentum, lorentz}}, origin);
      symbols.add_builtin("sp", HeadKind::ScalarProduct, {{momentum, momentum}}, origin);
      if (const auto dimension = integer_dimension(theory.pool, theory.spacetime.dimension))
        symbols.add_builtin("eps", HeadKind::Tensor, {std::vector<Slot>(*dimension, lorentz)}, origin);
      if (theory.spacetime.heat_bath) {
        symbols.add_builtin("vecs", HeadKind::Tensor, {{momentum, lorentz}}, origin);
        symbols.add_builtin("sps", HeadKind::ScalarProduct, {{momentum, momentum}}, origin);
      }
      symbols.add_builtin("gamma", HeadKind::Tensor, {{lorentz, dirac, dirac}}, origin);
      symbols.add_builtin("gamma5", HeadKind::Tensor, {{dirac, dirac}}, origin);
      symbols.add_builtin("C", HeadKind::Tensor, {{dirac, dirac}}, origin);
    }

    // What every group has: a symbolic rank as value, delta in each representation, and its constants and
    // the dimensions of its representations as heads
    void declare_group(Theory &theory, GroupId id)
    {
      const Group &group = theory.groups[id];
      const std::string origin = "group '" + group.name + "'";
      SymbolTable &symbols = theory.symbols;

      if (group.algebra->has_rank()) add_symbolic_value(theory, group.rank, origin);
      for (PosIdx rep = 0; rep < group.representations.size(); ++rep) {
        const Slot index = Slot::of_index({IndexSpace::Group, id, rep});
        symbols.add_builtin("delta", HeadKind::Tensor, {{index, index}, id}, origin);
      }
      for (const auto &[name, value] : group.constants)
        symbols.add_builtin(name, HeadKind::Constant, {{Slot::of_group(id)}, std::nullopt, value}, origin);
      for (PosIdx rep = 0; rep < group.representations.size(); ++rep)
        symbols.add_builtin("dim", HeadKind::Constant,
                            {{Slot::of_group(id), Slot::of_representation(id, rep)},
                             std::nullopt,
                             group.representations[rep].dimension},
                            origin);
      group.algebra->declare_symbols(group, id, symbols);
    }
  } // namespace

  void declare_theory_symbols(Theory &theory)
  {
    SymbolTable &symbols = theory.symbols;
    symbols.add_value("I", theory.pool.imag(), "the built-ins", true);
    symbols.add_value("Pi", theory.pool.symbol("Pi"), "the built-ins", true);
    for (const auto &[function, argument_count] : builtin_functions())
      symbols.add_builtin(function, HeadKind::Function, {{std::vector(argument_count, Slot::of_scalar())}},
                          "the built-ins");
    for (const std::string_view function : regulator_functions)
      symbols.add_user(std::string(function), HeadKind::Function, {{Slot::of_scalar(), Slot::of_scalar()}},
                       "the regulator functions");
    declare_spacetime(theory);
    for (GroupId id = 0; id < theory.groups.size(); ++id)
      declare_group(theory, id);
    declare_prelude(theory);
  }
} // namespace FunKit
