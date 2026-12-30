#include <algorithm>
#include <cctype>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "../text.hpp"
#include "expr/parser.hpp"
#include "readers.hpp"
#include "theory/bound_basis.hpp"
#include "theory/elaborate.hpp"
#include "theory/theory.hpp"

namespace FunKit::input
{
  namespace
  {
    // The object type of a rule
    KeyT object_type(const std::string &name, const Setup &setup, const std::string &where)
    {
      const bool user_type = std::ranges::find(setup.objects, name) != setup.objects.end();
      if (name != "Propagator" && name != "GammaN" && !user_type) {
        if (name == "FDOp" || name == "FMinus" || name == "Field" || name == "gamma" || name == "SymmFactor")
          throw InputError(where + "rules are for Propagator, GammaN, Phidot, R, Rdot, S and the types in [objects].");
        throw InputError(where + "'" + name + "' is not an object type.");
      }
      return setup.type_to_idx(name);
    }

    // The element -> expression map of 'dressings' or 'inverse_dressings', element numbers counted from 1 in the input
    std::map<PosIdx, std::string> element_map(const json &value, const std::string &key, const Basis &basis,
                                              const std::string &where)
    {
      std::map<PosIdx, std::string> result;
      for (const auto &[name, value_text] : expect_object(value, where + "'" + key + "'").items()) {
        const PosIdx element = prefixed(where + "In '" + key + "': ", [&] { return find_element(basis, name); });
        const std::string text = as_string(value_text, where + "Element " + name + " of '" + key + "'");
        if (!result.emplace(element, text).second)
          throw InputError(where + "'" + key + "' names the element '" + basis.element_label(element) + "' twice.");
      }
      return result;
    }

    // The `when` of a rule whose leg momenta have these names
    MomentumConditions read_conditions(const json &entry, const std::vector<std::string> &leg_momenta, const Rule &rule,
                                       Theory &theory)
    {
      MomentumConditions conditions;
      if (!entry.contains("when")) return conditions;
      if (rule.object == ObjectType::Propagator) throw InputError("a Propagator takes no 'when'.");
      const json &when = expect_object(entry.at("when"), "'when'");
      check_keys(when, {"momentum", "loop"}, "'when'");
      const auto leg_of = [&](const std::string &name, const std::string &key) {
        const auto it = std::ranges::find(leg_momenta, name);
        if (it == leg_momenta.end())
          throw InputError("'" + key + "' in 'when' names '" + name + "', which is not one of the leg momenta " +
                           join(leg_momenta, ", ") + ".");
        return static_cast<PosIdx>(it - leg_momenta.begin());
      };

      if (when.contains("momentum")) {
        Elaborator elaborator(theory, {leg_momenta, {}}, theory.pool);
        for (const auto &[name, value] : expect_object(when.at("momentum"), "'momentum' in 'when'").items()) {
          const PosIdx leg = leg_of(name, "momentum");
          const std::string text = as_string(value, "The momentum of '" + name + "' in 'when'");
          Momentum sum = prefixed("In 'momentum' in 'when': ", [&] { return elaborator.momentum(parse_expr(text)); });
          for (Rational &c : sum.coefficients)
            c = -c;
          sum.coefficients[leg] += Rational(1);
          conditions.zero.push_back(std::move(sum));
        }
      }
      if (when.contains("loop"))
        for (const json &value : expect_array(when.at("loop"), "'loop' in 'when'")) {
          const std::string name = as_string(value, "Each entry of 'loop' in 'when'");
          const PosIdx leg = leg_of(name, "loop");
          if (std::ranges::find(conditions.loop, leg) != conditions.loop.end())
            throw InputError("'loop' in 'when' names '" + name + "' twice.");
          conditions.loop.push_back(leg);
        }
      if (conditions.empty()) throw InputError("'when' has no condition.");
      return conditions;
    }

    // A rule with a basis: the kept elements with their dressings over p1..pn
    void read_basis_rule(const json &entry, const Setup &setup, Theory &theory, Rule &rule, const std::string &where)
    {
      prefixed(where, [&] {
        check_keys(
            entry,
            {"object", "fields", "set", "equations", "when", "basis", "groups", "dressings", "inverse_dressings"},
            "a rule with a basis");
      });
      const std::string name = as_string(entry.at("basis"), where + "'basis'");
      rule.basis = prefixed(where, [&] { return &named_basis(name, theory); });
      const Basis &basis = *rule.basis;

      const std::map<std::string, std::string> given =
          entry.contains("groups") ? read_group_names(entry.at("groups"), where) : std::map<std::string, std::string>{};
      const BasisFit fit = prefixed(where, [&] { return fit_basis(basis, setup, rule.fields, given); });
      rule.groups = fit.groups;

      rule.inverse = rule.object == ObjectType::Propagator;
      if (!rule.inverse && entry.contains("inverse_dressings"))
        throw InputError(where + "'inverse_dressings' is only for a Propagator.");
      if (rule.inverse && entry.contains("dressings"))
        throw InputError(
            where +
            "a Propagator takes 'inverse_dressings', the dressings of the two-point function, not 'dressings'.");
      const std::string key = rule.inverse ? "inverse_dressings" : "dressings";
      if (!entry.contains(key))
        throw InputError(where + "give '" + key + "': the kept elements and " +
                         (rule.inverse ? "the dressings of the two-point function." : "their dressings."));
      const std::map<PosIdx, std::string> kept = element_map(entry.at(key), key, basis, where);

      const BoundBasis bound = prefixed(where, [&] { return bind_basis(basis, theory, fit.groups, theory.pool); });
      ElaborationContext dressing_context;
      for (std::size_t n = 1; n <= rule.fields.size(); ++n)
        dressing_context.momenta.push_back("p" + std::to_string(n));
      rule.conditions = prefixed(where, [&] { return read_conditions(entry, dressing_context.momenta, rule, theory); });
      Elaborator elaborator(theory, std::move(dressing_context), theory.pool);
      for (const auto &[k, text] : kept) {
        rule.terms.push_back({k, vertex_of(bound.elements[k], basis, rule.fields, rule.fixed_legs, setup, theory.pool),
                              prefixed(where + "In '" + key + "' of element " + basis.element_label(k) + ": ",
                                       [&] { return elaborator.scalar(parse_expr(text)); })});
      }

      // The basis' free labels go leg by leg, in the order of the basis' indices
      LabelId offset = 0;
      for (std::size_t n = 0; n < basis.legs.size(); ++n) {
        rule.leg_labels.emplace_back(fit.indices[n].size());
        for (std::size_t i = 0; i < fit.indices[n].size(); ++i)
          rule.leg_labels[n][fit.indices[n][i]] = offset + static_cast<LabelId>(i);
        offset += static_cast<LabelId>(fit.indices[n].size());
      }
    }

    // The legs of a rule with an expression
    struct ExprLegs {
      ElaborationContext context;                   // the leg momenta and the labels, leg by leg
      std::vector<std::vector<LabelId>> leg_labels; // per leg, per index of its field: the label's position
    };

    // Per leg a table with its momentum and, by index space, the labels of the field's indices
    ExprLegs read_expr_legs(const json &legs, std::span<const FieldIdx> fields, const Setup &setup,
                            const Theory &theory, const std::string &where)
    {
      expect_array(legs, where + "'legs'");
      if (legs.size() != fields.size())
        throw InputError(where + "there are " + std::to_string(fields.size()) + " fields, but " +
                         std::to_string(legs.size()) + " legs.");

      ExprLegs result;
      for (std::size_t n = 0; n < legs.size(); ++n) {
        const std::string leg = "leg " + std::to_string(n + 1) + " (" + setup.idx_to_field(fields[n]) + ")";
        const json &table = expect_object(legs[n], where + "Each entry of 'legs'");
        if (!table.contains("momentum")) throw InputError(where + leg + " needs a 'momentum'.");
        result.context.momenta.push_back(as_string(table.at("momentum"), where + "The momentum of " + leg));
        result.leg_labels.emplace_back();
        for (Label &label : read_leg_labels(table, fields[n], {"momentum"}, theory, leg, where)) {
          result.leg_labels.back().push_back(static_cast<LabelId>(result.context.labels.size()));
          result.context.labels.push_back(std::move(label));
        }
      }
      return result;
    }

    // A rule given by an expression: its legs name the momentum and the indices of each field, by index space
    void read_expr_rule(const json &entry, const Setup &setup, Theory &theory, Rule &rule, const std::string &where)
    {
      prefixed(where, [&] {
        check_keys(entry, {"object", "fields", "set", "equations", "when", "legs", "expr"},
                   "a rule with an expression");
      });
      if (!entry.contains("legs"))
        throw InputError(where + "'expr' needs 'legs', which name the momentum and indices of each leg.");
      const json &legs = expect_array(entry.at("legs"), where + "'legs'");
      if (legs.size() != rule.fields.size())
        throw InputError(where + "there are " + std::to_string(rule.fields.size()) + " fields, but " +
                         std::to_string(legs.size()) + " legs.");

      ExprLegs read = read_expr_legs(legs, rule.fields, setup, theory, where);
      rule.leg_labels = std::move(read.leg_labels);
      rule.conditions = prefixed(where, [&] { return read_conditions(entry, read.context.momenta, rule, theory); });

      const std::string text = as_string(entry.at("expr"), where + "'expr'");
      Elaborator elaborator(theory, std::move(read.context), theory.pool);
      rule.terms.push_back({0, prefixed(where, [&] { return elaborator.tensor(parse_expr(text)); }), std::nullopt});
    }
  } // namespace

  std::map<std::string, std::string> read_group_names(const json &value, const std::string &where)
  {
    std::map<std::string, std::string> names;
    for (const auto &[formal, group] : expect_object(value, where + "'groups'").items())
      names[formal] = as_string(group, where + "The group for '" + formal + "'");
    return names;
  }

  std::vector<Label> read_leg_labels(const json &table, FieldIdx field, std::initializer_list<std::string_view> other,
                                     const Theory &theory, const std::string &leg, const std::string &where)
  {
    const std::span<const IndexKey> types = prefixed(where, [&] { return theory.field_index_types(field); });
    // The index space a key stands for: its name, or that of a group if the field has one representation of it
    const auto space_of = [&](const std::string &key) {
      std::vector<std::string> spaces;
      for (const IndexKey &type : types) {
        const std::string space = theory.describe(type);
        if (space == key) return space;
        if (type.space == IndexSpace::Group && theory.groups[type.group].name == key &&
            std::ranges::find(spaces, space) == spaces.end())
          spaces.push_back(space);
      }
      if (spaces.empty()) throw InputError(where + leg + " has no " + key + " index.");
      if (spaces.size() > 1)
        throw InputError(where + leg + " has several " + key + " indices: write " +
                         join(spaces, " or ", [](const std::string &space) { return "\"" + space + "\""; }) +
                         " instead of '" + key + "'.");
      return spaces.front();
    };

    // The labels given for each index space, in order
    std::map<std::string, std::vector<std::string>> named;
    std::map<std::string, std::string> key_of; // by index space, the key that named it
    for (const auto &[key, value] : table.items()) {
      if (std::ranges::find(other, key) != other.end()) continue;
      const std::string space = space_of(key);
      if (const auto [it, added] = key_of.emplace(space, key); !added)
        throw InputError(where + leg + " names its " + space + " index twice: as '" + it->second + "' and as '" + key +
                         "'.");
      std::vector<std::string> &labels = named[space];
      if (value.is_array())
        for (const json &label : value)
          labels.push_back(as_string(label, where + "A label of " + leg));
      else
        labels.push_back(as_string(value, where + "The label of " + leg));
    }
    // ... assigned to the field's indices in the field's order
    std::vector<Label> labels;
    std::map<std::string, std::size_t> used;
    for (const IndexKey &type : types) {
      const std::string space = theory.describe(type);
      const auto it = named.find(space);
      const std::size_t k = used[space]++;
      if (it == named.end() || k >= it->second.size())
        throw InputError(where + leg + " does not name its " + space + " index" +
                         (k > 0 ? " number " + std::to_string(k + 1) : "") + ".");
      labels.push_back({it->second[k], type});
    }
    for (const auto &[space, given] : named) {
      if (given.size() > used[space])
        throw InputError(where + leg + " names " + std::to_string(given.size()) + " " + space + " indices, but has " +
                         std::to_string(used[space]) + ".");
    }
    return labels;
  }

  void read_rules(const json &rules, const std::string &file, const Setup &setup, Theory &theory)
  {
    const json &entries = expect_array(rules, "'rule'");
    for (std::size_t r = 0; r < entries.size(); ++r) {
      const json &entry = expect_object(entries[r], "Each [[rule]]");

      // The rule as written, for messages
      std::string object = "?", fields;
      if (entry.contains("object") && entry.at("object").is_string()) object = entry.at("object").get<std::string>();
      if (entry.contains("fields") && entry.at("fields").is_array())
        fields = join(entry.at("fields"), ", ",
                      [](const json &field) { return field.is_string() ? field.get<std::string>() : field.dump(); });
      const std::string number = "rule " + std::to_string(r + 1);
      const std::string where = "In " + number + " (" + object + " of " + fields + "): ";

      if (!entry.contains("object")) throw InputError(where + "'object' is missing.");
      if (!entry.contains("fields")) throw InputError(where + "'fields' is missing.");
      Rule rule;
      rule.place = number + (file.empty() ? "" : " in " + file);
      rule.object = object_type(as_string(entry.at("object"), where + "'object'"), setup, where);
      rule.fixed_legs = static_cast<PosIdx>(setup.fixed_legs(rule.object));
      for (const json &field : expect_array(entry.at("fields"), where + "'fields'"))
        rule.fields.push_back(
            prefixed(where, [&] { return setup.field_to_idx(as_string(field, "Each entry of 'fields'")); }));

      if (entry.contains("set") && entry.contains("equations"))
        throw InputError(where + "give either 'set' or 'equations', not both.");
      if (entry.contains("set")) rule.set = nonempty_string(entry.at("set"), where + "'set'");
      if (entry.contains("equations")) {
        for (const json &equation : expect_array(entry.at("equations"), where + "'equations'")) {
          const std::string name = as_string(equation, where + "Each entry of 'equations'");
          if (std::ranges::find(rule.equations, name) != rule.equations.end())
            throw InputError(where + "'equations' names '" + name + "' twice.");
          rule.equations.push_back(name);
        }
        if (rule.equations.empty()) throw InputError(where + "'equations' is empty.");
      }
      if (entry.contains("basis") == entry.contains("expr")) throw InputError(where + "give either 'basis' or 'expr'.");
      if (entry.contains("basis"))
        read_basis_rule(entry, setup, theory, rule, where);
      else
        read_expr_rule(entry, setup, theory, rule, where);
      prefixed(where, [&] { theory.rules.add(std::move(rule)); });
    }
  }
} // namespace FunKit::input
