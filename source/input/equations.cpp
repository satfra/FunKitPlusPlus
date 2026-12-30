#include <algorithm>
#include <filesystem>
#include <map>
#include <optional>
#include <ranges>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "../text.hpp"
#include "expr/parser.hpp"
#include "readers.hpp"
#include "term_graph.hpp"
#include "theory/bound_basis.hpp"
#include "theory/elaborate.hpp"
#include "theory/theory.hpp"

namespace FunKit::input
{
  namespace
  {
    // The open superindices of the equation, which all terms share, with their fields, the same in every term
    std::map<Idx, FieldIdx> equation_legs(const EquationSpec &equation, const Setup &setup, const std::string &where)
    {
      if (equation.terms.empty()) throw InputError(where + "the equation has no terms.");
      const std::map<Idx, FieldIdx> open = open_sidxs(equation.terms[0]);
      for (const auto &[sidx, field] : open)
        if (field == AnyField)
          throw InputError(where + equation.describe_leg(sidx) + " carries AnyField; open legs need a field.");
      for (const FTerm &term : equation.terms) {
        const std::map<Idx, FieldIdx> other = open_sidxs(term);
        for (const auto &[sidx, field] : open)
          if (other.at(sidx) != field)
            throw InputError(where + equation.describe_leg(sidx) + " carries '" + setup.idx_to_field(field) +
                             "' in one term, but '" + setup.idx_to_field(other.at(sidx)) + "' in another.");
      }
      return open;
    }

    // The open legs (positions in equation.legs) in the order they appear in the first term
    std::vector<PosIdx> derivative_order(const EquationSpec &equation, const std::map<Idx, FieldIdx> &open)
    {
      std::vector<PosIdx> order;
      for (const Object &object : equation.terms[0])
        for (const LegT &leg : object.legs)
          if (open.contains(std::abs(leg.second))) {
            const auto at = std::ranges::find_if(equation.legs, [&](const EquationLeg &open_leg) {
              return open_leg.leg.second == std::abs(leg.second);
            });
            order.push_back(static_cast<PosIdx>(at - equation.legs.begin()));
          }
      return order;
    }

    // The equation's `legs`: each open superindex with its momentum and index names, into equation.legs and
    // equation.context
    void read_legs(const json &value, const std::map<Idx, FieldIdx> &open, const Setup &setup, Theory &theory,
                   EquationSpec &equation, const std::string &where)
    {
      struct Given {
        LegT leg;
        std::string momentum;
        std::vector<Label> labels;
      };
      // The tables with the superindices they are for
      std::vector<std::pair<Idx, const json *>> entries;
      const bool named = !equation.leg_names.empty();
      if (named) {
        for (const auto &[name, table] :
             expect_object(value, where + "'legs' (a table by the names of the legs)").items())
          entries.emplace_back(read_leg(json(name), equation, where + "'legs'"), &table);
        std::ranges::sort(entries); // in the order of the terms, since a table has none
      } else
        for (const json &entry : expect_array(value, where + "'legs'")) {
          expect_object(entry, where + "Each entry of 'legs'");
          if (!entry.contains("superindex")) throw InputError(where + "each entry of 'legs' needs a 'superindex'.");
          entries.emplace_back(read_leg(entry.at("superindex"), equation, where + "A 'superindex' in 'legs'"), &entry);
        }

      std::vector<Given> given;
      for (const auto &[sidx, table] : entries) {
        const std::string leg = "leg " + equation.leg_name(sidx);
        expect_object(*table, where + "The entry of " + leg + " in 'legs'");
        const auto it = open.find(sidx);
        if (it == open.end())
          throw InputError(where + equation.describe_leg(sidx) + " in 'legs' is not open in the equation.");
        if (std::ranges::any_of(given, [&](const Given &g) { return g.leg.second == sidx; }))
          throw InputError(where + "'legs' names " + equation.describe_leg(sidx) + " twice.");
        const std::string leg_of_field = leg + " (" + setup.idx_to_field(it->second) + ")";
        if (!table->contains("momentum")) throw InputError(where + leg_of_field + " needs a 'momentum'.");
        given.push_back(
            {LegT{it->second, it->first}, as_string(table->at("momentum"), where + "The momentum of " + leg_of_field),
             named ? read_leg_labels(*table, it->second, {"momentum"}, theory, leg_of_field, where)
                   : read_leg_labels(*table, it->second, {"superindex", "momentum"}, theory, leg_of_field, where)});
      }
      for (const auto &[sidx, field] : open)
        if (std::ranges::none_of(given, [&](const Given &g) { return g.leg.second == sidx; }))
          throw InputError(where + equation.describe_leg(sidx) + " is open, but not in 'legs'.");

      // The names among the momenta; the other momenta are given in terms of them
      std::vector<Ast> momenta;
      for (const Given &g : given) {
        const Ast &momentum = momenta.emplace_back(prefixed(where, [&] { return parse_expr(g.momentum); }));
        if (momentum.kind != AstKind::Symbol) continue;
        if (is_loop_momentum_name(momentum.text))
          throw InputError(where + "the momentum '" + momentum.text + "' has the name of a loop momentum.");
        std::vector<std::string> &names = equation.context.momenta;
        if (std::ranges::find(names, momentum.text) == names.end()) names.push_back(momentum.text);
      }
      for (const Given &g : given)
        equation.context.labels.insert(equation.context.labels.end(), g.labels.begin(), g.labels.end());
      Elaborator elaborator(theory, equation.context, theory.pool); // checks the names

      Momentum sum;
      sum.coefficients.assign(equation.context.momenta.size(), Rational(0));
      LabelId label = 0;
      for (std::size_t n = 0; n < given.size(); ++n) {
        EquationLeg leg{given[n].leg, {}, {}};
        leg.momentum = prefixed("In equation '" + equation.name + "', the momentum of leg " +
                                    equation.leg_name(leg.leg.second) + ": ",
                                [&] { return elaborator.momentum(momenta[n]); });
        for (std::size_t i = 0; i < sum.coefficients.size(); ++i)
          sum.coefficients[i] = sum.coefficients[i] + leg.momentum.coefficients[i];
        for (std::size_t i = 0; i < given[n].labels.size(); ++i)
          leg.indices.push_back(label++);
        equation.legs.push_back(std::move(leg));
      }
      if (std::ranges::any_of(sum.coefficients, [](const Rational &c) { return c != Rational(0); }))
        throw InputError(where + "the momenta of the legs must add up to zero, but add up to " +
                         to_text(momentum_ast(sum, equation.context.momenta)) + ".");
    }

    std::vector<PosIdx> read_elements(const json &value, const std::string &key, const Basis &basis,
                                      const std::string &where)
    {
      std::vector<PosIdx> elements;
      if (value.is_string() && value.get<std::string>() == "all") {
        for (PosIdx k = 0; k < basis.elements.size(); ++k)
          elements.push_back(k);
        return elements;
      }
      for (const json &entry :
           expect_array(value, where + "'" + key + "' (a list of element numbers or names, or \"all\")")) {
        const std::string name = entry.is_string()
                                     ? entry.get<std::string>()
                                     : std::to_string(as_int64(entry, where + "Each entry of '" + key + "'"));
        elements.push_back(prefixed(where + "In '" + key + "': ", [&] { return find_element(basis, name); }));
      }
      std::ranges::sort(elements);
      if (std::ranges::adjacent_find(elements) != elements.end())
        throw InputError(where + "'" + key + "' names an element twice.");
      if (elements.empty()) throw InputError(where + "'" + key + "' is empty.");
      return elements;
    }

    // The fields basis leg r is checked against: `fields` of the entry if given, else those the basis names, which
    // must all be fields of the theory
    std::vector<FieldIdx> checked_fields(const json &entry, const Basis &basis, const Setup &setup,
                                         const std::string &where)
    {
      std::vector<FieldIdx> fields;
      if (entry.contains("fields")) {
        for (const json &field : expect_array(entry.at("fields"), where + "'fields'"))
          fields.push_back(
              prefixed(where, [&] { return setup.field_to_idx(as_string(field, "Each entry of 'fields'")); }));
        return fields;
      }
      const auto missing = [&] {
        throw InputError(where + "basis '" + basis.name +
                         "' does not name a field of the theory at every leg; give 'fields', the field at each leg.");
      };
      for (const BasisLeg &leg : basis.legs) {
        if (leg.field.empty() || leg.field == "AnyField") missing();
        try {
          fields.push_back(setup.field_to_idx(leg.field));
        } catch (const InputError &) {
          missing();
        }
      }
      return fields;
    }

    // A contraction with a basis, placed on the open legs by `on`
    void read_basis_contract(const json &entry, const Setup &setup, const EquationSpec &equation,
                             ContractSpec &contract, Theory &theory, const std::string &where)
    {
      const bool projector = contract.kind == ContractSpec::Kind::Projector;
      const std::string kind = projector ? "projector" : "vertex";
      prefixed(where, [&] {
        check_keys(
            entry,
            {"name", kind, "diagrams", "groups", "on", "elements", projector ? "keep" : "gram", "fields", "prefactor"},
            "a " + kind + " contraction");
      });

      const std::string name = as_string(entry.at(kind), where + "'" + kind + "'");
      contract.basis = prefixed(where, [&] { return &named_basis(name, theory); });
      const Basis &basis = *contract.basis;

      if (!entry.contains("elements"))
        throw InputError(where + "'elements' is missing: the elements to contract with, or \"all\".");
      contract.elements = read_elements(entry.at("elements"), "elements", basis, where);
      if (projector) {
        contract.keep = entry.contains("keep") ? read_elements(entry.at("keep"), "keep", basis, where)
                                               : read_elements(json("all"), "keep", basis, where);
        for (const PosIdx k : contract.elements)
          if (!std::ranges::binary_search(contract.keep, k))
            throw InputError(where + "element '" + basis.element_label(k) + "' is not among the kept elements.");
      }
      if (entry.contains("gram")) contract.gram = as_bool(entry.at("gram"), where + "'gram'");

      // The placement: basis leg r on the open leg with superindex legs[r]
      if (!entry.contains("on")) throw InputError(where + "'on' is missing: the open leg each basis leg is placed on.");
      const std::string placement =
          "'on' must place the basis legs on the equation's open legs, each once: " +
          join(equation.legs, ", ", [&](const EquationLeg &leg) { return equation.leg_name(leg.leg.second); }) + ".";
      for (const json &value : expect_array(entry.at("on"), where + "'on'")) {
        const Idx sidx = read_leg(value, equation, where + "Each entry of 'on'");
        const auto it =
            std::ranges::find_if(equation.legs, [&](const EquationLeg &leg) { return leg.leg.second == sidx; });
        const auto position = static_cast<PosIdx>(it - equation.legs.begin());
        if (it == equation.legs.end() || std::ranges::find(contract.legs, position) != contract.legs.end())
          throw InputError(where + placement);
        contract.legs.push_back(position);
      }
      if (contract.legs.size() != basis.legs.size())
        throw InputError(where + "basis '" + name + "' has " + std::to_string(basis.legs.size()) +
                         " legs, but 'on' places " + std::to_string(contract.legs.size()) + ".");

      // ... checked against the conjugate pairing: a basis leg contracts with a vertex leg of its field's partner, so
      // it sits on a open leg that carries that partner
      const std::vector<FieldIdx> fields = checked_fields(entry, basis, setup, where);
      if (fields.size() != basis.legs.size())
        throw InputError(where + "'fields' lists " + std::to_string(fields.size()) + " fields, but basis '" + name +
                         "' has " + std::to_string(basis.legs.size()) + " legs.");
      for (std::size_t r = 0; r < fields.size(); ++r) {
        const LegT &placed = equation.legs[contract.legs[r]].leg;
        const FieldIdx partner = setup.partner_field(fields[r]);
        if (placed.first != partner)
          throw InputError(where + "basis leg " + std::to_string(r + 1) + " is placed on " +
                           equation.describe_leg(placed.second) + ", which carries '" +
                           setup.idx_to_field(placed.first) + "', but contracts with a '" +
                           setup.idx_to_field(partner) + "'.");
      }

      // The vertex legs and the sign (ContractSpec::vertex_legs, ContractSpec::sign)
      contract.vertex_legs.resize(fields.size());
      for (std::size_t r = 0; r < fields.size(); ++r) {
        const FieldIdx partner = setup.partner_field(fields[r]);
        const auto k = std::count(fields.begin(), fields.begin() + static_cast<std::ptrdiff_t>(r) + 1, fields[r]);
        std::optional<PosIdx> partner_leg;
        for (std::size_t s = 0, seen = 0; s < fields.size() && !partner_leg; ++s)
          if (fields[s] == partner && std::cmp_equal(++seen, k)) partner_leg = static_cast<PosIdx>(s);
        if (!partner_leg)
          throw InputError(where + "basis '" + name + "' has no '" + setup.idx_to_field(partner) +
                           "' leg to pair basis leg " + std::to_string(r + 1) + " ('" + setup.idx_to_field(fields[r]) +
                           "') with; a basis must hold each field as often as its partner.");
        contract.vertex_legs[*partner_leg] = contract.legs[r];
      }
      std::vector<PosIdx> rank(equation.legs.size()); // of each open leg in derivative order
      for (std::size_t i = 0; i < equation.derivative_order.size(); ++i)
        rank[equation.derivative_order[i]] = static_cast<PosIdx>(i);
      for (std::size_t s = 0; s < fields.size() && !equation.leaves_legs_open(contract); ++s)
        for (std::size_t t = s + 1; t < fields.size(); ++t)
          if (setup.field_props(fields[s]).grassmann && setup.field_props(fields[t]).grassmann &&
              rank[contract.vertex_legs[s]] > rank[contract.vertex_legs[t]])
            contract.sign = -contract.sign;

      // The fit to the fields the basis legs are placed on
      std::vector<FieldIdx> placed;
      for (const PosIdx position : contract.legs)
        placed.push_back(equation.legs[position].leg.first);
      const std::map<std::string, std::string> given =
          entry.contains("groups") ? read_group_names(entry.at("groups"), where) : std::map<std::string, std::string>{};
      contract.fit = prefixed(where, [&] { return fit_basis(basis, setup, placed, given); });
    }

    // The `containing` or `without` of a contraction's `diagrams`, which is `key`
    DiagramFeatures read_diagram_features(const json &table, const std::string &key, const Setup &setup,
                                          const EquationSpec &equation)
    {
      const std::string in_key = "' in '" + key + "'";
      if (expect_object(table, "'" + key + "'").empty()) throw InputError("'" + key + "' is empty.");
      const Truncation &truncation = equation.truncation ? *equation.truncation : setup.truncation;
      DiagramFeatures features;
      for (const auto &[type, lists] : table.items()) {
        if (type == "channel") {
          for (const json &entry : expect_array(lists, "'channel'")) {
            std::vector<Idx> &legs = features.channels.emplace_back();
            for (const json &value : expect_array(entry, "Each entry of 'channel'")) {
              const Idx sidx = read_leg(value, equation, "Each leg in 'channel'");
              const std::string name = equation.describe_leg(sidx);
              if (std::ranges::none_of(equation.legs, [&](const EquationLeg &leg) { return leg.leg.second == sidx; }))
                throw InputError(name + " in 'channel' is not open in the equation.");
              if (std::ranges::find(legs, sidx) != legs.end()) throw InputError("'channel' names " + name + " twice.");
              legs.push_back(sidx);
            }
            if (legs.empty()) throw InputError("an entry of 'channel' has no legs.");
          }
          if (features.channels.empty()) throw InputError("'channel" + in_key + " is empty.");
          continue;
        }
        std::vector<ObjectFields> objects = read_object_fields(type, lists, setup);
        if (objects.empty() ||
            std::ranges::any_of(objects, [](const ObjectFields &object) { return object.fields.empty(); }))
          throw InputError("'" + type + in_key + " has no fields.");
        for (ObjectFields &wanted : objects) {
          Object object{wanted.type_idx, {}};
          for (const FieldIdx field : wanted.fields)
            object.legs.emplace_back(field, 0);
          if (!truncation.in_truncation(object))
            throw InputError("'diagrams' names " + type + " of " +
                             join(wanted.fields, ", ", [&](FieldIdx field) { return setup.idx_to_field(field); }) +
                             ", which is not in the truncation of this equation.");
          features.objects.push_back(std::move(wanted));
        }
      }
      return features;
    }

    // A contraction's `diagrams`
    DiagramSelection read_diagram_selection(const json &table, const Setup &setup, const EquationSpec &equation)
    {
      check_keys(expect_object(table, "'diagrams'"), {"containing", "without"}, "'diagrams'");
      if (table.empty()) throw InputError("'diagrams' needs 'containing' or 'without'.");
      DiagramSelection selection;
      for (const auto &[key, features] : table.items())
        (key == "without" ? selection.without : selection.containing) =
            read_diagram_features(features, key, setup, equation);
      return selection;
    }

    ContractSpec read_contract(const json &entry, const Setup &setup, const EquationSpec &equation, Theory &theory,
                               const std::string &equation_where)
    {
      expect_object(entry, equation_where + "Each [[equation.contract]]");
      if (!entry.contains("name")) throw InputError(equation_where + "an [[equation.contract]] has no 'name'.");
      ContractSpec contract;
      contract.name = as_string(entry.at("name"), equation_where + "A contraction's 'name'");
      const std::string where = "In equation '" + equation.name + "', contraction '" + contract.name + "': ";

      for (const auto &[key, kind] : {std::pair{"projector", ContractSpec::Kind::Projector},
                                      {"vertex", ContractSpec::Kind::Vertex},
                                      {"expr", ContractSpec::Kind::Expr}})
        if (entry.contains(key)) {
          if (contract.kind != ContractSpec::Kind::None)
            throw InputError(where + "give only one of 'projector', 'vertex' and 'expr'.");
          contract.kind = kind;
        }

      if (entry.contains("diagrams"))
        contract.diagrams =
            prefixed(where, [&] { return read_diagram_selection(entry.at("diagrams"), setup, equation); });

      contract.prefactor = theory.pool.number(Rational(1));
      Elaborator elaborator(theory, equation.context, theory.pool);
      switch (contract.kind) {
      case ContractSpec::Kind::Projector:
      case ContractSpec::Kind::Vertex:
        read_basis_contract(entry, setup, equation, contract, theory, where);
        break;
      case ContractSpec::Kind::Expr:
        prefixed(where, [&] { check_keys(entry, {"name", "diagrams", "expr", "prefactor"}, "an expr contraction"); });
        break; // see read_expr()
      case ContractSpec::Kind::None:
        prefixed(where, [&] {
          check_keys(entry, {"name", "diagrams"}, "a contraction without 'projector', 'vertex' or 'expr'");
        });
        if (!equation.symmetries.empty())
          throw InputError(where +
                           "without 'projector', 'vertex' or 'expr' the indices stay open, which an equation with "
                           "symmetries cannot have: they hold only for contractions covariant under them.");
        return contract;
      }

      if (entry.contains("prefactor")) {
        const std::string text = as_string(entry.at("prefactor"), where + "'prefactor'");
        contract.prefactor = prefixed(where + "In 'prefactor': ", [&] { return elaborator.scalar(parse_expr(text)); });
      }
      return contract;
    }

    // The equation's `rules`: sets of [[rule]] entries, of which at most one may be for the same object and momenta
    std::vector<std::string> read_rule_sets(const json &value, const Theory &theory)
    {
      const std::span<const Rule> rules = theory.rules.rules();
      std::vector<std::string> sets;
      for (const json &entry : expect_array(value, "'rules'")) {
        const std::string set = as_string(entry, "Each entry of 'rules'");
        if (set.empty() || std::ranges::find(rules, set, &Rule::set) == rules.end())
          throw InputError("no [[rule]] is in the set '" + set + "'.");
        if (std::ranges::find(sets, set) != sets.end()) throw InputError("'rules' names '" + set + "' twice.");
        sets.push_back(set);
      }
      for (const Rule &rule : rules) {
        const std::vector<PosIdx> found = theory.rules.find(rule.object, rule.fields, {sets});
        for (auto a = found.begin(); a != found.end(); ++a)
          for (auto b = a + 1; b != found.end(); ++b)
            if (rules[*a].conditions == rules[*b].conditions)
              throw InputError(rules[*a].place + " and " + rules[*b].place +
                               " are for the same object, fields and momenta; list only one of their sets.");
      }
      return sets;
    }

    // The equation's `truncation`: names of [truncation.<name>] tables, whose rules are added to the shared ones
    Truncation read_truncation_names(const json &names, const Setup &setup, const SharedEquationInput &shared)
    {
      std::vector<std::string> named;
      std::vector<ObjectFields> rules;
      for (const json &entry : expect_array(names, "'truncation'")) {
        const std::string name = as_string(entry, "Each entry of 'truncation'");
        const auto found = shared.truncations.find(name);
        if (found == shared.truncations.end()) throw InputError("there is no [truncation." + name + "].");
        if (std::ranges::find(named, name) != named.end()) throw InputError("'truncation' names '" + name + "' twice.");
        named.push_back(name);
        rules.insert(rules.end(), found->second.begin(), found->second.end());
      }
      return setup.truncation.extended(rules);
    }

    EquationSpec read_equation(const json &entry, const Setup &setup, const SharedEquationInput &shared, Theory &theory)
    {
      expect_object(entry, "Each [[equation]]");
      if (!entry.contains("name")) throw InputError("An [[equation]] has no 'name'.");
      EquationSpec equation;
      equation.name = as_string(entry.at("name"), "An equation's 'name'");
      check_file_name(equation.name, "equation name");
      const std::string where = "In equation '" + equation.name + "': ";

      prefixed(where, [&] {
        check_keys(
            entry,
            {"name", "truncation", "terms", "symmetries", "legs", "routing_anchor", "rules", "contract", "kernel"},
            "an [[equation]]");
      });
      const bool with_contractions = entry.contains("legs") || entry.contains("contract");
      if (!entry.contains("terms")) throw InputError(where + "'terms' is missing.");
      if (entry.contains("truncation"))
        equation.truncation =
            prefixed(where, [&] { return read_truncation_names(entry.at("truncation"), setup, shared); });
      prefixed(where, [&] { read_terms(entry.at("terms"), setup_of(setup, equation), theory, equation); });
      if (entry.contains("symmetries"))
        equation.symmetries = prefixed(where, [&] { return read_symmetries(entry.at("symmetries"), equation); });
      else
        equation.symmetries.finalize();
      if (entry.contains("routing_anchor")) {
        if (!with_contractions)
          throw InputError(where + "'routing_anchor' needs contractions: without them, the equation is not routed.");
        equation.routing_anchor = as_string(entry.at("routing_anchor"), where + "'routing_anchor'");
        if (std::ranges::find(setup.objects, equation.routing_anchor) == setup.objects.end())
          throw InputError(where + "the routing anchor '" + equation.routing_anchor +
                           "' is not an object type; declare it in [objects].");
      }
      if (entry.contains("rules")) {
        if (!with_contractions)
          throw InputError(where + "'rules' needs contractions: without them, the equation has no rules.");
        equation.rules = prefixed(where, [&] { return read_rule_sets(entry.at("rules"), theory); });
      }
      if (entry.contains("kernel") && !with_contractions)
        throw InputError(where + "an [[equation.kernel]] needs contractions.");
      if (!with_contractions) return equation; // stays in superindices

      const std::map<Idx, FieldIdx> open = equation_legs(equation, setup, where);
      if (!entry.contains("legs"))
        throw InputError(where + "'legs' is missing: name the momentum and indices of each open superindex.");
      read_legs(entry.at("legs"), open, setup, theory, equation, where);
      equation.derivative_order = derivative_order(equation, open);

      std::vector<LegT> legs;
      for (const EquationLeg &leg : equation.legs)
        legs.push_back(leg.leg);
      prefixed(where, [&] { // checks them
        equation.symmetries.build(setup, legs);
        equation.symmetries.exchange_groups(setup, legs);
      });

      if (!entry.contains("contract")) throw InputError(where + "there is no [[equation.contract]].");
      const json &contracts = expect_array(entry.at("contract"), where + "[[equation.contract]]");
      if (contracts.empty()) throw InputError(where + "there is no [[equation.contract]].");
      std::set<std::string> names;
      for (const json &contract : contracts) {
        equation.contracts.push_back(read_contract(contract, setup, equation, theory, where));
        if (!names.insert(equation.contracts.back().name).second)
          throw InputError(where + "two contractions are named '" + equation.contracts.back().name + "'.");
      }
      // The expressions may refer to any of them
      for (std::size_t c = 0; c < contracts.size(); ++c) {
        ContractSpec &contract = equation.contracts[c];
        if (contract.kind != ContractSpec::Kind::Expr) continue;
        prefixed("In equation '" + equation.name + "', contraction '" + contract.name + "': ",
                 [&] { read_expr(as_string(contracts[c].at("expr"), "'expr'"), equation, contract, theory); });
      }
      return equation;
    }
  } // namespace

  void read_equations(const json &entries, const Setup &setup, const SharedEquationInput &shared, Theory &theory,
                      std::vector<EquationSpec> &equations, std::vector<KernelSpec> &kernels)
  {
    for (const json &entry : expect_array(entries, "[[equation]]")) {
      EquationSpec equation = read_equation(entry, setup, shared, theory);
      if (std::ranges::find(equations, equation.name, &EquationSpec::name) != equations.end())
        throw InputError("Two equations are named '" + equation.name + "'.");
      equations.push_back(std::move(equation));
      if (entry.contains("kernel"))
        read_kernels(entry.at("kernel"), equations, static_cast<PosIdx>(equations.size() - 1), theory, shared.kernels,
                     kernels);
    }
  }

  OutputSpec read_output(const json &output, const std::string &filename)
  {
    expect_object(output, "[output]");
    check_keys(output, {"dir", "formats"}, "[output]");
    if (!output.contains("dir")) throw InputError("[output] needs 'dir', the directory the results are written to.");
    OutputSpec spec;
    spec.dir = from_file(filename, nonempty_string(output.at("dir"), "'dir' in [output]")).string();
    if (!output.contains("formats")) return spec;
    for (const json &format : expect_array(output.at("formats"), "'formats' in [output]")) {
      const std::string name = as_string(format, "Each entry of 'formats'");
      if (name == "wl")
        spec.wl = true;
      else if (name == "json")
        spec.json = true;
      else
        throw InputError("'formats' may contain \"wl\" and \"json\", got \"" + name + "\".");
    }
    if (!spec.wl && !spec.json) throw InputError("'formats' in [output] is empty.");
    return spec;
  }

  FormOptions read_form(const json &form, const std::string &filename)
  {
    FormOptions options;
    options.directory = from_file(filename, "form_cache");
    if (form.is_null()) return options;
    expect_object(form, "[form]");
    check_keys(form, {"executable", "dir", "processes"}, "[form]");
    const auto text = [&](const char *key) {
      return nonempty_string(form.at(key), "'" + std::string(key) + "' in [form]");
    };
    if (form.contains("executable")) {
      options.executable = text("executable");
      // Without a '/', it is a name on the PATH. Absolute, as ./form next to the input file would become such a name.
      if (options.executable.find('/') != std::string::npos)
        options.executable = std::filesystem::absolute(from_file(filename, options.executable)).string();
    }
    if (form.contains("dir")) options.directory = from_file(filename, text("dir"));
    if (form.contains("processes")) {
      options.processes = as_int32(form.at("processes"), "'processes' in [form]");
      if (options.processes < 1) throw InputError("'processes' in [form] must be at least 1.");
    }
    return options;
  }
} // namespace FunKit::input
