#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "../text.hpp"
#include "expr/parser.hpp"
#include "parse.hpp"
#include "readers.hpp"
#include "theory/theory.hpp"

namespace FunKit::input
{
  namespace fs = std::filesystem;

  namespace
  {
    // A product of a rational coefficient and the factors that are not numbers
    struct Monomial {
      Rational coefficient;
      std::vector<const Ast *> factors;
    };

    std::optional<Rational> integer_power(Rational base, std::int64_t exponent)
    {
      if (exponent < -64 || exponent > 64) return std::nullopt;
      Rational result(1);
      for (std::int64_t i = 0; i < (exponent < 0 ? -exponent : exponent); ++i)
        result *= base;
      return exponent < 0 ? Rational(1) / result : result;
    }

    // `ast` multiplied out into monomials with rational coefficients, whose factors are symbols and calls.
    // Nothing if it holds anything else: decimals, lists, or powers that are not powers of numbers.
    std::optional<std::vector<Monomial>> monomials(const Ast &ast)
    {
      switch (ast.kind) {
      case AstKind::Integer:
        return std::vector<Monomial>{{Rational::parse(ast.text), {}}};
      case AstKind::Symbol:
      case AstKind::Call:
        return std::vector<Monomial>{{Rational(1), {&ast}}};
      case AstKind::Plus: {
        std::vector<Monomial> sum;
        for (const Ast &child : ast.children) {
          auto terms = monomials(child);
          if (!terms) return std::nullopt;
          sum.insert(sum.end(), terms->begin(), terms->end());
        }
        return sum;
      }
      case AstKind::Neg: {
        auto terms = monomials(ast.children[0]);
        if (terms)
          for (Monomial &term : *terms)
            term.coefficient = -term.coefficient;
        return terms;
      }
      case AstKind::Times: {
        std::vector<Monomial> product{{Rational(1), {}}};
        for (const Ast &child : ast.children) {
          const auto terms = monomials(child);
          if (!terms) return std::nullopt;
          std::vector<Monomial> next;
          for (const Monomial &left : product)
            for (const Monomial &right : *terms) {
              Monomial term{left.coefficient * right.coefficient, left.factors};
              term.factors.insert(term.factors.end(), right.factors.begin(), right.factors.end());
              next.push_back(std::move(term));
            }
          product = std::move(next);
        }
        return product;
      }
      case AstKind::Power: {
        const auto base = monomials(ast.children[0]);
        const Ast &exponent = ast.children[1];
        if (!base || base->size() != 1 || !base->front().factors.empty() || exponent.kind != AstKind::Integer)
          return std::nullopt;
        const Rational e = Rational::parse(exponent.text);
        const auto value = integer_power(base->front().coefficient, e.num());
        if (!value) return std::nullopt;
        return std::vector<Monomial>{{*value, {}}};
      }
      default:
        return std::nullopt;
      }
    }

    // groups = { color = "SU", ... }: each formal group with the representations of its kind
    std::vector<FormalGroup> read_formal_groups(const json &value, const std::string &basis)
    {
      std::vector<FormalGroup> groups;
      for (const auto &[name, kind_value] : expect_object(value, "'groups' of basis '" + basis + "'").items()) {
        if (!is_symbol_name(name) || name.find('$') != std::string::npos)
          throw InputError("The formal group '" + name + "' of basis '" + basis + "' must be a symbol without '$'.");
        const std::string of_group = "the formal group '" + name + "' of basis '" + basis + "'";
        // An algebra name, or a table with the algebra and requirements on the group
        const json *table = nullptr;
        std::string kind;
        if (kind_value.is_string())
          kind = kind_value.get<std::string>();
        else if (kind_value.is_object()) {
          table = &kind_value;
          check_keys(*table, {"algebra", "N", "explicit"}, of_group);
          if (!table->contains("algebra"))
            throw InputError("The formal group '" + name + "' of basis '" + basis + "' needs an 'algebra'.");
          kind = as_string(table->at("algebra"), "The algebra of " + of_group);
        } else
          throw InputError("The formal group '" + name + "' of basis '" + basis +
                           "' must be an algebra name or a table such as { algebra = \"SU\", N = 3 }, got " +
                           describe(kind_value) + ".");
        const Algebra *algebra = find_algebra(kind);
        if (!algebra)
          throw InputError("The formal group '" + name + "' of basis '" + basis + "' has the unknown algebra '" + kind +
                           "'. Known: " + join(algebra_kinds(), ", ") + ".");
        // The representations of a kind do not depend on the rank, so a symbolic one serves to list them
        ScalarPool pool;
        Group probe;
        probe.name = name;
        probe.algebra = algebra;
        probe.rank = algebra->has_rank() ? pool.symbol("N") : pool.number(0);
        algebra->define(probe, pool);
        FormalGroup group{name, algebra, {}, std::nullopt, false};
        for (const Representation &representation : probe.representations)
          group.representations.push_back(representation.name);
        if (table && table->contains("N")) {
          if (!algebra->has_rank())
            throw InputError("The formal group '" + name + "' of basis '" + basis + "' has the algebra " + kind +
                             ", which has no rank.");
          const json &rank = table->at("N");
          if (!rank.is_number_integer() || rank.get<std::int64_t>() < 1)
            throw InputError("The rank N of " + of_group + " must be a positive integer, got " + describe(rank) + ".");
          group.rank = rank.get<std::int64_t>();
        }
        if (table && table->contains("explicit"))
          group.explicit_components = as_bool(table->at("explicit"), "'explicit' of " + of_group);
        groups.push_back(std::move(group));
      }
      return groups;
    }

    // "Lorentz", "Dirac" or "rep(group)" for a formal group
    BasisIndexType read_index_type(const json &value, const std::vector<FormalGroup> &groups, const std::string &where)
    {
      const std::string text = as_string(value, "An index type of " + where);
      if (text == "Lorentz") return {IndexSpace::Lorentz, "", ""};
      if (text == "Dirac") return {IndexSpace::Dirac, "", ""};
      const auto open = text.find('(');
      const std::string representation = text.substr(0, open);
      const std::string group = open == std::string::npos ? "" : text.substr(open + 1, text.size() - open - 2);
      if (open == std::string::npos || text.back() != ')' || !is_symbol_name(representation) || !is_symbol_name(group))
        throw InputError(where + ": the index type '" + text +
                         "' must be \"Lorentz\", \"Dirac\" or a representation of a group, such as \"adj(color)\".");
      for (const FormalGroup &formal : groups) {
        if (formal.name != group) continue;
        for (const std::string &known : formal.representations)
          if (known == representation) return {IndexSpace::Group, group, representation};
        const std::string known = join(formal.representations, ", ");
        throw InputError(where + ": the group '" + group + "' (" + std::string(formal.algebra->kind()) +
                         ") has no representation '" + representation + "'; it has " +
                         (known.empty() ? "none" : known) + ".");
      }
      throw InputError(where + ": the index type '" + text + "' names '" + group +
                       "', which is not one of its groups.");
    }

    std::vector<BasisLeg> read_legs(const json &value, const std::vector<FormalGroup> &groups, const std::string &basis)
    {
      std::vector<BasisLeg> legs;
      std::set<std::string> names;
      const auto add_name = [&](const std::string &name, const std::string &where, const std::string &what) {
        if (!is_symbol_name(name) || name.find('$') != std::string::npos)
          throw InputError(where + ": the " + what + " '" + name + "' must be a symbol without '$'.");
        for (const FormalGroup &group : groups)
          if (group.name == name)
            throw InputError(where + ": the " + what + " '" + name + "' is also the name of a group.");
        if (!names.insert(name).second)
          throw InputError("The name '" + name + "' appears twice in the legs of basis '" + basis + "'.");
      };
      for (const json &entry : expect_array(value, "'legs' of basis '" + basis + "'")) {
        const std::string where = "Leg " + std::to_string(legs.size() + 1) + " of basis '" + basis + "'";
        expect_object(entry, where);
        check_keys(entry, {"momentum", "indices", "types"}, where);
        if (!entry.contains("momentum")) throw InputError(where + " needs a 'momentum'.");
        BasisLeg leg;
        leg.momentum = as_string(entry.at("momentum"), "The momentum of " + where);
        add_name(leg.momentum, where, "momentum");
        // The TOML has the labels and the types as two arrays of equal length
        const json no_entries = json::array();
        const json &labels =
            entry.contains("indices") ? expect_array(entry.at("indices"), "The indices of " + where) : no_entries;
        const json &types =
            entry.contains("types") ? expect_array(entry.at("types"), "The types of " + where) : no_entries;
        if (labels.size() != types.size())
          throw InputError(where + " has " + std::to_string(labels.size()) + " indices, but " +
                           std::to_string(types.size()) + " types.");
        for (std::size_t i = 0; i < labels.size(); ++i) {
          BasisIndex index{as_string(labels[i], "An index of " + where), read_index_type(types[i], groups, where)};
          add_name(index.label, where, "index");
          leg.indices.push_back(std::move(index));
        }
        legs.push_back(std::move(leg));
      }
      return legs;
    }

    // momentum_conservation = { p1 = "-p2 - p3" }: the leg whose momentum is minus the sum of the others
    std::optional<PosIdx> read_momentum_conservation(const json &value, const std::vector<BasisLeg> &legs,
                                                     const std::string &basis)
    {
      const std::string where = "'momentum_conservation' of basis '" + basis + "'";
      expect_object(value, where);
      if (value.empty()) return std::nullopt;
      if (value.size() != 1)
        throw InputError(where + " must name at most one momentum, got " + std::to_string(value.size()) + ".");
      const auto &[name, rhs] = *value.items().begin();
      std::optional<PosIdx> dependent;
      std::string expected;
      for (PosIdx i = 0; i < legs.size(); ++i)
        if (legs[i].momentum == name)
          dependent = i;
        else
          expected += (expected.empty() ? "-" : " - ") + legs[i].momentum;
      if (!dependent) throw InputError(where + " names '" + name + "', which is not the momentum of a leg.");

      Ast ast;
      try {
        ast = parse_expr(as_string(rhs, where));
      } catch (const ParseError &error) {
        throw InputError(where + ": " + error.what());
      }
      // The coefficient of each leg momentum, which must be -1 for the others and 0 for the dependent one
      std::vector<Rational> coefficients(legs.size(), Rational(0));
      bool linear = true;
      if (const auto terms = monomials(ast))
        for (const Monomial &term : *terms) {
          if (term.factors.empty() && term.coefficient == Rational(0)) continue;
          bool found = false;
          if (term.factors.size() == 1 && term.factors[0]->kind == AstKind::Symbol)
            for (std::size_t i = 0; i < legs.size(); ++i)
              if (legs[i].momentum == term.factors[0]->text) {
                coefficients[i] += term.coefficient;
                found = true;
              }
          linear = linear && found;
        }
      else
        linear = false;
      for (std::size_t i = 0; i < legs.size(); ++i)
        linear = linear && coefficients[i] == Rational(i == *dependent ? 0 : -1);
      if (!linear)
        throw InputError(where + " must give " + name + " as minus the sum of the other leg momenta, " +
                         (expected.empty() ? "0" : expected) + ", got " + to_text(ast) + ".");
      return dependent;
    }
  } // namespace

  Basis read_basis(const std::string &name, const json &table, const std::string &origin)
  {
    check_basis_name(name);
    const std::string where = "[basis." + name + "]";
    expect_object(table, where);
    for (const char *inferred : {"vertex_structure", "inner_product", "canonical_product"})
      if (table.contains(inferred))
        throw InputError(
            "Basis '" + name + "' gives '" + inferred +
            "', but the vertex and the products of elements follow from the fields at the legs; remove it.");
    check_keys(table,
               {"description", "author", "fields", "groups", "heat_bath", "legs", "momentum_conservation",
                "vertex_basis", "elements", "names"},
               where);

    Basis basis;
    basis.name = name;
    basis.origin = origin;
    const std::string of_basis = " of basis '" + name + "'";
    if (table.contains("description"))
      basis.description = as_string(table.at("description"), "'description'" + of_basis);
    if (table.contains("author")) basis.author = as_string(table.at("author"), "'author'" + of_basis);
    if (table.contains("groups")) basis.groups = read_formal_groups(table.at("groups"), name);

    if (!table.contains("legs")) throw InputError("Basis '" + name + "' needs 'legs'.");
    basis.legs = read_legs(table.at("legs"), basis.groups, name);
    if (table.contains("fields")) {
      const json &fields = expect_array(table.at("fields"), "'fields'" + of_basis);
      if (fields.size() != basis.legs.size())
        throw InputError("Basis '" + name + "' has " + std::to_string(basis.legs.size()) +
                         " legs, but 'fields' lists " + std::to_string(fields.size()) + ".");
      for (std::size_t i = 0; i < fields.size(); ++i)
        basis.legs[i].field = as_string(fields[i], "A field in 'fields'" + of_basis);
    }
    if (table.contains("momentum_conservation"))
      basis.dependent_momentum = read_momentum_conservation(table.at("momentum_conservation"), basis.legs, name);

    if (table.contains("heat_bath")) basis.heat_bath = as_bool(table.at("heat_bath"), "'heat_bath'" + of_basis);
    if (table.contains("vertex_basis"))
      basis.vertex_basis = as_bool(table.at("vertex_basis"), "'vertex_basis'" + of_basis);

    if (!table.contains("elements") || expect_array(table.at("elements"), "'elements'" + of_basis).empty())
      throw InputError("Basis '" + name + "' needs 'elements'.");
    for (const json &element : table.at("elements")) {
      const std::string element_where = "Element " + std::to_string(basis.elements.size() + 1) + of_basis;
      try {
        basis.elements.push_back(parse_expr(as_string(element, element_where)));
      } catch (const ParseError &error) {
        throw InputError(element_where + ": " + error.what());
      }
    }
    if (table.contains("names")) {
      const json &names = expect_array(table.at("names"), "'names'" + of_basis);
      if (names.size() != basis.elements.size())
        throw InputError("Basis '" + name + "' has " + std::to_string(basis.elements.size()) +
                         " elements, but 'names' lists " + std::to_string(names.size()) + ".");
      for (const json &entry : names) {
        const std::string element = as_string(entry, "Each entry of 'names'" + of_basis);
        if (!is_symbol_name(element) || element.find('$') != std::string::npos)
          throw InputError("The name '" + element + "' of an element" + of_basis + " must be a symbol without '$'.");
        if (std::ranges::find(basis.element_names, element) != basis.element_names.end())
          throw InputError("'names'" + of_basis + " lists '" + element + "' twice.");
        basis.element_names.push_back(element);
      }
    }
    return basis;
  }

  PosIdx find_element(const Basis &basis, const std::string &name)
  {
    std::vector<std::string> labels;
    for (PosIdx k = 0; k < basis.elements.size(); ++k) {
      labels.push_back(basis.element_label(k));
      if (name == labels.back() || name == std::to_string(k + 1)) return k;
    }
    throw InputError("basis '" + basis.name + "' has no element '" + name + "' (it has: " + join(labels, ", ") + ").");
  }

  void read_bases(const InputFiles &input, Theory &theory)
  {
    if (!input.merged.contains("basis")) return;
    for (const auto &[name, table] : expect_object(input.merged.at("basis"), "'basis'").items())
      theory.bases.push_back(read_basis(name, table, join(input.giving({"basis", name}), ", ")));
  }

  void read_basis_groups(const json &table, Theory &theory)
  {
    const std::string where = "In [basis_groups]: ";
    for (const auto &[formal, name] : read_group_names(table, where)) {
      const auto group = theory.find_group(name);
      if (!group) throw InputError(where + "'" + name + "' is not a group of the theory.");
      theory.basis_groups.emplace(formal, *group);
    }
  }

  const Basis &named_basis(const std::string &name, Theory &theory)
  {
    if (const Basis *known = theory.find_basis(name)) return *known;
    check_basis_name(name);
    const std::string filename = find_file(name, "basis", "bases", theory.search_roots).string();
    return theory.bases.emplace_back(read_basis_file(filename));
  }
} // namespace FunKit::input

namespace FunKit
{
  using namespace input;

  Basis read_basis_file(const std::string &filename)
  {
    const std::string name = fs::path(filename).stem().string();
    check_basis_name(name);
    const json file = read_tree(filename);
    if (!file.is_object() || file.size() != 1 || !file.contains("basis") || !file.at("basis").is_object() ||
        file.at("basis").size() != 1 || !file.at("basis").contains(name))
      throw InputError(filename + " must define the basis '" + name + "' and nothing else, as [basis." + name + "].");
    return read_basis(name, file.at("basis").at(name), filename);
  }
} // namespace FunKit
