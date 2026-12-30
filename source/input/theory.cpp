#include <algorithm>
#include <ranges>
#include <set>
#include <string>
#include <string_view>
#include <utility>

#include "../text.hpp"
#include "expr/parser.hpp"
#include "readers.hpp"
#include "theory/macros.hpp"
#include "theory/theory.hpp"

namespace FunKit::input
{
  namespace
  {
    bool is_builtin_constant(std::string_view name) { return name == "I" || name == "Pi"; }

    // A dimension or rank: a positive integer or the name of a symbol, such as "d"
    ScalarId read_dimension(const json &value, const std::string &what, ScalarPool &pool)
    {
      const std::string expected =
          what + " must be a positive integer or a symbol such as \"d\", got " + describe(value) + ".";
      if (value.is_number_integer()) {
        if (value.get<std::int64_t>() < 1) throw InputError(expected);
        return pool.number(value.get<std::int64_t>());
      }
      if (!value.is_string()) throw InputError(expected);
      const std::string name = value.get<std::string>();
      if (!is_symbol_name(name)) throw InputError(expected);
      if (is_builtin_constant(name)) throw InputError(what + " cannot be the built-in constant " + name + ".");
      return pool.symbol(name);
    }

    // A function with the names of its arguments, such as "ZA[p]", as a call of symbols
    Ast read_function(const std::string &text)
    {
      const auto is_symbol = [](const Ast &node) { return node.kind == AstKind::Symbol; };
      Ast call;
      try {
        call = parse_expr(text);
      } catch (const ParseError &) {
        // Not a call either
      }
      if (call.kind != AstKind::Call || !std::ranges::all_of(call.children, is_symbol))
        throw InputError("The function '" + text +
                         "' in [symbols] must be written with its arguments, e.g. \"ZA[p]\" or \"hS[]\".");
      std::set<std::string> arguments;
      for (const Ast &argument : call.children | std::views::drop(1))
        if (!arguments.insert(argument.text).second)
          throw InputError("The argument '" + argument.text + "' appears twice in the function '" + text + "'.");
      return call;
    }
  } // namespace

  void read_spacetime(const json &table, Theory &theory)
  {
    expect_object(table, "'spacetime'");
    check_keys(table, {"dimension", "heat_bath", "dirac"}, "[spacetime]");
    Spacetime &spacetime = theory.spacetime;
    if (table.contains("dimension"))
      spacetime.dimension = read_dimension(table.at("dimension"), "The spacetime 'dimension'", theory.pool);
    if (table.contains("heat_bath")) spacetime.heat_bath = as_bool(table.at("heat_bath"), "'heat_bath'");
    if (table.contains("dirac")) {
      const json &dirac = expect_object(table.at("dirac"), "'dirac' in [spacetime]");
      check_keys(dirac, {"dimension"}, "'dirac' in [spacetime]");
      if (dirac.contains("dimension"))
        spacetime.dirac_dimension = read_dimension(dirac.at("dimension"), "The Dirac 'dimension'", theory.pool);
    }
  }

  void read_groups(const json &table, Theory &theory)
  {
    expect_object(table, "'groups'");
    for (const auto &[name, entry] : table.items()) {
      const std::string where = "[groups." + name + "]";
      if (!is_symbol_name(name) || is_builtin_constant(name))
        throw InputError("The group name '" + name +
                         "' must be a symbol such as \"colour\", other than the built-in constants I and Pi.");
      expect_object(entry, where);
      check_keys(entry, {"algebra", "N", "explicit"}, where);
      if (!entry.contains("algebra")) throw InputError("Group '" + name + "' needs an 'algebra', such as \"SU\".");

      Group group;
      group.name = name;
      const std::string kind = as_string(entry.at("algebra"), "The 'algebra' of group '" + name + "'");
      group.algebra = find_algebra(kind);
      if (!group.algebra)
        throw InputError("Unknown algebra '" + kind + "' of group '" + name +
                         "' (known: " + join(algebra_kinds(), ", ") + ").");
      if (group.algebra->has_rank()) {
        if (!entry.contains("N")) throw InputError("Group '" + name + "' needs a rank 'N'.");
        group.rank = read_dimension(entry.at("N"), "The rank 'N' of group '" + name + "'", theory.pool);
        if (entry.at("N").is_number_integer()) group.integer_rank = entry.at("N").get<std::int64_t>();
      } else if (entry.contains("N"))
        throw InputError("Group '" + name + "' of algebra " + kind + " has no rank 'N'.");
      if (entry.contains("explicit"))
        group.explicit_components = as_bool(entry.at("explicit"), "'explicit' of group '" + name + "'");
      if (group.explicit_components && !group.integer_rank)
        throw InputError("Group '" + name + "' has explicit components, which need an integer rank 'N'.");
      group.algebra->define(group, theory.pool);
      theory.groups.push_back(std::move(group));
    }
  }

  void read_symbols(const json &table, Theory &theory)
  {
    expect_object(table, "'symbols'");
    check_keys(table, {"parameters", "functions", "symmetric_functions"}, "[symbols]");
    const std::string origin = "[symbols]";
    if (table.contains("parameters"))
      for (const json &entry : expect_array(table.at("parameters"), "'parameters' in [symbols]")) {
        const std::string name = as_string(entry, "A parameter in [symbols]");
        if (!is_symbol_name(name))
          throw InputError("The parameter '" + name + "' in [symbols] must be a symbol such as \"k\".");
        theory.symbols.add_value(name, theory.pool.symbol(name), origin);
      }
    if (table.contains("functions"))
      for (const json &entry : expect_array(table.at("functions"), "'functions' in [symbols]")) {
        const Ast call = read_function(as_string(entry, "A function in [symbols]"));
        const auto slots = std::vector<Slot>(call.children.size() - 1, Slot::of_scalar());
        theory.symbols.add_user(call.children.front().text, HeadKind::Function, {slots}, origin);
      }
    if (table.contains("symmetric_functions")) {
      const std::string where = "'symmetric_functions' in [symbols]";
      for (const json &entry : expect_array(table.at("symmetric_functions"), where)) {
        const std::string name = as_string(entry, "An entry of " + where);
        const Head *function = theory.symbols.find_head(name);
        if (!function || function->kind != HeadKind::Function || function->origin != origin)
          throw InputError(where + " names '" + name + "', which is not the name of a function in [symbols].");
        if (function->forms.front().slots.size() < 2)
          throw InputError("The function '" + name + "' in " + where + " needs at least two arguments.");
        theory.pool.declare_symmetric(name);
      }
    }
  }

  void read_macros(const InputFiles &files, Theory &theory)
  {
    std::vector<MacroText> macros;
    for (const InputFiles::File &file : files.files) {
      if (!file.entries.contains("macros")) continue;
      const std::string where = files.where_in(file);
      prefixed(where, [&] {
        for (const auto &[lhs, rhs] : expect_object(file.entries.at("macros"), "'macros'").items())
          macros.push_back({lhs, as_string(rhs, "The body of the macro '" + lhs + "' in [macros]"), "[macros]", where});
      });
    }
    define_macros(theory, macros);
  }
} // namespace FunKit::input
