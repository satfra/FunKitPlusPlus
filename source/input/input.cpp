#include <algorithm>
#include <memory>
#include <set>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "../text.hpp"
#include "master_equations.hpp"
#include "parse.hpp"
#include "readers.hpp"
#include "theory/theory.hpp"

namespace FunKit
{
  using namespace input;

  namespace
  {
    // [run]
    Options read_options(const json &table)
    {
      Options options;
      expect_object(table, "[run]");
      check_keys(table, {"verbosity", "truncate", "simplify"}, "[run]");
      if (table.contains("verbosity")) options.verbosity = as_int32(table.at("verbosity"), "'verbosity'");
      if (table.contains("truncate")) options.truncate = as_bool(table.at("truncate"), "'truncate'");
      if (table.contains("simplify")) options.simplify = as_bool(table.at("simplify"), "'simplify'");
      return options;
    }

    // [objects]: the object types besides Propagator and GammaN. R, Rdot, S and Phidot, which the master equations of
    // FunKit use, exist without it; declaring one of them replaces it.
    void read_objects(const json &objects, Setup &setup)
    {
      expect_object(objects, "'objects'");
      check_keys(objects, {"correlators", "constant", "fixed_legs"}, "[objects]");
      const auto declared = [&](const std::string &key) {
        std::vector<std::string> names;
        if (objects.contains(key))
          for (const json &name : expect_array(objects.at(key), "'" + key + "'"))
            names.push_back(as_string(name, "Each entry of '" + key + "'"));
        return names;
      };
      std::vector<std::string> correlators = declared("correlators"), constant = declared("constant");
      const auto is_declared = [&](const std::string &name) {
        return std::ranges::find(correlators, name) != correlators.end() ||
               std::ranges::find(constant, name) != constant.end();
      };
      const bool builtin_phidot = !is_declared("Phidot");
      if (builtin_phidot) correlators.push_back("Phidot");
      for (const std::string name : {"R", "Rdot", "S"})
        if (!is_declared(name)) constant.push_back(name);

      // Adds the types and returns the index after the last one
      const auto add_types = [&](const std::vector<std::string> &names) {
        for (const std::string &name : names) {
          if (setup.find_type(name)) throw InputError("The object type '" + name + "' exists already.");
          if (is_master_equation(name))
            throw InputError("'" + name + "' is a master equation; the object type needs another name.");
          setup.objects.push_back(name);
        }
        return predef_correlation_functions + static_cast<Idx>(setup.objects.size());
      };
      setup.correlation_function_end = add_types(correlators);
      setup.ordered_object_end = setup.indexed_object_end = add_types(constant);

      // The last leg of Phidot is the field that flows, not a derivative
      setup.fixed_leg_counts.assign(setup.objects.size(), 0);
      if (builtin_phidot) setup.fixed_leg_counts[setup.type_to_idx("Phidot") - predef_correlation_functions] = 1;
      if (objects.contains("fixed_legs"))
        for (const auto &[type, value] : expect_object(objects.at("fixed_legs"), "'fixed_legs'").items()) {
          const KeyT type_idx = setup.type_to_idx(type);
          if (type_idx < predef_correlation_functions)
            throw InputError("'fixed_legs' cannot be set for '" + type + "'.");
          const Idx count = as_int32(value, "The number of 'fixed_legs' of '" + type + "'");
          if (count < 0) throw InputError("The number of 'fixed_legs' of '" + type + "' must be non-negative.");
          setup.fixed_leg_counts[type_idx - predef_correlation_functions] = count;
        }
    }

    // The lists of fields that an object type can have; none at all for "none", which says that it never occurs, and an
    // empty one for each list without fields. For "rules" they are those with a [[rule]], and the type joins
    // `from_rules`
    std::vector<ObjectFields> read_allowed_fields(const std::string &type, const json &entry, const Setup &setup,
                                                  std::set<KeyT> &from_rules)
    {
      if (!entry.is_string()) return read_object_fields(type, entry, setup);
      if (entry == "none") return {};
      if (entry != "rules")
        throw InputError("The entry for '" + type + "' must be a list of lists of fields, \"rules\" or \"none\", got " +
                         describe(entry) + ".");
      const KeyT type_idx = setup.type_to_idx(type);
      std::vector<ObjectFields> allowed;
      for (std::vector<FieldIdx> &fields : setup.theory->rules.contents(type_idx))
        allowed.push_back({type_idx, std::move(fields)});
      if (allowed.empty())
        throw InputError("The entry for '" + type + "' is \"rules\", but there is no [[rule]] for it. Write " + type +
                         " = \"none\" if it never occurs.");
      from_rules.insert(type_idx);
      return allowed;
    }

    // Whether a list, or the whole entry, is empty
    bool lacks_fields(const std::vector<ObjectFields> &allowed)
    {
      return allowed.empty() ||
             std::ranges::any_of(allowed, [](const ObjectFields &object) { return object.fields.empty(); });
    }

    // [truncation]: per object type, the allowed lists of fields; the tables in it are for read_named_truncations()
    void read_truncation(const json &truncation, Setup &setup, std::set<KeyT> &from_rules)
    {
      for (const auto &[type, entry] : expect_object(truncation, "'truncation'").items()) {
        if (entry.is_object()) continue;
        std::vector<ObjectFields> allowed = read_allowed_fields(type, entry, setup, from_rules);
        if (entry == "none")
          setup.truncation.add_rule(setup.type_to_idx(type), {});
        else if (lacks_fields(allowed))
          throw InputError("The entry for '" + type + "' has an empty list. Write " + type +
                           " = \"none\" if it never occurs, and no entry if it can have all fields.");
        for (ObjectFields &object : allowed)
          setup.truncation.add_rule(object.type_idx, std::move(object.fields));
      }
    }

    // [truncation.<name>]: further ones for the equations that name them. Needs all of [truncation]
    void read_named_truncations(const json &truncation, const Setup &setup,
                                std::map<std::string, std::vector<ObjectFields>> &truncations,
                                std::set<KeyT> &from_rules)
    {
      for (const auto &[name, table] : truncation.items()) {
        if (!table.is_object()) continue;
        if (setup.find_type(name))
          throw InputError("'" + name +
                           "' in [truncation] is an object type and needs a list of lists of fields, not a table.");
        prefixed("In [truncation." + name + "]: ", [&] {
          std::vector<ObjectFields> &further = truncations[name];
          for (const auto &[type, entry] : table.items()) {
            std::vector<ObjectFields> allowed = read_allowed_fields(type, entry, setup, from_rules);
            if (lacks_fields(allowed))
              throw InputError("the entry for '" + type + "' allows no fields, which adds nothing.");
            if (setup.truncation.truncation_rules(allowed.front().type_idx).empty())
              throw InputError("'" + type +
                               "' has no rules in [truncation], so it can have all fields already. If it should have "
                               "only these, and only in some equations, add " +
                               type + " = \"none\" to [truncation].");
            std::ranges::move(allowed, std::back_inserter(further));
          }
        });
      }
    }

    // Throws if a rule is for an equation that has no rules
    void check_equations_of_rules(std::span<const Rule> rules, std::span<const EquationSpec> equations)
    {
      for (const Rule &rule : rules)
        for (const std::string &name : rule.equations) {
          const auto equation = std::ranges::find(equations, name, &EquationSpec::name);
          const std::string where = "'equations' of " + rule.place + " names '" + name + "', ";
          if (equation == equations.end())
            throw InputError(
                where + "but there is no such equation (known: " + join(equations, ", ", &EquationSpec::name) + ").");
          if (!equation->has_diagrams()) throw InputError(where + "which has no rules, as it has no contractions.");
        }
    }

    Input read_entries(const InputFiles &files)
    {
      const json &data = files.merged;
      // Reads the entry `key` of each file by itself. An error is in this file.
      const auto file_by_file = [&](const std::string &key, const auto &read) {
        for (const InputFiles::File &file : files.files)
          if (file.entries.contains(key)) prefixed(files.where_in(file), [&] { read(file.entries.at(key)); });
      };
      // Reads the merged entry `key`, whose parts belong together. An error may be in any file that gives a part.
      const auto merged = [&](const std::string &key, const auto &read) {
        if (data.contains(key)) prefixed(files.where({key}), [&] { read(data.at(key)); });
      };

      for (const InputFiles::File &file : files.files)
        prefixed(files.where_in(file), [&] {
          check_keys(
              file.entries,
              {"equation",       "run",        "spacetime",    "groups",         "symbols",         "macros", "fields",
               "objects",        "truncation", "search_paths", "basis",          "basis_groups",    "rule",   "output",
               "frame",          "form",       "cpp_types",    "argument_lists", "diffrg_settings", "flows",  "kernel",
               "kernel_defaults"},
              "the top level of the input");
        });
      if (!data.contains("equation") || data.at("equation") == json::array())
        throw InputError("There is no [[equation]].");

      Input input;
      Setup &setup = input.setup;
      input.file = files.files.back().name;
      merged("run", [&](const json &table) { input.options = read_options(table); });

      auto theory = std::make_shared<Theory>();
      merged("spacetime", [&](const json &table) { read_spacetime(table, *theory); });
      merged("groups", [&](const json &table) { read_groups(table, *theory); });
      declare_theory_symbols(*theory);
      file_by_file("symbols", [&](const json &table) { read_symbols(table, *theory); });
      read_macros(files, *theory);
      prefixed(files.where({"search_paths"}), [&] { theory->search_roots = search_roots(data, input.file); });
      prefixed(files.where({"basis"}), [&] { read_bases(files, *theory); });
      merged("basis_groups", [&](const json &table) { read_basis_groups(table, *theory); });

      prefixed(files.where({"fields"}), [&] {
        if (data.contains("fields"))
          read_fields(data.at("fields"), setup);
        else
          setup.finalize_fields();
        resolve_fields(setup, *theory);
      });
      setup.theory = theory;

      prefixed(files.where({"objects"}),
               [&] { read_objects(data.contains("objects") ? data.at("objects") : json::object(), setup); });

      // Diagrammatic rules, which may name user object types
      for (const InputFiles::File &file : files.files)
        if (file.entries.contains("rule"))
          prefixed(files.where_in(file), [&] {
            read_rules(file.entries.at("rule"), files.files.size() > 1 ? file.name : "", setup, *theory);
          });

      setup.truncation.initialize(setup);
      file_by_file("truncation",
                   [&](const json &table) { read_truncation(table, setup, input.truncation_from_rules); });
      setup.truncation.finalize();
      SharedEquationInput shared;
      file_by_file("truncation", [&](const json &table) {
        read_named_truncations(table, setup, shared.truncations, input.truncation_from_rules);
      });

      merged("frame", [&](const json &table) { read_frames(table, *theory); });
      shared.kernels = prefixed(files.where({"cpp_types", "argument_lists", "diffrg_settings", "kernel_defaults"}),
                                [&] { return read_shared_kernel_input(data); });
      file_by_file("equation", [&](const json &equations) {
        read_equations(equations, setup, shared, *theory, input.equations, input.kernels);
      });
      check_equations_of_rules(theory->rules.rules(), input.equations);
      file_by_file("kernel", [&](const json &kernels) {
        read_kernels(kernels, input.equations, std::nullopt, *theory, shared.kernels, input.kernels);
      });
      merged("flows", [&](const json &table) { input.flows = read_flows(table, input.file); });
      merged("output", [&](const json &table) { input.output = read_output(table, input.file); });
      prefixed(files.where({"form"}),
               [&] { input.form = read_form(data.contains("form") ? data.at("form") : json(), input.file); });
      for (const KernelSpec &kernel : input.kernels) {
        if (!kernel.diffrg) {
          if (!input.output)
            throw InputError("The kernel '" + kernel.name +
                             "' has no DiFfRG settings, so [output] is needed: where to write it.");
          continue;
        }
        if (!input.flows)
          throw InputError("The kernel '" + kernel.name +
                           "' has DiFfRG settings, so [flows] is needed: the library to write.");
        if (kernel.name == input.flows->name)
          throw InputError("The kernel '" + kernel.name +
                           "' has the name of the flows, whose C++ class it is a member of; rename one of them.");
      }
      if (!input.output && input.kernels.empty())
        for (const EquationSpec &equation : input.equations)
          if (equation.has_diagrams())
            throw InputError("Equation '" + equation.name +
                             "' has contractions, so [output] is needed: where to write its diagrams.");

      return input;
    }
  } // namespace

  std::vector<ObjectFields> input::read_object_fields(const std::string &type, const json &lists, const Setup &setup)
  {
    const KeyT type_idx = setup.type_to_idx(type);
    std::vector<ObjectFields> objects;
    for (const auto &list : expect_array(lists, "The entry for '" + type + "'")) {
      std::vector<FieldIdx> fields;
      for (const auto &name : expect_array(list, "Each entry for '" + type + "'"))
        fields.push_back(setup.field_to_idx(as_string(name, "A field of '" + type + "'")));
      objects.push_back({type_idx, std::move(fields)});
    }
    return objects;
  }

  std::tuple<Setup, FEq> parse(const std::string &filename)
  {
    Input input = read_entries(read_files(filename));
    if (input.equations.size() != 1)
      throw InputError(filename + " has " + std::to_string(input.equations.size()) +
                       " equations; read it with read_input().");
    const ScalarPool &pool = input.setup.theory->pool;
    if (std::ranges::any_of(input.equations[0].factors,
                            [&](ScalarId factor) { return pool.node(factor).kind != ScalarKind::Number; }))
      throw InputError(filename + " has symbolic prefactors; read it with read_input().");
    return {setup_of(input.setup, input.equations[0]), std::move(input.equations[0].terms)};
  }

  Input read_input(const std::string &filename) { return read_entries(read_files(filename)); }
} // namespace FunKit
