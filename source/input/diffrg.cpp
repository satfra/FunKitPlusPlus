#include <algorithm>
#include <cstddef>
#include <optional>
#include <ranges>
#include <string>
#include <string_view>
#include <vector>

#include "../dependency_order.hpp"
#include "../text.hpp"
#include "readers.hpp"
#include "theory/symbols.hpp"

namespace FunKit::input
{
  namespace
  {
    // The C++ type that `name` stands for, or `name` itself if it is written as one. A bare name must be known, so that
    // a typo is found here.
    std::optional<std::string> cpp_type(const std::string &name, const SharedKernelInput &shared)
    {
      if (const auto it = shared.types.find(name); it != shared.types.end()) return it->second;
      if (name.find_first_of("<:") != std::string::npos) return name;
      return std::nullopt;
    }

    std::string argument_type(const std::string &name, const SharedKernelInput &shared)
    {
      if (is_number_type(name)) return name;
      if (const auto type = cpp_type(name, shared)) return *type;
      throw InputError("the type '" + name + "' is not in [cpp_types], nor is it one of " + join(number_types, ", ") +
                       " or a C++ type with '<' or '::'.");
    }

    // The type for the entry `name` of the key `key` in 'diffrg'
    std::string class_type(const std::string &name, const std::string &key, const SharedKernelInput &shared)
    {
      if (const auto type = cpp_type(name, shared)) return *type;
      throw InputError("'" + name + "' in '" + key + "' is not in [cpp_types], nor a C++ type with '<' or '::'.");
    }

    std::vector<std::string> strings(const json &value, const std::string &what)
    {
      std::vector<std::string> result;
      for (const json &entry : expect_array(value, what))
        result.push_back(nonempty_string(entry, "An entry of " + what));
      return result;
    }

    [[noreturn]] void fail_list(const std::string &name, const std::vector<std::string> &names)
    {
      throw InputError("there is no list '" + name + "' (there are: " + join(names, ", ") + ").");
    }

    void check_settings_keys(const json &table, const std::string &where)
    {
      check_keys(table, {"settings", "integrator", "coordinates", "execution", "number", "regulator", "map_points"},
                 where);
    }
  } // namespace

  std::vector<KernelArgument> read_arguments(const json &entries, const SharedKernelInput &shared)
  {
    std::vector<KernelArgument> result;
    const auto add = [&](KernelArgument argument) {
      if (std::ranges::find(result, argument.name, &KernelArgument::name) != result.end())
        throw InputError("the argument '" + argument.name + "' appears twice.");
      result.push_back(std::move(argument));
    };
    for (const json &entry : entries) {
      if (entry.is_string()) {
        add({.name = entry.get<std::string>()});
        continue;
      }
      if (!entry.is_object())
        throw InputError("an entry must be a name, { names, type } or { list }, got " + describe(entry) + ".");
      if (entry.contains("list")) {
        check_keys(entry, {"list"}, "an entry with 'list'");
        const std::string name = as_string(entry.at("list"), "'list'");
        const auto list = shared.lists.find(name);
        if (list == shared.lists.end()) {
          const auto names = std::views::keys(shared.lists);
          fail_list(name, {names.begin(), names.end()});
        }
        for (const KernelArgument &argument : list->second)
          add(argument);
        continue;
      }
      check_keys(entry, {"names", "type", "shared_grid", "differentiable"}, "an entry with 'names'");
      if (!entry.contains("names")) throw InputError("an entry needs 'names' or 'list'.");
      const std::vector<std::string> names = strings(entry.at("names"), "'names'");
      if (names.empty()) throw InputError("'names' is empty.");
      if (!entry.contains("type")) throw InputError("'type' is missing for " + join(names, ", ") + ".");
      const std::string type = argument_type(as_string(entry.at("type"), "'type'"), shared);
      std::string shared_grid;
      if (entry.contains("shared_grid")) {
        shared_grid = nonempty_string(entry.at("shared_grid"), "'shared_grid'");
        if (is_number_type(type)) throw InputError("'shared_grid' needs an interpolator, not the type " + type + ".");
      }
      const bool differentiable =
          entry.contains("differentiable") && as_bool(entry.at("differentiable"), "'differentiable'");
      if (differentiable && type != "double")
        throw InputError("'differentiable' needs the type double, not " + type + ".");
      for (const std::string &name : names)
        add({name, type, shared_grid, differentiable});
    }
    return result;
  }

  namespace
  {
    // [argument_lists]: name -> entries, which may refer to other lists of the table
    void read_argument_lists(const json &table, SharedKernelInput &shared)
    {
      std::vector<std::string> names;
      for (const auto &[name, entries] : expect_object(table, "[argument_lists]").items())
        names.push_back(name);
      const auto in_list = [](const std::string &name) { return "In [argument_lists], '" + name + "': "; };

      std::vector<std::vector<std::size_t>> uses;
      for (const std::string &name : names) {
        uses.emplace_back();
        prefixed(in_list(name), [&] {
          for (const json &entry : expect_array(table.at(name), "the list")) {
            if (!entry.is_object() || !entry.contains("list")) continue;
            const std::string other = as_string(entry.at("list"), "'list'");
            const auto it = std::ranges::find(names, other);
            if (it == names.end()) fail_list(other, names);
            uses.back().push_back(static_cast<std::size_t>(it - names.begin()));
          }
        });
      }
      for (const std::size_t i : dependency_order(names, uses, "[argument_lists]"))
        shared.lists.emplace(names[i],
                             prefixed(in_list(names[i]), [&] { return read_arguments(table.at(names[i]), shared); }));
    }
  } // namespace

  SharedKernelInput read_shared_kernel_input(const json &data)
  {
    SharedKernelInput shared;
    if (data.contains("cpp_types"))
      for (const auto &[name, type] : expect_object(data.at("cpp_types"), "[cpp_types]").items()) {
        const std::string what = "'" + name + "' in [cpp_types]";
        if (is_number_type(name)) throw InputError(what + " is a C++ type already.");
        shared.types.emplace(name, nonempty_string(type, what));
      }
    if (data.contains("argument_lists")) read_argument_lists(data.at("argument_lists"), shared);
    if (data.contains("diffrg_settings"))
      for (const auto &[name, table] : expect_object(data.at("diffrg_settings"), "[diffrg_settings]").items()) {
        const std::string where = "[diffrg_settings." + name + "]";
        check_settings_keys(expect_object(table, where), where);
        if (table.contains("settings")) throw InputError(where + " cannot refer to other settings.");
        shared.settings.emplace(name, table);
      }
    if (data.contains("kernel_defaults")) {
      const std::string where = "[kernel_defaults]";
      shared.defaults = expect_object(data.at("kernel_defaults"), where);
      check_keys(shared.defaults, {"backend", "frame", "values", "arguments", "diffrg"}, where);
      for (const char *key : {"values", "diffrg"})
        if (shared.defaults.contains(key))
          expect_object(shared.defaults.at(key), "'" + std::string(key) + "' in " + where);
      if (shared.defaults.contains("diffrg")) check_settings_keys(shared.defaults.at("diffrg"), "'diffrg' in " + where);
    }
    return shared;
  }

  DiffrgSettings read_diffrg_settings(const json &table, const KernelSpec &kernel, const SymbolTable &symbols,
                                      const SharedKernelInput &shared)
  {
    check_settings_keys(expect_object(table, "'diffrg'"), "'diffrg'");
    json merged = shared.defaults.value("diffrg", json::object());
    if (table.contains("settings")) merged["settings"] = table.at("settings");
    if (merged.contains("settings")) {
      const std::string name = as_string(merged.at("settings"), "'settings' in 'diffrg'");
      const auto named = shared.settings.find(name);
      if (named == shared.settings.end()) throw InputError("there are no [diffrg_settings." + name + "].");
      merged.update(named->second);
    }
    merged.update(table);

    const auto what = [](const std::string &key) { return "'" + key + "' in 'diffrg'"; };
    const auto value = [&](const std::string &key) -> const json & {
      if (!merged.contains(key)) throw InputError("'" + key + "' is missing in 'diffrg'.");
      return merged.at(key);
    };
    DiffrgSettings settings;
    settings.integrator = nonempty_string(value("integrator"), what("integrator"));
    for (const std::string &name : strings(value("coordinates"), what("coordinates")))
      settings.coordinates.push_back(class_type(name, "coordinates", shared));
    settings.regulator = class_type(nonempty_string(value("regulator"), what("regulator")), "regulator", shared);
    if (merged.contains("map_points")) settings.map_points = as_bool(merged.at("map_points"), what("map_points"));

    const std::string execution = as_string(value("execution"), what("execution"));
    using enum DiffrgSettings::Execution;
    if (execution == "GPU")
      settings.execution = Gpu;
    else if (execution == "TBB")
      settings.execution = Tbb;
    else if (execution == "Threads")
      settings.execution = Threads;
    else
      throw InputError(what("execution") + " must be \"GPU\", \"TBB\" or \"Threads\", got \"" + execution + "\".");

    const std::string number = as_string(value("number"), what("number"));
    if (number != "double" && number != "float")
      throw InputError(what("number") + " must be \"double\" or \"float\", got \"" + number + "\".");
    settings.number = number == "double" ? NumberType::Double : NumberType::Float;

    const Frame &frame = kernel.frame;
    const std::string of_frame = "the frame '" + frame.name + "' ";
    if (frame.loop.empty()) throw InputError(of_frame + "has no variable in 'loop' for DiFfRG to integrate over.");
    if (frame.external.empty() && !settings.coordinates.empty())
      throw InputError("'coordinates' needs a point to give, but " + of_frame +
                       "has no external variables, except with a value in 'values' or in 'arguments'.");

    if (kernel.arguments.empty() || kernel.arguments[0].name != "k")
      throw InputError("'arguments' must start with k for DiFfRG.");
    for (const KernelArgument &argument : kernel.arguments) {
      const auto &[name, type, shared_grid, differentiable] = argument;
      if (std::ranges::find(regulator_functions, name) != regulator_functions.end())
        throw InputError("'" + name + "' comes from the regulator, so it cannot be in 'arguments'.");
      if (type.empty()) throw InputError("the argument '" + name + "' needs a type for DiFfRG.");
      const Head *head = symbols.find_head(name);
      const bool is_variable = std::ranges::find(frame.parameters, name) != frame.parameters.end();
      if (!is_variable && head && head->kind == HeadKind::Function && is_number_type(type))
        throw InputError("the function '" + name + "' cannot have the type " + type + ".");
    }
    for (const std::string &name : frame.parameters)
      if (std::ranges::find(kernel.arguments, name, &KernelArgument::name) == kernel.arguments.end())
        throw InputError("the parameter '" + name + "' of " + of_frame +
                         "needs a place in 'arguments', or a value in 'values'.");
    return settings;
  }

  FlowsSpec read_flows(const json &flows, const std::string &filename)
  {
    check_keys(expect_object(flows, "[flows]"), {"name", "dir"}, "[flows]");
    for (const char *key : {"name", "dir"})
      if (!flows.contains(key)) throw InputError("'" + std::string(key) + "' is missing in [flows].");
    FlowsSpec spec;
    spec.name = as_string(flows.at("name"), "'name' in [flows]");
    check_file_name(spec.name, "name of the flows");
    spec.dir = from_file(filename, nonempty_string(flows.at("dir"), "'dir' in [flows]")).string();
    return spec;
  }
} // namespace FunKit::input
