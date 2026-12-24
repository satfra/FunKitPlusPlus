#include <algorithm>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "../text.hpp"
#include "readers.hpp"
#include "theory/theory.hpp"

namespace FunKit::input
{
  namespace
  {
    // The contraction with this name, which a kernel can compute
    PosIdx find_contraction(const std::string &name, const EquationSpec &equation)
    {
      const auto it = std::ranges::find(equation.contracts, name, &ContractSpec::name);
      if (it == equation.contracts.end())
        throw InputError("there is no contraction '" + name + "' (the equation has: " +
                         (equation.contracts.empty() ? "none" : join(equation.contracts, ", ", &ContractSpec::name)) +
                         ").");
      if (it->kind == ContractSpec::Kind::None)
        throw InputError("the contraction '" + name + "' leaves the indices open, so it has no kernel.");
      if (equation.leaves_legs_open(*it))
        throw InputError("the contraction '" + name + "' leaves legs open, so it has no kernel; use " + name + "[" +
                         std::to_string(it->elements.front() + 1) + "] in the 'expr' of another one.");
      return static_cast<PosIdx>(it - equation.contracts.begin());
    }

    // 'contracts' of a kernel: names of contractions of the equation at the position `own`, without it
    // "<equation>.<contraction>"
    std::vector<ContractRef> read_contracts(const json &names, std::span<const EquationSpec> equations,
                                            std::optional<PosIdx> own)
    {
      std::vector<ContractRef> contracts;
      for (const json &entry : expect_array(names, "'contracts'")) {
        const std::string name = as_string(entry, "Each entry of 'contracts'");
        ContractRef contract{};
        if (own)
          contract = {*own, find_contraction(name, equations[*own])};
        else {
          const std::size_t dot = name.find('.');
          if (dot == std::string::npos)
            throw InputError("'" + name + "' in 'contracts' must have the form \"<equation>.<contraction>\".");
          const std::string of = name.substr(0, dot);
          const auto it = std::ranges::find(equations, of, &EquationSpec::name);
          if (it == equations.end())
            throw InputError("'contracts' names '" + name + "', but there is no equation '" + of +
                             "' (known: " + join(equations, ", ", &EquationSpec::name) + ").");
          contract = {static_cast<PosIdx>(it - equations.begin()), prefixed("in the equation '" + of + "' ", [&] {
                        return find_contraction(name.substr(dot + 1), *it);
                      })};
        }
        if (std::ranges::find(contracts, contract) != contracts.end())
          throw InputError("'contracts' names '" + name + "' twice.");
        contracts.push_back(contract);
      }
      if (contracts.empty()) throw InputError("'contracts' is empty.");
      return contracts;
    }

    TraceBackend read_backend(const json &value, const std::string &where)
    {
      const std::string name = as_string(value, where + "'backend'");
      if (name == "form") return TraceBackend::Form;
      if (name == "numtracer") return TraceBackend::NumTracer;
      throw InputError(where + "'backend' must be \"form\" or \"numtracer\", got \"" + name + "\".");
    }

    // 'arguments' of a kernel: the name of a list, or an array
    std::vector<KernelArgument> read_kernel_arguments(const json &value, const SharedKernelInput &shared)
    {
      if (!value.is_string()) return read_arguments(expect_array(value, "'arguments'"), shared);
      const std::string name = value.get<std::string>();
      const auto list = shared.lists.find(name);
      if (list == shared.lists.end()) throw InputError("there is no list '" + name + "' in [argument_lists].");
      return list->second;
    }

    // The entry of a kernel with the keys it does not have from [kernel_defaults]. Those for its 'diffrg' are for
    // read_diffrg_settings(), and only if it has one
    json with_defaults(const json &entry, const json &defaults)
    {
      json result = entry;
      for (const auto &[key, value] : defaults.items()) {
        if (key == "diffrg") continue;
        if (!entry.contains(key))
          result[key] = value;
        else if (key == "values" && entry.at(key).is_object()) {
          result[key] = value;
          result[key].update(entry.at(key));
        }
      }
      return result;
    }

    // An entry of the equation at the position `own`, without it a [[kernel]]
    KernelSpec read_kernel(const json &written, std::span<const EquationSpec> equations, std::optional<PosIdx> own,
                           Theory &theory, const SharedKernelInput &shared)
    {
      const std::string of_equation = own ? "In equation '" + equations[*own].name + "': " : "",
                        table = own ? "[[equation.kernel]]" : "[[kernel]]", a_table = (own ? "an " : "a ") + table;
      expect_object(written, of_equation + "Each " + table);
      const json entry = with_defaults(written, shared.defaults);
      if (!entry.contains("name")) throw InputError(of_equation + a_table + " has no 'name'.");
      KernelSpec kernel;
      kernel.name = as_string(entry.at("name"), of_equation + "A kernel's 'name'");
      prefixed(of_equation, [&] { check_file_name(kernel.name, "kernel name"); });
      const std::string where = own ? "In equation '" + equations[*own].name + "', kernel '" + kernel.name + "': "
                                    : "In kernel '" + kernel.name + "': ";
      prefixed(where, [&] {
        check_keys(entry, {"name", "contracts", "backend", "frame", "values", "arguments", "diffrg"}, a_table);
      });
      for (const char *required : {"contracts", "backend", "frame"})
        if (!entry.contains(required)) throw InputError(where + "'" + required + "' is missing.");

      kernel.contracts = prefixed(where, [&] { return read_contracts(entry.at("contracts"), equations, own); });
      kernel.backend = read_backend(entry.at("backend"), where);

      const std::string frame = as_string(entry.at("frame"), where + "'frame'");
      const Frame &found = *prefixed(where, [&] { return &named_frame(frame, theory); });
      kernel.frame = found;
      for (const PosIdx equation : kernel.equations())
        for (const std::string &momentum : equations[equation].context.momenta)
          if (!kernel.frame.find(momentum))
            throw InputError(where + "the frame '" + frame + "' has no momentum '" + momentum + "'" +
                             (own ? "" : " of the equation '" + equations[equation].name + "'") +
                             " (it has: " + join(kernel.frame.momenta, ", ", &Frame::Entry::momentum) + ").");

      // Each symbol is replaced, or a variable of the frame, or an argument
      const SymbolTable &symbols = theory.symbols;
      const std::vector<std::string> all_variables = found.variables();
      const auto is_variable = [&](const std::string &name) {
        return std::ranges::find(all_variables, name) != all_variables.end();
      };
      const auto is_symbol = [&](const std::string &name) {
        return symbols.find_value(name) && !symbols.is_builtin_value(name);
      };
      if (entry.contains("values")) {
        std::map<std::string, std::string> variables;
        for (const auto &[name, value] : expect_object(entry.at("values"), where + "'values'").items()) {
          const std::string what = where + "'" + name + "' in 'values' ";
          if (!is_symbol(name) && !is_variable(name))
            throw InputError(what + "is neither a symbol of the theory (known: " + join(symbols.user_values(), ", ") +
                             ") nor a variable of the frame '" + frame + "'.");
          // Symbols of the theory need numbers, even if they are variables of the frame too
          if (is_symbol(name)) kernel.values.emplace_back(name, as_rational(value, what));
          if (is_variable(name))
            variables.emplace(name,
                              value.is_string() ? value.get<std::string>() : as_rational(value, what).to_string());
        }
        if (!variables.empty())
          kernel.frame = prefixed(where, [&] { return replace_variables(found, variables, theory); });
      }
      if (entry.contains("arguments"))
        kernel.arguments = prefixed(where, [&] { return read_kernel_arguments(entry.at("arguments"), shared); });
      const bool with_diffrg = entry.contains("diffrg");
      for (const auto &[name, type, shared_grid] : kernel.arguments) {
        const std::string what = where + "the argument '" + name + "' ";
        if (std::ranges::find(kernel.values, name, &std::pair<std::string, Rational>::first) != kernel.values.end())
          throw InputError(what + "has a number in 'values'.");
        if (is_variable(name)) {
          const std::vector<std::string> left = kernel.frame.variables();
          if (std::ranges::find(left, name) == left.end()) throw InputError(what + "has a value in 'values'.");
          if (!with_diffrg) throw InputError(what + "is a variable of the frame '" + frame + "' already.");
          if (std::ranges::find(kernel.frame.loop, name) != kernel.frame.loop.end())
            throw InputError(what + "is a variable that the frame '" + frame + "' integrates over.");
          // Given as an argument, an external variable is not one of the coordinates
          if (std::erase(kernel.frame.external, name) > 0) kernel.frame.parameters.push_back(name);
          continue;
        }
        const Head *head = symbols.find_head(name);
        const bool is_function = head && head->kind == HeadKind::Function && !head->builtin;
        if (is_function && is_symbol(name))
          throw InputError(what + "is both a parameter and a function in [symbols]; rename one of them.");
        if (!is_function && !is_symbol(name))
          throw InputError(what + "is neither a parameter nor a function in [symbols].");
      }
      if (with_diffrg) {
        for (const auto &[equation, contraction] : kernel.contracts)
          if (const ContractSpec &contract = equations[equation].contracts[contraction]; contract.gram)
            throw InputError(where + "the contraction '" + contract.name +
                             "' has a Gram matrix, which DiFfRG would integrate too; compute it in a kernel without "
                             "'diffrg'.");
        kernel.diffrg =
            prefixed(where, [&] { return read_diffrg_settings(entry.at("diffrg"), kernel, symbols, shared); });
      }

      // A frame in a symbolic dimension has the number of components that 'values' gives it
      const ScalarNode dimension = theory.pool.node(theory.spacetime.dimension);
      if (dimension.kind == ScalarKind::Symbol)
        for (const auto &[name, value] : kernel.values)
          if (name == theory.pool.name(dimension) &&
              value != Rational(static_cast<std::int64_t>(kernel.frame.momenta[0].components.size())))
            throw InputError(where + "the spacetime dimension " + name + " is " + value.to_string() +
                             ", but the frame '" + frame + "' has " +
                             std::to_string(kernel.frame.momenta[0].components.size()) + " components.");
      return kernel;
    }
  } // namespace

  void read_kernels(const json &entries, std::span<const EquationSpec> equations, std::optional<PosIdx> own,
                    Theory &theory, const SharedKernelInput &shared, std::vector<KernelSpec> &kernels)
  {
    for (const json &entry : expect_array(
             entries, own ? "In equation '" + equations[*own].name + "': [[equation.kernel]]" : "[[kernel]]")) {
      KernelSpec kernel = read_kernel(entry, equations, own, theory, shared);
      if (std::ranges::find(kernels, kernel.name, &KernelSpec::name) != kernels.end())
        throw InputError("Two kernels are named '" + kernel.name + "'.");
      kernels.push_back(std::move(kernel));
    }
  }
} // namespace FunKit::input
