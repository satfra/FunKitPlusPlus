#include <algorithm>
#include <iterator>
#include <map>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "../text.hpp"
#include "expr/complex_parts.hpp"
#include "expr/parser.hpp"
#include "readers.hpp"
#include "theory/elaborate.hpp"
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

    // The contraction with this name in the entry `key` of a kernel: one of the equation at the position `own`, without
    // it "<equation>.<contraction>"
    ContractRef named_contraction(const std::string &name, const std::string &key,
                                  std::span<const EquationSpec> equations, std::optional<PosIdx> own)
    {
      if (own) return {*own, find_contraction(name, equations[*own])};
      const std::size_t dot = name.find('.');
      if (dot == std::string::npos)
        throw InputError("'" + name + "' in '" + key + "' must have the form \"<equation>.<contraction>\".");
      const std::string of = name.substr(0, dot);
      const auto it = std::ranges::find(equations, of, &EquationSpec::name);
      if (it == equations.end())
        throw InputError("'" + key + "' names '" + name + "', but there is no equation '" + of +
                         "' (known: " + join(equations, ", ", &EquationSpec::name) + ").");
      return {static_cast<PosIdx>(it - equations.begin()),
              prefixed("in the equation '" + of + "' ", [&] { return find_contraction(name.substr(dot + 1), *it); })};
    }

    // 'contracts' of a kernel, see named_contraction()
    std::vector<ContractRef> read_contracts(const json &names, std::span<const EquationSpec> equations,
                                            std::optional<PosIdx> own)
    {
      std::vector<ContractRef> contracts;
      for (const json &entry : expect_array(names, "'contracts'")) {
        const std::string name = as_string(entry, "Each entry of 'contracts'");
        const ContractRef contract = named_contraction(name, "contracts", equations, own);
        if (std::ranges::find(contracts, contract) != contracts.end())
          throw InputError("'contracts' names '" + name + "' twice.");
        contracts.push_back(contract);
      }
      if (contracts.empty()) throw InputError("'contracts' is empty.");
      return contracts;
    }

    // Reads 'outputs' of a kernel, formulas with contractions such as "proj[1] + etaQ zq[p]"
    class FormulaReader
    {
    public:
      FormulaReader(const json &table, std::span<const EquationSpec> equations, std::optional<PosIdx> own)
          : equations_(equations), own_(own)
      {
        for (const auto &[name, formula] : expect_object(table, "'outputs'").items()) {
          const std::string text = as_string(formula, "'" + name + "' in 'outputs'");
          prefixed(where(name), [&] {
            formulas_.emplace_back(name, parse_expr(text));
            find_contractions(formulas_.back().second);
          });
        }
        if (contracts_.empty()) throw InputError("'outputs' has no contraction.");
      }

      // The contractions in the formulas, each once
      const std::vector<ContractRef> &contracts() const { return contracts_; }

      // The formulas for the kernel, whose frame and arguments are read
      std::vector<OutputFormula> read(const KernelSpec &kernel, Theory &theory) const
      {
        // They may use the external momenta, and the variables of the frame that are not integrated over
        Theory extended = theory;
        std::vector<std::string> variables = kernel.frame.external, momenta;
        std::ranges::copy(kernel.frame.parameters, std::back_inserter(variables));
        declare_variables(variables, extended, theory.pool, "");
        for (const PosIdx equation : kernel.equations())
          for (const std::string &momentum : equations_[equation].context.momenta)
            if (std::ranges::find(momenta, momentum) == momenta.end()) momenta.push_back(momentum);
        Elaborator elaborator(extended, {momenta}, theory.pool);

        std::vector<OutputFormula> outputs;
        for (const auto &[name, formula] : formulas_) {
          OutputFormula &output = outputs.emplace_back(OutputFormula{name, {}, {}});
          std::vector<ScalarId> constants;
          for (const Term &term : prefixed(where(name), [&] { return terms(formula, extended, elaborator); }))
            if (term.contraction)
              output.integrand.push_back(
                  {term.factor, term.contraction->first, term.contraction->second, term.real_part});
            else
              constants.push_back(term.factor);
          const ScalarId constant = theory.pool.add(constants);
          if (constant != theory.pool.number(0)) output.constant = constant;
        }
        return outputs;
      }

    private:
      using Element = std::pair<ContractRef, PosIdx>; // of a contraction

      // A summand of a formula, or its real part
      struct Term {
        ScalarId factor;
        std::optional<Element> contraction;
        bool real_part = false;
      };

      std::span<const EquationSpec> equations_;
      std::optional<PosIdx> own_;
      std::vector<std::pair<std::string, Ast>> formulas_; // with the names of the outputs
      std::vector<ContractRef> contracts_;

      static std::string where(const std::string &output) { return "'" + output + "' in 'outputs': "; }

      // The contraction that a syntax tree is, e.g. "proj" or "proj[1]"
      std::optional<ContractRef> contraction(const Ast &ast) const
      {
        const Ast &name = ast.kind == AstKind::Call ? ast.children.front() : ast;
        if (name.kind != AstKind::Symbol) return std::nullopt;
        if (own_) {
          const std::vector<ContractSpec> &known = equations_[*own_].contracts;
          if (std::ranges::find(known, name.text, &ContractSpec::name) == known.end()) return std::nullopt;
        } else if (name.text.find('.') == std::string::npos)
          return std::nullopt;
        return named_contraction(name.text, "outputs", equations_, own_);
      }

      static bool is_real_part(const Ast &ast)
      {
        return ast.kind == AstKind::Call && ast.children.front().kind == AstKind::Symbol &&
               ast.children.front().text == "Re";
      }

      // The real part of a sum
      static std::vector<Term> real_part(std::vector<Term> sum, ScalarPool &pool)
      {
        for (Term &term : sum)
          if (term.contraction)
            term.real_part = true;
          else
            term.factor = complex_parts(term.factor, pool).real;
        return sum;
      }

      bool has_contraction(const Ast &ast) const
      {
        return contraction(ast) ||
               std::ranges::any_of(ast.children, [&](const Ast &child) { return has_contraction(child); });
      }

      void find_contractions(const Ast &ast)
      {
        if (const auto found = contraction(ast)) {
          if (std::ranges::find(contracts_, *found) == contracts_.end()) contracts_.push_back(*found);
          return;
        }
        for (const Ast &child : ast.children)
          find_contractions(child);
      }

      // The element that a contraction in a formula is with, 0 without a basis
      static PosIdx element(const Ast &ast, const ContractSpec &contract)
      {
        const std::string text = "'" + to_text(ast) + "' ";
        const bool is_call = ast.kind == AstKind::Call;
        if (!contract.basis) {
          if (is_call) throw InputError(text + "has an element, but the contraction has no basis.");
          return 0;
        }
        if (!is_call && contract.elements.size() == 1) return contract.elements.front();
        const auto label = [&](PosIdx k) { return contract.basis->element_label(k); };
        if (!is_call || ast.children.size() != 2 ||
            (ast.children[1].kind != AstKind::Integer && ast.children[1].kind != AstKind::Symbol))
          throw InputError(text + "must give one element, as in " + (is_call ? ast.children.front() : ast).text + "[" +
                           label(contract.elements.front()) + "].");
        const PosIdx element = find_element(*contract.basis, ast.children[1].text);
        if (std::ranges::find(contract.elements, element) == contract.elements.end())
          throw InputError(text + "is not among the 'elements' of the contraction, which are " +
                           join(contract.elements, ", ", label) + ".");
        return element;
      }

      std::vector<Term> terms(const Ast &ast, const Theory &theory, Elaborator &elaborator) const
      {
        ScalarPool &pool = elaborator.pool();
        if (const auto found = contraction(ast)) {
          const std::string &name = (ast.kind == AstKind::Call ? ast.children.front() : ast).text;
          if (theory.symbols.find_value(name) || theory.symbols.find_head(name))
            throw InputError("'" + name +
                             "' is a contraction, but also a name of the theory or a variable of the "
                             "frame; rename the contraction.");
          return {{pool.number(1),
                   Element{*found, element(ast, equations_[found->equation].contracts[found->contraction])}}};
        }
        if (!has_contraction(ast)) return {{elaborator.scalar(ast), std::nullopt}};
        if (is_real_part(ast)) {
          if (ast.children.size() != 2) throw InputError("'" + to_text(ast) + "' must have one argument.");
          return real_part(terms(ast.children[1], theory, elaborator), pool);
        }

        std::vector<Term> result;
        ScalarId factor = pool.number(1);
        if (ast.kind == AstKind::Plus)
          for (const Ast &child : ast.children)
            std::ranges::copy(terms(child, theory, elaborator), std::back_inserter(result));
        else if (ast.kind == AstKind::Neg) {
          result = terms(ast.children.front(), theory, elaborator);
          factor = pool.number(-1);
        } else {
          if (ast.kind != AstKind::Times ||
              std::ranges::count_if(ast.children, [&](const Ast &child) { return has_contraction(child); }) > 1)
            throw InputError("'" + to_text(ast) +
                             "' is not linear in the contractions, so it is no loop integral. "
                             "A contraction may only be multiplied with factors or divided by "
                             "them.");
          for (const Ast &child : ast.children)
            if (has_contraction(child))
              result = terms(child, theory, elaborator);
            else
              factor = pool.mul(factor, elaborator.scalar(child));
        }
        for (Term &term : result) {
          if (term.real_part && complex_parts(factor, pool).imaginary != pool.number(0))
            throw InputError("'" + to_text(ast) + "' has a real part times a complex factor, which is not supported.");
          term.factor = pool.mul(factor, term.factor);
        }
        return result;
      }
    };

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
        check_keys(entry, {"name", "contracts", "outputs", "backend", "frame", "values", "arguments", "diffrg"},
                   a_table);
      });
      if (entry.contains("contracts") && entry.contains("outputs"))
        throw InputError(where + "give either 'contracts' or 'outputs', not both.");
      if (!entry.contains("contracts") && !entry.contains("outputs"))
        throw InputError(where + "'contracts' or 'outputs' is missing.");
      for (const char *required : {"backend", "frame"})
        if (!entry.contains(required)) throw InputError(where + "'" + required + "' is missing.");

      std::optional<FormulaReader> formulas;
      if (entry.contains("outputs")) {
        prefixed(where, [&] { formulas.emplace(entry.at("outputs"), equations, own); });
        kernel.contracts = formulas->contracts();
      } else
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
      for (const std::string &name : kernel.arguments | std::views::transform(&KernelArgument::name)) {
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
      if (formulas) {
        kernel.outputs = prefixed(where, [&] { return formulas->read(kernel, theory); });
        for (const OutputFormula &output : kernel.outputs)
          if (output.constant && !with_diffrg)
            throw InputError(where + "'" + output.name +
                             "' in 'outputs' has a term without a contraction, which is outside of the integral. Only "
                             "a kernel with 'diffrg' can have one.");
        for (const auto &[equation, contraction] : kernel.contracts)
          if (const ContractSpec &contract = equations[equation].contracts[contraction]; contract.gram)
            throw InputError(where + "the contraction '" + contract.name +
                             "' has a Gram matrix, which 'outputs' cannot give.");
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
