#include "emit/cpp_kernel.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <map>
#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include "../text.hpp"
#include "cpp_code.hpp"
#include "emit/cpp_scalars.hpp"
#include "emit/kernel_arguments.hpp"
#include "exceptions.hpp"
#include "expr/complex_parts.hpp"
#include "lines.hpp"
#include "separate_parts.hpp"
#include "theory/theory.hpp"
#include "trace_function.hpp"

namespace FunKit
{
  namespace
  {
    // Whether a name occurs in C++ code
    bool occurs(std::string_view name, std::string_view code)
    {
      const auto in_name = [&](std::size_t i) {
        return i < code.size() && (std::isalnum(static_cast<unsigned char>(code[i])) || code[i] == '_');
      };
      for (std::size_t at = 0; (at = code.find(name, at)) != std::string_view::npos; at += name.size())
        if ((at == 0 || !in_name(at - 1)) && !in_name(at + name.size())) return true;
      return false;
    }

    // In a kernel for DiFfRG, traces with more operations are functions of their own. All traces of a large kernel in
    // one function do not fit into the registers of a GPU, and the compiler takes minutes and many GB for it.
    constexpr std::size_t longest_inlined_trace = 500;

    // Writes the code of one kernel, whose scalars are in its arguments: for DiFfRG if it has settings for it
    class KernelWriter
    {
    public:
      KernelWriter(TracedKernel &kernel, const KernelSpec &spec, const Theory &theory)
          : kernel_(kernel), spec_(spec), theory_(theory), pool_(kernel.scalars), zero_(pool_.number(0)),
            number_type_(spec.diffrg ? spec.diffrg->number : NumberType::Double), number_(cpp_name(number_type_))
      {
      }

      std::string write()
      {
        const Functions functions = write_functions();
        Lines lines;
        describe(lines);
        lines.add(0, "#pragma once");
        lines.add(0, "");
        if (kernel_.outputs.size() != 1 || returns_array_) lines.add(0, "#include <array>");
        lines.add(0, "#include <cmath>");
        if (complex_) lines.add(0, "#include <complex>");
        lines.add(0, "");
        lines.add(0, "class " + spec_.name + "_kernel");
        lines.add(0, "{");
        lines.add(0, "public:");
        const Function &kernel = functions.integrand.at(0);
        lines.add(2, "static " + kernel.head(""));
        add_body(lines, 2, kernel);
        for (std::size_t i = 0; i < functions.traces.size(); ++i) {
          lines.add(0, "");
          if (i == 0) lines.add(0, "private:");
          lines.add(2, "static " + functions.traces[i].head(""));
          add_body(lines, 2, functions.traces[i]);
        }
        lines.add(0, "};");
        return lines.text();
      }

      DiffrgKernelCode write_for_diffrg()
      {
        const Functions functions = write_functions();
        const Function precompute = this->precompute();

        const std::string class_name = spec_.name + "_kernel", specifiers = "static KOKKOS_INLINE_FUNCTION ";
        const std::string first_variable = spec_.frame.loop.front(), last_variable = spec_.frame.loop.back();
        Lines declaration;
        describe(declaration);
        declaration.add(0, "#pragma once");
        declaration.add(0, "");
        if (functions.fill_table || !pre_.empty()) {
          declaration.add(0, "#include <array>");
          if (functions.fill_table) declaration.add(0, "#include <cstddef>");
          declaration.add(0, "");
        }
        const bool several = kernel_.outputs.size() > 1;
        if (several) declaration.add(0, "#include \"DiFfRG/common/multi_value.hh\"");
        declaration.add(0, "#include \"DiFfRG/physics/interpolation.hh\"");
        declaration.add(0, "#include \"DiFfRG/physics/physics.hh\"");
        declaration.add(0, "");
        declaration.add(0, "namespace DiFfRG");
        declaration.add(0, "{");
        declaration.add(2, "template <typename Regulator_> class " + class_name);
        declaration.add(2, "{");
        declaration.add(2, "public:");
        declaration.add(4, "using Regulator = Regulator_;");
        declaration.add(0, "");
        const auto declare = [&](const Function &function) {
          return function.template_head + "static " + function.specifiers() + function.head("") + ";";
        };
        // The function of this name, if there is one
        const auto declare_form = [&](const std::string &name) {
          for (const Function &function : functions.integrand)
            if (function.name == name) declaration.add(4, declare(function));
        };
        declare_form("kernel");
        declaration.add(0, "");
        // Its arguments are those after the variables of integration. They have types, as nvcc fails on auto here.
        std::vector<std::string> types;
        const std::vector<Argument> arguments = this->arguments();
        for (std::size_t i = spec_.frame.loop.size(); i < arguments.size(); ++i)
          types.push_back(arguments[i].type.substr(0, arguments[i].type.find_last_not_of(' ') + 1));
        declaration.add(4, specifiers + result_type() + " constant(" + join(types, ", ") + ") { return " +
                               (several ? result_type() + "()" : "0") + "; }");
        if (!precomputed_.empty()) {
          declaration.add(0, "");
          declaration.add(4, "// What depends only on the parameters, " + precomputed_name(0) + ", ... of kernel()");
          declaration.add(4, "static " + precompute.head("") + ";");
        }
        if (!pre_.empty()) {
          const std::string variables = first_variable + (frequency().empty() ? "" : " and " + frequency());
          declaration.add(0, "");
          declaration.add(4, "// pre() computes what depends only on " + variables + " and the parameters, once per " +
                                 variables + ", and post() the rest of kernel()");
          declaration.add(4, "static constexpr bool has_pre = true;");
          declaration.add(4, reads("pre", functions));
          for (const std::string name : {"pre", "post"})
            declare_form(name);
        }
        if (!split_.empty()) {
          declaration.add(0, "");
          declaration.add(4, "// split() computes what does not depend on " + last_variable + ", once for all " +
                                 last_variable + ", and post_split() the rest of post()");
          declaration.add(4, "static constexpr bool has_split = true;");
          declaration.add(4, reads("split", functions));
          for (const std::string name : {"split", "post_split"})
            declare_form(name);
        }
        if (functions.fill_table) {
          declaration.add(0, "");
          declaration.add(4,
                          "// What the traces need of angles and ratios of momenta is in a table: tab() writes it, for "
                          "the variables marked");
          declaration.add(4, "// here. The other functions are those above with it.");
          for (const std::string &member : table_members(*functions.fill_table))
            declaration.add(4, member);
          declaration.add(4, declare(*functions.fill_table));
          for (const std::string name : {"kernel_tab", "post_tab", "split_tab", "post_split_tab"})
            declare_form(name);
        }
        std::vector<std::string> members;
        for (const Function &function : functions.traces)
          members.push_back(declare(function));
        for (const std::string_view regulator_function : regulator_functions) {
          const std::string name(regulator_function);
          std::vector<std::string> numbers; // what it is called with
          if (std::ranges::any_of(functions.integrand,
                                  [&](const Function &function) { return occurs(name, function.body.text()); }))
            numbers.push_back(number_);
          if (occurs(name, precompute.body.text()) && (numbers.empty() || number_ != "double"))
            numbers.push_back("double");
          for (const std::string &number : numbers)
            members.push_back(specifiers + number + " " + name + "(const " + number + " k2, const " + number +
                              " q2) { return Regulator::" + name + "(k2, q2); }");
        }
        if (!members.empty()) {
          declaration.add(0, "");
          declaration.add(2, "private:");
          for (const std::string &member : members)
            declaration.add(4, member);
        }
        declaration.add(2, "};");
        declaration.add(0, "} // namespace DiFfRG");
        declaration.add(0, "using DiFfRG::" + class_name + ";");

        Lines implementation;
        implementation.add(0, "// Written by FunKit: the functions of the kernel '" + spec_.name + "'.");
        implementation.add(0, "#pragma once");
        implementation.add(0, "");
        implementation.add(0, "#include \"kernel.hh\"");
        implementation.add(0, "");
        implementation.add(0, "namespace DiFfRG");
        implementation.add(0, "{");
        const auto implement = [&](const Function &function) {
          implementation.add(2, "template <typename Regulator_>");
          implementation.add(2, function.template_head + function.specifiers() +
                                    function.head(class_name + "<Regulator_>::"));
          add_body(implementation, 2, function);
        };
        for (const Function &function : functions.integrand) {
          if (&function != &functions.integrand.front()) implementation.add(0, "");
          implement(function);
        }
        if (functions.fill_table) {
          implementation.add(0, "");
          implement(*functions.fill_table);
        }
        for (const Function &function : functions.traces) {
          implementation.add(0, "");
          implement(function);
        }
        if (!precomputed_.empty()) {
          implementation.add(0, "");
          implementation.add(2, "template <typename Regulator_>");
          implementation.add(2, precompute.head(class_name + "<Regulator_>::"));
          add_body(implementation, 2, precompute);
        }
        implementation.add(0, "} // namespace DiFfRG");
        std::vector<std::string> outputs;
        for (const KernelOutput &output : kernel_.outputs)
          outputs.push_back(output.name);
        return {declaration.text(), implementation.text(), precomputed_.size(), std::move(outputs)};
      }

    private:
      // An argument of the kernel, e.g. "const double " and "k"
      struct Argument {
        std::string type;
        std::string name;
      };

      struct Function {
        std::string result; // its type
        std::string name;
        std::vector<std::string> parameters;
        Lines body;
        std::string template_head = {}; // e.g. "template <int n> "
        bool inlined = true;            // for DiFfRG: whether the compiler puts it into the functions that call it

        std::string specifiers() const
        {
          return inlined ? "KOKKOS_INLINE_FUNCTION " : "KOKKOS_FUNCTION __attribute__((noinline)) ";
        }
        // Up to the parameters, with `scope` in front of the name
        std::string head(const std::string &scope) const
        {
          return result + " " + scope + name + "(" + join(parameters, ", ") + ")";
        }
      };

      static void add_body(Lines &lines, std::size_t indent, const Function &function)
      {
        lines.add(indent, "{");
        lines.add(function.body);
        lines.add(indent, "}");
      }

      TracedKernel &kernel_;
      const KernelSpec &spec_;
      const Theory &theory_;
      ScalarPool &pool_;
      const ScalarId zero_;
      const NumberType number_type_;
      const std::string number_; // its name in C++

      std::vector<std::vector<ComplexParts>> coefficients_; // per output, per term
      bool complex_ = false;                                // whether an output has an imaginary part
      std::vector<TraceFunction> traces_;                   // per trace
      std::vector<ComplexParts> results_;                   // of the traces: symbols re_1, im_1, ..., or numbers
      std::vector<std::string> numbers_;                    // definitions of the numbers that are no Rational
      bool returns_array_ = false;                          // whether a trace has both parts
      std::vector<ComplexParts> outputs_;                   // in terms of the results
      std::vector<ScalarId> precomputed_;                   // for DiFfRG: what depends only on the arguments
      std::vector<ScalarId> pre_;                           // for DiFfRG: what depends on one momentum besides these
      std::vector<ScalarId> split_;                         // for DiFfRG: what the innermost integral does not change
      std::vector<std::optional<TableFunctions>> tables_;   // for DiFfRG: per trace, if it has one
      std::size_t table_size_ = 0;                          // the coefficients of all traces

      static bool vanishes(const TraceFunction::Part &part) { return !part.computed && part.number == 0; }

      void split_coefficients()
      {
        for (const KernelOutput &output : kernel_.outputs) {
          coefficients_.emplace_back();
          for (const KernelOutput::Term &term : output.terms)
            coefficients_.back().push_back(complex_parts(term.coefficient, pool_));
        }
      }

      // Calls visit(parts of the coefficient, position of the trace) for each term of the outputs
      template <class Visit> void for_each_term(const Visit &visit) const
      {
        for (std::size_t o = 0; o < coefficients_.size(); ++o)
          for (std::size_t t = 0; t < coefficients_[o].size(); ++t)
            visit(coefficients_[o][t], kernel_.outputs[o].terms[t].trace);
      }

      void write_traces()
      {
        for (const ScalarId input : kernel_.inputs)
          if (complex_parts(input, pool_).imaginary != zero_)
            throw InputError("a trace depends on the complex scalar " + pool_.to_text(input) +
                             ", which is not supported.");

        const auto write = [&](std::size_t trace, bool real, bool imaginary) {
          return write_trace(kernel_.traces[trace], kernel_.inputs, real, imaginary, pool_, number_type_);
        };
        std::vector<TraceFunction> complete;
        for (std::size_t i = 0; i < kernel_.traces.size(); ++i)
          complete.push_back(write(i, true, true));
        for_each_term([&](const ComplexParts &coefficient, PosIdx trace) {
          complex_ = complex_ || (coefficient.real != zero_ && !vanishes(complete.at(trace).imaginary)) ||
                     (coefficient.imaginary != zero_ && !vanishes(complete.at(trace).real));
        });

        // Only the parts that enter the outputs
        std::vector<char> real(complete.size(), 0), imaginary(complete.size(), 0);
        for_each_term([&](const ComplexParts &coefficient, PosIdx trace) {
          if (coefficient.real != zero_ || complex_) real[trace] = 1;
          if (coefficient.imaginary != zero_ || complex_) imaginary[trace] = 1;
        });
        for (std::size_t i = 0; i < complete.size(); ++i) {
          const TraceFunction &function = traces_.emplace_back(write(i, real[i], imaginary[i]));
          returns_array_ = returns_array_ || (function.real.computed && function.imaginary.computed);
          const std::string number = std::to_string(i + 1);
          const ScalarId real_part = result(function.real, "re_" + number);
          results_.push_back({real_part, result(function.imaginary, "im_" + number)});
        }
      }

      // The scalar for a part of a trace, which has this name in the kernel unless it is a Rational
      ScalarId result(const TraceFunction::Part &part, const std::string &name)
      {
        if (!part.computed) {
          constexpr double exact = 9007199254740992; // 2^53
          if (part.number == std::trunc(part.number) && std::abs(part.number) < exact)
            return pool_.number(static_cast<std::int64_t>(part.number));
          numbers_.push_back("const " + number_ + " " + name + " = " + cpp_number(part.number, number_type_) + ";");
        }
        return pool_.symbol(name);
      }

      std::vector<ComplexParts> output_sums()
      {
        std::vector<ComplexParts> sums;
        const ScalarId minus = pool_.number(-1);
        for (std::size_t o = 0; o < coefficients_.size(); ++o) {
          std::vector<ScalarId> real, imaginary;
          for (std::size_t t = 0; t < coefficients_[o].size(); ++t) {
            const ComplexParts &a = coefficients_[o][t], &b = results_[kernel_.outputs[o].terms[t].trace];
            real.push_back(pool_.mul(a.real, b.real));
            real.push_back(pool_.mul({minus, a.imaginary, b.imaginary}));
            if (!complex_) continue;
            imaginary.push_back(pool_.mul(a.real, b.imaginary));
            imaginary.push_back(pool_.mul(a.imaginary, b.real));
          }
          sums.push_back({pool_.add(real), pool_.add(imaginary)});
        }
        return sums;
      }

      static constexpr std::string_view precomputed_prefix = "c_";
      static std::string precomputed_name(std::size_t i)
      {
        return std::string(precomputed_prefix) + std::to_string(i + 1);
      }

      // The Matsubara frequency, which DiFfRG sums over last; empty in the vacuum
      std::string frequency() const { return theory_.spacetime.heat_bath ? spec_.frame.loop.back() : ""; }

      // Finds what DiFfRG can compute once for many points, and names it in the scalars
      void separate(std::vector<ScalarId> &scalars)
      {
        const auto &loop = spec_.frame.loop, &external = spec_.frame.external;
        const auto without = [&](const auto &is_variable, std::string_view prefix, WorthNaming worth) {
          std::vector<std::string> variables;
          for (std::size_t i = 1; i <= traces_.size(); ++i)
            for (const std::string part : {"re_", "im_"})
              variables.push_back(part + std::to_string(i));
          for (const std::vector<std::string> &names : {loop, external})
            std::ranges::copy_if(names, std::back_inserter(variables), is_variable);
          return separate_parts(scalars, variables, prefix, worth, pool_);
        };
        const auto name_parts = [&](SeparatedParts separated, std::vector<ScalarId> &parts) {
          scalars = std::move(separated.scalars);
          parts = std::move(separated.parts);
        };
        name_parts(without([](const std::string &) { return true; }, precomputed_prefix, WorthNaming::Operations),
                   precomputed_);
        name_parts(without([&](const std::string &name) { return name != loop.front() && name != frequency(); }, "pre_",
                           WorthNaming::Functions),
                   pre_);
        // DiFfRG splits only an integrand with a pre()
        if (pre_.empty() || !frequency().empty() || loop.size() == 1) return;
        // The values of split() take registers on a GPU, which costs more than a regulator, but less than a lookup
        SeparatedParts split =
            without([&](const std::string &name) { return name == loop.back(); }, "split_", WorthNaming::Functions);
        if (std::ranges::any_of(split.parts, [&](ScalarId part) { return has_lookup(part); }))
          name_parts(std::move(split), split_);
      }

      // Whether a scalar contains an interpolator
      bool has_lookup(ScalarId scalar) const
      {
        const std::string text = pool_.to_text(scalar);
        return std::ranges::any_of(spec_.arguments, [&](const KernelArgument &argument) {
          return !is_number_type(argument.type) && occurs(argument.name, text);
        });
      }

      // Adds the using declaration for the functions that the code calls
      void add_using(Lines &lines, const CppScalars &code) const
      {
        const std::string all = join(code.definitions, " ") + " " + join(code.expressions, " ");
        std::vector<std::string> functions;
        for (const std::string function : {"sqrt", "cbrt", "pow", "abs", "exp", "log", "sin", "cos", "tan", "atan2"})
          if (occurs(function, all))
            // DiFfRG::compute has all but one of them
            functions.push_back((!spec_.diffrg ? "std::" : function == "cbrt" ? "Kokkos::" : "compute::") + function);
        if (!functions.empty()) lines.add(4, "using " + join(functions, ", ") + ";");
      }

      // The call of the function that computes a trace
      struct Call {
        std::string function;                 // empty if the trace is a number
        std::string first = {};               // the first arguments
        std::vector<ScalarId> arguments = {}; // the others
      };

      // The arguments of all calls, then the outputs
      std::vector<ScalarId> scalars_of(const std::vector<Call> &calls) const
      {
        std::vector<ScalarId> scalars;
        for (const Call &call : calls)
          scalars.insert(scalars.end(), call.arguments.begin(), call.arguments.end());
        for (const auto &[real, imaginary] : outputs_) {
          scalars.push_back(real);
          if (complex_) scalars.push_back(imaginary);
        }
        return scalars;
      }

      // The functions that share a grid, with its label
      std::map<std::string, std::string> shared_grids() const
      {
        std::map<std::string, std::string> grids; // only the interpolators of DiFfRG have a grid
        if (spec_.diffrg)
          for (const KernelArgument &argument : spec_.arguments)
            if (!argument.shared_grid.empty()) grids.emplace(argument.name, argument.shared_grid);
        return grids;
      }

      // The body of a function that returns the outputs: what the traces need, their calls, and the outputs. The
      // scalars are those of scalars_of(), with symbols for what is computed before.
      Lines write_body(const std::vector<Call> &calls, std::span<const ScalarId> scalars) const
      {
        const CppScalars code = write_scalars(scalars, pool_, number_type_, shared_grids());

        Lines lines;
        add_using(lines, code);

        std::size_t written = 0, next = 0; // definitions and expressions
        const auto define = [&](std::size_t end) {
          for (; written < end; ++written)
            lines.add(4, code.definitions[written]);
        };
        for (const std::string &number : numbers_)
          lines.add(4, number);
        for (std::size_t i = 0; i < calls.size(); ++i) {
          const Call &call = calls[i];
          if (call.function.empty()) continue;
          const auto first = code.expressions.begin() + static_cast<std::ptrdiff_t>(next);
          std::vector<std::string> arguments(first, first + std::ssize(call.arguments));
          next += arguments.size();
          if (!arguments.empty()) define(code.definitions_needed[next - 1]);
          if (!call.first.empty()) arguments.insert(arguments.begin(), call.first);
          const bool real = traces_[i].real.computed, imaginary = traces_[i].imaginary.computed;
          const std::string number = std::to_string(i + 1);
          const std::string left = real && imaginary ? "auto [re_" + number + ", im_" + number + "]"
                                                     : number_ + (real ? " re_" : " im_") + number;
          lines.add(4, "const " + left + " = " + call.function + "(" + join(arguments, ", ") + ");");
        }
        define(code.definitions.size());

        std::vector<std::string> values;
        for (std::size_t o = 0; o < outputs_.size(); ++o) {
          std::string value = code.expressions[next++];
          if (complex_) value = "std::complex<double>(" + value + ", " + code.expressions[next++] + ")";
          values.push_back(std::move(value));
        }
        if (values.size() == 1)
          lines.add(4, "return " + values[0] + ";");
        else if (spec_.diffrg) {
          lines.add(4, "return " + result_type() + "(");
          for (std::size_t o = 0; o < values.size(); ++o)
            lines.add(8, values[o] + (o + 1 < values.size() ? "," : ");"));
        } else {
          const std::string type = complex_ ? "std::complex<double>" : "double";
          lines.add(4, "return std::array<" + type + ", " + std::to_string(values.size()) + ">{");
          for (const std::string &value : values)
            lines.add(8, value + ",");
          lines.add(4, "};");
        }
        return lines;
      }

      // The type of an argument for DiFfRG. Integers become real numbers too, so that quotients are right.
      // Interpolators are passed as handles, which look up what the kernel computes with.
      std::string type_for_diffrg(const KernelArgument &argument) const
      {
        const std::string &type = argument.type;
        if (is_number_type(type)) return "const " + number_ + " ";
        return "const kernel_handle_t<" + type + ", " + number_ + "> &";
      }

      // The arguments of the kernel, in order
      std::vector<Argument> arguments() const
      {
        std::vector<Argument> result;
        const auto add = [&](const std::string &type, const std::string &name) {
          check_cpp_name(name);
          result.push_back({type, name});
        };
        if (spec_.diffrg) {
          for (const std::vector<std::string> &names : {spec_.frame.loop, spec_.frame.external})
            for (const std::string &name : names)
              add("const " + number_ + " ", name);
          for (const KernelArgument &argument : spec_.arguments)
            add(type_for_diffrg(argument), argument.name);
          for (std::size_t i = 0; i < precomputed_.size(); ++i)
            result.push_back({"const " + number_ + " ", precomputed_name(i)});
          return result;
        }
        for (const std::string &name : spec_.frame.variables())
          add("const double ", name);
        for (const KernelArgument &argument : spec_.arguments) {
          const Head *head = theory_.symbols.find_head(argument.name);
          add(head && head->kind == HeadKind::Function ? "const auto &" : "const double ", argument.name);
        }
        return result;
      }

      // The type that kernel() returns
      std::string result_type() const
      {
        if (!spec_.diffrg) return "auto";
        const std::size_t count = kernel_.outputs.size();
        return count == 1 ? number_ : "MultiValue<" + number_ + ", " + std::to_string(count) + ">";
      }

      static std::string array_type(const std::string &number, const std::vector<ScalarId> &values)
      {
        return "device::array<" + number + ", " + std::to_string(values.size()) + ">";
      }

      // The body of a function that returns scalars as an array
      Lines return_array(const CppScalars &code) const
      {
        Lines lines;
        add_using(lines, code);
        for (const std::string &definition : code.definitions)
          lines.add(4, definition);
        lines.add(4, "return {{");
        for (const std::string &expression : code.expressions)
          lines.add(8, expression + ",");
        lines.add(4, "}};");
        return lines;
      }

      // The function that computes what depends only on the arguments: in double, on the CPU, with the interpolators
      // themselves
      Function precompute()
      {
        Function function{
            array_type("double", precomputed_), "precompute", {}, return_array(write_scalars(precomputed_, pool_))};
        for (const auto &[name, type, shared_grid] : spec_.arguments)
          function.parameters.push_back((occurs(name, function.body.text()) ? "" : "[[maybe_unused]] ") +
                                        (is_number_type(type) ? "const double " : "const " + type + " &") + name);
        return function;
      }

      // kernel(), or another function that takes the same arguments after some of its own. `result` is its type.
      Function with_arguments(const std::string &result, const std::string &name, std::vector<Argument> own,
                              Lines body) const
      {
        Function function{result, name, {}, std::move(body)};
        const std::vector<Argument> others = arguments();
        own.insert(own.end(), others.begin(), others.end());
        for (const auto &[type, argument] : own)
          function.parameters.push_back((occurs(argument, function.body.text()) ? "" : "[[maybe_unused]] ") + type +
                                        argument);
        return function;
      }

      // A function of x_1, x_2, ... after some arguments of its own
      static Function with_numbers(const std::string &result, const std::string &name, std::vector<std::string> own,
                                   std::size_t count, const std::string &number, const std::vector<std::string> &body)
      {
        Function function{result, name, std::move(own), {}};
        for (std::size_t x = 1; x <= count; ++x)
          function.parameters.push_back("const " + number + " x_" + std::to_string(x));
        for (const std::string &line : body)
          function.body.add(4, line);
        return function;
      }

      // The functions of the kernel, of which some are only there for DiFfRG
      struct Functions {
        std::vector<Function> integrand;    // kernel(), then its other forms, see add_integrand()
        std::optional<Function> fill_table; // tab()
        std::vector<Function> traces;       // what these call
      };

      Functions write_functions()
      {
        split_coefficients();
        write_traces();
        outputs_ = output_sums();
        // The functions of the traces return one number each, as only a complex result needs both parts of a trace
        if (spec_.diffrg && complex_) {
          std::vector<std::string> names;
          for (std::size_t o = 0; o < outputs_.size(); ++o)
            if (outputs_[o].imaginary != zero_) names.push_back("'" + kernel_.outputs[o].name + "'");
          throw InputError("its result " + join(names, ", ") + " is complex, which is not supported for DiFfRG.");
        }

        std::vector<Call> calls;
        for (std::size_t i = 0; i < traces_.size(); ++i) {
          const TraceFunction &trace = traces_[i];
          const bool computed = trace.real.computed || trace.imaginary.computed;
          calls.push_back({computed ? "trace_" + std::to_string(i + 1) : "", {}, trace.arguments});
        }
        std::vector<ScalarId> scalars = scalars_of(calls);
        const std::size_t count = scalars.size(); // of kernel(); those of kernel_tab() follow
        const std::vector<Call> table_calls = write_tables(calls);
        if (!table_calls.empty()) {
          const std::vector<ScalarId> more = scalars_of(table_calls);
          scalars.insert(scalars.end(), more.begin(), more.end());
        }
        if (spec_.diffrg) separate(scalars);

        const std::span<const ScalarId> all(scalars);
        Functions functions;
        add_integrand(functions.integrand, "", write_body(calls, all.first(count)));
        for (std::size_t i = 0; i < traces_.size(); ++i) {
          const TraceFunction &trace = traces_[i];
          if (calls[i].function.empty()) continue;
          const bool both = trace.real.computed && trace.imaginary.computed;
          functions.traces.push_back(with_numbers(both ? "std::array<double, 2>" : number_, calls[i].function, {},
                                                  trace.arguments.size(), number_, trace.body));
          functions.traces.back().inlined = trace.operations <= longest_inlined_trace;
        }
        if (table_calls.empty()) return functions;

        add_integrand(functions.integrand, "_tab", write_body(table_calls, all.subspan(count)));
        functions.fill_table = fill_table();
        const std::string numbers = "const " + number_ + " ";
        for (std::size_t i = 0; i < tables_.size(); ++i) {
          if (!tables_[i]) continue;
          std::vector<std::string> own{numbers + "*a", "const std::ptrdiff_t stride", numbers + "l"};
          if (kernel_.lengths->external) own.push_back(numbers + "s");
          functions.traces.push_back(with_numbers(number_, table_calls[i].function, std::move(own),
                                                  tables_[i]->trace_arguments.size(), number_, tables_[i]->trace));
          functions.traces.push_back(
              with_numbers("void", coefficients_name(i), {"double *out", "const std::size_t stride"},
                           tables_[i]->coefficient_arguments.size(), "double", tables_[i]->coefficients));
        }
        Function polynomial{number_,
                            "polynomial",
                            {numbers + "*a", "const std::ptrdiff_t stride", numbers + "r"},
                            {},
                            "template <int n> "};
        polynomial.body.add(4, number_ + " sum = a[(n - 1) * stride];");
        polynomial.body.add(4, "for (int i = n - 2; i >= 0; --i)");
        polynomial.body.add(6, "sum = sum * r + a[i * stride];");
        polynomial.body.add(4, "return sum;");
        functions.traces.push_back(std::move(polynomial));
        return functions;
      }

      // Adds the functions that DiFfRG can call for the integrand, which `body` returns. Without pre_ it is only
      // kernel(). Otherwise, with a the arguments of kernel(),
      //   kernel(a) = post(pre(a), a), and with split_ also post(p, a) = post_split(p, split(p, a), a).
      // For the suffix _tab, the functions kernel_tab(), ... take the row of a table and its stride before a.
      void add_integrand(std::vector<Function> &functions, const std::string &suffix, Lines body) const
      {
        const std::vector<Argument> table =
            suffix.empty()
                ? std::vector<Argument>{}
                : std::vector<Argument>{{"const " + number_ + " *", "tab_row"}, {"const std::size_t ", "tab_stride"}};
        const std::string result = result_type(), names = join(arguments(), ", ", &Argument::name),
                          all_names = join(table, "", [](const Argument &own) { return own.name + ", "; }) + names;
        if (pre_.empty()) {
          functions.push_back(with_arguments(result, "kernel" + suffix, table, std::move(body)));
          return;
        }

        const auto returning = [](const std::string &value) {
          Lines lines;
          lines.add(4, "return " + value + ";");
          return lines;
        };
        const std::string pre_type = array_type(number_, pre_), split_type = array_type(number_, split_),
                          scope = spec_.name + "_kernel::"; // as arguments may be called pre, post, or split
        std::vector<Argument> own{{"const " + pre_type + " &", "pre_values"}};
        const auto add = [&](const std::string &type, const std::string &name, std::vector<Argument> first,
                             Lines lines) {
          functions.push_back(with_arguments(type, name, std::move(first), std::move(lines)));
        };
        const auto and_table = [&](std::vector<Argument> first) {
          first.insert(first.end(), table.begin(), table.end());
          return first;
        };
        const auto scalars = [&](const std::vector<ScalarId> &values) {
          return with_values(return_array(write_scalars(values, pool_, number_type_, shared_grids())));
        };

        add(result, "kernel" + suffix, table,
            returning(scope + "post" + suffix + "(" + scope + "pre(" + names + "), " + all_names + ")"));
        if (suffix.empty()) add(pre_type, "pre", {}, scalars(pre_));
        if (split_.empty()) {
          add(result, "post" + suffix, and_table(own), with_values(std::move(body)));
          return;
        }
        add(result, "post" + suffix, and_table(own),
            returning(scope + "post_split" + suffix + "(pre_values, " + scope + "split(pre_values, " + names + "), " +
                      all_names + ")"));
        add(split_type, "split" + suffix, own,
            suffix.empty() ? scalars(split_) : returning(scope + "split(pre_values, " + names + ")"));
        own.push_back({"const " + split_type + " &", "split_values"});
        add(result, "post_split" + suffix, and_table(own), with_values(std::move(body)));
      }

      // Code after the definitions of the values of pre() and split() that it uses
      Lines with_values(const Lines &code) const
      {
        Lines lines;
        for (const auto &[name, count] : {std::pair{std::string("pre_"), pre_.size()}, {"split_", split_.size()}})
          for (std::size_t i = 0; i < count; ++i)
            if (const std::string value = name + std::to_string(i + 1); occurs(value, code.text()))
              lines.add(4, "const " + number_ + " " + value + " = " + name + "values[" + std::to_string(i) + "];");
        lines.add(code);
        return lines;
      }

      // Which arguments of kernel() the function pre() or split() uses, as DiFfRG asks for it
      std::string reads(const std::string &name, const Functions &functions) const
      {
        const auto function = std::ranges::find(functions.integrand, name, &Function::name);
        return mask(name + "_reads", arguments(), &Argument::name, *function);
      }

      // The definition of an array that says which names occur in a function
      template <class Names, class Name>
      static std::string mask(const std::string &name, const Names &names, const Name &to_name,
                              const Function &function)
      {
        return "static constexpr std::array<bool, " + std::to_string(names.size()) + "> " + name + "{" +
               join(names, ", ",
                    [&](const auto &entry) {
                      return occurs(std::invoke(to_name, entry), function.body.text()) ? "true" : "false";
                    }) +
               "};";
      }

      static std::string coefficients_name(std::size_t trace) { return "coefficients_" + std::to_string(trace + 1); }

      // Writes the functions for the traces with a table, and returns the calls for kernel_tab(); none without a table
      std::vector<Call> write_tables(std::vector<Call> calls)
      {
        if (!spec_.diffrg || kernel_.tables.empty()) return {};
        tables_.resize(calls.size());
        const Lengths &lengths = kernel_.lengths.value();
        const std::string both_lengths =
            pool_.to_text(lengths.loop) + (lengths.external ? ", " + pool_.to_text(*lengths.external) : "");
        for (std::size_t i = 0; i < calls.size(); ++i) {
          if (!kernel_.tables[i] || calls[i].function.empty()) continue;
          const TableFunctions &table = tables_[i].emplace(write_table_functions(
              *kernel_.tables[i], traces_[i].imaginary.computed, lengths, kernel_.inputs, pool_, number_type_));
          calls[i] = {calls[i].function + "_tab",
                      "tab_row + " + std::to_string(table_size_) +
                          " * tab_stride, static_cast<std::ptrdiff_t>(tab_stride), " + both_lengths,
                      table.trace_arguments};
          table_size_ += table.entries;
        }
        return table_size_ == 0 ? std::vector<Call>{} : calls;
      }

      // The function that computes the coefficients of all traces. Names of its own have a '_', which others cannot.
      // Only frame variables are among its arguments; they are of type double also for a kernel that computes with
      // float.
      Function fill_table() const
      {
        std::vector<ScalarId> scalars;
        for (const std::optional<TableFunctions> &table : tables_)
          if (table)
            scalars.insert(scalars.end(), table->coefficient_arguments.begin(), table->coefficient_arguments.end());
        const CppScalars code = write_scalars(scalars, pool_);
        Function function{
            "void", "tab", {"double *tab_out", "const std::size_t tab_stride"}, {}, "template <typename... T_> "};
        add_using(function.body, code);
        for (const std::string &definition : code.definitions)
          function.body.add(4, definition);
        std::size_t offset = 0, next = 0;
        for (std::size_t i = 0; i < tables_.size(); ++i) {
          if (!tables_[i]) continue;
          std::string arguments = "tab_out + " + std::to_string(offset) + " * tab_stride, tab_stride";
          for (std::size_t x = 0; x < tables_[i]->coefficient_arguments.size(); ++x)
            arguments += ", " + code.expressions[next++];
          function.body.add(4, coefficients_name(i) + "(" + arguments + ");");
          offset += tables_[i]->entries;
        }
        for (const std::vector<std::string> &names : {spec_.frame.loop, spec_.frame.external})
          for (const std::string &name : names)
            function.parameters.push_back((occurs(name, function.body.text()) ? "" : "[[maybe_unused]] ") +
                                          std::string("const double ") + name);
        function.parameters.push_back("const T_ &...");
        return function;
      }

      // What DiFfRG has to know about the table: its size, and the variables it depends on
      std::vector<std::string> table_members(const Function &fill_table) const
      {
        return {"static constexpr bool has_tab = true;",
                "static constexpr std::size_t tab_size = " + std::to_string(table_size_) + ";",
                mask("tab_box_mask", spec_.frame.loop, std::identity(), fill_table),
                mask("tab_ext_mask", spec_.frame.external, std::identity(), fill_table)};
      }

      // What a reader has to know about the arguments and the results
      void describe(Lines &lines) const
      {
        lines.add(0, "// Written by FunKit: the kernel '" + spec_.name + "'.");
        lines.add(0, "//");
        lines.add(0, "// Momenta in the frame '" + spec_.frame.name + "':");
        for (const Frame::Entry &entry : spec_.frame.momenta)
          lines.add(0, "//   " + entry.momentum + " = (" + join(entry.components, ", ", [&](ScalarId component) {
                         return theory_.pool.to_text(component);
                       }) + ")");
        if (!spec_.values.empty())
          lines.add(0, "// Values: " + join(spec_.values, ", ", [](const auto &value) {
                         return value.first + " = " + value.second.to_string();
                       }));
        lines.add(0, "// Results: " + join(kernel_.outputs, ", ", &KernelOutput::name));
      }
    };
  } // namespace

  std::string write_kernel(TracedKernel kernel, const KernelSpec &spec, const Theory &theory, const FormRunner &form)
  {
    if (spec.diffrg) loud_throw("The kernel '" + spec.name + "' is one for DiFfRG.");
    express_in_arguments(kernel, spec, theory, form);
    return prefixed("In kernel '" + spec.name + "': ", [&] { return KernelWriter(kernel, spec, theory).write(); });
  }

  DiffrgKernelCode write_diffrg_kernel(TracedKernel kernel, const KernelSpec &spec, const Theory &theory,
                                       const FormRunner &form)
  {
    if (!spec.diffrg) loud_throw("The kernel '" + spec.name + "' has no settings for DiFfRG.");
    express_in_arguments(kernel, spec, theory, form);
    return prefixed("In kernel '" + spec.name + "': ",
                    [&] { return KernelWriter(kernel, spec, theory).write_for_diffrg(); });
  }
} // namespace FunKit
