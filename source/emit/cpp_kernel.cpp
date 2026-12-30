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
#include <ranges>
#include <set>
#include <span>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "../text.hpp"
#include "cpp_code.hpp"
#include "emit/cpp_scalars.hpp"
#include "emit/kernel_arguments.hpp"
#include "exceptions.hpp"
#include "expr/complex_parts.hpp"
#include "frequency_dependence.hpp"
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

    // In a kernel for DiFfRG, the compiler puts a trace into the function that calls it if it has at most this many
    // operations, and if all these traces together have not more than the second number. More do not fit into the
    // registers of a GPU, and the compiler takes minutes and many GB for them. The same holds for what computes a
    // table.
    constexpr std::size_t longest_inlined = 500, most_inlined = 5'000;

    // Products of matrices with more operations need so many results at the same time that the order in which a GPU
    // computes them matters
    constexpr std::size_t shortest_long_product = 5'000;

    // An output for DiFfRG with more terms is added up term by term, each as soon as its traces are known. Otherwise
    // the registers would have to hold all traces until the end.
    constexpr std::size_t longest_sum = 50;

    // With more lookups in a kernel for DiFfRG, they are functions of their own. Finding a position on a grid takes a
    // logarithm for each of most coordinates.
    constexpr std::size_t most_inlined_lookups = 100;

    // Writes the code of one kernel, whose scalars are in its arguments: for DiFfRG if it has settings for it
    class KernelWriter
    {
    public:
      KernelWriter(TracedKernel &kernel, const KernelSpec &spec, const Theory &theory)
          : kernel_(kernel), spec_(spec), theory_(theory), pool_(kernel.scalars), zero_(pool_.number(0)),
            number_type_(spec.diffrg ? spec.diffrg->number : NumberType::Double), number_(cpp_name(number_type_))
      {
        if (!spec.diffrg) return;
        for (const KernelArgument &argument : spec.arguments)
          if (argument.differentiable) differentiable_.push_back(argument.name);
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
        if (functions.constant)
          declaration.add(4, declare(*functions.constant));
        else {
          // The arguments have types, as nvcc fails on auto here
          std::vector<std::string> types;
          for (const Argument &argument : arguments_of_constant())
            types.push_back(argument.type.substr(0, argument.type.find_last_not_of(' ') + 1));
          declaration.add(4, template_head() + specifiers + result_type() + " constant(" + join(types, ", ") +
                                 ") { return " + (several ? result_type() + "()" : "0") + "; }");
        }
        if (!frequency().empty()) {
          declaration.add(0, "");
          if (const std::string obstacle = not_rational_because(); obstacle.empty()) {
            declaration.add(4, "// kernel() is a rational function of " + frequency() +
                                   ", which DiFfRG can sum over with few points");
            declaration.add(4, "static constexpr bool matsubara_rational = true;");
          } else
            declaration.add(4, "// Not matsubara_rational: " + obstacle);
          if (const std::string obstacle = not_even_because(frequency(), ParityFinder(frequency(), pool_));
              obstacle.empty()) {
            declaration.add(4, "// kernel() is even in " + frequency() + ", so DiFfRG computes it only for " +
                                   frequency() + " >= 0");
            declaration.add(4, "static constexpr bool matsubara_even = true;");
          } else
            declaration.add(4, "// Not matsubara_even: " + obstacle);
          if (const std::string obstacle = not_cut_off_because(); obstacle.empty()) {
            declaration.add(4, "// The regulator cuts off kernel() at large " + frequency() +
                                   ". If it falls off fast enough, DiFfRG leaves out what is beyond.");
            declaration.add(4, "static constexpr bool matsubara_finite_extent = "
                               "requires { requires Regulator::cuts_off; };");
          } else
            declaration.add(4, "// Not matsubara_finite_extent: " + obstacle);
          if (!summands_.empty()) {
            declaration.add(4,
                            "// kernel() is the sum of kernel_finite_extent(), which the regulator cuts off at large " +
                                frequency() + ", and kernel_tail().");
            declaration.add(4,
                            "// If the regulator falls off fast enough, DiFfRG leaves out what is beyond in the first "
                            "one.");
            declaration.add(4, "static constexpr bool matsubara_split = requires { requires Regulator::cuts_off; };");
            for (const Summand &summand : summands_)
              declare_form(summand.name);
          }
        }
        if (const std::string phi = angle(); !phi.empty()) {
          declaration.add(0, "");
          if (const std::string obstacle = not_even_in_angle_because(phi); obstacle.empty()) {
            declaration.add(4, "// kernel() is the same for " + phi + " and 2 Pi - " + phi +
                                   ", so DiFfRG computes it only for " + phi + " from 0 to Pi");
            declaration.add(4, "static constexpr bool phi_even = true;");
          } else
            declaration.add(4, "// Not phi_even: " + obstacle);
        }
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
          const auto calls_it = [&](const Function &function) { return occurs(name, function.body.text()); };
          if (std::ranges::any_of(functions.integrand, calls_it) ||
              (functions.constant && calls_it(*functions.constant)))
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
        if (functions.constant) {
          implementation.add(0, "");
          implement(*functions.constant);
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
        bool long_products = false;
        for (std::size_t i = 0; i < traces_.size(); ++i) {
          const bool in_map = kernel_.tables.empty() || !kernel_.tables[i];
          long_products = long_products || (in_map && kernel_.traces[i].matrix_products &&
                                            traces_[i].operations > shortest_long_product);
        }
        return {declaration.text(), implementation.text(), precomputed_.size(), std::move(outputs), long_products};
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
        std::size_t operations = 0;     // about how many it has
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
      // The arguments that DiFfRG can differentiate with respect to. They have the type D_, a double or a number with
      // derivatives, as has all that depends on them.
      std::vector<std::string> differentiable_;
      std::unordered_map<ScalarId, bool> has_derivatives_; // whether a scalar depends on them

      std::vector<std::vector<ComplexParts>> coefficients_;      // per output, per term
      bool complex_ = false;                                     // whether an output has an imaginary part
      std::vector<TraceFunction> traces_;                        // per trace
      std::vector<ComplexParts> results_;                        // of the traces: symbols re_1, im_1, ..., or numbers
      std::vector<std::pair<std::string, std::string>> numbers_; // those that are no Rational: name and definition
      bool returns_array_ = false;                               // whether a trace has both parts
      std::vector<ComplexParts> outputs_;                        // in terms of the results
      std::set<std::string> looked_up_;   // for DiFfRG: the interpolators that are looked up by functions of their own
      std::vector<ScalarId> precomputed_; // for DiFfRG: what depends only on the arguments
      std::vector<ScalarId> pre_;         // for DiFfRG: what depends on one momentum besides these
      std::vector<ScalarId> split_;       // for DiFfRG: what the innermost integral does not change
      std::vector<std::optional<TableFunctions>> tables_; // for DiFfRG: per trace, if it has one
      std::size_t table_size_ = 0;                        // the coefficients of all traces

      static bool vanishes(const TraceFunction::Part &part) { return !part.computed && part.number == 0; }
      static bool has_both_parts(const TraceFunction &trace) { return trace.real.computed && trace.imaginary.computed; }

      // Whether a scalar depends on a differentiable argument
      bool has_derivatives(ScalarId scalar)
      {
        if (differentiable_.empty()) return false;
        if (const auto it = has_derivatives_.find(scalar); it != has_derivatives_.end()) return it->second;
        const ScalarNode node = pool_.node(scalar);
        const bool result = (node.kind == ScalarKind::Symbol &&
                             std::ranges::find(differentiable_, pool_.name(node)) != differentiable_.end()) ||
                            std::ranges::any_of(node.args, [&](ScalarId part) { return has_derivatives(part); });
        if (result && node.kind == ScalarKind::Call && !builtin_functions().contains(pool_.name(node)))
          throw InputError(pool_.to_text(scalar) + " depends on a 'differentiable' argument, but the derivatives of " +
                           pool_.name(node) + " are not known.");
        return has_derivatives_.emplace(scalar, result).first->second;
      }

      // In front of a function with the arguments of the kernel
      std::string template_head() const { return differentiable_.empty() ? "" : "template <typename D_> "; }

      void split_coefficients()
      {
        for (const KernelOutput &output : kernel_.outputs) {
          coefficients_.emplace_back();
          for (const KernelOutput::Term &term : output.terms)
            coefficients_.back().push_back(complex_parts(term.coefficient, pool_));
        }
      }

      // Calls visit(parts of the coefficient, term) for each term of the outputs
      template <class Visit> void for_each_term(const Visit &visit) const
      {
        for (std::size_t o = 0; o < coefficients_.size(); ++o)
          for (std::size_t t = 0; t < coefficients_[o].size(); ++t)
            visit(coefficients_[o][t], kernel_.outputs[o].terms[t]);
      }

      void write_traces()
      {
        for (const ScalarId input : kernel_.inputs)
          if (complex_parts(input, pool_).imaginary != zero_)
            throw InputError("a trace depends on the complex scalar " + pool_.to_text(input) +
                             ", which is not supported.");

        const auto write = [&](std::size_t trace, bool real, bool imaginary) {
          return write_trace(kernel_.traces[trace], kernel_.inputs, real, imaginary, pool_, number_type_,
                             !differentiable_.empty());
        };
        std::vector<TraceFunction> complete;
        for (std::size_t i = 0; i < kernel_.traces.size(); ++i)
          complete.push_back(write(i, true, true));
        for_each_term([&](const ComplexParts &coefficient, const KernelOutput::Term &term) {
          complex_ = complex_ ||
                     (!term.real_part && ((coefficient.real != zero_ && !vanishes(complete.at(term.trace).imaginary)) ||
                                          (coefficient.imaginary != zero_ && !vanishes(complete.at(term.trace).real))));
        });

        // Only the parts that enter the outputs
        std::vector<char> real(complete.size(), 0), imaginary(complete.size(), 0);
        for_each_term([&](const ComplexParts &coefficient, const KernelOutput::Term &term) {
          const bool both = complex_ && !term.real_part;
          if (coefficient.real != zero_ || both) real[term.trace] = 1;
          if (coefficient.imaginary != zero_ || both) imaginary[term.trace] = 1;
        });
        for (std::size_t i = 0; i < complete.size(); ++i) {
          const TraceFunction &function = traces_.emplace_back(write(i, real[i], imaginary[i]));
          returns_array_ = returns_array_ || has_both_parts(function);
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
          numbers_.emplace_back(name, "const " + number_ + " " + name + " = " +
                                          cpp_constant(part.number, number_type_).text + ";");
        }
        return pool_.symbol(name);
      }

      // The outputs, or the terms of them with some of the traces only
      template <class IsIncluded> std::vector<ComplexParts> output_sums(const IsIncluded &is_included)
      {
        std::vector<ComplexParts> sums;
        const ScalarId minus = pool_.number(-1);
        for (std::size_t o = 0; o < coefficients_.size(); ++o) {
          std::vector<ScalarId> real, imaginary;
          for (std::size_t t = 0; t < coefficients_[o].size(); ++t) {
            const KernelOutput::Term &term = kernel_.outputs[o].terms[t];
            if (!is_included(term.trace)) continue;
            const ComplexParts &a = coefficients_[o][t], &b = results_[term.trace];
            real.push_back(pool_.mul(a.real, b.real));
            real.push_back(pool_.mul({minus, a.imaginary, b.imaginary}));
            if (!complex_ || term.real_part) continue;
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

      // The Matsubara frequency, which DiFfRG sums over last; empty in the vacuum. The last variable is another one,
      // such as an angle, if a spatial component depends on it.
      std::string frequency() const
      {
        const std::string &last = spec_.frame.loop.back();
        const auto in_space = [&](const Frame::Entry &momentum) {
          return std::ranges::any_of(momentum.components | std::views::drop(1),
                                     [&](ScalarId component) { return occurs(last, theory_.pool.to_text(component)); });
        };
        return theory_.spacetime.heat_bath && std::ranges::none_of(spec_.frame.momenta, in_space) ? last : "";
      }

      // The azimuthal angle, from 0 to 2 Pi, that is the last variable besides the frequency; empty if that variable is
      // another one, such as a cosine
      std::string angle() const
      {
        const std::vector<std::string> &loop = spec_.frame.loop;
        const std::size_t in_space = loop.size() - (frequency().empty() ? 0 : 1);
        if (in_space == 0) return "";
        const std::string &last = loop[in_space - 1];
        const auto has_cosine = [&](const Frame::Entry &momentum) {
          return std::ranges::any_of(momentum.components, [&](ScalarId component) {
            return theory_.pool.to_text(component).find("Cos[" + last + "]") != std::string::npos;
          });
        };
        return std::ranges::any_of(spec_.frame.momenta, has_cosine) ? last : "";
      }

      // Why DiFfRG cannot treat the kernel as a rational function of the frequency w with poles near w = i E, where E
      // is the energy of a line; empty if it can. Parameters that are added to w, such as Pi T, must be of order T.
      std::string not_rational_because() const
      {
        const std::vector<std::string> &external = spec_.frame.external;
        for (const auto &[momentum, components] : spec_.frame.momenta) {
          const std::string component = theory_.pool.to_text(components.front());
          const auto shift =
              std::ranges::find_if(external, [&](const std::string &name) { return occurs(name, component); });
          if (shift != external.end())
            return "the frequency of " + momentum + " depends on " + *shift + ", which shifts the poles";
        }
        std::vector<ScalarId> scalars;
        for (const TraceFunction &trace : traces_)
          scalars.insert(scalars.end(), trace.arguments.begin(), trace.arguments.end());
        for (const ComplexParts &output : outputs_)
          scalars.push_back(output.real);
        const std::optional<ScalarId> part = irrational_part(scalars, frequency(), pool_);
        return part ? "it contains " + pool_.to_text(*part) : "";
      }

      // Why kernel() is not known to be the same for an angle phi and 2 Pi - phi; empty if it is
      std::string not_even_in_angle_because(const std::string &phi) const
      {
        const ScalarId angle = pool_.symbol(phi);
        ParityFinder parities(phi, pool_);
        parities.set(pool_.call("Cos", {angle}), Parity::Even);
        parities.set(pool_.call("Sin", {angle}), Parity::Odd);
        parities.set(angle, Parity::Neither); // phi^2 is even, but not periodic
        return not_even_because(phi, std::move(parities));
      }

      // Why kernel() is not known to be even in a variable; empty if it is
      std::string not_even_because(const std::string &variable, ParityFinder parities) const
      {
        const std::string in_variable = " in " + variable, neither = " is neither even nor odd" + in_variable;
        std::string trace_that_is_neither;
        for (std::size_t i = 0; i < traces_.size(); ++i) {
          const TraceResult &trace = kernel_.traces[i];
          const std::vector<Parity> operations = parities.of(trace, kernel_.inputs);
          const auto set = [&](const TraceFunction::Part &part, std::optional<PosIdx> operation, ScalarId result) {
            if (!part.computed) return;
            const Parity parity = operations.at(operation.value());
            parities.set(result, parity);
            if (parity == Parity::Neither && trace_that_is_neither.empty())
              trace_that_is_neither = "trace_" + std::to_string(i + 1) + "()";
          };
          set(traces_[i].real, trace.real, results_[i].real);
          set(traces_[i].imaginary, trace.imaginary, results_[i].imaginary);
        }
        const auto obstacle = [&](const std::vector<ComplexParts> &outputs) -> std::string {
          for (std::size_t o = 0; o < outputs.size(); ++o) {
            const Parity parity = parities.of(outputs[o].real);
            if (parity == Parity::Odd) return "'" + kernel_.outputs[o].name + "' is odd" + in_variable;
            if (parity != Parity::Neither) continue;
            if (parities.mixed()) return pool_.to_text(*parities.mixed()) + neither;
            if (!trace_that_is_neither.empty()) return trace_that_is_neither + neither;
            return variable + " is not only in Cos[" + variable + "] and Sin[" + variable + "]"; // an angle
          }
          return "";
        };
        if (summands_.empty()) return obstacle(outputs_);
        for (const Summand &summand : summands_)
          if (std::string of_summand = obstacle(summand.outputs); !of_summand.empty()) return of_summand;
        return "";
      }

      // Why a regulator may not cut off kernel() at large frequencies; empty if it does
      std::string not_cut_off_because() const
      {
        std::vector<ScalarId> scalars = kernel_.inputs;
        for (std::size_t o = 0; o < outputs_.size(); ++o) {
          for (std::size_t t = 0; t < coefficients_[o].size(); ++t) {
            const auto &[real, imaginary] = coefficients_[o][t];
            if (!is_cut_off(real, frequency(), pool_) || !is_cut_off(imaginary, frequency(), pool_))
              return "no regulator cuts off the factor of trace_" +
                     std::to_string(kernel_.outputs[o].terms[t].trace + 1) + "() in '" + kernel_.outputs[o].name +
                     "' at large " + frequency();
          }
          scalars.push_back(outputs_[o].real);
        }
        const std::optional<ScalarId> part = fast_growing_part(scalars, frequency(), pool_);
        return part ? pool_.to_text(*part) + " may outgrow the regulator" : "";
      }

      // Finds what DiFfRG can compute once for many points, and names it in the scalars. It keeps only parameters for
      // those from position `with_pre` on.
      void separate(std::vector<ScalarId> &scalars, std::size_t with_pre)
      {
        const auto &loop = spec_.frame.loop, &external = spec_.frame.external;
        const auto without = [&](const auto &is_variable, std::string_view prefix, WorthNaming worth) {
          std::vector<std::string> variables = differentiable_;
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
        const std::vector<ScalarId> without_pre(scalars.begin() + static_cast<std::ptrdiff_t>(with_pre), scalars.end());
        scalars.resize(with_pre);
        name_parts(without([&](const std::string &name) { return name != loop.front() && name != frequency(); }, "pre_",
                           WorthNaming::Functions),
                   pre_);
        // DiFfRG splits only an integrand with a pre()
        if (!pre_.empty() && frequency().empty() && loop.size() > 1) {
          // The values of split() take registers on a GPU, which costs more than a regulator, but less than a lookup
          SeparatedParts split =
              without([&](const std::string &name) { return name == loop.back(); }, "split_", WorthNaming::Functions);
          if (std::ranges::any_of(split.parts, [&](ScalarId part) { return has_lookup(part); }))
            name_parts(std::move(split), split_);
        }
        scalars.insert(scalars.end(), without_pre.begin(), without_pre.end());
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
        // For a trace from a table that has a limit: what is called beyond it, see TraceFromTable::limited_inverses
        std::string beyond_limit = {}; // empty without a limit
        std::vector<ScalarId> arguments_beyond = {};
        std::vector<ScalarId> inverses = {};
        std::string above_limit = {}; // the rest of the condition for such an inverse, e.g. " * L * L > 100"
        bool has_derivatives = false; // whether the trace depends on a differentiable argument

        // What the call needs, in this order
        std::vector<ScalarId> scalars() const
        {
          std::vector<ScalarId> all = arguments;
          all.insert(all.end(), arguments_beyond.begin(), arguments_beyond.end());
          all.insert(all.end(), inverses.begin(), inverses.end());
          return all;
        }
      };

      // A part of kernel() that DiFfRG sums up separately over the frequency
      struct Summand {
        std::string name;                  // of its function
        std::vector<Call> calls;           // per trace; those of the other part are empty
        std::vector<ComplexParts> outputs; // in terms of the results
      };
      std::vector<Summand> summands_; // none if kernel() is not split

      // Splits kernel() into the traces whose terms are all cut off by a regulator at large frequencies, and the
      // others. A trace that both would need is computed with the others only.
      void split_by_cutoff(const std::vector<Call> &calls)
      {
        if (frequency().empty()) return;
        std::vector<char> cut_off(traces_.size(), 1);
        for_each_term([&](const ComplexParts &coefficient, const KernelOutput::Term &term) {
          std::vector<ScalarId> factors = traces_[term.trace].arguments;
          for (const ScalarId part : {coefficient.real, coefficient.imaginary}) {
            if (!is_cut_off(part, frequency(), pool_)) cut_off[term.trace] = 0;
            factors.push_back(part);
          }
          if (fast_growing_part(factors, frequency(), pool_)) cut_off[term.trace] = 0;
        });
        std::vector<Summand> summands{{"kernel_finite_extent", {}, {}}, {"kernel_tail", {}, {}}};
        for (Summand &summand : summands) {
          const char included = &summand == &summands.front();
          for (std::size_t i = 0; i < calls.size(); ++i)
            summand.calls.push_back(cut_off[i] == included ? calls[i] : Call{});
          summand.outputs = output_sums([&](PosIdx trace) { return cut_off[trace] == included; });
          if (std::ranges::all_of(summand.outputs, [&](const ComplexParts &output) { return output.real == zero_; }))
            return;
        }
        summands_ = std::move(summands);
      }

      // The arguments of all calls, then the outputs
      std::vector<ScalarId> scalars_of(const std::vector<Call> &calls, const std::vector<ComplexParts> &outputs) const
      {
        std::vector<ScalarId> scalars;
        for (const Call &call : calls)
          std::ranges::copy(call.scalars(), std::back_inserter(scalars));
        for (const auto &[real, imaginary] : outputs) {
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

      // The number of the last trace that a scalar depends on, or 0. `known` has it for the results of the traces.
      std::size_t last_trace(ScalarId scalar, std::unordered_map<ScalarId, std::size_t> &known) const
      {
        if (const auto it = known.find(scalar); it != known.end()) return it->second;
        std::size_t last = 0;
        for (const ScalarId argument : pool_.node(scalar).args)
          last = std::max(last, last_trace(argument, known));
        return known.emplace(scalar, last).first->second;
      }

      // A term of a long sum
      struct Term {
        std::string sum; // the name of the sum
        ScalarId value;
      };

      // Takes the long sums among the outputs apart, which become symbols. The terms at position i depend on trace i
      // and earlier ones only; traces count from 1.
      std::vector<std::vector<Term>> take_apart(std::span<ScalarId> outputs) const
      {
        std::vector<std::vector<Term>> terms(traces_.size() + 1);
        if (!spec_.diffrg) return terms;
        std::unordered_map<ScalarId, std::size_t> last;
        for (std::size_t i = 0; i < results_.size(); ++i) {
          if (traces_[i].real.computed) last.emplace(results_[i].real, i + 1);
          if (traces_[i].imaginary.computed) last.emplace(results_[i].imaginary, i + 1);
        }
        for (std::size_t o = 0; o < outputs.size(); ++o) {
          const ScalarNode node = pool_.node(outputs[o]);
          if (node.kind != ScalarKind::Add || node.args.size() <= longest_sum) continue;
          const std::string name = "sum_" + std::to_string(o + 1);
          const std::vector<ScalarId> values(node.args.begin(), node.args.end());
          const std::vector<Rational> weights(node.weights.begin(), node.weights.end());
          if (const ScalarId number = pool_.number(node.number); number != zero_) terms[0].push_back({name, number});
          for (std::size_t i = 0; i < values.size(); ++i)
            terms[last_trace(values[i], last)].push_back({name, pool_.mul(pool_.number(weights[i]), values[i])});
          outputs[o] = pool_.symbol(name);
        }
        return terms;
      }

      // The body of a function that returns the outputs: what the traces need, their calls, and the outputs. The
      // scalars are those of scalars_of(), with symbols for what is computed before.
      Lines write_body(const std::vector<Call> &calls, std::span<const ScalarId> scalars) const
      {
        const std::size_t output_count = outputs_.size() * (complex_ ? 2 : 1);
        std::vector<ScalarId> outputs(scalars.end() - static_cast<std::ptrdiff_t>(output_count), scalars.end());
        const std::vector<std::vector<Term>> terms = take_apart(outputs);

        // The scalars in the order in which the code needs them
        std::vector<ScalarId> ordered;
        const auto append_terms = [&](std::size_t trace) {
          for (const Term &term : terms[trace])
            ordered.push_back(term.value);
        };
        append_terms(0);
        auto argument = scalars.begin();
        for (std::size_t i = 0; i < calls.size(); ++i) {
          const auto end = argument + std::ssize(calls[i].scalars());
          ordered.insert(ordered.end(), argument, end);
          argument = end;
          append_terms(i + 1);
        }
        ordered.insert(ordered.end(), outputs.begin(), outputs.end());
        const CppScalars code = write_scalars(ordered, pool_, number_type_, shared_grids(), looked_up_);

        Lines lines;
        add_using(lines, code);

        std::size_t written = 0, next = 0; // definitions and expressions
        const auto define = [&](std::size_t end) {
          for (; written < end; ++written)
            lines.add(4, code.definitions[written]);
        };
        const auto add_up = [&](std::size_t trace) {
          for (const Term &term : terms[trace]) {
            define(code.definitions_needed[next]);
            lines.add(4, term.sum + " += " + code.expressions[next++] + ";");
          }
        };
        const std::string all = join(code.definitions, " ") + " " + join(code.expressions, " ");
        for (const auto &[name, definition] : numbers_)
          if (occurs(name, all)) lines.add(4, definition);
        for (const ScalarId output : outputs)
          if (const std::string name = pool_.to_text(output); name.starts_with("sum_"))
            lines.add(4, (differentiable_.empty() ? number_ : "D_") + " " + name + " = 0;");
        add_up(0);
        for (std::size_t i = 0; i < calls.size(); ++i) {
          const Call &call = calls[i];
          if (call.function.empty()) continue;
          const auto next_expressions = [&](const std::vector<ScalarId> &of) {
            const auto first = code.expressions.begin() + static_cast<std::ptrdiff_t>(next);
            next += of.size();
            if (!of.empty()) define(code.definitions_needed[next - 1]);
            return std::vector<std::string>(first, first + std::ssize(of));
          };
          std::vector<std::string> arguments = next_expressions(call.arguments);
          if (!call.first.empty()) arguments.insert(arguments.begin(), call.first);
          std::string value = call.function + "(" + join(arguments, ", ") + ")";
          if (!call.beyond_limit.empty()) {
            const std::string beyond =
                call.beyond_limit + "(" + join(next_expressions(call.arguments_beyond), ", ") + ")";
            const std::string condition =
                join(next_expressions(call.inverses), " || ",
                     [&](const std::string &inverse) { return "(" + inverse + ")" + call.above_limit; });
            value = condition + " ? " + beyond + " : " + value;
          }
          const std::string number = std::to_string(i + 1);
          const std::string left = has_both_parts(traces_[i])
                                       ? "auto [re_" + number + ", im_" + number + "]"
                                       : (calls[i].has_derivatives ? "auto" : number_) +
                                             (traces_[i].real.computed ? " re_" : " im_") + number;
          lines.add(4, "const " + left + " = " + value + ";");
          add_up(i + 1);
        }
        define(code.definitions.size());

        std::vector<std::string> values;
        for (std::size_t o = 0; o < outputs_.size(); ++o) {
          std::string value = code.expressions[next++];
          if (complex_) value = "std::complex<double>(" + value + ", " + code.expressions[next++] + ")";
          values.push_back(std::move(value));
        }
        if (values.size() == 1 || spec_.diffrg)
          add_return(lines, values);
        else {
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
        if (argument.differentiable) return "const D_ &";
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

      // Those of constant(): the ones after the variables of integration
      std::vector<Argument> arguments_of_constant() const
      {
        std::vector<Argument> result = arguments();
        result.erase(result.begin(), result.begin() + std::ssize(spec_.frame.loop));
        return result;
      }

      // The type that kernel() returns
      std::string result_type() const
      {
        if (!spec_.diffrg) return "auto";
        if (!differentiable_.empty()) return "D_";
        const std::size_t count = kernel_.outputs.size();
        return count == 1 ? number_ : "MultiValue<" + number_ + ", " + std::to_string(count) + ">";
      }

      static std::string array_type(const std::string &number, const std::vector<ScalarId> &values)
      {
        return "device::array<" + number + ", " + std::to_string(values.size()) + ">";
      }

      // Adds the functions that look values up, see write_scalars()
      static void add_lookups(std::vector<Function> &functions)
      {
        const auto add = [&](const std::string &name, const std::string &template_head,
                             const std::vector<std::string> &parameters, const std::string &value) {
          Function &function =
              functions.emplace_back(Function{"auto", name, parameters, {}, "template <" + template_head + "> "});
          function.body.add(4, "return " + value + ";");
          function.inlined = false;
        };
        add("look_up", "typename F, typename... X", {"const F &f", "const X... x"}, "f(x...)");
        add("look_up_at", "typename F, typename Index", {"const F &f", "const Index &i"}, "f.at(i)");
        add("position_of", "typename F, typename... X", {"const F &f", "const X... x"}, "f.index(x...)");
        add("position_moved_along", "std::size_t axis, typename F, typename Index, typename... X",
            {"const F &f", "const Index &i", "const X... x"}, "index_moved_along<axis>(f, i, x...)");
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
        for (const KernelArgument &argument : spec_.arguments)
          if (!argument.differentiable)
            function.parameters.push_back(
                (occurs(argument.name, function.body.text()) ? "" : "[[maybe_unused]] ") +
                (is_number_type(argument.type) ? "const double " : "const " + argument.type + " &") + argument.name);
        return function;
      }

      // kernel(), or another function that takes the same arguments after some of its own. `result` is its type.
      Function with_arguments(const std::string &result, const std::string &name, std::vector<Argument> own,
                              Lines body) const
      {
        const std::vector<Argument> others = arguments();
        own.insert(own.end(), others.begin(), others.end());
        return function_of(own, result, name, std::move(body));
      }

      // A function with these arguments, among them those of the kernel
      Function function_of(const std::vector<Argument> &arguments, const std::string &result, const std::string &name,
                           Lines body) const
      {
        Function function{result, name, {}, std::move(body), template_head()};
        for (const auto &[type, argument] : arguments)
          function.parameters.push_back((occurs(argument, function.body.text()) ? "" : "[[maybe_unused]] ") + type +
                                        argument);
        return function;
      }

      // constant(): what is added to the integral; none if that is 0
      std::optional<Function> constant() const
      {
        if (std::ranges::none_of(kernel_.outputs,
                                 [](const KernelOutput &output) { return output.constant.has_value(); }))
          return std::nullopt;
        std::vector<ScalarId> constants;
        for (const KernelOutput &output : kernel_.outputs)
          constants.push_back(output.constant.value_or(zero_));
        const CppScalars code = write_scalars(constants, pool_, number_type_, shared_grids(), looked_up_);
        Lines body;
        add_using(body, code);
        for (const std::string &definition : code.definitions)
          body.add(4, definition);
        add_return(body, code.expressions);
        return function_of(arguments_of_constant(), result_type(), "constant", std::move(body));
      }

      // Returns the outputs, given as code, from a function for DiFfRG
      void add_return(Lines &lines, const std::vector<std::string> &values) const
      {
        if (values.size() == 1) {
          lines.add(4, "return " + values[0] + ";");
          return;
        }
        lines.add(4, "return " + result_type() + "(");
        for (std::size_t o = 0; o < values.size(); ++o)
          lines.add(8, values[o] + (o + 1 < values.size() ? "," : ");"));
      }

      // A function of x_1, x_2, ..., which are these scalars, after some arguments of its own. The result is one of
      // type `number`, or with derivatives if an argument has them, unless it has another type.
      Function with_numbers(const std::string &name, std::vector<std::string> own, const std::vector<ScalarId> &scalars,
                            const std::string &number, const std::vector<std::string> &body,
                            const std::string &result = {})
      {
        const bool with_derivatives =
            std::ranges::any_of(scalars, [&](ScalarId scalar) { return has_derivatives(scalar); });
        Function function{!result.empty() ? result : with_derivatives ? "D_" : number, name, std::move(own), {}};
        if (with_derivatives) function.template_head = "template <typename D_> ";
        for (std::size_t x = 1; x <= scalars.size(); ++x)
          function.parameters.push_back("const " + (has_derivatives(scalars[x - 1]) ? "D_ &" : number + " ") + "x_" +
                                        std::to_string(x));
        for (const std::string &line : body)
          function.body.add(4, line);
        return function;
      }

      // The functions of the kernel, of which some are only there for DiFfRG
      struct Functions {
        std::vector<Function> integrand;    // kernel(), then its other forms, see add_integrand()
        std::optional<Function> constant;   // if it does not vanish
        std::optional<Function> fill_table; // tab()
        std::vector<Function> traces;       // what these call
      };

      // Throws if DiFfRG cannot differentiate the kernel
      void check_derivatives()
      {
        if (differentiable_.empty()) return;
        const std::string what = "with the 'differentiable' argument '" + differentiable_.front() + "', ";
        if (kernel_.outputs.size() > 1)
          throw InputError(what + "it must have a single result, not " + std::to_string(kernel_.outputs.size()) + ".");
        if (number_type_ != NumberType::Double) throw InputError(what + "'number' must be \"double\".");
        // This throws for functions of them
        for (const KernelOutput &output : kernel_.outputs) {
          for (const KernelOutput::Term &term : output.terms)
            has_derivatives(term.coefficient);
          if (output.constant) has_derivatives(*output.constant);
        }
        for (const ScalarId input : kernel_.inputs)
          has_derivatives(input);
      }

      Functions write_functions()
      {
        split_coefficients();
        write_traces();
        outputs_ = output_sums([](PosIdx) { return true; });
        if (spec_.diffrg) {
          std::vector<std::string> names;
          for (std::size_t o = 0; o < outputs_.size(); ++o)
            if (outputs_[o].imaginary != zero_ ||
                complex_parts(kernel_.outputs[o].constant.value_or(zero_), pool_).imaginary != zero_)
              names.push_back("'" + kernel_.outputs[o].name + "'");
          if (!names.empty())
            throw InputError("its result " + join(names, ", ") +
                             " is complex, which is not supported for DiFfRG. If only the real part is needed, give "
                             "it with Re[...] in 'outputs'.");
          check_derivatives();
        }

        std::vector<Call> calls;
        for (std::size_t i = 0; i < traces_.size(); ++i) {
          const TraceFunction &trace = traces_[i];
          const bool computed = trace.real.computed || trace.imaginary.computed;
          calls.push_back({computed ? "trace_" + std::to_string(i + 1) : "", {}, trace.arguments});
          calls.back().has_derivatives =
              std::ranges::any_of(trace.arguments, [&](ScalarId argument) { return has_derivatives(argument); });
        }
        std::vector<ScalarId> scalars = scalars_of(calls, outputs_);
        const std::size_t count = scalars.size(); // of kernel(); those of kernel_tab() follow
        const std::vector<Call> table_calls = write_tables(calls);
        if (!table_calls.empty()) {
          const std::vector<ScalarId> more = scalars_of(table_calls, outputs_);
          scalars.insert(scalars.end(), more.begin(), more.end());
        }
        Functions functions;
        const std::size_t with_pre = scalars.size();
        if (spec_.diffrg) {
          if (write_scalars(scalars, pool_).function_values > most_inlined_lookups) {
            for (const KernelArgument &argument : spec_.arguments)
              if (!is_number_type(argument.type)) looked_up_.insert(argument.name);
            add_lookups(functions.traces);
          }
          split_by_cutoff(calls);
          for (const Summand &summand : summands_) {
            const std::vector<ScalarId> more = scalars_of(summand.calls, summand.outputs);
            scalars.insert(scalars.end(), more.begin(), more.end());
          }
          separate(scalars, with_pre);
        }

        // Adds functions that are called by the same one, of which the shortest ones are inlined
        const auto add_traces = [&](std::vector<Function> added) {
          std::vector<Function *> by_length;
          for (Function &function : added)
            by_length.push_back(&function);
          std::ranges::stable_sort(by_length, {}, &Function::operations);
          std::size_t total = 0;
          for (Function *function : by_length) {
            total += function->operations;
            function->inlined = function->operations <= longest_inlined && total <= most_inlined;
          }
          std::ranges::move(added, std::back_inserter(functions.traces));
        };

        const std::span<const ScalarId> all(scalars);
        add_integrand(functions.integrand, "", write_body(calls, all.first(count)));
        std::size_t begin = with_pre;
        for (const auto &[name, calls_of_summand, outputs] : summands_) {
          const std::size_t size = scalars_of(calls_of_summand, outputs).size();
          functions.integrand.push_back(
              with_arguments(result_type(), name, {}, write_body(calls_of_summand, all.subspan(begin, size))));
          begin += size;
        }
        functions.constant = constant();
        std::vector<Function> of_traces;
        for (std::size_t i = 0; i < traces_.size(); ++i) {
          const TraceFunction &trace = traces_[i];
          if (calls[i].function.empty()) continue;
          of_traces.push_back(with_numbers(calls[i].function, {}, trace.arguments, number_, trace.body));
          if (std::string &result = of_traces.back().result; has_both_parts(trace))
            result = (spec_.diffrg ? "device" : "std") + ("::array<" + result + ", 2>");
          of_traces.back().operations = trace.operations;
        }
        add_traces(std::move(of_traces));
        if (table_calls.empty()) return functions;

        add_integrand(functions.integrand, "_tab", write_body(table_calls, all.subspan(count, with_pre - count)));
        functions.fill_table = fill_table();
        const std::string numbers = "const " + number_ + " ";
        std::vector<Function> from_table, of_coefficients;
        for (std::size_t i = 0; i < tables_.size(); ++i) {
          if (!tables_[i]) continue;
          std::vector<std::string> own{numbers + "*a", "const std::ptrdiff_t stride", numbers + "l"};
          if (kernel_.lengths->external) own.push_back(numbers + "s");
          from_table.push_back(with_numbers(table_calls[i].function, std::move(own), tables_[i]->trace_arguments,
                                            number_, tables_[i]->trace));
          from_table.back().operations = tables_[i]->trace_operations;
          of_coefficients.push_back(with_numbers(coefficients_name(i), {"double *out", "const std::size_t stride"},
                                                 tables_[i]->coefficient_arguments, "double", tables_[i]->coefficients,
                                                 "void"));
          of_coefficients.back().operations = tables_[i]->coefficient_operations;
        }
        add_traces(std::move(from_table));
        add_traces(std::move(of_coefficients));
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
          return with_values(return_array(write_scalars(values, pool_, number_type_, shared_grids(), looked_up_)));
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
          // The functions with a table return one number
          if (!kernel_.tables[i] || calls[i].function.empty() || has_both_parts(traces_[i])) continue;
          const TableFunctions &table = tables_[i].emplace(write_table_functions(
              *kernel_.tables[i], traces_[i].imaginary.computed, lengths, kernel_.inputs, pool_, number_type_));
          const Call without_table = calls[i];
          calls[i] = {without_table.function + "_tab",
                      "tab_row + " + std::to_string(table_size_) +
                          " * tab_stride, static_cast<std::ptrdiff_t>(tab_stride), " + both_lengths,
                      table.trace_arguments};
          calls[i].has_derivatives = without_table.has_derivatives;
          if (const auto &limited = kernel_.tables[i]->limited_inverses; !limited.empty()) {
            const std::string loop = pool_.to_text(lengths.loop);
            calls[i].beyond_limit = without_table.function;
            calls[i].arguments_beyond = without_table.arguments;
            for (const PosIdx inverse : limited)
              calls[i].inverses.push_back(kernel_.inputs.at(inverse));
            calls[i].above_limit = " * " + loop + " * " + loop + " > " + std::to_string(kernel_.tables[i]->limit);
          }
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
