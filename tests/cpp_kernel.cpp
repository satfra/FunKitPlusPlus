#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <algorithm>
#include <cmath>
#include <complex>
#include <deque>
#include <map>
#include <span>
#include <sstream>
#include <string>
#include <vector>

#include "compiled.hpp"
#include "emit/cpp_kernel.hpp"
#include "expr/parser.hpp"
#include "form.hpp"
#include "funkit.hpp"
#include "theory/elaborate.hpp"
#include "trace/numtracer_group_factors.hpp"
#include "trace/scalar_value.hpp"
#include "trace/trace_kernel.hpp"
#include "write_tmp.hpp"

using Catch::Matchers::ContainsSubstring;
using Complex = std::complex<double>;
using FunKit::Operation;
using Kind = FunKit::Operation::Kind;

namespace
{
  // A kernel to compile, and the numbers for its arguments. A function is number + 1/(1 + x^2) + y/3 + ...
  struct Call {
    FunKit::TracedKernel kernel;
    const FunKit::KernelSpec *spec;
    std::map<std::string, double> numbers;
  };

  double function_value(double number, std::span<const double> x)
  {
    double value = number;
    if (!x.empty()) value += 1 / (1 + x[0] * x[0]);
    for (std::size_t i = 1; i < x.size(); ++i)
      value += x[i] / 3;
    return value;
  }

  // The numbers of the arguments as a point, with the momenta of the frame
  FunKit::EvaluationPoint point_of(const Call &call, const FunKit::Theory &theory)
  {
    FunKit::EvaluationPoint point;
    for (const auto &[name, number] : call.numbers) {
      point.symbols[name] = number;
      point.functions[name] = [number = number](std::span<const double> x) { return function_value(number, x); };
    }
    for (const auto &[name, value] : call.spec->values)
      point.symbols[name] = static_cast<double>(value.num()) / static_cast<double>(value.den());
    std::map<std::string, std::vector<double>> momenta;
    FunKit::ScalarEvaluator component(theory.pool, point);
    for (const FunKit::Frame::Entry &entry : call.spec->frame.momenta)
      for (const FunKit::ScalarId scalar : entry.components)
        momenta[entry.momentum].push_back(component(scalar).real());
    point.momenta = std::move(momenta);
    return point;
  }

  // Compiles the headers of all kernels into one program and compares them with evaluate()
  void check_compiled(const std::vector<Call> &calls, const FunKit::Theory &theory)
  {
    std::ostringstream includes, body;
    body.precision(17);
    std::vector<std::string> headers;
    std::vector<Complex> expected;
    for (const Call &call : calls) {
      headers.push_back(
          write_tmp("funkit_" + call.spec->name + ".hh", write_kernel(call.kernel, *call.spec, theory, form())));
      includes << "#include \"" << headers.back() << "\"\n";
      std::string arguments;
      std::vector<std::string> names = call.spec->frame.variables();
      for (const FunKit::KernelArgument &argument : call.spec->arguments)
        names.push_back(argument.name);
      for (const std::string &name : names) {
        std::ostringstream argument;
        argument.precision(17);
        const FunKit::Head *head = theory.symbols.find_head(name);
        if (head && head->kind == FunKit::HeadKind::Function)
          argument << "Function{" << call.numbers.at(name) << "}";
        else
          argument << call.numbers.at(name);
        arguments += (arguments.empty() ? "" : ", ") + argument.str();
      }
      body << "  print(" << call.spec->name << "_kernel::kernel(" << arguments << "));\n";
      for (const Complex value : evaluate(call.kernel, point_of(call, theory)))
        expected.push_back(value);
    }
    const std::vector<double> results = run_program(includes.str() + R"cpp(
#include <array>
#include <complex>
#include <cstdio>
struct Function {
  double number;
  double operator()() const { return number; }
  template <class... Y> double operator()(double x, Y... y) const { return ((number + 1 / (1 + x * x)) + ... + (y / 3)); }
};
void print(double x) { std::printf("%.17g 0\n", x); }
void print(std::complex<double> x) { std::printf("%.17g %.17g\n", x.real(), x.imag()); }
template <class T, std::size_t n> void print(const std::array<T, n> &values)
{
  for (const T &value : values) print(value);
}
int main()
{
)cpp" + body.str() + "}\n");
    for (const std::string &header : headers)
      std::filesystem::remove(header);
    REQUIRE(results.size() == 2 * expected.size());
    for (std::size_t i = 0; i < expected.size(); ++i) {
      const Complex value(results[2 * i], results[2 * i + 1]);
      INFO("Output " << i << ": " << value << ", expected " << expected[i]);
      CHECK(std::abs(value - expected[i]) <= 1e-11 * (1e-3 + std::abs(expected[i])));
    }
  }

  // A theory with small kernels written by hand
  struct Fixture {
    FunKit::Setup setup = std::get<0>(FunKit::parse(write_tmp("funkit_cpp_kernel_test.toml", R"toml(
equation = [ { name = "E", terms = [ ] } ]
[symbols]
parameters = ["m2", "k", "while"]
functions = ["ZA[p]", "V[x, y]", "h[]"]
[frame.prop]
loop = ["L", "cosL"]
external = ["P"]
[frame.prop.momenta]
p  = ["P", "0", "0", "0"]
l1 = ["L cosL", "L Sqrt[1 - cosL^2]", "0", "0"]
q  = ["0", "0", "P", "0"]
)toml")));
    const FunKit::Theory &theory = *setup.theory;
    FunKit::KernelSpec spec{
        "test", {}, FunKit::TraceBackend::Form, *theory.find_frame("prop"), {}, {{"m2"}, {"k"}, {"ZA"}, {"V"}, {"h"}}};
    FunKit::TracedKernel kernel{theory.pool, {}, {}, {}};
    std::map<std::string, double> numbers{{"L", 1.3}, {"cosL", 0.4}, {"P", 0.7}, {"m2", 0.2},
                                          {"k", 1.1}, {"ZA", 0.9},   {"V", -2.}, {"h", 3.}};

    FunKit::ScalarId scalar(const std::string &text)
    {
      return FunKit::Elaborator(theory, {{"p", "l1", "q"}}, kernel.scalars).scalar(FunKit::parse_expr(text));
    }

    // The trace a (l.p)^2 - 3 l.p + I a + (l.q) 7, with a = ZA[k]
    void add_trace()
    {
      kernel.inputs = {scalar("ZA[k]"), scalar("sp[l1, p]"), scalar("sp[l1, q]")};
      FunKit::TraceResult trace;
      trace.constants = {3., 7.};
      trace.operations = {{Kind::Input, 0},       {Kind::Input, 1},       {Kind::Input, 2},
                          {Kind::Constant, 0},    {Kind::Constant, 1},    {Kind::Multiply, 0, 1},
                          {Kind::Subtract, 5, 3}, {Kind::Multiply, 6, 1}, {Kind::MultiplyAdd, 2, 4, 7}};
      trace.real = 8;
      trace.imaginary = 0;
      kernel.traces.push_back(trace);
    }

    // The header with its line breaks and indentation as single spaces
    std::string header()
    {
      std::istringstream words(write_kernel(kernel, spec, theory, form()));
      std::string text;
      for (std::string word; words >> word;)
        text += (text.empty() ? "" : " ") + word;
      return text;
    }
    void check() { check_compiled({{kernel, &spec, numbers}}, theory); }
  };
} // namespace

TEST_CASE("The kernels of the QCD flows compile", "[emit][cpp_kernel]")
{
  const auto input = FunKit::read_input(BOILERPLATE_DIR + "qcd-validation.toml");
  std::vector<FunKit::TraceBackend> backends{FunKit::TraceBackend::Form};
  if (FunKit::has_numtracer()) backends.push_back(FunKit::TraceBackend::NumTracer);
  std::deque<FunKit::KernelSpec> specs; // the calls point to these
  std::vector<Call> calls;
  for (const FunKit::KernelSpec &kernel : input.kernels) {
    const FunKit::PosIdx equation = kernel.equations().at(0);
    const std::map<FunKit::PosIdx, FunKit::EquationResult> derived{
        {equation, FunKit::derive(input.setup, input.equations[equation])}};
    for (const FunKit::TraceBackend backend : backends) {
      FunKit::KernelSpec &spec = specs.emplace_back(kernel);
      spec.backend = backend;
      if (backend == FunKit::TraceBackend::NumTracer) spec.name += "_numtracer";
      std::map<std::string, double> numbers{{"L", 1.1}, {"cos1", 0.3}, {"cos2", -0.4},
                                            {"P", 0.8}, {"R", 1.4},    {"cosR", 0.2}};
      for (const FunKit::KernelArgument &argument : spec.arguments)
        numbers.emplace(argument.name, 0.1 * static_cast<double>(numbers.size()));
      calls.push_back({trace_kernel(input.setup, derived, spec, form()), &spec, std::move(numbers)});
    }
  }
  check_compiled(calls, *input.setup.theory);
}

TEST_CASE("One output, and an imaginary part that is not used", "[emit][cpp_kernel]")
{
  Fixture f;
  f.add_trace();
  f.kernel.outputs = {{"a", {{f.scalar("V[m2, k]/(sp[p, p] + m2)"), 0}}}};
  f.kernel.traces[0].imaginary.reset();
  const std::string header = f.header();
  CHECK_THAT(header, ContainsSubstring("class test_kernel"));
  CHECK_THAT(header, ContainsSubstring("static auto kernel(const double L, const double cosL, const double P, const "
                                       "double m2, const double k,"));
  CHECK_THAT(header, ContainsSubstring("const auto &ZA, const auto &V, [[maybe_unused]] const auto &h)"));
  CHECK_THAT(header, ContainsSubstring("return "));
  CHECK_THAT(header, !ContainsSubstring("std::array") && !ContainsSubstring("complex"));
  // sp[l1, q] is 0 in this frame, so the trace does not depend on it
  CHECK_THAT(header, ContainsSubstring("static double trace_1(const double x_1, const double x_2)"));
  f.check();
}

TEST_CASE("Several outputs, without a trace and with numbers", "[emit][cpp_kernel]")
{
  Fixture f;
  f.add_trace();
  // The trace of nothing is 1; a number that is no fraction of integers; traces that vanish
  f.kernel.traces.push_back({{1.}, {{Kind::Constant, 0}}, 0, {}});
  f.kernel.traces.push_back({{0.1}, {{Kind::Constant, 0}}, 0, {}});
  f.kernel.traces.push_back({{}, {}, {}, {}});
  f.kernel.traces.push_back({{}, {{Kind::Input, 2}, {Kind::Input, 0}, {Kind::Multiply, 0, 1}}, 2, {}});
  f.kernel.outputs = {{"zero", {}},
                      {"I times I", {{f.scalar("I h[]"), 0}, {f.scalar("-I ZA[k] h[]"), 1}}},
                      {"number", {{f.scalar("24"), 1}}},
                      {"other number", {{f.scalar("k + 1"), 2}, {f.scalar("k"), 3}, {f.scalar("k"), 4}}}};
  const std::string header = f.header();
  CHECK_THAT(header, ContainsSubstring("std::array<std::complex<double>, 4>"));
  CHECK_THAT(header, !ContainsSubstring("trace_2"));
  f.check();

  f.kernel.outputs.erase(f.kernel.outputs.begin() + 1);
  CHECK_THAT(f.header(), ContainsSubstring("std::array<double, 3>") && !ContainsSubstring("complex"));
  f.check();
}

TEST_CASE("Both parts of a trace", "[emit][cpp_kernel]")
{
  Fixture f;
  f.add_trace();
  f.kernel.outputs = {{"a", {{f.scalar("m2 + 2 I k"), 0}}}};
  CHECK_THAT(f.header(), ContainsSubstring("static std::array<double, 2> trace_1("));
  f.check();

  // The real part of the product needs both too, but the result is a number
  f.kernel.outputs[0].terms[0].real_part = true;
  CHECK_THAT(f.header(), ContainsSubstring("static std::array<double, 2> trace_1(") && !ContainsSubstring("complex"));
  f.check();
  // Next to a complex result
  f.kernel.outputs.push_back({"b", {{f.scalar("I k"), 0}, {f.scalar("I m2"), 0, true}}});
  CHECK_THAT(f.header(), ContainsSubstring("std::array<std::complex<double>, 2>"));
  f.check();
  // The real part of the trace
  f.kernel.outputs = {{"a", {{f.scalar("m2"), 0, true}}}};
  CHECK_THAT(f.header(), ContainsSubstring("static double trace_1(") && !ContainsSubstring("complex"));
  f.check();
}

TEST_CASE("Operations that numbers simplify", "[emit][cpp_kernel]")
{
  Fixture f;
  // The inputs 0, k, 1 and k again
  f.kernel.inputs = {f.scalar("sp[l1, q]"), f.scalar("k"), f.scalar("sp[p, p]/sp[q, q]"), f.scalar("k")};
  FunKit::TraceResult trace;
  trace.operations = {{Kind::Input, 0},
                      {Kind::Input, 1},
                      {Kind::Input, 2},
                      {Kind::Input, 3},
                      {Kind::MultiplyAdd, 0, 1, 1}, // 0 k + k = k
                      {Kind::Multiply, 4, 2},
                      {Kind::Subtract, 0, 5}, // k 1 = k, 0 - k = -k
                      {Kind::Negate, 6},
                      {Kind::Add, 7, 6},       // k, k - k
                      {Kind::Multiply, 7, 3}}; // k k
  trace.real = 9;
  f.kernel.traces = {trace};
  f.kernel.outputs = {{"a", {{f.scalar("1"), 0}}}};
  CHECK_THAT(f.header(), ContainsSubstring("trace_1(const double x_1)") && ContainsSubstring("return x_1 * x_1;"));
  f.check();
  f.kernel.traces[0].real = 8;
  CHECK_THAT(f.header(), ContainsSubstring("return 0.;") && !ContainsSubstring("trace_1"));
  f.check();
}

TEST_CASE("A long trace", "[emit][cpp_kernel]")
{
  // 3000 operations in one chain, and one with every result used again
  Fixture f;
  f.kernel.inputs = {f.scalar("k"), f.scalar("m2")};
  FunKit::TraceResult chain, shared;
  chain.constants = shared.constants = {0.5};
  chain.operations = shared.operations = {{Kind::Input, 0}, {Kind::Input, 1}, {Kind::Constant, 0}};
  for (FunKit::PosIdx i = 0; i < 3000; ++i) {
    const FunKit::PosIdx last = 2 + i;
    chain.operations.push_back(i % 2 == 0 ? Operation{Kind::Multiply, last, 2} : Operation{Kind::Add, last, i % 4 / 2});
    shared.operations.push_back(i % 3 == 0   ? Operation{Kind::Multiply, last, last - 1}
                                : i % 3 == 1 ? Operation{Kind::Subtract, last, 0}
                                             : Operation{Kind::MultiplyAdd, last, 2, last - 1});
  }
  chain.real = shared.real = 3002;
  f.kernel.traces = {chain, shared};
  f.kernel.outputs = {{"chain", {{f.scalar("1"), 0}}}, {"shared", {{f.scalar("1"), 1}}}};
  std::istringstream lines(write_kernel(f.kernel, f.spec, f.theory, form()));
  for (std::string line; std::getline(lines, line);)
    REQUIRE(line.size() <= 120);
  f.check();
}

TEST_CASE("What cannot be written as a kernel", "[emit][cpp_kernel]")
{
  Fixture f;
  f.add_trace();
  f.kernel.outputs = {{"a", {{f.scalar("m2"), 0}}}};
  const auto arguments = f.spec.arguments;
  f.spec.arguments = {{.name = "k"}, {.name = "V"}};
  REQUIRE_THROWS_WITH(f.header(), ContainsSubstring("In kernel 'test': the kernel depends on ZA, m2, "));
  f.spec.arguments = arguments;
  f.spec.arguments.push_back({.name = "while"});
  REQUIRE_THROWS_WITH(f.header(), ContainsSubstring("In kernel 'test': ") && ContainsSubstring("'while'"));
  f.spec.arguments = arguments;
  f.kernel.inputs[0] = f.scalar("k + I m2");
  REQUIRE_THROWS_AS(f.header(), FunKit::InputError);
  REQUIRE_THROWS_WITH(f.header(), ContainsSubstring("In kernel 'test': ") && ContainsSubstring("complex"));
}
