#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <cmath>
#include <filesystem>
#include <sstream>
#include <string>
#include <vector>

#include "compiled.hpp"
#include "emit/cpp_kernel.hpp"
#include "expr/parser.hpp"
#include "form.hpp"
#include "funkit.hpp"
#include "theory/elaborate.hpp"
#include "write_tmp.hpp"

using Catch::Matchers::ContainsSubstring;
using FunKit::NumberType;
using Kind = FunKit::Operation::Kind;

namespace
{
  // A kernel with one trace, whose frame has T as a parameter
  struct Fixture {
    FunKit::Setup setup = std::get<0>(FunKit::parse(write_tmp("funkit_diffrg_kernel_test.toml", R"toml(
equation = [ { name = "E", terms = [ ] } ]
[symbols]
parameters = ["k", "T", "n", "m2"]
functions = ["ZA[p]", "ZB[p]", "V[x, y]"]
[frame.prop]
loop = ["L", "cosL"]
external = ["P"]
parameters = ["T"]
[frame.prop.momenta]
p  = ["P", "0", "0", "0"]
l1 = ["L cosL", "L Sqrt[1 - cosL^2]", "0", "T"]
[frame.thermal]
loop = ["L", "w"]
external = ["P"]
[frame.thermal.momenta]
p  = ["0", "P", "0", "0"]
l1 = ["w", "L", "0", "0"]
[frame.plane]
loop = ["L", "phi"]
external = ["P"]
[frame.plane.momenta]
p  = ["P", "0", "0", "0"]
l1 = ["L Cos[phi]", "L Sin[phi]", "0", "0"]
[frame.thermal_plane]
loop = ["L", "phi", "w"]
external = ["P"]
[frame.thermal_plane.momenta]
p  = ["0", "P", "0", "0"]
l1 = ["w", "L Cos[phi]", "L Sin[phi]", "0"]
)toml")));
    const FunKit::Theory &theory = *setup.theory;
    FunKit::KernelSpec spec{.name = "test",
                            .contracts = {},
                            .backend = FunKit::TraceBackend::Form,
                            .frame = *theory.find_frame("prop"),
                            .values = {},
                            .arguments = {{"k", "double"},
                                          {"T", "double"},
                                          {"n", "int"},
                                          {"ZA", "TestInterpolator"},
                                          {"ZB", "TestInterpolator"},
                                          {"V", "TestInterpolator"}},
                            .diffrg = FunKit::DiffrgSettings{.integrator = "Integrator_p2_1ang",
                                                             .coordinates = {"Coordinates"},
                                                             .regulator = "TestRegulator"}};
    FunKit::TracedKernel kernel{theory.pool, {}, {}, {}};

    // The trace a (l.p)^2 - 3.1 l.p, with a = ZA[k]
    Fixture()
    {
      kernel.inputs = {scalar("ZA[k]"), scalar("sp[l1, p]")};
      FunKit::TraceResult trace;
      trace.constants = {3.1};
      trace.operations = {{Kind::Input, 0},       {Kind::Input, 1},       {Kind::Constant, 0},
                          {Kind::Multiply, 0, 1}, {Kind::Subtract, 3, 2}, {Kind::Multiply, 4, 1}};
      trace.real = 5;
      kernel.traces = {trace};
      set_output("n RBdot[k^2, sp[l1, l1]] V[Sqrt[sp[l1, l1]], T]/(ZA[Sqrt[sp[l1, l1]]] + RB[k^2, sp[l1, l1]])^2 "
                 "+ (2/3 + k^6)^(1/6) Abs[cosL] + Pi (1 + k)^(1/3)");
    }

    // The operations of a trace, with names for its inputs
    struct Operations {
      FunKit::TraceResult trace{.constants = {3, 2}};
      FunKit::PosIdx a = input(0), cosine = input(1), p = input(2), l = input(3), q = input(4), L = input(5),
                     P = input(6), three = write({Kind::Constant, 0}), two = write({Kind::Constant, 1}),
                     x = product({cosine, cosine});

      FunKit::PosIdx write(FunKit::Operation operation)
      {
        trace.operations.push_back(operation);
        return static_cast<FunKit::PosIdx>(trace.operations.size() - 1);
      }
      FunKit::PosIdx input(FunKit::PosIdx i) { return write({Kind::Input, i}); }
      FunKit::PosIdx add(FunKit::PosIdx left, FunKit::PosIdx right) { return write({Kind::Add, left, right}); }
      FunKit::PosIdx product(const std::vector<FunKit::PosIdx> &factors)
      {
        FunKit::PosIdx result = factors.at(0);
        for (std::size_t i = 1; i < factors.size(); ++i)
          result = write({Kind::Multiply, result, factors[i]});
        return result;
      }
    };

    template <class Write> void use_operations(const Write &write)
    {
      kernel.lengths = {kernel.scalars.symbol("L"), kernel.scalars.symbol("P")};
      kernel.inputs = {scalar("ZA[k]"),         scalar("cosL"), scalar("1/sp[p, p]"), scalar("1/L^2"),
                       scalar("1/(L^2 + P^2)"), scalar("L"),    scalar("P")};
      Operations operations;
      operations.trace.real = write(operations);
      kernel.traces = {operations.trace};
    }

    // The coefficients are results of x, x, 3, 3 x and 2
    void set_table(const std::vector<FunKit::TraceFromTable::Part> &parts)
    {
      kernel.tables = {FunKit::TraceFromTable{
          {3, 2},
          {{Kind::Input, 1}, {Kind::Multiply, 0, 0}, {Kind::Constant, 0}, {Kind::Multiply, 1, 2}, {Kind::Constant, 1}},
          parts}};
    }

    FunKit::ScalarId scalar(const std::string &text)
    {
      FunKit::Theory extended = theory;
      for (const char *variable : {"L", "cosL", "phi", "w", "P"})
        extended.symbols.add_value(variable, kernel.scalars.symbol(variable), "the test");
      return FunKit::Elaborator(extended, {{"p", "l1"}}, kernel.scalars).scalar(FunKit::parse_expr(text));
    }
    void set_output(const std::string &coefficient) { set_outputs({coefficient}); }
    void set_outputs(const std::vector<std::string> &coefficients)
    {
      kernel.outputs.clear();
      for (const std::string &coefficient : coefficients)
        kernel.outputs.push_back(
            {std::string(1, static_cast<char>('a' + kernel.outputs.size())), {{scalar(coefficient), 0}}});
    }

    // ZA and ZB on one grid, at the same loop momentum and at k
    void use_shared_grid()
    {
      for (FunKit::KernelArgument &argument : spec.arguments)
        if (argument.name.starts_with("Z")) argument.shared_grid = "p";
      set_output("ZA[Sqrt[sp[l1, l1] + P^2]] ZB[Sqrt[sp[l1, l1] + P^2]] + Abs[cosL] ZA[k] ZB[k] + ZB[L]");
    }

    // Sets an output with three parts of the parameters only: they contain ZA[k], and RB[k^2, T] once
    void use_parameter_parts()
    {
      set_output("(1 + k^6)^(1/6) RBdot[k^2, sp[l1, l1]]/(ZA[k] + sp[l1, l1]) + n ZA[k] RB[k^2, T] Abs[cosL]");
    }

    // Sets an output whose lookups depend on L, on L and P, and on all three variables
    void use_all_levels()
    {
      set_output("RBdot[k^2, L^2]/(ZA[L] + RB[k^2, L^2])^2 (ZB[L + P] Abs[cosL] + V[L + P, L]^2 ZA[L + cosL P])");
    }

    // Sets a trace with the inputs of `kernel` and x = cosL^2, both as operations and with a table:
    // ZA[k] (3 x P^2 + 2 L^2)/P^2/(L^2 + P^2)^2 + (x L^4 P + 3 x L^5)/L^2/P^2 + x/L^2
    void use_table()
    {
      use_operations([](Operations &o) {
        const auto first = o.add(o.product({o.three, o.x, o.P, o.P}), o.product({o.two, o.L, o.L}));
        const auto second =
            o.add(o.product({o.x, o.L, o.L, o.L, o.L, o.P}), o.product({o.three, o.x, o.L, o.L, o.L, o.L, o.L}));
        return o.add(o.add(o.product({o.a, o.p, o.q, o.q, first}), o.product({second, o.l, o.p})),
                     o.product({o.x, o.l}));
      });
      set_table({{false, {0}, {{2, 1}, {4, 2}}, 2, 0, {3, std::nullopt, 4}},
                 {false, {}, {{3, 1}, {2, 1}}, 5, 4, {1, 3}},
                 {false, {}, {{3, 1}}, 0, 0, {1}}});
      set_output("RB[k^2, sp[l1, l1]] + n Abs[cosL]");
    }

    // The trace I ZA[k] (2 P + 3 x L)
    void use_imaginary_table()
    {
      use_operations([](Operations &o) {
        return o.product({o.a, o.add(o.product({o.two, o.P}), o.product({o.three, o.x, o.L}))});
      });
      std::swap(kernel.traces[0].real, kernel.traces[0].imaginary);
      set_table({{true, {0}, {}, 1, 0, {4, 3}}});
      set_output("I RB[k^2, sp[l1, l1]]");
    }

    // The trace x/L^2, where L is the only length
    void use_table_without_external_length()
    {
      use_operations([](Operations &o) { return o.product({o.x, o.l}); });
      set_table({{false, {}, {{3, 1}}, 0, 0, {1}}});
      kernel.lengths->external.reset();
      set_output("RB[k^2, sp[l1, l1]] + n Abs[cosL]");
    }

    FunKit::DiffrgKernelCode code() const { return write_diffrg_kernel(kernel, spec, theory, form()); }

    // The kernel without DiFfRG, with the regulator as further arguments
    std::string plain() const
    {
      FunKit::KernelSpec plain = spec;
      plain.name = "plain";
      plain.diffrg.reset();
      plain.arguments = {{"k"}, {"n"}, {"ZA"}, {"ZB"}, {"V"}, {"RB"}, {"RBdot"}};
      // It has no constant(): what is added to the integral is a term like the others, with a trace that is 1
      FunKit::TracedKernel with_constants = kernel;
      with_constants.traces.push_back({.constants = {1}, .operations = {{Kind::Constant, 0}}, .real = 0});
      for (FunKit::KernelOutput &output : with_constants.outputs)
        if (output.constant)
          output.terms.push_back({*output.constant, static_cast<FunKit::PosIdx>(kernel.traces.size())});
      return write_kernel(with_constants, plain, theory, form());
    }

    // The values of the kernel for DiFfRG and of the plain one at some points, one after the other. With a table, those
    // of the first come from it.
    std::vector<double> values(const std::string &unit) const
    {
      const auto [declaration, implementation, precomputed, outputs, long_products] = code();
      std::string parts; // the last arguments of the kernel
      for (std::size_t i = 0; i < precomputed; ++i)
        parts += ", Number(parts[" + std::to_string(i) + "])";
      const std::string plain_header = write_tmp("funkit_plain_kernel.hh", plain());
      const std::string number = spec.diffrg->number == NumberType::Float ? "float" : "double";
      const std::string result =
          outputs.size() == 1 ? "Number" : "DiFfRG::MultiValue<Number, " + std::to_string(outputs.size()) + ">";
      std::string included = implementation; // with the text of kernel.hh, which it includes
      const std::string line = "#include \"kernel.hh\"";
      included.replace(included.find(line), line.size(), declaration);
      const std::string joined = write_tmp("funkit_joined_kernel.hh", included);
      const std::string kernel_call = kernel.tables.empty() ? "kernel(" : "kernel_tab(table.data(), stride, ";
      // In a float kernel, a double is a mistake
      const std::vector<double> results = run_program(
          "#pragma GCC diagnostic error \"-Wdouble-promotion\"\n#include \"" + joined +
              "\"\n#pragma GCC diagnostic ignored " + "\"-Wdouble-promotion\"\n#include \"" + plain_header +
              "\"\n#include <cstdio>\n#include <tuple>\n#include <type_traits>\n#include <utility>\nusing Number = " +
              number + ";\nusing Result = " + result +
              R"cpp(;
// One number for all results of a kernel, in which each has another weight
template <class T> auto combined(const T &results)
{
  if constexpr (std::is_arithmetic_v<T>) return results;
  else {
    auto sum = results[0];
    for (std::size_t i = 1; i < sizeof(T) / sizeof(sum); ++i) sum += static_cast<decltype(sum)>(i + 1) * results[i];
    return sum;
  }
}
// A function of the arguments, where numbers it does not use according to the mask are NAN
template <class F, class Mask, class... T> auto with_used(const F &f, const Mask &mask, const std::tuple<T...> &arguments)
{
  static_assert(std::tuple_size_v<Mask> == sizeof...(T));
  const auto used = [](bool uses, const auto &x) {
    if constexpr (std::is_same_v<std::decay_t<decltype(x)>, Number>) return uses ? x : Number(NAN);
    else return x;
  };
  return [&]<std::size_t... i>(std::index_sequence<i...>) {
    return f(used(mask[i], std::get<i>(arguments))...);
  }(std::index_sequence_for<T...>());
}
int main()
{
  using namespace DiFfRG;
  const TestHandle<Number> ZA{Number(0.9)}, ZB{Number(0.4)}, V{Number(-2.)};
  const TestHandle<double> ZA2{0.9}, ZB2{0.4}, V2{-2.};
  for (int i = 0; i < 20; ++i) {
    const double unit = )cpp" +
              unit +
              R"cpp(, L = (0.1 + 0.3 * i) * unit, P = (3.1 - 0.1 * i) * unit;
    const double cosL = -0.95 + 0.09 * i, k = 1.5 - 0.05 * i, T = 0.3;
    const int n = 3;
    )cpp" +
              (parts.empty() ? ""
                             : "const auto parts = test_kernel<TestRegulator>::precompute(k, T, n, "
                               "TestInterpolator{0.9}, TestInterpolator{0.4}, TestInterpolator{-2.});") +
              R"cpp(
    static_assert(std::is_same_v<Result, decltype(test_kernel<TestRegulator>::kernel(Number(L), Number(cosL), Number(P),
                                                                                    k, T, n, ZA, ZB, V)cpp" +
              parts + R"cpp())>);
)cpp" + fill_table() +
              by_parts(declaration, parts) + R"cpp(
    std::printf("%.17g ", double(combined(test_kernel<TestRegulator>::)cpp" +
              kernel_call + R"cpp(Number(L), Number(cosL), Number(P), Number(k),
                                                                    Number(T), n, ZA, ZB, V)cpp" +
              parts + R"cpp()) +
                                 combined(test_kernel<TestRegulator>::constant(Number(P), Number(k), Number(T), n, ZA,
                                                                               ZB, V)cpp" +
              parts + R"cpp())));
    std::printf("%.17g\n", combined(plain_kernel::kernel(L, cosL, P, T, k, n, ZA2, ZB2, V2, TestRegulator::RB<double>,
                                                         TestRegulator::RBdot<double>)));
  }
}
)cpp",
          {BOILERPLATE_DIR + "diffrg"});
      for (const std::string &path : {joined, plain_header})
        std::filesystem::remove(path);
      return results;
    }

    // Stops the program if the integrand is something else by pre() and post(), and by split() and post_split()
    std::string by_parts(const std::string &declaration, const std::string &precomputed) const
    {
      const auto contains = [&](const std::string &text) { return declaration.find(text) != std::string::npos; };
      if (!contains("has_pre")) return "";
      const std::string suffix = kernel.tables.empty() ? "" : "_tab",
                        row = kernel.tables.empty() ? "" : "table.data(), stride, ";
      const auto call = [](const std::string &name, const std::string &first, const std::string &mask) {
        return "with_used([&](const auto &...a) { return Form::" + name + "(" + first + "a...); }, " + mask +
               ", arguments)";
      };
      std::string code = R"cpp(
    using Form = test_kernel<TestRegulator>;
    const auto arguments = std::make_tuple(Number(L), Number(cosL), Number(P), Number(k), Number(T), Number(n), ZA, ZB, V)cpp" +
                         precomputed + R"cpp();
    std::array<bool, std::tuple_size_v<decltype(arguments)>> all;
    all.fill(true);
    const auto same = [](const Result &x, const Result &y) {
      const Number a = combined(x), b = combined(y);
      return std::abs(a - b) <= (sizeof(Number) == 4 ? 1e-5 : 1e-13) * std::abs(a);
    };
    static_assert(Form::has_pre && Form::pre_reads[0] && !Form::pre_reads[1] && !Form::pre_reads[2]);
    const auto pre = )cpp" +
                         call("pre", "", "Form::pre_reads") +
                         ";\n    const Result whole = " + call("kernel" + suffix, row, "all") +
                         ";\n    if (!same(whole, " + call("post" + suffix, "pre, " + row, "all") + ")) return 1;\n";
      if (contains("has_split"))
        code += "    static_assert(Form::has_split && !Form::split_reads[1]);\n    const auto split = " +
                call("split" + suffix, "pre, ", "Form::split_reads") + ";\n    if (!same(whole, " +
                call("post_split" + suffix, "pre, split, " + row, "all") + ")) return 1;\n";
      return code;
    }

    // Fills a table with every second entry in use. The lengths are not a number, as the table must not depend on them.
    std::string fill_table() const
    {
      if (kernel.tables.empty()) return "";
      return R"cpp(
    using Kernel = test_kernel<TestRegulator>;
    static_assert(Kernel::has_tab && !Kernel::tab_box_mask[0] && Kernel::tab_box_mask[1] && !Kernel::tab_ext_mask[0]);
    static_assert(Kernel::tab_box_mask.size() == 2 && Kernel::tab_ext_mask.size() == 1);
    constexpr std::size_t stride = 2;
    std::array<double, stride * Kernel::tab_size> entries{};
    Kernel::tab(entries.data(), stride, NAN, cosL, NAN, k, T, n, ZA, ZB, V);
    std::array<Number, entries.size()> table{};
    for (std::size_t e = 0; e < entries.size(); ++e)
      table[e] = Number(entries[e]);)cpp";
    }

    // The lengths of the momenta are in the given unit
    void check(double tolerance, const std::string &unit = "1") const
    {
      const std::vector<double> results = values(unit);
      REQUIRE(results.size() == 40);
      for (std::size_t i = 0; i < results.size(); i += 2) {
        INFO("Point " << i / 2 << ": " << results[i] << ", plain " << results[i + 1]);
        CHECK(std::abs(results[i] - results[i + 1]) <= tolerance * (1 + std::abs(results[i + 1])));
      }
    }
  };
} // namespace

TEST_CASE("A kernel for DiFfRG gives the values of the plain one", "[emit][diffrg]")
{
  Fixture f;
  f.check(1e-13);
  f.spec.diffrg->number = NumberType::Float;
  f.check(2e-5);

  f.use_parameter_parts();
  f.check(2e-5);
  f.use_all_levels();
  f.check(2e-5);
  f.spec.diffrg->number = NumberType::Double;
  f.check(1e-13);
  f.use_parameter_parts();
  f.check(1e-13);

  // The imaginary part of a trace
  f.spec.diffrg->number = NumberType::Float;
  f.kernel.traces[0].imaginary = f.kernel.traces[0].real;
  f.kernel.traces[0].real.reset();
  f.set_output("I RB[k^2, T]");
  f.check(2e-5);
}

TEST_CASE("The text of a kernel for DiFfRG", "[emit][diffrg]")
{
  Fixture f;
  // Each word separated by one space
  const auto words = [](const std::string &text) {
    std::istringstream stream(text);
    std::string result;
    for (std::string word; stream >> word;)
      result += (result.empty() ? "" : " ") + word;
    return result;
  };
  const auto [declaration, implementation, precomputed, outputs, long_products] = f.code();
  CHECK(outputs == std::vector<std::string>{"a"});
  CHECK_THAT(declaration + implementation, !ContainsSubstring("MultiValue"));
  // The parts with only parameters are ZA[k], for the trace, and the powers in the output
  CHECK(precomputed == 3);
  const std::string arguments = "kernel(const double L, const double cosL, const double P, const double k, const "
                                "double T, const double n, const kernel_handle_t<TestInterpolator, "
                                "double> &ZA, const kernel_handle_t<TestInterpolator, double> &ZB, const "
                                "kernel_handle_t<TestInterpolator, double> &V, const double c_1, "
                                "const double c_2, const double c_3)";
  CHECK_THAT(words(declaration), ContainsSubstring("static KOKKOS_INLINE_FUNCTION double " + arguments + ";"));
  CHECK_THAT(words(declaration), ContainsSubstring("static KOKKOS_INLINE_FUNCTION double RB("));
  CHECK_THAT(declaration, !ContainsSubstring("RF") && !ContainsSubstring("return x_"));
  CHECK_THAT(words(implementation), ContainsSubstring("test_kernel<Regulator_>::" + arguments + " {"));
  CHECK_THAT(implementation, ContainsSubstring("using compute::") && ContainsSubstring("Kokkos::cbrt") &&
                                 !ContainsSubstring("std::") && !ContainsSubstring("auto &"));

  f.spec.diffrg->number = NumberType::Float;
  const FunKit::DiffrgKernelCode code = f.code();
  CHECK_THAT(code.declaration + code.implementation,
             ContainsSubstring("3.1f") && ContainsSubstring("kernel_handle_t<TestInterpolator, float>"));
}

TEST_CASE("Long traces of a kernel for DiFfRG are not inlined", "[emit][diffrg]")
{
  // The compiler takes minutes and many GB for a kernel in which all traces are inlined, and the registers of a GPU do
  // not suffice for it
  Fixture f;
  const std::string own_function = "KOKKOS_FUNCTION __attribute__((noinline)) double ";
  for (const int terms : {20, 1000}) {
    f.use_operations([&](Fixture::Operations &o) {
      FunKit::PosIdx sum = o.a;
      for (int i = 0; i < terms; ++i)
        sum = o.add(o.product({sum, o.x}), o.p);
      return sum;
    });
    f.set_output("1");
    const auto code = f.code();
    CHECK_THAT(code.declaration, ContainsSubstring("static KOKKOS_INLINE_FUNCTION double kernel("));
    if (terms == 20) {
      CHECK_THAT(code.declaration + code.implementation, !ContainsSubstring("noinline"));
    } else {
      CHECK_THAT(code.declaration, ContainsSubstring("static " + own_function + "trace_1("));
      CHECK_THAT(code.implementation, ContainsSubstring(own_function + "test_kernel<Regulator_>::trace_1("));
    }
  }
}

TEST_CASE("A kernel knows whether it has long products of matrices", "[emit][diffrg]")
{
  for (const int terms : {1000, 4000}) {
    Fixture f;
    f.use_operations([&](Fixture::Operations &o) {
      FunKit::PosIdx sum = o.a;
      for (int i = 0; i < terms; ++i)
        sum = o.add(o.product({sum, o.x}), o.p);
      return sum;
    });
    f.set_output("1");
    CHECK(!f.code().long_products); // a polynomial
    f.kernel.traces.at(0).matrix_products = true;
    CHECK(f.code().long_products == (terms == 4000));
    f.set_table({{false, {}, {{3, 1}}, 0, 0, {1}}});
    CHECK(!f.code().long_products);
  }
}

TEST_CASE("The functions of a large table for DiFfRG are not inlined", "[emit][diffrg][tables]")
{
  Fixture f;
  for (const int terms : {20, 1000}) {
    f.use_table();
    FunKit::TraceFromTable &table = f.kernel.tables[0].value();
    for (int i = 0; i < terms; ++i) {
      const auto last = static_cast<FunKit::PosIdx>(table.operations.size() - 1);
      table.operations.push_back({Kind::Multiply, last, 0});
      table.operations.push_back({Kind::Add, last + 1, 2});
    }
    table.parts[0].coefficients[0] = static_cast<FunKit::PosIdx>(table.operations.size() - 1);
    const auto code = f.code();
    CHECK_THAT(code.declaration, ContainsSubstring(terms == 20 ? "static KOKKOS_INLINE_FUNCTION void coefficients_1("
                                                               : "static KOKKOS_FUNCTION __attribute__((noinline)) "
                                                                 "void coefficients_1("));
  }
}

TEST_CASE("A table with a limit is not used beyond it", "[emit][diffrg][tables]")
{
  Fixture f;
  f.use_table();
  f.kernel.tables[0]->limited_inverses = {2, 4}; // 1/P^2 and 1/(L^2 + P^2)
  f.kernel.tables[0]->limit = 1;                 // which is at L = P
  f.check(1e-13);
  CHECK_THAT(f.code().implementation, ContainsSubstring(" * L * L > 1 ? trace_1("));

  // With a wrong table, the values are right only for L > P
  const std::vector<double> results = f.values("1");
  f.kernel.tables[0]->parts.clear();
  f.kernel.tables[0]->parts.push_back({false, {}, {}, 0, 0, {std::nullopt, 3}});
  const std::vector<double> wrong_below = f.values("1");
  for (std::size_t i = 0; i < 20; ++i) {
    const double L = 0.1 + 0.3 * static_cast<double>(i), P = 3.1 - 0.1 * static_cast<double>(i);
    CHECK((std::abs(wrong_below[2 * i] - results[2 * i]) < 1e-13 * std::abs(results[2 * i])) == (L > P));
  }
}

TEST_CASE("Many traces of a kernel for DiFfRG are not all inlined", "[emit][diffrg]")
{
  Fixture f;
  for (const std::size_t traces : {10, 400}) {
    f.use_operations([&](Fixture::Operations &o) {
      FunKit::PosIdx sum = o.a;
      for (int i = 0; i < 100; ++i)
        sum = o.add(o.product({sum, o.x}), o.p);
      return sum;
    });
    f.kernel.traces.assign(traces, f.kernel.traces[0]);
    f.kernel.outputs[0].terms.clear();
    for (std::size_t i = 0; i < traces; ++i)
      f.kernel.outputs[0].terms.push_back({f.scalar("1"), i});
    const std::string text = f.code().declaration;
    const auto count = [&](const std::string &specifiers) {
      std::size_t result = 0;
      for (std::size_t at = 0; (at = text.find(specifiers + " double trace_", at)) != std::string::npos; ++at)
        ++result;
      return result;
    };
    const std::size_t inlined = count("KOKKOS_INLINE_FUNCTION"), own = count("noinline))");
    CHECK(inlined + own == traces);
    CHECK((own == 0) == (traces == 10));
    CHECK(inlined > 0);
  }
}

TEST_CASE("Long sums of a kernel for DiFfRG are added up while the traces are computed", "[emit][diffrg]")
{
  Fixture f;
  const FunKit::TraceResult trace = f.kernel.traces[0];
  for (const std::size_t outputs : {1, 2}) {
    const std::vector<std::string> factors{"cosL", "3 RB[k^2, sp[l1, l1]]", "-2/3 L^2 ZB[k]"};
    f.kernel.traces.clear();
    f.kernel.outputs.assign(outputs, f.kernel.outputs[0]);
    for (std::size_t o = 0; o < outputs; ++o) {
      f.kernel.outputs[o].name = std::string(1, static_cast<char>('a' + o));
      f.kernel.outputs[o].terms.clear();
    }
    for (std::size_t i = 0; i < 80; ++i) {
      f.kernel.traces.push_back(trace);
      f.kernel.traces.back().constants = {3.1 + 0.1 * static_cast<double>(i)};
      for (FunKit::KernelOutput &output : f.kernel.outputs)
        output.terms.push_back({f.scalar(factors[i % 3] + " P^" + std::to_string(i % 5)), i});
    }
    // One that is a number
    f.kernel.traces[40] = FunKit::TraceResult{.constants = {0.7}, .operations = {{Kind::Constant, 0}}};
    f.kernel.traces[40].real = 0;
    const std::string text = f.code().implementation;
    for (std::size_t o = 1; o <= outputs; ++o)
      CHECK(text.find("sum_" + std::to_string(o) + " += ") < text.find("re_2 = "));
    CHECK_THAT(f.plain(), !ContainsSubstring("sum_"));
    f.check(1e-12);
  }
}

TEST_CASE("The parts of a kernel for DiFfRG with only parameters", "[emit][diffrg]")
{
  Fixture f;
  f.kernel.outputs = {{"a", {}}};
  f.kernel.traces = {{{1.}, {{Kind::Constant, 0}}, 0, {}}};
  f.set_output("Abs[cosL] RB[k^2, sp[l1, l1]]");
  const FunKit::DiffrgKernelCode plain = f.code();
  CHECK(plain.precomputed == 0);
  CHECK_THAT(plain.declaration + plain.implementation, !ContainsSubstring("precompute"));

  // They are computed in double, also with the regulator
  f.use_parameter_parts();
  f.spec.diffrg->number = NumberType::Float;
  const auto [declaration, implementation, precomputed, outputs, long_products] = f.code();
  CHECK(precomputed == 3);
  CHECK_THAT(declaration,
             ContainsSubstring("static device::array<double, 3> precompute(const double k, const double T, "
                               "const double n,\n        const TestInterpolator &ZA"));
  CHECK_THAT(declaration, ContainsSubstring("double RB(const double k2") && !ContainsSubstring("float RB(const") &&
                              !ContainsSubstring("double RBdot(") && ContainsSubstring("float RBdot("));
  CHECK_THAT(implementation, ContainsSubstring("ZA(k)") && ContainsSubstring("RB(k * k, T)"));
}

TEST_CASE("The parts of a kernel for DiFfRG that not all variables change", "[emit][diffrg]")
{
  Fixture f;
  const auto text = [](const FunKit::DiffrgKernelCode &code) { return code.declaration + code.implementation; };
  f.use_all_levels();
  const FunKit::DiffrgKernelCode code = f.code();
  // One number for the regulator and the propagators at L, and one for each lookup at L + P
  CHECK_THAT(code.declaration,
             ContainsSubstring("pre() computes what depends only on L and the parameters") &&
                 ContainsSubstring("static constexpr std::array<bool, 10> pre_reads{true, false, false, true, false, "
                                   "false, true, false, false, false};") &&
                 ContainsSubstring("static KOKKOS_INLINE_FUNCTION device::array<double, 1> pre(") &&
                 ContainsSubstring("split() computes what does not depend on cosL") &&
                 ContainsSubstring("static KOKKOS_INLINE_FUNCTION device::array<double, 2> split("));

  // In a heat bath, the last variable is a frequency, for which pre() is computed as well. There is no split().
  FunKit::Theory hot = f.theory;
  hot.spacetime.heat_bath = true;
  FunKit::KernelSpec thermal = f.spec;
  thermal.frame = *f.theory.find_frame("thermal");
  f.set_output("ZA[L + w] ZB[L]");
  CHECK_THAT(write_diffrg_kernel(f.kernel, thermal, hot, form()).declaration,
             ContainsSubstring("only on L and w and the parameters") && !ContainsSubstring("has_split") &&
                 ContainsSubstring("device::array<double, 1> pre("));

  // DiFfRG is slower with a split() that only saves regulators
  f.set_output("ZA[L] RB[k^2, L^2 + P^2] Abs[cosL]");
  CHECK_THAT(text(f.code()), ContainsSubstring("has_pre") && !ContainsSubstring("split"));

  // Without a lookup, there is nothing worth it
  f.set_output("(L^2 + k^2)^(1/3) Abs[cosL]");
  CHECK_THAT(text(f.code()), !ContainsSubstring("has_pre") && !ContainsSubstring("split"));
}

TEST_CASE("Whether a kernel for DiFfRG is a rational function of the frequency", "[emit][diffrg]")
{
  Fixture f;
  FunKit::Theory hot = f.theory;
  hot.spacetime.heat_bath = true;
  f.spec.frame = *f.theory.find_frame("thermal");
  const auto declaration = [&](const std::string &output) {
    f.set_output(output);
    return write_diffrg_kernel(f.kernel, f.spec, hot, form()).declaration;
  };
  const std::string trait = "static constexpr bool matsubara_rational = true;",
                    spatial = "(w + Pi T) RBdot[k^2, L^2]/(ZA[L] sp[l1, l1] + RB[k^2, L^2])^2";
  CHECK_THAT(declaration(spatial), ContainsSubstring(trait));

  // It says what prevents it, in the output or in a trace
  CHECK_THAT(declaration("RBdot[k^2, sp[l1, l1]]/(k^2 + sp[l1, l1])"),
             !ContainsSubstring(trait) &&
                 ContainsSubstring("// Not matsubara_rational: it contains RBdot[k^2, L^2 + w^2]\n"));
  f.kernel.inputs[0] = f.scalar("ZA[Sqrt[sp[l1, l1]]]");
  CHECK_THAT(declaration(spatial),
             !ContainsSubstring(trait) && ContainsSubstring("it contains ZA[(L^2 + w^2)^(1/2)]\n"));
  f.kernel.inputs[0] = f.scalar("ZA[L]");

  // DiFfRG puts its points where w is small, but an external frequency moves the poles away from there
  FunKit::Frame::Entry &p = f.spec.frame.momenta.at(0);
  p.components.at(0) = p.components.at(1);
  CHECK_THAT(declaration(spatial),
             !ContainsSubstring(trait) && ContainsSubstring("the frequency of p depends on P, which shifts"));

  // Without a heat bath, there is no frequency
  CHECK_THAT(f.code().declaration, !ContainsSubstring("matsubara") && !ContainsSubstring("rational"));
}

TEST_CASE("Whether a kernel for DiFfRG is even in the frequency", "[emit][diffrg]")
{
  Fixture f;
  FunKit::Theory hot = f.theory;
  hot.spacetime.heat_bath = true;
  f.spec.frame = *f.theory.find_frame("thermal");
  const auto declaration = [&](const std::vector<std::string> &outputs) {
    f.set_outputs(outputs);
    return write_diffrg_kernel(f.kernel, f.spec, hot, form()).declaration;
  };
  const std::string trait = "static constexpr bool matsubara_even = true;",
                    even = "RBdot[k^2, sp[l1, l1]]/(ZA[Sqrt[sp[l1, l1]]] sp[l1, l1] + RB[k^2, sp[l1, l1]])^2";
  CHECK_THAT(declaration({even}), ContainsSubstring(trait));
  CHECK_THAT(declaration({even, "w^4"}), ContainsSubstring(trait));

  // All results have to be even. It says what prevents it
  CHECK_THAT(declaration({even, "w"}),
             !ContainsSubstring(trait) && ContainsSubstring("// Not matsubara_even: 'b' is odd in w\n"));
  CHECK_THAT(declaration({"RF[k^2, L^2 + (w + Pi T)^2]"}),
             !ContainsSubstring(trait) &&
                 ContainsSubstring("// Not matsubara_even: w + Pi T is neither even nor odd in w\n"));

  // The trace is a (x^2 - 3.1 x) for its inputs a and x
  f.kernel.inputs[1] = f.scalar("w");
  CHECK_THAT(declaration({even}),
             !ContainsSubstring(trait) &&
                 ContainsSubstring("// Not matsubara_even: trace_1() is neither even nor odd in w\n"));
  f.kernel.inputs[1] = f.scalar("w^2");
  CHECK_THAT(declaration({even}), ContainsSubstring(trait));

  // Without a heat bath, there is no frequency
  CHECK_THAT(f.code().declaration, !ContainsSubstring("matsubara"));
}

TEST_CASE("Whether a kernel for DiFfRG is even in an azimuthal angle", "[emit][diffrg]")
{
  Fixture f;
  f.spec.frame = *f.theory.find_frame("plane");
  const auto declaration = [&](const std::vector<std::string> &outputs) {
    f.set_outputs(outputs);
    return f.code().declaration;
  };
  const std::string trait = "static constexpr bool phi_even = true;", even = "ZA[L Cos[phi]]/(L^2 + Sin[phi]^2)";
  CHECK_THAT(declaration({even}), ContainsSubstring(trait));
  CHECK_THAT(declaration({even, "Cos[phi] + Abs[Sin[phi]]"}), ContainsSubstring(trait));

  // All results have to be even. It says what prevents it
  CHECK_THAT(declaration({even, "Sin[phi]"}),
             !ContainsSubstring(trait) && ContainsSubstring("// Not phi_even: 'b' is odd in phi\n"));
  CHECK_THAT(declaration({"ZA[P + L Sin[phi]]"}),
             !ContainsSubstring(trait) &&
                 ContainsSubstring("// Not phi_even: P + L Sin[phi] is neither even nor odd in phi\n"));

  // The trace is a (x^2 - 3.1 x) for its inputs a and x
  f.kernel.inputs[1] = f.scalar("Sin[phi]");
  CHECK_THAT(declaration({even}), !ContainsSubstring(trait) &&
                                      ContainsSubstring("// Not phi_even: trace_1() is neither even nor odd in phi\n"));
  f.kernel.inputs[1] = f.scalar("Cos[phi]");
  CHECK_THAT(declaration({even}), ContainsSubstring(trait));

  // DiFfRG replaces 2 Pi - phi by phi, which needs more than an even function: phi^2 is not periodic
  for (const std::string not_periodic : {"phi^2", "Cos[phi/2]"})
    CHECK_THAT(declaration({not_periodic}),
               !ContainsSubstring(trait) &&
                   ContainsSubstring("// Not phi_even: phi is not only in Cos[phi] and Sin[phi]\n"));

  // In a heat bath, the angle is the last variable before the frequency
  FunKit::Theory hot = f.theory;
  hot.spacetime.heat_bath = true;
  f.spec.frame = *f.theory.find_frame("thermal_plane");
  f.set_output("Cos[phi]/(L^2 + w^2)");
  CHECK_THAT(write_diffrg_kernel(f.kernel, f.spec, hot, form()).declaration,
             ContainsSubstring(trait) && ContainsSubstring("static constexpr bool matsubara_even = true;"));

  // There is no such angle if the last variable is a cosine
  f.spec.frame = *f.theory.find_frame("prop");
  f.kernel.inputs[1] = f.scalar("sp[l1, p]");
  CHECK_THAT(declaration({"ZA[L]"}), !ContainsSubstring("_even"));
}

TEST_CASE("Whether the regulator cuts off a kernel for DiFfRG in the frequency", "[emit][diffrg]")
{
  Fixture f;
  FunKit::Theory hot = f.theory;
  hot.spacetime.heat_bath = true;
  f.spec.frame = *f.theory.find_frame("thermal");
  const auto declaration = [&](const std::vector<std::string> &outputs) {
    f.set_outputs(outputs);
    return write_diffrg_kernel(f.kernel, f.spec, hot, form()).declaration;
  };
  // The regulator says whether it falls off fast enough
  const std::string trait =
      "static constexpr bool matsubara_finite_extent = requires { requires Regulator::cuts_off; };";
  const std::string cut_off = "RBdot[k^2, sp[l1, l1]]/(sp[l1, l1] + RB[k^2, sp[l1, l1]])^2",
                    spatial = "RBdot[k^2, L^2]/(sp[l1, l1] + RB[k^2, L^2])^2";
  CHECK_THAT(declaration({cut_off}), ContainsSubstring(trait));
  CHECK_THAT(declaration({cut_off, "w RF[k^2, L^2 + (w + Pi T)^2]"}), ContainsSubstring(trait));

  // It says what prevents it, in the outputs or in a trace
  CHECK_THAT(declaration({cut_off, spatial}),
             !ContainsSubstring(trait) &&
                 ContainsSubstring("// Not matsubara_finite_extent: no regulator cuts off the factor of trace_1() in "
                                   "'b' at large w\n"));
  CHECK_THAT(declaration({cut_off + " Exp[w]"}),
             !ContainsSubstring(trait) &&
                 ContainsSubstring("// Not matsubara_finite_extent: Exp[w] may outgrow the regulator\n"));
  f.kernel.inputs[1] = f.scalar("Exp[w]");
  CHECK_THAT(declaration({cut_off}), !ContainsSubstring(trait) && ContainsSubstring("Exp[w] may outgrow"));

  // Without a heat bath, there is no frequency
  CHECK_THAT(f.code().declaration, !ContainsSubstring("matsubara"));
}

TEST_CASE("A kernel for DiFfRG of which the regulator cuts off a part in the frequency", "[emit][diffrg]")
{
  Fixture f;
  FunKit::Theory hot = f.theory;
  hot.spacetime.heat_bath = true;
  f.spec.frame = *f.theory.find_frame("thermal");
  // The traces x, x^2, a x^2 and the number 2.5, for the inputs a and x
  f.kernel.traces = {{{}, {{Kind::Input, 1}}, 0, {}},
                     {{}, {{Kind::Input, 1}, {Kind::Multiply, 0, 0}}, 1, {}},
                     {{}, {{Kind::Input, 0}, {Kind::Input, 1}, {Kind::Multiply, 1, 1}, {Kind::Multiply, 0, 2}}, 3, {}},
                     {{2.5}, {{Kind::Constant, 0}}, 0, {}}};
  const std::string cut_off = "RBdot[k^2, sp[l1, l1]]/(ZA[L] sp[l1, l1] + RB[k^2, sp[l1, l1]])^2",
                    spatial = "RBdot[k^2, L^2]/(ZA[L] sp[l1, l1] + RB[k^2, L^2])^2";
  const auto set_outputs = [&](const std::vector<std::vector<std::pair<std::string, FunKit::PosIdx>>> &outputs) {
    f.kernel.outputs.clear();
    for (const auto &terms : outputs) {
      FunKit::KernelOutput &output = f.kernel.outputs.emplace_back();
      output.name = std::string(1, static_cast<char>('a' + f.kernel.outputs.size() - 1));
      for (const auto &[coefficient, trace] : terms)
        output.terms.push_back({f.scalar(coefficient), trace});
    }
  };
  const auto code = [&] { return write_diffrg_kernel(f.kernel, f.spec, hot, form()); };
  // The body of a function
  const auto body = [](const std::string &implementation, const std::string &function) {
    const std::size_t begin = implementation.find("::" + function + "(");
    REQUIRE(begin != std::string::npos);
    return implementation.substr(begin, implementation.find("\n  }\n", begin) - begin);
  };
  const std::string trait = "static constexpr bool matsubara_split = requires { requires Regulator::cuts_off; };";

  // trace_1() and trace_4() have only factors that are cut off, trace_2() and trace_3() also others
  set_outputs({{{cut_off, 0}, {"w ZA[Sqrt[sp[l1, l1]]] " + cut_off, 1}, {spatial, 2}, {cut_off, 3}},
               {{"n " + cut_off, 0}, {spatial, 1}}});
  for (const NumberType number : {NumberType::Double, NumberType::Float}) {
    f.spec.diffrg->number = number;
    const auto [declaration, implementation, precomputed, outputs, long_products] = code();
    CHECK_THAT(declaration,
               ContainsSubstring(trait) && !ContainsSubstring("bool matsubara_finite_extent") &&
                   ContainsSubstring("// Not matsubara_finite_extent: no regulator cuts off the factor of trace_3()"));
    CHECK_THAT(body(implementation, "kernel_finite_extent"),
               ContainsSubstring("trace_1(") && !ContainsSubstring("trace_2(") && !ContainsSubstring("trace_3(") &&
                   ContainsSubstring("re_4 = ") && !ContainsSubstring("pre_"));
    CHECK_THAT(body(implementation, "kernel_tail"), !ContainsSubstring("trace_1(") && ContainsSubstring("trace_2(") &&
                                                        ContainsSubstring("trace_3(") && !ContainsSubstring("re_4") &&
                                                        !ContainsSubstring("pre_"));

    // The two parts are the whole
    std::string included = implementation;
    const std::string line = "#include \"kernel.hh\"";
    included.replace(included.find(line), line.size(), declaration);
    const std::string header = write_tmp("funkit_joined_kernel.hh", included);
    std::string parts;
    for (std::size_t i = 0; i < precomputed; ++i)
      parts += ", Number(parts[" + std::to_string(i) + "])";
    const std::string arguments = "(L, w, P, k, T, n, ZA, ZB, V" + parts + ")";
    const std::vector<double> results = run_program(
        "#include \"" + header +
            "\"\n#include <cstdio>\nusing Number = " + (number == NumberType::Float ? "float" : "double") + R"cpp(;
struct CutOff : DiFfRG::TestRegulator {
  static constexpr bool cuts_off = true;
};
int main()
{
  using namespace DiFfRG;
  static_assert(test_kernel<CutOff>::matsubara_split && !test_kernel<TestRegulator>::matsubara_split);
  const TestHandle<Number> ZA{Number(0.9)}, ZB{Number(0.4)}, V{Number(-2.)};
  for (int i = 0; i < 10; ++i) {
    const Number L = Number(0.1 + 0.3 * i), P = Number(3.1 - 0.1 * i), w = Number(1.3 - 0.4 * i), k = 1, T = Number(0.3),
                 n = 3;
    [[maybe_unused]] const auto parts = )cpp" +
            (precomputed == 0 ? "0"
                              : "test_kernel<CutOff>::precompute(k, T, n, TestInterpolator{0.9}, "
                                "TestInterpolator{0.4}, TestInterpolator{-2.})") +
            R"cpp(;
    using Kernel = test_kernel<CutOff>;
    const auto whole = Kernel::kernel)cpp" +
            arguments + ", finite_extent = Kernel::kernel_finite_extent" + arguments + ", tail = Kernel::kernel_tail" +
            arguments + R"cpp(;
    for (std::size_t o = 0; o < 2; ++o)
      std::printf("%.17g %.17g %.17g\n", double(whole[o]), double(finite_extent[o]), double(tail[o]));
  }
}
)cpp",
        {BOILERPLATE_DIR + "diffrg"});
    std::filesystem::remove(header);
    REQUIRE(results.size() == 60);
    for (std::size_t i = 0; i < results.size(); i += 3) {
      INFO("Result " << i / 3 << ": " << results[i] << ", parts " << results[i + 1] << " and " << results[i + 2]);
      CHECK(std::abs(results[i] - results[i + 1] - results[i + 2]) <=
            (number == NumberType::Float ? 1e-5 : 1e-14) * (std::abs(results[i + 1]) + std::abs(results[i + 2])));
      CHECK(results[i + 1] != 0);
      CHECK(results[i + 2] != 0);
    }
  }

  // Both parts have to be even. Here only their sum is.
  const std::string even = "static constexpr bool matsubara_even = true;";
  CHECK_THAT(code().declaration, !ContainsSubstring(even));
  set_outputs({{{cut_off, 0}, {spatial, 1}}});
  CHECK_THAT(code().declaration, ContainsSubstring(trait) && ContainsSubstring(even));
  set_outputs({{{"w " + cut_off, 3}, {"-2 w " + cut_off, 2}, {spatial, 2}}});
  f.kernel.traces[2] = {{1.}, {{Kind::Constant, 0}}, 0, {}};
  f.kernel.traces[3] = {{2.}, {{Kind::Constant, 0}}, 0, {}};
  CHECK_THAT(code().declaration, ContainsSubstring("// Not matsubara_even: 'a' is odd in w\n"));

  // What may outgrow the regulator is not in the part that it cuts off
  set_outputs({{{cut_off + " Exp[w]", 0}, {cut_off, 1}, {spatial, 2}}});
  CHECK_THAT(body(code().implementation, "kernel_finite_extent"),
             !ContainsSubstring("trace_1(") && ContainsSubstring("trace_2("));

  // There is nothing to split if the regulator cuts off all or nothing
  for (const std::string &coefficient : {cut_off, spatial}) {
    set_outputs({{{coefficient, 0}, {coefficient, 1}}});
    CHECK_THAT(code().declaration, !ContainsSubstring("matsubara_split") && !ContainsSubstring("kernel_tail"));
  }
}

TEST_CASE("A kernel for DiFfRG in a heat bath that is not integrated over the frequency", "[emit][diffrg]")
{
  Fixture f;
  FunKit::Theory hot = f.theory;
  hot.spacetime.heat_bath = true;
  f.use_all_levels();
  // The last variable is an angle. The kernel is that of the vacuum, with a split() for it
  const std::string declaration = write_diffrg_kernel(f.kernel, f.spec, hot, form()).declaration;
  CHECK(declaration == f.code().declaration);
  CHECK_THAT(declaration, ContainsSubstring("split(") && !ContainsSubstring("matsubara"));
}

TEST_CASE("A kernel for DiFfRG with several results", "[emit][diffrg]")
{
  Fixture f;
  for (const auto &[number, tolerance] : {std::pair{NumberType::Double, 1e-13}, {NumberType::Float, 2e-5}}) {
    f.spec.diffrg->number = number;
    f.set_outputs({"ZA[L + P] Abs[cosL] + n", "ZA[k] ZB[P]", "T"});
    f.check(tolerance);

    // With all forms of the kernel: a lookup that two results need is written once
    f.use_table();
    const std::string propagator = "RBdot[k^2, L^2]/(ZA[L] + RB[k^2, L^2])^2 ";
    f.set_outputs({propagator + "ZB[L + P] Abs[cosL]", propagator + "ZB[L + P] ZA[L + cosL P]"});
    f.check(tolerance);
    const auto [declaration, implementation, precomputed, outputs, long_products] = f.code();
    CHECK(outputs == std::vector<std::string>{"a", "b"});
    CHECK_THAT(declaration, ContainsSubstring("// Results: a, b\n") &&
                                ContainsSubstring("#include \"DiFfRG/common/multi_value.hh\"") &&
                                ContainsSubstring("post_split_tab("));
    CHECK_THAT(implementation, ContainsSubstring("return MultiValue<") && ContainsSubstring("ZB(L + P)") &&
                                   !ContainsSubstring("std::array"));
    CHECK(implementation.find("ZB(L + P)") == implementation.rfind("ZB(L + P)"));
  }
}

TEST_CASE("What is added to the integral of a kernel for DiFfRG", "[emit][diffrg]")
{
  Fixture f;
  CHECK_THAT(f.code().declaration, ContainsSubstring(" constant(") && ContainsSubstring("{ return 0; }"));
  for (const auto &[number, tolerance] : {std::pair{NumberType::Double, 1e-13}, {NumberType::Float, 2e-5}}) {
    f.spec.diffrg->number = number;
    f.set_output("ZA[L + P] Abs[cosL] + n");
    f.kernel.outputs[0].constant = f.scalar("n ZB[Sqrt[sp[p, p]]]/3 - RB[k^2, sp[p, p]] V[P, T] + Sqrt[1 + k^2]");
    f.check(tolerance);
    const auto [declaration, implementation, precomputed, outputs, long_products] = f.code();
    CHECK_THAT(declaration, ContainsSubstring(" constant(") && !ContainsSubstring("{ return 0; }"));
    CHECK_THAT(implementation, ContainsSubstring("ZB(abs(P))"));

    // One of two results has none
    f.set_outputs({"ZA[L + P] Abs[cosL] + n", "ZA[k] ZB[P]"});
    f.kernel.outputs[1].constant = f.scalar("n ZB[P]");
    f.check(tolerance);
  }
  f.kernel.outputs[1].constant = f.scalar("I n");
  REQUIRE_THROWS_WITH(f.code(), ContainsSubstring("its result 'b' is complex"));
  f.kernel.outputs[1].constant = f.scalar("m2");
  REQUIRE_THROWS_WITH(f.code(), ContainsSubstring("the kernel depends on m2, which are not among its arguments"));
}

TEST_CASE("Interpolators on a shared grid", "[emit][diffrg]")
{
  Fixture f;
  f.use_shared_grid();
  f.check(1e-13);
  const std::string text = f.code().implementation;
  CHECK_THAT(text, ContainsSubstring("const auto i_1 = ZA.index(sqrt(") && ContainsSubstring("ZA.at(i_1)") &&
                       ContainsSubstring("ZB.at(i_1)") && ContainsSubstring("ZB(L)") && !ContainsSubstring("i_2"));
  // What is computed once is looked up as usual
  CHECK_THAT(text, ContainsSubstring("ZA(k)") && ContainsSubstring("ZB(k)"));
  CHECK_THAT(f.plain(), !ContainsSubstring(".at("));

  f.spec.diffrg->number = NumberType::Float;
  f.check(2e-5);
}

TEST_CASE("Many lookups of a kernel for DiFfRG are not inlined", "[emit][diffrg]")
{
  Fixture f;
  for (const int lookups : {10, 120}) {
    std::string output = "RB[k^2, sp[l1, l1]]";
    for (int i = 1; i <= lookups / 5; ++i) {
      const std::string length = "Sqrt[" + std::to_string(i) + " sp[l1, l1] + k^2]";
      output += " + ZA[" + length + "] ZB[" + length + "] + V[L, " + std::to_string(i) + " cosL]" + " + ZA[" +
                std::to_string(i + 1) + " L] + ZB[" + std::to_string(i + 1) + " P]";
    }
    f.use_shared_grid();
    f.set_output(output);
    f.spec.arguments.at(5).shared_grid = "vertices"; // V
    f.spec.diffrg->number = NumberType::Double;
    f.check(1e-13);
    const auto [declaration, implementation, precomputed, outputs, long_products] = f.code();
    const auto has = [](const std::string &code, const std::string &text) {
      return code.find(text) != std::string::npos;
    };
    CHECK(has(declaration, "noinline)) auto look_up(") == (lookups > 100));
    CHECK(has(implementation, "position_of(ZA, ") == (lookups > 100));
    CHECK(has(implementation, "look_up_at(ZB, i_") == (lookups > 100));
    CHECK(has(implementation, "position_moved_along<1>(V, i_") == (lookups > 100));
    CHECK(has(implementation, "= ZA.index(") == (lookups < 100));
    f.spec.diffrg->number = NumberType::Float;
    f.check(2e-5);
  }
}

TEST_CASE("A kernel for DiFfRG with a table", "[emit][diffrg][tables]")
{
  Fixture f;
  for (const auto &[number, tolerance] : {std::pair{NumberType::Double, 1e-13}, {NumberType::Float, 2e-5}}) {
    f.spec.diffrg->number = number;
    f.use_table();
    f.check(tolerance); // with L < P and L > P
    CHECK_THAT(f.code().declaration, ContainsSubstring("tab_size = 6;"));
    f.use_all_levels();
    f.check(tolerance);
    CHECK_THAT(f.code().declaration, ContainsSubstring("post_split_tab(") && ContainsSubstring("tab_size = 6;"));
    f.use_imaginary_table();
    f.check(tolerance);
    CHECK_THAT(f.code().declaration, ContainsSubstring("tab_size = 2;"));
    f.use_table_without_external_length();
    f.check(tolerance);
  }

  // The fifth power of a length of 10^8 is too large for a float
  f.use_table();
  f.check(2e-5, "1e8");
  CHECK_THAT(f.plain(), !ContainsSubstring("tab"));

  f.kernel.tables.clear();
  CHECK_THAT(f.code().declaration + f.code().implementation, !ContainsSubstring("tab"));
}

TEST_CASE("The real part of a complex result for DiFfRG", "[emit][diffrg]")
{
  Fixture f;
  for (const auto &[number, tolerance] : {std::pair{NumberType::Double, 1e-13}, {NumberType::Float, 2e-5}}) {
    f.spec.diffrg->number = number;
    f.use_imaginary_table();
    f.set_outputs({"ZA[L + P]/(2 + I n)", "ZA[k] ZB[P]"});
    // Both parts of the trace, which then has no table
    FunKit::TraceResult &trace = f.kernel.traces.at(0);
    trace.real = trace.imaginary;
    f.kernel.outputs[0].terms.at(0).real_part = true;
    f.kernel.outputs[1].terms.at(0) = {f.scalar("I ZA[k] ZB[P]"), 0, true};
    CHECK_THAT(f.code().declaration,
               ContainsSubstring("device::array<" + std::string(number == NumberType::Double ? "double" : "float") +
                                 ", 2> trace_1(") &&
                   !ContainsSubstring("tab_size"));
    f.kernel.tables.clear();
    f.check(tolerance);
  }
  f.kernel.outputs[0].terms[0].real_part = false;
  REQUIRE_THROWS_WITH(f.code(), ContainsSubstring("give it with Re[...] in 'outputs'"));
}

TEST_CASE("What cannot be written as a kernel for DiFfRG", "[emit][diffrg]")
{
  Fixture f;
  f.set_output("m2");
  REQUIRE_THROWS_WITH(f.code(), ContainsSubstring("In kernel 'test': the kernel depends on m2, "));
  f.set_output("I");
  REQUIRE_THROWS_WITH(f.code(), ContainsSubstring("In kernel 'test': ") && ContainsSubstring("is complex"));
  f.set_outputs({"1", "I"});
  REQUIRE_THROWS_WITH(f.code(), ContainsSubstring("In kernel 'test': its result 'b' is complex"));
}
