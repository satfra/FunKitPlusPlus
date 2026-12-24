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
      for (const char *variable : {"L", "cosL", "P"})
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
      return write_kernel(kernel, plain, theory, form());
    }

    // The values of the kernel for DiFfRG and of the plain one at some points, one after the other. With a table, those
    // of the first come from it.
    std::vector<double> values(const std::string &unit) const
    {
      const auto [declaration, implementation, precomputed, outputs] = code();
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
  const auto [declaration, implementation, precomputed, outputs] = f.code();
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
  const auto [declaration, implementation, precomputed, outputs] = f.code();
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
  f.set_output("ZA[L + cosL] ZB[L]");
  CHECK_THAT(write_diffrg_kernel(f.kernel, f.spec, hot, form()).declaration,
             ContainsSubstring("only on L and cosL and the parameters") && !ContainsSubstring("has_split") &&
                 ContainsSubstring("device::array<double, 1> pre("));

  // DiFfRG is slower with a split() that only saves regulators
  f.set_output("ZA[L] RB[k^2, L^2 + P^2] Abs[cosL]");
  CHECK_THAT(text(f.code()), ContainsSubstring("has_pre") && !ContainsSubstring("split"));

  // Without a lookup, there is nothing worth it
  f.set_output("(L^2 + k^2)^(1/3) Abs[cosL]");
  CHECK_THAT(text(f.code()), !ContainsSubstring("has_pre") && !ContainsSubstring("split"));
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
    const auto [declaration, implementation, precomputed, outputs] = f.code();
    CHECK(outputs == std::vector<std::string>{"a", "b"});
    CHECK_THAT(declaration, ContainsSubstring("// Results: a, b\n") &&
                                ContainsSubstring("#include \"DiFfRG/common/multi_value.hh\"") &&
                                ContainsSubstring("post_split_tab("));
    CHECK_THAT(implementation, ContainsSubstring("return MultiValue<") && ContainsSubstring("ZB(L + P)") &&
                                   !ContainsSubstring("std::array"));
    CHECK(implementation.find("ZB(L + P)") == implementation.rfind("ZB(L + P)"));
  }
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
