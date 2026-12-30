#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <cmath>
#include <complex>
#include <map>
#include <span>
#include <sstream>
#include <string>
#include <vector>

#include "compiled.hpp"
#include "emit/cpp_scalars.hpp"
#include "emit/kernel_arguments.hpp"
#include "expr/complex_parts.hpp"
#include "expr/parser.hpp"
#include "form.hpp"
#include "funkit.hpp"
#include "theory/elaborate.hpp"
#include "trace/scalar_value.hpp"
#include "trace/trace_kernel.hpp"
#include "write_tmp.hpp"

using Catch::Matchers::ContainsSubstring;
using Complex = std::complex<double>;
using Strings = std::vector<std::string>;

namespace
{
  struct Fixture {
    FunKit::Setup setup = std::get<0>(FunKit::parse(write_tmp("funkit_cpp_scalars_test.toml", R"toml(
equation = [ { name = "E", terms = [ ] } ]
[symbols]
parameters = ["a", "b", "c", "x1", "x2", "x3", "x4", "x5", "double", "sqrt"]
functions = ["ZA[p]", "ZB[p]", "ZC[p]", "V[x, y]", "W[x, y]", "S[x, y]", "h[]"]
symmetric_functions = ["S"]
)toml")));
    FunKit::ScalarPool pool = setup.theory->pool;

    FunKit::ScalarId scalar(const std::string &text)
    {
      return FunKit::Elaborator(*setup.theory, {{"p"}}, pool).scalar(FunKit::parse_expr(text));
    }

    FunKit::CppScalars written(const Strings &texts, const std::map<std::string, std::string> &shared_grids = {})
    {
      std::vector<FunKit::ScalarId> scalars;
      for (const std::string &text : texts)
        scalars.push_back(scalar(text));
      return write_scalars(scalars, pool, FunKit::NumberType::Double, shared_grids);
    }

    std::string expression(const std::string &text)
    {
      const FunKit::CppScalars code = written({text});
      CHECK(code.definitions == Strings{});
      return code.expressions.at(0);
    }

    // "real, imaginary"
    std::string parts(const std::string &text)
    {
      const auto [real, imaginary] = complex_parts(scalar(text), pool);
      return pool.to_text(real) + ", " + pool.to_text(imaginary);
    }
  };

  // The functions of the tests, by name, as in C++ code: number + 1/(1 + x^2)
  std::string function_code(const std::string &name, double number)
  {
    std::ostringstream code;
    code << "const auto " << name << " = [](double x) { return " << number << " + 1/(1 + x * x); };\n";
    return code.str();
  }

  // Compiles the code of the scalars and compares it with ScalarEvaluator
  void check_compiled(const std::vector<FunKit::ScalarId> &scalars, FunKit::ScalarPool &pool,
                      const std::map<std::string, double> &symbols, const std::map<std::string, double> &functions)
  {
    const FunKit::CppScalars code = write_scalars(scalars, pool);
    std::ostringstream program;
    program << "#include <cmath>\n#include <cstdio>\nint main()\n{\n"
               "using std::sqrt, std::cbrt, std::pow, std::abs, std::exp, std::log, std::sin, std::cos, std::tan, "
               "std::atan2;\n";
    program.precision(17);
    FunKit::EvaluationPoint point;
    for (const auto &[name, value] : symbols) {
      program << "[[maybe_unused]] const double " << name << " = " << value << ";\n";
      point.symbols[name] = value;
    }
    for (const auto &[name, number] : functions) {
      program << "[[maybe_unused]] " << function_code(name, number);
      point.functions[name] = [number](std::span<const double> x) { return number + 1 / (1 + x[0] * x[0]); };
    }
    for (const std::string &definition : code.definitions)
      program << definition << "\n";
    for (const std::string &expression : code.expressions)
      program << "std::printf(\"%.17g\\n\", " << expression << ");\n";
    program << "}\n";

    const std::vector<double> results = run_program(program.str());
    REQUIRE(results.size() == scalars.size());
    FunKit::ScalarEvaluator value(pool, point);
    for (std::size_t i = 0; i < scalars.size(); ++i) {
      const Complex expected = value(scalars[i]);
      INFO(pool.to_text(scalars[i]) << "\n" << code.expressions[i]);
      CHECK(expected.imag() == 0);
      CHECK(std::abs(results[i] - expected.real()) <= 1e-12 * (1e-3 + std::abs(expected.real())));
    }
  }
} // namespace

TEST_CASE("Real and imaginary parts", "[emit][cpp_scalars]")
{
  Fixture f;
  CHECK(f.parts("a ZA[b]") == f.pool.to_text(f.scalar("a ZA[b]")) + ", 0");
  CHECK(f.parts("-3 I a") == "0, -3 a");
  CHECK(f.parts("a + I b") == "a, b");
  CHECK(f.parts("(a + I b)^2") == f.pool.to_text(f.scalar("a a - b b")) + ", " + f.pool.to_text(f.scalar("2 a b")));
  CHECK(f.parts("1/(a + I b)") ==
        f.pool.to_text(f.scalar("a/(a^2 + b^2)")) + ", " + f.pool.to_text(f.scalar("-b/(a^2 + b^2)")));
  CHECK(f.parts("Sqrt[-2] a") == "0, " + f.pool.to_text(f.scalar("Sqrt[2] a")));
  REQUIRE_THROWS_AS(f.parts("ZA[I a]"), FunKit::InputError);
  REQUIRE_THROWS_WITH(f.parts("ZA[I a]"), ContainsSubstring("'ZA'") && ContainsSubstring("complex argument"));
  REQUIRE_THROWS_AS(f.parts("Sqrt[a + I b]"), FunKit::InputError);
}

TEST_CASE("Scalars in C++", "[emit][cpp_scalars]")
{
  Fixture f;
  CHECK(f.expression("3") == "3.");
  CHECK(f.expression("-1/4") == "-0.25");
  CHECK(f.expression("a") == "a");
  CHECK(f.expression("a - 1") == "-1. + a");
  CHECK(f.expression("b - a") == "b - a");
  CHECK(f.expression("a/2 - 2 b") == "0.5 * a - 2. * b");
  CHECK(f.expression("2/3") == "2. / 3.");
  CHECK(f.expression("-2/3") == "-2. / 3.");
  CHECK(f.expression("a/3 - 6/7 b c - 1/3") == "-1. / 3. + 1. / 3. * a - 6. / 7. * b * c");
  CHECK(f.expression("2 a/(3 b)") == "2. / 3. * a / b");
  CHECK(f.expression("a/50") == "0.02 * a"); // the decimal is shorter
  CHECK(f.expression("a/997") == "1. / 997. * a");
  CHECK(f.expression("a/1009") == "0.0009910802775024777 * a"); // the denominator is too large
  CHECK(f.expression("-a b") == "-a * b");
  CHECK(f.expression("1/a") == "1. / a");
  CHECK(f.expression("-1/a") == "-1. / a");
  CHECK(f.expression("a/(2 b c)") == "0.5 * a / (b * c)");
  CHECK(f.expression("a^2 b") == "(a * a) * b");
  CHECK(f.expression("a^4") == "(a * a) * (a * a)");
  CHECK(f.expression("c (a + b)") == "c * (a + b)");
  CHECK(f.expression("Sqrt[a]") == "sqrt(a)");
  CHECK(f.expression("Sqrt[a^2] b") == "b * abs(a)");
  CHECK(f.expression("a^(1/3)") == "cbrt(a)");
  CHECK(f.expression("ZA[a^2]") == "ZA(a * a)");
  CHECK(f.expression("a^b") == "pow(a, b)");
  CHECK(f.expression("V[a + 1, Exp[b]]") == "V(1. + a, exp(b))");
  CHECK(f.expression("h[]") == "h()");
  // Numbers are computed
  CHECK(f.expression("Pi a/Sqrt[4 Pi^2]") == "0.5 * a");
  CHECK(f.expression("a Cos[Pi]") == "-a");
  CHECK(f.expression("4/Pi ArcTan[-1, 1]") == "3.");
  CHECK(f.expression("ArcTan[a, b]") == "atan2(b, a)");
}

TEST_CASE("Shared parts are computed once", "[emit][cpp_scalars]")
{
  Fixture f;
  const FunKit::CppScalars dressings = f.written({"a ZA[a]", "b ZA[a]", "ZA[b]"});
  CHECK(dressings.definitions == Strings{"const auto s_1 = ZA(a);"});
  CHECK(dressings.expressions == Strings{"a * s_1", "b * s_1", "ZA(b)"});

  const FunKit::CppScalars symmetric = f.written({"a S[a, b]", "c S[b, a]"});
  CHECK(symmetric.definitions == Strings{"const auto s_1 = S(a, b);"});
  CHECK(symmetric.expressions == Strings{"a * s_1", "c * s_1"});

  // Not worth a name
  CHECK(f.written({"ZA[a b]", "V[a b, c]"}).definitions.empty());

  // A denominator in several products
  const FunKit::CppScalars reciprocal = f.written({"a/(b + c)", "b/(b + c)"});
  CHECK(reciprocal.definitions == Strings{"const auto s_1 = 1. / (b + c);"});
  CHECK(reciprocal.expressions == Strings{"a * s_1", "b * s_1"});

  // Definitions within definitions, and a scalar that is needed twice
  const FunKit::CppScalars nested = f.written({"Exp[ZA[a]] + ZA[a]", "Exp[ZA[a]] + ZA[a]"});
  CHECK(nested.definitions == Strings{"const auto s_1 = ZA(a);", "const auto s_2 = s_1 + exp(s_1);"});
  CHECK(nested.expressions == Strings{"s_2", "s_2"});
}

TEST_CASE("Functions on the same grid share the position on it", "[emit][cpp_scalars]")
{
  Fixture f;
  const std::map<std::string, std::string> grids{{"ZA", "p"}, {"ZB", "p"}, {"V", "p"}, {"W", "p"}, {"h", "p"}};
  const FunKit::CppScalars shared = f.written({"ZA[a] ZB[a]", "a ZA[a]"}, grids);
  CHECK(shared.definitions == Strings{"const auto i_1 = ZA.index(a);", "const auto s_1 = ZA.at(i_1);"});
  CHECK(shared.expressions == Strings{"s_1 * ZB.at(i_1)", "a * s_1"});
  CHECK(shared.definitions_needed == std::vector<std::size_t>{2, 2});

  // The argument is written once, so it needs no name
  const FunKit::CppScalars once = f.written({"ZB[(a + b)^2 + c]", "ZA[(a + b)^2 + c]"}, grids);
  REQUIRE(once.definitions.size() == 2);
  CHECK(once.definitions[1].starts_with("const auto i_1 = ZB.index("));
  CHECK(once.expressions == Strings{"ZB.at(i_1)", "ZA.at(i_1)"});

  const FunKit::CppScalars two = f.written({"V[a, b] W[a, b]"}, grids);
  CHECK(two.definitions == Strings{"const auto i_1 = V.index(a, b);"});
  CHECK(two.expressions == Strings{"V.at(i_1) * W.at(i_1)"});

  // Nothing to share: one function, other arguments, another grid or none
  CHECK(f.written({"ZA[a]", "ZB[b]", "ZC[a]", "ZC[b]", "V[a, a]", "h[]"}, grids).expressions ==
        Strings{"ZA(a)", "ZB(b)", "ZC(a)", "ZC(b)", "V(a, a)", "h()"});
  CHECK(f.written({"ZA[a] ZB[a]"}, {{"ZA", "p"}, {"ZB", "q"}}).expressions == Strings{"ZA(a) * ZB(a)"});
  CHECK(f.written({"ZA[a] ZB[a]"}).expressions == Strings{"ZA(a) * ZB(a)"});
}

TEST_CASE("Equal arguments on a shared grid are found if they are written differently", "[emit][cpp_scalars]")
{
  Fixture f;
  const std::map<std::string, std::string> grids{{"ZA", "p"}, {"ZB", "p"}, {"V", "q"}, {"W", "q"}};
  const std::string square = "Sqrt[(a + b)^2 + c^2]", expanded = "Sqrt[a^2 + 2 a b + b^2 + c^2]";

  const FunKit::CppScalars one = f.written({"ZA[" + square + "] ZB[" + expanded + "]"}, grids);
  CHECK(one.definitions.size() == 2);
  CHECK(one.definitions.back().starts_with("const auto i_1 = ZA.index("));
  CHECK(one.expressions == Strings{"ZA.at(i_1) * ZB.at(i_1)"});
  CHECK(f.written({"V[c, " + square + "] W[c, " + expanded + "]"}, grids).expressions ==
        Strings{"V.at(i_1) * W.at(i_1)"});
  // Also within the argument of another function
  CHECK(f.written({"ZA[ZB[" + square + "]]", "ZB[" + expanded + "]"}, grids).expressions == Strings{"ZA(s_2)", "s_2"});

  // Positions that differ in one argument
  const FunKit::CppScalars moved = f.written({"V[a, b]", "W[a, c]", "V[b, c]"}, grids);
  CHECK(moved.definitions == Strings{"const auto i_1 = V.index(a, b);",
                                     "const auto i_2 = index_moved_along<1>(W, i_1, a, c);",
                                     "const auto i_3 = index_moved_along<0>(V, i_2, b, c);"});
  CHECK(moved.expressions == Strings{"V.at(i_1)", "W.at(i_2)", "V.at(i_3)"});

  // Equal for some values only, or for functions that share no grid
  for (const Strings &different : {Strings{"ZA[a]", "ZB[Abs[a]]"},
                                   {"ZA[1 - a]", "ZB[Abs[1 - a]]"},
                                   {"ZA[3 + a]", "ZB[Abs[3 + a]]"},
                                   {"ZA[Sqrt[a^2 b^2]]", "ZB[a b]"},
                                   {"ZA[ZC[a]]", "ZB[ZC[-a]]"},
                                   {"V[a, b]", "W[b, a]"}})
    CHECK(f.written(different, grids).expressions == f.written(different).expressions);
  // Also with many variables, of which each could be a cosine
  std::string root = "Sqrt[c^2", other_root = "Sqrt[c c";
  for (const std::string x : {"x1", "x2", "x3", "x4", "x5"}) {
    root += " + (1 - " + x + "^2)^(1/2)";
    other_root += " + Sqrt[(1 - " + x + ") (1 + " + x + ")]";
  }
  CHECK(f.written({"ZA[" + root + "]] ZB[" + other_root + "]]"}, grids).expressions ==
        Strings{"ZA.at(i_1) * ZB.at(i_1)"});
  const Strings separate = f.written({"ZA[" + square + "]", "ZB[" + expanded + "]"}).expressions;
  CHECK((separate[0].starts_with("ZA(") && separate[1].starts_with("ZB(")));
}

TEST_CASE("Angles on a shared grid are turned instead of computed", "[emit][cpp_scalars]")
{
  Fixture f;
  const std::map<std::string, std::string> grids{{"V", "q"}, {"W", "q"}};
  const std::string radius = "[Sqrt[a^2 + b^2], ";
  // The angle t of (a, b), and t + 2 Pi/3, t - 2 Pi/3, t + Pi/2, t - Pi/2, t + Pi, -t, Pi - t, Pi/2 - t, -Pi/2 - t
  const Strings scalars{"V" + radius + "ArcTan[a, b]]",
                        "V" + radius + "ArcTan[-a/2 - Sqrt[3]/2 b, Sqrt[3]/2 a - b/2]]",
                        "W" + radius + "ArcTan[-a/2 + Sqrt[3]/2 b, -Sqrt[3]/2 a - b/2]]",
                        "W" + radius + "ArcTan[-b, a]]",
                        "V" + radius + "ArcTan[b, -a]]",
                        "V" + radius + "ArcTan[-a, -b]]",
                        "W" + radius + "ArcTan[a, -b]]",
                        "V" + radius + "ArcTan[-a, b]]",
                        "V" + radius + "ArcTan[b, a]]",
                        "W" + radius + "ArcTan[-b, -a]]"};
  const auto angles_in = [](const FunKit::CppScalars &code) {
    std::size_t count = 0;
    for (const Strings &texts : {code.definitions, code.expressions})
      for (const std::string &text : texts)
        for (std::size_t at = text.find("atan2("); at != std::string::npos; at = text.find("atan2(", at + 1))
          ++count;
    return count;
  };
  const FunKit::CppScalars code = f.written(scalars, grids);
  CHECK(angles_in(code) == 1);
  CHECK(
      f.written({"V[c, ArcTan[a, b]]", "V[c, ArcTan[-a, b]]"}, grids).definitions.back() ==
      "const auto i_2 = index_moved_along<1>(V, i_1, c, -s_1 + (s_1 < 0. ? -3.141592653589793 : 3.141592653589793));");
  CHECK(angles_in(f.written({scalars[0], "W" + radius + "ArcTan[a, 2 b]]"}, grids)) == 2);
  CHECK(angles_in(f.written(scalars)) == scalars.size());

  // The functions are not periodic, so the angles must stay between -Pi and Pi
  std::ostringstream program;
  program.precision(17);
  program << "#include <cmath>\n#include <cstdio>\nusing std::sqrt, std::atan2;\n"
             "struct Position { double r, t; };\n"
             "struct Function {\n  double number;\n  Position index(double r, double t) const { return {r, t}; }\n"
             "  double at(const Position &p) const { return number + p.r + p.t; }\n"
             "  double operator()(double r, double t) const { return at(index(r, t)); }\n};\n"
             "template <int axis> Position index_moved_along(const Function &, Position p, double, double t)\n"
             "{\n  static_assert(axis == 1);\n  p.t = t;\n  return p;\n}\n"
             "int main()\n{\nconst Function V{1}, W{2};\nconst auto print = [&](double a, double b) {\n";
  for (const std::string &definition : code.definitions)
    program << definition << "\n";
  for (const std::string &expression : code.expressions)
    program << "std::printf(\"%.17g\\n\", " << expression << ");\n";
  program << "};\n";
  std::vector<double> expected;
  for (const double angle : {-3., -2.3, -1.7, -1.2, -0.6, -0.2, 0.3, 0.8, 1.3, 1.9, 2.5, 3.1}) {
    FunKit::EvaluationPoint point;
    point.symbols = {{"a", 0.7 * std::cos(angle)}, {"b", 0.7 * std::sin(angle)}};
    point.functions["V"] = [](std::span<const double> x) { return 1 + x[0] + x[1]; };
    point.functions["W"] = [](std::span<const double> x) { return 2 + x[0] + x[1]; };
    program << "print(" << point.symbols["a"].real() << ", " << point.symbols["b"].real() << ");\n";
    FunKit::ScalarEvaluator value(f.pool, point);
    for (const std::string &scalar : scalars)
      expected.push_back(value(f.scalar(scalar)).real());
  }
  program << "}\n";
  const std::vector<double> results = run_program(program.str());
  REQUIRE(results.size() == expected.size());
  for (std::size_t i = 0; i < results.size(); ++i)
    CHECK(std::abs(results[i] - expected[i]) < 1e-13);
}

TEST_CASE("What has no C++ code", "[emit][cpp_scalars]")
{
  Fixture f;
  REQUIRE_THROWS_WITH(f.written({"double a"}), ContainsSubstring("'double'"));
  REQUIRE_THROWS_WITH(f.written({"sqrt a"}), ContainsSubstring("'sqrt'"));
  REQUIRE_THROWS_AS(FunKit::check_cpp_name("a$1"), FunKit::InputError);
  REQUIRE_NOTHROW(FunKit::check_cpp_name("RAdot2"));
  REQUIRE_THROWS_AS(f.written({"I a"}), std::runtime_error);
  REQUIRE_THROWS_AS(f.written({"sp[p, p]"}), std::runtime_error);
}

TEST_CASE("The code computes the scalars", "[emit][cpp_scalars]")
{
  Fixture f;
  std::vector<FunKit::ScalarId> scalars;
  for (const char *text : {"a",
                           "-7/3",
                           "1 - a^2",
                           "Sqrt[1 - a^2] b",
                           "(1 - a^2)^(3/2)",
                           "1/Sqrt[1 - a^2]",
                           "b^(-5/2) + b^(1/3) + b^(2/3)",
                           "(a + b)^7/(a + 3 c)^2",
                           "ZA[Sqrt[c^2]] + 1/ZA[Sqrt[c^2]]^2",
                           "a^b c^2",
                           "Log[b] Sin[a] Cos[a] Tan[a] Exp[-c]",
                           "ArcTan[c, a] + ArcTan[a, c] ArcTan[c, -b]",
                           "Abs[c] - 2 Abs[a]",
                           "Pi/Sqrt[3] (a + Pi)",
                           "b^12 + b^6 - b^3",
                           "-(a + b)/(c (a + b) - 1)",
                           "(c^2)^(3/2)",
                           "Sqrt[a^4 b^2 c^2]",
                           "(-c)^3/2 - c^5",
                           "1/(a b)^2 - 2/(a b)",
                           "-1/(1 + b/(1 + c^2)) - 1/(2 (1 + c^2))"})
    scalars.push_back(f.scalar(text));
  check_compiled(scalars, f.pool, {{"a", 0.3}, {"b", 1.7}, {"c", -2.1}}, {{"ZA", 0.4}});
}

TEST_CASE("The scalars of the QCD flows compile", "[emit][cpp_scalars]")
{
  const auto input = FunKit::read_input(BOILERPLATE_DIR + "qcd-validation.toml");
  const FunKit::Theory &theory = *input.setup.theory;
  const std::map<std::string, double> variables{{"L", 1.1}, {"cos1", 0.3}, {"cos2", -0.4},
                                                {"P", 0.8}, {"R", 1.4},    {"cosR", 0.2}};
  std::map<std::string, double> functions;
  for (const FunKit::KernelArgument &argument : input.kernels.at(0).arguments)
    functions.emplace(argument.name, 0.3 + 0.1 * static_cast<double>(functions.size()));

  FunKit::EvaluationPoint at_momenta;
  for (const auto &[name, value] : variables)
    at_momenta.symbols[name] = value;
  FunKit::ScalarEvaluator component(theory.pool, at_momenta);
  for (const FunKit::Frame::Entry &entry : theory.find_frame("validation")->momenta)
    for (const FunKit::ScalarId scalar : entry.components)
      at_momenta.momenta[entry.momentum].push_back(component(scalar).real());
  for (const auto &[name, number] : functions)
    at_momenta.functions[name] = [number = number](std::span<const double> x) {
      return number + 1 / (1 + x[0] * x[0]);
    };
  FunKit::EvaluationPoint at_arguments = at_momenta;
  at_arguments.momenta.clear();

  for (const FunKit::KernelSpec &spec : input.kernels) {
    INFO(spec.name);
    const FunKit::PosIdx equation = spec.equations().at(0);
    auto kernel =
        trace_kernel(input.setup, {{equation, FunKit::derive(input.setup, input.equations[equation])}}, spec, form());
    const std::vector<Complex> expected = evaluate(kernel, at_momenta);
    express_in_arguments(kernel, spec, theory, form());
    const std::vector<Complex> values = evaluate(kernel, at_arguments);
    REQUIRE(values.size() == expected.size());
    for (std::size_t i = 0; i < values.size(); ++i)
      CHECK(std::abs(values[i] - expected[i]) < 1e-11 * (1 + std::abs(expected[i])));

    std::vector<FunKit::ScalarId> scalars = kernel.inputs;
    for (const FunKit::KernelOutput &output : kernel.outputs)
      for (const FunKit::KernelOutput::Term &term : output.terms) {
        const auto [real, imaginary] = complex_parts(term.coefficient, kernel.scalars);
        scalars.insert(scalars.end(), {real, imaginary});
      }
    check_compiled(scalars, kernel.scalars, variables, functions);
  }
}
