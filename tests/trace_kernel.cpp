#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <string>
#include <vector>

#include "form.hpp"
#include "funkit.hpp"
#include "theory/frame.hpp"
#include "trace/numtracer_group_factors.hpp"
#include "trace/trace_kernel.hpp"
#include "write_tmp.hpp"

using Catch::Matchers::ContainsSubstring;
using Complex = std::complex<double>;

namespace
{
  const std::string validation = BOILERPLATE_DIR + "qcd-validation.toml";

  // The equations of a kernel, derived
  std::map<FunKit::PosIdx, FunKit::EquationResult> derived(const FunKit::Input &input, const FunKit::KernelSpec &kernel)
  {
    std::map<FunKit::PosIdx, FunKit::EquationResult> results;
    for (const FunKit::PosIdx equation : kernel.equations())
      results.emplace(equation, FunKit::derive(input.setup, input.equations[equation]));
    return results;
  }

  const FunKit::KernelSpec &find_kernel(const FunKit::Input &input, const std::string &name)
  {
    const auto kernel = std::ranges::find(input.kernels, name, &FunKit::KernelSpec::name);
    REQUIRE(kernel != input.kernels.end());
    return *kernel;
  }

  FunKit::TracedKernel traced(const FunKit::Input &input, const std::string &kernel)
  {
    const FunKit::KernelSpec &spec = find_kernel(input, kernel);
    return trace_kernel(input.setup, derived(input, spec), spec, form());
  }

  std::map<std::string, Complex> values(const FunKit::TracedKernel &kernel, const FunKit::EvaluationPoint &point)
  {
    const std::vector<Complex> results = evaluate(kernel, point);
    std::map<std::string, Complex> named;
    for (std::size_t i = 0; i < results.size(); ++i)
      named[kernel.outputs[i].name] = results[i];
    return named;
  }

  FunKit::EvaluationPoint qcd_point()
  {
    FunKit::EvaluationPoint point{{{"Nc", 3.}, {"Nf", 2.}},
                                  {},
                                  {{"p", {0.7, -0.3, 1.1, 0.4}},
                                   {"r", {-0.2, 0.9, 0.5, 1.3}},
                                   {"l1", {0.6, 0.8, -0.7, 0.1}},
                                   {"lf1", {0.6, 0.8, -0.7, 0.1}}}};
    double a = 1;
    for (const char *name :
         {"ZA", "Zc", "Zq", "Mq", "ZA3", "ZA4", "ZAcbc", "ZAqbq1", "RA", "Rc", "Rq", "RAdot", "Rcdot", "Rqdot"}) {
      point.functions[name] = [a](std::span<const double> x) { return a / 7 + 1 / (a + x[0]); };
      ++a;
    }
    return point;
  }

  // The point where the variables of a frame have these values
  FunKit::EvaluationPoint in_frame(const FunKit::Input &input, const FunKit::Frame &frame,
                                   const std::map<std::string, double> &variables)
  {
    FunKit::EvaluationPoint point = qcd_point();
    point.symbols = {variables.begin(), variables.end()};
    for (const auto &[momentum, components] : frame.momenta) {
      point.momenta[momentum].resize(4);
      for (std::size_t mu = 0; mu < 4; ++mu)
        point.momenta[momentum][mu] = FunKit::ScalarEvaluator(input.setup.theory->pool, point)(components[mu]).real();
    }
    return point;
  }

  std::string qcd()
  {
    std::ifstream file(validation);
    return {std::istreambuf_iterator<char>(file), {}};
  }

  std::string replaced(std::string text, const std::string &from, const std::string &to)
  {
    const std::size_t at = text.find(from);
    REQUIRE(at != std::string::npos);
    return text.replace(at, from.size(), to);
  }

  void check_equal(const std::map<std::string, Complex> &a, const std::map<std::string, Complex> &b)
  {
    REQUIRE(a.size() == b.size());
    for (const auto &[name, value] : a) {
      INFO(name << ": " << value << ", " << b.at(name));
      CHECK(std::abs(value - b.at(name)) < 1e-11 * (1 + std::abs(value)));
    }
  }
} // namespace

TEST_CASE("The flows of QCD", "[trace][trace_kernel]")
{
  // scripts/validate_cpp_flow.m compares these kernels with Mathematica, at other points
  const std::map<std::string, std::map<std::string, Complex>> expected{
      {"ZA", {{"proj[1]", -1.1726873986051125}, {"elem[1]", -28.144497566522702}, {"trace", -18.069323433461868}}},
      {"Zc", {{"proj[1]", 0.074504082961180967}}},
      {"Zq", {{"proj[1]", -0.19838284727851552}, {"proj[2]", 0.052089825550046369}}},
      {"ZAqbq", {{"proj[1]", -0.047646380484699276}}},
      {"ZAcbc", {{"proj[1]", 0.033896627041742983}}}};
  const auto input = FunKit::read_input(validation);
  REQUIRE(input.equations.size() == expected.size());
  for (const auto &equation : input.equations) {
    INFO(equation.name);
    check_equal(values(traced(input, equation.name), qcd_point()), expected.at(equation.name));
  }
}

TEST_CASE("Both backends agree on the flows of QCD", "[trace][trace_kernel]")
{
  if (!FunKit::has_numtracer()) SKIP("built without NumTracer");
  // A projection with one eps and one gamma5, onto eps[mu, nu, rho, sig] p_nu r_rho gamma_sig gamma5
  const std::string form = replaced(qcd(), "[[equation.kernel]]\nname = \"ZAqbq\"\ncontracts = [\"proj\"]", R"toml(
[[equation.contract]]
name = "axial"
expr = "eps[mu, nu, rho, sig] vec[p, nu] vec[r, rho] gamma[sig, j, z] gamma5[z, i] T[colour, a, y, x] delta[flavour, t, s]"
prefactor = "I"
[[equation.kernel]]
name = "ZAqbq"
contracts = ["proj", "axial"])toml");
  std::string numtracer = form;
  const std::string from = "backend = \"form\"";
  for (std::size_t at; (at = numtracer.find(from)) != std::string::npos;)
    numtracer.replace(at, from.size(), "backend = \"numtracer\"");
  const auto form_input = FunKit::read_input(write_tmp("funkit_trace_kernel_form.toml", form));
  const auto input = FunKit::read_input(write_tmp("funkit_trace_kernel_numtracer.toml", numtracer));

  // Its results hold only in the frame
  const FunKit::Frame &frame = *input.setup.theory->find_frame("validation");
  std::vector<FunKit::EvaluationPoint> points;
  for (const auto &[L, cos1, cos2, P, R, cosR] : std::vector<std::array<double, 6>>{{0.8, 0.3, -0.6, 1.2, 0.7, 0.45},
                                                                                    {2.5, -0.9, 0.2, 0.3, 1.1, -0.7},
                                                                                    {0.1, 0.05, 0.95, 0.9, 0.9, -0.5},
                                                                                    {1.7, 0.6, -0.1, 0.02, 3., 0.}}) {
    points.push_back(
        in_frame(input, frame, {{"L", L}, {"cos1", cos1}, {"cos2", cos2}, {"P", P}, {"R", R}, {"cosR", cosR}}));
  }
  for (const auto &equation : input.equations) {
    INFO(equation.name);
    const auto a = traced(form_input, equation.name), b = traced(input, equation.name);
    for (const FunKit::EvaluationPoint &point : points)
      check_equal(values(a, point), values(b, point));
    // Not trivially equal
    if (equation.name == "ZAqbq") REQUIRE(std::abs(values(a, points[0]).at("axial")) > 1e-6);
  }
}

TEST_CASE("Both backends agree on gluon vertices at the symmetric point", "[trace][trace_kernel]")
{
  if (!FunKit::has_numtracer()) SKIP("built without NumTracer");
  const std::string theory =
      replaced(qcd(), "GammaN = \"rules\"", R"(GammaN = [["A", "A", "A"], ["A", "A", "A", "A"]])") + R"toml(
[macros]
"T1[mu_, nu_]" = "transProj[p1, mu, nu]"
"T2[mu_, nu_]" = "transProj[p2, mu, nu]"
"T3[mu_, nu_]" = "transProj[p3, mu, nu]"
"T12[mu_, nu_]" = "transProj[p1 + p2, mu, nu]"
"T123[mu_, nu_]" = "transProj[p1 + p2 + p3, mu, nu]"
)toml";
  const std::string three = R"toml(
[[equation]]
name = "vertex"
terms = [[
  { prefactor = "1/2" },
  { type = "FDOp", legs = [["A", 101]] },
  { type = "FDOp", legs = [["A", 102]] },
  { type = "FDOp", legs = [["A", 103]] },
  { type = "Propagator", legs = [["AnyField", 1], ["AnyField", 2]] },
  { type = "Rdot", legs = [["AnyField", -1], ["AnyField", -2]] }
]]
legs = [{ superindex = 101, momentum = "p1", Lorentz = "mu", "adj(colour)" = "a" },
        { superindex = 102, momentum = "p2", Lorentz = "nu", "adj(colour)" = "b" },
        { superindex = 103, momentum = "-p1 - p2", Lorentz = "rho", "adj(colour)" = "e" }]
[[equation.contract]]
name = "transverse"
expr = "I f[a, b, e] T1[mu, i] T2[nu, i] T12[rho, j] vec[p1, j]"
)toml";
  const std::string four = R"toml(
[[equation]]
name = "vertex"
terms = [[
  { prefactor = "1/2" },
  { type = "FDOp", legs = [["A", 101]] },
  { type = "FDOp", legs = [["A", 102]] },
  { type = "FDOp", legs = [["A", 103]] },
  { type = "FDOp", legs = [["A", 104]] },
  { type = "Propagator", legs = [["AnyField", 1], ["AnyField", 2]] },
  { type = "Rdot", legs = [["AnyField", -1], ["AnyField", -2]] }
]]
legs = [{ superindex = 101, momentum = "p1", Lorentz = "mu", "adj(colour)" = "a" },
        { superindex = 102, momentum = "p2", Lorentz = "nu", "adj(colour)" = "b" },
        { superindex = 103, momentum = "p3", Lorentz = "rho", "adj(colour)" = "e" },
        { superindex = 104, momentum = "-p1 - p2 - p3", Lorentz = "sig", "adj(colour)" = "h" }]
[[equation.contract]]
name = "transverse"
expr = "f[a, b, x] f[e, h, x] T1[mu, i] T2[nu, j] T3[rho, i] T123[sig, j]"
)toml";
  const auto compare = [&](const std::string &text, const std::string &name,
                           const std::vector<std::map<std::string, double>> &variables,
                           const std::string &values_of_frame = "") {
    const auto read = [&](const std::string &backend) {
      return FunKit::read_input(write_tmp("funkit_trace_kernel_" + name + "_" + backend + ".toml",
                                          text +
                                              "[[equation.kernel]]\nname = \"vertex\"\ncontracts = [\"transverse\"]\n"
                                              "backend = \"" +
                                              backend + "\"\nframe = \"" + name + "\"\nvalues = { Nc = 3" +
                                              values_of_frame +
                                              " }\n"
                                              "arguments = [\"ZA\", \"ZA3\", \"ZA4\", \"RA\", \"RAdot\"]\n"));
    };
    const auto form = read("form"), numtracer = read("numtracer");
    const auto a = traced(form, "vertex"), b = traced(numtracer, "vertex");
    for (const auto &values_of_variables : variables) {
      const auto point = in_frame(numtracer, *numtracer.setup.theory->find_frame(name), values_of_variables);
      check_equal(values(a, point), values(b, point));
      for (const auto &[output, value] : values(a, point))
        REQUIRE(std::abs(value) > 1e-6);
    }
  };
  SECTION("three gluons")
  {
    compare(theory + three, "symmetricPoint3",
            {{{"L", 0.8}, {"cos1", 0.3}, {"cos2", -0.6}, {"P", 1.2}},
             {{"L", 2.5}, {"cos1", -0.9}, {"cos2", 0.2}, {"P", 0.3}}});
  }
  SECTION("two tensors, with imaginary coefficients")
  {
    std::string text = replaced(theory, "basis = \"AAAClass\"", "basis = \"Two\"");
    text = replaced(text, "dressings = { 1 = \"ZA3[pabs[p1]]\" }",
                    "dressings = { 1 = \"ZA3[symPoint[p1, p2, p3]]\", 2 = \"ZA4[symPoint[p1, p2, p3]]\" }");
    const std::string expr = "expr = \"I f[a, b, e] T1[mu, i] T2[nu, i] T12[rho, j] vec[p1, j]\"";
    compare(text + R"toml(
[basis.Two]
fields = ["A", "A", "A"]
groups = { color = "SU" }
legs = [
  { momentum = "p1", indices = ["v1", "a1"], types = ["Lorentz", "adj(color)"] },
  { momentum = "p2", indices = ["v2", "a2"], types = ["Lorentz", "adj(color)"] },
  { momentum = "p3", indices = ["v3", "a3"], types = ["Lorentz", "adj(color)"] },
]
elements = [
  "I f[color, a1, a2, a3] delta[v1, v2] vec[p1, v3]",
  "I f[color, a1, a2, a3] vec[p1, v3] (delta[v1, v2] + 3 vec[p2, v1] vec[p3, v2])",
]
)toml" + replaced(three, expr, "projector = \"Two\"\non = [101, 102, 103]\nelements = \"all\""),
            "symmetricPoint3", {{{"L", 0.8}, {"cos1", 0.3}, {"cos2", -0.6}, {"P", 1.2}}});
  }
  SECTION("three gluons with fixed external frequencies")
  {
    const std::string thermal = "[spacetime]\nheat_bath = true\n" + theory + three;
    std::map<std::string, double> point{{"omega1", 0}, {"omega2", 0}, {"omegaL", -0.4}, {"L", 0.8},
                                        {"cos1", 0.3}, {"phi", 0.7},  {"P", 1.2},       {"T", 0.2}};
    compare(thermal, "symmetricPoint3FT", {point}, ", omega1 = 0, omega2 = 0");
    point["omega1"] = -std::acos(-1.) * point["T"];
    compare(thermal, "symmetricPoint3FT", {point}, ", omega1 = \"-Pi T\", omega2 = 0");
  }
  const std::vector<std::map<std::string, double>> points{
      {{"L", 0.8}, {"cos1", 0.3}, {"cos2", -0.6}, {"phi", 0.7}, {"P", 1.2}},
      {{"L", 2.5}, {"cos1", -0.9}, {"cos2", 0.2}, {"phi", 2.9}, {"P", 0.3}}};
  SECTION("four gluons")
  {
    // Without three-gluon vertices, with which FORM takes minutes
    compare(replaced(theory, R"(GammaN = [["A", "A", "A"], )", "GammaN = [") + four, "symmetricPoint4", points);
  }
}

TEST_CASE("A projector on tensors without the symmetries of the equation", "[trace][trace_kernel]")
{
  // The vertices are the sums of the elements over all orders of the legs
  const std::string text =
      replaced(replaced(qcd(), "basis = \"AAAClass\"", "basis = \"Two\""), "dressings = { 1 = \"ZA3[pabs[p1]]\" }",
               "dressings = { 1 = \"ZA3[symPoint[p1, p2, p3]]\", 2 = \"ZA4[symPoint[p1, p2, p3]]\" }") +
      R"toml(
[basis.Two]
fields = ["A", "A", "A"]
groups = { color = "SU" }
legs = [
  { momentum = "p1", indices = ["v1", "a1"], types = ["Lorentz", "adj(color)"] },
  { momentum = "p2", indices = ["v2", "a2"], types = ["Lorentz", "adj(color)"] },
  { momentum = "p3", indices = ["v3", "a3"], types = ["Lorentz", "adj(color)"] },
]
elements = [
  "I f[color, a1, a2, a3] delta[v1, v2] vec[p1, v3]",
  "I f[color, a1, a2, a3] vec[p1, v3] (delta[v1, v2] + 3 vec[p2, v1] vec[p3, v2])",
]
[[equation]]
name = "vertex"
truncation = ["gluons"]
terms = "FDOp[A[x]] FDOp[A[y]] FDOp[A[z]] Wetterich"
[equation.legs]
x = { momentum = "p1", Lorentz = "mu", "adj(colour)" = "a" }
y = { momentum = "p2", Lorentz = "nu", "adj(colour)" = "b" }
z = { momentum = "-p1 - p2", Lorentz = "rho", "adj(colour)" = "e" }
[[equation.contract]]
name = "proj"
projector = "Two"
on = ["x", "y", "z"]
elements = "all"
[[equation.kernel]]
name = "vertex"
contracts = ["proj"]
frame = "symmetricPoint3"
values = { Nc = 3 }
arguments = ["ZA", "ZA3", "ZA4", "RA", "RAdot"]
[truncation.gluons]
GammaN = [["A", "A", "A"], ["A", "A", "A", "A"]]
)toml";
  const std::string terms = "terms = \"FDOp[A[x]] FDOp[A[y]] FDOp[A[z]] Wetterich\"\n";
  const auto read = [&](const std::string &name, const std::string &symmetries) {
    return FunKit::read_input(
        write_tmp("funkit_trace_kernel_" + name + ".toml", replaced(text, terms, terms + symmetries)));
  };
  const auto with = read("with_symmetries", "symmetries = [{ exchange = [\"x\", \"y\", \"z\"] }]\n");
  const auto without = read("without_symmetries", "");
  const auto a = traced(with, "vertex"), b = traced(without, "vertex");

  // The sum over the rotations and reflections of the loop momentum that exchange the external momenta
  const auto symmetric = [&](const auto &input, const auto &kernel) {
    const double L = 0.8, angle = 0.4, length = 0.7;
    std::map<std::string, Complex> sum;
    for (int i = 0; i < 12; ++i) {
      const double phi = (i % 2 ? -angle : angle) + (i / 2) * std::acos(-1.) / 3;
      const double cos1 = length * std::cos(phi);
      const double cos2 = length * std::sin(phi) / std::sqrt(1 - cos1 * cos1);
      const auto point = in_frame(input, *input.setup.theory->find_frame("symmetricPoint3"),
                                  {{"L", L}, {"cos1", cos1}, {"cos2", cos2}, {"P", 1.2}});
      for (const auto &[output, value] : values(kernel, point))
        sum[output] += value;
    }
    return sum;
  };
  const auto expected = symmetric(without, b);
  REQUIRE(expected.size() == 2);
  for (const auto &[output, value] : expected)
    REQUIRE(std::abs(value) > 1e-6);
  check_equal(symmetric(with, a), expected);
}

TEST_CASE("Contractions with projector, vertex and tensor fit together", "[trace][trace_kernel]")
{
  const auto input =
      FunKit::read_input(write_tmp("funkit_trace_kernel_gram.toml",
                                   replaced(qcd(), "elements = [1]\n[[equation.contract]]\nname = \"trace\"",
                                            "elements = [1]\ngram = true\n[[equation.contract]]\nname = \"trace\"")));
  const auto kernel = traced(input, "ZA");
  std::vector<std::string> names;
  for (const FunKit::KernelOutput &output : kernel.outputs)
    names.push_back(output.name);
  REQUIRE(names == std::vector<std::string>{"proj[1]", "elem[1]", "elem.gram[1, 1]", "trace"});
  const auto result = values(kernel, qcd_point());
  // The vertex transProj delta contracted with itself is 3 (Nc^2 - 1)
  REQUIRE(std::abs(result.at("elem.gram[1, 1]") - 24.) < 1e-12);
  REQUIRE(std::abs(result.at("elem[1]") - 24. * result.at("proj[1]")) < 1e-10);
}

TEST_CASE("Expressions with elements of other contractions", "[trace][trace_kernel]")
{
  const std::vector<std::string> backends = [] {
    std::vector<std::string> names{"form"};
    if (FunKit::has_numtracer()) names.push_back("numtracer");
    return names;
  }();

  SECTION("Combinations of projectors and vertices")
  {
    std::string text = qcd();
    const std::size_t begin = text.find("name = \"ZAcbc\"\nterms");
    REQUIRE(begin != std::string::npos);
    text = text.substr(0, begin) + replaced(text.substr(begin), "elements = [1]\n", R"toml(elements = [1, 2]
prefactor = "3/sp[r, r]"
[[equation.contract]]
name = "vert"
vertex = "Acbc"
fields = ["A", "cb", "c"]
on = ["x", "z", "y"]
elements = [2]
[[equation.contract]]
name = "mixed"
expr = "2 proj[2] - sp[p, r]/sp[p, p] proj[1] + I vert[2] + (1 + sp[p, r]) proj[1]"
prefactor = "1/sp[p, p]"
)toml");
    text.replace(text.rfind("contracts = [\"proj\"]"), 20, "contracts = [\"proj\", \"vert\", \"mixed\"]");
    for (const std::string &backend : backends) {
      INFO(backend);
      std::string file = text;
      file.replace(file.rfind("\"form\""), 6, "\"" + backend + "\"");
      const auto input = FunKit::read_input(write_tmp("funkit_trace_kernel_elements_" + backend + ".toml", file));
      const auto kernel = traced(input, "ZAcbc");
      const auto point = in_frame(input, *input.setup.theory->find_frame("validation"),
                                  {{"L", 0.9}, {"cos1", 0.3}, {"cos2", -0.4}, {"P", 1.2}, {"R", 0.8}, {"cosR", 0.35}});
      const auto result = values(kernel, point);
      REQUIRE(result.size() == 4);
      const double pp = 1.2 * 1.2, pr = 1.2 * 0.8 * 0.35;
      const Complex expected = (2. * result.at("proj[2]") - pr / pp * result.at("proj[1]") +
                                Complex(0, 1) * result.at("vert[2]") + (1 + pr) * result.at("proj[1]")) /
                               pp;
      REQUIRE(std::abs(result.at("proj[2]")) > 1e-6);
      REQUIRE(std::abs(result.at("mixed") - expected) < 1e-11 * std::abs(expected));
      // It needs no traces besides those of the elements
      FunKit::KernelSpec shorter = find_kernel(input, "ZAcbc");
      shorter.contracts.pop_back();
      const auto without = trace_kernel(input.setup, derived(input, shorter), shorter, form());
      REQUIRE(without.outputs.size() == 3);
      if (backend == "form") REQUIRE(without.traces.size() == kernel.traces.size());
    }
  }

  SECTION("Projectors on some of the legs")
  {
    // The gluon four-point function at p2 = -p1, p4 = -p3
    const auto file = [&](const std::string &p2, const std::string &backend) {
      const std::string text = qcd();
      return replaced(text.substr(0, text.find("[[equation]]")), "GammaN = \"rules\"",
                      R"(GammaN = [["A", "A", "A", "A"], ["A", "cb", "c"], ["A", "qb", "q"]])") +
             R"toml(
[frame.pairs]
loop = ["L", "cos1", "cos2"]
external = ["P", "R", "cosR"]
[frame.pairs.momenta]
p1  = ["P", "0", "0", "0"]
p2  = [)toml" +
             p2 + R"toml(, "0", "0", "0"]
p3  = ["R cosR", "R Sqrt[1 - cosR^2]", "0", "0"]
l1  = ["L cos1", "L Sqrt[1 - cos1^2] cos2", "L Sqrt[1 - cos1^2] Sqrt[1 - cos2^2]", "0"]
[[equation]]
name = "ZA4"
terms = [[
  { type = "FDOp", legs = [["A", 101]] },
  { type = "FDOp", legs = [["A", 102]] },
  { type = "FDOp", legs = [["A", 103]] },
  { type = "FDOp", legs = [["A", 104]] },
  { type = "Wetterich" }
]]
legs = [{ superindex = 101, momentum = "p1", Lorentz = "mu", "adj(colour)" = "a" },
        { superindex = 102, momentum = "p2", Lorentz = "nu", "adj(colour)" = "b" },
        { superindex = 103, momentum = "p3", Lorentz = "rho", "adj(colour)" = "e" },
        { superindex = 104, momentum = "-p1 - p2 - p3", Lorentz = "sig", "adj(colour)" = "h" }]
[[equation.contract]]
name = "first"
projector = "AA"
fields = ["A", "A"]
on = [101, 102]
elements = [1]
[[equation.contract]]
name = "second"
projector = "AA"
fields = ["A", "A"]
on = [104, 103]
elements = [1]
prefactor = "1/sp[p3, p3]"
[[equation.contract]]
name = "both"
expr = "first[1] second[1]"
[[equation.contract]]
name = "one"
expr = "first[1] delta[rho, sig] delta[e, h]"
[[equation.contract]]
name = "written"
expr = "transProj[p1, mu, nu] delta[a, b] transProj[p3, rho, sig] delta[e, h]/sp[p3, p3]"
[[equation.contract]]
name = "halfwritten"
expr = "transProj[p1, mu, nu] delta[a, b] delta[rho, sig] delta[e, h]"
[[equation.kernel]]
name = "ZA4"
contracts = ["both", "one", "written", "halfwritten"]
backend = ")toml" +
             backend + R"toml("
frame = "pairs"
values = { Nc = 3, Nf = 2 }
arguments = ["ZA", "Zc", "Zq", "Mq", "ZA3", "ZA4", "ZAcbc", "ZAqbq1", "RA", "Rc", "Rq", "RAdot", "Rcdot", "Rqdot"]
)toml";
    };
    const std::string text = file("\"-P\"", backends.back());
    const auto input = FunKit::read_input(write_tmp("funkit_trace_kernel_pairs.toml", text));
    const auto kernel = traced(input, "ZA4");
    const auto point = in_frame(input, *input.setup.theory->find_frame("pairs"),
                                {{"L", 0.9}, {"cos1", 0.3}, {"cos2", -0.4}, {"P", 1.2}, {"R", 0.8}, {"cosR", 0.35}});
    const auto result = values(kernel, point);
    // The projector of AA is transProj delta/(3 (Nc^2 - 1))
    const Complex both = result.at("written") / (24. * 24.), one = result.at("halfwritten") / 24.;
    REQUIRE(std::abs(both) > 1e-8);
    REQUIRE(std::abs(result.at("both") - both) < 1e-11 * std::abs(both));
    REQUIRE(std::abs(result.at("one") - one) < 1e-11 * std::abs(one));

    REQUIRE_THROWS_WITH(
        FunKit::read_input(write_tmp("funkit_trace_kernel_pairs_open.toml",
                                     replaced(text, "contracts = [\"both\"", "contracts = [\"second\""))),
        ContainsSubstring("the contraction 'second' leaves legs open, so it has no kernel; use "
                          "second[1] in the 'expr' of another one."));

    // Elsewhere the two momenta do not add up to zero, as the basis needs
    const auto elsewhere =
        FunKit::read_input(write_tmp("funkit_trace_kernel_pairs_wrong.toml", file("\"-2 P\"", backends.back())));
    REQUIRE_THROWS_WITH(traced(elsewhere, "ZA4"),
                        ContainsSubstring("In equation 'ZA4', kernel 'ZA4': the momenta of the legs of the contraction "
                                          "'first' must add up to zero for the basis 'AA', but they do not in the "
                                          "frame 'pairs'."));
  }
}

TEST_CASE("Propagators given by an expression", "[trace][trace_kernel][rules]")
{
  // The inverses of the two-point functions in qcd-validation.toml, written out. The propagator is G^{ab} with
  // G^{bc} Gamma_{ca} = gamma^b_a, so with the field first, G = -1/Gamma for a Grassmann pair.
  const auto with_expression = [](const std::string &text, const std::string &fields, const std::string &rule) {
    const std::size_t start = text.find("[[rule]]\nobject = \"Propagator\"\nfields = " + fields);
    REQUIRE(start != std::string::npos);
    return text.substr(0, start) + "[[rule]]\nobject = \"Propagator\"\n" + rule +
           text.substr(text.find("[[rule]]", start + 1));
  };
  std::string text = with_expression(qcd(), "[\"A\", \"A\"]", R"toml(
fields = ["A", "A"]
legs = [{ momentum = "q1", Lorentz = "m1", "adj(colour)" = "a1" }, { momentum = "q2", Lorentz = "m2", "adj(colour)" = "a2" }]
expr = "transProj[q1, m1, m2] delta[a1, a2]/(sp[q1, q1] (ZA[pabs[q1]] + RA[sp[q1, q1]]))"
)toml");
  text = with_expression(text, "[\"cb\", \"c\"]", R"toml(
fields = ["c", "cb"]
legs = [{ momentum = "q1", "adj(colour)" = "a1" }, { momentum = "q2", "adj(colour)" = "a2" }]
expr = "-delta[a1, a2]/(sp[q1, q1] (Zc[pabs[q1]] + Rc[sp[q1, q1]]))"
)toml");
  text = with_expression(text, "[\"qb\", \"q\"]", R"toml(
fields = ["q", "qb"]
legs = [{ momentum = "q1", Dirac = "d1", "fund(colour)" = "A1", "fund(flavour)" = "F1" },
        { momentum = "q2", Dirac = "d2", "fund(colour)" = "A2", "fund(flavour)" = "F2" }]
expr = """-delta[A1, A2] delta[F1, F2] (Mq[pabs[q1]] delta[d1, d2] - I (Zq[pabs[q1]] + Rq[sp[q1, q1]]) slash[q1, d1, d2])
          /(Mq[pabs[q1]]^2 + (Zq[pabs[q1]] + Rq[sp[q1, q1]])^2 sp[q1, q1])"""
)toml");
  const auto input = FunKit::read_input(validation);
  const auto with = FunKit::read_input(write_tmp("funkit_trace_kernel_propagators.toml", text));
  for (const FunKit::EquationSpec &equation : input.equations) {
    INFO(equation.name);
    check_equal(values(traced(with, equation.name), qcd_point()), values(traced(input, equation.name), qcd_point()));
  }
}

TEST_CASE("The generalised flow with a linear flow of the fields", "[trace][trace_kernel][rules]")
{
  // With dphi^a/dt = c_a phi^a for every field, the generalised flow is the Wetterich flow with
  // Rdot_ab -> Rdot_ab + (c_a + c_b) R_ab, minus Gamma_{ab..} (c_a + c_b + ..) from the term without a loop. The
  // integrands agree if R has the loop momentum that Rdot has, so only the terms with Phidot are compared, averaged
  // over the direction of the loop momentum.
  const auto all_replaced = [](std::string text, const std::string &from, const std::string &to) {
    REQUIRE(text.find(from) != std::string::npos);
    for (std::size_t at = 0; (at = text.find(from, at)) != std::string::npos; at += to.size())
      text.replace(at, from.size(), to);
    return text;
  };
  // The dressing in the file is not symmetric under exchange of the gluons, so it depends on the labels of a diagram
  std::string theory = replaced(qcd(), "ZA3[pabs[p1]]", "ZA3[symPoint[p1, p2, p3]]");
  theory = replaced(theory, "functions = [", R"(functions = ["fA[p2]", "fcb[p2]", "fc[p2]", "fqb[p2]", "fq[p2]",)");
  theory = all_replaced(theory, "arguments = [", R"(arguments = ["fA", "fcb", "fc", "fqb", "fq", )");
  theory = replaced(theory, "\nRdot = ", "\nR = \"rules\"\nPhidot = \"rules\"\nRdot = ");
  const auto rule = [](const std::string &object, const std::string &fields, const std::string &basis,
                       const std::string &dressings) {
    return "[[rule]]\nobject = \"" + object + "\"\nfields = [" + fields + "]\nbasis = \"" + basis + "\"\n" +
           (basis == "qbq" ? "groups = { color = \"colour\", flavor = \"flavour\" }\n" : "") + "dressings = { " +
           dressings + " }\n";
  };
  std::string rules = R"toml(
[[rule]]
object = "Phidot"
fields = ["A", "A"]
legs = [{ momentum = "q1", Lorentz = "m1", "adj(colour)" = "a1" }, { momentum = "q2", Lorentz = "m2", "adj(colour)" = "a2" }]
expr = "fA[sp[q1, q1]] delta[m1, m2] delta[a1, a2]"
)toml";
  for (const std::string field : {"cb", "c"})
    rules += rule("Phidot", "\"" + field + "\", \"" + field + "\"", "cbc", "1 = \"f" + field + "[sp[p1, p1]]\"");
  for (const std::string field : {"qb", "q"})
    rules += rule("Phidot", "\"" + field + "\", \"" + field + "\"", "qbq", "2 = \"f" + field + "[sp[p1, p1]]\"");
  rules += rule("R", "\"A\", \"A\"", "AA", "1 = \"sp[p1, p1] RA[sp[p1, p1]]\"");
  rules += rule("R", "\"cb\", \"c\"", "cbc", "1 = \"sp[p1, p1] Rc[sp[p1, p1]]\"");
  rules += rule("R", "\"qb\", \"q\"", "qbq", "1 = \"Rq[sp[p1, p1]]\"");
  rules += rule("GammaN", "\"A\", \"A\"", "AA", "1 = \"sp[p1, p1] ZA[pabs[p1]]\"");
  rules += rule("GammaN", "\"cb\", \"c\"", "cbc", "1 = \"sp[p1, p1] Zc[pabs[p1]]\"");
  rules += rule("GammaN", "\"qb\", \"q\"", "qbq", "1 = \"Zq[pabs[p1]]\", 2 = \"Mq[pabs[p1]]\"");
  theory = replaced(theory, "[frame.validation]\n", rules + "[frame.validation]\n");

  auto generalised = FunKit::read_input(
      write_tmp("funkit_trace_kernel_generalised.toml", all_replaced(theory, " Wetterich\"", " GeneralizedFlow\"")));
  const FunKit::KeyT regulator_flow = generalised.setup.type_to_idx("Rdot");
  for (FunKit::EquationSpec &equation : generalised.equations) {
    REQUIRE(equation.terms.size() == 3);
    std::erase_if(equation.terms, [&](const FunKit::FTerm &term) {
      return std::ranges::any_of(term, [&](const FunKit::Object &object) { return object.type == regulator_flow; });
    });
    REQUIRE(equation.terms.size() == 2);
    equation.routing_anchor = "R";
  }

  std::string shifted = replaced(theory, "RAdot[sp[p1, p1]]", "(RAdot[sp[p1, p1]] + 2 fA[sp[p1, p1]] RA[sp[p1, p1]])");
  shifted =
      replaced(shifted, "Rcdot[sp[p1, p1]]", "(Rcdot[sp[p1, p1]] + (fcb[sp[p1, p1]] + fc[sp[p1, p1]]) Rc[sp[p1, p1]])");
  shifted =
      replaced(shifted, "Rqdot[sp[p1, p1]]", "(Rqdot[sp[p1, p1]] + (fqb[sp[p1, p1]] + fq[sp[p1, p1]]) Rq[sp[p1, p1]])");
  const auto wetterich = FunKit::read_input(write_tmp("funkit_trace_kernel_wetterich.toml", theory));
  const auto with_shift = FunKit::read_input(write_tmp("funkit_trace_kernel_shifted.toml", shifted));
  auto vertices = FunKit::read_input(write_tmp("funkit_trace_kernel_vertices.toml", theory));
  for (FunKit::EquationSpec &equation : vertices.equations) {
    FunKit::Object vertex{FunKit::ObjectType::GammaN, {}};
    for (const FunKit::EquationLeg &leg : equation.legs)
      vertex.legs.push_back({leg.leg.first, -std::abs(leg.leg.second)});
    FunKit::FTerm term;
    term.push_back(vertex);
    equation.terms = {term};
  }

  FunKit::EvaluationPoint point = qcd_point();
  std::map<std::string, std::function<double(double)>> rates; // c_a of the field a, at the momentum squared
  double a = 0.3;
  for (const std::string field : {"A", "cb", "c", "qb", "q"}) {
    rates[field] = [a](double p2) { return a - 1 / (2 + a * p2); };
    point.functions["f" + field] = [rate = rates[field]](std::span<const double> x) { return rate(x[0]); };
    a += 0.4;
  }
  // The momenta of the legs are p, -p or p, r, -p - r
  const auto squared = [&](double p, double r) {
    double sum = 0;
    for (std::size_t mu = 0; mu < 4; ++mu)
      sum += std::pow(p * point.momenta["p"][mu] + r * point.momenta["r"][mu], 2);
    return sum;
  };
  const auto averaged = [&](const FunKit::Input &input, const std::string &kernel) {
    FunKit::EvaluationPoint reversed = point;
    for (const char *loop : {"l1", "lf1"})
      for (double &component : reversed.momenta[loop])
        component = -component;
    const FunKit::TracedKernel trace = traced(input, kernel);
    auto results = values(trace, point);
    for (const auto &[name, value] : values(trace, reversed))
      results.at(name) = (results.at(name) + value) / 2.;
    return results;
  };
  for (const FunKit::EquationSpec &equation : generalised.equations) {
    INFO(equation.name);
    const bool two_point = equation.legs.size() == 2;
    const std::vector<double> momenta{squared(1, 0), two_point ? squared(1, 0) : squared(0, 1), squared(1, 1)};
    double rate = 0;
    for (std::size_t n = 0; n < equation.legs.size(); ++n)
      rate += rates.at(generalised.setup.idx_to_field(equation.legs[n].leg.first))(momenta[n]);
    auto expected = averaged(with_shift, equation.name);
    for (const auto &[name, value] : averaged(wetterich, equation.name))
      expected.at(name) -= value;
    for (const auto &[name, vertex] : averaged(vertices, equation.name)) {
      CHECK(std::abs(vertex) > 1e-3);
      expected.at(name) -= rate * vertex;
    }
    check_equal(averaged(generalised, equation.name), expected);
  }
}

TEST_CASE("The modified Slavnov-Taylor identity of Yang-Mills theory", "[trace][trace_kernel]")
{
  const auto input = FunKit::read_input(BOILERPLATE_DIR + "yang-mills-msti.toml");
  // The polynomial exponential regulator of DiFfRG
  const auto regulator = [](double k2, double q2) {
    double exponent = 0, power = 1;
    for (int m = 1; m <= 8; ++m)
      exponent += (power *= q2 / k2) / m;
    return k2 * std::exp(-exponent);
  };
  const double k = 5, P = 4, mA2 = 0.3, zL = 0.6, gc = 1.1, gL = 0.8;
  const auto ZA = [](double p) { return 1.1 + 0.4 / (1 + p * p / 90); };
  const auto Zc = [](double p) { return 0.9 - 0.3 / (1 + p * p / 200); };
  const double ZA_k = ZA(std::pow(1 + std::pow(k, 6), 1. / 6)), Zc_k = Zc(k);

  const auto value = [&](const FunKit::TracedKernel &kernel, const FunKit::Frame &frame, double L, double cos) {
    FunKit::EvaluationPoint point{
        {{"L", L}, {"cosL", cos}, {"P", P}, {"mA2", mA2}, {"zL", zL}, {"gc", gc}, {"gL", gL}}, {}, {}};
    for (const auto &[name, function] : std::map<std::string, std::function<double(double)>>{
             {"ZA", ZA},
             {"Zc", Zc},
             {"ZA3", [](double p) { return 1.3 + 0.5 / (1 + p * p / 50); }},
             {"RA", [&](double q2) { return ZA_k * regulator(k * k, q2); }},
             {"Rc", [&](double q2) { return Zc_k * regulator(k * k, q2); }}})
      point.functions[name] = [function](std::span<const double> x) { return function(x[0]); };
    for (const auto &[momentum, components] : frame.momenta)
      for (std::size_t mu = 0; mu < 4; ++mu) {
        const double component = FunKit::ScalarEvaluator(input.setup.theory->pool, point)(components[mu]).real();
        point.momenta[momentum].push_back(component);
      }
    return evaluate(kernel, point).at(0).real();
  };
  const FunKit::Frame &two_point = *input.setup.theory->find_frame("propagator");
  const FunKit::Frame &soft_ghost = *input.setup.theory->find_frame("softGhost");

  // Without a loop: the longitudinal gluon two-point function, and the difference of the ghost couplings
  CHECK(std::abs(value(traced(input, "gluonLeft"), two_point, 1, 0) - Zc(P) * (mA2 + zL * P * P)) < 1e-12);
  CHECK(std::abs(value(traced(input, "ghostLeft"), soft_ghost, 1, 0) - Zc(P) * (gc - gL)) < 1e-12);

  // The loops: Simpson's rule in L up to where the regulator vanishes, Gauss-Chebyshev in cosL. The numbers are the
  // integrals of kernels made by the Mathematica package, at the same functions and couplings.
  const auto integral = [&](const std::string &equation, const FunKit::Frame &frame) {
    const FunKit::TracedKernel kernel = traced(input, equation);
    const double pi = std::acos(-1.), step = 1.4 * k / 100;
    double sum = 0;
    for (int i = 1; i < 100; ++i)
      for (int j = 1; j <= 32; ++j) {
        const double L = i * step, angle = j * pi / 33;
        const double weight = (i % 2 ? 4 : 2) * step / 3 * pi / 33 * std::pow(std::sin(angle), 2);
        sum += weight * std::pow(L, 3) / (4 * std::pow(pi, 3)) * value(kernel, frame, L, std::cos(angle));
      }
    return sum;
  };
  CHECK(std::abs(integral("gluonLoop", two_point) / -0.0525486638 - 1) < 1e-5);
  CHECK(std::abs(integral("ghostLoop", soft_ghost) / 0.0002508535205 - 1) < 1e-5);
}

TEST_CASE("A kernel of several equations", "[trace][trace_kernel]")
{
  // The gluon two-point function, also at the momentum r, and once more at p
  const std::string text = qcd();
  const std::size_t start = text.find("[[equation]]"), end = text.find("[[equation]]", start + 1);
  const std::string gluon =
      replaced(text.substr(start, end - start), "\"full\"", "\"full\"\nexpr = \"vec[p, mu] vec[p, nu] delta[a, b]\"");
  const auto copy = [&](const std::string &name, const std::string &momentum) {
    std::string result = gluon;
    for (std::size_t at; (at = result.find("name = \"ZA\"")) != std::string::npos;)
      result.replace(at, 11, "name = \"" + name + "\"");
    for (const std::string before : {"\"", "\"-", "[", ", "})
      for (const std::string after : {"\"", "]", ","})
        for (std::size_t at; momentum != "p" && (at = result.find(before + "p" + after)) != std::string::npos;)
          result.replace(at + before.size(), 1, momentum);
    return result;
  };
  std::vector<std::string> backends{"form"};
  if (FunKit::has_numtracer()) backends.push_back("numtracer");
  for (const std::string &backend : backends) {
    INFO(backend);
    std::string file = text.substr(0, start) + gluon + text.substr(end) + copy("ZAr", "r") + copy("again", "p");
    const auto kernel = [&](const std::string &name, const std::string &contracts) {
      return "[[kernel]]\nname = \"" + name + "\"\ncontracts = " + contracts + "\n";
    };
    file += kernel("joint", R"(["ZAqbq.proj", "ZAr.trace", "ZA.proj", "ZAr.elem", "ZAcbc.proj"])") +
            kernel("twice", R"(["ZA.proj", "ZA.elem", "ZA.trace", "again.proj", "again.elem", "again.trace"])") +
            "[[kernel]]\nname = \"formulas\"\noutputs = { difference = \"(ZA.proj - 2 ZAr.proj[1])/sp[p, p]\", "
            "sum = \"3 ZAr.trace + P ZAr.proj\", real = \"ZA.proj + Re[(2 + I P) ZAqbq.proj/(1 + I P)]\" }\n";
    for (std::size_t at; (at = file.find("backend = \"form\"")) != std::string::npos;)
      file.replace(at, 16, "backend =  \"" + backend + "\"");
    const auto input = FunKit::read_input(write_tmp("funkit_trace_kernel_joint_" + backend + ".toml", file));
    const auto point = in_frame(input, *input.setup.theory->find_frame("validation"),
                                {{"L", 0.9}, {"cos1", 0.3}, {"cos2", -0.4}, {"P", 1.2}, {"R", 0.8}, {"cosR", 0.35}});

    // The outputs are in the order of 'contracts', and have the values of the kernels of the single equations
    std::map<std::string, Complex> expected;
    for (const std::string name : {"ZA", "ZAr", "ZAqbq", "ZAcbc"})
      for (const auto &[output, value] : values(traced(input, name), point))
        expected[name + "." + output] = value;
    REQUIRE(std::abs(expected.at("ZA.proj[1]") - expected.at("ZAr.proj[1]")) > 1e-3);
    const FunKit::TracedKernel joint = traced(input, "joint");
    std::vector<std::string> names;
    for (const FunKit::KernelOutput &output : joint.outputs)
      names.push_back(output.name);
    CHECK(names ==
          std::vector<std::string>{"ZAqbq.proj[1]", "ZAr.trace", "ZA.proj[1]", "ZAr.elem[1]", "ZAcbc.proj[1]"});
    for (const auto &[name, value] : values(joint, point)) {
      INFO(name << ": " << value << ", " << expected.at(name));
      CHECK(std::abs(value - expected.at(name)) < 1e-11 * (1 + std::abs(value)));
    }

    // Formulas are sums of the same traces, with the elements they need only
    const FunKit::TracedKernel formulas = traced(input, "formulas");
    const std::map<std::string, Complex> results = values(formulas, point);
    const double p2 = 1.2 * 1.2;
    REQUIRE(results.size() == 3);
    const auto check = [&](const std::string &name, const Complex &value) {
      INFO(name << ": " << results.at(name) << ", " << value);
      CHECK(std::abs(results.at(name) - value) < 1e-11 * (1 + std::abs(value)));
    };
    check("difference", (expected.at("ZA.proj[1]") - 2. * expected.at("ZAr.proj[1]")) / p2);
    check("sum", 3. * expected.at("ZAr.trace") + 1.2 * expected.at("ZAr.proj[1]"));
    const Complex factor = Complex(2, 1.2) / Complex(1, 1.2);
    check("real", expected.at("ZA.proj[1]") + (factor * expected.at("ZAqbq.proj[1]")).real());

    // What two equations have in common is computed once
    const FunKit::TracedKernel one = traced(input, "ZA"), twice = traced(input, "twice");
    CHECK(twice.outputs.size() == 2 * one.outputs.size());
    CHECK(twice.traces.size() == one.traces.size());
    CHECK(twice.inputs.size() == one.inputs.size());
  }
}

TEST_CASE("Opposite momenta of two legs", "[trace][trace_kernel]")
{
  if (!FunKit::has_numtracer()) SKIP("built without NumTracer");
  // The one-loop diagrams of the four-gluon function with two four-gluon vertices, at the momenta p, r, -p, -r: given
  // to the legs, or by the frame for the independent momenta of three legs
  const auto four_gluons = [](const std::string &name, const std::string &third, const std::string &fourth) {
    return "\n[[equation]]\nname = \"" + name + R"toml("
terms = "FDOp[A[x]] FDOp[A[y]] FDOp[A[z]] FDOp[A[w]] Wetterich"
[equation.legs]
x = { momentum = "p", Lorentz = "mu", "adj(colour)" = "a" }
y = { momentum = "r", Lorentz = "nu", "adj(colour)" = "b" }
z = { momentum = ")toml" +
           third + R"toml(", Lorentz = "rho", "adj(colour)" = "e" }
w = { momentum = ")toml" +
           fourth + R"toml(", Lorentz = "sig", "adj(colour)" = "h" }
[[equation.contract]]
name = "e"
expr = "delta[a, e] delta[b, h] transProj[p, mu, rho] transProj[r, nu, sig]"
[[equation.kernel]]
name = ")toml" +
           name + R"toml("
contracts = ["e"]
backend = "numtracer"
frame = "pairs"
values = { Nc = 3 }
arguments = ["ZA", "ZA4", "RA", "RAdot"]
)toml";
  };
  const std::string text = replaced(qcd(), "GammaN = \"rules\"", R"(GammaN = [["A", "A", "A", "A"]])") + R"toml(
[frame.pairs]
loop = ["L", "cos1", "cos2"]
external = ["P", "R", "cosR"]
[frame.pairs.momenta]
p = ["P", "0", "0", "0"]
r = ["R cosR", "R Sqrt[1 - cosR^2]", "0", "0"]
p3 = "-p"
l1 = ["L cos1", "L Sqrt[1 - cos1^2] cos2", "L Sqrt[1 - cos1^2] Sqrt[1 - cos2^2]", "0"]
)toml";
  const auto input =
      FunKit::read_input(write_tmp("funkit_trace_kernel_pairs.toml",
                                   text + four_gluons("legs", "-p", "-r") + four_gluons("frame", "p3", "-p - r - p3")));
  const FunKit::TracedKernel legs = traced(input, "legs"), frame = traced(input, "frame");
  CHECK(legs.traces.size() == frame.traces.size());
  const auto point = in_frame(input, *input.setup.theory->find_frame("pairs"),
                              {{"L", 0.9}, {"cos1", 0.3}, {"cos2", -0.4}, {"P", 1.2}, {"R", 0.8}, {"cosR", 0.35}});
  check_equal(values(legs, point), values(frame, point));
  REQUIRE(std::abs(values(legs, point).at("e")) > 1e-6);
}

TEST_CASE("Rounding errors do not make a kernel complex", "[trace][trace_kernel]")
{
  if (!FunKit::has_numtracer()) SKIP("built without NumTracer");
  // A diagram of the quark-gluon vertex. The mass M and the coefficients of the tensors make the traces real.
  const auto input = FunKit::read_input(write_tmp("funkit_trace_kernel_real.toml", R"toml(
[groups.colour]
algebra = "SU"
N = "Nc"
[groups.flavour]
algebra = "SU"
N = "Nf"
[basis_groups]
color = "colour"
flavor = "flavour"
[symbols]
parameters = ["M", "G", "W1", "W2"]
[[fields.commuting]]
name = "A"
indices = ["Lorentz", "adj(colour)"]
[[fields.grassmann]]
pair = ["qb", "q"]
indices = ["Dirac", "fund(colour)", "fund(flavour)"]

[[rule]]
object = "GammaN"
fields = ["A", "qb", "q"]
basis = "AqbqDirect"
dressings = { 1 = "G" }
[[rule]]
object = "GammaN"
fields = ["A", "A", "qb", "q"]
basis = "transAAqbqMinimal"
dressings = { 1 = "W1", 2 = "W2" }
[[rule]]
object = "Propagator"
fields = ["qb", "q"]
basis = "qbq"
inverse_dressings = { kinetic = "1", mass = "M" }
[[rule]]
object = "Propagator"
fields = ["A", "A"]
basis = "AA"
inverse_dressings = { transverse = "sp[p1, p1]" }
[[rule]]
object = "Rdot"
fields = ["qb", "q"]
basis = "qbq"
dressings = { kinetic = "1" }

[[equation]]
name = "vertex"
terms = """GammaN[A[x], A[-a], qb[y], q[-b]] Propagator[A[a], A[c]] Propagator[q[b], qb[d]] Rdot[qb[-d], q[-e]]
           Propagator[q[e], qb[f]] GammaN[A[-c], qb[-f], q[z]]"""
[equation.legs]
x = { momentum = "p1", Lorentz = "mu", colour = "a0" }
y = { momentum = "p2", Dirac = "d1", colour = "A1", flavour = "F1" }
z = { momentum = "-p1 - p2", Dirac = "d2", colour = "A2", flavour = "F2" }
[[equation.contract]]
name = "proj"
projector = "AqbqDirect"
on = ["x", "z", "y"]
keep = [1, 2, 3, 4, 5, 6, 7, 8]
elements = [7]
[[equation.kernel]]
name = "vertex"
contracts = ["proj"]
backend = "numtracer"
frame = "symmetricPoint3"
values = { Nc = 3, Nf = 2 }
arguments = ["M", "G", "W1", "W2"]
[output]
dir = "gen"
)toml"));
  const FunKit::TracedKernel kernel = traced(input, "vertex");
  REQUIRE_FALSE(kernel.traces.empty());
  for (const FunKit::TraceResult &trace : kernel.traces)
    REQUIRE(trace.real.has_value() != trace.imaginary.has_value());
}

TEST_CASE("Values are put in before terms are combined", "[trace][trace_kernel]")
{
  const std::string text = qcd();
  for (const std::string equation : {"ZA", "ZAcbc"}) {
    const auto with = FunKit::read_input(validation);
    std::string without = text;
    for (std::size_t at; (at = without.find("values = { Nc = 3, Nf = 2 }\n")) != std::string::npos;)
      without.erase(at, 28);
    const auto symbolic = traced(FunKit::read_input(write_tmp("funkit_trace_kernel_nc.toml", without)), equation);
    const auto numbers = traced(with, equation);
    check_equal(values(symbolic, qcd_point()), values(numbers, qcd_point()));
    auto point = qcd_point();
    point.symbols.clear();
    REQUIRE_NOTHROW(evaluate(numbers, point));
    REQUIRE_THROWS_WITH(evaluate(symbolic, point), ContainsSubstring("'N"));
  }
}

TEST_CASE("What a kernel cannot be traced with", "[trace][trace_kernel]")
{
  const auto error = [&](const std::string &from, const std::string &to, const std::string &equation) {
    const auto input = FunKit::read_input(write_tmp("funkit_trace_kernel_errors.toml", replaced(qcd(), from, to)));
    const FunKit::KernelSpec &kernel = find_kernel(input, equation);
    const auto results = derived(input, kernel);
    try {
      trace_kernel(input.setup, results, kernel, form());
    } catch (const FunKit::InputError &e) {
      return std::string(e.what());
    }
    return std::string("no error");
  };
  REQUIRE_THAT(error("l1  = ", "l2 = ", "ZA"),
               ContainsSubstring("In equation 'ZA', kernel 'ZA': the frame") && ContainsSubstring("no momentum 'l1'"));
  if (!FunKit::has_numtracer())
    REQUIRE_THAT(error("backend = \"form\"", "backend = \"numtracer\"", "ZA"), ContainsSubstring("built without"));
  // With r along p, the two elements of Acbc are the same up to a factor or vanish
  REQUIRE_THAT(error("r   = [\"R cosR\", \"R Sqrt[1 - cosR^2]\"", "r   = [\"R cosR\", \"0\"", "ZAcbc"),
               ContainsSubstring("the contraction 'proj' keeps of the basis 'Acbc' are linearly dependent") &&
                   ContainsSubstring("no projector onto the wanted elements 1 there"));
  std::string text = replaced(qcd(), "r   = [\"R cosR\", \"R Sqrt[1 - cosR^2]\"", "r   = [\"R cosR\", \"0\"");
  text.replace(text.find("elements = [1]", text.find("projector = \"Acbc\"")), 14, "elements = [2]");
  const auto input = FunKit::read_input(write_tmp("funkit_trace_kernel_keep.toml", text));
  REQUIRE_THROWS_WITH(traced(input, "ZAcbc"), ContainsSubstring("for example, keep = [2]."));

  // A gluon without momentum has no transverse projector: in the projection, and in the vertices of a kernel with a
  // tensor as projection
  std::string zero =
      replaced(qcd(), "x = { momentum = \"p\", Lorentz = \"mu\", colour = \"a\" }\ny = { momentum = \"r\"",
               "x = { momentum = \"0\", Lorentz = \"mu\", colour = \"a\" }\ny = { momentum = \"r\"");
  zero = replaced(zero, "\"-p - r\", colour = \"e\"", "\"-r\", colour = \"e\"");
  const auto projected = FunKit::read_input(write_tmp("funkit_trace_kernel_zero.toml", zero));
  REQUIRE_THROWS_WITH(traced(projected, "ZAcbc"), ContainsSubstring("The contraction 'proj' of equation 'ZAcbc': ") &&
                                                      ContainsSubstring("division by zero"));
  if (!FunKit::has_numtracer()) return;
  zero.replace(zero.find("projector = \"Acbc\""),
               std::string("projector = \"Acbc\"\nfields = [\"A\", \"cb\", \"c\"]\n"
                           "on = [\"x\", \"z\", \"y\"]\nelements = [1]")
                   .size(),
               "expr = \"f[a, b, e] vec[r, mu]\"");
  const std::size_t kernel = zero.find("name = \"ZAcbc\"", zero.find("expr = \"f[a, b, e]"));
  zero.insert(kernel, "backend = \"numtracer\"\n");
  const auto tensor = FunKit::read_input(write_tmp("funkit_trace_kernel_zero_tensor.toml", zero));
  REQUIRE_THROWS_WITH(traced(tensor, "ZAcbc"),
                      ContainsSubstring("equation 'ZAcbc', kernel 'ZAcbc': a trace divides by "
                                        "the square of the momentum 0, as transProj[0, mu, nu]"));
}

TEST_CASE("A theory without Lorentz indices", "[trace][trace_kernel]")
{
  const auto input = FunKit::read_input(write_tmp("funkit_trace_kernel_phi4.toml", R"toml(
[output]
dir = "out"
formats = ["wl"]
[symbols]
parameters = ["m2", "lambda"]
functions = ["Rdot[p2]"]
[[fields.commuting]]
name = "phi"
[truncation]
GammaN = [["phi", "phi", "phi", "phi"]]
Propagator = [["phi", "phi"]]
R = [["phi", "phi"]]
[[rule]]
object = "GammaN"
fields = ["phi", "phi", "phi", "phi"]
legs = [{ momentum = "p1" }, { momentum = "p2" }, { momentum = "p3" }, { momentum = "p4" }]
expr = "lambda"
[[rule]]
object = "R"
fields = ["phi", "phi"]
legs = [{ momentum = "p1" }, { momentum = "p2" }]
expr = "Rdot[sp[p1, p1]]"
[basis.One]
fields = ["phi", "phi"]
legs = [{ momentum = "p1", indices = [], types = [] }, { momentum = "p2", indices = [], types = [] }]
momentum_conservation = { p2 = "-p1" }
vertex_basis = true
elements = ["1"]
[[rule]]
object = "Propagator"
fields = ["phi", "phi"]
basis = "One"
inverse_dressings = { 1 = "sp[p1, p1] + m2" }
[[equation]]
name = "mass"
terms = [[
  { prefactor = "1/2" },
  { type = "FDOp", legs = [["phi", 101]] },
  { type = "FDOp", legs = [["phi", 102]] },
  { type = "Propagator", legs = [["AnyField", 1], ["AnyField", 2]] },
  { type = "R", legs = [["AnyField", -1], ["AnyField", -2]] }
]]
legs = [{ superindex = 101, momentum = "p" }, { superindex = 102, momentum = "-p" }]
[[equation.contract]]
name = "all"
expr = "1"
[[equation.kernel]]
name = "mass"
contracts = ["all"]
backend = "form"
frame = "propagator"
arguments = ["m2", "lambda", "Rdot"]
)toml"));
  const auto result = values(traced(input, "mass"), {{{"m2", 0.5}, {"lambda", 1.5}},
                                                     {{"Rdot", [](std::span<const double> x) { return 1 + x[0]; }}},
                                                     {{"p", {1, 0, 0, 0}}, {"l1", {0.5, 0.5, 0, 0}}}});
  // -1/2 lambda Rdot/(l1^2 + m2)^2
  REQUIRE(std::abs(result.at("all") + 0.5 * 1.5 * 1.5) < 1e-14);
}
