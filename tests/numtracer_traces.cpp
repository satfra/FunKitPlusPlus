#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <algorithm>
#include <cmath>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "explicit_values.hpp"
#include "theory/frame.hpp"
#include "trace/numtracer_group_factors.hpp"
#include "trace/numtracer_traces.hpp"

using Catch::Matchers::ContainsSubstring;

namespace
{
  using Factors = std::vector<std::pair<std::string, std::vector<std::string>>>; // text, free labels
  using Names = std::set<std::string>;

  // Momenta as functions of variables, with numbers for these
  struct TestFrame {
    std::vector<std::pair<std::string, double>> variables;
    std::map<std::string, std::vector<std::string>> momenta;
    std::set<std::string> loop = {}; // those of the variables that are integrated over
  };

  // All components are independent
  const TestFrame general{
      {{"p0", 0.7},
       {"p1", -0.3},
       {"p2", 1.1},
       {"p3", 0.4},
       {"k0", -0.2},
       {"k1", 0.9},
       {"k2", 0.5},
       {"k3", 1.3},
       {"q0", 0.6},
       {"q1", 0.8},
       {"q2", -0.7},
       {"q3", 0.1}},
      {{"p", {"p0", "p1", "p2", "p3"}}, {"l1", {"k0", "k1", "k2", "k3"}}, {"q", {"q0", "q1", "q2", "q3"}}}};
  // Lengths and angles
  const TestFrame angles{{{"P", 1.2}, {"L", 0.8}, {"cos1", 0.3}, {"cos2", -0.6}, {"phi", 0.7}},
                         {{"p", {"P", "0", "0", "0"}},
                          {"l1", {"L cos1", "L Sqrt[1 - cos1^2] cos2", "L Sqrt[1 - cos1^2] Sqrt[1 - cos2^2]", "0"}},
                          {"q", {"-P/2", "Sqrt[3]/2 P Cos[phi]", "Sqrt[3]/2 P Sin[phi]", "P/7"}}}};

  TestFrame with_loop(TestFrame frame, const std::set<std::string> &loop)
  {
    frame.loop = loop;
    return frame;
  }
  // Traces with lines such as l1 + p are computed in the momentum of a line
  const TestFrame loop_angles = with_loop(angles, {"L", "cos1", "cos2"});

  // A momentum triangle with the length S, and x, y and z for its shape
  const TestFrame triangle{
      {{"S", 1.2}, {"x", 0.3}, {"y", -0.6}, {"z", 0.8}, {"L", 0.7}, {"cos1", 0.2}, {"cos2", -0.5}},
      {{"p", {"S Sqrt[1 - x y]", "0", "0", "0"}},
       {"q", {"S x z/Sqrt[1 - x y] - S Sqrt[1 - x y]/2", "S Sqrt[1 - x^2]/Sqrt[1 - x y]", "0", "0"}},
       {"l1", {"L cos1", "L Sqrt[1 - cos1^2] cos2", "L Sqrt[1 - cos1^2] Sqrt[1 - cos2^2]", "0"}}}};
  const FunKit::LengthCandidates triangle_lengths{{"L", "cos1", "cos2"}, {"S", "x", "y", "z"}};

  std::string frame_input(const TestFrame &test_frame)
  {
    std::string input = "[frame.test]\n";
    for (const bool loop : {true, false}) {
      if (loop && test_frame.loop.empty()) continue;
      input += loop ? "loop = [" : "external = [";
      for (const auto &[name, value] : test_frame.variables)
        if (test_frame.loop.contains(name) == loop) input += "\"" + name + "\", ";
      input += "]\n";
    }
    input += "[frame.test.momenta]\n";
    for (const auto &[momentum, components] : test_frame.momenta) {
      input += momentum + " = [";
      for (const std::string &component : components)
        input += "\"" + component + "\", ";
      input += "]\n";
    }
    return input;
  }

  // The values of the variables and of the momenta
  FunKit::EvaluationPoint point_of(const TestFrame &test_frame)
  {
    Fixture f(frame_input(test_frame));
    FunKit::EvaluationPoint variables;
    for (const auto &[name, value] : test_frame.variables)
      variables.symbols[name] = value;
    FunKit::EvaluationPoint point = variables;
    FunKit::ScalarEvaluator evaluate(f.pool, variables);
    for (const FunKit::Frame::Entry &entry : f.setup.theory->find_frame("test")->momenta)
      for (const FunKit::ScalarId component : entry.components)
        point.momenta[entry.momentum].push_back(evaluate(component).real());
    return point;
  }

  // The kernel with one output per product, compared with the sum over all components. With the numbers `sum`, there is
  // only one trace, of the products times these numbers. With `lengths`, traces can have tables, which are compared
  // too.
  FunKit::TracedKernel traced(const std::vector<Factors> &products, const TestFrame &test_frame = general,
                              const std::vector<FunKit::Rational> &sum = {},
                              const FunKit::LengthCandidates &lengths = {})
  {
    if (!FunKit::has_numtracer()) SKIP("built without NumTracer");
    Fixture f(frame_input(test_frame));
    const FunKit::Frame &frame = *f.setup.theory->find_frame("test");
    const FunKit::EvaluationPoint variables = point_of(test_frame);
    const std::vector<std::string> names{"p", "l1", "q"};
    for (std::size_t m = 0; m < names.size(); ++m)
      std::ranges::copy(variables.momenta.at(names[m]), f.momenta[m].begin());

    std::vector<ClosedTerm> terms;
    for (const Factors &product : products) {
      std::vector<TensorSum> sums;
      for (const auto &[text, free] : product)
        sums.push_back(f.sum(text, free));
      for (ClosedTerm &term : f.close(sums))
        terms.push_back(std::move(term));
    }
    FunKit::TracedKernel kernel;
    kernel.scalars = f.pool;
    std::vector<std::vector<ClosedTerm>> sums;
    for (std::size_t t = 0; t < terms.size(); ++t) {
      if (sum.empty() || t == 0) sums.emplace_back();
      sums.back().push_back(terms[t]);
      ClosedTerm &term = sums.back().back();
      const FunKit::ScalarId one = kernel.scalars.number(1);
      if (!sum.empty()) REQUIRE(term.coefficient == one);
      term.coefficient = sum.empty() ? one : kernel.scalars.number(sum.at(t));
    }
    trace_with_numtracer(sums, *f.setup.theory, frame, {}, lengths, kernel);
    REQUIRE(kernel.traces.size() == sums.size());
    REQUIRE((kernel.tables.empty() || kernel.tables.size() == kernel.traces.size()));
    for (std::size_t t = 0; t < sums.size(); ++t) {
      FunKit::KernelOutput &output = kernel.outputs.emplace_back("trace");
      output.terms.push_back(
          {sum.empty() ? terms[t].coefficient : kernel.scalars.number(1), static_cast<FunKit::PosIdx>(t)});
    }

    FunKit::EvaluationPoint point = f.point();
    for (const auto &[name, value] : variables.symbols)
      REQUIRE(point.symbols.emplace(name, value).second); // no dressing has this name
    const std::vector<Complex> values = evaluate(kernel, point), from_tables = evaluate(kernel, point, true);
    f.pool = kernel.scalars;
    for (std::size_t t = 0; t < sums.size(); ++t) {
      const Complex expected = f.value(sum.empty() ? std::vector{terms[t]} : sums[t]);
      INFO(f.text({terms[t]}) << "\nis " << expected << ", but NumTracer gives " << values[t] << ", and "
                              << from_tables[t] << " with tables");
      CHECK(std::abs(values[t] - expected) < 1e-10 * (1 + std::abs(expected)));
      CHECK(std::abs(from_tables[t] - expected) < 1e-10 * (1 + std::abs(expected)));
    }
    return kernel;
  }

  void traced_in_all(const std::vector<Factors> &products)
  {
    traced(products, general);
    traced(products, angles);
    traced(products, loop_angles);
  }

  Names inputs(const FunKit::TracedKernel &kernel)
  {
    Names names;
    for (const FunKit::ScalarId input : kernel.inputs)
      names.insert(kernel.scalars.to_text(input));
    return names;
  }

  std::size_t arithmetic(const FunKit::TracedKernel &kernel)
  {
    using Kind = FunKit::Operation::Kind;
    std::size_t count = 0;
    for (const FunKit::TraceResult &trace : kernel.traces)
      for (const FunKit::Operation &operation : trace.operations)
        count += operation.kind == Kind::Add || operation.kind == Kind::Subtract || operation.kind == Kind::Multiply;
    return count;
  }

  const std::vector<std::string> four{"mu", "nu", "rho", "sig"};
} // namespace

TEST_CASE("Lorentz traces with NumTracer", "[trace][numtracer_traces]")
{
  const std::vector<Factors> products{
      {{"vec[p, mu] + a vec[l1, mu]", {"mu"}}, {"vec[p, mu]/2 - vec[l1 - 2 p, mu]", {"mu"}}},
      {{"transProj[l1, mu, nu]", {"mu", "nu"}}, {"transProj[p - l1, mu, nu]", {"mu", "nu"}}},
      {{"delta[mu, nu] vec[p, rho] vec[q, rho]", {"mu", "nu"}}, {"delta[mu, nu]", {"mu", "nu"}}},
      {{"longProj[p, mu, nu] + b transProj[p, l1, mu, nu]", {"mu", "nu"}}, {"vec[q, mu] vec[l1, nu]", {"mu", "nu"}}},
      {{"longProj[2 p - 2 l1, mu, nu]", {"mu", "nu"}},
       {"transProj[l1 - p, mu, nu] + vec[q, mu] vec[p, nu]", {"mu", "nu"}}}};
  traced_in_all(products);
  // The inputs are the variables of the frame, inverse squares and dressings. The first trace is
  // 3 - P^2 (1 - cos1^2)/sp[p - l1, p - l1].
  REQUIRE(inputs(traced({products[1]}, angles)) == Names{"P^2", "cos1^2", "1/sp[p - l1, p - l1]"});
  REQUIRE(inputs(traced({products[0]}, angles)) == Names{"P^2", "L^2", "P L cos1", "a"});
}

TEST_CASE("Scalars inside a trace with NumTracer", "[trace][numtracer_traces]")
{
  const std::vector<Factors> products{
      {{"(Z[pabs[p]] + a)/(b - c) vec[p, mu] + I Sqrt[b] sp[l1, l1] vec[l1, mu]/sp[p, p]", {"mu"}},
       {"3/2 (Z[pabs[p]] + a) vec[p, mu] + Z[2]^2 sp[p, l1 - p]^2 vec[q, mu]", {"mu"}}},
      {{"vec[p, mu]/sp[l1 + p, l1 + p]^2 + vec[q, mu]/sp[l1, p]", {"mu"}},
       {"sp[l1 + p, l1 + p] vec[q, mu] - sps[l1, q] vec[l1, mu]", {"mu"}}}};
  traced_in_all(products);
  const auto kernel = traced(products);
  const Names names = inputs(kernel);
  REQUIRE(names.contains("a + Z[sp[p, p]^(1/2)]"));
  REQUIRE(names.contains("b^(1/2)"));
  REQUIRE(names.contains("Z[2]"));
  REQUIRE_FALSE(names.contains("a"));
  REQUIRE(kernel.traces[0].real);
  REQUIRE(kernel.traces[0].imaginary);
}

TEST_CASE("Squares cancel against their inverses with NumTracer", "[trace][numtracer_traces]")
{
  for (const TestFrame &frame : {general, angles}) {
    const auto kernel = traced({{{"transProj[l1, mu, nu]", {"mu", "nu"}}, {"transProj[l1, nu, mu]", {"mu", "nu"}}},
                                {{"transProj[l1, mu, nu]", {"mu", "nu"}}, {"vec[l1, mu] vec[p, nu]", {"mu", "nu"}}},
                                {{"vec[p - l1, mu] vec[p - l1, nu]/sp[p - l1, p - l1] + delta[mu, nu]", {"mu", "nu"}},
                                 {"transProj[l1 - p, mu, nu]", {"mu", "nu"}}}},
                               frame);
    REQUIRE(kernel.inputs.empty());
    REQUIRE(kernel.traces[0].operations.size() == 1); // 3
    REQUIRE_FALSE(kernel.traces[1].real);
    REQUIRE(kernel.traces[2].operations.size() == 1); // 3
  }
}

TEST_CASE("Traces in scalar products and cosines", "[trace][numtracer_traces]")
{
  // q is turned against p, so l1.q is a sum
  const TestFrame turned{{{"P", 1.2}, {"L", 0.8}, {"x", 0.3}, {"y", -0.6}, {"Q", 0.9}, {"z", 0.2}},
                         {{"p", {"P", "0", "0", "0"}},
                          {"l1", {"L x", "L Sqrt[1 - x^2] y", "L Sqrt[1 - x^2] Sqrt[1 - y^2]", "0"}},
                          {"q", {"Q z", "Q Sqrt[1 - z^2]", "0", "0"}}}};
  const auto one_trace = [&](const Factors &factors) { return inputs(traced({factors}, turned)); };
  const std::string product = "L y Q (1 - x^2)^(1/2) (1 - z^2)^(1/2) + L x Q z";
  // sp[l1, q]^2 + sp[l1, q] sp[p, q]
  REQUIRE(one_trace({{"vec[l1, mu] vec[l1, nu] + vec[p, mu] vec[l1, nu]", {"mu", "nu"}},
                     {"vec[q, mu] vec[q, nu]", {"mu", "nu"}}}) == Names{product, "P Q z"});
  // sp[l1, q]^2/(L^2 Q^2)
  REQUIRE(one_trace({{"longProj[l1, mu, nu]", {"mu", "nu"}}, {"longProj[q, mu, nu]", {"mu", "nu"}}}) ==
          Names{"(y (1 - x^2)^(1/2) (1 - z^2)^(1/2) + x z)^2"});
  // (1 - y^2) sps[q, q] would have the denominator 1 - x^2 with sp[l1, q] instead of y
  REQUIRE(one_trace({{"transProjMagnetic[l1, mu, nu]", {"mu", "nu"}}, {"vec[q, mu] vec[q, nu]", {"mu", "nu"}}})
              .contains("y^2"));

  // l1^2 - sp[l1, k]^2/k^2 = (l1^2 p^2 - sp[l1, p]^2)/k^2 with k = p - l1
  const auto fraction =
      traced({{{"transProj[p - l1, mu, nu]", {"mu", "nu"}}, {"vec[l1, mu] vec[l1, nu]", {"mu", "nu"}}}}, turned);
  REQUIRE(inputs(fraction) == Names{"P^2", "L^2", "P^2 L^2 x^2", "1/sp[p - l1, p - l1]"});
  REQUIRE(arithmetic(fraction) <= 4);
  // sp[p, q] + sp[p, l1] sp[l1, q] (a - 1/l1^2)
  REQUIRE(one_trace({{"transProj[l1, mu, nu] + a vec[l1, mu] vec[l1, nu]", {"mu", "nu"}},
                     {"vec[p, mu] vec[q, nu]", {"mu", "nu"}}})
              .contains("1/L^2"));

  // Several scalar products that are sums, and denominators with them
  const TestFrame no_axis{
      {{"P", 1.2}, {"L", 0.8}, {"x", 0.3}, {"y", -0.6}, {"Q", 0.9}, {"z", 0.2}, {"u", 0.5}, {"v", -0.35}},
      {{"p", {"P z", "P Sqrt[1 - z^2]", "0", "0"}},
       {"l1", {"L x", "L Sqrt[1 - x^2] y", "L Sqrt[1 - x^2] Sqrt[1 - y^2]", "0"}},
       {"q", {"Q u", "Q Sqrt[1 - u^2] v", "Q Sqrt[1 - u^2] Sqrt[1 - v^2]", "0"}}}};
  traced({{{"transProj[p - l1, mu, nu]", {"mu", "nu"}},
           {"transProj[q - l1, nu, rho] + a transProj[p - q, nu, rho]", {"nu", "rho"}},
           {"longProj[l1, rho, mu] + b vec[p, rho] vec[q, mu]", {"rho", "mu"}}}},
         no_axis);

  // Squares that are equal in the frame
  TestFrame symmetric = turned;
  symmetric.momenta["q"] = {"-P/2", "Sqrt[3]/2 P", "0", "0"};
  const auto kernel =
      traced({{{"vec[l1, mu]/sp[p, p] + a vec[l1, mu]/sp[q, q]", {"mu"}}, {"vec[l1, mu]", {"mu"}}}}, symmetric);
  REQUIRE(kernel.inputs.size() == 3);
}

TEST_CASE("Traces in the components of a loop direction", "[trace][numtracer_traces]")
{
  // p and q point to two corners of a tetrahedron. l1 has either the angle phi around p, or the components x, y and z
  // of its direction as variables.
  const std::string sine = "L Sqrt[1 - cos1^2] ";
  const TestFrame by_angles{
      {{"P", 1.2}, {"L", 0.8}, {"cos1", -0.3}, {"cos2", -0.6}, {"phi", 0.7}},
      {{"p", {"P/Sqrt[3]", "P/Sqrt[3]", "P/Sqrt[3]", "0"}},
       {"q", {"P/Sqrt[3]", "-P/Sqrt[3]", "-P/Sqrt[3]", "0"}},
       {"l1",
        {sine + "(cos2/Sqrt[3] + Sqrt[1 - cos2^2] 2 Cos[phi]/Sqrt[6])",
         sine + "(cos2/Sqrt[3] + Sqrt[1 - cos2^2] (Sin[phi]/Sqrt[2] - Cos[phi]/Sqrt[6]))",
         sine + "(cos2/Sqrt[3] - Sqrt[1 - cos2^2] (Sin[phi]/Sqrt[2] + Cos[phi]/Sqrt[6]))", "L cos1"}}}};
  TestFrame by_components = by_angles;
  by_components.variables = {{"P", 1.2}, {"L", 0.8}, {"x", 0.4}, {"y", -0.5}, {"z", 0.3}};
  by_components.momenta["l1"] = {"L x", "L y", "L z", "L Sqrt[1 - x^2 - y^2 - z^2]"};
  const std::vector<Factors> products{{{"transProjMagnetic[p - l1, mu, nu]", {"mu", "nu"}},
                                       {"transProj[q - l1, nu, rho] + a vec[l1, nu] vec[l1, rho]", {"nu", "rho"}},
                                       {"transProjElectric[p + q - l1, rho, mu]", {"rho", "mu"}}}};
  const auto kernel = traced(products, by_angles);
  REQUIRE(arithmetic(kernel) <= arithmetic(traced(products, by_components)));
  // The names of the components stay inside
  for (const std::string &input : inputs(kernel))
    REQUIRE_THAT(input, !ContainsSubstring("$"));

  // With a heat bath, only the spatial part has a direction
  const TestFrame thermal_angles{
      {{"P", 1.2}, {"w", 0.5}, {"v", -0.9}, {"L", 0.8}, {"cos1", -0.3}, {"phi", 2.1}},
      {{"p", {"w", "0", "0", "P"}},
       {"q", {"0", "2/3 Sqrt[2] P", "0", "-P/3"}},
       {"l1", {"v", "L Sqrt[1 - cos1^2] Cos[phi]", "L Sqrt[1 - cos1^2] Sin[phi]", "L cos1"}}}};
  TestFrame thermal_components = thermal_angles;
  thermal_components.variables = {{"P", 1.2}, {"w", 0.5}, {"v", -0.9}, {"L", 0.8}, {"x", 0.4}, {"z", 0.3}};
  thermal_components.momenta["l1"] = {"v", "L x", "L Sqrt[1 - x^2 - z^2]", "L z"};
  REQUIRE(arithmetic(traced(products, thermal_angles)) <= arithmetic(traced(products, thermal_components)));
}

TEST_CASE("Traces with momenta in opposite directions", "[trace][numtracer_traces]")
{
  // q = -p. As different directions they would have different symbols, and nothing would cancel between p and q.
  const TestFrame opposite{
      {{"P", 1.2}, {"chi", 0.4}, {"psi", 1.9}, {"L", 0.8}, {"cos1", -0.3}, {"cos2", -0.6}, {"phi", 0.7}},
      {{"p", {"P Cos[chi] Cos[psi]", "P Cos[chi] Sin[psi]", "P Sin[chi]", "0"}},
       {"q", {"-P Cos[chi] Cos[psi]", "-P Cos[chi] Sin[psi]", "-P Sin[chi]", "0"}},
       {"l1",
        {"L Sqrt[1 - cos1^2] cos2", "L Sqrt[1 - cos1^2] Sqrt[1 - cos2^2] Cos[phi]",
         "L Sqrt[1 - cos1^2] Sqrt[1 - cos2^2] Sin[phi]", "L cos1"}}}};
  const auto with = [](const std::string &minus_p) {
    return std::vector<Factors>{{{"transProj[p - l1, mu, nu]", {"mu", "nu"}},
                                 {"transProj[" + minus_p + " - l1, nu, rho]", {"nu", "rho"}},
                                 {"vec[" + minus_p + " + 2 l1, rho] vec[l1, mu]", {"rho", "mu"}}}};
  };
  REQUIRE(arithmetic(traced(with("q"), opposite)) == arithmetic(traced(with("-p"), opposite)));
}

TEST_CASE("Traces in the momenta of their lines", "[trace][numtracer_traces]")
{
  // All lines have l1 - q, some also p
  const Factors lines{{"transProj[l1 - q, mu, nu]", {"mu", "nu"}},
                      {"transProj[l1 - q + p, nu, rho] + a longProj[q - l1 - p, nu, rho]", {"nu", "rho"}},
                      {"vec[l1 - q, rho] vec[p, mu] + delta[rho, mu] sp[l1 - q, p]", {"rho", "mu"}}};
  const auto kernel = traced({lines}, loop_angles);
  CHECK(arithmetic(kernel) < arithmetic(traced({lines}, angles)));
  for (const std::string &input : inputs(kernel))
    CHECK_THAT(input, !ContainsSubstring("$"));

  // Two traces with different lines, and tables, for which the lengths stay variables
  const Factors others{{"transProj[l1 + p, mu, nu]", {"mu", "nu"}}, {"transProj[l1 + p + q, nu, mu]", {"nu", "mu"}}};
  FunKit::LengthCandidates for_all = triangle_lengths;
  for_all.single_precision = true;
  const auto with_tables = traced({lines, others}, with_loop(triangle, {"L", "cos1", "cos2"}), {}, for_all);
  REQUIRE(with_tables.tables.size() == 2);
  CHECK((with_tables.tables[0] && with_tables.tables[1]));
}

TEST_CASE("Traces keep their digits", "[trace][numtracer_traces]")
{
  // k^2 p^2 - (k.p)^2, over (k + p)^2
  const auto difference = [](const std::vector<double> &k, const std::vector<double> &p) {
    double crossed = 0, square = 0;
    for (std::size_t i = 0; i < 4; ++i) {
      square += (k[i] + p[i]) * (k[i] + p[i]);
      for (std::size_t j = 0; j < i; ++j)
        crossed += std::pow(k[i] * p[j] - k[j] * p[i], 2);
    }
    return crossed / square;
  };
  const auto value = [](const FunKit::TracedKernel &kernel, const TestFrame &frame) {
    return evaluate(kernel, point_of(frame)).at(0).real();
  };

  SECTION("for an external momentum much smaller than the loop momentum")
  {
    TestFrame frame{{{"P", 1e-6}, {"L", 0.8}, {"cos1", 0.3}, {"cos2", -0.6}},
                    {{"p", {"P", "0", "0", "0"}},
                     {"l1", {"L cos1", "L Sqrt[1 - cos1^2] cos2", "L Sqrt[1 - cos1^2] Sqrt[1 - cos2^2]", "0"}},
                     {"q", {"0", "P", "0", "0"}}},
                    {"L", "cos1", "cos2"}};
    const auto kernel =
        traced({{{"transProj[l1 + p, mu, nu]", {"mu", "nu"}}, {"vec[l1, mu] vec[l1, nu]", {"mu", "nu"}}}}, frame);
    const double sin1 = std::sqrt(1 - 0.09);
    const double expected = difference({0.8 * 0.3, 0.8 * sin1 * -0.6, 0.8 * sin1 * 0.8, 0}, {1e-6, 0, 0, 0});
    CHECK(std::abs(value(kernel, frame) - expected) < 1e-12 * expected);
  }

  SECTION("for a line with a small momentum")
  {
    const std::vector<double> q{0.6, 0.8, -0.7, 0.1}, p{0.7, -0.3, 1.1, 0.4};
    std::vector<double> k{3e-6, 1e-6, -2e-6, 4e-6};
    TestFrame frame{{}, {}, {"k0", "k1", "k2", "k3"}};
    for (std::size_t i = 0; i < 4; ++i) {
      const std::string number = std::to_string(i);
      frame.variables.push_back({"p" + number, p[i]});
      frame.variables.push_back({"q" + number, q[i]});
      frame.variables.push_back({"k" + number, q[i] + k[i]});
      k[i] = frame.variables.back().second - q[i];
      frame.momenta["p"].push_back("p" + number);
      frame.momenta["q"].push_back("q" + number);
      frame.momenta["l1"].push_back("k" + number);
    }
    const auto kernel = traced(
        {{{"transProj[l1 - q + p, mu, nu]", {"mu", "nu"}}, {"vec[l1 - q, mu] vec[l1 - q, nu]", {"mu", "nu"}}}}, frame);
    const double expected = difference(k, p);
    CHECK(std::abs(value(kernel, frame) - expected) < 1e-12 * expected);
  }

  SECTION("for coefficients of very different size")
  {
    // 3 10^10 p.p + l1.l1, where the first is not much larger than the second
    TestFrame frame = loop_angles;
    REQUIRE(frame.variables[0].first == "P");
    frame.variables[0].second = 1e-5;
    const Factors p{{"vec[p, mu]", {"mu"}}, {"vec[p, mu]", {"mu"}}},
        l{{"vec[l1, mu]", {"mu"}}, {"vec[l1, mu]", {"mu"}}};
    const auto kernel = traced({p, l}, frame, {FunKit::Rational(30'000'000'000), FunKit::Rational(1)});
    CHECK(std::abs(value(kernel, frame) - 3.64) < 1e-12);
  }
}

TEST_CASE("Long traces in single precision", "[trace][numtracer_traces]")
{
  // Two external lengths, so that there are no tables
  TestFrame frame = loop_angles;
  frame.variables.push_back({"Q", 0.4});
  frame.momenta["q"] = {"Q Cos[phi]", "Q Sin[phi]", "0", "0"};
  FunKit::LengthCandidates single;
  single.single_precision = true;
  const Factors loop{{"transProj[l1, mu, nu] vec[l1, x]", {"mu", "nu", "x"}},
                     {"transProj[l1 + p, nu, rho] vec[l1 - q, y]", {"nu", "rho", "y"}},
                     {"transProj[l1 + q, rho, sig] vec[l1 + p, x]", {"rho", "sig", "x"}},
                     {"transProj[l1 + p + q, sig, mu] vec[l1 + q, y]", {"sig", "mu", "y"}}};
  const auto kernel = traced({loop}, frame, {}, single);
  CHECK(kernel.tables.empty());

  // All inputs are ratios of lengths, except the factor in front
  const auto values = [&](double scale) {
    TestFrame scaled = frame;
    for (auto &[name, value] : scaled.variables)
      if (name == "P" || name == "Q" || name == "L") value *= scale;
    const FunKit::EvaluationPoint point = point_of(scaled);
    FunKit::ScalarEvaluator evaluate(kernel.scalars, point);
    std::vector<double> result;
    for (const FunKit::ScalarId input : kernel.inputs)
      result.push_back(evaluate(input).real());
    return result;
  };
  const std::vector<double> one = values(1), two = values(2);
  std::size_t changed = 0;
  for (std::size_t i = 0; i < one.size(); ++i)
    changed += std::abs(two[i] - one[i]) > 1e-12;
  CHECK(changed == 1);
}

TEST_CASE("Traces in the independent components of the external momenta", "[trace][numtracer_traces]")
{
  // p and q have three components, but those are functions of four variables
  TestFrame by_components = triangle;
  by_components.variables = {{"u", 0.9}, {"v", 0.4}, {"w", 1.1}, {"L", 0.7}, {"cos1", 0.2}, {"cos2", -0.5}};
  by_components.momenta["p"] = {"u", "0", "0", "0"};
  by_components.momenta["q"] = {"v - u/2", "w", "0", "0"};
  const std::vector<Factors> products{{{"transProj[p - l1, mu, nu]", {"mu", "nu"}},
                                       {"transProj[q - l1, nu, rho] + a transProj[p + q, nu, rho]", {"nu", "rho"}},
                                       {"transProj[p + q - l1, rho, mu]", {"rho", "mu"}}}};
  const auto kernel = traced(products, triangle);
  REQUIRE(arithmetic(kernel) <= arithmetic(traced(products, by_components)));
  for (const std::string &input : inputs(kernel))
    REQUIRE_THAT(input, !ContainsSubstring("$"));
}

TEST_CASE("Scalar products with a square of a component", "[trace][numtracer_traces]")
{
  // p.q = u (u + v), where the factor in front is also in the sum; likewise with the names exchanged
  for (const auto &[u, v] : {std::pair{"u", "v"}, std::pair{"v", "u"}}) {
    const std::string sum = std::string(u) + " + " + v;
    const TestFrame components{
        {{"u", 0.9}, {"v", 0.4}, {"w", 1.1}, {"L", 0.7}, {"cos1", 0.2}, {"cos2", -0.5}},
        {{"p", {u, "0", "0", "0"}},
         {"q", {sum, "w", "0", "0"}},
         {"l1", {"L cos1", "L Sqrt[1 - cos1^2] cos2", "L Sqrt[1 - cos1^2] Sqrt[1 - cos2^2]", "0"}}}};
    traced({{{"transProj[l1, mu, nu] vec[p, mu]", {"nu"}}, {"vec[q, nu]", {"nu"}}},
            {{"transProj[p - l1, mu, nu] vec[p, mu]", {"nu"}}, {"transProj[l1, nu, rho] vec[q, rho]", {"nu"}}}},
           components);
  }
}

TEST_CASE("Tables keep their digits for a line with a small momentum", "[trace][numtracer_traces][tables]")
{
  // (l1 - p)^2 = 10^-3 P^2, with 1/(l1 - p)^2 to a high power
  TestFrame frame = loop_angles;
  frame.variables = {{"P", 1.}, {"L", 1.}, {"cos1", 0.9995}, {"cos2", -0.6}, {"phi", 0.7}};
  const Factors small{{"transProj[l1 - p, mu, nu]", {"mu", "nu"}},
                      {"transProj[l1 + q, nu, rho] + a vec[q, nu] vec[q, rho]", {"nu", "rho"}},
                      {"transProj[l1 - p, rho, sig]", {"rho", "sig"}},
                      {"vec[q, sig] vec[p, mu]", {"sig", "mu"}},
                      {"transProj[l1 - p, al, be]", {"al", "be"}},
                      {"vec[q, al] vec[p, be]", {"al", "be"}}};
  // A table alone would lose half of the digits here. traced() compares the values.
  const auto kernel = traced({small}, frame, {}, {{"L", "cos1", "cos2"}, {"P", "phi"}});
  REQUIRE(kernel.tables.size() == 1);
  REQUIRE(kernel.tables[0]);
  const std::vector<FunKit::PosIdx> &inverses = kernel.tables[0]->limited_inverses;
  REQUIRE(inverses.size() == 2); // for the two lines
  CHECK(kernel.tables[0]->limit == 1000);
}

TEST_CASE("Traces with a table", "[trace][numtracer_traces][tables]")
{
  const Factors loop{{"transProj[p - l1, mu, nu]", {"mu", "nu"}},
                     {"transProj[q - l1, nu, rho] + a transProj[p + q, nu, rho]", {"nu", "rho"}},
                     {"transProj[p + q - l1, rho, sig]", {"rho", "sig"}},
                     {"I vec[p, sig] vec[l1, mu] + b vec[q, sig] vec[q, mu]", {"sig", "mu"}}};
  const Factors short_one{{"vec[p, mu]", {"mu"}}, {"vec[l1, mu]", {"mu"}}};
  const auto kernel = traced({loop, short_one}, triangle, {}, triangle_lengths);

  REQUIRE(kernel.lengths);
  CHECK(kernel.scalars.to_text(kernel.lengths->loop) == "L");
  CHECK(kernel.scalars.to_text(*kernel.lengths->external) == "S");
  REQUIRE(kernel.tables.size() == 2);
  REQUIRE(kernel.tables[0]);
  CHECK_FALSE(kernel.tables[1]); // the trace is shorter than reading a table
  FunKit::LengthCandidates for_all = triangle_lengths;
  for_all.single_precision = true;
  CHECK(traced({loop, short_one}, triangle, {}, for_all).tables.at(1));
  std::set<bool> parts;
  for (const FunKit::TraceFromTable::Part &part : kernel.tables[0]->parts) {
    parts.insert(part.imaginary);
    CHECK(part.coefficients.size() <= 9);
  }
  CHECK(parts == std::set{false, true});
  // The coefficients do not depend on lengths or dressings, and the names of components stay inside
  for (const FunKit::Operation &operation : kernel.tables[0]->operations)
    if (operation.kind == FunKit::Operation::Kind::Input) {
      const std::string input = kernel.scalars.to_text(kernel.inputs.at(operation.a));
      CHECK_THAT(input, !ContainsSubstring("L") && !ContainsSubstring("S ") && !ContainsSubstring("S^") &&
                            !ContainsSubstring("a") && !ContainsSubstring("sp[") && !ContainsSubstring("$"));
    }
  // Without candidates there are no lengths
  const auto without = traced({loop}, triangle);
  CHECK_FALSE(without.lengths);
  CHECK(without.tables.empty());
}

TEST_CASE("Tables of traces whose terms have different dimensions", "[trace][numtracer_traces][tables]")
{
  const Factors mixed{{"transProj[p - l1, mu, nu] + vec[l1, mu] vec[p, nu]", {"mu", "nu"}},
                      {"transProj[q - l1, nu, rho]", {"nu", "rho"}},
                      {"transProj[p + q - l1, rho, sig]", {"rho", "sig"}},
                      {"transProj[l1 + q, sig, mu]", {"sig", "mu"}}};
  const auto kernel = traced({mixed}, triangle, {}, triangle_lengths);
  REQUIRE(kernel.tables.size() == 1);
  REQUIRE(kernel.tables[0]);
  std::set<int> dimensions;
  for (const FunKit::TraceFromTable::Part &part : kernel.tables[0]->parts) {
    int dimension = part.degree;
    for (const auto &[input, power] : part.inverses)
      dimension -= 2 * power;
    dimensions.insert(dimension);
  }
  CHECK(dimensions == std::set{0, 2});
}

TEST_CASE("Frames without lengths for tables", "[trace][numtracer_traces][tables]")
{
  const Factors product{{"transProj[l1, mu, nu]", {"mu", "nu"}}, {"vec[p, mu] vec[q, nu]", {"mu", "nu"}}};
  const FunKit::LengthCandidates lengths{{"L", "cos1", "cos2"}, {"P", "phi"}};
  CHECK(traced({product}, angles, {}, lengths).lengths);

  // Two external lengths, a frequency, and a sum of lengths in a root
  TestFrame frame = angles;
  frame.variables.push_back({"Q", 0.4});
  frame.momenta["q"] = {"Q", "0", "0", "0"};
  CHECK_FALSE(traced({product}, frame, {}, {lengths.integrated, {"P", "Q"}}).lengths);
  frame.momenta["q"] = {"Q", "P", "0", "0"};
  CHECK_FALSE(traced({product}, frame, {}, lengths).lengths);
  frame.momenta["q"] = {"Sqrt[P^2 + Q^2]", "0", "0", "0"};
  CHECK_FALSE(traced({product}, frame, {}, lengths).lengths);

  // Without an external length
  frame = angles;
  frame.momenta["p"] = {"L", "0", "0", "0"};
  frame.momenta["q"] = {"0", "L", "0", "0"};
  const auto kernel = traced({product}, frame, {}, lengths);
  REQUIRE(kernel.lengths);
  CHECK_FALSE(kernel.lengths->external);
}

TEST_CASE("Sums of products in one trace", "[trace][numtracer_traces]")
{
  const std::vector<Factors> products{
      {{"a transProj[l1, mu, nu] + b delta[mu, nu]", {"mu", "nu"}}, {"vec[p, mu] vec[q, nu]", {"mu", "nu"}}},
      {{"slash[p, d1, d2] + a delta[d1, d2]", {"d1", "d2"}}, {"slash[l1, d2, d1] + b delta[d2, d1]", {"d1", "d2"}}}};
  for (const TestFrame &frame : {general, angles})
    traced(products, frame, {FunKit::Rational(2), FunKit::Rational(-3, 7)});

  // They cancel: delta = transProj + longProj
  const Factors other{{"vec[l1, mu] vec[l1, nu] + vec[q, mu] vec[p, nu]", {"mu", "nu"}}};
  const auto times_other = [&](const std::string &tensor) { return Factors{{tensor, {"mu", "nu"}}, other[0]}; };
  const auto zero = traced(
      {times_other("delta[mu, nu]"), times_other("transProj[p - l1, mu, nu]"), times_other("longProj[p - l1, mu, nu]")},
      angles, {1, -1, -1});
  REQUIRE_FALSE(zero.traces[0].real);
}

TEST_CASE("Dirac traces with NumTracer", "[trace][numtracer_traces]")
{
  const std::vector<std::string> d12{"d1", "d2"}, d23{"d2", "d3"}, d41{"d4", "d1"};
  const std::vector<std::string> all{"d1", "d2", "d3", "d4"};
  const std::string vertex = "2 gamma[mu, d1, d2] gamma[mu, d3, d4] - 3 a gamma5[d1, d2] gamma5[d3, d4] + "
                             "delta[d1, d2] slash[p, d3, d4]";
  const auto line = [](const std::string &p, const std::string &in, const std::string &out) {
    return std::pair{"slash[" + p + ", " + in + ", " + out + "] + b gamma5[" + in + ", " + out + "] + delta[" + in +
                         ", " + out + "]",
                     std::vector{in, out}};
  };
  traced_in_all({
      // A quark loop
      {{"gamma[mu, d1, d2]", {"mu", "d1", "d2"}},
       {"I a slash[p - l1, d2, d3] + b delta[d2, d3]", d23},
       {"gamma[nu, d3, d4]", {"nu", "d3", "d4"}},
       {"I c slash[l1, d4, d1] + b delta[d4, d1]", d41},
       {"transProj[p, mu, nu]", {"mu", "nu"}}},
      // gamma5 and sigma
      {{"sigma[mu, nu, d1, x] gamma5[x, d2]", {"mu", "nu", "d1", "d2"}},
       {"sigma[mu, nu, d2, d1] + vec[p, mu] vec[l1, nu] gamma5[d2, d1]", {"mu", "nu", "d2", "d1"}}},
      {{"sigma[mu, nu, d1, d2] vec[p, nu] + a gamma[mu, d1, d2]", {"mu", "d1", "d2"}},
       {"slash[l1, d2, d3] + b delta[d2, d3]", d23},
       {"sigma[x, y, d3, d4] vec[q, x] vec[l1, y] + gamma5[d3, d4]", {"d3", "d4"}},
       {"gamma[mu, d4, d1]", {"mu", "d4", "d1"}}},
      // Two loops, connected by Lorentz indices
      {{"gamma[mu, d1, d2]", {"mu", "d1", "d2"}},
       {"slash[p, d2, d1] + a delta[d2, d1]", {"d2", "d1"}},
       {"gamma[mu, d3, d4]", {"mu", "d3", "d4"}},
       {"slash[l1, d4, d3]", {"d4", "d3"}}},
      // Traces of the unit matrix
      {{"delta[d1, d2]", d12}, {"delta[d2, d1]", {"d2", "d1"}}},
      {{"delta[d1, d2] + slash[p, d1, d2]", d12},
       {"delta[d2, d1] + slash[q, d2, d1]", {"d2", "d1"}},
       {"delta[d3, d4]", {"d3", "d4"}},
       {"a delta[d4, d3]", {"d4", "d3"}}},
      // Sums with several slots, in two loops and in one
      {{vertex, all}, line("l1", "d2", "d1"), line("q", "d4", "d3")},
      {{vertex, all}, line("l1", "d2", "d3"), line("q", "d4", "d1")},
  });
}

TEST_CASE("eps with NumTracer", "[trace][numtracer_traces]")
{
  const std::vector<Factors> products{
      {{"eps[mu, nu, rho, sig]", four}, {"eps[nu, mu, rho, sig]", four}},
      {{"eps[mu, nu, rho, sig] vec[p, rho] vec[l1, sig]", {"mu", "nu"}},
       {"eps[mu, nu, x, y] vec[q, x] vec[p, y] + a vec[p, mu] vec[q, nu]", {"mu", "nu"}}},
      // One gamma5: its sign is that of eps
      {{"eps[mu, nu, rho, sig]", four},
       {"gamma5[d1, x] gamma[mu, x, y] gamma[nu, y, d2]", {"mu", "nu", "d1", "d2"}},
       {"gamma[rho, d2, x] gamma[sig, x, d1]", {"rho", "sig", "d1", "d2"}}},
      // Two loops with one gamma5 each
      {{"gamma5[d1, x] gamma[mu, x, y] gamma[nu, y, d2]", {"mu", "nu", "d1", "d2"}},
       {"slash[p, d2, x] slash[l1, x, d1]", {"d2", "d1"}},
       {"gamma5[d3, x] gamma[mu, x, y] gamma[nu, y, d4]", {"mu", "nu", "d3", "d4"}},
       {"slash[p, d4, x] slash[l1, x, d3]", {"d4", "d3"}}},
      // No function of scalar products, but one of the components
      {{"eps[mu, nu, 0, x] vec[p, x]", {"mu", "nu"}}, {"vec[l1, mu] vec[q, nu]", {"mu", "nu"}}},
      {{"gamma5[d1, x] slash[p, x, y] slash[l1, y, d2]", {"d1", "d2"}},
       {"slash[q, d2, x] gamma[0, x, d1]", {"d2", "d1"}}}};
  traced_in_all(products);
}

TEST_CASE("Charge conjugation with NumTracer", "[trace][numtracer_traces]")
{
  const auto C_loop = [](const std::string &first, const std::string &second) {
    return Factors{
        {"gamma[mu, d1, d2]", {"mu", "d1", "d2"}},
        {first, {"d2", "d3"}},
        {"I slash[l1, d4, d3] + a gamma5[d4, d3] + b gamma[mu, x, d3] gamma5[d4, x] vec[p, mu]", {"d3", "d4"}},
        {second, {"d4", "d1"}},
        {"vec[q, mu]", {"mu"}}};
  };
  traced_in_all({C_loop("C[d2, d3]", "C[d4, d1]"),
                 C_loop("C[d3, d2]", "C[d1, d4]"),
                 C_loop("slash[p, d2, x] C[x, y] gamma5[d3, y] + c C[d2, d3]", "gamma5[y, d4] C[y, d1]"),
                 {{"C[d1, d2]", {"d1", "d2"}}, {"C[d2, d1]", {"d2", "d1"}}},
                 // sigma between two C
                 {{"C[d1, d2]", {"d1", "d2"}},
                  {"sigma[mu, nu, d3, d2]", {"mu", "nu", "d2", "d3"}},
                  {"C[d3, d4]", {"d3", "d4"}},
                  {"sigma[mu, nu, d4, d1]", {"mu", "nu", "d4", "d1"}}}});
  REQUIRE_THROWS_WITH(traced({{{"C[d1, d2]", {"d1", "d2"}}, {"slash[p, d2, d1]", {"d2", "d1"}}}}),
                      ContainsSubstring("odd number of charge conjugations"));
}

TEST_CASE("Traces with a heat bath with NumTracer", "[trace][numtracer_traces]")
{
  traced_in_all(
      {{{"transProjMagnetic[l1, mu, nu] + a transProjElectric[l1, mu, nu]", {"mu", "nu"}},
        {"transProjMagnetic[p - l1, mu, nu] + b transProjElectric[p - l1, mu, nu]", {"mu", "nu"}}},
       {{"vec[p, 0] vec[l1, mu] + delta[mu, 0]", {"mu"}}, {"vecs[q, mu] + vec[p, mu]", {"mu"}}},
       {{"transProj[p, 0, mu]", {"mu"}}, {"vec[l1, mu] sps[p, l1 - q]", {"mu"}}},
       {{"gamma[0, d1, d2] (a vec[l1, 0] + b)", {"d1", "d2"}}, {"slashs[p, d2, d1] + slash[l1, d2, d1]", {"d2", "d1"}}},
       {{"gamma5[d1, x] slashs[p, x, y] slash[l1, y, z] gamma[0, z, u] gamma[mu, u, d2]", {"mu", "d1", "d2"}},
        {"delta[d2, d1]", {"d2", "d1"}},
        {"eps[mu, 0, x, y] vec[p, x] vec[l1, y]", {"mu"}}}});
}

TEST_CASE("Traces that depend on a sum of variables", "[trace][numtracer_traces]")
{
  // A closed loop of four massive fermions whose momenta have the same component 0, to which `shift` is added
  const auto loop = [](const std::string &shift, const std::string &factor = "1") {
    Factors product{{"transProj[p, mu, nu] transProj[q, rho, sig]", four}};
    const std::vector<std::string> momenta{"l1", "l1 + p", "l1 + p + q", "l1 - q"};
    for (std::size_t i = 0; i < 4; ++i) {
      const std::string d = "d" + std::to_string(2 * i), x = "d" + std::to_string(2 * i + 1),
                        next = "d" + std::to_string((2 * i + 2) % 8);
      product.push_back({factor + " (slash[" + momenta[i] + ", " + d + ", " + x + "] + " + shift + " gamma[0, " + d +
                             ", " + x + "] + b delta[" + d + ", " + x + "])",
                         {d, x}});
      product.push_back({"gamma[" + four[i] + ", " + x + ", " + next + "]", {four[i], x, next}});
    }
    return product;
  };
  TestFrame frame{{{"w", 0.7}, {"P", 1.2}, {"L", 0.8}, {"cos1", 0.3}, {"T", 0.4}},
                  {{"p", {"0", "P", "0", "0"}},
                   {"q", {"0", "P/2", "2 P", "0"}},
                   {"l1", {"w", "L cos1", "L Sqrt[1 - cos1^2]", "0"}}}};
  const std::size_t one_variable = arithmetic(traced({loop("0")}, frame));
  frame.momenta["l1"][0] = "w + 2 Pi T";
  CHECK(arithmetic(traced({loop("0")}, frame)) <= one_variable + 2);
  CHECK(arithmetic(traced({loop("(a - c/3)")}, frame)) <= one_variable + 6);
  // The real and the imaginary part share the factors of the powers of a complex sum
  CHECK(arithmetic(traced({loop("I a")}, frame)) <= 3 * one_variable / 2);
  CHECK(arithmetic(traced({loop("(1 + I/3) a")}, frame)) <= 3 * one_variable / 2);
  // Terms with different factors can have different sums
  CHECK(arithmetic(traced({loop("a", "c"), loop("I a")}, frame, {1, 1})) <= 3 * one_variable);
  // Not a function of the sum alone
  frame.momenta["q"][0] = "w";
  traced({loop("0"), loop("a"), loop("I a")}, frame);
}

TEST_CASE("Long traces as products of matrices", "[trace][numtracer_traces]")
{
  // A closed loop of four fermions, each with its own dressings
  const auto loop = [](const std::string &factor) {
    Factors product{{"transProj[p, mu, nu] delta[rho, sig]", four}};
    const std::vector<std::string> momenta{"l1", "l1 + p", "l1 + q", "l1"}, indices{"d0", "d1", "d2", "d3", "d0"};
    for (std::size_t i = 0; i < 4; ++i) {
      const std::string &d = indices[i], &next = indices[i + 1], x = "d" + std::to_string(i + 4),
                        power = "^" + std::to_string(i + 1);
      product.push_back({"slash[" + momenta[i] + ", " + d + ", " + x + "] + a" + power + " delta[" + d + ", " + x +
                             "] + b" + power + " gamma[0, " + d + ", " + x + "]",
                         {d, x}});
      const std::string f = i == 0 ? factor : "";
      product.push_back({f + "gamma[" + four[i] + ", " + x + ", " + next + "] + " + f + "c" + power + " vec[" +
                             momenta[i] + ", " + four[i] + "] delta[" + x + ", " + next + "]",
                         {four[i], x, next}});
    }
    return product;
  };
  for (const std::string factor : {"", "I "}) {
    INFO("factor " << factor);
    const FunKit::TracedKernel kernel = traced({loop(factor), {{"vec[p, mu]", {"mu"}}, {"vec[q, mu]", {"mu"}}}});
    CHECK(kernel.traces.size() == 2);
    CHECK(kernel.traces[0].matrix_products);
    CHECK(arithmetic(kernel) < 8'000); // more than 20'000 if multiplied out
  }
}

TEST_CASE("The components of a frame", "[trace][numtracer_traces]")
{
  const Factors product{{"transProj[l1, mu, nu]", {"mu", "nu"}}, {"vec[p, mu] vec[q, nu]", {"mu", "nu"}}};
  TestFrame frame = angles;
  // Sums, quotients and roots of variables
  frame.variables.push_back({"T", 0.4});
  frame.momenta["l1"] = {"2 Pi T + L", "(L + P)^2/Sqrt[L]", "Exp[T] cos1/(1 + L)", "(L - T) (L + T)"};
  traced({product}, frame);

  // l1 = 0
  frame.momenta["l1"] = {"0", "0", "0", "0"};
  REQUIRE_THROWS_WITH(traced({product}, frame), ContainsSubstring("l1") && ContainsSubstring("'test'"));
}

TEST_CASE("What NumTracer cannot trace, and nothing to trace", "[trace][numtracer_traces]")
{
  REQUIRE(traced({}).traces.empty());
  REQUIRE_THROWS_WITH(traced({{{"f[A1, A2, A3]", {"A1", "A2", "A3"}}, {"f[A1, A2, A3]", {"A1", "A2", "A3"}}}}),
                      ContainsSubstring("still has group tensors"));

  const auto trace = [](const std::string &spacetime, const std::vector<std::string> &momenta) {
    const auto theory =
        std::get<0>(FunKit::parse(write_tmp("funkit_numtracer_traces_test.toml",
                                            "equation = [ { name = \"E\", terms = [ ] } ]\n" + spacetime)))
            .theory;
    FunKit::TracedKernel kernel;
    kernel.scalars = theory->pool;
    FunKit::Frame frame{"empty", {}, {}};
    ClosedTerm one;
    one.coefficient = kernel.scalars.number(1);
    TensorSum sum;
    sum.momenta = momenta;
    sum.terms.push_back({kernel.scalars.number(3), {}, {}, {}});
    one.lorentz_dirac.push_back(sum);
    trace_with_numtracer(std::vector<std::vector<ClosedTerm>>{{one}}, *theory, frame, {}, {}, kernel);
    kernel.outputs.push_back({"trace", {{one.coefficient, 0}}});
    return evaluate(kernel, {})[0];
  };
  REQUIRE(trace("", {}) == 3.);
  REQUIRE_THROWS_WITH(trace("", {"l1"}), ContainsSubstring("the frame 'empty' has no momentum 'l1'"));
  REQUIRE_THROWS_WITH(trace("[spacetime]\ndimension = 3\n", {}), ContainsSubstring("four dimensions"));
}
