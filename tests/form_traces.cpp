#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <algorithm>
#include <cmath>
#include <set>
#include <string>
#include <vector>

#include "explicit_values.hpp"
#include "form.hpp"
#include "trace/form_traces.hpp"

using Catch::Matchers::ContainsSubstring;

namespace
{
  using Factors = std::vector<std::pair<std::string, std::vector<std::string>>>; // text, free labels

  // The kernel with one output per product
  FunKit::TracedKernel traced(Fixture &f, const std::vector<Factors> &products)
  {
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
    trace_with_form(terms, *f.setup.theory, form(), kernel);
    REQUIRE(kernel.traces.size() == terms.size());
    for (FunKit::PosIdx t = 0; t < terms.size(); ++t)
      kernel.outputs.push_back({"trace", {{terms[t].coefficient, t}}});

    const std::vector<Complex> values = evaluate(kernel, f.point());
    for (std::size_t t = 0; t < terms.size(); ++t) {
      const Complex expected = f.value({terms[t]});
      INFO(f.text({terms[t]}) << "\nis " << expected << ", but FORM gives " << values[t]);
      CHECK(std::abs(values[t] - expected) < 1e-10 * (1 + std::abs(expected)));
    }
    return kernel;
  }

  std::set<std::string> inputs(const FunKit::TracedKernel &kernel)
  {
    std::set<std::string> names;
    for (const FunKit::ScalarId input : kernel.inputs)
      names.insert(kernel.scalars.to_text(input));
    return names;
  }
  using Names = std::set<std::string>;
} // namespace

TEST_CASE("Lorentz traces", "[trace][form_traces]")
{
  Fixture f;
  const auto kernel = traced(
      f,
      {{{"vec[p, mu] + a vec[l1, mu]", {"mu"}}, {"vec[p, mu]/2 - vec[l1 - 2 p, mu]", {"mu"}}},
       {{"transProj[l1, mu, nu]", {"mu", "nu"}}, {"transProj[p - l1, mu, nu]", {"mu", "nu"}}},
       {{"delta[mu, nu] vec[p, rho] vec[q, rho]", {"mu", "nu"}}, {"delta[mu, nu]", {"mu", "nu"}}},
       {{"longProj[p, mu, nu] + b transProj[p, l1, mu, nu]", {"mu", "nu"}}, {"vec[q, mu] vec[l1, nu]", {"mu", "nu"}}}});
  REQUIRE(inputs(kernel) == Names{"a", "b", "sp[l1, l1]", "sp[p, l1]", "sp[p, p]", "sp[q, l1]", "sp[p, q]",
                                  "1/sp[l1, l1]", "1/sp[p, p]", "1/sp[p, l1]", "1/sp[p - l1, p - l1]"});
  // Each trace is its own list, on the same inputs
  REQUIRE(kernel.traces[0].operations.size() < 15);
}

TEST_CASE("Scalars inside a trace", "[trace][form_traces]")
{
  Fixture f;
  const auto kernel =
      traced(f, {{{"(Z[pabs[p]] + a)/(b - c) vec[p, mu] + I Sqrt[b] sp[l1, l1] vec[l1, mu]/sp[p, p]", {"mu"}},
                  {"3/2 (Z[pabs[p]] + a) vec[p, mu] + Z[2]^2 sp[p, l1 - p]^2 vec[q, mu]", {"mu"}}}});
  // Sums and roots are kept together; the scalar products are written out, with p^2/p^2 = 1
  const Names names = inputs(kernel);
  REQUIRE(names.contains("a + Z[sp[p, p]^(1/2)]"));
  REQUIRE(names.contains("b^(1/2)"));
  REQUIRE(names.contains("Z[2]"));
  REQUIRE_FALSE(names.contains("a"));
  REQUIRE(kernel.traces[0].real);
  REQUIRE(kernel.traces[0].imaginary);
}

TEST_CASE("Squares cancel against their inverses", "[trace][form_traces]")
{
  Fixture f;
  const auto kernel = traced(f, {{{"transProj[l1, mu, nu]", {"mu", "nu"}}, {"transProj[l1, nu, mu]", {"mu", "nu"}}},
                                 {{"transProj[l1, mu, nu]", {"mu", "nu"}}, {"vec[l1, mu] vec[p, nu]", {"mu", "nu"}}}});
  REQUIRE(kernel.inputs.empty());
  REQUIRE(kernel.traces[0].operations.size() == 1); // 3
  REQUIRE_FALSE(kernel.traces[1].real);
}

TEST_CASE("Dirac traces", "[trace][form_traces]")
{
  Fixture f;
  const std::vector<std::string> d12{"d1", "d2"}, d23{"d2", "d3"}, d34{"d3", "d4"}, d41{"d4", "d1"};
  traced(f, {
                // A quark loop
                {{"gamma[mu, d1, d2]", {"mu", "d1", "d2"}},
                 {"I a slash[p - l1, d2, d3] + b delta[d2, d3]", d23},
                 {"gamma[nu, d3, d4]", {"nu", "d3", "d4"}},
                 {"I c slash[l1, d4, d1] + b delta[d4, d1]", d41},
                 {"transProj[p, mu, nu]", {"mu", "nu"}}},
                // gamma5 and sigma
                {{"sigma[mu, nu, d1, x] gamma5[x, d2]", {"mu", "nu", "d1", "d2"}},
                 {"sigma[mu, nu, d2, d1] + vec[p, mu] vec[l1, nu] gamma5[d2, d1]", {"mu", "nu", "d2", "d1"}}},
                // Two loops, connected by Lorentz indices
                {{"gamma[mu, d1, d2]", {"mu", "d1", "d2"}},
                 {"slash[p, d2, d1] + a delta[d2, d1]", {"d2", "d1"}},
                 {"gamma[mu, d3, d4]", {"mu", "d3", "d4"}},
                 {"slash[l1, d4, d3]", {"d4", "d3"}}},
                {{"delta[d1, d2]", d12}, {"delta[d2, d1]", {"d2", "d1"}}},
            });
}

TEST_CASE("Sums with several slots", "[trace][form_traces]")
{
  Fixture f;
  const std::vector<std::string> all{"d1", "d2", "d3", "d4"};
  const std::string vertex = "2 gamma[mu, d1, d2] gamma[mu, d3, d4] - 3 a gamma5[d1, d2] gamma5[d3, d4] + "
                             "delta[d1, d2] slash[p, d3, d4]";
  const auto line = [](const std::string &p, const std::string &in, const std::string &out) {
    return std::pair{"slash[" + p + ", " + in + ", " + out + "] + b gamma5[" + in + ", " + out + "] + delta[" + in +
                         ", " + out + "]",
                     std::vector{in, out}};
  };
  const auto kernel = traced(f, {
                                    {{vertex, all}, line("l1", "d2", "d1"), line("q", "d4", "d3")}, // two loops
                                    {{vertex, all}, line("l1", "d2", "d3"), line("q", "d4", "d1")}, // one loop
                                });
  REQUIRE(kernel.traces.size() == 2);
  // Two vertices
  traced(f, {{{vertex, all},
              line("l1", "d2", "d5"),
              line("q", "d4", "d7"),
              {"gamma[nu, d5, d6] gamma[nu, d7, d8] + c gamma5[d5, d6] gamma5[d7, d8]", {"d5", "d6", "d7", "d8"}},
              {"delta[d6, d1]", {"d6", "d1"}},
              {"slash[p, d8, d3]", {"d8", "d3"}}}});
}

TEST_CASE("eps", "[trace][form_traces]")
{
  Fixture f;
  const std::vector<std::string> four{"mu", "nu", "rho", "sig"};
  const auto kernel = traced(f, {{{"eps[mu, nu, rho, sig]", four}, {"eps[nu, mu, rho, sig]", four}},
                                 {{"eps[mu, nu, rho, sig] vec[p, rho] vec[l1, sig]", {"mu", "nu"}},
                                  {"eps[mu, nu, x, y] vec[q, x] vec[p, y] + a vec[p, mu] vec[q, nu]", {"mu", "nu"}}},
                                 // One gamma5
                                 {{"eps[mu, nu, rho, sig]", four},
                                  {"gamma5[d1, x] gamma[mu, x, y] gamma[nu, y, d2]", {"mu", "nu", "d1", "d2"}},
                                  {"gamma[rho, d2, x] gamma[sig, x, d1]", {"rho", "sig", "d1", "d2"}}},
                                 // Two loops with one gamma5 each
                                 {{"gamma5[d1, x] gamma[mu, x, y] gamma[nu, y, d2]", {"mu", "nu", "d1", "d2"}},
                                  {"slash[p, d2, x] slash[l1, x, d1]", {"d2", "d1"}},
                                  {"gamma5[d3, x] gamma[mu, x, y] gamma[nu, y, d4]", {"mu", "nu", "d3", "d4"}},
                                  {"slash[p, d4, x] slash[l1, x, d3]", {"d4", "d3"}}}});
  REQUIRE_FALSE(kernel.traces[0].imaginary);
}

TEST_CASE("Charge conjugation", "[trace][form_traces]")
{
  Fixture f;
  const auto C_loop = [](const std::string &first, const std::string &second) {
    return Factors{
        {"gamma[mu, d1, d2]", {"mu", "d1", "d2"}},
        {first, {"d2", "d3"}},
        {"I slash[l1, d4, d3] + a gamma5[d4, d3] + b gamma[mu, x, d3] gamma5[d4, x] vec[p, mu]", {"d3", "d4"}},
        {second, {"d4", "d1"}},
        {"vec[q, mu]", {"mu"}}};
  };
  traced(f, {C_loop("C[d2, d3]", "C[d4, d1]"),
             C_loop("C[d3, d2]", "C[d4, d1]"),
             C_loop("C[d3, d2]", "C[d1, d4]"),
             C_loop("slash[p, d2, x] C[x, y] gamma5[d3, y] + c C[d2, d3]", "gamma5[y, d4] C[y, d1]"),
             {{"C[d1, d2]", {"d1", "d2"}}, {"C[d2, d1]", {"d2", "d1"}}}});

  REQUIRE_THROWS_WITH(traced(f, {{
                                    {"C[d1, d2]", {"d1", "d2"}},
                                    {"slash[p, d2, d1]", {"d2", "d1"}},
                                }}),
                      ContainsSubstring("odd number of charge conjugations"));
  REQUIRE_THROWS_WITH(traced(f, {{{"C[d1, d2] + delta[d1, d2]", {"d1", "d2"}}, {"C[d2, d1]", {"d2", "d1"}}}}),
                      ContainsSubstring("Only some terms"));
  REQUIRE_THROWS_WITH(
      traced(f, {{
                     {"slash[p, d1, d2]", {"d1", "d2"}},
                     {"slash[p, d1, d2]", {"d1", "d2"}},
                 },
                 {{"gamma[mu, d1, d2] vec[p, mu]", {"d1", "d2"}}, {"gamma5[d2, x] slash[l1, d1, x]", {"d1", "d2"}}}}),
      ContainsSubstring("transposed matrix"));
}

TEST_CASE("Traces with a heat bath", "[trace][form_traces]")
{
  Fixture f;
  const auto kernel = traced(
      f,
      {{{"transProjMagnetic[l1, mu, nu] + a transProjElectric[l1, mu, nu]", {"mu", "nu"}},
        {"transProjMagnetic[p - l1, mu, nu] + b transProjElectric[p - l1, mu, nu]", {"mu", "nu"}}},
       {{"vec[p, 0] vec[l1, mu] + delta[mu, 0]", {"mu"}}, {"vecs[q, mu] + vec[p, mu]", {"mu"}}},
       {{"transProj[p, 0, mu]", {"mu"}}, {"vec[l1, mu] sps[p, l1 - q]", {"mu"}}},
       {{"gamma[0, d1, d2] (a vec[l1, 0] + b)", {"d1", "d2"}}, {"slashs[p, d2, d1] + slash[l1, d2, d1]", {"d2", "d1"}}},
       {{"gamma5[d1, x] slashs[p, x, y] slash[l1, y, z] gamma[0, z, u] gamma[mu, u, d2]", {"mu", "d1", "d2"}},
        {"delta[d2, d1]", {"d2", "d1"}},
        {"eps[mu, 0, x, y] vec[p, x] vec[l1, y]", {"mu"}}}});
  const Names names = inputs(kernel);
  REQUIRE(names.contains("vec[p, 0]"));
  REQUIRE(names.contains("sps[p, l1]"));

  // The projectors are orthogonal and add up to the transverse one
  const auto constant =
      traced(f, {{{"transProjMagnetic[l1, mu, nu]", {"mu", "nu"}}, {"transProjElectric[l1, mu, nu]", {"mu", "nu"}}},
                 {{"transProjMagnetic[l1, mu, nu]", {"mu", "nu"}}, {"transProj[l1, mu, nu]", {"mu", "nu"}}}});
  REQUIRE_FALSE(constant.traces[0].real);
  REQUIRE(constant.traces[1].operations.size() == 1); // 2
}

TEST_CASE("Traces in other dimensions", "[trace][form_traces]")
{
  const auto theory = [](const std::string &spacetime) {
    return std::get<0>(
               FunKit::parse(write_tmp("funkit_form_traces_test.toml",
                                       "equation = [ { name = \"E\", terms = [ ] } ]\n[spacetime]\n" + spacetime)))
        .theory;
  };
  const auto trace = [&](const std::string &spacetime,
                         const std::vector<std::pair<std::string, std::vector<std::string>>> &factors) {
    const auto t = theory(spacetime);
    FunKit::TracedKernel kernel;
    kernel.scalars = t->pool;
    std::vector<TensorSum> sums;
    for (const auto &[text, free] : factors) {
      FunKit::ElaborationContext context{{"p", "l1"}, {}};
      for (const std::string &name : free)
        context.labels.push_back({name, {name[0] == 'd' ? IndexSpace::Dirac : IndexSpace::Lorentz}});
      sums.push_back(FunKit::Elaborator(*t, std::move(context), kernel.scalars).tensor(FunKit::parse_expr(text)));
    }
    trace_with_form(FunKit::close(sums, *t, kernel.scalars), *t, form(), kernel);
    REQUIRE(kernel.traces.size() == 1);
    kernel.outputs.push_back({"trace", {{kernel.scalars.number(1), 0}}});
    return evaluate(kernel, {{{"d", 3.5}, {"s", 6.}}, {}, {{"p", {1, 2, 0}}, {"l1", {3, -1, 4}}}})[0].real();
  };
  const Factors projectors{{"transProj[p, mu, nu]", {"mu", "nu"}}, {"transProj[p, mu, nu]", {"mu", "nu"}}};
  const Factors loop{{"gamma[mu, d1, d2]", {"mu", "d1", "d2"}},
                     {"slash[p, d2, x] gamma[mu, x, y] slash[l1, y, d1]", {"mu", "d2", "d1"}}};
  REQUIRE(std::abs(trace("dimension = \"d\"", projectors) - 2.5) < 1e-14);
  REQUIRE(std::abs(trace("dimension = 3", projectors) - 2) < 1e-14);
  // gamma[mu] slash[p] gamma[mu] = (2 - d) slash[p]
  REQUIRE(std::abs(trace("dimension = \"d\"\ndirac = { dimension = \"s\" }", loop) - 6 * (2 - 3.5)) < 1e-13);
  REQUIRE(std::abs(trace("dimension = 3\ndirac = { dimension = 4 }", loop) - 4 * (2 - 3)) < 1e-13);

  REQUIRE_THROWS_WITH(trace("dimension = 3\ndirac = { dimension = 2 }", loop),
                      ContainsSubstring("3 gamma matrices have a trace"));
  REQUIRE_THROWS_WITH(trace("dimension = \"d\"", {{"gamma5[d1, d2]", {"d1", "d2"}}, {"gamma5[d2, d1]", {"d2", "d1"}}}),
                      ContainsSubstring("only in four dimensions"));
}

TEST_CASE("Traces that are not possible, and none", "[trace][form_traces]")
{
  Fixture f;
  const auto kernel = traced(f, {});
  REQUIRE(kernel.traces.empty());
  FunKit::TracedKernel one;
  one.scalars = f.setup.theory->pool;
  ClosedTerm number;
  number.coefficient = one.scalars.number(1);
  trace_with_form(std::vector{number}, *f.setup.theory, form(), one);
  one.outputs.push_back({"trace", {{number.coefficient, 0}}});
  REQUIRE(evaluate(one, {})[0] == 1.);

  REQUIRE_THROWS_WITH(traced(f, {{{"f[A1, A2, A3]", {"A1", "A2", "A3"}}, {"f[A1, A2, A3]", {"A1", "A2", "A3"}}}}),
                      ContainsSubstring("still has group tensors"));
  REQUIRE_THROWS_WITH(
      traced(f, {{{"eps[mu, nu, 0, x] vec[p, x]", {"mu", "nu"}}, {"vec[l1, mu] vec[q, nu]", {"mu", "nu"}}}}),
      ContainsSubstring("no function of their scalar products"));
}
