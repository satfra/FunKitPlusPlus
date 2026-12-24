#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <map>
#include <span>
#include <string>
#include <vector>

#include "explicit_values.hpp"
#include "form.hpp"
#include "rules/equation.hpp"
#include "trace/close_diagram.hpp"
#include "trace/projection.hpp"

TEST_CASE("Equal terms are added up", "[trace][simplify_terms]")
{
  Fixture f;
  const TensorSum ends = f.sum("a vec[q, mu] vec[l1, nu] + b vec[l1, mu] vec[q, nu]", {"mu", "nu"});
  // The symmetrised gluon propagator basis: signs of momenta and order of indices
  REQUIRE(f.simplified({f.sum("transProj[p, mu, nu]/2 + transProj[-p, nu, mu]/2", {"mu", "nu"}), ends}) ==
          "1 | Lorentz, Dirac: (transProj[p, mu, nu]) (a vec[q, mu] vec[l1, nu] + b vec[l1, mu] vec[q, nu])");
  // Factors of momenta, order of tensors, names of dummies
  REQUIRE(f.simplified(
              {f.sum("vec[p, mu] vec[l1 - p, nu] + vec[2 p - 2 l1, nu] vec[-p, mu] + "
                     "a vec[p, mu] vec[p, nu] vec[l1, x] vec[p, x] + a vec[l1, y] vec[p, nu] vec[p, y] vec[p, mu]",
                     {"mu", "nu"}),
               ends}) == "1 | Lorentz, Dirac: (-(3 vec[p, mu] vec[p - l1, nu]) + 2 a vec[p, mu] vec[p, nu] vec[l1, x] "
                         "vec[p, x]) (a vec[q, mu] vec[l1, nu] + b vec[l1, mu] vec[q, nu])");
  // Terms that cancel
  REQUIRE(f.simplified({f.sum("delta[mu, nu] - delta[nu, mu]", {"mu", "nu"}), ends}) == "0");
}

TEST_CASE("Projectors on a line are merged", "[trace][simplify_terms]")
{
  Fixture f;
  const TensorSum ends = f.sum("vec[l1, mu] vec[l1, nu]", {"mu", "nu"});
  // Propagator, regulator, propagator
  REQUIRE(f.simplified({f.sum("a transProj[p, mu, x]", {"mu", "x"}), f.sum("b transProj[-p, y, x]", {"x", "y"}),
                        f.sum("a transProj[p, y, nu]", {"y", "nu"}), ends}) ==
          "a^2 b | Lorentz, Dirac: (transProj[p, mu, nu]) (vec[l1, mu] vec[l1, nu])");
  // Sums of the two projectors stay as short as they are
  REQUIRE(f.simplified({f.sum("a transProj[p, mu, x] + b longProj[p, mu, x]", {"mu", "x"}),
                        f.sum("b transProj[p, x, nu] + c longProj[p, x, nu]", {"x", "nu"}), ends}) ==
          "b | Lorentz, Dirac: (a transProj[p, mu, nu] + c longProj[p, mu, nu]) (vec[l1, mu] vec[l1, nu])");
  REQUIRE(f.simplified({f.sum("transProj[p, mu, x]", {"mu", "x"}), f.sum("longProj[p, x, nu]", {"x", "nu"}), ends}) ==
          "0");
  // Another momentum: nothing to merge
  REQUIRE(f.simplified({f.sum("transProj[p, mu, x]", {"mu", "x"}), f.sum("transProj[l1, x, mu]", {"x", "mu"})}) ==
          "1 | Lorentz, Dirac: (transProj[p, mu, x]) (transProj[l1, x, mu])");
}

TEST_CASE("Products of all projectors have the right value", "[trace][simplify_terms]")
{
  Fixture f;
  const std::vector<std::string> kinds{"transProj[p, ", "longProj[p, ", "transProjMagnetic[p, ",
                                       "transProjElectric[p, ", "delta["};
  const TensorSum ends = f.sum("vec[l1, mu] vec[l1, nu] + vec[p, mu] vec[l1, nu]", {"mu", "nu"});
  int zero = 0;
  for (const std::string &a : kinds)
    for (const std::string &b : kinds) {
      // As two sums, and in one term; simplified() compares the values
      const std::string joined =
          f.simplified({f.sum(a + "mu, x]", {"mu", "x"}), f.sum(b + "x, nu]", {"x", "nu"}), ends});
      REQUIRE(f.simplified({f.sum(a + "mu, x] " + b + "x, nu]", {"mu", "nu"}), ends}) == joined);
      zero += joined == "0";
      if (joined != "0") REQUIRE(std::ranges::count(joined, '(') <= 2);
    }
  // Longitudinal with the three others, and magnetic with electric, both ways round
  REQUIRE(zero == 8);
}

TEST_CASE("A vertex absorbs a projector it has on that leg", "[trace][simplify_terms]")
{
  Fixture f;
  const TensorSum line = f.sum("transProj[p, mu, nu]", {"mu", "nu"});
  const TensorSum rest = f.sum("vec[l1, mu]", {"mu"});
  REQUIRE(f.simplified({line,
                        f.sum("a transProj[p, nu, x] vec[l1, x] + b transProj[p, nu, x] vec[l1, x] sp[p, l1]", {"nu"}),
                        rest}) == "a + b sp[p, l1] | Lorentz, Dirac: (transProj[p, mu, x] vec[l1, x]) (vec[l1, mu])");
  // A term has no projector: the line keeps its own, and that of the other term is spare
  REQUIRE(f.simplified({line, f.sum("a transProj[p, nu, x] vec[l1, x] + b vec[l1, nu]", {"nu"}), rest}) ==
          "a + b | Lorentz, Dirac: (transProj[p, mu, nu]) (vec[l1, nu]) (vec[l1, mu])");
  // The transverse projector is the sum of the other two: it is spare, and the sum stays as it is
  REQUIRE(f.simplified({f.sum("a transProjMagnetic[p, mu, nu] + b transProjElectric[p, mu, nu]", {"mu", "nu"}),
                        f.sum("transProj[p, nu, x] vec[l1, x]", {"nu"}), rest}) ==
          "1 | Lorentz, Dirac: (a transProjMagnetic[p, mu, nu] + b transProjElectric[p, mu, nu]) "
          "(vec[l1, nu]) (vec[l1, mu])");
  // Both ends on one vertex
  REQUIRE(f.simplified({line, f.sum("transProj[p, mu, x] transProj[p, nu, x] + a transProj[p, mu, nu]",
                                    {"mu", "nu"})}) == "1 + a | Lorentz, Dirac: (transProj[p, nu, nu])");
  REQUIRE(f.simplified({line, f.sum("vec[l1, mu] transProj[p, nu, x] vec[l1, x]", {"mu", "nu"})}) ==
          "1 | Lorentz, Dirac: (vec[l1, mu] transProj[p, mu, x] vec[l1, x])");
}

TEST_CASE("Lorentz deltas are contracted", "[trace][simplify_terms]")
{
  Fixture f;
  REQUIRE(f.simplified({f.sum("a delta[mu, nu]", {"mu", "nu"}), f.sum("vec[p, mu] + b vec[l1, mu]", {"mu"}),
                        f.sum("vec[l1, nu]", {"nu"})}) ==
          "a | Lorentz, Dirac: (vec[p, nu] + b vec[l1, nu]) (vec[l1, nu])");
  REQUIRE(f.simplified({f.sum("delta[mu, x] vec[p, x] delta[nu, y] vec[p, y]", {"mu", "nu"}),
                        f.sum("vec[l1, mu] vec[p, nu]", {"mu", "nu"})}) ==
          "1 | Lorentz, Dirac: (vec[p, mu] vec[p, nu]) (vec[l1, mu] vec[p, nu])");
}

TEST_CASE("Tensors that are no projectors between two indices stay", "[trace][simplify_terms]")
{
  Fixture f;
  const auto unchanged = [&](const std::vector<TensorSum> &factors) {
    auto terms = f.close(factors);
    const std::string before = f.text(terms);
    FunKit::simplify(terms, *f.setup.theory, f.pool);
    return f.text(terms) == before;
  };
  // transProj with two momenta is neither symmetric nor equal to its square's transpose
  REQUIRE(unchanged({f.sum("transProj[p, l1, mu, x]", {"mu", "x"}), f.sum("transProj[p, l1, nu, x]", {"nu", "x"}),
                     f.sum("vec[p, mu] vec[p, nu]", {"mu", "nu"})}));
  // Components, and identities of Dirac indices
  REQUIRE(unchanged({f.sum("transProj[p, 0, mu]", {"mu"}), f.sum("transProj[p, mu, 0]", {"mu"})}));
  REQUIRE(unchanged({f.sum("delta[d1, d2]", {"d1", "d2"}), f.sum("gamma[mu, d2, d1] vec[p, mu]", {"d1", "d2"})}));
}

TEST_CASE("Scalar factors common to a sum are taken out", "[trace][simplify_terms]")
{
  Fixture f;
  const TensorSum rest = f.sum("vec[l1, mu]", {"mu"});
  REQUIRE(f.simplified({f.sum("2 a^2 c vec[p, mu] - a^2 b sp[p, p] c vec[l1, mu]", {"mu"}), rest}) ==
          "a^2 c | Lorentz, Dirac: (2 vec[p, mu] - b sp[p, p] vec[l1, mu]) (vec[l1, mu])");
  // Also a sum, but not different powers of a scalar
  REQUIRE(f.simplified({f.sum("a (b + c) vec[p, mu] + a^2 (b + c) vec[l1, mu]", {"mu"}), rest}) ==
          "b + c | Lorentz, Dirac: (a vec[p, mu] + a^2 vec[l1, mu]) (vec[l1, mu])");
  // The imaginary unit
  REQUIRE(f.simplified({f.sum("I a slash[p, d1, d2] + I b slash[q, d1, d2]", {"d1", "d2"}),
                        f.sum("slash[l1, d2, d1]", {"d1", "d2"})}) ==
          "I | Lorentz, Dirac: (a slash[p, d1, d2] + b slash[q, d1, d2]) (slash[l1, d2, d1])");
}

TEST_CASE("Factors of a spinor line with one momentum are multiplied", "[trace][simplify_terms]")
{
  Fixture f;
  const std::vector<TensorSum> rest{f.sum("c slash[q, d4, d5] + delta[d4, d5]", {"d4", "d5"}),
                                    f.sum("slash[l1, d5, d1]", {"d1", "d5"})};
  const auto simplified = [&](std::vector<TensorSum> line) {
    line.insert(line.end(), rest.begin(), rest.end());
    return f.simplified(line);
  };
  const std::string end = " (c slash[q, d4, d5] + delta[d4, d5]) (slash[l1, d5, d1])";
  // Propagator, regulator, propagator
  REQUIRE(simplified({f.sum("a slash[p, d1, d2] + b delta[d1, d2]", {"d1", "d2"}),
                      f.sum("c slash[p, d2, d3]", {"d2", "d3"}),
                      f.sum("a slash[p, d3, d4] + b delta[d3, d4]", {"d3", "d4"})}) ==
          "c | Lorentz, Dirac: (2 a b sp[p, p] delta[d1, d4] + (b^2 + a^2 sp[p, p]) slash[p, d1, d4])" + end);
  // The opposite momentum, and labels in another order
  REQUIRE(simplified({f.sum("b delta[d2, d1] - a slash[-p, d1, d2]", {"d2", "d1"}),
                      f.sum("c slash[p, d2, d3]", {"d3", "d2"}),
                      f.sum("a slash[p, d3, d4] + b delta[d3, d4]", {"d3", "d4"})}) ==
          "c | Lorentz, Dirac: (2 a b sp[p, p] delta[d1, d4] + (b^2 + a^2 sp[p, p]) slash[p, d1, d4])" + end);
  // Without a mass, and with identities only: the result is an identity, which joins the next factor
  REQUIRE(simplified({f.sum("slash[p, d1, d2]", {"d1", "d2"}), f.sum("slash[p, d2, d4]", {"d2", "d4"})}) ==
          "sp[p, p] | Lorentz, Dirac: (delta[d1, d5] + c slash[q, d1, d5]) (slash[l1, d5, d1])");
  REQUIRE(simplified({f.sum("a delta[d1, d2]", {"d1", "d2"}), f.sum("b delta[d2, d4]", {"d2", "d4"})}) ==
          "a b | Lorentz, Dirac: (delta[d1, d5] + c slash[q, d1, d5]) (slash[l1, d5, d1])");
  // Another momentum, or one matrix transposed: nothing to multiply
  for (const std::string other : {"slash[l1, d2, d4]", "slash[p, d4, d2]"})
    REQUIRE(simplified({f.sum("a slash[p, d1, d2] + b delta[d1, d2]", {"d1", "d2"}), f.sum(other, {"d2", "d4"})}) ==
            "1 | Lorentz, Dirac: (a slash[p, d1, d2] + b delta[d1, d2]) (" + other + ")" + end);
  // Both transposed is a product again
  REQUIRE(simplified(
              {f.sum("a slash[p, d2, d1] + b delta[d1, d2]", {"d1", "d2"}), f.sum("slash[p, d4, d2]", {"d2", "d4"})}) ==
          "1 | Lorentz, Dirac: (a sp[p, p] delta[d1, d4] + b slash[p, d4, d1])" + end);
}

TEST_CASE("A projector that a neighbour repeats is dropped", "[trace][simplify_terms]")
{
  Fixture f;
  // The two vertices of a quark loop on a transverse gluon: one projector is left
  REQUIRE(f.simplified({f.sum("gamma[x, d1, d2] transProj[p, nu, x]", {"nu", "d1", "d2"}),
                        f.sum("slash[q, d2, d3]", {"d2", "d3"}),
                        f.sum("gamma[x, d3, d4] transProj[p, nu, x]", {"nu", "d3", "d4"}),
                        f.sum("slash[l1, d4, d1]", {"d1", "d4"})}) ==
          "1 | Lorentz, Dirac: (gamma[nu, d1, d2]) (slash[q, d2, d3]) (gamma[x, d3, d4] transProj[p, nu, x]) "
          "(slash[l1, d4, d1])");
  // Per term, also if the neighbour has the narrower projector; the wider one goes
  REQUIRE(f.simplified({f.sum("a transProj[p, mu, x] vec[q, x] + b vec[l1, mu]", {"mu"}),
                        f.sum("transProjMagnetic[p, mu, y] vec[l1, y]", {"mu"})}) ==
          "1 | Lorentz, Dirac: (a vec[q, mu] + b vec[l1, mu]) (transProjMagnetic[p, mu, y] vec[l1, y])");
  // Not if a term of the neighbour has none, or one with another momentum
  for (const std::string other : {"vec[q, mu]", "transProj[q, mu, y] vec[l1, y]"}) {
    const std::string first = "transProj[p, mu, x] vec[q, x]", second = "transProj[p, mu, y] vec[l1, y] + a " + other;
    const std::string text = f.simplified({f.sum(first, {"mu"}), f.sum(second, {"mu"})});
    REQUIRE(text.find("(" + first + ")") != std::string::npos);
  }
}

TEST_CASE("Terms that differ in one vector are combined", "[trace][simplify_terms]")
{
  Fixture f;
  const TensorSum ends = f.sum("vec[l1, mu] vec[q, nu]", {"mu", "nu"});
  REQUIRE(f.simplified(
              {f.sum("a delta[mu, nu] vec[p, x] vec[q, x] - 2 a vec[l1, y] delta[nu, mu] vec[q, y]", {"mu", "nu"}),
               ends}) == "a | Lorentz, Dirac: (delta[mu, nu] vec[p - 2 l1, x] vec[q, x]) (vec[l1, mu] vec[q, nu])");
  // Three terms into one, and into none
  REQUIRE(f.simplified({f.sum("vec[p, mu] vec[p, nu] + vec[p, mu] vec[q, nu] - 3 vec[p, mu] vec[l1, nu]", {"mu", "nu"}),
                        ends}) == "1 | Lorentz, Dirac: (vec[p, mu] vec[p - 3 l1 + q, nu]) (vec[l1, mu] vec[q, nu])");
  REQUIRE(
      f.simplified({f.sum("vec[p - q, mu] vec[l1, nu] - vec[p, mu] vec[l1, nu] + vec[q, mu] vec[l1, nu]", {"mu", "nu"}),
                    ends}) == "0");
  // Two vectors differ, or the scalars do
  REQUIRE(f.simplified({f.sum("vec[p, mu] vec[p, nu] + vec[q, mu] vec[q, nu]", {"mu", "nu"}), ends}) ==
          "1 | Lorentz, Dirac: (vec[p, mu] vec[p, nu] + vec[q, mu] vec[q, nu]) (vec[l1, mu] vec[q, nu])");
  REQUIRE(f.simplified({f.sum("a vec[p, mu] + b vec[q, mu]", {"mu"}), f.sum("vec[l1, mu]", {"mu"})}) ==
          "1 | Lorentz, Dirac: (a vec[p, mu] + b vec[q, mu]) (vec[l1, mu])");
}

TEST_CASE("A vector on a transverse projector loses the projector's momentum", "[trace][simplify_terms]")
{
  Fixture f;
  const TensorSum end = f.sum("vec[l1, mu]", {"mu"});
  // In another sum, and in the same term
  REQUIRE(f.simplified({f.sum("transProj[p + q, mu, nu]", {"mu", "nu"}), f.sum("vec[p - q, nu]", {"nu"}), end}) ==
          "-2 | Lorentz, Dirac: (transProj[p + q, mu, nu]) (vec[q, nu]) (vec[l1, mu])");
  REQUIRE(f.simplified({f.sum("transProj[p + q, mu, x] vec[p - q, x]", {"mu"}), end}) ==
          "-2 | Lorentz, Dirac: (transProj[p + q, mu, x] vec[q, x]) (vec[l1, mu])");
  REQUIRE(f.simplified({f.sum("transProj[p, mu, nu]", {"mu", "nu"}), f.sum("a vec[p, nu]", {"nu"}), end}) == "0");
  // Vectors that become equal are added up
  REQUIRE(f.simplified({f.sum("transProj[p, mu, nu]", {"mu", "nu"}), f.sum("a vec[l1, nu] + b vec[l1 - p, nu]", {"nu"}),
                        end}) == "a + b | Lorentz, Dirac: (transProj[p, mu, nu]) (vec[l1, nu]) (vec[l1, mu])");

  // Not on a longitudinal projector, nor if a term has another momentum or none
  REQUIRE(f.simplified({f.sum("longProj[p, mu, nu]", {"mu", "nu"}), f.sum("vec[l1 - p, nu]", {"nu"}), end}) ==
          "-1 | Lorentz, Dirac: (longProj[p, mu, nu]) (vec[p - l1, nu]) (vec[l1, mu])");
  for (const std::string other : {"transProj[q, mu, nu]", "longProj[p, mu, nu]", "vec[q, mu] vec[q, nu]"})
    REQUIRE(
        f.simplified({f.sum("a transProj[p, mu, nu] + b " + other, {"mu", "nu"}), f.sum("vec[p, nu]", {"nu"}), end}) ==
        "1 | Lorentz, Dirac: (a transProj[p, mu, nu] + b " + other + ") (vec[p, nu]) (vec[l1, mu])");
}

TEST_CASE("The magnetic and electric projectors with vectors", "[trace][simplify_terms]")
{
  Fixture f;
  const TensorSum end = f.sum("vec[l1, mu]", {"mu"});
  const auto zero = [&](const std::string &projector, const std::string &vector) {
    return f.simplified({f.sum(projector + "[p, mu, nu]", {"mu", "nu"}), f.sum(vector + "[p, nu]", {"nu"}), end}) ==
           "0";
  };
  REQUIRE(zero("transProjMagnetic", "vec"));
  REQUIRE(zero("transProjElectric", "vec"));
  // The spatial momentum is orthogonal to the magnetic one only
  REQUIRE(zero("transProjMagnetic", "vecs"));
  REQUIRE_FALSE(zero("transProjElectric", "vecs"));
  REQUIRE_FALSE(zero("transProj", "vecs"));
  REQUIRE(f.simplified({f.sum("a transProjMagnetic[p, mu, nu] + b transProjElectric[p, mu, nu]", {"mu", "nu"}),
                        f.sum("vec[p, nu]", {"nu"}), end}) == "0");
}

TEST_CASE("A gluon loop keeps its value and gets short vertices", "[trace][simplify_terms]")
{
  Fixture f;
  // Legs with incoming momenta p1 + p2 + p3 = 0
  const auto vertex = [&](const std::string &p1, const std::string &p2, const std::string &p3,
                          const std::vector<std::string> &legs) {
    const std::string &m = legs[0], &n = legs[1], &r = legs[2];
    return f.sum("a (delta[" + m + ", " + n + "] (vec[" + p1 + ", " + r + "] - vec[" + p2 + ", " + r + "]) + delta[" +
                     n + ", " + r + "] (vec[" + p2 + ", " + m + "] - vec[" + p3 + ", " + m + "]) + delta[" + r + ", " +
                     m + "] (vec[" + p3 + ", " + n + "] - vec[" + p1 + ", " + n + "]))",
                 legs);
  };
  const auto line = [&](const std::string &p, const std::string &m, const std::string &n) {
    return f.sum("transProj[" + p + ", " + m + ", " + n + "]", {m, n});
  };
  // The gluon loop with propagator, regulator and propagator on one line
  auto terms =
      f.close({vertex("p", "l1", "-p - l1", {"mu", "x1", "y1"}), vertex("-p", "p + l1", "-l1", {"nu", "y2", "x4"}),
               line("l1", "x1", "x2"), line("-l1", "x2", "x3"), line("l1", "x3", "x4"), line("p + l1", "y1", "y2"),
               line("p", "nu", "mu")});
  const Complex before = f.value(terms);
  REQUIRE(std::abs(before) > 1e-3);
  FunKit::simplify(terms, *f.setup.theory, f.pool);
  REQUIRE(std::abs(f.value(terms) - before) < 1e-10 * std::abs(before));
  // Each vertex has three terms with one vector, of one momentum
  REQUIRE(f.text(terms) ==
          "a^2 | Lorentz, Dirac: "
          "(-(2 delta[mu, x1] vec[l1, y1]) + 2 delta[x1, y1] vec[l1, mu] - 2 delta[y1, mu] vec[p, x1]) "
          "(-(2 delta[nu, y2] vec[p, x4]) + 2 delta[y2, x4] vec[l1, nu] - 2 delta[x4, nu] vec[l1, y2]) "
          "(transProj[l1, x1, x4]) (transProj[p + l1, y1, y2]) (transProj[p, nu, mu])");
}

TEST_CASE("The diagrams of the gluon flow in QCD get shorter", "[trace][simplify_terms]")
{
  const FunKit::Input input = FunKit::read_input(BOILERPLATE_DIR + "qcd-validation.toml");
  const auto &equation = input.equations.at(0);
  REQUIRE(equation.name == "ZA");
  FunKit::EquationResult result = FunKit::derive(input.setup, equation);
  const FunKit::Propagators propagators(result.diagrams, *input.setup.theory, form(), result.pool);
  const TensorSum projector = FunKit::contraction_tensors(input.setup, result, 0).at(0);
  using Counts = std::map<std::size_t, int>; // the number of factors -> the number of terms that have it
  Counts before, after;
  for (const auto &diagram : result.diagrams) {
    auto terms = FunKit::close(diagram, std::span(&projector, 1), propagators, *input.setup.theory, result.pool);
    for (const ClosedTerm &term : terms)
      ++before[term.lorentz_dirac.size()];
    FunKit::simplify(terms, *input.setup.theory, result.pool);
    for (const ClosedTerm &term : terms)
      ++after[term.lorentz_dirac.size()];
  }
  // Ghost loops 5 -> 2, quark loops 7 -> 4, the gluon loop 7 -> 5; the tadpole's three terms 5 or 3 -> 2, one is 0
  REQUIRE(before == Counts{{3, 2}, {5, 3}, {7, 3}});
  REQUIRE(after == Counts{{2, 4}, {4, 2}, {5, 1}});
}
