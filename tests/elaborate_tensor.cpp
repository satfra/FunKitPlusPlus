#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <string>
#include <utility>
#include <vector>

#include "expr/parser.hpp"
#include "funkit.hpp"
#include "tensor/tensor_sum.hpp"
#include "theory/elaborate.hpp"
#include "theory/theory.hpp"
#include "write_tmp.hpp"

using Catch::Matchers::ContainsSubstring;
using FunKit::Argument;
using FunKit::Arguments;
using FunKit::IndexKey;
using FunKit::IndexSpace;
using FunKit::Label;
using FunKit::LabelId;
using FunKit::MomentumId;
using Dummies = decltype(FunKit::TensorTerm::dummies);

namespace
{
  FunKit::Setup load(const std::string &toml)
  {
    return std::get<0>(FunKit::parse(
        write_tmp("funkit_elaborate_tensor_test.toml", "equation = [ { name = \"E\", terms = [ ] } ]\n" + toml)));
  }

  // QCD-like: colour SU(Nc) and an explicit flavour SU(2)
  const std::string theory_toml = R"(
[groups.colour]
algebra = "SU"
N = "Nc"
[groups.flavour]
algebra = "SU"
N = 2
explicit = true
[symbols]
parameters = ["k"]
functions = ["ZA[p]"]
[macros]
"tr2[a_, b_]" = "T[a, i, j] T[b, j, i]"
)";

  const IndexKey lorentz{IndexSpace::Lorentz}, dirac{IndexSpace::Dirac};
  const IndexKey fund{IndexSpace::Group, 0, 0}, adj{IndexSpace::Group, 0, 1}, flavour{IndexSpace::Group, 1, 0};

  // The type of a free label from its first letter, as in the legs of an A-qb-q vertex: (p1, mu, a1),
  // (p2, d2, A2, F2), (p3, d3, A3, F3)
  IndexKey type_of(const std::string &name)
  {
    switch (name[0]) {
    case 'd':
      return dirac;
    case 'a':
    case 'b':
      return adj;
    case 'A':
      return fund;
    case 'F':
      return flavour;
    default:
      return lorentz;
    }
  }

  // An elaborator with the momenta p1, p2, p3 and the given free labels
  struct Fixture {
    FunKit::Setup setup;
    FunKit::ScalarPool pool;
    FunKit::Elaborator elaborator;

    explicit Fixture(const std::vector<std::string> &free, const std::string &extra = "")
        : setup(load(theory_toml + extra)), pool(setup.theory->pool),
          elaborator(*setup.theory, {{"p1", "p2", "p3"}, labels(free)}, pool)
    {
    }

    static std::vector<Label> labels(const std::vector<std::string> &names)
    {
      std::vector<Label> result;
      for (const std::string &name : names)
        result.push_back({name, type_of(name)});
      return result;
    }

    FunKit::TensorSum sum(const std::string &text) { return elaborator.tensor(FunKit::parse_expr(text)); }
    std::string text(const std::string &expression) { return FunKit::to_text(sum(expression), pool, *setup.theory); }
  };

  std::string canonical(const std::string &text) { return FunKit::to_text(FunKit::parse_expr(text)); }
} // namespace

TEST_CASE("Elaboration of a basis element", "[theory][elaborate][tensor]")
{
  Fixture f({"mu", "a1", "d2", "A2", "F2", "d3", "A3", "F3"});
  const std::string element = "T[a1, A2, A3] delta[F2, F3] transProj[p1, mu, rho] (I gamma[rho, d2, d3])";
  const auto sum = f.sum(element);
  REQUIRE(sum.free.size() == 8);
  REQUIRE(sum.free[1] == Label{"a1", adj});
  REQUIRE(sum.terms.size() == 1);
  const auto &term = sum.terms[0];
  REQUIRE(term.coefficient == f.elaborator.pool().imag());
  REQUIRE(term.dummies == Dummies{{"rho", lorentz}});

  REQUIRE(term.factors.size() == 4);
  // T and delta find their groups from the labels: colour for T, flavour for delta
  const auto &T = term.factors[0];
  REQUIRE(T.head->name == "T");
  REQUIRE(T.head->forms[T.form].group == 0);
  REQUIRE(T.arguments == Arguments{LabelId(1), LabelId(3), LabelId(6)});
  const auto &delta = term.factors[1];
  REQUIRE(delta.head->forms[delta.form].group == 1);
  // transProj is kept, with its momentum and the dummy rho, LabelId 8 after the 8 free labels
  const auto &transProj = term.factors[2];
  REQUIRE(transProj.head->name == "transProj");
  REQUIRE(transProj.arguments == Arguments{MomentumId{0}, LabelId(0), LabelId(8)});
  REQUIRE(term.momenta.size() == 1);
  REQUIRE(term.momenta[0] == FunKit::Momentum{{1, 0, 0}});

  // The text names the groups and parses back to the same sum
  const std::string text = f.text(element);
  REQUIRE(text ==
          canonical("I T[colour, a1, A2, A3] delta[flavour, F2, F3] transProj[p1, mu, rho] gamma[rho, d2, d3]"));
  REQUIRE(f.text(text) == text);
}

TEST_CASE("Elaboration multiplies out tensor sums", "[theory][elaborate][tensor]")
{
  Fixture f({"mu", "nu"});
  auto &pool = f.elaborator.pool();
  const auto one_plus_k = pool.add(pool.number(1), pool.symbol("k"));

  // Scalar sums stay whole in the coefficients; sums with tensors are multiplied out
  const auto sum = f.sum("(1 + k) (delta[mu, nu] - vec[p1, mu] vec[p1, nu]/sp[p1, p1])");
  REQUIRE(sum.terms.size() == 2);
  REQUIRE(sum.terms[0].coefficient == one_plus_k);
  REQUIRE(sum.terms[0].factors.size() == 1);
  const auto sp11 = pool.call("sp", {pool.symbol("p1"), pool.symbol("p1")});
  REQUIRE(sum.terms[1].coefficient == pool.mul({pool.number(-1), one_plus_k, pool.pow(sp11, FunKit::Rational(-1))}));
  REQUIRE(sum.terms[1].factors.size() == 2);

  const auto product = f.sum("(delta[mu, rho] + vec[p1, mu] vec[p2, rho]) (delta[rho, nu] - vec[p3, rho] vec[p3, nu])");
  REQUIRE(product.terms.size() == 4);
  for (const auto &term : product.terms)
    REQUIRE(term.dummies == Dummies{{"rho", lorentz}});

  // Momenta are kept as combinations
  const auto momenta = f.sum("-vec[p2 - p3, mu] vec[(p1 + p2)/2, nu]");
  REQUIRE(momenta.terms[0].coefficient == pool.number(-1));
  REQUIRE(momenta.terms[0].factors[1].arguments[0] == Argument{MomentumId{1}});
  REQUIRE(momenta.terms[0].momenta[0] == FunKit::Momentum{{0, 1, -1}});
  REQUIRE(momenta.terms[0].momenta[1] == FunKit::Momentum{{FunKit::Rational(1, 2), FunKit::Rational(1, 2), 0}});
  // Equal momenta share one entry
  const auto shared = f.sum("vec[p1, mu] vec[p2, rho] vec[p1, rho] vec[p1, nu]");
  REQUIRE(shared.terms[0].momenta.size() == 2);
  REQUIRE(shared.terms[0].factors[3].arguments[0] == Argument{MomentumId{0}});
  const std::string text = f.text("-vec[p2 - p3, mu] vec[(p1 + p2)/2, nu]");
  REQUIRE(f.text(text) == text);

  // Constants and functions go into the coefficient
  const auto &colour = f.setup.theory->groups[0];
  const auto constant = f.sum("CF[colour] ZA[k] delta[mu, nu]");
  REQUIRE(constant.terms[0].coefficient == pool.mul(*colour.constant("CF"), pool.call("ZA", {pool.symbol("k")})));

  // 0 is the empty sum
  REQUIRE(f.sum("0").terms.empty());
  REQUIRE(f.sum("(1 - 1) delta[mu, nu]").terms.empty());

  // Without free labels, a scalar is a term without factors
  Fixture scalar({});
  const auto k2 = scalar.sum("k^2");
  REQUIRE(k2.terms.size() == 1);
  REQUIRE(k2.terms[0].factors.empty());
}

TEST_CASE("Elaboration infers the types of dummies", "[theory][elaborate][tensor]")
{
  // The type travels through shared labels, in either order
  Fixture f({"mu", "nu"});
  for (const std::string text : {"delta[mu, x] delta[x, nu]", "delta[x, nu] delta[mu, x]"})
    REQUIRE(f.sum(text).terms[0].dummies == Dummies{{"x", lorentz}});
  Fixture colour({"a1", "b1"});
  REQUIRE(colour.sum("f[a1, x, y] f[x, y, b1]").terms[0].dummies == Dummies{{"x", adj}, {"y", adj}});

  // With only dummies, the labels cannot tell colour from flavour unless the group is named
  Fixture none({});
  REQUIRE_THROWS_WITH(none.sum("T[a, i, j] T[a, j, i]"),
                      ContainsSubstring("'T[a, i, j]' fits forms of several groups (colour, flavour); name the group "
                                        "in front, e.g. T[colour, a, i, j]"));
  REQUIRE(none.sum("T[colour, a, i, j] T[a, j, i]").terms[0].dummies == Dummies{{"a", adj}, {"i", fund}, {"j", fund}});
  REQUIRE_THROWS_WITH(none.sum("delta[x, y] delta[x, y]"),
                      ContainsSubstring("The types of the labels of 'delta[x, y]' are not determined"));

  // Possible types are narrowed across factors: in T, a is adj(colour) or adj(flavour); in the colour delta, fund or
  // adj(colour). The dummies i$1, j$2 come from the macro.
  REQUIRE(none.text("tr2[a, b] delta[colour, a, b]") ==
          canonical("T[colour, a, i$1, j$2] T[colour, b, j$2, i$1] delta[colour, a, b]"));

  // Built-in tensors with labels
  REQUIRE(f.text("sigma[mu, nu, i, j] gamma[rho, j, i] vec[p1, rho]") ==
          canonical("sigma[mu, nu, i, j] gamma[rho, j, i] vec[p1, rho]"));
}

TEST_CASE("Elaboration of components", "[theory][elaborate][tensor]")
{
  // The heat-bath direction 0 in Lorentz slots
  Fixture hot({"mu", "nu"}, "[spacetime]\nheat_bath = true\n");
  REQUIRE(hot.sum("delta[mu, 0] delta[nu, 0]").terms[0].factors[0].arguments ==
          Arguments{LabelId(0), FunKit::Component{0}});
  Fixture cold({"mu", "nu"});
  REQUIRE_THROWS_WITH(cold.sum("delta[mu, 0] delta[nu, 0]"),
                      ContainsSubstring("The component 0 in 'delta[mu, 0]' needs heat_bath = true"));
  REQUIRE_THROWS_WITH(
      hot.sum("delta[mu, 1] delta[nu, 0]"),
      ContainsSubstring("The component 1 in 'delta[mu, 1]' is not allowed: a Lorentz slot takes only 0"));
  // A component fixes the type of a label that nothing else does: only Lorentz slots take 0
  REQUIRE(hot.sum("delta[i, 0] delta[i, 0] delta[mu, nu]").terms[0].dummies == Dummies{{"i", lorentz}});

  // 1..dim in slots of an explicit group
  Fixture f({"F2", "F3", "A2", "A3"});
  REQUIRE(f.text("delta[F2, 1] delta[F3, 2] delta[A2, A3]") ==
          canonical("delta[flavour, F2, 1] delta[flavour, F3, 2] delta[colour, A2, A3]"));
  REQUIRE_THROWS_WITH(f.sum("delta[F2, 3] delta[F3, 1] delta[A2, A3]"),
                      ContainsSubstring("The component 3 in 'delta[F2, 3]' is not between 1 and 2"));
  REQUIRE_THROWS_WITH(f.sum("delta[F2, F3] delta[A2, 1] delta[A3, 1]"),
                      ContainsSubstring("The component 1 in 'delta[A2, 1]' needs a group with explicit = true"));
  // ... and only slots of an explicit group take 1..dim: 3 is beyond fund(flavour), so j is adj(flavour)
  const IndexKey flavour_adj{IndexSpace::Group, 1, 1};
  REQUIRE(f.sum("delta[F2, F3] delta[A2, A3] delta[j, 3] delta[j, 1]").terms[0].dummies == Dummies{{"j", flavour_adj}});
  REQUIRE_THROWS_WITH(f.sum("delta[F2, F3] delta[A2, A3] delta[j, 1] delta[j, 2]"),
                      ContainsSubstring("The types of the labels of 'delta[j, 1]' are not determined"));
}

TEST_CASE("The frequency of a momentum is a scalar", "[theory][elaborate][tensor]")
{
  Fixture hot({"mu", "nu"}, "[spacetime]\nheat_bath = true\n");
  // In powers and functions; elsewhere it is a tensor like other components
  const auto sum = hot.sum("delta[mu, nu] vec[p1, 0]/(k^2 + (vec[2 p1 - p2, 0] + k)^2)");
  REQUIRE(sum.terms.size() == 1);
  REQUIRE(sum.terms[0].factors.size() == 2);
  REQUIRE(sum.terms[0].coefficient ==
          hot.elaborator.scalar(FunKit::parse_expr("1/(k^2 + (2 vec[p1, 0] - vec[p2, 0] + k)^2)")));
  REQUIRE(hot.sum("ZA[vec[p1, 0]] delta[mu, nu]").terms[0].factors.size() == 1);
  REQUIRE(hot.elaborator.scalar(FunKit::parse_expr("vec[p1 - p1, 0]")) == hot.pool.number(0));

  REQUIRE_THROWS_WITH(hot.sum("vec[p1, mu]^2 delta[mu, nu]"),
                      ContainsSubstring("A tensor cannot be raised to a power"));
  REQUIRE_THROWS_WITH(hot.sum("ZA[vec[p1, 0] delta[mu, nu]]"), ContainsSubstring("'ZA' takes scalars"));
  Fixture cold({"mu", "nu"});
  REQUIRE_THROWS_WITH(cold.sum("delta[mu, nu]/vec[p1, 0]"), ContainsSubstring("A tensor cannot be raised to a power"));
}

TEST_CASE("Elaboration rejects wrong label counts", "[theory][elaborate][tensor][robustness]")
{
  Fixture f({"mu", "nu"});
  const auto rejects = [&](const std::string &text, const std::string &message) {
    INFO(text);
    REQUIRE_THROWS_WITH(f.sum(text), ContainsSubstring(message));
  };
  rejects("delta[mu, mu] vec[p1, nu]", "The free label 'mu' appears twice in 'delta[mu, mu] vec[p1, nu]'");
  rejects("delta[mu, x] vec[p1, nu]", "The label 'x' appears once in 'delta[mu, x] vec[p1, nu]'");
  rejects("delta[mu, x] delta[x, nu] vec[p1, x]", "The label 'x' appears 3 times in");
  rejects("delta[mu, nu] + vec[p1, mu]", "The term 'vec[p1, mu]' lacks the free label 'nu'");
  rejects("k", "The term 'k' lacks the free label 'mu'");
}

TEST_CASE("Elaboration rejects wrong types and shapes", "[theory][elaborate][tensor][robustness]")
{
  const auto rejects = [](const std::vector<std::string> &free, const std::string &text, const std::string &message) {
    INFO(text);
    Fixture f(free);
    REQUIRE_THROWS_WITH(f.sum(text), ContainsSubstring(message));
  };
  // Types
  rejects({"mu", "d2"}, "delta[mu, d2]", "No form of 'delta' fits 'delta[mu, d2]' (mu is Lorentz, d2 is Dirac)");
  rejects({"mu", "A2", "A3"}, "T[mu, A2, A3]",
          "No form of 'T' fits 'T[mu, A2, A3]' (mu is Lorentz, A2 is fund(colour), A3 is fund(colour))");
  rejects({"A2", "F3"}, "T[flavour, a, A2, F3] f[a, b, b]",
          "No form of 'T' fits 'T[flavour, a, A2, F3]' (A2 is fund(colour), F3 is fund(flavour))");
  rejects({"mu", "nu"}, "delta[colour, nu] vec[p1, mu]", "'colour' is a group, not an index label, in");

  // Shapes
  rejects({"mu", "nu"}, "delta[mu, nu]^2", "A tensor cannot be raised to a power, in 'delta[mu, nu]^2'");
  rejects({"mu", "nu"}, "k^delta[mu, nu]", "A tensor cannot be raised to a power");
  rejects({"mu", "nu"}, "ZA[delta[mu, nu]]", "'ZA' takes scalars, but 'delta[mu, nu]' is a tensor, in");
  rejects({"mu", "nu"}, "vec[p1] vec[p1, nu]", "'vec' takes 2 arguments, but is called with 1");
  rejects({"mu", "nu"}, "vec[k, mu] vec[p1, nu]", "'k' is not a linear combination of the momenta p1, p2, p3");
  rejects({"mu", "nu"}, "Q[mu, nu]", "Unknown head 'Q'");
  rejects({"mu", "nu"}, "{delta[mu, nu]}", "A list is not a scalar");
  // Labels with '$' are reserved for the dummies of macros
  rejects({"mu", "nu"}, "delta[mu, x$1] delta[x$1, nu]", "The label 'x$1' contains '$', which is reserved");
}

TEST_CASE("Elaboration contexts are checked", "[theory][elaborate][tensor][robustness]")
{
  const auto setup = load(theory_toml);
  const FunKit::Theory &theory = *setup.theory;
  const auto rejects = [&](FunKit::ElaborationContext context, const std::string &message) {
    FunKit::ScalarPool pool = theory.pool;
    REQUIRE_THROWS_WITH(FunKit::Elaborator(theory, std::move(context), pool), ContainsSubstring(message));
  };
  rejects({{}, {{"mu", lorentz}, {"mu", lorentz}}}, "The label 'mu' appears twice.");
  rejects({{"mu"}, {{"mu", lorentz}}}, "The label 'mu' is also a momentum.");
  rejects({{}, {{"colour", lorentz}}}, "The label 'colour' is a group.");
  rejects({{}, {{"m-u", lorentz}}}, "The label name 'm-u' must be a symbol.");
  rejects({{}, {{"mu$1", lorentz}}}, "The label 'mu$1' contains '$', which is reserved");
}
