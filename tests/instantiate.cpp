#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <string>
#include <vector>

#include "expr/parser.hpp"
#include "funkit.hpp"
#include "tensor/instantiate.hpp"
#include "theory/elaborate.hpp"
#include "theory/theory.hpp"
#include "write_tmp.hpp"

using Catch::Matchers::ContainsSubstring;
using FunKit::Binding;
using FunKit::IndexKey;
using FunKit::IndexSpace;
using FunKit::Label;
using FunKit::Momentum;
using FunKit::Rational;

namespace
{
  FunKit::Setup load(const std::string &toml)
  {
    return std::get<0>(FunKit::parse(
        write_tmp("funkit_instantiate_test.toml", "equation = [ { name = \"E\", terms = [ ] } ]\n" + toml)));
  }

  const std::string theory_toml = R"(
[groups.colour]
algebra = "SU"
N = "Nc"
[symbols]
parameters = ["k"]
functions = ["ZA[p]"]
[macros]
"tr2[a_, b_]" = "T[a, i, j] T[b, j, i]"
)";

  const IndexKey lorentz{IndexSpace::Lorentz}, dirac{IndexSpace::Dirac};
  const IndexKey fund{IndexSpace::Group, 0, 0}, adj{IndexSpace::Group, 0, 1};

  // A quark-gluon vertex (p1, mu, a1), (p2, d2, A2), (p3, d3, A3) inside a quark self-energy with external momentum
  // p and loop momentum l: its momenta are routed, its labels are those of the lines it connects to.
  struct Fixture {
    FunKit::Setup setup = load(theory_toml);
    const FunKit::Theory &theory = *setup.theory;
    FunKit::ScalarPool pool = theory.pool;
    FunKit::Elaborator legs{
        theory,
        {{"p1", "p2", "p3"}, {{"mu", lorentz}, {"a1", adj}, {"d2", dirac}, {"A2", fund}, {"d3", dirac}, {"A3", fund}}},
        pool};
    std::vector<Label> lines{{"nu1", lorentz}, {"b1", adj}, {"d", dirac}, {"A", fund}, {"i1", dirac}, {"j1", fund}};
    FunKit::Elaborator diagram{theory, {{"p", "l"}, lines}, pool};
    // p1 -> l - p, p2 -> p, p3 -> -l
    Binding binding{{"p", "l"}, {Momentum{{-1, 1}}, Momentum{{1, 0}}, Momentum{{0, -1}}}, lines};
    FunKit::FreshLabels fresh;

    FunKit::TensorSum instantiate(const std::string &text)
    {
      return FunKit::instantiate(legs.tensor(FunKit::parse_expr(text)), binding, pool, fresh);
    }
    std::string text(const FunKit::TensorSum &sum) { return FunKit::to_text(sum, pool, theory); }
    // What the expression elaborates to when written directly in the diagram's names
    std::string expected(const std::string &text) { return this->text(diagram.tensor(FunKit::parse_expr(text))); }
  };

  std::string replace_all(std::string text, const std::string &from, const std::string &to)
  {
    for (std::size_t at = text.find(from); at != std::string::npos; at = text.find(from, at + to.size()))
      text.replace(at, from.size(), to);
    return text;
  }
} // namespace

TEST_CASE("Instantiation substitutes momenta and labels", "[tensor][instantiate]")
{
  Fixture f;
  const auto sum = f.instantiate("I T[a1, A2, A3] slash[p2 - p3, d2, d3] vec[p2 - p3, mu] / sp[p1, p1]");
  REQUIRE(sum.momenta == std::vector<std::string>{"p", "l"});
  REQUIRE(sum.free == f.lines);
  REQUIRE(f.text(sum) == f.expected("I T[b1, A, j1] slash[p + l, d, i1] vec[p + l, nu1] / sp[l - p, l - p]"));

  // Dummies get fresh names
  const auto dummy = f.instantiate("ZA[pabs[p1]] T[a1, A2, A3] transProj[p1, mu, rho] gamma[rho, d2, d3]");
  REQUIRE(dummy.terms[0].dummies == decltype(dummy.terms[0].dummies){{"rho$1", lorentz}});
  REQUIRE(replace_all(f.text(dummy), "rho$1", "rho") ==
          f.expected("ZA[pabs[l - p]] T[b1, A, j1] transProj[l - p, nu1, rho] gamma[rho, d, i1]"));
}

TEST_CASE("Instantiation substitutes momenta at once and normalises scalar products", "[tensor][instantiate]")
{
  Fixture f;
  FunKit::Elaborator scalars{f.theory, {{"p1", "p2", "p3"}}, f.pool};
  const auto coefficient = [&](const std::string &text, const Binding &binding) {
    const auto sum = FunKit::instantiate(scalars.tensor(FunKit::parse_expr(text)), binding, f.pool, f.fresh);
    REQUIRE(sum.terms.size() == 1);
    return sum.terms[0].coefficient;
  };
  const auto scalar = [&](const std::string &text) { return scalars.scalar(FunKit::parse_expr(text)); };

  // A swap p1 <-> p2, with arguments that change their order and sign
  const Binding swap{{"p1", "p2", "p3"}, {Momentum{{0, 1, 0}}, Momentum{{1, 0, 0}}, Momentum{{0, 0, 1}}}, {}};
  REQUIRE(coefficient("sp[p1, p2 - p3] ZA[pabs[p1]] / sp[2 p1, p3 - p2]", swap) ==
          scalar("sp[p2, p1 - p3] ZA[pabs[p2]] / sp[2 p2, p3 - p1]"));

  // Rational weights come out of the arguments
  const Binding half{{"p1", "p2", "p3"},
                     {Momentum{{0, Rational(1, 2), Rational(-1, 2)}}, Momentum{{0, 1, 0}}, Momentum{{0, 0, 1}}},
                     {}};
  REQUIRE(coefficient("k sp[p1, p1]", half) == scalar("k sp[p2 - p3, p2 - p3]/4"));

  // A frequency, which only scalars that were computed have
  const auto frequency = [&](const std::string &p) { return f.pool.call("vec", {f.pool.symbol(p), f.pool.number(0)}); };
  FunKit::TensorSum energy{{"p1", "p2", "p3"}, {}, {{f.pool.pow(frequency("p1"), 2), {}, {}, {}}}};
  REQUIRE(FunKit::instantiate(energy, half, f.pool, f.fresh).terms.at(0).coefficient ==
          f.pool.pow(f.pool.add({f.pool.mul(f.pool.number(Rational(1, 2)), frequency("p2")),
                                 f.pool.mul(f.pool.number(Rational(-1, 2)), frequency("p3"))}),
                     2));

  // A vanishing scalar product
  const Binding zero{{"p1", "p2", "p3"}, {Momentum{{0, 0, 0}}, Momentum{{0, 1, 0}}, Momentum{{0, 0, 1}}}, {}};
  REQUIRE(coefficient("k + sp[p1, p2]", zero) == scalar("k"));
  REQUIRE(FunKit::instantiate(scalars.tensor(FunKit::parse_expr("k sp[p1, p2]")), zero, f.pool, f.fresh).terms.empty());
  REQUIRE_THROWS_WITH(FunKit::instantiate(scalars.tensor(FunKit::parse_expr("1/sp[p1, p1]")), zero, f.pool, f.fresh),
                      ContainsSubstring("division by zero"));
}

TEST_CASE("Instantiation merges momenta that become equal", "[tensor][instantiate]")
{
  Fixture f;
  FunKit::Elaborator two{f.theory, {{"p1", "p2"}, {{"mu", lorentz}, {"nu", lorentz}}}, f.pool};
  const Binding same{{"p"}, {Momentum{{1}}, Momentum{{1}}}, {{"rho", lorentz}, {"sigma", lorentz}}};
  const auto sum =
      FunKit::instantiate(two.tensor(FunKit::parse_expr("vec[p1, mu] vec[p2, nu]")), same, f.pool, f.fresh);
  const auto &term = sum.terms[0];
  REQUIRE(term.momenta.size() == 1);
  REQUIRE(term.factors[0].arguments[0] == FunKit::Argument{FunKit::MomentumId{0}});
  REQUIRE(term.factors[1].arguments[0] == FunKit::Argument{FunKit::MomentumId{0}});
  REQUIRE(f.text(sum) == "vec[p, rho] vec[p, sigma]");
}

TEST_CASE("Instantiation renames dummies", "[tensor][instantiate]")
{
  Fixture f;
  FunKit::Elaborator two{f.theory, {{"p1"}, {{"mu", lorentz}, {"nu", lorentz}}}, f.pool};
  const auto template_sum =
      two.tensor(FunKit::parse_expr("delta[mu, rho] delta[rho, nu] + vec[p1, mu] vec[p1, rho] delta[rho, nu]"));
  const Binding binding{{"q"}, {Momentum{{1}}}, {{"alpha", lorentz}, {"beta", lorentz}}};
  using Dummies = decltype(template_sum.terms[0].dummies);

  // The same name in every term; a new one for each instantiation
  const auto first = FunKit::instantiate(template_sum, binding, f.pool, f.fresh);
  REQUIRE(first.terms[0].dummies == Dummies{{"rho$1", lorentz}});
  REQUIRE(first.terms[1].dummies == Dummies{{"rho$1", lorentz}});
  const auto second = FunKit::instantiate(template_sum, binding, f.pool, f.fresh);
  REQUIRE(second.terms[0].dummies == Dummies{{"rho$2", lorentz}});

  // Dummies of macros keep their base name
  FunKit::Elaborator none{f.theory, {}, f.pool};
  const auto trace = FunKit::instantiate(none.tensor(FunKit::parse_expr("tr2[a, a]")), {}, f.pool, f.fresh);
  REQUIRE(trace.terms[0].dummies == Dummies{{"a$3", adj}, {"i$4", fund}, {"j$5", fund}});
}

TEST_CASE("Instantiation rejects bindings that do not fit", "[tensor][instantiate][robustness]")
{
  Fixture f;
  const auto rejects = [&](const std::string &message) {
    REQUIRE_THROWS_WITH(f.instantiate("T[a1, A2, A3] gamma[mu, d2, d3]"), ContainsSubstring(message));
  };
  const Binding fits = f.binding;

  f.binding.labels.pop_back();
  rejects("The binding has 5 labels, but the template has 6 free labels.");
  f.binding = fits;
  f.binding.labels[0].type = adj;
  rejects("The label 'nu1' takes the place of 'mu', but has another type.");
  f.binding = fits;
  f.binding.labels[4].name = "d";
  rejects("The label 'd' is given twice.");
  f.binding = fits;
  f.binding.momenta.pop_back();
  rejects("The binding has 2 momenta, but the template has 3.");
  f.binding = fits;
  f.binding.momenta[1] = Momentum{{1, 0, 0}};
  rejects("Momentum 2 of the binding has 3 coefficients, but there are 2 momentum names.");
}

TEST_CASE("Momenta are replaced by combinations of others", "[tensor][instantiate]")
{
  Fixture f;
  const std::vector<Momentum> momenta{{{1, 0, 0}}, {{0, 1, 0}}, {{-1, -1, 0}}}; // p3 = -p1 - p2
  const auto legs = [&](const std::string &text) { return f.legs.tensor(FunKit::parse_expr(text)); };
  const auto sum = FunKit::replace_momenta(
      legs("ZA[pabs[p1 + p3]] T[a1, A2, A3] transProj[p2 + p3, mu, rho] gamma[rho, d2, d3] / sp[p3, p3]"), momenta,
      {"p1", "p2", "p3"}, f.pool);
  // Labels stay, also dummies. The result can be in other momenta
  REQUIRE(f.text(sum) == f.text(legs("ZA[pabs[p2]] T[a1, A2, A3] transProj[-p1, mu, rho] gamma[rho, d2, d3] "
                                     "/ sp[p1 + p2, p1 + p2]")));

  FunKit::Elaborator scalars{f.theory, {{"p1", "p2", "p3"}}, f.pool};
  const auto scalar = [&](const std::string &text) { return scalars.scalar(FunKit::parse_expr(text)); };
  REQUIRE(FunKit::replace_momenta(scalar("k sp[p1, p2 + p3]"), {"p1", "p2", "p3"}, momenta, {"p1", "p2", "p3"},
                                  f.pool) == scalar("-k sp[p1, p1]"));

  // p1 = q + p2, p3 = q, in q and p2
  FunKit::Elaborator others{f.theory, {{"q", "p2"}}, f.pool};
  REQUIRE(FunKit::replace_momenta(scalar("k sp[p1, p2 + p3]"), {"p1", "p2", "p3"}, {{{1, 1}}, {{0, 1}}, {{1, 0}}},
                                  {"q", "p2"}, f.pool) == others.scalar(FunKit::parse_expr("k sp[q + p2, q + p2]")));
}
