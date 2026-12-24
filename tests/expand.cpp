#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <set>
#include <string>
#include <vector>

#include "expr/parser.hpp"
#include "funkit.hpp"
#include "tensor/expand.hpp"
#include "tensor/instantiate.hpp"
#include "theory/elaborate.hpp"
#include "theory/theory.hpp"
#include "write_tmp.hpp"

using Catch::Matchers::ContainsSubstring;
using FunKit::IndexKey;
using FunKit::IndexSpace;
using FunKit::Label;

namespace
{
  FunKit::Setup load(const std::string &toml)
  {
    return std::get<0>(
        FunKit::parse(write_tmp("funkit_expand_test.toml", "equation = [ { name = \"E\", terms = [ ] } ]\n" + toml)));
  }

  const IndexKey lorentz{IndexSpace::Lorentz}, dirac{IndexSpace::Dirac};

  // Sums over the momenta p1, p2 with the given free labels: d.. Dirac, the others Lorentz
  struct Fixture {
    FunKit::Setup setup;
    FunKit::ScalarPool pool;
    FunKit::Elaborator elaborator;
    FunKit::FreshLabels fresh;

    explicit Fixture(const std::vector<std::string> &free, const std::string &toml = "")
        : setup(load("[symbols]\nparameters = [\"k\"]\n" + toml)), pool(setup.theory->pool),
          elaborator(*setup.theory, {{"p1", "p2"}, labels(free)}, pool)
    {
    }

    static std::vector<Label> labels(const std::vector<std::string> &names)
    {
      std::vector<Label> result;
      for (const std::string &name : names)
        result.push_back({name, name[0] == 'd' ? dirac : lorentz});
      return result;
    }

    FunKit::TensorSum sum(const std::string &text) { return elaborator.tensor(FunKit::parse_expr(text)); }
    std::string text(const FunKit::TensorSum &sum) { return FunKit::to_text(sum, pool, *setup.theory); }
    std::string expanded(const std::string &text, const std::set<std::string> &keep = {})
    {
      const FunKit::Expander expander(*setup.theory, keep, pool);
      return this->text(expander.apply(sum(text), pool, fresh));
    }
    std::string expected(const std::string &text) { return this->text(sum(text)); }
  };

  std::string replace_all(std::string text, const std::string &from, const std::string &to)
  {
    for (std::size_t at = text.find(from); at != std::string::npos; at = text.find(from, at + to.size()))
      text.replace(at, from.size(), to);
    return text;
  }
} // namespace

TEST_CASE("Expansion replaces tensors by their definitions", "[tensor][expand]")
{
  Fixture f({"mu", "nu"});
  REQUIRE(f.expanded("transProj[p1 - p2, mu, nu]") ==
          f.expected("delta[mu, nu] - vec[p1 - p2, mu] vec[p1 - p2, nu]/sp[p1 - p2, p1 - p2]"));
  REQUIRE(f.expanded("transProj[p1, p2, mu, nu]") == f.expected("delta[mu, nu] - vec[p1, mu] vec[p2, nu]/sp[p1, p2]"));

  // In place, multiplied out with the coefficient and the other factors; the call's labels may be dummies
  REQUIRE(f.expanded("k vec[p2, mu] transProj[p1, rho, nu] vec[p1, rho] + longProj[2 p2, mu, nu]") ==
          f.expected("k vec[p2, mu] (delta[rho, nu] - vec[p1, rho] vec[p1, nu]/sp[p1, p1]) vec[p1, rho] + vec[2 p2, "
                     "mu] vec[2 p2, nu]/sp[2 p2, 2 p2]"));

  // A call may contract its own labels
  // (delta[rho, rho] alone does not fix its type, so the expectation is written out)
  REQUIRE(f.expanded("transProj[p1, rho, rho] delta[mu, nu]") ==
          "delta[rho, rho] delta[mu, nu] - sp[p1, p1]^-1 vec[p1, rho] vec[p1, rho] delta[mu, nu]");

  // Several calls in one term
  REQUIRE(f.expanded("transProj[p1, mu, rho] longProj[p2, rho, nu]") ==
          f.expected("(delta[mu, rho] - vec[p1, mu] vec[p1, rho]/sp[p1, p1]) vec[p2, rho] vec[p2, nu]/sp[p2, p2]"));
}

TEST_CASE("Expansion keeps the tensors it is told to", "[tensor][expand]")
{
  Fixture f({"mu", "nu"});
  const std::string text = "transProj[p1, mu, rho] longProj[p2, rho, nu]";
  REQUIRE(f.expanded(text, {"transProj", "longProj"}) == f.expected(text));
  REQUIRE(f.expanded(text, {"transProj"}) == f.expected("transProj[p1, mu, rho] vec[p2, rho] vec[p2, nu]/sp[p2, p2]"));
  REQUIRE_THROWS_WITH(f.expanded(text, {"transProjj"}),
                      ContainsSubstring("'transProjj' is not a tensor with a definition, so it cannot be kept."));
  REQUIRE_THROWS_WITH(f.expanded(text, {"vec"}),
                      ContainsSubstring("'vec' is not a tensor with a definition, so it cannot be kept."));
}

TEST_CASE("Expansion gives the dummies of definitions fresh names", "[tensor][expand]")
{
  Fixture f({"mu", "nu", "d2", "d3"});
  const auto sigma = f.expanded("sigma[mu, nu, d2, d3]");
  REQUIRE(sigma.find("k$1") != std::string::npos);
  REQUIRE(replace_all(sigma, "k$1", "k") ==
          f.expected("I/2 (gamma[mu, d2, k] gamma[nu, k, d3] - gamma[nu, d2, k] gamma[mu, k, d3])"));
  Fixture g({"d2", "d3"});
  REQUIRE(replace_all(g.expanded("slash[p1 - p2, d2, d3]"), "mu$1", "rho") ==
          g.expected("gamma[rho, d2, d3] vec[p1 - p2, rho]"));

  // A fresh name that a label of the term already has is drawn again: the dummy k becomes k$1 in the diagram, so
  // the k of sigma, named by another FreshLabels, becomes k$2
  FunKit::FreshLabels diagram;
  const FunKit::Binding same{{"p1", "p2"}, {{{1, 0}}, {{0, 1}}}, Fixture::labels({"mu", "nu", "d2", "d3"})};
  const auto instance = FunKit::instantiate(f.sum("sigma[mu, nu, d2, k] delta[k, d3]"), same, f.pool, diagram);
  const FunKit::Expander expander(*f.setup.theory, {}, f.pool);
  const auto expanded = expander.apply(instance, f.pool, f.fresh);
  using Dummies = decltype(expanded.terms[0].dummies);
  REQUIRE(expanded.terms[0].dummies == Dummies{{"k$1", dirac}, {"k$2", dirac}});
  REQUIRE(f.text(expanded) == "I/2 gamma[mu, d2, k$2] gamma[nu, k$2, k$1] delta[k$1, d3] - I/2 gamma[nu, d2, k$2] "
                              "gamma[mu, k$2, k$1] delta[k$1, d3]");
}

TEST_CASE("Expansion with a heat bath", "[tensor][expand]")
{
  Fixture f({"mu", "nu"}, "[spacetime]\nheat_bath = true\n");
  Fixture g({"d2", "d3"}, "[spacetime]\nheat_bath = true\n");
  REQUIRE(replace_all(g.expanded("slashs[p1, d2, d3]"), "mu$1", "rho") ==
          g.expected("gamma[rho, d2, d3] vecs[p1, rho]"));
  REQUIRE(f.expanded("transProjMagnetic[p1, mu, nu]") ==
          f.expected("delta[mu, nu] - vecs[p1, mu] vecs[p1, nu]/sps[p1, p1] - delta[mu, 0] delta[nu, 0]"));
  REQUIRE(f.expanded("transProjElectric[p1 + p2, mu, nu]") ==
          f.expected("delta[mu, 0] delta[nu, 0] - vec[p1 + p2, mu] vec[p1 + p2, nu]/sp[p1 + p2, p1 + p2] + vecs[p1 + "
                     "p2, mu] vecs[p1 + p2, nu]/sps[p1 + p2, p1 + p2]"));
  // Components in the slots of a call
  REQUIRE(f.expanded("transProj[p1, 0, mu] vec[p2, nu]") ==
          f.expected("delta[0, mu] vec[p2, nu] - vec[p1, 0] vec[p1, mu] vec[p2, nu]/sp[p1, p1]"));
  REQUIRE(f.expanded("transProj[p1, 0, mu] vec[p2, nu]", {"transProj"}) ==
          f.expected("transProj[p1, 0, mu] vec[p2, nu]"));
}
