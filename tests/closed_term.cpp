#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <algorithm>
#include <set>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "expr/parser.hpp"
#include "funkit.hpp"
#include "theory/elaborate.hpp"
#include "trace/closed_term.hpp"
#include "write_tmp.hpp"

using Catch::Matchers::ContainsSubstring;
using FunKit::ClosedTerm;
using FunKit::IndexKey;
using FunKit::IndexSpace;
using FunKit::Label;

namespace
{
  const std::string head = R"toml(
equation = [ { name = "E", terms = [ ] } ]
[groups.colour]
algebra = "SU"
N = "Nc"
[groups.flavour]
algebra = "SU"
N = "Nf"
[symbols]
parameters = ["k", "g"]
)toml";

  struct Fixture {
    FunKit::Setup setup;
    FunKit::ScalarPool pool;

    explicit Fixture(const std::string &toml = "")
        : setup(std::get<0>(FunKit::parse(write_tmp("funkit_closed_term_test.toml", head + toml)))),
          pool(setup.theory->pool)
    {
    }

    // The type by the first letter: d Dirac, a and i colour adjoint and fundamental, F flavour fundamental, else
    // Lorentz
    Label label(const std::string &name) const
    {
      const auto of_group = [&](const char *group, const char *representation) {
        const FunKit::GroupId id = *setup.theory->find_group(group);
        return IndexKey{IndexSpace::Group, id, *setup.theory->groups[id].find_representation(representation)};
      };
      switch (name[0]) {
      case 'd':
        return {name, {IndexSpace::Dirac}};
      case 'a':
        return {name, of_group("colour", "adj")};
      case 'i':
        return {name, of_group("colour", "fund")};
      case 'F':
        return {name, of_group("flavour", "fund")};
      default:
        return {name, {IndexSpace::Lorentz}};
      }
    }

    FunKit::TensorSum sum(const std::string &text, const std::vector<std::string> &free,
                          std::vector<std::string> momenta = {"p", "l1"})
    {
      FunKit::ElaborationContext context;
      context.momenta = std::move(momenta);
      for (const std::string &name : free)
        context.labels.push_back(label(name));
      return FunKit::Elaborator(*setup.theory, std::move(context), pool).tensor(FunKit::parse_expr(text));
    }

    std::vector<ClosedTerm> close(const std::vector<FunKit::TensorSum> &factors)
    {
      return FunKit::close(factors, *setup.theory, pool);
    }
    std::string text(const std::vector<ClosedTerm> &terms) { return FunKit::to_text(terms, pool, *setup.theory); }
  };

  // Every product of one term per factor, written as its coefficient and its sorted tensors, sorted: the same for a
  // product and its closed form if no two factors share a dummy name
  using Products = std::vector<std::pair<FunKit::ScalarId, std::multiset<std::string>>>;

  Products times(const Products &products, const FunKit::TensorSum &by, Fixture &f)
  {
    Products result;
    for (const auto &[coefficient, tensors] : products)
      for (const FunKit::TensorTerm &term : by.terms) {
        auto &added = result.emplace_back(f.pool.mul(coefficient, term.coefficient), tensors);
        for (const FunKit::TensorFactor &factor : term.factors) {
          FunKit::TensorTerm single{f.pool.number(1), {factor}, term.dummies, term.momenta};
          added.second.insert(FunKit::to_text({by.momenta, by.free, {single}}, f.pool, *f.setup.theory));
        }
      }
    std::ranges::sort(result);
    return result;
  }

  Products multiplied_out(const std::vector<FunKit::TensorSum> &factors, Fixture &f)
  {
    Products result{{f.pool.number(1), {}}};
    for (const FunKit::TensorSum &factor : factors)
      result = times(result, factor, f);
    return result;
  }

  Products multiplied_out(const std::vector<ClosedTerm> &terms, Fixture &f)
  {
    Products result;
    for (const ClosedTerm &term : terms) {
      std::vector<FunKit::TensorSum> factors = term.lorentz_dirac;
      for (const FunKit::TensorTerm &group : term.groups)
        factors.push_back({{}, {}, {group}});
      for (auto &[coefficient, tensors] : multiplied_out(factors, f))
        result.emplace_back(f.pool.mul(term.coefficient, coefficient), std::move(tensors));
    }
    std::ranges::sort(result);
    return result;
  }

  // The classical vertices, with a dummy name of their own
  std::string three_gluon(const std::string &p, const std::string &q)
  {
    return "f[a1, a2, a3] (delta[mu, nu] (vec[" + p + ", rho] - vec[" + q + ", rho]) + delta[nu, rho] vec[" + q +
           ", mu] - delta[mu, rho] vec[" + p + ", nu])";
  }
  std::string four_gluon(const std::string &e)
  {
    return "f[a1, a2, " + e + "] f[a3, a4, " + e +
           "] (delta[mu, rho] delta[nu, sig] - delta[mu, sig] delta[nu, rho]) + " + "f[a1, a3, " + e + "] f[a2, a4, " +
           e + "] (delta[mu, nu] delta[rho, sig] - delta[mu, sig] delta[nu, rho]) + " + "f[a1, a4, " + e +
           "] f[a2, a3, " + e + "] (delta[mu, nu] delta[rho, sig] - delta[mu, rho] delta[nu, sig])";
  }
} // namespace

TEST_CASE("A closed product is split into its groups and the rest", "[trace][closed_term]")
{
  Fixture f;
  const auto loop =
      f.close({f.sum("k T[a, i1, i2] delta[F1, F2] gamma[mu, d1, d2]", {"a", "mu", "d1", "d2", "i1", "i2", "F1", "F2"}),
               f.sum("g T[b, i2, i1] delta[F2, F1] gamma[nu, d2, d1] delta[a, b]",
                     {"a", "nu", "d1", "d2", "i1", "i2", "F1", "F2"}),
               f.sum("transProj[p - l1, mu, nu]", {"mu", "nu"})});
  REQUIRE(f.text(loop) == "k g | colour: T[colour, a, i1, i2] T[colour, b, i2, i1] delta[colour, a, b] | flavour: "
                          "delta[flavour, F1, F2] delta[flavour, F1, F2] | Lorentz, Dirac: (gamma[mu, d1, d2]) "
                          "(gamma[nu, d2, d1]) (transProj[p - l1, mu, nu])");
}

TEST_CASE("A sum with one group structure is kept", "[trace][closed_term]")
{
  Fixture f;
  const std::vector<std::string> legs{"mu", "nu", "rho", "a1", "a2", "a3"};
  const std::vector factors{f.sum(three_gluon("p", "l1"), legs), f.sum(three_gluon("l1", "p"), legs)};
  const auto closed = f.close(factors);
  REQUIRE(closed.size() == 1);
  REQUIRE(closed[0].groups[0].factors.size() == 2);
  REQUIRE(closed[0].lorentz_dirac.size() == 2);
  REQUIRE(closed[0].lorentz_dirac[0].terms.size() == 4);
  REQUIRE(multiplied_out(closed, f) == multiplied_out(factors, f));

  // A spinor sum too, with its coefficients
  REQUIRE(f.text(f.close(
              {f.sum("k slash[p, d1, d2] + g delta[d1, d2]", {"d1", "d2"}), f.sum("k delta[d2, d1]", {"d1", "d2"})})) ==
          "k | Lorentz, Dirac: (k slash[p, d1, d2] + g delta[d1, d2]) (delta[d2, d1])");
}

TEST_CASE("A sum with several group structures is split into these", "[trace][closed_term]")
{
  Fixture f;
  const std::vector<std::string> legs{"mu", "nu", "rho", "sig", "a1", "a2", "a3", "a4"};
  const std::vector factors{f.sum(four_gluon("ax"), legs), f.sum(four_gluon("ay"), legs)};
  const auto closed = f.close(factors);
  REQUIRE(closed.size() == 9);
  for (const ClosedTerm &term : closed) {
    REQUIRE(term.groups[0].factors.size() == 4);
    REQUIRE(term.groups[0].dummies.size() == 6);
    REQUIRE(term.lorentz_dirac.size() == 2);
    REQUIRE(term.lorentz_dirac[0].terms.size() == 2);
  }
  REQUIRE(multiplied_out(closed, f) == multiplied_out(factors, f));
}

TEST_CASE("Group structures are compared up to dummies, order and the symmetry of delta", "[trace][closed_term]")
{
  Fixture f;
  const auto structures = [&](const std::string &text, const std::vector<std::string> &labels) {
    std::vector<std::string> legs{"mu"};
    legs.insert(legs.end(), labels.begin(), labels.end());
    // The other factor closes the group indices in pairs
    std::string ends;
    for (std::size_t i = 0; i + 1 < labels.size(); i += 2)
      ends += " delta[" + labels[i] + ", " + labels[i + 1] + "]";
    return f.close({f.sum(text, legs), f.sum("vec[p, mu]" + ends, legs)}).size();
  };
  REQUIRE(structures("delta[a1, a2] vec[p, mu] + delta[a2, a1] vec[l1, mu]", {"a1", "a2"}) == 1);
  REQUIRE(structures("f[a1, a2, x] f[a3, a4, x] vec[p, mu] + f[a3, a4, y] f[a1, a2, y] vec[l1, mu]",
                     {"a1", "a2", "a3", "a4"}) == 1);
  REQUIRE(structures("f[a1, a2, x] f[a3, a4, x] vec[p, mu] + f[a1, a3, x] f[a2, a4, x] vec[l1, mu]",
                     {"a1", "a2", "a3", "a4"}) == 2);
  // How the dummies connect the tensors matters: T^x T^y T^x T^y is not T^x T^x T^y T^y
  REQUIRE(structures("T[x, i1, i3] T[y, i3, i4] T[x, i4, i5] T[y, i5, i2] vec[p, mu] + "
                     "T[x, i1, i3] T[x, i3, i4] T[y, i4, i5] T[y, i5, i2] vec[l1, mu]",
                     {"i1", "i2"}) == 2);
}

TEST_CASE("Scalars are collected in the coefficient", "[trace][closed_term]")
{
  Fixture f;
  REQUIRE(f.text(f.close(
              {f.sum("k delta[a1, a2] + g delta[a2, a1]", {"a1", "a2"}), f.sum("2 delta[a1, a2]", {"a1", "a2"})})) ==
          "2 k + 2 g | colour: delta[colour, a1, a2] delta[colour, a1, a2]");
  REQUIRE(f.text(f.close({f.sum("k", {}), f.sum("g sp[p, l1]", {})})) == "k g sp[p, l1]");

  // A factor 0 gives 0, also if its terms cancel; no factors give 1
  REQUIRE(f.text(f.close({f.sum("delta[mu, nu]", {"mu", "nu"}), {{"p", "l1"}, {f.label("mu"), f.label("nu")}, {}}})) ==
          "0");
  REQUIRE(f.text(f.close({f.sum("k delta[a1, a2] - k delta[a2, a1]", {"a1", "a2"}),
                          f.sum("delta[a1, a2]", {"a1", "a2"})})) == "0");
  REQUIRE(f.text(f.close({})) == "1");
}

TEST_CASE("Dummies of different factors stay apart", "[trace][closed_term]")
{
  Fixture f;
  const auto closed =
      f.close({f.sum("f[a1, x, y] f[a2, x, y]", {"a1", "a2"}), f.sum("f[a1, x, y] f[a2, x, y]", {"a1", "a2"})});
  REQUIRE(closed.size() == 1);
  std::vector<int> count(closed[0].groups[0].dummies.size());
  for (const FunKit::TensorFactor &factor : closed[0].groups[0].factors)
    for (const FunKit::Argument &argument : factor.arguments)
      ++count.at(std::get<FunKit::LabelId>(argument));
  REQUIRE(count == std::vector<int>(6, 2));
}

TEST_CASE("Components do not count as indices", "[trace][closed_term]")
{
  Fixture f("[spacetime]\nheat_bath = true\n");
  const auto closed =
      f.close({f.sum("gamma[0, d1, d2]", {"d1", "d2"}), f.sum("vec[p, 0] delta[d1, d2]", {"d1", "d2"})});
  REQUIRE(f.text(closed) == "1 | Lorentz, Dirac: (gamma[0, d1, d2]) (vec[p, 0] delta[d1, d2])");
}

TEST_CASE("Indices that are not contracted are an error", "[trace][closed_term]")
{
  Fixture f;
  // All of them are named, with their type
  try {
    f.close({f.sum("vec[p, mu] vec[p, nu] delta[a1, a2]", {"mu", "nu", "a1", "a2"}), f.sum("vec[p, nu]", {"nu"})});
    FAIL("no error");
  } catch (const FunKit::InputError &error) {
    REQUIRE(std::string(error.what()) ==
            "Cannot trace a product with open indices: mu (Lorentz), a1 (adj(colour)), a2 (adj(colour)).");
  }

  // Labels of different types are different indices, also with the same name
  FunKit::TensorSum other = f.sum("delta[i1, i2]", {"i1", "i2"});
  other.free[0].name = "mu";
  REQUIRE_THROWS_WITH(f.close({f.sum("vec[p, mu]", {"mu"}), other}),
                      ContainsSubstring("mu (Lorentz), mu (fund(colour)), i2 (fund(colour))"));

  // A sum without terms does not hide them
  REQUIRE_THROWS_WITH(f.close({f.sum("vec[p, mu]", {"mu"}), {{"p", "l1"}, {}, {}}}), ContainsSubstring("mu (Lorentz)"));

  const auto vector = f.sum("vec[p, mu]", {"mu"});
  REQUIRE_THROWS_WITH(f.close({vector, vector, vector}),
                      ContainsSubstring("'mu' (Lorentz) is in more than two factors"));
}

TEST_CASE("Factors over different momentum names are an error", "[trace][closed_term]")
{
  Fixture f;
  REQUIRE_THROWS_WITH(f.close({f.sum("vec[p, mu]", {"mu"}), f.sum("vec[p, mu]", {"mu"}, {"p"})}),
                      ContainsSubstring("different momentum names"));
}
