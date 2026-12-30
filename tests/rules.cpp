#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

#include "funkit.hpp"
#include "route/routing.hpp"
#include "rules/rules.hpp"
#include "theory/theory.hpp"

using Catch::Matchers::ContainsSubstring;
using FunKit::LabelId;
using FunKit::Rule;
using LegLabels = std::vector<std::vector<LabelId>>;

namespace
{
  // One input file per process: ctest runs the test cases in parallel
  FunKit::Setup load(const std::string &toml)
  {
    const auto path =
        std::filesystem::temp_directory_path() / ("funkit_rules_test_" + std::to_string(getpid()) + ".toml");
    std::ofstream(path) << "equation = [ { name = \"E\", terms = [ ] } ]\n" << toml;
    return std::get<0>(FunKit::parse(path.string()));
  }

  // Gluons, light and strange quarks (the latter declare their indices in another order), a scalar, and a user
  // object type with a fixed leg
  const std::string theory_toml = R"toml(
[groups.colour]
algebra = "SU"
N = "Nc"
[groups.flavour]
algebra = "SU"
N = "Nf"

[symbols]
parameters = ["k"]
functions = ["ZA[p]", "ZAqbq[p]", "Zq[p]", "Mq[p]", "hS[]"]

[[fields.commuting]]
name = "A"
indices = ["Lorentz", "adj(colour)"]
[[fields.commuting]]
name = "sigma"
[[fields.grassmann]]
pair = ["qb", "q"]
indices = ["Dirac", "fund(colour)", "fund(flavour)"]
[[fields.grassmann]]
pair = ["sb", "s"]
indices = ["fund(flavour)", "Dirac", "fund(colour)"]

[basis.AqbqSimple]
groups = { color = "SU", flavor = "SU" }
legs = [
  { momentum = "p1", indices = ["mu", "a1"], types = ["Lorentz", "adj(color)"] },
  { momentum = "p2", indices = ["d2", "A2", "F2"], types = ["Dirac", "fund(color)", "fund(flavor)"] },
  { momentum = "p3", indices = ["d3", "A3", "F3"], types = ["Dirac", "fund(color)", "fund(flavor)"] },
]
momentum_conservation = { p1 = "-p2 - p3" }
elements = ["T[color, a1, A2, A3] delta[flavor, F2, F3] transProj[p1, mu, rho] (I gamma[rho, d2, d3])"]

[basis.Qbq]
groups = { color = "SU", flavor = "SU" }
legs = [
  { momentum = "p1", indices = ["d1", "A1", "F1"], types = ["Dirac", "fund(color)", "fund(flavor)"] },
  { momentum = "p2", indices = ["d2", "A2", "F2"], types = ["Dirac", "fund(color)", "fund(flavor)"] },
]
names = ["mass", "kinetic"]
elements = ["delta[d1, d2] delta[color, A1, A2] delta[flavor, F1, F2]",
            "I slash[p1, d1, d2] delta[color, A1, A2] delta[flavor, F1, F2]"]

[basis.AA]
groups = { color = "SU" }
legs = [{ momentum = "p1", indices = ["mu", "a1"], types = ["Lorentz", "adj(color)"] },
        { momentum = "p2", indices = ["nu", "a2"], types = ["Lorentz", "adj(color)"] }]
momentum_conservation = { p2 = "-p1" }
elements = ["transProj[p1, mu, nu] delta[a1, a2]"]
)toml";

  const std::string rules_toml = R"toml(
[[rule]]
object = "GammaN"
fields = ["A", "qb", "q"]
basis = "AqbqSimple"
dressings = { 1 = "ZAqbq[pabs[p1]]" }

[[rule]]
object = "GammaN"
fields = ["A", "sb", "s"]
basis = "AqbqSimple"
dressings = { 1 = "ZAqbq[pabs[p1]]" }

[[rule]]
object = "GammaN"
fields = ["qb", "q"]
basis = "Qbq"
groups = { color = "colour", flavor = "flavour" }
dressings = { 2 = "Mq[pabs[p1]]" }

[[rule]]
object = "Propagator"
fields = ["qb", "q"]
basis = "Qbq"
groups = { color = "colour", flavor = "flavour" }
inverse_dressings = { mass = "Zq[pabs[p1]]", 2 = "Mq[pabs[p1]]" }

[[rule]]
object = "Rdot"
fields = ["A", "A"]
basis = "AA"
dressings = { 1 = "RB[k^2, sp[p1, p1]] ZA[k]" }

[[rule]]
object = "GammaN"
fields = ["sigma", "sb", "s"]
legs = [{ momentum = "p1" },
        { momentum = "p2", Dirac = "d2", "fund(colour)" = "A2", "fund(flavour)" = "F2" },
        { momentum = "p3", Dirac = "d3", "fund(colour)" = "A3", "fund(flavour)" = "F3" }]
expr = "hS[] delta[F2, F3]/Sqrt[2 N[flavour]] delta[d2, d3] delta[A2, A3]"
)toml";

  // The rule for this object and these fields, in the order given
  const Rule *rule(const FunKit::Setup &setup, const std::string &object, const std::vector<std::string> &fields)
  {
    std::vector<FunKit::FieldIdx> idx;
    for (const std::string &field : fields)
      idx.push_back(setup.field_to_idx(field));
    for (const Rule &r : setup.theory->rules.rules())
      if (r.object == setup.type_to_idx(object) && r.fields == idx) return &r;
    FAIL("no rule for " << object);
    throw;
  }

  std::string dressing(const FunKit::Setup &setup, const FunKit::RuleTerm &term)
  {
    return term.dressing ? setup.theory->pool.to_text(*term.dressing) : "none";
  }
} // namespace

TEST_CASE("Rules are read and bound", "[rules]")
{
  const FunKit::Setup setup = load(theory_toml + rules_toml);
  const FunKit::Theory &theory = *setup.theory;
  REQUIRE(theory.rules.rules().size() == 6);

  // A basis rule: the kept element with its dressing over p1..pn; labels go leg by leg in the basis' index order
  const Rule &light = *rule(setup, "GammaN", {"A", "qb", "q"});
  REQUIRE(light.basis == theory.find_basis("AqbqSimple"));
  REQUIRE_FALSE(light.inverse);
  REQUIRE(light.terms.size() == 1);
  REQUIRE(light.terms[0].element == 0);
  REQUIRE(dressing(setup, light.terms[0]) == "ZAqbq[sp[p1, p1]^(1/2)]"); // macros are expanded
  REQUIRE(FunKit::to_text(light.terms[0].tensor, theory.pool, theory) ==
          "I T[colour, a1, A2, A3] delta[flavour, F2, F3] transProj[-p2 - p3, mu, rho] gamma[rho, d2, d3]");
  REQUIRE(light.leg_labels == LegLabels{{0, 1}, {2, 3, 4}, {5, 6, 7}});

  // The strange quarks declare (f, d, c): field index 0 is the basis' F2
  const Rule &strange = *rule(setup, "GammaN", {"A", "sb", "s"});
  REQUIRE(strange.leg_labels == LegLabels{{0, 1}, {4, 2, 3}, {7, 5, 6}});
  REQUIRE(dressing(setup, strange.terms[0]) == "ZAqbq[sp[p1, p1]^(1/2)]");

  // The dressing map selects the elements
  const Rule &two_point = *rule(setup, "GammaN", {"qb", "q"});
  REQUIRE(two_point.terms.size() == 1);
  REQUIRE(two_point.terms[0].element == 1);
  REQUIRE(dressing(setup, two_point.terms[0]) == "Mq[sp[p1, p1]^(1/2)]");

  // A propagator: the two-point function, to be inverted
  const Rule &propagator = *rule(setup, "Propagator", {"qb", "q"});
  REQUIRE(propagator.inverse);
  REQUIRE(propagator.terms.size() == 2);
  REQUIRE(dressing(setup, propagator.terms[0]) == "Zq[sp[p1, p1]^(1/2)]");

  REQUIRE(dressing(setup, rule(setup, "Rdot", {"A", "A"})->terms[0]) == "RB[k^2, sp[p1, p1]] ZA[k]");

  // A written-out rule: the legs name their indices by index space
  const Rule &yukawa = *rule(setup, "GammaN", {"sigma", "sb", "s"});
  REQUIRE(yukawa.basis == nullptr);
  REQUIRE(yukawa.terms.size() == 1);
  REQUIRE(yukawa.leg_labels == LegLabels{{}, {0, 1, 2}, {3, 4, 5}}); // the free labels follow the fields' indices
  std::vector<std::string> names;
  for (const FunKit::Label &label : yukawa.terms[0].tensor.free)
    names.push_back(label.name);
  REQUIRE(names == std::vector<std::string>{"F2", "d2", "A2", "F3", "d3", "A3"});
  REQUIRE(FunKit::to_text(yukawa.terms[0].tensor, theory.pool, theory) ==
          "2^(1/2) hS[]/(2 Nf^(1/2)) delta[flavour, F2, F3] delta[d2, d3] delta[colour, A2, A3]");
}

TEST_CASE("Rule errors", "[rules]")
{
  const auto fails = [](const std::string &rule_toml, const std::string &message) {
    INFO(rule_toml);
    REQUIRE_THROWS_WITH(load(theory_toml + rule_toml), ContainsSubstring(message));
  };
  const std::string light = "[[rule]]\nobject = \"GammaN\"\nfields = [\"A\", \"qb\", \"q\"]\n";

  fails("[[rule]]\nobject = \"Foo\"\nfields = [\"A\"]\nbasis = \"AA\"\n",
        "In rule 1 (Foo of A): 'Foo' is not an object type");
  fails("[[rule]]\nobject = \"Field\"\nfields = [\"A\"]\nbasis = \"AA\"\n",
        "In rule 1 (Field of A): rules are for Propagator, GammaN, Phidot, R, Rdot, S and the types in [objects]");
  fails("[[rule]]\nobject = \"GammaN\"\nfields = [\"A\", \"B\"]\nbasis = \"AA\"\n", "Unknown field name: B");
  fails(light + "basis = \"AqbqSimple\"\ndressings = { 1 = \"1\" }\n[[rule]]\nobject = \"GammaN\"\nfields = [\"A\", "
                "\"q\", \"qb\"]\nbasis = \"AqbqSimple\"\ndressings = { 1 = \"1\" }\n",
        "In rule 2 (GammaN of A, q, qb): rule 1 is already for this object and these fields");
  fails(light, "In rule 1 (GammaN of A, qb, q): give either 'basis' or 'expr'");
  fails(light + "basis = \"AqbqSimple\"\nexpr = \"1\"\n", "give either 'basis' or 'expr'");
  fails(light + "basis = \"Nope\"\n", "there is no basis 'Nope'");
  fails(light + "basis = \"AqbqSimple\"\n",
        "In rule 1 (GammaN of A, qb, q): give 'dressings': the kept elements and their dressings.");
  fails("[[rule]]\nobject = \"Propagator\"\nfields = [\"A\", \"A\"]\nbasis = \"AA\"\n",
        "give 'inverse_dressings': the kept elements and the dressings of the two-point function.");
  fails(light + "basis = \"AqbqSimple\"\ndressings = { 2 = \"1\" }\n",
        "In 'dressings': basis 'AqbqSimple' has no element '2' (it has: 1).");
  fails(light + "basis = \"AqbqSimple\"\ndressings = { x = \"1\" }\n",
        "In 'dressings': basis 'AqbqSimple' has no element 'x' (it has: 1).");
  fails("[[rule]]\nobject = \"Rdot\"\nfields = [\"qb\", \"q\"]\nbasis = \"Qbq\"\n"
        "groups = { color = \"colour\" }\ndressings = { 2 = \"1\", kinetic = \"1\" }\n",
        "'dressings' names the element 'kinetic' twice.");
  fails(light + "basis = \"AqbqSimple\"\ninverse_dressings = { 1 = \"1\" }\n",
        "'inverse_dressings' is only for a Propagator");
  fails("[[rule]]\nobject = \"Propagator\"\nfields = [\"A\", \"A\"]\nbasis = \"AA\"\ndressings = { 1 = \"1\" }\n",
        "a Propagator takes 'inverse_dressings', the dressings of the two-point function, not 'dressings'");
  fails(light + "basis = \"AqbqSimple\"\ndressings = { 1 = \"ZA[l]\" }\n", "'l'");
  fails("[[rule]]\nobject = \"GammaN\"\nfields = [\"A\", \"A\"]\nbasis = \"Qbq\"\n", "In rule 1 (GammaN of A, A):");
  fails(light + "basis = \"AqbqSimple\"\nkeep = [1]\n", "keep");

  const std::string yukawa = "[[rule]]\nobject = \"GammaN\"\nfields = [\"sigma\", \"qb\", \"q\"]\n";
  const std::string legs2 = "{ momentum = \"p2\", Dirac = \"d2\", \"fund(colour)\" = \"A2\", \"fund(flavour)\" = "
                            "\"F2\" }";
  fails(yukawa + "legs = [{ momentum = \"p1\" }, " + legs2 + "]\nexpr = \"1\"\n", "3 fields, but 2 legs");
  fails(yukawa + "legs = [{ momentum = \"p1\" }, " + legs2 +
            ", { momentum = \"p3\", Dirac = \"d3\", \"fund(colour)\" = \"A3\" }]\nexpr = \"1\"\n",
        "leg 3 (q) does not name its fund(flavour) index");
  fails(yukawa + "legs = [{ momentum = \"p1\", Lorentz = \"mu\" }, " + legs2 +
            ", { momentum = \"p3\", Dirac = \"d3\", \"fund(colour)\" = \"A3\", \"fund(flavour)\" = \"F3\" }]\n"
            "expr = \"1\"\n",
        "leg 1 (sigma) has no Lorentz index");
  fails(yukawa + "legs = [{ }, " + legs2 +
            ", { momentum = \"p3\", Dirac = \"d3\", \"fund(colour)\" = \"A3\", \"fund(flavour)\" = \"F3\" }]\n"
            "expr = \"1\"\n",
        "leg 1 (sigma) needs a 'momentum'");
  fails(yukawa + "legs = [{ momentum = \"p1\", colour = \"A1\" }, " + legs2 +
            ", { momentum = \"p3\", Dirac = \"d3\", colour = \"A3\", flavour = \"F3\" }]\nexpr = \"1\"\n",
        "leg 1 (sigma) has no colour index");
  fails(yukawa + "legs = [{ momentum = \"p1\" }, " + legs2 +
            ", { momentum = \"p3\", Dirac = \"d3\", colour = \"A3\", \"fund(colour)\" = \"A4\", flavour = \"F3\" }]\n"
            "expr = \"1\"\n",
        "leg 3 (q) names its fund(colour) index twice: as 'colour' and as 'fund(colour)'");
  fails(yukawa + "expr = \"1\"\n", "'expr' needs 'legs'");
  fails(yukawa + "legs = []\nexpr = \"1\"\ndressings = { 1 = \"1\" }\n", "dressings");

  // The name of a group is short for its representation, unless the field has several of them
  const std::string mixed = "[groups.colour]\nalgebra = \"SU\"\nN = 3\n[[fields.commuting]]\nname = \"X\"\n"
                            "indices = [\"adj(colour)\", \"fund(colour)\"]\n[[rule]]\nobject = \"GammaN\"\n"
                            "fields = [\"X\", \"X\"]\nexpr = \"delta[a, b] delta[i, j]\"\n";
  const std::string second = "{ momentum = \"p2\", \"adj(colour)\" = \"b\", \"fund(colour)\" = \"j\" }]\n";
  REQUIRE_NOTHROW(
      load(mixed + "legs = [{ momentum = \"p1\", \"adj(colour)\" = \"a\", \"fund(colour)\" = \"i\" }, " + second));
  REQUIRE_THROWS_WITH(load(mixed + "legs = [{ momentum = \"p1\", colour = [\"a\", \"i\"] }, " + second),
                      ContainsSubstring("leg 1 (X) has several colour indices: write \"adj(colour)\" or "
                                        "\"fund(colour)\" instead of 'colour'"));

  // Rules need to know what the indices of their fields range over
  REQUIRE_THROWS_WITH(
      load("[[fields.commuting]]\nname = \"A\"\nindices = [\"v\"]\n[basis.B]\nlegs = [{ momentum = \"p1\", indices = "
           "[], types = [] }]\nelements = [\"1\"]\n[[rule]]\nobject = \"GammaN\"\nfields = [\"A\"]\n"
           "basis = \"B\"\n"),
      ContainsSubstring("The field 'A' has the index 'v', which is not an index space"));
}

namespace
{
  // A four-quark rule and a three-gluon rule besides the others
  const std::string more_rules_toml = R"toml(
[basis.Qbqbqq]
groups = { color = "SU", flavor = "SU" }
legs = [
  { momentum = "p1", indices = ["d1", "A1", "F1"], types = ["Dirac", "fund(color)", "fund(flavor)"] },
  { momentum = "p2", indices = ["d2", "A2", "F2"], types = ["Dirac", "fund(color)", "fund(flavor)"] },
  { momentum = "p3", indices = ["d3", "A3", "F3"], types = ["Dirac", "fund(color)", "fund(flavor)"] },
  { momentum = "p4", indices = ["d4", "A4", "F4"], types = ["Dirac", "fund(color)", "fund(flavor)"] },
]
elements = ["delta[d1, d3] delta[d2, d4] delta[color, A1, A3] delta[color, A2, A4] delta[flavor, F1, F3] delta[flavor, F2, F4]"]

[basis.AAA]
groups = { color = "SU" }
legs = [{ momentum = "p1", indices = ["mu", "a1"], types = ["Lorentz", "adj(color)"] },
        { momentum = "p2", indices = ["nu", "a2"], types = ["Lorentz", "adj(color)"] },
        { momentum = "p3", indices = ["rho", "a3"], types = ["Lorentz", "adj(color)"] }]
elements = ["f[a1, a2, a3] delta[mu, nu] vec[p1, rho]"]

[[rule]]
object = "GammaN"
fields = ["qb", "qb", "q", "q"]
basis = "Qbqbqq"
groups = { color = "colour", flavor = "flavour" }
dressings = { 1 = "k^2" }

[[rule]]
object = "GammaN"
fields = ["A", "A", "A"]
basis = "AAA"
dressings = { 1 = "ZA[pabs[p1]]" }
)toml";

  FunKit::Object object(const FunKit::Setup &setup, const std::string &type, const std::vector<std::string> &fields)
  {
    FunKit::Object result{setup.type_to_idx(type), {}};
    for (std::size_t l = 0; l < fields.size(); ++l)
      result.legs.push_back({setup.field_to_idx(fields[l]), static_cast<FunKit::Idx>(l + 1)});
    return result;
  }

  // One external momentum and one loop momentum
  const FunKit::MomentumSpace space{{"p", "l1"}, {false, false}, 1};

  // Leg momenta given by their coefficients of p and l1
  std::vector<FunKit::Momentum> momenta(const std::vector<std::pair<int, int>> &coefficients)
  {
    std::vector<FunKit::Momentum> result;
    for (const auto &[p, l] : coefficients)
      result.push_back({{FunKit::Rational(p), FunKit::Rational(l)}});
    return result;
  }

  // The match of an object whose leg momenta do not matter
  std::optional<FunKit::RuleMatch> match(const FunKit::Setup &setup, const std::string &type,
                                         const std::vector<std::string> &fields)
  {
    const std::vector<FunKit::Momentum> any(fields.size(), momenta({{1, 0}})[0]);
    return setup.theory->rules.match(setup, object(setup, type, fields), any, space, {});
  }

  // The sign of a permutation of the Grassmann legs: (-1)^(number of inversions)
  int parity(const std::vector<FunKit::PosIdx> &legs, const std::vector<bool> &grassmann)
  {
    int sign = 1;
    for (std::size_t i = 0; i < legs.size(); ++i)
      for (std::size_t j = i + 1; j < legs.size(); ++j)
        if (grassmann[i] && grassmann[j] && legs[i] > legs[j]) sign = -sign;
    return sign;
  }
} // namespace

TEST_CASE("Objects matched to rules", "[rules]")
{
  const FunKit::Setup setup = load(theory_toml + rules_toml + more_rules_toml);

  // The quark-gluon vertex in some leg orders: each leg's rule leg, and the sign of reordering the quarks
  const Rule &light = *rule(setup, "GammaN", {"A", "qb", "q"});
  const auto in_order = match(setup, "GammaN", {"A", "qb", "q"});
  REQUIRE(in_order);
  REQUIRE(in_order->rule == &light);
  REQUIRE(in_order->legs == std::vector<FunKit::PosIdx>{0, 1, 2});
  REQUIRE(in_order->sign == 1);
  const auto swapped = match(setup, "GammaN", {"q", "A", "qb"});
  REQUIRE(swapped->legs == std::vector<FunKit::PosIdx>{2, 0, 1});
  REQUIRE(swapped->sign == -1);
  REQUIRE(match(setup, "GammaN", {"qb", "q", "A"})->sign == 1);

  // Every order of the four-quark vertex: equal fields keep their order, the sign is the permutation's
  std::vector<std::string> fields{"q", "q", "qb", "qb"};
  std::size_t orders = 0;
  do {
    INFO(fields[0] << " " << fields[1] << " " << fields[2] << " " << fields[3]);
    const auto found = match(setup, "GammaN", fields);
    REQUIRE(found);
    REQUIRE(found->legs.size() == 4);
    std::vector<FunKit::PosIdx> qb_legs, q_legs;
    for (std::size_t l = 0; l < 4; ++l) {
      REQUIRE(setup.idx_to_field(found->rule->fields[found->legs[l]]) == fields[l]);
      (fields[l] == "qb" ? qb_legs : q_legs).push_back(found->legs[l]);
    }
    REQUIRE(qb_legs == std::vector<FunKit::PosIdx>{0, 1});
    REQUIRE(q_legs == std::vector<FunKit::PosIdx>{2, 3});
    REQUIRE(found->sign == parity(found->legs, {true, true, true, true}));
    ++orders;
  } while (std::ranges::next_permutation(fields).found);
  REQUIRE(orders == 6);
  REQUIRE(match(setup, "GammaN", {"qb", "q", "qb", "q"})->sign == -1);

  // Equal bosonic fields keep their order, with sign +1
  const auto gluons = match(setup, "GammaN", {"A", "A", "A"});
  REQUIRE(gluons->legs == std::vector<FunKit::PosIdx>{0, 1, 2});
  REQUIRE(gluons->sign == 1);

  // No rule for this content, or for this object type
  REQUIRE_FALSE(match(setup, "GammaN", {"A", "A"}));
  REQUIRE_FALSE(match(setup, "Rdot", {"qb", "q"}));
  REQUIRE(match(setup, "Propagator", {"q", "qb"})->sign == -1);
}

namespace
{
  // Two rules for the four-gluon vertex, the second only for the momenta (q1, q2, -q1, -q2) with a loop momentum in q2,
  // and a rule for the four-quark vertex with momenta (p1, p2, -p1, -p2)
  const std::string tadpole_legs = R"toml(
legs = [{ momentum = "q1", Lorentz = "mu1", "adj(colour)" = "a1" }, { momentum = "q2", Lorentz = "mu2", "adj(colour)" = "a2" },
        { momentum = "q3", Lorentz = "mu3", "adj(colour)" = "a3" }, { momentum = "q4", Lorentz = "mu4", "adj(colour)" = "a4" }]
)toml";
  const std::string four_gluons = "[[rule]]\nobject = \"GammaN\"\nfields = [\"A\", \"A\", \"A\", \"A\"]" +
                                  tadpole_legs +
                                  "expr = \"delta[mu1, mu3] delta[mu2, mu4] delta[a1, a3] delta[a2, a4]\"\n";
  const std::string at_tadpole = "when = { momentum = { q3 = \"-q1\", q4 = \"-q2\" }, loop = [\"q2\"] }\n";
} // namespace

TEST_CASE("Rules for objects with fixed legs", "[rules]")
{
  using Legs = std::vector<FunKit::PosIdx>;
  const std::string quarks = R"toml(
{ momentum = "p1", Dirac = "d1", "fund(colour)" = "A1", "fund(flavour)" = "F1" },
{ momentum = "p2", Dirac = "d2", "fund(colour)" = "A2", "fund(flavour)" = "F2" })toml";
  const std::string expr = "expr = \"delta[d1, d2] delta[A1, A2] delta[F1, F2]\"\n";
  // The flow of sigma, and that of q
  const std::string sigma_flow = "[[rule]]\nobject = \"Phidot\"\nfields = [\"qb\", \"q\", \"sigma\"]\nlegs = [" +
                                 quarks + ", { momentum = \"p3\" }]\n" + expr;
  const std::string q_flow = "[[rule]]\nobject = \"Phidot\"\nfields = [\"sigma\", \"qb\", \"q\"]\n" +
                             ("legs = [{ momentum = \"p3\" }, " + quarks) + "]\n" + expr;

  SECTION("The last leg is matched to the last field, the others in any order")
  {
    const FunKit::Setup setup = load(theory_toml + sigma_flow + q_flow);
    const auto sigma = match(setup, "Phidot", {"q", "qb", "sigma"});
    REQUIRE(sigma);
    CHECK(sigma->rule == &setup.theory->rules.rules()[0]);
    CHECK(sigma->legs == Legs{1, 0, 2});
    CHECK(sigma->sign == -1);
    const auto q = match(setup, "Phidot", {"qb", "sigma", "q"});
    REQUIRE(q);
    CHECK(q->rule == &setup.theory->rules.rules()[1]);
    CHECK(q->legs == Legs{1, 0, 2});
    CHECK(q->sign == 1);
    CHECK_FALSE(match(setup, "Phidot", {"sigma", "q", "qb"})); // the flow of qb
  }

  SECTION("Equal fields")
  {
    const std::string scalars =
        "fields = [\"sigma\", \"sigma\", \"sigma\"]\nlegs = [{ momentum = \"q1\" }, "
        "{ momentum = \"q2\" }, { momentum = \"q3\" }]\nwhen = { momentum = { q3 = \"-q1\" } }\n"
        "expr = \"hS[]\"\n";
    const FunKit::Setup setup =
        load(theory_toml + "[[rule]]\nobject = \"Phidot\"\n" + scalars + "[[rule]]\nobject = \"GammaN\"\n" + scalars);
    const auto at = [&](const std::string &type, const std::vector<std::pair<int, int>> &legs) {
      return setup.theory->rules.match(setup, object(setup, type, {"sigma", "sigma", "sigma"}), momenta(legs), space,
                                       {});
    };
    REQUIRE(at("Phidot", {{0, 0}, {1, 0}, {-1, 0}}));
    CHECK(at("Phidot", {{0, 0}, {1, 0}, {-1, 0}})->legs == Legs{1, 0, 2});
    // The last leg would have to change its place
    CHECK_FALSE(at("Phidot", {{1, 0}, {-1, 0}, {0, 0}}));
    CHECK(at("GammaN", {{1, 0}, {-1, 0}, {0, 0}}));
  }

  SECTION("Several fixed legs")
  {
    std::string rule = q_flow;
    rule.replace(rule.find("Phidot"), 6, "V");
    const FunKit::Setup setup = load("[objects]\ncorrelators = [\"V\"]\nfixed_legs = { V = 2 }\n" + theory_toml + rule);
    CHECK(match(setup, "V", {"sigma", "qb", "q"}));
    CHECK_FALSE(match(setup, "V", {"sigma", "q", "qb"}));
    CHECK_FALSE(match(setup, "V", {"qb", "sigma", "q"}));

    // Of equal fields too: the momenta fit the rule only with the last two legs exchanged
    const FunKit::Setup scalars = load("[objects]\ncorrelators = [\"V\"]\nfixed_legs = { V = 2 }\n" + theory_toml +
                                       "[[rule]]\nobject = \"V\"\nfields = [\"sigma\", \"sigma\", \"sigma\"]\n"
                                       "legs = [{ momentum = \"q1\" }, { momentum = \"q2\" }, { momentum = \"q3\" }]\n"
                                       "when = { momentum = { q3 = \"-q1\" } }\nexpr = \"hS[]\"\n");
    const auto at = [&](const std::vector<std::pair<int, int>> &legs) {
      return scalars.theory->rules.match(scalars, object(scalars, "V", {"sigma", "sigma", "sigma"}), momenta(legs),
                                         space, {});
    };
    CHECK(at({{1, 0}, {0, 0}, {-1, 0}}));
    CHECK_FALSE(at({{1, 0}, {-1, 0}, {0, 0}}));
  }

  SECTION("Rules that differ in the order of the other fields only")
  {
    std::string again = sigma_flow;
    again.replace(again.find("\"qb\", \"q\""), 9, "\"q\", \"qb\"");
    REQUIRE_THROWS_WITH(
        load(theory_toml + sigma_flow + again),
        ContainsSubstring("In rule 2 (Phidot of q, qb, sigma): rule 1 is already for this object and these fields"));
  }
}

TEST_CASE("Rules for some momenta only", "[rules]")
{
  const auto four = [](const FunKit::Setup &setup, const std::vector<std::pair<int, int>> &legs) {
    return setup.theory->rules.match(setup, object(setup, "GammaN", {"A", "A", "A", "A"}), momenta(legs), space, {});
  };

  SECTION("Equal legs are ordered such that the rule applies")
  {
    const FunKit::Setup setup = load(theory_toml + four_gluons + at_tadpole);
    using Legs = std::vector<FunKit::PosIdx>;
    REQUIRE(four(setup, {{1, 0}, {0, 1}, {-1, 0}, {0, -1}})->legs == Legs{0, 1, 2, 3});
    REQUIRE(four(setup, {{0, 1}, {1, 0}, {0, -1}, {-1, 0}})->legs == Legs{1, 0, 3, 2}); // the loop leg is not q1
    REQUIRE(four(setup, {{1, 0}, {-1, 0}, {0, 1}, {0, -1}})->legs == Legs{0, 2, 1, 3});
    REQUIRE_FALSE(four(setup, {{1, 0}, {1, 0}, {-1, 1}, {-1, -1}})); // no two of them are opposite
    REQUIRE_FALSE(four(setup, {{1, 0}, {1, 0}, {-1, 0}, {-1, 0}}));  // no loop momentum
  }

  SECTION("A leg has a loop momentum in it whatever its sign and the other momenta in it")
  {
    const FunKit::Setup setup = load(theory_toml + four_gluons + at_tadpole);
    using Legs = std::vector<FunKit::PosIdx>;
    REQUIRE(four(setup, {{1, 0}, {0, -1}, {-1, 0}, {0, 1}})->legs == Legs{0, 1, 2, 3});
    REQUIRE(four(setup, {{0, -1}, {1, 0}, {0, 1}, {-1, 0}})->legs == Legs{1, 0, 3, 2});
    REQUIRE(four(setup, {{1, -1}, {1, 0}, {-1, 1}, {-1, 0}})->legs == Legs{1, 0, 3, 2});
    // The other legs may have one too
    REQUIRE(four(setup, {{1, 1}, {0, 1}, {-1, -1}, {0, -1}})->legs == Legs{0, 1, 2, 3});
  }

  SECTION("Only the loop momenta")
  {
    const FunKit::Setup setup = load(theory_toml + four_gluons + "when = { loop = [\"q1\", \"q2\"] }\n");
    using Legs = std::vector<FunKit::PosIdx>;
    REQUIRE(four(setup, {{1, 0}, {-1, 0}, {0, 1}, {0, -1}})->legs == Legs{2, 3, 0, 1});
    REQUIRE_FALSE(four(setup, {{1, 0}, {-1, 0}, {1, 0}, {-1, 0}}));
  }

  SECTION("The rule without conditions is for all other momenta")
  {
    for (const std::string &rules : {four_gluons + four_gluons + at_tadpole, four_gluons + at_tadpole + four_gluons}) {
      const FunKit::Setup setup = load(theory_toml + rules);
      const auto at = four(setup, {{1, 0}, {0, 1}, {-1, 0}, {0, -1}});
      const auto elsewhere = four(setup, {{1, 0}, {1, 0}, {-1, 1}, {-1, -1}});
      REQUIRE_FALSE(at->rule->conditions.empty());
      REQUIRE(elsewhere->rule->conditions.empty());
      REQUIRE(elsewhere->legs == std::vector<FunKit::PosIdx>{0, 1, 2, 3});
    }
  }

  SECTION("Exchanging Grassmann legs gives a sign")
  {
    std::string rules = more_rules_toml;
    rules.insert(rules.find("dressings = { 1 = \"k^2\" }"), "when = { momentum = { p3 = \"-p1\", p4 = \"-p2\" } }\n");
    const FunKit::Setup setup = load(theory_toml + rules);
    const auto four_quarks = [&](const std::vector<std::pair<int, int>> &legs) {
      return setup.theory->rules.match(setup, object(setup, "GammaN", {"qb", "qb", "q", "q"}), momenta(legs), space,
                                       {});
    };
    REQUIRE(four_quarks({{1, 0}, {0, 1}, {-1, 0}, {0, -1}})->sign == 1);
    const auto exchanged = four_quarks({{1, 0}, {0, 1}, {0, -1}, {-1, 0}});
    REQUIRE(exchanged->legs == std::vector<FunKit::PosIdx>{0, 1, 3, 2});
    REQUIRE(exchanged->sign == -1);
  }

  SECTION("Two rules for the same momenta")
  {
    const FunKit::Setup setup =
        load(theory_toml + four_gluons + at_tadpole + four_gluons + "when = { momentum = { q3 = \"-q1\" } }\n");
    REQUIRE(four(setup, {{1, 0}, {1, 0}, {-1, 0}, {-1, 0}})->rule == &setup.theory->rules.rules()[1]);
    REQUIRE_THROWS_WITH(four(setup, {{1, 0}, {0, 1}, {-1, 0}, {0, -1}}),
                        ContainsSubstring("Both rule 1 and rule 2 apply to GammaN of (A, A, A, A) with the momenta "
                                          "(p, l1, -p, -l1)"));
  }
}

TEST_CASE("Sets of rules", "[rules]")
{
  const FunKit::Setup setup = load(theory_toml + rules_toml + four_gluons + four_gluons + "set = \"tadpole\"\n" +
                                   at_tadpole + four_gluons + "set = \"other\"\n");
  const FunKit::RuleTable &rules = setup.theory->rules;
  const auto four = [&](const std::vector<std::pair<int, int>> &legs, const std::vector<std::string> &names) {
    return rules.match(setup, object(setup, "GammaN", {"A", "A", "A", "A"}), momenta(legs), space, {names});
  };
  const std::vector<std::pair<int, int>> tadpole{{1, 0}, {0, 1}, {-1, 0}, {0, -1}},
      other{{1, 0}, {1, 0}, {-1, 1}, {-1, -1}};

  // They are used only if asked for, and then replace the one in no set
  REQUIRE(four(tadpole, {})->rule->set.empty());
  REQUIRE(four(tadpole, {"tadpole"})->rule->set == "tadpole");
  REQUIRE(four(tadpole, {"other"})->rule->set == "other");
  REQUIRE_FALSE(four(other, {"tadpole"})); // for all momenta
  // Several sets together
  REQUIRE(four(tadpole, {"tadpole", "other"})->rule->set == "tadpole");
  REQUIRE(four(other, {"tadpole", "other"})->rule->set == "other");
  // Objects without a rule in that set have the one in no set
  const auto quarks = rules.match(setup, object(setup, "GammaN", {"A", "qb", "q"}), momenta({{1, 0}, {0, 1}, {-1, -1}}),
                                  space, {std::vector<std::string>{"tadpole"}});
  REQUIRE(quarks->rule->set.empty());
}

TEST_CASE("Rules for some equations", "[rules]")
{
  const std::string tadpole = four_gluons + at_tadpole;
  const FunKit::Setup setup = load(theory_toml + four_gluons + four_gluons + "set = \"a\"\n" + four_gluons +
                                   "set = \"b\"\n" + tadpole + "set = \"c\"\n" + tadpole + "set = \"tadpole\"\n");
  FunKit::RuleTable rules;
  for (FunKit::Rule rule : setup.theory->rules.rules()) {
    if (rule.set == "a") rule.equations = {"ZA", "ZA3"};
    if (rule.set == "b" || rule.set == "c") rule.equations = {"ZA4"};
    if (!rule.equations.empty()) rule.set.clear();
    rules.add(std::move(rule));
  }
  // The position of the rule that is used
  const auto used = [&](const std::string &equation, const std::vector<std::string> &sets = {}, bool at_loop = true) {
    const std::vector<std::pair<int, int>> legs =
        at_loop ? std::vector<std::pair<int, int>>{{1, 0}, {0, 1}, {-1, 0}, {0, -1}}
                : std::vector<std::pair<int, int>>{{1, 0}, {1, 0}, {-1, 1}, {-1, -1}};
    const auto match =
        rules.match(setup, object(setup, "GammaN", {"A", "A", "A", "A"}), momenta(legs), space, {sets, equation});
    REQUIRE(match);
    return match->rule - rules.rules().data();
  };
  CHECK(used("ZA") == 1);
  CHECK(used("ZA3") == 1);
  CHECK(used("Zc") == 0);
  CHECK(used("") == 0);
  // Together with 'when' and with a set
  CHECK(used("ZA4") == 3);
  CHECK(used("ZA4", {}, false) == 2);
  CHECK(used("Zc", {"tadpole"}) == 4);
  CHECK(used("ZA", {"tadpole"}) == 1);
}

TEST_CASE("Errors in the sets and momenta of rules", "[rules]")
{
  const auto fails = [](const std::string &rule_toml, const std::string &message) {
    INFO(rule_toml);
    REQUIRE_THROWS_WITH(load(theory_toml + rule_toml), ContainsSubstring(message));
  };
  fails(four_gluons + "set = \"\"\n", "'set' is empty");
  fails(four_gluons + "set = \"t\"\n" + four_gluons + "set = \"t\"\n",
        "rule 1 is already for this object and these fields");
  fails(four_gluons + at_tadpole + four_gluons + at_tadpole, "rule 1 is already for this object and these fields");
  fails(four_gluons + "equations = [\"a\", \"b\"]\n" + four_gluons + "equations = [\"b\"]\n",
        "rule 1 is already for this object and these fields in the equation 'b'.");
  fails(four_gluons + "equations = [\"a\", \"a\"]\n", "'equations' names 'a' twice");
  fails(four_gluons + "equations = []\n", "'equations' is empty");
  fails(four_gluons + "equations = [\"a\"]\nset = \"b\"\n", "give either 'set' or 'equations', not both");
  fails(four_gluons + "when = { momentum = { p3 = \"-q1\" } }\n",
        "'momentum' in 'when' names 'p3', which is not one of the leg momenta q1, q2, q3, q4");
  fails(four_gluons + "when = { momentum = { q3 = \"-p1\" } }\n", "'p1'");
  fails(four_gluons + "when = { loop = [\"p2\"] }\n",
        "'loop' in 'when' names 'p2', which is not one of the leg momenta q1, q2, q3, q4");
  fails(four_gluons + "when = { loop = [\"q2\", \"q2\"] }\n", "'loop' in 'when' names 'q2' twice");
  fails(four_gluons + "when = { momenta = { q3 = \"-q1\" } }\n", "Unknown key 'momenta' in 'when'");
  fails(four_gluons + "when = \"tadpole\"\n", "'when' must be a table");
  for (const std::string empty : {"{}", "{ loop = [] }", "{ momentum = {} }"})
    fails(four_gluons + "when = " + empty + "\n", "'when' has no condition");
  fails("[[rule]]\nobject = \"Propagator\"\nfields = [\"A\", \"A\"]\nbasis = \"AA\"\nwhen = { loop = [\"p1\"] }\n"
        "inverse_dressings = { 1 = \"1\" }\n",
        "a Propagator takes no 'when'");
}
