#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <unistd.h>
#include <vector>

#include "expr/parser.hpp"
#include "funkit.hpp"
#include "theory/bound_basis.hpp"
#include "theory/theory.hpp"

using Catch::Matchers::ContainsSubstring;
using FunKit::Basis;
using FunKit::GroupId;
using FunKit::IndexKey;
using FunKit::IndexSpace;
using FunKit::Label;
using Positions = std::vector<std::vector<FunKit::PosIdx>>;

namespace
{
  // One input file per process: ctest runs the test cases in parallel
  FunKit::Setup load(const std::string &toml)
  {
    const auto path =
        std::filesystem::temp_directory_path() / ("funkit_bound_basis_test_" + std::to_string(getpid()) + ".toml");
    std::ofstream(path) << "equation = [ { name = \"E\", terms = [ ] } ]\n" << toml;
    return std::get<0>(FunKit::parse(path.string()));
  }

  // Colour and flavour, an SO group, an explicit SU(2), and quarks that differ in their indices: strange quarks list
  // them in another order, leptons lack flavour, and o-quarks carry custodial instead of flavour
  const std::string theory_toml = R"toml(
[groups.colour]
algebra = "SU"
N = "Nc"
[groups.flavour]
algebra = "SU"
N = "Nf"
[groups.custodial]
algebra = "SO"
N = 4
[groups.isospin]
algebra = "SU"
N = 2
explicit = true

[symbols]
parameters = ["k"]
[macros]
"Tf[a_, b_]" = "delta[a, b]"

[[fields.commuting]]
name = "A"
indices = ["Lorentz", "adj(colour)"]
[[fields.grassmann]]
pair = ["qb", "q"]
indices = ["Dirac", "fund(colour)", "fund(flavour)"]
[[fields.grassmann]]
pair = ["sb", "s"]
indices = ["fund(flavour)", "Dirac", "fund(colour)"]
[[fields.grassmann]]
pair = ["lb", "l"]
indices = ["Dirac", "fund(colour)"]
[[fields.grassmann]]
pair = ["ob", "o"]
indices = ["Dirac", "fund(colour)", "fund(custodial)"]
)toml";

  // The quark-gluon vertex basis of TensorBases, reduced to one element, and a quark two-point basis whose legs
  // alone cannot tell colour from flavour
  const std::string bases_toml = R"toml(
[basis.AqbqSimple]
fields = ["A", "qb", "q"]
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
elements = ["delta[d1, d2] delta[color, A1, A2] delta[flavor, F1, F2] N[color]"]
)toml";

  // A two-leg Lorentz basis B with the given elements and leg names
  std::string lorentz_basis(const std::string &elements, const std::string &p1 = "p1", const std::string &mu = "mu",
                            const std::string &groups = "")
  {
    return "[basis.B]\n" + groups + "legs = [{ momentum = \"" + p1 + "\", indices = [\"" + mu +
           "\"], types = [\"Lorentz\"] },\n"
           "        { momentum = \"p2\", indices = [\"nu\"], types = [\"Lorentz\"] }]\n"
           "elements = [" +
           elements + "]\n";
  }

  struct Fixture {
    FunKit::Setup setup;
    const FunKit::Theory &theory;
    GroupId colour, flavour, custodial;

    explicit Fixture(const std::string &extra = "")
        : setup(load(theory_toml + bases_toml + extra)), theory(*setup.theory), colour(*theory.find_group("colour")),
          flavour(*theory.find_group("flavour")), custodial(*theory.find_group("custodial"))
    {
    }

    const Basis &basis(const std::string &name) const
    {
      const Basis *found = theory.find_basis(name);
      REQUIRE(found);
      return *found;
    }

    FunKit::BasisFit fit(const std::string &basis_name, const std::vector<std::string> &fields,
                         const std::map<std::string, std::string> &given = {}) const
    {
      std::vector<FunKit::FieldIdx> indices;
      for (const std::string &field : fields)
        indices.push_back(setup.field_to_idx(field));
      return FunKit::fit_basis(basis(basis_name), setup, indices, given);
    }
  };

  std::string canonical(const std::string &text) { return FunKit::to_text(FunKit::parse_expr(text)); }
} // namespace

TEST_CASE("Basis fitted to the fields at its legs", "[basis][bind]")
{
  const Fixture f;

  // Strange quarks fit the quark legs: the basis' fields are documentation, and indices match by type
  const auto strange = f.fit("AqbqSimple", {"A", "sb", "s"});
  REQUIRE(strange.groups == std::vector<GroupId>{f.colour, f.flavour});
  REQUIRE(strange.indices == Positions{{0, 1}, {1, 2, 0}, {1, 2, 0}});

  const auto light = f.fit("AqbqSimple", {"A", "qb", "q"});
  REQUIRE(light.groups == std::vector<GroupId>{f.colour, f.flavour});
  REQUIRE(light.indices == Positions{{0, 1}, {0, 1, 2}, {0, 1, 2}});

  // The quark legs alone cannot tell colour from flavour; naming one settles the other
  REQUIRE_THROWS_WITH(
      f.fit("Qbq", {"qb", "q"}),
      ContainsSubstring("Basis 'Qbq' cannot tell which group 'color' stands for from the fields qb, q; name "
                        "it in 'groups', there or in [basis_groups]."));
  const auto named = f.fit("Qbq", {"sb", "s"}, {{"color", "colour"}});
  REQUIRE(named.groups == std::vector<GroupId>{f.colour, f.flavour});
  REQUIRE(named.indices == Positions{{1, 2, 0}, {1, 2, 0}});
  // Both may also be named, even against the legs' order
  REQUIRE(f.fit("Qbq", {"qb", "q"}, {{"color", "flavour"}, {"flavor", "colour"}}).indices ==
          Positions{{0, 2, 1}, {0, 2, 1}});
}

TEST_CASE("Groups of a basis that the legs leave open are bound by name", "[basis][bind]")
{
  const std::vector<std::string> quarks{"qb", "q"};
  const Fixture both("[basis_groups]\ncolor = \"colour\"\nflavor = \"flavour\"\n");
  REQUIRE(both.fit("Qbq", quarks).groups == std::vector<GroupId>{both.colour, both.flavour});
  // One settles the other
  const Fixture one("[basis_groups]\nflavor = \"flavour\"\n");
  REQUIRE(one.fit("Qbq", quarks).groups == std::vector<GroupId>{one.colour, one.flavour});

  // The legs and what is given come first
  REQUIRE(both.fit("Qbq", quarks, {{"color", "flavour"}}).groups == std::vector<GroupId>{both.flavour, both.colour});
  const Fixture swapped("[basis_groups]\ncolor = \"flavour\"\nflavor = \"colour\"\n");
  REQUIRE(swapped.fit("AqbqSimple", {"A", "qb", "q"}).groups == std::vector<GroupId>{swapped.colour, swapped.flavour});
  REQUIRE(swapped.fit("Qbq", quarks).groups == std::vector<GroupId>{swapped.flavour, swapped.colour});

  // Groups of the theory with the same name need no entry
  std::string theory = theory_toml;
  for (const auto &[from, to] : {std::pair<std::string, std::string>{"colour", "color"}, {"flavour", "flavor"}})
    for (std::size_t at; (at = theory.find(from)) != std::string::npos;)
      theory.replace(at, from.size(), to);
  const FunKit::Setup named = load(theory + bases_toml);
  const std::vector<FunKit::FieldIdx> fields{named.field_to_idx("qb"), named.field_to_idx("q")};
  REQUIRE(FunKit::fit_basis(*named.theory->find_basis("Qbq"), named, fields).groups ==
          std::vector<GroupId>{*named.theory->find_group("color"), *named.theory->find_group("flavor")});

  // Mistakes
  const Fixture not_at_leg("[basis_groups]\ncolor = \"isospin\"\n");
  REQUIRE_THROWS_WITH(
      not_at_leg.fit("Qbq", quarks),
      ContainsSubstring("At leg 1 of basis 'Qbq', 'color' is bound to 'isospin', but the field 'qb' has "
                        "no fund(isospin) index."));
  const Fixture other_algebra("[basis_groups]\ncolor = \"custodial\"\n");
  REQUIRE_THROWS_WITH(other_algebra.fit("Qbq", quarks),
                      ContainsSubstring("The group 'color' of basis 'Qbq' is an SU group, but 'custodial' is SO."));
  REQUIRE_THROWS_WITH(load(theory_toml + "[basis_groups]\ncolor = \"gauge\"\n"),
                      ContainsSubstring("In [basis_groups]: 'gauge' is not a group of the theory."));
  REQUIRE_THROWS_WITH(load(theory_toml + "[basis_groups]\ncolor = 3\n"),
                      ContainsSubstring("In [basis_groups]: The group for 'color' must be a string"));
}

TEST_CASE("Basis fit errors", "[basis][bind]")
{
  const Fixture f;
  const auto rejects = [&](const std::string &basis, const std::vector<std::string> &fields,
                           const std::map<std::string, std::string> &given, const std::string &message) {
    INFO(basis);
    REQUIRE_THROWS_WITH(f.fit(basis, fields, given), ContainsSubstring(message));
  };
  rejects("AqbqSimple", {"A", "qb"}, {}, "Basis 'AqbqSimple' has 3 legs, but 2 fields were given.");
  rejects("AqbqSimple", {"A", "lb", "l"}, {},
          "Leg 2 of basis 'AqbqSimple' has indices of types Dirac, fund(color), fund(flavor), but its field 'lb' "
          "has Dirac, fund(colour).");
  rejects("AqbqSimple", {"A", "ob", "o"}, {}, "but its field 'ob' has Dirac, fund(colour), fund(custodial).");
  rejects("AqbqSimple", {"qb", "A", "q"}, {}, "Leg 1 of basis 'AqbqSimple' has indices of types Lorentz");
  rejects("AqbqSimple", {"A", "qb", "q"}, {{"color", "flavour"}},
          "At leg 1 of basis 'AqbqSimple', 'color' is bound to 'flavour', but the field 'A' has no adj(flavour) "
          "index.");
  rejects("Qbq", {"qb", "q"}, {{"flavor", "custodial"}},
          "The group 'flavor' of basis 'Qbq' is an SU group, but 'custodial' is SO.");
  rejects("Qbq", {"qb", "q"}, {{"colour", "colour"}}, "Basis 'Qbq' has no group 'colour' (its groups: color, flavor).");
  rejects("Qbq", {"qb", "q"}, {{"color", "gauge"}}, "'gauge' is not a group of the theory");

  // Requirements of the basis hold for groups worked out from the legs, too
  const Fixture needs_su2(R"toml(
[basis.Q2]
groups = { g = { algebra = "SU", N = 2 } }
legs = [
  { momentum = "p1", indices = ["d1", "A1"], types = ["Dirac", "fund(g)"] },
  { momentum = "p2", indices = ["d2", "A2"], types = ["Dirac", "fund(g)"] },
]
elements = ["delta[d1, d2] delta[A1, A2]"]
)toml");
  REQUIRE_THROWS_WITH(needs_su2.fit("Q2", {"lb", "l"}),
                      ContainsSubstring("The group 'g' of basis 'Q2' must be SU(2), but 'colour' is SU(Nc)."));
}

TEST_CASE("Basis bound to the groups of a theory", "[basis][bind]")
{
  const Fixture f;
  FunKit::ScalarPool pool = f.theory.pool;
  const Basis &basis = f.basis("AqbqSimple");
  const auto bound = FunKit::bind_basis(basis, f.theory, {f.colour, f.flavour}, pool);
  REQUIRE(bound.basis == &basis);
  REQUIRE(bound.groups == std::vector<GroupId>{f.colour, f.flavour});
  REQUIRE(bound.elements.size() == 1);

  // The formal groups become the theory's, and p1 = -p2 - p3 by momentum conservation
  const FunKit::TensorSum &element = bound.elements[0];
  REQUIRE(element.momenta == std::vector<std::string>{"p1", "p2", "p3"});
  const IndexKey lorentz{IndexSpace::Lorentz}, dirac{IndexSpace::Dirac};
  const IndexKey adj{IndexSpace::Group, f.colour, 1}, fund{IndexSpace::Group, f.colour, 0},
      flavour{IndexSpace::Group, f.flavour, 0};
  REQUIRE(element.free == std::vector<Label>{{"mu", lorentz},
                                             {"a1", adj},
                                             {"d2", dirac},
                                             {"A2", fund},
                                             {"F2", flavour},
                                             {"d3", dirac},
                                             {"A3", fund},
                                             {"F3", flavour}});
  REQUIRE(FunKit::to_text(element, pool, f.theory) ==
          canonical("I T[colour, a1, A2, A3] delta[flavour, F2, F3] transProj[-p2 - p3, mu, rho] gamma[rho, d2, d3]"));

  // A basis that needs an explicit SU(2) binds to one
  const Fixture su2(lorentz_basis("\"N[g] delta[mu, nu]\"", "p1", "mu",
                                  "groups = { g = { algebra = \"SU\", N = 2, explicit = true } }\n"));
  FunKit::ScalarPool su2_pool = su2.theory.pool;
  const auto isospin = FunKit::bind_basis(su2.basis("B"), su2.theory, {*su2.theory.find_group("isospin")}, su2_pool);
  REQUIRE(FunKit::to_text(isospin.elements[0], su2_pool, su2.theory) == canonical("2 delta[mu, nu]"));

  // Bound the other way round, colour and flavour swap places
  const auto swapped = FunKit::bind_basis(f.basis("Qbq"), f.theory, {f.flavour, f.colour}, pool);
  REQUIRE(FunKit::to_text(swapped.elements[0], pool, f.theory) ==
          canonical("Nf delta[d1, d2] delta[flavour, A1, A2] delta[colour, F1, F2]"));
}

TEST_CASE("Basis binding errors", "[basis][bind]")
{
  const auto rejects = [](const std::string &basis_toml, std::vector<std::string> groups, const std::string &message,
                          const std::string &also = "") {
    INFO(basis_toml);
    const Fixture f(basis_toml);
    std::vector<GroupId> ids;
    for (const std::string &group : groups)
      ids.push_back(*f.theory.find_group(group));
    FunKit::ScalarPool pool = f.theory.pool;
    REQUIRE_THROWS_WITH(FunKit::bind_basis(f.basis("B"), f.theory, ids, pool),
                        ContainsSubstring(message) && ContainsSubstring(also));
  };
  const std::string su = "groups = { g = \"SU\" }\n";

  rejects(lorentz_basis("\"delta[mu, nu]\""), {"colour"}, "Basis 'B' has 0 groups, but 1 were given.");
  rejects(lorentz_basis("\"N[g] delta[mu, nu]\"", "p1", "mu", su), {"custodial"},
          "The group 'g' of basis 'B' is an SU group, but 'custodial' is SO.");
  // Requirements: a rank, explicit components, a heat bath
  const std::string su2 = "groups = { g = { algebra = \"SU\", N = 2, explicit = true } }\n";
  rejects(lorentz_basis("\"N[g] delta[mu, nu]\"", "p1", "mu", su2), {"flavour"},
          "The group 'g' of basis 'B' must be SU(2), but 'flavour' is SU(Nf).");
  rejects(
      lorentz_basis("\"N[g] delta[mu, nu]\"", "p1", "mu", "groups = { g = { algebra = \"SU\", explicit = true } }\n"),
      {"colour"}, "The group 'g' of basis 'B' needs explicit components (explicit = true), which 'colour' lacks.");
  rejects(lorentz_basis("\"delta[mu, nu]\"", "p1", "mu", "heat_bath = true\n"), {},
          "Basis 'B' needs a heat bath (heat_bath = true in [spacetime]).");
  // Names of the theory that the basis cannot use
  rejects(lorentz_basis("\"delta[mu, nu]\"", "k"), {},
          "Basis 'B' uses the momentum 'k', which is a value of the theory.");
  rejects(lorentz_basis("\"delta[colour, nu]\"", "p1", "colour"), {},
          "Basis 'B' uses the label 'colour', which is a group of the theory.");
  rejects(lorentz_basis("\"N[colour] delta[mu, nu]\""), {},
          "Element 1 of basis 'B' names the group 'colour' of the theory; elements name the basis' own groups.");
  // Only built-in heads and values
  rejects(lorentz_basis("\"Tf[mu, nu]\""), {}, "Element 1 of basis 'B' uses 'Tf', which is not built in.");
  rejects(lorentz_basis("\"delta[mu, nu]\", \"k delta[mu, nu]\""), {},
          "Element 2 of basis 'B' uses 'k', which is not built in.");
  rejects(lorentz_basis("\"Nc delta[mu, nu]\""), {}, "Element 1 of basis 'B' uses 'Nc', which is not built in.");
  // Errors of the elaboration name the element
  rejects(lorentz_basis("\"vec[p1, mu]\""), {}, "Element 1 of basis 'B': ", "lacks the free label 'nu'");
}
