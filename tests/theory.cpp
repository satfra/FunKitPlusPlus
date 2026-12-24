#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <memory>
#include <vector>

#include "funkit.hpp"
#include "theory/theory.hpp"
#include "write_tmp.hpp"

using Catch::Matchers::ContainsSubstring;
using FunKit::IndexKey;
using FunKit::IndexSpace;

namespace
{
  // Parse an input that consists of an empty equation plus the given TOML
  FunKit::Setup load(const std::string &toml)
  {
    return std::get<0>(
        FunKit::parse(write_tmp("funkit_theory_test.toml", "equation = [ { name = \"E\", terms = [ ] } ]\n" + toml)));
  }

  std::vector<IndexKey> types_of(const FunKit::Setup &setup, const std::string &field)
  {
    const auto types = setup.theory->field_index_types(setup.field_to_idx(field));
    return {types.begin(), types.end()};
  }
} // namespace

TEST_CASE("Theory defaults", "[theory]")
{
  const auto setup = load("[[fields.commuting]]\nname = \"phi\"\nindices = [\"anything\"]\n");
  REQUIRE(setup.theory);
  const auto &theory = *setup.theory;
  REQUIRE(theory.pool.to_text(theory.spacetime.dimension) == "4");
  REQUIRE(theory.pool.to_text(theory.spacetime.dirac_dimension) == "4");
  REQUIRE_FALSE(theory.spacetime.heat_bath);

  // An index with a free name is enough for a derivation. Whoever needs what it ranges over gets an error.
  REQUIRE_THROWS_WITH(types_of(setup, "phi"),
                      ContainsSubstring("The field 'phi' has the index 'anything', which is not an index space. Rules "
                                        "and contractions need one of: \"Lorentz\", \"Dirac\"."));
}

TEST_CASE("Theory spacetime", "[theory]")
{
  const auto setup = load(R"(
[spacetime]
dimension = "d"
heat_bath = true
dirac = { dimension = 4 }
)");
  const auto &theory = *setup.theory;
  REQUIRE(theory.pool.to_text(theory.spacetime.dimension) == "d");
  REQUIRE(theory.pool.to_text(theory.spacetime.dirac_dimension) == "4");
  REQUIRE(theory.spacetime.heat_bath);

  const auto three = load("[spacetime]\ndimension = 3\n");
  REQUIRE(three.theory->pool.to_text(three.theory->spacetime.dimension) == "3");
}

TEST_CASE("Theory index spaces of the fields", "[theory]")
{
  const auto setup = load(R"(
[spacetime]
dimension = "d"

[[fields.commuting]]
name = "A"
indices = ["Lorentz"]

[[fields.commuting]]
name = "phi"

[[fields.grassmann]]
pair = ["qb", "q"]
indices = ["Dirac", "Lorentz"]
)");
  const auto &theory = *setup.theory;
  const IndexKey lorentz{IndexSpace::Lorentz}, dirac{IndexSpace::Dirac};
  REQUIRE(theory.index_spaces() == std::vector<IndexKey>{lorentz, dirac});
  REQUIRE(theory.pool.to_text(theory.dimension(lorentz)) == "d");
  REQUIRE(theory.pool.to_text(theory.dimension(dirac)) == "4");

  REQUIRE(types_of(setup, "A") == std::vector<IndexKey>{lorentz});
  REQUIRE(types_of(setup, "phi").empty());
  REQUIRE(types_of(setup, "qb") == std::vector<IndexKey>{dirac, lorentz});
  REQUIRE(types_of(setup, "q") == std::vector<IndexKey>{dirac, lorentz});

  // The partner slot of an unpaired field is not a field
  REQUIRE_THROWS_WITH(theory.field_index_types(setup.field_to_idx("A") + 1), ContainsSubstring("not a field"));
  REQUIRE_THROWS_WITH(theory.field_index_types(100), ContainsSubstring("not a field"));
}

TEST_CASE("Theory rejects malformed declarations", "[theory][robustness]")
{
  const auto rejects = [](const std::string &toml, const std::string &message) {
    INFO(toml);
    REQUIRE_THROWS_WITH(load(toml), ContainsSubstring(message));
  };
  rejects("[spacetime]\ndimension = 0\n", "positive integer or a symbol");
  rejects("[spacetime]\ndimension = 2.5\n", "positive integer or a symbol");
  rejects("[spacetime]\ndimension = \"4 - 2 eps\"\n", "positive integer or a symbol");
  rejects("[spacetime]\ndimension = \"I\"\n", "built-in constant");
  rejects("[spacetime]\ndimension = \"Pi\"\n", "built-in constant");
  rejects("[spacetime]\nheat_bath = 1\n", "must be a boolean");
  rejects("[spacetime]\ndim = 4\n", "Unknown key 'dim' in [spacetime]");
  rejects("[spacetime]\ndirac = { gamma5 = \"4d\" }\n", "Unknown key 'gamma5' in 'dirac'");
  rejects("[index_types]\nv = \"Lorentz\"\n", "Unknown key 'index_types'");
}

namespace
{
  // An algebra kind defined outside the library, to show that new kinds need no changes elsewhere
  class ToyAlgebra : public FunKit::Algebra
  {
  public:
    std::string_view kind() const override { return "Toy"; }
    void define(FunKit::Group &group, FunKit::ScalarPool &pool) const override
    {
      group.representations.push_back({"vec", pool.mul(pool.number(2), group.rank), true});
      group.constants.emplace_back("K", pool.number(7));
    }
  };
} // namespace

TEST_CASE("Theory SU groups with a symbolic rank", "[theory][groups]")
{
  const auto setup = load(R"(
[groups.colour]
algebra = "SU"
N = "Nc"
)");
  const auto &theory = *setup.theory;
  const auto colour = theory.find_group("colour");
  REQUIRE(colour);
  REQUIRE_FALSE(theory.find_group("flavour"));
  const FunKit::Group &group = theory.groups[*colour];
  REQUIRE(group.name == "colour");
  REQUIRE(group.algebra->kind() == "SU");

  const auto text = [&](const std::string &constant) { return theory.pool.to_text(*group.constant(constant)); };
  REQUIRE(text("N") == "Nc");
  REQUIRE(text("CA") == "Nc");
  REQUIRE(text("CF") == "(-1 + Nc^2)/(2 Nc)");
  REQUIRE(text("TF") == "1/2");
  REQUIRE_FALSE(group.constant("CX"));

  const auto fund = group.find_representation("fund"), adj = group.find_representation("adj");
  REQUIRE(fund);
  REQUIRE(adj);
  REQUIRE_FALSE(group.find_representation("sym"));
  REQUIRE(theory.pool.to_text(group.representations[*fund].dimension) == "Nc");
  REQUIRE(theory.pool.to_text(group.representations[*adj].dimension) == "-1 + Nc^2");
  REQUIRE_FALSE(group.representations[*fund].real);
  REQUIRE(group.representations[*adj].real);

  // Written out in the rank, the constants obey their identities exactly: 2 CA CF + 1 = N^2. The pool is
  // copied, since the theory is immutable.
  FunKit::ScalarPool pool = theory.pool;
  const std::vector<FunKit::ScalarId> factors{pool.number(2), *group.constant("CA"), *group.constant("CF")};
  REQUIRE(pool.add(pool.mul(factors), pool.number(1)) == pool.pow(*group.constant("N"), FunKit::Rational(2)));
}

TEST_CASE("Theory SU groups with an integer rank", "[theory][groups]")
{
  const auto setup = load("[groups.colour]\nalgebra = \"SU\"\nN = 3\n");
  const auto &theory = *setup.theory;
  const FunKit::Group &group = theory.groups[*theory.find_group("colour")];
  REQUIRE(theory.pool.to_text(*group.constant("CF")) == "4/3");
  REQUIRE(theory.pool.to_text(group.representations[*group.find_representation("adj")].dimension) == "8");
  REQUIRE(group.integer_rank == 3);

  const auto symbolic = load("[groups.colour]\nalgebra = \"SU\"\nN = \"Nc\"\n");
  REQUIRE_FALSE(symbolic.theory->groups[0].integer_rank);
}

TEST_CASE("Theory group index types", "[theory][groups]")
{
  const auto setup = load(R"toml(
[groups.colour]
algebra = "SU"
N = "Nc"

[groups.flavour]
algebra = "SU"
N = 2

[[fields.commuting]]
name = "A"
indices = ["Lorentz", "adj(colour)"]

[[fields.grassmann]]
pair = ["qb", "q"]
indices = ["Dirac", "fund(colour)", "fund(flavour)"]
)toml");
  ;
  const auto &theory = *setup.theory;
  const FunKit::GroupId colour = *theory.find_group("colour"), flavour = *theory.find_group("flavour");
  const auto space = [&](FunKit::GroupId group, const char *representation) {
    return IndexKey{IndexSpace::Group, group, *theory.groups[group].find_representation(representation)};
  };
  const IndexKey a = space(colour, "adj"), c = space(colour, "fund"), f = space(flavour, "fund");
  REQUIRE(theory.pool.to_text(theory.dimension(a)) == "-1 + Nc^2");
  REQUIRE(theory.pool.to_text(theory.dimension(c)) == "Nc");
  REQUIRE(theory.pool.to_text(theory.dimension(f)) == "2");
  REQUIRE(types_of(setup, "A") == std::vector<IndexKey>{{IndexSpace::Lorentz}, a});
  REQUIRE(types_of(setup, "q") == std::vector<IndexKey>{{IndexSpace::Dirac}, c, f});
  REQUIRE(theory.index_spaces().size() == 6);
}

TEST_CASE("Theory rejects malformed groups", "[theory][groups][robustness]")
{
  const auto rejects = [](const std::string &toml, const std::string &message) {
    INFO(toml);
    REQUIRE_THROWS_WITH(load(toml), ContainsSubstring(message));
  };
  rejects("[groups.colour]\nN = 3\n", "Group 'colour' needs an 'algebra'");
  rejects("[groups.colour]\nalgebra = \"SV\"\nN = 3\n", "Unknown algebra 'SV' of group 'colour' (known: SU");
  rejects("[groups.colour]\nalgebra = \"SU\"\n", "Group 'colour' needs a rank 'N'");
  rejects("[groups.colour]\nalgebra = \"SU\"\nN = 1\n", "SU(N) needs N >= 2");
  rejects("[groups.colour]\nalgebra = \"SU\"\nN = \"Pi\"\n", "built-in constant");
  rejects("[groups.colour]\nalgebra = \"SU\"\nN = 3\nrank = 3\n", "Unknown key 'rank' in [groups.colour]");
  rejects("[groups.\"col-our\"]\nalgebra = \"SU\"\nN = 3\n", "The group name 'col-our' must be a symbol");
  rejects("[groups.I]\nalgebra = \"SU\"\nN = 3\n", "The group name 'I' must be a symbol");

  // A misspelt index space is met where the types of the field are needed
  const auto setup = load("[groups.colour]\nalgebra = \"SU\"\nN = 3\n"
                          "[[fields.commuting]]\nname = \"A\"\nindices = [\"Lorentz\", \"adj(color)\"]\n");
  REQUIRE_THROWS_WITH(types_of(setup, "A"),
                      ContainsSubstring("The field 'A' has the index 'adj(color)', which is not an index space. Rules "
                                        "and contractions need one of: \"Lorentz\", \"Dirac\", \"fund(colour)\", "
                                        "\"adj(colour)\"."));
}

TEST_CASE("Algebra kinds can be added", "[theory][groups]")
{
  REQUIRE_THROWS_WITH(load("[groups.g]\nalgebra = \"Toy\"\nN = 3\n"), ContainsSubstring("Unknown algebra 'Toy'"));
  FunKit::register_algebra(std::make_unique<ToyAlgebra>());
  REQUIRE_THROWS_WITH(FunKit::register_algebra(std::make_unique<ToyAlgebra>()),
                      ContainsSubstring("The algebra 'Toy' is already registered"));

  const auto setup =
      load("[groups.g]\nalgebra = \"Toy\"\nN = \"n\"\n[[fields.commuting]]\nname = \"X\"\nindices = [\"vec(g)\"]\n");
  const auto &theory = *setup.theory;
  REQUIRE(theory.pool.to_text(theory.dimension(types_of(setup, "X").at(0))) == "2 n");
  REQUIRE(theory.pool.to_text(*theory.groups[0].constant("K")) == "7");
}

namespace
{
  // The constants of a group with an integer rank, as numbers
  struct Constants {
    FunKit::Rational fund, adj, CA, CF, TF;
  };

  Constants constants_of(const std::string &algebra, int N)
  {
    const auto setup = load("[groups.g]\nalgebra = \"" + algebra + "\"\nN = " + std::to_string(N) + "\n");
    const auto &theory = *setup.theory;
    const FunKit::Group &group = theory.groups[0];
    const auto number = [&](FunKit::ScalarId id) {
      REQUIRE(theory.pool.node(id).kind == FunKit::ScalarKind::Number);
      return theory.pool.node(id).number;
    };
    return {number(group.representations[*group.find_representation("fund")].dimension),
            number(group.representations[*group.find_representation("adj")].dimension), number(*group.constant("CA")),
            number(*group.constant("CF")), number(*group.constant("TF"))};
  }
} // namespace

TEST_CASE("Theory SO and Sp groups follow the FormTracer conventions", "[theory][groups]")
{
  using FunKit::Rational;
  // FormTracer's group templates (FormTracer.m): SO(N) with TF = 1, Sp(N) with TF = 1/2, N = dim(fund)
  for (int N = 2; N <= 9; ++N) {
    INFO("SO(" << N << ")");
    const Constants so = constants_of("SO", N);
    REQUIRE(so.fund == N);
    REQUIRE(so.adj == Rational(N * (N - 1), 2));
    REQUIRE(so.CA == N - 2);
    REQUIRE(so.CF == Rational(N - 1, 2));
    REQUIRE(so.TF == 1);
    REQUIRE(so.CF * so.fund == so.TF * so.adj); // valid for every group
  }
  for (int N = 2; N <= 10; N += 2) {
    INFO("Sp(" << N << ")");
    const Constants sp = constants_of("Sp", N);
    REQUIRE(sp.fund == N);
    REQUIRE(sp.adj == Rational(N * (N + 1), 2));
    REQUIRE(sp.CA == Rational(N + 2, 2));
    REQUIRE(sp.CF == Rational(N + 1, 4));
    REQUIRE(sp.TF == Rational(1, 2));
    REQUIRE(sp.CF * sp.fund == sp.TF * sp.adj);
  }
  // Sp(2) = SU(2)
  const Constants sp2 = constants_of("Sp", 2), su2 = constants_of("SU", 2);
  REQUIRE((sp2.CA == su2.CA && sp2.CF == su2.CF && sp2.TF == su2.TF && sp2.adj == su2.adj));

  const auto setup = load("[groups.g]\nalgebra = \"SO\"\nN = \"n\"\n[groups.h]\nalgebra = \"Sp\"\nN = \"m\"\n");
  const auto &theory = *setup.theory;
  REQUIRE(theory.pool.to_text(theory.groups[0].representations[0].dimension) == "n");
  REQUIRE(theory.pool.to_text(*theory.groups[0].constant("CA")) == "-2 + n");
  REQUIRE(theory.groups[0].representations[0].real);
  REQUIRE(theory.groups[1].representations[0].real); // pseudo-real: equivalent to its conjugate
}

TEST_CASE("Theory U1 groups and charges", "[theory][groups]")
{
  using FunKit::Rational;
  const auto setup = load(R"(
[groups.baryon]
algebra = "U1"

[[fields.commuting]]
name = "phi"

[[fields.grassmann]]
pair = ["qb", "q"]
charges = { baryon = "1/3" }
)");
  const auto &theory = *setup.theory;
  const FunKit::GroupId baryon = *theory.find_group("baryon");
  REQUIRE(theory.groups[baryon].representations.empty());
  REQUIRE(theory.groups[baryon].constants.empty());
  REQUIRE(theory.charge(setup.field_to_idx("q"), baryon) == Rational(1, 3));
  REQUIRE(theory.charge(setup.field_to_idx("qb"), baryon) == Rational(-1, 3));
  REQUIRE(theory.charge(setup.field_to_idx("phi"), baryon) == 0);
  REQUIRE_THROWS_WITH(theory.charge(setup.field_to_idx("phi") + 1, baryon), ContainsSubstring("not a field"));

  // One entry per field index, none at the partner slot of an unpaired field; no index types without indices
  REQUIRE(theory.fields.size() == 4);
  REQUIRE_FALSE(theory.fields[std::size_t(setup.field_to_idx("phi") + 1)]);
  const auto &q = theory.fields[std::size_t(setup.field_to_idx("q"))];
  REQUIRE(q);
  REQUIRE(q->index_types.empty());
  REQUIRE(q->charges == std::vector<std::pair<FunKit::GroupId, Rational>>{{baryon, Rational(1, 3)}});

  const auto colour = load("[groups.colour]\nalgebra = \"SU\"\nN = 3\n[[fields.commuting]]\nname = \"phi\"\n");
  REQUIRE_THROWS_WITH(colour.theory->charge(0, 0), ContainsSubstring("Group 'colour' has no charges"));
}

TEST_CASE("Theory explicit groups", "[theory][groups]")
{
  const auto setup = load("[groups.flavour]\nalgebra = \"SU\"\nN = 2\nexplicit = true\n"
                          "[groups.colour]\nalgebra = \"SU\"\nN = 3\n");
  REQUIRE(setup.theory->groups[0].explicit_components);
  REQUIRE_FALSE(setup.theory->groups[1].explicit_components);
}

TEST_CASE("Theory rejects malformed SO, Sp, U1 and explicit groups", "[theory][groups][robustness]")
{
  const auto rejects = [](const std::string &toml, const std::string &message) {
    INFO(toml);
    REQUIRE_THROWS_WITH(load(toml), ContainsSubstring(message));
  };
  rejects("[groups.g]\nalgebra = \"SO\"\nN = 1\n", "SO(N) needs N >= 2");
  rejects("[groups.g]\nalgebra = \"Sp\"\nN = 3\n", "Sp(N) needs an even N >= 2");
  rejects("[groups.g]\nalgebra = \"U1\"\nN = 1\n", "Group 'g' of algebra U1 has no rank 'N'");
  rejects("[groups.g]\nalgebra = \"SU\"\nN = \"Nc\"\nexplicit = true\n",
          "Group 'g' has explicit components, which need an integer rank");
  rejects("[groups.g]\nalgebra = \"U1\"\nexplicit = true\n", "Group 'g' has explicit components");
  rejects("[groups.g]\nalgebra = \"SU\"\nN = 2\nexplicit = 1\n", "must be a boolean");

  const std::string u1 = "[groups.baryon]\nalgebra = \"U1\"\n[groups.colour]\nalgebra = \"SU\"\nN = 3\n";
  rejects(u1 + "[[fields.commuting]]\nname = \"phi\"\ncharges = { baryon = 1 }\n",
          "Field 'phi' is unpaired, so it cannot carry the charge of 'baryon'");
  rejects(u1 + "[[fields.grassmann]]\npair = [\"qb\", \"q\"]\ncharges = { lepton = 1 }\n",
          "Field 'q' has a charge of the unknown group 'lepton'");
  rejects(u1 + "[[fields.grassmann]]\npair = [\"qb\", \"q\"]\ncharges = { colour = 1 }\n",
          "Field 'q' has a charge of 'colour', whose algebra SU has no charges");
  rejects(u1 + "[[fields.grassmann]]\npair = [\"qb\", \"q\"]\ncharges = { baryon = 0.1 }\n",
          "The charge of 'baryon' of field 'q'");
  rejects(u1 + "[[fields.grassmann]]\npair = [\"qb\", \"q\"]\ncharges = [1]\n",
          "'charges' of field 'q' must be a table");
}
