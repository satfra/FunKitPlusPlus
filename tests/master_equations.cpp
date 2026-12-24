#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <tuple>

#include "derivatives.hpp"
#include "funkit.hpp"
#include "nlohmann/json.hpp"
#include "simplify.hpp"
#include "term_graph.hpp"
#include "truncation.hpp"
#include "write_tmp.hpp"

using Catch::Matchers::ContainsSubstring;
using FunKit::Rational;

namespace
{
  namespace fs = std::filesystem;
  using json = nlohmann::json;

  const std::string theory = R"toml(
[[fields.commuting]]
name = "A"
[[fields.grassmann]]
pair = ["cb", "c"]
[[fields.commuting_source]]
name = "Q"
[truncation]
S = [["A", "A"], ["A", "A", "A"], ["cb", "c", "A"], ["A", "Q"]]
)toml";

  FunKit::FEq terms(const std::string &text, const std::string &setup = theory)
  {
    return std::get<FunKit::FEq>(FunKit::parse(
        write_tmp("funkit_master_equations.toml", "[[equation]]\nname = \"E\"\nterms = [" + text + "]\n" + setup)));
  }

  void check_equal(const FunKit::FEq &a, const FunKit::FEq &b)
  {
    REQUIRE(a.size() == b.size());
    for (std::size_t t = 0; t < a.size(); ++t) {
      INFO("term " << t + 1);
      CHECK(a[t] == b[t]);
    }
  }

  // Whether two equations are the same after taking the derivatives, truncating and simplifying: they have equally many
  // terms, and their difference has none
  void check_same_derivation(const FunKit::Setup &setup, const FunKit::FEq &a, const FunKit::FEq &b)
  {
    const auto derived = [&setup](FunKit::FEq equation) {
      FunKit::resolve_derivatives(setup, equation);
      FunKit::truncate(setup, equation);
      FunKit::simplify(setup, equation);
      return equation;
    };
    CHECK_FALSE(derived(a).empty());
    CHECK(derived(a).size() == derived(b).size());
    FunKit::FEq difference = a;
    for (FunKit::FTerm term : b) {
      term.value *= -1;
      difference.push_back(term);
    }
    CHECK(derived(difference).empty());
  }

  const std::string derivatives = R"({ type = "FDOp", legs = [["A", 101]] }, { type = "FDOp", legs = [["A", 102]] }, )";
} // namespace

TEST_CASE("Flow equations in a term", "[master_equations][parse]")
{
  const std::string loop = R"({ type = "Propagator", legs = [["AnyField", 1], ["AnyField", 2]] },
                              { type = "Rdot", legs = [["AnyField", -1], ["AnyField", -2]] })";
  const std::string flow =
      R"({ type = "Phidot", legs = [["AnyField", 1]] }, { type = "GammaN", legs = [["AnyField", -1]] })";
  const std::string reparametrisation = R"({ type = "Propagator", legs = [["AnyField", 1], ["AnyField", 2]] },
                                           { type = "Phidot", legs = [["AnyField", -2], ["AnyField", 3]] },
                                           { type = "R", legs = [["AnyField", -1], ["AnyField", -3]] })";
  const std::string half = "{ prefactor = \"1/2\" }, ", minus = "{ prefactor = -1 }, ";

  check_equal(terms("[" + derivatives + "{ type = \"Wetterich\" }]"), terms("[" + half + derivatives + loop + "]"));
  check_equal(terms("[" + derivatives + "{ type = \"RGInvGeneralizedFlow\" }]"),
              terms("[" + minus + derivatives + flow + "], [" + half + derivatives + loop + "]"));
  check_equal(terms("[" + derivatives + "{ type = \"GeneralizedFlow\" }]"),
              terms("[" + minus + derivatives + flow + "], [" + half + derivatives + loop + "], [" + derivatives +
                    reparametrisation + "]"));

  // Next to other terms and factors; its superindices are not those of the term
  check_equal(terms(R"([{ prefactor = 3 }, { type = "FDOp", legs = [["A", 2]] }, { type = "Wetterich" }],
                       [{ type = "GammaN", legs = [["A", -2]] }])"),
              terms(R"([{ prefactor = "3/2" }, { type = "FDOp", legs = [["A", 2]] },
                        { type = "Propagator", legs = [["AnyField", 1], ["AnyField", 3]] },
                        { type = "Rdot", legs = [["AnyField", -1], ["AnyField", -3]] }],
                       [{ type = "GammaN", legs = [["A", -2]] }])"));
}

TEST_CASE("The terms of a Dyson-Schwinger equation", "[master_equations][parse]")
{
  // S_{,A}: the vertices of S that have an A, with A -> A + G d/dA taken. A source does not fluctuate.
  check_equal(terms(R"([{ type = "DSE", legs = [["A", 100]] }])"),
              terms(R"([{ type = "S", legs = [["A", -1], ["A", -100]] }, { type = "Field", legs = [["A", 1]] }],
                       [{ prefactor = "1/2" }, { type = "S", legs = [["A", -1], ["A", -2], ["A", -100]] },
                        { type = "Field", legs = [["A", 2]] }, { type = "Field", legs = [["A", 1]] }],
                       [{ prefactor = "1/2" }, { type = "S", legs = [["A", -1], ["A", -2], ["A", -100]] },
                        { type = "Propagator", legs = [["A", 2], ["AnyField", 3]] },
                        { type = "gamma", legs = [["AnyField", -3], ["A", 1]] }],
                       [{ type = "S", legs = [["c", -1], ["cb", -2], ["A", -100]] },
                        { type = "Field", legs = [["cb", 2]] }, { type = "Field", legs = [["c", 1]] }],
                       [{ type = "S", legs = [["c", -1], ["cb", -2], ["A", -100]] },
                        { type = "Propagator", legs = [["cb", 2], ["AnyField", 3]] },
                        { type = "gamma", legs = [["AnyField", -3], ["c", 1]] }],
                       [{ type = "S", legs = [["Q", -1], ["A", -100]] }, { type = "Field", legs = [["Q", 1]] }])"));

  // The derivative with respect to c passes the cb before it
  check_equal(terms(R"([{ type = "DSE", legs = [["c", 100]] }])", "[[fields.grassmann]]\npair = [\"cb\", \"c\"]\n"
                                                                  "[truncation]\nS = [[\"cb\", \"c\"]]\n"),
              terms(R"([{ prefactor = -1 }, { type = "S", legs = [["c", -100], ["cb", -1]] },
                        { type = "Field", legs = [["cb", 1]] }])",
                    "[[fields.grassmann]]\npair = [\"cb\", \"c\"]\n"));

  // Its derivatives do not act on the objects after it
  for (const FunKit::FTerm &term : terms(R"([{ type = "DSE", legs = [["A", 100]] },
                                             { type = "GammaN", legs = [["A", 1]] }])")) {
    CHECK(term.back() == FunKit::Object{FunKit::ObjectType::GammaN, {{0, 1}}});
    CHECK(std::ranges::none_of(term, [](const auto &object) { return object.type == FunKit::ObjectType::FDOp; }));
    CHECK(FunKit::open_sidxs(term).size() == 2);
  }
}

TEST_CASE("Dyson-Schwinger equations agree with the Mathematica package", "[master_equations][fixtures]")
{
  // The equations of FMakeDSE (scripts/make_dse_fixtures.m), and the same with { type = "DSE" }
  std::size_t compared = 0;
  for (const auto &file : fs::directory_iterator(FIXTURE_DIR + "dse")) {
    const std::string name = file.path().filename().string();
    INFO(name);
    json input = json::parse(std::ifstream(file.path()));
    input["truncation"]["Field"] = "none"; // at vanishing fields
    auto [setup, reference] = FunKit::parse(write_tmp("funkit_dse_reference.json", input.dump()));

    // The derivatives in front, and the open leg that is not one of them
    const auto entry = [&setup](const std::string &type, FunKit::FieldIdx field, FunKit::Idx sidx) {
      return json{{"type", type}, {"legs", json::array({json::array({setup.idx_to_field(field), sidx})})}};
    };
    json term = json::array();
    auto open = FunKit::open_sidxs(reference.at(0));
    for (const FunKit::Object &object : reference.at(0))
      if (object.type == FunKit::ObjectType::FDOp) {
        const auto &[field, sidx] = object.legs.at(0);
        term.push_back(entry("FDOp", field, sidx));
        open.erase(sidx);
      }
    REQUIRE(open.size() == 1);
    term.push_back(entry("DSE", open.begin()->second, open.begin()->first));
    input["equation"][0]["terms"] = json::array({term});
    const FunKit::FEq equation = std::get<FunKit::FEq>(FunKit::parse(write_tmp("funkit_dse.json", input.dump())));

    check_same_derivation(setup, equation, reference);
    ++compared;
  }
  REQUIRE(compared == 7);
}

TEST_CASE("A written-out Slavnov-Taylor identity agrees with the Mathematica package", "[master_equations][fixtures]")
{
  // Both sides of the modified identity with BRST sources (scripts/make_msti_fixtures.m), which has no predefined form
  std::size_t compared = 0;
  for (const auto &file : fs::directory_iterator(FIXTURE_DIR + "msti")) {
    INFO(file.path().filename().string());
    const json fixture = json::parse(std::ifstream(file.path()));
    json input = fixture.at("input");
    const auto [setup, equation] = FunKit::parse(write_tmp("funkit_msti.json", input.dump()));
    input["equation"][0]["terms"] = fixture.at("derived");
    const auto reference = std::get<FunKit::FEq>(FunKit::parse(write_tmp("funkit_msti_derived.json", input.dump())));
    check_same_derivation(setup, equation, reference);
    ++compared;
  }
  REQUIRE(compared == 8);
}

TEST_CASE("Mistakes in master equations", "[master_equations][parse]")
{
  const auto fails = [](const std::string &entry, const std::string &message, const std::string &setup = theory) {
    INFO(entry);
    REQUIRE_THROWS_WITH(terms("[" + entry + "]", setup), ContainsSubstring(message));
  };
  fails(R"({ type = "Wetterich", legs = [["A", 1]] })", "'Wetterich' has no legs, got 1.");
  fails(R"({ type = "DSE" })", "'DSE' needs 1 leg, the field and index of its derivative, got 0.");
  fails(R"({ type = "DSE", legs = [["A", 1], ["A", 2]] })",
        "'DSE' needs 1 leg, the field and index of its derivative, got 2.");
  fails(R"({ type = "DSE", legs = [["AnyField", 1]] })", "The leg of 'DSE' needs a field, not AnyField.");
  fails(R"({ type = "DSE", legs = [["A", -1]] })", "The leg of 'DSE' needs an upper index, as for a derivative.");
  fails(R"({ type = "DSE", legs = [["A", 1]] })",
        "'DSE' needs the vertices of the classical action: add S to [truncation].",
        "[[fields.commuting]]\nname = \"A\"\n");
  fails(R"({ type = "DSE", legs = [["B", 1]] })", "No vertex of S in [truncation] has the field 'B' of 'DSE'.",
        theory + "[[fields.commuting]]\nname = \"B\"\n");
  fails(R"({ type = "DSE", legs = [["A", 1]] })", "'DSE' needs S as a constant type, not in 'correlators'.",
        theory + "[objects]\ncorrelators = [\"S\"]\n");
  fails(R"({ type = "Propagator" })", "Missing 'legs'");
  // Misspelt, with and without legs
  for (const std::string legs : {"", R"(, legs = [["A", 1]])"})
    fails(
        R"({ type = "Weterich")" + legs + " }",
        "Unknown type 'Weterich': it must be an object type (Propagator, GammaN, Field, FDOp, Phidot, R, Rdot, S) or a "
        "master equation, such as Wetterich or DSE.");

  // Terms are counted as in the input
  REQUIRE_THROWS_WITH(terms(R"([{ type = "GeneralizedFlow" }], [{ type = "Field", legs = [["A", 1]] }])"),
                      ContainsSubstring("term 2 has the open superindices 1, but term 1 has none"));

  // The names are taken
  REQUIRE_THROWS_WITH(terms("[{ type = \"Wetterich\" }]", theory + "[objects]\nconstant = [\"DSE\"]\n"),
                      ContainsSubstring("'DSE' is a master equation; the object type needs another name."));
}
