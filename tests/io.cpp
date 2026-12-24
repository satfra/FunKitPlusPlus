#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <sstream>

#include "funkit.hpp"

using FunKit::Rational;
#include "nlohmann/json.hpp"
#include "write_tmp.hpp"

TEST_CASE("Print objects", "[io]")
{
  auto [setup, feq] = FunKit::parse(BOILERPLATE_DIR + "scalar.toml");
  const FunKit::FieldIdx phi = setup.field_to_idx("phi");

  FunKit::Object prop = {FunKit::ObjectType::Propagator, {{phi, 1}, {phi, 2}}};
  std::string str;
  FunKit::print(setup, prop, str);
  REQUIRE(str == "Propagator[{phi,phi},{a,b}]");

  // Custom types and lower indices (lower indices print with a minus)
  FunKit::Object rdot = {setup.type_to_idx("Rdot"), {{phi, -1}, {phi, -2}}};
  str.clear();
  FunKit::print(setup, rdot, str);
  REQUIRE(str == "Rdot[{phi,phi},{-a,-b}]");

  // The ostream overload must produce the same output
  std::ostringstream oss;
  FunKit::print(setup, prop, oss);
  REQUIRE(oss.str() == "Propagator[{phi,phi},{a,b}]");

  FunKit::Object unknown = {99, {{phi, 1}}};
  REQUIRE_THROWS(FunKit::print(setup, unknown, str));
}

TEST_CASE("Print terms and equations", "[io]")
{
  auto [setup, feq] = FunKit::parse(BOILERPLATE_DIR + "scalar.toml");
  const FunKit::FieldIdx phi = setup.field_to_idx("phi");

  FunKit::FTerm term;
  term.value = Rational(1, 2);
  term.push_back({FunKit::ObjectType::Propagator, {{phi, 1}, {phi, 2}}});
  term.push_back({setup.type_to_idx("Rdot"), {{phi, -1}, {phi, -2}}});

  std::string term_str;
  FunKit::print(setup, term, term_str);
  REQUIRE(term_str == "FTerm[1/2,Propagator[{phi,phi},{a,b}],Rdot[{phi,phi},{-a,-b}]]");

  // A constant term has no objects
  FunKit::FTerm constant;
  constant.value = Rational(-1, 3);
  std::string constant_str;
  FunKit::print(setup, constant, constant_str);
  REQUIRE(constant_str == "FTerm[-1/3]");

  FunKit::FEq eq = {term, term};
  std::string feq_str;
  FunKit::print(setup, eq, feq_str);
  REQUIRE(feq_str == "FEq[\n  " + term_str + ",\n  " + term_str + "\n ]");

  // The ostream overload must produce the same output
  std::ostringstream oss;
  FunKit::print(setup, eq, oss);
  REQUIRE(oss.str() == feq_str);
}

TEST_CASE("Print Field and gamma objects", "[io][field]")
{
  auto [setup, feq] = FunKit::parse(BOILERPLATE_DIR + "scalar.toml");
  const FunKit::FieldIdx phi = setup.field_to_idx("phi");

  // The name maps expose the built-in internal types
  REQUIRE(setup.type_to_idx("Field") == FunKit::ObjectType::Field);
  REQUIRE(setup.idx_to_type(FunKit::ObjectType::Field) == "Field");
  REQUIRE(setup.idx_to_type(FunKit::ObjectType::gamma) == "gamma");
  REQUIRE(setup.idx_to_type(FunKit::ObjectType::SymmFactor) == "SymmFactor");

  FunKit::Object field = {FunKit::ObjectType::Field, {{phi, 1}}};
  std::string str;
  FunKit::print(setup, field, str);
  REQUIRE(str == "Field[{phi},{a}]");

  FunKit::Object gamma = {FunKit::ObjectType::gamma, {{phi, -1}, {phi, 2}}};
  str.clear();
  FunKit::print(setup, gamma, str);
  REQUIRE(str == "gamma[{phi,phi},{-a,b}]");
}

TEST_CASE("Print JSON equations", "[io][json]")
{
  FunKit::Input input = FunKit::read_input(BOILERPLATE_DIR + "scalar.toml");
  input.options.simplify = false;
  const FunKit::Setup &setup = input.setup;
  const FunKit::FieldIdx phi = setup.field_to_idx("phi");

  FunKit::FTerm term;
  term.value = Rational(1, 2);
  term.push_back({FunKit::ObjectType::Propagator, {{phi, 1}, {phi, 2}}});
  term.push_back({setup.type_to_idx("Rdot"), {{phi, -1}, {phi, -2}}});
  FunKit::FEq eq = {term, term};

  const auto json_of = [&](const FunKit::FEq &terms) {
    FunKit::EquationResult result{.spec = &input.equations.at(0), .terms = terms, .pool = setup.theory->pool};
    result.factors.assign(terms.size(), result.pool.number(1));
    std::ostringstream text;
    FunKit::print_json(input, result, text);
    return text.str();
  };

  // Must be valid JSON with the documented output schema
  const auto data = nlohmann::json::parse(json_of(eq));
  REQUIRE(data["funkit_output_version"] == 2);
  REQUIRE(data["input_file"] == BOILERPLATE_DIR + "scalar.toml");
  REQUIRE(data["stages"]["derivatives"] == true);
  REQUIRE(data["stages"]["truncate"] == true);
  REQUIRE(data["stages"]["simplify"] == false);
  REQUIRE(data["equation"].size() == 2);
  const auto &t = data["equation"][0];
  REQUIRE(t[0]["prefactor"] == "1/2");
  REQUIRE(t[1]["type"] == "Propagator");
  REQUIRE(t[1]["legs"] == nlohmann::json::parse(R"([["phi",1],["phi",2]])"));
  REQUIRE(t[2]["type"] == "Rdot");
  REQUIRE(t[2]["legs"] == nlohmann::json::parse(R"([["phi",-1],["phi",-2]])"));

  // An empty equation is still valid JSON
  REQUIRE(nlohmann::json::parse(json_of({}))["equation"].empty());
}

TEST_CASE("JSON output round-trips the full scalar flow", "[io][json]")
{
  const FunKit::Input input = FunKit::read_input(BOILERPLATE_DIR + "scalar-flow.toml");
  const FunKit::Setup &setup = input.setup;
  const FunKit::EquationResult result = FunKit::derive(setup, input.equations.at(0));
  const FunKit::FEq &feq = result.terms;

  std::ostringstream out;
  FunKit::print_json(input, result, out);
  const auto data = nlohmann::json::parse(out.str());

  // Scalar 2-point flow: polarization (+1) and tadpole (-1/2)
  REQUIRE(data["equation"].size() == 2);
  // Exact coefficients: integers stay JSON numbers, fractions become strings
  const auto prefactor = [](const nlohmann::json &entry) {
    const auto &p = entry["prefactor"];
    return p.is_string() ? Rational::parse(p.get<std::string>()) : Rational(p.get<std::int64_t>());
  };
  std::vector<Rational> prefs;
  for (const auto &t : data["equation"])
    prefs.push_back(prefactor(t[0]));
  std::sort(prefs.begin(), prefs.end());
  REQUIRE(prefs == std::vector<Rational>{Rational(-1, 2), 1});
  REQUIRE(data["equation"][0][0]["prefactor"].is_string() != data["equation"][1][0]["prefactor"].is_string());

  // Semantic round-trip: mapping every emitted name back through the setup's
  // name maps must reproduce the in-memory equation exactly
  const auto &eq = data["equation"];
  REQUIRE(eq.size() == feq.size());
  for (size_t i = 0; i < feq.size(); ++i) {
    REQUIRE(prefactor(eq[i][0]) == feq[i].value);
    REQUIRE(eq[i].size() == feq[i].size() + 1);
    for (size_t j = 0; j < feq[i].size(); ++j) {
      const auto &obj = eq[i][j + 1];
      REQUIRE(setup.type_to_idx(obj["type"].get<std::string>()) == feq[i][j].type);
      REQUIRE(obj["legs"].size() == feq[i][j].legs.size());
      for (size_t k = 0; k < feq[i][j].legs.size(); ++k) {
        REQUIRE(setup.field_to_idx(obj["legs"][k][0].get<std::string>()) == feq[i][j].legs[k].first);
        REQUIRE(obj["legs"][k][1].get<FunKit::Idx>() == feq[i][j].legs[k].second);
      }
    }
  }
}

TEST_CASE("Print setup", "[io]")
{
  auto [setup, feq] = FunKit::parse(BOILERPLATE_DIR + "yukawa.toml");

  std::ostringstream oss;
  FunKit::print(setup, oss);
  REQUIRE(oss.str() == R"(Setup:
  objects:        [Phidot (cf:1 of:1 io:1),
                   R (cf:0 of:1 io:1),
                   Rdot (cf:0 of:1 io:1),
                   S (cf:0 of:1 io:1)]
  commuting:      [phi[p]]
  grassmann:      [[psibar,{a},psi,{a}]]
  Truncation:
    Field:        all
    Propagator:   [phi,phi],[psibar,psi]
    GammaN:       [phi],[psibar,psi],[phi,phi],[phi,psibar,psi]
    Phidot:       all
    R:            all
    Rdot:         [phi,phi],[psibar,psi]
    S:            all)");
}

TEST_CASE("Print a setup with indices of the fields", "[io]")
{
  const std::string path = write_tmp("funkit_print_setup.toml", R"(
    equation = [ { name = "E", terms = [ ] } ]
    [[fields.commuting]]
    name = "A"
    indices = [ "v", "c" ]
    [[fields.commuting]]
    name = "s"
    [[fields.grassmann]]
    pair = [ "cb", "c" ]
    indices = [ "c" ]
    [truncation]
    GammaN = [ [ "A", "A" ], [ "cb", "c" ] ]
    Field = "none"
  )");
  auto [setup, feq] = FunKit::parse(path);

  std::ostringstream oss;
  FunKit::print(setup, oss);
  REQUIRE(oss.str() == R"(Setup:
  objects:        [Phidot (cf:1 of:1 io:1),
                   R (cf:0 of:1 io:1),
                   Rdot (cf:0 of:1 io:1),
                   S (cf:0 of:1 io:1)]
  commuting:      [A[p,{v,c}],
                   s[p]]
  grassmann:      [[cb,{c},c,{c}]]
  Truncation:
    Field:        none
    Propagator:   all
    GammaN:       [A,A],[cb,c]
    Phidot:       all
    R:            all
    Rdot:         all
    S:            all)");
}

TEST_CASE("Symmetries are printed as cycles and exchanges", "[io][symmetry]")
{
  FunKit::Symmetries symmetries;
  symmetries.add({{{1, 3}, {2, 4}}, -1});
  symmetries.add({{{1, 2}}, std::nullopt});
  symmetries.add_exchange({5, 6, 7});
  symmetries.finalize();
  std::ostringstream out;
  FunKit::print(symmetries, out);
  REQUIRE(out.str() == "Symmetries:\n  (1 3)(2 4) -> -1\n  (1 2) -> sign of the fields\n  exchange 5, 6, 7\n");

  // Nothing to print without symmetries
  FunKit::Symmetries none;
  none.finalize();
  out.str("");
  FunKit::print(none, out);
  REQUIRE(out.str().empty());
}
