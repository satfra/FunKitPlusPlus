#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <algorithm>
#include <filesystem>
#include <sstream>

#include "funkit.hpp"
#include "write_tmp.hpp"

using FunKit::Rational;

namespace
{
  // A minimal valid input around the given extra TOML (top-level keys first, then tables), with further keys of its
  // equation
  std::string with_phi(const std::string &extra = "", const std::string &equation_keys = "")
  {
    return extra + "\n[[fields.commuting]]\nname = \"phi\"\n[[equation]]\nname = \"E\"\nterms = [ ]\n" + equation_keys;
  }

  using Catch::Matchers::ContainsSubstring;
} // namespace

TEST_CASE("Parse scalar TOML", "[parse][toml]")
{
  auto [setup, feq] = FunKit::parse(BOILERPLATE_DIR + "scalar.toml");

  REQUIRE(setup.commuting_fields.size() == 1);
  REQUIRE(setup.commuting_fields[0].first.name == "phi");
  REQUIRE(setup.grassmann_fields.empty());
  REQUIRE(setup.is_ordered_object(setup.type_to_idx("Rdot")));

  const FunKit::FieldIdx phi = setup.field_to_idx("phi");
  REQUIRE(feq.size() == 1);
  REQUIRE(feq[0].value == Rational(1, 2));
  REQUIRE(feq[0].size() == 2);
  REQUIRE(feq[0][0].type == FunKit::ObjectType::Propagator);
  REQUIRE(feq[0][0].legs[0] == FunKit::LegT{phi, 1});
  REQUIRE(feq[0][0].legs[1] == FunKit::LegT{phi, 2});
  REQUIRE(feq[0][1].type == setup.type_to_idx("Rdot"));
  REQUIRE(feq[0][1].legs[0] == FunKit::LegT{phi, -1});
  REQUIRE(feq[0][1].legs[1] == FunKit::LegT{phi, -2});

  REQUIRE(setup.truncation.max_truncation(FunKit::ObjectType::GammaN) == 4);
}

TEST_CASE("Parse Yukawa TOML", "[parse][toml]")
{
  auto [setup, feq] = FunKit::parse(BOILERPLATE_DIR + "yukawa.toml");

  REQUIRE(setup.grassmann_fields.size() == 1);
  REQUIRE(setup.grassmann_fields[0].first.name == "psibar");
  REQUIRE(setup.grassmann_fields[0].second.name == "psi");

  // The trace legs run over the full field space
  REQUIRE(feq[0][0].legs[0].first == FunKit::AnyField);
  REQUIRE(feq[0][1].legs[0].first == FunKit::AnyField);
}

TEST_CASE("Parse scalar JSON", "[parse][json]")
{
  const auto path = write_tmp("funkit_scalar.json", R"({
    "run": { "verbosity": 0 },
    "fields": { "commuting": [ { "name": "phi" } ] },
    "truncation": {
      "Rdot": [ [ "phi", "phi" ] ],
      "Propagator": [ [ "phi", "phi" ] ],
      "GammaN": [ [ "phi" ], [ "phi", "phi" ], [ "phi", "phi", "phi" ], [ "phi", "phi", "phi", "phi" ] ]
    },
    "equation": [ { "name": "E", "terms": [ [
      { "prefactor": 0.5 },
      { "type": "Propagator", "legs": [ [ "phi", 1 ], [ "phi", 2 ] ] },
      { "type": "Rdot", "legs": [ [ "phi", -1 ], [ "phi", -2 ] ] }
    ] ] } ]
  })");
  auto [setup_j, feq_j] = FunKit::parse(path);
  auto [setup_t, feq_t] = FunKit::parse(BOILERPLATE_DIR + "scalar.toml");

  // The JSON mirror must parse to the same structure as the TOML original
  REQUIRE(setup_j.objects == setup_t.objects);
  REQUIRE(setup_j.commuting_fields.size() == setup_t.commuting_fields.size());
  REQUIRE(setup_j.truncation.max_truncation(FunKit::ObjectType::GammaN) ==
          setup_t.truncation.max_truncation(FunKit::ObjectType::GammaN));

  REQUIRE(feq_j.size() == feq_t.size());
  for (size_t i = 0; i < feq_j.size(); ++i) {
    REQUIRE(feq_j[i].value == feq_t[i].value);
    REQUIRE(feq_j[i].size() == feq_t[i].size());
    for (size_t j = 0; j < feq_j[i].size(); ++j) {
      REQUIRE(feq_j[i][j].type == feq_t[i][j].type);
      REQUIRE(feq_j[i][j].legs == feq_t[i][j].legs);
    }
  }
}

TEST_CASE("Parse without a [run] section uses the defaults", "[parse]")
{
  const std::string path = write_tmp("funkit_nosetup.toml", with_phi());
  const FunKit::Input input = FunKit::read_input(path);
  REQUIRE(input.file == path);
  REQUIRE(input.options.verbosity == 0);
  REQUIRE(input.options.truncate);
  REQUIRE(input.options.simplify);
  REQUIRE(input.setup.commuting_fields.size() == 1);
}

TEST_CASE("Parse and differentiate bare Field objects", "[parse][field]")
{
  // DSE-shaped input: a functional derivative acting on a bare field
  const auto path = write_tmp("funkit_field.toml", R"(
    [[equation]]
    name = "E"
    terms = [ [
      { type = "FDOp", legs = [ [ "phi", 101 ] ] },
      { type = "Field", legs = [ [ "phi", 1 ] ] },
      { type = "Rdot", legs = [ [ "phi", -1 ], [ "phi", -2 ] ] }
    ] ]
    [run]
    simplify = false
    [[fields.commuting]]
    name = "phi"
    [truncation]
    Rdot = [ [ "phi", "phi" ] ]
  )");
  auto [setup, feq] = FunKit::parse(path);

  const FunKit::FieldIdx phi = setup.field_to_idx("phi");
  REQUIRE(feq[0][1].type == FunKit::ObjectType::Field);
  REQUIRE(feq[0][1].legs[0] == FunKit::LegT{phi, 1});

  // d/dphi^101 (phi^1 Rdot_{12}): the Field derivative leaves a gamma...
  FunKit::resolve_derivatives(setup, feq);
  REQUIRE(feq.size() == 1);
  REQUIRE(feq[0].size() == 2);
  REQUIRE(feq[0][0].type == FunKit::ObjectType::gamma);
  REQUIRE(feq[0][0].legs[0] == FunKit::LegT{phi, -101});
  REQUIRE(feq[0][0].legs[1] == FunKit::LegT{phi, 1});

  // ...which truncation's prune contracts: gamma_101^1 Rdot_{12} = Rdot_{101,2}
  FunKit::truncate(setup, feq);
  REQUIRE(feq.size() == 1);
  REQUIRE(feq[0].value == 1);
  REQUIRE(feq[0].size() == 1);
  REQUIRE(feq[0][0].type == setup.type_to_idx("Rdot"));
  REQUIRE(feq[0][0].legs[0] == FunKit::LegT{phi, -101});
  REQUIRE(feq[0][0].legs[1] == FunKit::LegT{phi, -2});
}

TEST_CASE("Types with fixed legs are read", "[parse][fixed_legs]")
{
  // Phidot-like objects: the trailing leg(s) are pinned and never reordered
  const auto objects = R"(
    [objects]
    correlators = [ "Phidot" ]
    constant = [ "R", "Rdot" ]
    fixed_legs = { Phidot = 1 }
  )";
  auto [setup_t, feq_t] = FunKit::parse(write_tmp("funkit_fixed_legs.toml", with_phi(objects)));
  REQUIRE(setup_t.fixed_legs(setup_t.type_to_idx("Phidot")) == 1);
  REQUIRE(setup_t.fixed_legs(setup_t.type_to_idx("R")) == 0);
  REQUIRE(setup_t.fixed_legs(FunKit::ObjectType::Propagator) == 0);
  REQUIRE(setup_t.fixed_legs(FunKit::ObjectType::GammaN) == 0);
  REQUIRE(setup_t.is_correlation_function(setup_t.type_to_idx("Phidot")));
  REQUIRE_FALSE(setup_t.is_correlation_function(setup_t.type_to_idx("Rdot")));

  const auto jpath = write_tmp("funkit_fixed_legs.json", R"({
    "objects": { "correlators": [ "Phidot" ], "constant": [ "R", "Rdot" ], "fixed_legs": { "Phidot": 1 } },
    "fields": { "commuting": [ { "name": "phi" } ] },
    "equation": [ { "name": "E", "terms": [] } ]
  })");
  auto [setup_j, feq_j] = FunKit::parse(jpath);
  REQUIRE(setup_j.fixed_legs(setup_j.type_to_idx("Phidot")) == 1);

  // Unknown type names and negative counts are rejected
  REQUIRE_THROWS(
      FunKit::parse(write_tmp("funkit_fixed_legs_bad.toml", with_phi("[objects]\nfixed_legs = { Nope = 1 }"))));
  REQUIRE_THROWS(
      FunKit::parse(write_tmp("funkit_fixed_legs_neg.toml", with_phi("[objects]\ncorrelators = [ \"Phidot\" ]\n"
                                                                     "fixed_legs = { Phidot = -1 }"))));
}

TEST_CASE("Parse field declarations", "[parse][fields]")
{
  const auto path = write_tmp("funkit_fields.toml", R"(
    equation = [ { name = "E", terms = [ ] } ]
    [[fields.grassmann]]
    pair = [ "qb", "q" ]
    indices = [ "d", "c" ]
    [[fields.commuting]]
    name = "A"
    indices = [ "v", "a" ]
    [[fields.grassmann]]
    pair = [ "cb", "c" ]
    indices = [ "a" ]
    statistics = "Bose"
    [[fields.commuting]]
    pair = [ "phib", "phi" ]
    [[fields.grassmann]]
    name = "chi"
    [[fields.commuting]]
    name = "sigma"
    statistics = "Fermi"
  )");
  auto [setup, feq] = FunKit::parse(path);

  // Entries keep their order within a table; the order of the tables does not matter
  REQUIRE(setup.commuting_fields.size() == 3);
  REQUIRE(setup.commuting_fields[0].first.name == "A");
  REQUIRE(setup.commuting_fields[0].first.indices == std::vector<std::string>{"v", "a"});
  REQUIRE(setup.commuting_fields[1].first.name == "phib");
  REQUIRE(setup.commuting_fields[1].second.name == "phi");
  REQUIRE(setup.commuting_fields[2].first.name == "sigma");
  REQUIRE(setup.grassmann_fields.size() == 3);
  REQUIRE(setup.grassmann_fields[0].first.name == "qb");
  REQUIRE(setup.grassmann_fields[0].second.name == "q");
  REQUIRE(setup.grassmann_fields[0].second.indices == std::vector<std::string>{"d", "c"}); // shared by the pair
  REQUIRE(setup.grassmann_fields[2].first.name == "chi");
  REQUIRE(setup.grassmann_fields[2].second.name.empty());

  const auto idx = [&](const std::string &name) { return setup.field_to_idx(name); };

  // A commuting pair: partners, not Grassmann
  REQUIRE(setup.partner_field(idx("phib")) == idx("phi"));
  REQUIRE_FALSE(setup.is_grassmann_field(idx("phi")));
  // An unpaired Grassmann field is its own partner
  REQUIRE(setup.is_grassmann_field(idx("chi")));
  REQUIRE(setup.partner_field(idx("chi")) == idx("chi"));

  // Statistics: the default follows the parity, an explicit entry overrides it for both partners
  REQUIRE_FALSE(setup.has_fermi_statistics(idx("A")));
  REQUIRE(setup.has_fermi_statistics(idx("q")));
  REQUIRE(setup.has_fermi_statistics(idx("qb")));
  REQUIRE(setup.has_fermi_statistics(idx("chi")));
  REQUIRE_FALSE(setup.has_fermi_statistics(idx("c")));
  REQUIRE_FALSE(setup.has_fermi_statistics(idx("cb")));
  REQUIRE(setup.is_grassmann_field(idx("c"))); // a ghost still anticommutes
  REQUIRE(setup.has_fermi_statistics(idx("sigma")));
}

TEST_CASE("Parse source fields", "[parse][sources]")
{
  const auto tpath = write_tmp("funkit_sources.toml", R"(
    equation = [ { name = "E", terms = [ ] } ]
    [[fields.grassmann_source]]
    name = "QA"
    indices = [ "v" ]
    [[fields.commuting_source]]
    name = "Q"
    [[fields.commuting]]
    name = "phi"
  )");
  auto [setup, feq] = FunKit::parse(tpath);

  const FunKit::FieldIdx phi = setup.field_to_idx("phi");
  const FunKit::FieldIdx q = setup.field_to_idx("Q");
  const FunKit::FieldIdx qa = setup.field_to_idx("QA");

  REQUIRE_FALSE(setup.field_props(phi).source);
  REQUIRE(setup.field_props(q).source);
  REQUIRE_FALSE(setup.field_props(q).grassmann);
  REQUIRE(setup.field_props(qa).source);
  REQUIRE(setup.field_props(qa).grassmann);
  // Sources sit after the regular fields, whatever the order of the tables in the file
  REQUIRE(setup.commuting_fields.back().first.name == "Q");

  // Sources never appear in the AnyField expansion universe
  const auto fields = setup.all_fields();
  REQUIRE(std::find(fields.begin(), fields.end(), phi) != fields.end());
  REQUIRE(std::find(fields.begin(), fields.end(), q) == fields.end());
  REQUIRE(std::find(fields.begin(), fields.end(), qa) == fields.end());

  // The JSON mirror parses identically
  const auto jpath = write_tmp("funkit_sources.json", R"({
    "fields": {
      "commuting": [ { "name": "phi" } ],
      "commuting_source": [ { "name": "Q" } ],
      "grassmann_source": [ { "name": "QA", "indices": [ "v" ] } ]
    },
    "equation": [ { "name": "E", "terms": [] } ]
  })");
  auto [setup_j, feq_j] = FunKit::parse(jpath);
  REQUIRE(setup_j.field_props(setup_j.field_to_idx("Q")).source);
}

TEST_CASE("Parse rejects malformed field declarations", "[parse][fields][robustness]")
{
  const auto fields = [](const std::string &tables) {
    return write_tmp("funkit_bad_fields.toml", "equation = [ { name = \"E\", terms = [ ] } ]\n" + tables);
  };
  // exactly one of name / pair
  REQUIRE_THROWS_WITH(FunKit::parse(fields("[[fields.commuting]]\nname = \"a\"\npair = [ \"b\", \"c\" ]\n")),
                      ContainsSubstring("exactly one of 'name' or 'pair'"));
  REQUIRE_THROWS_WITH(FunKit::parse(fields("[[fields.commuting]]\nindices = [ ]\n")),
                      ContainsSubstring("exactly one of 'name' or 'pair'"));
  // a pair has two members
  REQUIRE_THROWS(FunKit::parse(fields("[[fields.grassmann]]\npair = [ \"a\", \"b\", \"c\" ]\n")));
  REQUIRE_THROWS(FunKit::parse(fields("[[fields.grassmann]]\npair = [ \"a\" ]\n")));
  // sources are never paired
  REQUIRE_THROWS_WITH(FunKit::parse(fields("[[fields.commuting_source]]\npair = [ \"Qb\", \"Q\" ]\n")),
                      ContainsSubstring("never paired"));
  // unknown keys and statistics values
  REQUIRE_THROWS_WITH(FunKit::parse(fields("[[fields.commuting]]\nname = \"a\"\nindex = [ ]\n")),
                      ContainsSubstring("'index'"));
  REQUIRE_THROWS_WITH(FunKit::parse(fields("[[fields.commuting]]\nname = \"a\"\nstatistics = \"Boson\"\n")),
                      ContainsSubstring("statistics"));
  REQUIRE_THROWS_WITH(FunKit::parse(fields("[[fields.bosonic]]\nname = \"a\"\n")), ContainsSubstring("'bosonic'"));
  // duplicate and reserved names
  REQUIRE_THROWS_WITH(FunKit::parse(fields("[[fields.commuting]]\nname = \"a\"\n[[fields.grassmann]]\nname = \"a\"\n")),
                      ContainsSubstring("more than once"));
  REQUIRE_THROWS_WITH(FunKit::parse(fields("[[fields.commuting]]\npair = [ \"a\", \"a\" ]\n")),
                      ContainsSubstring("more than once"));
  REQUIRE_THROWS_WITH(FunKit::parse(fields("[[fields.commuting]]\nname = \"AnyField\"\n")),
                      ContainsSubstring("reserved"));
}

TEST_CASE("Parse exact prefactors", "[parse]")
{
  const auto prefactor = [](const std::string &value) {
    const auto path =
        write_tmp("funkit_prefactor.toml", "[[equation]]\nname = \"E\"\nterms = [ [ { prefactor = " + value +
                                               " }, { prefactor = 3 } ] ]\n[[fields.commuting]]\nname = \"phi\"\n");
    return std::get<1>(FunKit::parse(path))[0].value;
  };
  REQUIRE(prefactor("\"1/6\"") == Rational(1, 2));
  REQUIRE(prefactor("\"-2/3\"") == -2);
  REQUIRE(prefactor("-1") == -3);
  REQUIRE(prefactor("0.25") == Rational(3, 4));

  REQUIRE_THROWS_WITH(prefactor("0.1"), ContainsSubstring("not an exact fraction"));
  REQUIRE_THROWS_WITH(prefactor("\"1/0\""), ContainsSubstring("zero"));
  REQUIRE_THROWS_WITH(prefactor("\"half\""), ContainsSubstring("'half'"));
  REQUIRE_THROWS_WITH(prefactor("true"), ContainsSubstring("must be a number or an expression"));
  // TOML caps integers itself; JSON allows unsigned 64-bit values
  REQUIRE_THROWS_WITH(
      FunKit::parse(write_tmp("funkit_prefactor.json",
                              R"({"equation": [{"name": "E", "terms": [[{"prefactor": 18446744073709551615}]]}]})")),
      ContainsSubstring("does not fit into 64 bits"));
}

TEST_CASE("Parse rejects unknown keys", "[parse][robustness]")
{
  REQUIRE_THROWS_WITH(FunKit::parse(write_tmp("funkit_typo_run.toml", with_phi("[run]\nverbosty = 1"))),
                      ContainsSubstring("'verbosty'"));
  REQUIRE_THROWS_WITH(FunKit::parse(write_tmp("funkit_typo_top.toml", with_phi("equations = [ ]"))),
                      ContainsSubstring("'equations'"));
  REQUIRE_THROWS_WITH(FunKit::parse(write_tmp("funkit_typo_obj.toml", with_phi("[objects]\norderd = [ ]"))),
                      ContainsSubstring("'orderd'"));
}

TEST_CASE("Parse symmetries TOML", "[parse][toml][symmetries]")
{
  const auto path = write_tmp("funkit_syms.toml", R"(
    [[fields.commuting]]
    name = "phi"
    [[equation]]
    name = "E"
    terms = [ [ { type = "Propagator", legs = [ [ "phi", 1 ], [ "phi", 2 ] ] } ] ]
    [[equation.symmetries]]
    cycles = [ [1, 2] ]
    factor = -1

    [[equation.symmetries]]
    cycles = [ [1, 2, 3] ]
  )");
  const FunKit::Input input = FunKit::read_input(path);
  const FunKit::Symmetries &symmetries = input.equations.at(0).symmetries;

  REQUIRE(symmetries.size() == 2);
  const auto &syms = symmetries.all();
  REQUIRE(syms[0].cycles == std::vector<std::vector<FunKit::Idx>>{{1, 2}});
  REQUIRE(syms[0].factor == -1);
  REQUIRE(syms[1].cycles == std::vector<std::vector<FunKit::Idx>>{{1, 2, 3}});
  REQUIRE_FALSE(syms[1].factor); // the sign of the fields
}

TEST_CASE("Parse symmetries JSON mirrors TOML", "[parse][json][symmetries]")
{
  const auto tpath = write_tmp("funkit_syms_mirror.toml", with_phi("", R"(
    [[equation.symmetries]]
    cycles = [ [1, 2] ]
    factor = -1
    [[equation.symmetries]]
    cycles = [ [3, 4], [5, 6] ]
    factor = 1
  )"));
  const auto jpath = write_tmp("funkit_syms_mirror.json", R"({
    "fields": { "commuting": [ { "name": "phi" } ] },
    "equation": [ { "name": "E", "terms": [], "symmetries": [
      { "cycles": [[1, 2]], "factor": -1 },
      { "cycles": [[3, 4], [5, 6]], "factor": 1 }
    ] } ]
  })");
  REQUIRE(FunKit::read_input(jpath).equations.at(0).symmetries.all() ==
          FunKit::read_input(tpath).equations.at(0).symmetries.all());
}

TEST_CASE("Parse rejects malformed symmetries", "[parse][robustness][symmetries]")
{
  const auto sym = [](const std::string &name, const std::string &entry) {
    return write_tmp(name, with_phi("", "[[equation.symmetries]]\n" + entry));
  };

  // factor must be +-1
  REQUIRE_THROWS(FunKit::parse(sym("funkit_sym_factor.toml", "cycles = [ [1, 2] ]\nfactor = 2\n")));
  // empty cycles list
  REQUIRE_THROWS(FunKit::parse(sym("funkit_sym_empty.toml", "cycles = [ ]\n")));
  // singleton cycle
  REQUIRE_THROWS(FunKit::parse(sym("funkit_sym_single.toml", "cycles = [ [1] ]\n")));
  // non-positive superindex
  REQUIRE_THROWS(FunKit::parse(sym("funkit_sym_zero.toml", "cycles = [ [0, 1] ]\n")));
  // overlapping cycles within one symmetry
  REQUIRE_THROWS(FunKit::parse(sym("funkit_sym_overlap.toml", "cycles = [ [1, 2], [2, 3] ]\n")));
  // exchange: at least two different positive superindices, and nothing else in the entry
  const auto exchange = [&](const std::string &entry) { return FunKit::parse(sym("funkit_sym_exchange.toml", entry)); };
  REQUIRE_NOTHROW(exchange("exchange = [ 1, 2 ]\n"));
  REQUIRE_THROWS_WITH(exchange("exchange = [ 1 ]\n"), ContainsSubstring("at least two legs"));
  REQUIRE_THROWS_WITH(exchange("exchange = [ 1, 2, 1 ]\n"), ContainsSubstring("superindex 1 appears twice"));
  REQUIRE_THROWS_WITH(exchange("exchange = [ -1, 2 ]\n"), ContainsSubstring("must be positive"));
  REQUIRE_THROWS_WITH(exchange("exchange = [ 1, 2 ]\nfactor = -1\n"), ContainsSubstring("'factor'"));
  REQUIRE_THROWS_WITH(exchange("exchange = [ 1, 2 ]\ncycles = [ [ 1, 2 ] ]\n"),
                      ContainsSubstring("either 'cycles' or 'exchange'"));
  // missing cycles key, unknown key
  REQUIRE_THROWS(FunKit::parse(sym("funkit_sym_nocycles.toml", "factor = 1\n")));
  REQUIRE_THROWS(FunKit::parse(sym("funkit_sym_typo.toml", "cycles = [ [1, 2] ]\nfactr = 1\n")));
}

TEST_CASE("Parse rejects malformed input", "[parse][robustness]")
{
  // No equation, one without terms
  REQUIRE_THROWS_WITH(FunKit::parse(write_tmp("funkit_no_terms.toml", "[[equation]]\nname = \"E\"\n")),
                      ContainsSubstring("In equation 'E': 'terms' is missing"));
  REQUIRE_THROWS_WITH(FunKit::parse(write_tmp("funkit_empty_eq.toml", "equation = [ ]\n")),
                      ContainsSubstring("There is no [[equation]]"));
  REQUIRE_THROWS(FunKit::parse(write_tmp("funkit_no_eq.toml", "[run]\nverbosity = 0\n")));
  REQUIRE_THROWS(FunKit::parse(write_tmp("funkit_no_eq.json", R"({ "run": {} })")));

  const std::string fields_str = "\n[[fields.commuting]]\nname = \"phi\"\n";

  // Objects without type or legs, malformed legs
  REQUIRE_THROWS(FunKit::parse(
      write_tmp("funkit_no_type.toml",
                "[[equation]]\nname = \"E\"\nterms = [ [ { legs = [ [ \"phi\", 1 ] ] } ] ]\n" + fields_str)));
  REQUIRE_THROWS(FunKit::parse(write_tmp(
      "funkit_no_legs.toml", "[[equation]]\nname = \"E\"\nterms = [ [ { type = \"Propagator\" } ] ]\n" + fields_str)));
  REQUIRE_THROWS(FunKit::parse(write_tmp(
      "funkit_bad_legs.toml",
      "[[equation]]\nname = \"E\"\nterms = [ [ { type = \"Propagator\", legs = [ [ \"phi\" ] ] } ] ]\n" + fields_str)));

  // Malformed truncation rules
  REQUIRE_THROWS(FunKit::parse(write_tmp("funkit_bad_trunc.toml", with_phi("[truncation]\nGammaN = 5"))));
  REQUIRE_THROWS(
      FunKit::parse(write_tmp("funkit_unknown_field_trunc.toml", with_phi("[truncation]\nGammaN = [ [ \"chi\" ] ]"))));

  // Unsupported file format, missing file
  REQUIRE_THROWS(FunKit::parse("setup.yaml"));
  REQUIRE_THROWS(FunKit::parse("/nonexistent/funkit_input.toml"));
}

TEST_CASE("TOML and JSON spellings of one input parse identically", "[parse][toml][json]")
{
  const auto toml_path = write_tmp("funkit_twin.toml", R"(
    [[equation]]
    name = "E"
    terms = [ [ { prefactor = 0.5 },
                   { type = "FDOp", legs = [ [ "phi", 101 ] ] },
                   { type = "FDOp", legs = [ [ "phi", 102 ] ] },
                   { type = "Propagator", legs = [ [ "AnyField", 1 ], [ "AnyField", 2 ] ] },
                   { type = "Rdot", legs = [ [ "AnyField", -1 ], [ "AnyField", -2 ] ] } ] ]
    [[equation.symmetries]]
    cycles = [ [ 101, 102 ] ]
    factor = -1
    [[equation.symmetries]]
    exchange = [ 101, 102 ]
    [run]
    verbosity = 0
    truncate = false
    simplify = false
    [objects]
    correlators = [ "Phidot" ]
    constant = [ "Rdot" ]
    fixed_legs = { Phidot = 1 }
    [[fields.commuting]]
    name = "phi"
    [[fields.commuting]]
    pair = [ "chib", "chi" ]
    indices = [ "a" ]
    [[fields.grassmann]]
    pair = [ "psibar", "psi" ]
    indices = [ "d" ]
    statistics = "Bose"
    [[fields.commuting_source]]
    name = "Q"
    [[fields.grassmann_source]]
    name = "QA"
    indices = [ "v" ]
    [truncation]
    Rdot = [ [ "phi", "phi" ], [ "psi", "psibar" ] ]
    GammaN = [ [ "phi", "phi" ], [ "psi", "psibar", "phi" ] ]
  )");
  const auto json_path = write_tmp("funkit_twin.json", R"({
    "equation": [ { "name": "E", "terms": [ [ { "prefactor": 0.5 },
                    { "type": "FDOp", "legs": [ [ "phi", 101 ] ] },
                    { "type": "FDOp", "legs": [ [ "phi", 102 ] ] },
                    { "type": "Propagator", "legs": [ [ "AnyField", 1 ], [ "AnyField", 2 ] ] },
                    { "type": "Rdot", "legs": [ [ "AnyField", -1 ], [ "AnyField", -2 ] ] } ] ],
    "symmetries": [ { "cycles": [ [ 101, 102 ] ], "factor": -1 }, { "exchange": [ 101, 102 ] } ] } ],
    "run": { "verbosity": 0, "truncate": false, "simplify": false },
    "objects": { "correlators": [ "Phidot" ], "constant": [ "Rdot" ], "fixed_legs": { "Phidot": 1 } },
    "fields": {
      "commuting": [ { "name": "phi" }, { "pair": [ "chib", "chi" ], "indices": [ "a" ] } ],
      "grassmann": [ { "pair": [ "psibar", "psi" ], "indices": [ "d" ], "statistics": "Bose" } ],
      "commuting_source": [ { "name": "Q" } ],
      "grassmann_source": [ { "name": "QA", "indices": [ "v" ] } ]
    },
    "truncation": { "Rdot": [ [ "phi", "phi" ], [ "psi", "psibar" ] ],
                    "GammaN": [ [ "phi", "phi" ], [ "psi", "psibar", "phi" ] ] }
  })");

  const FunKit::Input toml = FunKit::read_input(toml_path);
  const FunKit::Input json = FunKit::read_input(json_path);
  const FunKit::Setup &st = toml.setup, &sj = json.setup;
  const FunKit::EquationSpec &et = toml.equations.at(0), &ej = json.equations.at(0);
  const FunKit::FEq &ft = et.terms, &fj = ej.terms;

  const auto describe = [](const FunKit::Setup &s, const FunKit::FEq &f) {
    std::ostringstream os;
    FunKit::print(s, os);
    std::string eq;
    FunKit::print(s, f, eq);
    return os.str() + "\n" + eq;
  };
  REQUIRE(describe(st, ft) == describe(sj, fj));

  for (const FunKit::Options &options : {toml.options, json.options}) {
    REQUIRE_FALSE(options.truncate);
    REQUIRE_FALSE(options.simplify);
  }
  REQUIRE(toml.options.verbosity == json.options.verbosity);
  REQUIRE(st.fixed_leg_counts == sj.fixed_leg_counts);
  REQUIRE(et.symmetries.size() == 2);
  REQUIRE(ej.symmetries.size() == 2);
  REQUIRE(st.commuting_source_count == sj.commuting_source_count);
  REQUIRE(st.grassmann_source_count == sj.grassmann_source_count);
  REQUIRE(et.symmetries.all() == ej.symmetries.all());
  REQUIRE(ft.size() == fj.size());
  REQUIRE(ft[0].value == fj[0].value);
  for (const auto &name : {"phi", "chi", "psi", "Q", "QA"})
    REQUIRE(st.has_fermi_statistics(st.field_to_idx(name)) == sj.has_fermi_statistics(sj.field_to_idx(name)));
}

TEST_CASE("Every term of an equation has the same open superindices", "[parse][externals]")
{
  const auto input = [](const std::string &second_term) {
    return write_tmp("funkit_open_sidxs.toml", "[[equation]]\nname = \"E\"\nterms = [ [ { type = \"GammaN\", legs = [ "
                                               "[ \"phi\", -101 ], [ \"phi\", -102 ] ] } ],\n"
                                               "             [ " +
                                                   second_term + " ] ]\n[[fields.commuting]]\nname = \"phi\"\n");
  };
  // A sign factor repeats superindices without contracting them
  REQUIRE_NOTHROW(FunKit::parse(input(R"({ type = "FMinus", legs = [ [ "phi", 101 ], [ "phi", 102 ] ] },
    { type = "GammaN", legs = [ [ "phi", -102 ], [ "phi", -101 ] ] })")));
  REQUIRE_THROWS_WITH(
      FunKit::parse(input(R"({ type = "GammaN", legs = [ [ "phi", -101 ], [ "phi", -103 ] ] })")),
      Catch::Matchers::ContainsSubstring("term 2 has the open superindices 101, 103, but term 1 has 101, 102"));
}

TEST_CASE("Objects of an equation that are rejected", "[parse][validation]")
{
  using Catch::Matchers::ContainsSubstring;
  const auto term = [](const std::string &objects) {
    return FunKit::parse(write_tmp("funkit_bad_object.toml", "[[equation]]\nname = \"E\"\nterms = [ [ " + objects +
                                                                 " ] ]\n[[fields.commuting]]\nname = \"phi\"\n"));
  };

  // Superindices: not zero, and small enough that new ones fit into 32 bits
  REQUIRE_NOTHROW(term(R"({ type = "GammaN", legs = [ [ "phi", -1000000000 ] ] })"));
  REQUIRE_THROWS_WITH(term(R"({ type = "GammaN", legs = [ [ "phi", 0 ] ] })"), ContainsSubstring("must not be 0"));
  for (const std::string too_large : {"1000000001", "-1000000001", "4294967297"})
    REQUIRE_THROWS_WITH(term("{ type = \"GammaN\", legs = [ [ \"phi\", " + too_large + " ] ] }"),
                        ContainsSubstring("must lie between -1000000000 and 1000000000, got " + too_large +
                                          ": the superindices that derivatives add must still fit into 32 bits."));

  // Keys
  REQUIRE_THROWS_WITH(term(R"({ type = "GammaN", legs = [ [ "phi", 1 ] ], leg = 1 })"),
                      ContainsSubstring("Unknown key 'leg'"));
  REQUIRE_THROWS_WITH(term(R"({ prefactor = 2, type = "GammaN", legs = [ [ "phi", 1 ] ] })"),
                      ContainsSubstring("either a 'prefactor' or a 'type'"));

  // Leg counts
  for (const std::string type : {"Propagator", "gamma", "FMinus"}) {
    REQUIRE_THROWS_WITH(term("{ type = \"" + type + "\", legs = [ [ \"phi\", 1 ] ] }"),
                        ContainsSubstring("'" + type + "' needs 2 legs, got 1"));
    REQUIRE_THROWS_WITH(term("{ type = \"" + type + "\", legs = [ [ \"phi\", 1 ], [ \"phi\", 2 ], [ \"phi\", 3 ] ] }"),
                        ContainsSubstring("'" + type + "' needs 2 legs, got 3"));
  }
  for (const std::string type : {"FDOp", "Field"})
    REQUIRE_THROWS_WITH(term("{ type = \"" + type + "\", legs = [ [ \"phi\", 1 ], [ \"phi\", 2 ] ] }"),
                        ContainsSubstring("'" + type + "' needs 1 leg, got 2"));
  REQUIRE_THROWS_WITH(term(R"({ type = "GammaN", legs = [] })"), ContainsSubstring("'GammaN' needs at least 1 leg"));
}

TEST_CASE("Object types that need no declaration", "[parse]")
{
  const auto load = [](const std::string &objects) {
    return std::get<FunKit::Setup>(FunKit::parse(write_tmp("funkit_builtin_types.toml", with_phi(objects))));
  };
  using Names = std::vector<std::string>;
  const FunKit::Setup builtin = load("");
  REQUIRE(builtin.objects == Names{"Phidot", "R", "Rdot", "S"});
  for (const std::string name : {"R", "Rdot", "S"}) {
    REQUIRE(builtin.is_ordered_object(builtin.type_to_idx(name)));
    REQUIRE_FALSE(builtin.is_correlation_function(builtin.type_to_idx(name)));
    REQUIRE(builtin.fixed_legs(builtin.type_to_idx(name)) == 0);
  }
  REQUIRE(builtin.is_correlation_function(builtin.type_to_idx("Phidot")));
  REQUIRE(builtin.fixed_legs(builtin.type_to_idx("Phidot")) == 1);

  // A declaration replaces the built-in one; other types come in addition
  const FunKit::Setup declared = load("[objects]\ncorrelators = [\"V\", \"S\"]\nconstant = [\"Rdot\", \"Phidot\"]\n");
  REQUIRE(declared.objects == Names{"V", "S", "Rdot", "Phidot", "R"});
  REQUIRE(declared.is_correlation_function(declared.type_to_idx("S")));
  REQUIRE_FALSE(declared.is_correlation_function(declared.type_to_idx("Phidot")));
  REQUIRE(declared.is_ordered_object(declared.type_to_idx("R")));
  REQUIRE(declared.fixed_legs(declared.type_to_idx("Phidot")) == 0);
  const FunKit::Setup pinned = load("[objects]\nfixed_legs = { Phidot = 2 }\n");
  REQUIRE(pinned.fixed_legs(pinned.type_to_idx("Phidot")) == 2);
}

TEST_CASE("Object types that are rejected", "[parse][validation]")
{
  using Catch::Matchers::ContainsSubstring;
  const auto types = [](const std::string &objects) {
    return FunKit::parse(write_tmp("funkit_bad_types.toml", with_phi("[objects]\n" + objects)));
  };
  REQUIRE_THROWS_WITH(types("constant = [ \"GammaN\" ]"), ContainsSubstring("The object type 'GammaN' exists already"));
  REQUIRE_THROWS_WITH(types("constant = [ \"R\", \"R\" ]"), ContainsSubstring("The object type 'R' exists already"));
  REQUIRE_THROWS_WITH(types("correlators = [ \"R\" ]\nconstant = [ \"R\" ]"),
                      ContainsSubstring("The object type 'R' exists already"));
}

TEST_CASE("Integers that do not fit are rejected", "[parse][validation]")
{
  using Catch::Matchers::ContainsSubstring;
  REQUIRE_THROWS_WITH(FunKit::parse(write_tmp("funkit_big_verbosity.toml", with_phi("[run]\nverbosity = 4294967296"))),
                      ContainsSubstring("'verbosity' 4294967296 does not fit into 32 bits"));
  REQUIRE_THROWS_WITH(
      FunKit::parse(write_tmp("funkit_big_factor.toml",
                              with_phi("", "[[equation.symmetries]]\ncycles = [ [ 1, 2 ] ]\nfactor = 4294967297"))),
      ContainsSubstring("'factor' 4294967297 does not fit into 32 bits"));
  REQUIRE_THROWS_WITH(FunKit::parse(write_tmp("funkit_big_cycle.toml",
                                              with_phi("", "[[equation.symmetries]]\ncycles = [ [ 1, 4294967298 ] ]"))),
                      ContainsSubstring("symmetry cycle"));
}

TEST_CASE("How to run FORM", "[parse][form]")
{
  using Catch::Matchers::ContainsSubstring;
  const auto form = [](const std::string &table) {
    return FunKit::read_input(write_tmp("funkit_form_options.toml", with_phi(table))).form;
  };
  REQUIRE(form("").executable == "form");
  REQUIRE(form("").directory == std::filesystem::temp_directory_path() / "form_cache");
  REQUIRE(form("").processes == 0);
  const FunKit::FormOptions options =
      form("[form]\nexecutable = \"/opt/form/tform\"\ndir = \"/scratch/form\"\nprocesses = 4");
  REQUIRE(options.executable == "/opt/form/tform");
  REQUIRE(options.directory == "/scratch/form");
  REQUIRE(options.processes == 4);
  REQUIRE_THROWS_WITH(form("[form]\nprocesses = 0"), ContainsSubstring("'processes' in [form] must be at least 1"));
  REQUIRE_THROWS_WITH(form("[form]\ndir = \"\""), ContainsSubstring("'dir' in [form] is empty"));
  REQUIRE_THROWS_WITH(form("[form]\nthreads = 4"), ContainsSubstring("'threads'"));
}
