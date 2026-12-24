#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

#include "funkit.hpp"
#include "theory/basis.hpp"
#include "theory/theory.hpp"

using Catch::Matchers::ContainsSubstring;
using FunKit::Basis;
using FunKit::BasisIndex;
using FunKit::IndexSpace;
using FunKit::Rational;

namespace
{
  namespace fs = std::filesystem;

  void write(const fs::path &path, const std::string &content)
  {
    fs::create_directories(path.parent_path());
    std::ofstream file(path);
    file << content;
  }

  // A fresh, empty directory for one test
  fs::path fresh_directory(const std::string &name)
  {
    const fs::path directory =
        fs::temp_directory_path() / ("funkit_basis_test_" + name + "_" + std::to_string(getpid()));
    fs::remove_all(directory);
    fs::create_directories(directory);
    return directory;
  }

  FunKit::Setup load_file(const fs::path &path) { return std::get<0>(FunKit::parse(path.string())); }

  // The input file of load(), one per process, since ctest runs the test cases in parallel
  const fs::path input_path = fs::temp_directory_path() / ("funkit_basis_test_" + std::to_string(getpid()) + ".toml");

  // Parse an input that consists of an empty equation plus the given TOML
  FunKit::Setup load(const std::string &toml)
  {
    write(input_path, "equation = [ { name = \"E\", terms = [ ] } ]\n" + toml);
    return load_file(input_path);
  }

  const Basis &basis(const FunKit::Setup &setup, std::string_view name)
  {
    const Basis *found = setup.theory->find_basis(name);
    REQUIRE(found);
    return *found;
  }

  // The quark-gluon vertex basis of TensorBases, reduced to two elements
  const std::string aqbq = R"toml(
[basis.AqbqSimple]
description = "Two elements of the quark-gluon vertex"
author = "TensorBases"
fields = ["A", "qb", "q"]
groups = { color = "SU", flavor = "SU" }
legs = [
  { momentum = "p1", indices = ["mu", "a1"], types = ["Lorentz", "adj(color)"] },
  { momentum = "p2", indices = ["d2", "A2", "F2"], types = ["Dirac", "fund(color)", "fund(flavor)"] },
  { momentum = "p3", indices = ["d3", "A3", "F3"], types = ["Dirac", "fund(color)", "fund(flavor)"] },
]
momentum_conservation = { p1 = "-p2 - p3" }
vertex_basis = false
elements = [
  "T[color, a1, A2, A3] delta[flavor, F2, F3] transProj[p1, mu, rho] (I gamma[rho, d2, d3])",
  "T[color, a1, A2, A3] delta[flavor, F2, F3] longProj[p1, mu, rho] (-I gamma[rho, d2, d3])",
]
)toml";

  // A minimal basis with the given extra keys, for the error tests
  std::string minimal(const std::string &extra)
  {
    return "[basis.B]\n"
           "legs = [{ momentum = \"p1\", indices = [\"mu\"], types = [\"Lorentz\"] },\n"
           "        { momentum = \"p2\", indices = [\"nu\"], types = [\"Lorentz\"] }]\n"
           "elements = [\"delta[mu, nu]\"]\n" +
           extra;
  }
} // namespace

TEST_CASE("Basis read from an input file", "[basis]")
{
  const auto setup = load(aqbq);
  const Basis &b = basis(setup, "AqbqSimple");
  REQUIRE(b.name == "AqbqSimple");
  REQUIRE(b.origin == input_path.string());
  REQUIRE(b.description == "Two elements of the quark-gluon vertex");
  REQUIRE(b.author == "TensorBases");

  REQUIRE(b.groups.size() == 2);
  REQUIRE(b.groups[0].name == "color");
  REQUIRE(b.groups[0].algebra->kind() == "SU");
  REQUIRE(b.groups[1].name == "flavor");
  // No requirements beyond the algebra
  REQUIRE_FALSE(b.groups[0].rank);
  REQUIRE_FALSE(b.groups[0].explicit_components);
  REQUIRE_FALSE(b.heat_bath);

  REQUIRE(b.legs.size() == 3);
  REQUIRE(b.legs[0].field == "A");
  REQUIRE(b.legs[1].field == "qb");
  REQUIRE(b.legs[2].field == "q");
  REQUIRE(b.legs[0].momentum == "p1");
  REQUIRE(b.legs[0].indices ==
          std::vector<BasisIndex>{{"mu", {IndexSpace::Lorentz, "", ""}}, {"a1", {IndexSpace::Group, "color", "adj"}}});
  REQUIRE(b.legs[2].indices == std::vector<BasisIndex>{{"d3", {IndexSpace::Dirac, "", ""}},
                                                       {"A3", {IndexSpace::Group, "color", "fund"}},
                                                       {"F3", {IndexSpace::Group, "flavor", "fund"}}});

  REQUIRE(b.dependent_momentum == 0u);
  REQUIRE_FALSE(b.vertex_basis);

  REQUIRE(b.elements.size() == 2);
  REQUIRE(FunKit::to_text(b.elements[1]) ==
          "T[color, a1, A2, A3] delta[flavor, F2, F3] longProj[p1, mu, rho] (-I gamma[rho, d2, d3])");
}

TEST_CASE("Basis that needs a particular theory", "[basis]")
{
  // As the Fierz bases of TensorBases for two flavours at finite temperature
  const auto setup = load(R"toml(
[basis.Nf2]
groups = { color = "SU", flavor = { algebra = "SU", N = 2, explicit = true } }
heat_bath = true
legs = [
  { momentum = "p1", indices = ["d1", "F1"], types = ["Dirac", "fund(flavor)"] },
  { momentum = "p2", indices = ["d2", "F2"], types = ["Dirac", "fund(flavor)"] },
]
elements = ["gamma[0, d1, d2] eps[flavor, F1, F2]"]
)toml");
  const Basis &b = basis(setup, "Nf2");
  REQUIRE(b.groups[0].algebra->kind() == "SU");
  REQUIRE_FALSE(b.groups[0].rank);
  REQUIRE(b.groups[1].algebra->kind() == "SU");
  REQUIRE(b.groups[1].rank == 2);
  REQUIRE(b.groups[1].explicit_components);
  REQUIRE(b.heat_bath);
}

TEST_CASE("Basis whose elements are the vertices", "[basis]")
{
  REQUIRE(basis(load(minimal("vertex_basis = true\n")), "B").vertex_basis);
  REQUIRE_FALSE(basis(load(minimal("")), "B").vertex_basis);
}

TEST_CASE("Names of basis elements", "[basis]")
{
  const std::string two = "[basis.B]\n"
                          "legs = [{ momentum = \"p1\", indices = [\"mu\"], types = [\"Lorentz\"] },\n"
                          "        { momentum = \"p2\", indices = [\"nu\"], types = [\"Lorentz\"] }]\n"
                          "elements = [\"transProj[p1, mu, nu]\", \"longProj[p1, mu, nu]\"]\n";
  const auto named = load(two + "names = [\"transverse\", \"longitudinal\"]\n");
  REQUIRE(basis(named, "B").element_names == std::vector<std::string>{"transverse", "longitudinal"});
  REQUIRE(basis(named, "B").element_label(1) == "longitudinal");
  const auto unnamed = load(two);
  REQUIRE(basis(unnamed, "B").element_names.empty());
  REQUIRE(basis(unnamed, "B").element_label(1) == "2");

  const std::vector<std::pair<std::string, std::string>> cases = {
      {"[\"one\"]", "Basis 'B' has 2 elements, but 'names' lists 1."},
      {"[\"one\", \"one\"]", "'names' of basis 'B' lists 'one' twice."},
      {"[\"one\", \"2nd\"]", "The name '2nd' of an element of basis 'B' must be a symbol without '$'."},
      {"[\"one\", 2]", "Each entry of 'names' of basis 'B' must be a string"}};
  for (const auto &[names, message] : cases) {
    INFO(names);
    REQUIRE_THROWS_WITH(load(two + "names = " + names + "\n"), ContainsSubstring(message));
  }
}

TEST_CASE("Basis errors", "[basis]")
{
  const std::vector<std::pair<std::string, std::string>> cases = {
      {minimal("colour = 1\n"), "Unknown key 'colour' in [basis.B]"},
      {"[basis.B]\nelements = [\"1\"]\n", "Basis 'B' needs 'legs'"},
      {"[basis.B-1]\n", "The basis name 'B-1' must consist of letters, digits and '_', starting with a letter"},

      // Groups and index types
      {minimal("groups = { color = \"SV\" }\n"), "The formal group 'color' of basis 'B' has the unknown algebra 'SV'"},
      {minimal("groups = { color = 3 }\n"),
       "The formal group 'color' of basis 'B' must be an algebra name or a table such as { algebra = \"SU\", N = 3 }"},
      {minimal("groups = { color = { N = 3 } }\n"), "The formal group 'color' of basis 'B' needs an 'algebra'"},
      {minimal("groups = { color = { algebra = \"SU\", rank = 3 } }\n"),
       "Unknown key 'rank' in the formal group 'color' of basis 'B'. Allowed: algebra, N, explicit."},
      {minimal("groups = { color = { algebra = \"SU\", N = 0 } }\n"),
       "The rank N of the formal group 'color' of basis 'B' must be a positive integer"},
      {minimal("groups = { color = { algebra = \"SU\", N = \"Nc\" } }\n"),
       "The rank N of the formal group 'color' of basis 'B' must be a positive integer"},
      {minimal("groups = { u = { algebra = \"U1\", N = 1 } }\n"),
       "The formal group 'u' of basis 'B' has the algebra U1, which has no rank"},
      {minimal("groups = { color = { algebra = \"SU\", explicit = 1 } }\n"), "'explicit' of the formal group 'color'"},
      {minimal("heat_bath = 1\n"), "'heat_bath' of basis 'B' must be a boolean"},
      {minimal("groups = { u = \"U1\", color = \"SU\" }\nfields = [\"A\"]\n"),
       "Basis 'B' has 2 legs, but 'fields' lists 1"},
      {"[basis.B]\nlegs = [{ momentum = \"p1\", indices = [\"a\"], types = [\"adj(color)\"] }]\n",
       "Leg 1 of basis 'B': the index type 'adj(color)' names 'color', which is not one of its groups"},
      {"[basis.B]\ngroups = { color = \"SU\" }\nlegs = [{ momentum = \"p1\", indices = [\"a\"], types = "
       "[\"spin(color)\"] }]\n",
       "Leg 1 of basis 'B': the group 'color' (SU) has no representation 'spin'; it has fund, adj"},
      {"[basis.B]\nlegs = [{ momentum = \"p1\", indices = [\"a\"], types = [\"adj[color]\"] }]\n",
       "Leg 1 of basis 'B': the index type 'adj[color]' must be \"Lorentz\", \"Dirac\" or a representation of a "
       "group, such as \"adj(color)\""},
      {"[basis.B]\nlegs = [{ momentum = \"p1\", indices = [\"a\", \"b\"], types = [\"Lorentz\"] }]\n",
       "Leg 1 of basis 'B' has 2 indices, but 1 types"},
      {"[basis.B]\nlegs = [{ momentum = \"p1\", indices = [\"a\"], types = [\"Lorentz\"] },\n"
       "  { momentum = \"p2\", indices = [\"a\"], types = [\"Lorentz\"] }]\n",
       "The name 'a' appears twice in the legs of basis 'B'"},
      {"[basis.B]\nlegs = [{ momentum = \"p1\", indices = [\"p1\"], types = [\"Lorentz\"] }]\n",
       "The name 'p1' appears twice in the legs of basis 'B'"},
      {"[basis.B]\nlegs = [{ momentum = \"p1\", indices = [\"a$1\"], types = [\"Lorentz\"] }]\n",
       "Leg 1 of basis 'B': the index 'a$1' must be a symbol without '$'"},
      {"[basis.B]\nlegs = [{ indices = [\"a\"], types = [\"Lorentz\"] }]\n", "Leg 1 of basis 'B' needs a 'momentum'"},

      // Momentum conservation
      {minimal("momentum_conservation = { p1 = \"p2\" }\n"),
       "'momentum_conservation' of basis 'B' must give p1 as minus the sum of the other leg momenta, -p2, got p2"},
      {minimal("momentum_conservation = { q = \"-p2\" }\n"),
       "'momentum_conservation' of basis 'B' names 'q', which is not the momentum of a leg"},
      {minimal("momentum_conservation = { p1 = \"-p2\", p2 = \"-p1\" }\n"),
       "'momentum_conservation' of basis 'B' must name at most one momentum, got 2"},
      {minimal("momentum_conservation = { p1 = \"-sp[p2, p2]\" }\n"),
       "'momentum_conservation' of basis 'B' must give p1 as minus the sum of the other leg momenta, -p2, got "
       "-sp[p2, p2]"},

      // The vertex and the products of two elements follow from the fields at the legs
      {minimal("vertex_structure = \"Tensor[1, 2]\"\n"),
       "Basis 'B' gives 'vertex_structure', but the vertex and the products of elements follow from the fields at "
       "the legs; remove it."},
      {minimal("inner_product = \"Tensor1[1, 2] Tensor2[1, 2]\"\n"), "Basis 'B' gives 'inner_product', but"},
      {minimal("canonical_product = \"Tensor1[1, 2] Tensor2[2, 1]\"\n"), "Basis 'B' gives 'canonical_product', but"},

      // Elements
      {"[basis.B]\nlegs = [{ momentum = \"p1\", indices = [], types = [] }]\n", "Basis 'B' needs 'elements'"},
      {minimal("") + "\n[basis.C]\nlegs = []\nelements = [\"a +\"]\n", "Element 1 of basis 'C'"},
  };
  for (const auto &[toml, message] : cases) {
    INFO(toml);
    REQUIRE_THROWS_WITH(load(toml), ContainsSubstring(message));
  }
}

TEST_CASE("Basis files on the search paths", "[basis]")
{
  const std::string file_text = minimal("description = \"in bases\"\n");
  const auto renamed = [&](const std::string &name, const std::string &text) {
    std::string result = text;
    result.replace(result.find("[basis.B]"), 9, "[basis." + name + "]");
    return result;
  };
  // An input whose rules use these bases, after the lines `top`
  const std::vector<std::string> objects{"GammaN", "R"};
  const auto using_bases = [&](const std::vector<std::string> &names, const std::string &top = "") {
    std::string input = "equation = [ { name = \"E\", terms = [ ] } ]\n" + top +
                        "[[fields.commuting]]\nname = \"A\"\nindices = [\"Lorentz\"]\n";
    for (std::size_t i = 0; i < names.size(); ++i)
      input += "[[rule]]\nobject = \"" + objects.at(i) + "\"\nfields = [\"A\", \"A\"]\nbasis = \"" + names[i] +
               "\"\ndressings = { 1 = \"1\" }\n";
    return input;
  };

  SECTION("The input file's directory is searched by default")
  {
    const fs::path directory = fresh_directory("default");
    write(directory / "bases" / "Mine.toml", renamed("Mine", file_text));
    write(directory / "bases" / "Unused.toml", "not a basis");
    write(directory / "run.toml", using_bases({"Mine"}));
    const auto setup = load_file(directory / "run.toml");
    const Basis &b = basis(setup, "Mine");
    REQUIRE(b.description == "in bases");
    REQUIRE(b.origin == (directory / "bases" / "Mine.toml").string());
    REQUIRE_FALSE(setup.theory->find_basis("Unused"));
  }

  SECTION("Search paths come first, relative to the input file, and may be absolute")
  {
    const fs::path directory = fresh_directory("paths");
    const fs::path elsewhere = fresh_directory("paths_elsewhere");
    write(directory / "bases" / "Mine.toml", renamed("Mine", file_text));
    write(directory / "lib" / "bases" / "Mine.toml", renamed("Mine", minimal("description = \"in lib\"\n")));
    write(elsewhere / "bases" / "Other.json",
          R"({"basis": {"Other": {"legs": [{"momentum": "p1", "indices": ["mu"], "types": ["Lorentz"]},
                                            {"momentum": "p2", "indices": ["nu"], "types": ["Lorentz"]}],
                                  "elements": ["delta[mu, nu]"]}}})");
    write(directory / "run.toml",
          using_bases({"Mine", "Other"}, "search_paths = [\"lib\", \"" + elsewhere.generic_string() + "\"]\n"));
    const auto setup = load_file(directory / "run.toml");
    REQUIRE(basis(setup, "Mine").description == "in lib");
    REQUIRE(basis(setup, "Other").origin == (elsewhere / "bases" / "Other.json").string());
  }

  SECTION("A file is read once, and only without a basis of this name in the input")
  {
    const fs::path directory = fresh_directory("own");
    write(directory / "bases" / "Mine.toml", renamed("Mine", file_text));
    write(directory / "run.toml", using_bases({"Mine", "Mine"}));
    REQUIRE(load_file(directory / "run.toml").theory->bases.size() == 1);

    write(directory / "run.toml",
          using_bases({"Mine", "Mine"}) + renamed("Mine", minimal("description = \"in the input\"\n")));
    const auto setup = load_file(directory / "run.toml");
    REQUIRE(basis(setup, "Mine").description == "in the input");
    REQUIRE(setup.theory->bases.size() == 1);
  }

  SECTION("Rules keep their bases when further ones are read")
  {
    const fs::path directory = fresh_directory("many");
    std::string input = using_bases({});
    for (int i = 0; i < 20; ++i) {
      const std::string name = "B" + std::to_string(i), field = "A" + std::to_string(i);
      write(directory / "bases" / (name + ".toml"), renamed(name, file_text));
      input += "[[fields.commuting]]\nname = \"" + field + "\"\nindices = [\"Lorentz\"]\n";
      input += "[[rule]]\nobject = \"R\"\nfields = [\"" + field + "\", \"" + field + "\"]\nbasis = \"" + name +
               "\"\ndressings = { 1 = \"1\" }\n";
    }
    write(directory / "run.toml", input);
    const auto setup = load_file(directory / "run.toml");
    const auto &rules = setup.theory->rules.rules();
    REQUIRE(rules.size() == 20);
    for (std::size_t i = 0; i < rules.size(); ++i)
      REQUIRE(rules[i].basis == setup.theory->find_basis("B" + std::to_string(i)));
  }

  SECTION("A basis file read by itself")
  {
    const fs::path directory = fresh_directory("alone");
    write(directory / "Mine.toml", renamed("Mine", file_text));
    const Basis b = FunKit::read_basis_file((directory / "Mine.toml").string());
    REQUIRE(b.name == "Mine");
    REQUIRE(b.description == "in bases");
    REQUIRE(b.origin == (directory / "Mine.toml").string());
    write(directory / "Other.toml", renamed("Mine", file_text));
    REQUIRE_THROWS_WITH(FunKit::read_basis_file((directory / "Other.toml").string()),
                        ContainsSubstring("must define the basis 'Other' and nothing else, as [basis.Other]"));
    REQUIRE_THROWS_WITH(FunKit::read_basis_file((directory / "None.toml").string()), ContainsSubstring("None.toml"));
  }

  SECTION("Errors")
  {
    const fs::path directory = fresh_directory("errors");
    write(directory / "bases" / "Wrong.toml", renamed("Right", file_text));
    write(directory / "bases" / "Extra.toml", renamed("Extra", file_text) + "\n[spacetime]\ndimension = 3\n");

    const auto fails = [&](const std::string &toml, const std::string &message) {
      INFO(message);
      write(directory / "run.toml", toml);
      REQUIRE_THROWS_WITH(load_file(directory / "run.toml"), ContainsSubstring(message));
    };
    fails(using_bases({"Missing"}),
          "In rule 1 (GammaN of A, A): there is no basis 'Missing': the input has no [basis.Missing], and there is no "
          "Missing.toml or Missing.json in " +
              (directory / "bases").string() + ", ");
    fails(using_bases({"Wrong"}), "In rule 1 (GammaN of A, A): " + (directory / "bases" / "Wrong.toml").string() +
                                      " must define the basis 'Wrong' and nothing else, as [basis.Wrong]");
    fails(using_bases({"Extra"}),
          (directory / "bases" / "Extra.toml").string() + " must define the basis 'Extra' and nothing else");
    fails(using_bases({"../Extra"}), "The basis name '../Extra' must consist of letters");
    fails(using_bases({}, "search_paths = \"lib\"\n"), "'search_paths' must be");
    fails(using_bases({}) + "[bases]\nload = [\"Extra\"]\n", "Unknown key 'bases'");
  }
}
