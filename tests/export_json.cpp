#include <catch2/catch_test_macros.hpp>

#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "export/json.hpp"
#include "parse.hpp"
#include "rules/equation.hpp"
#include "tensor/momentum.hpp"
#include "write_tmp.hpp"

using json = nlohmann::ordered_json;
using FunKit::Rational;
using FunKit::ScalarId;

namespace
{
  Rational rational(const json &value)
  {
    return value.is_number_integer() ? Rational(value.get<std::int64_t>()) : Rational::parse(value.get<std::string>());
  }

  FunKit::Momentum momentum(const json &array)
  {
    FunKit::Momentum p;
    for (const json &c : array)
      p.coefficients.push_back(rational(c));
    return p;
  }

  // The scalars of the node list, interned into `pool`: per node its id there
  std::vector<ScalarId> rebuild(const json &nodes, FunKit::ScalarPool &pool, const std::vector<std::string> &names)
  {
    std::vector<ScalarId> ids;
    for (const json &node : nodes) {
      const std::string kind = node.at("kind");
      if (kind == "number")
        ids.push_back(pool.number(rational(node.at("value"))));
      else if (kind == "I")
        ids.push_back(pool.imag());
      else if (kind == "symbol")
        ids.push_back(pool.symbol(node.at("name").get<std::string>()));
      else if (kind == "call") {
        std::vector<ScalarId> args;
        for (const json &arg : node.at("args"))
          args.push_back(ids.at(arg.get<std::size_t>()));
        ids.push_back(pool.call(node.at("head").get<std::string>(), args));
      } else if (kind == "add") {
        std::vector<ScalarId> terms{pool.number(rational(node.at("constant")))};
        for (const json &term : node.at("terms"))
          terms.push_back(pool.mul(pool.number(rational(term[1])), ids.at(term[0].get<std::size_t>())));
        ids.push_back(pool.add(terms));
      } else if (kind == "mul") {
        std::vector<ScalarId> factors{pool.number(rational(node.at("coefficient")))};
        for (const json &factor : node.at("factors"))
          factors.push_back(pool.pow(ids.at(factor[0].get<std::size_t>()), rational(factor[1])));
        ids.push_back(pool.mul(factors));
      } else if (kind == "pow")
        ids.push_back(
            pool.pow(ids.at(node.at("base").get<std::size_t>()), ids.at(node.at("exponent").get<std::size_t>())));
      else if (kind == "sp")
        ids.push_back(FunKit::scalar_product(pool, node.at("head").get<std::string>(), momentum(node.at("momenta")[0]),
                                             momentum(node.at("momenta")[1]), names));
      else
        FAIL("unknown node kind " + kind);
    }
    return ids;
  }

  // Every momentum array in `value`: values of "momentum" keys and the arguments of scalar products
  void momentum_arrays(const json &value, std::vector<json> &arrays)
  {
    if (value.is_object()) {
      for (const auto &[key, entry] : value.items()) {
        if (key == "momentum")
          arrays.push_back(entry);
        else if (key == "momenta" && value.contains("kind"))
          for (const json &p : entry)
            arrays.push_back(p);
        else
          momentum_arrays(entry, arrays);
      }
    } else if (value.is_array())
      for (const json &entry : value)
        momentum_arrays(entry, arrays);
  }
} // namespace

TEST_CASE("Expressions with elements of other contractions in the JSON export", "[export][json]")
{
  std::ifstream file(BOILERPLATE_DIR + "gluon-loop.toml");
  std::string text{std::istreambuf_iterator<char>(file), {}};
  text.replace(text.find("\"qcd.toml\""), 10, "\"" + BOILERPLATE_DIR + "qcd.toml\"");
  text += "[[equation.contract]]\nname = \"mixed\"\n"
          "expr = \"proj[1] - 2 elem[1] sp[p, p] + delta[mu, nu] delta[a, b]\"\n";
  const FunKit::Input input = FunKit::read_input(write_tmp("funkit_export_json_elements.toml", text));
  const json equation = FunKit::to_json(input.setup, FunKit::derive(input.setup, input.equations[0]));
  const json &tensor = equation["contractions"][4]["tensor"];
  REQUIRE(tensor.size() == 3);
  REQUIRE(tensor[0]["elements"] == json::parse(R"([{"contraction": "proj", "element": 1}])"));
  REQUIRE(tensor[0]["factors"].empty());
  REQUIRE(tensor[1]["elements"] == json::parse(R"([{"contraction": "elem", "element": 1}])"));
  REQUIRE(tensor[2]["factors"].size() == 2);
  REQUIRE_FALSE(tensor[2].contains("elements"));
}

TEST_CASE("The JSON export of an equation", "[export][json]")
{
  const FunKit::Input input = FunKit::read_input(BOILERPLATE_DIR + "gluon-loop.toml");
  const FunKit::EquationResult result = FunKit::derive(input.setup, input.equations[0]);
  const json equation = FunKit::to_json(input.setup, result);

  SECTION("Its parts")
  {
    std::vector<std::string> keys;
    for (const auto &[key, value] : equation.items())
      keys.push_back(key);
    REQUIRE(keys == std::vector<std::string>{"format", "version", "equation", "theory", "momenta", "scalars",
                                             "external_indices", "indices", "diagrams", "contractions"});
    REQUIRE(equation["format"] == "funkit-equation");
    REQUIRE(equation["version"] == 1);
    REQUIRE(equation["momenta"] == json::parse(R"([{"name": "p", "fermi": false, "external": true},
                                               {"name": "l1", "fermi": false, "external": false}])"));
    REQUIRE(equation["external_indices"] == json::parse(R"([
      {"superindex": 101, "field": "A", "momentum": [1, 0], "indices": ["mu", "a"], "name": "x"},
      {"superindex": 102, "field": "A", "momentum": [-1, 0], "indices": ["nu", "b"], "name": "y"}])"));
    // The equation's labels leg by leg, then the dummies of its expressions
    REQUIRE(equation["indices"] == json::parse(R"j({"mu": "Lorentz", "a": "adj(colour)", "nu": "Lorentz",
                                                 "b": "adj(colour)", "rho": "Lorentz"})j"));

    const json &diagram = equation["diagrams"][0];
    REQUIRE(diagram["skeleton"]["coefficient"] == "1/2");
    REQUIRE(diagram["loop_momenta"] == json::parse(R"(["l1"])"));
    REQUIRE(diagram["coefficient"] == "1/2");
    REQUIRE(diagram["factors"].size() == 4);
    REQUIRE(diagram["factors"][0].contains("propagator"));
    REQUIRE(diagram["factors"][1].contains("tensor"));

    const json &projector = equation["contractions"][0];
    REQUIRE(projector["projector"] == "AA");
    REQUIRE(projector["groups"] == json::parse(R"({"color": "colour"})"));
    REQUIRE(projector["elements"] == json::parse("[1]"));
    REQUIRE(projector["keep"] == json::parse("[1]"));
    REQUIRE(projector["legs"] == json::parse(R"([{"momentum": [-1, 0], "indices": ["nu", "b"]},
                                                 {"momentum": [1, 0], "indices": ["mu", "a"]}])"));
    REQUIRE(equation["contractions"][1]["vertex"] == "AA");
    REQUIRE(equation["contractions"][1]["gram"] == true);
    REQUIRE(equation["contractions"][3] == json::parse(R"({"name": "full"})"));
  }

  SECTION("The whole file, checked by hand once")
  {
    std::ifstream file(FIXTURE_DIR + "export/gluon-loop.json");
    REQUIRE(file);
    REQUIRE(equation == json::parse(file));
  }

  SECTION("Its scalars, rebuilt from the node list, are the equation's")
  {
    // Rebuilt into a copy of the equation's pool, every scalar must be found as the node it was written from
    FunKit::ScalarPool pool = result.pool;
    std::vector<std::string> names;
    for (const json &p : equation["momenta"])
      names.push_back(p["name"]);
    const std::vector<ScalarId> ids = rebuild(equation["scalars"], pool, names);
    const auto id = [&](const json &position) { return ids.at(position.get<std::size_t>()); };

    const FunKit::InsertedDiagram &diagram = result.diagrams[0];
    for (std::size_t f = 0; f < diagram.factors.size(); ++f) {
      const json &factor = equation["diagrams"][0]["factors"][f];
      if (const auto *sum = std::get_if<FunKit::TensorSum>(&diagram.factors[f])) {
        REQUIRE(factor["tensor"].size() == sum->terms.size());
        for (std::size_t t = 0; t < sum->terms.size(); ++t)
          REQUIRE(id(factor["tensor"][t]["coefficient"]) == sum->terms[t].coefficient);
      } else {
        const auto &ref = std::get<FunKit::PropagatorRef>(diagram.factors[f]);
        for (std::size_t t = 0; t < ref.dressings.size(); ++t)
          REQUIRE(id(factor["propagator"]["inverse_dressings"][t]) == ref.dressings[t]);
      }
    }
    for (std::size_t c = 0; c < 3; ++c)
      REQUIRE(id(equation["contractions"][c]["prefactor"]) == input.equations[0].contracts[c].prefactor);
    REQUIRE(id(equation["theory"]["index_types"]["adj(colour)"]["dimension"]) ==
            pool.add(pool.pow(pool.symbol("Nc"), Rational(2)), pool.number(-1)));
  }

  SECTION("Every momentum has one coefficient per momentum name")
  {
    std::vector<json> arrays;
    momentum_arrays(equation, arrays);
    REQUIRE(arrays.size() > 20);
    for (const json &array : arrays)
      REQUIRE(array.size() == 2);
  }
}

TEST_CASE("The JSON export of a quark equation", "[export][json]")
{
  const FunKit::Input input = FunKit::read_input(BOILERPLATE_DIR + "qcd-flows.toml");
  const json equation = FunKit::to_json(input.setup, FunKit::derive(input.setup, input.equations[1]));
  // The quark's momentum is fermionic, and so is the loop momentum of a quark loop
  REQUIRE(equation["momenta"][0] == json::parse(R"({"name": "k", "fermi": true, "external": true})"));
  bool fermionic_loop = false;
  for (const json &p : equation["momenta"])
    fermionic_loop |= p["name"] == "lf1" && p["fermi"] == true && p["external"] == false;
  REQUIRE(fermionic_loop);
}
