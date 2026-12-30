#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <filesystem>
#include <string>
#include <vector>

#include "emit/kernel_arguments.hpp"
#include "expr/parser.hpp"
#include "form.hpp"
#include "funkit.hpp"
#include "theory/elaborate.hpp"
#include "write_tmp.hpp"

using Catch::Matchers::ContainsSubstring;
using Strings = std::vector<std::string>;

namespace
{
  const std::string dressing = "SplineInterpolator1D<double, FocusedLogCoordinates1D<double>>";

  const std::string theory = R"toml(
[groups.colour]
algebra = "SU"
N = "Nc"
[symbols]
parameters = ["k", "T"]
functions = ["ZA[p]", "Zc[p]", "dtZA[p]"]
[[fields.commuting]]
name = "A"
indices = ["Lorentz", "adj(colour)"]
[output]
dir = "out"
formats = ["json"]
[frame.prop]
loop = ["L", "cosL"]
external = ["P"]
parameters = ["T"]
[frame.prop.momenta]
p = ["P", "0", "0", "0"]
l1 = ["L cosL", "L Sqrt[1 - cosL^2]", "0", "T"]
)toml";

  const std::string types = R"toml(
[cpp_types]
dressing = "SplineInterpolator1D<double, FocusedLogCoordinates1D<double>>"
)toml";

  const std::string lists = R"toml(
[argument_lists]
scalars = [{ names = ["k", "T"], type = "double" }]
gauge = [
  { list = "scalars" },
  { names = ["ZA", "Zc"], type = "dressing", shared_grid = "momentum_grid" },
  { names = ["dtZA"], type = "SplineInterpolator1D<float, Grid>" },
]
)toml";

  const std::string flows = "[flows]\nname = \"YangMillsFlows\"\ndir = \"flows\"\n";

  const std::string settings = R"toml(
integrator = "Integrator_p2_1ang"
coordinates = ["FocusedLogCoordinates1D<double>"]
execution = "GPU"
number = "double"
regulator = "DiFfRG::PolynomialExpRegulator<>"
)toml";

  const std::string named_settings = "[diffrg_settings.propagator]" + settings;

  // The gluon two-point function with a kernel K, to which `lines` are added
  std::string equation(const std::string &lines)
  {
    return R"toml(
[[equation]]
name = "ZA"
terms = [[ { type = "FDOp", legs = [["A", 101]] }, { type = "FDOp", legs = [["A", 102]] },
           { type = "Propagator", legs = [["AnyField", 1], ["AnyField", 2]] },
           { type = "Rdot", legs = [["AnyField", -1], ["AnyField", -2]] } ]]
legs = [ { superindex = 101, momentum = "p", Lorentz = "mu", "adj(colour)" = "a" },
         { superindex = 102, momentum = "-p", Lorentz = "nu", "adj(colour)" = "b" } ]
[[equation.contract]]
name = "trace"
expr = "delta[mu, nu] delta[a, b]"
[[equation.kernel]]
name = "K"
contracts = ["trace"]
backend = "form"
frame = "prop"
values = { Nc = 3 }
)toml" + lines +
           "\n";
  }

  const std::string with_gauge = "arguments = \"gauge\"\n";
  const std::string with_settings = with_gauge + "diffrg = { settings = \"propagator\" }\n";

  FunKit::Input load(const std::string &toml)
  {
    return FunKit::read_input(write_tmp("funkit_diffrg_input_test.toml", theory + toml));
  }

  FunKit::KernelSpec kernel(const std::string &toml) { return load(toml).kernels.at(0); }

  void fails(const std::string &toml, const std::string &message)
  {
    INFO(message);
    REQUIRE_THROWS_WITH(load(toml), ContainsSubstring(message));
  }

  // `text` with `from`, which occurs in it, replaced by `to`
  std::string replaced(std::string text, const std::string &from, const std::string &to)
  {
    const auto at = text.find(from);
    REQUIRE(at != std::string::npos);
    return text.replace(at, from.size(), to);
  }
} // namespace

TEST_CASE("An argument list is inserted into another and used by a kernel", "[diffrg][input]")
{
  using Arguments = std::vector<FunKit::KernelArgument>;
  const Arguments expected{{"k", "double", ""},
                           {"T", "double", ""},
                           {"ZA", dressing, "momentum_grid"},
                           {"Zc", dressing, "momentum_grid"},
                           {"dtZA", "SplineInterpolator1D<float, Grid>", ""}};
  const std::string frame_without_T =
      replaced(replaced(theory, "parameters = [\"T\"]\n", ""), "\"0\", \"T\"]", "\"0\", \"0\"]");
  const auto read = [&](const std::string &toml) {
    return FunKit::read_input(write_tmp("funkit_diffrg_input_test.toml", frame_without_T + toml)).kernels.at(0);
  };
  const FunKit::KernelSpec plain = read(types + lists + equation(with_gauge));
  CHECK(plain.arguments == expected);
  CHECK_FALSE(plain.diffrg);

  // Written out in the kernel, also mixed with names that have no type
  CHECK(read(types + lists + equation("arguments = [\"T\", { names = [\"ZA\"], type = \"dressing\" }]")).arguments ==
        Arguments{{"T", "", ""}, {"ZA", dressing, ""}});
  CHECK(read(types + lists +
             equation("arguments = [{ names = [\"T\"], type = \"double\", differentiable = true }, \"k\"]"))
            .arguments == Arguments{{"T", "double", "", true}, {"k", "", ""}});
  CHECK(read(types + lists + equation("arguments = [{ list = \"scalars\" }, \"ZA\"]")).arguments ==
        Arguments{{"k", "double", ""}, {"T", "double", ""}, {"ZA", "", ""}});

  // The order of the lists does not matter
  const std::string backwards = "[argument_lists]\n"
                                "gauge = [{ list = \"scalars\" }, { names = [\"ZA\"], type = \"dressing\" }]\n"
                                "scalars = [{ list = \"scale\" }, \"T\"]\nscale = [\"k\"]\n";
  CHECK(read(types + backwards + equation("arguments = \"gauge\"")).arguments ==
        Arguments{{"k", "", ""}, {"T", "", ""}, {"ZA", dressing, ""}});
}

TEST_CASE("DiFfRG settings are read", "[diffrg][input]")
{
  const std::string head = types + lists + named_settings + flows;
  const FunKit::Input input = load(head + equation(with_settings));
  REQUIRE(input.flows);
  CHECK(input.flows->name == "YangMillsFlows");
  CHECK(input.flows->dir == (std::filesystem::temp_directory_path() / "flows").string());

  const auto diffrg = input.kernels.at(0).diffrg;
  REQUIRE(diffrg);
  CHECK(diffrg->integrator == "Integrator_p2_1ang");
  CHECK(diffrg->coordinates == Strings{"FocusedLogCoordinates1D<double>"});
  CHECK(diffrg->execution == FunKit::DiffrgSettings::Execution::Gpu);
  CHECK(diffrg->number == FunKit::NumberType::Double);
  CHECK(diffrg->regulator == "DiFfRG::PolynomialExpRegulator<>");
  CHECK_FALSE(diffrg->map_points);

  // All of them written in the kernel
  CHECK(kernel(types + lists + flows + equation(with_gauge + "[equation.kernel.diffrg]" + settings)).diffrg == diffrg);

  // A kernel replaces single keys of the named settings. The variable P is an argument like any other then.
  const auto changed =
      kernel(head + equation("arguments = [{ list = \"gauge\" }, { names = [\"P\"], type = \"double\" }]\n"
                             "diffrg = { settings = \"propagator\", number = \"float\", execution = \"TBB\", "
                             "coordinates = [], map_points = true }"));
  auto expected = *diffrg;
  expected.number = FunKit::NumberType::Float;
  expected.execution = FunKit::DiffrgSettings::Execution::Tbb;
  expected.coordinates = {};
  expected.map_points = true;
  CHECK(changed.diffrg == expected);
  CHECK(changed.frame.external.empty());
  CHECK(changed.frame.parameters == Strings{"T", "P"});
}

TEST_CASE("Kernels for DiFfRG need no [output]", "[diffrg][input]")
{
  const std::string inputs = types + lists + named_settings + flows,
                    output = "[output]\ndir = \"out\"\nformats = [\"json\"]\n";
  const auto without_output = [&](const std::string &toml) {
    return FunKit::read_input(write_tmp("funkit_diffrg_input_test.toml", replaced(theory, output, "") + toml));
  };
  const FunKit::Input input = without_output(inputs + equation(with_settings));
  CHECK_FALSE(input.output);
  CHECK(input.flows);

  // ... but others do, and so do contractions without a library to write
  const std::string plain = equation("");
  REQUIRE_THROWS_WITH(
      without_output(inputs + plain),
      ContainsSubstring("The kernel 'K' has no DiFfRG settings, so [output] is needed: where to write it."));
  REQUIRE_THROWS_WITH(without_output(inputs + plain.substr(0, plain.find("[[equation.kernel]]"))),
                      ContainsSubstring("Equation 'ZA' has contractions, so [output] is needed"));
}

TEST_CASE("Names from [cpp_types] stand for coordinates and regulators too", "[diffrg][input]")
{
  const std::string names = types + R"toml(
momentum_grid = "FocusedLogCoordinates1D<double>"
exponential = "DiFfRG::PolynomialExpRegulator<>"
)toml";
  const std::string by_name = replaced(replaced(settings, "\"FocusedLogCoordinates1D<double>\"", "\"momentum_grid\""),
                                       "\"DiFfRG::PolynomialExpRegulator<>\"", "\"exponential\"");
  const auto diffrg_of = [&](const std::string &table) {
    return kernel(names + lists + flows + equation(with_gauge + "[equation.kernel.diffrg]" + table)).diffrg;
  };
  REQUIRE(diffrg_of(by_name));
  CHECK(diffrg_of(by_name) == diffrg_of(settings));
}

TEST_CASE("A variable of the frame with a value is not needed by DiFfRG", "[diffrg][input]")
{
  const auto with_value = [&](const std::string &name) {
    return replaced(types + flows + named_settings +
                        equation("arguments = [{ names = [\"k\"], type = \"double\" }]\n"
                                 "diffrg = { settings = \"propagator\" }"),
                    "Nc = 3", "Nc = 3, " + name + " = 0");
  };
  const FunKit::Input input = load(with_value("T"));
  CHECK(input.kernels[0].frame.loop == Strings{"L", "cosL"});
  CHECK(input.kernels[0].frame.external == Strings{"P"});
  CHECK(input.kernels[0].frame.parameters.empty());
  // cosL is no symbol of the theory, unlike T
  fails(replaced(with_value("cosL"), "names = [\"k\"]", "names = [\"k\", \"cosL\"]"),
        "the argument 'cosL' has a value in 'values'.");
  fails(with_value("P"), "'coordinates' needs a point to give, but the frame 'prop' has no external variables, except "
                         "with a value in 'values' or in 'arguments'.");
}

TEST_CASE("Defaults for all kernels", "[diffrg][input]")
{
  // The kernel K of equation() with only these lines besides its name and contractions
  const auto short_equation = [](const std::string &lines) {
    return replaced(equation(lines), "backend = \"form\"\nframe = \"prop\"\nvalues = { Nc = 3 }\n", "");
  };
  const std::string head = types + lists + flows + R"toml(
[kernel_defaults]
backend = "form"
frame = "prop"
values = { Nc = 3 }
arguments = "gauge"
diffrg = { execution = "GPU", number = "double", regulator = "DiFfRG::PolynomialExpRegulator<>" }
[diffrg_settings.short]
integrator = "Integrator_p2_1ang"
coordinates = ["FocusedLogCoordinates1D<double>"]
[diffrg_settings.fast]
integrator = "Integrator_p2_1ang"
coordinates = []
number = "float"
)toml";
  const FunKit::KernelSpec expected = kernel(types + lists + named_settings + flows + equation(with_settings));

  const FunKit::KernelSpec filled = kernel(head + short_equation("diffrg = { settings = \"short\" }"));
  CHECK(filled.backend == expected.backend);
  CHECK(filled.frame.name == "prop");
  CHECK(filled.values == expected.values);
  CHECK(filled.arguments == expected.arguments);
  CHECK(filled.diffrg == expected.diffrg);

  // The kernel's own keys come first, then the named settings, then the defaults
  const auto diffrg = [&](const std::string &table) {
    return *kernel(head + short_equation("diffrg = " + table)).diffrg;
  };
  CHECK(diffrg("{ settings = \"fast\" }").number == FunKit::NumberType::Float);
  CHECK(diffrg("{ settings = \"fast\", number = \"double\" }").number == FunKit::NumberType::Double);
  CHECK(diffrg("{ settings = \"fast\", execution = \"TBB\" }").execution == FunKit::DiffrgSettings::Execution::Tbb);
  const std::string with_name = replaced(head, "diffrg = {", "diffrg = { settings = \"fast\",");
  CHECK(kernel(with_name + short_equation("diffrg = {}")).diffrg->number == FunKit::NumberType::Float);
  CHECK(kernel(with_name + short_equation("diffrg = { settings = \"short\" }")).diffrg == expected.diffrg);

  // Values are combined; arguments are replaced as a whole. Without 'diffrg', the kernel stays a plain function
  const FunKit::KernelSpec plain = kernel(head + short_equation("values = { T = 0 }\narguments = [\"k\"]"));
  CHECK(plain.values == std::vector<std::pair<std::string, FunKit::Rational>>{{"Nc", 3}, {"T", 0}});
  CHECK(plain.arguments == std::vector<FunKit::KernelArgument>{{"k", "", ""}});
  CHECK_FALSE(plain.diffrg);
  CHECK(kernel(head + short_equation("values = { Nc = 2 }\narguments = [\"k\"]")).values ==
        std::vector<std::pair<std::string, FunKit::Rational>>{{"Nc", 2}});

  // Also for a [[kernel]]
  const FunKit::Input shared =
      load(head + short_equation("diffrg = { settings = \"fast\" }") +
           "[[kernel]]\nname = \"S\"\ncontracts = [\"ZA.trace\"]\ndiffrg = { settings = \"short\" }\n");
  REQUIRE(shared.kernels.size() == 2);
  CHECK(shared.kernels[1].arguments == expected.arguments);
  CHECK(shared.kernels[1].diffrg == expected.diffrg);

  const auto defaults_fail = [&](const std::string &line, const std::string &message) {
    fails(types + lists + "[kernel_defaults]\n" + line + "\n" + equation(""), message);
  };
  defaults_fail("contracts = [\"trace\"]", "Unknown key 'contracts' in [kernel_defaults]");
  defaults_fail("diffrg = { num = \"float\" }", "Unknown key 'num' in 'diffrg' in [kernel_defaults]");
  defaults_fail("values = 3", "'values' in [kernel_defaults] must be a table");
  fails(types + lists + short_equation(""), "In equation 'ZA', kernel 'K': 'backend' is missing.");
}

TEST_CASE("Mistakes in argument lists", "[diffrg][input]")
{
  const auto list_fails = [](const std::string &entries, const std::string &message) {
    fails(types + "[argument_lists]\nscalars = [\"k\"]\nbad = " + entries + "\n" + equation(""),
          "In [argument_lists], 'bad': " + message);
  };
  list_fails("\"scalars\"", "the list must be an array");
  list_fails("[{ list = \"other\" }]", "there is no list 'other' (there are: scalars, bad).");
  fails(types + "[argument_lists]\nbad = [\"k\", { list = \"worse\" }]\nworse = [{ list = \"bad\" }]\n" + equation(""),
        "There is a cycle in [argument_lists]: bad -> worse -> bad.");
  fails(types + "[argument_lists]\nscalars = [\"k\"]\n" + equation("arguments = [{ list = \"gauge\" }]"),
        "there is no list 'gauge' (there are: scalars).");
  list_fails("[{ list = \"scalars\", type = \"double\" }]", "Unknown key 'type'");
  list_fails("[{ names = [\"k\"] }]", "'type' is missing for k.");
  list_fails("[{ type = \"double\" }]", "an entry needs 'names' or 'list'.");
  list_fails("[{ names = [], type = \"double\" }]", "'names' is empty.");
  list_fails("[{ names = [\"k\"], type = \"double\", shared = \"p\" }]", "Unknown key 'shared'");
  list_fails("[{ list = \"scalars\" }, \"k\"]", "the argument 'k' appears twice.");
  list_fails("[{ names = [\"ZA\"], type = \"dresing\" }]", "the type 'dresing' is not in [cpp_types]");
  list_fails("[{ names = [\"k\"], type = \"double\", shared_grid = \"p\" }]", "'shared_grid' needs an interpolator");
  fails("[cpp_types]\ndouble = \"float\"\n" + equation(""), "'double' in [cpp_types] is a C++ type already.");
  fails(equation("arguments = \"gauge\""), "there is no list 'gauge' in [argument_lists].");
  fails(equation("arguments = [{ names = [\"Zq\"], type = \"double\" }]"),
        "the argument 'Zq' is neither a parameter nor a function in [symbols].");
}

TEST_CASE("Mistakes in DiFfRG settings", "[diffrg][input]")
{
  const std::string head = types + lists + flows;
  const auto settings_fail = [&](const std::string &from, const std::string &to, const std::string &message) {
    fails(head + equation(with_gauge + "[equation.kernel.diffrg]" + replaced(settings, from, to)),
          "In equation 'ZA', kernel 'K': " + message);
  };
  settings_fail("number = \"double\"", "", "'number' is missing in 'diffrg'.");
  settings_fail("\"GPU\"", "\"gpu\"", "'execution' in 'diffrg' must be \"GPU\", \"TBB\" or \"Threads\", got \"gpu\".");
  settings_fail("number = \"double\"", "number = \"half\"", "'number' in 'diffrg' must be \"double\" or \"float\"");
  settings_fail("\"Integrator_p2_1ang\"", "\"\"", "'integrator' in 'diffrg' is empty.");
  settings_fail("\"FocusedLogCoordinates1D<double>\"", "\"momentum_grd\"",
                "'momentum_grd' in 'coordinates' is not in [cpp_types], nor a C++ type with '<' or '::'.");
  settings_fail("\"DiFfRG::PolynomialExpRegulator<>\"", "\"PolynomialExpRegulator\"",
                "'PolynomialExpRegulator' in 'regulator' is not in [cpp_types], nor a C++ type with '<' or '::'.");
  settings_fail("number", "integrate = [\"L\"]\nnumber", "Unknown key 'integrate'");
  settings_fail("number", "Number", "Unknown key 'Number'");
  settings_fail("number", "map_points = 1\nnumber", "'map_points' in 'diffrg' must be a boolean, got ");

  const auto arguments_fail = [&](const std::string &arguments, const std::string &message) {
    fails(head + named_settings + equation(arguments + "\ndiffrg = { settings = \"propagator\" }"),
          "In equation 'ZA', kernel 'K': " + message);
  };
  arguments_fail("arguments = [\"T\"]", "'arguments' must start with k for DiFfRG.");
  arguments_fail("arguments = [{ names = [\"k\"], type = \"double\" }]",
                 "the parameter 'T' of the frame 'prop' needs a place in 'arguments', or a value in 'values'.");
  arguments_fail("arguments = [{ list = \"scalars\" }, { names = [\"L\"], type = \"double\" }]",
                 "the argument 'L' is a variable that the frame 'prop' integrates over.");
  arguments_fail("arguments = [{ names = [\"T\", \"k\"], type = \"double\" }]",
                 "'arguments' must start with k for DiFfRG.");
  arguments_fail("arguments = [{ list = \"scalars\" }, \"ZA\"]", "the argument 'ZA' needs a type for DiFfRG.");
  arguments_fail("arguments = [{ names = [\"k\", \"T\", \"ZA\"], type = \"double\" }]",
                 "the function 'ZA' cannot have the type double.");
  arguments_fail("arguments = [{ list = \"scalars\" }, { names = [\"RB\"], type = \"dressing\" }]",
                 "'RB' comes from the regulator, so it cannot be in 'arguments'.");

  arguments_fail("arguments = [{ names = [\"k\"], type = \"float\", differentiable = true }]",
                 "'differentiable' needs the type double, not float.");
  arguments_fail("arguments = [{ names = [\"k\"], type = \"double\", differentiable = 1 }]",
                 "'differentiable' must be a boolean, got 1.");

  fails(head + named_settings +
            "[frame.tree]\nparameters = [\"T\"]\nmomenta = { p = [\"T\", \"0\", \"0\", \"0\"], l1 = "
            "[\"T\", \"0\", \"0\", \"0\"] }\n" +
            replaced(equation(with_settings), "\"prop\"", "\"tree\""),
        "In equation 'ZA', kernel 'K': the frame 'tree' has no variable in 'loop' for DiFfRG to integrate over.");

  fails(head + equation(with_settings), "there are no [diffrg_settings.propagator].");
  fails(types + lists + named_settings + equation(with_settings), "[flows] is needed");
  fails(replaced(head, "YangMillsFlows", "K") + named_settings + equation(with_settings),
        "The kernel 'K' has the name of the flows");
  fails(head + "[diffrg_settings.bad]\nintegrater = \"x\"\n" + equation(""), "Unknown key 'integrater'");
}

TEST_CASE("A Gram matrix has no loop integral", "[diffrg][input]")
{
  const std::string gram = replaced(equation(with_settings), "name = \"trace\"\nexpr = \"delta[mu, nu] delta[a, b]\"",
                                    "name = \"trace\"\nvertex = \"AA\"\non = [101, 102]\nfields = [\"A\", \"A\"]\n"
                                    "elements = [1]\ngram = true");
  const std::string head = types + lists + flows + named_settings;
  fails(head + gram, "In equation 'ZA', kernel 'K': the contraction 'trace' has a Gram matrix, which DiFfRG would "
                     "integrate too; compute it in a kernel without 'diffrg'.");
  CHECK_NOTHROW(load(head + replaced(gram, "gram = true", "")));
}

TEST_CASE("The outputs of a kernel as formulas", "[diffrg][input]")
{
  const std::string head = types + lists + flows + named_settings;
  const auto with_outputs = [&](const std::string &outputs, const std::string &lines) {
    return head + replaced(equation(lines), "contracts = [\"trace\"]", "outputs = { " + outputs + " }");
  };
  const auto text = [](const FunKit::Input &input, FunKit::ScalarId scalar) {
    return input.setup.theory->pool.to_text(scalar);
  };

  // They keep their order. Terms without a contraction are outside of the integral
  const FunKit::Input input = load(with_outputs(
      R"(etaA = "2 trace/ZA[k]", dtZ = "-(trace - 3 Zc[P])/ZA[pabs[p]] + T Zc[P] + trace", zero = "trace + k - k")",
      with_settings));
  const FunKit::KernelSpec &spec = input.kernels.at(0);
  CHECK(spec.contracts == std::vector<FunKit::ContractRef>{{0, 0}});
  REQUIRE(spec.outputs.size() == 3);
  CHECK(spec.outputs[0].name == "etaA");
  REQUIRE(spec.outputs[0].integrand.size() == 1);
  CHECK(text(input, spec.outputs[0].integrand[0].factor) == "2/ZA[k]");
  CHECK(spec.outputs[0].integrand[0].contraction == FunKit::ContractRef{0, 0});
  CHECK_FALSE(spec.outputs[0].constant);
  CHECK(spec.outputs[1].name == "dtZ");
  REQUIRE(spec.outputs[1].integrand.size() == 2);
  CHECK(text(input, spec.outputs[1].integrand[0].factor) == "-1/ZA[sp[p, p]^(1/2)]");
  CHECK(text(input, spec.outputs[1].integrand[1].factor) == "1");
  REQUIRE(spec.outputs[1].constant);
  CHECK_THAT(text(input, *spec.outputs[1].constant),
             ContainsSubstring("3 Zc[P]/ZA[sp[p, p]^(1/2)]") && ContainsSubstring("T Zc[P]"));
  CHECK(spec.outputs[2].name == "zero");
  CHECK_FALSE(spec.outputs[2].constant);

  // For contractions of several equations, and elements of a basis by number or name
  const std::string joint =
      replaced(replaced(equation(with_settings),
                        "name = \"trace\"\nexpr = \"delta[mu, nu] "
                        "delta[a, b]\"",
                        "name = \"proj\"\nprojector = \"AA\"\non = [101, 102]\nelements = \"all\""),
               "[[equation.kernel]]", "[[kernel]]");
  const auto basis = [&](const std::string &formula) {
    return head + replaced(joint, "contracts = [\"trace\"]", "outputs = { Z = \"" + formula + "\" }");
  };
  const FunKit::KernelSpec shared = kernel(basis("ZA.proj[2] - 2 ZA.proj[1]"));
  CHECK(shared.contracts == std::vector<FunKit::ContractRef>{{0, 0}});
  REQUIRE(shared.outputs.at(0).integrand.size() == 2);
  CHECK(shared.outputs[0].integrand[0].element == 1);
  CHECK(shared.outputs[0].integrand[1].element == 0);
  CHECK(shared.needs({0, 0}, 1));
  CHECK_FALSE(shared.needs({0, 1}, 0));

  // The real part of a formula, also of the terms that are not integrated
  const FunKit::Input real =
      load(with_outputs(R"(x = "3 trace + 2 Re[I k trace + (1 + I T) Zc[P]] - Re[Re[trace]]")", with_settings));
  const FunKit::OutputFormula &output = real.kernels.at(0).outputs.at(0);
  REQUIRE(output.integrand.size() == 3);
  CHECK(text(real, output.integrand[0].factor) == "3");
  CHECK_FALSE(output.integrand[0].real_part);
  CHECK(text(real, output.integrand[1].factor) == "2 I k");
  CHECK(output.integrand[1].real_part);
  CHECK(text(real, output.integrand[2].factor) == "-1");
  CHECK(output.integrand[2].real_part);
  REQUIRE(output.constant);
  CHECK(text(real, *output.constant) == "2 Zc[P]");

  const auto formula_fails = [&](const std::string &formula, const std::string &message) {
    fails(with_outputs("x = \"" + formula + "\"", with_settings), message);
  };
  const std::string where = "In equation 'ZA', kernel 'K': 'x' in 'outputs': ";
  formula_fails("trace^2", where + "'trace^2' is not linear in the contractions");
  formula_fails("trace trace", "is not linear in the contractions");
  formula_fails("k/trace", "is not linear in the contractions");
  formula_fails("Sqrt[trace]", "is not linear in the contractions");
  formula_fails("trace + Zc[pabs[l1]]", "'l1' is not a linear combination of the momenta p");
  formula_fails("trace + L", "Unknown symbol 'L'");
  formula_fails("trace + trase", "Unknown symbol 'trase'");
  formula_fails("trace[1]", "'trace[1]' has an element, but the contraction has no basis");
  formula_fails("I k Re[trace]", "'I k Re[trace]' has a real part times a complex factor");
  formula_fails("Re[trace, k]", "'Re[trace, k]' must have one argument");
  formula_fails("k", "In equation 'ZA', kernel 'K': 'outputs' has no contraction.");
  formula_fails("trace +", "unexpected end of input");
  fails(basis("ZA.proj"), "In kernel 'K': 'Z' in 'outputs': 'ZA.proj' must give one element, as in ZA.proj[");
  fails(basis("ZA.proj[7]"), "'7'");
  fails(basis("ZA.projj[1]"), "'Z' in 'outputs': in the equation 'ZA' there is no contraction 'projj'");
  fails(basis("ZC.proj[1]"), "'outputs' names 'ZC.proj', but there is no equation 'ZC'");
  fails(with_outputs("x = \"trace\"", with_settings + "contracts = [\"trace\"]\n"),
        "give either 'contracts' or 'outputs', not both.");
  fails(with_outputs("x = \"trace + k\"", ""),
        "'x' in 'outputs' has a term without a contraction, which is outside of the integral. Only a kernel with "
        "'diffrg' can have one.");
  fails(replaced(with_outputs("x = \"trace\"", with_settings), "x = \"trace\"", "x = 3"),
        "'x' in 'outputs' must be a string");
  const std::string trace_is_a_name =
      replaced(with_outputs("x = \"ZA[1]\"", with_settings), "name = \"trace\"", "name = \"ZA\"");
  fails(trace_is_a_name, "'ZA' is a contraction, but also a name of the theory or a variable of the frame");
}

TEST_CASE("Mistakes in [flows]", "[diffrg][input]")
{
  fails("[flows]\nname = \"Flows\"\n" + equation(""), "'dir' is missing in [flows].");
  fails("[flows]\ndir = \"flows\"\n" + equation(""), "'name' is missing in [flows].");
  fails("[flows]\nname = \"my flows\"\ndir = \"flows\"\n" + equation(""), "The name of the flows 'my flows'");
  fails("[flows]\nname = \"Flows\"\ndir = \"\"\n" + equation(""), "'dir' in [flows] is empty.");
}

TEST_CASE("Regulator functions are known without being arguments", "[diffrg][input]")
{
  const FunKit::Input input = load(types + lists + named_settings + flows + equation(with_settings));
  FunKit::KernelSpec spec = input.kernels.at(0);
  const FunKit::Theory &theory = *input.setup.theory;
  FunKit::TracedKernel kernel{theory.pool, {}, {}, {}};
  kernel.inputs = {FunKit::Elaborator(theory, {}, kernel.scalars).scalar(FunKit::parse_expr("RB[k^2, k^2] Zc[k]"))};
  REQUIRE_NOTHROW(FunKit::express_in_arguments(kernel, spec, theory, form()));
  spec.diffrg.reset();
  REQUIRE_THROWS_WITH(FunKit::express_in_arguments(kernel, spec, theory, form()), ContainsSubstring("depends on RB, "));

  // A plain kernel has them as arguments
  const FunKit::KernelSpec plain = ::kernel(equation("arguments = [\"k\", \"RB\", \"Zc\"]"));
  REQUIRE_NOTHROW(FunKit::express_in_arguments(kernel, plain, theory, form()));
}
