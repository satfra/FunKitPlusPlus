#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <numbers>
#include <string>
#include <vector>

#include "funkit.hpp"
#include "theory/frame.hpp"
#include "trace/scalar_value.hpp"
#include "write_tmp.hpp"

using Catch::Matchers::ContainsSubstring;
using FunKit::Frame;
using FunKit::Rational;

namespace
{
  const std::string header = R"toml(
[groups.colour]
algebra = "SU"
N = "Nc"
[symbols]
parameters = ["k", "T"]
functions = ["ZA[p]", "RA[p2]"]
[[fields.commuting]]
name = "A"
indices = ["Lorentz", "adj(colour)"]
[output]
dir = "out"
formats = ["json"]
)toml";

  const std::string frame = R"toml(
[frame.prop]
loop = ["L", "cosL"]
external = ["P"]
[frame.prop.momenta]
p = ["P", "0", "0", "0"]
l1 = ["L cosL", "L Sqrt[1 - cosL^2]", "0", "0"]
)toml";

  // The gluon two-point function with two contractions, and the lines of a kernel if there are any
  std::string equation(const std::string &kernel, const std::string &name = "ZA")
  {
    return "[[equation]]\nname = \"" + name + R"toml("
terms = [[ { type = "FDOp", legs = [["A", 101]] }, { type = "FDOp", legs = [["A", 102]] },
           { type = "Propagator", legs = [["AnyField", 1], ["AnyField", 2]] },
           { type = "Rdot", legs = [["AnyField", -1], ["AnyField", -2]] } ]]
legs = [ { superindex = 101, momentum = "p", Lorentz = "mu", "adj(colour)" = "a" },
         { superindex = 102, momentum = "-p", Lorentz = "nu", "adj(colour)" = "b" } ]
[[equation.contract]]
name = "trace"
expr = "delta[mu, nu] delta[a, b]"
[[equation.contract]]
name = "long"
expr = "vec[p, mu] vec[p, nu] delta[a, b]"
[[equation.contract]]
name = "open"
)toml" + (kernel.empty() ? "" : "[[equation.kernel]]\n" + kernel + "\n");
  }

  FunKit::Input load(const std::string &toml) { return FunKit::read_input(write_tmp("funkit_frames_test.toml", toml)); }

  // The error of reading a frame [frame.f] with these lines, after its prefix
  void frame_fails(const std::string &variables, const std::string &momenta, const std::string &message)
  {
    INFO(message);
    REQUIRE_THROWS_WITH(
        load(header + "[frame.f]\nexternal = " + variables + "\nmomenta = " + momenta + "\n" + equation("")),
        ContainsSubstring("In [frame.f]: ") && ContainsSubstring(message));
  }

  // The error of reading a kernel K with these lines, after its prefix
  void kernel_fails(const std::string &lines, const std::string &message)
  {
    INFO(message);
    REQUIRE_THROWS_WITH(load(header + frame + equation("name = \"K\"\n" + lines)),
                        ContainsSubstring("In equation 'ZA', kernel 'K': ") && ContainsSubstring(message));
  }
} // namespace

TEST_CASE("A frame is read", "[frames]")
{
  const FunKit::Input input = load(header + frame + equation(""));
  const FunKit::Theory &theory = *input.setup.theory;
  const Frame *prop = theory.find_frame("prop");
  REQUIRE(prop);
  REQUIRE_FALSE(theory.find_frame("other"));
  REQUIRE(prop->loop == std::vector<std::string>{"L", "cosL"});
  REQUIRE(prop->external == std::vector<std::string>{"P"});
  REQUIRE(prop->parameters.empty());
  REQUIRE(prop->momenta.size() == 3);
  REQUIRE(prop->momenta[1].momentum == "l1");
  const auto &l1 = prop->find("l1")->components;
  REQUIRE(l1.size() == 4);
  REQUIRE(theory.pool.to_text(l1[0]) == "L cosL");
  REQUIRE(theory.pool.to_text(l1[1]) == "L (1 - cosL^2)^(1/2)");
  // A kernel takes the variables in this order
  const Frame thermal =
      load(header + equation("name = \"K\"\ncontracts = [\"trace\"]\nbackend = \"form\"\nframe = \"propagatorFT\""))
          .kernels.at(0)
          .frame;
  REQUIRE(thermal.variables() == std::vector<std::string>{"L", "cosL", "omegaL", "omega", "P", "T"});
  REQUIRE(thermal.parameters == std::vector<std::string>{"T"});
  // The variables belong to the frame, not to the theory
  REQUIRE_FALSE(theory.symbols.find_value("L"));
}

TEST_CASE("Momenta of a frame may be sums of others", "[frames]")
{
  using Strings = std::vector<std::string>;
  const auto components = [](const FunKit::Input &input, const std::string &momentum) {
    Strings texts;
    const FunKit::Theory &theory = *input.setup.theory;
    REQUIRE(theory.find_frame("f")->find(momentum));
    for (const FunKit::ScalarId component : theory.find_frame("f")->find(momentum)->components)
      texts.push_back(theory.pool.to_text(component));
    return texts;
  };
  const std::string momenta = R"toml(
[frame.f]
loop = ["L", "x"]
external = ["P", "Q"]
[frame.f.momenta]
p3 = "-p1 - p2"
p2 = "2 (q - p1)/3"
p1 = ["P", "Q", "0", "0"]
q = ["0", "Q", "P x", "0"]
none = "0"
l1 = ["L x", "L Sqrt[1 - x^2]", "0", "0"]
l2 = "l1 + p1"
)toml";
  const FunKit::Input input = load(header + momenta + equation(""));
  CHECK(components(input, "p2") == Strings{"-2 P/3", "0", "2 x P/3", "0"});
  CHECK(components(input, "p3") == Strings{"-P/3", "-Q", "-2 x P/3", "0"});
  CHECK(components(input, "none") == Strings{"0", "0", "0", "0"});
  // In vacuum, a fermion in the loop has the momentum of a boson
  CHECK(components(input, "lf1") == components(input, "l1"));
  CHECK(components(input, "lf2") == components(input, "l2"));
  Strings names;
  for (const Frame::Entry &entry : input.setup.theory->find_frame("f")->momenta)
    names.push_back(entry.momentum);
  CHECK(names == Strings{"p3", "p2", "p1", "q", "none", "l1", "lf1", "l2", "lf2"});

  // ... unless the frame gives it, and not with a heat bath
  const FunKit::Input given = load(header + momenta + "lf1 = \"-l1\"\n" + equation(""));
  CHECK(components(given, "lf1") == Strings{"-L x", "-L (1 - x^2)^(1/2)", "0", "0"});
  const FunKit::Input thermal = load("spacetime = { heat_bath = true }\n" + header + momenta + equation(""));
  CHECK_FALSE(thermal.setup.theory->find_frame("f")->find("lf1"));
}

TEST_CASE("The momenta of a frame that are independent", "[frames]")
{
  const FunKit::Input input = load(header + R"toml(
[frame.f]
loop = ["L", "x"]
external = ["P", "Q"]
[frame.f.momenta]
p1 = ["P", "0", "0", "0"]
p2 = ["-P/2", "Sqrt[3]/2 P", "0", "0"]
p3 = ["-P/2", "-Sqrt[3]/2 P", "0", "0"]
half = "-p2/2"
none = "0"
q = ["Q", "P", "0", "0"]
l1 = ["L x", "L Sqrt[1 - x^2]", "0", "0"]
)toml" + equation(""));
  const Frame &frame = *input.setup.theory->find_frame("f");
  FunKit::ScalarPool pool = input.setup.theory->pool;
  using FunKit::Momentum;
  // Each one that is a combination of earlier ones is replaced, here p3 by -p1 - p2
  CHECK(frame.combinations({"l1", "p3", "p1", "p2", "half", "none", "q"}, pool) ==
        std::vector<Momentum>{{{1, 0, 0, 0, 0, 0, 0}},
                              {{0, 0, -1, -1, 0, 0, 0}},
                              {{0, 0, 1, 0, 0, 0, 0}},
                              {{0, 0, 0, 1, 0, 0, 0}},
                              {{0, 0, 0, Rational(-1, 2), 0, 0, 0}},
                              {{0, 0, 0, 0, 0, 0, 0}},
                              {{0, 0, 0, 0, 0, 0, 1}}});
  // Only with momenta that are asked for
  CHECK(frame.combinations({"p2", "p3"}, pool) == std::vector<Momentum>{{{1, 0}}, {{0, 1}}});
  // In vacuum, a fermion in the loop has the momentum of a boson
  CHECK(frame.combinations({"l1", "lf1"}, pool) == std::vector<Momentum>{{{1, 0}}, {{1, 0}}});
}

TEST_CASE("Mistakes in a frame", "[frames]")
{
  frame_fails(R"(["L", "L"])", R"({ p = ["L", "0", "0", "0"] })", "the variable 'L' appears twice.");
  frame_fails("[\"L\"]\nloop = [\"L\"]", R"({ p = ["L", "0", "0", "0"] })", "the variable 'L' appears twice.");
  frame_fails(R"(["l1"])", R"({ p = ["0", "0", "0", "0"] })", "the variable 'l1' has the name of a loop momentum.");
  frame_fails(R"(["ZA"])", R"({ p = ["0", "0", "0", "0"] })", "the variable 'ZA' is already a function.");
  frame_fails(R"(["Pi"])", R"({ p = ["0", "0", "0", "0"] })", "'Pi'");
  frame_fails(R"(["p"])", R"({ p = ["p", "0", "0", "0"] })", "the momentum 'p' is also a variable.");
  frame_fails(R"(["P"])", R"({ k = ["P", "0", "0", "0"] })", "'k' is already a value of the theory.");
  frame_fails(R"(["P"])", R"({ p = ["Q", "0", "0", "0"] })", "Q");
  frame_fails(R"(["P"])", R"({ p = ["P", "0", "0"] })", "has 3 components, but the spacetime dimension is 4.");
  frame_fails(R"(["P"])", "{ }", "'momenta' is empty.");
  frame_fails(R"(["P"])", R"({ p = ["P", "0", "0", "0"], q = "-r" })",
              "the momentum 'q' is wrong: 'r' is not a linear combination of the momenta p, q");
  frame_fails(R"(["P"])", R"({ p = ["P", "0", "0", "0"], q = "P p" })",
              "the momentum 'q' is wrong: 'P p' is not a linear combination of the momenta p, q");
  frame_fails(R"(["P"])", R"({ p = ["P", "0", "0", "0"], q = "p - r", r = "q/2" })",
              "There is a cycle in the momenta: q -> r -> q.");
  frame_fails(R"(["P"])", R"({ p = "0" })", "no momentum has components.");
  frame_fails(R"(["P"])", R"({ p = 3 })",
              "the momentum 'p' must be a list of components, or a sum of other momenta such as \"-p1 - p2\", got 3.");
  REQUIRE_THROWS_WITH(load(header + "[frames]\nload = [\"propagator\"]\n" + equation("")),
                      ContainsSubstring("Unknown key 'frames'"));

  REQUIRE_THROWS_WITH(load(header + "[frame.f]\nvariables = [\"P\"]\nmomenta = { }\n" + equation("")),
                      ContainsSubstring("Unknown key 'variables' in [frame.f]. Allowed: loop, external, parameters"));

  // In a symbolic dimension, all momenta have as many components
  REQUIRE_THROWS_WITH(load("spacetime = { dimension = \"d\" }\n" + header +
                           "[frame.f]\nexternal = [\"P\"]\nmomenta = { p = [\"P\", \"0\"], l1 = [\"P\"] }\n" +
                           equation("")),
                      ContainsSubstring("the momentum 'l1' has 1 components, but 'p' has 2."));
}

TEST_CASE("A kernel is read", "[frames][kernels]")
{
  const FunKit::Input input = load(header + frame + equation(R"toml(name = "K"
contracts = ["long", "trace"]
backend = "numtracer"
frame = "prop"
values = { Nc = 3, k = "1/2" }
arguments = ["ZA", "T", "RA"])toml"));
  REQUIRE(input.kernels.size() == 1);
  const FunKit::KernelSpec &kernel = input.kernels[0];
  REQUIRE(kernel.name == "K");
  REQUIRE(kernel.contracts == std::vector<FunKit::ContractRef>{{0, 1}, {0, 0}});
  REQUIRE(kernel.backend == FunKit::TraceBackend::NumTracer);
  REQUIRE(kernel.frame.name == "prop");
  REQUIRE(kernel.values == std::vector<std::pair<std::string, Rational>>{{"Nc", 3}, {"k", Rational(1, 2)}});
  REQUIRE(kernel.arguments == std::vector<FunKit::KernelArgument>{{"ZA"}, {"T"}, {"RA"}});
  REQUIRE(load(header + equation("")).kernels.empty());
}

TEST_CASE("A kernel finds its frame in the input or on the search paths", "[frames][kernels]")
{
  using Strings = std::vector<std::string>;
  const std::string kernel =
      equation("name = \"K\"\ncontracts = [\"trace\"]\nbackend = \"form\"\nframe = \"propagator\"\n");
  const FunKit::Input shipped = load(header + kernel);
  CHECK(shipped.kernels.at(0).frame.loop == Strings{"L", "cosL"});
  CHECK(shipped.setup.theory->frames.size() == 1);

  const FunKit::Input own = load(header + kernel +
                                 "[frame.propagator]\nloop = [\"x\"]\n"
                                 "momenta = { p = [\"0\", \"0\", \"0\", \"0\"], l1 = [\"x\", \"0\", \"0\", \"0\"] }\n");
  CHECK(own.kernels.at(0).frame.loop == Strings{"x"});
  CHECK(own.setup.theory->frames.size() == 1);
}

TEST_CASE("Values for variables of the frame are put into it", "[frames][kernels]")
{
  using Strings = std::vector<std::string>;
  const std::string lines = "name = \"K\"\ncontracts = [\"trace\"]\nbackend = \"form\"\nframe = \"prop\"\n";
  // The variables that are left, and the components of p and l1
  const auto check = [&](const std::string &values, const Strings &variables, const Strings &p, const Strings &l1) {
    INFO(values);
    const FunKit::Input input = load(header + frame + equation(lines + "values = { " + values + " }"));
    const Frame &result = input.kernels[0].frame;
    const auto components = [&](const std::string &momentum) {
      Strings texts;
      for (const FunKit::ScalarId component : result.find(momentum)->components)
        texts.push_back(input.setup.theory->pool.to_text(component));
      return texts;
    };
    CHECK(result.name == "prop");
    CHECK(result.variables() == variables);
    CHECK(components("p") == p);
    CHECK(components("l1") == l1);
    // The frame of the theory stays as it is
    CHECK(input.setup.theory->find_frame("prop")->variables() == Strings{"L", "cosL", "P"});
  };
  check("Nc = 3", {"L", "cosL", "P"}, {"P", "0", "0", "0"}, {"L cosL", "L (1 - cosL^2)^(1/2)", "0", "0"});
  check("Nc = 3, cosL = 0", {"L", "P"}, {"P", "0", "0", "0"}, {"0", "L", "0", "0"});
  check("cosL = \"3/5\", P = 2", {"L"}, {"2", "0", "0", "0"}, {"3 L/5", "4 L/5", "0", "0"});
  // Parameters, functions and the variables that are left
  check("P = \"-Pi T\"", {"L", "cosL"}, {"-Pi T", "0", "0", "0"}, {"L cosL", "L (1 - cosL^2)^(1/2)", "0", "0"});
  check("P = \"L ZA[k]\", cosL = 1", {"L"}, {"L ZA[k]", "0", "0", "0"}, {"L", "0", "0", "0"});
}

TEST_CASE("Mistakes in a kernel", "[frames][kernels]")
{
  const std::string good = "contracts = [\"trace\"]\nbackend = \"form\"\nframe = \"prop\"\n";
  kernel_fails("backend = \"form\"\nframe = \"prop\"", "'contracts' or 'outputs' is missing.");
  kernel_fails("contracts = [\"trace\"]\nframe = \"prop\"", "'backend' is missing.");
  kernel_fails("contracts = [\"trace\"]\nbackend = \"form\"", "'frame' is missing.");
  kernel_fails("contracts = [\"x\"]\nbackend = \"form\"\nframe = \"prop\"",
               "there is no contraction 'x' (the equation has: trace, long, open).");
  kernel_fails("contracts = [\"open\"]\nbackend = \"form\"\nframe = \"prop\"", "leaves the indices open");
  kernel_fails("contracts = [\"long\", \"long\"]\nbackend = \"form\"\nframe = \"prop\"", "names 'long' twice.");
  kernel_fails("contracts = []\nbackend = \"form\"\nframe = \"prop\"", "'contracts' is empty.");
  kernel_fails("contracts = [\"trace\"]\nbackend = \"FORM\"\nframe = \"prop\"", "\"form\" or \"numtracer\"");
  kernel_fails("contracts = [\"trace\"]\nbackend = \"form\"\nframe = \"x\"",
               "there is no frame 'x': the input has no [frame.x], and there is no x.toml or x.json in ");
  kernel_fails("contracts = [\"trace\"]\nbackend = \"form\"\nframe = \"../x\"",
               "The frame name '../x' must consist of letters");
  kernel_fails(
      good + "values = { Nf = 2 }",
      "'Nf' in 'values' is neither a symbol of the theory (known: Nc, T, k) nor a variable of the frame 'prop'.");
  kernel_fails(good + "values = { ZA = 2 }", "'ZA' in 'values' is neither a symbol of the theory");
  kernel_fails(good + "arguments = [\"T\", \"T\"]", "the argument 'T' appears twice.");
  kernel_fails(good + "arguments = [\"P\"]", "the argument 'P' is a variable of the frame 'prop' already.");
  kernel_fails(good + "values = { k = 1 }\narguments = [\"k\"]", "the argument 'k' has a number in 'values'.");
  kernel_fails(good + "values = { P = 1 }\narguments = [\"P\"]", "the argument 'P' has a value in 'values'.");
  kernel_fails(good + "values = { k = \"2 T\" }", "'k' in 'values' ");
  kernel_fails(good + "values = { P = \"2 Q\" }", "'P' in 'values': ");
  kernel_fails(good + "values = { P = \"2 cosL\", cosL = 0 }", "'P' in 'values': ");
  kernel_fails(good + "values = { P = \"2 (\" }", "'P' in 'values': ");
  kernel_fails(good + "values = { P = true }", "'P' in 'values' ");
  for (const std::string name : {"Zq", "Pi", "Sqrt", "gamma"})
    kernel_fails(good + "arguments = [\"" + name + "\"]",
                 "the argument '" + name + "' is neither a parameter nor a function in [symbols].");

  // A frame without the equation's momentum
  REQUIRE_THROWS_WITH(load(header +
                           "[frame.prop]\nexternal = [\"P\"]\nmomenta = { q = [\"P\", \"0\", \"0\", \"0\"] }\n" +
                           equation("name = \"K\"\n" + good)),
                      ContainsSubstring("the frame 'prop' has no momentum 'p' (it has: q)."));
  // Kernels are files of one directory
  const std::string kernel = "name = \"K\"\n" + good;
  REQUIRE_THROWS_WITH(load(header + frame + equation(kernel) + equation(kernel, "ZA2")),
                      ContainsSubstring("Two kernels are named 'K'."));
  // A symbolic dimension that does not fit the frame
  REQUIRE_THROWS_WITH(
      load("spacetime = { dimension = \"d\" }\n" + header + frame + equation(kernel + "values = { d = 3 }")),
      ContainsSubstring("the spacetime dimension d is 3, but the frame 'prop' has 4 components."));
  REQUIRE_NOTHROW(
      load("spacetime = { dimension = \"d\" }\n" + header + frame + equation(kernel + "values = { d = 4 }")));
}

TEST_CASE("A kernel of several equations is read", "[frames][kernels]")
{
  const std::string lines = "backend = \"form\"\nframe = \"prop\"\n", equations = equation("") + equation("", "ZA2");
  const auto kernel = [&](const std::string &contracts) {
    return "[[kernel]]\nname = \"K\"\ncontracts = " + contracts + "\n" + lines;
  };
  // Kernels of an equation come first, wherever the [[kernel]] is
  const FunKit::Input input = load(header + frame + kernel(R"(["ZA2.trace", "ZA.long", "ZA2.long"])") + equation("") +
                                   equation("name = \"own\"\ncontracts = [\"trace\"]\n" + lines, "ZA2"));
  REQUIRE(input.kernels.size() == 2);
  CHECK(input.kernels[0].name == "own");
  CHECK(input.kernels[0].contracts == std::vector<FunKit::ContractRef>{{1, 0}});
  CHECK(input.kernels[0].equations() == std::vector<FunKit::PosIdx>{1});
  CHECK(input.kernels[1].name == "K");
  CHECK(input.kernels[1].contracts == std::vector<FunKit::ContractRef>{{1, 0}, {0, 1}, {1, 1}});
  CHECK(input.kernels[1].equations() == std::vector<FunKit::PosIdx>{1, 0});

  const auto kernel_fails = [&](const std::string &contracts, const std::string &message) {
    INFO(message);
    REQUIRE_THROWS_WITH(load(header + frame + equations + kernel(contracts)),
                        ContainsSubstring("In kernel 'K': " + message));
  };
  kernel_fails("[\"trace\"]", "'trace' in 'contracts' must have the form \"<equation>.<contraction>\".");
  kernel_fails("[\"ZA3.trace\"]", "'contracts' names 'ZA3.trace', but there is no equation 'ZA3' (known: ZA, ZA2).");
  kernel_fails("[\"ZA2.x\"]",
               "in the equation 'ZA2' there is no contraction 'x' (the equation has: trace, long, open).");
  kernel_fails("[\"ZA2.open\"]", "in the equation 'ZA2' the contraction 'open' leaves the indices open");
  kernel_fails("[\"ZA.trace\", \"ZA2.trace\", \"ZA.trace\"]", "'contracts' names 'ZA.trace' twice.");
  kernel_fails("[]", "'contracts' is empty.");
  REQUIRE_THROWS_WITH(load(header + frame + equations + "[[kernel]]\n" + lines),
                      ContainsSubstring("a [[kernel]] has no 'name'."));
  REQUIRE_THROWS_WITH(load(header + frame + equations + kernel("[\"ZA.trace\"]") + "contract = 1\n"),
                      ContainsSubstring("Unknown key 'contract' in a [[kernel]]"));
  REQUIRE_THROWS_WITH(load(header + frame + equations + kernel("[\"ZA.trace\"]") + kernel("[\"ZA2.trace\"]")),
                      ContainsSubstring("Two kernels are named 'K'."));

  // The frame must have the momenta of all equations
  std::string with_r = equation("", "ZA2");
  for (const auto &[from, to] : std::vector<std::pair<std::string, std::string>>{
           {"\"p\"", "\"r\""}, {"\"-p\"", "\"-r\""}, {"vec[p, mu] vec[p, nu]", "vec[r, mu] vec[r, nu]"}})
    with_r.replace(with_r.find(from), from.size(), to);
  REQUIRE_THROWS_WITH(
      load(header + frame + equation("") + with_r + kernel("[\"ZA.trace\", \"ZA2.trace\"]")),
      ContainsSubstring(
          "In kernel 'K': the frame 'prop' has no momentum 'r' of the equation 'ZA2' (it has: p, l1, lf1)."));
}

TEST_CASE("The shipped frames have the momenta they describe", "[frames][shipped]")
{
  // A value for every variable of any of them
  const double L = 1.3, P = 0.7, T = 0.2, omegaL = 0.9;
  FunKit::EvaluationPoint point{{{"L", L},
                                 {"P", P},
                                 {"T", T},
                                 {"omegaL", omegaL},
                                 {"cosL", 0.3},
                                 {"cos1", -0.4},
                                 {"cos2", 0.6},
                                 {"phi", 0.8},
                                 {"omega", 0.5},
                                 {"omega1", 0.5},
                                 {"omega2", -0.35},
                                 {"omega3", 0.15}},
                                {},
                                {}};
  const auto near = [](double a, double b) { return std::abs(a - b) < 1e-14; };

  struct Shipped {
    std::string name;
    int points; // external momenta that add up to zero; 1 for a propagator, whose second is -p
  };
  for (const auto &[name, points] : std::vector<Shipped>{{"propagator", 1},
                                                         {"symmetricPoint3", 3},
                                                         {"symmetricPoint4", 4},
                                                         {"propagatorFT", 1},
                                                         {"symmetricPoint3FT", 3},
                                                         {"symmetricPoint4FT", 4}}) {
    INFO(name);
    // T is also a parameter of this theory
    const FunKit::Input input =
        load("include = [\"" FUNKIT_DATA_DIR "/frames/" + name + ".toml\"]\n" + header + equation(""));
    const FunKit::Theory &theory = *input.setup.theory;
    const Frame *shipped = theory.find_frame(name);
    REQUIRE(shipped);
    const bool heat_bath = name.ends_with("FT");
    const std::size_t first = heat_bath ? 1 : 0; // the first component of the symmetric part

    FunKit::ScalarEvaluator evaluator(theory.pool, point);
    const auto components = [&](const std::string &momentum) {
      INFO(momentum);
      const Frame::Entry *entry = shipped->find(momentum);
      REQUIRE(entry);
      std::vector<double> values;
      for (const FunKit::ScalarId component : entry->components)
        values.push_back(evaluator(component).real());
      return values;
    };
    const auto product = [&](const std::vector<double> &a, const std::vector<double> &b) {
      double sum = 0;
      for (std::size_t i = first; i < a.size(); ++i)
        sum += a[i] * b[i];
      return sum;
    };

    std::vector<std::vector<double>> external;
    for (int i = 1; i <= points; ++i)
      external.push_back(components(points == 1 ? "p" : "p" + std::to_string(i)));
    REQUIRE(shipped->momenta.size() == external.size() + 2);
    for (std::size_t i = 0; i < external.size(); ++i)
      for (std::size_t j = 0; j < external.size(); ++j)
        REQUIRE(near(product(external[i], external[j]), i == j ? P * P : -P * P / (points - 1)));
    if (points > 1)
      for (std::size_t mu = 0; mu < 4; ++mu) {
        double sum = 0;
        for (const auto &p : external)
          sum += p[mu];
        REQUIRE(near(sum, 0));
      }

    const std::vector<double> boson = components("l1");
    std::vector<double> fermion = components("lf1");
    REQUIRE(near(product(boson, boson), L * L));
    if (heat_bath) {
      REQUIRE(boson[0] == omegaL);
      REQUIRE(near(fermion[0], omegaL + std::numbers::pi * T));
      fermion[0] = boson[0];
    }
    REQUIRE(fermion == boson);
    // The angles are those of the description
    if (points == 1) REQUIRE(near(product(boson, external[0]), L * P * 0.3));
    if (name == "symmetricPoint3") REQUIRE(near(product(boson, external[0]), L * P * -0.4));
    if (name == "symmetricPoint4") {
      REQUIRE(near(boson[3], L * -0.4));
      REQUIRE(near(product(boson, external[0]), L * P * std::sqrt(1 - 0.16) * 0.6));
    }
  }

  // Each file is in the list
  std::size_t files = 0;
  for (const auto &entry : std::filesystem::directory_iterator(std::filesystem::path(FUNKIT_DATA_DIR) / "frames"))
    files += entry.path().extension() == ".toml";
  REQUIRE(files == 6);
}
