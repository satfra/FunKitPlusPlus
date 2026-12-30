#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

#include "expr/parser.hpp"
#include "funkit.hpp"
#include "parse.hpp"
#include "rules/equation.hpp"
#include "theory/theory.hpp"

using Catch::Matchers::ContainsSubstring;
using Catch::Matchers::StartsWith;
namespace fs = std::filesystem;

namespace
{
  // A fresh directory per test case and process: ctest runs the test cases in parallel
  fs::path fresh_directory(const std::string &name)
  {
    const fs::path directory = fs::temp_directory_path() / ("funkit_includes_" + std::to_string(getpid()) + "_" + name);
    fs::remove_all(directory);
    fs::create_directories(directory);
    return directory;
  }

  // Writes `content` to directory/relative, creating its folders, and returns the path
  std::string write(const fs::path &directory, const std::string &relative, const std::string &content)
  {
    const fs::path path = directory / relative;
    fs::create_directories(path.parent_path());
    std::ofstream(path) << content;
    return path.string();
  }

  std::string read_file(const std::string &path)
  {
    std::ifstream file(path);
    std::stringstream text;
    text << file.rdbuf();
    return text.str();
  }

  std::vector<std::string> names(const std::vector<std::pair<FunKit::Field, FunKit::Field>> &fields)
  {
    std::vector<std::string> result;
    for (const auto &[field, partner] : fields)
      result.push_back(field.name);
    return result;
  }

  const std::string phi = "[[fields.commuting]]\nname = \"phi\"\n";
  const std::string chi = "[[fields.commuting]]\nname = \"chi\"\n";
} // namespace

TEST_CASE("A setup split into an included file loads like one file", "[parse][include]")
{
  // qcd-flows.toml includes qcd.toml; the same text in one file
  const fs::path directory = fresh_directory("split");
  const std::string run = read_file(BOILERPLATE_DIR + "qcd-flows.toml");
  const std::string single = write(directory, "single.toml",
                                   run.substr(run.find("\n[output]")) + "\n" + read_file(BOILERPLATE_DIR + "qcd.toml"));

  const FunKit::Input split = FunKit::read_input(BOILERPLATE_DIR + "qcd-flows.toml");
  const FunKit::Input one = FunKit::read_input(single);
  REQUIRE(split.equations.size() == 2);
  REQUIRE(one.equations.size() == 2);
  REQUIRE(split.setup.theory->bases.size() == one.setup.theory->bases.size());
  for (std::size_t f = 0; f < 2; ++f)
    REQUIRE(FunKit::summary(split.setup, FunKit::derive(split.setup, split.equations[f])) ==
            FunKit::summary(one.setup, FunKit::derive(one.setup, one.equations[f])));
}

TEST_CASE("Output directories are relative to the input file", "[parse][include]")
{
  const fs::path directory = fresh_directory("output");
  const std::string tables = "[output]\ndir = \"out\"\nformats = [\"wl\"]\n[flows]\nname = \"F\"\ndir = \"../flows\"\n"
                             "[form]\nexecutable = \"bin/tform\"\n";
  const std::string equation =
      phi + "[[equation]]\nname = \"E\"\nterms = [[{ type = \"R\", legs = [[\"phi\", 1]] }]]\n";
  const auto check = [](const std::string &file, const fs::path &expected) {
    const FunKit::Input input = FunKit::read_input(file);
    CHECK(input.output.value().dir == (expected / "out").string());
    CHECK(input.flows.value().dir == (expected.parent_path() / "flows").string());
    CHECK(input.form.directory == expected / "form_cache");
    CHECK(input.form.executable == (expected / "bin/tform").string());
  };
  write(directory, "shared/theory.toml", tables + equation);
  check(directory / "shared/theory.toml", directory / "shared");
  // Those that an included file gives too
  check(write(directory, "app/run.toml", "include = [\"../shared/theory.toml\"]\n"), directory / "app");

  // The files are found from the working directory
  const fs::path here = fs::current_path();
  fs::current_path(directory);
  const FunKit::Input relative = FunKit::read_input("app/run.toml");
  fs::current_path(directory / "app");
  const FunKit::Input local = FunKit::read_input("run.toml");
  write(directory, "app/form.toml", equation + "[form]\nexecutable = \"./tform\"\n");
  const FunKit::Input local_form = FunKit::read_input("form.toml");
  fs::current_path(here);
  CHECK(relative.output->dir == "app/out");
  CHECK(relative.flows->dir == "flows");
  CHECK(local.output->dir == "out");
  CHECK(local.flows->dir == "../flows");
  CHECK(local_form.form.executable == (directory / "app/tform").string()); // not a name on the PATH

  // Absolute paths stay, and so does a program on the PATH
  const FunKit::Input absolute = FunKit::read_input(
      write(directory, "absolute.toml",
            equation + "[output]\ndir = \"/data/out\"\nformats = [\"wl\"]\n[form]\nexecutable = \"tform\"\n"));
  CHECK(absolute.output->dir == "/data/out");
  CHECK(absolute.form.executable == "tform");
}

TEST_CASE("Including files", "[parse][include]")
{
  const fs::path directory = fresh_directory("merge");

  SECTION("Paths are relative to the including file; included files come first, in the order given")
  {
    write(directory, "sub/b.toml", "include = [\"c.json\", \"../d.toml\"]\n" + phi);
    write(directory, "sub/c.json", R"({ "fields": { "commuting": [ { "name": "psi" } ] } })");
    write(directory, "d.toml", "[[fields.commuting]]\nname = \"rho\"\n");
    const std::string a =
        write(directory, "a.toml", "include = [\"sub/b.toml\"]\nequation = [ { name = \"E\", terms = [ ] } ]\n" + chi);
    const auto [setup, equation] = FunKit::parse(a);
    REQUIRE(names(setup.commuting_fields) == std::vector<std::string>{"psi", "rho", "phi", "chi"});
  }

  SECTION("Tables merge key by key")
  {
    write(directory, "fields.toml", "[[fields.grassmann]]\npair = [\"cb\", \"c\"]\n");
    const std::string a =
        write(directory, "a.toml", "include = [\"fields.toml\"]\nequation = [ { name = \"E\", terms = [ ] } ]\n" + phi);
    const auto [setup, equation] = FunKit::parse(a);
    REQUIRE(names(setup.commuting_fields) == std::vector<std::string>{"phi"});
    REQUIRE(names(setup.grassmann_fields) == std::vector<std::string>{"cb"});
  }

  SECTION("The parts of a truncation can be in several files")
  {
    write(directory, "theory.toml",
          phi + "[truncation.more]\nGammaN = [[\"phi\", \"phi\", \"phi\"]]\n[truncation]\nPropagator = [[\"phi\", "
                "\"phi\"]]\n");
    const std::string a = write(directory, "a.toml", R"(include = ["theory.toml"]
equation = [ { name = "E", truncation = ["more"], terms = [ ] } ]
[truncation]
GammaN = [["phi", "phi"]]
[truncation.more]
GammaN = [["phi", "phi", "phi", "phi"]]
)");
    const FunKit::Input input = FunKit::read_input(a);
    using Rules = std::vector<std::vector<FunKit::FieldIdx>>;
    const auto rules = [](const FunKit::Truncation &truncation) {
      return truncation.truncation_rules(FunKit::ObjectType::GammaN);
    };
    REQUIRE(rules(input.setup.truncation) == Rules{{0, 0}});
    REQUIRE(input.equations.at(0).truncation);
    REQUIRE(rules(*input.equations[0].truncation) == Rules{{0, 0}, {0, 0, 0}, {0, 0, 0, 0}});
  }

  SECTION("search_paths are relative to the file that gives them")
  {
    write(directory, "lib/bases/Scalar2.toml", R"toml(
[basis.Scalar2]
legs = [{ momentum = "p1" }, { momentum = "p2" }]
momentum_conservation = { p2 = "-p1" }
elements = ["1"]
)toml");
    write(directory, "theory/scalar.toml", "search_paths = [\"../lib\"]\n" + phi);
    const std::string a = write(directory, "a.toml",
                                "include = [\"theory/scalar.toml\"]\nequation = [ { name = \"E\", terms = [ ] } ]\n"
                                "[[rule]]\nobject = \"GammaN\"\nfields = [\"phi\", \"phi\"]\nbasis = \"Scalar2\"\n"
                                "dressings = { 1 = \"1\" }\n");
    const auto [setup, equation] = FunKit::parse(a);
    REQUIRE(setup.theory->find_basis("Scalar2") != nullptr);
  }

  SECTION("Files included side by side cannot give the same value")
  {
    const std::string a =
        write(directory, "a.toml",
              "include = [\"b.toml\", \"c.toml\"]\nequation = [ { name = \"E\", terms = [ ] } ]\n" + phi);
    write(directory, "b.toml", "[spacetime]\ndimension = 4\n");
    write(directory, "c.toml", "[spacetime]\ndimension = 4\n"); // also if it is equal
    REQUIRE_THROWS_WITH(FunKit::parse(a), ContainsSubstring("'spacetime.dimension' is given twice") &&
                                              ContainsSubstring("b.toml") && ContainsSubstring("c.toml"));
    write(directory, "c.toml", "spacetime = 4\n");
    REQUIRE_THROWS_WITH(FunKit::parse(a), ContainsSubstring("'spacetime' is a table in") &&
                                              ContainsSubstring("b.toml") && ContainsSubstring("but a value in"));
  }

  SECTION("Cycles are an error")
  {
    write(directory, "b.toml", "include = [\"a.toml\"]\n");
    const std::string a =
        write(directory, "a.toml", "include = [\"b.toml\"]\nequation = [ { name = \"E\", terms = [ ] } ]\n" + phi);
    REQUIRE_THROWS_WITH(FunKit::parse(a), ContainsSubstring("The includes form a cycle: ") &&
                                              ContainsSubstring("a.toml -> ") && ContainsSubstring("b.toml -> "));
    const std::string self = write(directory, "self.toml",
                                   "include = [\"self.toml\"]\nequation = [ { name = \"E\", terms = [ ] } ]\n" + phi);
    REQUIRE_THROWS_WITH(FunKit::parse(self), ContainsSubstring("The includes form a cycle"));
  }

  SECTION("A file included twice is read once")
  {
    write(directory, "d.toml", "[spacetime]\ndimension = 4\n" + phi);
    write(directory, "b.toml", "include = [\"d.toml\"]\n" + chi);
    write(directory, "sub/c.toml", "include = [\"../d.toml\"]\n[[fields.commuting]]\nname = \"rho\"\n");
    const std::string a =
        write(directory, "a.toml",
              "include = [\"b.toml\", \"sub/c.toml\", \"./b.toml\"]\nequation = [ { name = \"E\", terms = [ ] } ]\n");
    const auto [setup, equation] = FunKit::parse(a);
    REQUIRE(names(setup.commuting_fields) == std::vector<std::string>{"phi", "chi", "rho"});
  }

  SECTION("include must name files that exist")
  {
    const std::string list =
        write(directory, "list.toml", "include = \"b.toml\"\nequation = [ { name = \"E\", terms = [ ] } ]\n" + phi);
    REQUIRE_THROWS_WITH(FunKit::parse(list), ContainsSubstring("'include' must be a list of file names"));
    const std::string missing =
        write(directory, "missing.toml",
              "include = [\"nowhere.toml\"]\nequation = [ { name = \"E\", terms = [ ] } ]\n" + phi);
    REQUIRE_THROWS_WITH(FunKit::parse(missing), ContainsSubstring("missing.toml") &&
                                                    ContainsSubstring("Cannot open input file") &&
                                                    ContainsSubstring("nowhere.toml"));
  }
}

TEST_CASE("A file replaces values of the files it includes", "[parse][include]")
{
  const fs::path directory = fresh_directory("replace");
  const std::string end = phi + "[[equation]]\nname = \"E\"\nterms = [ ]\n";
  write(directory, "base.toml", R"([spacetime]
dimension = 3
[output]
dir = "base"
formats = ["wl"]
[macros]
"f[x_]" = "1"
"g[x_]" = "f[x]"
[truncation]
Field = "none"
GammaN = [["phi", "phi"]]
)" + end);
  const auto load = [&](const std::string &main) { return FunKit::read_input(write(directory, "main.toml", main)); };
  const auto dir = [](const FunKit::Input &input) { return fs::path(input.output->dir).filename().string(); };
  const auto g = [](const FunKit::Input &input) {
    FunKit::FreshLabels fresh;
    return FunKit::to_text(FunKit::expand_macros(FunKit::parse_expr("g[k]"), input.setup.theory->symbols, fresh));
  };

  const FunKit::Input input = load(R"(include = ["base.toml"]
[output]
dir = "main"
[macros]
"f[x_]" = "2 x"
[truncation]
Field = [["phi"]]
GammaN = [["phi", "phi", "phi"]]
)");
  CHECK(dir(input) == "main");
  CHECK(g(input) == "2 k"); // also for what the included file does with it
  // A list replaces a value, but adds to a list
  using Rules = std::vector<std::vector<FunKit::FieldIdx>>;
  CHECK(input.setup.truncation.truncation_rules(FunKit::ObjectType::Field) == Rules{{0}});
  CHECK(input.setup.truncation.truncation_rules(FunKit::ObjectType::GammaN) == Rules{{0, 0}, {0, 0, 0}});
  // The rest of a table stays
  CHECK(input.setup.theory->pool.to_text(input.setup.theory->spacetime.dimension) == "3");

  // A value replaces a list, and what several files give
  write(directory, "more.toml", "include = [\"base.toml\"]\n[truncation]\nGammaN = [[\"phi\"]]\n");
  const FunKit::Input none = load("include = [\"more.toml\"]\n[truncation]\nGammaN = \"none\"\n");
  CHECK(none.setup.truncation.truncation_rules(FunKit::ObjectType::GammaN) == Rules{{}});

  // Through other files, and if the file is included on several ways
  write(directory, "left.toml", "include = [\"base.toml\"]\n[output]\ndir = \"left\"\n");
  write(directory, "right.toml", "include = [\"base.toml\"]\n[macros]\n\"f[x_]\" = \"3 x\"\n");
  const std::string both = "include = [\"left.toml\", \"right.toml\", \"base.toml\"]\n";
  CHECK(dir(load(both)) == "left");
  CHECK(g(load(both)) == "3 k");
  CHECK(dir(load(both + "[output]\ndir = \"main\"\n")) == "main");

  // left.toml and right.toml do not include each other
  write(directory, "right.toml", "include = [\"base.toml\"]\n[output]\ndir = \"right\"\n");
  CHECK_THROWS_WITH(load(both), ContainsSubstring("'output.dir' is given twice, in ") &&
                                    ContainsSubstring("left.toml and in ") && ContainsSubstring("right.toml"));
}

TEST_CASE("An equation or kernel replaces that of the same name in an included file", "[parse][include]")
{
  const fs::path directory = fresh_directory("replace_equation");
  const auto equation = [](const std::string &name, const std::string &object) {
    return "[[equation]]\nname = \"" + name + "\"\nterms = \"" + object + "[phi[x], phi[y]]\"\n";
  };
  // Per equation its name and the type of the object in it
  const auto load = [&](const std::string &main) {
    const FunKit::Input input = FunKit::read_input(write(directory, "main.toml", main));
    std::vector<std::string> result;
    for (const FunKit::EquationSpec &spec : input.equations)
      result.push_back(spec.name + " " + input.setup.idx_to_type(spec.terms.at(0).at(0).type));
    return result;
  };
  using Equations = std::vector<std::string>;
  write(directory, "base.toml",
        phi + "[output]\ndir = \"out\"\nformats = [\"wl\"]\n" + equation("E1", "GammaN") + equation("E2", "GammaN"));

  // It is read with the file it is in, so after those of the included files
  CHECK(load("include = [\"base.toml\"]\n" + equation("E3", "R") + equation("E1", "R")) ==
        Equations{"E2 GammaN", "E3 R", "E1 R"});
  // Through another file, which replaces one itself
  write(directory, "middle.toml", "include = [\"base.toml\"]\n" + equation("E1", "Rdot") + equation("E2", "Rdot"));
  CHECK(load("include = [\"middle.toml\"]\n" + equation("E1", "R")) == Equations{"E2 Rdot", "E1 R"});

  // Twice in one file, or in files that do not include each other
  const auto twice = ContainsSubstring("Two equations are named 'E1'.");
  CHECK_THROWS_WITH(load("include = [\"base.toml\"]\n" + equation("E1", "R") + equation("E1", "R")), twice);
  write(directory, "other.toml", equation("E1", "R"));
  CHECK_THROWS_WITH(load("include = [\"base.toml\", \"other.toml\"]\n"), twice);

  // A [[kernel]] too
  const auto kernel = [](const std::string &name, const std::string &backend) {
    return "[[kernel]]\nname = \"" + name + "\"\ncontracts = [\"E.e\"]\nframe = \"line\"\nbackend = \"" + backend +
           "\"\n";
  };
  write(directory, "kernels.toml", phi + R"toml([spacetime]
dimension = 1
[output]
dir = "out"
formats = ["wl"]
[[rule]]
object = "GammaN"
fields = ["phi", "phi"]
legs = [{ momentum = "p1" }, { momentum = "p2" }]
expr = "sp[p1, p1]"
[[equation]]
name = "E"
terms = "GammaN[phi[x], phi[y]]"
legs = { x = { momentum = "p" }, y = { momentum = "-p" } }
contract = [{ name = "e", expr = "1" }]
[frame.line]
loop = ["L"]
external = ["P"]
momenta = { p = ["P"] }
)toml" + kernel("K1", "form") + kernel("K2", "form"));
  const FunKit::Input input =
      FunKit::read_input(write(directory, "main.toml", "include = [\"kernels.toml\"]\n" + kernel("K1", "numtracer")));
  REQUIRE(input.kernels.size() == 2);
  CHECK(input.kernels[0].name == "K2");
  CHECK(input.kernels[0].backend == FunKit::TraceBackend::Form);
  CHECK(input.kernels[1].name == "K1");
  CHECK(input.kernels[1].backend == FunKit::TraceBackend::NumTracer);

  // Also one that belongs to an equation, which keeps the others
  const auto own_kernel = [](const std::string &name) {
    return "[[equation.kernel]]\nname = \"" + name + "\"\ncontracts = [\"e\"]\nframe = \"line\"\nbackend = \"form\"\n";
  };
  const auto kernels_of = [&](const std::string &main) {
    std::vector<std::string> result;
    for (const FunKit::KernelSpec &spec : FunKit::read_input(write(directory, "main.toml", main)).kernels)
      result.push_back(spec.name + (spec.backend == FunKit::TraceBackend::Form ? " form" : " numtracer"));
    return result;
  };
  write(directory, "own.toml",
        "include = [\"kernels.toml\"]\n" + equation("F", "GammaN") +
            "legs = { x = { momentum = \"p\" }, y = { momentum = \"-p\" } }\ncontract = [{ name = \"e\", expr = \"1\" "
            "}]\n" +
            own_kernel("F1") + own_kernel("F2"));
  CHECK(kernels_of("include = [\"own.toml\"]\n" + kernel("F1", "numtracer")) ==
        std::vector<std::string>{"F2 form", "K1 form", "K2 form", "F1 numtracer"});
  CHECK_THROWS_WITH(kernels_of("include = [\"own.toml\"]\n" + kernel("F1", "form") + kernel("F1", "form")),
                    ContainsSubstring("Two kernels are named 'F1'."));
}

TEST_CASE("A frame replaces that of the same name in an included file", "[parse][include][frame]")
{
  const fs::path directory = fresh_directory("replace_frame");
  const auto frame = [](const std::string &loop) {
    return "[frame.line]\nloop = [" + loop + "]\nexternal = [\"P\"]\nmomenta = { p = [\"P\"], l1 = [\"L\"] }\n";
  };
  const std::string rest = phi + R"toml([spacetime]
dimension = 1
[output]
dir = "out"
formats = ["wl"]
[[rule]]
object = "GammaN"
fields = ["phi", "phi"]
legs = [{ momentum = "p1" }, { momentum = "p2" }]
expr = "sp[p1, p1]"
[[equation]]
name = "E"
terms = "GammaN[phi[x], phi[y]]"
legs = { x = { momentum = "p" }, y = { momentum = "-p" } }
contract = [{ name = "e", expr = "1" }]
[[equation.kernel]]
name = "K"
contracts = ["e"]
frame = "line"
backend = "form"
)toml";
  write(directory, "base.toml", rest + frame(R"("L")"));
  const FunKit::Input input =
      FunKit::read_input(write(directory, "main.toml", "include = [\"base.toml\"]\n" + frame(R"("L", "cosL")")));
  REQUIRE(input.kernels.size() == 1);
  CHECK(input.kernels[0].frame.loop == std::vector<std::string>{"L", "cosL"}); // not "L" twice

  // Files that do not include each other
  write(directory, "other.toml", frame(R"("L")"));
  CHECK_THROWS_WITH(FunKit::read_input(write(directory, "main.toml", "include = [\"base.toml\", \"other.toml\"]\n")),
                    ContainsSubstring("'frame.line' is given twice, in ") && ContainsSubstring("base.toml and in ") &&
                        ContainsSubstring("other.toml"));
}

TEST_CASE("Macros of all files can call each other", "[parse][include][macros]")
{
  const fs::path directory = fresh_directory("macros");
  const std::string end = "[[equation]]\nname = \"E\"\nterms = [ ]\n";
  write(directory, "shared.toml", "[macros]\n\"square[x_]\" = \"power[x]\"\n\"half[x_]\" = \"x/2\"\n");
  const auto symbols_of = [&](const std::string &macros) {
    const std::string input = write(directory, "main.toml", "include = [\"shared.toml\"]\n[macros]\n" + macros + end);
    return FunKit::read_input(input).setup.theory->symbols;
  };
  const FunKit::SymbolTable symbols = symbols_of("\"power[x_]\" = \"half[2 x^2]\"\n");
  FunKit::FreshLabels fresh;
  CHECK(FunKit::to_text(FunKit::expand_macros(FunKit::parse_expr("square[k]"), symbols, fresh)) == "(2 k^2)/2");

  // A mistake is in the file of the macro, wherever that of the one it calls is
  CHECK_THROWS_WITH(symbols_of(""), StartsWith("In " + (directory / "shared.toml").string() +
                                               ": The macro 'square[x_]' calls 'power', which is not defined."));
  CHECK_THROWS_WITH(symbols_of("\"power[x_, n_]\" = \"x^n\"\n"),
                    StartsWith("In " + (directory / "shared.toml").string() +
                               ": The macro 'square[x_]' calls 'power' with 1 argument, but it takes 2."));
  CHECK_THROWS_WITH(symbols_of("\"power[x_]\" = \"other[x]\"\n"),
                    StartsWith("The macro 'power[x_]' calls 'other', which is not defined."));
}

TEST_CASE("Mistakes name the included file", "[parse][include]")
{
  const fs::path directory = fresh_directory("mistakes");
  const std::string theory = "[symbols]\nfunctions = [\"Z[p]\"]\n"
                             "[[fields.commuting]]\nname = \"A\"\nindices = [\"Lorentz\"]\n";
  const auto rule = [](const std::string &object, const std::string &dressing) {
    return "[[rule]]\nobject = \"" + object + "\"\nfields = [\"A\", \"A\"]\n" +
           "legs = [{ momentum = \"p1\", Lorentz = \"m1\" }, { momentum = \"p2\", Lorentz = \"m2\" }]\n" + "expr = \"" +
           dressing + " delta[m1, m2]\"\n";
  };
  const std::string flow = "[[equation]]\nname = \"E\"\nterms = [ ]\n";

  // The message for these files, without the directory
  const auto message = [&](const std::map<std::string, std::string> &files) {
    for (const auto &[name, content] : files)
      write(directory, name, content);
    try {
      FunKit::read_input((directory / "main.toml").string());
    } catch (const FunKit::InputError &error) {
      std::string text = error.what();
      const std::string prefix = directory.string() + "/";
      for (std::size_t at; (at = text.find(prefix)) != std::string::npos;)
        text.erase(at, prefix.size());
      return text;
    }
    return std::string("no error");
  };
  const std::string all = "include = [\"theory.toml\", \"rules.toml\", \"flows.toml\"]\n";
  std::map<std::string, std::string> files{
      {"theory.toml", theory}, {"rules.toml", rule("GammaN", "Z[pabs[p1]]")}, {"flows.toml", flow}, {"main.toml", all}};
  REQUIRE(message(files) == "no error");

  const auto with = [&](const std::string &name, const std::string &content) {
    std::map<std::string, std::string> changed = files;
    changed[name] = content;
    return message(changed);
  };

  // Entries of lists are counted within their file
  CHECK_THAT(with("main.toml", all + rule("R", "Y[p1]")), StartsWith("In rule 1 (R of A, A): "));
  CHECK_THAT(with("rules.toml", rule("GammaN", "Z[pabs[p1]]") + rule("R", "Y[p1]")),
             StartsWith("In rules.toml: In rule 2 (R of A, A): Unknown head 'Y'"));
  CHECK_THAT(with("flows.toml", rule("R", "1") + rule("Rdot", "Y[p1]") + flow),
             StartsWith("In flows.toml: In rule 2 (Rdot of A, A): Unknown head 'Y'"));
  CHECK_THAT(with("flows.toml", "[[equation]]\nname = \"E\"\n"),
             StartsWith("In flows.toml: In equation 'E': 'terms' is missing."));

  // Other rules are named with their file, if there are several files
  CHECK_THAT(with("main.toml", all + rule("GammaN", "2")),
             StartsWith("In rule 1 (GammaN of A, A): rule 1 in rules.toml is already for this object"));
  CHECK_THAT(with("rules.toml", rule("GammaN", "Z[pabs[p1]]") + flow),
             StartsWith("In flows.toml: Two equations are named 'E'."));

  // Tables
  CHECK_THAT(with("theory.toml", theory + "[truncatoin]\n"), StartsWith("In theory.toml: Unknown key 'truncatoin'"));
  CHECK_THAT(with("theory.toml", theory + "[truncation]\nGamaN = \"none\"\n"), StartsWith("In theory.toml: "));
  CHECK_THAT(with("rules.toml", "[symbols]\nfunctions = [\"Y\"]\n"),
             StartsWith("In rules.toml: The function 'Y' in [symbols]"));
  CHECK_THAT(with("rules.toml", "[macros]\n\"Z[x_]\" = \"x\"\n"), StartsWith("In rules.toml: "));
  CHECK_THAT(with("theory.toml", theory + "[spacetime]\ndimensoin = 4\n"),
             StartsWith("In theory.toml: Unknown key 'dimensoin'"));
  // ... that two files give may be wrong in either
  CHECK_THAT(with("rules.toml", "[[fields.commuting]]\nname = 3\n"), StartsWith("In theory.toml or rules.toml: "));
  // ... the input file itself is named by the caller
  CHECK_THAT(with("main.toml", all + "[spacetime]\ndimensoin = 4\n"), StartsWith("Unknown key 'dimensoin'"));
  // ... a table that only one file has
  CHECK_THAT(with("theory.toml", theory + "[basis_groups]\ncolor = \"none\"\n"),
             StartsWith("In theory.toml: In [basis_groups]: 'none' is not a group of the theory."));
}
