#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <algorithm>
#include <cmath>
#include <complex>
#include <fstream>
#include <iterator>
#include <string>
#include <utility>
#include <vector>

#include "export/json.hpp"
#include "export/wl.hpp"
#include "form.hpp"
#include "funkit.hpp"
#include "term_graph.hpp"
#include "trace/numtracer_group_factors.hpp"
#include "trace/trace_kernel.hpp"
#include "write_tmp.hpp"

using Catch::Matchers::ContainsSubstring;
using Positions = std::vector<FunKit::PosIdx>;

namespace
{
  // Selections of the diagrams of the gluon two-point function: a gluon loop, a ghost and a quark loop in both
  // directions, and the tadpole
  const std::string ghosts = R"(diagrams = { containing = { GammaN = [["cb", "A", "c"]] } })",
                    quarks = R"(diagrams = { containing = { GammaN = [["A", "qb", "q"]] } })",
                    matter = R"(diagrams = { containing = { GammaN = [["A", "cb", "c"], ["A", "qb", "q"]] } })",
                    no_tadpole = R"(diagrams = { without = { GammaN = [["A", "A", "A", "A"]] } })",
                    tadpole = R"(diagrams = { containing = { GammaN = [["A", "A", "A", "A"]] } })",
                    gluon_loop =
                        R"(diagrams = { containing = { Propagator = [["A", "A"]] }, )"
                        R"(without = { GammaN = [["A", "cb", "c"], ["A", "qb", "q"], ["A", "A", "A", "A"]] } })";

  std::string contraction(const std::string &name, const std::string &keys)
  {
    return "[[equation.contract]]\nname = \"" + name + "\"\n" + keys + "\n";
  }
  const std::string trace = "expr = \"delta[mu, nu] delta[a, b]\"\n",
                    projector = "projector = \"AA\"\non = [102, 101]\nelements = [1]\n"
                                "fields = [\"A\", \"A\"]\n";

  // The QCD flow of the gluon two-point function with these contractions, and a kernel for `kernel` if given
  FunKit::Input input(const std::string &contractions, const std::string &kernel = "")
  {
    std::ifstream file(BOILERPLATE_DIR + "qcd-validation.toml");
    std::string text{std::istreambuf_iterator<char>(file), {}};
    text.resize(text.find("[[equation]]"));
    text += R"toml(
[[equation]]
name = "ZA"
terms = [[ { type = "FDOp", legs = [["A", 101]] }, { type = "FDOp", legs = [["A", 102]] }, { type = "Wetterich" } ]]
legs = [ { superindex = 101, momentum = "p", Lorentz = "mu", "adj(colour)" = "a" },
         { superindex = 102, momentum = "-p", Lorentz = "nu", "adj(colour)" = "b" } ]
)toml" + contractions;
    if (!kernel.empty()) text += "[[equation.kernel]]\nname = \"ZA\"\n" + kernel;
    return FunKit::read_input(write_tmp("funkit_diagram_selection.toml", text));
  }

  // Whether a term has a vertex with these fields, in the order of the setup
  bool has_vertex(const FunKit::Setup &setup, const FunKit::FTerm &term, std::vector<std::string> names)
  {
    std::ranges::sort(names);
    return std::ranges::any_of(term, [&](const FunKit::Object &object) {
      std::vector<std::string> fields;
      for (const auto &[field, superindex] : object.legs)
        fields.push_back(setup.idx_to_field(field));
      std::ranges::sort(fields);
      return setup.idx_to_type(object.type) == "GammaN" && fields == names;
    });
  }
} // namespace

TEST_CASE("Contractions take the diagrams with some vertices", "[equations][diagrams]")
{
  const FunKit::Input read = input(
      contraction("all", trace) + contraction("ghosts", trace + ghosts) + contraction("matter", projector + matter) +
      contraction("loops", trace + no_tadpole) + contraction("gluons", trace + gluon_loop) +
      contraction("open", tadpole) + contraction("quarks", trace + quarks));
  const FunKit::EquationResult result = FunKit::derive(read.setup, read.equations[0]);
  REQUIRE(result.diagrams.size() == 6);
  REQUIRE(result.selected.size() == 7);

  Positions all, ghost_loops, quark_loops, tadpoles, gluon_loops, matter_loops, loops;
  for (FunKit::PosIdx d = 0; d < 6; ++d) {
    const auto has = [&](const std::vector<std::string> &names) {
      return has_vertex(read.setup, result.terms[static_cast<std::size_t>(d)], names);
    };
    const bool ghost = has({"A", "cb", "c"}), quark = has({"A", "qb", "q"}), four = has({"A", "A", "A", "A"});
    all.push_back(d);
    if (ghost) ghost_loops.push_back(d);
    if (quark) quark_loops.push_back(d);
    if (four) tadpoles.push_back(d);
    if (ghost || quark) matter_loops.push_back(d);
    if (!four) loops.push_back(d);
    if (!ghost && !quark && !four) gluon_loops.push_back(d);
  }
  CHECK((ghost_loops.size() == 2 && quark_loops.size() == 2 && tadpoles.size() == 1 && gluon_loops.size() == 1));
  CHECK(result.selected == std::vector{all, ghost_loops, matter_loops, loops, gluon_loops, tadpoles, quark_loops});
}

TEST_CASE("Diagrams that no contraction takes are left out", "[equations][diagrams]")
{
  const FunKit::Input read = input(contraction("gluons", trace + gluon_loop) + contraction("tadpole", trace + tadpole));
  const FunKit::EquationResult result = FunKit::derive(read.setup, read.equations[0]);
  CHECK(result.diagrams.size() == 2);
  CHECK(result.terms.size() == 2);
  REQUIRE(result.selected.size() == 2);
  CHECK(result.selected[0].size() == 1);
  CHECK(result.selected[1].size() == 1);
  CHECK(result.selected[0] != result.selected[1]);

  const std::string text = FunKit::summary(read.setup, result);
  CHECK_THAT(text, ContainsSubstring("Equation ZA: 2 diagrams, without 4 that no contraction takes\n") &&
                       ContainsSubstring("  gluons: expr delta[mu, nu] delta[colour, a, b]; 1 of the diagrams\n") &&
                       ContainsSubstring("; 1 of the diagrams\n  tadpole: "));

  const FunKit::Input whole = input(contraction("all", trace));
  CHECK_THAT(FunKit::summary(whole.setup, FunKit::derive(whole.setup, whole.equations[0])),
             ContainsSubstring("Equation ZA: 6 diagrams\n") && !ContainsSubstring("of the diagrams"));
}

TEST_CASE("The exports say which diagrams a contraction takes", "[export][diagrams]")
{
  const FunKit::Input read =
      input(contraction("all", trace) + contraction("open", ghosts) + contraction("matter", projector + matter));
  const FunKit::EquationResult result = FunKit::derive(read.setup, read.equations[0]);
  const auto numbers = [&](std::size_t contraction) {
    std::vector<int> from_one;
    for (const FunKit::PosIdx d : result.selected[contraction])
      from_one.push_back(d + 1);
    return from_one;
  };

  const auto json = FunKit::to_json(read.setup, result);
  CHECK_FALSE(json["contractions"][0].contains("diagrams"));
  CHECK(json["contractions"][1]["diagrams"] == numbers(1));
  CHECK(json["contractions"][2]["diagrams"] == numbers(2));

  const auto list = [&](std::size_t contraction) {
    std::string text;
    for (const int number : numbers(contraction))
      text += (text.empty() ? "" : ", ") + std::to_string(number);
    return "\"Diagrams\" -> {" + text + "}";
  };
  const std::string wl = FunKit::to_wl(read.setup, result);
  CHECK_THAT(wl, ContainsSubstring("\"With\" -> \"None\", " + list(1) + "|>") && ContainsSubstring(list(2) + "|>"));
}

TEST_CASE("Kernels of selected diagrams add up to that of all", "[trace][trace_kernel][diagrams]")
{
  std::vector<std::string> backends{"form"};
  if (FunKit::has_numtracer()) backends.push_back("numtracer");
  // Several contractions with one tensor, whose traces are shared, and one that uses an element of another
  const std::string contractions = contraction("all", trace) + contraction("matter", trace + matter) +
                                   contraction("rest", trace + gluon_loop) + contraction("tadpole", trace + tadpole) +
                                   contraction("proj", projector) + contraction("projLoops", projector + no_tadpole) +
                                   contraction("projTadpole", "expr = \"2 projLoops[1]\"\n" + tadpole);
  for (const std::string &backend : backends) {
    INFO(backend);
    const FunKit::Input read = input(
        contractions, "contracts = [\"all\", \"matter\", \"rest\", \"tadpole\", \"proj\", \"projLoops\", "
                      "\"projTadpole\"]\nbackend = \"" +
                          backend + "\"\nframe = \"validation\"\nvalues = { Nc = 3, Nf = 2 }\narguments = [" +
                          R"("ZA", "Zc", "Zq", "Mq", "ZA3", "ZA4", "ZAcbc", "ZAqbq1", "RA", "Rc", "Rq", "RAdot", )" +
                          "\"Rcdot\", \"Rqdot\"]\n");
    const FunKit::EquationSpec &equation = read.equations[0];
    const FunKit::KernelSpec &kernel = read.kernels.at(0);
    const FunKit::TracedKernel traced =
        trace_kernel(read.setup, {{0, FunKit::derive(read.setup, equation)}}, kernel, form());

    FunKit::EvaluationPoint point;
    point.symbols = {{"L", 0.8}, {"cos1", 0.3},  {"cos2", -0.6}, {"P", 1.2},
                     {"R", 0.7}, {"cosR", 0.45}, {"Nc", 3.},     {"Nf", 2.}};
    for (const FunKit::KernelArgument &argument : kernel.arguments) {
      const double a = 1. + static_cast<double>(point.functions.size());
      point.functions[argument.name] = [a](std::span<const double> x) { return a / 7 + 1 / (a + x[0]); };
    }
    for (const auto &[momentum, components] : kernel.frame.momenta) {
      auto &values = point.momenta[momentum];
      for (const FunKit::ScalarId component : components)
        values.push_back(FunKit::ScalarEvaluator(read.setup.theory->pool, point)(component).real());
    }
    const std::vector<std::complex<double>> v = evaluate(traced, point);
    REQUIRE(v.size() == 7);
    for (const auto &value : v)
      CHECK(std::abs(value) > 1e-3);
    CHECK(std::abs(v[0] - (v[1] + v[2] + v[3])) < 1e-12 * std::abs(v[0]));
    CHECK(std::abs(v[4] - (v[5] + v[6] / 2.)) < 1e-12 * std::abs(v[4]));
  }
}

namespace
{
  // Whether a group of objects of the term has exactly these open legs and is joined to the others by at most two lines
  bool has_separate_part(const FunKit::FTerm &term, const std::vector<FunKit::Idx> &legs)
  {
    const FunKit::TermGraph graph = FunKit::term_graph(term);
    for (std::size_t group = 0; group < (std::size_t(1) << term.size()); ++group) {
      const auto in_group = [&](const FunKit::LegRef &leg) { return (group >> leg.object) % 2 == 1; };
      const bool exactly_these = std::ranges::all_of(graph.open_sidxs, [&](const FunKit::OpenSidx &open) {
        return in_group(open.leg) == (std::ranges::find(legs, open.sidx) != legs.end());
      });
      const auto lines = std::ranges::count_if(graph.closed_sidxs, [&](const FunKit::ClosedSidx &closed) {
        return in_group(closed.ends[0]) != in_group(closed.ends[1]);
      });
      if (exactly_these && lines <= 2) return true;
    }
    return false;
  }

  // An equation for a scalar with vertices of up to four legs, with n derivatives of the given flow
  FunKit::Input scalar(std::size_t n, const std::string &flow, const std::string &diagrams = "")
  {
    std::string derivatives, legs, last = "0";
    for (std::size_t k = 1; k <= n; ++k) {
      const std::string sidx = std::to_string(100 + k), momentum = "p" + std::to_string(k);
      derivatives += "{ type = \"FDOp\", legs = [[\"phi\", " + sidx + "]] }, ";
      legs += "{ superindex = " + sidx + ", momentum = \"" + (k < n ? momentum : last) + "\" }, ";
      last += " - " + momentum;
    }
    const auto rule = [](const std::string &object, std::size_t n_legs) {
      std::string fields, momenta;
      for (std::size_t k = 1; k <= n_legs; ++k) {
        fields += "\"phi\", ";
        momenta += "{ momentum = \"p" + std::to_string(k) + "\" }, ";
      }
      return "[[rule]]\nobject = \"" + object + "\"\nfields = [" + fields + "]\nlegs = [" + momenta +
             "]\nexpr = \"1\"\n";
    };
    return FunKit::read_input(write_tmp("funkit_diagram_channels.toml",
                                        R"toml(
[output]
dir = "out"
formats = ["wl"]
[[fields.commuting]]
name = "phi"
[truncation]
GammaN = [["phi", "phi"], ["phi", "phi", "phi"], ["phi", "phi", "phi", "phi"]]
Phidot = [["phi", "phi"], ["phi", "phi", "phi"]]
)toml" + rule("Propagator", 2) + rule("Rdot", 2) +
                                            rule("R", 2) + rule("GammaN", 2) + rule("GammaN", 3) + rule("GammaN", 4) +
                                            rule("Phidot", 2) + rule("Phidot", 3) +
                                            "[[equation]]\nname = \"E\"\nterms = [[" + derivatives + "{ type = \"" +
                                            flow + "\" }]]\nlegs = [" + legs + "]\n" +
                                            contraction("one", "expr = \"1\"\n" + diagrams)));
  }

  FunKit::DiagramSelection in_channel(std::vector<FunKit::Idx> legs) { return {.containing = {.channels = {legs}}}; }
} // namespace

TEST_CASE("Channels of diagrams", "[equations][diagrams]")
{
  const auto count = [](const FunKit::FEq &terms, const FunKit::DiagramSelection &selection) {
    return std::ranges::count_if(terms, [&](const FunKit::FTerm &term) { return selects(selection, term); });
  };
  const auto terms_of = [](const FunKit::Input &input) {
    return FunKit::derive(input.setup, input.equations[0]).terms;
  };

  SECTION("The one-loop four-point function")
  {
    const FunKit::FEq terms = terms_of(scalar(4, "Wetterich"));
    // Every diagram is in at least one channel; a box and only it is in two
    const auto vertices = [](const FunKit::FTerm &term) {
      return std::ranges::count(term, FunKit::ObjectType::GammaN, &FunKit::Object::type);
    };
    for (const FunKit::FTerm &term : terms) {
      const auto channels = selects(in_channel({101, 102}), term) + selects(in_channel({101, 103}), term) +
                            selects(in_channel({101, 104}), term);
      CHECK(channels == (vertices(term) == 4 ? 2 : 1));
      // A channel is that of the other legs too
      CHECK(selects(in_channel({101, 103}), term) == selects(in_channel({104, 102}), term));
    }
    // The equation is symmetric, so its channels have equally many diagrams
    CHECK(count(terms, in_channel({101, 102})) > 0);
    CHECK(count(terms, in_channel({101, 102})) == count(terms, in_channel({101, 103})));
    CHECK(count(terms, in_channel({101, 102})) == count(terms, in_channel({101, 104})));
    // Several channels: at least one of them, or none
    const FunKit::DiagramSelection either{.containing = {.channels = {{101, 102}, {101, 103}}}},
        neither{.without = {.channels = {{101, 102}, {101, 103}}}};
    CHECK(count(terms, either) + count(terms, neither) == std::ssize(terms));
    CHECK(count(terms, either) > count(terms, in_channel({101, 102})));
    CHECK(count(terms, neither) > 0);
  }

  SECTION("The lines that are cut, against all ways to divide a diagram")
  {
    for (const auto &[n, flow] : std::vector<std::pair<std::size_t, std::string>>{
             {3, "Wetterich"}, {4, "Wetterich"}, {5, "Wetterich"}, {3, "GeneralizedFlow"}, {4, "GeneralizedFlow"}}) {
      INFO(n << " legs, " << flow);
      const FunKit::FEq terms = terms_of(scalar(n, flow));
      std::size_t inside = 0, outside = 0;
      for (const std::vector<FunKit::Idx> &legs :
           std::vector<std::vector<FunKit::Idx>>{{101}, {101, 102}, {102, 103}, {101, 103}, {101, 102, 103}})
        for (const FunKit::FTerm &term : terms) {
          const bool expected = has_separate_part(term, legs);
          if (selects(in_channel(legs), term) != expected) FAIL("a diagram in the wrong channel");
          ++(expected ? inside : outside);
        }
      CHECK(inside > 0);
      CHECK(outside > 0);
    }
  }

  SECTION("In the input")
  {
    const auto all = terms_of(scalar(4, "Wetterich"));
    const std::string channel = "channel = [[104, 102]]";
    const auto with = terms_of(scalar(4, "Wetterich", "diagrams = { containing = { " + channel + " } }")),
               without = terms_of(scalar(4, "Wetterich", "diagrams = { without = { " + channel + " } }"));
    CHECK(std::ssize(with) == count(all, in_channel({102, 104})));
    CHECK(with.size() + without.size() == all.size());
    // An object or a channel
    const auto boxes_too = terms_of(scalar(
        4, "Wetterich", "diagrams = { containing = { " + channel + ", GammaN = [[\"phi\", \"phi\", \"phi\"]] } }"));
    CHECK(boxes_too.size() > with.size());
    CHECK(boxes_too.size() < all.size());
  }

  SECTION("Mistakes")
  {
    const auto fails = [](const std::string &channel, const std::string &message) {
      CHECK_THROWS_WITH(scalar(3, "Wetterich", "diagrams = { without = { channel = " + channel + " } }"),
                        ContainsSubstring("In equation 'E', contraction 'one': " + message));
    };
    fails("[[101, 104]]", "superindex 104 in 'channel' is not open in the equation.");
    fails("[[101, 101]]", "'channel' names superindex 101 twice.");
    fails("[[]]", "an entry of 'channel' has no legs.");
    fails("[]", "'channel' in 'without' is empty.");
    fails("[101, 102]", "Each entry of 'channel' must be an array");
  }
}

TEST_CASE("Selections of diagrams that are rejected", "[equations][diagrams][validation]")
{
  const auto fails = [](const std::string &diagrams, const std::string &message) {
    CHECK_THROWS_WITH(input(contraction("proj", trace + "diagrams = " + diagrams)),
                      ContainsSubstring("In equation 'ZA', contraction 'proj': " + message));
  };
  const std::string five = R"({ GammaN = [["A", "A", "A", "A", "A"]] })";
  for (const std::string key : {"containing", "without"})
    fails("{ " + key + " = " + five + " }",
          "'diagrams' names GammaN of A, A, A, A, A, which is not in the truncation of this equation.");
  fails("[\"ghosts\"]", "'diagrams' must be a table");
  fails("{}", "'diagrams' needs 'containing' or 'without'.");
  fails("{ with = { GammaN = [[\"A\", \"cb\", \"c\"]] } }", "Unknown key 'with'");
  fails("{ containing = [[\"cb\", \"c\"]] }", "'containing' must be a table");
  fails("{ containing = {} }", "'containing' is empty.");
  fails("{ containing = { Gamma = [[\"cb\", \"c\"]] } }", "");
  fails("{ containing = { GammaN = [[\"cb\", \"d\"]] } }", "");
  fails("{ containing = { GammaN = [] } }", "'GammaN' in 'containing' has no fields.");
  fails("{ containing = { GammaN = [[]] } }", "'GammaN' in 'containing' has no fields.");
  // The selection is part of a contraction
  CHECK_THROWS_WITH(input("[diagrams.ghosts]\ncontaining = { GammaN = [[\"A\", \"cb\", \"c\"]] }\n"),
                    ContainsSubstring("Unknown key 'diagrams' in the top level of the input"));

  // A selection without diagrams is found when the equation is derived
  const FunKit::Input none = input(contraction(
      "proj",
      trace + R"(diagrams = { containing = { GammaN = [["A", "cb", "c"]] }, without = { Rdot = [["cb", "c"]] } })"));
  CHECK_THROWS_WITH(
      FunKit::derive(none.setup, none.equations[0]),
      ContainsSubstring("In equation 'ZA', contraction 'proj': no diagram of the equation fits 'diagrams'."));
}
