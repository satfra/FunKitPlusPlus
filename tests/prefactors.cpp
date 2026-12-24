#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <complex>
#include <fstream>
#include <iterator>
#include <nlohmann/json.hpp>
#include <sstream>
#include <string>
#include <vector>

#include "export/json.hpp"
#include "export/wl.hpp"
#include "form.hpp"
#include "funkit.hpp"
#include "io.hpp"
#include "trace/numtracer_group_factors.hpp"
#include "trace/trace_kernel.hpp"
#include "write_tmp.hpp"

using Catch::Matchers::ContainsSubstring;
using FunKit::Rational;

namespace
{
  const std::string symbols = "[symbols]\nparameters = [\"g\", \"xi\"]\nfunctions = [\"eta[]\"]\n";

  // The two-point flow of a scalar field with these terms, each with its prefactors. The open superindices are 1 and 2.
  FunKit::Input scalar(const std::vector<std::string> &prefactors)
  {
    std::string terms;
    for (const std::string &prefactor : prefactors)
      terms += "[ " + prefactor +
               "{ type = \"FDOp\", legs = [ [ \"phi\", 1 ] ] }, { type = \"FDOp\", legs = [ [ \"phi\", 2 ] ] }, "
               "{ type = \"Wetterich\" } ],\n";
    return FunKit::read_input(write_tmp("funkit_prefactors.toml", symbols +
                                                                      "[[fields.commuting]]\nname = \"phi\"\n"
                                                                      "[[equation]]\nname = \"E\"\nterms = [\n" +
                                                                      terms + "]\n"));
  }

  // The ghost flow with these prefactors, a term for each, and a kernel of it
  FunKit::Input ghosts(const std::vector<std::string> &prefactors, const std::string &backend = "form")
  {
    std::ifstream file(BOILERPLATE_DIR + "qcd-validation.toml");
    std::string text{std::istreambuf_iterator<char>(file), {}};
    const auto begin = text.find("[[equation]]\nname = \"Zc\""), end = text.find("[[equation]]", begin + 1);
    std::string equation = text.substr(begin, end - begin);
    text.resize(text.find("[[equation]]"));
    text.replace(text.find("[symbols]\n"), 10, "[symbols]\nparameters = [\"g\"]\n");

    const std::string flow = "FDOp[cb[x]] FDOp[c[y]] Wetterich";
    std::string all;
    for (const std::string &prefactor : prefactors)
      all += "\"" + prefactor + " " + flow + "\", ";
    equation.replace(equation.find("\"" + flow + "\""), flow.size() + 2, "[" + all + "]");
    text.replace(text.find("\"form\""), 6, "\"" + backend + "\"");
    text.replace(text.find("arguments = ["), 13, "arguments = [\"g\", ");
    return FunKit::read_input(write_tmp("funkit_prefactors_ghosts.toml", text + equation));
  }

  std::string text_of(const FunKit::Input &input, FunKit::ScalarId scalar)
  {
    return input.setup.theory->pool.to_text(scalar);
  }
} // namespace

TEST_CASE("The number of a prefactor is split off", "[parse][prefactors]")
{
  const auto check = [](const std::string &prefactor, const Rational &value, const std::string &factor) {
    INFO(prefactor);
    const FunKit::Input input = scalar({prefactor});
    const FunKit::EquationSpec &equation = input.equations[0];
    REQUIRE(equation.factors.size() == equation.terms.size());
    // The Wetterich equation has the coefficient 1/2
    CHECK(equation.terms[0].value == value * Rational(1, 2));
    CHECK(text_of(input, equation.factors[0]) == factor);
  };
  check("", 1, "1");
  check("{ prefactor = \"3/2\" }, ", Rational(3, 2), "1");
  check("{ prefactor = \"g\" }, ", 1, "g");
  check("{ prefactor = \"-g^2/2\" }, ", Rational(-1, 2), "g^2");
  check("{ prefactor = \"g\" }, { prefactor = 3 }, { prefactor = \"g eta[]/2\" }, ", Rational(3, 2), "g^2 eta[]");
  check("{ prefactor = \"I\" }, { prefactor = \"2 I\" }, ", -2, "1");
  check("{ prefactor = \"Sqrt[2]/xi\" }, ", 1, "2^(1/2)/xi");
}

TEST_CASE("Terms with one symbolic factor merge", "[derive][prefactors]")
{
  const auto derived = [](const std::vector<std::string> &prefactors) {
    const FunKit::Input input = scalar(prefactors);
    std::ostringstream text;
    print(input.setup, FunKit::derive(input.setup, input.equations[0]), text);
    return text.str();
  };
  const FunKit::Input plain = scalar({""});
  const FunKit::EquationResult flow = FunKit::derive(plain.setup, plain.equations[0]);
  const std::size_t n = flow.terms.size();
  REQUIRE(n > 1);

  SECTION("As a number does")
  {
    const FunKit::Input input = scalar({"{ prefactor = \"g\" }, ", "{ prefactor = \"2 g\" }, "});
    const FunKit::EquationResult result = FunKit::derive(input.setup, input.equations[0]);
    REQUIRE(result.terms.size() == n);
    REQUIRE(result.factors.size() == n);
    for (std::size_t t = 0; t < n; ++t) {
      CHECK(result.terms[t].value == Rational(3) * flow.terms[t].value);
      CHECK(result.pool.to_text(result.factors[t]) == "g");
    }
    // Also to nothing
    const FunKit::Input none = scalar({"{ prefactor = \"g\" }, ", "{ prefactor = \"-g\" }, "});
    CHECK(FunKit::derive(none.setup, none.equations[0]).terms.empty());
  }

  SECTION("Terms with different ones do not")
  {
    const FunKit::Input input = scalar({"{ prefactor = \"g\" }, ", "", "{ prefactor = \"g/2\" }, "});
    for (const FunKit::Options &options : {FunKit::Options{}, FunKit::Options{.simplify = false}}) {
      const FunKit::EquationResult result = FunKit::derive(input.setup, input.equations[0], options);
      REQUIRE(result.factors.size() == result.terms.size());
      std::size_t with_g = 0;
      for (const FunKit::ScalarId factor : result.factors)
        with_g += result.pool.to_text(factor) == "g";
      CHECK(with_g > 0);
      CHECK(with_g < result.terms.size());
      if (options.simplify) CHECK((with_g == n && result.terms.size() == 2 * n));
    }
  }

  SECTION("As text")
  {
    CHECK_THAT(derived({"{ prefactor = \"-g^2\" }, "}), ContainsSubstring("FTerm[g^2/2,") &&
                                                            !ContainsSubstring("FTerm[1/2") &&
                                                            !ContainsSubstring("FTerm[-1/2,"));
    CHECK_THAT(derived({""}), ContainsSubstring("FTerm[-1/2,"));
  }

  SECTION("As JSON, laid out as the terms of an input")
  {
    const FunKit::Input input = scalar({"", "{ prefactor = \"-g^2\" }, "});
    const FunKit::EquationResult result = FunKit::derive(input.setup, input.equations[0]);
    std::ostringstream text;
    print_json(input, result, text);
    const nlohmann::json json = nlohmann::json::parse(text.str());
    REQUIRE(json["equation"].size() == 2 * n);
    CHECK(json["equation"][0][0]["prefactor"] == 1);
    CHECK(json["equation"][n][0]["prefactor"] == "-g^2");

    nlohmann::json again = {{"symbols", {{"parameters", {"g"}}}},
                            {"fields", {{"commuting", {{{"name", "phi"}}}}}},
                            {"equation", {{{"name", "E"}, {"terms", json["equation"]}}}}};
    const FunKit::Input read = FunKit::read_input(write_tmp("funkit_prefactors_again.json", again.dump()));
    REQUIRE(read.equations[0].terms.size() == 2 * n);
    for (std::size_t t = 0; t < 2 * n; ++t) {
      CHECK(read.equations[0].terms[t].value == result.terms[t].value);
      CHECK(text_of(read, read.equations[0].factors[t]) == result.pool.to_text(result.factors[t]));
    }
  }
}

TEST_CASE("Kernels of terms with symbolic factors", "[trace_kernel][prefactors]")
{
  std::vector<std::string> backends{"form"};
  if (FunKit::has_numtracer()) backends.push_back("numtracer");
  const double g = 1.3;
  const auto value = [&](const std::vector<std::string> &prefactors, const std::string &backend) {
    const FunKit::Input read = ghosts(prefactors, backend);
    const FunKit::KernelSpec &kernel = read.kernels.at(0);
    const FunKit::TracedKernel traced =
        trace_kernel(read.setup, {{0, FunKit::derive(read.setup, read.equations[0])}}, kernel, form());
    FunKit::EvaluationPoint point;
    point.symbols = {{"L", 0.8},     {"cos1", 0.3}, {"cos2", -0.6}, {"P", 1.2}, {"R", 0.7},
                     {"cosR", 0.45}, {"Nc", 3.},    {"Nf", 2.},     {"g", g}};
    for (const FunKit::KernelArgument &argument : kernel.arguments) {
      const double a = 1. + static_cast<double>(point.functions.size());
      if (argument.name != "g")
        point.functions[argument.name] = [a](std::span<const double> x) { return a / 7 + 1 / (a + x[0]); };
    }
    for (const auto &[momentum, components] : kernel.frame.momenta) {
      auto &values = point.momenta[momentum];
      for (const FunKit::ScalarId component : components)
        values.push_back(FunKit::ScalarEvaluator(read.setup.theory->pool, point)(component).real());
    }
    return evaluate(traced, point).at(0);
  };

  for (const std::string &backend : backends) {
    INFO(backend);
    const double one = value({"1"}, backend).real();
    REQUIRE(std::abs(one) > 1e-3);
    const std::complex<double> several = value({"1", "-g^2/2", "Nc g"}, backend);
    CHECK(several.real() == Catch::Approx((1 - g * g / 2 + 3 * g) * one).epsilon(1e-12));
    CHECK(std::abs(several.imag()) < 1e-14);
    const std::complex<double> imaginary = value({"I g"}, backend);
    CHECK(imaginary.imag() == Catch::Approx(g * one).epsilon(1e-12));
    CHECK(std::abs(imaginary.real()) < 1e-14);
  }
}

TEST_CASE("Diagrams with symbolic factors", "[export][prefactors]")
{
  const FunKit::Input input = ghosts({"1", "-g^2"});
  const FunKit::EquationResult result = FunKit::derive(input.setup, input.equations[0]);
  REQUIRE(result.diagrams.size() == 4);
  REQUIRE(result.factors.size() == 4);

  const nlohmann::json json = FunKit::to_json(input.setup, result);
  const std::string wl = FunKit::to_wl(input.setup, result);
  for (std::size_t d = 0; d < 4; ++d) {
    const nlohmann::json &diagram = json["diagrams"][d];
    const Rational coefficient = result.diagrams[d].coefficient;
    if (d < 2) {
      CHECK_FALSE(diagram.contains("factor"));
      CHECK_THAT(wl, ContainsSubstring("\"Coefficient\" -> " + coefficient.to_string() + ","));
      continue;
    }
    const nlohmann::json &factor = json["scalars"][diagram["factor"].get<std::size_t>()];
    CHECK(factor["kind"] == "mul");
    // The skeleton has the coefficient of the term, without the signs of the rules
    const auto g2 = [](const Rational &number) {
      REQUIRE((number == 1 || number == -1));
      return std::string(number == 1 ? "" : "-") + "g^2,";
    };
    CHECK_THAT(wl, ContainsSubstring("\"Coefficient\" -> " + g2(coefficient)));
    CHECK_THAT(wl, ContainsSubstring("FTerm[" + g2(result.terms[d].value)));
  }

  // Contractions with some of the diagrams keep the factors of theirs
  const FunKit::Input quarks = ghosts({"g"});
  CHECK(FunKit::derive(quarks.setup, quarks.equations[0]).factors.size() == 2);
}

TEST_CASE("Prefactors that are rejected", "[parse][prefactors][validation]")
{
  const auto fails = [](const std::string &prefactor, const std::string &message) {
    INFO(prefactor);
    CHECK_THROWS_WITH(scalar({"{ prefactor = " + prefactor + " }, "}),
                      ContainsSubstring("In equation 'E': 'prefactor'") && ContainsSubstring(message));
  };
  fails("\"h\"", "'h'");
  fails("\"1/x\"", "'x'");
  fails("\"sp[p, p]\"", "'p'");
  fails("\"1/0\"", "zero");
  fails("\"g +\"", "");
  fails("0.1", "not an exact fraction");
  fails("true", "must be a number or an expression");

  // parse() only gives the terms
  CHECK_THROWS_WITH(
      FunKit::parse(write_tmp("funkit_prefactors_parse.toml",
                              symbols + "[[fields.commuting]]\nname = \"phi\"\n[[equation]]\nname = \"E\"\n"
                                        "terms = [[{ prefactor = \"g\" }, "
                                        "{ type = \"GammaN\", legs = [[\"phi\", 1]] }]]\n")),
      ContainsSubstring("symbolic prefactors; read it with read_input()"));
}
