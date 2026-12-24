#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <string>
#include <vector>

#include "expr/parser.hpp"
#include "funkit.hpp"
#include "theory/macros.hpp"
#include "theory/theory.hpp"
#include "write_tmp.hpp"

using Catch::Matchers::ContainsSubstring;
using FunKit::to_text;
using Parameters = std::vector<FunKit::HeadDefinition::Parameter>;

namespace
{
  // Parse an input that consists of an empty equation plus the given TOML
  FunKit::Setup load(const std::string &toml)
  {
    return std::get<0>(
        FunKit::parse(write_tmp("funkit_macros_test.toml", "equation = [ { name = \"E\", terms = [ ] } ]\n" + toml)));
  }

  // The text as the printer writes it, to compare expressions independently of spacing and parentheses
  std::string canonical(const std::string &text) { return to_text(FunKit::parse_expr(text)); }

  std::string expand(const FunKit::Theory &theory, const std::string &text)
  {
    FunKit::FreshLabels fresh;
    return to_text(FunKit::expand_macros(FunKit::parse_expr(text), theory.symbols, fresh));
  }

  const FunKit::HeadDefinition &macro(const FunKit::Theory &theory, std::string_view name, std::size_t arity)
  {
    for (const auto &definition : theory.symbols.find_macros(name))
      if (definition.parameters.size() == arity) return definition;
    FAIL("no macro " << name << " with " << arity << " arguments");
    throw;
  }

  // The form of a built-in tensor with this many slots
  const FunKit::HeadForm &tensor_form(const FunKit::Theory &theory, std::string_view name, std::size_t arity)
  {
    const FunKit::Head *head = theory.symbols.find_head(name);
    REQUIRE(head);
    REQUIRE(head->kind == FunKit::HeadKind::Tensor);
    for (const auto &form : head->forms)
      if (form.slots.size() == arity) return form;
    FAIL("no form of " << name << " with " << arity << " slots");
    throw;
  }

  std::vector<FunKit::SlotKind> slot_kinds(const FunKit::HeadForm &form)
  {
    std::vector<FunKit::SlotKind> kinds;
    for (const auto &slot : form.slots)
      kinds.push_back(slot.kind);
    return kinds;
  }
} // namespace

TEST_CASE("Built-in tensors carry their definitions", "[theory][macros]")
{
  const auto setup = load("");
  const auto &theory = *setup.theory;
  using K = FunKit::SlotKind;

  // Kept as tensors, since backends such as NumTracer know them; the definition is there for those that do not
  REQUIRE(theory.symbols.find_head("transProj")->origin == "the spacetime");
  REQUIRE(theory.symbols.find_macros("transProj").empty());
  const auto &transProj = tensor_form(theory, "transProj", 3);
  REQUIRE(slot_kinds(transProj) == std::vector{K::Momentum, K::Index, K::Index});
  REQUIRE(transProj.slots[1].index.space == FunKit::IndexSpace::Lorentz);
  REQUIRE(transProj.definition);
  REQUIRE(to_text(transProj.definition->body) == canonical("delta[mu, nu] - vec[p, mu] vec[p, nu]/sp[p, p]"));
  REQUIRE(transProj.definition->parameters == Parameters{{"p", false}, {"mu", true}, {"nu", true}});
  REQUIRE(transProj.definition->dummies.empty());

  const auto &transProj4 = tensor_form(theory, "transProj", 4);
  REQUIRE(slot_kinds(transProj4) == std::vector{K::Momentum, K::Momentum, K::Index, K::Index});
  REQUIRE(to_text(transProj4.definition->body) == canonical("delta[mu, nu] - vec[p, mu] vec[q, nu]/sp[p, q]"));
  REQUIRE(to_text(tensor_form(theory, "longProj", 3).definition->body) == canonical("vec[p, mu] vec[p, nu]/sp[p, p]"));

  const auto &sigma = tensor_form(theory, "sigma", 4);
  REQUIRE(slot_kinds(sigma) == std::vector{K::Index, K::Index, K::Index, K::Index});
  REQUIRE(sigma.slots[0].index.space == FunKit::IndexSpace::Lorentz);
  REQUIRE(sigma.slots[2].index.space == FunKit::IndexSpace::Dirac);
  REQUIRE(to_text(sigma.definition->body) ==
          canonical("I/2 (gamma[mu, i, k] gamma[nu, k, j] - gamma[nu, i, k] gamma[mu, k, j])"));
  REQUIRE(sigma.definition->parameters == Parameters{{"mu", true}, {"nu", true}, {"i", true}, {"j", true}});
  REQUIRE(sigma.definition->dummies == std::vector<std::string>{"k"});

  // slash is kept as one factor, but carries its definition for consumers that do not know it
  const auto &slash = tensor_form(theory, "slash", 3);
  REQUIRE(to_text(slash.definition->body) == canonical("gamma[mu, i, j] vec[p, mu]"));
  REQUIRE(slash.definition->parameters == Parameters{{"p", false}, {"i", true}, {"j", true}});
  REQUIRE(slash.definition->dummies == std::vector<std::string>{"mu"});
  REQUIRE_FALSE(theory.symbols.find_head("slashs"));

  // Primitives have no definition
  for (const auto &form : theory.symbols.find_head("delta")->forms)
    REQUIRE_FALSE(form.definition);

  // Macro expansion keeps them
  REQUIRE(expand(theory, "transProj[p1, mu, nu] sigma[mu, nu, i, j]") ==
          canonical("transProj[p1, mu, nu] sigma[mu, nu, i, j]"));

  // Without a heat bath there are no electric and magnetic projectors
  REQUIRE_FALSE(theory.symbols.find_head("transProjMagnetic"));
  REQUIRE_FALSE(theory.symbols.find_head("transProjElectric"));
}

TEST_CASE("Built-in tensors with a heat bath", "[theory][macros]")
{
  const auto setup = load("[spacetime]\nheat_bath = true\n");
  const auto &theory = *setup.theory;
  REQUIRE(to_text(tensor_form(theory, "transProjMagnetic", 3).definition->body) ==
          canonical("delta[mu, nu] - vecs[p, mu] vecs[p, nu]/sps[p, p] - delta[mu, 0] delta[nu, 0]"));
  REQUIRE(to_text(tensor_form(theory, "transProjElectric", 3).definition->body) ==
          canonical("delta[mu, 0] delta[nu, 0] - vec[p, mu] vec[p, nu]/sp[p, p] + vecs[p, mu] vecs[p, nu]/sps[p, p]"));
  REQUIRE(to_text(tensor_form(theory, "slashs", 3).definition->body) == canonical("gamma[mu, i, j] vecs[p, mu]"));
}

TEST_CASE("Macros of the prelude", "[theory][macros]")
{
  const auto setup = load("");
  const auto &theory = *setup.theory;

  const FunKit::Head *pabs = theory.symbols.find_head("pabs");
  REQUIRE(pabs->kind == FunKit::HeadKind::Macro);
  REQUIRE(pabs->origin == "the built-in macros");
  REQUIRE(theory.symbols.find_macros("symPoint").size() == 7);
  REQUIRE(theory.symbols.find_macros("delta").empty());
  REQUIRE(macro(theory, "pabs", 1).parameters == Parameters{{"p", false}});

  REQUIRE(expand(theory, "pabs[p]") == canonical("Sqrt[sp[p, p]]"));
  REQUIRE(expand(theory, "symPoint[p1, p2, p3]") == canonical("Sqrt[(sp[p1, p1] + sp[p2, p2] + sp[p3, p3])/3]"));

  // Calls inside arguments and inside other calls are expanded; everything else is kept
  REQUIRE(expand(theory, "ZA[pabs[p1]] sp[p1, p1] + RB[k^2, sp[p1, p1]]") ==
          canonical("ZA[Sqrt[sp[p1, p1]]] sp[p1, p1] + RB[k^2, sp[p1, p1]]"));
}

TEST_CASE("Macro dummies are fresh at each expansion", "[theory][macros]")
{
  const auto setup = load(
      "[macros]\n\"sig[mu_, nu_, i_, j_]\" = \"gamma[mu, i, k] gamma[nu, k, j] - gamma[nu, i, k] gamma[mu, k, j]\"\n");
  const auto &theory = *setup.theory;

  REQUIRE(expand(theory, "sig[mu, nu, i, j]") ==
          canonical("gamma[mu, i, k$1] gamma[nu, k$1, j] - gamma[nu, i, k$1] gamma[mu, k$1, j]"));
  // Two expansions get two dummies; each body stays one factor
  REQUIRE(expand(theory, "sig[mu, nu, i, j] sig[nu, mu, j, i]") ==
          canonical("(gamma[mu, i, k$1] gamma[nu, k$1, j] - gamma[nu, i, k$1] gamma[mu, k$1, j]) "
                    "(gamma[nu, j, k$2] gamma[mu, k$2, i] - gamma[mu, j, k$2] gamma[nu, k$2, i])"));
  // A label k at the call is not captured by the dummy k
  REQUIRE(expand(theory, "sig[mu, nu, k, j]") ==
          canonical("gamma[mu, k, k$1] gamma[nu, k$1, j] - gamma[nu, k, k$1] gamma[mu, k$1, j]"));
}

TEST_CASE("Macros declared by the user", "[theory][macros]")
{
  const auto setup = load(R"(
[groups.flavour]
algebra = "SU"
N = 2
[symbols]
parameters = ["k"]
[macros]
"Tf[F1_, F2_]" = "delta[F1, F2]/Sqrt[2 N[flavour]]"
"pslash[p_, i_, j_]" = "slash[p, i, j]"
"tr2[a_, b_]" = "T[a, i, j] T[b, j, i]"
"Tcol[g_, a_, i_, j_]" = "T[g, a, i, j]"
"pT[p_, mu_, nu_]" = "k^2 transProj[p, mu, nu]"
"Tfabs[F1_, F2_, p_]" = "Tf[F1, F2] pabs[p]"
"twice[x_]" = "2 x"
"twice[x_, y_]" = "2 x y"
)");
  const auto &theory = *setup.theory;

  REQUIRE(theory.symbols.find_head("Tf")->origin == "[macros]");
  REQUIRE(macro(theory, "Tf", 2).parameters == Parameters{{"F1", true}, {"F2", true}});
  REQUIRE(macro(theory, "tr2", 2).dummies == std::vector<std::string>{"i", "j"});
  // The group in front is not a label
  REQUIRE(macro(theory, "Tcol", 4).parameters == Parameters{{"g", false}, {"a", true}, {"i", true}, {"j", true}});
  REQUIRE(macro(theory, "twice", 1).parameters == Parameters{{"x", false}});

  REQUIRE(expand(theory, "Tf[F2, F3]") == canonical("delta[F2, F3]/Sqrt[2 N[flavour]]"));
  REQUIRE(expand(theory, "tr2[a, b]") == canonical("T[a, i$1, j$2] T[b, j$2, i$1]"));
  // Macros may use other macros and built-in tensors; the tensors are kept
  REQUIRE(expand(theory, "pT[p, mu, nu]") == canonical("k^2 transProj[p, mu, nu]"));
  REQUIRE(expand(theory, "Tfabs[F1, F2, p]") == canonical("(delta[F1, F2]/Sqrt[2 N[flavour]]) Sqrt[sp[p, p]]"));
  // A definition per number of arguments
  REQUIRE(expand(theory, "twice[a] + twice[a, b]") == canonical("2 a + 2 a b"));
  // Arguments are substituted as whole expressions
  REQUIRE(expand(theory, "twice[a + b]") == canonical("2 (a + b)"));
}

TEST_CASE("The order of macros in the file does not matter", "[theory][macros]")
{
  const std::vector<std::string> definitions = {R"("quark[a_, b_]" = "gluon[a, c] gluon[c, b]")",
                                                R"("gluon[a_, b_]" = "2 colour[a, b]")",
                                                R"("colour[a_, b_]" = "T[a, i, j] T[b, j, i]")",
                                                R"("pair[x_]" = "pair[x, 0]")",
                                                R"("pair[x_, y_]" = "h[x] + h[y]")",
                                                R"("h[x_]" = "x^2")"};
  const auto expanded = [](const std::vector<std::string> &lines) {
    std::string macros;
    for (const std::string &line : lines)
      macros += line + "\n";
    const auto setup = load("[groups.flavour]\nalgebra = \"SU\"\nN = 2\n[macros]\n" + macros);
    const auto &theory = *setup.theory;
    // Which symbols are labels depends on the macros that the body calls
    CHECK(macro(theory, "quark", 2).parameters == Parameters{{"a", true}, {"b", true}});
    CHECK(macro(theory, "quark", 2).dummies == std::vector<std::string>{"c"});
    return expand(theory, "quark[a, b] + pair[k]");
  };
  const std::string forwards = expanded(definitions);
  CHECK(forwards ==
        canonical("(2 (T[a, i$2, j$3] T[c$1, j$3, i$2])) (2 (T[c$1, i$4, j$5] T[b, j$5, i$4])) + (k^2 + 0^2)"));
  CHECK(expanded({definitions.rbegin(), definitions.rend()}) == forwards);
}

TEST_CASE("Macros reject malformed definitions and calls", "[theory][macros][robustness]")
{
  const auto rejects = [](const std::string &macros, const std::string &message) {
    INFO(macros);
    REQUIRE_THROWS_WITH(load("[macros]\n" + macros), ContainsSubstring(message));
  };
  rejects("\"pslash[p, i, j]\" = \"slash[p, i, j]\"\n",
          "The macro 'pslash[p, i, j]' in [macros] must be written as name[x_, y_, ...]");
  rejects("\"pslash\" = \"slash[p, i, j]\"\n", "The macro 'pslash' in [macros] must be written as name[x_, y_, ...]");
  rejects("\"f[x_, x_]\" = \"x\"\n", "The parameter 'x' appears twice in the macro 'f[x_, x_]'");
  rejects("\"g[x_]\" = 3\n", "The body of the macro 'g[x_]' in [macros] must be a string");
  rejects("\"g[x_]\" = \"x +\"\n", "In the macro 'g[x_]' in [macros]:");
  rejects("\"g[x_]\" = \"x_\"\n", "The macro 'g[x_]' contains the pattern x_; patterns belong on the left-hand side.");

  // Clashes
  rejects("\"delta[a_, b_]\" = \"a\"\n", "The head 'delta' of [macros] is already defined by the spacetime.");
  rejects("\"transProj[p_, mu_]\" = \"p\"\n", "The head 'transProj' of [macros] is already defined by the spacetime.");
  rejects("\"f[x_]\" = \"x\"\n\"f[y_]\" = \"y\"\n",
          "The macro 'f' with 1 argument of [macros] is already defined by [macros].");
  REQUIRE_THROWS_WITH(load("[symbols]\nfunctions = [\"f[x]\"]\n[macros]\n\"f[x_]\" = \"x\"\n"),
                      ContainsSubstring("The head 'f' of [macros] is already defined by [symbols]."));

  // Also if the macro calls it: f is the structure constant of the group
  REQUIRE_THROWS_WITH(load("[groups.flavour]\nalgebra = \"SU\"\nN = 2\n[macros]\n\"f[x_]\" = \"f[x, 0]\"\n"),
                      ContainsSubstring("The head 'f' of [macros] is already defined by group 'flavour'."));

  // No macro calls itself, not even through others
  rejects("\"g[x_]\" = \"g[x] + 1\"\n", "There is a cycle in [macros]: g[x_] -> g[x_].");
  rejects("\"f[x_]\" = \"g[x]\"\n\"g[x_]\" = \"h[Sqrt[x]]\"\n\"h[y_]\" = \"1 + g[y]\"\n",
          "There is a cycle in [macros]: g[x_] -> h[y_] -> g[x_].");

  // The body may call only known heads, with a fitting number of arguments
  rejects("\"g[x_]\" = \"h[x]\"\n", "The macro 'g[x_]' calls 'h', which is not defined.");
  rejects("\"g[x_]\" = \"h[x]\"\n\"h[x_, y_]\" = \"x y\"\n\"h[]\" = \"1\"\n",
          "The macro 'g[x_]' calls 'h' with 1 argument, but it takes 0 or 2.");
  rejects("\"g[p_]\" = \"vec[p, mu] vec[p, mu]\"\n\"vec[p_]\" = \"p\"\n",
          "The head 'vec' of [macros] is already defined by the spacetime.");
  rejects("\"g[p_]\" = \"vec[p]\"\n", "The macro 'g[p_]' calls 'vec' with 1 argument, but it takes 2.");
  rejects("\"g[p_]\" = \"transProj[p]\"\n",
          "The macro 'g[p_]' calls 'transProj' with 1 argument, but it takes 3 or 4.");
  rejects("\"g[x_]\" = \"f[x][x]\"\n", "The macro 'g[x_]' calls something other than a name");

  // A dummy is a label; using its name as a value too is ambiguous
  rejects("\"g[mu_, i_, j_]\" = \"gamma[mu, i, k] gamma[mu, k, j] k\"\n",
          "The macro 'g[mu_, i_, j_]' uses 'k' both as an index label and as a value.");

  // Calls with an unknown number of arguments are found when expanding
  const auto setup = load("");
  FunKit::FreshLabels fresh;
  REQUIRE_THROWS_WITH(FunKit::expand_macros(FunKit::parse_expr("pabs[p, q]"), setup.theory->symbols, fresh),
                      ContainsSubstring("The macro 'pabs' takes 1 argument, but is called with 2."));
}
