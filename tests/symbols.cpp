#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <memory>
#include <string>
#include <vector>

#include "expr/parser.hpp"
#include "funkit.hpp"
#include "theory/elaborate.hpp"
#include "theory/theory.hpp"
#include "write_tmp.hpp"

using Catch::Matchers::ContainsSubstring;
using FunKit::HeadKind;
using FunKit::Slot;
using FunKit::SlotKind;
using Forms = std::vector<std::string>;

namespace
{
  // Parse an input that consists of an empty equation plus the given TOML
  FunKit::Setup load(const std::string &toml)
  {
    return std::get<0>(
        FunKit::parse(write_tmp("funkit_symbols_test.toml", "equation = [ { name = \"E\", terms = [ ] } ]\n" + toml)));
  }

  std::string describe(const FunKit::Theory &theory, const Slot &slot)
  {
    const auto representation = [&](FunKit::GroupId group, FunKit::PosIdx rep) {
      return theory.groups[group].representations[rep].name + "(" + theory.groups[group].name + ")";
    };
    switch (slot.kind) {
    case SlotKind::Index:
      switch (slot.index.space) {
      case FunKit::IndexSpace::Lorentz:
        return "Lorentz";
      case FunKit::IndexSpace::Dirac:
        return "Dirac";
      case FunKit::IndexSpace::Group:
        return representation(slot.index.group, slot.index.representation);
      }
      break;
    case SlotKind::Momentum:
      return "momentum";
    case SlotKind::Scalar:
      return "scalar";
    case SlotKind::Group:
      return "group " + theory.groups[slot.group].name;
    case SlotKind::Representation:
      return "rep " + representation(slot.group, slot.representation);
    }
    return "?";
  }

  // The forms of a head as text, e.g. "[colour] adj(colour), fund(colour), fund(colour)" for T, where
  // "[colour]" says that a call may name the group first
  Forms forms(const FunKit::Theory &theory, const std::string &name)
  {
    const FunKit::Head *head = theory.symbols.find_head(name);
    if (!head) return {};
    Forms result;
    for (const auto &form : head->forms) {
      std::string text = form.group ? "[" + theory.groups[*form.group].name + "] " : "";
      for (std::size_t i = 0; i < form.slots.size(); ++i)
        text += (i ? ", " : "") + describe(theory, form.slots[i]);
      result.push_back(text);
    }
    return result;
  }

  std::string value(const FunKit::Theory &theory, const std::string &name)
  {
    const auto id = theory.symbols.find_value(name);
    return id ? theory.pool.to_text(*id) : "(none)";
  }
} // namespace

TEST_CASE("Symbols built into every theory", "[theory][symbols]")
{
  const auto setup = load("");
  const auto &theory = *setup.theory;

  REQUIRE(value(theory, "I") == "I");
  REQUIRE(value(theory, "Pi") == "Pi");
  REQUIRE(value(theory, "d") == "(none)");

  REQUIRE(FunKit::builtin_functions() ==
          std::map<std::string, std::size_t, std::less<>>{
              {"Sqrt", 1}, {"Exp", 1}, {"Log", 1}, {"Sin", 1}, {"Cos", 1}, {"Tan", 1}, {"ArcTan", 2}, {"Abs", 1}});
  for (const auto &[function, argument_count] : FunKit::builtin_functions()) {
    INFO(function);
    REQUIRE(theory.symbols.find_head(function)->kind == HeadKind::Function);
    REQUIRE(forms(theory, function) == Forms{argument_count == 1 ? "scalar" : "scalar, scalar"});
  }

  REQUIRE(forms(theory, "delta") == Forms{"Lorentz, Lorentz", "Dirac, Dirac"});
  REQUIRE(forms(theory, "vec") == Forms{"momentum, Lorentz"});
  REQUIRE(forms(theory, "sp") == Forms{"momentum, momentum"});
  REQUIRE(theory.symbols.find_head("sp")->kind == HeadKind::ScalarProduct);
  REQUIRE(forms(theory, "eps") == Forms{"Lorentz, Lorentz, Lorentz, Lorentz"});
  REQUIRE(forms(theory, "gamma") == Forms{"Lorentz, Dirac, Dirac"});
  REQUIRE(forms(theory, "gamma5") == Forms{"Dirac, Dirac"});
  REQUIRE(forms(theory, "slash") == Forms{"momentum, Dirac, Dirac"});
  REQUIRE(forms(theory, "C") == Forms{"Dirac, Dirac"});
  REQUIRE(theory.symbols.find_head("gamma")->kind == HeadKind::Tensor);

  // Without a heat bath there are no spatial parts, and without groups no group heads
  REQUIRE_FALSE(theory.symbols.find_head("vecs"));
  REQUIRE_FALSE(theory.symbols.find_head("sps"));
  REQUIRE_FALSE(theory.symbols.find_head("slashs"));
  REQUIRE_FALSE(theory.symbols.find_head("T"));
  REQUIRE_FALSE(theory.symbols.find_head("CF"));
}

TEST_CASE("Symbols follow the spacetime", "[theory][symbols]")
{
  const auto setup = load(R"(
[spacetime]
dimension = "d"
heat_bath = true
dirac = { dimension = "dD" }
)");
  const auto &theory = *setup.theory;
  REQUIRE(value(theory, "d") == "d");
  REQUIRE(value(theory, "dD") == "dD");
  // eps needs as many slots as there are dimensions
  REQUIRE_FALSE(theory.symbols.find_head("eps"));
  REQUIRE(forms(theory, "vecs") == Forms{"momentum, Lorentz"});
  REQUIRE(forms(theory, "sps") == Forms{"momentum, momentum"});
  REQUIRE(theory.symbols.find_head("sps")->kind == HeadKind::ScalarProduct);
  REQUIRE(forms(theory, "slashs") == Forms{"momentum, Dirac, Dirac"});
}

TEST_CASE("Symbols of groups", "[theory][symbols][groups]")
{
  const auto setup = load(R"(
[groups.colour]
algebra = "SU"
N = "Nc"
[groups.flavour]
algebra = "SU"
N = 2
[groups.o]
algebra = "SO"
N = 3
[groups.s]
algebra = "Sp"
N = 4
[groups.baryon]
algebra = "U1"
)");
  const auto &theory = *setup.theory;

  REQUIRE(forms(theory, "delta") == Forms{"Lorentz, Lorentz", "Dirac, Dirac", "[colour] fund(colour), fund(colour)",
                                          "[colour] adj(colour), adj(colour)", "[flavour] fund(flavour), fund(flavour)",
                                          "[flavour] adj(flavour), adj(flavour)", "[o] fund(o), fund(o)",
                                          "[o] adj(o), adj(o)", "[s] fund(s), fund(s)", "[s] adj(s), adj(s)"});
  REQUIRE(forms(theory, "T") == Forms{"[colour] adj(colour), fund(colour), fund(colour)",
                                      "[flavour] adj(flavour), fund(flavour), fund(flavour)",
                                      "[o] adj(o), fund(o), fund(o)", "[s] adj(s), fund(s), fund(s)"});
  REQUIRE(forms(theory, "f") == Forms{"[colour] adj(colour), adj(colour), adj(colour)",
                                      "[flavour] adj(flavour), adj(flavour), adj(flavour)",
                                      "[o] adj(o), adj(o), adj(o)", "[s] adj(s), adj(s), adj(s)"});
  // d vanishes for SO and Sp, but is available for all three, so that one expression serves each of them
  REQUIRE(forms(theory, "d") == Forms{"[colour] adj(colour), adj(colour), adj(colour)",
                                      "[flavour] adj(flavour), adj(flavour), adj(flavour)",
                                      "[o] adj(o), adj(o), adj(o)", "[s] adj(s), adj(s), adj(s)"});
  REQUIRE(forms(theory, "J") == Forms{"[s] fund(s), fund(s)"});
  // eps of a group has one fundamental index per dimension, so it needs an integer rank
  REQUIRE(forms(theory, "eps") == Forms{"Lorentz, Lorentz, Lorentz, Lorentz", "[flavour] fund(flavour), fund(flavour)",
                                        "[o] fund(o), fund(o), fund(o)"});

  // The constants are heads taking the group, the dimensions of representations take the representation too
  const FunKit::Head *CF = theory.symbols.find_head("CF");
  REQUIRE(CF->kind == HeadKind::Constant);
  REQUIRE(forms(theory, "CF") == Forms{"group colour", "group flavour", "group o", "group s"});
  REQUIRE(theory.pool.to_text(CF->forms[0].value) == "(-1 + Nc^2)/(2 Nc)");
  REQUIRE(theory.pool.to_text(CF->forms[1].value) == "3/4");
  for (const std::string constant : {"N", "CA", "TF"})
    REQUIRE(forms(theory, constant) == Forms{"group colour", "group flavour", "group o", "group s"});
  REQUIRE(forms(theory, "dim") == Forms{"group colour, rep fund(colour)", "group colour, rep adj(colour)",
                                        "group flavour, rep fund(flavour)", "group flavour, rep adj(flavour)",
                                        "group o, rep fund(o)", "group o, rep adj(o)", "group s, rep fund(s)",
                                        "group s, rep adj(s)"});
  const FunKit::Head *dim = theory.symbols.find_head("dim");
  REQUIRE(dim->kind == HeadKind::Constant);
  REQUIRE(theory.pool.to_text(dim->forms[1].value) == "-1 + Nc^2");

  // A symbolic rank is a value; the U1 group adds nothing
  REQUIRE(value(theory, "Nc") == "Nc");
  REQUIRE(theory.symbols.find_head("T")->origin == "group 'colour'");
}

TEST_CASE("Symbols declared by the user", "[theory][symbols]")
{
  const auto setup = load(R"(
[spacetime]
dimension = "d"
[groups.colour]
algebra = "SU"
N = "Nc"
[symbols]
parameters = ["k", "etaQ", "Nc", "d", "k"]
functions = ["ZA[p]", "hS[]", "k[x]"]
)");
  const auto &theory = *setup.theory;
  REQUIRE(value(theory, "k") == "k");
  REQUIRE(value(theory, "etaQ") == "etaQ");
  // Naming a rank or the dimension again is harmless; d stays the dimension next to the head d[a, b, c]
  REQUIRE(value(theory, "Nc") == "Nc");
  REQUIRE(value(theory, "d") == "d");
  REQUIRE(theory.symbols.find_head("d"));

  const FunKit::Head *ZA = theory.symbols.find_head("ZA");
  REQUIRE(ZA->kind == HeadKind::Function);
  REQUIRE(ZA->origin == "[symbols]");
  REQUIRE(forms(theory, "ZA") == Forms{"scalar"});
  REQUIRE(forms(theory, "hS") == Forms{""});
  // Heads and values are separate namespaces
  REQUIRE(forms(theory, "k") == Forms{"scalar"});

  // Group heads exist only with a group of their algebra, so they are free names otherwise
  const auto without_groups = load("[symbols]\nfunctions = [\"CF[x]\", \"T[x, y, z]\"]\n");
  REQUIRE(without_groups.theory->symbols.find_head("CF")->kind == HeadKind::Function);
}

TEST_CASE("Functions whose arguments may come in any order", "[theory][symbols]")
{
  const auto setup = load(R"(
[symbols]
parameters = ["a", "b", "c"]
functions = ["V[x, y]", "W[x, y, z]", "F[x, y]"]
symmetric_functions = ["V", "W"]
)");
  FunKit::ScalarPool pool = setup.theory->pool;
  const auto scalar = [&](const std::string &text) {
    return FunKit::Elaborator(*setup.theory, {}, pool).scalar(FunKit::parse_expr(text));
  };
  CHECK(scalar("V[a, b]") == scalar("V[b, a]"));
  CHECK(scalar("W[a, b + c, c]") == scalar("W[c, a, c + b]"));
  CHECK(scalar("F[a, b]") != scalar("F[b, a]"));
}

TEST_CASE("The regulator functions are declared in every theory", "[theory][symbols]")
{
  const auto setup = load("");
  for (const std::string name : {"RB", "RBdot", "RF", "RFdot", "dq2RB", "dq2RF"}) {
    INFO(name);
    REQUIRE(setup.theory->symbols.find_head(name)->kind == HeadKind::Function);
    REQUIRE(forms(*setup.theory, name) == Forms{"scalar, scalar"});
    REQUIRE_THROWS_WITH(
        load("[symbols]\nfunctions = [\"" + name + "[k2, q2]\"]\n"),
        ContainsSubstring("The head '" + name + "' of [symbols] is already defined by the regulator functions."));
  }
}

TEST_CASE("Symbols reject clashes and malformed declarations", "[theory][symbols][robustness]")
{
  const auto rejects = [](const std::string &toml, const std::string &message) {
    INFO(toml);
    REQUIRE_THROWS_WITH(load(toml), ContainsSubstring(message));
  };
  const std::string colour = "[groups.colour]\nalgebra = \"SU\"\nN = 3\n";
  rejects(colour + "[symbols]\nfunctions = [\"T[x, y, z]\"]\n",
          "The head 'T' of [symbols] is already defined by group 'colour'.");
  rejects(colour + "[symbols]\nfunctions = [\"CF[x]\"]\n",
          "The head 'CF' of [symbols] is already defined by group 'colour'.");
  rejects("[symbols]\nfunctions = [\"Sqrt[x]\"]\n",
          "The head 'Sqrt' of [symbols] is already defined by the built-ins.");
  rejects("[symbols]\nfunctions = [\"delta[x, y]\"]\n",
          "The head 'delta' of [symbols] is already defined by the spacetime.");
  rejects("[symbols]\nparameters = [\"I\"]\n", "The value 'I' of [symbols] is already defined by the built-ins.");
  rejects("[symbols]\nparameters = [\"Pi\"]\n", "The value 'Pi' of [symbols] is already defined by the built-ins.");

  rejects("[symbols]\nparameters = \"k\"\n", "'parameters' in [symbols] must be an array");
  rejects("[symbols]\nparameters = [\"2x\"]\n", "The parameter '2x' in [symbols] must be a symbol");
  rejects("[symbols]\nparameters = [3]\n", "A parameter in [symbols] must be a string");
  rejects("[symbols]\nfunctions = { ZA = 1 }\n", "'functions' in [symbols] must be an array");
  rejects("[symbols]\nfunctions = [1]\n", "A function in [symbols] must be a string");
  for (const std::string function : {"ZA", "Z-A[p]", "2 ZA[p]", "ZA[p", "ZA[p_]", "ZA[k^2]", "ZA[1]", ""})
    rejects("[symbols]\nfunctions = [\"" + function + "\"]\n",
            "The function '" + function +
                "' in [symbols] must be written with its arguments, e.g. \"ZA[p]\" or \"hS[]\".");
  rejects("[symbols]\nfunctions = [\"V[x, x]\"]\n", "The argument 'x' appears twice in the function 'V[x, x]'.");
  rejects("[symbols]\nfunctions = [\"ZA[p]\", \"ZA[p, q]\"]\n",
          "The head 'ZA' of [symbols] is already defined by [symbols].");
  rejects("[symbols]\nconstants = [\"k\"]\n", "Unknown key 'constants' in [symbols]");

  const std::string functions = "[symbols]\nfunctions = [\"ZA[p]\", \"V[x, y]\"]\n";
  rejects(functions + "symmetric_functions = \"V\"\n", "'symmetric_functions' in [symbols] must be an array");
  rejects(functions + "symmetric_functions = [\"ZA\"]\n",
          "The function 'ZA' in 'symmetric_functions' in [symbols] needs at least two arguments.");
  for (const std::string name : {"W", "RB", "Sqrt", "V[x, y]"})
    rejects(functions + "symmetric_functions = [\"" + name + "\"]\n",
            "'symmetric_functions' in [symbols] names '" + name +
                "', which is not the name of a function in [symbols].");
}

namespace
{
  // A kind whose groups add a head Q with two vector indices
  class HookedAlgebra : public FunKit::Algebra
  {
  public:
    std::string_view kind() const override { return "Hooked"; }
    void define(FunKit::Group &group, FunKit::ScalarPool &pool) const override
    {
      group.representations.push_back({"vec", pool.mul(pool.number(2), group.rank), true});
    }
    void declare_symbols(const FunKit::Group &group, FunKit::GroupId id, FunKit::SymbolTable &symbols) const override
    {
      const FunKit::IndexKey vec{FunKit::IndexSpace::Group, id, *group.find_representation("vec")};
      symbols.add_builtin("Q", HeadKind::Tensor, {{Slot::of_index(vec), Slot::of_index(vec)}, id},
                          "group '" + group.name + "'");
    }
  };

  // A kind whose groups try to make sp a tensor
  class ClashingAlgebra : public FunKit::Algebra
  {
  public:
    std::string_view kind() const override { return "Clashing"; }
    void define(FunKit::Group &, FunKit::ScalarPool &) const override {}
    void declare_symbols(const FunKit::Group &group, FunKit::GroupId id, FunKit::SymbolTable &symbols) const override
    {
      symbols.add_builtin("sp", HeadKind::Tensor, {{}, id}, "group '" + group.name + "'");
    }
  };
} // namespace

TEST_CASE("Algebra kinds can add heads", "[theory][symbols][groups]")
{
  FunKit::register_algebra(std::make_unique<HookedAlgebra>());
  FunKit::register_algebra(std::make_unique<ClashingAlgebra>());

  const auto setup = load("[groups.g]\nalgebra = \"Hooked\"\nN = 2\n");
  REQUIRE(forms(*setup.theory, "Q") == Forms{"[g] vec(g), vec(g)"});
  REQUIRE_THROWS_WITH(load("[groups.g]\nalgebra = \"Clashing\"\nN = 2\n"),
                      ContainsSubstring("The head 'sp' of group 'g' is already defined by the spacetime."));
}
