#include <catch2/catch_test_macros.hpp>

#include <string>
#include <utility>
#include <vector>

#include "../source/emit/frequency_dependence.hpp"
#include "expr/parser.hpp"
#include "funkit.hpp"
#include "theory/elaborate.hpp"
#include "trace/traced_kernel.hpp"
#include "write_tmp.hpp"

namespace
{
  struct Fixture {
    FunKit::Setup setup = std::get<0>(FunKit::parse(write_tmp("funkit_frequency_dependence_test.toml", R"toml(
equation = [ { name = "E", terms = [ ] } ]
[symbols]
parameters = ["k", "T", "L", "w"]
functions = ["ZA[p]", "V[x, y]"]
)toml")));
    FunKit::ScalarPool pool = setup.theory->pool;

    FunKit::ScalarId scalar(const std::string &text)
    {
      return FunKit::Elaborator(*setup.theory, {{"p"}}, pool).scalar(FunKit::parse_expr(text));
    }
  };
} // namespace

TEST_CASE("Rational functions of the frequency", "[emit][frequency_dependence]")
{
  Fixture f;
  std::vector<FunKit::ScalarId> scalars;
  for (const std::string text : {"3/2", "k", "w", "1/(L^2 + w^2)^2", "(w + Pi T)^3/(ZA[L] + w)", "Sqrt[L^2 + k^2] w",
                                 "RB[k^2, L^2]/(w^2 + V[L, k])", "k^L w", "I w"}) {
    INFO(text);
    scalars.push_back(f.scalar(text));
    CHECK_FALSE(irrational_part(std::vector{scalars.back()}, "w", f.pool));
  }
  CHECK_FALSE(irrational_part(scalars, "w", f.pool));
}

TEST_CASE("What is no rational function of the frequency", "[emit][frequency_dependence]")
{
  Fixture f;
  for (const auto &[text, part] :
       std::vector<std::pair<std::string, std::string>>{{"Abs[w]", "Abs[w]"},
                                                        {"w RB[k^2, L^2 + w^2]/(L^2 + w^2)", "RB[k^2, L^2 + w^2]"},
                                                        {"k/(k + Sqrt[L^2 + w^2])", "Sqrt[L^2 + w^2]"},
                                                        {"(L^2 + w^2)^(3/2)", "(L^2 + w^2)^(3/2)"},
                                                        {"1 + (k + ZA[Sqrt[L^2 + w^2]])^2", "ZA[Sqrt[L^2 + w^2]]"},
                                                        {"V[L, 2 w] + k w", "V[L, 2 w]"},
                                                        {"w^L", "w^L"}}) {
    INFO(text);
    const auto found = irrational_part(std::vector{f.scalar("w^2"), f.scalar(text)}, "w", f.pool);
    REQUIRE(found);
    CHECK(f.pool.to_text(*found) == f.pool.to_text(f.scalar(part)));
  }
}

TEST_CASE("What a regulator cuts off at large frequencies", "[emit][frequency_dependence]")
{
  Fixture f;
  for (const std::string text :
       {"0", "RBdot[k^2, L^2 + w^2]", "3 w^4 RF[k^2, w^2]/(L^2 + w^2) ZA[Sqrt[L^2 + w^2]]", "dq2RB[k^2, 2 w^2 + L^2]^2",
        "RBdot[k^2, L^2 + w^2] + w RB[k^2, L^2 + w^2]", "w (RB[k^2, w^2] + RF[k^2, L^2 + w^2]) RB[k^2, L^2]",
        "RBdot[k^2, (w + Pi T)^2 + (L - k)^2]", "RBdot[k^2, L^2 + w^2 - 4 Pi T w + 4 Pi^2 T^2]"}) {
    INFO(text);
    CHECK(is_cut_off(f.scalar(text), "w", f.pool));
  }
  for (const std::string text :
       {"1", "w", "RBdot[k^2, L^2]/(L^2 + w^2)", "RBdot[k^2, L^2 + w^2] + 1/(L^2 + w^2)", "1 + RB[k^2, L^2 + w^2]",
        "1/(L^2 + w^2 + RB[k^2, L^2 + w^2])", "1/RB[k^2, L^2 + w^2]", "ZA[L^2 + w^2]", "Sqrt[RB[k^2, L^2 + w^2]]",
        // The regulator reaches further than up to w = k
        "RBdot[k^2, L^2 + w^2/4]", "RBdot[4 k^2, L^2 + w^2]", "RBdot[k^2, (w + 3 Pi T)^2]", "RBdot[k^2, (w + L)^2]",
        // Not the square of a momentum
        "RBdot[k^2, L^2 - w^2]", "RBdot[k^2, L^2 + w]", "RBdot[k^2, Abs[w]]", "RBdot[k^2, L^2 w^2]",
        "RBdot[k^2, w^4]"}) {
    INFO(text);
    CHECK_FALSE(is_cut_off(f.scalar(text), "w", f.pool));
  }
}

TEST_CASE("What may outgrow a regulator at large frequencies", "[emit][frequency_dependence]")
{
  Fixture f;
  for (const std::string text : {"w^7 ZA[Sqrt[L^2 + w^2]]/(k + w)", "Exp[L] w", "RB[k^2, L^2 + w^2]^2 Sqrt[w^2]",
                                 "RBdot[k^2, L^2 + w^2]/RB[k^2, L^2]", "1/(L^2 + w^2 + RB[k^2, L^2 + w^2])"}) {
    INFO(text);
    CHECK_FALSE(fast_growing_part(std::vector{f.scalar(text)}, "w", f.pool));
  }
  for (const auto &[text, part] : std::vector<std::pair<std::string, std::string>>{
           {"w + ZA[L] Exp[w^2/k^2]", "Exp[w^2/k^2]"},
           {"2^w/w", "2^w"},
           {"w^L", "w^L"},
           {"1 + RBdot[k^2, L^2 + w^2]/RB[k^2, L^2 + w^2]", "1/RB[k^2, L^2 + w^2]"},
           {"ZA[1/(RB[k^2, w^2] + RF[k^2, w^2])^2]", "1/(RB[k^2, w^2] + RF[k^2, w^2])^2"}}) {
    INFO(text);
    const auto found = fast_growing_part(std::vector{f.scalar("w^2"), f.scalar(text)}, "w", f.pool);
    REQUIRE(found);
    CHECK(f.pool.to_text(*found) == f.pool.to_text(f.scalar(part)));
  }
}

TEST_CASE("The parity of scalars in the frequency", "[emit][frequency_dependence]")
{
  Fixture f;
  using FunKit::Parity;
  const auto check = [&](const std::string &text, Parity parity) {
    INFO(text);
    FunKit::ParityFinder parities("w", f.pool);
    CHECK(parities.of(f.scalar(text)) == parity);
    CHECK(parities.mixed().has_value() == (parity == Parity::Neither));
  };
  for (const std::string text : {"3/2", "I k", "w^2", "1/(L^2 + w^2)", "Sqrt[L^2 + w^2]", "k/w^4", "k^(w^2)", "Abs[w]",
                                 "RB[k^2, L^2 + w^2] ZA[Sqrt[L^2 + w^2]]", "w (w + 2 w^3)", "w^3/(k w + w^3)"})
    check(text, Parity::Even);
  for (const std::string text : {"w", "1/w", "I w^3 ZA[L]", "w + 2 w^3", "w/(L^2 + w^2)", "(w + 2 w^3)^3"})
    check(text, Parity::Odd);
  // Odd functions of odd arguments are not known: ZA[-w] can be anything
  for (const std::string text : {"1 + w", "(w + Pi T)^2", "ZA[w]", "V[w^2, w]", "Sqrt[w]", "k^w", "w/(k + w)"})
    check(text, Parity::Neither);
}

TEST_CASE("Where the parity in the frequency is lost", "[emit][frequency_dependence]")
{
  Fixture f;
  FunKit::ParityFinder parities("w", f.pool);
  CHECK(parities.of(f.scalar("w^2 RF[k^2, L^2 + (w + Pi T)^2]/(L^2 + (w + Pi T)^2)")) == FunKit::Parity::Neither);
  REQUIRE(parities.mixed());
  CHECK(*parities.mixed() == f.scalar("w + Pi T"));
}

TEST_CASE("The parity of traces in the frequency", "[emit][frequency_dependence]")
{
  Fixture f;
  using FunKit::Parity;
  using Kind = FunKit::Operation::Kind;
  FunKit::TraceResult trace;
  trace.constants = {3};
  trace.operations = {{Kind::Constant, 0},          // even
                      {Kind::Input, 0},             // w: odd
                      {Kind::Input, 1},             // L: even
                      {Kind::Multiply, 1, 2},       // odd
                      {Kind::Multiply, 1, 3},       // even
                      {Kind::Add, 4, 0},            // even
                      {Kind::Subtract, 1, 3},       // odd
                      {Kind::MultiplyAdd, 1, 1, 0}, // even
                      {Kind::MultiplyAdd, 1, 1, 3}, // even + odd
                      {Kind::Negate, 6},            // odd
                      {Kind::Add, 1, 2},            // odd + even
                      {Kind::Multiply, 10, 0}};     // neither
  FunKit::ParityFinder parities("w", f.pool);
  CHECK(parities.of(trace, std::vector{f.scalar("w"), f.scalar("L")}) ==
        std::vector{Parity::Even, Parity::Odd, Parity::Even, Parity::Odd, Parity::Even, Parity::Even, Parity::Odd,
                    Parity::Even, Parity::Neither, Parity::Odd, Parity::Neither, Parity::Neither});

  // Its results can enter other scalars
  const FunKit::ScalarId re = f.pool.symbol("re_1"), im = f.pool.symbol("im_1");
  parities.set(re, Parity::Odd);
  parities.set(im, Parity::Even);
  CHECK(parities.of(f.pool.mul(re, f.scalar("w ZA[L]"))) == Parity::Even);
  CHECK(parities.of(f.pool.add(re, im)) == Parity::Neither);
}
