#include <catch2/catch_test_macros.hpp>

#include <string>
#include <unordered_map>
#include <vector>

#include "../source/emit/separate_parts.hpp"
#include "expr/parser.hpp"
#include "funkit.hpp"
#include "theory/elaborate.hpp"
#include "write_tmp.hpp"

using FunKit::WorthNaming;
using Strings = std::vector<std::string>;

namespace
{
  // Scalars of the parameters k, T and the variables L, P
  struct Fixture {
    FunKit::Setup setup = std::get<0>(FunKit::parse(write_tmp("funkit_separate_parts_test.toml", R"toml(
equation = [ { name = "E", terms = [ ] } ]
[symbols]
parameters = ["k", "T", "L", "P"]
functions = ["ZA[p]"]
)toml")));
    FunKit::ScalarPool pool = setup.theory->pool;

    FunKit::ScalarId scalar(const std::string &text)
    {
      return FunKit::Elaborator(*setup.theory, {{"p"}}, pool).scalar(FunKit::parse_expr(text));
    }

    // Requires that the scalars become these ones, with x_1, x_2, ... for the parts
    void check(const Strings &scalars, const Strings &expected, const Strings &expected_parts,
               WorthNaming worth = WorthNaming::Operations)
    {
      std::vector<FunKit::ScalarId> ids;
      for (const std::string &text : scalars)
        ids.push_back(scalar(text));
      const FunKit::SeparatedParts result = separate_parts(ids, Strings{"L", "P"}, "x_", worth, pool);

      std::unordered_map<FunKit::ScalarId, FunKit::ScalarId> values;
      Strings parts;
      for (std::size_t i = 0; i < result.parts.size(); ++i) {
        parts.push_back(pool.to_text(result.parts[i]));
        values.emplace(pool.symbol("x_" + std::to_string(i + 1)), result.parts[i]);
      }
      Strings canonical;
      for (const std::string &text : expected_parts)
        canonical.push_back(pool.to_text(scalar(text)));
      CHECK(parts == canonical);

      REQUIRE(result.scalars.size() == expected.size());
      for (std::size_t i = 0; i < expected.size(); ++i) {
        CHECK(pool.to_text(result.scalars[i]) == expected[i]);
        // With the parts put back in, it is the scalar it was
        CHECK(substitute(result.scalars[i], values, pool) == ids[i]);
      }
    }
  };
} // namespace

TEST_CASE("Parts without the variables get a name", "[emit][separate_parts]")
{
  Fixture f;
  // The largest part, once
  f.check({"ZA[(1 + k^6)^(1/6)] L", "P^2 ZA[(1 + k^6)^(1/6)]"}, {"L x_1", "P^2 x_1"}, {"ZA[(1 + k^6)^(1/6)]"});
  f.check({"ZA[L] (ZA[k] + 50 (ZA[2 k] - ZA[k]))"}, {"x_1 ZA[L]"}, {"50 ZA[2 k] - 49 ZA[k]"});
  // A whole scalar, and arguments
  f.check({"3 ZA[k]", "ZA[L + ZA[k]]"}, {"x_1", "ZA[L + x_2]"}, {"3 ZA[k]", "ZA[k]"});
  // The terms of a sum and the factors of a product that belong together
  f.check({"1 + k^6 + L^2 + 2 ZA[T]"}, {"x_1 + L^2"}, {"1 + k^6 + 2 ZA[T]"});
  f.check({"2 k^6/(1 + k^6) L"}, {"2 L x_1"}, {"k^6/(1 + k^6)"});
}

TEST_CASE("Other parts stay", "[emit][separate_parts]")
{
  Fixture f;
  // Those that take at most one operation
  f.check({"RB[k^2, L^2]"}, {"RB[k^2, L^2]"}, {});
  f.check({"ZA[k + T + L]", "k T L", "k", "2 k"}, {"ZA[k + T + L]", "k T L", "k", "2 k"}, {});
  // Numbers
  f.check({"Sqrt[2] Pi^3 L", "Exp[2] + L"}, {f.pool.to_text(f.scalar("Sqrt[2] Pi^3 L")), "L + Exp[2]"}, {});
}

TEST_CASE("Only parts with a function get a name", "[emit][separate_parts]")
{
  Fixture f;
  constexpr WorthNaming functions = WorthNaming::Functions;
  f.check({"(1 + k^6)^(1/6) L", "L + Sqrt[k^2 + T^2]/k"}, {"L (1 + k^6)^(1/6)", "L + (k^2 + T^2)^(1/2)/k"}, {},
          functions);
  f.check({"k^2/(1 + ZA[k]) L", "RB[k^2, L^2] + 2 RB[k^2, T]"}, {"L x_1", "RB[k^2, L^2] + x_2"},
          {"k^2/(1 + ZA[k])", "2 RB[k^2, T]"}, functions);
}
