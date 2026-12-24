#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <cmath>
#include <cstdint>
#include <limits>
#include <sstream>

#include "expr/rational.hpp"

using Catch::Matchers::ContainsSubstring;
using FunKit::Rational;

namespace
{
  constexpr std::int64_t max64 = std::numeric_limits<std::int64_t>::max();
  constexpr std::int64_t min64 = std::numeric_limits<std::int64_t>::min();
} // namespace

TEST_CASE("Rational construction normalises", "[rational]")
{
  REQUIRE(Rational().num() == 0);
  REQUIRE(Rational().den() == 1);
  REQUIRE(Rational(7).num() == 7);
  REQUIRE(Rational(7).den() == 1);

  const Rational half(2, 4);
  REQUIRE(half.num() == 1);
  REQUIRE(half.den() == 2);

  // The sign lives in the numerator
  const Rational negative(1, -2);
  REQUIRE(negative.num() == -1);
  REQUIRE(negative.den() == 2);
  REQUIRE(Rational(-3, -6) == Rational(1, 2));

  // Zero has the unique form 0/1
  REQUIRE(Rational(0, -5).num() == 0);
  REQUIRE(Rational(0, -5).den() == 1);

  REQUIRE_THROWS_WITH(Rational(1, 0), ContainsSubstring("zero denominator"));
}

TEST_CASE("Rational arithmetic", "[rational]")
{
  const Rational a(1, 2), b(1, 3);
  REQUIRE(a + b == Rational(5, 6));
  REQUIRE(a - b == Rational(1, 6));
  REQUIRE(b - a == Rational(-1, 6));
  REQUIRE(a * b == Rational(1, 6));
  REQUIRE(a / b == Rational(3, 2));
  REQUIRE(-a == Rational(-1, 2));
  REQUIRE(a * 2 == 1);
  REQUIRE(2 * a == 1);
  REQUIRE(a + a + a + a == 2);

  Rational c(3, 4);
  c += Rational(1, 4);
  REQUIRE(c == 1);
  c -= Rational(1, 2);
  REQUIRE(c == Rational(1, 2));
  c *= Rational(-4);
  REQUIRE(c == -2);
  c /= Rational(6);
  REQUIRE(c == Rational(-1, 3));

  REQUIRE_THROWS_WITH(a / Rational(0), ContainsSubstring("division by zero"));
}

TEST_CASE("Rational comparison", "[rational]")
{
  REQUIRE(Rational(1, 3) < Rational(1, 2));
  REQUIRE(Rational(-1, 2) < Rational(1, 3));
  REQUIRE(Rational(-1, 2) < Rational(-1, 3));
  REQUIRE(Rational(2, 4) == Rational(1, 2));
  REQUIRE(Rational(5) > 4);
  REQUIRE(Rational(0) == 0);
  REQUIRE(Rational(1, 2) != 0);

  // Cross-multiplication must not overflow for extreme values
  REQUIRE(Rational(max64 - 1, max64) < Rational(max64, max64 - 1));
  REQUIRE(Rational(-max64) < Rational(max64));
}

TEST_CASE("Rational queries and conversions", "[rational]")
{
  REQUIRE(Rational(0).is_zero());
  REQUIRE(!Rational(1, 2).is_zero());
  REQUIRE(Rational(4, 2).is_integer());
  REQUIRE(!Rational(1, 2).is_integer());

  REQUIRE(Rational(1, 2).to_double() == 0.5);
  REQUIRE(Rational(-3, 4).to_double() == -0.75);

  REQUIRE(Rational(1, 2).to_string() == "1/2");
  REQUIRE(Rational(-3, 4).to_string() == "-3/4");
  REQUIRE(Rational(6, 2).to_string() == "3");
  REQUIRE(Rational(0).to_string() == "0");

  std::ostringstream out;
  out << Rational(-1, 6);
  REQUIRE(out.str() == "-1/6");
}

TEST_CASE("Rational overflow throws", "[rational]")
{
  // Results that do not fit into int64 are an error, never a silent wrap-around
  REQUIRE_THROWS_WITH(Rational(max64) + 1, ContainsSubstring("overflow"));
  REQUIRE_THROWS_WITH(Rational(max64) * 2, ContainsSubstring("overflow"));
  REQUIRE_THROWS_WITH(Rational(1, max64) * Rational(1, 2), ContainsSubstring("overflow"));
  REQUIRE_THROWS_WITH(Rational(1, max64) - Rational(1, max64 - 1), ContainsSubstring("overflow"));

  // Intermediate results beyond int64 are fine as long as the reduced result fits
  REQUIRE(Rational(max64, 2) * Rational(2, max64) == 1);
  REQUIRE(Rational(max64) - Rational(max64) == 0);
  REQUIRE(Rational(1, max64) + Rational(max64 - 1, max64) == 1);

  // int64 min has no positive counterpart, so it is never stored
  REQUIRE_THROWS_WITH(Rational(min64), ContainsSubstring("overflow"));
  REQUIRE_THROWS_WITH(Rational(1, min64), ContainsSubstring("overflow"));
  REQUIRE(Rational(min64, 2) == Rational(min64 / 2));
  REQUIRE(Rational(2, min64) == Rational(-1, -(min64 / 2)));
  REQUIRE(-Rational(-max64) == max64);
}

TEST_CASE("Rational parses strings", "[rational][parse]")
{
  REQUIRE(Rational::parse("1/2") == Rational(1, 2));
  REQUIRE(Rational::parse("-3/4") == Rational(-3, 4));
  REQUIRE(Rational::parse("+5") == 5);
  REQUIRE(Rational::parse("42") == 42);
  REQUIRE(Rational::parse("2/4") == Rational(1, 2));
  REQUIRE(Rational::parse(" 7 ") == 7);
  REQUIRE(Rational::parse("1 / 3") == Rational(1, 3));
  REQUIRE(Rational::parse("-0") == 0);
  REQUIRE(Rational::parse("9223372036854775807") == max64);

  for (const char *bad : {"", " ", "1/", "/2", "a", "1/a", "1.5", "1//2", "1/-2", "- 1", "1 2", "1/2/3", "0x10"})
    REQUIRE_THROWS_WITH(Rational::parse(bad), ContainsSubstring("not a rational number"));
  REQUIRE_THROWS_WITH(Rational::parse("1/0"), ContainsSubstring("zero denominator"));
  REQUIRE_THROWS_WITH(Rational::parse("9223372036854775808"), ContainsSubstring("overflow"));
  REQUIRE_THROWS_WITH(Rational::parse("1/99999999999999999999"), ContainsSubstring("overflow"));
}

TEST_CASE("Rational from floating point", "[rational][parse]")
{
  // Dyadic fractions with a small denominator are taken exactly
  REQUIRE(Rational::from_double(0.5) == Rational(1, 2));
  REQUIRE(Rational::from_double(-0.375) == Rational(-3, 8));
  REQUIRE(Rational::from_double(3.0) == 3);
  REQUIRE(Rational::from_double(0.0) == 0);
  REQUIRE(Rational::from_double(-0.0) == 0);
  REQUIRE(Rational::from_double(1e15) == Rational(1000000000000000));
  REQUIRE(Rational::from_double(std::ldexp(1.0, -24)) == Rational(1, 1 << 24));

  // Everything else would be a rounded decimal, so it must be written as a fraction string instead
  REQUIRE_THROWS_WITH(Rational::from_double(0.1), ContainsSubstring("\"1/2\""));
  REQUIRE_THROWS(Rational::from_double(1.0 / 3.0));
  REQUIRE_THROWS(Rational::from_double(std::ldexp(1.0, -25)));
  REQUIRE_THROWS(Rational::from_double(1e300));
  REQUIRE_THROWS(Rational::from_double(std::numeric_limits<double>::infinity()));
  REQUIRE_THROWS(Rational::from_double(std::numeric_limits<double>::quiet_NaN()));
}
