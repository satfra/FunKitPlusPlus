#include "expr/rational.hpp"
#include "exceptions.hpp"

#include <cctype>
#include <cmath>
#include <format>
#include <limits>
#include <numeric>

namespace FunKit
{
  namespace
  {
    __extension__ typedef unsigned __int128 UWide;

    UWide gcd(UWide a, UWide b)
    {
      // Coefficients are almost always small: avoid the slow 128-bit division then
      if (a <= std::numeric_limits<std::uint64_t>::max() && b <= std::numeric_limits<std::uint64_t>::max())
        return std::gcd(std::uint64_t(a), std::uint64_t(b));
      while (b != 0) {
        const UWide rest = a % b;
        a = b;
        b = rest;
      }
      return a;
    }
  } // namespace

  Rational Rational::make_wide(Wide num, Wide den, const char *operation)
  {
    if (den == 0) throw InputError(std::string("Rational ") + operation + " with a zero denominator.");
    // Both parts are at most products of two int64, so negating them is safe
    if (den < 0) {
      num = -num;
      den = -den;
    }
    const Wide divisor = Wide(gcd(UWide(num < 0 ? -num : num), UWide(den)));
    num /= divisor;
    den /= divisor;

    constexpr Wide max = std::numeric_limits<std::int64_t>::max();
    if (num > max || num < -max || den > max)
      throw InputError(std::string("Rational overflow in ") + operation + ": the result does not fit into 64 bits.");
    return Rational(Reduced{}, std::int64_t(num), std::int64_t(den));
  }

  void Rational::division_by_zero() { throw InputError("Rational division by zero."); }

  std::string Rational::to_string() const
  {
    if (den_ == 1) return std::to_string(num_);
    return std::to_string(num_) + "/" + std::to_string(den_);
  }

  Rational Rational::parse(std::string_view text)
  {
    const auto invalid = [&]() {
      throw InputError("'" + std::string(text) +
                       "' is not a rational number (expected an integer or a fraction such as -3/4).");
    };
    std::size_t pos = 0;
    const auto skip_space = [&]() {
      while (pos < text.size() && std::isspace(static_cast<unsigned char>(text[pos])))
        ++pos;
    };
    // Digits are accumulated in 128 bits and capped well below its limit; make() reports the overflow
    const auto digits = [&]() {
      const std::size_t start = pos;
      Wide value = 0;
      constexpr Wide cap = Wide(std::numeric_limits<std::uint64_t>::max()) * 16;
      for (; pos < text.size() && std::isdigit(static_cast<unsigned char>(text[pos])); ++pos)
        value = std::min(cap, value * 10 + (text[pos] - '0'));
      if (pos == start) invalid();
      return value;
    };

    skip_space();
    Wide sign = 1;
    if (pos < text.size() && (text[pos] == '+' || text[pos] == '-')) sign = text[pos++] == '-' ? -1 : 1;
    const Wide num = sign * digits();
    Wide den = 1;
    skip_space();
    if (pos < text.size() && text[pos] == '/') {
      ++pos;
      skip_space();
      den = digits();
      skip_space();
    }
    if (pos != text.size()) invalid();
    return make(num, den, "parsing");
  }

  Rational Rational::from_double(double value)
  {
    const auto reject = [&]() {
      throw InputError("The floating-point number " + std::format("{}", value) +
                       " is not an exact fraction with a small denominator; write its exact value as a string such as "
                       "\"1/2\".");
    };
    if (!std::isfinite(value)) reject();
    if (value == 0) return Rational();

    // value = mantissa * 2^exponent with an integer mantissa of at most 53 bits
    int exponent = 0;
    std::int64_t mantissa = std::int64_t(std::ldexp(std::frexp(value, &exponent), 53));
    exponent -= 53;
    while (mantissa % 2 == 0 && exponent < 0) {
      mantissa /= 2;
      ++exponent;
    }
    if (exponent >= 0) {
      if (exponent > 64) reject();
      return make(Wide(mantissa) << exponent, 1, "conversion");
    }
    if (exponent < -24) reject();
    return Rational(Reduced{}, mantissa, std::int64_t(1) << -exponent);
  }
} // namespace FunKit
