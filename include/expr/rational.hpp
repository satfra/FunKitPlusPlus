#pragma once

#include <compare>
#include <concepts>
#include <cstdint>
#include <limits>
#include <numeric>
#include <ostream>
#include <string>
#include <string_view>

namespace FunKit
{
  /**
   * @brief An exact rational number num/den, always kept reduced with den > 0 (zero is 0/1).
   *
   * Both parts are int64. Arithmetic is carried out in 128 bits and reduced afterwards, so only a reduced
   * result that does not fit into int64 is an error: it throws std::runtime_error instead of wrapping
   * around. int64 min is never stored, so negation is always safe.
   */
  class Rational
  {
  public:
    /**
     * @brief The reduced fraction num/den. Integers convert implicitly, so `r * 2` and `r == 0` work.
     * @throws std::runtime_error if den is zero or the reduced fraction does not fit into int64.
     */
    Rational(std::int64_t num = 0, std::int64_t den = 1) { *this = make(num, den, "construction"); }
    /// Deleted: a float would be truncated to an integer silently. Use from_double instead.
    template <std::floating_point F> Rational(F) = delete;
    /// Deleted for the same reason as Rational(F).
    template <class A, class B>
      requires(std::floating_point<A> || std::floating_point<B>)
    Rational(A, B) = delete;

    /// @brief The numerator; it carries the sign.
    std::int64_t num() const { return num_; }
    /// @brief The denominator, always positive.
    std::int64_t den() const { return den_; }

    /// @brief Whether the value is 0.
    bool is_zero() const { return num_ == 0; }
    /// @brief Whether the denominator is 1.
    bool is_integer() const { return den_ == 1; }
    /// @brief The nearest double (rounded for denominators that are not powers of two).
    double to_double() const { return double(num_) / double(den_); }
    /// @brief "3" for integers, "-3/4" otherwise; also valid Wolfram Language.
    std::string to_string() const;

    /**
     * @brief Parse an integer ("-3") or a fraction ("-3/4").
     *
     * Only the numerator may carry a sign; whitespace around the numbers and the slash is ignored.
     * @throws std::runtime_error on malformed text, a zero denominator or overflow.
     */
    static Rational parse(std::string_view text);
    /**
     * @brief Exact conversion of a dyadic fraction with denominator at most 2^24 (0.5, -0.375, 3.0, ...).
     *
     * Every other double is the rounded value of some other number (0.1 is not 1/10), so it is rejected
     * rather than guessed at.
     * @throws std::runtime_error for such doubles, infinities, NaN and values beyond int64.
     */
    static Rational from_double(double value);

    /// @name Exact arithmetic; each operation throws std::runtime_error on overflow or division by zero.
    ///@{
    /// @brief -a
    friend Rational operator-(const Rational &a) { return Rational(Reduced{}, -a.num_, a.den_); }
    /// @brief a + b
    friend Rational operator+(const Rational &a, const Rational &b)
    {
      return make(wide(a.num_) * b.den_ + wide(b.num_) * a.den_, wide(a.den_) * b.den_, "addition");
    }
    /// @brief a - b
    friend Rational operator-(const Rational &a, const Rational &b)
    {
      return make(wide(a.num_) * b.den_ - wide(b.num_) * a.den_, wide(a.den_) * b.den_, "subtraction");
    }
    /// @brief a * b
    friend Rational operator*(const Rational &a, const Rational &b)
    {
      return make(wide(a.num_) * b.num_, wide(a.den_) * b.den_, "multiplication");
    }
    /// @brief a / b
    friend Rational operator/(const Rational &a, const Rational &b)
    {
      if (b.num_ == 0) division_by_zero();
      return make(wide(a.num_) * b.den_, wide(a.den_) * b.num_, "division");
    }

    /// @brief Replaces this number r by r + b.
    Rational &operator+=(const Rational &b) { return *this = *this + b; }
    /// @brief Replaces this number r by r - b.
    Rational &operator-=(const Rational &b) { return *this = *this - b; }
    /// @brief Replaces this number r by r * b.
    Rational &operator*=(const Rational &b) { return *this = *this * b; }
    /// @brief Replaces this number r by r / b.
    Rational &operator/=(const Rational &b) { return *this = *this / b; }
    ///@}

    /// @brief Exact equality; both sides are reduced, so this compares numerator and denominator.
    friend bool operator==(const Rational &a, const Rational &b) = default;
    /// @brief Exact comparison. Both cross products stay below 2^126, so they cannot overflow.
    friend std::strong_ordering operator<=>(const Rational &a, const Rational &b)
    {
      return wide(a.num_) * b.den_ <=> wide(b.num_) * a.den_;
    }

    /// @brief Prints to_string().
    friend std::ostream &operator<<(std::ostream &out, const Rational &r) { return out << r.to_string(); }

  private:
    __extension__ using Wide = __int128;
    static Wide wide(std::int64_t x) { return x; }

    // Takes num/den as they are: for values that are already reduced
    struct Reduced {
    };
    Rational(Reduced, std::int64_t num, std::int64_t den) : num_(num), den_(den) {}

    // Reduce num/den and check that the result fits; `operation` names the culprit in errors.
    // The common case of small values stays inline and in 64 bits.
    static Rational make(Wide num, Wide den, const char *operation)
    {
      constexpr Wide max = std::numeric_limits<std::int64_t>::max();
      if (den > 0 && num >= -max && num <= max && den <= max) {
        auto n = std::int64_t(num), d = std::int64_t(den);
        if (d == 1) return Rational(Reduced{}, n, 1);
        const auto divisor = std::int64_t(std::gcd(std::uint64_t(n < 0 ? -n : n), std::uint64_t(d)));
        if (divisor != 1) {
          n /= divisor;
          d /= divisor;
        }
        return Rational(Reduced{}, n, d);
      }
      return make_wide(num, den, operation);
    }
    static Rational make_wide(Wide num, Wide den, const char *operation);

    [[noreturn]] static void division_by_zero();

    std::int64_t num_ = 0, den_ = 1;
  };
} // namespace FunKit
