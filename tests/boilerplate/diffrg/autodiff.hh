#pragma once

// Stands in for the library autodiff in the tests: a number with its first N derivatives.

#include <array>
#include <cstddef>

namespace autodiff
{
  template <std::size_t N, typename T> class Real
  {
  public:
    Real() = default;
    Real(const T value) { derivatives_[0] = value; }
    // Derivative i; the number itself for 0
    T &operator[](std::size_t i) { return derivatives_[i]; }
    const T &operator[](std::size_t i) const { return derivatives_[i]; }

    friend Real operator+(Real a, const Real &b)
    {
      for (std::size_t i = 0; i <= N; ++i)
        a[i] += b[i];
      return a;
    }
    friend Real operator*(const Real &a, const Real &b)
    {
      Real product;
      for (std::size_t n = 0; n <= N; ++n)
        for (std::size_t i = 0; i <= n; ++i)
          product[n] += binomial(n, i) * a[i] * b[n - i];
      return product;
    }
    // From (a/b) b = a
    friend Real operator/(const Real &a, const Real &b)
    {
      Real quotient;
      for (std::size_t n = 0; n <= N; ++n) {
        T rest = a[n];
        for (std::size_t i = 0; i < n; ++i)
          rest -= binomial(n, i) * quotient[i] * b[n - i];
        quotient[n] = rest / b[0];
      }
      return quotient;
    }
    friend Real operator-(const Real &a) { return Real(T(-1)) * a; }
    friend Real operator-(const Real &a, const Real &b) { return a + -b; }

  private:
    std::array<T, N + 1> derivatives_{};

    static T binomial(std::size_t n, std::size_t i) { return i == 0 || i == n ? T(1) : T(n); } // for n < 4
  };
  using real = Real<1, double>;
} // namespace autodiff
