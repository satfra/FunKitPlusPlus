#pragma once

// Stands in for DiFfRG in the tests: what a kernel uses of it, on the CPU.

#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <stdexcept>

#define KOKKOS_FUNCTION
#define KOKKOS_INLINE_FUNCTION inline

namespace Kokkos
{
  using std::cbrt;
} // namespace Kokkos

namespace DiFfRG
{
  namespace compute
  {
    using std::abs, std::cos, std::exp, std::log, std::pow, std::sin, std::sqrt, std::tan;
  }

  namespace device
  {
    using std::array;
  }

  // What a kernel gets for a TestInterpolator: only numbers of the kernel's type fit. The position on the grid is x.
  template <typename Number> struct TestHandle {
    Number number;
    template <std::same_as<Number>... X> std::array<Number, sizeof...(X)> index(X... x) const { return {x...}; }
    template <std::size_t n> Number at(const std::array<Number, n> &values) const
    {
      Number value = number;
      for (std::size_t i = 0; i < n; ++i)
        value += i == 0 ? 1 / (1 + values[i] * values[i]) : values[i] / 3;
      return value;
    }
    template <std::same_as<Number>... X> Number operator()(X... x) const { return at(index(x...)); }
  };
  // number + 1/(1 + x^2) + y/3 + ..., on one of several grids
  struct TestInterpolator {
    double number;
    int grid = 0;
    template <std::same_as<double>... X> double operator()(X... x) const { return TestHandle<double>{number}(x...); }
  };

  template <typename... T> void check_shared_grid(const char *names, const TestInterpolator &first, const T &...rest)
  {
    if (((rest.grid != first.grid) || ...)) throw std::runtime_error(names);
  }

  // Trusts that the point differs only in this coordinate
  template <std::size_t axis, typename Interpolator, typename Index, typename... X>
  Index index_moved_along(const Interpolator &f, Index index, const X &...x)
  {
    index[axis] = f.index(x...)[axis];
    return index;
  }

  template <typename T, typename Number> struct HandleOf {
    using type = T;
  };
  template <typename Number> struct HandleOf<TestInterpolator, Number> {
    using type = TestHandle<Number>;
  };
  template <typename T, typename Number> using kernel_handle_t = typename HandleOf<T, Number>::type;
} // namespace DiFfRG
