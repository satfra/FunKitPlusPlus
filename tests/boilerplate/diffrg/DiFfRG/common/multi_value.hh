#pragma once

// Stands in for DiFfRG in the tests, see physics/interpolation.hh.

#include <cstddef>

namespace DiFfRG
{
  // N results of a kernel
  template <typename T, std::size_t N> struct MultiValue {
    T v[N];
    MultiValue() : v{} {}
    template <typename... U>
      requires(sizeof...(U) == N && N > 1)
    explicit MultiValue(const U &...u) : v{static_cast<T>(u)...}
    {
    }
    T &operator[](std::size_t i) { return v[i]; }
    const T &operator[](std::size_t i) const { return v[i]; }
  };
} // namespace DiFfRG
