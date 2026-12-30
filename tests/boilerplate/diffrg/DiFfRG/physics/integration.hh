#pragma once

// Stands in for DiFfRG in the tests, see interpolation.hh: an "integral" is the kernel at one point, L = k and
// cosL = 0.3.

#include <array>
#include <cstddef>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <vector>

#include "../../autodiff.hh"
#include "../common/multi_value.hh"
#include "../common/utils.hh"
#include "interpolation.hh"

namespace DiFfRG
{
  namespace device
  {
    template <typename... T> using tuple = std::tuple<T...>;
    using std::apply;
  } // namespace device

  struct QuadratureProvider {
    explicit QuadratureProvider(const ConfigTree &) {}
  };
  struct GPU_exec {};
  struct TBB_exec {};
  struct KokkosHost_exec {};

  struct TestCoordinates {
    double forward(int i) const { return 0.5 + i; }
  };
  struct OtherCoordinates {
    double forward(int i) const { return 0.25 * i; }
  };

  // Numbers of the caller
  template <typename T> class PointSpan
  {
  public:
    PointSpan(std::vector<T> &values) : data_(values.data()), size_(values.size()) {}
    T &operator[](std::size_t i) const { return data_[i]; }
    std::size_t size() const { return size_; }

  private:
    T *data_;
    std::size_t size_;
  };

  // One value for all points, or one per point
  template <typename T> class PointArg
  {
  public:
    PointArg(const T &value) : value_(value) {}
    PointArg(const std::vector<T> &values) : values_(values.data()), size_(values.size()) {}
    bool per_point() const { return values_ != nullptr; }
    const T &operator[](std::size_t i) const { return per_point() ? values_[i] : value_; }
    void check_size(std::size_t n) const
    {
      if (per_point() && size_ != n) throw std::runtime_error("sizes differ");
    }

  private:
    const T *values_ = nullptr;
    std::size_t size_ = 0;
    T value_{};
  };
  template <typename T> const T &at_point(const T &shared, std::size_t) { return shared; }
  template <typename T> const T &at_point(const PointArg<T> &x, std::size_t i) { return x[i]; }

  template <typename Number> TestHandle<Number> to_handle(const TestInterpolator &x) { return {Number(x.number)}; }
  template <typename Number> Number to_handle(const double x) { return Number(x); }
  template <typename Number, std::size_t N> const auto &to_handle(const autodiff::Real<N, double> &x) { return x; }

  // The number that a type with derivatives is made of
  template <typename T> struct NumberIn {
    using type = T;
  };
  template <std::size_t N, typename T> struct NumberIn<autodiff::Real<N, T>> {
    using type = T;
  };

  template <int dimension, typename Value, typename Kernel, typename Execution> struct Integrator_p2_1ang {
    static_assert(dimension == 4);
    using Number = typename NumberIn<Value>::type;
    using Result = std::conditional_t<std::is_same_v<Value, float>, double, Value>;
    double k = 1;
    Integrator_p2_1ang(QuadratureProvider &, const ConfigTree &) {}

    template <typename... T> void get(Result &dest, const T &...t) const
    {
      dest = Result(Kernel::kernel(Number(k), Number(0.3), to_handle<Number>(t)...) +
                    Kernel::constant(to_handle<Number>(t)...));
    }
    template <typename Coordinates, typename... T>
    Execution map(double *dest, const Coordinates &coordinates, const T &...t) const
    {
      for (int i = 0; i < 3; ++i)
        get(dest[i], coordinates.forward(i), t...);
      return {};
    }
    template <typename... T> void map_points(const PointSpan<Result> dest, const T &...t) const
    {
      for (std::size_t i = 0; i < dest.size(); ++i)
        get(dest[i], at_point(t, i)...);
    }
  };

  // For a kernel with several results, one destination for each
  template <int dimension, typename Number, std::size_t N, typename Kernel, typename Execution>
  struct Integrator_p2_1ang<dimension, MultiValue<Number, N>, Kernel, Execution> {
    static_assert(dimension == 4);
    double k = 1;
    Integrator_p2_1ang(QuadratureProvider &, const ConfigTree &) {}

    template <typename... T> void get(MultiValue<double, N> &dest, const T &...t) const
    {
      const MultiValue<Number, N> value = Kernel::kernel(Number(k), Number(0.3), to_handle<Number>(t)...),
                                  constant = Kernel::constant(to_handle<Number>(t)...);
      for (std::size_t j = 0; j < N; ++j)
        dest[j] = double(value[j] + constant[j]);
    }
    template <typename Coordinates, typename... T>
    Execution map(const std::array<double *, N> &dest, const Coordinates &coordinates, const T &...t) const
    {
      MultiValue<double, N> value;
      for (int i = 0; i < 3; ++i) {
        get(value, coordinates.forward(i), t...);
        for (std::size_t j = 0; j < N; ++j)
          dest[j][i] = value[j];
      }
      return {};
    }
    template <typename... T> void map_points(const std::array<PointSpan<double>, N> &dest, const T &...t) const
    {
      MultiValue<double, N> value;
      for (std::size_t i = 0; i < dest[0].size(); ++i) {
        get(value, at_point(t, i)...);
        for (std::size_t j = 0; j < N; ++j)
          dest[j][i] = value[j];
      }
    }
  };

  template <typename Flow> void all_set_k(Flow &flow, const double k)
  {
    flow.integrator.k = k;
    if constexpr (requires { flow.integrator_AD; }) flow.integrator_AD.k = flow.integrator_AD2.k = k;
  }
  template <typename Flow> void all_set_T(Flow &, const double) {}
  template <typename Flow> void all_set_typical_E(Flow &, const double) {}
  template <typename Flow> void all_set_light_E(Flow &, const double) {}
  template <typename Flow> void all_set_x_extent(Flow &, const double) {}
} // namespace DiFfRG
