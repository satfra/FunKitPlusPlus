#pragma once

#include <algorithm>
#include <array>
#include <string>
#include <string_view>
#include <vector>

namespace FunKit
{
  /// @brief An argument of a kernel after the frame's variables: one of the names in `arguments`.
  struct KernelArgument {
    std::string name;             ///< a parameter or function from [symbols], a symbolic rank or dimension
    std::string type = {};        ///< its C++ type in DiFfRG; empty if none was given. A plain kernel does not use it.
    std::string shared_grid = {}; ///< the label of the grid it shares with others; empty if it is looked up on its own
    bool differentiable = false;  ///< whether DiFfRG can differentiate the integral with respect to it; then a double

    /// @brief Whether all entries agree.
    bool operator==(const KernelArgument &) const = default;
  };

  /// @brief The C++ types of arguments that are numbers.
  inline constexpr std::array<std::string_view, 5> number_types{"bool", "int", "unsigned", "float", "double"};

  /// @brief Whether a C++ type is one of the number_types.
  constexpr bool is_number_type(std::string_view type)
  {
    return std::ranges::find(number_types, type) != number_types.end();
  }

  /// @brief The C++ type that a kernel computes with.
  enum class NumberType { Double, Float };

  /// @brief How DiFfRG integrates a kernel over Frame::loop: the table `diffrg` of a kernel, with the settings it
  /// refers to.
  struct DiffrgSettings {
    /// @brief Where the integration runs.
    enum class Execution {
      Gpu,    ///< on the GPU
      Tbb,    ///< on the CPU, in TBB's threads
      Threads ///< on the CPU, in Kokkos' threads
    };
    std::string integrator; ///< the class template, e.g. "Integrator_p2_1ang"
    std::vector<std::string>
        coordinates; ///< the C++ types of coordinates to have a map() for; their points are Frame::external
    Execution execution = Execution::Gpu;   ///< where it runs
    NumberType number = NumberType::Double; ///< what it computes with
    std::string regulator;                  ///< the C++ type that has the regulator_functions
    bool map_points = false;                ///< whether to have a map_points(), for points that are on no grid

    /// @brief Whether all entries agree.
    bool operator==(const DiffrgSettings &) const = default;
  };

  /// @brief The library that the kernels with DiFfRG settings are written to: the [flows] table of the input.
  struct FlowsSpec {
    std::string name; ///< of the C++ class and the CMake library
    std::string dir;  ///< the directory, as a path from the working directory
  };
} // namespace FunKit
