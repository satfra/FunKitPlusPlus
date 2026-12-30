#pragma once

#include <cstddef>
#include <span>
#include <string>
#include <vector>

#include "emit/cpp_kernel.hpp"
#include "emit/diffrg_settings.hpp"
#include "rules/equation.hpp"

namespace FunKit
{
  /// @brief A file of the DiFfRG library.
  struct SourceFile {
    std::string path; ///< relative to the directory that the function returning it writes for
    std::string text; ///< its contents
  };

  /**
   * @brief The class \<name\>_integrator of a kernel, with a map() for each of DiffrgSettings::coordinates, get(), and
   * map_points() if DiffrgSettings::map_points is set.
   *
   * The names and signatures are those of DiFfRG's MakeKernel: map(dest, coordinates, arguments...), get(dest,
   * external..., arguments...) and map_points(dest, external..., arguments...), each also with the arguments as one
   * tuple. In map_points(), each external variable and each argument that is a number may have one value for all
   * points or one per point. Results are doubles, whatever the kernel computes with. If the kernel has several outputs,
   * dest is an array with one destination for each, and in get() a DiFfRG::MultiValue.
   * @param kernel a kernel with settings for DiFfRG
   * @param code its code, from write_diffrg_kernel()
   * @return \<name\>.hh, src/ *.cc, and options.cmake with the compiler options of these sources, which is empty if
   * they need none. The paths are relative to the directory of the kernel, which has the files of
   * write_diffrg_kernel() too
   */
  std::vector<SourceFile> write_diffrg_integrator(const KernelSpec &kernel, const DiffrgKernelCode &code);

  /**
   * @brief The class FlowsSpec::name, whose members are the integrators of the kernels, each with the name of its
   * kernel.
   * @param flows the library
   * @param kernels the kernels, in the order of the members
   * @return flows.hh and flows.cc, relative to FlowsSpec::dir, in which each kernel has the directory \<name\>
   */
  std::vector<SourceFile> write_flows_class(const FlowsSpec &flows, std::span<const KernelSpec *const> kernels);

  /**
   * @brief The CMakeLists.txt in FlowsSpec::dir, which adds the static library FlowsSpec::name.
   * @param flows the library
   * @param kernels the kernels, in the order to compile them in
   */
  std::string write_flows_cmake(const FlowsSpec &flows, std::span<const KernelSpec *const> kernels);
} // namespace FunKit
