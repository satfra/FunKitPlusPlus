#include "emit/diffrg_flows.hpp"

#include <array>
#include <cstddef>
#include <map>
#include <string>
#include <vector>

#include "../text.hpp"
#include "cpp_code.hpp"
#include "exceptions.hpp"
#include "lines.hpp"

namespace FunKit
{
  namespace
  {
    const std::string constructor_parameters =
        "DiFfRG::QuadratureProvider &quadrature_provider, const DiFfRG::ConfigTree &config";

    const DiffrgSettings &settings_of(const KernelSpec &kernel)
    {
      if (!kernel.diffrg) loud_throw("The kernel '" + kernel.name + "' has no settings for DiFfRG.");
      return *kernel.diffrg;
    }

    std::string execution_space(const DiffrgSettings &settings)
    {
      switch (settings.execution) {
      case DiffrgSettings::Execution::Gpu:
        return "DiFfRG::GPU_exec";
      case DiffrgSettings::Execution::Tbb:
        return "DiFfRG::TBB_exec";
      case DiffrgSettings::Execution::Threads:
        return "DiFfRG::KokkosHost_exec";
      }
      loud_throw("Unknown execution.");
    }

    // For each shared grid, a check that its interpolators have the same coordinates: the kernel looks up all of them
    // at the position of one
    std::vector<std::string> grid_checks(const std::vector<KernelArgument> &arguments)
    {
      std::map<std::string, std::vector<std::string>> grids;
      for (const KernelArgument &argument : arguments)
        if (!argument.shared_grid.empty()) grids[argument.shared_grid].push_back(argument.name);
      std::vector<std::string> checks;
      for (const auto &[label, members] : grids)
        if (const std::string names = join(members, ", "); members.size() > 1)
          checks.push_back("check_shared_grid(\"" + names + "\", " + names + ");");
      return checks;
    }

    // The files in src/ of a kernel, without their directory
    std::vector<std::string> source_names(const KernelSpec &kernel)
    {
      std::vector<std::string> names{"constructor.cc", "CT_get.cc"};
      for (std::size_t i = 1; i <= settings_of(kernel).coordinates.size(); ++i)
        names.push_back("CT_map_" + std::to_string(i) + ".cc");
      if (settings_of(kernel).map_points) names.push_back("CT_map_points.cc");
      return names;
    }

    // The number of points in map_points()
    std::string dest_size(const DiffrgKernelCode &code)
    {
      return code.outputs.size() == 1 ? "dest.size()" : "dest[0].size()";
    }

    // The body of map_points(). The numbers among the arguments are PointArgs, and so `precomputed` values that depend
    // on them are computed per point, unless all points share these numbers. An argument has no '_' in its name, so it
    // cannot clash with the local variables.
    std::vector<std::string> map_points_body(const KernelSpec &kernel, const DiffrgKernelCode &code)
    {
      const std::string size = dest_size(code);
      std::vector<std::string> body = grid_checks(kernel.arguments);
      std::string call = "integrator.map_points(dest, " +
                         join(kernel.frame.external, "", [](const std::string &name) { return name + ", "; }) +
                         join(kernel.arguments, ", ", &KernelArgument::name);
      if (code.precomputed > 0) {
        const std::string count = std::to_string(code.precomputed);
        std::vector<std::string> conditions; // for the same values at all points
        for (const KernelArgument &argument : kernel.arguments)
          if (is_number_type(argument.type)) {
            body.push_back(argument.name + ".check_size(" + size + ");");
            conditions.push_back("!" + argument.name + ".per_point()");
          }
        body.push_back("// Once if all points share the parameters, else for each point");
        body.push_back("const bool all_shared = " + (conditions.empty() ? "true" : join(conditions, " && ")) + ";");
        body.push_back("std::array<std::vector<double>, " + count + "> parameter_values;");
        body.push_back("for (std::size_t i_point = 0; i_point < (all_shared ? 1 : " + size + "); ++i_point) {");
        body.push_back("  const auto point_values = " + kernel.name + "_kernel<Regulator>::precompute(" +
                       join(kernel.arguments, ", ",
                            [](const KernelArgument &argument) {
                              return argument.name + (is_number_type(argument.type) ? "[i_point]" : "");
                            }) +
                       ");");
        body.push_back("  for (std::size_t i_value = 0; i_value < " + count + "; ++i_value)");
        body.push_back("    parameter_values[i_value].push_back(point_values[i_value]);");
        body.push_back("}");
        body.push_back("const auto parameter_value = [&](const std::size_t i_value) {");
        body.push_back("  return all_shared ? PointArg<double>(parameter_values[i_value][0]) : "
                       "PointArg<double>(parameter_values[i_value]);");
        body.push_back("};");
        for (std::size_t j = 0; j < code.precomputed; ++j)
          call += ", parameter_value(" + std::to_string(j) + ")";
      }
      body.push_back(call + ");");
      return body;
    }

    // A file in src/: one function of the integrator, given up to its body, with these lines in it
    SourceFile source_file(const KernelSpec &kernel, const std::string &file, const std::string &kernel_header,
                           const std::string &head, const std::vector<std::string> &body)
    {
      Lines lines;
      lines.add(0, "// Written by FunKit.");
      lines.add(0, "#include \"../" + kernel_header + "\"");
      lines.add(0, "");
      lines.add(0, "#include \"../" + kernel.name + ".hh\"");
      lines.add(0, "");
      lines.add(0, "namespace DiFfRG");
      lines.add(0, "{");
      lines.add(2, head);
      lines.add(2, "{");
      for (const std::string &line : body)
        lines.add(4, line);
      lines.add(2, "}");
      lines.add(0, "} // namespace DiFfRG");
      return {"src/" + file, lines.text()};
    }
  } // namespace

  std::vector<SourceFile> write_diffrg_integrator(const KernelSpec &kernel, const DiffrgKernelCode &code)
  {
    const DiffrgSettings &settings = settings_of(kernel);
    const std::string class_name = kernel.name + "_integrator",
                      scope = class_name + "::", space = execution_space(settings);
    // With several outputs, there is one destination for each
    const bool several = code.outputs.size() > 1;
    const std::string count = std::to_string(code.outputs.size()), number = cpp_name(settings.number),
                      map_dest = several ? "const std::array<double *, " + count + "> &dest" : "double *dest",
                      get_dest =
                          (several ? "DiFfRG::MultiValue<double, " + count + "> &" : "double &") + std::string("dest"),
                      points_dest = several ? "const std::array<PointSpan<double>, " + count + "> &dest"
                                            : "const PointSpan<double> dest";

    std::string external, external_names; // each followed by a comma
    for (const std::string &name : kernel.frame.external) {
      external += "const double " + name + ", ";
      external_names += name + ", ";
    }
    const std::string parameters = join(kernel.arguments, ", ", [](const KernelArgument &argument) {
      return "const " + argument.type + (is_number_type(argument.type) ? " " : " &") + argument.name;
    });
    const std::string names = join(kernel.arguments, ", ", &KernelArgument::name);
    // Calls a function of the integrator, which starts like this, and passes the parameters
    const auto call = [&](const std::string &start) {
      std::vector<std::string> body = grid_checks(kernel.arguments);
      std::string further;
      if (code.precomputed > 0)
        body.push_back("const auto parameter_values = " + kernel.name + "_kernel<Regulator>::precompute(" + names +
                       ");");
      for (std::size_t i = 0; i < code.precomputed; ++i)
        further += ", parameter_values[" + std::to_string(i) + "]";
      body.push_back(start + names + further + ");");
      return body;
    };
    const std::string get = "get(" + get_dest + ", " + external + parameters + ")";
    const auto map = [&](const std::string &coordinates) {
      return "map(" + map_dest + ", const " + coordinates + " &coordinates, " + parameters + ")";
    };
    std::string points = points_dest + ", "; // the arguments of map_points() before the parameters
    for (const std::string &name : kernel.frame.external)
      points += "const PointArg<double> &" + name + ", ";
    const std::string map_points =
        "map_points(" + points +
        join(kernel.arguments, ", ",
             [](const KernelArgument &argument) {
               return "const " + (is_number_type(argument.type) ? "PointArg<" + argument.type + ">" : argument.type) +
                      " &" + argument.name;
             }) +
        ")";

    Lines header;
    header.add(0, "// Written by FunKit: the integrator of the kernel '" + kernel.name + "'.");
    header.add(0, "#pragma once");
    header.add(0, "");
    if (several) {
      header.add(0, "#include <array>");
      header.add(0, "");
      header.add(0, "#include \"DiFfRG/common/multi_value.hh\"");
    }
    header.add(0, "#include \"DiFfRG/physics/integration.hh\"");
    header.add(0, "#include \"DiFfRG/physics/interpolation.hh\"");
    header.add(0, "#include \"DiFfRG/physics/physics.hh\"");
    header.add(0, "");
    // The integrators look at the members of the kernel, so a forward declaration is not enough
    header.add(0, "#include \"kernel.hh\"");
    header.add(0, "");
    header.add(0, "namespace DiFfRG");
    header.add(0, "{");
    header.add(2, "class " + class_name);
    header.add(2, "{");
    header.add(2, "public:");
    header.add(4, "using Regulator = " + settings.regulator + ";");
    header.add(0, "");
    header.add(4, class_name + "(" + constructor_parameters + ");");
    header.add(0, "");
    header.add(4, settings.integrator + "<" + std::to_string(kernel.frame.momenta.at(0).components.size()) + ", " +
                      (several ? "DiFfRG::MultiValue<" + number + ", " + count + ">" : number) + ", " + kernel.name +
                      "_kernel<Regulator>, " + space + "> integrator;");
    header.add(0, "");
    if (several) {
      header.add(4, "// Results, one dest for each: " + join(code.outputs, ", "));
      header.add(0, "");
    }
    if (!settings.coordinates.empty()) {
      header.add(4, "// The integral at each point of the coordinates");
      for (const std::string &coordinates : settings.coordinates)
        header.add(4, space + " " + map(coordinates) + ";");
      header.add(4, "template <typename Coordinates, typename... T>");
      header.add(4, space + " map(" + map_dest +
                        ", const Coordinates &coordinates, const device::tuple<T...> &parameters)");
      header.add(4, "{");
      header.add(6, "return device::apply([&](const auto &...t) { return map(dest, coordinates, t...); }, "
                    "parameters);");
      header.add(4, "}");
      header.add(0, "");
    }
    header.add(4, "// The integral at one point");
    header.add(4, "void " + get + ";");
    header.add(4, "template <typename... T>");
    header.add(4, "void get(" + get_dest + ", " + external + "const device::tuple<T...> &parameters)");
    header.add(4, "{");
    header.add(6, "device::apply([&](const auto &...t) { get(dest, " + external_names + "t...); }, parameters);");
    header.add(4, "}");
    header.add(0, "");
    if (settings.map_points) {
      header.add(4, "// The integral at " + dest_size(code) +
                        " points: a number is the same at all of them, a vector has one value per point");
      header.add(4, "void " + map_points + ";");
      header.add(4, "template <typename... T>");
      header.add(4, "void map_points(" + points + "const device::tuple<T...> &parameters)");
      header.add(4, "{");
      header.add(6,
                 "device::apply([&](const auto &...t) { map_points(dest, " + external_names + "t...); }, parameters);");
      header.add(4, "}");
      header.add(0, "");
    }
    header.add(2, "private:");
    header.add(4, "DiFfRG::QuadratureProvider &quadrature_provider;");
    header.add(2, "};");
    header.add(0, "} // namespace DiFfRG");
    header.add(0, "using DiFfRG::" + class_name + ";");

    const std::vector<std::string> sources = source_names(kernel);
    std::vector<SourceFile> files{{kernel.name + ".hh", header.text()}};
    files.push_back(source_file(kernel, sources[0], "kernel.hh",
                                scope + class_name + "(" + constructor_parameters +
                                    ") : integrator(quadrature_provider, config), "
                                    "quadrature_provider(quadrature_provider)",
                                {}));
    files.push_back(source_file(kernel, sources[1], "kernel_impl.hh", "void " + scope + get,
                                call("integrator.get(dest, " + external_names)));
    for (std::size_t i = 0; i < settings.coordinates.size(); ++i)
      files.push_back(source_file(kernel, sources[2 + i], "kernel_impl.hh",
                                  space + " " + scope + map(settings.coordinates[i]),
                                  call("return integrator.map(dest, coordinates, ")));
    if (settings.map_points)
      files.push_back(source_file(kernel, sources.back(), "kernel_impl.hh", "void " + scope + map_points,
                                  map_points_body(kernel, code)));
    return files;
  }

  std::vector<SourceFile> write_flows_class(const FlowsSpec &flows, std::span<const KernelSpec *const> kernels)
  {
    // The setters, each with its argument
    constexpr std::array<std::array<const char *, 2>, 5> setters{
        {{"k", "k"}, {"T", "T"}, {"typical_E", "E"}, {"light_E", "E"}, {"x_extent", "x_extent"}}};

    Lines header;
    header.add(0, "// Written by FunKit: the flows '" + flows.name + "'.");
    header.add(0, "#pragma once");
    header.add(0, "");
    header.add(0, "#include \"DiFfRG/common/utils.hh\"");
    header.add(0, "#include \"DiFfRG/physics/integration.hh\"");
    header.add(0, "");
    for (const KernelSpec *kernel : kernels)
      header.add(0, "#include \"" + kernel->name + "/" + kernel->name + ".hh\"");
    header.add(0, "");
    header.add(0, "class " + flows.name);
    header.add(0, "{");
    header.add(0, "public:");
    header.add(2, flows.name + "(const DiFfRG::ConfigTree &config);");
    header.add(0, "");
    header.add(2, "// For all integrators that use it");
    for (const auto &[what, argument] : setters)
      header.add(2, std::string("void set_") + what + "(const double " + argument + ");");
    header.add(0, "");
    header.add(2, "DiFfRG::QuadratureProvider quadrature_provider;");
    header.add(0, "");
    for (const KernelSpec *kernel : kernels)
      header.add(2, kernel->name + "_integrator " + kernel->name + ";");
    header.add(0, "};");

    Lines source;
    source.add(0, "// Written by FunKit.");
    source.add(0, "#include \"flows.hh\"");
    source.add(0, "");
    std::string members = "quadrature_provider(config)";
    for (const KernelSpec *kernel : kernels)
      members += ", " + kernel->name + "(quadrature_provider, config)";
    source.add(0, flows.name + "::" + flows.name + "(const DiFfRG::ConfigTree &config) : " + members);
    source.add(0, "{");
    source.add(0, "}");
    for (const auto &[what, argument] : setters) {
      source.add(0, "");
      source.add(0, "void " + flows.name + "::set_" + what + "(const double " + argument + ")");
      source.add(0, "{");
      for (const KernelSpec *kernel : kernels)
        source.add(2, std::string("DiFfRG::all_set_") + what + "(" + kernel->name + ", " + argument + ");");
      source.add(0, "}");
    }
    return {{"flows.hh", header.text()}, {"flows.cc", source.text()}};
  }

  std::string write_flows_cmake(const FlowsSpec &flows, std::span<const KernelSpec *const> kernels)
  {
    std::string text = "# Written by FunKit: the flows '" + flows.name + "'.\nadd_library(" + flows.name +
                       " STATIC\n    ${CMAKE_CURRENT_SOURCE_DIR}/flows.cc";
    for (const KernelSpec *kernel : kernels)
      for (const std::string &name : source_names(*kernel))
        text += "\n    ${CMAKE_CURRENT_SOURCE_DIR}/" + kernel->name + "/src/" + name;
    return text + ")\ntarget_link_libraries(" + flows.name + " PUBLIC DiFfRG::DiFfRG)\n";
  }
} // namespace FunKit
