#include "emit/diffrg_flows.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <map>
#include <ranges>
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

    // A member of the integrator class that does the integrals
    struct IntegratorMember {
      std::string name;   // as DiFfRG expects it
      std::string prefix; // of its files
      std::string number; // the type of a result and of the differentiable arguments
    };

    // One for numbers, and if arguments are differentiable, two for numbers with their first derivative or the first
    // two
    std::vector<IntegratorMember> integrators(const KernelSpec &kernel)
    {
      std::vector<IntegratorMember> members{{"integrator", "CT", "double"}};
      if (std::ranges::any_of(kernel.arguments, &KernelArgument::differentiable)) {
        members.push_back({"integrator_AD", "AD", "autodiff::real"});
        members.push_back({"integrator_AD2", "AD2", "autodiff::Real<2, double>"});
      }
      return members;
    }

    // The files in src/ of a kernel, without their directory
    std::string get_source(const std::string &prefix) { return prefix + "_get.cc"; }
    std::string map_points_source(const std::string &prefix) { return prefix + "_map_points.cc"; }
    std::string map_source(std::size_t coordinates) { return "CT_map_" + std::to_string(coordinates + 1) + ".cc"; }
    std::vector<std::string> source_names(const KernelSpec &kernel)
    {
      const DiffrgSettings &settings = settings_of(kernel);
      std::vector<std::string> names{"constructor.cc"};
      for (const IntegratorMember &member : integrators(kernel)) {
        names.push_back(get_source(member.prefix));
        for (std::size_t i = 0; member.name == "integrator" && i < settings.coordinates.size(); ++i)
          names.push_back(map_source(i));
        if (settings.map_points) names.push_back(map_points_source(member.prefix));
      }
      return names;
    }

    // precompute() has all arguments but the differentiable ones
    std::vector<KernelArgument> arguments_of_precompute(const KernelSpec &kernel)
    {
      std::vector<KernelArgument> arguments = kernel.arguments;
      std::erase_if(arguments, &KernelArgument::differentiable);
      return arguments;
    }

    // The number of points in map_points()
    std::string dest_size(const DiffrgKernelCode &code)
    {
      return code.outputs.size() == 1 ? "dest.size()" : "dest[0].size()";
    }

    // The body of map_points(). The numbers among the arguments are PointArgs, and so `precomputed` values that depend
    // on them are computed per point, unless all points share these numbers. An argument has no '_' in its name, so it
    // cannot clash with the local variables.
    std::vector<std::string> map_points_body(const KernelSpec &kernel, const DiffrgKernelCode &code,
                                             const std::string &integrator)
    {
      const std::string size = dest_size(code);
      std::vector<std::string> body = grid_checks(kernel.arguments);
      std::string call = integrator + ".map_points(dest, " +
                         join(kernel.frame.external, "", [](const std::string &name) { return name + ", "; }) +
                         join(kernel.arguments, ", ", &KernelArgument::name);
      if (code.precomputed > 0) {
        const std::string count = std::to_string(code.precomputed);
        std::vector<std::string> conditions; // for the same values at all points
        const std::vector<KernelArgument> parameters = arguments_of_precompute(kernel);
        for (const KernelArgument &argument : parameters)
          if (is_number_type(argument.type)) {
            body.push_back(argument.name + ".check_size(" + size + ");");
            conditions.push_back("!" + argument.name + ".per_point()");
          }
        body.push_back("// Once if all points share the parameters, else for each point");
        body.push_back("const bool all_shared = " + (conditions.empty() ? "true" : join(conditions, " && ")) + ";");
        body.push_back("std::array<std::vector<double>, " + count + "> parameter_values;");
        body.push_back("for (std::size_t i_point = 0; i_point < (all_shared ? 1 : " + size + "); ++i_point) {");
        body.push_back("  const auto point_values = " + kernel.name + "_kernel<Regulator>::precompute(" +
                       join(parameters, ", ",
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
    // CMake code that sets the options of a kernel's sources, empty if there are none
    std::string compiler_options(const KernelSpec &kernel, const DiffrgKernelCode &code)
    {
      if (!code.long_products) return "";
      std::string sources;
      for (const std::string &name : source_names(kernel))
        sources += " ${CMAKE_CURRENT_LIST_DIR}/src/" + name;
      return "# Written by FunKit: options of the compiler for the kernel '" + kernel.name +
             "'.\n"
             "# By default, ptxas orders the operations of long products of matrices such that most results have to "
             "wait\n"
             "# in memory, which can make the kernel several times slower.\n"
             "if(Kokkos_ENABLE_CUDA)\n"
             "  set_source_files_properties(" +
             sources.substr(1) + "\n    PROPERTIES COMPILE_OPTIONS \"-Xptxas;-O1\")\nendif()\n";
    }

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
                      map_dest = several ? "const std::array<double *, " + count + "> &dest" : "double *dest";
    const std::vector<IntegratorMember> members = integrators(kernel);
    const auto get_dest = [&](const std::string &type) {
      return (several ? "DiFfRG::MultiValue<double, " + count + ">" : type) + " &dest";
    };
    const auto points_dest = [&](const std::string &type) {
      return several ? "const std::array<PointSpan<double>, " + count + "> &dest"
                     : "const PointSpan<" + type + "> dest";
    };

    std::string external, external_names; // each followed by a comma
    for (const std::string &name : kernel.frame.external) {
      external += "const double " + name + ", ";
      external_names += name + ", ";
    }
    // The parameters of get() or map(), where the differentiable ones have this type
    const auto parameters = [&](const std::string &type) {
      return join(kernel.arguments, ", ", [&](const KernelArgument &argument) {
        const std::string own = argument.differentiable ? type : argument.type;
        return "const " + own + (is_number_type(own) ? " " : " &") + argument.name;
      });
    };
    const std::string names = join(kernel.arguments, ", ", &KernelArgument::name);
    // Calls a function of the integrator, which starts like this, and passes the parameters
    const auto call = [&](const std::string &start) {
      std::vector<std::string> body = grid_checks(kernel.arguments);
      std::string further;
      if (code.precomputed > 0)
        body.push_back("const auto parameter_values = " + kernel.name + "_kernel<Regulator>::precompute(" +
                       join(arguments_of_precompute(kernel), ", ", &KernelArgument::name) + ");");
      for (std::size_t i = 0; i < code.precomputed; ++i)
        further += ", parameter_values[" + std::to_string(i) + "]";
      body.push_back(start + names + further + ");");
      return body;
    };
    const auto get = [&](const std::string &type) {
      return "get(" + get_dest(type) + ", " + external + parameters(type) + ")";
    };
    const auto map = [&](const std::string &coordinates) {
      return "map(" + map_dest + ", const " + coordinates + " &coordinates, " + parameters("double") + ")";
    };
    // The arguments of map_points() before the parameters, and all of it
    const auto points = [&](const std::string &type) {
      return points_dest(type) + ", " + join(kernel.frame.external, "", [](const std::string &name) {
               return "const PointArg<double> &" + name + ", ";
             });
    };
    const auto map_points = [&](const std::string &type) {
      return "map_points(" + points(type) +
             join(kernel.arguments, ", ",
                  [&](const KernelArgument &argument) {
                    const std::string own = argument.differentiable ? type : argument.type;
                    return "const " + (is_number_type(argument.type) ? "PointArg<" + own + ">" : own) + " &" +
                           argument.name;
                  }) +
             ")";
    };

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
    for (const IntegratorMember &member : members) {
      const std::string value = &member != &members.front() ? member.number
                                : several                   ? "DiFfRG::MultiValue<" + number + ", " + count + ">"
                                                            : number;
      if (&member == &members.front() + 1)
        header.add(4, "// These also give the first derivative, or the first two, with respect to " +
                          join(kernel.arguments | std::views::filter(&KernelArgument::differentiable), ", ",
                               &KernelArgument::name) +
                          ", as get() and map_points() of numbers with derivatives");
      header.add(4, settings.integrator + "<" + std::to_string(kernel.frame.momenta.at(0).components.size()) + ", " +
                        value + ", " + kernel.name + "_kernel<Regulator>, " + space + "> " + member.name + ";");
    }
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
    for (const IntegratorMember &member : members) {
      header.add(4, "void " + get(member.number) + ";");
      header.add(4, "template <typename... T>");
      header.add(4, "void get(" + get_dest(member.number) + ", " + external + "const device::tuple<T...> &parameters)");
      header.add(4, "{");
      header.add(6, "device::apply([&](const auto &...t) { get(dest, " + external_names + "t...); }, parameters);");
      header.add(4, "}");
    }
    header.add(0, "");
    if (settings.map_points) {
      header.add(4, "// The integral at " + dest_size(code) +
                        " points: a number is the same at all of them, a vector has one value per point");
      for (const IntegratorMember &member : members) {
        header.add(4, "void " + map_points(member.number) + ";");
        header.add(4, "template <typename... T>");
        header.add(4, "void map_points(" + points(member.number) + "const device::tuple<T...> &parameters)");
        header.add(4, "{");
        header.add(6, "device::apply([&](const auto &...t) { map_points(dest, " + external_names +
                          "t...); }, parameters);");
        header.add(4, "}");
      }
      header.add(0, "");
    }
    header.add(2, "private:");
    header.add(4, "DiFfRG::QuadratureProvider &quadrature_provider;");
    header.add(2, "};");
    header.add(0, "} // namespace DiFfRG");
    header.add(0, "using DiFfRG::" + class_name + ";");

    std::vector<SourceFile> files{{kernel.name + ".hh", header.text()}};
    files.push_back(source_file(
        kernel, "constructor.cc", "kernel.hh",
        scope + class_name + "(" + constructor_parameters + ") : " +
            join(members, "",
                 [](const IntegratorMember &member) { return member.name + "(quadrature_provider, config), "; }) +
            "quadrature_provider(quadrature_provider)",
        {}));
    for (const auto &[name, prefix, type] : members) {
      files.push_back(source_file(kernel, get_source(prefix), "kernel_impl.hh", "void " + scope + get(type),
                                  call(name + ".get(dest, " + external_names)));
      if (settings.map_points)
        files.push_back(source_file(kernel, map_points_source(prefix), "kernel_impl.hh",
                                    "void " + scope + map_points(type), map_points_body(kernel, code, name)));
    }
    for (std::size_t i = 0; i < settings.coordinates.size(); ++i)
      files.push_back(source_file(kernel, map_source(i), "kernel_impl.hh",
                                  space + " " + scope + map(settings.coordinates[i]),
                                  call("return integrator.map(dest, coordinates, ")));
    files.push_back({"options.cmake", compiler_options(kernel, code)});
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
    text += ")\ntarget_link_libraries(" + flows.name + " PUBLIC DiFfRG::DiFfRG)\n";
    for (const KernelSpec *kernel : kernels)
      text += "include(${CMAKE_CURRENT_SOURCE_DIR}/" + kernel->name + "/options.cmake OPTIONAL)\n";
    return text;
  }
} // namespace FunKit
