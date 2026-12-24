#include <algorithm>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "data_dir.hpp"
#include "emit/cpp_kernel.hpp"
#include "emit/diffrg_flows.hpp"
#include "exceptions.hpp"
#include "export/json.hpp"
#include "export/wl.hpp"
#include "expr/ast.hpp"
#include "io.hpp"
#include "parse.hpp"
#include "rules/equation.hpp"
#include "source/text.hpp"
#include "theory/theory.hpp"
#include "trace/form_runner.hpp"
#include "trace/trace_kernel.hpp"

namespace
{
  constexpr std::string_view usage = "Usage: funkit <input file> [--only <name>,<name>,...]\n"
                                     "       funkit --print-basis <basis file>...\n"
                                     "       funkit --help | --version\n";

  constexpr std::string_view description =
      "\n"
      "Derives the functional equations of an input file (.toml or .json), such as flow equations. The results are\n"
      "printed, or written to the directories given in [output] and [flows].\n"
      "\n"
      "  --only         write only these kernels, and derive only the equations they need; the name of an equation\n"
      "                 stands for the kernels that need no other equation, unless a kernel has this name\n"
      "  --print-basis  print the elements of basis files, as parsed\n"
      "  --help         print this help\n"
      "  --version      print the version, the kernel backends of this build and the directory of the data files\n";

  void print_version()
  {
    std::cout << "funkit " << FUNKIT_VERSION << "\nkernel backends: form"
#ifdef FUNKIT_HAS_NUMTRACER
              << ", numtracer"
#endif
              << "\ndata files: " << FunKit::data_dir().generic_string() << '\n';
  }

  // The elements of each basis file as parsed, in Wolfram FullForm, one per line: <basis> TAB <number> TAB <element>
  void print_basis(const std::vector<std::string> &files)
  {
    for (const std::string &file : files) {
      const FunKit::Basis basis = FunKit::read_basis_file(file);
      for (std::size_t k = 0; k < basis.elements.size(); ++k)
        std::cout << basis.name << '\t' << k + 1 << '\t' << FunKit::full_form(basis.elements[k]) << '\n';
    }
  }

  void write_file(const std::filesystem::path &path, const std::string &text)
  {
    std::ofstream file(path);
    file << text;
    file.close();
    if (!file) throw std::runtime_error("Cannot write " + path.string() + ".");
  }

  // Writes a derived equation to the file `path`: its diagrams if it has contractions, else the equation in
  // superindices
  void write_result(const std::filesystem::path &path, const FunKit::Input &input, const FunKit::EquationResult &result,
                    bool json)
  {
    std::ostringstream file;
    if (result.spec->has_diagrams())
      file << (json ? FunKit::to_json(input.setup, result).dump(1) + "\n" : FunKit::to_wl(input.setup, result));
    else if (json)
      FunKit::print_json(input, result, file);
    else {
      FunKit::print(input.setup, result, file);
      file << '\n';
    }
    write_file(path, file.str());
  }

  // The fields that [truncation] takes from the rules. A forgotten rule leaves its diagrams out without an error
  void print_truncation_from_rules(const FunKit::Input &input)
  {
    if (input.truncation_from_rules.empty()) return;
    std::cout << "Truncation from the rules:\n";
    for (const FunKit::KeyT type : input.truncation_from_rules) {
      std::cout << "  " << input.setup.idx_to_type(type) << ": ";
      std::string separator;
      for (const std::vector<FunKit::FieldIdx> &fields : input.setup.theory->rules.contents(type)) {
        std::string names;
        for (const FunKit::FieldIdx field : fields)
          names += (names.empty() ? "" : ",") + input.setup.idx_to_field(field);
        std::cout << separator << '[' << names << ']';
        separator = ", ";
      }
      std::cout << '\n';
    }
    std::cout << std::flush;
  }

  // Warns about each contraction that gives minus the equation for the dressings (FunKit::ContractSpec::sign)
  void warn_about_signs(const FunKit::Input &input)
  {
    for (const FunKit::EquationSpec &equation : input.equations) {
      const auto legs = [&](const std::vector<FunKit::PosIdx> &positions) {
        std::string text;
        for (const FunKit::PosIdx position : positions)
          text += (text.empty() ? "" : ", ") + equation.leg_name(equation.legs[position].leg.second);
        return text;
      };
      for (const FunKit::ContractSpec &contract : equation.contracts) {
        if (contract.sign == 1) continue;
        std::string fields;
        for (const FunKit::PosIdx position : contract.vertex_legs)
          fields += (fields.empty() ? "" : ", ") + input.setup.idx_to_field(equation.legs[position].leg.first);
        std::cerr << "WARNING: equation '" << equation.name << "', contraction '" << contract.name
                  << "' gives minus the equation for the dressings. Placed on the legs " << legs(contract.legs)
                  << ", its basis makes the vertex legs (" << fields << ") stand for the legs "
                  << legs(contract.vertex_legs) << ", which reorders the Grassmann legs of the derivative order "
                  << legs(equation.derivative_order) << " oddly." << std::endl;
      }
    }
  }

  void make_directory(const std::filesystem::path &path)
  {
    std::error_code error;
    std::filesystem::create_directories(path, error);
    if (error) throw std::runtime_error("Cannot create " + path.string() + ": " + error.message() + ".");
  }

  // Writes a file unless it has this text already, so that a build that depends on it stays up to date
  void update_file(const std::filesystem::path &path, const std::string &text)
  {
    if (std::ifstream file(path, std::ios::binary); file) {
      std::ostringstream old;
      old << file.rdbuf();
      if (old.str() == text) return;
    }
    make_directory(path.parent_path());
    write_file(path, text);
  }

  // Writes the files of the DiFfRG library around the directories of the kernels. It has all kernels of the input that
  // are written, by this run or an earlier one
  void write_flows(const FunKit::Input &input)
  {
    if (!input.flows) return;
    const FunKit::FlowsSpec &flows = *input.flows;
    const std::filesystem::path directory = flows.dir;
    std::vector<const FunKit::KernelSpec *> kernels;
    for (const FunKit::KernelSpec &kernel : input.kernels)
      if (kernel.diffrg && std::filesystem::exists(directory / kernel.name / "kernel_impl.hh"))
        kernels.push_back(&kernel);
    if (kernels.empty()) return;
    for (const auto &[path, text] : write_flows_class(flows, kernels))
      update_file(directory / path, text);
    // The longest compilations first, so that a parallel build does not end with them
    std::ranges::stable_sort(kernels, std::ranges::greater(), [&](const FunKit::KernelSpec *kernel) {
      return std::filesystem::file_size(directory / kernel->name / "kernel_impl.hh");
    });
    update_file(directory / "CMakeLists.txt", write_flows_cmake(flows, kernels));
    std::cout << "flows " << flows.name << ": " << kernels.size() << " kernels, written to " << flows.dir << std::endl;
  }

  // Writes a kernel, as <name>.hh into the directory of [output] or, for DiFfRG, into <name> in that of [flows]. Prints
  // `name` and a summary.
  void write_kernel_files(const FunKit::Input &input, const std::map<FunKit::PosIdx, FunKit::EquationResult> &results,
                          const FunKit::KernelSpec &spec, const FunKit::FormRunner &form, const std::string &name)
  {
    const FunKit::TracedKernel kernel = FunKit::trace_kernel(input.setup, results, spec, form);
    std::size_t operations = 0; // additions and multiplications
    for (const FunKit::TraceResult &trace : kernel.traces)
      for (const FunKit::Operation &operation : trace.operations) {
        using enum FunKit::Operation::Kind;
        if (operation.kind == Add || operation.kind == Subtract || operation.kind == Multiply) operations += 1;
        if (operation.kind == MultiplyAdd) operations += 2;
      }
    std::filesystem::path path;
    if (spec.diffrg) {
      path = std::filesystem::path(input.flows.value().dir) / spec.name;
      const FunKit::DiffrgKernelCode code = write_diffrg_kernel(kernel, spec, *input.setup.theory, form);
      update_file(path / "kernel.hh", code.declaration);
      update_file(path / "kernel_impl.hh", code.implementation);
      for (const auto &[file, text] : write_diffrg_integrator(spec, code))
        update_file(path / file, text);
    } else {
      path = std::filesystem::path(input.output.value().dir) / (spec.name + ".hh");
      write_file(path, write_kernel(kernel, spec, *input.setup.theory, form));
    }
    const auto tables = std::ranges::count_if(kernel.tables, [](const auto &table) { return table.has_value(); });
    std::cout << name << ": " << kernel.outputs.size() << " outputs, " << kernel.traces.size() << " traces with "
              << operations << " operations, " << (tables > 0 ? std::to_string(tables) + " of them with a table, " : "")
              << "written to " << path.string() << std::endl;
  }

  // What a run computes
  struct Selection {
    std::set<FunKit::PosIdx> equations; // as positions in Input::equations
    std::set<std::string> kernels;
  };

  // The kernels with these names and the equations they need. The name of an equation stands for the equation and the
  // kernels that need no other one, unless a kernel has this name. Without names, everything is selected.
  Selection select(const FunKit::Input &input, const std::vector<std::string> &names)
  {
    Selection selection;
    const auto add_kernel = [&](const FunKit::KernelSpec &kernel) {
      selection.kernels.insert(kernel.name);
      for (const FunKit::PosIdx equation : kernel.equations())
        selection.equations.insert(equation);
    };
    const auto add_equation = [&](FunKit::PosIdx position) {
      selection.equations.insert(position);
      for (const FunKit::KernelSpec &kernel : input.kernels)
        if (kernel.equations() == std::vector{position}) add_kernel(kernel);
    };
    for (const std::string &name : names) {
      const auto kernel = std::ranges::find(input.kernels, name, &FunKit::KernelSpec::name);
      const auto equation = std::ranges::find(input.equations, name, &FunKit::EquationSpec::name);
      if (kernel != input.kernels.end())
        add_kernel(*kernel);
      else if (equation != input.equations.end())
        add_equation(static_cast<FunKit::PosIdx>(equation - input.equations.begin()));
      else
        throw FunKit::InputError("--only: there is no kernel or equation '" + name +
                                 "' (kernels: " + FunKit::join(input.kernels, ", ", &FunKit::KernelSpec::name) +
                                 "; equations: " + FunKit::join(input.equations, ", ", &FunKit::EquationSpec::name) +
                                 ").");
    }
    if (names.empty()) {
      for (FunKit::PosIdx position = 0; position < input.equations.size(); ++position)
        selection.equations.insert(position);
      for (const FunKit::KernelSpec &kernel : input.kernels)
        selection.kernels.insert(kernel.name);
    }
    return selection;
  }

  // Derives the selected equations of a file one after another. Prints a summary of each and writes its files or,
  // without [output] and contractions, prints the result as <name> = FEq[...]
  void run(const FunKit::Input &input, const Selection &selection)
  {
    const FunKit::Setup &setup = input.setup;
    if (input.options.verbosity > 0) {
      std::cout << "Input file: " << input.file << "\n";
      print(setup);
      std::cout << std::endl;
    }
    print_truncation_from_rules(input);
    warn_about_signs(input);

    if (input.output) make_directory(input.output->dir);
    std::map<FunKit::PosIdx, FunKit::EquationResult> results; // by position; those that a kernel still needs
    std::optional<FunKit::FormRunner> form;                   // started if a kernel needs it
    const auto write = [&](const FunKit::KernelSpec &kernel, const std::string &name) {
      if (!form) form.emplace(input.form);
      write_kernel_files(input, results, kernel, *form, name);
    };
    for (const FunKit::PosIdx position : selection.equations) {
      const FunKit::EquationSpec &equation = input.equations[position];
      const FunKit::EquationResult &result =
          results.emplace(position, FunKit::derive(setup, equation, input.options)).first->second;
      if (input.output || equation.has_diagrams()) std::cout << FunKit::summary(setup, result) << std::flush;
      if (input.output) {
        const std::filesystem::path directory = input.output->dir;
        if (input.output->wl) write_result(directory / (equation.name + ".wl"), input, result, false);
        if (input.output->json) write_result(directory / (equation.name + ".json"), input, result, true);
      } else if (!equation.has_diagrams()) {
        std::cout << equation.name << " = ";
        FunKit::print(setup, result);
        std::cout << std::endl;
      }

      bool needed = false; // by a kernel of several equations
      for (const FunKit::KernelSpec &kernel : input.kernels) {
        if (!selection.kernels.contains(kernel.name)) continue;
        const std::vector<FunKit::PosIdx> equations = kernel.equations();
        if (std::ranges::find(equations, position) == equations.end()) continue;
        if (equations.size() == 1)
          write(kernel, "  kernel " + kernel.name);
        else
          needed = true;
      }
      if (!needed) results.erase(position);
    }
    for (const FunKit::KernelSpec &kernel : input.kernels)
      if (const std::vector<FunKit::PosIdx> equations = kernel.equations();
          equations.size() > 1 && selection.kernels.contains(kernel.name)) {
        std::string names;
        for (const FunKit::PosIdx equation : equations)
          names += (names.empty() ? "" : ", ") + input.equations[equation].name;
        write(kernel, "Kernel " + kernel.name + " of the equations " + names);
      }
    write_flows(input);
  }
} // namespace

int main(int argc, char **argv)
{
  const std::vector<std::string> arguments(argv + 1, argv + argc);
  const std::string first = arguments.empty() ? "" : arguments.front();
  const bool basis_mode = first == "--print-basis";
  const bool information = first == "--help" || first == "--version";

  std::string mistake;
  std::vector<std::string> files, only;
  if (basis_mode) {
    files.assign(arguments.begin() + 1, arguments.end());
    if (files.empty()) mistake = "--print-basis needs at least one basis file.\n";
  } else if (!information)
    for (auto argument = arguments.begin(); argument != arguments.end() && mistake.empty(); ++argument) {
      if (*argument == "--only") {
        if (++argument == arguments.end() || argument->empty()) {
          mistake = "--only needs the names of kernels or equations.\n";
          break;
        }
        std::istringstream names(*argument);
        for (std::string name; std::getline(names, name, ',');)
          only.push_back(name);
      } else if (argument->starts_with("-"))
        mistake = "Unknown option '" + *argument + "'.\n";
      else
        files.push_back(*argument);
    }
  const bool wrong_count = information ? arguments.size() != 1 : !basis_mode && files.size() != 1;
  if (!mistake.empty() || wrong_count) {
    std::cerr << mistake << usage << std::flush;
    return 1;
  }
  std::ios_base::sync_with_stdio(false); // faster output

  try {
    if (first == "--help")
      std::cout << usage << description;
    else if (first == "--version")
      print_version();
    else if (basis_mode)
      print_basis(files);
    else {
      const FunKit::Input input = FunKit::read_input(files.front());
      run(input, select(input, only));
    }
    std::cout.flush();
    if (!std::cout) throw std::runtime_error("Cannot write to the standard output.");
  } catch (const FunKit::InputError &error) {
    std::cerr << (basis_mode || information ? "" : "Error in " + files.front() + ": ") << error.what() << std::endl;
    return 1;
  } catch (const std::exception &error) {
    std::cerr << error.what() << std::endl;
    return 1;
  }
  return 0;
}
