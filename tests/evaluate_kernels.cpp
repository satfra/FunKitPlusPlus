// Prints the values of all kernels of an input file at given points, for scripts/validate_cpp_flow.m:
//
//   evaluate_kernels <input> <points.json> <directory for FORM>
//
// The points are a list of { "symbols": { "Nc": 3 }, "functions": { "ZA": [a, b] }, "momenta": { "p": [..] } }, where
// [a, b] is the function a + b/(1 + x) of its first argument x. The output is, per point,
// { "<equation>": { "<output>": [real part, imaginary part] } } with the outputs of all kernels of the equation. For
// a kernel of several equations, its own name takes the place of the equation's.

#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include "nlohmann/json.hpp"

#include "exceptions.hpp"
#include "funkit.hpp"
#include "trace/trace_kernel.hpp"

int main(int argc, char **argv)
{
  if (argc != 4) {
    std::cerr << "Usage: " << argv[0] << " <input> <points.json> <directory for FORM>\n";
    return 1;
  }
  try {
    const FunKit::Input input = FunKit::read_input(argv[1]);
    std::ifstream file(argv[2]);
    std::vector<FunKit::EvaluationPoint> points;
    for (const nlohmann::json &entry : nlohmann::json::parse(file)) {
      FunKit::EvaluationPoint &point = points.emplace_back();
      for (const auto &[name, value] : entry.at("symbols").items())
        point.symbols[name] = value.get<double>();
      for (const auto &[name, value] : entry.at("functions").items())
        point.functions[name] = [a = value.at(0).get<double>(), b = value.at(1).get<double>()](
                                    std::span<const double> x) { return a + b / (1 + x[0]); };
      for (const auto &[name, value] : entry.at("momenta").items())
        point.momenta[name] = value.get<std::vector<double>>();
    }

    FunKit::FormOptions options = input.form;
    options.directory = argv[3];
    const FunKit::FormRunner form(options);
    nlohmann::json results = nlohmann::json::array();
    results.get_ref<nlohmann::json::array_t &>().resize(points.size(), nlohmann::json::object());
    std::map<FunKit::PosIdx, FunKit::EquationResult> derived;
    for (const FunKit::KernelSpec &spec : input.kernels) {
      const std::vector<FunKit::PosIdx> equations = spec.equations();
      for (const FunKit::PosIdx equation : equations)
        if (!derived.contains(equation))
          derived.emplace(equation, FunKit::derive(input.setup, input.equations[equation], input.options));
      const FunKit::TracedKernel kernel = trace_kernel(input.setup, derived, spec, form);
      const std::string &name = equations.size() == 1 ? input.equations[equations[0]].name : spec.name;
      for (std::size_t n = 0; n < points.size(); ++n) {
        const auto values = evaluate(kernel, points[n]);
        for (std::size_t i = 0; i < values.size(); ++i)
          results[n][name][kernel.outputs[i].name] = {values[i].real(), values[i].imag()};
      }
    }
    std::cout << results.dump(1) << "\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << "\n";
    return 1;
  }
  return 0;
}
