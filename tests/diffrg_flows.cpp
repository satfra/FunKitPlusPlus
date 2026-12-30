#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <system_error>
#include <unistd.h>
#include <utility>
#include <vector>

#include "compiled.hpp"
#include "emit/cpp_kernel.hpp"
#include "emit/diffrg_flows.hpp"
#include "expr/parser.hpp"
#include "form.hpp"
#include "funkit.hpp"
#include "theory/elaborate.hpp"
#include "write_tmp.hpp"

using Catch::Matchers::ContainsSubstring;
using Catch::Matchers::EndsWith;
namespace fs = std::filesystem;

namespace
{
  // Two kernels, ZA[L] P + ZA[k] and ZA[P] cosL L; the second is in float on the CPU. The first has a map_points().
  struct Fixture {
    FunKit::Setup setup = std::get<0>(FunKit::parse(write_tmp("funkit_diffrg_flows_test.toml", R"toml(
equation = [ { name = "E", terms = [ ] } ]
[symbols]
parameters = ["k"]
functions = ["ZA[p]"]
[frame.prop]
loop = ["L", "cosL"]
external = ["P"]
[frame.prop.momenta]
p  = ["P", "0", "0", "0"]
)toml")));
    const FunKit::Theory &theory = *setup.theory;
    const FunKit::FlowsSpec flows{"TestFlows", "flows"};
    FunKit::KernelSpec first{.name = "first",
                             .contracts = {},
                             .backend = FunKit::TraceBackend::Form,
                             .frame = *theory.find_frame("prop"),
                             .values = {},
                             .arguments = {{"k", "double"}, {"ZA", "TestInterpolator"}},
                             .diffrg = FunKit::DiffrgSettings{.integrator = "Integrator_p2_1ang",
                                                              .coordinates = {"TestCoordinates", "OtherCoordinates"},
                                                              .regulator = "TestRegulator",
                                                              .map_points = true}};
    FunKit::KernelSpec second = first;

    Fixture()
    {
      second.name = "second";
      second.diffrg->number = FunKit::NumberType::Float;
      second.diffrg->execution = FunKit::DiffrgSettings::Execution::Tbb;
      second.diffrg->coordinates = {};
      second.diffrg->map_points = false;
    }

    // The code of a kernel with these results
    FunKit::DiffrgKernelCode kernel(const FunKit::KernelSpec &spec, const std::vector<std::string> &results) const
    {
      FunKit::Theory extended = theory;
      FunKit::TracedKernel kernel{theory.pool, {}, {}, {}};
      for (const char *variable : {"L", "cosL", "P"})
        extended.symbols.add_value(variable, kernel.scalars.symbol(variable), "the test");
      kernel.traces = {{{1.}, {{FunKit::Operation::Kind::Constant, 0}}, 0, {}}};
      for (const std::string &text : results)
        kernel.outputs.push_back(
            {text, {{FunKit::Elaborator(extended, {{"p"}}, kernel.scalars).scalar(FunKit::parse_expr(text)), 0}}});
      return write_diffrg_kernel(kernel, spec, theory, form());
    }
  };

  void write(const fs::path &path, const std::string &text)
  {
    fs::create_directories(path.parent_path());
    std::ofstream(path) << text;
  }

  // The files of the kernels in a directory of their own while this lives
  struct Library {
    fs::path directory = fs::temp_directory_path() / ("funkit_diffrg_flows_" + std::to_string(getpid()));
    std::string includes;                 // of all source files
    std::vector<std::size_t> precomputed; // per kernel

    Library(const Fixture &f,
            const std::vector<std::pair<const FunKit::KernelSpec *, FunKit::DiffrgKernelCode>> &kernels)
    {
      std::vector<const FunKit::KernelSpec *> specs;
      for (const auto &[spec, code] : kernels) {
        specs.push_back(spec);
        precomputed.push_back(code.precomputed);
        add(directory / spec->name / "kernel.hh", code.declaration);
        add(directory / spec->name / "kernel_impl.hh", code.implementation);
        for (const auto &[path, file] : write_diffrg_integrator(*spec, code))
          add(directory / spec->name / path, file);
      }
      for (const auto &[path, file] : write_flows_class(f.flows, specs))
        add(directory / path, file);
    }
    ~Library()
    {
      std::error_code ignored;
      fs::remove_all(directory, ignored);
    }
    Library(const Library &) = delete;

  private:
    void add(const fs::path &path, const std::string &text)
    {
      write(path, text);
      if (path.extension() == ".cc") includes += "#include \"" + path.string() + "\"\n";
    }
  };
} // namespace

TEST_CASE("The library of two kernels compiles and calls them", "[emit][diffrg]")
{
  const Fixture f;
  const Library library(
      f, {{&f.first, f.kernel(f.first, {"ZA[L] P + ZA[k]"})}, {&f.second, f.kernel(f.second, {"ZA[P] cosL L"})}});
  CHECK(library.precomputed == std::vector<std::size_t>{1, 0});

  const std::vector<double> results = run_program(library.includes + R"cpp(
#include <cstdio>
#include <type_traits>
int main()
{
  const DiFfRG::ConfigTree config;
  TestFlows flows(config);
  flows.set_k(2.);
  flows.set_T(1.);
  flows.set_typical_E(1.);
  flows.set_light_E(1.);
  flows.set_x_extent(1.);
  const DiFfRG::TestInterpolator ZA{0.9};
  const double k = 2.;
  double values[15];
  const DiFfRG::TestCoordinates coordinates;
  const DiFfRG::OtherCoordinates others;
  static_assert(std::is_same_v<decltype(flows.first.map(values, coordinates, k, ZA)), DiFfRG::GPU_exec>);
  static_assert(std::is_same_v<decltype(flows.second.integrator),
                               DiFfRG::Integrator_p2_1ang<4, float, second_kernel<DiFfRG::TestRegulator>, DiFfRG::TBB_exec>>);
  flows.first.map(values, coordinates, k, ZA);
  flows.first.map(values + 3, others, k, ZA);
  flows.first.map(values + 6, coordinates, std::tie(k, ZA));
  flows.first.map(values + 9, others, std::tie(k, ZA));
  flows.first.get(values[12], 0.7, k, ZA);
  flows.first.get(values[13], 0.7, std::tie(k, ZA));
  flows.second.get(values[14], 0.7, std::tie(k, ZA));
  for (const double value : values) std::printf("%.17g\n", value);

  // At two points: P per point, k shared; both per point, also in one tuple; both shared
  const std::vector<double> P{0.7, 1.1}, ks{2., 3.};
  std::vector<double> at_points(2);
  const auto print = [&] { for (const double value : at_points) std::printf("%.17g\n", value); };
  flows.first.map_points(at_points, P, k, ZA), print();
  flows.first.map_points(at_points, P, ks, ZA), print();
  flows.first.map_points(at_points, P, std::tie(ks, ZA)), print();
  flows.first.map_points(at_points, 0.7, std::tie(k, ZA)), print();
  std::vector<double> none;
  flows.first.map_points(none, none, k, ZA);
  // One value too few
  const std::vector<double> short_ks{2.};
  try {
    flows.first.map_points(at_points, P, short_ks, ZA);
    std::printf("0\n");
  } catch (const std::runtime_error &) {
    std::printf("1\n");
  }
}
)cpp",
                                                  {BOILERPLATE_DIR + "diffrg"});

  const auto ZA = [](double x) { return 0.9 + 1 / (1 + x * x); };
  std::vector<double> expected;
  for (int repeat = 0; repeat < 2; ++repeat)
    for (const double P : {0.5, 1.5, 2.5, 0., 0.25, 0.5})
      expected.push_back(ZA(2) * P + ZA(2));
  expected.insert(expected.end(), {ZA(2) * 0.7 + ZA(2), ZA(2) * 0.7 + ZA(2), ZA(0.7) * 0.3 * 2});
  expected.insert(expected.end(), {ZA(2) * 0.7 + ZA(2), ZA(2) * 1.1 + ZA(2)});
  for (int repeat = 0; repeat < 2; ++repeat)
    expected.insert(expected.end(), {ZA(2) * 0.7 + ZA(2), ZA(2) * 1.1 + ZA(3)});
  expected.insert(expected.end(), {ZA(2) * 0.7 + ZA(2), ZA(2) * 0.7 + ZA(2)});
  expected.push_back(1);
  REQUIRE(results.size() == expected.size());
  for (std::size_t i = 0; i < results.size(); ++i) {
    INFO("Value " << i << ": " << results[i] << ", expected " << expected[i]);
    CHECK(std::abs(results[i] - expected[i]) < (i == 14 ? 1e-6 : 1e-14));
  }
}

TEST_CASE("An integrator with several results has a destination for each", "[emit][diffrg]")
{
  Fixture f;
  f.second.diffrg->coordinates = {"TestCoordinates"};
  f.second.diffrg->map_points = true;
  const std::vector<std::string> texts{"ZA[L] P + ZA[k]", "ZA[P] cosL L"};
  const Library library(f, {{&f.first, f.kernel(f.first, texts)}, {&f.second, f.kernel(f.second, texts)}});

  // Each block prints the first result at all points, then the second one
  const std::vector<double> results = run_program(library.includes + R"cpp(
#include <cstdio>
int main()
{
  const DiFfRG::ConfigTree config;
  TestFlows flows(config);
  flows.set_k(2.);
  const DiFfRG::TestInterpolator ZA{0.9};
  const double k = 2.;
  const DiFfRG::TestCoordinates coordinates;
  const auto call = [&](auto &flow) {
    std::vector<double> a(3), b(3);
    const auto print = [&] {
      for (const auto &values : {a, b})
        for (const double value : values) std::printf("%.17g\n", value);
    };
    flow.map({&a[0], &b[0]}, coordinates, k, ZA), print();
    flow.map({&a[0], &b[0]}, coordinates, std::tie(k, ZA)), print();
    const std::vector<double> P{0.5, 1.5, 2.5};
    flow.map_points({a, b}, P, k, ZA), print();
    flow.map_points({a, b}, P, std::vector<double>{2., 2., 2.}, ZA), print();
    flow.map_points({a, b}, P, std::tie(k, ZA)), print();
    DiFfRG::MultiValue<double, 2> value;
    flow.get(value, 0.5, k, ZA);
    std::printf("%.17g\n%.17g\n", value[0], value[1]);
    flow.get(value, 0.5, std::tie(k, ZA));
    std::printf("%.17g\n%.17g\n", value[0], value[1]);
  };
  call(flows.first);
  call(flows.second);
}
)cpp",
                                                  {BOILERPLATE_DIR + "diffrg"});

  const auto ZA = [](double x) { return 0.9 + 1 / (1 + x * x); };
  const auto first = [&](double P) { return ZA(2) * P + ZA(2); };
  const auto second = [&](double P) { return ZA(P) * 0.3 * 2; };
  std::vector<double> expected;
  for (int block = 0; block < 5; ++block)
    expected.insert(expected.end(), {first(0.5), first(1.5), first(2.5), second(0.5), second(1.5), second(2.5)});
  for (int repeat = 0; repeat < 2; ++repeat)
    expected.insert(expected.end(), {first(0.5), second(0.5)});
  REQUIRE(results.size() == 2 * expected.size());
  for (std::size_t i = 0; i < results.size(); ++i) {
    INFO("Value " << i << ": " << results[i] << ", expected " << expected[i % expected.size()]);
    CHECK(std::abs(results[i] - expected[i % expected.size()]) < (i < expected.size() ? 1e-14 : 1e-6));
  }

  const std::string header = write_diffrg_integrator(f.first, f.kernel(f.first, texts)).at(0).text;
  CHECK_THAT(header, ContainsSubstring("// Results, one dest for each: ZA[L] P + ZA[k], ZA[P] cosL L\n"));
}

TEST_CASE("An integral can be differentiated with respect to parameters", "[emit][diffrg]")
{
  Fixture f;
  f.first.arguments = {
      {"k", "double"}, {"m", "double", "", true}, {"u", "double", "", true}, {"ZA", "TestInterpolator"}};
  // Traces with and without m, an output with u, a part of the parameters only, and a constant: at L = k,
  // u ZA[k]/(L^2 + m) + 3 m^2 P^2 + ZA[L + P] P^2 + m ZA[P]
  FunKit::TracedKernel kernel{f.theory.pool, {}, {}, {}};
  FunKit::Theory extended = f.theory;
  for (const char *symbol : {"L", "cosL", "P", "m", "u"})
    extended.symbols.add_value(symbol, kernel.scalars.symbol(symbol), "the test");
  const auto scalar = [&](const std::string &text) {
    return FunKit::Elaborator(extended, {{"p"}}, kernel.scalars).scalar(FunKit::parse_expr(text));
  };
  using Kind = FunKit::Operation::Kind;
  kernel.inputs = {scalar("m"), scalar("P")};
  kernel.traces = {
      {{3.}, {{Kind::Input, 0}, {Kind::Multiply, 0, 0}, {Kind::Constant, 0}, {Kind::Multiply, 1, 2}}, 3, {}},
      {{}, {{Kind::Input, 1}, {Kind::Multiply, 0, 0}}, 1, {}},
      {{1.}, {{Kind::Constant, 0}}, 0, {}}};
  kernel.outputs = {
      {"V", {{scalar("P^2"), 0}, {scalar("ZA[L + P]"), 1}, {scalar("u ZA[k]/(L^2 + m)"), 2}}, scalar("m ZA[P]")}};
  const auto write_kernel = [&] { return write_diffrg_kernel(kernel, f.first, f.theory, form()); };
  const FunKit::DiffrgKernelCode code = write_kernel();
  CHECK(code.precomputed == 1);
  const Library library(f, {{&f.first, code}});

  const std::vector<double> results = run_program(library.includes + R"cpp(
#include <cstdio>
template <std::size_t N> using Real = autodiff::Real<N, double>;
template <class T> void print(const T &value, std::size_t order)
{
  for (std::size_t i = 0; i <= order; ++i) std::printf("%.17g\n", value[i]);
}
int main()
{
  const DiFfRG::ConfigTree config;
  TestFlows flows(config);
  flows.set_k(2.);
  const DiFfRG::TestInterpolator ZA{0.9};
  const double k = 2., m = 0.4, u = 1.7;
  // The value, the first and the second derivative with respect to m, or to m and u at once
  double number;
  flows.first.get(number, 0.7, k, m, u, ZA);
  std::printf("%.17g\n", number);
  Real<1> first, m1 = m, u1 = u;
  Real<2> second, m2 = m;
  m1[1] = m2[1] = 1;
  flows.first.get(first, 0.7, k, m1, u1, ZA);
  print(first, 1);
  flows.first.get(second, 0.7, std::make_tuple(k, m2, Real<2>(u), ZA));
  print(second, 2);
  u1[1] = 1;
  std::vector<Real<1>> at_points(2);
  const std::vector<Real<1>> ms{m1, Real<1>(0.8)};
  flows.first.map_points(at_points, std::vector<double>{0.7, 0.7}, k, ms, u1, ZA);
  for (const auto &value : at_points) print(value, 1);
  std::vector<double> numbers(2);
  flows.first.map_points(numbers, 0.7, k, m, u, ZA);
  std::printf("%.17g\n", numbers[1]);
}
)cpp",
                                                  {BOILERPLATE_DIR + "diffrg"});
  const auto ZA = [](double x) { return 0.9 + 1 / (1 + x * x); };
  const double k = 2, u = 1.7, P = 0.7;
  const auto value = [&](double m) {
    return u * ZA(k) / (k * k + m) + 3 * m * m * P * P + ZA(k + P) * P * P + m * ZA(P);
  };
  const auto by_u = [&](double m) { return ZA(k) / (k * k + m); };
  const auto by_m = [&](double m) { return -u * by_u(m) / (k * k + m) + 6 * m * P * P + ZA(P); };
  const double by_m_twice = 2 * u * by_u(0.4) / std::pow(k * k + 0.4, 2) + 6 * P * P;
  const std::vector<double> expected{value(0.4), value(0.4), by_m(0.4),  value(0.4),
                                     by_m(0.4),  by_m_twice, value(0.4), by_m(0.4) + by_u(0.4),
                                     value(0.8), by_u(0.8),  value(0.4)};
  REQUIRE(results.size() == expected.size());
  for (std::size_t i = 0; i < results.size(); ++i) {
    INFO("Value " << i << ": " << results[i] << ", expected " << expected[i]);
    CHECK(std::abs(results[i] - expected[i]) < 1e-13);
  }

  // What does not depend on m and u has no derivatives
  CHECK_THAT(code.implementation, ContainsSubstring("D_ first_kernel<Regulator_>::trace_1(const D_ &x_1") &&
                                      ContainsSubstring("double first_kernel<Regulator_>::trace_2(const double x_1"));
  // Derivatives of an interpolator are not known, nor those of several results or of a kernel in float
  const auto fails = [&](const std::string &message) {
    REQUIRE_THROWS_WITH(write_kernel(), ContainsSubstring("In kernel 'first': " + message));
  };
  const FunKit::KernelOutput output = kernel.outputs[0];
  kernel.outputs[0].constant = scalar("ZA[m]");
  fails("ZA[m] depends on a 'differentiable' argument, but the derivatives of ZA are not known.");
  kernel.outputs = {output, output};
  fails("with the 'differentiable' argument 'm', it must have a single result, not 2.");
  kernel.outputs = {output};
  f.first.diffrg->number = FunKit::NumberType::Float;
  fails("with the 'differentiable' argument 'm', 'number' must be \"double\".");
}

TEST_CASE("Parameters can have the names of functions and variables of the code", "[emit][diffrg]")
{
  Fixture f;
  f.first.arguments = {{"k", "double"},      {"i", "double"},      {"j", "int"},
                       {"values", "double"}, {"shared", "double"}, {"pre", "double"},
                       {"post", "double"},   {"split", "double"},  {"ZA", "TestInterpolator"}};
  const Library library(f, {{&f.first, f.kernel(f.first, {"ZA[L] ZA[P] + ZA[k]"})}});
  const std::vector<double> results = run_program(library.includes + R"cpp(
#include <cstdio>
int main()
{
  const DiFfRG::ConfigTree config;
  TestFlows flows(config);
  flows.set_k(2.);
  std::vector<double> result(2);
  flows.first.map_points(result, 0.7, 2., std::vector<double>{1., 2.}, 3, 4., 5., 6., 7., 8., DiFfRG::TestInterpolator{0.9});
  for (const double value : result) std::printf("%.17g\n", value);
}
)cpp",
                                                  {BOILERPLATE_DIR + "diffrg"});
  const double at_k = 0.9 + 1 / (1 + 2. * 2.), at_P = 0.9 + 1 / (1 + 0.7 * 0.7); // the integrator takes L = k
  REQUIRE(results.size() == 2);
  for (const double value : results)
    CHECK(std::abs(value - (at_k * at_P + at_k)) < 1e-14);
}

TEST_CASE("The integrator checks that shared grids are the same", "[emit][diffrg]")
{
  Fixture f;
  f.first.arguments = {{"k", "double"},
                       {"ZA", "TestInterpolator", "p"},
                       {"V", "TestInterpolator", "q"},
                       {"ZB", "TestInterpolator", "p"},
                       {"ZC", "TestInterpolator"}};
  const std::string check = "check_shared_grid(\"ZA, ZB\", ZA, ZB);";
  for (const auto &[path, text] : write_diffrg_integrator(f.first, {.outputs = {"a"}})) {
    INFO(path << "\n" << text);
    const bool computes = path.starts_with("src/CT_");
    CHECK((text.find(check) != std::string::npos) == computes);
    CHECK(text.find("check_shared_grid", text.find(check) + check.size()) == std::string::npos);
  }
}

TEST_CASE("Long lines are not broken inside of quotes", "[emit][diffrg]")
{
  Fixture f;
  f.first.arguments = {{"k", "double"}};
  for (int i = 0; i < 30; ++i)
    f.first.arguments.push_back({"dressing" + std::to_string(i), "TestInterpolator", "p"});
  for (const auto &[path, text] : write_diffrg_integrator(f.first, {.outputs = {"a"}})) {
    std::istringstream lines(text);
    for (std::string line; std::getline(lines, line);) {
      INFO(path << ": " << line);
      CHECK(std::ranges::count(line, '"') % 2 == 0);
    }
  }
}

TEST_CASE("Only kernels with long products of matrices get an option for ptxas", "[emit][diffrg]")
{
  const Fixture f;
  const auto options = [&](bool long_products) {
    const auto files = write_diffrg_integrator(f.second, {.outputs = {"a"}, .long_products = long_products});
    const auto file = std::ranges::find(files, "options.cmake", &FunKit::SourceFile::path);
    REQUIRE(file != files.end());
    return file->text;
  };
  CHECK(options(false).empty());
  CHECK_THAT(options(true), EndsWith(R"(
if(Kokkos_ENABLE_CUDA)
  set_source_files_properties(${CMAKE_CURRENT_LIST_DIR}/src/constructor.cc ${CMAKE_CURRENT_LIST_DIR}/src/CT_get.cc
    PROPERTIES COMPILE_OPTIONS "-Xptxas;-O1")
endif()
)"));
}

TEST_CASE("The CMake file lists the sources in the given order", "[emit][diffrg]")
{
  const Fixture f;
  const std::vector<const FunKit::KernelSpec *> kernels{&f.second, &f.first};
  CHECK(write_flows_cmake(f.flows, kernels) == R"(# Written by FunKit: the flows 'TestFlows'.
add_library(TestFlows STATIC
    ${CMAKE_CURRENT_SOURCE_DIR}/flows.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/second/src/constructor.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/second/src/CT_get.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/first/src/constructor.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/first/src/CT_get.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/first/src/CT_map_1.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/first/src/CT_map_2.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/first/src/CT_map_points.cc)
target_link_libraries(TestFlows PUBLIC DiFfRG::DiFfRG)
include(${CMAKE_CURRENT_SOURCE_DIR}/second/options.cmake OPTIONAL)
include(${CMAKE_CURRENT_SOURCE_DIR}/first/options.cmake OPTIONAL)
)");
  // A kernel without external coordinates has no map()
  const std::string header = write_diffrg_integrator(f.second, {.outputs = {"a"}}).at(0).text;
  CHECK_THAT(header, !ContainsSubstring(" map("));
  CHECK_THAT(header, !ContainsSubstring("map_points"));
}
