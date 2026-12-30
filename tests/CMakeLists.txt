# get the Catch2 testing framework

include(FetchContent)

FetchContent_Declare(
  Catch2
  GIT_REPOSITORY https://github.com/catchorg/Catch2.git
  GIT_TAG v3.15.1 # or a later release
)

FetchContent_MakeAvailable(Catch2)
list(APPEND CMAKE_MODULE_PATH ${catch2_SOURCE_DIR}/extras)
include(CTest)
include(Catch)

# enable testing
enable_testing()

add_compile_definitions(
  "BOILERPLATE_DIR=std::string(\"${CMAKE_CURRENT_SOURCE_DIR}/boilerplate/\")"
  "FIXTURE_DIR=std::string(\"${CMAKE_CURRENT_SOURCE_DIR}/fixtures/\")")

foreach(
  test
  core
  exceptions
  io
  parse
  includes
  rational
  expr_parse
  expr_print
  expr_scalar
  theory
  symbols
  macros
  elaborate
  elaborate_tensor
  instantiate
  expand
  closed_term
  spinor_loops
  close_diagram
  merge_traces
  named_scalars
  simplify_terms
  traced_kernel
  cancel_powers
  frames
  diffrg_input
  form_runner
  group_factors
  numtracer_group_factors
  numtracer_traces
  combine_terms
  trace_kernel
  trace_table
  form_output
  form_traces
  rational_functions
  projection
  propagators
  kernel_arguments
  cpp_scalars
  separate_parts
  frequency_dependence
  trace_function
  cpp_kernel
  diffrg_kernel
  diffrg_flows
  basis
  equations
  derive
  diagram_selection
  prefactors
  term_expressions
  export_wl
  export_json
  bound_basis
  shipped_bases
  routing
  term_graph
  routing_fixtures
  rules
  insert
  insertion_fixtures
  transformations
  derivatives
  master_equations
  simplify
  truncation)
  add_executable(${test} ${CMAKE_CURRENT_SOURCE_DIR}/${test}.cpp)
  target_link_libraries(${test} PRIVATE funkitlib Catch2::Catch2WithMain)
  if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    target_link_options(${test} PRIVATE -fno-lto) # see -ffat-lto-objects in ../CMakeLists.txt
  endif()
  catch_discover_tests(${test})
endforeach()

# The shipped bases and frames are read from the data directory the library searches
target_compile_definitions(shipped_bases PRIVATE FUNKIT_DATA_DIR="${FUNKIT_DATA_DIR}")
target_compile_definitions(frames PRIVATE FUNKIT_DATA_DIR="${FUNKIT_DATA_DIR}")
target_compile_definitions(kernel_arguments PRIVATE FUNKIT_DATA_DIR="${FUNKIT_DATA_DIR}")
target_compile_definitions(projection PRIVATE FUNKIT_DATA_DIR="${FUNKIT_DATA_DIR}")

# These compile the code they generate
target_compile_definitions(cpp_scalars PRIVATE CXX_COMPILER="${CMAKE_CXX_COMPILER}")
target_compile_definitions(cpp_kernel PRIVATE CXX_COMPILER="${CMAKE_CXX_COMPILER}")
target_compile_definitions(trace_function PRIVATE CXX_COMPILER="${CMAKE_CXX_COMPILER}")
target_compile_definitions(diffrg_kernel PRIVATE CXX_COMPILER="${CMAKE_CXX_COMPILER}")
target_compile_definitions(diffrg_flows PRIVATE CXX_COMPILER="${CMAKE_CXX_COMPILER}")

# Evaluates kernels for scripts/validate_cpp_flow.m
add_executable(evaluate_kernels evaluate_kernels.cpp)
target_link_libraries(evaluate_kernels PRIVATE funkitlib)

# The command line: --help and --version print to the standard output; a wrong call prints the usage as an error
add_test(NAME "Command line --help" COMMAND funkit --help)
set_tests_properties("Command line --help" PROPERTIES PASS_REGULAR_EXPRESSION
                     "^Usage: funkit <input file> .*--only.*--print-basis.*--help.*--version")
add_test(NAME "Command line --version" COMMAND funkit --version)
string(REPLACE "." "\\." VERSION_REGEX "${PROJECT_VERSION}")
set_tests_properties("Command line --version" PROPERTIES PASS_REGULAR_EXPRESSION
                     "^funkit ${VERSION_REGEX}\nkernel backends: form[^\n]*\ndata files: ${FUNKIT_DATA_DIR}\n$")
function(add_usage_test name message)
  add_test(NAME "${name}" COMMAND ${CMAKE_COMMAND} "-DCOMMAND=$<TARGET_FILE:funkit>;${ARGN}" "-DMESSAGE=${message}"
                                  -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_usage.cmake)
endfunction()
add_usage_test("Command line without arguments" "")
add_usage_test("Command line with two input files" "" a.toml b.toml)
add_usage_test("Command line reports an unknown option" "Unknown option '--hepl'.\n" --hepl)
add_usage_test("Command line reports --only without names" "--only needs the names of kernels or equations.\n" a.toml --only)
add_usage_test("Command line reports an option after the input" "Unknown option '--olny'.\n" a.toml --olny ZA)
add_usage_test("Command line reports --print-basis without files" "--print-basis needs at least one basis file.\n"
               --print-basis)

# The command line: --print-basis prints each basis element as parsed, one per line
add_test(NAME "Command line --print-basis" COMMAND funkit --print-basis ${FUNKIT_DATA_DIR}/bases/AA.toml)
set_tests_properties("Command line --print-basis" PROPERTIES PASS_REGULAR_EXPRESSION
                     "AA\t1\t[^\n]*transProj\\[p2,mu,nu\\][^\n]*\nAA\t2\t[^\n]*longProj\\[p2,mu,nu\\]")
add_test(NAME "Command line --print-basis rejects other files" COMMAND funkit --print-basis ${CMAKE_CURRENT_SOURCE_DIR}/basis.cpp)
set_tests_properties("Command line --print-basis rejects other files" PROPERTIES WILL_FAIL TRUE)

# <name>/run.toml in the build tree, which includes boilerplate/<input>: the results are written next to it
function(add_run_file name input)
  file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/${name}/run.toml
       "include = [\"${CMAKE_CURRENT_SOURCE_DIR}/boilerplate/${input}\"]\n${ARGN}")
endfunction()

# The command line runs every [[equation]] of a file, prints a summary of each and writes its files into [output] dir,
# relative to the file; the files of an earlier run are removed first
set(DIAGRAM_RUN_DIR ${CMAKE_CURRENT_BINARY_DIR}/diagram_run)
add_run_file(diagram_run qcd-flows.toml)
add_test(NAME "Command line equation output removed" COMMAND ${CMAKE_COMMAND} -E rm -rf ${DIAGRAM_RUN_DIR}/out)
set_tests_properties("Command line equation output removed" PROPERTIES FIXTURES_SETUP diagram_clean)
add_test(NAME "Command line runs equations" COMMAND funkit diagram_run/run.toml
         WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
set_tests_properties(
  "Command line runs equations"
  PROPERTIES PASS_REGULAR_EXPRESSION
             "Equation ZA: 3 diagrams\n  proj: projector AA[^\n]*\n    basis leg 1 \\(A\\) on superindex 102: -p; nu, b\n.*Equation Zq: [0-9]+ diagrams"
             FIXTURES_REQUIRED diagram_clean
             FIXTURES_SETUP diagram_files)
add_test(NAME "Command line writes WL files" COMMAND ${CMAKE_COMMAND} -E cat ${DIAGRAM_RUN_DIR}/out/ZA.wl
                                                     ${DIAGRAM_RUN_DIR}/out/Zq.wl)
set_tests_properties("Command line writes WL files" PROPERTIES PASS_REGULAR_EXPRESSION
                     "<\\|\"Equation\" -> \"ZA\".*<\\|\"Equation\" -> \"Zq\"" FIXTURES_REQUIRED diagram_files)
add_test(NAME "Command line writes JSON files" COMMAND ${CMAKE_COMMAND} -E cat ${DIAGRAM_RUN_DIR}/out/ZA.json
                                                       ${DIAGRAM_RUN_DIR}/out/Zq.json)
set_tests_properties(
  "Command line writes JSON files"
  PROPERTIES PASS_REGULAR_EXPRESSION
             "\"format\": \"funkit-equation\",\n \"version\": 1,\n \"equation\": \"ZA\".*\"equation\": \"Zq\""
             FIXTURES_REQUIRED diagram_files)

# A kernel of several equations is written after all of them, one of a single equation right behind it
add_run_file(kernel_run qcd-validation.toml "[[kernel]]
name = \"both\"
contracts = [\"Zq.proj\", \"ZA.trace\"]
[form]
dir = \"form\"
")
add_test(NAME "Command line writes a kernel of several equations" COMMAND funkit run.toml
         WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/kernel_run)
set_tests_properties(
  "Command line writes a kernel of several equations"
  PROPERTIES PASS_REGULAR_EXPRESSION
             "  kernel ZAcbc: 1 outputs, [^\n]*\nKernel both of the equations Zq, ZA: 3 outputs, [^\n]* written to out/both.hh\n$")

# Errors after the input is read end the run with a message and the exit code 1
function(add_error_test name input message)
  string(MAKE_C_IDENTIFIER "${name}" file)
  add_test(NAME "${name}"
           COMMAND ${CMAKE_COMMAND} -DFUNKIT=$<TARGET_FILE:funkit> -DFILE=${CMAKE_CURRENT_BINARY_DIR}/errors/${file}.json
                   -DINPUT=${input} -DMESSAGE=${message} -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_error.cmake)
endfunction()
set(PHI "\"fields\": {\"commuting\": [{\"name\": \"phi\"}]}")
add_error_test(
  "Command line reports a mistake in the input"
  "{\"equation\": [{\"name\": \"E\"}], ${PHI}}"
  "Error in <FILE>: In equation 'E': 'terms' is missing.")
add_error_test(
  "Command line reports an error in a derivative"
  "{\"equation\": [{\"name\": \"E\", \"terms\": [[{\"type\": \"FDOp\", \"legs\": [[\"phi\", 5]]}, {\"type\": \"Propagator\", \"legs\": [[\"phi\", -1], [\"phi\", 2]]}]]}], ${PHI}}"
  "Expected upper index")
set(GAMMA "\"equation\": [{\"name\": \"E\", \"terms\": [[{\"type\": \"GammaN\", \"legs\": [[\"phi\", -1]]}]]}], ${PHI}")
add_error_test(
  "Command line reports an output directory that cannot be created"
  "{${GAMMA}, \"output\": {\"dir\": \"/dev/null/out\", \"formats\": [\"wl\"]}}"
  "Cannot create /dev/null/out")
add_error_test(
  "Command line reports an output file that cannot be written"
  "{${GAMMA}, \"output\": {\"dir\": \"/proc\", \"formats\": [\"wl\"]}}"
  "Cannot write /proc/E.wl")

# Equations without contractions: printed, or with [output] written as text and as JSON
add_test(NAME "Command line prints an equation" COMMAND funkit ${CMAKE_CURRENT_SOURCE_DIR}/boilerplate/scalar-flow.toml)
set_tests_properties("Command line prints an equation" PROPERTIES PASS_REGULAR_EXPRESSION
                     "^phi2 = FEq\\[\n  FTerm\\[1,.*\n  FTerm\\[-1/2,.*\n \\]\n$")
add_run_file(equation_run scalar-flow.toml "[output]\ndir = \"out\"\nformats = [\"wl\", \"json\"]\n")
add_test(NAME "Command line runs an equation" COMMAND funkit run.toml
         WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/equation_run)
set_tests_properties("Command line runs an equation" PROPERTIES PASS_REGULAR_EXPRESSION "^Equation phi2: 2 terms\n$"
                     FIXTURES_SETUP equation_files)
add_test(NAME "Command line writes equations"
         COMMAND ${CMAKE_COMMAND} -E cat ${CMAKE_CURRENT_BINARY_DIR}/equation_run/out/phi2.wl
                 ${CMAKE_CURRENT_BINARY_DIR}/equation_run/out/phi2.json)
set_tests_properties("Command line writes equations" PROPERTIES PASS_REGULAR_EXPRESSION
                     "^FEq\\[.*\n \\]\n{\n \"funkit_output_version\": 2,.*\"equation\": \\[" FIXTURES_REQUIRED equation_files)

# A contraction that gives minus the equation for the dressings is warned about and marked in the summary
add_run_file(sign_run qcd-sign.toml)
add_test(NAME "Command line warns about a minus sign" COMMAND funkit sign_run/run.toml
         WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
set_tests_properties(
  "Command line warns about a minus sign"
  PROPERTIES PASS_REGULAR_EXPRESSION
             "WARNING: equation 'ZqReversed', contraction 'Zq' gives minus the equation for the dressings\\. Placed on the legs u, v, its basis makes the vertex legs \\(qb, q\\) stand for the legs v, u, which reorders the Grassmann legs of the derivative order u, v oddly\\..*  Zq: projector Qbq, elements kinetic \\(dual basis of mass, kinetic\\), gives minus the equation for the dressings\n")

# An installed funkit finds its data files next to itself, wherever the installation is
add_test(NAME "Installed program runs after a move"
         COMMAND ${CMAKE_COMMAND} -DFUNKIT_BUILD=${PROJECT_BINARY_DIR} -DCONFIG=$<CONFIG>
                 -DDIR=${CMAKE_CURRENT_BINARY_DIR}/install_run
                 -DINPUT=${CMAKE_CURRENT_SOURCE_DIR}/boilerplate/qcd-flows.toml -P ${CMAKE_CURRENT_SOURCE_DIR}/install.cmake)

# The input of the milestone check against WL (scripts/validate_cpp_flow.m) runs. Its kernels need FORM.
find_program(FORM_EXECUTABLE form)
if(FORM_EXECUTABLE)
  set(VALIDATION_RUN_DIR ${CMAKE_CURRENT_BINARY_DIR}/validation_run)
  add_run_file(validation_run qcd-validation.toml)
  add_test(NAME "Validation input runs" COMMAND funkit validation_run/run.toml
           WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
  set_tests_properties(
    "Validation input runs"
    PROPERTIES FAIL_REGULAR_EXPRESSION "WARNING"
               PASS_REGULAR_EXPRESSION
               "^Truncation from the rules:\n  Propagator: \\[A,A\\], \\[cb,c\\], \\[qb,q\\]\n  GammaN: \\[A,A,A\\], \\[A,A,A,A\\], \\[A,cb,c\\], \\[A,qb,q\\]\n  Rdot: \\[A,A\\], \\[cb,c\\], \\[qb,q\\]\nEquation ZA: [0-9]+ diagrams.*Equation Zc: [0-9]+ diagrams.*Equation Zq: [0-9]+ diagrams.*Equation ZAqbq: [0-9]+ diagrams.*Equation ZAcbc: [0-9]+ diagrams.*  kernel ZAcbc: 1 outputs, [0-9]+ traces with [0-9]+ operations, written to validation_run/out/ZAcbc.hh"
               FIXTURES_SETUP kernel_files)
  add_test(NAME "Validation input writes kernels" COMMAND ${CMAKE_COMMAND} -E cat ${VALIDATION_RUN_DIR}/out/ZAqbq.hh)
  set_tests_properties("Validation input writes kernels" PROPERTIES PASS_REGULAR_EXPRESSION
                       "class ZAqbq_kernel.*static auto kernel\\(const double L," FIXTURES_REQUIRED kernel_files)

  # Only what is asked for is written: a kernel without the diagrams, or a library for DiFfRG and nothing else
  function(add_files_test name directory expected)
    add_run_file(${directory} scalar-mass.toml "[[kernel]]\nname = \"mass\"\ncontracts = [\"mass.one\"]\n${ARGN}")
    add_test(NAME "${name}"
             COMMAND ${CMAKE_COMMAND} -DFUNKIT=$<TARGET_FILE:funkit> -DDIR=${CMAKE_CURRENT_BINARY_DIR}/${directory}
                     -DEXPECTED=${expected} -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_files.cmake)
  endfunction()
  add_files_test("Command line writes only kernels" only_kernels_run "out/mass.hh"
                 "arguments = [\"k\", \"m2\", \"lambda\", \"RB\", \"RBdot\"]\n[output]\ndir = \"out\"\n")
  add_files_test("Command line writes only a library for DiFfRG" only_flows_run
                 "flows/CMakeLists.txt,flows/flows.cc,flows/flows.hh,flows/mass/kernel.hh,flows/mass/kernel_impl.hh,flows/mass/mass.hh,flows/mass/src/CT_get.cc,flows/mass/src/constructor.cc"
                 "[kernel.diffrg]
integrator = \"Integrator_p2_1ang\"
coordinates = []
execution = \"TBB\"
number = \"double\"
regulator = \"DiFfRG::PolynomialExpRegulator<>\"
[flows]
name = \"ScalarFlows\"
dir = \"flows\"
")

  add_run_file(only_run scalar-mass.toml "[flows]
name = \"ScalarFlows\"
dir = \"flows\"
[kernel_defaults.diffrg]
integrator = \"Integrator_p2_1ang\"
coordinates = []
execution = \"TBB\"
number = \"double\"
regulator = \"DiFfRG::PolynomialExpRegulator<>\"
[[equation]]
name = \"double\"
terms = \"FDOp[phi[x]] FDOp[phi[y]] Wetterich\"
legs = { x = { momentum = \"p\" }, y = { momentum = \"-p\" } }
contract = [{ name = \"two\", expr = \"2\" }, { name = \"three\", expr = \"3\" }]
kernel = [{ name = \"twice\", contracts = [\"two\"], diffrg = {} }, { name = \"thrice\", contracts = [\"three\"], diffrg = {} }]
[[kernel]]
name = \"mass\"
contracts = [\"mass.one\"]
diffrg = {}
[[kernel]]
name = \"both\"
contracts = [\"mass.one\", \"double.two\"]
diffrg = {}
")
  add_test(NAME "Command line --only"
           COMMAND ${CMAKE_COMMAND} -DFUNKIT=$<TARGET_FILE:funkit> -DDIR=${CMAKE_CURRENT_BINARY_DIR}/only_run -P
                   ${CMAKE_CURRENT_SOURCE_DIR}/only.cmake)
endif()

# With a Wolfram kernel: the WL files read back, held, as associations whose labels fit together
find_program(WOLFRAM_KERNEL NAMES wolframscript wolfram)
if(WOLFRAM_KERNEL)
  if(WOLFRAM_KERNEL MATCHES "wolframscript$")
    set(WOLFRAM_SCRIPT_FLAG -file)
  else()
    set(WOLFRAM_SCRIPT_FLAG -script)
  endif()
  add_test(NAME "WL files read back in Wolfram" COMMAND ${WOLFRAM_KERNEL} ${WOLFRAM_SCRIPT_FLAG}
                                                        ${CMAKE_CURRENT_SOURCE_DIR}/read_wl_export.wl)
  set_tests_properties("WL files read back in Wolfram" PROPERTIES ENVIRONMENT "WL_EXPORT_DIR=${DIAGRAM_RUN_DIR}/out"
                       PASS_REGULAR_EXPRESSION "Read 2 files" FAIL_REGULAR_EXPRESSION "FAILED"
                       FIXTURES_REQUIRED diagram_files)
endif()
