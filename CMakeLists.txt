cmake_minimum_required(VERSION 3.20)
project(
  FunKit
  VERSION 0.1.0
  LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# MinGW: link the GCC runtime (libstdc++, libgomp, winpthread) statically, so the executables do not
# load whichever runtime DLLs come first on PATH, such as the older ones of Git for Windows. The
# archives come first in the search, or FindOpenMP links the import library libgomp.dll.a by path.
if(MINGW)
  set(CMAKE_FIND_LIBRARY_SUFFIXES .a .dll.a)
  add_link_options(-static)
endif()

find_package(OpenMP REQUIRED)

set(SOURCES
    ${CMAKE_CURRENT_SOURCE_DIR}/source/core.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/source/data_dir.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/source/exceptions.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/source/expanded_terms.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/source/emit/cpp_kernel.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/source/emit/diffrg_flows.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/source/emit/cpp_scalars.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/source/emit/trace_function.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/source/emit/kernel_arguments.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/source/emit/frequency_dependence.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/source/emit/separate_parts.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/source/emit/shared_arguments.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/source/expr/ast.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/source/expr/complex_parts.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/source/expr/parser.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/source/expr/rational.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/source/expr/scalar.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/source/tensor/expand.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/source/tensor/instantiate.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/source/tensor/momentum.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/source/tensor/tensor_sum.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/source/trace/cancel_powers.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/source/trace/close_diagram.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/source/trace/closed_term.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/source/trace/combine_terms.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/source/trace/form_output.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/source/trace/form_runner.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/source/trace/form_traces.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/source/trace/group_factors.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/source/trace/merge_traces.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/source/trace/line_momenta.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/source/trace/named_scalars.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/source/trace/numtracer_group_factors.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/source/trace/numtracer_momenta.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/source/trace/numtracer_traces.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/source/trace/projection.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/source/trace/propagators.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/source/trace/rational_functions.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/source/trace/rounding_errors.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/source/trace/scalar_value.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/source/trace/simplify_terms.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/source/trace/spinor_loops.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/source/trace/sums_of_variables.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/source/trace/term_key.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/source/trace/trace_kernel.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/source/trace/trace_table.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/source/trace/traced_kernel.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/source/theory/algebra.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/source/theory/algebras/so.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/source/theory/algebras/sp.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/source/theory/algebras/su.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/source/theory/algebras/u1.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/source/theory/bound_basis.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/source/theory/elaborate.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/source/theory/elaborate_term.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/source/theory/macros.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/source/theory/symbols.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/source/theory/frame.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/source/theory/theory.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/source/io.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/source/input/files.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/source/input/theory.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/source/input/fields.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/source/input/basis.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/source/input/terms.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/source/input/rules.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/source/input/equations.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/source/input/expr_contract.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/source/input/frames.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/source/input/input.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/source/input/kernels.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/source/input/diffrg.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/source/derivatives.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/source/master_equations.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/source/route/routing.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/source/rules/rules.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/source/rules/equation.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/source/rules/derive.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/source/rules/insert.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/source/export/json.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/source/export/wl.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/source/simplify.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/source/term_graph.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/source/transformations.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/source/truncation.cpp)

add_library(funkitlib STATIC ${SOURCES})
target_link_libraries(funkitlib PUBLIC OpenMP::OpenMP_CXX)
if(MINGW)
  # The static libgomp loads its offloading plugins through dlopen, which MinGW keeps in libdl
  target_link_libraries(funkitlib PUBLIC dl)
endif()

# The kernel backend "numtracer", if the library is installed
option(FUNKIT_USE_NUMTRACER "Build the kernel backend \"numtracer\" if NumTracer is found" ON)
if(FUNKIT_USE_NUMTRACER)
  find_package(NumTracer CONFIG QUIET HINTS "$ENV{HOME}/.local/share/NumTracer")
  if(NumTracer_FOUND)
    message(STATUS "Kernel backend numtracer: ${NumTracer_DIR}")
    target_link_libraries(funkitlib PRIVATE NumTracer::NumTracer)
    target_compile_definitions(funkitlib PRIVATE FUNKIT_HAS_NUMTRACER)
  else()
    message(STATUS "Kernel backend numtracer: not built, NumTracer was not found (set NumTracer_DIR)")
  endif()
endif()

target_include_directories(funkitlib
                           PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include/)

# The last root searched for files that inputs name, such as <root>/bases/AA.toml. An installed funkit uses its own copy.
set(FUNKIT_DATA_DIR
    "${CMAKE_CURRENT_SOURCE_DIR}/share"
    CACHE PATH "Directory of the shipped data files, such as bases")
set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/source/data_dir.cpp
                            PROPERTIES COMPILE_DEFINITIONS "FUNKIT_DATA_DIR=\"${FUNKIT_DATA_DIR}\"")

add_executable(funkit main.cpp)
target_link_libraries(funkit PRIVATE funkitlib)
target_compile_definitions(
  funkit PRIVATE FUNKIT_VERSION="${PROJECT_VERSION}" $<$<BOOL:${NumTracer_FOUND}>:FUNKIT_HAS_NUMTRACER>)

# Error messages name source files as cpplib/..., without the path on the building machine
foreach(target funkitlib funkit)
  target_compile_options(
    ${target} PRIVATE "-fmacro-prefix-map=${CMAKE_CURRENT_SOURCE_DIR}/=cpplib/")
endforeach()

# Link-time optimization, about 6 % faster; not for debug builds, which it would only slow down
include(CheckIPOSupported)
check_ipo_supported(RESULT FUNKIT_LTO LANGUAGES CXX)
if(FUNKIT_LTO)
  set_target_properties(funkitlib funkit PROPERTIES INTERPROCEDURAL_OPTIMIZATION ON
                                                    INTERPROCEDURAL_OPTIMIZATION_DEBUG OFF)
  # The library also keeps ordinary code, so that the tests link without optimizing all of it again each time
  if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    target_compile_options(funkitlib PRIVATE -ffat-lto-objects)
  endif()
endif()

# Installation: the program into <prefix>/bin and its data files into <prefix>/share/funkit, where data_dir() finds them
if(CMAKE_INSTALL_PREFIX_INITIALIZED_TO_DEFAULT
   AND NOT WIN32
   AND CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  set(CMAKE_INSTALL_PREFIX
      "$ENV{HOME}/.local"
      CACHE PATH "Install path prefix, prepended onto install directories." FORCE)
endif()
# Keep the directory of a compiler runtime outside the system directories, such as a cluster's GCC module
set_target_properties(funkit PROPERTIES INSTALL_RPATH_USE_LINK_PATH ON)
install(TARGETS funkit RUNTIME DESTINATION bin)
install(DIRECTORY "${FUNKIT_DATA_DIR}/" DESTINATION share/funkit)
install(
  CODE [[
  get_filename_component(bin "${CMAKE_INSTALL_PREFIX}/bin" ABSOLUTE)
  file(TO_CMAKE_PATH "$ENV{PATH}" path)
  string(FIND ";${path};" ";${bin};" at)
  if(at EQUAL -1)
    message("${bin} is not on your PATH. To call funkit by its name, add it, e.g. with this line in ~/.bashrc or ~/.zshrc:\n"
            "  export PATH=\"${bin}:$PATH\"")
  endif()
]])

# add tests (OFF skips the Catch2 FetchContent, which needs network on the
# first configure — used by FSetBackendCpp["RunTests" -> False])
option(FUNKIT_BUILD_TESTING "Build the cpplib test suite" ON)
if(FUNKIT_BUILD_TESTING)
  enable_testing()
  add_subdirectory(tests)
endif()
