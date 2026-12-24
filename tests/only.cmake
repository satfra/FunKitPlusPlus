# Runs FUNKIT with --only in DIR, on the input DIR/run.toml. It has the equation 'mass' with the kernel 'mass', the
# equation 'double' with the kernels 'twice' and 'thrice', and the kernel 'both' of the two.
function(run expected_code)
  execute_process(COMMAND "${FUNKIT}" run.toml ${ARGN} WORKING_DIRECTORY "${DIR}" RESULT_VARIABLE code
                  OUTPUT_VARIABLE out ERROR_VARIABLE out)
  if(NOT code STREQUAL expected_code)
    message(FATAL_ERROR "Expected the exit code ${expected_code}, got '${code}' with ${ARGN}:\n${out}")
  endif()
  set(out "${out}" PARENT_SCOPE)
endfunction()

# The equations derived and the kernels written, in the order of the output
function(require_done expected)
  string(REGEX MATCHALL "(Equation|kernel|Kernel) [a-z]+" done "${out}")
  if(NOT done STREQUAL expected)
    message(FATAL_ERROR "Expected '${expected}', got '${done}':\n${out}")
  endif()
endfunction()

# The kernels that the library for DiFfRG compiles
function(require_library)
  file(READ "${DIR}/flows/CMakeLists.txt" text)
  foreach(kernel mass twice thrice both)
    string(FIND "${text}" "/${kernel}/src/" at)
    list(FIND ARGN ${kernel} wanted)
    if((at EQUAL -1 AND NOT wanted EQUAL -1) OR (NOT at EQUAL -1 AND wanted EQUAL -1))
      message(FATAL_ERROR "Expected the kernels ${ARGN} in flows/CMakeLists.txt:\n${text}")
    endif()
  endforeach()
endfunction()

file(REMOVE_RECURSE "${DIR}/flows")
run(0 --only double)
require_done("Equation double;kernel twice;kernel thrice")
require_library(twice thrice)
run(0 --only thrice,mass)
require_done("Equation mass;kernel mass;Equation double;kernel thrice")
require_library(mass twice thrice)
run(0 --only both)
require_done("Equation mass;Equation double;Kernel both")
require_library(mass twice thrice both)

# The files of the others stay as they are
file(APPEND "${DIR}/flows/twice/kernel.hh" "// changed\n")
run(0 --only mass)
file(READ "${DIR}/flows/twice/kernel.hh" text)
if(NOT text MATCHES "// changed\n$")
  message(FATAL_ERROR "The kernel 'twice' was written too.")
endif()
require_library(mass twice thrice both)

run(1 --only mass,duble)
string(FIND "${out}" "Error in run.toml: --only: there is no kernel or equation 'duble' (kernels: twice, thrice, mass, both; equations: mass, double)." at)
if(at EQUAL -1)
  message(FATAL_ERROR "Another error was expected:\n${out}")
endif()
