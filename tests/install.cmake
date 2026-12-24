# Installs FUNKIT_BUILD into DIR, moves the installation, and requires that the moved program finds its data files
# next to itself: a basis and a list of built-in names that only the installed data directory has.
file(REMOVE_RECURSE "${DIR}")
file(MAKE_DIRECTORY "${DIR}/run")

function(run expected_code)
  execute_process(COMMAND ${ARGN} WORKING_DIRECTORY "${DIR}/run" RESULT_VARIABLE code OUTPUT_VARIABLE out
                  ERROR_VARIABLE out)
  if(NOT code STREQUAL expected_code)
    message(FATAL_ERROR "Expected the exit code ${expected_code}, got '${code}' from ${ARGN}:\n${out}")
  endif()
  set(out "${out}" PARENT_SCOPE)
endfunction()

function(require_output text expected)
  string(FIND "${out}" "${text}" at)
  if(expected AND at EQUAL -1)
    message(FATAL_ERROR "The output does not contain '${text}':\n${out}")
  elseif(NOT expected AND NOT at EQUAL -1)
    message(FATAL_ERROR "The output contains '${text}':\n${out}")
  endif()
endfunction()

# The directory of the program is named if the shell does not search it
set(bin "${DIR}/installed/bin")
set(install ${CMAKE_COMMAND} --install "${FUNKIT_BUILD}" --config "${CONFIG}" --prefix "${DIR}/installed")
run(0 ${install})
require_output("${bin} is not on your PATH" TRUE)
if(WIN32)
  set(ENV{PATH} "${bin};$ENV{PATH}")
else()
  set(ENV{PATH} "${bin}:$ENV{PATH}")
endif()
run(0 ${install})
require_output("is not on your PATH" FALSE)

file(RENAME "${DIR}/installed" "${DIR}/moved")
file(GLOB program "${DIR}/moved/bin/funkit*")
set(data "${DIR}/moved/share/funkit")

run(0 "${program}" --version)
require_output("data files: ${data}\n" TRUE)

file(READ "${data}/bases/AA.toml" basis)
string(REPLACE "basis.AA" "basis.OnlyInstalled" basis "${basis}")
file(WRITE "${data}/bases/OnlyInstalled.toml" "${basis}")
file(WRITE "${DIR}/run/input.toml" "include = [\"${INPUT}\"]
[[rule]]
object = \"GammaN\"
fields = [\"A\", \"A\"]
set = \"installed\"
basis = \"OnlyInstalled\"
dressings = { 1 = \"1\" }
")
run(0 "${program}" input.toml)
file(GLOB written "${DIR}/run/out/*.wl")
if(NOT written)
  message(FATAL_ERROR "No .wl files were written.")
endif()

file(APPEND "${data}/wolfram/system_names.txt" "\nA\n")
run(1 "${program}" input.toml)
require_output("field A" TRUE)
