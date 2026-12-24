# Runs COMMAND and requires the exit code 1, nothing on the standard output, and MESSAGE followed by the usage as the
# error message.
execute_process(COMMAND ${COMMAND} RESULT_VARIABLE code OUTPUT_VARIABLE out ERROR_VARIABLE err)
string(FIND "${err}" "${MESSAGE}Usage: funkit <input file>" at)
if(NOT code STREQUAL "1" OR NOT out STREQUAL "" OR NOT at EQUAL 0)
  message(FATAL_ERROR "Exit code '${code}', output '${out}', error message:\n${err}")
endif()
