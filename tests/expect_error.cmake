# Runs FUNKIT on the input text INPUT and requires the exit code 1 and an error message that contains MESSAGE,
# in which <FILE> stands for the name of the input file.
# A crash has another exit code, although it may print the same message.
get_filename_component(dir "${FILE}" DIRECTORY)
file(MAKE_DIRECTORY "${dir}")
file(WRITE "${FILE}" "${INPUT}")
execute_process(COMMAND "${FUNKIT}" "${FILE}" RESULT_VARIABLE code OUTPUT_VARIABLE out ERROR_VARIABLE err)
if(NOT code STREQUAL "1")
  message(FATAL_ERROR "Expected the exit code 1, got '${code}'.\n${out}${err}")
endif()
string(REPLACE "<FILE>" "${FILE}" MESSAGE "${MESSAGE}")
string(FIND "${err}" "${MESSAGE}" at)
if(at EQUAL -1)
  message(FATAL_ERROR "The error message does not contain '${MESSAGE}':\n${err}")
endif()
