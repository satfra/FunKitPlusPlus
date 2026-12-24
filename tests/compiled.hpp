#pragma once

#include <catch2/catch_test_macros.hpp>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "write_tmp.hpp"

/// @brief Compiles a C++ program with the compiler of the tests, runs it, and returns the numbers it prints.
inline std::vector<double> run_program(const std::string &code,
                                       const std::vector<std::string> &include_directories = {})
{
  const std::string source = write_tmp("funkit_program.cpp", code);
  const std::string program = source + ".exe", output = source + ".txt";
  std::string compile = "\"" CXX_COMPILER "\" -std=c++20 -Wall -Wextra -Wconversion -Werror";
  for (const std::string &directory : include_directories)
    compile += " -I\"" + directory + "\"";
  compile += " \"" + source + "\" -o \"" + program + "\"";
  INFO(code);
  REQUIRE(std::system(compile.c_str()) == 0);
  REQUIRE(std::system(("\"" + program + "\" > \"" + output + "\"").c_str()) == 0);
  std::ifstream file(output);
  std::vector<double> numbers;
  for (double number; file >> number;)
    numbers.push_back(number);
  file.close();
  for (const std::string &path : {source, program, output})
    std::filesystem::remove(path);
  return numbers;
}
