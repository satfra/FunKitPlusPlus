#pragma once

#include <unistd.h>

#include <filesystem>
#include <fstream>
#include <string>

/// @brief Writes a file into the directory for temporary files and returns its path. Every process gets its own file,
/// since ctest runs the test cases in parallel.
inline std::string write_tmp(const std::string &name, const std::string &content)
{
  const auto path = (std::filesystem::temp_directory_path() / (std::to_string(getpid()) + "_" + name)).string();
  std::ofstream(path) << content;
  return path;
}
