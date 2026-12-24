#pragma once

#include <filesystem>

namespace FunKit
{
  /**
   * @brief The directory of the shipped data files, such as `bases/AA.toml`.
   *
   * This is `../share/funkit` relative to the running program if it exists, as in an installation, which can therefore
   * be moved. Otherwise it is the directory given by the CMake option `FUNKIT_DATA_DIR`, by default `cpplib/share`.
   */
  const std::filesystem::path &data_dir();
} // namespace FunKit
