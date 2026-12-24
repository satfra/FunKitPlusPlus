#pragma once

#include <catch2/catch_test_macros.hpp>

#include <filesystem>
#include <string>
#include <unistd.h>

#include "exceptions.hpp"
#include "trace/form_runner.hpp"

namespace
{
  // Runs FORM in a folder of this process, which is removed at the end. Without FORM, the test is skipped.
  const FunKit::FormRunner &form()
  {
    static const struct Folder {
      std::filesystem::path path =
          std::filesystem::temp_directory_path() / ("funkit_form_test_" + std::to_string(getpid()));
      ~Folder() { std::filesystem::remove_all(path); }
    } folder;
    try {
      static const FunKit::FormRunner runner({"form", folder.path});
      return runner;
    } catch (const FunKit::InputError &) {
      SKIP("FORM is not installed");
    }
  }
} // namespace
