#include "data_dir.hpp"

#include <system_error>

#ifdef _WIN32
#include <windows.h>
#elif defined(__APPLE__)
#include <cstdint>
#include <mach-o/dyld.h>
#endif

namespace FunKit
{
  namespace fs = std::filesystem;

  namespace
  {
    // The running program with symbolic links resolved, or an empty path if the system does not tell
    fs::path running_program()
    {
      std::error_code error;
#ifdef _WIN32
      wchar_t name[32768]; // the longest path Windows has
      const DWORD length = GetModuleFileNameW(nullptr, name, 32768);
      return fs::canonical(fs::path(name, name + length), error);
#elif defined(__APPLE__)
      char name[4096];
      std::uint32_t size = sizeof(name);
      if (_NSGetExecutablePath(name, &size) != 0) return {};
      return fs::canonical(name, error);
#else
      return fs::read_symlink("/proc/self/exe", error);
#endif
    }
  } // namespace

  const fs::path &data_dir()
  {
    static const fs::path directory = [] {
      const fs::path installed = running_program().parent_path().parent_path() / "share" / "funkit";
      std::error_code error;
      return installed.is_absolute() && fs::is_directory(installed, error) ? installed : fs::path(FUNKIT_DATA_DIR);
    }();
    return directory;
  }
} // namespace FunKit
