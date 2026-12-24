#include "trace/form_runner.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <map>
#include <optional>
#include <sstream>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>

#ifndef _WIN32
#include <csignal>
#include <fcntl.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

#include "../parallel.hpp"
#include "exceptions.hpp"

namespace FunKit
{
  namespace fs = std::filesystem;

  namespace
  {
    // The last line of a result, which shows that nothing is missing
    constexpr std::string_view end_marker = "* complete\n";

    std::string read_file(const fs::path &path)
    {
      std::ifstream file(path, std::ios::binary);
      std::ostringstream text;
      text << file.rdbuf();
      return text.str();
    }

    void write_file(const fs::path &path, const std::string &text)
    {
      std::ofstream file(path, std::ios::binary);
      file << text;
      file.close();
      if (!file) throw std::runtime_error("Cannot write " + path.string() + ".");
    }

    void make_directory(const fs::path &path)
    {
      std::error_code error;
      fs::create_directories(path, error);
      if (error) throw std::runtime_error("Cannot create " + path.string() + ": " + error.message() + ".");
    }

    // 64 bits of a text (FNV-1a), the same on every machine
    std::string hash(std::string_view text)
    {
      std::uint64_t value = 0xcbf29ce484222325;
      for (const char c : text)
        value = (value ^ static_cast<unsigned char>(c)) * 0x100000001b3;
      std::ostringstream digits;
      digits << std::hex << value;
      return digits.str();
    }

    // The last lines of a text that are not empty
    std::string tail(const std::string &text, std::size_t count)
    {
      std::deque<std::string> lines;
      std::istringstream stream(text);
      for (std::string line; std::getline(stream, line);) {
        if (line.find_first_not_of(" \t\r") == std::string::npos) continue;
        lines.push_back(line);
        if (lines.size() > count) lines.pop_front();
      }
      std::string result;
      for (const std::string &line : lines)
        result += "\n  " + line;
      return result;
    }

    // A new empty folder in `directory`, with a name no other process uses
    fs::path make_work_directory(const fs::path &directory)
    {
#ifdef _WIN32
      loud_throw("Running FORM is not supported on Windows.");
#else
      std::string path = (directory / "run-XXXXXX").string();
      if (!mkdtemp(path.data()))
        throw std::runtime_error("Cannot create a folder in " + directory.string() + ": " + std::strerror(errno) + ".");
      return path;
#endif
    }

    // Runs a program in the folder `directory`, with its output in the file `log` there. Returns an empty text if it
    // ended well, else how it ended.
    std::string run_process(std::vector<std::string> command, const fs::path &directory, const std::string &log)
    {
#ifdef _WIN32
      loud_throw("Running FORM is not supported on Windows.");
#else
      constexpr int cannot_start = 127;
      std::vector<char *> arguments;
      for (std::string &word : command)
        arguments.push_back(word.data());
      arguments.push_back(nullptr);

      const pid_t child = fork();
      if (child < 0) throw std::runtime_error(std::string("Cannot start a process: ") + std::strerror(errno) + ".");
      if (child == 0) {
        // Only calls that are safe after a fork with several threads
        const int input = open("/dev/null", O_RDONLY);
        if (input < 0 || chdir(directory.c_str()) != 0) _exit(cannot_start);
        const int output = open(log.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (output < 0 || dup2(input, STDIN_FILENO) < 0 || dup2(output, STDOUT_FILENO) < 0 ||
            dup2(output, STDERR_FILENO) < 0)
          _exit(cannot_start);
        execvp(arguments[0], arguments.data());
        _exit(cannot_start);
      }

      int status = 0;
      while (waitpid(child, &status, 0) < 0)
        if (errno != EINTR) throw std::runtime_error(std::string("Lost a process: ") + std::strerror(errno) + ".");
      if (WIFSIGNALED(status)) return "was ended by signal " + std::to_string(WTERMSIG(status));
      if (WEXITSTATUS(status) == cannot_start) return "could not be started";
      if (WEXITSTATUS(status) != 0) return "ended with exit code " + std::to_string(WEXITSTATUS(status));
      return "";
#endif
    }

    // The result in a cache file, if that is complete and belongs to this header
    std::optional<std::string> read_cached(const fs::path &path, const std::string &header)
    {
      std::string text = read_file(path);
      if (!text.starts_with(header) || !text.ends_with(end_marker)) return std::nullopt;
      return text.substr(header.size(), text.size() - header.size() - end_marker.size());
    }
  } // namespace

  FormRunner::FormRunner(FormOptions options) : options_(std::move(options))
  {
    if (options_.directory.empty()) loud_throw("FormOptions::directory is empty.");
    // The processes work in other folders
    options_.directory = fs::absolute(options_.directory);
    if (options_.executable.find('/') != std::string::npos)
      options_.executable = fs::absolute(options_.executable).string();
    if (options_.processes <= 0)
      options_.processes = std::max(1, static_cast<int>(std::thread::hardware_concurrency()) / 2);
    make_directory(options_.directory / "cache");

    const fs::path work = make_work_directory(options_.directory);
    const std::string failure = run_process({options_.executable, "-v"}, work, "log.txt");
    const std::string output = read_file(work / "log.txt");
    fs::remove_all(work);
    version_ = output.substr(0, output.find('\n'));
    if (!failure.empty())
      throw InputError("Cannot run FORM: '" + options_.executable + "' " + failure +
                       ". Is it installed and on the PATH?" + tail(output, 10));
    if (version_.find("FORM") == std::string::npos)
      throw InputError("'" + options_.executable + "' is not FORM: its version is \"" + version_ + "\".");
  }

  std::vector<std::string> FormRunner::run(std::span<const FormProgram> programs) const
  {
    std::map<std::string_view, std::size_t> first; // a program text: the first program that has it
    std::vector<std::size_t> distinct;
    for (std::size_t i = 0; i < programs.size(); ++i)
      if (first.emplace(programs[i].text, i).second) distinct.push_back(i);

    std::vector<std::string> results(programs.size());
    std::atomic<bool> failed = false;
    ParallelGuard guard;
#pragma omp parallel for schedule(dynamic) num_threads(options_.processes)
    for (std::size_t n = 0; n < distinct.size(); ++n) {
      if (failed) continue;
      guard.run([&] {
        try {
          results[distinct[n]] = result_of(programs[distinct[n]]);
        } catch (...) {
          failed = true;
          throw;
        }
      });
    }
    guard.rethrow();
    for (std::size_t i = 0; i < programs.size(); ++i)
      if (const std::size_t source = first.at(programs[i].text); source != i) results[i] = results[source];
    return results;
  }

  std::string FormRunner::result_of(const FormProgram &program) const
  {
    // The program is part of the cache file, so programs with the same hash are not mixed up
    const std::string header = version_ + "\n" + program.text + "\n* result\n";
    const fs::path cached = options_.directory / "cache" / (hash(header) + ".txt");
    if (auto result = read_cached(cached, header)) return *std::move(result);

    const fs::path work = make_work_directory(options_.directory);
    write_file(work / "program.frm", program.text + "\n#write <result> \"* complete\"\n.end\n");
    std::string failure =
        run_process({options_.executable, "-q", "-t", ".", "-ts", ".", "program.frm"}, work, "log.txt");
    std::string result = read_file(work / "result");
    if (failure.empty() && !result.ends_with(end_marker)) failure = "ended without having written all of its result";
    if (!failure.empty())
      throw std::runtime_error("FORM " + failure + " for " + program.name + ". Its files are in " + work.string() +
                               "; the end of its output is:" + tail(read_file(work / "log.txt"), 10));

    // First under another name, so that no other process reads an incomplete file
    write_file(work / "cached", header + result);
    fs::rename(work / "cached", cached);
    fs::remove_all(work);
    result.resize(result.size() - end_marker.size());
    return result;
  }
} // namespace FunKit
