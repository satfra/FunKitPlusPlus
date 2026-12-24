#pragma once

#include <filesystem>
#include <span>
#include <string>
#include <vector>

namespace FunKit
{
  /// @brief How to run FORM.
  struct FormOptions {
    std::string executable = "form"; ///< a name on the PATH, or a path
    std::filesystem::path directory; ///< for the cache and the work files of FORM; created if needed
    /// How many FORM processes run at the same time; 0 for one per two hardware threads
    int processes = 0;
  };

  /**
   * @brief A FORM program that writes its result to the file `result`, with `\#write \<result\>`.
   *
   * It must end after a .sort and without .end, which FormRunner adds.
   */
  struct FormProgram {
    std::string name; ///< for errors, e.g. "the kernel ZA, diagram 2"
    std::string text; ///< the program
  };

  /**
   * @brief Runs FORM programs, several at the same time, and keeps their results in a cache.
   *
   * The cache is the folder `cache` of FormOptions::directory, with one file per program and version of FORM. It can be
   * deleted at any time. Each FORM process works in a folder of its own next to it, which also takes FORM's temporary
   * files, so nothing is written to /tmp. The folder is removed afterwards, unless the program failed.
   */
  class FormRunner
  {
  public:
    /**
     * @brief Finds out the version of FORM.
     * @throws InputError if the executable cannot be run or is not FORM
     * @throws std::runtime_error if the directory cannot be created
     */
    explicit FormRunner(FormOptions options);

    /**
     * @brief The results of the programs, in their order. A program that is given several times runs once.
     *
     * After an error, no further programs are started; the results of those that were completed stay in the cache.
     * @throws std::runtime_error if FORM reports an error, crashes, or ends without having written all of its result.
     * The message has the last lines FORM printed and names the folder with the program and FORM's output.
     */
    std::vector<std::string> run(std::span<const FormProgram> programs) const;

    /// @brief The version FORM reports, e.g. "FORM 5.0.0 (Jan 27 2026, v5.0.0)".
    const std::string &version() const { return version_; }

  private:
    FormOptions options_;
    std::string version_;

    std::string result_of(const FormProgram &program) const;
  };
} // namespace FunKit
