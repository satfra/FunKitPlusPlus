#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <unistd.h>
#include <vector>

#include "exceptions.hpp"
#include "trace/form_runner.hpp"

using Catch::Matchers::ContainsSubstring;
using FunKit::FormProgram;
using FunKit::FormRunner;
namespace fs = std::filesystem;

namespace
{
  // An empty folder for one test case, removed at its end
  struct Folder {
    fs::path path = fs::temp_directory_path() / ("funkit form " + std::to_string(getpid()));
    Folder()
    {
      fs::remove_all(path);
      fs::create_directories(path);
    }
    ~Folder() { fs::remove_all(path); }
    Folder(const Folder &) = delete;
    Folder &operator=(const Folder &) = delete;

    std::size_t count(const std::string &prefix, const std::string &below = "") const
    {
      return static_cast<std::size_t>(
          std::ranges::count_if(fs::directory_iterator(path / below), [&](const auto &entry) {
            return entry.path().filename().string().starts_with(prefix);
          }));
    }
    // An executable shell script
    std::string script(const std::string &name, const std::string &text) const
    {
      std::ofstream(path / name) << "#!/bin/sh\n" << text << "\n";
      fs::permissions(path / name, fs::perms::owner_all);
      return (path / name).string();
    }
  };

  FormRunner runner(const Folder &folder, int processes = 4)
  {
    try {
      return FormRunner({"form", folder.path / "form", processes});
    } catch (const FunKit::InputError &) {
      SKIP("FORM is not installed");
    }
  }

  // Expands a power, and leaves a mark in the folder each time it runs
  FormProgram power(const Folder &folder, int n)
  {
    const std::string number = std::to_string(n);
    return {"the power " + number, "#-\nSymbol x;\nLocal F = (1 + x)^" + number + ";\n.sort\n#system mktemp \"" +
                                       folder.path.string() + "/ran-XXXXXX\" > /dev/null\n#write <result> \"%E\", F\n"};
  }
} // namespace

TEST_CASE("FORM runs a program", "[trace][form]")
{
  const Folder folder;
  const FormRunner form = runner(folder);
  REQUIRE_THAT(form.version(), ContainsSubstring("FORM"));
  REQUIRE(form.run(std::vector{power(folder, 2)}) == std::vector<std::string>{"1 + 2*x + x^2\n"});
  REQUIRE(form.run(std::vector<FormProgram>{}).empty());
  // Its work files are gone
  REQUIRE(folder.count("", "form") == 1);
  REQUIRE(folder.count("", "form/cache") == 1);
}

TEST_CASE("FORM runs several programs, equal ones once", "[trace][form]")
{
  const Folder folder;
  const FormRunner form = runner(folder);
  std::vector<FormProgram> programs;
  for (int n = 0; n < 20; ++n)
    programs.push_back(power(folder, n % 10));
  const std::vector<std::string> results = form.run(programs);
  REQUIRE(results.size() == 20);
  REQUIRE(results[0] == "1\n");
  REQUIRE(results[1] == "1 + x\n");
  REQUIRE(results[13] == "1 + 3*x + 3*x^2 + x^3\n");
  REQUIRE(folder.count("ran-") == 10);
}

TEST_CASE("FORM programs run at the same time, but not more than allowed", "[trace][form]")
{
  const Folder folder;
  // Each program notes how many are running
  std::vector<FormProgram> programs;
  for (int n = 0; n < 6; ++n) {
    const std::string file = "on-" + std::to_string(n);
    programs.push_back({file, "#-\n#system cd \"" + folder.path.string() + "\"; touch " + file +
                                  "; sleep 0.2; ls | grep -c on- >> counts; sleep 0.05; rm " + file + "\n"});
  }
  runner(folder, 3).run(programs);
  std::vector<int> running;
  std::ifstream counts(folder.path / "counts");
  for (int count = 0; counts >> count;)
    running.push_back(count);
  REQUIRE(running.size() == 6);
  REQUIRE(std::ranges::max(running) > 1);
  REQUIRE(std::ranges::max(running) <= 3);
}

TEST_CASE("Results of FORM are cached", "[trace][form]")
{
  const Folder folder;
  const std::vector programs{power(folder, 2)};
  const auto result = runner(folder).run(programs);
  REQUIRE(runner(folder).run(programs) == result);
  REQUIRE(folder.count("ran-") == 1);

  // The name does not matter, the text does
  REQUIRE(runner(folder).run(std::vector{FormProgram{"other", programs[0].text}}) == result);
  REQUIRE(folder.count("ran-") == 1);
  REQUIRE(runner(folder).run(std::vector{FormProgram{"other", programs[0].text + "* a comment\n"}}) == result);
  REQUIRE(folder.count("ran-") == 2);

  // An incomplete file, or one of another program, is not used
  for (const std::string text : {"", "cut", "FORM\nsomething else\n* result\n7\n* complete\n"}) {
    fs::remove_all(folder.path / "form/cache");
    REQUIRE(runner(folder).run(programs) == result);
    const fs::path file = fs::directory_iterator(folder.path / "form/cache")->path();
    if (text == "cut")
      fs::resize_file(file, fs::file_size(file) - 1);
    else
      std::ofstream(file) << text;
    const auto before = folder.count("ran-");
    REQUIRE(runner(folder).run(programs) == result);
    REQUIRE(folder.count("ran-") == before + 1);
  }
}

TEST_CASE("Errors of FORM are reported", "[trace][form]")
{
  const Folder folder;
  const FormRunner form = runner(folder);
  const auto fails = [&](const std::string &text, const std::string &how, const std::string &output) {
    const auto kept = folder.count("run-", "form");
    REQUIRE_THROWS_WITH(form.run(std::vector{FormProgram{"diagram 2", text}}),
                        ContainsSubstring("FORM " + how + " for diagram 2. Its files are in ") &&
                            ContainsSubstring(output));
    REQUIRE(folder.count("run-", "form") == kept + 1);
    REQUIRE(folder.count("", "form/cache") == 0);
  };
  fails("#-\nSymbol x;\nLocal F = x + y;\n.sort\n", "ended with exit code 1", "Line 3 --> Undeclared variable y");
  fails("#-\nLocal F = 1/(2 - 2);\n.sort\n", "ended with exit code 1", "Division by zero");
  fails("#-\n#system kill -KILL $PPID\n", "was ended by signal 9", "");
  // FORM is content, but the end of the result is missing
  fails("#-\n#write <result> \"half\"\n.end\n", "ended without having written all of its result", "");

  // One error is enough to stop, and complete results are kept
  std::vector<FormProgram> programs{power(folder, 1), {"bad", "#-\nLocal F = y;\n.sort\n"}};
  for (int n = 2; n < 30; ++n)
    programs.push_back(power(folder, n));
  REQUIRE_THROWS_WITH(FormRunner({"form", folder.path / "form", 1}).run(programs), ContainsSubstring("for bad."));
  REQUIRE(folder.count("ran-") == 1);
  REQUIRE(folder.count("", "form/cache") == 1);
}

TEST_CASE("An executable that is not FORM is an error", "[trace][form]")
{
  const Folder folder;
  const auto fails = [&](const std::string &executable, const std::string &message) {
    try {
      const FormRunner form({executable, folder.path / "form"});
      FAIL("no error");
    } catch (const FunKit::InputError &error) {
      REQUIRE_THAT(error.what(), ContainsSubstring(message));
    }
  };
  fails("funkit-no-such-program", "'funkit-no-such-program' could not be started");
  fails(folder.script("other", "echo version 3"), "is not FORM: its version is \"version 3\"");
  fails(folder.script("broken", "echo no licence; exit 4"), "ended with exit code 4");

  // Another version has its own results
  runner(folder); // skips without FORM
  const std::vector programs{power(folder, 2)};
  const auto real = runner(folder).run(programs);
  const std::string newer = folder.script("newer", "[ \"$1\" = -v ] && echo FORM 99 && exit\nexec form \"$@\"");
  const FormRunner form({newer, folder.path / "form"});
  REQUIRE(form.version() == "FORM 99");
  REQUIRE(form.run(programs) == real);
  REQUIRE(folder.count("ran-") == 2);
}
