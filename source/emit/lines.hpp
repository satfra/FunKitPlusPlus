#pragma once

// Private header: puts C++ code into lines, used by the emitter.

#include <cstddef>
#include <string>
#include <string_view>

namespace FunKit
{
  /// @brief C++ code, line by line.
  class Lines
  {
  public:
    /// @brief Adds a line. A long one is broken at spaces, which is allowed anywhere in the code of a kernel; after a
    /// comma if there is one after the first quarter.
    void add(std::size_t indent, std::string_view line)
    {
      std::string start(indent, ' ');
      const std::string next = line.starts_with("//") ? start + "//     " : start + "    ";
      while (start.size() + line.size() > line_length) {
        const std::size_t longest = line_length - start.size();
        std::size_t space = line.rfind(' ', longest);
        if (const std::size_t comma = last_comma(line.substr(0, longest + 1)); comma > longest / 4) space = comma + 1;
        if (space == std::string_view::npos) space = line.find(' ');
        if (space == std::string_view::npos) break;
        text_ += start + std::string(line.substr(0, space)) + '\n';
        line.remove_prefix(space + 1);
        start = next;
      }
      text_ += (line.empty() ? "" : start + std::string(line)) + '\n';
    }

    /// @brief Adds all lines of other code.
    void add(const Lines &lines) { text_ += lines.text_; }

    /// @brief The code.
    const std::string &text() const { return text_; }

  private:
    static constexpr std::size_t line_length = 120;
    std::string text_;

    // The last comma before a space that is not between template arguments, or 0
    static std::size_t last_comma(std::string_view line)
    {
      std::size_t comma = 0;
      int depth = 0;
      for (std::size_t i = 0; i + 1 < line.size(); ++i) {
        if (line[i] == '<') ++depth;
        if (line[i] == '>') --depth;
        if (depth == 0 && line[i] == ',' && line[i + 1] == ' ') comma = i;
      }
      return comma;
    }
  };
} // namespace FunKit
