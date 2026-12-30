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
    /// @brief Adds a line. A long one is broken at spaces, which is allowed anywhere outside of quotes in the code of a
    /// kernel; after a comma if there is one after the first quarter.
    void add(std::size_t indent, std::string_view line)
    {
      std::string start(indent, ' ');
      const std::string next = line.starts_with("//") ? start + "//     " : start + "    ";
      while (start.size() + line.size() > line_length) {
        const std::size_t space = space_to_break_at(line, line_length - start.size());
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

    // The space after which the next line begins, or npos. The part before it has at most the `longest` length if that
    // is possible. Commas between template arguments do not count.
    static std::size_t space_to_break_at(std::string_view line, std::size_t longest)
    {
      std::size_t space = std::string_view::npos, after_comma = 0;
      int depth = 0;
      bool quoted = false;
      for (std::size_t i = 0; i < line.size() && (i <= longest || space == std::string_view::npos); ++i) {
        if (line[i] == '"') quoted = !quoted;
        if (quoted) continue;
        if (line[i] == '<') ++depth;
        if (line[i] == '>') --depth;
        if (line[i] != ' ') continue;
        space = i;
        if (depth == 0 && i > 0 && line[i - 1] == ',') after_comma = i;
      }
      return after_comma > longest / 4 + 1 ? after_comma : space;
    }
  };
} // namespace FunKit
