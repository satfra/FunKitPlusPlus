#pragma once

#include <cstddef>
#include <string>
#include <string_view>

#include "exceptions.hpp"
#include "expr/ast.hpp"

namespace FunKit
{
  /// @brief A syntax error. what() quotes the offending source line and marks the column with a caret.
  class ParseError : public InputError
  {
  public:
    /// @brief An error with the given message at byte `at`, which is `at_line`:`at_column` of the source.
    ParseError(const std::string &message, std::size_t at, std::size_t at_line, std::size_t at_column)
        : InputError(message), offset(at), line(at_line), column(at_column)
    {
    }

    std::size_t offset; ///< byte position in the source text
    std::size_t line;   ///< line of the error, counting from 1
    std::size_t column; ///< column of the error, counting from 1
  };

  /**
   * @brief Parse one expression of the expression language.
   *
   * The language has numbers, symbols, patterns x_, calls f[...], lists {...}, the operators + - * / ^,
   * multiplication by juxtaposition ("2 x") and (* nested comments *). ^ binds tightest and is
   * right-associative, then signs, then products, then sums. Newlines are plain whitespace, since an input
   * is a single expression. A symbol may consist of several names with dots in between, e.g. ZA.proj.
   *
   * @throws ParseError on a syntax error, including nesting deeper than 200 levels.
   */
  Ast parse_expr(std::string_view text);

  /// @brief Whether `text` is exactly one symbol of the language, such as "Nc" (not "col-our", "2x", "x_" or "a.b").
  bool is_symbol_name(std::string_view text);
} // namespace FunKit
