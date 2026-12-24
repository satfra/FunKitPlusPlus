#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace FunKit
{
  /// @brief The kind of an Ast node; the comments say what Ast::text and Ast::children hold.
  enum class AstKind : std::uint8_t {
    Integer, ///< text: the digits, with a leading '-' for a negative literal
    Decimal, ///< text: as written, e.g. "1.5" or "-.5"
    Symbol,  ///< text: the name
    Pattern, ///< text: the name x of the pattern x_
    Call,    ///< children: the head, then the arguments
    Plus,    ///< children: the summands; a - b is Plus[a, Neg[b]]
    Times,   ///< children: the factors; a / b is Times[a, Power[b, -1]]
    Power,   ///< children: base and exponent
    Neg,     ///< children: the negated expression (a minus sign on a number literal is part of the literal)
    List,    ///< children: the elements
  };

  /**
   * @brief A node of the syntax tree of the expression language, as produced by parse_expr.
   *
   * The tree knows nothing about tensors or groups; that meaning is assigned when it is elaborated against
   * a theory. It exists only between parsing and elaboration and is kept afterwards for error messages,
   * so it stores names and number literals as text.
   */
  struct Ast {
    AstKind kind = AstKind::Symbol; ///< decides what text and children hold
    std::string text;               ///< name or number literal, see AstKind
    std::vector<Ast> children;      ///< operands, see AstKind
    std::size_t offset = 0;         ///< byte position in the source text
  };

  /// @brief Fully bracketed form, e.g. "Plus[a,Times[-1,b]]", with Neg written as Times[-1, x].
  std::string full_form(const Ast &ast);

  /**
   * @brief Readable text with the fewest parentheses, e.g. "a - b c", "I/2 (x + y)", "f[a, -b]".
   *
   * parse_expr(to_text(tree)) gives back every tree that parse_expr produces, so parentheses that carry
   * structure are kept: "a + (b + c)" stays nested, and a negative factor after the first is written
   * "a (-b)", since "a -b" would be a difference.
   */
  std::string to_text(const Ast &ast);
} // namespace FunKit
