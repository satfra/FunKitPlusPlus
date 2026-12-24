#include "expr/ast.hpp"

namespace FunKit
{
  namespace
  {
    void append_full_form(const Ast &ast, std::string &out)
    {
      const auto bracketed = [&](const std::string &head, std::size_t first) {
        out += head + "[";
        for (std::size_t i = first; i < ast.children.size(); ++i) {
          if (i > first) out += ",";
          append_full_form(ast.children[i], out);
        }
        out += "]";
      };
      switch (ast.kind) {
      case AstKind::Integer:
      case AstKind::Decimal:
      case AstKind::Symbol:
        out += ast.text;
        break;
      case AstKind::Pattern:
        out += "Pattern[" + ast.text + ",Blank[]]";
        break;
      case AstKind::Call:
        append_full_form(ast.children[0], out);
        bracketed("", 1);
        break;
      case AstKind::Plus:
        bracketed("Plus", 0);
        break;
      case AstKind::Times:
        bracketed("Times", 0);
        break;
      case AstKind::Power:
        bracketed("Power", 0);
        break;
      case AstKind::Neg:
        out += "Times[-1,";
        append_full_form(ast.children[0], out);
        out += "]";
        break;
      case AstKind::List:
        bracketed("List", 0);
        break;
      }
    }

    // Operator levels, matching the grammar of parse_expr: where an operand appears decides which kinds
    // need parentheses there.
    enum class Level {
      Any,     // a whole expression: arguments, list elements, the top level
      Product, // a summand: everything but a sum
      Unary,   // a factor after '*' or '/', the first factor, an exponent, a sign's operand
      Factor,  // a factor written next to the previous one: as Unary, but no leading sign
      Postfix, // a power's base or a call's head: atoms and calls only
    };

    bool is_negative_literal(const Ast &ast)
    {
      return (ast.kind == AstKind::Integer || ast.kind == AstKind::Decimal) && ast.text.front() == '-';
    }

    // Integer -1, the exponent of a divisor
    bool is_minus_one(const Ast &ast) { return ast.kind == AstKind::Integer && ast.text == "-1"; }

    bool needs_parentheses(const Ast &ast, Level level)
    {
      switch (level) {
      case Level::Any:
        return false;
      case Level::Product:
        return ast.kind == AstKind::Plus;
      case Level::Unary:
        return ast.kind == AstKind::Plus || ast.kind == AstKind::Times;
      case Level::Factor:
        return ast.kind == AstKind::Plus || ast.kind == AstKind::Times || ast.kind == AstKind::Neg ||
               is_negative_literal(ast);
      case Level::Postfix:
        return ast.kind == AstKind::Plus || ast.kind == AstKind::Times || ast.kind == AstKind::Neg ||
               ast.kind == AstKind::Power || is_negative_literal(ast);
      }
      return true;
    }

    void append_text(const Ast &ast, Level level, std::string &out);

    void append_list(const std::vector<Ast> &items, std::size_t first, std::string &out)
    {
      for (std::size_t i = first; i < items.size(); ++i) {
        if (i > first) out += ", ";
        append_text(items[i], Level::Any, out);
      }
    }

    void append_text(const Ast &ast, Level level, std::string &out)
    {
      if (needs_parentheses(ast, level)) {
        out += "(";
        append_text(ast, Level::Any, out);
        out += ")";
        return;
      }
      switch (ast.kind) {
      case AstKind::Integer:
      case AstKind::Decimal:
      case AstKind::Symbol:
        out += ast.text;
        break;
      case AstKind::Pattern:
        out += ast.text + "_";
        break;
      case AstKind::Call:
        append_text(ast.children[0], Level::Postfix, out);
        out += "[";
        append_list(ast.children, 1, out);
        out += "]";
        break;
      case AstKind::List:
        out += "{";
        append_list(ast.children, 0, out);
        out += "}";
        break;
      case AstKind::Plus:
        append_text(ast.children[0], Level::Product, out);
        for (std::size_t i = 1; i < ast.children.size(); ++i) {
          const Ast &term = ast.children[i];
          if (term.kind == AstKind::Neg) {
            out += " - ";
            append_text(term.children[0], Level::Product, out);
          } else if (is_negative_literal(term))
            out += " - " + term.text.substr(1);
          else {
            out += " + ";
            append_text(term, Level::Product, out);
          }
        }
        break;
      case AstKind::Times:
        append_text(ast.children[0], Level::Unary, out);
        for (std::size_t i = 1; i < ast.children.size(); ++i) {
          const Ast &factor = ast.children[i];
          if (factor.kind == AstKind::Power && is_minus_one(factor.children[1])) {
            out += "/";
            append_text(factor.children[0], Level::Unary, out);
          } else {
            out += " ";
            append_text(factor, Level::Factor, out);
          }
        }
        break;
      case AstKind::Power:
        append_text(ast.children[0], Level::Postfix, out);
        out += "^";
        append_text(ast.children[1], Level::Unary, out);
        break;
      case AstKind::Neg: {
        out += "-";
        const std::size_t start = out.size();
        append_text(ast.children[0], Level::Unary, out);
        // "--" would read as one operator
        if (out.size() > start && out[start] == '-') out.insert(start, " ");
        break;
      }
      }
    }
  } // namespace

  std::string to_text(const Ast &ast)
  {
    std::string out;
    append_text(ast, Level::Any, out);
    return out;
  }

  std::string full_form(const Ast &ast)
  {
    std::string out;
    append_full_form(ast, out);
    return out;
  }
} // namespace FunKit
