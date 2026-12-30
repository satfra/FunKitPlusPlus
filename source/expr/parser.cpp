#include "expr/parser.hpp"

#include <cctype>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace FunKit
{
  namespace
  {
    enum class Tok : std::uint8_t {
      Integer,
      Decimal,
      Symbol,
      Pattern,
      Plus,
      Minus,
      Star,
      Slash,
      Caret,
      LParen,
      RParen,
      LBracket,
      RBracket,
      LBrace,
      RBrace,
      Comma,
      End
    };

    struct Token {
      Tok kind;
      std::string text;
      std::size_t offset;
    };

    // Bound on nested parentheses, brackets, signs and powers: deeper nesting is certainly not a
    // hand-written expression, and the bound keeps the recursive descent from overflowing the stack
    constexpr int max_depth = 200;

    [[noreturn]] void fail(std::string_view source, std::size_t offset, const std::string &message)
    {
      std::size_t line = 1, line_start = 0;
      for (std::size_t i = 0; i < offset && i < source.size(); ++i)
        if (source[i] == '\n') {
          ++line;
          line_start = i + 1;
        }
      std::size_t line_end = source.find('\n', line_start);
      if (line_end == std::string_view::npos) line_end = source.size();
      const std::size_t column = offset - line_start + 1;
      throw ParseError(message + " at line " + std::to_string(line) + ", column " + std::to_string(column) + ":\n  " +
                           std::string(source.substr(line_start, line_end - line_start)) + "\n  " +
                           std::string(column - 1, ' ') + "^",
                       offset, line, column);
    }

    bool is_digit(char c) { return std::isdigit(static_cast<unsigned char>(c)) != 0; }
    bool is_symbol_start(char c) { return std::isalpha(static_cast<unsigned char>(c)) != 0 || c == '$'; }
    bool is_symbol_char(char c) { return is_symbol_start(c) || is_digit(c); }

    std::vector<Token> tokenize(std::string_view source)
    {
      std::vector<Token> tokens;
      std::size_t pos = 0;
      const auto at = [&](std::size_t i) { return i < source.size() ? source[i] : '\0'; };

      while (true) {
        // Whitespace and (* nested comments *)
        while (pos < source.size()) {
          if (std::isspace(static_cast<unsigned char>(source[pos]))) {
            ++pos;
          } else if (at(pos) == '(' && at(pos + 1) == '*') {
            const std::size_t start = pos;
            int depth = 0;
            do {
              if (pos >= source.size()) fail(source, start, "unterminated comment");
              if (at(pos) == '(' && at(pos + 1) == '*') {
                ++depth;
                pos += 2;
              } else if (at(pos) == '*' && at(pos + 1) == ')') {
                --depth;
                pos += 2;
              } else
                ++pos;
            } while (depth > 0);
          } else
            break;
        }
        if (pos >= source.size()) break;

        const std::size_t start = pos;
        const char c = source[pos];
        if (is_digit(c) || (c == '.' && is_digit(at(pos + 1)))) {
          while (is_digit(at(pos)))
            ++pos;
          Tok kind = Tok::Integer;
          if (at(pos) == '.') {
            ++pos;
            if (!is_digit(at(pos))) fail(source, start, "malformed number");
            while (is_digit(at(pos)))
              ++pos;
            kind = Tok::Decimal;
          }
          if (at(pos) == '.') fail(source, start, "malformed number");
          tokens.push_back({kind, std::string(source.substr(start, pos - start)), start});
        } else if (is_symbol_start(c)) {
          bool dotted = false;
          while (is_symbol_char(at(pos)) || (at(pos) == '.' && is_symbol_start(at(pos + 1)))) {
            dotted = dotted || at(pos) == '.';
            ++pos;
          }
          Tok kind = Tok::Symbol;
          std::string name(source.substr(start, pos - start));
          if (at(pos) == '_') {
            if (dotted) fail(source, start, "the name of a pattern has no '.'");
            ++pos;
            if (at(pos) == '_' || is_symbol_char(at(pos)))
              fail(source, start, "only plain patterns such as x_ are supported");
            kind = Tok::Pattern;
          }
          tokens.push_back({kind, std::move(name), start});
        } else if ((c == '-' || c == '+') && at(pos + 1) == c) {
          fail(source, start,
               std::string("'") + c + c + "' is not supported; write '" + c + " " + c + "x' for two signs");
        } else {
          Tok kind;
          switch (c) {
          case '+':
            kind = Tok::Plus;
            break;
          case '-':
            kind = Tok::Minus;
            break;
          case '*':
            kind = Tok::Star;
            break;
          case '/':
            kind = Tok::Slash;
            break;
          case '^':
            kind = Tok::Caret;
            break;
          case '(':
            kind = Tok::LParen;
            break;
          case ')':
            kind = Tok::RParen;
            break;
          case '[':
            kind = Tok::LBracket;
            break;
          case ']':
            kind = Tok::RBracket;
            break;
          case '{':
            kind = Tok::LBrace;
            break;
          case '}':
            kind = Tok::RBrace;
            break;
          case ',':
            kind = Tok::Comma;
            break;
          default:
            fail(source, start, std::string("unexpected character '") + c + "'");
          }
          ++pos;
          tokens.push_back({kind, std::string(1, c), start});
        }
      }
      tokens.push_back({Tok::End, "", source.size()});
      return tokens;
    }

    class Parser
    {
    public:
      explicit Parser(std::string_view text) : source(text), tokens(tokenize(text)) {}

      Ast parse()
      {
        Ast result = expr();
        if (peek().kind != Tok::End) unexpected();
        return result;
      }

    private:
      std::string_view source;
      std::vector<Token> tokens;
      std::size_t next = 0;
      int depth = 0;

      // Counts the nesting depth of the recursion while in scope
      struct Nested {
        Parser &parser;
        explicit Nested(Parser &owner) : parser(owner)
        {
          if (++parser.depth > max_depth) parser.fail_here("expression nested too deeply");
        }
        ~Nested() { --parser.depth; }
      };

      const Token &peek() const { return tokens[next]; }
      Token take() { return tokens[next++]; }
      bool accept(Tok kind)
      {
        if (peek().kind != kind) return false;
        ++next;
        return true;
      }

      [[noreturn]] void fail_here(const std::string &message) { fail(source, peek().offset, message); }
      [[noreturn]] void unexpected()
      {
        if (peek().kind == Tok::End) fail_here("unexpected end of input");
        fail_here("unexpected '" + peek().text + "'");
      }
      void expect(Tok kind, const char *what)
      {
        if (!accept(kind)) fail_here(std::string("expected '") + what + "'");
      }

      static Ast node(AstKind kind, std::size_t offset, std::vector<Ast> children = {})
      {
        Ast ast;
        ast.kind = kind;
        ast.offset = offset;
        ast.children = std::move(children);
        return ast;
      }

      // -x; on a number literal the sign becomes part of the literal
      static Ast negate(Ast x, std::size_t offset)
      {
        if (x.kind == AstKind::Integer || x.kind == AstKind::Decimal) {
          x.text = x.text.front() == '-' ? x.text.substr(1) : "-" + x.text;
          x.offset = offset;
          return x;
        }
        return node(AstKind::Neg, offset, {std::move(x)});
      }

      // Tokens that can begin a factor written next to the previous one, as in "2 x"
      bool starts_factor() const
      {
        switch (peek().kind) {
        case Tok::Integer:
        case Tok::Decimal:
        case Tok::Symbol:
        case Tok::Pattern:
        case Tok::LParen:
        case Tok::LBrace:
          return true;
        default:
          return false;
        }
      }

      Ast expr()
      {
        const Nested nested(*this);
        return sum();
      }

      Ast sum()
      {
        Ast first = product();
        if (peek().kind != Tok::Plus && peek().kind != Tok::Minus) return first;
        Ast plus = node(AstKind::Plus, first.offset);
        plus.children.push_back(std::move(first));
        while (peek().kind == Tok::Plus || peek().kind == Tok::Minus) {
          const Token op = take();
          Ast term = product();
          plus.children.push_back(op.kind == Tok::Minus ? negate(std::move(term), op.offset) : std::move(term));
        }
        return plus;
      }

      Ast product()
      {
        Ast first = unary();
        std::vector<Ast> factors;
        while (true) {
          if (accept(Tok::Star))
            factors.push_back(unary());
          else if (peek().kind == Tok::Slash) {
            const std::size_t offset = take().offset;
            Ast minus_one = node(AstKind::Integer, offset);
            minus_one.text = "-1";
            factors.push_back(node(AstKind::Power, offset, {unary(), std::move(minus_one)}));
          } else if (starts_factor())
            factors.push_back(power());
          else
            break;
        }
        if (factors.empty()) return first;
        Ast times = node(AstKind::Times, first.offset);
        times.children.push_back(std::move(first));
        for (auto &factor : factors)
          times.children.push_back(std::move(factor));
        return times;
      }

      Ast unary()
      {
        if (peek().kind == Tok::Minus) {
          const Nested nested(*this);
          const std::size_t offset = take().offset;
          return negate(unary(), offset);
        }
        if (accept(Tok::Plus)) {
          const Nested nested(*this);
          return unary();
        }
        return power();
      }

      Ast power()
      {
        Ast base = postfix();
        if (!accept(Tok::Caret)) return base;
        const Nested nested(*this);
        const std::size_t offset = base.offset;
        return node(AstKind::Power, offset, {std::move(base), unary()});
      }

      Ast postfix()
      {
        Ast result = atom();
        while (accept(Tok::LBracket)) {
          const std::size_t offset = result.offset;
          std::vector<Ast> children;
          children.push_back(std::move(result));
          arguments(Tok::RBracket, "]", children);
          result = node(AstKind::Call, offset, std::move(children));
        }
        return result;
      }

      Ast atom()
      {
        const Token &token = peek();
        switch (token.kind) {
        case Tok::Integer:
        case Tok::Decimal:
        case Tok::Symbol:
        case Tok::Pattern: {
          const AstKind kind = token.kind == Tok::Integer   ? AstKind::Integer
                               : token.kind == Tok::Decimal ? AstKind::Decimal
                               : token.kind == Tok::Symbol  ? AstKind::Symbol
                                                            : AstKind::Pattern;
          Ast ast = node(kind, token.offset);
          ast.text = take().text;
          return ast;
        }
        case Tok::LParen: {
          take();
          Ast inner = expr();
          expect(Tok::RParen, ")");
          return inner;
        }
        case Tok::LBrace: {
          const std::size_t offset = take().offset;
          std::vector<Ast> elements;
          arguments(Tok::RBrace, "}", elements);
          return node(AstKind::List, offset, std::move(elements));
        }
        default:
          unexpected();
        }
      }

      // Comma-separated expressions up to and including the closing token; the opening one is consumed
      void arguments(Tok close, const char *close_text, std::vector<Ast> &out)
      {
        if (accept(close)) return;
        do
          out.push_back(expr());
        while (accept(Tok::Comma));
        expect(close, close_text);
      }
    };
  } // namespace

  Ast parse_expr(std::string_view text) { return Parser(text).parse(); }

  bool is_symbol_name(std::string_view text)
  {
    try {
      return text.find('.') == std::string_view::npos && parse_expr(text).kind == AstKind::Symbol;
    } catch (const ParseError &) {
      return false;
    }
  }
} // namespace FunKit
