#pragma once

// Private header: pieces of C++ expressions, used by the emitter.

#include <array>
#include <charconv>
#include <cstdint>
#include <string>

#include "emit/diffrg_settings.hpp"

namespace FunKit
{
  /// @brief How tightly the outermost operation of an expression binds, from weak to strong.
  enum class Precedence : std::uint8_t {
    Sum,         ///< a + b
    Product,     ///< a * b, a / b or -a
    Parentheses, ///< (...)
    Atom,        ///< a name, a number or a call
  };

  /// @brief A C++ expression.
  struct CppCode {
    std::string text;                         ///< the expression
    Precedence precedence = Precedence::Atom; ///< its outermost operation
    int cost = 0;                             ///< about how many operations it has
  };

  /// @brief The C++ name of a number type.
  inline std::string cpp_name(NumberType type) { return type == NumberType::Float ? "float" : "double"; }

  /// @brief A number as a literal: a double with exactly this value, e.g. "2.", or the float next to it, e.g. "2.f".
  inline std::string cpp_number(double value, NumberType type)
  {
    std::array<char, 32> buffer;
    const auto end = std::to_chars(buffer.data(), buffer.data() + buffer.size(), value).ptr;
    std::string text(buffer.data(), end);
    if (text.find_first_of(".e") == std::string::npos) text += '.';
    if (type == NumberType::Float) text += 'f';
    return text;
  }

  /// @brief The text as a whole expression or argument, where outer parentheses are not needed.
  inline std::string alone(const CppCode &code)
  {
    return code.precedence == Precedence::Parentheses ? code.text.substr(1, code.text.size() - 2) : code.text;
  }

  /// @brief The text as a factor or a subtrahend.
  inline std::string in_product(const CppCode &code)
  {
    return code.precedence == Precedence::Sum ? "(" + code.text + ")" : code.text;
  }

  /// @brief The text as a denominator.
  inline std::string as_atom(const CppCode &code)
  {
    return code.precedence >= Precedence::Parentheses ? code.text : "(" + code.text + ")";
  }
} // namespace FunKit
