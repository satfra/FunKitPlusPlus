#pragma once

// Private header: pieces of C++ expressions, used by the emitter.

#include <array>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <string>
#include <string_view>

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

  /**
   * @brief A constant: a fraction with exactly this value, e.g. "2. / 3.", or else cpp_number().
   *
   * It is a fraction if its denominator is at most 1000 and this is shorter. The compiler computes it, unless it comes
   * after another factor: x * 2. / 3. has a division, see as_later_factor().
   */
  inline CppCode cpp_constant(double value, NumberType type)
  {
    std::string text = cpp_number(value, type);
    const auto precedence = [&](Precedence of_positive) { return value < 0 ? Precedence::Product : of_positive; };
    if (text.size() > std::string_view("1. / 3.").size())
      for (int denominator = 2; denominator <= 1000; ++denominator) {
        const double numerator = std::round(value * denominator);
        if (numerator / denominator != value) continue;
        std::string fraction = cpp_number(numerator, type) + " / " + cpp_number(denominator, type);
        if (fraction.size() >= text.size()) break;
        return {std::move(fraction), precedence(Precedence::Product)};
      }
    return {std::move(text), precedence(Precedence::Atom)};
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

  /// @brief The text as a factor after another one. A fraction at its start stays together: x * (2. / 3. * y).
  inline std::string as_later_factor(const CppCode &code)
  {
    const std::size_t end = code.text.find_first_not_of("-0123456789.f");
    const bool fraction = code.precedence == Precedence::Product && end != std::string::npos && end > 0 &&
                          code.text.compare(end, 3, " / ") == 0 &&
                          std::isdigit(static_cast<unsigned char>(code.text[end + 3]));
    return fraction ? "(" + code.text + ")" : in_product(code);
  }

  /// @brief The text as a denominator.
  inline std::string as_atom(const CppCode &code)
  {
    return code.precedence >= Precedence::Parentheses ? code.text : "(" + code.text + ")";
  }
} // namespace FunKit
