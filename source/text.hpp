#pragma once

// Private header: helpers for texts, used by the output and the error messages.

#include <functional>
#include <ranges>
#include <string>
#include <string_view>

#include "exceptions.hpp"

namespace FunKit
{
  /**
   * @brief The items as one text, with a separator between them, e.g. "1, 2, 3".
   * @param items the items, in order
   * @param separator what to write between two items
   * @param text the text of an item: a function or a member, e.g. &Label::name. Without it, the items are texts.
   */
  template <std::ranges::input_range Range, typename Text = std::identity>
  std::string join(Range &&items, std::string_view separator, Text text = {})
  {
    std::string result;
    bool first = true;
    for (auto &&item : items) {
      if (!first) result += separator;
      first = false;
      result += std::invoke(text, item);
    }
    return result;
  }

  /// @brief The numbers as one text, with a separator between them.
  template <std::ranges::input_range Range> std::string join_numbers(Range &&numbers, std::string_view separator)
  {
    return join(numbers, separator, [](const auto number) { return std::to_string(number); });
  }

  /// @brief Calls f and returns its result; the message of an InputError it throws is prefixed by `where`.
  template <typename F> auto prefixed(const std::string &where, F &&f)
  {
    try {
      return f();
    } catch (const InputError &error) {
      throw InputError(where + error.what());
    }
  }
} // namespace FunKit
