#pragma once

// Private header: the public interface is parse.hpp.

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <string>
#include <string_view>

#include "core.hpp"
#include "exceptions.hpp"
#include "expr/rational.hpp"

#include "../text.hpp"
#include "nlohmann/json.hpp"

/// @brief Reading an input file: the tree it is read into, typed access to it, and a reader for each of its parts.
///
/// In the accessors, `what` names the value in errors, e.g. "'debug'". They throw an InputError that quotes the value
/// if it has the wrong type.
namespace FunKit::input
{
  /// @brief The tree an input file is read into. TOML is converted to it, so the same readers check both formats. The
  /// keys keep the order of the file.
  using json = nlohmann::ordered_json;

  /// @brief The value as text, for errors.
  inline std::string describe(const json &value) { return value.dump(); }

  /// @brief The value itself, which must be an array.
  inline const json &expect_array(const json &value, std::string_view what)
  {
    if (!value.is_array()) throw InputError(std::string(what) + " must be an array, got " + describe(value) + ".");
    return value;
  }
  /// @brief The value itself, which must be a table.
  inline const json &expect_object(const json &value, std::string_view what)
  {
    if (!value.is_object()) throw InputError(std::string(what) + " must be a table, got " + describe(value) + ".");
    return value;
  }
  /// @brief The value as a string.
  inline std::string as_string(const json &value, const std::string &what)
  {
    if (!value.is_string()) throw InputError(what + " must be a string, got " + describe(value) + ".");
    return value.get<std::string>();
  }
  /// @brief The value as a string that is not empty.
  inline std::string nonempty_string(const json &value, const std::string &what)
  {
    std::string text = as_string(value, what);
    if (text.empty()) throw InputError(what + " is empty.");
    return text;
  }
  /// @brief The value as an integer of 64 bits.
  inline std::int64_t as_int64(const json &value, const std::string &what)
  {
    if (!value.is_number_integer()) throw InputError(what + " must be an integer, got " + describe(value) + ".");
    if (value.is_number_unsigned() &&
        value.get<std::uint64_t>() > std::uint64_t(std::numeric_limits<std::int64_t>::max()))
      throw InputError(what + " " + describe(value) + " does not fit into 64 bits.");
    return value.get<std::int64_t>();
  }
  /// @brief The value as an integer of 32 bits.
  inline std::int32_t as_int32(const json &value, const std::string &what)
  {
    const std::int64_t integer = as_int64(value, what);
    if (integer < std::numeric_limits<std::int32_t>::min() || integer > std::numeric_limits<std::int32_t>::max())
      throw InputError(what + " " + describe(value) + " does not fit into 32 bits.");
    return static_cast<std::int32_t>(integer);
  }
  /// @brief The superindex of a leg: an integer other than 0, of at most 10^9 in magnitude.
  inline Idx as_sidx(const json &value, const std::string &what)
  {
    constexpr std::int64_t limit = 1'000'000'000;
    const std::int64_t sidx = as_int64(value, what);
    if (sidx == 0) throw InputError(what + " must not be 0: its sign says whether it is an upper or a lower one.");
    if (sidx < -limit || sidx > limit)
      throw InputError(what + " must lie between -" + std::to_string(limit) + " and " + std::to_string(limit) +
                       ", got " + describe(value) +
                       ": the superindices that derivatives add must still fit into 32 bits.");
    return static_cast<Idx>(sidx);
  }
  /// @brief The value as an exact number: an integer, a string such as "1/2", or a float that is exactly a fraction
  /// (see Rational::from_double).
  inline Rational as_rational(const json &value, const std::string &what)
  {
    if (value.is_number_integer()) return Rational(as_int64(value, what));
    try {
      if (value.is_string()) return Rational::parse(value.get<std::string>());
      if (value.is_number_float()) return Rational::from_double(value.get<double>());
    } catch (const InputError &error) {
      throw InputError(what + ": " + error.what());
    }
    throw InputError(what + " must be an integer or a fraction string such as \"1/2\", got " + describe(value) + ".");
  }
  /// @brief The value as a boolean.
  inline bool as_bool(const json &value, const std::string &what)
  {
    if (!value.is_boolean()) throw InputError(what + " must be a boolean, got " + describe(value) + ".");
    return value.get<bool>();
  }

  /// @brief Requires that the table has only keys from `allowed`; `where` names the table in the error.
  inline void check_keys(const json &table, std::initializer_list<std::string_view> allowed, const std::string &where)
  {
    for (const auto &[key, value] : table.items()) {
      if (std::find(allowed.begin(), allowed.end(), key) != allowed.end()) continue;
      throw InputError("Unknown key '" + key + "' in " + where + ". Allowed: " + join(allowed, ", ") + ".");
    }
  }

  /// @brief Requires that a name can also name a file: letters, digits and '_', starting with a letter. `what` says
  /// what is named, e.g. "basis name".
  inline void check_file_name(std::string_view name, const std::string &what)
  {
    bool valid = !name.empty() && std::isalpha(static_cast<unsigned char>(name[0]));
    for (char c : name)
      valid = valid && (std::isalnum(static_cast<unsigned char>(c)) || c == '_');
    if (!valid)
      throw InputError("The " + what + " '" + std::string(name) +
                       "' must consist of letters, digits and '_', starting with a letter.");
  }
  /// @brief Requires that the name of a basis can also name its file.
  inline void check_basis_name(std::string_view name) { check_file_name(name, "basis name"); }
} // namespace FunKit::input
