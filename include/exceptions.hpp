#pragma once

#include "core.hpp"
#include <exception>
#include <stdexcept>
#include <string>

/// @brief Throws a std::runtime_error whose message starts with the place in the source: for wrong use of the library
/// and failed checks of its own results. Mistakes in the input are an InputError.
#define loud_throw(msg)                                                                                                \
  throw std::runtime_error(std::string("In ") + __FILE__ + ":" + std::to_string(__LINE__) + ":\n    " + msg);

namespace FunKit
{
  /// @brief A mistake in the input, which its author can fix. what() says what is wrong, not where in the source it
  /// was found.
  class InputError : public std::runtime_error
  {
  public:
    /// @brief An error with the given message.
    using std::runtime_error::runtime_error;
  };

  /// @brief Errors about the superindex of a leg.
  namespace Exc
  {
    /// @brief A superindex is 0, so it is neither an upper nor a lower one.
    class ZeroIndex : public std::exception
    {
    private:
      LegT leg;
      std::string msg;

    public:
      /// @brief The error for this leg.
      ZeroIndex(const LegT &wrong_leg);
      /// @brief The message, which names the superindex.
      const char *what() const noexcept override;
    };

    /// @brief An upper superindex was expected, but the leg has a lower one.
    class UpperIndex : public std::exception
    {
    private:
      LegT leg;
      std::string msg;

    public:
      /// @brief The error for this leg.
      UpperIndex(const LegT &wrong_leg);
      /// @brief The message, which names the superindex.
      const char *what() const noexcept override;
    };

    /// @brief A lower superindex was expected, but the leg has an upper one.
    class LowerIndex : public std::exception
    {
    private:
      LegT leg;
      std::string msg;

    public:
      /// @brief The error for this leg.
      LowerIndex(const LegT &wrong_leg);
      /// @brief The message, which names the superindex.
      const char *what() const noexcept override;
    };
  } // namespace Exc

  /// @brief Requires an upper superindex.
  /// @throws Exc::ZeroIndex, Exc::UpperIndex if it is 0 or a lower one
  void assert_upper_index(const LegT &leg);
  /// @brief Requires a lower superindex.
  /// @throws Exc::ZeroIndex, Exc::LowerIndex if it is 0 or an upper one
  void assert_lower_index(const LegT &leg);
  /// @brief Requires a superindex other than 0.
  /// @throws Exc::ZeroIndex if it is 0
  void assert_index(const LegT &leg);
} // namespace FunKit
