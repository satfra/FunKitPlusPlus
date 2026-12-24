#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <filesystem>
#include <fstream>
#include <unistd.h>

#include "funkit.hpp"

TEST_CASE("Index assertions", "[exceptions]")
{
  const FunKit::LegT upper = {0, 1};
  const FunKit::LegT lower = {0, -1};
  const FunKit::LegT zero = {0, 0};

  REQUIRE_NOTHROW(FunKit::assert_upper_index(upper));
  REQUIRE_THROWS_AS(FunKit::assert_upper_index(zero), FunKit::Exc::ZeroIndex);
  REQUIRE_THROWS_AS(FunKit::assert_upper_index(lower), FunKit::Exc::UpperIndex);

  REQUIRE_NOTHROW(FunKit::assert_lower_index(lower));
  REQUIRE_THROWS_AS(FunKit::assert_lower_index(zero), FunKit::Exc::ZeroIndex);
  REQUIRE_THROWS_AS(FunKit::assert_lower_index(upper), FunKit::Exc::LowerIndex);

  REQUIRE_NOTHROW(FunKit::assert_index(upper));
  REQUIRE_NOTHROW(FunKit::assert_index(lower));
  REQUIRE_THROWS_AS(FunKit::assert_index(zero), FunKit::Exc::ZeroIndex);
}

TEST_CASE("Exception messages", "[exceptions]")
{
  REQUIRE_FALSE(std::string(FunKit::Exc::ZeroIndex({0, 0}).what()).empty());
  REQUIRE_FALSE(std::string(FunKit::Exc::UpperIndex({0, -1}).what()).empty());
  REQUIRE_FALSE(std::string(FunKit::Exc::LowerIndex({0, 1}).what()).empty());
}

TEST_CASE("Input errors and internal errors", "[exceptions]")
{
  using Catch::Matchers::Equals;
  using Catch::Matchers::Matches;
  const std::string path =
      (std::filesystem::temp_directory_path() / ("funkit_exceptions_test_" + std::to_string(getpid()) + ".toml"))
          .string();
  const auto read = [&](const std::string &text) {
    std::ofstream(path) << text;
    return FunKit::read_input(path);
  };
  const std::string phi = "[[fields.commuting]]\nname = \"phi\"\n";

  // A mistake in the input is reported without a place in the source
  REQUIRE_THROWS_AS(read("[[equation]]\nname = \"E\"\n" + phi), FunKit::InputError);
  REQUIRE_THROWS_WITH(read("[[equation]]\nname = \"E\"\n" + phi), Equals("In equation 'E': 'terms' is missing."));
  REQUIRE_THROWS_WITH(read("[[equation]]\nname = \"E\"\nterms = [ [ { prefactor = \"1/x\" } ] ]\n" + phi),
                      Catch::Matchers::ContainsSubstring("In equation 'E': 'prefactor': ") &&
                          Catch::Matchers::ContainsSubstring("'x'"));
  REQUIRE_THROWS_AS(read("[[equation]\n"), FunKit::InputError); // TOML syntax

  // A superindex used three times is found on reading
  REQUIRE_THROWS_WITH(read("[[equation]]\nname = \"E\"\nterms = [ [ { type = \"GammaN\", legs = [ [ \"phi\", 1 ], [ "
                           "\"phi\", -1 ], [ \"phi\", 1 ] ] } ] ]\n" +
                           phi),
                      Equals("In equation 'E': term 1 has the superindex 1 on 3 legs; a superindex must appear once "
                             "(open) or twice (closed)."));
  std::filesystem::remove(path);

  // An internal error names the place, as a path from cpplib on
  FunKit::Truncation truncation;
  REQUIRE_THROWS_WITH(truncation.finalize(), Matches("In cpplib/source/core\\.cpp:[0-9]+:\n    Truncation is not .*"));
  try {
    truncation.finalize();
  } catch (const std::exception &error) {
    REQUIRE(dynamic_cast<const FunKit::InputError *>(&error) == nullptr);
  }
}
