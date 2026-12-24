#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <string>
#include <utility>
#include <vector>

#include "expr/parser.hpp"
#include "form.hpp"
#include "funkit.hpp"
#include "theory/elaborate.hpp"
#include "trace/closed_term.hpp"
#include "trace/group_factors.hpp"
#include "trace/numtracer_group_factors.hpp"
#include "write_tmp.hpp"

using Catch::Matchers::ContainsSubstring;
using FunKit::ClosedTerm;
using Values = std::vector<std::pair<std::string, FunKit::Rational>>;

namespace
{
  // A theory with the groups of a test
  struct Fixture {
    FunKit::Setup setup;
    FunKit::ScalarPool pool;

    explicit Fixture(const std::string &groups)
        : setup(std::get<0>(FunKit::parse(write_tmp("funkit_numtracer_group_factors_test.toml",
                                                    "equation = [ { name = \"E\", terms = [ ] } ]\n" + groups)))),
          pool(setup.theory->pool)
    {
      if (!FunKit::has_numtracer()) SKIP("built without NumTracer");
    }

    std::vector<ClosedTerm> close(const std::vector<std::string> &texts)
    {
      std::vector<ClosedTerm> terms;
      for (const std::string &text : texts)
        for (const ClosedTerm &term :
             FunKit::close(std::vector{FunKit::Elaborator(*setup.theory, {}, pool).tensor(FunKit::parse_expr(text))},
                           *setup.theory, pool))
          terms.push_back(term);
      return terms;
    }

    std::vector<std::string> texts(const std::vector<FunKit::ScalarId> &scalars) const
    {
      std::vector<std::string> result;
      for (const FunKit::ScalarId scalar : scalars)
        result.push_back(pool.to_text(scalar));
      return result;
    }

    std::vector<std::string> factors(const std::vector<std::string> &products, const Values &values = {})
    {
      return texts(numtracer_group_factors(close(products), *setup.theory, values, pool));
    }
  };

  std::string group(const std::string &name, const std::string &algebra, const std::string &rank,
                    const std::string &more = "")
  {
    return "[groups." + name + "]\nalgebra = \"" + algebra + "\"\nN = " + rank + "\n" + more;
  }

  const std::vector<std::string> products{
      "delta[a, b] T[a, i, j] T[b, j, i]",
      "T[a, i, i] T[a, j, j]",
      "f[a, b, c] f[a, b, c]",
      "f[a, b, c] f[b, a, c]",
      "f[a, a, b] T[b, i, i]",
      "d[a, b, c] d[a, b, c]",
      "f[a, b, c] d[a, b, c]",
      "f[a, b, c] T[a, i, j] T[b, j, k] T[c, k, i]",
      "d[a, b, c] T[a, i, j] T[b, j, k] T[c, k, i]",
      "T[a, i, j] T[b, j, k] T[a, k, l] T[b, l, i]",
      "T[a, i, j] T[b, j, k] T[c, k, l] T[a, l, m] T[b, m, n] T[c, n, i]",
      "f[a, b, c] f[c, d, e] f[e, g, h] f[h, d, m] f[m, a, n] f[n, g, b]",
      "f[a, b, e] f[e, c, d] T[a, i, j] T[b, j, k] T[c, k, l] T[d, l, i]",
      "d[a, b, e] f[e, c, d] f[a, c, g] d[g, b, d]",
      "delta[i, k] T[a, i, j] T[a, j, k]",
      "delta[k, i] delta[l, j] T[a, i, j] T[a, l, k]",
      // with transposed generators
      "T[a, i, j] T[a, i, j]",
      "T[a, i, j] T[b, j, k] T[a, l, k] T[b, l, i]",
      "delta[k, j] T[a, i, j] T[b, l, k] T[c, l, i] f[a, b, c]",
      "T[a, i, j] T[b, k, j] T[c, k, i] d[a, b, c]",
  };
} // namespace

TEST_CASE("NumTracer and FORM give the same group factors", "[trace][numtracer_group_factors]")
{
  for (const int N : {2, 3, 4, 5}) {
    INFO("N = " << N);
    Fixture f(group("G", "SU", std::to_string(N)));
    const auto terms = f.close(products);
    REQUIRE(terms.size() == products.size());
    const auto expected = group_factors(terms, *f.setup.theory, form(), f.pool);
    CHECK(f.texts(numtracer_group_factors(terms, *f.setup.theory, {}, f.pool)) == f.texts(expected));

    Fixture symbolic(group("G", "SU", "\"Nc\""));
    CHECK(symbolic.factors(products, {{"Nc", FunKit::Rational(N)}}) == f.texts(expected));
  }
}

TEST_CASE("NumTracer and FORM agree on eps and components", "[trace][numtracer_group_factors]")
{
  const std::vector<std::string> any_rank{"T[a, 1, 2] T[a, 2, 1]",
                                          "T[a, 1, 1] T[a, 1, 1]",
                                          "T[a, 1, 1] T[a, 2, 2]",
                                          "T[a, 1, 2] T[a, 1, 2]",
                                          "delta[i, 1] T[a, i, j] T[a, j, 1]",
                                          "delta[i, 1] T[a, i, j] T[a, j, 2]",
                                          "delta[1, i] T[a, i, j] T[b, j, k] f[a, b, c] T[c, k, 1]"};
  const std::vector<std::vector<std::string>> with_eps{
      {"eps[i, j] eps[i, j]", "eps[i, j] eps[j, i]", "eps[i, j] T[a, j, k] eps[k, l] T[a, i, l]",
       "eps[i, j] T[a, i, j] T[a, k, k]", "eps[1, 2]", "eps[2, 1]"},
      {"eps[i, j, k] eps[i, j, k]", "eps[i, j, k] eps[k, j, i]", "eps[i, j, k] eps[l, m, k] T[a, i, l] T[a, j, m]",
       "eps[i, j, k] eps[l, m, k] T[a, i, m] T[a, j, l]",
       "eps[i, j, k] eps[l, m, k] eps[i, n, o] eps[l, n, p] T[a, j, m] T[a, o, "
       "p]",
       "eps[i, j, k] T[a, i, j] T[b, k, l] T[c, m, n] f[a, b, c] eps[l, m, n]", "eps[1, 2, 3]", "eps[2, 1, 3]",
       "eps[1, 1, 2]", "eps[1, i, j] eps[1, i, j]", "eps[1, i, j] eps[k, 2, j] T[a, k, i] T[a, 1, 2]"},
      {"eps[G, i, j, k, l] eps[G, i, j, k, l]", "eps[G, i, j, k, l] eps[G, m, n, k, l] T[a, i, m] T[a, j, n]"}};
  for (const int N : {2, 3, 4}) {
    INFO("N = " << N);
    Fixture f(group("G", "SU", std::to_string(N), "explicit = true\n"));
    std::vector<std::string> all = any_rank;
    const auto &eps = with_eps[static_cast<std::size_t>(N - 2)];
    all.insert(all.end(), eps.begin(), eps.end());
    const auto terms = f.close(all);
    REQUIRE(terms.size() == all.size());
    CHECK(f.texts(numtracer_group_factors(terms, *f.setup.theory, {}, f.pool)) ==
          f.texts(group_factors(terms, *f.setup.theory, form(), f.pool)));
  }
}

TEST_CASE("NumTracer's group factors of several groups", "[trace][numtracer_group_factors]")
{
  Fixture f(group("G", "SU", "\"Nc\"") + group("H", "SU", "2") + "[groups.em]\nalgebra = \"U1\"\n");
  const Values values{{"Nc", FunKit::Rational(3)}};
  CHECK(f.factors({"T[G, a, i, j] T[G, a, j, i] f[H, x, y, z] f[H, x, y, z]", "3", "T[H, b, k, l] T[H, b, l, k]"},
                  values) == std::vector<std::string>{"24", "1", "3/2"});
  CHECK(f.factors({}, values).empty());
}

TEST_CASE("Group factors NumTracer does not compute", "[trace][numtracer_group_factors]")
{
  const auto error = [](const std::string &groups, const std::string &product, const Values &values = {}) {
    Fixture f(groups);
    try {
      f.factors({product}, values);
    } catch (const FunKit::InputError &e) {
      return std::string(e.what());
    }
    return std::string("no error");
  };
  CHECK_THAT(error(group("G", "SU", "\"Nc\""), "f[a, b, c] f[a, b, c]"),
             ContainsSubstring("Nc") && ContainsSubstring("'values'"));
  CHECK_THAT(error(group("G", "SU", "\"Nc\""), "f[a, b, c] f[a, b, c]", {{"Nc", FunKit::Rational(5, 2)}}),
             ContainsSubstring("5/2"));
  CHECK_THAT(error(group("G", "SO", "3"), "f[a, b, c] f[a, b, c]"),
             ContainsSubstring("'SO'") && ContainsSubstring("\"form\""));
  CHECK_THAT(error(group("G", "SU", "3", "explicit = true\n"), "T[3, i, j] T[3, j, i]"),
             ContainsSubstring("component of the adjoint representation"));
  CHECK_THAT(error(group("G", "SU", "100"), "f[a, b, c] f[a, b, c]"), ContainsSubstring("100"));
}
