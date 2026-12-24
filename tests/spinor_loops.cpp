#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <array>
#include <functional>
#include <map>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "expr/parser.hpp"
#include "funkit.hpp"
#include "theory/elaborate.hpp"
#include "trace/closed_term.hpp"
#include "trace/spinor_loops.hpp"
#include "write_tmp.hpp"

using Catch::Matchers::ContainsSubstring;
using FunKit::ClosedTerm;
using FunKit::IndexSpace;
using FunKit::LabelId;
using FunKit::SpinorLoop;
using FunKit::SpinorSlot;
using FunKit::TensorFactor;
using FunKit::TensorSum;
using FunKit::TensorTerm;

namespace
{
  // Dirac matrices stand for arbitrary 2x2 integer matrices here, without symmetry: only their order counts
  using Matrix = std::array<std::array<long, 2>, 2>;

  Matrix product(const Matrix &a, const Matrix &b)
  {
    Matrix c{};
    for (int i = 0; i < 2; ++i)
      for (int j = 0; j < 2; ++j)
        c[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j];
    return c;
  }

  struct Fixture {
    FunKit::Setup setup = std::get<0>(
        FunKit::parse(write_tmp("funkit_spinor_loops_test.toml", "equation = [ { name = \"E\", terms = [ ] } ]\n")));
    FunKit::ScalarPool pool = setup.theory->pool;

    // Labels d.. are Dirac, the others Lorentz
    TensorSum sum(const std::string &text, const std::vector<std::string> &free)
    {
      FunKit::ElaborationContext context;
      context.momenta = {"p", "l1"};
      for (const std::string &name : free)
        context.labels.push_back({name, {name[0] == 'd' ? IndexSpace::Dirac : IndexSpace::Lorentz}});
      return FunKit::Elaborator(*setup.theory, std::move(context), pool).tensor(FunKit::parse_expr(text));
    }

    ClosedTerm close(const std::vector<TensorSum> &factors)
    {
      const auto terms = FunKit::close(factors, *setup.theory, pool);
      REQUIRE(terms.size() == 1);
      return terms.front();
    }

    long number(FunKit::ScalarId id) const
    {
      REQUIRE(pool.node(id).kind == FunKit::ScalarKind::Number);
      return pool.node(id).number.num();
    }
  };

  // The Dirac labels of a tensor; none for a Lorentz tensor
  std::vector<LabelId> dirac_labels(const TensorFactor &factor)
  {
    std::vector<LabelId> labels;
    for (std::size_t i = 0; i < factor.arguments.size(); ++i)
      if (const auto &slot = factor.head->forms[factor.form].slots[i];
          slot.kind == FunKit::SlotKind::Index && slot.index.space == IndexSpace::Dirac)
        labels.push_back(std::get<LabelId>(factor.arguments[i]));
    return labels;
  }

  // The matrix of a tensor: a new one for each head, momentum and Lorentz index
  Matrix matrix(const TensorSum &sum, const TensorTerm &term, const TensorFactor &factor)
  {
    if (factor.head->name == "delta") return {{{1, 0}, {0, 1}}};
    std::string key = factor.head->name;
    for (const auto &argument : factor.arguments)
      if (const auto *id = std::get_if<FunKit::MomentumId>(&argument)) {
        for (const auto &c : term.momenta[id->value].coefficients)
          key += "," + std::to_string(c.num());
      } else if (const LabelId label = std::get<LabelId>(argument);
                 label < sum.free.size() && sum.free[label].type.space == IndexSpace::Lorentz)
        key += "," + sum.free[label].name;
    static std::map<std::string, Matrix> known;
    const long n = static_cast<long>(known.size());
    return known.try_emplace(key, Matrix{{{1 + n, 2 - n}, {3 + 2 * n, 5 - n * n}}}).first->second;
  }

  using Choice = std::vector<std::size_t>; // the term taken of each sum

  // Sums value(choice) times the coefficients over all choices of one term per sum
  long over_choices(const Fixture &f, const ClosedTerm &term, const std::function<long(const Choice &)> &value)
  {
    long total = 0;
    Choice choice(term.lorentz_dirac.size());
    const std::function<void(std::size_t, long)> run = [&](std::size_t s, long coefficient) {
      if (s == choice.size()) {
        total += coefficient * value(choice);
        return;
      }
      for (choice[s] = 0; choice[s] < term.lorentz_dirac[s].terms.size(); ++choice[s])
        run(s + 1, coefficient * f.number(term.lorentz_dirac[s].terms[choice[s]].coefficient));
    };
    run(0, f.number(term.coefficient));
    return total;
  }

  // The Dirac part, by summing over all values of all Dirac indices
  long by_indices(const Fixture &f, const ClosedTerm &term)
  {
    return over_choices(f, term, [&](const Choice &choice) {
      std::map<std::string, int> position; // per Dirac index; the names of free ones agree between sums
      struct Entry {
        Matrix matrix;
        int row, column;
      };
      std::vector<Entry> entries;
      for (std::size_t s = 0; s < choice.size(); ++s) {
        const TensorSum &sum = term.lorentz_dirac[s];
        const TensorTerm &t = sum.terms[choice[s]];
        const auto at = [&](LabelId id) {
          const std::string name =
              id < sum.free.size() ? sum.free[id].name : std::to_string(s) + t.dummies[id - sum.free.size()].name;
          return position.try_emplace(name, static_cast<int>(position.size())).first->second;
        };
        for (const TensorFactor &factor : t.factors)
          if (const auto labels = dirac_labels(factor); !labels.empty()) {
            const int row = at(labels[0]), column = at(labels[1]);
            entries.push_back({matrix(sum, t, factor), row, column});
          }
      }
      long total = 0;
      for (unsigned values = 0; values < (1U << position.size()); ++values) {
        long value = 1;
        for (const Entry &entry : entries)
          value *= entry.matrix[(values >> entry.row) & 1U][(values >> entry.column) & 1U];
        total += value;
      }
      return total;
    });
  }

  // The same as a product of traces of matrix products
  long by_loops(const Fixture &f, const ClosedTerm &term, const std::vector<SpinorLoop> &loops)
  {
    return over_choices(f, term, [&](const Choice &choice) {
      long value = 1;
      for (const SpinorLoop &loop : loops) {
        Matrix m{{{1, 0}, {0, 1}}};
        for (const SpinorSlot &slot : loop) {
          const TensorSum &sum = term.lorentz_dirac[slot.sum];
          const TensorTerm &t = sum.terms[choice[slot.sum]];
          const FunKit::SpinorChain chain = FunKit::spinor_chain(sum, t, slot.in);
          REQUIRE(chain.out == slot.out);
          for (const auto &[factor, transposed] : chain.matrices) {
            Matrix next = matrix(sum, t, t.factors[factor]);
            if (transposed) std::swap(next[0][1], next[1][0]);
            m = product(m, next);
          }
        }
        value *= m[0][0] + m[1][1];
      }
      return value;
    });
  }

  // The number of transposed matrices, over all terms of all slots
  int transposes(const ClosedTerm &term, const std::vector<SpinorLoop> &loops)
  {
    int count = 0;
    for (const SpinorLoop &loop : loops)
      for (const SpinorSlot &slot : loop)
        for (const TensorTerm &t : term.lorentz_dirac[slot.sum].terms)
          for (const auto &link : FunKit::spinor_chain(term.lorentz_dirac[slot.sum], t, slot.in).matrices)
            count += link.transposed;
    return count;
  }

  // The sums of each loop, in order
  std::vector<std::vector<FunKit::PosIdx>> sums(const std::vector<SpinorLoop> &loops)
  {
    std::vector<std::vector<FunKit::PosIdx>> result;
    for (const SpinorLoop &loop : loops) {
      result.emplace_back();
      for (const SpinorSlot &slot : loop)
        result.back().push_back(slot.sum);
    }
    return result;
  }

  using Sums = std::vector<std::vector<FunKit::PosIdx>>;
} // namespace

TEST_CASE("The matrices of a term are ordered into a chain", "[trace][spinor_loops]")
{
  Fixture f;
  const auto matrices = [&](const std::string &text, LabelId in) {
    const TensorSum sum = f.sum(text, {"d1", "d2"});
    const FunKit::SpinorChain chain = FunKit::spinor_chain(sum, sum.terms.at(0), in);
    REQUIRE(chain.out == 1 - in);
    std::string result;
    for (const auto &[factor, transposed] : chain.matrices)
      result += sum.terms[0].factors[factor].head->name + (transposed ? "^T " : " ");
    return result;
  };
  // Written in any order, the identity left out
  const std::string text = "gamma5[y, z] vec[p, mu] C[d1, x] delta[w, d2] gamma[mu, x, y] C[z, w]";
  REQUIRE(matrices(text, 0) == "C gamma gamma5 C ");
  REQUIRE(matrices(text, 1) == "C^T gamma5^T gamma^T C^T ");
  // A matrix written with its indices the other way round
  REQUIRE(matrices("C[d1, x] gamma[mu, y, x] vec[p, mu] gamma5[y, d2]", 0) == "C gamma^T gamma5 ");
  REQUIRE(matrices("delta[d1, d2]", 0).empty());
}

TEST_CASE("A quark loop is one trace, whatever the sums in it", "[trace][spinor_loops]")
{
  Fixture f;
  // Propagators and vertices, not in the order of the loop
  const ClosedTerm term = f.close({f.sum("2 slash[p, d1, d2] + 3 delta[d1, d2]", {"d1", "d2"}),
                                   f.sum("5 slash[l1, d3, d4] - delta[d3, d4]", {"d3", "d4"}),
                                   f.sum("gamma[mu, d4, d1] + 7 vec[p, mu] gamma5[d4, d1]", {"mu", "d1", "d4"}),
                                   f.sum("gamma[nu, d2, x] gamma5[x, d3]", {"nu", "d2", "d3"}),
                                   f.sum("transProj[p, mu, nu]", {"mu", "nu"})});
  const auto loops = FunKit::spinor_loops(term);
  REQUIRE(sums(loops) == Sums{{0, 3, 1, 2}});
  REQUIRE(transposes(term, loops) == 0);
  REQUIRE(by_loops(f, term, loops) == by_indices(f, term));
}

TEST_CASE("A loop runs in the direction with fewer transposes", "[trace][spinor_loops]")
{
  Fixture f;
  // The first sum has its labels the other way round
  const ClosedTerm backwards =
      f.close({f.sum("slash[p, d2, d1] + delta[d1, d2]", {"d1", "d2"}), f.sum("gamma[mu, d3, d2]", {"mu", "d2", "d3"}),
               f.sum("gamma[mu, d1, d3]", {"mu", "d1", "d3"})});
  const auto loops = FunKit::spinor_loops(backwards);
  REQUIRE(loops == std::vector<SpinorLoop>{{{0, 1, 0}, {2, 1, 2}, {1, 2, 1}}});
  REQUIRE(transposes(backwards, loops) == 0);
  REQUIRE(by_loops(f, backwards, loops) == by_indices(f, backwards));

  // A diquark loop has a transpose in either direction: tr(C gamma^T C gamma), here one of four matrices
  const ClosedTerm diquark =
      f.close({f.sum("C[d1, d2]", {"d1", "d2"}), f.sum("gamma[mu, d3, d2]", {"mu", "d2", "d3"}),
               f.sum("C[d3, d4]", {"d3", "d4"}), f.sum("gamma[mu, d4, d1]", {"mu", "d1", "d4"})});
  const auto diquark_loops = FunKit::spinor_loops(diquark);
  REQUIRE(sums(diquark_loops) == Sums{{0, 1, 2, 3}});
  REQUIRE(transposes(diquark, diquark_loops) == 1);
  REQUIRE(by_loops(f, diquark, diquark_loops) == by_indices(f, diquark));
}

TEST_CASE("A sum with four Dirac indices is two slots", "[trace][spinor_loops]")
{
  Fixture f;
  const TensorSum vertex =
      f.sum("2 gamma[mu, d1, d2] gamma[mu, d3, d4] + 3 gamma5[d1, d2] gamma5[d3, d4]", {"d1", "d2", "d3", "d4"});
  // Closed into two loops, and into one that passes it twice
  const ClosedTerm two =
      f.close({vertex, f.sum("slash[p, d2, d1]", {"d1", "d2"}), f.sum("slash[l1, d4, d3]", {"d3", "d4"})});
  const auto two_loops = FunKit::spinor_loops(two);
  REQUIRE(sums(two_loops) == Sums{{0, 1}, {0, 2}});
  REQUIRE(by_loops(f, two, two_loops) == by_indices(f, two));

  const ClosedTerm one =
      f.close({vertex, f.sum("slash[p, d2, d3]", {"d2", "d3"}), f.sum("slash[l1, d4, d1]", {"d1", "d4"})});
  const auto one_loop = FunKit::spinor_loops(one);
  REQUIRE(sums(one_loop) == Sums{{0, 1, 0, 2}});
  REQUIRE(by_loops(f, one, one_loop) == by_indices(f, one));
}

TEST_CASE("A term without Dirac indices has no loops", "[trace][spinor_loops]")
{
  Fixture f;
  REQUIRE(FunKit::spinor_loops(f.close({f.sum("vec[p, mu]", {"mu"}), f.sum("vec[l1, mu]", {"mu"})})).empty());
  REQUIRE(FunKit::spinor_loops(f.close({})).empty());
}

TEST_CASE("A four-quark vertex is split by how it connects the spinor indices", "[trace][spinor_loops]")
{
  Fixture f;
  const std::vector<std::string> ends{"d1", "d2", "d3", "d4"};
  const TensorSum vertex = f.sum("2 gamma[mu, d1, d2] gamma[mu, d3, d4] + 3 C[d1, d4] gamma5[d3, d2] + "
                                 "5 gamma5[d1, d2] gamma5[d3, d4] + 7 C[d1, d3] C[d4, d2]",
                                 ends);
  const std::vector<TensorSum> factors{vertex, f.sum("slash[p, d2, d1] + delta[d1, d2]", {"d1", "d2"}),
                                       f.sum("slash[l1, d4, d3]", {"d3", "d4"})};
  const auto terms = FunKit::close(factors, *f.setup.theory, f.pool);
  REQUIRE(terms.size() == 3);
  REQUIRE(terms[0].lorentz_dirac[0].terms.size() == 2);

  long loops = 0;
  for (const ClosedTerm &term : terms)
    loops += by_loops(f, term, FunKit::spinor_loops(term));
  // The product as it was, without the split
  ClosedTerm whole = terms[0];
  whole.coefficient = f.pool.number(1);
  whole.lorentz_dirac = factors;
  REQUIRE(loops == by_indices(f, whole));
  REQUIRE_THROWS_WITH(FunKit::spinor_loops(whole), ContainsSubstring("connect the Dirac indices in different ways"));
}

TEST_CASE("A trace inside one factor is an error", "[trace][spinor_loops]")
{
  Fixture f;
  REQUIRE_THROWS_AS(FunKit::close(std::vector{f.sum("gamma[mu, x, y] gamma[nu, y, x]", {"mu", "nu"}),
                                              f.sum("delta[mu, nu]", {"mu", "nu"})},
                                  *f.setup.theory, f.pool),
                    FunKit::InputError);
}
