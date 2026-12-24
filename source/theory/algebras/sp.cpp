#include "builtin.hpp"

#include "exceptions.hpp"

namespace FunKit
{
  namespace
  {
    // Sp(N) with N = dim(fund) even, as in FormTracer: TF = 1/2, so CA = (N + 2)/2 and CF = (N + 1)/4. The
    // fundamental is pseudo-real, hence equivalent to its conjugate.
    class SpAlgebra : public Algebra
    {
    public:
      std::string_view kind() const override { return "Sp"; }

      void define(Group &group, ScalarPool &pool) const override
      {
        if (group.integer_rank && (*group.integer_rank < 2 || *group.integer_rank % 2 != 0))
          throw InputError("Group '" + group.name + "': Sp(N) needs an even N >= 2 (N is the dimension of the " +
                           "fundamental), got N = " + std::to_string(*group.integer_rank) + ".");
        const ScalarId N = group.rank;
        const ScalarId N_plus_1 = pool.add(N, pool.number(1));
        group.representations.push_back({"fund", N, true});
        group.representations.push_back({"adj", pool.mul({N, N_plus_1, pool.number(Rational(1, 2))}), true});
        group.constants.emplace_back("N", N);
        group.constants.emplace_back("CA", pool.mul(pool.add(N, pool.number(2)), pool.number(Rational(1, 2))));
        group.constants.emplace_back("CF", pool.mul(N_plus_1, pool.number(Rational(1, 4))));
        group.constants.emplace_back("TF", pool.number(Rational(1, 2)));
      }

      std::string form_reduction(const Group &group) const override
      {
        std::string finish = "id NA = N*(N + 1)/2;\n";
        if (group.explicit_components) {
          // J = ((0, 1), (-1, 0)) in blocks of size N/2. The components go first: the rules below are for sums.
          const std::int64_t half = *group.integer_rank / 2;
          const auto component = [&](std::int64_t row, const std::string &sign, std::int64_t column) {
            const std::string from = std::to_string(row), to = std::to_string(column);
            finish += "id J(" + from + ",j1?) = " + sign + "d_(j1," + to + ");\n";
            finish += "id J(j1?," + from + ") = -(" + sign + "d_(j1," + to + "));\n";
          };
          for (std::int64_t n = 1; n <= half; ++n) {
            component(n, "", n + half);
            component(n + half, "-", n);
          }
        }
        finish += "repeat;\n"
                  "id J(j1?,j1?) = 0;\n"
                  "id J(j1?,j2?)^2 = d_(j1,j1);\n"
                  "id once J(j1?,j2?)*J(j1?,j3?) = d_(j2,j3);\n"
                  "id once J(j2?,j1?)*J(j3?,j1?) = d_(j2,j3);\n"
                  "id once J(j2?,j1?)*J(j1?,j3?) = -d_(j2,j3);\n"
                  "endrepeat;\n";
        return form_generator_reduction(Rational(1, 2), "1/4*(d_(j1,j4)*d_(j2,j3) - J(j1,j3)*J(j2,j4))", finish);
      }

      void declare_symbols(const Group &group, GroupId id, SymbolTable &symbols) const override
      {
        add_generator_tensors(symbols, group, id, false);
        // the symplectic form
        add_group_tensor(symbols, group, id, "J", {"fund", "fund"});
      }
    };
  } // namespace

  std::unique_ptr<Algebra> make_sp_algebra() { return std::make_unique<SpAlgebra>(); }
} // namespace FunKit
