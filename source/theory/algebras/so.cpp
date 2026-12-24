#include "builtin.hpp"

#include "exceptions.hpp"

namespace FunKit
{
  namespace
  {
    // SO(N) as in FormTracer: tr(T^a T^b) = TF delta^ab with TF = 1, so CA = N - 2 and CF = (N - 1)/2
    class SOAlgebra : public Algebra
    {
    public:
      std::string_view kind() const override { return "SO"; }

      void define(Group &group, ScalarPool &pool) const override
      {
        if (group.integer_rank && *group.integer_rank < 2)
          throw InputError("Group '" + group.name +
                           "': SO(N) needs N >= 2, got N = " + std::to_string(*group.integer_rank) + ".");
        const ScalarId N = group.rank;
        const ScalarId N_minus_1 = pool.add(N, pool.number(-1));
        group.representations.push_back({"fund", N, true});
        group.representations.push_back({"adj", pool.mul({N, N_minus_1, pool.number(Rational(1, 2))}), true});
        group.constants.emplace_back("N", N);
        group.constants.emplace_back("CA", pool.add(N, pool.number(-2)));
        group.constants.emplace_back("CF", pool.mul(N_minus_1, pool.number(Rational(1, 2))));
        group.constants.emplace_back("TF", pool.number(1));
      }

      std::string form_reduction(const Group &group) const override
      {
        return form_generator_reduction(Rational(1), "1/2*(d_(j1,j4)*d_(j2,j3) - d_(j1,j3)*d_(j2,j4))",
                                        "id NA = N*(N - 1)/2;\n" + form_eps_reduction(group));
      }

      void declare_symbols(const Group &group, GroupId id, SymbolTable &symbols) const override
      {
        add_generator_tensors(symbols, group, id, true);
      }
    };
  } // namespace

  std::unique_ptr<Algebra> make_so_algebra() { return std::make_unique<SOAlgebra>(); }
} // namespace FunKit
