#include "builtin.hpp"

#include "exceptions.hpp"

namespace FunKit
{
  namespace
  {
    // SU(N) with generators normalised to tr(T^a T^b) = TF delta^ab, TF = 1/2
    class SUAlgebra : public Algebra
    {
    public:
      std::string_view kind() const override { return "SU"; }

      void define(Group &group, ScalarPool &pool) const override
      {
        if (group.integer_rank && *group.integer_rank < 2)
          throw InputError("Group '" + group.name +
                           "': SU(N) needs N >= 2, got N = " + std::to_string(*group.integer_rank) + ".");
        const ScalarId N = group.rank;
        const ScalarId N2 = pool.pow(N, Rational(2));
        const ScalarId N2_minus_1 = pool.add(N2, pool.number(-1));

        group.representations.push_back({"fund", N, false});
        group.representations.push_back({"adj", N2_minus_1, true});

        group.constants.emplace_back("N", N);
        group.constants.emplace_back("CA", N);
        // CF = (N^2 - 1)/(2N)
        group.constants.emplace_back("CF",
                                     pool.mul({N2_minus_1, pool.pow(N, Rational(-1)), pool.number(Rational(1, 2))}));
        group.constants.emplace_back("TF", pool.number(Rational(1, 2)));
      }

      std::string form_reduction(const Group &group) const override
      {
        return form_generator_reduction(Rational(1, 2), "1/2*(d_(j1,j4)*d_(j2,j3) - d_(j1,j2)*d_(j3,j4)/N)",
                                        "id NA = N^2 - 1;\n" + form_eps_reduction(group));
      }

      void declare_symbols(const Group &group, GroupId id, SymbolTable &symbols) const override
      {
        add_generator_tensors(symbols, group, id, true);
      }
    };
  } // namespace

  std::unique_ptr<Algebra> make_su_algebra() { return std::make_unique<SUAlgebra>(); }
} // namespace FunKit
