#include "expanded_terms.hpp"

namespace FunKit
{
  void add_terms(ScalarId scalar, ScalarPool &pool, std::vector<ScalarId> &terms)
  {
    const ScalarNode node = pool.node(scalar);
    // The node is a view into the pool, which grows below
    const std::vector<ScalarId> args(node.args.begin(), node.args.end());
    const std::vector<Rational> weights(node.weights.begin(), node.weights.end());
    if (node.kind == ScalarKind::Add) {
      terms.push_back(pool.number(node.number));
      for (std::size_t i = 0; i < args.size(); ++i)
        add_terms(pool.mul(pool.number(weights[i]), args[i]), pool, terms);
      return;
    }
    if (node.kind == ScalarKind::Mul)
      for (std::size_t i = 0; i < args.size(); ++i) {
        const ScalarNode base = pool.node(args[i]);
        if (!weights[i].is_integer() || weights[i] < 1) continue;
        std::vector<ScalarId> summands;
        Rational used = 1;
        if (base.kind == ScalarKind::Add)
          add_terms(args[i], pool, summands);
        else if (base.kind == ScalarKind::Call && pool.name(base) == "Sin" && weights[i] >= 2) {
          const ScalarId cosine = pool.call("Cos", {base.args[0]});
          summands = {pool.number(1), pool.mul(pool.number(-1), pool.pow(cosine, Rational(2)))};
          used = 2;
        } else
          continue;
        const ScalarId rest = pool.mul(scalar, pool.pow(args[i], -used));
        for (const ScalarId summand : summands)
          add_terms(pool.mul(rest, summand), pool, terms);
        return;
      }
    terms.push_back(scalar);
  }
} // namespace FunKit
