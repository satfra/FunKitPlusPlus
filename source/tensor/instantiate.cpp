#include "tensor/instantiate.hpp"

#include <algorithm>
#include <map>
#include <optional>
#include <unordered_map>
#include <utility>

#include "exceptions.hpp"

namespace FunKit
{
  namespace
  {
    void check(const TensorSum &sum, const Binding &binding)
    {
      if (binding.labels.size() != sum.free.size())
        loud_throw("The binding has " + std::to_string(binding.labels.size()) + " labels, but the template has " +
                   std::to_string(sum.free.size()) + " free labels.");
      for (std::size_t i = 0; i < sum.free.size(); ++i) {
        const Label &label = binding.labels[i];
        if (label.type != sum.free[i].type)
          loud_throw("The label '" + label.name + "' takes the place of '" + sum.free[i].name +
                     "', but has another type.");
        for (std::size_t j = 0; j < i; ++j)
          if (binding.labels[j].name == label.name) loud_throw("The label '" + label.name + "' is given twice.");
      }
      if (binding.momenta.size() != sum.momenta.size())
        loud_throw("The binding has " + std::to_string(binding.momenta.size()) + " momenta, but the template has " +
                   std::to_string(sum.momenta.size()) + ".");
      for (std::size_t i = 0; i < binding.momenta.size(); ++i)
        if (binding.momenta[i].coefficients.size() != binding.momentum_names.size())
          loud_throw("Momentum " + std::to_string(i + 1) + " of the binding has " +
                     std::to_string(binding.momenta[i].coefficients.size()) + " coefficients, but there are " +
                     std::to_string(binding.momentum_names.size()) + " momentum names.");
    }

    // The substitution of momenta, in momentum slots and in coefficients
    class Substitution
    {
    public:
      // Replaces each of `names` by the momentum at its position, which is over `new_names`
      Substitution(const std::vector<std::string> &names, const std::vector<Momentum> &momenta,
                   const std::vector<std::string> &new_names, ScalarPool &pool)
          : names_(names), momenta_(momenta), new_names_(new_names), pool_(pool)
      {
      }

      Momentum momentum(const Momentum &p) const
      {
        Momentum result{decltype(Momentum::coefficients)(new_names_.size())};
        for (std::size_t i = 0; i < p.coefficients.size(); ++i) {
          if (p.coefficients[i].is_zero()) continue;
          const Momentum &image = momenta_[i];
          for (std::size_t j = 0; j < result.coefficients.size(); ++j)
            result.coefficients[j] = result.coefficients[j] + p.coefficients[i] * image.coefficients[j];
        }
        return result;
      }

      // The scalar with the momenta substituted; every node once
      ScalarId scalar(ScalarId id)
      {
        if (const auto it = done_.find(id); it != done_.end()) return it->second;
        const ScalarId result = rebuild(id);
        done_.emplace(id, result);
        return result;
      }

    private:
      const std::vector<std::string> &names_;
      const std::vector<Momentum> &momenta_;
      const std::vector<std::string> &new_names_;
      ScalarPool &pool_;
      std::unordered_map<ScalarId, ScalarId> done_;

      ScalarId rebuild(ScalarId id)
      {
        // The node is a view into the pool, which may grow below: copy what is needed first
        const ScalarNode node = pool_.node(id);
        const ScalarKind kind = node.kind;
        const Rational number = node.number;
        const std::string head = kind == ScalarKind::Call ? pool_.name(node) : std::string();
        const std::vector<ScalarId> args(node.args.begin(), node.args.end());
        const std::vector<Rational> weights(node.weights.begin(), node.weights.end());

        if (kind == ScalarKind::Call && std::ranges::find(scalar_product_heads, head) != scalar_product_heads.end())
          return scalar_product(pool_, head, momentum(momentum_from(pool_, args[0], names_)),
                                momentum(momentum_from(pool_, args[1], names_)), new_names_);
        // The frequency vec[p, 0] is linear in p
        if (kind == ScalarKind::Call && head == "vec") {
          const Momentum p = momentum(momentum_from(pool_, args[0], names_));
          std::vector<ScalarId> terms;
          for (std::size_t j = 0; j < p.coefficients.size(); ++j)
            terms.push_back(
                pool_.mul(pool_.number(p.coefficients[j]), pool_.call("vec", {pool_.symbol(new_names_[j]), args[1]})));
          return pool_.add(terms);
        }

        std::vector<ScalarId> new_args;
        for (const ScalarId arg : args)
          new_args.push_back(scalar(arg));
        if (new_args == args) return id;
        switch (kind) {
        case ScalarKind::Call:
          return pool_.call(head, std::move(new_args));
        case ScalarKind::Add: {
          std::vector<ScalarId> terms{pool_.number(number)};
          for (std::size_t k = 0; k < new_args.size(); ++k)
            terms.push_back(pool_.mul(pool_.number(weights[k]), new_args[k]));
          return pool_.add(terms);
        }
        case ScalarKind::Mul: {
          std::vector<ScalarId> factors{pool_.number(number)};
          for (std::size_t k = 0; k < new_args.size(); ++k)
            factors.push_back(pool_.pow(new_args[k], weights[k]));
          return pool_.mul(factors);
        }
        case ScalarKind::Pow:
          return pool_.pow(new_args[0], new_args[1]);
        default:
          return id; // no arguments
        }
      }
    };

    // The term with other momenta, none if it becomes 0. Labels stay.
    std::optional<TensorTerm> with_momenta(const TensorTerm &term, Substitution &substitution, const ScalarPool &pool)
    {
      TensorTerm result{substitution.scalar(term.coefficient), term.factors, term.dummies, {}};
      const ScalarNode coefficient = pool.node(result.coefficient);
      if (coefficient.kind == ScalarKind::Number && coefficient.number.is_zero()) return std::nullopt;
      // Momenta that become equal share one entry
      std::vector<PosIdx> new_ids;
      for (const Momentum &p : term.momenta) {
        Momentum image = substitution.momentum(p);
        auto it = std::ranges::find(result.momenta, image);
        if (it == result.momenta.end()) it = result.momenta.insert(result.momenta.end(), std::move(image));
        new_ids.push_back(static_cast<PosIdx>(it - result.momenta.begin()));
      }
      for (TensorFactor &factor : result.factors)
        for (Argument &argument : factor.arguments)
          if (auto *id = std::get_if<MomentumId>(&argument)) id->value = new_ids[id->value];
      return result;
    }
  } // namespace

  TensorSum instantiate(const TensorSum &sum, const Binding &binding, ScalarPool &pool, FreshLabels &fresh)
  {
    check(sum, binding);
    Substitution substitution(sum.momenta, binding.momenta, binding.momentum_names, pool);
    std::map<std::string, std::string> dummy_names; // the same in every term
    TensorSum result{binding.momentum_names, binding.labels, {}};
    for (const TensorTerm &term : sum.terms) {
      std::optional<TensorTerm> instance = with_momenta(term, substitution, pool);
      if (!instance) continue;
      // Labels keep their ids; only the names of dummies change
      for (Label &dummy : instance->dummies) {
        auto it = dummy_names.find(dummy.name);
        if (it == dummy_names.end())
          it = dummy_names.emplace(dummy.name, fresh.make(dummy.name.substr(0, dummy.name.find('$')))).first;
        dummy.name = it->second;
      }
      result.terms.push_back(std::move(*instance));
    }
    return result;
  }

  TensorSum replace_momenta(const TensorSum &sum, const std::vector<Momentum> &momenta,
                            const std::vector<std::string> &names, ScalarPool &pool)
  {
    Substitution substitution(sum.momenta, momenta, names, pool);
    TensorSum result{names, sum.free, {}};
    for (const TensorTerm &term : sum.terms)
      if (std::optional<TensorTerm> replaced = with_momenta(term, substitution, pool))
        result.terms.push_back(std::move(*replaced));
    return result;
  }

  ScalarId replace_momenta(ScalarId scalar, const std::vector<std::string> &names, const std::vector<Momentum> &momenta,
                           const std::vector<std::string> &new_names, ScalarPool &pool)
  {
    return Substitution(names, momenta, new_names, pool).scalar(scalar);
  }
} // namespace FunKit
