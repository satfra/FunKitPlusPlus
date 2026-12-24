#include "trace/numtracer_group_factors.hpp"

#include "exceptions.hpp"

#ifdef FUNKIT_HAS_NUMTRACER

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <optional>
#include <variant>

#include "numtracer/network/sun_net.hpp"

#include "theory/theory.hpp"

namespace FunKit
{
  namespace
  {
    // NumTracer stores the structure constants of SU(N); this rank takes about a second
    constexpr std::int64_t largest_rank = 20;

    // The rank of a group whose factors NumTracer computes
    int rank_of(const Group &group, std::span<const std::pair<std::string, Rational>> values, const ScalarPool &pool)
    {
      const std::string where = "The group '" + group.name + "': ";
      if (group.algebra->kind() != "SU")
        throw InputError(where + "the backend \"numtracer\" does not know the algebra '" +
                         std::string(group.algebra->kind()) + "'; use \"form\".");
      const ScalarNode node = pool.node(group.rank);
      Rational rank = node.number;
      if (node.kind == ScalarKind::Symbol) {
        const std::string &name = pool.name(node);
        const auto value = std::ranges::find(values, name, &std::pair<std::string, Rational>::first);
        if (value == values.end())
          throw InputError(where + "the backend \"numtracer\" needs a number for the rank " + name +
                           "; give it one in 'values', or use \"form\".");
        rank = value->second;
      }
      if (!rank.is_integer() || rank < 1)
        throw InputError(where + "the rank must be a positive integer, not " + rank.to_string() + ".");
      if (rank > largest_rank)
        throw InputError(where + "the rank " + rank.to_string() +
                         " is too large for the backend \"numtracer\" (at most " + std::to_string(largest_rank) +
                         "); use \"form\".");
      return static_cast<int>(rank.num());
    }

    // A group's product of tensors as a network of NumTracer. Its labels are numbered as they appear, so that products
    // that differ only in the names of their indices give the same network.
    numtracer::SUNNet network(const TensorTerm &product, const Group &group, const numtracer::SUN &sun)
    {
      std::map<LabelId, int> labels;
      int next = 0;
      numtracer::SUNNet net;
      for (const TensorFactor &factor : product.factors) {
        const std::string &head = factor.head->name;
        const std::vector<Slot> &slots = factor.head->forms[factor.form].slots;
        const auto is_adjoint = [&](std::size_t slot) {
          return group.representations[slots[slot].index.representation].name == "adj";
        };
        std::vector<int> ids;
        for (std::size_t slot = 0; slot < factor.arguments.size(); ++slot) {
          if (const auto *label = std::get_if<LabelId>(&factor.arguments[slot])) {
            const auto [entry, is_new] = labels.try_emplace(*label, next);
            if (is_new) ++next;
            ids.push_back(entry->second);
            continue;
          }
          if (is_adjoint(slot))
            throw InputError("The tensor '" + head + "' of group '" + group.name +
                             "' has a component of the adjoint representation, which a kernel cannot have.");
          const auto component = std::get<Component>(factor.arguments[slot]).value; // counted from 1
          net.push_back(sun.fixed(numtracer::FundIndex{next}, static_cast<int>(component) - 1));
          ids.push_back(next++);
        }
        const auto adj = [&](std::size_t slot) { return numtracer::AdjIndex{ids[slot]}; };
        const auto fund = [&](std::size_t slot) { return numtracer::FundIndex{ids[slot]}; };
        if (head == "T")
          net.push_back(sun.T(adj(0), fund(1), fund(2)));
        else if (head == "f")
          net.push_back(sun.f(adj(0), adj(1), adj(2)));
        else if (head == "d")
          net.push_back(sun.d(adj(0), adj(1), adj(2)));
        else if (head == "delta")
          net.push_back(is_adjoint(0) ? sun.delta(adj(0), adj(1)) : sun.delta(fund(0), fund(1)));
        else if (head == "eps") {
          std::vector<numtracer::FundIndex> indices;
          for (const int id : ids)
            indices.push_back(numtracer::FundIndex{id});
          net.push_back(sun.eps(indices));
        } else
          throw InputError("The backend \"numtracer\" does not know the tensor '" + head + "' of the group '" +
                           group.name + "'; use \"form\".");
      }
      return net;
    }

    // The fraction n/(2N)^m that a value stands for: with tr(T^a T^b) = delta^{ab}/2, the completeness relation of the
    // generators has the denominators 2 and 2N
    Rational exact(double value, int rank)
    {
      for (double denominator = 1; denominator < 1e8; denominator *= 2 * rank) {
        const double scaled = value * denominator;
        const double error = 1e-7 + 1e-12 * std::abs(scaled);
        if (error > 1e-2) break;
        if (std::abs(scaled - std::round(scaled)) < error)
          return Rational(static_cast<std::int64_t>(std::round(scaled)), static_cast<std::int64_t>(denominator));
      }
      loud_throw("NumTracer's group factor " + std::to_string(value) + " in SU(" + std::to_string(rank) +
                 ") is not close to a fraction with a denominator (2N)^m.");
    }
  } // namespace

  bool has_numtracer() { return true; }

  std::vector<ScalarId> numtracer_group_factors(std::span<const ClosedTerm> terms, const Theory &theory,
                                                std::span<const std::pair<std::string, Rational>> values,
                                                ScalarPool &pool)
  {
    std::vector<ScalarId> factors(terms.size(), pool.number(1));
    for (GroupId id = 0; id < theory.groups.size(); ++id) {
      const Group &group = theory.groups[id];
      std::optional<numtracer::SUN> sun;          // once it is needed
      std::map<std::vector<int>, ScalarId> known; // by the kinds and labels of the factors
      for (std::size_t t = 0; t < terms.size(); ++t) {
        const TensorTerm &product = terms[t].groups[id];
        if (product.factors.empty()) continue;
        if (!sun) sun.emplace(rank_of(group, values, pool));
        const numtracer::SUNNet net = network(product, group, *sun);
        std::vector<int> key;
        for (const numtracer::SUNFac &factor : net) {
          key.insert(key.end(), {static_cast<int>(factor.kind), factor.a, factor.b, factor.c});
          key.insert(key.end(), factor.epsIndices.begin(), factor.epsIndices.end());
        }
        const auto [entry, is_new] = known.try_emplace(std::move(key));
        if (is_new) {
          const numtracer::Cx value = sun->value(net);
          entry->second = pool.add(pool.number(exact(value.re, sun->rank())),
                                   pool.mul(pool.number(exact(value.im, sun->rank())), pool.imag()));
        }
        factors[t] = pool.mul(factors[t], entry->second);
      }
    }
    return factors;
  }
} // namespace FunKit

#else

namespace FunKit
{
  bool has_numtracer() { return false; }

  std::vector<ScalarId> numtracer_group_factors(std::span<const ClosedTerm>, const Theory &,
                                                std::span<const std::pair<std::string, Rational>>, ScalarPool &)
  {
    throw InputError("The backend \"numtracer\" is not available: this program "
                     "was built without NumTracer.");
  }
} // namespace FunKit

#endif
