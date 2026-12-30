#include "emit/kernel_arguments.hpp"

#include <algorithm>
#include <map>
#include <numeric>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "../expanded_terms.hpp"
#include "../text.hpp"
#include "exceptions.hpp"
#include "tensor/momentum.hpp"
#include "theory/theory.hpp"
#include "trace/rational_functions.hpp"

namespace FunKit
{
  namespace
  {
    using Replacements = std::unordered_map<ScalarId, ScalarId>;

    // Calls visit for each distinct scalar within a scalar, itself included
    template <class Visit>
    void for_each_part(ScalarId scalar, const ScalarPool &pool, std::unordered_set<ScalarId> &seen, const Visit &visit)
    {
      if (!seen.insert(scalar).second) return;
      visit(scalar);
      for (const ScalarId argument : pool.node(scalar).args)
        for_each_part(argument, pool, seen, visit);
    }

    // ---- Short forms of scalars

    // Whether a scalar is made of numbers only, such as Sqrt[3]
    bool is_number(ScalarId scalar, const ScalarPool &pool)
    {
      const ScalarNode node = pool.node(scalar);
      return node.kind != ScalarKind::Symbol && node.kind != ScalarKind::Call &&
             std::ranges::all_of(node.args, [&](ScalarId argument) { return is_number(argument, pool); });
    }

    // How good a form of a scalar is, smaller is better. Digits are lost where the terms of a sum cancel each other, so
    // short sums come first, then few operations.
    struct Length {
      std::size_t longest_sum = 0; // its number of terms
      std::size_t operations = 0;  // if equal parts are computed once; a function counts as several
      auto operator<=>(const Length &) const = default;
    };

    Length length_of(ScalarId scalar, const ScalarPool &pool)
    {
      constexpr std::size_t function_cost = 8;
      Length length;
      std::unordered_set<ScalarId> seen;
      for_each_part(scalar, pool, seen, [&](ScalarId part) {
        const ScalarNode node = pool.node(part);
        if (is_number(part, pool)) return;
        if (node.kind == ScalarKind::Call || node.kind == ScalarKind::Pow) length.operations += function_cost;
        if (node.kind == ScalarKind::Add) {
          const std::size_t terms = node.args.size() + (node.number.is_zero() ? 0 : 1);
          length.longest_sum = std::max(length.longest_sum, terms);
          length.operations += terms - 1;
          length.operations += static_cast<std::size_t>(
              std::ranges::count_if(node.weights, [](const Rational &x) { return x != 1 && x != -1; }));
        }
        if (node.kind == ScalarKind::Mul) {
          bool has_number = node.number != 1 && node.number != -1;
          std::size_t factors = 0;
          for (std::size_t i = 0; i < node.args.size(); ++i) {
            const Rational &exponent = node.weights[i];
            if (is_number(node.args[i], pool)) {
              has_number = true;
              continue;
            }
            factors += static_cast<std::size_t>(std::max<std::int64_t>(1, std::abs(exponent.num()) / exponent.den()));
            if (!exponent.is_integer()) length.operations += function_cost;
          }
          length.operations += factors - (has_number ? 0 : 1);
        }
      });
      return length;
    }

    // The exponent of a base in a term
    Rational exponent_in(ScalarId term, ScalarId base, const ScalarPool &pool)
    {
      if (term == base) return 1;
      const ScalarNode node = pool.node(term);
      if (node.kind != ScalarKind::Mul) return 0;
      const auto it = std::ranges::find(node.args, base);
      return it == node.args.end() ? Rational(0) : node.weights[static_cast<std::size_t>(it - node.args.begin())];
    }

    // The number a term is multiplied with
    Rational coefficient_of(ScalarId term, const ScalarPool &pool)
    {
      const ScalarNode node = pool.node(term);
      return node.kind == ScalarKind::Number || node.kind == ScalarKind::Mul ? node.number : Rational(1);
    }

    // Whether a term is a product of a positive number and even powers
    bool is_never_negative(ScalarId term, const ScalarPool &pool)
    {
      const ScalarNode node = pool.node(term);
      if (node.kind == ScalarKind::Number) return node.number > 0;
      return node.kind == ScalarKind::Mul && node.number > 0 &&
             std::ranges::all_of(node.weights, [](const Rational &n) { return n.is_integer() && n.num() % 2 == 0; });
    }

    // A factor that all terms of a sum have in common, and the rest: a^2/2 and 3 - b for 3 a^2/2 - a^2 b/2. The rest
    // has integer coefficients without a common divisor; its number, or else its first one, is positive. So sums that
    // differ by a factor have the same rest. Other scalars have nothing in common.
    std::pair<ScalarId, ScalarId> split_common_factor(ScalarId sum, ScalarPool &pool)
    {
      const ScalarNode node = pool.node(sum);
      if (node.kind != ScalarKind::Add) return {pool.number(1), sum};
      // The node is a view into the pool, which grows below
      const Rational number = node.number;
      const std::vector<ScalarId> products(node.args.begin(), node.args.end());
      const std::vector<Rational> weights(node.weights.begin(), node.weights.end());
      std::vector<ScalarId> terms;
      if (!number.is_zero()) terms.push_back(pool.number(number));
      for (std::size_t i = 0; i < products.size(); ++i)
        terms.push_back(pool.mul(pool.number(weights[i]), products[i]));

      ScalarId common = pool.number(1);
      const auto take_out = [&](ScalarId factor) {
        common = pool.mul(common, factor);
        for (ScalarId &term : terms)
          term = pool.mul(term, pool.pow(factor, Rational(-1)));
      };
      // The powers
      const ScalarNode first = pool.node(terms[0]);
      std::vector<ScalarId> bases{terms[0]};
      if (first.kind == ScalarKind::Mul) bases.assign(first.args.begin(), first.args.end());
      for (const ScalarId base : bases) {
        Rational least = exponent_in(terms[0], base, pool);
        const bool positive = least > 0;
        for (const ScalarId term : terms) {
          const Rational exponent = exponent_in(term, base, pool);
          if (exponent.is_zero() || (exponent > 0) != positive)
            least = 0;
          else if (positive ? exponent < least : exponent > least)
            least = exponent;
        }
        if (!least.is_zero()) take_out(pool.pow(base, least));
      }
      // The number, which can have a root
      const auto constant = std::ranges::find_if(terms, [&](ScalarId term) { return is_number(term, pool); });
      const std::size_t leading = constant == terms.end() ? 0 : static_cast<std::size_t>(constant - terms.begin());
      if (constant != terms.end()) take_out(ScalarId(*constant));
      // The largest number that leaves integers
      std::int64_t divisor = 0;
      Rational denominator = 1;
      for (const ScalarId term : terms) {
        const Rational x = coefficient_of(term, pool);
        divisor = std::gcd(divisor, x.num());
        denominator = denominator * Rational(x.den() / std::gcd(denominator.num(), x.den()));
      }
      const Rational largest = Rational(divisor) / denominator;
      take_out(pool.number(coefficient_of(terms[leading], pool) < 0 ? -largest : largest));
      return {common, pool.add(terms)};
    }

    // A sum, or a product with sums, with the common factors taken out of the sums
    ScalarId without_common_factors(ScalarId scalar, ScalarPool &pool)
    {
      const ScalarNode node = pool.node(scalar);
      std::vector<ScalarId> bases{scalar}, factors;
      std::vector<Rational> exponents{1};
      if (node.kind == ScalarKind::Mul) {
        bases.assign(node.args.begin(), node.args.end());
        exponents.assign(node.weights.begin(), node.weights.end());
        factors.push_back(pool.number(node.number));
      }
      for (std::size_t i = 0; i < bases.size(); ++i) {
        auto [common, rest] = split_common_factor(bases[i], pool);
        if (!exponents[i].is_integer()) {
          // (c x)^e = c^e x^e only holds for a positive c
          if (coefficient_of(common, pool) < 0) {
            common = pool.mul(pool.number(-1), common);
            rest = pool.mul(pool.number(-1), rest);
          }
          if (!is_never_negative(common, pool)) {
            common = pool.number(1);
            rest = bases[i];
          }
        }
        factors.push_back(pool.pow(common, exponents[i]));
        factors.push_back(pool.pow(rest, exponents[i]));
      }
      return pool.mul(factors);
    }

    // Each scalar as it is or in lowest terms, whichever is shorter, without the common factors of its sums. E.g.
    // 1/(1 - x) - x^2/(1 - x), whose terms nearly cancel each other for x near 1, becomes 1 + x.
    std::vector<ScalarId> shortest_forms(const std::vector<ScalarId> &scalars, const FormRunner &form, ScalarPool &pool)
    {
      if (scalars.empty()) return {};
      const std::vector<ScalarId> factorised = factorise_fractions(scalars, form, pool);
      std::vector<ScalarId> result;
      for (std::size_t i = 0; i < scalars.size(); ++i) {
        const std::vector<ScalarId> forms{without_common_factors(factorised[i], pool),
                                          without_common_factors(scalars[i], pool), scalars[i]};
        result.push_back(std::ranges::min(forms, {}, [&](ScalarId scalar) { return length_of(scalar, pool); }));
      }
      return result;
    }

    // ---- The products of momenta

    // The momenta of a frame that share a variable belong to one group, e.g. the external and the loop momenta. This
    // finds the parts of scalars that depend on the variables of one group only.
    class VariableGroups
    {
    public:
      VariableGroups(const Frame &frame, const std::vector<std::vector<ScalarId>> &components, const ScalarPool &pool)
          : pool_(pool)
      {
        const std::vector<std::string> all = frame.variables();
        const std::unordered_set<std::string> variables(all.begin(), all.end());
        for (const std::vector<ScalarId> &momentum : components) {
          std::vector<std::string> names;
          std::unordered_set<ScalarId> seen;
          for (const ScalarId component : momentum)
            for_each_part(component, pool, seen, [&](ScalarId part) {
              const ScalarNode node = pool.node(part);
              if (node.kind == ScalarKind::Symbol && variables.contains(pool.name(node)))
                names.push_back(pool.name(node));
            });
          const std::size_t group = momenta_.size();
          momenta_.push_back(group);
          for (const std::string &name : names) {
            const auto [it, added] = variables_.emplace(name, group);
            if (!added) merge(it->second, group);
          }
        }
      }

      // By the position of the momentum in the frame
      std::size_t of_momentum(std::size_t momentum) const { return momenta_[momentum]; }

      // Appends the largest parts of a scalar that depend on one group, if they contain a sum
      void find_parts(ScalarId scalar, std::unordered_set<ScalarId> &seen, std::vector<ScalarId> &parts)
      {
        if (!seen.insert(scalar).second) return;
        const Content content = content_of(scalar);
        if (content.group && !content.others) {
          if (content.sum) parts.push_back(scalar);
          return;
        }
        for (const ScalarId argument : pool_.node(scalar).args)
          find_parts(argument, seen, parts);
      }

    private:
      struct Content {
        std::optional<std::size_t> group; // of the variables in a scalar
        bool others = false;              // whether it has variables of several groups, or anything but variables
        bool sum = false;                 // whether it has a sum
      };
      const ScalarPool &pool_;
      std::vector<std::size_t> momenta_;                       // the group of each momentum
      std::unordered_map<std::string, std::size_t> variables_; // the group of each variable
      std::unordered_map<ScalarId, Content> contents_;

      void merge(std::size_t from, std::size_t into)
      {
        for (std::size_t &group : momenta_)
          if (group == from) group = into;
        for (auto &[name, group] : variables_)
          if (group == from) group = into;
      }

      Content content_of(ScalarId scalar)
      {
        if (const auto it = contents_.find(scalar); it != contents_.end()) return it->second;
        const ScalarNode node = pool_.node(scalar);
        Content result;
        result.sum = node.kind == ScalarKind::Add;
        if (node.kind == ScalarKind::Symbol && pool_.name(node) != "Pi") {
          const auto variable = variables_.find(pool_.name(node));
          if (variable != variables_.end())
            result.group = variable->second;
          else
            result.others = true;
        } else if (node.kind == ScalarKind::Call)
          result.others = !builtin_functions().contains(pool_.name(node));
        for (const ScalarId argument : node.args) {
          const Content part = content_of(argument);
          result.others = result.others || part.others || (result.group && part.group && result.group != part.group);
          result.sum = result.sum || part.sum;
          if (!result.group) result.group = part.group;
        }
        return contents_.emplace(scalar, result).first->second;
      }
    };

    // The scalar products and components of momenta in a frame
    class FrameProducts
    {
    public:
      FrameProducts(const Frame &frame, const Replacements &values, ScalarPool &pool) : frame_(frame), pool_(pool)
      {
        for (const Frame::Entry &entry : frame.momenta) {
          names_.push_back(entry.momentum);
          components_.emplace_back();
          for (const ScalarId component : entry.components)
            components_.back().push_back(substitute(component, values, pool));
        }
      }

      // The components of each momentum of the frame
      const std::vector<std::vector<ScalarId>> &components() const { return components_; }

      // The terms of a call sp[p, q], sps[p, q] or vec[p, 0]. For a product of momenta, there is one for each pair of
      // groups, multiplied out.
      std::vector<ScalarId> terms(ScalarId call, const VariableGroups &groups)
      {
        const ScalarNode node = pool_.node(call);
        const std::string head = pool_.name(node);
        const ScalarId a = node.args[0], b = node.args[1];
        if (head == "vec") {
          const Rational component = pool_.node(b).number;
          if (!component.is_zero())
            loud_throw("A traced kernel has component " + component.to_string() + " of a momentum.");
          std::vector<ScalarId> result;
          for (const auto &[group, p] : by_group(a, groups))
            add_terms(p[0], pool_, result);
          return result;
        }
        std::vector<ScalarId> result;
        const auto first = by_group(a, groups), second = by_group(b, groups);
        for (const auto &[group_p, p] : first)
          for (const auto &[group_q, q] : second) {
            std::vector<ScalarId> products;
            for (std::size_t i = head == "sps" ? 1 : 0; i < p.size(); ++i)
              add_terms(pool_.mul(p[i], q[i]), pool_, products);
            result.push_back(pool_.add(products));
          }
        return result;
      }

    private:
      const Frame &frame_;
      ScalarPool &pool_;
      std::vector<std::string> names_;
      std::vector<std::vector<ScalarId>> components_;

      // The components of a sum of momenta, split into those of each group
      std::map<std::size_t, std::vector<ScalarId>> by_group(ScalarId argument, const VariableGroups &groups)
      {
        std::unordered_set<ScalarId> seen;
        for_each_part(argument, pool_, seen, [&](ScalarId part) {
          const ScalarNode node = pool_.node(part);
          if (node.kind == ScalarKind::Symbol && std::ranges::find(names_, pool_.name(node)) == names_.end())
            throw InputError("the frame '" + frame_.name + "' has no momentum '" + pool_.name(node) +
                             "' (it has: " + join(names_, ", ") + ").");
        });
        const Momentum p = momentum_from(pool_, argument, names_);
        std::map<std::size_t, std::vector<ScalarId>> result;
        for (std::size_t i = 0; i < names_.size(); ++i) {
          if (p.coefficients[i].is_zero()) continue;
          std::vector<ScalarId> &sum = result[groups.of_momentum(i)];
          sum.resize(components_[i].size(), pool_.number(0));
          for (std::size_t mu = 0; mu < sum.size(); ++mu)
            sum[mu] = pool_.add(sum[mu], pool_.mul(pool_.number(p.coefficients[i]), components_[i][mu]));
        }
        return result;
      }
    };

    // Calls f for the scalars that the outputs of a kernel depend on
    template <class F> void for_each_scalar(TracedKernel &kernel, const F &f)
    {
      for (ScalarId &input : kernel.inputs)
        f(input);
      for (KernelOutput &output : kernel.outputs) {
        for (KernelOutput::Term &term : output.terms)
          f(term.coefficient);
        if (output.constant) f(*output.constant);
      }
    }

    // Throws if the kernel has symbols or functions that are not among its arguments
    void check_declared(TracedKernel &kernel, const KernelSpec &spec, const SymbolTable &symbols)
    {
      const std::vector<std::string> variables = spec.frame.variables();
      const auto is_argument = [&](const std::string &name) {
        return std::ranges::find(variables, name) != variables.end() ||
               std::ranges::find(spec.arguments, name, &KernelArgument::name) != spec.arguments.end() ||
               (spec.diffrg && std::ranges::find(regulator_functions, name) != regulator_functions.end());
      };
      std::vector<std::string> undeclared;
      std::unordered_set<ScalarId> seen;
      const ScalarPool &pool = kernel.scalars;
      for_each_scalar(kernel, [&](ScalarId scalar) {
        for_each_part(scalar, pool, seen, [&](ScalarId part) {
          const ScalarNode node = pool.node(part);
          if (node.kind != ScalarKind::Symbol && node.kind != ScalarKind::Call) return;
          const std::string &name = pool.name(node);
          const Head *head = symbols.find_head(name);
          const bool builtin = node.kind == ScalarKind::Call ? head && head->builtin : symbols.is_builtin_value(name);
          if (!builtin && !is_argument(name) && std::ranges::find(undeclared, name) == undeclared.end())
            undeclared.push_back(name);
        });
      });
      if (undeclared.empty()) return;
      std::ranges::sort(undeclared);
      throw InputError("the kernel depends on " + join(undeclared, ", ") +
                       ", which are not among its arguments. List them in 'arguments', or give symbols a number in "
                       "'values'.");
    }
  } // namespace

  void express_in_arguments(TracedKernel &kernel, const KernelSpec &spec, const Theory &theory, const FormRunner &form)
  {
    ScalarPool &pool = kernel.scalars;
    try {
      Replacements values;
      for (const auto &[symbol, value] : spec.values)
        values.emplace(pool.symbol(symbol), pool.number(value));

      std::vector<ScalarId> calls;
      std::unordered_set<ScalarId> seen;
      for_each_scalar(kernel, [&](ScalarId scalar) {
        for_each_part(scalar, pool, seen, [&](ScalarId part) {
          const ScalarNode node = pool.node(part);
          if (node.kind != ScalarKind::Call) return;
          const std::string &head = pool.name(node);
          if (head == "vec" || std::ranges::find(scalar_product_heads, head) != scalar_product_heads.end())
            calls.push_back(part);
        });
      });
      FrameProducts products(spec.frame, values, pool);
      VariableGroups groups(spec.frame, products.components(), pool);
      std::vector<ScalarId> terms;
      std::vector<std::size_t> ends; // of the terms of each call
      for (const ScalarId call : calls) {
        std::ranges::copy(products.terms(call, groups), std::back_inserter(terms));
        ends.push_back(terms.size());
      }
      terms = shortest_forms(terms, form, pool);
      Replacements replacements = values;
      for (std::size_t i = 0, begin = 0; i < calls.size(); begin = ends[i++])
        replacements.emplace(calls[i], pool.add(std::span(terms).subspan(begin, ends[i] - begin)));
      for_each_scalar(kernel, [&](ScalarId &scalar) { scalar = substitute(scalar, replacements, pool); });

      // What these products are combined to, such as the determinants in projectors
      std::vector<ScalarId> parts;
      seen.clear();
      for_each_scalar(kernel, [&](ScalarId scalar) { groups.find_parts(scalar, seen, parts); });
      const std::vector<ScalarId> shorter = shortest_forms(parts, form, pool);
      replacements.clear();
      for (std::size_t i = 0; i < parts.size(); ++i)
        replacements.emplace(parts[i], shorter[i]);
      for_each_scalar(kernel, [&](ScalarId &scalar) { scalar = substitute(scalar, replacements, pool); });

      const ScalarId zero = pool.number(0);
      for (KernelOutput &output : kernel.outputs)
        std::erase_if(output.terms, [&](const KernelOutput::Term &term) { return term.coefficient == zero; });
      check_declared(kernel, spec, theory.symbols);
    } catch (const InputError &error) {
      throw InputError("In kernel '" + spec.name + "': " + error.what());
    }
  }
} // namespace FunKit
