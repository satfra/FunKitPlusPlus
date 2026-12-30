#include "expr/scalar.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>

#include "exceptions.hpp"

namespace FunKit
{
  namespace
  {
    std::uint64_t mix(std::uint64_t seed, std::uint64_t value)
    {
      return seed ^ (value + 0x9e3779b97f4a7c15ULL + (seed << 6) + (seed >> 2));
    }

    std::uint64_t mix(std::uint64_t seed, const Rational &value)
    {
      return mix(mix(seed, std::uint64_t(value.num())), std::uint64_t(value.den()));
    }

    // Spreads the bits of a hash before it is cut down to a table index (splitmix64 finaliser)
    std::uint64_t finish(std::uint64_t hash)
    {
      hash = (hash ^ (hash >> 30)) * 0xbf58476d1ce4e5b9ULL;
      hash = (hash ^ (hash >> 27)) * 0x94d049bb133111ebULL;
      return hash ^ (hash >> 31);
    }

    // Sorts parts by id, adds up the weights of equal ids and drops zero weights
    void sort_and_merge(std::vector<std::pair<ScalarId, Rational>> &parts)
    {
      std::ranges::sort(parts, {}, [](const auto &part) { return part.first; });
      std::size_t kept = 0;
      for (std::size_t i = 0; i < parts.size();) {
        const ScalarId id = parts[i].first;
        Rational weight = parts[i].second;
        for (++i; i < parts.size() && parts[i].first == id; ++i)
          weight += parts[i].second;
        if (!weight.is_zero()) parts[kept++] = {id, weight};
      }
      parts.resize(kept);
    }

    std::int64_t floor_of(const Rational &r)
    {
      std::int64_t q = r.num() / r.den();
      if (r.num() % r.den() != 0 && r.num() < 0) --q;
      return q;
    }

    // base^n for an integer n, exactly
    Rational power(Rational base, std::int64_t n)
    {
      if (n < 0) {
        base = Rational(1) / base;
        n = -n;
      }
      if (n == 0 || base == 1) return 1;
      if (base == -1) return n % 2 == 0 ? 1 : -1;
      Rational result = 1;
      while (true) {
        if (n & 1) result *= base;
        n >>= 1;
        if (n == 0) return result;
        base *= base;
      }
    }

    // The integer r with r^degree == value, if there is one (value >= 2, degree >= 2)
    std::optional<std::int64_t> exact_root(std::int64_t value, std::int64_t degree)
    {
      if (degree >= 63) return std::nullopt; // 2^63 exceeds every int64
      const auto guess = std::int64_t(std::llround(std::pow(double(value), 1.0 / double(degree))));
      for (std::int64_t root = std::max<std::int64_t>(2, guess - 1); root <= guess + 1; ++root) {
        __extension__ using Wide = unsigned __int128;
        Wide p = 1;
        for (std::int64_t i = 0; i < degree && p <= Wide(value); ++i)
          p *= Wide(root);
        if (p == Wide(value)) return root;
      }
      return std::nullopt;
    }

    Ast leaf(AstKind kind, std::string text)
    {
      Ast ast;
      ast.kind = kind;
      ast.text = std::move(text);
      return ast;
    }

    Ast tree(AstKind kind, std::vector<Ast> children)
    {
      Ast ast;
      ast.kind = kind;
      ast.children = std::move(children);
      return ast;
    }

    Ast integer_ast(std::int64_t value) { return leaf(AstKind::Integer, std::to_string(value)); }

    Ast rational_ast(const Rational &value)
    {
      if (value.is_integer()) return integer_ast(value.num());
      return tree(AstKind::Times,
                  {integer_ast(value.num()), tree(AstKind::Power, {integer_ast(value.den()), integer_ast(-1)})});
    }

    // -ast, written so that the sign goes in front: "-2 x", "-x y", "-(a + b) c"
    Ast negated(Ast ast)
    {
      Ast &first = ast.kind == AstKind::Times ? ast.children.front() : ast;
      if (first.kind == AstKind::Integer)
        first.text.insert(0, "-");
      else
        first = tree(AstKind::Neg, {std::move(first)});
      return ast;
    }
  } // namespace

  // Storage

  ScalarNode ScalarPool::node(ScalarId id) const
  {
    const Record &record = records_[id];
    ScalarNode node;
    node.kind = record.kind;
    node.number = record.number;
    node.name = record.name;
    node.args = std::span<const ScalarId>(args_).subspan(record.first_arg, record.arg_count);
    if (record.kind == ScalarKind::Add || record.kind == ScalarKind::Mul)
      node.weights = std::span<const Rational>(weights_).subspan(record.first_weight, record.arg_count);
    return node;
  }

  // Finds or stores the node with the given fields; arg(i) and weight(i) give the i-th argument and weight
  template <class Arg, class Weight>
  ScalarId ScalarPool::intern_with(ScalarKind kind, std::uint32_t name, const Rational &number, std::size_t count,
                                   bool weighted, Arg arg, Weight weight)
  {
    std::uint64_t hash = mix(mix(mix(std::uint64_t(kind), name), number), count);
    for (std::size_t i = 0; i < count; ++i) {
      hash = mix(hash, arg(i));
      if (weighted) hash = mix(hash, weight(i));
    }
    hash = finish(hash);

    const auto equal = [&](const Record &record) {
      if (record.hash != hash || record.kind != kind || record.name != name || record.number != number ||
          record.arg_count != count)
        return false;
      for (std::size_t i = 0; i < count; ++i)
        if (args_[record.first_arg + i] != arg(i) || (weighted && weights_[record.first_weight + i] != weight(i)))
          return false;
      return true;
    };
    constexpr ScalarId empty = std::numeric_limits<ScalarId>::max();
    if (table_.empty()) table_.assign(1024, empty);
    const std::size_t mask = table_.size() - 1;
    std::size_t slot = hash & mask;
    for (; table_[slot] != empty; slot = (slot + 1) & mask)
      if (equal(records_[table_[slot]])) return table_[slot];

    if (records_.size() >= empty - 1) throw std::runtime_error("ScalarPool: too many distinct scalars");
    const auto id = ScalarId(records_.size());
    records_.push_back(
        {hash, number, kind, name, std::uint32_t(args_.size()), std::uint32_t(count), std::uint32_t(weights_.size())});
    for (std::size_t i = 0; i < count; ++i) {
      args_.push_back(arg(i));
      if (weighted) weights_.push_back(weight(i));
    }
    table_[slot] = id;
    if (2 * records_.size() > table_.size()) grow_table();
    return id;
  }

  void ScalarPool::grow_table()
  {
    constexpr ScalarId empty = std::numeric_limits<ScalarId>::max();
    table_.assign(2 * table_.size(), empty);
    const std::size_t mask = table_.size() - 1;
    for (ScalarId id = 0; id < records_.size(); ++id) {
      std::size_t slot = records_[id].hash & mask;
      while (table_[slot] != empty)
        slot = (slot + 1) & mask;
      table_[slot] = id;
    }
  }

  ScalarId ScalarPool::intern(ScalarKind kind, std::uint32_t name, const Rational &number,
                              std::span<const ScalarId> args, std::span<const Rational> weights)
  {
    return intern_with(
        kind, name, number, args.size(), !weights.empty(), [&](std::size_t i) { return args[i]; },
        [&](std::size_t i) { return weights[i]; });
  }

  ScalarId ScalarPool::intern_parts(ScalarKind kind, const Rational &number, std::span<const Part> parts)
  {
    return intern_with(
        kind, 0, number, parts.size(), true, [&](std::size_t i) { return parts[i].first; },
        [&](std::size_t i) { return parts[i].second; });
  }

  std::uint32_t ScalarPool::name_id(std::string_view name)
  {
    if (const auto it = name_index_.find(name); it != name_index_.end()) return it->second;
    const auto id = std::uint32_t(names_.size());
    names_.emplace_back(name);
    name_index_.emplace(names_.back(), id);
    return id;
  }

  ScalarId ScalarPool::number(const Rational &value) { return intern(ScalarKind::Number, 0, value, {}, {}); }

  ScalarId ScalarPool::imag() { return intern(ScalarKind::Imag, 0, 0, {}, {}); }

  ScalarId ScalarPool::symbol(std::string_view name) { return intern(ScalarKind::Symbol, name_id(name), 0, {}, {}); }

  ScalarId ScalarPool::call(std::string_view head, std::vector<ScalarId> args)
  {
    const std::uint32_t name = name_id(head);
    if (symmetric_heads_.contains(name)) std::ranges::sort(args);
    return intern(ScalarKind::Call, name, 0, args, {});
  }

  void ScalarPool::declare_symmetric(std::string_view head) { symmetric_heads_.insert(name_id(head)); }

  // Sums

  void ScalarPool::collect_term(Sum &sum, ScalarId term, const Rational &weight)
  {
    // Fields are copied or read by index, since interning below may move the storage
    const Record record = records_[term];
    if (record.kind == ScalarKind::Number)
      sum.constant += record.number * weight;
    else if (record.kind == ScalarKind::Add) {
      sum.constant += record.number * weight;
      for (std::uint32_t i = 0; i < record.arg_count; ++i)
        sum.terms.emplace_back(args_[record.first_arg + i], weights_[record.first_weight + i] * weight);
    } else if (record.kind == ScalarKind::Mul && record.number != 1)
      sum.terms.emplace_back(without_coefficient(term), record.number * weight);
    else
      sum.terms.emplace_back(term, weight);
  }

  ScalarId ScalarPool::make_sum(Sum &sum)
  {
    sort_and_merge(sum.terms);
    if (sum.terms.empty()) return number(sum.constant);
    if (sum.terms.size() == 1 && sum.constant.is_zero()) {
      const auto [term, weight] = sum.terms.front();
      return weight == 1 ? term : mul(number(weight), term);
    }
    return intern_parts(ScalarKind::Add, sum.constant, sum.terms);
  }

  ScalarId ScalarPool::add(std::span<const ScalarId> terms)
  {
    Sum sum;
    sum.terms.reserve(terms.size());
    for (const ScalarId term : terms)
      collect_term(sum, term, 1);
    return make_sum(sum);
  }

  ScalarId ScalarPool::add(ScalarId a, ScalarId b)
  {
    const ScalarId terms[] = {a, b};
    return add(terms);
  }

  // Products

  ScalarId ScalarPool::without_coefficient(ScalarId product)
  {
    const Record record = records_[product];
    if (record.arg_count == 1 && weights_[record.first_weight] == 1) return args_[record.first_arg];
    // Copies, since interning may move args_ and weights_
    const std::vector<ScalarId> args(args_.begin() + record.first_arg,
                                     args_.begin() + record.first_arg + record.arg_count);
    const std::vector<Rational> weights(weights_.begin() + record.first_weight,
                                        weights_.begin() + record.first_weight + record.arg_count);
    return intern(ScalarKind::Mul, 0, 1, args, weights);
  }

  void ScalarPool::collect_factor(Product &product, ScalarId base, const Rational &exponent)
  {
    if (exponent.is_zero()) return;
    const Record record = records_[base];
    const Rational &number = record.number;
    if (record.kind == ScalarKind::Number) {
      if (number == 1) return;
      if (number.is_zero()) {
        if (exponent < 0) throw InputError("A scalar expression contains a division by zero.");
        product.coefficient = 0;
      } else if (!number.is_integer()) {
        collect_factor(product, this->number(number.num()), exponent);
        collect_factor(product, this->number(number.den()), -exponent);
      } else if (exponent.is_integer())
        product.coefficient *= power(number, exponent.num());
      else
        product.factors.emplace_back(base, exponent);
    } else if (record.kind == ScalarKind::Mul) {
      if (exponent.is_integer()) {
        // (c x^a y^b)^n = c^n x^(a n) y^(b n)
        product.coefficient *= power(number, exponent.num());
        for (std::uint32_t i = 0; i < record.arg_count; ++i)
          collect_factor(product, args_[record.first_arg + i], weights_[record.first_weight + i] * exponent);
      } else if (number > 0 && number != 1) {
        // (c x)^e = c^e x^e holds for c > 0
        collect_factor(product, this->number(number), exponent);
        collect_factor(product, without_coefficient(base), exponent);
      } else
        product.factors.emplace_back(base, exponent);
    } else
      product.factors.emplace_back(base, exponent);
  }

  ScalarId ScalarPool::make_product(Product &product)
  {
    Rational &coefficient = product.coefficient;
    std::vector<Part> &factors = product.factors;
    // Expanding a product base with an integer exponent appends its factors, which may merge with others,
    // so repeat until nothing expands. Folded factors get exponent 0 and are dropped by the next merge.
    for (bool expanded = true; expanded;) {
      sort_and_merge(factors);
      expanded = false;
      const std::size_t count = factors.size();
      for (std::size_t i = 0; i < count; ++i) {
        const auto [base, exponent] = factors[i];
        const Record &record = records_[base];
        if (record.kind == ScalarKind::Mul && exponent.is_integer()) {
          factors[i].second = 0;
          collect_factor(product, base, exponent);
          expanded = true;
        } else if (record.kind == ScalarKind::Number) {
          // n^e = n^floor(e) n^f, and n^f is an integer for perfect powers
          const std::int64_t value = record.number.num();
          const std::int64_t whole = floor_of(exponent);
          coefficient *= power(value, whole);
          Rational fraction = exponent - whole;
          if (value > 0 && !fraction.is_zero())
            if (const auto root = exact_root(value, fraction.den())) {
              coefficient *= power(*root, fraction.num());
              fraction = 0;
            }
          factors[i].second = fraction;
        } else if (record.kind == ScalarKind::Imag) {
          // I^e = (-1)^k I^(e - 2k) with k = floor(e/2)
          const std::int64_t half_turns = floor_of(exponent / 2);
          if (half_turns % 2 != 0) coefficient = -coefficient;
          factors[i].second = exponent - Rational(2) * half_turns;
        }
      }
    }
    std::erase_if(factors, [](const Part &factor) { return factor.second.is_zero(); });

    if (coefficient.is_zero()) return number(0);
    if (factors.empty()) return number(coefficient);
    if (factors.size() == 1 && factors.front().second == 1) {
      const ScalarId base = factors.front().first;
      if (coefficient == 1) return base;
      if (records_[base].kind == ScalarKind::Add) {
        Sum sum;
        collect_term(sum, base, coefficient);
        return make_sum(sum);
      }
    }
    return intern_parts(ScalarKind::Mul, coefficient, factors);
  }

  ScalarId ScalarPool::mul(std::span<const ScalarId> factors)
  {
    Product product;
    product.factors.reserve(factors.size());
    for (const ScalarId factor : factors)
      collect_factor(product, factor, 1);
    return make_product(product);
  }

  ScalarId ScalarPool::mul(ScalarId a, ScalarId b)
  {
    const ScalarId factors[] = {a, b};
    return mul(factors);
  }

  ScalarId ScalarPool::pow(ScalarId base, const Rational &exponent)
  {
    Product product;
    collect_factor(product, base, exponent);
    return make_product(product);
  }

  ScalarId ScalarPool::pow(ScalarId base, ScalarId exponent)
  {
    if (records_[exponent].kind == ScalarKind::Number) return pow(base, Rational(records_[exponent].number));
    if (records_[base].kind == ScalarKind::Number && records_[base].number == 1) return base;
    const ScalarId args[] = {base, exponent};
    return intern(ScalarKind::Pow, 0, 0, args, {});
  }

  // Printing

  Ast ScalarPool::factor_ast(ScalarId base, const Rational &exponent) const
  {
    if (exponent == 1) return to_ast(base);
    return tree(AstKind::Power, {to_ast(base), rational_ast(exponent)});
  }

  Ast ScalarPool::product_ast(const Rational &coefficient, std::span<const ScalarId> bases,
                              std::span<const Rational> exponents) const
  {
    const Rational magnitude = coefficient < 0 ? -coefficient : coefficient;
    std::vector<Ast> numerator, denominator;
    if (magnitude.num() != 1) numerator.push_back(integer_ast(magnitude.num()));
    if (magnitude.den() != 1) denominator.push_back(integer_ast(magnitude.den()));
    for (std::size_t i = 0; i < bases.size(); ++i) {
      if (exponents[i] > 0)
        numerator.push_back(factor_ast(bases[i], exponents[i]));
      else
        denominator.push_back(factor_ast(bases[i], -exponents[i]));
    }
    if (numerator.empty()) numerator.push_back(integer_ast(1));

    Ast result = numerator.size() == 1 ? std::move(numerator[0]) : tree(AstKind::Times, std::move(numerator));
    if (!denominator.empty()) {
      Ast divisor = denominator.size() == 1 ? std::move(denominator[0]) : tree(AstKind::Times, std::move(denominator));
      if (result.kind != AstKind::Times) result = tree(AstKind::Times, {std::move(result)});
      result.children.push_back(tree(AstKind::Power, {std::move(divisor), integer_ast(-1)}));
    }
    return coefficient < 0 ? negated(std::move(result)) : result;
  }

  Ast ScalarPool::to_ast(ScalarId id) const
  {
    const ScalarNode node = this->node(id);
    switch (node.kind) {
    case ScalarKind::Number:
      return rational_ast(node.number);
    case ScalarKind::Imag:
      return leaf(AstKind::Symbol, "I");
    case ScalarKind::Symbol:
      return leaf(AstKind::Symbol, name(node));
    case ScalarKind::Call: {
      std::vector<Ast> children{leaf(AstKind::Symbol, name(node))};
      for (const ScalarId arg : node.args)
        children.push_back(to_ast(arg));
      return tree(AstKind::Call, std::move(children));
    }
    case ScalarKind::Pow:
      return tree(AstKind::Power, {to_ast(node.args[0]), to_ast(node.args[1])});
    case ScalarKind::Mul:
      return product_ast(node.number, node.args, node.weights);
    case ScalarKind::Add: {
      std::vector<Ast> children;
      if (!node.number.is_zero()) children.push_back(rational_ast(node.number));
      for (std::size_t i = 0; i < node.args.size(); ++i) {
        // A term is a coefficient times a symbol, call, power or a product with coefficient 1
        const ScalarNode term = this->node(node.args[i]);
        const ScalarId single[] = {node.args[i]};
        const Rational one[] = {1};
        const bool is_product = term.kind == ScalarKind::Mul;
        const std::span<const ScalarId> bases = is_product ? term.args : single;
        const std::span<const Rational> exponents = is_product ? term.weights : one;
        const Rational &weight = node.weights[i];
        // After the first term, a negative term is written as a difference
        if (!children.empty() && weight < 0)
          children.push_back(tree(AstKind::Neg, {product_ast(-weight, bases, exponents)}));
        else
          children.push_back(product_ast(weight, bases, exponents));
      }
      return tree(AstKind::Plus, std::move(children));
    }
    }
    throw std::logic_error("ScalarPool: unknown node kind");
  }

  std::string ScalarPool::to_text(ScalarId id) const { return FunKit::to_text(to_ast(id)); }

  namespace
  {
    // The scalar `scalar` of the pool `from` in the pool `to`, which may be the same. `known` has the replacements and
    // the results so far.
    ScalarId rebuild(ScalarId scalar, const ScalarPool &from, ScalarPool &to,
                     std::unordered_map<ScalarId, ScalarId> &known)
    {
      if (const auto it = known.find(scalar); it != known.end()) return it->second;
      const ScalarNode node = from.node(scalar);
      // The node is a view into a pool that may grow below
      std::vector<ScalarId> args(node.args.begin(), node.args.end());
      const std::vector<Rational> weights(node.weights.begin(), node.weights.end());
      ScalarId result = scalar;
      for (ScalarId &arg : args)
        arg = rebuild(arg, from, to, known);
      switch (node.kind) {
      case ScalarKind::Number:
        result = to.number(node.number);
        break;
      case ScalarKind::Imag:
        result = to.imag();
        break;
      case ScalarKind::Symbol: {
        const std::string name = from.name(node);
        result = to.symbol(name);
        break;
      }
      case ScalarKind::Call: {
        const std::string head = from.name(node);
        result = to.call(head, std::move(args));
        break;
      }
      case ScalarKind::Add:
        for (std::size_t i = 0; i < args.size(); ++i)
          args[i] = to.mul(to.number(weights[i]), args[i]);
        args.push_back(to.number(node.number));
        result = to.add(args);
        break;
      case ScalarKind::Mul:
        for (std::size_t i = 0; i < args.size(); ++i)
          args[i] = to.pow(args[i], weights[i]);
        args.push_back(to.number(node.number));
        result = to.mul(args);
        break;
      case ScalarKind::Pow:
        result = to.pow(args[0], args[1]);
        break;
      }
      known.emplace(scalar, result);
      return result;
    }
  } // namespace

  ScalarId ScalarCopier::operator()(ScalarId scalar) { return rebuild(scalar, from_, to_, known_); }

  std::string product_text(const Rational &number, ScalarId scalar, const ScalarPool &pool)
  {
    if (const ScalarNode node = pool.node(scalar); node.kind == ScalarKind::Number)
      return (number * node.number).to_string();
    ScalarPool product;
    const ScalarId copied = ScalarCopier(pool, product)(scalar);
    return product.to_text(product.mul(product.number(number), copied));
  }

  ScalarId substitute(ScalarId scalar, const std::unordered_map<ScalarId, ScalarId> &replacements, ScalarPool &pool)
  {
    auto known = replacements;
    return rebuild(scalar, pool, pool, known);
  }
} // namespace FunKit
