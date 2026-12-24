#include "trace/combine_terms.hpp"

#include <algorithm>
#include <map>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>

#include "exceptions.hpp"
#include "term_key.hpp"
#include "trace/spinor_loops.hpp"

namespace FunKit
{
  namespace
  {
    // A sum of tensors as a vector: its component for each product of tensors, by its number, times a scalar
    using Vector = std::map<std::pair<std::size_t, ScalarId>, Rational>;

    // a + factor b
    template <typename Key>
    void add(std::map<Key, Rational> &a, const std::map<Key, Rational> &b, const Rational &factor)
    {
      for (const auto &[basis, component] : b) {
        const auto sum = a.try_emplace(basis, 0).first;
        sum->second += factor * component;
        if (sum->second.is_zero()) a.erase(sum);
      }
    }

    // A factor of a product. The numbers are those of a Numbering
    struct Factor {
      TensorSum sum;
      std::vector<std::size_t> keys;    // of the terms of `sum`: equal for equal products of tensors
      Vector vector;                    // the terms of `sum`
      std::vector<LabelId> connections; // see spinor_connections()
      std::size_t free;                 // equal for equal free labels
      std::size_t value;                // equal for equal factors
    };

    // Numbers for what is compared often
    class Numbering
    {
    public:
      std::size_t key(const TensorTerm &term, std::size_t free_count)
      {
        return keys_.try_emplace(term_key(term, free_count), keys_.size()).first->second;
      }

      // The factor `sum` with the keys of its terms
      Factor factor(TensorSum sum, std::vector<std::size_t> keys, ScalarPool &pool)
      {
        Factor result{std::move(sum), std::move(keys), {}, {}, 0, 0};
        for (std::size_t t = 0; t < result.keys.size(); ++t) {
          const auto [number, rest] = split_number(result.sum.terms[t].coefficient, pool);
          add(result.vector, Vector{{{result.keys[t], rest}, number}}, 1);
        }
        result.connections = spinor_connections(result.sum, result.sum.terms.front());
        result.free = static_cast<std::size_t>(std::ranges::find(free_, result.sum.free) - free_.begin());
        if (result.free == free_.size()) free_.push_back(result.sum.free);
        result.value = values_.try_emplace({result.free, result.vector}, values_.size()).first->second;
        return result;
      }

      Factor factor(TensorSum sum, ScalarPool &pool)
      {
        std::vector<std::size_t> keys;
        for (const TensorTerm &term : sum.terms)
          keys.push_back(key(term, sum.free.size()));
        return factor(std::move(sum), std::move(keys), pool);
      }

    private:
      std::unordered_map<std::string, std::size_t> keys_;
      std::vector<std::vector<Label>> free_;
      std::map<std::pair<std::size_t, Vector>, std::size_t> values_;
    };

    // number times rest times the factors
    struct Product {
      Rational number;
      ScalarId rest;
      std::vector<Factor> factors;
    };

    // a + number b, none if it is 0
    std::optional<Factor> sum_of(const Factor &a, const Factor &b, const Rational &number, Numbering &numbering,
                                 ScalarPool &pool)
    {
      std::vector<TensorTerm> terms = a.sum.terms;
      std::vector<std::size_t> keys = a.keys;
      std::unordered_map<std::size_t, std::size_t> positions; // of the keys
      for (std::size_t t = 0; t < keys.size(); ++t)
        positions.try_emplace(keys[t], t);
      for (std::size_t t = 0; t < b.keys.size(); ++t) {
        const ScalarId coefficient = pool.mul(pool.number(number), b.sum.terms[t].coefficient);
        const auto [position, added] = positions.try_emplace(b.keys[t], keys.size());
        if (added) {
          terms.push_back(b.sum.terms[t]);
          terms.back().coefficient = coefficient;
          keys.push_back(b.keys[t]);
        } else
          terms[position->second].coefficient = pool.add(terms[position->second].coefficient, coefficient);
      }
      TensorSum sum{a.sum.momenta, a.sum.free, {}};
      std::vector<std::size_t> kept;
      for (std::size_t t = 0; t < keys.size(); ++t)
        if (terms[t].coefficient != pool.number(0)) {
          sum.terms.push_back(std::move(terms[t]));
          kept.push_back(keys[t]);
        }
      if (sum.terms.empty()) return std::nullopt;
      return numbering.factor(std::move(sum), std::move(kept), pool);
    }

    // The positions of the products that are equal up to the number and the factors x and y, and whose factors x can be
    // added, together
    std::vector<std::vector<std::size_t>> alike(const std::vector<Product> &products, std::size_t x, std::size_t y)
    {
      using Equal = std::pair<std::vector<std::size_t>, std::vector<LabelId>>; // what they have in common
      std::map<Equal, std::vector<std::size_t>> classes;
      for (std::size_t p = 0; p < products.size(); ++p) {
        const std::vector<Factor> &factors = products[p].factors;
        if (std::max(x, y) >= factors.size()) continue;
        Equal equal{{products[p].rest}, factors[x].connections};
        for (std::size_t f = 0; f < factors.size(); ++f)
          equal.first.push_back(f == x || f == y ? factors[f].free : factors[f].value);
        classes[std::move(equal)].push_back(p);
      }
      std::vector<std::vector<std::size_t>> result;
      for (auto &[equal, positions] : classes)
        result.push_back(std::move(positions));
      return result;
    }

    // For products X_i Y_i that are alike up to their factors x and y: where Y_k = sum_i c_i Y_i, product k is removed
    // by adding c_i X_k to X_i. Returns whether there was one.
    bool reduce_rank(std::vector<Product> &products, std::size_t x, std::size_t y, Numbering &numbering,
                     ScalarPool &pool)
    {
      std::vector<bool> removed(products.size(), false);
      for (const std::vector<std::size_t> &positions : alike(products, x, y)) {
        // Gaussian elimination: independent vectors, each as a combination of the Y of products
        struct Row {
          Vector vector;
          std::map<std::size_t, Rational> combination; // by the position of the product
        };
        std::map<Vector::key_type, Row> rows; // by the first component of the vector
        for (std::size_t next = 0; next < positions.size();) {
          const std::size_t k = positions[next++];
          if (removed[k]) continue;
          Row row{products[k].factors[y].vector, {}};
          while (!row.vector.empty()) {
            const auto known = rows.find(row.vector.begin()->first);
            if (known == rows.end()) break;
            const Rational factor = -row.vector.begin()->second / known->second.vector.begin()->second;
            add(row.vector, known->second.vector, factor);
            add(row.combination, known->second.combination, factor);
          }
          if (!row.vector.empty()) {
            row.combination[k] = 1;
            const auto first = row.vector.begin()->first;
            rows.emplace(first, std::move(row));
            continue;
          }
          // 0 = Y_k + sum_i combination_i Y_i
          removed[k] = true;
          bool complete = true; // whether all products of the rows are left
          for (const auto &[i, number] : row.combination) {
            auto sum = sum_of(products[i].factors[x], products[k].factors[x],
                              -number * products[k].number / products[i].number, numbering, pool);
            if (sum)
              products[i].factors[x] = *std::move(sum);
            else {
              removed[i] = true;
              complete = false;
            }
          }
          if (!complete) {
            rows.clear();
            next = 0;
          }
        }
      }
      std::size_t p = 0;
      return std::erase_if(products, [&](const Product &) { return removed[p++]; }) > 0;
    }
  } // namespace

  void combine(std::vector<ClosedTerm> &terms, std::span<const ScalarId> group_factors, ScalarPool &pool)
  {
    if (terms.size() != group_factors.size()) loud_throw("There must be one group factor per term.");
    if (terms.empty()) return;
    std::vector<TensorTerm> no_groups = terms.front().groups;
    for (TensorTerm &group : no_groups)
      group = {pool.number(1), {}, {}, {}};

    Numbering numbering;
    std::vector<Product> products;
    std::size_t factor_count = 0;
    for (std::size_t t = 0; t < terms.size(); ++t) {
      const ScalarId coefficient = pool.mul(terms[t].coefficient, group_factors[t]);
      if (coefficient == pool.number(0)) continue;
      const auto [number, rest] = split_number(coefficient, pool);
      Product product{number, rest, {}};
      for (TensorSum &sum : terms[t].lorentz_dirac)
        product.factors.push_back(numbering.factor(std::move(sum), pool));
      factor_count = std::max(factor_count, product.factors.size());
      products.push_back(std::move(product));
    }

    for (bool changed = true; changed;) {
      changed = false;
      for (std::size_t x = 0; x < factor_count; ++x)
        for (std::size_t y = 0; y < factor_count; ++y)
          if (x != y && reduce_rank(products, x, y, numbering, pool)) changed = true;
    }

    terms.clear();
    for (Product &product : products) {
      ClosedTerm term{pool.mul(pool.number(product.number), product.rest), no_groups, {}};
      for (Factor &factor : product.factors)
        term.lorentz_dirac.push_back(std::move(factor.sum));
      terms.push_back(std::move(term));
    }
  }
} // namespace FunKit
