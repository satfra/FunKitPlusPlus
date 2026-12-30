#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "expr/ast.hpp"
#include "expr/rational.hpp"

namespace FunKit
{
  /// @brief A position in a vector, counted from 0, e.g. of a leg in a basis or a representation in a group. The
  /// name of the variable or member says which vector.
  using PosIdx = std::uint32_t;

  /// @brief Index of a node in a ScalarPool. Within one pool, equal ids mean equal scalars and vice versa.
  using ScalarId = std::uint32_t;

  /// @brief The kind of a ScalarNode; the comments say which fields it uses.
  enum class ScalarKind : std::uint8_t {
    Number, ///< number: the value
    Imag,   ///< the imaginary unit I
    Symbol, ///< name: e.g. a parameter (k), a constant (Nc, Pi) or the dimension (d)
    Call,   ///< name: the head; args: the arguments
    Add,    ///< number: the constant term; args, weights: the other terms and their coefficients
    Mul,    ///< number: the coefficient; args, weights: the bases and their rational exponents
    Pow,    ///< args: base and exponent, for exponents that are not numbers
  };

  /**
   * @brief A node of a ScalarPool, in canonical form.
   *
   * - Add: the terms are sorted by id and are neither numbers, sums, nor products with a coefficient
   *   other than 1; their coefficients are nonzero. There are at least two parts, counting a nonzero
   *   constant.
   * - Mul: the bases are sorted by id and their exponents are nonzero. A single base has exponent or
   *   coefficient other than 1, and a single sum with exponent 1 does not occur (the number is distributed).
   *   A numeric base is an integer; a positive one is no perfect power of the exponent's denominator and
   *   has an exponent between 0 and 1. I has an exponent between 0 and 2, and a product as base has a
   *   non-integer exponent.
   *
   * A node is a view into the pool: args and weights stay valid until the pool next grows.
   */
  struct ScalarNode {
    ScalarKind kind = ScalarKind::Number; ///< decides which of the other fields are used
    Rational number;                      ///< see ScalarKind
    std::uint32_t name = 0;               ///< index of the name, see ScalarPool::name
    std::span<const ScalarId> args;       ///< see ScalarKind
    std::span<const Rational> weights;    ///< parallel to args for Add and Mul, empty otherwise
  };

  /**
   * @brief Stores scalar expressions so that each distinct expression is stored once.
   *
   * Every constructor returns the id of the canonical form (see ScalarNode), so equal subexpressions share
   * an id and comparing scalars is comparing ids. The simplification is deliberately light: constants
   * fold, sums collect like terms, products collect equal bases, numeric roots and powers of I reduce,
   * and a number times a sum is distributed. Nothing else is expanded or factored.
   *
   * Arithmetic is exact; overflow and division by zero throw std::runtime_error. A pool is not thread-safe.
   */
  class ScalarPool
  {
  public:
    /// @brief A rational number.
    ScalarId number(const Rational &value);
    /// @brief The imaginary unit; its powers reduce (I^2 = -1).
    ScalarId imag();
    /// @brief A named scalar. The pool attaches no meaning to names: "Pi" is a symbol like any other.
    ScalarId symbol(std::string_view name);
    /// @brief The opaque function call head[args...]. The arguments of a symmetric head are sorted by id.
    ScalarId call(std::string_view head, std::vector<ScalarId> args);
    /**
     * @brief Declares that the value of head[args...] does not depend on the order of the arguments, so that calls
     * which differ only in the order are the same scalar. It holds for later calls, in this pool and in copies of it.
     */
    void declare_symmetric(std::string_view head);

    /// @name Arithmetic; each returns the canonical form of the result.
    ///@{
    /// @brief The sum of the terms.
    ScalarId add(std::span<const ScalarId> terms);
    /// @brief a + b
    ScalarId add(ScalarId a, ScalarId b);
    /// @brief The sum of the terms.
    ScalarId add(std::initializer_list<ScalarId> terms) { return add(std::span(terms.begin(), terms.size())); }
    /// @brief The product of the factors.
    ScalarId mul(std::span<const ScalarId> factors);
    /// @brief a b
    ScalarId mul(ScalarId a, ScalarId b);
    /// @brief The product of the factors.
    ScalarId mul(std::initializer_list<ScalarId> factors) { return mul(std::span(factors.begin(), factors.size())); }
    /// @brief base^exponent.
    ScalarId pow(ScalarId base, const Rational &exponent);
    /// @brief base^exponent; a numeric exponent is the same as pow(base, Rational).
    ScalarId pow(ScalarId base, ScalarId exponent);
    ///@}

    /// @brief The node with this id; a view that stays valid until the pool next grows.
    ScalarNode node(ScalarId id) const;
    /// @brief The name of a Symbol or the head of a Call.
    const std::string &name(const ScalarNode &node) const { return names_[node.name]; }
    /// @brief Number of stored nodes.
    std::size_t size() const { return records_.size(); }

    /// @brief A syntax tree for the scalar, with sums and products in id order and the constant first.
    Ast to_ast(ScalarId id) const;
    /// @brief Readable text, e.g. "(-1 + Nc^2)/(2 Nc)"; parsing it gives the same scalar.
    std::string to_text(ScalarId id) const;

  private:
    // A term with its coefficient, or a base with its exponent
    using Part = std::pair<ScalarId, Rational>;
    struct Sum {
      Rational constant;
      std::vector<Part> terms; // unsorted, with repetitions, until make_sum
    };
    struct Product {
      Rational coefficient = 1;
      std::vector<Part> factors; // unsorted, with repetitions, until make_product
    };

    // A stored node; its arguments and weights live in args_ and weights_
    struct Record {
      std::uint64_t hash;
      Rational number;
      ScalarKind kind;
      std::uint32_t name, first_arg, arg_count, first_weight;
    };

    ScalarId intern(ScalarKind kind, std::uint32_t name, const Rational &number, std::span<const ScalarId> args,
                    std::span<const Rational> weights);
    ScalarId intern_parts(ScalarKind kind, const Rational &number, std::span<const Part> parts);
    template <class Arg, class Weight>
    ScalarId intern_with(ScalarKind kind, std::uint32_t name, const Rational &number, std::size_t count, bool weighted,
                         Arg arg, Weight weight);
    void grow_table();
    std::uint32_t name_id(std::string_view name);
    void collect_term(Sum &sum, ScalarId term, const Rational &weight);
    void collect_factor(Product &product, ScalarId base, const Rational &exponent);
    ScalarId make_sum(Sum &sum);
    ScalarId make_product(Product &product);
    ScalarId without_coefficient(ScalarId product);
    Ast product_ast(const Rational &coefficient, std::span<const ScalarId> bases,
                    std::span<const Rational> exponents) const;
    Ast factor_ast(ScalarId base, const Rational &exponent) const;

    std::vector<Record> records_;
    std::vector<ScalarId> args_;
    std::vector<Rational> weights_;
    std::vector<ScalarId> table_; // open addressing, linear probing; size a power of two

    struct NameHash {
      using is_transparent = void;
      std::size_t operator()(std::string_view name) const { return std::hash<std::string_view>{}(name); }
    };
    std::vector<std::string> names_;
    std::unordered_map<std::string, std::uint32_t, NameHash, std::equal_to<>> name_index_;
    std::unordered_set<std::uint32_t> symmetric_heads_; // indices of their names
  };

  /// @brief Copies scalars from one pool into another, equal parts once.
  class ScalarCopier
  {
  public:
    /// @brief Copies from the pool `from`, which must not change meanwhile, into `to`. Both must outlive this.
    ScalarCopier(const ScalarPool &from, ScalarPool &to) : from_(from), to_(to) {}
    /// @brief The id in the pool `to` of a scalar of the pool `from`.
    ScalarId operator()(ScalarId scalar);

  private:
    const ScalarPool &from_;
    ScalarPool &to_;
    std::unordered_map<ScalarId, ScalarId> known_;
  };

  /// @brief The text of a number times a scalar, e.g. "-g^2/2", without adding the product to the pool.
  std::string product_text(const Rational &number, ScalarId scalar, const ScalarPool &pool);

  /**
   * @brief A scalar with parts of it replaced, e.g. the symbol Nc by 3.
   *
   * Each node that is a key is replaced by its value, at once and at any depth; what is put in is not searched again.
   * @param scalar the scalar
   * @param replacements what to replace, and by what
   * @param pool the pool of all of them
   * @throws std::runtime_error if this divides by zero
   */
  ScalarId substitute(ScalarId scalar, const std::unordered_map<ScalarId, ScalarId> &replacements, ScalarPool &pool);
} // namespace FunKit
