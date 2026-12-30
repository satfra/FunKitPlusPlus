#pragma once

#include <set>
#include <string>
#include <string_view>
#include <vector>

#include "expr/ast.hpp"
#include "expr/scalar.hpp"
#include "tensor/tensor_sum.hpp"
#include "theory/macros.hpp"

namespace FunKit
{
  struct Theory;

  /// @brief What an expression may refer to besides the theory's symbols, e.g. the legs of a vertex.
  struct ElaborationContext {
    std::vector<std::string> momenta; ///< names of the momenta, e.g. {"p1", "p2", "p3"}
    /// The free index labels with their types, e.g. the leg indices {mu, Lorentz}, {a1, adj(colour)}. Every term
    /// of a tensor expression must carry each of them exactly once.
    std::vector<Label> labels = {};
    /// Tensors besides those of the theory; they must outlive the Elaborator and what it makes
    std::vector<const Head *> tensors = {};
  };

  /**
   * @brief Turns expressions into scalars and tensor sums of one theory, checking every name.
   *
   * It writes into a pool the caller owns, which must start as a copy of the theory's, so that the theory's
   * constants (CF[colour], the rank Nc, ...) keep their ids in it. Elaborating everything a run loads into one pool,
   * and starting each equation's pool as a copy of it, keeps the ids of all loaded templates valid in every equation.
   * Macros are expanded first. A scalar product sp[p, q] is kept as written, up to the normalisation of
   * scalar_product(), and later stages substitute routed momenta for its symbols. Decimal literals are exact: 0.1 is
   * 1/10.
   */
  class Elaborator
  {
  public:
    /**
     * @brief An elaborator for expressions in this context.
     * @param theory the theory whose symbols expressions may use
     * @param context the momenta and free labels expressions may use besides
     * @param pool where results are stored: a copy of theory.pool, possibly grown since; it must outlive the
     * elaborator
     * @throws std::runtime_error if a momentum or label name is not a symbol, appears twice, is a value of the
     * theory (momenta) or a group (labels), or contains '$', which is reserved for the dummies of macros, or if the
     * pool is smaller than the theory's.
     */
    Elaborator(const Theory &theory, ElaborationContext context, ScalarPool &pool);

    /**
     * @brief The scalar an expression stands for, e.g. "ZA[pabs[p1]] sp[p1, p1]".
     * @throws std::runtime_error naming the offending part if the expression uses an unknown name, calls a head
     * with arguments that fit none of its forms, contains a tensor other than the frequency vec[p, 0] with a heat bath,
     * or uses a momentum outside a momentum slot.
     */
    ScalarId scalar(const Ast &expression);
    /**
     * @brief The tensor sum an expression stands for, e.g. "T[a1, A2, A3] transProj[p1, mu, rho] (I gamma[rho, d2,
     * d3])".
     *
     * Products of sums that contain tensors are multiplied out; scalar sums stay whole in the coefficients. Each
     * tensor call gets the form its arguments fit: labels take the types of the context labels and pass them on
     * through the slots they share, and a group named in front selects that group's form. Other labels are dummies
     * and must appear exactly twice in a term. A slot may hold a component number instead of a label: 0 in a Lorentz
     * slot with a heat bath, 1..dim in a slot of an explicit group. Tensors with a definition, such as transProj,
     * are kept. The frequency vec[p, 0] is a scalar inside powers and functions.
     * @throws std::runtime_error naming the offending part if a call fits no form or several (when the labels do not
     * determine the group, name it in front), a label appears too often or too rarely, a term lacks a free label, a
     * tensor is raised to a power or sits inside a scalar function, or for the errors of scalar().
     */
    TensorSum tensor(const Ast &expression);
    /**
     * @brief The momentum an expression stands for: a linear combination of context momenta with rational
     * coefficients, e.g. "(p1 - p2)/2", or 0.
     * @throws std::runtime_error if it is not one.
     */
    Momentum momentum(const Ast &expression);

    /// @brief The pool the results refer to.
    const ScalarPool &pool() const { return pool_; }
    /// @brief The pool the results refer to, for further arithmetic.
    ScalarPool &pool() { return pool_; }
    /// @brief The context.
    const ElaborationContext &context() const { return context_; }

  private:
    const Theory &theory_;
    ElaborationContext context_;
    ScalarPool &pool_;
    FreshLabels fresh_;
    std::string expression_; // the expression being elaborated, as written, for error messages

    std::set<std::string> written_dollar_names_; // names containing '$' in the expression as written

    // A product of a scalar and tensor calls, before the calls are resolved
    struct Monomial {
      ScalarId coefficient;
      std::vector<const Ast *> calls;
    };
    std::vector<Monomial> monomials_of(const Ast &node);
    bool contains_tensor(const Ast &node) const;
    bool is_frequency(const Ast &node) const;           // whether it is vec[p, 0] with a heat bath
    bool is_scalar(const Ast &node) const;              // whether it contains no tensors besides frequencies
    const Head *find_head(std::string_view name) const; // of the context or the theory; null if there is none
    class TermBuilder;                                  // makes the term of a monomial, see elaborate_term.cpp
    TensorTerm term_of(const Monomial &monomial);
    void begin(const Ast &expression);

    ScalarId scalar_of(const Ast &node);
    ScalarId call_of(const Ast &call);
    Momentum momentum_of(const Ast &node);
    bool contains_momentum(const Ast &node) const;
    std::string momentum_names() const;
    [[noreturn]] void fail(const std::string &message) const;
  };
} // namespace FunKit
