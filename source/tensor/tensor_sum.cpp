#include "tensor/tensor_sum.hpp"

#include <cstdlib>

#include "theory/theory.hpp"

namespace FunKit
{
  namespace
  {
    Ast symbol(const std::string &name) { return {AstKind::Symbol, name, {}, 0}; }
    Ast integer(std::int64_t value) { return {AstKind::Integer, std::to_string(value), {}, 0}; }
    Ast node(AstKind kind, std::vector<Ast> children) { return {kind, "", std::move(children), 0}; }

    Ast factor_ast(const TensorFactor &factor, const TensorSum &sum, const TensorTerm &term, const Theory &theory,
                   const std::vector<std::string> &momenta)
    {
      std::vector<Ast> children{symbol(factor.head->name)};
      const HeadForm &form = factor.head->forms[factor.form];
      if (form.group) children.push_back(symbol(theory.groups[*form.group].name));
      for (const Argument &argument : factor.arguments) {
        if (const auto *label = std::get_if<LabelId>(&argument))
          children.push_back(
              symbol(*label < sum.free.size() ? sum.free[*label].name : term.dummies[*label - sum.free.size()].name));
        else if (const auto *component = std::get_if<Component>(&argument))
          children.push_back(integer(component->value));
        else
          children.push_back(momentum_ast(term.momenta[std::get<MomentumId>(argument).value], momenta));
      }
      return node(AstKind::Call, std::move(children));
    }
  } // namespace

  std::string to_text(const TensorSum &sum, const ScalarPool &pool, const Theory &theory)
  {
    std::vector<Ast> terms;
    for (const TensorTerm &term : sum.terms) {
      // The coefficient's factors, then the tensors, in one product; a sign in front. The pool writes the sign on
      // the first factor of a product: -2 x, -I/2 x.
      Ast coefficient = pool.to_ast(term.coefficient);
      std::vector<Ast> factors;
      if (coefficient.kind == AstKind::Times)
        factors = std::move(coefficient.children);
      else
        factors.push_back(std::move(coefficient));
      bool negative = false;
      Ast &first = factors.front();
      if (first.kind == AstKind::Integer && first.text.starts_with('-')) {
        negative = true;
        first.text.erase(0, 1);
      } else if (first.kind == AstKind::Neg) {
        negative = true;
        first = Ast(first.children.front());
      }
      if (first.kind == AstKind::Integer && first.text == "1") factors.erase(factors.begin());
      for (const TensorFactor &factor : term.factors)
        factors.push_back(factor_ast(factor, sum, term, theory, sum.momenta));
      Ast product = factors.empty()       ? integer(1)
                    : factors.size() == 1 ? std::move(factors.front())
                                          : node(AstKind::Times, std::move(factors));
      terms.push_back(negative ? node(AstKind::Neg, {std::move(product)}) : std::move(product));
    }
    if (terms.empty()) return "0";
    if (terms.size() == 1) return to_text(terms.front());
    return to_text(node(AstKind::Plus, std::move(terms)));
  }
} // namespace FunKit
