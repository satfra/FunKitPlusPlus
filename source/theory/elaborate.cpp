#include "theory/elaborate.hpp"

#include <algorithm>
#include <cstdint>
#include <map>
#include <set>
#include <span>
#include <string_view>
#include <utility>

#include "../text.hpp"
#include "exceptions.hpp"
#include "expr/parser.hpp"
#include "theory/theory.hpp"

namespace FunKit
{
  namespace
  {
    // The exact value of a decimal literal such as "1.5", "-.25" or "0.1"
    Rational decimal(std::string_view text)
    {
      const bool negative = text.front() == '-';
      if (negative) text.remove_prefix(1);
      const std::size_t dot = text.find('.');
      const std::string_view whole = text.substr(0, dot);
      Rational value = whole.empty() ? Rational(0) : Rational::parse(whole);
      Rational scale = 1;
      for (char digit : text.substr(dot + 1)) {
        scale = scale * Rational(1, 10);
        value = value + scale * (digit - '0');
      }
      return negative ? -value : value;
    }

    std::string arguments(std::size_t count)
    {
      return std::to_string(count) + (count == 1 ? " argument" : " arguments");
    }
  } // namespace

  Elaborator::Elaborator(const Theory &theory, ElaborationContext context, ScalarPool &pool)
      : theory_(theory), context_(std::move(context)), pool_(pool)
  {
    if (pool_.size() < theory_.pool.size())
      loud_throw("The pool of an Elaborator must start as a copy of the theory's pool.");
    const auto &momenta = context_.momenta;
    for (auto it = momenta.begin(); it != momenta.end(); ++it) {
      if (!is_symbol_name(*it)) throw InputError("The momentum name '" + *it + "' must be a symbol.");
      if (std::find(momenta.begin(), it, *it) != it) throw InputError("The momentum '" + *it + "' appears twice.");
      if (theory_.symbols.find_value(*it))
        throw InputError("The momentum '" + *it + "' is already a value of the theory.");
    }
    const auto &labels = context_.labels;
    for (auto it = labels.begin(); it != labels.end(); ++it) {
      const std::string &name = it->name;
      if (!is_symbol_name(name)) throw InputError("The label name '" + name + "' must be a symbol.");
      if (name.find('$') != std::string::npos)
        throw InputError("The label '" + name + "' contains '$', which is reserved for the dummies of macros.");
      if (std::find_if(labels.begin(), it, [&](const Label &other) { return other.name == name; }) != it)
        throw InputError("The label '" + name + "' appears twice.");
      if (std::ranges::find(momenta, name) != momenta.end())
        throw InputError("The label '" + name + "' is also a momentum.");
      if (theory_.find_group(name)) throw InputError("The label '" + name + "' is a group.");
    }
  }

  void Elaborator::begin(const Ast &expression)
  {
    expression_ = to_text(expression);
    written_dollar_names_.clear();
    const auto collect = [&](const auto &self, const Ast &node) -> void {
      if (node.kind == AstKind::Symbol && node.text.find('$') != std::string::npos)
        written_dollar_names_.insert(node.text);
      for (const Ast &child : node.children)
        self(self, child);
    };
    collect(collect, expression);
  }

  ScalarId Elaborator::scalar(const Ast &expression)
  {
    begin(expression);
    return scalar_of(expand_macros(expression, theory_.symbols, fresh_));
  }

  Momentum Elaborator::momentum(const Ast &expression)
  {
    begin(expression);
    return momentum_of(expand_macros(expression, theory_.symbols, fresh_));
  }

  TensorSum Elaborator::tensor(const Ast &expression)
  {
    begin(expression);
    const Ast expanded = expand_macros(expression, theory_.symbols, fresh_);
    TensorSum sum{context_.momenta, context_.labels, {}};
    for (const Monomial &monomial : monomials_of(expanded)) {
      const ScalarNode coefficient = pool_.node(monomial.coefficient);
      if (coefficient.kind == ScalarKind::Number && coefficient.number.is_zero()) continue;
      sum.terms.push_back(term_of(monomial));
    }
    return sum;
  }

  const Head *Elaborator::find_head(std::string_view name) const
  {
    const auto it = std::ranges::find(context_.tensors, name, [](const Head *head) { return head->name; });
    return it != context_.tensors.end() ? *it : theory_.symbols.find_head(name);
  }

  bool Elaborator::contains_tensor(const Ast &node) const
  {
    if (node.kind == AstKind::Call && node.children.front().kind == AstKind::Symbol) {
      const Head *head = find_head(node.children.front().text);
      if (head && head->kind == HeadKind::Tensor) return true;
    }
    return std::ranges::any_of(node.children, [&](const Ast &child) { return contains_tensor(child); });
  }

  bool Elaborator::is_frequency(const Ast &node) const
  {
    if (!theory_.spacetime.heat_bath || node.kind != AstKind::Call || node.children.size() != 3) return false;
    const Ast &head = node.children[0], &component = node.children[2];
    return head.kind == AstKind::Symbol && head.text == "vec" && component.kind == AstKind::Integer &&
           Rational::parse(component.text).is_zero();
  }

  bool Elaborator::is_scalar(const Ast &node) const
  {
    if (!contains_tensor(node) || is_frequency(node)) return true;
    if (node.kind == AstKind::Call && find_head(node.children.front().text)->kind == HeadKind::Tensor) return false;
    return std::ranges::all_of(node.children, [&](const Ast &child) { return is_scalar(child); });
  }

  std::vector<Elaborator::Monomial> Elaborator::monomials_of(const Ast &node)
  {
    const std::string in = ", in '" + expression_ + "'.";
    if (!contains_tensor(node)) return {{scalar_of(node), {}}};
    switch (node.kind) {
    case AstKind::Plus: {
      std::vector<Monomial> result;
      for (const Ast &child : node.children)
        for (Monomial &monomial : monomials_of(child))
          result.push_back(std::move(monomial));
      return result;
    }
    case AstKind::Neg: {
      std::vector<Monomial> result = monomials_of(node.children.front());
      for (Monomial &monomial : result)
        monomial.coefficient = pool_.mul(pool_.number(-1), monomial.coefficient);
      return result;
    }
    case AstKind::Times: {
      // Multiply out: every monomial of the product so far times every monomial of the next factor
      std::vector<Monomial> result{{pool_.number(1), {}}};
      for (const Ast &child : node.children) {
        const std::vector<Monomial> factor = monomials_of(child);
        std::vector<Monomial> next;
        next.reserve(result.size() * factor.size());
        for (const Monomial &a : result)
          for (const Monomial &b : factor) {
            Monomial product{pool_.mul(a.coefficient, b.coefficient), a.calls};
            product.calls.insert(product.calls.end(), b.calls.begin(), b.calls.end());
            next.push_back(std::move(product));
          }
        result = std::move(next);
      }
      return result;
    }
    case AstKind::Power:
      if (is_scalar(node)) return {{scalar_of(node), {}}};
      fail("A tensor cannot be raised to a power" + in);
    case AstKind::Call: {
      const Ast &head_ast = node.children.front();
      if (head_ast.kind != AstKind::Symbol) fail("Only names can be called" + in);
      const Head *head = find_head(head_ast.text);
      if (!head) fail("Unknown head '" + head_ast.text + "' in '" + expression_ + "'; declare functions in [symbols].");
      if (head->kind == HeadKind::Tensor) return {{pool_.number(1), {&node}}};
      for (std::size_t i = 1; i < node.children.size(); ++i)
        if (!is_scalar(node.children[i]))
          fail("'" + head_ast.text + "' takes scalars, but '" + to_text(node.children[i]) + "' is a tensor" + in);
      return {{scalar_of(node), {}}};
    }
    case AstKind::List:
      fail("A list is not a scalar" + in);
    default:
      break;
    }
    fail("Unexpected expression" + in);
  }

  void Elaborator::fail(const std::string &message) const { throw InputError(message); }

  std::string Elaborator::momentum_names() const
  {
    return context_.momenta.empty() ? "(none)" : join(context_.momenta, ", ");
  }

  ScalarId Elaborator::scalar_of(const Ast &node)
  {
    const std::string in = " in '" + expression_ + "'";
    switch (node.kind) {
    case AstKind::Integer:
      return pool_.number(Rational::parse(node.text));
    case AstKind::Decimal:
      return pool_.number(decimal(node.text));
    case AstKind::Symbol: {
      if (const auto value = theory_.symbols.find_value(node.text)) return *value;
      if (std::ranges::find(context_.momenta, node.text) != context_.momenta.end())
        fail("The momentum '" + node.text + "' may only appear in a momentum slot, as in sp[" + node.text + ", " +
             node.text + "]," + in + ".");
      fail("Unknown symbol '" + node.text + "'" + in + "; declare parameters in [symbols].");
    }
    case AstKind::Pattern:
      fail("The pattern " + node.text + "_ may only appear on the left-hand side of a macro," + in + ".");
    case AstKind::Call:
      return call_of(node);
    case AstKind::Plus: {
      std::vector<ScalarId> terms;
      for (const Ast &child : node.children)
        terms.push_back(scalar_of(child));
      return pool_.add(terms);
    }
    case AstKind::Times: {
      std::vector<ScalarId> factors;
      for (const Ast &child : node.children)
        factors.push_back(scalar_of(child));
      return pool_.mul(factors);
    }
    case AstKind::Power: {
      const ScalarId base = scalar_of(node.children[0]);
      return pool_.pow(base, scalar_of(node.children[1]));
    }
    case AstKind::Neg:
      return pool_.mul(pool_.number(-1), scalar_of(node.children[0]));
    case AstKind::List:
      fail("A list is not a scalar," + in + ".");
    }
    fail("Unexpected expression" + in + ".");
  }

  ScalarId Elaborator::call_of(const Ast &call)
  {
    const std::string in = " in '" + expression_ + "'";
    const Ast &head_ast = call.children.front();
    if (head_ast.kind != AstKind::Symbol) fail("Only names can be called," + in + ".");
    const std::string &name = head_ast.text;
    const Head *head = find_head(name);
    if (!head) fail("Unknown head '" + name + "'" + in + "; declare functions in [symbols].");

    const std::span<const Ast> args(call.children.begin() + 1, call.children.end());
    const auto check_count = [&](std::size_t count) {
      if (args.size() != count)
        fail("'" + name + "' takes " + arguments(count) + ", but is called with " + std::to_string(args.size()) + in +
             ".");
    };

    switch (head->kind) {
    case HeadKind::Function: {
      check_count(head->forms.front().slots.size());
      std::vector<ScalarId> values;
      for (const Ast &arg : args)
        values.push_back(scalar_of(arg));
      if (name == "Sqrt") return pool_.pow(values.front(), Rational(1, 2));
      return pool_.call(name, std::move(values));
    }
    case HeadKind::Constant: {
      // The arguments name a group, and for dim also one of its representations
      for (const HeadForm &form : head->forms) {
        if (form.slots.size() != args.size()) continue;
        bool fits = true;
        for (std::size_t i = 0; i < args.size() && fits; ++i) {
          const Slot &slot = form.slots[i];
          const Group &group = theory_.groups[slot.group];
          const std::string &expected =
              slot.kind == SlotKind::Group ? group.name : group.representations[slot.representation].name;
          fits = args[i].kind == AstKind::Symbol && args[i].text == expected;
        }
        if (fits) return form.value;
      }
      check_count(head->forms.front().slots.size());
      if (args.size() == 1) fail("'" + to_text(args[0]) + "' is not a group with a constant " + name + "," + in + ".");
      fail("'" + join(args, ", ", [](const Ast &arg) { return to_text(arg); }) +
           "' names no group and representation of it," + in + ".");
    }
    case HeadKind::ScalarProduct: {
      check_count(2);
      // Kept as written, up to normalisation
      const Momentum a = momentum_of(args[0]);
      return scalar_product(pool_, name, a, momentum_of(args[1]), context_.momenta);
    }
    case HeadKind::Tensor:
      if (is_frequency(call)) return frequency_of(pool_, momentum_of(args[0]), context_.momenta);
      fail("'" + name + "' is a tensor, which a scalar cannot contain," + in + ".");
    case HeadKind::Macro:
      break; // expanded before
    }
    fail("Unexpected call of '" + name + "'" + in + ".");
  }

  bool Elaborator::contains_momentum(const Ast &node) const
  {
    if (node.kind == AstKind::Symbol) return std::ranges::find(context_.momenta, node.text) != context_.momenta.end();
    return std::ranges::any_of(node.children, [&](const Ast &child) { return contains_momentum(child); });
  }

  Momentum Elaborator::momentum_of(const Ast &node)
  {
    const auto not_linear = [&]() -> Momentum {
      fail("'" + to_text(node) + "' is not a linear combination of the momenta " + momentum_names() + ", in '" +
           expression_ + "'.");
    };
    Momentum result{decltype(Momentum::coefficients)(context_.momenta.size())};
    switch (node.kind) {
    case AstKind::Integer:
      if (node.text != "0") return not_linear();
      return result;
    case AstKind::Symbol: {
      const auto it = std::ranges::find(context_.momenta, node.text);
      if (it == context_.momenta.end()) return not_linear();
      result.coefficients[static_cast<std::size_t>(it - context_.momenta.begin())] = 1;
      return result;
    }
    case AstKind::Plus:
      for (const Ast &child : node.children) {
        const Momentum term = momentum_of(child);
        for (std::size_t i = 0; i < result.coefficients.size(); ++i)
          result.coefficients[i] = result.coefficients[i] + term.coefficients[i];
      }
      return result;
    case AstKind::Neg:
      result = momentum_of(node.children[0]);
      for (Rational &coefficient : result.coefficients)
        coefficient = -coefficient;
      return result;
    case AstKind::Times: {
      // One factor is a momentum, the others are numbers
      const Ast *momentum_factor = nullptr;
      Rational weight = 1;
      for (const Ast &child : node.children) {
        if (contains_momentum(child)) {
          if (momentum_factor) return not_linear();
          momentum_factor = &child;
          continue;
        }
        const ScalarNode factor = pool_.node(scalar_of(child));
        if (factor.kind != ScalarKind::Number) return not_linear();
        weight = weight * factor.number;
      }
      if (!momentum_factor) return not_linear();
      result = momentum_of(*momentum_factor);
      for (Rational &coefficient : result.coefficients)
        coefficient = weight * coefficient;
      return result;
    }
    default:
      return not_linear();
    }
  }
} // namespace FunKit
