#include "form_output.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

#include "exceptions.hpp"
#include "expr/parser.hpp"

namespace FunKit
{
  namespace
  {
    [[noreturn]] void not_understood(const std::string &text)
    {
      loud_throw("The output of FORM has '" + text + "', which is no sum, product or integer power.");
    }

    // number * a * b, where a and b are results of operations, or 1 if absent. A product stays in this form until it is
    // clear whether it can be part of a MultiplyAdd.
    struct Value {
      double number = 0;
      std::optional<PosIdx> a, b = std::nullopt;
    };

    class Reader
    {
    public:
      explicit Reader(const std::function<PosIdx(const std::string &)> &input) : input_(input) {}

      TraceResult result() &&
      {
        const auto part = [&](const std::string &name) {
          const auto it = assigned_.find(name);
          if (it == assigned_.end()) loud_throw("The output of FORM does not assign '" + name + "'.");
          return it->second;
        };
        const Value real = part("real"), imaginary = part("imaginary");
        if (real.number != 0) trace_.real = position(real);
        if (imaginary.number != 0) trace_.imaginary = position(imaginary);
        return std::move(trace_);
      }

      void assign(const std::string &name, const Ast &expression)
      {
        Value value = read(expression);
        if (value.a) value = {1, position(value)};
        assigned_[name] = value;
      }

    private:
      const std::function<PosIdx(const std::string &)> &input_;
      TraceResult trace_;
      std::map<std::string, Value> assigned_;
      std::map<std::tuple<Operation::Kind, PosIdx, PosIdx, PosIdx>, PosIdx> known_;

      PosIdx operation(Operation::Kind kind, PosIdx a, PosIdx b = 0, PosIdx c = 0)
      {
        const bool commutes =
            kind == Operation::Kind::Add || kind == Operation::Kind::Multiply || kind == Operation::Kind::MultiplyAdd;
        if (commutes && b < a) std::swap(a, b);
        const auto [it, added] = known_.try_emplace({kind, a, b, c}, static_cast<PosIdx>(trace_.operations.size()));
        if (added) trace_.operations.push_back({kind, a, b, c});
        return it->second;
      }

      PosIdx constant(double number)
      {
        auto it = std::ranges::find(trace_.constants, number);
        if (it == trace_.constants.end()) it = trace_.constants.insert(it, number);
        return operation(Operation::Kind::Constant, static_cast<PosIdx>(it - trace_.constants.begin()));
      }

      PosIdx position(const Value &value)
      {
        if (!value.a) return constant(value.number);
        const PosIdx product = value.b ? operation(Operation::Kind::Multiply, *value.a, *value.b) : *value.a;
        if (value.number == 1) return product;
        if (value.number == -1) return operation(Operation::Kind::Negate, product);
        return operation(Operation::Kind::Multiply, constant(value.number), product);
      }

      Value multiply(Value x, const Value &y)
      {
        x.number *= y.number;
        for (const auto &factor : {y.a, y.b}) {
          if (!factor) continue;
          if (x.b) x.a = operation(Operation::Kind::Multiply, *x.a, *std::exchange(x.b, std::nullopt));
          (x.a ? x.b : x.a) = factor;
        }
        return x;
      }

      Value power(const Value &base, long long exponent)
      {
        const double number = std::pow(base.number, static_cast<double>(exponent));
        if (!base.a) return {number, std::nullopt};
        if (exponent < 0) loud_throw("The output of FORM has a negative power.");
        // Squares of squares
        Value result{number, std::nullopt};
        for (PosIdx square = position({1, base.a, base.b}); exponent > 0; exponent /= 2) {
          if (exponent % 2 == 1) result = multiply(result, {1, square});
          if (exponent > 1) square = operation(Operation::Kind::Multiply, square, square);
        }
        return result;
      }

      Value add(const std::vector<Value> &terms)
      {
        double number = 0;
        std::vector<Value> rest;
        for (const Value &term : terms)
          if (!term.a)
            number += term.number;
          else if (term.number != 0)
            rest.push_back(term);
        if (rest.empty()) return {number, std::nullopt};
        // Start with what is no product, so that all products can be a MultiplyAdd
        std::optional<PosIdx> sum;
        if (number != 0) {
          sum = constant(number);
        } else {
          auto start = std::ranges::find_if(rest, [](const Value &v) { return v.number == 1 && !v.b; });
          if (start == rest.end()) start = std::ranges::find_if(rest, [](const Value &v) { return v.number > 0; });
          if (start == rest.end()) start = rest.begin();
          const Value first = *start;
          rest.erase(start);
          if (rest.empty()) return first;
          sum = position(first);
        }
        for (const Value &term : rest) {
          if (std::abs(term.number) == 1 && (!term.b || term.number < 0)) {
            const auto kind = term.number > 0 ? Operation::Kind::Add : Operation::Kind::Subtract;
            sum = operation(kind, *sum, position({1, term.a, term.b}));
          } else if (term.number == 1) {
            sum = operation(Operation::Kind::MultiplyAdd, *term.a, *term.b, *sum);
          } else {
            const PosIdx factor = constant(term.number);
            sum = term.b ? operation(Operation::Kind::MultiplyAdd,
                                     operation(Operation::Kind::Multiply, factor, *term.a), *term.b, *sum)
                         : operation(Operation::Kind::MultiplyAdd, factor, *term.a, *sum);
          }
        }
        return {1, sum};
      }

      Value read(const Ast &node)
      {
        switch (node.kind) {
        case AstKind::Integer: // may have more digits than an integer type
          return {std::stod(node.text), std::nullopt};
        case AstKind::Symbol: {
          if (const auto it = assigned_.find(node.text); it != assigned_.end()) return it->second;
          return {1, operation(Operation::Kind::Input, input_(node.text))};
        }
        case AstKind::Neg: {
          Value value = read(node.children[0]);
          value.number = -value.number;
          return value;
        }
        case AstKind::Plus: {
          std::vector<Value> terms;
          for (const Ast &child : node.children)
            terms.push_back(read(child));
          return add(terms);
        }
        case AstKind::Times: {
          Value product{1, std::nullopt};
          for (const Ast &child : node.children)
            product = multiply(product, read(child));
          return product;
        }
        case AstKind::Power:
          if (node.children[1].kind != AstKind::Integer) break;
          return power(read(node.children[0]), std::stoll(node.children[1].text));
        default:
          break;
        }
        not_understood(to_text(node));
      }
    };

    // FORM breaks lines anywhere, also in a number, and marks its own names with a trailing _
    std::string without_breaks(std::string_view text)
    {
      std::string joined;
      for (const char c : text)
        if (c != ' ' && c != '\n' && c != '\r' && c != '\t' && c != '\\' && c != '_') joined += c;
      return joined;
    }

    Ast parse(std::string_view text)
    {
      try {
        return parse_expr(text);
      } catch (const ParseError &) {
        not_understood(std::string(text));
      }
    }

    ScalarId polynomial(const Ast &node, const std::function<ScalarId(const std::string &)> &symbol, ScalarPool &pool)
    {
      const auto children = [&] {
        std::vector<ScalarId> parts;
        for (const Ast &child : node.children)
          parts.push_back(polynomial(child, symbol, pool));
        return parts;
      };
      switch (node.kind) {
      case AstKind::Integer:
        return pool.number(Rational::parse(node.text));
      case AstKind::Symbol:
        return symbol(node.text);
      case AstKind::Plus:
        return pool.add(children());
      case AstKind::Times:
        return pool.mul(children());
      case AstKind::Neg:
        return pool.mul(pool.number(-1), children()[0]);
      case AstKind::Power:
        if (node.children[1].kind != AstKind::Integer) break;
        return pool.pow(polynomial(node.children[0], symbol, pool), Rational::parse(node.children[1].text));
      default:
        break;
      }
      not_understood(to_text(node));
    }
  } // namespace

  ScalarId read_form_polynomial(std::string_view text, const std::function<ScalarId(const std::string &)> &symbol,
                                ScalarPool &pool)
  {
    return polynomial(parse(without_breaks(text)), symbol, pool);
  }

  TraceResult read_form_output(std::string_view text, const std::function<PosIdx(const std::string &)> &input)
  {
    const std::string joined = without_breaks(text);
    Reader reader(input);
    std::string_view rest = joined;
    while (!rest.empty()) {
      const std::size_t end = rest.find(';');
      const std::string_view statement = rest.substr(0, end);
      const std::size_t equal = statement.find('=');
      if (end == std::string_view::npos || equal == std::string_view::npos) not_understood(std::string(statement));
      reader.assign(std::string(statement.substr(0, equal)), parse(statement.substr(equal + 1)));
      rest.remove_prefix(end + 1);
    }
    return std::move(reader).result();
  }
} // namespace FunKit
