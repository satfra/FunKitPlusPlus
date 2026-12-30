#include "trace_function.hpp"

#include <algorithm>
#include <cstdint>
#include <map>
#include <optional>
#include <tuple>
#include <utility>

#include "cpp_code.hpp"
#include "exceptions.hpp"

namespace FunKit
{
  namespace
  {
    // Results that cost more get a name even if they are used only once
    constexpr int longest_expression = 20;

    // The operations of a trace, each once and simplified where numbers are involved
    class Operations
    {
    public:
      enum class Kind : std::uint8_t { Number, Input, Add, Subtract, Multiply, Negate };
      struct Node {
        Kind kind;
        double number = 0;  // for Number
        ScalarId input = 0; // for Input
        PosIdx a = 0, b = 0;
      };

      const std::vector<Node> &nodes() const { return nodes_; }

      PosIdx number(double value) { return intern({Kind::Number, value}); }

      PosIdx input(ScalarId scalar) { return intern({Kind::Input, 0, scalar}); }

      PosIdx add(PosIdx a, PosIdx b)
      {
        if (is_number(a) && is_number(b)) return number(nodes_[a].number + nodes_[b].number);
        if (is_number(a, 0)) return b;
        if (is_number(b, 0)) return a;
        if (nodes_[b].kind == Kind::Negate) return subtract(a, nodes_[b].a);
        if (nodes_[a].kind == Kind::Negate) return subtract(b, nodes_[a].a);
        return intern({Kind::Add, 0, 0, std::min(a, b), std::max(a, b)});
      }

      PosIdx subtract(PosIdx a, PosIdx b)
      {
        if (a == b) return number(0);
        if (is_number(a) && is_number(b)) return number(nodes_[a].number - nodes_[b].number);
        if (is_number(a, 0)) return negate(b);
        if (is_number(b, 0)) return a;
        if (nodes_[b].kind == Kind::Negate) return add(a, nodes_[b].a);
        return intern({Kind::Subtract, 0, 0, a, b});
      }

      PosIdx multiply(PosIdx a, PosIdx b)
      {
        if (is_number(a) && is_number(b)) return number(nodes_[a].number * nodes_[b].number);
        if (is_number(a, 0) || is_number(b, 0)) return number(0);
        if (is_number(a, 1)) return b;
        if (is_number(b, 1)) return a;
        // Signs move outwards, where sums absorb them
        for (const auto &[x, y] : {std::pair{a, b}, std::pair{b, a}})
          if (is_number(x) && nodes_[x].number < 0) return negate(multiply(number(-nodes_[x].number), y));
        return intern({Kind::Multiply, 0, 0, std::min(a, b), std::max(a, b)});
      }

      PosIdx negate(PosIdx a)
      {
        if (is_number(a)) return number(-nodes_[a].number);
        if (nodes_[a].kind == Kind::Negate) return nodes_[a].a;
        return intern({Kind::Negate, 0, 0, a});
      }

    private:
      std::vector<Node> nodes_;
      std::map<std::tuple<Kind, double, ScalarId, PosIdx, PosIdx>, PosIdx> known_;

      bool is_number(PosIdx a) const { return nodes_[a].kind == Kind::Number; }
      bool is_number(PosIdx a, double value) const { return is_number(a) && nodes_[a].number == value; }

      PosIdx intern(const Node &node)
      {
        const auto [it, is_new] = known_.try_emplace({node.kind, node.number, node.input, node.a, node.b},
                                                     static_cast<PosIdx>(nodes_.size()));
        if (is_new) nodes_.push_back(node);
        return it->second;
      }
    };

    // Adds the operations of a trace or table and returns the results of all of them
    template <class Trace>
    std::vector<PosIdx> simplify(const Trace &trace, std::span<const ScalarId> inputs, const ScalarPool &pool,
                                 Operations &operations)
    {
      std::vector<PosIdx> results;
      for (const auto &[kind, a, b, c] : trace.operations) {
        switch (kind) {
        case Operation::Kind::Constant:
          results.push_back(operations.number(trace.constants.at(a)));
          break;
        case Operation::Kind::Input: {
          const ScalarNode node = pool.node(inputs[a]);
          results.push_back(node.kind == ScalarKind::Number ? operations.number(static_cast<double>(node.number.num()) /
                                                                                static_cast<double>(node.number.den()))
                                                            : operations.input(inputs[a]));
          break;
        }
        case Operation::Kind::Add:
          results.push_back(operations.add(results.at(a), results.at(b)));
          break;
        case Operation::Kind::Subtract:
          results.push_back(operations.subtract(results.at(a), results.at(b)));
          break;
        case Operation::Kind::Multiply:
          results.push_back(operations.multiply(results.at(a), results.at(b)));
          break;
        case Operation::Kind::MultiplyAdd:
          results.push_back(operations.add(operations.multiply(results.at(a), results.at(b)), results.at(c)));
          break;
        case Operation::Kind::Negate:
          results.push_back(operations.negate(results.at(a)));
          break;
        }
      }
      return results;
    }

    // a + b or a - b. A minus sign at the start of b joins the operator.
    CppCode sum(const CppCode &a, const CppCode &b, bool minus)
    {
      std::string text = in_product(b);
      if (text.front() == '-') {
        text.erase(0, 1);
        minus = !minus;
      }
      return {a.text + (minus ? " - " : " + ") + text, Precedence::Sum, a.cost + b.cost + 1};
    }

    // Writes the definitions that some results need to `body`, and the inputs they use, x_1, x_2, ..., to `arguments`.
    // Returns the code of all results that are used. The definitions have the type `name_type`.
    std::vector<CppCode> write_definitions(const Operations &operations, std::span<const PosIdx> wanted,
                                           NumberType type, const std::string &name_type,
                                           std::vector<std::string> &body, std::vector<ScalarId> &arguments)
    {
      using Kind = Operations::Kind;
      const std::vector<Operations::Node> &nodes = operations.nodes();
      // How often each result is used; each comes after its operands
      std::vector<int> uses(nodes.size(), 0);
      for (const PosIdx node : wanted)
        ++uses[node];
      for (std::size_t i = nodes.size(); i-- > 0;) {
        if (uses[i] == 0 || nodes[i].kind == Kind::Number || nodes[i].kind == Kind::Input) continue;
        ++uses[nodes[i].a];
        if (nodes[i].kind != Kind::Negate) ++uses[nodes[i].b];
      }

      std::vector<CppCode> code(nodes.size());
      int names = 0;
      for (std::size_t i = 0; i < nodes.size(); ++i) {
        if (uses[i] == 0) continue;
        const Operations::Node &node = nodes[i];
        const CppCode &a = code[node.a], &b = code[node.b];
        switch (node.kind) {
        case Kind::Number:
          code[i] = cpp_constant(node.number, type);
          break;
        case Kind::Input:
          arguments.push_back(node.input);
          code[i] = {"x_" + std::to_string(arguments.size())};
          break;
        case Kind::Add:
          // A product with a minus sign is better subtracted than put first
          code[i] = a.text.front() == '-' && b.text.front() != '-' ? sum(b, a, false) : sum(a, b, false);
          break;
        case Kind::Subtract:
          code[i] = sum(a, b, true);
          break;
        case Kind::Multiply: {
          // Numbers go first
          const bool swap = nodes[node.b].kind == Kind::Number;
          const CppCode &first = swap ? b : a, &second = swap ? a : b;
          code[i] = {in_product(first) + " * " + as_later_factor(second), Precedence::Product, a.cost + b.cost + 1};
          break;
        }
        case Kind::Negate:
          code[i] = {"-" + in_product(a), Precedence::Product, a.cost + 1};
          break;
        }
        if ((uses[i] > 1 && code[i].cost > 0) || code[i].cost > longest_expression) {
          const std::string name = "v_" + std::to_string(++names);
          // Not const: in a template, the front end of CUDA would look for constants through all earlier results, which
          // takes many minutes for products of matrices
          body.push_back(name_type + " " + name + " = " + code[i].text + ";");
          code[i] = {name};
        }
      }
      return code;
    }

    // Whether a symbol occurs in a scalar
    bool depends_on(ScalarId scalar, ScalarId symbol, const ScalarPool &pool)
    {
      return scalar == symbol || std::ranges::any_of(pool.node(scalar).args, [&](ScalarId argument) {
               return depends_on(argument, symbol, pool);
             });
    }

    // A term of a sum: an expression times factors to some powers. The text of a factor starts with its operation, e.g.
    // " * x_1", and it has some operations itself.
    struct Term {
      CppCode code;
      std::map<std::string, int> factors = {};
    };
    int operations_of(const std::string &factor)
    {
      return static_cast<int>(std::ranges::count_if(factor, [](char c) { return c == '*' || c == '/'; }));
    }

    // The sum of some terms. Factors that several of them have are written once, e.g. (a * x_1 + b) * x_2 + c, where
    // the most frequent factor comes first. The sum in parentheses is computed before it is multiplied.
    CppCode sum_of(const std::vector<Term> &terms)
    {
      std::map<std::string, std::size_t> frequencies;
      for (const Term &term : terms)
        for (const auto &[factor, power] : term.factors)
          ++frequencies[factor];
      const auto most_frequent =
          std::ranges::max_element(frequencies, {}, [](const auto &entry) { return entry.second; });
      if (terms.size() > 1 && most_frequent != frequencies.end() && most_frequent->second > 1) {
        const std::string &factor = most_frequent->first;
        std::vector<Term> with, without;
        for (const Term &term : terms) {
          if (!term.factors.contains(factor)) {
            without.push_back(term);
            continue;
          }
          std::map<std::string, int> &others = with.emplace_back(term).factors;
          if (--others.at(factor) == 0) others.erase(factor);
        }
        const CppCode sum = sum_of(with);
        const CppCode product{in_product(sum) + factor, Precedence::Product, sum.cost + operations_of(factor)};
        if (without.empty()) return product;
        const CppCode rest = sum_of(without);
        return {product.text + " + " + rest.text, Precedence::Sum, product.cost + rest.cost + 1};
      }
      CppCode sum;
      for (const Term &term : terms) {
        CppCode product = term.code;
        for (const auto &[factor, power] : term.factors)
          for (int i = 0; i < power; ++i)
            product = {in_product(product) + factor, Precedence::Product, product.cost + operations_of(factor)};
        sum = sum.text.empty() ? product
                               : CppCode{sum.text + " + " + product.text, Precedence::Sum, sum.cost + product.cost + 1};
      }
      return sum;
    }

    // The number of additions and multiplications
    std::size_t count(const Operations &operations)
    {
      using Kind = Operations::Kind;
      return static_cast<std::size_t>(std::ranges::count_if(operations.nodes(), [](const Operations::Node &node) {
        return node.kind == Kind::Add || node.kind == Kind::Subtract || node.kind == Kind::Multiply;
      }));
    }
  } // namespace

  TraceFunction write_trace(const TraceResult &trace, std::span<const ScalarId> inputs, bool real, bool imaginary,
                            const ScalarPool &pool, NumberType type, bool with_derivatives)
  {
    using Kind = Operations::Kind;
    Operations operations;
    const std::vector<PosIdx> results = simplify(trace, inputs, pool, operations);
    const std::vector<Operations::Node> &nodes = operations.nodes();

    TraceFunction function;
    std::vector<PosIdx> returned;
    const auto part = [&](bool needed, const std::optional<PosIdx> &result) -> TraceFunction::Part {
      if (!needed || !result) return {};
      const PosIdx node = results.at(*result);
      if (nodes[node].kind == Kind::Number) return {false, nodes[node].number};
      returned.push_back(node);
      return {true};
    };
    function.real = part(real, trace.real);
    function.imaginary = part(imaginary, trace.imaginary);
    if (returned.empty()) return function;

    const std::vector<CppCode> code = write_definitions(
        operations, returned, type, with_derivatives ? "auto" : cpp_name(type), function.body, function.arguments);
    function.body.push_back(returned.size() == 1
                                ? "return " + code[returned[0]].text + ";"
                                : "return {" + code[returned[0]].text + ", " + code[returned[1]].text + "};");
    function.operations = count(operations);
    return function;
  }

  TableFunctions write_table_functions(const TraceFromTable &table, bool imaginary, const Lengths &lengths,
                                       std::span<const ScalarId> inputs, const ScalarPool &pool, NumberType type)
  {
    TableFunctions result;
    const std::string number = cpp_name(type);

    // The coefficients
    Operations operations;
    const std::vector<PosIdx> results = simplify(table, inputs, pool, operations);
    std::vector<PosIdx> coefficients;
    std::vector<const TraceFromTable::Part *> parts;
    for (const TraceFromTable::Part &part : table.parts) {
      if (part.imaginary != imaginary) continue;
      parts.push_back(&part);
      for (const std::optional<PosIdx> &coefficient : part.coefficients)
        coefficients.push_back(coefficient ? results.at(*coefficient) : operations.number(0));
    }
    result.entries = coefficients.size();
    result.coefficient_operations = count(operations);
    const std::vector<CppCode> code = write_definitions(operations, coefficients, NumberType::Double, "double",
                                                        result.coefficients, result.coefficient_arguments);
    for (std::size_t i = 0; i < coefficients.size(); ++i)
      result.coefficients.push_back("out[" + std::to_string(i) + " * stride] = " + alone(code[coefficients[i]]) + ";");

    // The trace: with the larger length u, the smaller one v and r = v/u, a part is
    //   f (a_0 + a_1 r + ...) r^p (u u/q_1^2) (u u/q_2^2) ... u^d
    const auto argument = [&](PosIdx input) {
      const ScalarId scalar = inputs[input];
      auto it = std::ranges::find(result.trace_arguments, scalar);
      if (it == result.trace_arguments.end()) it = result.trace_arguments.insert(it, scalar);
      return "x_" + std::to_string(it - result.trace_arguments.begin() + 1);
    };
    const auto sum = [&](bool loop_is_smaller) {
      const std::string larger = loop_is_smaller ? "s" : "l", smaller = loop_is_smaller ? "l" : "s";
      // Per product of lengths, the terms with it, which are then coefficients times dressings. The lengths come last,
      // as their high powers alone would be too small or too large for a float.
      std::map<std::map<std::string, int>, std::vector<Term>> terms;
      std::size_t offset = 0;
      for (const TraceFromTable::Part *part : parts) {
        const std::size_t count = part->coefficients.size();
        const std::string size = std::to_string(count),
                          first = std::to_string(offset + (loop_is_smaller ? 0 : count - 1));
        Term term;
        if (count == 1)
          term.code.text = "a[" + first + " * stride]";
        else
          term.code = {"polynomial<" + size + ">(a + " + first + " * stride, " + (loop_is_smaller ? "" : "-") +
                           "stride, r)",
                       Precedence::Atom, 2 * static_cast<int>(count - 1)};
        offset += count;

        for (const PosIdx factor : part->factors)
          ++term.factors[" * " + argument(factor)];
        const int highest = part->lowest + static_cast<int>(count) - 1;
        int ratios = loop_is_smaller ? part->lowest : part->degree - highest; // p
        int dimension = part->degree;                                         // d
        std::map<std::string, int> products_of_lengths;
        for (const auto &[input, power] : part->inverses) {
          // u u/q^2 is large if q has only the smaller length. Then it takes two powers of r, as r r u u = v v.
          const ScalarId other = loop_is_smaller ? *lengths.external : lengths.loop;
          const bool only_smaller = !depends_on(inputs[input], other, pool);
          for (int i = 0; i < power; ++i, dimension -= 2) {
            const bool take = only_smaller && ratios >= 2;
            if (take) ratios -= 2;
            const std::string &length = take ? smaller : larger;
            ++products_of_lengths[" * (" + length + " * " + length + " * " + argument(input) + ")"];
          }
        }
        if (ratios > 0) products_of_lengths[" * r"] = ratios;
        if (dimension != 0) products_of_lengths[(dimension > 0 ? " * " : " / ") + larger] = std::abs(dimension);
        terms[products_of_lengths].push_back(std::move(term));
      }
      std::vector<Term> sums;
      for (const auto &[products_of_lengths, with_them] : terms)
        sums.emplace_back(sum_of(with_them), products_of_lengths);
      const CppCode total = sum_of(sums);
      result.trace_operations += static_cast<std::size_t>(total.cost);
      return total.text.empty() ? cpp_number(0, type) : total.text;
    };
    if (!lengths.external) {
      result.trace.push_back("return " + sum(false) + ";");
      return result;
    }
    const std::string ratio = "[[maybe_unused]] const " + number + " r = ";
    result.trace = {"if (l <= s) {",  "  " + ratio + "l / s;",     "  return " + sum(true) + ";", "}",
                    ratio + "s / l;", "return " + sum(false) + ";"};
    return result;
  }
} // namespace FunKit
