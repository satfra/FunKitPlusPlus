#include "emit/cpp_scalars.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <numbers>
#include <optional>
#include <set>
#include <unordered_map>
#include <utility>

#include "cpp_code.hpp"
#include "exceptions.hpp"
#include "shared_arguments.hpp"
#include "tensor/momentum.hpp"
#include "trace/scalar_value.hpp"

namespace FunKit
{
  namespace
  {
    // The names of the built-in functions in C++; Sqrt becomes a power when an expression is read
    const std::map<std::string, std::string, std::less<>> cpp_functions{
        {"Sqrt", "sqrt"}, {"Exp", "exp"}, {"Log", "log"}, {"Sin", "sin"},
        {"Cos", "cos"},   {"Tan", "tan"}, {"Abs", "abs"}, {"ArcTan", "atan2"}};

    // Writes scalars in two passes over the same parts: count() finds how often each is used, write() writes it
    class Writer
    {
    public:
      Writer(ScalarPool &pool, NumberType type, const std::map<std::string, std::string> &shared_grids,
             const std::set<std::string> &looked_up)
          : pool_(pool), type_(type), shared_grids_(shared_grids), looked_up_(looked_up)
      {
      }

      CppScalars write(std::span<const ScalarId> scalars)
      {
        for (const ScalarId scalar : scalars)
          count(scalar);
        CppScalars code;
        for (const ScalarId scalar : scalars) {
          code.expressions.push_back(alone(write(scalar)));
          code.definitions_needed.push_back(definitions_.size());
        }
        code.definitions = std::move(definitions_);
        code.function_values = function_values_;
        return code;
      }

    private:
      // A product: coefficient times roots to integer powers, which are not 0
      struct Product {
        double coefficient = 1;
        std::vector<std::pair<ScalarId, std::int64_t>> factors;
      };

      // Where functions are looked up: the label of their grid and the arguments
      using GridPosition = std::pair<std::string, std::vector<ScalarId>>;

      static constexpr int call_cost = 10, division_cost = 4;
      static constexpr int inline_cost = 2; // parts that are used again get a name if they cost more

      ScalarPool &pool_;
      const NumberType type_;
      const std::map<std::string, std::string> &shared_grids_;
      const std::set<std::string> &looked_up_;
      std::size_t function_values_ = 0;
      const EvaluationPoint no_point_;
      std::unordered_map<ScalarId, std::optional<double>> constants_;
      std::unordered_map<ScalarId, int> uses_, reciprocal_uses_;
      std::unordered_map<ScalarId, CppCode> written_, reciprocals_;
      std::map<GridPosition, int> functions_at_;       // how many functions are looked up there
      std::map<GridPosition, std::string> grid_names_; // of the positions that have a name
      std::vector<std::string> definitions_;

      std::string literal(double value) const { return cpp_number(value, type_); }

      std::vector<ScalarId> arguments(ScalarId scalar) const
      {
        const ScalarNode node = pool_.node(scalar);
        return {node.args.begin(), node.args.end()};
      }

      // The value of a scalar without symbols other than Pi and functions other than built-in ones
      std::optional<double> constant(ScalarId scalar)
      {
        if (const auto it = constants_.find(scalar); it != constants_.end()) return it->second;
        const ScalarNode node = pool_.node(scalar);
        bool is_constant = true;
        if (node.kind == ScalarKind::Symbol) is_constant = pool_.name(node) == "Pi";
        if (node.kind == ScalarKind::Call) is_constant = cpp_functions.contains(pool_.name(node));
        for (const ScalarId argument : arguments(scalar))
          is_constant = is_constant && constant(argument);
        std::optional<double> value;
        if (is_constant) {
          const std::complex<double> number = ScalarEvaluator(pool_, no_point_)(scalar);
          if (number.imag() != 0 || !std::isfinite(number.real()))
            loud_throw("The number " + pool_.to_text(scalar) + " is not real or not finite.");
          value = number.real();
        }
        constants_.emplace(scalar, value);
        return value;
      }

      // For base^(1/n), the base and n
      std::optional<std::pair<ScalarId, std::int64_t>> as_root(ScalarId scalar) const
      {
        const ScalarNode node = pool_.node(scalar);
        if (node.kind != ScalarKind::Mul || node.number != 1 || node.args.size() != 1) return std::nullopt;
        const Rational exponent = node.weights[0];
        if (exponent.num() != 1 || exponent.is_integer()) return std::nullopt;
        return std::pair{node.args[0], exponent.den()};
      }

      // For Sqrt[x^2], x
      std::optional<ScalarId> as_absolute_value(ScalarId base, std::int64_t root) const
      {
        const ScalarNode node = pool_.node(base);
        if (root != 2 || node.kind != ScalarKind::Mul || node.number != 1 || node.args.size() != 1 ||
            node.weights[0] != 2)
          return std::nullopt;
        return node.args[0];
      }

      Product as_product(ScalarId scalar)
      {
        const ScalarNode node = pool_.node(scalar);
        const std::vector<Rational> exponents(node.weights.begin(), node.weights.end());
        const std::vector<ScalarId> bases = arguments(scalar);
        Product product{*constant(pool_.number(node.number)), {}};
        for (std::size_t i = 0; i < bases.size(); ++i) {
          const ScalarId factor = pool_.pow(bases[i], exponents[i]);
          if (const auto value = constant(factor))
            product.coefficient *= *value;
          else
            product.factors.emplace_back(pool_.pow(bases[i], Rational(1, exponents[i].den())), exponents[i].num());
        }
        return product;
      }

      // For a call of a function that shares its grid
      std::optional<GridPosition> grid_position(ScalarId call) const
      {
        const ScalarNode node = pool_.node(call);
        if (node.kind != ScalarKind::Call) return std::nullopt;
        const auto grid = shared_grids_.find(pool_.name(node));
        if (grid == shared_grids_.end()) return std::nullopt;
        return GridPosition{grid->second, arguments(call)};
      }

      void count(ScalarId scalar)
      {
        if (constant(scalar) || ++uses_[scalar] > 1) return;
        // The arguments are written once for all functions
        if (const auto position = grid_position(scalar); position && ++functions_at_[*position] > 1) return;
        if (const auto root = as_root(scalar)) {
          count(as_absolute_value(root->first, root->second).value_or(root->first));
          return;
        }
        if (pool_.node(scalar).kind == ScalarKind::Mul) {
          for (const auto &[root, power] : as_product(scalar).factors)
            if (power > 0 || ++reciprocal_uses_[root] == 1) count(root);
          return;
        }
        for (const ScalarId argument : arguments(scalar))
          count(argument);
      }

      // Gives a scalar a name
      void define(CppCode &code)
      {
        const std::string name = "s_" + std::to_string(definitions_.size() - grid_names_.size() + 1);
        definitions_.push_back("const auto " + name + " = " + alone(code) + ";");
        code = {name};
      }

      // The argument in which two positions on the same grid differ, if it is a single one of several
      static std::optional<std::size_t> moved_axis(const GridPosition &from, const GridPosition &to)
      {
        const std::vector<ScalarId> &a = from.second, &b = to.second;
        if (from.first != to.first || a.size() != b.size() || a.size() < 2) return std::nullopt;
        const auto [first, other] = std::ranges::mismatch(a, b);
        if (first == a.end() || !std::equal(first + 1, a.end(), other + 1)) return std::nullopt;
        return static_cast<std::size_t>(first - a.begin());
      }

      // Whether something else is looked up at this position, or at one that differs in a single argument
      bool shares_position(const GridPosition &position) const
      {
        return functions_at_.at(position) > 1 || std::ranges::any_of(functions_at_, [&](const auto &other) {
                 return moved_axis(other.first, position).has_value();
               });
      }

      // The name of a position on a shared grid, for which `function` is asked if it has none yet
      std::string grid_name(const GridPosition &position, const std::string &function)
      {
        if (const auto it = grid_names_.find(position); it != grid_names_.end()) return it->second;
        const std::string arguments = argument_list(position.second).text;
        const bool looked_up = looked_up_.contains(function);
        std::string index =
            looked_up ? "position_of(" + function + ", " + arguments + ")" : function + ".index(" + arguments + ")";
        for (const auto &[named, name] : grid_names_)
          if (const auto axis = moved_axis(named, position)) {
            index = (looked_up ? "position_moved_along<" : "index_moved_along<") + std::to_string(*axis) + ">(" +
                    function + ", " + name + ", " + arguments + ")";
            break;
          }
        const std::string name = "i_" + std::to_string(grid_names_.size() + 1);
        definitions_.push_back("const auto " + name + " = " + index + ";");
        return grid_names_.emplace(position, name).first->second;
      }

      // Arguments of a call, separated by commas
      CppCode argument_list(const std::vector<ScalarId> &scalars)
      {
        CppCode list;
        for (const ScalarId scalar : scalars) {
          const CppCode &written = write(scalar);
          list.text += (list.text.empty() ? "" : ", ") + alone(written);
          list.cost += written.cost;
        }
        return list;
      }

      static void multiply(CppCode &product, const CppCode &factor)
      {
        if (product.text.empty()) {
          product = factor;
          return;
        }
        product = {in_product(product) + " * " + as_later_factor(factor), Precedence::Product,
                   product.cost + factor.cost + 1};
      }

      // Powers are written as x * x and (x * x) * (x * x), which the compiler recognises when they occur again
      CppCode power(CppCode base, std::int64_t n)
      {
        if (n == 1) return base;
        if (base.cost > 0) define(base);
        CppCode half = power(base, n / 2);
        if (n >= 8) define(half);
        CppCode result{"(" + half.text + " * " + half.text + ")", Precedence::Parentheses, 2 * half.cost + 1};
        if (n % 2 == 1)
          result = {"(" + result.text + " * " + base.text + ")", Precedence::Parentheses, result.cost + 1};
        return result;
      }

      const CppCode &write(ScalarId scalar)
      {
        if (const auto it = written_.find(scalar); it != written_.end()) return it->second;
        CppCode code = code_of(scalar);
        if (uses_[scalar] > 1 && code.cost > inline_cost) define(code);
        return written_.emplace(scalar, std::move(code)).first->second;
      }

      CppCode code_of(ScalarId scalar)
      {
        if (const auto value = constant(scalar)) {
          CppCode code = cpp_constant(*value, type_);
          if (*value < 0) code.precedence = Precedence::Sum;
          return code;
        }
        const ScalarNode node = pool_.node(scalar);
        switch (node.kind) {
        case ScalarKind::Symbol:
          if (pool_.name(node).find('_') == std::string::npos) check_cpp_name(pool_.name(node));
          return {pool_.name(node)};
        case ScalarKind::Call:
          return call(scalar);
        case ScalarKind::Add:
          return sum(scalar);
        case ScalarKind::Mul:
          return as_root(scalar) ? root(scalar) : product(as_product(scalar));
        case ScalarKind::Pow: {
          const std::vector<ScalarId> args = arguments(scalar);
          const CppCode base = write(args[0]), exponent = write(args[1]);
          return {"pow(" + alone(base) + ", " + alone(exponent) + ")", Precedence::Atom,
                  base.cost + exponent.cost + call_cost};
        }
        case ScalarKind::Number:
        case ScalarKind::Imag:
          break;
        }
        loud_throw("Only real scalars have C++ code, not " + pool_.to_text(scalar) + ".");
      }

      CppCode call(ScalarId scalar)
      {
        const std::string head = pool_.name(pool_.node(scalar));
        if (head == turned_angle) return turned(arguments(scalar));
        if (head == "vec" || std::ranges::find(scalar_product_heads, head) != scalar_product_heads.end())
          loud_throw("Momenta have no C++ code: " + pool_.to_text(scalar) + ".");
        const auto builtin = cpp_functions.find(head);
        if (builtin == cpp_functions.end()) {
          check_cpp_name(head);
          ++function_values_;
        }
        const bool looked_up = looked_up_.contains(head);
        if (const auto position = grid_position(scalar); position && shares_position(*position)) {
          const std::string index = grid_name(*position, head);
          return {looked_up ? "look_up_at(" + head + ", " + index + ")" : head + ".at(" + index + ")", Precedence::Atom,
                  call_cost};
        }
        std::vector<ScalarId> args = arguments(scalar);
        if (head == "ArcTan") std::ranges::reverse(args); // atan2(y, x)
        const CppCode list = argument_list(args);
        if (looked_up) return {"look_up(" + head + ", " + list.text + ")", Precedence::Atom, call_cost + list.cost};
        return {(builtin == cpp_functions.end() ? head : builtin->second) + "(" + list.text + ")", Precedence::Atom,
                call_cost + list.cost};
      }

      // sign * angle + turn * Pi between -Pi and Pi, for the arguments of a turned_angle
      CppCode turned(const std::vector<ScalarId> &args)
      {
        constexpr double pi = std::numbers::pi;
        CppCode angle = write(args[0]);
        if (angle.cost > 0) define(angle);
        const bool reflected = *constant(args[1]) < 0;
        const double turn = *constant(args[2]) * pi;
        const std::string start = reflected ? "-" + angle.text : angle.text;
        if (turn == 0) return {start, Precedence::Product, 1};
        // Beyond the limit, the result leaves the interval on the side of the turn
        const double end = turn > 0 ? pi : -pi;
        const double limit = reflected ? turn - end : end - turn;
        const std::string beyond = (turn > 0) != reflected ? " > " : " < ";
        return {start + " + (" + angle.text + beyond + literal(limit) + " ? " + literal(turn - 2 * end) + " : " +
                    literal(turn) + ")",
                Precedence::Sum, 3};
      }

      CppCode root(ScalarId scalar)
      {
        const auto [base, n] = *as_root(scalar);
        if (const auto x = as_absolute_value(base, n)) {
          const CppCode &code = write(*x);
          return {"abs(" + alone(code) + ")", Precedence::Atom, code.cost + 1};
        }
        const CppCode &code = write(base);
        const int cost = code.cost + call_cost;
        if (n == 2) return {"sqrt(" + alone(code) + ")", Precedence::Atom, cost};
        if (n == 3) return {"cbrt(" + alone(code) + ")", Precedence::Atom, cost};
        return {"pow(" + alone(code) + ", " + literal(1) + " / " + literal(static_cast<double>(n)) + ")",
                Precedence::Atom, cost};
      }

      CppCode sum(ScalarId scalar)
      {
        const ScalarNode node = pool_.node(scalar);
        const std::vector<Rational> weights(node.weights.begin(), node.weights.end());
        double number_term = *constant(pool_.number(node.number));
        std::vector<std::pair<double, ScalarId>> terms;
        const std::vector<ScalarId> args = arguments(scalar);
        for (std::size_t i = 0; i < args.size(); ++i) {
          const double weight = static_cast<double>(weights[i].num()) / static_cast<double>(weights[i].den());
          if (const auto value = constant(args[i]))
            number_term += weight * *value;
          else
            terms.emplace_back(weight, args[i]);
        }
        // Start with a positive term if there is one
        if (number_term == 0)
          if (const auto positive = std::ranges::find_if(terms, [](const auto &term) { return term.first > 0; });
              positive != terms.end())
            std::rotate(terms.begin(), positive, positive + 1);

        CppCode code{number_term == 0 ? "" : cpp_constant(number_term, type_).text, Precedence::Sum, -1};
        if (number_term != 0) ++code.cost;
        for (const auto &[weight, term] : terms) {
          const CppCode &written = write(term);
          if (code.text.empty())
            code.text = weight < 0 ? "-" : "";
          else
            code.text += weight < 0 ? " - " : " + ";
          if (std::abs(weight) != 1) {
            code.text += cpp_constant(std::abs(weight), type_).text + " * " + as_later_factor(written);
            ++code.cost;
          } else
            code.text += in_product(written);
          code.cost += written.cost + 1;
        }
        return code;
      }

      CppCode product(const Product &product)
      {
        CppCode numerator, denominator;
        for (const auto &[root, n] : product.factors) {
          if (n > 0)
            multiply(numerator, power(write(root), n));
          else if (reciprocal_uses_[root] > 1)
            multiply(numerator, power(reciprocal(root), -n));
          else
            multiply(denominator, power(write(root), -n));
        }
        const double coefficient = product.coefficient;
        if (numerator.text.empty())
          numerator = cpp_constant(coefficient, type_);
        else if (coefficient == -1)
          numerator = {"-" + in_product(numerator), Precedence::Product, numerator.cost};
        else if (coefficient != 1)
          numerator = {cpp_constant(coefficient, type_).text + " * " + as_later_factor(numerator), Precedence::Product,
                       numerator.cost + 1};
        if (denominator.text.empty()) return numerator;
        return {in_product(numerator) + " / " + as_atom(denominator), Precedence::Product,
                numerator.cost + denominator.cost + division_cost};
      }

      // 1/scalar, which several products share
      const CppCode &reciprocal(ScalarId scalar)
      {
        if (const auto it = reciprocals_.find(scalar); it != reciprocals_.end()) return it->second;
        CppCode code{literal(1) + " / " + as_atom(write(scalar)), Precedence::Product};
        define(code);
        return reciprocals_.emplace(scalar, std::move(code)).first->second;
      }
    };
  } // namespace

  void check_cpp_name(std::string_view name)
  {
    // The keywords that consist of letters and digits only, and the functions that kernels call
    static constexpr auto reserved = std::to_array<std::string_view>(
        {"abs",     "alignas",   "alignof",   "and",       "asm",      "atan2",    "auto",     "bitand",  "bitor",
         "bool",    "break",     "case",      "catch",     "cbrt",     "char",     "class",    "compl",   "concept",
         "const",   "consteval", "constexpr", "constinit", "continue", "cos",      "decltype", "default", "delete",
         "do",      "double",    "else",      "enum",      "exp",      "explicit", "export",   "extern",  "false",
         "float",   "for",       "friend",    "goto",      "if",       "inline",   "int",      "log",     "long",
         "mutable", "namespace", "new",       "noexcept",  "not",      "nullptr",  "operator", "or",      "pow",
         "private", "protected", "public",    "register",  "requires", "return",   "short",    "signed",  "sin",
         "sizeof",  "sqrt",      "static",    "struct",    "switch",   "tan",      "template", "this",    "throw",
         "true",    "try",       "typedef",   "typeid",    "typename", "union",    "unsigned", "using",   "virtual",
         "void",    "volatile",  "while",     "xor"});
    static_assert(std::ranges::is_sorted(reserved));
    if (std::ranges::binary_search(reserved, name))
      throw InputError("The name '" + std::string(name) + "' has a meaning in C++; rename it.");
    const auto is_letter = [](char c) { return ('a' <= c && c <= 'z') || ('A' <= c && c <= 'Z'); };
    const auto is_digit = [](char c) { return '0' <= c && c <= '9'; };
    if (name.empty() || !is_letter(name.front()) ||
        !std::ranges::all_of(name, [&](char c) { return is_letter(c) || is_digit(c); }))
      throw InputError("The name '" + std::string(name) +
                       "' cannot be used in C++; rename it with letters and digits only.");
  }

  CppScalars write_scalars(std::span<const ScalarId> scalars, ScalarPool &pool, NumberType type,
                           const std::map<std::string, std::string> &shared_grids,
                           const std::set<std::string> &looked_up)
  {
    return Writer(pool, type, shared_grids, looked_up).write(share_arguments(scalars, pool, shared_grids));
  }
} // namespace FunKit
