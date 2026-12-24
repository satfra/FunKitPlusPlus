#include "trace/rational_functions.hpp"

#include <algorithm>
#include <map>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>

#include "exceptions.hpp"
#include "form_output.hpp"
#include "term_key.hpp"

namespace FunKit
{
  namespace
  {
    // A numerator, and the factors of a denominator with their powers, as FORM text
    struct Fraction {
      std::string numerator;
      std::map<std::string, std::int64_t> denominator;
    };

    std::string power(const std::string &base, std::int64_t exponent)
    {
      return "(" + base + ")" + (exponent == 1 ? "" : "^" + std::to_string(exponent));
    }

    std::string product(const std::map<std::string, std::int64_t> &factors)
    {
      std::string text = "1";
      for (const auto &[base, exponent] : factors)
        if (exponent > 0) text += "*" + power(base, exponent);
      return text;
    }

    // The least common multiple of some denominators, as far as their factors are written the same
    std::map<std::string, std::int64_t> common_denominator(std::span<const Fraction> fractions)
    {
      std::map<std::string, std::int64_t> common;
      for (const Fraction &fraction : fractions)
        for (const auto &[base, exponent] : fraction.denominator)
          common[base] = std::max(common[base], exponent);
      return common;
    }

    // The fraction times a common denominator
    std::string over(const Fraction &fraction, std::map<std::string, std::int64_t> common)
    {
      for (const auto &[base, exponent] : fraction.denominator)
        common[base] -= exponent;
      return "(" + fraction.numerator + ")*" + product(common);
    }

    // Writes scalars for FORM, with a symbol x1, x2, ... per variable, and reads results
    class Variables
    {
    public:
      Variables(std::span<const ScalarId> scalars, ScalarPool &pool) : pool_(pool)
      {
        std::unordered_set<ScalarId> visited, outside_denominators;
        for (const ScalarId scalar : scalars) {
          spatial_ = spatial_ || has_spatial(scalar, visited);
          find_denominators(scalar, false, outside_denominators);
        }
      }

      Fraction fraction(ScalarId scalar)
      {
        const ScalarNode node = pool_.node(scalar);
        // The node is a view into the pool, which grows below
        const std::vector<ScalarId> args(node.args.begin(), node.args.end());
        const std::vector<Rational> weights(node.weights.begin(), node.weights.end());
        const Rational number = node.number;
        switch (node.kind) {
        case ScalarKind::Number:
          return {number.to_string(), {}};
        case ScalarKind::Add: {
          std::vector<Fraction> parts;
          for (const ScalarId arg : args)
            parts.push_back(fraction(arg));
          Fraction sum{"", common_denominator(parts)};
          for (std::size_t i = 0; i < parts.size(); ++i)
            sum.numerator += "+(" + weights[i].to_string() + ")*" + over(parts[i], sum.denominator);
          if (!number.is_zero()) sum.numerator += "+(" + number.to_string() + ")*" + product(sum.denominator);
          return sum;
        }
        case ScalarKind::Mul: {
          Fraction result{"(" + number.to_string() + ")", {}};
          const auto multiply = [&](const Fraction &base, std::int64_t exponent) {
            const std::int64_t n = std::abs(exponent);
            if (exponent > 0) {
              result.numerator += "*" + power(base.numerator, n);
              for (const auto &[factor, e] : base.denominator)
                result.denominator[factor] += n * e;
            } else if (exponent < 0) {
              result.denominator[base.numerator] += n;
              for (const auto &[factor, e] : base.denominator)
                result.numerator += "*" + power(factor, n * e);
            }
          };
          for (std::size_t i = 0; i < args.size(); ++i) {
            // b^(3/2) is b b^(1/2) and b^(-3/2) is b^-1 / b^(1/2), where b^(1/2) is a variable
            const std::int64_t den = weights[i].den(), rest = weights[i].num() % den;
            const Fraction base = fraction(args[i]);
            multiply(base, (weights[i].num() - rest) / den);
            if (rest != 0) multiply({root(args[i], base, den), {}}, rest);
          }
          return result;
        }
        case ScalarKind::Call:
          if (const std::string head = pool_.name(node); head == "sp" || head == "sps")
            return {scalar_product(head, args), {}};
          else if (head == "Sin" || head == "Cos") {
            // The square of one of the two is replaced: a denominator such as 1 - a Sin[x] divides 1 - a^2 Sin[x]^2,
            // but not what this is in terms of Cos[x]
            const ScalarId sine = pool_.call("Sin", {args[0]}), cosine = pool_.call("Cos", {args[0]});
            const bool keep_sine = denominators_.contains(sine) && !denominators_.contains(cosine);
            const ScalarId kept = keep_sine ? sine : cosine;
            return {scalar == kept ? variable(kept) : variable(scalar, "^2 = 1-" + variable(kept) + "^2"), {}};
          }
          break;
        case ScalarKind::Imag:
          return {variable(scalar, "^2 = -1"), {}};
        case ScalarKind::Symbol:
        case ScalarKind::Pow:
          break;
        }
        return {variable(scalar), {}};
      }

      // The start of a program. Its procedure relations(a) uses I^2 = -1, (b^(1/n))^n = b and Sin[x]^2 + Cos[x]^2 = 1
      // in the variable $a, and result(n,d) writes the fraction $n/$d in lowest terms, on request as
      // "factor|factor|...".
      std::string header(bool factorised = false) const
      {
        std::string text = "#-\n"
                           "Off statistics;\n"
                           "AutoDeclare Symbols x;\n"
                           "#procedure relations(a)\n";
        if (!relations_.empty())
          text += "Local X = $`a';\n"
                  "repeat;\n" +
                  relations_ +
                  "endrepeat;\n"
                  ".sort\n"
                  "#$`a' = X;\n"
                  "Drop X;\n"
                  ".sort\n";
        text += "#endprocedure\n"
                "#procedure write(a)\n";
        if (factorised)
          text += "#if ( termsin($`a') == 0 )\n"
                  "#write <result> \"0;%\"\n"
                  "#else\n"
                  "#factdollar $`a'\n"
                  "#write <result> \"%$%\", $`a'[1]\n"
                  "#do i = 2,`$`a'[0]'\n"
                  "#write <result> \"|%$%\", $`a'[`i']\n"
                  "#enddo\n"
                  "#write <result> \";%\"\n"
                  "#endif\n";
        else
          text += "#write <result> \"%$;%\", $`a'\n";
        return text + "#endprocedure\n"
                      "#procedure result(n,d)\n"
                      "#call relations(`n')\n"
                      "#call relations(`d')\n"
                      "#$g = gcd_($`n',$`d');\n"
                      "#$n = div_($`n',$g);\n"
                      "#$d = div_($`d',$g);\n"
                      "#call write(n)\n"
                      "#call write(d)\n"
                      "#endprocedure\n";
      }

      ScalarId read(std::string_view numerator, std::string_view denominator)
      {
        const auto variable = [&](const std::string &name) {
          const auto it = scalars_.find(name);
          if (it == scalars_.end()) loud_throw("The output of FORM has the unknown symbol '" + name + "'.");
          return it->second;
        };
        const auto product = [&](std::string_view text) {
          std::vector<ScalarId> factors;
          for (std::size_t end; (end = text.find('|')) != std::string_view::npos; text.remove_prefix(end + 1))
            factors.push_back(read_form_polynomial(text.substr(0, end), variable, pool_));
          factors.push_back(read_form_polynomial(text, variable, pool_));
          return pool_.mul(factors);
        };
        const ScalarId top = product(numerator);
        const auto [number, bottom] = split_number(product(denominator), pool_);
        return pool_.mul({pool_.number(Rational(1) / number), top, pool_.pow(bottom, Rational(-1))});
      }

    private:
      ScalarPool &pool_;
      bool spatial_ = false;
      std::map<ScalarId, std::string> names_;
      std::map<std::string, ScalarId> scalars_;
      std::string relations_;                     // as FORM statements
      std::unordered_set<ScalarId> denominators_; // what occurs in denominators and roots

      bool has_spatial(ScalarId scalar, std::unordered_set<ScalarId> &visited) const
      {
        if (!visited.insert(scalar).second) return false;
        const ScalarNode node = pool_.node(scalar);
        if (node.kind == ScalarKind::Call && (pool_.name(node) == "sps" || pool_.name(node) == "vec")) return true;
        return std::ranges::any_of(node.args, [&](ScalarId arg) { return has_spatial(arg, visited); });
      }

      // Adds the parts of a scalar that are in denominators or roots to denominators_
      void find_denominators(ScalarId scalar, bool inside, std::unordered_set<ScalarId> &visited)
      {
        if (inside ? !denominators_.insert(scalar).second : !visited.insert(scalar).second) return;
        const ScalarNode node = pool_.node(scalar);
        for (std::size_t i = 0; i < node.args.size(); ++i)
          find_denominators(
              node.args[i],
              inside || (node.kind == ScalarKind::Mul && (!node.weights[i].is_integer() || node.weights[i].num() < 0)),
              visited);
      }

      // `relation` is what follows the symbol in a relation it fulfils
      std::string variable(ScalarId scalar, const std::string &relation = "")
      {
        const auto [it, added] = names_.try_emplace(scalar, "x" + std::to_string(names_.size() + 1));
        if (added) {
          scalars_.emplace(it->second, scalar);
          if (!relation.empty()) relations_ += "id " + it->second + relation + ";\n";
        }
        return it->second;
      }

      // b^(1/n), where b is also given as a fraction
      std::string root(ScalarId b, const Fraction &fraction, std::int64_t n)
      {
        return variable(pool_.pow(b, Rational(1, n)),
                        fraction.denominator.empty() ? "^" + std::to_string(n) + " = " + fraction.numerator : "");
      }

      // A momentum as single momenta with their coefficients
      std::vector<std::pair<ScalarId, Rational>> terms(ScalarId momentum) const
      {
        const ScalarNode node = pool_.node(momentum);
        if (node.kind != ScalarKind::Add) return {{momentum, 1}};
        std::vector<std::pair<ScalarId, Rational>> result;
        for (std::size_t i = 0; i < node.args.size(); ++i)
          result.emplace_back(node.args[i], node.weights[i]);
        return result;
      }

      std::string scalar_product(const std::string &head, const std::vector<ScalarId> &args)
      {
        std::string text;
        for (const auto &[a, weight_a] : terms(args[0]))
          for (const auto &[b, weight_b] : terms(args[1])) {
            const auto single = [&](const std::string &h) {
              return variable(pool_.call(h, {std::min(a, b), std::max(a, b)}));
            };
            std::string value;
            if (head == "sp" && spatial_) {
              const auto frequency = [&](ScalarId p) { return variable(pool_.call("vec", {p, pool_.number(0)})); };
              value = "(" + single("sps") + "+" + frequency(a) + "*" + frequency(b) + ")";
            } else {
              value = single(head);
            }
            text += "+(" + (weight_a * weight_b).to_string() + ")*" + value;
          }
        return text;
      }
    };

    std::vector<std::string_view> split(std::string_view text)
    {
      std::vector<std::string_view> parts;
      for (std::size_t end; (end = text.find(';')) != std::string_view::npos; text.remove_prefix(end + 1))
        parts.push_back(text.substr(0, end));
      return parts;
    }

    // The solution of A X = B with A of size `rows` x `columns`, by elimination without fractions (Bareiss): all
    // divisions are exact. After the step with the pivot p, each row that had a pivot has p in its column.
    // The relations between variables are not used on the way, since the divisions would not be exact then.
    // Writes the number of free unknowns, the number of equations that are not fulfilled, and numerator and denominator
    // of each X_cj * factors_cj, row by row.
    std::string elimination(const std::string &header, const std::vector<std::vector<Fraction>> &augmented,
                            std::size_t columns, const std::vector<std::vector<Fraction>> &factors)
    {
      const std::size_t rows = augmented.size(), all = augmented.front().size();
      std::string text = header;
      for (std::size_t r = 0; r < rows; ++r) {
        const auto common = common_denominator(augmented[r]);
        for (std::size_t c = 0; c < all; ++c)
          text += "#$m" + std::to_string(r + 1) + "x" + std::to_string(c + 1) + " = " + over(augmented[r][c], common) +
                  ";\n#call relations(m" + std::to_string(r + 1) + "x" + std::to_string(c + 1) + ")\n";
      }
      text += "#define ROWS \"" + std::to_string(rows) + "\"\n#define COLUMNS \"" + std::to_string(columns) +
              "\"\n#define ALL \"" + std::to_string(all) + "\"\n";
      text += "#$last = 1;\n"
              "#define RANK \"0\"\n"
              "#do c = 1,`COLUMNS'\n"
              "#define ROW`c' \"0\"\n"
              // The pivot with the fewest terms
              "#define PIVOT \"0\"\n"
              "#do r = {`RANK'+1},`ROWS'\n"
              "#$z = $m`r'x`c';\n"
              "#call relations(z)\n"
              "#if ( termsin($z) > 0 )\n"
              "#if ( `PIVOT' == 0 )\n"
              "#redefine PIVOT \"`r'\"\n"
              "#elseif ( termsin($m`r'x`c') < termsin($m`PIVOT'x`c') )\n"
              "#redefine PIVOT \"`r'\"\n"
              "#endif\n"
              "#endif\n"
              "#enddo\n"
              "#if ( `PIVOT' > 0 )\n"
              "#redefine RANK \"{`RANK'+1}\"\n"
              "#redefine ROW`c' \"`RANK'\"\n"
              "#do j = 1,`ALL'\n"
              "#$t = $m`RANK'x`j';\n"
              "#$m`RANK'x`j' = $m`PIVOT'x`j';\n"
              "#$m`PIVOT'x`j' = $t;\n"
              "#enddo\n"
              "#$p = $m`RANK'x`c';\n"
              "#do r = 1,`ROWS'\n"
              "#if ( `r' != `RANK' )\n"
              "#$f = $m`r'x`c';\n"
              "#do j = 1,`ALL'\n"
              "#$t = $p*$m`r'x`j' - $f*$m`RANK'x`j';\n"
              "#$m`r'x`j' = div_($t,$last);\n"
              "#enddo\n"
              "#endif\n"
              "#enddo\n"
              "#$last = $p;\n"
              "#endif\n"
              "#enddo\n"
              "#write <result> \"{`COLUMNS'-`RANK'};\"\n"
              "#define WRONG \"0\"\n"
              "#do r = {`RANK'+1},`ROWS'\n"
              "#do j = {`COLUMNS'+1},`ALL'\n"
              "#$z = $m`r'x`j';\n"
              "#call relations(z)\n"
              "#if ( termsin($z) > 0 )\n"
              "#redefine WRONG \"{`WRONG'+1}\"\n"
              "#endif\n"
              "#enddo\n"
              "#enddo\n"
              "#write <result> \"`WRONG';\"\n";
      for (std::size_t c = 0; c < columns; ++c)
        for (std::size_t j = 0; j < all - columns; ++j) {
          const Fraction &factor = factors[c][j];
          text += "#if ( `ROW" + std::to_string(c + 1) + "' > 0 )\n#$a = $m`ROW" + std::to_string(c + 1) + "'x" +
                  std::to_string(columns + j + 1) + "*(" + factor.numerator + ");\n#$b = $last*" +
                  product(factor.denominator) + ";\n#call result(a,b)\n#else\n#write <result> \"0;1;\"\n#endif\n";
        }
      return text + ".sort\n";
    }

    // ---- Roots in the rows and columns of a matrix

    // Whether b^exponent belongs to a row or column: a root, or a single I
    bool is_root(ScalarId base, const Rational &exponent, const ScalarPool &pool)
    {
      return !exponent.is_integer() || (pool.node(base).kind == ScalarKind::Imag && exponent.num() % 2 != 0);
    }

    // The roots of a product, with their powers reduced to between 0 and 1, and the sums among its factors
    std::pair<ScalarId, std::vector<ScalarId>> own_roots(ScalarId scalar, ScalarPool &pool)
    {
      const ScalarNode node = pool.node(scalar);
      if (node.kind == ScalarKind::Imag) return {scalar, {}};
      if (node.kind == ScalarKind::Add) return {pool.number(1), {scalar}};
      if (node.kind != ScalarKind::Mul) return {pool.number(1), {}};
      const std::vector<ScalarId> bases(node.args.begin(), node.args.end());
      const std::vector<Rational> exponents(node.weights.begin(), node.weights.end());
      std::vector<ScalarId> found, sums;
      for (std::size_t i = 0; i < bases.size(); ++i)
        if (!exponents[i].is_integer()) {
          const std::int64_t den = exponents[i].den();
          found.push_back(pool.pow(bases[i], Rational((exponents[i].num() % den + den) % den, den)));
        } else if (is_root(bases[i], exponents[i], pool)) {
          found.push_back(bases[i]);
        } else if (exponents[i] == Rational(1) && pool.node(bases[i]).kind == ScalarKind::Add) {
          sums.push_back(bases[i]);
        }
      return {pool.mul(found), sums};
    }

    // The roots that a scalar has as factors, with powers between 0 and 1. For a sum, those of its first term.
    ScalarId roots(ScalarId scalar, ScalarPool &pool)
    {
      const auto [own, sums] = own_roots(scalar, pool);
      std::vector<ScalarId> found{own};
      for (const ScalarId sum : sums)
        if (pool.node(sum).number.is_zero()) found.push_back(roots(pool.node(sum).args[0], pool));
      return own_roots(pool.mul(found), pool).first;
    }

    // A product as its roots times the rest
    std::pair<ScalarId, ScalarId> split_roots(ScalarId scalar, ScalarPool &pool)
    {
      const ScalarNode node = pool.node(scalar);
      if (node.kind == ScalarKind::Imag) return {scalar, pool.number(1)};
      if (node.kind != ScalarKind::Mul) return {pool.number(1), scalar};
      const std::vector<ScalarId> bases(node.args.begin(), node.args.end());
      const std::vector<Rational> exponents(node.weights.begin(), node.weights.end());
      std::vector<ScalarId> found, rest{pool.number(node.number)};
      for (std::size_t i = 0; i < bases.size(); ++i)
        (is_root(bases[i], exponents[i], pool) ? found : rest).push_back(pool.pow(bases[i], exponents[i]));
      return {pool.mul(found), pool.mul(rest)};
    }

    std::vector<ScalarId> lowest_terms(std::span<const ScalarId> scalars, bool factorised, const FormRunner &form,
                                       ScalarPool &pool)
    {
      // The roots stay outside, so that FORM has as few variables as possible
      std::vector<ScalarId> found, rest;
      for (const ScalarId scalar : scalars) {
        found.push_back(roots(scalar, pool));
        rest.push_back(pool.mul(scalar, pool.pow(found.back(), Rational(-1))));
      }
      Variables variables(rest, pool);
      std::string text;
      for (const ScalarId scalar : rest) {
        const Fraction fraction = variables.fraction(scalar);
        text += "#$a = " + fraction.numerator + ";\n#$b = " + product(fraction.denominator) + ";\n#call result(a,b)\n";
      }
      const std::string output =
          form.run(std::vector<FormProgram>{{"fractions", variables.header(factorised) + text + ".sort\n"}})[0];
      const std::vector<std::string_view> parts = split(output);
      if (parts.size() != 2 * scalars.size()) loud_throw("FORM returned another number of fractions.");
      std::vector<ScalarId> results;
      for (std::size_t i = 0; i < scalars.size(); ++i)
        results.push_back(pool.mul(found[i], variables.read(parts[2 * i], parts[2 * i + 1])));
      return results;
    }

    // A block of a matrix: rows and columns that are connected by nonzero entries
    struct Block {
      std::vector<std::size_t> rows, columns;
      std::vector<ScalarId> row_roots, column_roots; // entry ij is row_roots[i] column_roots[j] times one without roots
    };

    std::vector<Block> blocks(const ScalarMatrix &matrix, ScalarPool &pool)
    {
      const std::size_t n = matrix.size();
      const ScalarId zero = pool.number(0);
      const auto without = [&](ScalarId entry, ScalarId factor) {
        return roots(pool.mul(roots(entry, pool), pool.pow(factor, Rational(-1))), pool);
      };
      std::vector<bool> row_done(n, false), column_done(n, false);
      std::vector<Block> result;
      for (std::size_t start = 0; start < n; ++start) {
        if (row_done[start]) continue;
        Block block{{start}, {}, {pool.number(1)}, {}};
        row_done[start] = true;
        for (std::size_t r = 0, c = 0; r < block.rows.size() || c < block.columns.size();)
          if (r < block.rows.size()) {
            for (std::size_t j = 0; j < n; ++j)
              if (const ScalarId entry = matrix[block.rows[r]][j]; !column_done[j] && entry != zero) {
                column_done[j] = true;
                block.columns.push_back(j);
                block.column_roots.push_back(without(entry, block.row_roots[r]));
              }
            ++r;
          } else {
            for (std::size_t i = 0; i < n; ++i)
              if (const ScalarId entry = matrix[i][block.columns[c]]; !row_done[i] && entry != zero) {
                row_done[i] = true;
                block.rows.push_back(i);
                block.row_roots.push_back(without(entry, block.column_roots[c]));
              }
            ++c;
          }
        result.push_back(std::move(block));
      }
      return result;
    }
  } // namespace

  std::vector<ScalarId> reduce_fractions(std::span<const ScalarId> scalars, const FormRunner &form, ScalarPool &pool)
  {
    return lowest_terms(scalars, false, form, pool);
  }

  std::vector<ScalarId> factorise_fractions(std::span<const ScalarId> scalars, const FormRunner &form, ScalarPool &pool)
  {
    return lowest_terms(scalars, true, form, pool);
  }

  LinearSolution solve_linear(const ScalarMatrix &A, const ScalarMatrix &B, const FormRunner &form, ScalarPool &pool)
  {
    if (A.empty() || A.size() != B.size()) loud_throw("A linear system needs as many right-hand sides as equations.");
    const std::size_t columns = A.front().size(), sides = B.front().size();
    std::vector<ScalarId> all;
    for (std::size_t r = 0; r < A.size(); ++r) {
      if (A[r].size() != columns || B[r].size() != sides) loud_throw("The rows of a matrix differ in length.");
      all.insert(all.end(), A[r].begin(), A[r].end());
      all.insert(all.end(), B[r].begin(), B[r].end());
    }
    Variables variables(all, pool);
    std::vector<std::vector<Fraction>> augmented(A.size());
    for (std::size_t i = 0; i < all.size(); ++i)
      augmented[i / (columns + sides)].push_back(variables.fraction(all[i]));
    const std::vector<std::vector<Fraction>> factors(columns, std::vector<Fraction>(sides, {"1", {}}));

    const std::string output = form.run(
        std::vector<FormProgram>{{"a linear system", elimination(variables.header(), augmented, columns, factors)}})[0];
    const std::vector<std::string_view> parts = split(output);
    if (parts.size() != 2 + 2 * columns * sides) loud_throw("FORM returned an incomplete solution.");
    const auto is_zero = [](std::string_view text) { return Rational::parse(text).is_zero(); };
    LinearSolution result{{}, is_zero(parts[0]), is_zero(parts[1])};
    for (std::size_t c = 0; c < columns; ++c) {
      result.solution.emplace_back();
      for (std::size_t j = 0; j < sides; ++j) {
        const std::size_t at = 2 + 2 * (c * sides + j);
        result.solution.back().push_back(variables.read(parts[at], parts[at + 1]));
      }
    }
    return result;
  }

  std::optional<ScalarMatrix> inverse(const ScalarMatrix &matrix, const FormRunner &form, ScalarPool &pool)
  {
    const std::size_t n = matrix.size();
    std::vector<ScalarId> entries;
    for (const std::vector<ScalarId> &row : matrix) {
      if (row.size() != n) loud_throw("Only a square matrix has an inverse.");
      entries.insert(entries.end(), row.begin(), row.end());
    }
    // The blocks are those of the entries that are really not 0
    entries = reduce_fractions(entries, form, pool);
    ScalarMatrix reduced(n);
    for (std::size_t i = 0; i < entries.size(); ++i)
      reduced[i / n].push_back(entries[i]);
    const std::vector<Block> found = blocks(reduced, pool);
    if (std::ranges::any_of(found, [](const Block &b) { return b.rows.size() != b.columns.size(); }))
      return std::nullopt;

    // A = R M C with the roots R and C gives A^-1 = C^-1 M^-1 R^-1
    std::vector<FormProgram> programs;
    std::vector<Variables> variables;
    std::vector<ScalarMatrix> outside; // per block and entry of its inverse, the roots of C^-1 R^-1
    const auto inverted = [&](ScalarId root) { return pool.pow(root, Rational(-1)); };
    for (const Block &block : found) {
      const std::size_t size = block.rows.size();
      ScalarMatrix rows(size), inside(size);
      std::vector<ScalarId> all;
      outside.emplace_back(size);
      for (std::size_t i = 0; i < size; ++i)
        for (std::size_t j = 0; j < size; ++j) {
          rows[i].push_back(pool.mul({reduced[block.rows[i]][block.columns[j]], inverted(block.row_roots[i]),
                                      inverted(block.column_roots[j])}));
          const auto [root, rest] =
              split_roots(pool.mul(inverted(block.column_roots[i]), inverted(block.row_roots[j])), pool);
          outside.back()[i].push_back(root);
          inside[i].push_back(rest);
          all.push_back(rows[i].back());
          all.push_back(rest);
        }
      Variables &names = variables.emplace_back(all, pool);
      std::vector<std::vector<Fraction>> augmented(size), factors(size);
      for (std::size_t i = 0; i < size; ++i) {
        for (std::size_t j = 0; j < size; ++j) {
          augmented[i].push_back(names.fraction(rows[i][j]));
          factors[i].push_back(names.fraction(inside[i][j]));
        }
        for (std::size_t j = 0; j < size; ++j)
          augmented[i].push_back({i == j ? "1" : "0", {}});
      }
      programs.push_back({"the inverse of a matrix", elimination(names.header(), augmented, size, factors)});
    }

    const std::vector<std::string> outputs = form.run(programs);
    ScalarMatrix result(n, std::vector<ScalarId>(n, pool.number(0)));
    for (std::size_t b = 0; b < found.size(); ++b) {
      const std::size_t size = found[b].rows.size();
      const std::vector<std::string_view> parts = split(outputs[b]);
      if (parts.size() != 2 + 2 * size * size) loud_throw("FORM returned an incomplete inverse.");
      if (!Rational::parse(parts[0]).is_zero()) return std::nullopt;
      for (std::size_t i = 0; i < size; ++i)
        for (std::size_t j = 0; j < size; ++j) {
          const std::size_t at = 2 + 2 * (i * size + j);
          result[found[b].columns[i]][found[b].rows[j]] =
              pool.mul(outside[b][i][j], variables[b].read(parts[at], parts[at + 1]));
        }
    }
    return result;
  }
} // namespace FunKit
