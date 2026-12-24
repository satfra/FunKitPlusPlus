#include "trace/form_traces.hpp"

#include <algorithm>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "exceptions.hpp"
#include "form_output.hpp"
#include "tensor/expand.hpp"
#include "tensor/momentum.hpp"
#include "theory/theory.hpp"
#include "trace/named_scalars.hpp"
#include "trace/spinor_loops.hpp"

namespace FunKit
{
  namespace
  {
    // The names in a program are, with n, k = 1, 2, ...:
    //   qn, rn  the momentum n and its spatial part        jn, hn  1/qn.qn and 1/rn.rn
    //   u       the unit vector of the heat bath           xn      any other scalar
    //   mn      Lorentz indices                            snxk, tnxk, wn  qn.qk, rn.rk and qn.u, after the trace
    //   I       the imaginary unit                         E       an eps that is left over
    //   e, f    marks for the terms of sums with several slots, see factors()
    class Program
    {
    public:
      // The program writes "real=...; imaginary=...;" as a list of assignments if it is optimised, else one polynomial
      Program(const ClosedTerm &term, const Theory &theory, const NamedScalars &names, bool optimised, ScalarPool &pool)
          : term_(term), theory_(theory), pool_(pool), loops_(spinor_loops(term))
      {
        for (const NamedScalar &scalar : names.scalars())
          definitions_.emplace(scalar.symbol, scalar.definition);
        if (!term.lorentz_dirac.empty()) momenta_ = term.lorentz_dirac.front().momenta;
        check_spinors();

        const std::vector<std::string> steps = factors();
        const std::string dimension = scalar(theory.spacetime.dimension);
        std::string unit_trace;
        if (!loops_.empty() && !four_dimensional())
          unit_trace = "UnitTrace " + scalar(theory.spacetime.dirac_dimension) + ";\n";
        text_ = "#-\n"
                "Off statistics;\n"
                "AutoDeclare Symbols x,j,h,s,t,w,n;\n"
                "Symbols I,E;\n"
                "CFunctions e,f;\n"
                "Dimension " +
                dimension +
                ";\n"
                "AutoDeclare Indices m;\n"
                "AutoDeclare Vectors q,r;\n"
                "Vector u;\n" +
                unit_trace + "#procedure reduce\n" + reduction() + "#endprocedure\nLocal F = 1;\n.sort\n";
        for (const std::string &step : steps)
          text_ += step + "id I^2 = -1;\n#call reduce\n.sort\n";
        text_ += scalar_products() + ".sort\n";
        if (optimised)
          text_ += "Bracket I;\n"
                   ".sort\n"
                   "Format O2;\n"
                   "#optimize F\n"
                   "#write <result> \"%O\"\n"
                   "Bracket I;\n"
                   ".sort\n"
                   "Local A = F[1];\n"
                   "Local B = F[I];\n"
                   ".sort\n"
                   "#write <result> \"real=%E;\", A\n"
                   "#write <result> \"imaginary=%E;\", B\n"
                   ".sort\n";
        else
          text_ += "#write <result> \"%E\", F\n";
      }

      const std::string &text() const { return text_; }

      // The scalar a symbol stands for
      ScalarId meaning(const std::string &symbol) const
      {
        if (symbol == "E")
          throw InputError("A trace has an eps contracted with linearly independent momenta, which is no function of "
                           "their scalar products.");
        const auto it = symbols_.find(symbol);
        if (it == symbols_.end()) loud_throw("The output of FORM has the unknown symbol '" + symbol + "'.");
        return it->second;
      }

    private:
      const ClosedTerm &term_;
      const Theory &theory_;
      ScalarPool &pool_;
      std::vector<SpinorLoop> loops_;
      std::map<ScalarId, ScalarId> definitions_; // of the NamedScalars
      std::vector<std::string> momenta_;
      std::string text_;

      std::map<std::string, ScalarId> symbols_;
      std::map<ScalarId, std::string> scalar_names_;
      std::set<std::size_t> used_momenta_, inverse_q_, inverse_r_;
      bool uses_heat_bath_ = false, uses_eps_ = false;
      std::vector<std::pair<Label, std::string>> free_labels_;
      std::size_t index_count_ = 0;

      std::optional<Rational> number(ScalarId scalar) const
      {
        const ScalarNode node = pool_.node(scalar);
        if (node.kind != ScalarKind::Number) return std::nullopt;
        return node.number;
      }

      bool four_dimensional() const
      {
        return number(theory_.spacetime.dimension) == Rational(4) &&
               number(theory_.spacetime.dirac_dimension) == Rational(4);
      }

      void check_spinors() const
      {
        for (const TensorSum &sum : term_.lorentz_dirac)
          for (const TensorTerm &term : sum.terms)
            for (const TensorFactor &factor : term.factors)
              if (const std::string &name = factor.head->name; (name == "gamma5" || name == "C") && !four_dimensional())
                throw InputError("The FORM backend knows '" + name +
                                 "' only in four dimensions, for spinors with four components.");
        const auto d = number(theory_.spacetime.dimension), spinor = number(theory_.spacetime.dirac_dimension);
        if (loops_.empty() || !d || !spinor || !d->is_integer() || d->num() % 2 == 0) return;
        if (*spinor == Rational(std::int64_t(1) << ((d->num() - 1) / 2)))
          throw InputError("The FORM backend cannot trace spinors with " + spinor->to_string() + " components in " +
                           d->to_string() + " dimensions, since " + d->to_string() +
                           " gamma matrices have a trace there.");
      }

      // ---- Scalars

      std::string symbol(const std::string &name, ScalarId meaning)
      {
        symbols_.emplace(name, meaning);
        return name;
      }

      // The symbol of a scalar that FORM need not know
      std::string opaque(ScalarId scalar)
      {
        if (const auto it = definitions_.find(scalar); it != definitions_.end()) scalar = it->second;
        const auto [it, added] = scalar_names_.try_emplace(scalar, "x" + std::to_string(scalar_names_.size() + 1));
        return added ? symbol(it->second, scalar) : it->second;
      }

      Momentum single(std::size_t m) const
      {
        Momentum p;
        p.coefficients.resize(momenta_.size(), Rational(0));
        p.coefficients[m] = 1;
        return p;
      }

      std::string momentum_name(bool spatial, std::size_t m)
      {
        used_momenta_.insert(m);
        uses_heat_bath_ = uses_heat_bath_ || spatial;
        return (spatial ? "r" : "q") + std::to_string(m + 1);
      }

      // The scalar product of two momenta to a power
      std::string scalar_product_power(ScalarId product, std::int64_t exponent)
      {
        const ScalarNode node = pool_.node(product);
        const bool spatial = pool_.name(node) == "sps";
        const Momentum a = momentum_from(pool_, node.args[0], momenta_),
                       b = momentum_from(pool_, node.args[1], momenta_);
        const std::string power = "^" + std::to_string(std::abs(exponent));
        if (exponent < 0) {
          for (std::size_t m = 0; m < momenta_.size(); ++m)
            if (a == single(m) && b == a) {
              momentum_name(spatial, m);
              (spatial ? inverse_r_ : inverse_q_).insert(m);
              return symbol((spatial ? "h" : "j") + std::to_string(m + 1), pool_.pow(product, Rational(-1))) + power;
            }
          return opaque(pool_.pow(product, Rational(-1))) + power;
        }
        std::string text;
        for (std::size_t i = 0; i < momenta_.size(); ++i)
          for (std::size_t j = 0; j < momenta_.size(); ++j)
            if (const Rational c = a.coefficients[i] * b.coefficients[j]; !c.is_zero())
              text += "+(" + c.to_string() + ")*" + momentum_name(spatial, i) + "." + momentum_name(spatial, j);
        return "(" + text + ")" + power;
      }

      std::string factor(ScalarId base, const Rational &exponent)
      {
        const ScalarNode node = pool_.node(base);
        if (!exponent.is_integer()) loud_throw("A scalar in a trace has no name.");
        if (node.kind == ScalarKind::Number)
          return "(" + node.number.to_string() + ")^" + std::to_string(exponent.num());
        const std::string power = exponent == Rational(1) ? "" : "^" + std::to_string(exponent.num());
        if (node.kind == ScalarKind::Imag) return "I" + power;
        if (node.kind == ScalarKind::Call &&
            std::ranges::find(scalar_product_heads, pool_.name(node)) != scalar_product_heads.end())
          return scalar_product_power(base, exponent.num());
        if (exponent.num() < 0) loud_throw("A scalar in a trace has no name.");
        return opaque(base) + power;
      }

      // A coefficient after NamedScalars::product()
      std::string scalar(ScalarId id)
      {
        const ScalarNode node = pool_.node(id);
        if (node.kind == ScalarKind::Number)
          return node.number.is_integer() ? node.number.to_string() : "(" + node.number.to_string() + ")";
        if (node.kind != ScalarKind::Mul) return factor(id, 1);
        // The node is a view into the pool, which grows below
        const std::vector<ScalarId> bases(node.args.begin(), node.args.end());
        const std::vector<Rational> exponents(node.weights.begin(), node.weights.end());
        std::string text = "(" + node.number.to_string() + ")";
        for (std::size_t i = 0; i < bases.size(); ++i)
          text += "*" + factor(bases[i], exponents[i]);
        return text;
      }

      // ---- Tensors

      // The names of the labels of a term, after those of its sum
      std::vector<std::string> free_names(const TensorSum &sum)
      {
        std::vector<std::string> names;
        for (const Label &label : sum.free) {
          auto it = std::ranges::find(free_labels_, label, &std::pair<Label, std::string>::first);
          if (it == free_labels_.end()) it = free_labels_.insert(it, {label, new_index()});
          names.push_back(it->second);
        }
        return names;
      }

      std::string new_index() { return "m" + std::to_string(++index_count_); }

      std::string index(const Argument &argument, const std::vector<std::string> &labels)
      {
        if (const auto *label = std::get_if<LabelId>(&argument)) return labels[*label];
        uses_heat_bath_ = true;
        return "u"; // the only component is 0
      }

      std::string vector(const Momentum &p, bool spatial, const std::string &index)
      {
        std::string text;
        for (std::size_t m = 0; m < momenta_.size(); ++m)
          if (const Rational &c = p.coefficients[m]; !c.is_zero())
            text += "+(" + c.to_string() + ")*" + momentum_name(spatial, m) + "(" + index + ")";
        return text.empty() ? "0" : "(" + text + ")";
      }

      // The coefficient and the tensors without Dirac indices
      std::string commuting(const TensorTerm &term, const std::vector<std::string> &labels)
      {
        std::string text = scalar(term.coefficient);
        for (const TensorFactor &factor : term.factors) {
          const std::string &name = factor.head->name;
          const Arguments &arguments = factor.arguments;
          if (is_dirac_matrix(factor)) continue;
          if (name == "delta") {
            text += "*d_(" + index(arguments[0], labels) + "," + index(arguments[1], labels) + ")";
          } else if (name == "vec" || name == "vecs") {
            const Momentum &p = term.momenta[std::get<MomentumId>(arguments[0]).value];
            text += "*" + vector(p, name == "vecs", index(arguments[1], labels));
          } else if (name == "eps") {
            uses_eps_ = true;
            text += "*e_(";
            for (std::size_t i = 0; i < arguments.size(); ++i)
              text += (i > 0 ? "," : "") + index(arguments[i], labels);
            text += ")";
          } else {
            loud_throw("The FORM backend does not know the tensor '" + name + "'.");
          }
        }
        return text;
      }

      // ---- Dirac matrices

      // The matrices of a product, as those of the loop l
      std::string matrices(const TensorTerm &term, const MatrixProduct &product, const std::string &l,
                           const std::vector<std::string> &labels)
      {
        std::string text = (product.negative ? "*(-1)*gi_(" : "*gi_(") + l + ")";
        for (const PosIdx position : product.factors) {
          const TensorFactor &factor = term.factors[position];
          const std::string &name = factor.head->name;
          if (name == "gamma") {
            text += "*g_(" + l + "," + index(factor.arguments[0], labels) + ")";
          } else if (name == "gamma5") {
            uses_eps_ = true;
            text += "*g5_(" + l + ")";
          } else {
            loud_throw("The FORM backend does not know the matrix '" + name + "'.");
          }
        }
        return text;
      }

      // ---- The expression

      // The statements that multiply one factor after the other to the expression. Sorting after each keeps the
      // expression short: a box of gluons takes 0.3 s instead of 7 s.
      //
      // FORM keeps the order of the matrices of a loop, so the factors of a loop are multiplied in its order. A sum
      // with several slots, such as a four-quark vertex, has matrices at several places. Its term n is marked by e(sum,
      // n), and at each of its slots by f(sum, n); only products with equal n are kept.
      std::vector<std::string> factors()
      {
        const std::vector<TensorSum> &sums = term_.lorentz_dirac;
        if (std::ranges::any_of(sums, [](const TensorSum &sum) { return sum.terms.empty(); })) return {"Multiply 0;\n"};
        std::vector<std::size_t> slots(sums.size(), 0);
        for (const SpinorLoop &loop : loops_)
          for (const SpinorSlot &slot : loop)
            ++slots[slot.sum];
        std::vector<std::vector<std::vector<std::string>>> labels; // per sum and term
        for (const TensorSum &sum : sums) {
          labels.emplace_back(sum.terms.size(), free_names(sum));
          for (std::size_t t = 0; t < sum.terms.size(); ++t)
            for (std::size_t i = 0; i < sum.terms[t].dummies.size(); ++i)
              labels.back()[t].push_back(new_index());
        }

        std::vector<std::string> steps;
        const auto multiply = [&](std::size_t s, const auto &term_text) {
          std::string text = "Multiply right,(";
          for (std::size_t t = 0; t < sums[s].terms.size(); ++t)
            text += "\n+" + term_text(t);
          steps.push_back(text + ");\n");
        };
        const auto mark = [](const std::string &function, std::size_t s, std::size_t t) {
          return "*" + function + "(" + std::to_string(s + 1) + "," + std::to_string(t + 1) + ")";
        };

        for (const std::size_t s : contraction_order(slots))
          multiply(s, [&](std::size_t t) {
            return commuting(sums[s].terms[t], labels[s][t]) + (slots[s] > 0 ? mark("e", s, t) : "");
          });
        for (std::size_t l = 0; l < loops_.size(); ++l) {
          const std::string line = std::to_string(l + 1);
          const std::vector<std::vector<MatrixProduct>> products = matrix_products(term_, loops_[l]);
          for (std::size_t slot = 0; slot < loops_[l].size(); ++slot) {
            const std::size_t s = loops_[l][slot].sum;
            multiply(s, [&](std::size_t t) {
              const TensorTerm &term = sums[s].terms[t];
              return (slots[s] > 1 ? "1" + mark("f", s, t) : commuting(term, labels[s][t])) +
                     matrices(term, products[slot][t], line, labels[s][t]);
            });
            if (slots[s] > 1) steps.back() += "id e(n1?,n2?)*f(n1?,n2?) = e(n1,n2);\nid f(n1?,n2?) = 0;\n";
          }
          steps.push_back((four_dimensional() ? "trace4," : "tracen,") + line + ";\n");
        }
        steps.push_back("id e(n1?,n2?) = 1;\n");
        return steps;
      }

      // The sums that are not one slot of a loop, each followed by the one that leaves the fewest open indices
      std::vector<std::size_t> contraction_order(const std::vector<std::size_t> &slots) const
      {
        const std::vector<TensorSum> &sums = term_.lorentz_dirac;
        std::vector<std::size_t> left, order;
        for (std::size_t s = 0; s < sums.size(); ++s)
          if (slots[s] != 1) left.push_back(s);
        std::vector<Label> open;
        const auto new_open = [&](std::size_t s) {
          std::ptrdiff_t change = 0;
          for (const Label &label : sums[s].free)
            change += std::ranges::find(open, label) == open.end() ? 1 : -1;
          return change;
        };
        while (!left.empty()) {
          const auto next = std::ranges::min_element(left, {}, new_open);
          for (const Label &label : sums[*next].free)
            if (std::erase(open, label) == 0) open.push_back(label);
          order.push_back(*next);
          left.erase(next);
        }
        return order;
      }

      // ---- Scalar products

      std::string left_over_eps() const
      {
        std::string arguments;
        for (std::int64_t i = 1; i <= number(theory_.spacetime.dimension)->num(); ++i)
          arguments += (i > 1 ? ",m" : "m") + std::to_string(i) + "?";
        return "id e_(" + arguments + ") = E;\n";
      }

      static std::string name(const std::string &kind, std::size_t m) { return kind + std::to_string(m + 1); }

      // Applied after every step
      std::string reduction() const
      {
        std::string text;
        if (uses_heat_bath_) {
          text += "id u.u = 1;\n";
          for (const std::size_t a : used_momenta_) {
            text += "id " + name("r", a) + ".u = 0;\n";
            for (const std::size_t b : used_momenta_)
              text += "id " + name("r", a) + "." + name("q", b) + " = " + name("r", a) + "." + name("r", b) + ";\n";
          }
        }
        for (const std::size_t m : inverse_q_)
          text += "id " + name("q", m) + "." + name("q", m) + "*" + name("j", m) + " = 1;\n";
        for (const std::size_t m : inverse_r_)
          text += "id " + name("r", m) + "." + name("r", m) + "*" + name("h", m) + " = 1;\n";
        return text;
      }

      // Replaces the scalar products by symbols, at the end
      std::string scalar_products()
      {
        std::string text;
        if (uses_eps_) text += "repeat;\ncontract;\nendrepeat;\n#call reduce\n";
        if (uses_heat_bath_) {
          // Each result has one form, with qn.u to the first power and qn.qm only for n = m
          for (const std::size_t a : used_momenta_)
            for (const std::size_t b : used_momenta_)
              if (a < b)
                text += "id " + name("q", a) + "." + name("q", b) + " = " + name("r", a) + "." + name("r", b) + " + " +
                        name("q", a) + ".u*" + name("q", b) + ".u;\n";
          for (const std::size_t a : used_momenta_)
            text += "id " + name("q", a) + ".u^2 = " + name("q", a) + "." + name("q", a) + " - " + name("r", a) + "." +
                    name("r", a) + ";\n";
          text += "#call reduce\n";
        }
        if (uses_eps_) text += left_over_eps();
        for (const std::size_t a : used_momenta_) {
          for (const std::size_t b : used_momenta_) {
            if (b < a) continue;
            const auto product = [&](const std::string &vector, const std::string &result, const std::string &head) {
              const std::string to = result + std::to_string(a + 1) + "x" + std::to_string(b + 1);
              symbol(to, scalar_product(pool_, head, single(a), single(b), momenta_));
              text += "id " + name(vector, a) + "." + name(vector, b) + " = " + to + ";\n";
            };
            product("q", "s", "sp");
            if (uses_heat_bath_) product("r", "t", "sps");
          }
          if (uses_heat_bath_) {
            symbol(name("w", a), pool_.call("vec", {pool_.symbol(momenta_[a]), pool_.number(0)}));
            text += "id " + name("q", a) + ".u = " + name("w", a) + ";\n";
          }
        }
        return text;
      }
    };

    // Runs one program per product. The programs refer to `expanded`, which this fills.
    struct Traces {
      std::vector<ClosedTerm> expanded;
      std::vector<Program> programs;
      std::vector<std::string> results;

      Traces(std::span<const ClosedTerm> terms, const Theory &theory, const FormRunner &form, bool optimised,
             ScalarPool &pool)
          : expanded(terms.begin(), terms.end())
      {
        const Expander expander(theory, {}, pool);
        FreshLabels fresh;
        NamedScalars names;
        std::vector<FormProgram> texts;
        for (ClosedTerm &term : expanded) {
          if (std::ranges::any_of(term.groups, [](const TensorTerm &group) { return !group.factors.empty(); }))
            loud_throw("A term still has group tensors.");
          for (TensorSum &sum : term.lorentz_dirac)
            sum = expander.apply(sum, pool, fresh);
          name_scalars(term, names, pool);
          programs.emplace_back(term, theory, names, optimised, pool);
          texts.push_back({"trace " + std::to_string(programs.size()), programs.back().text()});
        }
        results = form.run(texts);
      }
      Traces(const Traces &) = delete;
    };
  } // namespace

  void trace_with_form(std::span<const ClosedTerm> terms, const Theory &theory, const FormRunner &form,
                       TracedKernel &kernel)
  {
    const Traces traces(terms, theory, form, true, kernel.scalars);
    for (std::size_t n = 0; n < terms.size(); ++n)
      kernel.traces.push_back(read_form_output(traces.results[n], [&](const std::string &symbol) {
        const ScalarId scalar = traces.programs[n].meaning(symbol);
        auto it = std::ranges::find(kernel.inputs, scalar);
        if (it == kernel.inputs.end()) it = kernel.inputs.insert(it, scalar);
        return static_cast<PosIdx>(it - kernel.inputs.begin());
      }));
  }

  std::vector<ScalarId> trace_exactly(std::span<const ClosedTerm> terms, const Theory &theory, const FormRunner &form,
                                      ScalarPool &pool)
  {
    const Traces traces(terms, theory, form, false, pool);
    std::vector<ScalarId> values;
    for (std::size_t n = 0; n < terms.size(); ++n)
      values.push_back(read_form_polynomial(
          traces.results[n],
          [&](const std::string &symbol) { return symbol == "I" ? pool.imag() : traces.programs[n].meaning(symbol); },
          pool));
    return values;
  }
} // namespace FunKit
