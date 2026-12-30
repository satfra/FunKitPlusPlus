#include "trace/numtracer_traces.hpp"

#include "exceptions.hpp"

#ifdef FUNKIT_HAS_NUMTRACER

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <deque>
#include <functional>
#include <limits>
#include <list>
#include <map>
#include <numeric>
#include <optional>
#include <set>
#include <unordered_map>
#include <utility>
#include <variant>

#include <omp.h>

#include "numtracer/codegen/trace_table.hpp"
#include "numtracer/engine/contraction.hpp"

#include "../parallel.hpp"
#include "line_momenta.hpp"
#include "numtracer_momenta.hpp"
#include "rounding_errors.hpp"
#include "sums_of_variables.hpp"
#include "tensor/expand.hpp"
#include "tensor/momentum.hpp"
#include "theory/theory.hpp"
#include "trace/named_scalars.hpp"
#include "trace/simplify_terms.hpp"
#include "trace/spinor_loops.hpp"

namespace FunKit
{
  namespace
  {
    using numtracer::Cx;
    using numtracer::DressedPoly;
    using numtracer::DressedTensor;
    using numtracer::DressingMono;
    using numtracer::LorentzFactor;
    using numtracer::LorentzIndex;
    using numtracer::LorentzNet;
    using numtracer::LorentzTensor;
    using numtracer::Poly;
    using numtracer::network::DFac;
    using Complex = std::complex<double>;

    // The scalars in front of the tensors. In a trace each is a "dressing", a number like any other for NumTracer.
    // Afterwards, scalar products become polynomials, and inverse squares can cancel.
    class Dressings
    {
    public:
      Dressings(Momenta &momenta, ScalarPool &pool) : momenta_(momenta), pool_(pool) {}

      // Splits a coefficient after NamedScalars::product() into a number and dressings
      std::pair<Cx, std::vector<int>> split(ScalarId coefficient, const std::vector<std::string> &names)
      {
        const ScalarNode node = pool_.node(coefficient);
        // The node is a view into the pool, which grows below
        std::vector<ScalarId> bases(node.args.begin(), node.args.end());
        std::vector<Rational> exponents(node.weights.begin(), node.weights.end());
        Cx number{1, 0};
        if (node.kind == ScalarKind::Mul)
          number.re = to_double(node.number);
        else {
          bases = {coefficient};
          exponents = {1};
        }
        std::vector<int> dressings;
        for (std::size_t i = 0; i < bases.size(); ++i) {
          const ScalarNode base = pool_.node(bases[i]);
          if (base.kind == ScalarKind::Number) {
            number = number * Cx{to_double(base.number), 0};
            continue;
          }
          if (!exponents[i].is_integer()) loud_throw("A scalar in a trace has no name.");
          const std::int64_t power = exponents[i].num();
          if (base.kind == ScalarKind::Imag) {
            for (std::int64_t k = 0; k < power; ++k)
              number = number * Cx{0, 1};
            continue;
          }
          const int id = dressing(bases[i], power < 0, names);
          dressings.insert(dressings.end(), static_cast<std::size_t>(std::abs(power)), id);
        }
        return {number, std::move(dressings)};
      }

      // The number that stands for 1/sp[k, k], or 1/sps[k, k]; the same for squares that are equal in the frame
      int inverse_square(bool spatial, const Momentum &k, const std::vector<std::string> &names)
      {
        const Momentum normalised = normalise(k).second;
        const ScalarId square =
            scalar_product(pool_, scalar_product_heads[spatial ? 1 : 0], normalised, normalised, names);
        if (const auto it = positions_.find(square); it != positions_.end()) return it->second;
        const numtracer::Momentum p = momenta_(normalised, names, spatial);
        Poly value = momenta_.product(p, p);
        if (value.empty())
          throw InputError(pool_.node(square).kind == ScalarKind::Number
                               ? "a trace divides by the square of the momentum 0, as transProj[0, mu, nu] does."
                               : "a trace divides by " + pool_.to_text(square) + ", which is 0 in the frame '" +
                                     momenta_.name() + "'.");
        const auto known = std::ranges::find_if(values_, [&](const Poly &other) { return equal(value, other); });
        const auto position = static_cast<int>(known - values_.begin());
        positions_.emplace(square, position);
        if (known != values_.end()) return position;
        squares_.push_back(square);
        values_.push_back(std::move(value));
        // NumTracer reads the momentum off a projector
        LorentzFactor projector;
        projector.kind = spatial ? LorentzFactor::ProjM : LorentzFactor::ProjL;
        (spatial ? projector.atomS : projector.atom) = position;
        projector.vlc = p.lc;
        projectors_.push_back({{Cx{1, 0}, {projector}}});
        return position;
      }

      // To be called after everything was split, before any trace
      void add_denominators() { momenta_.engine().add_denominators(projectors_); }

      // Puts the scalar products and inverse squares among the dressings into the polynomials. Returns the others.
      DressingMono evaluate(const DressingMono &dressings, std::span<Poly> polynomials) const
      {
        DressingMono left;
        for (const int id : dressings) {
          const Dressing &dressing = dressings_[static_cast<std::size_t>(id)];
          if (!dressing.square && !dressing.polynomial) {
            left.push_back(id);
            continue;
          }
          const Poly factor =
              dressing.square ? momenta_.engine().inv_denominator(*dressing.square) : *dressing.polynomial;
          for (Poly &polynomial : polynomials)
            polynomial = polynomial * factor;
        }
        return left;
      }

      ScalarId scalar(int dressing) const { return dressings_[static_cast<std::size_t>(dressing)].scalar; }
      ScalarId inverse(int square) const { return pool_.pow(squares_[static_cast<std::size_t>(square)], Rational(-1)); }
      int size() const { return static_cast<int>(dressings_.size()); }
      // Those that are a single symbol
      std::map<int, ScalarId> variables() const
      {
        std::map<int, ScalarId> result;
        for (int id = 0; id < size(); ++id)
          if (pool_.node(scalar(id)).kind == ScalarKind::Symbol) result.emplace(id, scalar(id));
        return result;
      }

    private:
      struct Dressing {
        ScalarId scalar;
        std::optional<Poly> polynomial; // of a scalar product
        std::optional<int> square;      // of an inverse square
      };

      Momenta &momenta_;
      ScalarPool &pool_;
      std::vector<Dressing> dressings_;
      std::unordered_map<ScalarId, int> known_;
      std::vector<ScalarId> squares_;
      std::unordered_map<ScalarId, int> positions_; // in squares_
      std::vector<Poly> values_;
      std::vector<LorentzNet> projectors_;

      static bool equal(const Poly &a, const Poly &b)
      {
        return std::ranges::equal(a.terms, b.terms, [](const auto &x, const auto &y) {
          return x.first == y.first && std::abs(x.second.re - y.second.re) < 1e-12 * std::abs(x.second.re);
        });
      }

      int dressing(ScalarId base, bool inverse, const std::vector<std::string> &names)
      {
        const ScalarId scalar = inverse ? pool_.pow(base, Rational(-1)) : base;
        const auto [it, added] = known_.try_emplace(scalar, static_cast<int>(dressings_.size()));
        if (!added) return it->second;
        Dressing result{scalar, {}, {}};
        const ScalarNode node = pool_.node(base);
        if (node.kind == ScalarKind::Call &&
            std::ranges::find(scalar_product_heads, pool_.name(node)) != scalar_product_heads.end()) {
          const bool spatial = pool_.name(node) == "sps";
          const Momentum a = momentum_from(pool_, node.args[0], names), b = momentum_from(pool_, node.args[1], names);
          if (!inverse)
            result.polynomial = momenta_.product(momenta_(a, names, spatial), momenta_(b, names, spatial));
          else if (a == b)
            result.square = inverse_square(spatial, a, names);
        } else if (inverse) {
          loud_throw("A scalar in a trace has no name.");
        }
        dressings_.push_back(std::move(result));
        return it->second;
      }
    };

    void add(DressedTensor &sum, const DressingMono &dressings, LorentzTensor tensor)
    {
      const auto [it, added] = sum.try_emplace(dressings, std::move(tensor));
      if (added) return;
      for (std::size_t i = 0; i < tensor.entries.size(); ++i)
        it->second.entries[i] = std::move(it->second.entries[i]) + std::move(tensor.entries[i]);
    }

    // One term, as a product of tensors by their components. A Dirac matrix is a tensor like any other.
    class ProductInComponents
    {
    public:
      ProductInComponents(const ClosedTerm &term, const Momenta &momenta, Dressings &dressings)
          : momenta_(momenta), dressings_(dressings)
      {
        const std::vector<TensorSum> &sums = term.lorentz_dirac;
        if (!sums.empty()) names_ = sums.front().momenta;
        momenta.check(names_);
        // Throws where the trace would depend on the representation of the matrices, as with a single C
        for (const SpinorLoop &loop : spinor_loops(term))
          matrix_products(term, loop);
        for (const TensorSum &sum : sums) {
          std::vector<Product> &products = sums_.emplace_back();
          for (const TensorTerm &summand : sum.terms)
            products.push_back(product(sum, summand));
          take_out_common(products);
        }
      }

      // Computes the components, after all denominators are known
      numtracer::TensorProduct components(double factor) const
      {
        const numtracer::Frame &engine = momenta_.engine();
        numtracer::TensorProduct result{engine.dzero(), {}};
        Cx number{factor, 0};
        for (const std::vector<Product> &sum : sums_) {
          if (sum.size() != 1) {
            result.tensors.push_back(components(sum));
            continue;
          }
          const Product &term = sum.front();
          number = number * term.number;
          for (const LorentzFactor &tensor : term.tensors)
            result.tensors.push_back({{{}, engine.tensor({{Cx{1, 0}, {tensor}}})}});
          for (const Matrix &matrix : term.matrices)
            result.tensors.push_back({{{}, engine.tensor(matrix.matrix, matrix.row, matrix.column)}});
        }
        Poly common = engine.constant(number);
        const DressingMono left = dressings_.evaluate(common_, std::span(&common, 1));
        result.factor.add(left, common);
        return result;
      }

    private:
      struct Matrix {
        DFac matrix;
        LorentzIndex row, column;
      };
      struct Product {
        Cx number{1, 0};
        DressingMono dressings;
        std::vector<LorentzFactor> tensors; // without Dirac indices, and the unit matrix
        std::vector<Matrix> matrices;
      };

      const Momenta &momenta_;
      Dressings &dressings_;
      std::vector<std::string> names_;         // of the momenta
      std::vector<std::vector<Product>> sums_; // the terms of each sum
      DressingMono common_;                    // of all terms
      std::vector<std::pair<Label, LorentzIndex>> free_labels_;
      int number_of_labels_ = 0; // with the dummies

      // Moves the dressings that all terms of a sum have to those of the trace
      void take_out_common(std::vector<Product> &sum)
      {
        if (sum.empty()) return;
        DressingMono common = sum.front().dressings;
        for (const Product &term : sum) {
          DressingMono both;
          std::ranges::set_intersection(common, term.dressings, std::back_inserter(both));
          common = std::move(both);
        }
        for (Product &term : sum) {
          DressingMono rest;
          std::ranges::set_difference(term.dressings, common, std::back_inserter(rest));
          term.dressings = std::move(rest);
        }
        common_ = numtracer::dressing_mono_merge(common_, common);
      }

      // The scalar products among the dressings become part of the components
      DressedTensor components(const std::vector<Product> &sum) const
      {
        const numtracer::Frame &engine = momenta_.engine();
        DressedTensor by_dressings;
        std::map<DressingMono, LorentzNet> without_matrices;
        for (const Product &term : sum) {
          if (term.matrices.empty()) {
            without_matrices[term.dressings].push_back({term.number, term.tensors});
            continue;
          }
          std::vector<LorentzTensor> factors{engine.tensor({{term.number, term.tensors}})};
          for (const auto &[matrix, row, column] : term.matrices)
            factors.push_back(engine.tensor(matrix, row, column));
          add(by_dressings, term.dressings, engine.product(std::move(factors)));
        }
        for (const auto &[dressings, net] : without_matrices)
          add(by_dressings, dressings, engine.tensor(net));
        DressedTensor result;
        for (auto &[dressings, tensor] : by_dressings) {
          const DressingMono left = dressings_.evaluate(dressings, tensor.entries);
          add(result, left, std::move(tensor));
        }
        return result;
      }

      LorentzIndex new_label() { return LorentzIndex(number_of_labels_++); }

      numtracer::Momentum momentum(const TensorTerm &term, const Argument &argument, bool spatial) const
      {
        return momenta_(term.momenta[std::get<MomentumId>(argument).value], names_, spatial);
      }

      Product product(const TensorSum &sum, const TensorTerm &term)
      {
        Product result;
        std::tie(result.number, result.dressings) = dressings_.split(term.coefficient, names_);
        std::ranges::sort(result.dressings);
        std::vector<LorentzIndex> labels;
        for (const Label &label : sum.free) {
          auto it = std::ranges::find(free_labels_, label, &std::pair<Label, LorentzIndex>::first);
          if (it == free_labels_.end()) it = free_labels_.insert(it, {label, new_label()});
          labels.push_back(it->second);
        }
        for (std::size_t i = 0; i < term.dummies.size(); ++i)
          labels.push_back(new_label());

        const auto add = [&](const LorentzNet &net) { result.tensors.push_back(net[0].e[0]); };
        // The only component, 0, is a contraction with the unit vector of the heat bath
        const auto index = [&](const Argument &argument) {
          if (const auto *label = std::get_if<LabelId>(&argument)) return labels[*label];
          const LorentzIndex dummy = new_label();
          add(numtracer::vec(dummy, momenta_.heat_bath()));
          return dummy;
        };
        for (const TensorFactor &factor : term.factors) {
          const std::string &name = factor.head->name;
          const Arguments &a = factor.arguments;
          const auto add_matrix = [&](DFac matrix) {
            result.matrices.push_back({std::move(matrix), index(a[a.size() - 2]), index(a.back())});
          };
          if (name == "delta") {
            add(numtracer::metric(index(a[0]), index(a[1])));
          } else if (name == "gamma") {
            add_matrix(numtracer::gamma(index(a[0])));
          } else if (name == "gamma5") {
            add_matrix(numtracer::gamma5());
          } else if (name == "slash" || name == "slashs") {
            add_matrix(numtracer::slash(momentum(term, a[0], name == "slashs")));
          } else if (name == "sigma") {
            result.number = result.number * Cx{0, 0.5};
            add_matrix(numtracer::comm(index(a[0]), index(a[1])));
          } else if (name == "C") {
            add_matrix(numtracer::chargeC());
          } else if (name == "eps") {
            const LorentzIndex mu = index(a[0]), nu = index(a[1]), rho = index(a[2]), sigma = index(a[3]);
            add(numtracer::epsilon(mu, nu, rho, sigma));
          } else if (name == "vec" || name == "vecs") {
            add(numtracer::vec(index(a[1]), momentum(term, a[0], name == "vecs")));
          } else if (name == "transProj" || name == "longProj" || name == "transProjMagnetic" ||
                     name == "transProjElectric") {
            const Momentum &p = term.momenta[std::get<MomentumId>(a[0]).value];
            LorentzFactor projector;
            projector.kind = name == "transProj"           ? LorentzFactor::ProjT
                             : name == "longProj"          ? LorentzFactor::ProjL
                             : name == "transProjMagnetic" ? LorentzFactor::ProjM
                                                           : LorentzFactor::ProjE;
            projector.a = index(a[1]).id;
            projector.b = index(a[2]).id;
            // The scale of the momentum drops out
            projector.vlc = momenta_(normalise(p).second, names_, false).lc;
            if (projector.vlc.size() == 1 && projector.vlc[0].first == 1.) {
              projector.vid = projector.vlc[0].second;
              projector.vlc.clear();
            }
            if (name != "transProjMagnetic") projector.atom = dressings_.inverse_square(false, p, names_);
            if (name == "transProjMagnetic" || name == "transProjElectric")
              projector.atomS = dressings_.inverse_square(true, p, names_);
            result.tensors.push_back(std::move(projector));
          } else {
            loud_throw("The backend \"numtracer\" does not know the tensor '" + name + "'.");
          }
        }
        return result;
      }
    };

    // Replaces the tensors that NumTracer does not know by their definition
    class Definitions
    {
    public:
      Definitions(const Theory &theory, ScalarPool &pool) : rest_(theory, known(theory), pool), all_(theory, {}, pool)
      {
      }

      TensorSum expand(const TensorSum &sum, ScalarPool &pool)
      {
        // transProj[p, q, mu, nu] has the same name as the projector transProj[p, mu, nu]
        const bool two_momenta = std::ranges::any_of(sum.terms, [](const TensorTerm &term) {
          return std::ranges::any_of(term.factors, [](const TensorFactor &factor) {
            return factor.head->name == "transProj" && factor.arguments.size() == 4;
          });
        });
        return (two_momenta ? all_ : rest_).apply(sum, pool, fresh_);
      }

    private:
      Expander rest_, all_;
      FreshLabels fresh_;

      static std::set<std::string> known(const Theory &theory)
      {
        std::set<std::string> names{"transProj", "longProj", "sigma", "slash"};
        if (theory.spacetime.heat_bath) names.insert({"slashs", "transProjMagnetic", "transProjElectric"});
        return names;
      }
    };

    // A product with a factor, and the number of the sum it belongs to
    struct Summand {
      std::size_t sum;
      double factor;
      ClosedTerm product;
    };

    // A product in the momenta of these lines, none if it becomes 0
    std::optional<Summand> with_lines(const Summand &summand, std::span<const LineMomentum> lines, const Theory &theory,
                                      NamedScalars &names, ScalarPool &pool)
    {
      if (lines.empty()) return summand;
      std::vector<ClosedTerm> terms{summand.product};
      ClosedTerm &product = terms.front();
      product.coefficient = pool.number(1);
      for (TensorSum &sum : product.lorentz_dirac)
        for (const LineMomentum &line : lines)
          sum = with_line(sum, line, pool);
      simplify(terms, theory, pool);
      if (terms.empty()) return std::nullopt;
      // The factors that simplify() took out
      for (TensorTerm &term : product.lorentz_dirac.front().terms)
        term.coefficient = pool.mul(product.coefficient, term.coefficient);
      name_scalars(product, names, pool);
      return Summand{summand.sum, summand.factor, std::move(product)};
    }

    // The traces of sums of products, in the components that a frame gives the momenta
    class ContractedSums
    {
    public:
      ContractedSums(Frame frame, ComponentSymbols names, bool heat_bath, std::span<const Summand> summands,
                     std::size_t number_of_sums, ScalarPool &pool)
          : momenta(std::move(frame), std::move(names), heat_bath, pool), dressings(momenta, pool)
      {
        std::vector<ProductInComponents> products;
        for (const Summand &summand : summands)
          products.emplace_back(summand.product, momenta, dressings);
        dressings.add_denominators();
        std::vector<numtracer::TensorProduct> components(products.size());
        parallel_for(std::ssize(products), 1, products.size() > 1, [&](std::int64_t i) {
          components[i] = products[static_cast<std::size_t>(i)].components(summands[i].factor);
        });
        std::vector<std::vector<numtracer::TensorProduct>> of_sums(number_of_sums);
        for (std::size_t i = 0; i < summands.size(); ++i)
          of_sums[summands[i].sum].push_back(std::move(components[i]));
        for (std::vector<numtracer::TensorProduct> &sum : of_sums)
          contractions.push_back(std::as_const(momenta).engine().contraction(std::move(sum)));
        sums = numtracer::multiplied_out(contractions, static_cast<unsigned>(omp_get_max_threads()));
      }
      ContractedSums(const ContractedSums &) = delete; // dressings refers to momenta
      ContractedSums &operator=(const ContractedSums &) = delete;

      Momenta momenta;
      Dressings dressings;
      std::vector<numtracer::Contraction> contractions; // for each sum
      std::vector<DressedPoly> sums;                    // these, multiplied out
    };

    // A form of a trace as operations
    struct Program {
      numtracer::GenProg operations;
      numtracer::GlobalEnv leaves;
      std::ptrdiff_t cost = 0;
      double rounding_error = 0; // see RoundingErrors
    };
    Program program(const Momenta::Form &form, bool has_factor)
    {
      Program result;
      result.operations = numtracer::to_genprog(form.trace, result.leaves);
      result.cost = (has_factor ? 1 : 0) + static_cast<std::ptrdiff_t>(number_of_operations(result.operations));
      return result;
    }
    // The products of Dirac matrices and other tensors, instead of the trace that is multiplied out
    Program program(const numtracer::Contraction &products, const DressedPoly &trace)
    {
      // The products do not show that a part cancels to 0
      const auto has_part = [&](double Cx::*part) {
        return std::ranges::any_of(trace.terms, [&](const auto &term) {
          return std::ranges::any_of(term.second.terms,
                                     [&](const auto &monomial) { return monomial.second.*part != 0; });
        });
      };
      using enum numtracer::Parts;
      Program result;
      result.operations =
          products.matrix_products(result.leaves, !has_part(&Cx::im) ? real : (has_part(&Cx::re) ? both : imaginary));
      // Polynomials get shorter when their common factors are taken out later, and they need fewer results at the same
      // time
      result.cost = static_cast<std::ptrdiff_t>(number_of_operations(result.operations)) * 3 / 2;
      return result;
    }

    // One of the ways to compute a trace
    struct Candidate {
      const Dressings *dressings;
      Momenta::Form form;
      Program program;
      std::vector<SumOfVariables> sums; // that the trace depends on, see TraceInSums
      std::vector<PowerOfSum> sum_symbols, sum_dressings;
      const numtracer::Contraction *products = nullptr; // set if the program computes these instead of `form.trace`

      // Writes the trace in sums of variables, if this makes it shorter
      void name_sums(const std::map<int, ScalarId> &dressing_variables, const ScalarPool &pool)
      {
        std::map<int, ScalarId> variables, sums_and_variables;
        for (std::size_t x = 0; x < form.symbols.size(); ++x) {
          const ScalarKind kind = pool.node(form.symbols[x]).kind;
          if (kind == ScalarKind::Symbol) variables.emplace(static_cast<int>(x), form.symbols[x]);
          if (kind == ScalarKind::Symbol || kind == ScalarKind::Add)
            sums_and_variables.emplace(static_cast<int>(x), form.symbols[x]);
        }
        TraceInSums other =
            in_sums_of_variables(form.trace, sums_and_variables, variables, dressing_variables, dressings->size());
        const auto length = [](const DressedPoly &trace) {
          std::size_t terms = 0;
          for (const auto &[unused, polynomial] : trace.terms)
            terms += polynomial.terms.size();
          return terms;
        };
        if (length(other.trace) >= length(form.trace)) return;
        form.trace = std::move(other.trace);
        sums = std::move(other.sums);
        sum_symbols = std::move(other.symbols);
        sum_dressings = std::move(other.dressings);
      }

      // What a leaf of the program stands for
      std::variant<ScalarId, PowerOfSum> input(int leaf) const
      {
        const auto &[kind, id, unused] = program.leaves.syms[static_cast<std::size_t>(leaf)];
        const auto known = [&](int number, const auto &of_sums) {
          return of_sums.at(static_cast<std::size_t>(number));
        };
        if (kind == numtracer::SymKind::var) {
          const auto symbols = static_cast<int>(form.symbols.size());
          if (id >= symbols) return known(id - symbols, sum_symbols);
          return known(id, form.symbols);
        }
        if (kind == numtracer::SymKind::inv) return dressings->inverse(id);
        if (kind == numtracer::SymKind::dress) {
          if (id >= dressings->size()) return known(id - dressings->size(), sum_dressings);
          return dressings->scalar(id);
        }
        loud_throw("NumTracer returned an unknown kind of input.");
      }

      // The operations that compute the sums and their powers, about
      std::ptrdiff_t cost_of_sums() const
      {
        std::ptrdiff_t result = 3 * std::ssize(sum_dressings);
        for (const SumOfVariables &sum : sums)
          result += 2 * std::ssize(sum.terms);
        return result;
      }
    };

    // The values of the leaves of a program at some points. `values` gives those of a scalar, and `of_sums` keeps the
    // values that are computed here.
    template <class Values>
    std::vector<const std::vector<double> *> leaf_values(const Candidate &trace, const Values &values,
                                                         std::deque<std::vector<double>> &of_sums)
    {
      const auto of_power = [&](const PowerOfSum &wanted) {
        std::vector<Complex> sum;
        for (const auto &[variable, factor] : trace.sums[wanted.sum].terms) {
          const std::vector<double> &own = values(variable);
          sum.resize(own.size());
          for (std::size_t point = 0; point < own.size(); ++point)
            sum[point] += own[point] * Complex(factor.re, factor.im);
        }
        std::vector<double> &result = of_sums.emplace_back();
        for (const Complex x : sum) {
          const Complex power = std::pow(x, wanted.power);
          result.push_back(wanted.imaginary ? power.imag() : power.real());
        }
        return &std::as_const(result);
      };
      std::vector<const std::vector<double> *> result;
      for (int leaf = 0; leaf < std::ssize(trace.program.leaves.syms); ++leaf) {
        const std::variant<ScalarId, PowerOfSum> input = trace.input(leaf);
        const auto *power = std::get_if<PowerOfSum>(&input);
        result.push_back(power ? of_power(*power) : &values(std::get<ScalarId>(input)));
      }
      return result;
    }

    // The candidates for one trace, without those that another one beats in both operations and precision
    class Candidates
    {
    public:
      void add(Candidate candidate)
      {
        const Program &added = candidate.program;
        if (std::ranges::any_of(candidates_, [&](const Candidate &other) {
              return other.program.cost <= added.cost && other.program.rounding_error <= added.rounding_error;
            }))
          return;
        std::erase_if(candidates_, [&](const Candidate &other) {
          return added.cost < other.program.cost && added.rounding_error <= other.program.rounding_error;
        });
        candidates_.push_back(std::move(candidate));
      }
      // The one with the fewest operations, among those without avoidable rounding errors. The others are removed.
      Candidate take_best(double tolerable_error)
      {
        double smallest_error = std::numeric_limits<double>::infinity();
        for (const Candidate &candidate : candidates_)
          smallest_error = std::min(smallest_error, candidate.program.rounding_error);
        Candidate *result = nullptr;
        for (Candidate &candidate : candidates_)
          if (!(candidate.program.rounding_error > std::max(tolerable_error, 3 * smallest_error)) &&
              (!result || candidate.program.cost < result->program.cost))
            result = &candidate;
        Candidate best = std::move(*result);
        candidates_ = {};
        return best;
      }

    private:
      std::vector<Candidate> candidates_;
    };

    // Appends an operation to a trace or the coefficients of a table, and returns its position
    template <class Result> PosIdx append(Result &result, const Operation &operation)
    {
      result.operations.push_back(operation);
      return static_cast<PosIdx>(result.operations.size() - 1);
    }
    template <class Result> PosIdx append_constant(Result &result, double number)
    {
      result.constants.push_back(number);
      return append(result, {Operation::Kind::Constant, static_cast<PosIdx>(result.constants.size() - 1)});
    }

    // Appends the operations of NumTracer. `leaf` appends what computes a leaf, and returns the position. The result
    // has the positions of all operations.
    template <class Result, class Leaf>
    std::vector<PosIdx> write_operations(const std::vector<numtracer::RInstr> &instructions, const Leaf &leaf,
                                         Result &result)
    {
      std::vector<PosIdx> positions;
      const auto operand = [&](int instruction) { return positions[static_cast<std::size_t>(instruction)]; };
      const auto written = [&](const numtracer::RInstr &instruction) {
        switch (instruction.op) {
        case numtracer::RCONST:
          return append_constant(result, instruction.value);
        case numtracer::RVAR:
          return leaf(instruction.a);
        case numtracer::RADD:
          return append(result, {Operation::Kind::Add, operand(instruction.a), operand(instruction.b)});
        case numtracer::RMUL:
          return append(result, {Operation::Kind::Multiply, operand(instruction.a), operand(instruction.b)});
        case numtracer::RNEG:
          return append(result, {Operation::Kind::Negate, operand(instruction.a)});
        default:
          loud_throw("NumTracer returned an unknown operation.");
        }
      };
      for (const numtracer::RInstr &instruction : instructions)
        positions.push_back(written(instruction));
      return positions;
    }

    // The position of a result of NumTracer, where a negative one stands for 0
    std::optional<PosIdx> result_position(int root, const std::vector<PosIdx> &positions)
    {
      return root < 0 ? std::nullopt : std::optional(positions[static_cast<std::size_t>(root)]);
    }

    // Appends the operations for powers of sums of variables to a trace, each once
    class SumOperations
    {
    public:
      // `variable` appends the input for a variable in the sum with this number, and returns its position
      SumOperations(const std::vector<SumOfVariables> &sums, std::function<PosIdx(ScalarId, std::size_t)> variable,
                    TraceResult &trace)
          : sums_(sums), variable_(std::move(variable)), trace_(trace)
      {
      }

      PosIdx operator()(const PowerOfSum &wanted)
      {
        const Number result = power(wanted.sum, wanted.power);
        return (wanted.imaginary ? result.imaginary : result.real).value();
      }

    private:
      // The positions of the real and the imaginary part, none for 0
      struct Number {
        std::optional<PosIdx> real, imaginary;
      };
      const std::vector<SumOfVariables> &sums_;
      std::function<PosIdx(ScalarId, std::size_t)> variable_;
      TraceResult &trace_;
      std::map<std::pair<std::size_t, int>, Number> known_;

      Number power(std::size_t sum, int n)
      {
        if (const auto it = known_.find({sum, n}); it != known_.end()) return it->second;
        const Number result = n == 1 ? value(sum) : product(power(sum, n / 2), power(sum, n - n / 2));
        return known_[{sum, n}] = result;
      }
      Number value(std::size_t sum)
      {
        Number result;
        for (const auto &[variable, factor] : sums_[sum].terms) {
          const PosIdx x = variable_(variable, sum);
          const auto add = [&](std::optional<PosIdx> &part, double number) {
            if (number == 0) return;
            const PosIdx term =
                number == 1 ? x : append(trace_, {Operation::Kind::Multiply, append_constant(trace_, number), x});
            part = part ? append(trace_, {Operation::Kind::Add, *part, term}) : term;
          };
          add(result.real, factor.re);
          add(result.imaginary, factor.im);
        }
        return result;
      }
      Number product(const Number &a, const Number &b)
      {
        const auto multiply = [&](PosIdx x, PosIdx y) { return append(trace_, {Operation::Kind::Multiply, x, y}); };
        const PosIdx real = multiply(a.real.value(), b.real.value());
        if (!a.imaginary) return {real, std::nullopt};
        const PosIdx minus = multiply(*a.imaginary, *b.imaginary);
        const PosIdx first = multiply(*a.real, *b.imaginary), second = multiply(*a.imaginary, *b.real);
        return {append(trace_, {Operation::Kind::Subtract, real, minus}),
                append(trace_, {Operation::Kind::Add, first, second})};
      }
    };

    // A trace in powers of the lengths
    struct TableForm {
      struct Part {
        DressingMono dressings;
        bool imaginary;
        Momenta::PowersOfLengths powers;
      };
      std::vector<Part> parts;
      numtracer::TableFillProg coefficients; // of all parts in order
      int limit = 0;                         // see TraceFromTable, 0 for none

      // The operations that remain with a table
      std::ptrdiff_t cost() const
      {
        std::ptrdiff_t result = 6; // the ratio of the lengths, and which one is larger
        for (const Part &part : parts) {
          const std::ptrdiff_t powers = std::ssize(part.powers.coefficients) + std::abs(part.powers.degree);
          result += 5 + powers + 4 * std::ssize(part.powers.inverses) + std::ssize(part.dressings);
        }
        return result;
      }
    };
    TableForm table_form(const DressedPoly &trace, const Momenta &momenta, const Lengths &lengths)
    {
      TableForm result;
      std::vector<numtracer::TableTrace> tables;
      for (const auto &[dressings, polynomial] : trace.terms) {
        const double rounding_error = numtracer::noiseThreshold(polynomial.terms);
        for (const bool imaginary : {false, true}) {
          Poly part = polynomial;
          for (auto &[monomial, coefficient] : part.terms)
            coefficient = Cx{imaginary ? coefficient.im : coefficient.re, 0};
          std::erase_if(part.terms, [&](const auto &term) { return std::abs(term.second.re) <= rounding_error; });
          for (Momenta::PowersOfLengths &powers : momenta.powers_of_lengths(part, lengths)) {
            // The polynomials can be long. Only their number is needed after they are written as operations.
            std::vector<Poly> none(powers.coefficients.size());
            tables.emplace_back().coeff = std::exchange(powers.coefficients, std::move(none));
            result.parts.push_back({dressings, imaginary, std::move(powers)});
          }
        }
      }
      std::vector<const numtracer::TableTrace *> pointers;
      for (const numtracer::TableTrace &table : tables)
        pointers.push_back(&table);
      result.coefficients = numtracer::lower_table_fill(pointers);
      return result;
    }

    // The values of a trace at the sample points of `points`. `values` gives the values of a scalar.
    template <class Values>
    std::vector<Complex> values_of(const Candidate &trace, const RoundingErrors &points, const Values &values)
    {
      std::deque<std::vector<double>> of_sums;
      const std::vector<const std::vector<double> *> inputs = leaf_values(trace, values, of_sums);
      const numtracer::GenProg &operations = trace.program.operations;
      const std::vector<int> roots{operations.root, operations.rootIm};
      const std::vector<std::vector<double>> parts = points.results(operations.ins, roots, inputs);
      const std::vector<double> &factors = values(trace.form.factor);
      std::vector<Complex> result;
      for (std::size_t point = 0; point < points.size(); ++point)
        result.push_back(factors[point] * Complex(parts[0][point], parts[1][point]));
      return result;
    }
    // The same for a trace from a table
    template <class Values>
    std::vector<Complex> values_of(const TableForm &table, const Momenta &momenta, const Dressings &dressings,
                                   const Lengths &lengths, const RoundingErrors &points, const Values &values)
    {
      std::vector<const std::vector<double> *> inputs;
      for (const auto &symbol : table.coefficients.env.syms)
        inputs.push_back(&values(momenta.meaning(std::get<1>(symbol))));
      const auto entries = points.results(table.coefficients.ins, table.coefficients.roots, inputs);
      std::vector<Complex> result(points.size());
      for (std::size_t point = 0; point < points.size(); ++point) {
        const double loop = values(lengths.loop)[point];
        const double external = lengths.external ? values(*lengths.external)[point] : 1;
        auto entry = entries.begin();
        for (const auto &[factors, imaginary, powers] : table.parts) {
          double sum = 0;
          for (int power = powers.lowest; power < powers.lowest + std::ssize(powers.coefficients); ++power)
            sum += (*entry++)[point] * std::pow(loop, power) * std::pow(external, powers.degree - power);
          for (const int factor : factors)
            sum *= values(dressings.scalar(factor))[point];
          for (const auto &[square, power] : powers.inverses)
            sum *= std::pow(values(dressings.inverse(square))[point], power);
          result[point] += imaginary ? Complex(0, sum) : Complex(sum, 0);
        }
      }
      return result;
    }

    // The dimensions of the symbols of a form, and of the form itself
    struct Dimensions {
      std::vector<int> symbols;
      int form;
    };
    // None if the terms have different dimensions, or if none has a high power of the momenta
    std::optional<Dimensions> dimensions_of_long(const Candidate &trace, std::span<const ScalarId> lengths,
                                                 const ScalarPool &pool)
    {
      constexpr int high = 8; // 10^4 to this power is still far from the largest number in single precision, 3 10^38
      Dimensions result{{}, 0};
      std::vector<bool> known;
      const auto add = [&](const std::optional<Rational> &own) {
        known.push_back(own && own->is_integer());
        result.symbols.push_back(known.back() ? static_cast<int>(own->num()) : 0);
      };
      for (const ScalarId symbol : trace.form.symbols)
        add(dimension(symbol, lengths, pool));
      for (const PowerOfSum &symbol : trace.sum_symbols) {
        const SumOfVariables &sum = trace.sums[symbol.sum];
        const std::optional<Rational> of_first = dimension(sum.terms.front().first, lengths, pool);
        const bool all_same = std::ranges::all_of(
            sum.terms, [&](const auto &term) { return dimension(term.first, lengths, pool) == of_first; });
        add(all_same ? of_first : std::nullopt);
      }
      std::optional<int> of_all;
      int highest = 0;
      for (const auto &[dressings, polynomial] : trace.form.trace.terms)
        for (const auto &[monomial, coefficient] : polynomial.terms) {
          int power = 0;
          for (std::size_t x = 0; x < known.size(); ++x) {
            const int exponent = monomial.e[static_cast<int>(x)];
            if (exponent != 0 && !known[x]) return std::nullopt;
            power += exponent * result.symbols[x];
          }
          highest = std::max(highest, power);
          power -= 2 * static_cast<int>(monomial.atoms.size());
          if (of_all.value_or(power) != power) return std::nullopt;
          of_all = power;
        }
      if (highest < high) return std::nullopt;
      result.form = *of_all;
      return result;
    }

    // Smaller results of RoundingErrors do not matter. In double precision, the error is smaller by 2^-29.
    double tolerable_error(bool single_precision) { return single_precision ? 3e-5 : 1e-1; }

    // Where the momentum k of a line is small, a table loses digits, the more the smaller k is. A limit L of
    // TraceFromTable means that it is not used for k^2 < l^2/L, with the loop momentum l: 10^-6 of the volume that is
    // integrated over for L = 10^3, and 10^-4 for L = 10^2. In double precision.
    constexpr int limits_of_tables[] = {1000, 100};
    // It may lose this much at its limit, and has none if it loses less than the second at the first one
    constexpr double tolerable_error_at_limit = 1e-5, tolerable_error_without_limit = 1e-6;

    // Forms of a trace whose values differ by more are not the same function
    constexpr double tolerable_difference = 1e-6;

    // The forms of traces with this many terms together are made at the same time, and forms with the second number of
    // terms together, or a single one, are compared at the same time. They need about 1 kB per term.
    constexpr std::size_t terms_in_batch = 300'000, terms_compared = 3'000'000;
    // Shorter traces need fewer operations than any products of matrices
    constexpr std::size_t fewest_terms_for_matrices = 300;
    // With a table, the other forms are only used near its limits, so it is not worth hours to make long ones shorter
    constexpr std::size_t most_terms_in_cosines = 20'000;

    // An entry of a table is worth reading if it saves this many operations: memory is slower than arithmetic
    constexpr std::ptrdiff_t cost_of_entry = 8;
  } // namespace

  void trace_with_numtracer(std::span<const std::vector<ClosedTerm>> sums, const Theory &theory, const Frame &frame,
                            std::span<const std::pair<std::string, Rational>> values, const LengthCandidates &lengths,
                            TracedKernel &kernel)
  {
    ScalarPool &pool = kernel.scalars;
    for (const ScalarId dimension : {theory.spacetime.dimension, theory.spacetime.dirac_dimension})
      if (dimension != pool.number(4))
        throw InputError("The backend \"numtracer\" computes only in four dimensions, for spinors with four "
                         "components; use \"form\".");

    Definitions definitions(theory, pool);
    NamedScalars names;
    std::vector<Summand> summands;
    for (std::size_t s = 0; s < sums.size(); ++s)
      for (const ClosedTerm &product : sums[s]) {
        const ScalarNode number = pool.node(product.coefficient);
        if (number.kind != ScalarKind::Number) loud_throw("A product in a trace has a coefficient that is no number.");
        if (std::ranges::any_of(product.groups, [](const TensorTerm &group) { return !group.factors.empty(); }))
          loud_throw("A term still has group tensors.");
        summands.push_back({s, to_double(number.number), product});
      }
    for (Summand &summand : summands) {
      for (TensorSum &sum : summand.product.lorentz_dirac)
        sum = definitions.expand(sum, pool);
      name_scalars(summand.product, names, pool);
    }

    const Frame given = with_values(frame, values, pool);
    kernel.lengths = find_lengths(given, lengths, pool);
    std::vector<std::string> momenta;
    for (const Frame::Entry &entry : given.momenta)
      momenta.push_back(entry.momentum);

    // Traces that are shorter in the momenta of their lines are computed in these. No lines for the others.
    std::map<std::vector<LineMomentum>, std::vector<std::size_t>> by_lines;
    std::vector<std::vector<const TensorSum *>> tensors(sums.size());
    for (const Summand &summand : summands)
      for (const TensorSum &sum : summand.product.lorentz_dirac)
        tensors[summand.sum].push_back(&sum);
    const std::vector<std::string> loops = loop_momenta(given, pool);
    for (std::size_t s = 0; s < sums.size(); ++s) {
      std::vector<LineMomentum> lines;
      for (const std::string &loop : loops)
        if (LineMomentum line = shortest_line(loop, tensors[s]); !line.added.empty()) lines.push_back(std::move(line));
      by_lines[std::move(lines)].push_back(s);
    }
    std::vector<LineMomentum> all_lines;
    for (const auto &[lines, unused] : by_lines)
      all_lines.insert(all_lines.end(), lines.begin(), lines.end());

    // The traces to take from a contraction
    struct Contraction {
      const ContractedSums *sums;
      std::vector<std::size_t> traces;
    };
    using Contractions = std::vector<Contraction>;
    Contractions for_traces, for_tables;
    std::list<ContractedSums> contracted;
    // In the components as they are given, and, where this makes a difference, in those of directions
    const auto contract = [&](Frame components, const ComponentSymbols &products,
                              const std::vector<LineMomentum> &lines, std::span<const Summand> in_lines,
                              const std::vector<std::pair<Contractions *, std::vector<std::size_t>>> &uses) {
      const auto add = [&](Frame in_these, ComponentSymbols names) {
        for (const LineMomentum &line : lines)
          add_line(in_these, line, given, names, pool);
        contracted.emplace_back(std::move(in_these), std::move(names), theory.spacetime.heat_bath, in_lines,
                                sums.size(), pool);
        for (const auto &[use, traces] : uses)
          use->push_back({&contracted.back(), traces});
      };
      add(components, products);
      if (ComponentSymbols directions = name_directions(components, pool); !directions.unit_vectors.empty()) {
        directions.meanings.insert(products.meanings.begin(), products.meanings.end());
        add(std::move(components), std::move(directions));
      }
    };
    // Tables need the lengths as symbols of their own, so they use the momenta as they are given
    std::vector<std::size_t> every(sums.size());
    std::iota(every.begin(), every.end(), std::size_t(0));
    Frame with_lengths = given;
    ComponentSymbols products_without_lengths;
    if (kernel.lengths) products_without_lengths = name_products(with_lengths, kernel.lengths, pool);
    bool tables_left = kernel.lengths.has_value();
    for (const auto &[lines, traces] : by_lines) {
      Frame named = given;
      std::erase_if(named.momenta, [&](const Frame::Entry &entry) {
        return std::ranges::find(lines, entry.momentum, &LineMomentum::loop) != lines.end();
      });
      const ComponentSymbols products = name_products(named, {}, pool);
      if (lines.empty() && tables_left && products.meanings.empty() && products_without_lengths.meanings.empty()) {
        contract(std::move(named), products, lines, summands, {{&for_traces, traces}, {&for_tables, every}});
        tables_left = false;
        continue;
      }
      std::vector<Summand> in_lines;
      for (const Summand &summand : summands) {
        if (std::ranges::find(traces, summand.sum) == traces.end()) continue;
        if (auto product = with_lines(summand, lines, theory, names, pool)) in_lines.push_back(std::move(*product));
      }
      contract(std::move(named), products, lines, in_lines, {{&for_traces, traces}});
    }
    if (tables_left) contract(std::move(with_lengths), products_without_lengths, {}, summands, {{&for_tables, every}});

    std::unordered_map<ScalarId, ScalarId> meaning;
    for (const NamedScalar &scalar : names.scalars())
      meaning.emplace(scalar.symbol, scalar.definition);
    // An input of a form without the names that were introduced here
    std::unordered_map<ScalarId, ScalarId> known;
    const auto without_names = [&](ScalarId scalar) {
      const auto [it, is_new] = known.try_emplace(scalar, scalar);
      if (!is_new) return it->second;
      if (const auto of_name = meaning.find(scalar); of_name != meaning.end()) scalar = of_name->second;
      return it->second = all_lines.empty() ? scalar : without_lines(scalar, all_lines, momenta, pool);
    };

    // Writing the operations is the slow part. The forms of all traces would need too much memory together.
    const ScalarId one = pool.number(1);
    std::vector<Candidates> candidates(sums.size());
    const std::vector<ScalarId> all_of_frame = all_lengths(given, pool);
    RoundingErrors rounding_errors(given, pool);
    std::vector<std::optional<RoundingErrors::Results>> as_contracted(sums.size());
    const auto sampled = [&](ScalarId scalar) -> const std::vector<double> & {
      return rounding_errors.values(without_names(scalar));
    };
    using FormOfTrace = std::pair<std::size_t, Candidate>;
    const auto add_candidates = [&](const ContractedSums &contraction, std::vector<FormOfTrace> forms) {
      const std::map<int, ScalarId> dressing_variables = contraction.dressings.variables();
      const auto for_each_form = [&](const auto &f) {
        parallel_for(std::ssize(forms), 1, forms.size() > 1, [&](std::int64_t i) {
          f(forms[static_cast<std::size_t>(i)].second, static_cast<std::size_t>(i));
        });
      };
      for_each_form([&](Candidate &candidate, std::size_t) {
        if (candidate.products) {
          candidate.program = program(*candidate.products, candidate.form.trace);
          return;
        }
        candidate.name_sums(dressing_variables, pool);
        candidate.program = program(candidate.form, candidate.form.factor != one);
        candidate.program.cost += candidate.cost_of_sums();
      });
      std::deque<std::vector<double>> of_sums;
      std::vector<std::vector<const std::vector<double> *>> inputs;
      for (const auto &[trace, candidate] : forms)
        inputs.push_back(leaf_values(candidate, sampled, of_sums));
      std::vector<const std::vector<double> *> factors;
      for (const auto &[trace, candidate] : forms)
        factors.push_back(&sampled(candidate.form.factor));
      std::vector<RoundingErrors::Results> results(forms.size());
      for_each_form([&](Candidate &candidate, std::size_t i) {
        results[i] = rounding_errors.run(candidate.program.operations, inputs[i]);
        candidate.program.rounding_error = rounding_errors.of(results[i]);
        for (std::vector<Complex> *parts : {&results[i].exact, &results[i].rounded})
          std::ranges::transform(*parts, *factors[i], parts->begin(), std::multiplies());
      });
      // The first form is the trace as it was contracted. Another one can differ from it, since the steps to it lose
      // terms that are smaller than their rounding errors.
      for (std::size_t i = 0; i < forms.size(); ++i) {
        auto &[trace, candidate] = forms[i];
        if (!as_contracted[trace])
          as_contracted[trace] = std::move(results[i]);
        else if (rounding_errors.difference(results[i], *as_contracted[trace]) > tolerable_difference)
          continue;
        candidates[trace].add(std::move(candidate));
      }
    };
    for (const auto &[contraction, traces] : for_traces)
      for (std::span<const std::size_t> left = traces; !left.empty();) {
        std::vector<DressedPoly> batch;
        for (std::size_t terms = 0; batch.size() < left.size() && terms < terms_in_batch;) {
          batch.push_back(contraction->sums[left[batch.size()]]);
          terms += number_of_terms(batch.back());
        }
        std::vector<FormOfTrace> forms;
        std::size_t terms = 0;
        const std::size_t most_terms = kernel.lengths ? most_terms_in_cosines : std::numeric_limits<std::size_t>::max();
        std::vector<std::vector<Momenta::Form>> of_traces = contraction->momenta.forms(batch, most_terms);
        for (std::size_t i = 0; i < batch.size(); ++i)
          for (Momenta::Form &form : of_traces[i]) {
            // A factor such as 1/(L^2 S^5) would be compensated by equally high powers in the trace, which can leave
            // the range of numbers. The first form of a trace has no factor.
            if (dimension(form.factor, all_of_frame, pool).value_or(0) < -2) continue;
            const std::size_t length = number_of_terms(form.trace);
            if (!forms.empty() && terms + length > terms_compared) {
              add_candidates(*contraction, std::exchange(forms, {}));
              terms = 0;
            }
            terms += length;
            Candidate candidate{&contraction->dressings, std::move(form), {}, {}, {}, {}};
            // The first form is the trace as it was contracted
            if (&form == &of_traces[i].front() && length > fewest_terms_for_matrices) {
              Candidate with_matrices = candidate;
              with_matrices.products = &contraction->contractions[left[i]];
              forms.push_back({left[i], std::move(candidate)});
              candidate = std::move(with_matrices);
            }
            forms.push_back({left[i], std::move(candidate)});
          }
        add_candidates(*contraction, std::move(forms));
        left = left.subspan(batch.size());
      }
    // From here on, only the tables need the traces
    for (ContractedSums &contraction : contracted) {
      contraction.contractions = {};
      if (std::ranges::find(for_tables, &contraction, &Contraction::sums) == for_tables.end()) contraction.sums = {};
    }
    std::vector<Candidate> best;
    for (Candidates &of_trace : candidates)
      best.push_back(of_trace.take_best(tolerable_error(lengths.single_precision)));

    // Tables for the traces that are shorter with one, of several the one that can be used at the most points, and then
    // the one whose coefficients take the fewest operations
    struct TableCandidate {
      std::size_t trace;
      const ContractedSums *contraction;
    };
    std::vector<TableCandidate> tables;
    for (const auto &[contraction, traces] : for_tables)
      for (const std::size_t t : traces)
        tables.push_back({t, contraction});
    std::vector<std::optional<TableForm>> table_forms(tables.size()); // none if the trace is shorter without
    parallel_for(std::ssize(tables), 1, tables.size() > 1, [&](std::int64_t i) {
      const auto &[trace, contraction] = tables[i];
      TableForm table = table_form(contraction->sums[trace], contraction->momenta, *kernel.lengths);
      // Products of matrices keep many results in memory too
      const auto entries = best[trace].products ? 0 : std::ssize(table.coefficients.roots);
      if (lengths.single_precision || table.cost() + cost_of_entry * entries < best[trace].program.cost)
        table_forms[i] = std::move(table);
    });
    for (ContractedSums &contraction : contracted)
      contraction.sums = {};
    std::vector<std::size_t> usable_tables;
    for (std::size_t i = 0; i < tables.size(); ++i)
      if (table_forms[i]) usable_tables.push_back(i);
    if (!lengths.single_precision) {
      // Near the momentum k = 0 of a line, the terms of a table cancel up to a rest of the order of k^2, which powers
      // of 1/k^2 make large again. The other forms can be written in the components of k and have no such terms.
      std::set<ScalarId> inverse_squares;
      for (const std::size_t i : usable_tables)
        for (const TableForm::Part &part : table_forms[i]->parts)
          for (const auto &[square, power] : part.powers.inverses)
            inverse_squares.insert(without_names(tables[i].contraction->dressings.inverse(square)));
      const std::vector squares(inverse_squares.begin(), inverse_squares.end());
      const auto error_of = [&](std::size_t i, RoundingErrors &points) {
        const auto &[trace, contraction] = tables[i];
        const auto values = [&](ScalarId scalar) -> const std::vector<double> & {
          return points.values(without_names(scalar));
        };
        const std::vector<Complex> exact = values_of(best[trace], points, values);
        const std::vector<Complex> from_table =
            values_of(*table_forms[i], contraction->momenta, contraction->dressings, *kernel.lengths, points, values);
        return points.difference(from_table, exact);
      };
      std::vector<std::size_t> inexact = usable_tables;
      for (const int limit : limits_of_tables) {
        if (inexact.empty()) break;
        RoundingErrors at_limit(given, squares, kernel.lengths->loop, 1. / limit, pool);
        std::erase_if(inexact, [&](std::size_t i) {
          const double error = error_of(i, at_limit);
          const bool everywhere = limit == limits_of_tables[0] && error <= tolerable_error_without_limit;
          table_forms[i]->limit = everywhere ? 0 : limit;
          return error <= tolerable_error_at_limit;
        });
      }
      std::erase_if(usable_tables, [&](std::size_t i) { return std::ranges::find(inexact, i) != inexact.end(); });
    }
    std::vector<std::optional<std::size_t>> best_table(sums.size());
    for (const std::size_t i : usable_tables) {
      std::optional<std::size_t> &b = best_table[tables[i].trace];
      const auto cost = [&](std::size_t form) {
        const int limit = table_forms[form]->limit;
        return std::pair(limit == 0 ? 0. : 1. / limit, table_forms[form]->coefficients.ins.size());
      };
      if (!b || cost(i) < cost(*b)) b = i;
    }

    // Long traces in single precision are computed for momenta divided by this length
    const std::vector<ScalarId> scaled =
        lengths.single_precision && !kernel.lengths ? all_of_frame : std::vector<ScalarId>();
    std::vector<ScalarId> squares;
    for (const ScalarId length : scaled)
      squares.push_back(pool.pow(length, Rational(2)));
    const ScalarId square_of_scale = pool.add(squares);

    std::map<std::pair<ScalarId, int>, PosIdx> positions; // in kernel.inputs
    // `power` is that of the scale to divide by
    const auto input_of = [&](ScalarId scalar, int power = 0) {
      const auto [known, added] = positions.try_emplace({scalar, power}, 0);
      if (!added) return known->second;
      scalar = without_names(scalar);
      if (power != 0) scalar = pool.mul(scalar, pool.pow(square_of_scale, Rational(-power, 2)));
      auto it = std::ranges::find(kernel.inputs, scalar);
      if (it == kernel.inputs.end()) it = kernel.inputs.insert(it, scalar);
      return known->second = static_cast<PosIdx>(it - kernel.inputs.begin());
    };
    for (const Candidate &candidate : best) {
      const Momenta::Form &form = candidate.form;
      const numtracer::GenProg &operations = candidate.program.operations;
      std::optional<Dimensions> dimensions;
      if (!scaled.empty()) dimensions = dimensions_of_long(candidate, scaled, pool);
      TraceResult &trace = kernel.traces.emplace_back();
      trace.matrix_products = candidate.products != nullptr;
      const auto input = [&](ScalarId scalar, int power) {
        return append(trace, {Operation::Kind::Input, input_of(scalar, power)});
      };
      std::vector<int> dimensions_of_sums(candidate.sums.size());
      if (dimensions)
        for (std::size_t i = 0; i < candidate.sum_symbols.size(); ++i)
          dimensions_of_sums[candidate.sum_symbols[i].sum] = dimensions->symbols[form.symbols.size() + i];
      const auto variable = [&](ScalarId scalar, std::size_t sum) { return input(scalar, dimensions_of_sums[sum]); };
      SumOperations sum_operations(candidate.sums, variable, trace);
      const auto leaf = [&](int number) {
        const auto &[kind, id, unused] = candidate.program.leaves.syms[static_cast<std::size_t>(number)];
        int power = 0;
        if (dimensions && kind == numtracer::SymKind::var) power = dimensions->symbols[static_cast<std::size_t>(id)];
        if (dimensions && kind == numtracer::SymKind::inv) power = -2;
        const std::variant<ScalarId, PowerOfSum> meaning = candidate.input(number);
        if (const auto *scalar = std::get_if<ScalarId>(&meaning)) return input(*scalar, power);
        return sum_operations(std::get<PowerOfSum>(meaning));
      };
      const std::vector<PosIdx> operation_positions = write_operations(operations.ins, leaf, trace);
      trace.real = result_position(operations.root, operation_positions);
      trace.imaginary = result_position(operations.rootIm, operation_positions);
      if (form.factor == one && (!dimensions || dimensions->form == 0)) continue;
      const PosIdx factor = input(form.factor, dimensions ? -dimensions->form : 0);
      for (std::optional<PosIdx> *part : {&trace.real, &trace.imaginary})
        if (*part) *part = append(trace, {Operation::Kind::Multiply, factor, **part});
    }

    if (std::ranges::none_of(best_table, [](const auto &b) { return b.has_value(); })) return;
    for (const std::optional<std::size_t> &b : best_table) {
      std::optional<TraceFromTable> &result = kernel.tables.emplace_back();
      if (!b) continue;
      const auto &[parts, coefficients, limit] = *table_forms[*b];
      const ContractedSums &contraction = *tables[*b].contraction;
      result.emplace();
      const auto leaf = [&](int number) {
        const int symbol = std::get<1>(coefficients.env.syms[static_cast<std::size_t>(number)]);
        return append(*result, {Operation::Kind::Input, input_of(contraction.momenta.meaning(symbol))});
      };
      const std::vector<PosIdx> operation_positions = write_operations(coefficients.ins, leaf, *result);
      auto root = coefficients.roots.begin();
      for (const auto &[factors, imaginary, powers] : parts) {
        TraceFromTable::Part &part = result->parts.emplace_back();
        part.imaginary = imaginary;
        part.degree = powers.degree;
        part.lowest = powers.lowest;
        for (const int factor : factors)
          part.factors.push_back(input_of(contraction.dressings.scalar(factor)));
        for (const auto &[square, power] : powers.inverses)
          part.inverses.push_back({input_of(contraction.dressings.inverse(square)), power});
        for (std::size_t i = 0; i < powers.coefficients.size(); ++i)
          part.coefficients.push_back(result_position(*root++, operation_positions));
      }
      if (limit == 0) continue;
      std::set<PosIdx> inverses;
      for (const TraceFromTable::Part &part : result->parts)
        for (const TraceFromTable::InverseSquare &inverse : part.inverses)
          inverses.insert(inverse.input);
      result->limited_inverses.assign(inverses.begin(), inverses.end());
      result->limit = limit;
    }
    kernel.tables.resize(kernel.traces.size());
  }
} // namespace FunKit

#else

namespace FunKit
{
  void trace_with_numtracer(std::span<const std::vector<ClosedTerm>>, const Theory &, const Frame &,
                            std::span<const std::pair<std::string, Rational>>, const LengthCandidates &, TracedKernel &)
  {
    throw InputError("The backend \"numtracer\" is not available: this program was built without NumTracer.");
  }
} // namespace FunKit

#endif
