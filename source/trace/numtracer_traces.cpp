#include "trace/numtracer_traces.hpp"

#include "exceptions.hpp"

#ifdef FUNKIT_HAS_NUMTRACER

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <list>
#include <map>
#include <numeric>
#include <optional>
#include <set>
#include <unordered_map>
#include <variant>

#include "numtracer/codegen/trace_table.hpp"

#include "../parallel.hpp"
#include "line_momenta.hpp"
#include "numtracer_momenta.hpp"
#include "rounding_errors.hpp"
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

      DressedPoly evaluate(const DressedPoly &trace) const
      {
        const numtracer::Frame &engine = momenta_.engine();
        DressedPoly sum = engine.dzero();
        for (const auto &[dressings, polynomial] : trace.terms) {
          Poly product = polynomial;
          const DressingMono left = evaluate(dressings, std::span(&product, 1));
          sum.add(left, product);
        }
        DressedPoly result = engine.dzero();
        for (auto &[dressings, polynomial] : sum.terms) {
          Poly reduced = numtracer::reduce_units(std::move(polynomial), engine.units());
          reduced = numtracer::divThroughMonomialAtoms(std::move(reduced), engine.denominators());
          result.add(dressings, numtracer::divThroughPolyAtoms(std::move(reduced), engine.denominators()));
        }
        return result;
      }

      ScalarId scalar(int dressing) const { return dressings_[static_cast<std::size_t>(dressing)].scalar; }
      ScalarId inverse(int square) const { return pool_.pow(squares_[static_cast<std::size_t>(square)], Rational(-1)); }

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

    // One term as input of NumTracer
    class Trace
    {
    public:
      Trace(const ClosedTerm &term, const Momenta &momenta, Dressings &dressings)
          : sums_(term.lorentz_dirac), momenta_(momenta), dressings_(dressings)
      {
        if (!sums_.empty()) names_ = sums_.front().momenta;
        momenta.check(names_);
        if (std::ranges::any_of(sums_, [](const TensorSum &sum) { return sum.terms.empty(); })) return;

        const std::vector<SpinorLoop> loops = spinor_loops(term);
        std::vector<std::vector<std::vector<MatrixProduct>>> matrices; // per loop, slot and term
        std::vector<std::size_t> slots(sums_.size(), 0);
        for (const SpinorLoop &loop : loops) {
          matrices.push_back(matrix_products(term, loop));
          for (const SpinorSlot &slot : loop)
            ++slots[slot.sum];
        }
        for (const TensorSum &sum : sums_) {
          std::vector<Product> &products = products_.emplace_back();
          for (const TensorTerm &summand : sum.terms)
            products.push_back(product(sum, summand));
        }

        // A sum with one slot stays a sum. One with several, such as a four-quark vertex, puts matrices at several
        // places, so each of its terms has a trace of its own.
        std::vector<std::size_t> split;
        for (std::size_t s = 0; s < sums_.size(); ++s)
          if (slots[s] > 1) split.push_back(s);
        std::vector<std::size_t> chosen(sums_.size(), 0);
        while (true) {
          Contraction &contraction = contractions_.emplace_back();
          for (std::size_t s = 0; s < sums_.size(); ++s)
            if (slots[s] == 0)
              contraction.tensors.push_back(products_[s]);
            else if (slots[s] > 1)
              contraction.tensors.push_back(std::span(products_[s]).subspan(chosen[s], 1));
          for (std::size_t l = 0; l < loops.size(); ++l) {
            if (l > 0) contraction.chain.push_back(numtracer::dtfix(numtracer::loop_sep()));
            for (std::size_t i = 0; i < loops[l].size(); ++i) {
              const std::size_t s = loops[l][i].sum;
              numtracer::DSlot slot;
              if (slots[s] > 1)
                slot.push_back(option({}, s, chosen[s], matrices[l][i][chosen[s]]));
              else
                for (std::size_t t = 0; t < products_[s].size(); ++t)
                  slot.push_back(option(products_[s][t], s, t, matrices[l][i][t]));
              contraction.chain.push_back(numtracer::dtslot(static_cast<int>(contraction.slots.size())));
              contraction.slots.push_back(std::move(slot));
            }
          }
          // The next choice of terms
          std::size_t k = 0;
          while (k < split.size() && ++chosen[split[k]] == products_[split[k]].size())
            chosen[split[k++]] = 0;
          if (k == split.size()) break;
        }
      }

      DressedPoly contract() const
      {
        const numtracer::Frame &engine = momenta_.engine();
        DressedPoly sum = engine.dzero();
        for (const Contraction &contraction : contractions_)
          for (const auto &[outer, net, tensors] : products(contraction.tensors)) {
            if (contraction.chain.empty()) { // with slots, it would be the trace of a unit matrix
              sum.add(outer, engine.contract(net, tensors));
              continue;
            }
            const DressedPoly traced = engine.trace(contraction.chain, contraction.slots, net, tensors);
            for (const auto &[inner, polynomial] : traced.terms)
              sum.add(numtracer::dressing_mono_merge(outer, inner), polynomial);
          }
        return dressings_.evaluate(sum);
      }

    private:
      // The coefficient and the tensors without Dirac indices of a term
      struct Product {
        Cx number{1, 0};
        std::vector<int> dressings;
        std::vector<LorentzFactor> tensors;
        std::vector<int> labels; // the numbers of the term's labels
      };
      struct Contraction {
        std::vector<numtracer::DChainTok> chain;
        std::vector<numtracer::DSlot> slots;
        std::vector<std::span<const Product>> tensors; // sums without a slot
      };
      // A product of tensors: of single terms in the net, and of sums given by their components
      struct TensorProduct {
        DressingMono dressings;
        LorentzNet net;
        std::vector<LorentzTensor> sums;
      };

      const std::vector<TensorSum> &sums_;
      const Momenta &momenta_;
      Dressings &dressings_;
      std::vector<std::string> names_;             // of the momenta
      std::vector<std::vector<Product>> products_; // per sum and term
      std::vector<Contraction> contractions_;
      std::vector<Label> free_labels_; // their positions are their numbers; dummies are negative
      int dummies_ = 0;

      // The components of a sum, for each combination of dressings that are no polynomials
      std::map<DressingMono, LorentzTensor> components(std::span<const Product> sum) const
      {
        std::map<DressingMono, LorentzNet> nets;
        for (const Product &term : sum)
          nets[numtracer::dressing_mono_sorted(term.dressings)].push_back({term.number, term.tensors});
        std::map<DressingMono, LorentzTensor> result;
        for (const auto &[dressings, net] : nets) {
          LorentzTensor tensor = momenta_.engine().tensor(net);
          const DressingMono left = dressings_.evaluate(dressings, tensor.entries);
          const auto [it, added] = result.try_emplace(left, std::move(tensor));
          if (added) continue;
          for (std::size_t i = 0; i < tensor.entries.size(); ++i)
            it->second.entries[i] = it->second.entries[i] + tensor.entries[i];
        }
        return result;
      }

      // The product of sums, multiplied out only where their dressings differ
      std::vector<TensorProduct> products(std::span<const std::span<const Product>> sums) const
      {
        std::vector<TensorProduct> result{{{}, {numtracer::LorentzTerm{}}, {}}}; // starts as 1
        for (const std::span<const Product> sum : sums) {
          if (sum.size() == 1) {
            const Product &term = sum.front();
            for (TensorProduct &product : result) {
              product.dressings =
                  numtracer::dressing_mono_merge(product.dressings, numtracer::dressing_mono_sorted(term.dressings));
              product.net = numtracer::mul(product.net, {{term.number, term.tensors}});
            }
            continue;
          }
          std::vector<TensorProduct> next;
          for (const auto &[dressings, tensor] : components(sum))
            for (const TensorProduct &product : result) {
              TensorProduct &more = next.emplace_back(product);
              more.dressings = numtracer::dressing_mono_merge(more.dressings, dressings);
              more.sums.push_back(tensor);
            }
          result = std::move(next);
        }
        return result;
      }

      int new_dummy() { return --dummies_; }

      numtracer::Momentum momentum(const TensorTerm &term, const Argument &argument, bool spatial) const
      {
        return momenta_(term.momenta[std::get<MomentumId>(argument).value], names_, spatial);
      }

      Product product(const TensorSum &sum, const TensorTerm &term)
      {
        Product result;
        std::tie(result.number, result.dressings) = dressings_.split(term.coefficient, names_);
        for (const Label &label : sum.free) {
          auto it = std::ranges::find(free_labels_, label);
          if (it == free_labels_.end()) it = free_labels_.insert(it, label);
          result.labels.push_back(static_cast<int>(it - free_labels_.begin()));
        }
        for (std::size_t i = 0; i < term.dummies.size(); ++i)
          result.labels.push_back(new_dummy());

        const auto add = [&](const LorentzNet &net) { result.tensors.push_back(net[0].e[0]); };
        // The only component, 0, is a contraction with the unit vector of the heat bath
        const auto index = [&](const Argument &argument) {
          if (const auto *label = std::get_if<LabelId>(&argument)) return LorentzIndex(result.labels[*label]);
          const LorentzIndex dummy(new_dummy());
          add(numtracer::vec(dummy, momenta_.heat_bath()));
          return dummy;
        };
        for (const TensorFactor &factor : term.factors) {
          if (is_dirac_matrix(factor)) continue;
          const std::string &name = factor.head->name;
          const Arguments &a = factor.arguments;
          if (name == "delta") {
            add(numtracer::metric(index(a[0]), index(a[1])));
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

      // Term t of sum s as part of a chain of matrices, with what is in front
      numtracer::DSlotOpt option(const Product &front, std::size_t s, std::size_t t,
                                 const MatrixProduct &matrices) const
      {
        const TensorTerm &term = sums_[s].terms[t];
        const std::vector<int> &labels = products_[s][t].labels;
        numtracer::DSlotOpt result{front.number, front.dressings, {}, front.tensors};
        if (matrices.negative) result.coeff = result.coeff * Cx{-1, 0};
        const auto label = [&](const Argument &argument) -> std::optional<LorentzIndex> {
          if (const auto *id = std::get_if<LabelId>(&argument)) return LorentzIndex(labels[*id]);
          return std::nullopt; // the component 0
        };
        const numtracer::Momentum heat_bath = momenta_.heat_bath();
        for (const PosIdx position : matrices.factors) {
          const TensorFactor &factor = term.factors[position];
          const std::string &name = factor.head->name;
          const Arguments &a = factor.arguments;
          if (name == "gamma") {
            const auto mu = label(a[0]);
            result.toks.push_back(mu ? numtracer::gamma(*mu) : numtracer::slash(heat_bath));
          } else if (name == "gamma5") {
            result.toks.push_back(numtracer::gamma5());
          } else if (name == "slash" || name == "slashs") {
            result.toks.push_back(numtracer::slash(momentum(term, a[0], name == "slashs")));
          } else if (name == "sigma") {
            const auto mu = label(a[0]), nu = label(a[1]);
            result.coeff = result.coeff * Cx{0, 0.5};
            result.toks.push_back(mu && nu ? numtracer::comm(*mu, *nu)
                                  : mu     ? numtracer::comm(*mu, heat_bath)
                                  : nu     ? numtracer::comm(heat_bath, *nu)
                                           : numtracer::comm(heat_bath, heat_bath));
          } else {
            loud_throw("The backend \"numtracer\" does not know the matrix '" + name + "'.");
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
        std::vector<Trace> traces;
        for (const Summand &summand : summands)
          traces.emplace_back(summand.product, momenta, dressings);
        dressings.add_denominators();
        std::vector<DressedPoly> contracted(traces.size());
        parallel_for(static_cast<std::int64_t>(traces.size()), 1, traces.size() > 1,
                     [&](std::int64_t i) { contracted[i] = traces[i].contract(); });
        sums.assign(number_of_sums, std::as_const(momenta).engine().dzero());
        for (std::size_t i = 0; i < contracted.size(); ++i)
          for (const auto &[dressing, polynomial] : contracted[i].terms)
            sums[summands[i].sum].add(dressing, polynomial * summands[i].factor);
      }
      ContractedSums(const ContractedSums &) = delete; // dressings refers to momenta
      ContractedSums &operator=(const ContractedSums &) = delete;

      Momenta momenta;
      Dressings dressings;
      std::vector<DressedPoly> sums;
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
      result.cost =
          (has_factor ? 1 : 0) + std::ranges::count_if(result.operations.ins, [](const numtracer::RInstr &instruction) {
            return instruction.op == numtracer::RADD || instruction.op == numtracer::RMUL;
          });
      return result;
    }

    // One of the ways to compute a trace
    struct Candidate {
      const Dressings *dressings;
      Momenta::Form form;
      Program program;

      // What a leaf of the program stands for
      ScalarId input(int leaf) const
      {
        const auto &[kind, id, unused] = program.leaves.syms[static_cast<std::size_t>(leaf)];
        if (kind == numtracer::SymKind::var) return form.symbols[static_cast<std::size_t>(id)];
        if (kind == numtracer::SymKind::inv) return dressings->inverse(id);
        if (kind == numtracer::SymKind::dress) return dressings->scalar(id);
        loud_throw("NumTracer returned an unknown kind of input.");
      }
    };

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
      // The one with the fewest operations, among those without avoidable rounding errors
      const Candidate &best(double tolerable_error) const
      {
        double smallest_error = std::numeric_limits<double>::infinity();
        for (const Candidate &candidate : candidates_)
          smallest_error = std::min(smallest_error, candidate.program.rounding_error);
        const Candidate *result = nullptr;
        for (const Candidate &candidate : candidates_)
          if (!(candidate.program.rounding_error > std::max(tolerable_error, 3 * smallest_error)) &&
              (!result || candidate.program.cost < result->program.cost))
            result = &candidate;
        return *result;
      }

    private:
      std::vector<Candidate> candidates_;
    };

    // Writes the operations of NumTracer to a trace or the coefficients of a table. `input` gives the position of a
    // leaf in TracedKernel::inputs.
    template <class Result, class Input>
    void write_operations(const std::vector<numtracer::RInstr> &instructions, const Input &input, Result &result)
    {
      const auto operand = [](int position) { return static_cast<PosIdx>(position); };
      for (const numtracer::RInstr &instruction : instructions) {
        const PosIdx a = operand(instruction.a), b = operand(instruction.b);
        switch (instruction.op) {
        case numtracer::RCONST:
          result.operations.push_back({Operation::Kind::Constant, static_cast<PosIdx>(result.constants.size())});
          result.constants.push_back(instruction.value);
          break;
        case numtracer::RVAR:
          result.operations.push_back({Operation::Kind::Input, input(instruction.a)});
          break;
        case numtracer::RADD:
          result.operations.push_back({Operation::Kind::Add, a, b});
          break;
        case numtracer::RMUL:
          result.operations.push_back({Operation::Kind::Multiply, a, b});
          break;
        case numtracer::RNEG:
          result.operations.push_back({Operation::Kind::Negate, a});
          break;
        default:
          loud_throw("NumTracer returned an unknown operation.");
        }
      }
    }

    // The position of a result of NumTracer, where a negative one stands for 0
    std::optional<PosIdx> result_position(int root)
    {
      return root < 0 ? std::nullopt : std::optional(static_cast<PosIdx>(root));
    }

    // A trace in powers of the lengths
    struct TableForm {
      struct Part {
        DressingMono dressings;
        bool imaginary;
        Momenta::PowersOfLengths powers;
      };
      std::vector<Part> parts;
      numtracer::TableFillProg coefficients; // of all parts in order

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
      for (const auto &[dressings, polynomial] : trace.terms)
        for (const bool imaginary : {false, true}) {
          Poly part = polynomial;
          for (auto &[monomial, coefficient] : part.terms)
            coefficient = Cx{imaginary ? coefficient.im : coefficient.re, 0};
          std::erase_if(part.terms, [](const auto &term) { return term.second.re == 0; });
          for (Momenta::PowersOfLengths &powers : momenta.powers_of_lengths(part, lengths)) {
            tables.emplace_back().coeff = powers.coefficients;
            result.parts.push_back({dressings, imaginary, std::move(powers)});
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
      std::vector<const std::vector<double> *> inputs;
      for (int leaf = 0; leaf < std::ssize(trace.program.leaves.syms); ++leaf)
        inputs.push_back(&values(trace.input(leaf)));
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
    std::optional<Dimensions> dimensions_of_long(const Momenta::Form &form, std::span<const ScalarId> lengths,
                                                 const ScalarPool &pool)
    {
      constexpr int high = 8; // 10^4 to this power is still far from the largest number in single precision, 3 10^38
      Dimensions result{{}, 0};
      std::vector<bool> known;
      for (const ScalarId symbol : form.symbols) {
        const std::optional<Rational> own = dimension(symbol, lengths, pool);
        known.push_back(own && own->is_integer());
        result.symbols.push_back(known.back() ? static_cast<int>(own->num()) : 0);
      }
      std::optional<int> of_all;
      int highest = 0;
      for (const auto &[dressings, polynomial] : form.trace.terms)
        for (const auto &[monomial, coefficient] : polynomial.terms) {
          int power = 0;
          for (std::size_t x = 0; x < form.symbols.size(); ++x) {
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
    double tolerable_error(bool single_precision) { return single_precision ? 3e-5 : 1e-2; }

    // A table may lose this much where the momentum of a line is small, as at the second kind of points of
    // RoundingErrors. This is 10^-6 of the volume that is integrated over. In double precision.
    constexpr double tolerable_error_of_table = 1e-6;

    // The forms of traces with this many terms together are compared at the same time. They need about 1 kB per term
    constexpr std::size_t terms_in_batch = 300'000;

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
    const auto without_names = [&](ScalarId scalar) {
      if (const auto it = meaning.find(scalar); it != meaning.end()) scalar = it->second;
      return all_lines.empty() ? scalar : without_lines(scalar, all_lines, momenta, pool);
    };

    // Writing the operations is the slow part. The forms of all traces would need too much memory together.
    const ScalarId one = pool.number(1);
    std::vector<Candidates> candidates(sums.size());
    const std::vector<ScalarId> all_of_frame = all_lengths(given, pool);
    RoundingErrors rounding_errors(given, pool);
    const auto add_candidates = [&](const ContractedSums &contraction, std::span<const std::size_t> traces) {
      std::vector<DressedPoly> own;
      for (const std::size_t trace : traces)
        own.push_back(contraction.sums[trace]);
      std::vector<std::pair<std::size_t, Candidate>> forms;
      std::vector<std::vector<Momenta::Form>> of_traces = contraction.momenta.forms(own);
      for (std::size_t i = 0; i < traces.size(); ++i)
        for (Momenta::Form &form : of_traces[i]) {
          // A factor such as 1/(L^2 S^5) would be compensated by equally high powers in the trace, which can leave the
          // range of numbers. The first form of a trace has no factor.
          if (dimension(form.factor, all_of_frame, pool).value_or(0) < -2) continue;
          forms.push_back({traces[i], {&contraction.dressings, std::move(form), {}}});
        }
      const auto for_each_form = [&](const auto &f) {
        parallel_for(std::ssize(forms), 1, forms.size() > 1, [&](std::int64_t i) {
          f(forms[static_cast<std::size_t>(i)].second, static_cast<std::size_t>(i));
        });
      };
      for_each_form([&](Candidate &candidate, std::size_t) {
        candidate.program = program(candidate.form, candidate.form.factor != one);
      });
      std::vector<std::vector<const std::vector<double> *>> inputs(forms.size());
      for (std::size_t i = 0; i < forms.size(); ++i) {
        const Candidate &candidate = forms[i].second;
        for (int leaf = 0; leaf < std::ssize(candidate.program.leaves.syms); ++leaf)
          inputs[i].push_back(&rounding_errors.values(without_names(candidate.input(leaf))));
      }
      for_each_form([&](Candidate &candidate, std::size_t i) {
        candidate.program.rounding_error = rounding_errors.of(candidate.program.operations, inputs[i]);
      });
      for (auto &[trace, candidate] : forms)
        candidates[trace].add(std::move(candidate));
    };
    for (const auto &[contraction, traces] : for_traces)
      for (std::span<const std::size_t> left = traces; !left.empty();) {
        std::size_t batch = 0;
        for (std::size_t terms = 0; batch < left.size() && terms < terms_in_batch; ++batch)
          for (const auto &[dressings, polynomial] : contraction->sums[left[batch]].terms)
            terms += polynomial.terms.size();
        add_candidates(*contraction, left.first(batch));
        left = left.subspan(batch);
      }
    std::vector<const Candidate *> best;
    for (const Candidates &of_trace : candidates)
      best.push_back(&of_trace.best(tolerable_error(lengths.single_precision)));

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
    for (const Candidate *candidate : best) {
      const Momenta::Form &form = candidate->form;
      const numtracer::GenProg &operations = candidate->program.operations;
      std::optional<Dimensions> dimensions;
      if (!scaled.empty()) dimensions = dimensions_of_long(form, scaled, pool);
      const auto input = [&](int leaf) {
        const auto &[kind, id, unused] = candidate->program.leaves.syms[static_cast<std::size_t>(leaf)];
        int power = 0;
        if (dimensions && kind == numtracer::SymKind::var) power = dimensions->symbols[static_cast<std::size_t>(id)];
        if (dimensions && kind == numtracer::SymKind::inv) power = -2;
        return input_of(candidate->input(leaf), power);
      };
      TraceResult &trace = kernel.traces.emplace_back();
      write_operations(operations.ins, input, trace);
      trace.real = result_position(operations.root);
      trace.imaginary = result_position(operations.rootIm);
      if (form.factor == one && (!dimensions || dimensions->form == 0)) continue;
      const auto factor = static_cast<PosIdx>(trace.operations.size());
      trace.operations.push_back({Operation::Kind::Input, input_of(form.factor, dimensions ? -dimensions->form : 0)});
      for (std::optional<PosIdx> *part : {&trace.real, &trace.imaginary})
        if (*part) {
          trace.operations.push_back({Operation::Kind::Multiply, factor, **part});
          *part = static_cast<PosIdx>(trace.operations.size() - 1);
        }
    }

    // Tables for the traces that are shorter with one, of several the one whose coefficients take the fewest operations
    struct TableCandidate {
      std::size_t trace;
      const ContractedSums *contraction;
    };
    std::vector<TableCandidate> tables;
    for (const auto &[contraction, traces] : for_tables)
      for (const std::size_t t : traces)
        tables.push_back({t, contraction});
    std::vector<TableForm> table_forms(tables.size());
    parallel_for(std::ssize(tables), 1, tables.size() > 1, [&](std::int64_t i) {
      const auto &[trace, contraction] = tables[i];
      table_forms[i] = table_form(contraction->sums[trace], contraction->momenta, *kernel.lengths);
    });
    std::vector<std::size_t> usable_tables(tables.size());
    std::iota(usable_tables.begin(), usable_tables.end(), std::size_t(0));
    if (!lengths.single_precision) {
      std::erase_if(usable_tables, [&](std::size_t i) {
        const auto cost = table_forms[i].cost() + cost_of_entry * std::ssize(table_forms[i].coefficients.roots);
        return cost >= best[tables[i].trace]->program.cost;
      });
      // Near the momentum k = 0 of a line, the terms of a table cancel up to a rest of the order of k^2, which powers
      // of 1/k^2 make large again. The other forms can be written in the components of k and have no such terms.
      std::set<ScalarId> inverse_squares;
      for (const std::size_t i : usable_tables)
        for (const TableForm::Part &part : table_forms[i].parts)
          for (const auto &[square, power] : part.powers.inverses)
            inverse_squares.insert(without_names(tables[i].contraction->dressings.inverse(square)));
      RoundingErrors small_momenta(given, std::vector(inverse_squares.begin(), inverse_squares.end()),
                                   kernel.lengths->loop, pool);
      const auto values = [&](ScalarId scalar) -> const std::vector<double> & {
        return small_momenta.values(without_names(scalar));
      };
      std::erase_if(usable_tables, [&](std::size_t i) {
        const auto &[trace, contraction] = tables[i];
        const std::vector<Complex> exact = values_of(*best[trace], small_momenta, values);
        const std::vector<Complex> from_table = values_of(table_forms[i], contraction->momenta, contraction->dressings,
                                                          *kernel.lengths, small_momenta, values);
        return small_momenta.difference(from_table, exact) > tolerable_error_of_table;
      });
    }
    std::vector<std::optional<std::size_t>> best_table(sums.size());
    for (const std::size_t i : usable_tables) {
      std::optional<std::size_t> &b = best_table[tables[i].trace];
      if (!b || table_forms[i].coefficients.ins.size() < table_forms[*b].coefficients.ins.size()) b = i;
    }
    if (std::ranges::none_of(best_table, [](const auto &b) { return b.has_value(); })) return;
    for (const std::optional<std::size_t> &b : best_table) {
      std::optional<TraceFromTable> &result = kernel.tables.emplace_back();
      if (!b) continue;
      const auto &[parts, coefficients] = table_forms[*b];
      const ContractedSums &contraction = *tables[*b].contraction;
      result.emplace();
      const auto input = [&](int leaf) {
        const int symbol = std::get<1>(coefficients.env.syms[static_cast<std::size_t>(leaf)]);
        return input_of(contraction.momenta.meaning(symbol));
      };
      write_operations(coefficients.ins, input, *result);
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
          part.coefficients.push_back(result_position(*root++));
      }
    }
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
