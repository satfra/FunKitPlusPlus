#include "trace/trace_kernel.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <iterator>
#include <map>
#include <numeric>
#include <optional>
#include <set>
#include <unordered_map>
#include <utility>

#include "../expanded_terms.hpp"
#include "../text.hpp"
#include "exceptions.hpp"
#include "tensor/instantiate.hpp"
#include "tensor/momentum.hpp"
#include "theory/theory.hpp"
#include "trace/cancel_powers.hpp"
#include "trace/close_diagram.hpp"
#include "trace/combine_terms.hpp"
#include "trace/form_traces.hpp"
#include "trace/group_factors.hpp"
#include "trace/merge_traces.hpp"
#include "trace/numtracer_group_factors.hpp"
#include "trace/numtracer_traces.hpp"
#include "trace/projection.hpp"
#include "trace/propagators.hpp"
#include "trace/scalar_value.hpp"
#include "trace/simplify_terms.hpp"
#include "trace/trace_table.hpp"

namespace FunKit
{
  namespace
  {
    void check_frame(const EquationResult &result, const Frame &frame, const std::string &where)
    {
      for (const InsertedDiagram &diagram : result.diagrams)
        for (const std::string &momentum : diagram.routed.space.names)
          if (!frame.find(momentum))
            throw InputError(
                where + "the frame '" + frame.name + "' has no momentum '" + momentum +
                "', which the diagrams have (it has: " + join(frame.momenta, ", ", &Frame::Entry::momentum) + ").");
    }

    // Gives a value to each function in a scalar that is not built in
    void add_functions(ScalarId scalar, const ScalarPool &pool, const SymbolTable &symbols, EvaluationPoint &point)
    {
      const ScalarNode node = pool.node(scalar);
      if (node.kind == ScalarKind::Call)
        if (const Head *head = symbols.find_head(pool.name(node)); head && !head->builtin)
          point.functions.try_emplace(pool.name(node), [](std::span<const double> x) {
            double value = 1.3;
            for (const double argument : x)
              value += 1 / (2.1 + argument * argument);
            return value;
          });
      for (const ScalarId argument : node.args)
        add_functions(argument, pool, symbols, point);
    }

    // Some point of the frame: fixed numbers without a relation for the variables and the symbols without a value
    EvaluationPoint some_point(const KernelSpec &kernel, const EquationSpec &equation, const Theory &theory,
                               const ScalarPool &pool)
    {
      EvaluationPoint point;
      double next = std::sqrt(3) / 5; // all variables within (0, 1), as cosines need
      const auto number = [&] { return next = std::fmod(next + std::sqrt(5) / 3, 0.8) + 0.1; };
      for (const std::string &symbol : theory.symbols.user_values())
        point.symbols[symbol] = 3 + number();
      for (const std::string &variable : kernel.frame.variables())
        point.symbols[variable] = number();
      for (const auto &[symbol, value] : kernel.values)
        point.symbols[symbol] = static_cast<double>(value.num()) / static_cast<double>(value.den());
      for (const std::string &momentum : equation.context.momenta) {
        const Frame::Entry &entry = *kernel.frame.find(momentum);
        for (const ScalarId component : entry.components)
          add_functions(component, pool, theory.symbols, point);
        ScalarEvaluator value(pool, point);
        std::vector<double> components;
        for (const ScalarId component : entry.components)
          components.push_back(value(component).real());
        point.momenta.emplace(momentum, std::move(components));
      }
      return point;
    }

    // Whether a matrix has an inverse, by elimination with rows and columns scaled to a largest entry of 1
    bool is_regular(std::vector<std::vector<std::complex<double>>> matrix)
    {
      const std::size_t n = matrix.size();
      for (const bool columns : {false, true})
        for (std::size_t i = 0; i < n; ++i) {
          const auto entry = [&](std::size_t j) -> std::complex<double> & {
            return columns ? matrix[j][i] : matrix[i][j];
          };
          double largest = 0;
          for (std::size_t j = 0; j < n; ++j)
            largest = std::max(largest, std::abs(entry(j)));
          if (largest == 0) return false;
          for (std::size_t j = 0; j < n; ++j)
            entry(j) /= largest;
        }
      for (std::size_t c = 0; c < n; ++c) {
        std::size_t row = c, column = c;
        for (std::size_t i = c; i < n; ++i)
          for (std::size_t j = c; j < n; ++j)
            if (std::abs(matrix[i][j]) > std::abs(matrix[row][column])) row = i, column = j;
        if (std::abs(matrix[row][column]) < 1e-10) return false;
        std::swap(matrix[c], matrix[row]);
        for (std::vector<std::complex<double>> &line : matrix)
          std::swap(line[c], line[column]);
        for (std::size_t i = c + 1; i < n; ++i) {
          const std::complex<double> factor = matrix[i][c] / matrix[c][c];
          for (std::size_t j = c; j < n; ++j)
            matrix[i][j] -= factor * matrix[c][j];
        }
      }
      return true;
    }

    // Elements that are independent in general can be dependent at special momenta, such as a symmetric point
    void check_elements(const ScalarMatrix &gram, const ContractSpec &contract, const EvaluationPoint &point,
                        const std::string &frame, const ScalarPool &pool, const std::string &where)
    {
      ScalarEvaluator value(pool, point);
      const auto regular = [&](const std::vector<std::size_t> &elements) {
        std::vector<std::vector<std::complex<double>>> matrix;
        for (const std::size_t i : elements) {
          matrix.emplace_back();
          for (const std::size_t j : elements)
            matrix.back().push_back(value(gram[i][j]));
        }
        return is_regular(std::move(matrix));
      };
      std::vector<std::size_t> elements;
      for (std::size_t i = 0; i < gram.size(); ++i)
        elements.push_back(i);
      if (regular(elements)) return;

      // Try to keep what the kernel computes, then the others in their order
      std::ranges::stable_partition(elements, [&](std::size_t i) {
        return std::ranges::find(contract.elements, contract.keep[i]) != contract.elements.end();
      });
      std::vector<std::size_t> independent;
      for (const std::size_t i : elements) {
        independent.push_back(i);
        if (!regular(independent)) independent.pop_back();
      }
      const auto numbers = [&](const std::vector<std::size_t> &positions) {
        return join(positions, ", ", [&](std::size_t i) { return std::to_string(contract.keep[i] + 1); });
      };
      std::vector<std::size_t> lost; // wanted, but not independent of the others
      for (const std::size_t i : elements)
        if (std::ranges::find(contract.elements, contract.keep[i]) != contract.elements.end() &&
            std::ranges::find(independent, i) == independent.end())
          lost.push_back(i);
      std::ranges::sort(independent);
      throw InputError(where + "the elements that the contraction '" + contract.name + "' keeps of the basis '" +
                       contract.basis->name + "' are linearly dependent at the momenta of the frame '" + frame + "'. " +
                       (lost.empty() ? "Independent are, for example, keep = [" + numbers(independent) + "]."
                                     : "There is no projector onto the wanted elements " + numbers(lost) +
                                           " there: they vanish or depend on the others."));
    }

    // What a kernel puts in: numbers for symbols, and the relations between momenta that hold in its frame. With
    // p3 = -p1 - p2, the tensors are simpler: a line with p1 + p2 + p3 - l1 has the momentum of the one with l1.
    class KernelValues
    {
    public:
      KernelValues(const KernelSpec &kernel, ScalarPool &pool, const std::string &where)
          : frame_(kernel.frame), pool_(pool), in_frame_(where + "in the frame '" + kernel.frame.name + "': ")
      {
        for (const auto &[symbol, value] : kernel.values)
          values_.emplace(pool.symbol(symbol), pool.number(value));
      }

      // Puts them into a scalar without momenta
      ScalarId operator()(ScalarId scalar) const { return substitute(scalar, values_, pool_); }

      // Puts them into a scalar with these momenta
      ScalarId operator()(ScalarId scalar, const std::vector<std::string> &names) const
      {
        if (const auto momenta = relations(names))
          scalar = prefixed(in_frame_, [&] { return replace_momenta(scalar, names, *momenta, names, pool_); });
        return (*this)(scalar);
      }

      // Puts them into terms with these momenta, and removes what becomes 0
      void operator()(std::vector<ClosedTerm> &terms, const std::vector<std::string> &names) const
      {
        const auto momenta = relations(names);
        const ScalarId zero = pool_.number(0);
        for (ClosedTerm &term : terms) {
          if (momenta)
            prefixed(in_frame_, [&] {
              term.coefficient = replace_momenta(term.coefficient, names, *momenta, names, pool_);
              for (TensorSum &sum : term.lorentz_dirac)
                sum = replace_momenta(sum, *momenta, names, pool_);
            });
          term.coefficient = (*this)(term.coefficient);
          for (TensorSum &sum : term.lorentz_dirac) {
            for (TensorTerm &summand : sum.terms)
              summand.coefficient = (*this)(summand.coefficient);
            std::erase_if(sum.terms, [&](const TensorTerm &summand) { return summand.coefficient == zero; });
          }
        }
        std::erase_if(terms, [&](const ClosedTerm &term) {
          return term.coefficient == zero ||
                 std::ranges::any_of(term.lorentz_dirac, [](const TensorSum &sum) { return sum.terms.empty(); });
        });
      }

      // A matrix of the external momenta in the variables of the frame, if their products are powers of these, as at a
      // symmetric point. Then it is easier to invert. Otherwise, such as with angles, it stays as it is.
      ScalarMatrix in_variables(const ScalarMatrix &matrix, const std::vector<std::string> &names) const
      {
        std::unordered_map<ScalarId, ScalarId> products;
        std::vector<ScalarId> parts;
        for (const std::vector<ScalarId> &row : matrix)
          parts.insert(parts.end(), row.begin(), row.end());
        while (!parts.empty()) {
          const ScalarId part = parts.back();
          parts.pop_back();
          if (products.contains(part)) continue;
          const std::optional<ScalarId> product = product_of_momenta(part, names);
          if (product && !is_product_of_powers(*product)) return matrix;
          products.emplace(part, product.value_or(part));
          if (!product) std::ranges::copy(pool_.node(part).args, std::back_inserter(parts));
        }
        std::erase_if(products, [](const auto &product) { return product.first == product.second; });
        ScalarMatrix result = matrix;
        for (std::vector<ScalarId> &row : result)
          for (ScalarId &entry : row)
            entry = (*this)(prefixed(in_frame_, [&] { return substitute(entry, products, pool_); }));
        return result;
      }

    private:
      const Frame &frame_;
      ScalarPool &pool_;
      std::string in_frame_; // where an error is
      std::unordered_map<ScalarId, ScalarId> values_;

      // The momenta as combinations of independent ones, none if they are all independent
      std::optional<std::vector<Momentum>> relations(const std::vector<std::string> &names) const
      {
        std::vector<Momentum> momenta = frame_.combinations(names, pool_);
        for (std::size_t i = 0; i < names.size(); ++i)
          if (momenta[i].coefficients[i] != 1) return momenta;
        return std::nullopt;
      }

      // The value of sp[p, q], sps[p, q] or vec[p, 0] in the frame, multiplied out; none for other scalars
      std::optional<ScalarId> product_of_momenta(ScalarId scalar, const std::vector<std::string> &names) const
      {
        const ScalarNode node = pool_.node(scalar);
        if (node.kind != ScalarKind::Call) return std::nullopt;
        const std::string head = pool_.name(node);
        const bool component = head == "vec";
        if (!component && std::ranges::find(scalar_product_heads, head) == scalar_product_heads.end())
          return std::nullopt;
        const ScalarId a = node.args[0], b = node.args[1];
        const std::vector<ScalarId> p = components(momentum_from(pool_, a, names), names);
        std::vector<ScalarId> terms;
        if (component)
          add_terms((*this)(p[0]), pool_, terms);
        else {
          const std::vector<ScalarId> q = components(momentum_from(pool_, b, names), names);
          for (std::size_t mu = head == "sps" ? 1 : 0; mu < p.size(); ++mu)
            add_terms((*this)(pool_.mul(p[mu], q[mu])), pool_, terms);
        }
        return pool_.add(terms);
      }

      std::vector<ScalarId> components(const Momentum &momentum, const std::vector<std::string> &names) const
      {
        std::vector<std::vector<ScalarId>> terms(frame_.momenta.front().components.size());
        for (std::size_t i = 0; i < names.size(); ++i)
          for (std::size_t mu = 0; mu < terms.size(); ++mu)
            terms[mu].push_back(
                pool_.mul(pool_.number(momentum.coefficients[i]), frame_.find(names[i])->components[mu]));
        std::vector<ScalarId> sums;
        for (const std::vector<ScalarId> &component : terms)
          sums.push_back(pool_.add(component));
        return sums;
      }

      bool is_product_of_powers(ScalarId scalar) const
      {
        const auto is_base = [&](ScalarId x) {
          const ScalarKind kind = pool_.node(x).kind;
          return kind == ScalarKind::Number || kind == ScalarKind::Symbol;
        };
        const ScalarNode node = pool_.node(scalar);
        return is_base(scalar) || (node.kind == ScalarKind::Mul && std::ranges::all_of(node.args, is_base));
      }
    };

    // The contractions of a kernel, written as products of tensors to contract the diagrams with. Projectors are linear
    // combinations of tensors, with coefficients that are only needed after the traces.
    class Contractions
    {
    public:
      // An element of a contraction with a basis, and one of the tensors it is a combination of
      struct ElementTensor {
        ContractElement element;
        PosIdx tensor; // in contraction_tensors()
      };

      // A part of an output: a coefficient, those of these tensors, and the position in products()
      struct Part {
        ScalarId coefficient;
        std::vector<ElementTensor> tensors;
        PosIdx product;
      };

      struct Matrices {
        ScalarMatrix gram;         // empty if not needed
        ScalarMatrix coefficients; // see projector_coefficients(); empty for a vertex
      };

      Contractions(const Setup &setup, EquationResult &result, const KernelSpec &kernel, const KernelValues &values,
                   const EvaluationPoint &point, const FormRunner &form, const std::string &where)
          : setup_(setup), result_(result), kernel_(kernel), values_(values), point_(point), form_(form), where_(where)
      {
      }

      std::vector<Part> parts(const ContractElement &element)
      {
        return parts(result_.pool.number(1), std::vector{element}, std::nullopt);
      }

      // The parts of an expr contraction, without its prefactor
      std::vector<Part> parts(const ContractSpec &expr)
      {
        ScalarPool &pool = result_.pool;
        std::vector<Part> result;
        for (const ExprSummand &summand : expr.summands) {
          ScalarId coefficient = pool.number(1);
          std::optional<TensorSum> tensor = summand.tensor;
          // Take out the coefficient, so that expressions such as proj[2] - c proj[1] need no traces of their own
          if (!summand.elements.empty()) {
            if (std::ranges::all_of(tensor->terms, [](const TensorTerm &term) { return term.factors.empty(); })) {
              std::vector<ScalarId> coefficients;
              for (const TensorTerm &term : tensor->terms)
                coefficients.push_back(term.coefficient);
              coefficient = pool.add(coefficients);
              tensor.reset();
            } else if (tensor->terms.size() == 1)
              std::swap(coefficient, tensor->terms.front().coefficient);
          }
          std::ranges::move(parts(coefficient, summand.elements, std::move(tensor)), std::back_inserter(result));
        }
        return result;
      }

      // The distinct products of the parts so far
      const std::vector<std::vector<TensorSum>> &products() const { return products_; }

      // The coefficient of a part, with those of its projectors and the prefactors of their contractions
      ScalarId coefficient(const Part &part)
      {
        ScalarPool &pool = result_.pool;
        ScalarId result = part.coefficient;
        for (const auto &[element, tensor] : part.tensors) {
          const ContractSpec &contract = result_.spec->contracts[element.contraction];
          const ScalarMatrix &rows = matrices(element.contraction).coefficients;
          const auto row = std::ranges::find(contract.elements, element.element) - contract.elements.begin();
          result = pool.mul(result, rows.empty()
                                        ? contract.prefactor
                                        : pool.mul(contract.prefactor, rows[static_cast<std::size_t>(row)][tensor]));
        }
        return result;
      }

      // Throws an InputError if there are no projectors
      const Matrices &matrices(PosIdx contraction)
      {
        const auto [it, added] = matrices_.try_emplace(contraction);
        if (added) {
          const ContractSpec &contract = result_.spec->contracts[contraction];
          const bool projector = contract.kind == ContractSpec::Kind::Projector;
          Matrices &matrices = it->second;
          if (projector || contract.gram) matrices.gram = gram_matrix(setup_, result_, contraction, form_);
          if (projector) {
            check_elements(matrices.gram, contract, point_, kernel_.frame.name, result_.pool, where_);
            // With FORM, the scalars are in the momenta of the diagrams
            const ScalarMatrix gram = kernel_.backend == TraceBackend::NumTracer
                                          ? values_.in_variables(matrices.gram, result_.spec->context.momenta)
                                          : matrices.gram;
            matrices.coefficients = projector_coefficients(result_, contraction, gram, form_);
          }
        }
        return it->second;
      }

    private:
      const Setup &setup_;
      EquationResult &result_;
      const KernelSpec &kernel_;
      const KernelValues &values_;
      const EvaluationPoint &point_;
      const FormRunner &form_;
      const std::string &where_;
      std::map<PosIdx, std::vector<TensorSum>> tensors_; // per contraction with a basis
      std::map<PosIdx, Matrices> matrices_;
      std::vector<std::vector<TensorSum>> products_;
      std::map<std::string, PosIdx> positions_; // of the products

      // The product of elements and another tensor, multiplied out
      std::vector<Part> parts(ScalarId coefficient, const std::vector<ContractElement> &elements,
                              const std::optional<TensorSum> &other)
      {
        std::vector<Part> result{{coefficient, {}, 0}};
        for (const ContractElement &element : elements) {
          std::vector<Part> longer;
          for (const Part &part : result)
            for (const PosIdx tensor : tensors_of(element)) {
              longer.push_back(part);
              longer.back().tensors.push_back({element, tensor});
            }
          result = std::move(longer);
        }
        for (Part &part : result)
          part.product = product(part.tensors, other);
        return result;
      }

      // The tensors that an element is a combination of
      std::vector<PosIdx> tensors_of(const ContractElement &element) const
      {
        const ContractSpec &contract = result_.spec->contracts[element.contraction];
        if (contract.kind == ContractSpec::Kind::Vertex)
          return {
              static_cast<PosIdx>(std::ranges::find(contract.elements, element.element) - contract.elements.begin())};
        std::vector<PosIdx> all(contract.keep.size());
        std::iota(all.begin(), all.end(), PosIdx(0));
        return all;
      }

      PosIdx product(const std::vector<ElementTensor> &tensors, const std::optional<TensorSum> &other)
      {
        std::string key;
        std::vector<TensorSum> factors;
        for (const auto &[element, tensor] : tensors) {
          key += std::to_string(element.contraction) + "," + std::to_string(tensor) + ";";
          auto it = tensors_.find(element.contraction);
          if (it == tensors_.end()) {
            check_momenta(result_.spec->contracts[element.contraction]);
            it = tensors_.emplace(element.contraction, contraction_tensors(setup_, result_, element.contraction)).first;
          }
          factors.push_back(it->second[tensor]);
        }
        if (other) {
          key += to_text(*other, result_.pool, *setup_.theory);
          factors.push_back(*other);
        }
        const auto [it, added] = positions_.emplace(std::move(key), static_cast<PosIdx>(products_.size()));
        if (added) products_.push_back(std::move(factors));
        return it->second;
      }

      // A basis on some of the legs may have momentum conservation, which these legs then need in the frame
      void check_momenta(const ContractSpec &contract) const
      {
        const EquationSpec &equation = *result_.spec;
        if (!equation.leaves_legs_open(contract) || !contract.basis->dependent_momentum) return;
        std::vector<double> sum;
        double largest = 0;
        for (const PosIdx leg : contract.legs) {
          const Momentum &momentum = equation.legs[leg].momentum;
          for (std::size_t i = 0; i < momentum.coefficients.size(); ++i) {
            const Rational &c = momentum.coefficients[i];
            const std::vector<double> &p = point_.momenta.at(equation.context.momenta[i]);
            sum.resize(p.size());
            for (std::size_t mu = 0; mu < p.size(); ++mu) {
              sum[mu] += static_cast<double>(c.num()) / static_cast<double>(c.den()) * p[mu];
              largest = std::max(largest, std::abs(p[mu]));
            }
          }
        }
        if (std::ranges::any_of(sum, [&](double x) { return std::abs(x) > 1e-10 * largest; }))
          throw InputError(where_ + "the momenta of the legs of the contraction '" + contract.name +
                           "' must add up to zero for the basis '" + contract.basis->name +
                           "', but they do not in the frame '" + kernel_.frame.name + "'.");
      }
    };

    // A sum of traces, with several coefficients for one trace
    class Sum
    {
    public:
      void add(ScalarId factor, const std::vector<KernelOutput::Term> &terms, ScalarPool &pool, bool real_part = false)
      {
        for (const KernelOutput::Term &term : terms)
          parts_[{term.trace, real_part}].push_back(pool.mul(factor, term.coefficient));
      }

      std::vector<KernelOutput::Term> terms(const KernelValues &values, ScalarPool &pool) const
      {
        std::vector<KernelOutput::Term> result;
        for (const auto &[product, parts] : parts_) {
          const ScalarId coefficient = values(pool.add(parts));
          if (coefficient != pool.number(0)) result.push_back({coefficient, product.first, product.second});
        }
        return result;
      }

    private:
      std::map<std::pair<PosIdx, bool>, std::vector<ScalarId>> parts_; // per trace, and for its real part only
    };

    // The derived equation with its scalars in this pool, which has at least those of the theory
    EquationResult moved_to(ScalarPool pool, EquationResult result)
    {
      ScalarCopier copy(result.pool, pool);
      for (ScalarId &factor : result.factors)
        factor = copy(factor);
      for (InsertedDiagram &diagram : result.diagrams)
        for (Factor &factor : diagram.factors)
          if (auto *sum = std::get_if<TensorSum>(&factor))
            for (TensorTerm &term : sum->terms)
              term.coefficient = copy(term.coefficient);
          else
            for (ScalarId &dressing : std::get<PropagatorRef>(factor).dressings)
              dressing = copy(dressing);
      result.pool = std::move(pool);
      return result;
    }

    // The outputs of these contractions of the equation at this position, for each of them; those of elements that the
    // kernel does not need are empty. Their coefficients are in the pool of the equation, their traces are added to
    // `table`.
    std::vector<std::vector<KernelOutput>>
    contract_equation(const Setup &setup, PosIdx equation, EquationResult &result, const std::vector<PosIdx> &contracts,
                      const KernelSpec &kernel, const FormRunner &form, const std::string &where, TraceTable &table)
    {
      check_frame(result, kernel.frame, where);
      ScalarPool &pool = result.pool;
      const Theory &theory = *setup.theory;
      const EvaluationPoint point = some_point(kernel, *result.spec, theory, pool);
      const KernelValues values(kernel, pool, where);
      const std::vector<std::string> &momenta = result.spec->context.momenta;

      const Propagators propagators(result.diagrams, theory, form, pool);
      Contractions contractions(setup, result, kernel, values, point, form, where);
      struct Output {
        PosIdx contraction;
        std::string element; // "[k]" for element k of a basis, else empty
        std::vector<Contractions::Part> parts;
      };
      std::vector<Output> outputs;
      for (const PosIdx contraction : contracts) {
        const ContractSpec &contract = result.spec->contracts[contraction];
        if (contract.kind == ContractSpec::Kind::Expr)
          outputs.push_back({contraction, "", contractions.parts(contract)});
        else
          for (const PosIdx element : contract.elements)
            outputs.push_back({contraction, "[" + std::to_string(element + 1) + "]",
                               kernel.needs({equation, contraction}, element)
                                   ? contractions.parts(ContractElement{contraction, element})
                                   : std::vector<Contractions::Part>{}});
      }

      // Each product contracted with the diagrams it is needed for, and the group factors of all of them at once
      struct Closed {
        std::map<PosIdx, std::vector<ClosedTerm>> terms;                     // per diagram
        std::map<std::vector<PosIdx>, std::vector<KernelOutput::Term>> sums; // over these diagrams
      };
      std::vector<Closed> closed(contractions.products().size()); // per product
      for (const Output &output : outputs)
        for (const Contractions::Part &part : output.parts) {
          const std::vector<PosIdx> &selected = result.selected[output.contraction];
          closed[part.product].sums.try_emplace(selected);
          for (const PosIdx diagram : selected)
            closed[part.product].terms.try_emplace(diagram);
        }
      std::vector<ClosedTerm> all;
      for (std::size_t i = 0; i < closed.size(); ++i)
        for (auto &[diagram, terms] : closed[i].terms) {
          terms = close(result.diagrams[diagram], contractions.products()[i], propagators, theory, pool);
          for (ClosedTerm &term : terms)
            term.coefficient = pool.mul(result.factors[diagram], term.coefficient);
          values(terms, result.diagrams[diagram].routed.space.names);
          all.insert(all.end(), terms.begin(), terms.end());
        }
      std::vector<ScalarId> factors;
      if (kernel.backend == TraceBackend::NumTracer)
        prefixed(where, [&] { factors = numtracer_group_factors(all, theory, kernel.values, pool); });
      else
        factors = group_factors(all, theory, form, pool);
      for (ScalarId &factor : factors)
        factor = values(factor);

      std::span<const ScalarId> remaining = factors;
      for (Closed &product : closed) {
        for (auto &[diagram, terms] : product.terms) {
          const std::size_t count = terms.size();
          combine(terms, remaining.first(count), pool);
          remaining = remaining.subspan(count);
          simplify(terms, theory, pool);
        }
        for (auto &[diagrams, traces] : product.sums) {
          std::vector<ClosedTerm> sum;
          for (const PosIdx diagram : diagrams)
            std::ranges::copy(product.terms.at(diagram), std::back_inserter(sum));
          traces = table.add(sum, pool);
        }
      }

      std::vector<std::vector<KernelOutput>> results;
      for (std::size_t i = 0; i < outputs.size(); ++i) {
        const auto &[contraction, element, parts] = outputs[i];
        const ContractSpec &contract = result.spec->contracts[contraction];
        const bool expr = contract.kind == ContractSpec::Kind::Expr;
        if (i == 0 || outputs[i - 1].contraction != contraction) results.emplace_back();
        Sum sum;
        for (const Contractions::Part &part : parts) {
          const ScalarId coefficient = contractions.coefficient(part);
          sum.add(values(expr ? pool.mul(contract.prefactor, coefficient) : coefficient, momenta),
                  closed[part.product].sums.at(result.selected[contraction]), pool);
        }
        results.back().push_back({contract.name + element, sum.terms(values, pool)});

        const bool last = i + 1 == outputs.size() || outputs[i + 1].contraction != contraction;
        if (!contract.gram || !last) continue;
        const ScalarMatrix &gram = contractions.matrices(contraction).gram;
        const auto number = [&](std::size_t k) { return std::to_string(contract.elements[k] + 1); };
        for (std::size_t k = 0; k < gram.size(); ++k)
          for (std::size_t l = 0; l < gram.size(); ++l) {
            // A number times the trace of nothing, which is 1
            Sum entry;
            entry.add(values(contract.prefactor, momenta),
                      table.add(std::vector{ClosedTerm{values(gram[k][l], momenta), {}, {}}}, pool), pool);
            results.back().push_back(
                {contract.name + ".gram[" + number(k) + ", " + number(l) + "]", entry.terms(values, pool)});
          }
      }
      return results;
    }

    // The outputs that KernelSpec::outputs gives as formulas. `computed` has those of contract_equation(), for each of
    // KernelSpec::contracts.
    std::vector<KernelOutput> combine_outputs(const KernelSpec &kernel, std::span<const EquationSpec *const> equations,
                                              const std::vector<std::vector<KernelOutput>> &computed,
                                              const KernelValues &values, ScalarPool &pool)
    {
      std::vector<KernelOutput> outputs;
      for (const OutputFormula &formula : kernel.outputs) {
        Sum sum;
        for (const auto &[factor, contraction, element, real_part] : formula.integrand) {
          const std::ptrdiff_t position = std::ranges::find(kernel.contracts, contraction) - kernel.contracts.begin();
          const std::vector<PosIdx> &elements =
              equations[static_cast<std::size_t>(position)]->contracts[contraction.contraction].elements;
          const std::ptrdiff_t k = elements.empty() ? 0 : std::ranges::find(elements, element) - elements.begin();
          sum.add(factor, computed.at(static_cast<std::size_t>(position)).at(static_cast<std::size_t>(k)).terms, pool,
                  real_part);
        }
        outputs.push_back({formula.name, sum.terms(values, pool)});
        if (formula.constant) outputs.back().constant = values(*formula.constant);
      }
      return outputs;
    }
  } // namespace

  TracedKernel trace_kernel(const Setup &setup, const std::map<PosIdx, EquationResult> &results,
                            const KernelSpec &kernel, const FormRunner &form)
  {
    const std::vector<PosIdx> equations = kernel.equations();
    const bool several = equations.size() > 1, numtracer = kernel.backend == TraceBackend::NumTracer;
    const auto in_equation = [&](PosIdx equation) {
      return "In equation '" + results.at(equation).spec->name + "', kernel '" + kernel.name + "': ";
    };
    const std::string where = several ? "In kernel '" + kernel.name + "': " : in_equation(equations.front());
    if (numtracer && !has_numtracer())
      throw InputError(where + "this program was built without the backend \"numtracer\"; use \"form\".");

    // The equations share a list of traces, so their scalars must be in one pool
    TraceTable table;
    TracedKernel traced;
    std::vector<std::vector<KernelOutput>> outputs(kernel.contracts.size()); // per contraction of the kernel
    std::vector<const EquationSpec *> equation_of(kernel.contracts.size());  // also
    for (const PosIdx equation : equations) {
      const EquationResult &derived = results.at(equation);
      EquationResult result = equation == equations.front() ? derived : moved_to(std::move(traced.scalars), derived);
      std::vector<std::size_t> positions; // in kernel.contracts
      std::vector<PosIdx> contracts;
      for (std::size_t i = 0; i < kernel.contracts.size(); ++i)
        if (kernel.contracts[i].equation == equation) {
          positions.push_back(i);
          equation_of[i] = derived.spec;
          contracts.push_back(kernel.contracts[i].contraction);
        }
      auto computed = contract_equation(setup, equation, result, contracts, kernel, form, in_equation(equation), table);
      for (std::size_t i = 0; i < positions.size(); ++i) {
        if (several)
          for (KernelOutput &output : computed[i])
            output.name = derived.spec->name + "." + output.name;
        outputs[positions[i]] = std::move(computed[i]);
      }
      traced.scalars = std::move(result.pool);
    }
    if (kernel.outputs.empty())
      for (std::vector<KernelOutput> &of_contraction : outputs)
        std::ranges::move(of_contraction, std::back_inserter(traced.outputs));
    else
      traced.outputs =
          combine_outputs(kernel, equation_of, outputs, KernelValues(kernel, traced.scalars, where), traced.scalars);

    const Theory &theory = *setup.theory;
    if (numtracer) {
      const auto sums = merge_traces(table.traces(), traced.outputs, traced.scalars);
      prefixed(where, [&] {
        // DiFfRG keeps the tables, at the points of its grids
        LengthCandidates lengths;
        if (const auto &diffrg = kernel.diffrg)
          lengths = {kernel.frame.loop, kernel.frame.external, diffrg->number == NumberType::Float};
        trace_with_numtracer(sums, theory, kernel.frame, kernel.values, lengths, traced);
      });
    } else {
      trace_with_form(table.traces(), theory, form, traced);
    }
    // What the traces bring in themselves, such as the dimension
    const KernelValues values(kernel, traced.scalars, where);
    for (ScalarId &input : traced.inputs)
      input = values(input);
    std::set<ScalarId> lengths_and_angles;
    for (const std::vector<std::string> *names : {&kernel.frame.loop, &kernel.frame.external})
      for (const std::string &name : *names)
        lengths_and_angles.insert(traced.scalars.symbol(name));
    cancel_powers(traced, lengths_and_angles);
    return traced;
  }
} // namespace FunKit
