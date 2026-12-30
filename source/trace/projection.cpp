#include "trace/projection.hpp"

#include <algorithm>
#include <cstddef>
#include <utility>

#include "../text.hpp"
#include "exceptions.hpp"
#include "tensor/instantiate.hpp"
#include "theory/bound_basis.hpp"
#include "theory/theory.hpp"
#include "trace/closed_term.hpp"
#include "trace/combine_terms.hpp"
#include "trace/form_traces.hpp"
#include "trace/group_factors.hpp"
#include "trace/simplify_terms.hpp"
#include "trace/trace_table.hpp"

namespace FunKit
{
  std::vector<ScalarId> contract_exactly(std::span<const std::vector<TensorSum>> products, const Theory &theory,
                                         const FormRunner &form, ScalarPool &pool)
  {
    std::vector<ClosedTerm> all;
    std::vector<std::size_t> ends; // per product, the end of its terms
    for (const std::vector<TensorSum> &product : products) {
      std::ranges::move(close(product, theory, pool), std::back_inserter(all));
      ends.push_back(all.size());
    }
    const std::vector<ScalarId> factors = group_factors(all, theory, form, pool);

    TraceTable table;
    std::vector<std::vector<KernelOutput::Term>> sums;
    std::size_t begin = 0;
    for (const std::size_t end : ends) {
      std::vector<ClosedTerm> terms(all.begin() + static_cast<std::ptrdiff_t>(begin),
                                    all.begin() + static_cast<std::ptrdiff_t>(end));
      combine(terms, std::span(factors).subspan(begin, end - begin), pool);
      simplify(terms, theory, pool);
      sums.push_back(table.add(terms, pool));
      begin = end;
    }

    const std::vector<ScalarId> traces = trace_exactly(table.traces(), theory, form, pool);
    std::vector<ScalarId> values;
    for (const std::vector<KernelOutput::Term> &sum : sums) {
      std::vector<ScalarId> parts;
      for (const KernelOutput::Term &term : sum)
        parts.push_back(pool.mul(term.coefficient, traces[term.trace]));
      values.push_back(pool.add(parts));
    }
    return values;
  }

  ScalarMatrix contraction_matrix(std::span<const TensorSum> rows, std::span<const TensorSum> columns,
                                  const Theory &theory, const FormRunner &form, ScalarPool &pool)
  {
    std::vector<std::vector<TensorSum>> products;
    for (const TensorSum &row : rows)
      for (const TensorSum &column : columns)
        products.push_back({row, column});
    const std::vector<ScalarId> entries = contract_exactly(products, theory, form, pool);
    ScalarMatrix matrix(rows.size());
    for (std::size_t i = 0; i < entries.size(); ++i)
      matrix[i / columns.size()].push_back(entries[i]);
    return matrix;
  }

  namespace
  {
    // Elements of a contraction's basis, or their vertices, with basis leg r on the open leg legs[r]
    std::vector<TensorSum> placed_elements(const Setup &setup, EquationResult &result, const ContractSpec &contract,
                                           const std::vector<PosIdx> &elements, const std::vector<PosIdx> &legs,
                                           bool vertices)
    {
      const EquationSpec &equation = *result.spec;
      Binding binding{equation.context.momenta, {}, {}};
      std::vector<FieldIdx> fields;
      for (const PosIdx leg : legs)
        fields.push_back(equation.legs[leg].leg.first);
      for (const LegBinding &leg : place_basis(equation, contract, legs)) {
        binding.momenta.push_back(leg.momentum);
        binding.labels.insert(binding.labels.end(), leg.labels.begin(), leg.labels.end());
      }

      const BoundBasis bound = bind_basis(*contract.basis, *setup.theory, contract.fit.groups, result.pool);
      FreshLabels fresh;
      std::vector<TensorSum> tensors;
      for (const PosIdx element : elements) {
        const TensorSum &tensor = bound.elements[element];
        tensors.push_back(
            instantiate(vertices ? vertex_of(tensor, *contract.basis, fields, 0, setup, result.pool) : tensor, binding,
                        result.pool, fresh));
      }
      return tensors;
    }

    // All permutations of the legs that follow from the equation's symmetries, other than the identity
    std::vector<CompiledSymmetry> permutations(const Setup &setup, const EquationSpec &equation)
    {
      std::vector<LegT> legs;
      for (const EquationLeg &leg : equation.legs)
        legs.push_back(leg.leg);
      Symmetries symmetries;
      for (const Symmetry &symmetry : equation.symmetries.all())
        symmetries.add(symmetry);
      for (const std::vector<Idx> &group : equation.symmetries.exchange_groups(setup, legs))
        for (std::size_t i = 1; i < group.size(); ++i)
          symmetries.add({{{group[i - 1], group[i]}}, std::nullopt});
      symmetries.finalize();
      return symmetries.build(setup, legs);
    }

    // The elements of a projector on all legs, each averaged over the equation's symmetries
    std::vector<TensorSum> symmetric_elements(const Setup &setup, EquationResult &result, const ContractSpec &contract)
    {
      const EquationSpec &equation = *result.spec;
      const std::vector<CompiledSymmetry> symmetries = permutations(setup, equation);
      std::vector<TensorSum> averages = placed_elements(setup, result, contract, contract.keep, contract.legs, false);
      for (const CompiledSymmetry &symmetry : symmetries) {
        std::vector<PosIdx> legs = contract.legs;
        for (PosIdx &leg : legs)
          for (const auto &[from, to] : symmetry.rules)
            if (equation.legs[leg].leg.second == from) {
              leg = static_cast<PosIdx>(
                  std::ranges::find(equation.legs, to, [](const EquationLeg &other) { return other.leg.second; }) -
                  equation.legs.begin());
              break;
            }
        std::vector<TensorSum> permuted = placed_elements(setup, result, contract, contract.keep, legs, false);
        for (std::size_t i = 0; i < permuted.size(); ++i) {
          const auto &free = averages[i].free;
          const auto position = [&](LabelId label) {
            return static_cast<LabelId>(std::ranges::find(free, permuted[i].free[label]) - free.begin());
          };
          for (TensorTerm &term : permuted[i].terms) {
            for (TensorFactor &factor : term.factors)
              for (Argument &argument : factor.arguments)
                if (auto *label = std::get_if<LabelId>(&argument); label && *label < free.size())
                  *label = position(*label);
            term.coefficient = result.pool.mul(result.pool.number(symmetry.factor), term.coefficient);
            averages[i].terms.push_back(std::move(term));
          }
        }
      }
      const ScalarId share = result.pool.number(Rational(1, static_cast<int>(symmetries.size()) + 1));
      for (TensorSum &average : averages)
        for (TensorTerm &term : average.terms)
          term.coefficient = result.pool.mul(share, term.coefficient);
      return averages;
    }

    std::string describe(const EquationSpec &equation, const ContractSpec &contract)
    {
      return "The contraction '" + contract.name + "' of equation '" + equation.name + "'";
    }
  } // namespace

  std::vector<TensorSum> contraction_tensors(const Setup &setup, EquationResult &result, PosIdx contraction)
  {
    const ContractSpec &contract = result.spec->contracts.at(contraction);
    switch (contract.kind) {
    case ContractSpec::Kind::Projector:
      if (!result.spec->symmetries.empty() && !result.spec->leaves_legs_open(contract))
        return symmetric_elements(setup, result, contract);
      return placed_elements(setup, result, contract, contract.keep, contract.legs, false);
    case ContractSpec::Kind::Vertex:
      return placed_elements(setup, result, contract, contract.elements, contract.legs, true);
    case ContractSpec::Kind::Expr: {
      std::vector<TensorSum> tensors;
      for (const ExprSummand &summand : contract.summands)
        tensors.push_back(summand.tensor);
      return tensors;
    }
    case ContractSpec::Kind::None:
      break;
    }
    throw InputError(describe(*result.spec, contract) + " leaves the indices open, so it cannot be traced.");
  }

  ScalarMatrix gram_matrix(const Setup &setup, EquationResult &result, PosIdx contraction, const FormRunner &form)
  {
    const ContractSpec &contract = result.spec->contracts.at(contraction);
    if (!contract.basis) throw InputError(describe(*result.spec, contract) + " has no basis, so no Gram matrix.");
    const bool projector = contract.kind == ContractSpec::Kind::Projector;
    const auto &elements = projector ? contract.keep : contract.elements;
    // The average over the symmetries of a projector's elements does not change G, because the vertices have them
    const std::vector<TensorSum> tensors =
        projector ? placed_elements(setup, result, contract, elements, contract.legs, false)
                  : contraction_tensors(setup, result, contraction);
    const std::vector<TensorSum> vertices =
        placed_elements(setup, result, contract, elements, contract.vertex_legs, true);
    return prefixed(describe(*result.spec, contract) + ": ", [&] {
      ScalarMatrix gram = contraction_matrix(tensors, vertices, *setup.theory, form, result.pool);
      if (!projector)
        for (std::vector<ScalarId> &row : gram)
          row = reduce_fractions(row, form, result.pool);
      return gram;
    });
  }

  ScalarMatrix projector_coefficients(EquationResult &result, PosIdx contraction, const ScalarMatrix &gram,
                                      const FormRunner &form)
  {
    const ContractSpec &contract = result.spec->contracts.at(contraction);
    if (contract.kind != ContractSpec::Kind::Projector)
      throw InputError(describe(*result.spec, contract) + " is no projector.");
    const auto inverted = inverse(gram, form, result.pool);
    if (!inverted)
      throw InputError(describe(*result.spec, contract) + ": the kept elements of basis '" + contract.basis->name +
                       "' are linearly dependent, so they have no projectors. Restrict them with 'keep'.");
    ScalarMatrix rows;
    for (const PosIdx element : contract.elements)
      rows.push_back(
          (*inverted)[static_cast<std::size_t>(std::ranges::find(contract.keep, element) - contract.keep.begin())]);
    return rows;
  }
} // namespace FunKit
