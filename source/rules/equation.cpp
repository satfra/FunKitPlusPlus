#include "rules/equation.hpp"

#include <algorithm>
#include <iterator>
#include <vector>

#include "../text.hpp"
#include "term_graph.hpp"

namespace FunKit
{
  std::string EquationSpec::leg_name(Idx sidx) const
  {
    const auto name = leg_names.find(sidx);
    return name != leg_names.end() ? name->second : std::to_string(sidx);
  }

  std::string EquationSpec::describe_leg(Idx sidx) const
  {
    return leg_names.contains(sidx) ? "index '" + leg_name(sidx) + "'" : "superindex " + leg_name(sidx);
  }

  std::vector<Label> index_labels(const EquationSpec &equation)
  {
    std::vector<Label> labels;
    const auto add = [&](const Label &label) {
      if (std::ranges::none_of(labels, [&](const Label &known) { return known.name == label.name; }))
        labels.push_back(label);
    };
    for (const EquationLeg &leg : equation.legs)
      for (const LabelId i : leg.indices)
        add(equation.context.labels[i]);
    for (const ContractSpec &contract : equation.contracts)
      for (const ExprSummand &summand : contract.summands)
        for (const TensorTerm &term : summand.tensor.terms)
          for (const Label &dummy : term.dummies)
            add(dummy);
    return labels;
  }

  bool selects(const DiagramSelection &selection, const FTerm &term)
  {
    const auto occurs = [&](const ObjectFields &wanted) {
      return std::ranges::any_of(term, [&](const Object &object) {
        return object.type == wanted.type_idx &&
               std::ranges::is_permutation(object.legs, wanted.fields, {}, &LegT::first);
      });
    };
    const auto has_any = [&](const DiagramFeatures &features) {
      if (std::ranges::any_of(features.objects, occurs)) return true;
      if (features.channels.empty()) return false;
      const TermGraph graph = term_graph(term);
      return std::ranges::any_of(features.channels,
                                 [&](const std::vector<Idx> &legs) { return separable(graph, legs, 2); });
    };
    return (selection.containing.empty() || has_any(selection.containing)) && !has_any(selection.without);
  }

  std::vector<PosIdx> KernelSpec::equations() const
  {
    std::vector<PosIdx> result;
    for (const ContractRef &contract : contracts)
      if (std::ranges::find(result, contract.equation) == result.end()) result.push_back(contract.equation);
    return result;
  }

  bool KernelSpec::needs(const ContractRef &contraction, PosIdx element) const
  {
    return outputs.empty() || std::ranges::any_of(outputs, [&](const OutputFormula &output) {
             return std::ranges::any_of(output.integrand, [&](const OutputFormula::Term &term) {
               return term.contraction == contraction && term.element == element;
             });
           });
  }

  std::string expr_text(const ContractSpec &contract,
                        const std::function<std::string(const ContractElement &)> &element, const ScalarPool &pool,
                        const Theory &theory)
  {
    return contract.summands.empty() ? "0" : join(contract.summands, " + ", [&](const ExprSummand &summand) {
      const std::string tensor = to_text(summand.tensor, pool, theory);
      if (summand.elements.empty()) return tensor;
      return join(summand.elements, " ", element) + (tensor == "1" ? "" : " (" + tensor + ")");
    });
  }

  ExternalMomenta external_momenta(const Setup &setup, const EquationSpec &equation)
  {
    ExternalMomenta result{equation.context.momenta, std::vector<bool>(equation.context.momenta.size(), false), {}};
    for (const EquationLeg &leg : equation.legs) {
      result.legs.emplace_back(leg.leg.second, leg.momentum);
      // A named momentum is the leg's own: one coefficient 1, the others 0
      const auto &c = leg.momentum.coefficients;
      if (std::ranges::count(c, Rational(1)) == 1 && std::ranges::count(c, Rational(0)) + 1 == std::ssize(c))
        result.fermi[std::ranges::find(c, Rational(1)) - c.begin()] = setup.has_fermi_statistics(leg.leg.first);
    }
    return result;
  }
} // namespace FunKit
