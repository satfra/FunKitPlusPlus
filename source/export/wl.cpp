#include "export/wl.hpp"

#include <algorithm>
#include <fstream>
#include <map>
#include <set>
#include <variant>

#include "../text.hpp"
#include "data_dir.hpp"
#include "exceptions.hpp"
#include "theory/theory.hpp"

namespace FunKit
{
  namespace
  {
    // The names of Wolfram's System` symbols, from the data directory
    const std::set<std::string, std::less<>> &wolfram_builtins()
    {
      static const std::set<std::string, std::less<>> names = [] {
        const std::string path = (data_dir() / "wolfram" / "system_names.txt").string();
        std::ifstream file(path);
        if (!file) loud_throw("Cannot open " + path + ", the list of Wolfram's built-in names.");
        std::set<std::string, std::less<>> result;
        for (std::string line; std::getline(file, line);)
          if (!line.empty() && line.front() != '#') result.insert(line);
        return result;
      }();
      return names;
    }

    // Throws if a name the user chose is a Wolfram built-in, listing all of them by kind
    void check_names(const Setup &setup, const EquationResult &result)
    {
      const Theory &theory = *setup.theory;
      const EquationSpec &equation = *result.spec;
      // Kind -> names; the kinds in the order of the message
      std::vector<std::pair<std::string, std::set<std::string>>> clashes{
          {"field", {}},  {"object", {}},    {"group", {}},    {"function", {}},
          {"tensor", {}}, {"parameter", {}}, {"momentum", {}}, {"index label", {}}};
      const auto note = [&](PosIdx kind, const std::string &name) {
        if (wolfram_builtins().contains(name)) clashes[kind].second.insert(name);
      };

      for (const auto *fields : {&setup.commuting_fields, &setup.grassmann_fields})
        for (const auto &[field, partner] : *fields)
          for (const std::string &name : {field.name, partner.name})
            if (!name.empty()) note(0, name);
      for (const std::string &name : setup.objects)
        note(1, name);
      for (const Group &group : theory.groups)
        note(2, group.name);
      for (const auto &[name, head] : theory.symbols.heads())
        if (!head.builtin && head.kind == HeadKind::Function)
          note(3, name);
        else if (!head.builtin && head.kind == HeadKind::Tensor)
          note(4, name);
      for (const std::string &name : theory.symbols.user_values())
        note(5, name);
      for (const std::string &name : equation.context.momenta)
        note(6, name);
      for (const Label &label : equation.context.labels)
        note(7, label.name);
      for (const ContractSpec &contract : equation.contracts)
        for (const ExprSummand &summand : contract.summands)
          for (const TensorTerm &term : summand.tensor.terms)
            for (const Label &label : term.dummies)
              note(7, label.name);

      std::string listed;
      for (const auto &[kind, names] : clashes) {
        if (names.empty()) continue;
        listed += (listed.empty() ? "the " : ", the ") + kind + (names.size() > 1 ? "s " : " ") + join(names, ", ");
      }
      if (!listed.empty())
        throw InputError(
            "The equation '" + equation.name +
            "' cannot be written for Wolfram: these names are Wolfram built-ins and would read back as them: " +
            listed + ". Rename them.");
    }

    template <class T, class F> std::string list(const std::vector<T> &items, F &&text)
    {
      return "{" + join(items, ", ", std::forward<F>(text)) + "}";
    }

    std::string label_list(const std::vector<Label> &labels)
    {
      return list(labels, [](const Label &label) { return label.name; });
    }

    // <|"mu" -> "Lorentz", "a" -> "adj(colour)"|>
    std::string index_types(const std::vector<Label> &labels, const Theory &theory)
    {
      const auto entry = [&](const Label &label) {
        return "\"" + label.name + "\" -> \"" + theory.describe(label.type) + "\"";
      };
      return "<|" + join(labels, ", ", entry) + "|>";
    }

    // Positions from 0 as Wolfram's positions from 1
    std::string numbers(const std::vector<PosIdx> &positions)
    {
      return list(positions, [](PosIdx position) { return std::to_string(position + 1); });
    }

    // <|"color" -> colour, ...|>: the basis' formal groups and the theory groups they stand for
    std::string groups(const Basis &basis, const std::vector<GroupId> &bound, const Theory &theory)
    {
      std::string text = "<|";
      for (std::size_t g = 0; g < basis.groups.size(); ++g)
        text += (g == 0 ? "\"" : ", \"") + basis.groups[g].name + "\" -> " + theory.groups[bound[g]].name;
      return text + "|>";
    }

    std::string momentum(const Momentum &p, const std::vector<std::string> &names)
    {
      return to_text(momentum_ast(p, names));
    }

    std::string skeleton(const Setup &setup, const InsertedDiagram &diagram, ScalarId factor, const ScalarPool &pool)
    {
      const RoutedTerm &routed = diagram.routed;
      std::string text = "FTerm[" + product_text(routed.term.value, factor, pool);
      for (std::size_t o = 0; o < routed.term.size(); ++o) {
        const Object &object = routed.term[o];
        text += ", " + setup.idx_to_type(object.type) + "[{";
        std::string legs;
        for (std::size_t l = 0; l < object.legs.size(); ++l) {
          const auto &[field, sidx] = object.legs[l];
          text += (l == 0 ? "" : ", ") + setup.idx_to_field(field);
          legs += std::string(l == 0 ? "" : ", ") + "{" + momentum(routed.legs[o][l], routed.space.names) + ", " +
                  label_list(diagram.labels.at(std::abs(sidx))) + "}";
        }
        text += "}, {" + legs + "}]";
      }
      return text + "]";
    }

    std::string propagator(const PropagatorRef &ref, const RoutedTerm &routed, const EquationResult &result,
                           const Theory &theory)
    {
      const Rule &rule = *ref.rule;
      const Basis &basis = *rule.basis;
      std::vector<PosIdx> elements;
      std::vector<std::string> dressings;
      for (std::size_t t = 0; t < rule.terms.size(); ++t) {
        elements.push_back(rule.terms[t].element);
        dressings.push_back(result.pool.to_text(ref.dressings[t]));
      }
      // The labels go basis leg by basis leg
      std::vector<std::vector<Label>> legs;
      std::size_t next = 0;
      for (const BasisLeg &leg : basis.legs) {
        legs.emplace_back(ref.labels.begin() + next, ref.labels.begin() + next + leg.indices.size());
        next += leg.indices.size();
      }
      return "PropagatorRef[<|\"Basis\" -> \"" + basis.name + "\", \"Groups\" -> " +
             groups(basis, rule.groups, theory) + ", \"Elements\" -> " + numbers(elements) +
             ", \"InverseDressings\" -> " + list(dressings, [](const std::string &d) { return d; }) +
             ", \"Momentum\" -> " + momentum(ref.momentum, routed.space.names) + ", \"Legs\" -> " +
             list(legs, label_list) + "|>]";
    }

    std::string contraction(const ContractSpec &contract, const std::vector<LegBinding> &placement,
                            const std::vector<PosIdx> &selected, const EquationResult &result, const Theory &theory)
    {
      const std::string end = contract.diagrams ? ", \"Diagrams\" -> " + numbers(selected) + "|>" : "|>";
      const std::vector<std::string> &names = result.spec->context.momenta;
      std::string text = "<|\"Name\" -> \"" + contract.name + "\", \"With\" -> ";
      switch (contract.kind) {
      case ContractSpec::Kind::None:
        return text + "\"None\"" + end;
      case ContractSpec::Kind::Expr:
        text += "\"Expr\", \"Tensor\" -> " + expr_text(
                                                 contract,
                                                 [&](const ContractElement &element) {
                                                   return "ContractionElement[\"" +
                                                          result.spec->contracts[element.contraction].name + "\", " +
                                                          std::to_string(element.element + 1) + "]";
                                                 },
                                                 result.pool, theory);
        break;
      case ContractSpec::Kind::Projector:
      case ContractSpec::Kind::Vertex: {
        const bool projector = contract.kind == ContractSpec::Kind::Projector;
        text += std::string(projector ? "\"Projector\"" : "\"Vertex\"") + ", \"Basis\" -> \"" + contract.basis->name +
                "\", \"Groups\" -> " + groups(*contract.basis, contract.fit.groups, theory) + ", \"Elements\" -> " +
                numbers(contract.elements);
        text += projector ? ", \"Keep\" -> " + numbers(contract.keep)
                          : std::string(", \"Gram\" -> ") + (contract.gram ? "True" : "False");
        text += ", \"Legs\" -> " + list(placement, [&](const LegBinding &binding) {
                  return "{" + momentum(binding.momentum, names) + ", " + label_list(binding.labels) + "}";
                });
        break;
      }
      }
      return text + ", \"Prefactor\" -> " + result.pool.to_text(contract.prefactor) + end;
    }
  } // namespace

  std::string to_wl(const Setup &setup, const EquationResult &result)
  {
    check_names(setup, result);
    const Theory &theory = *setup.theory;
    const EquationSpec &equation = *result.spec;

    std::string text = "(* funkit: equation " + equation.name + " *)\n<|\"Equation\" -> \"" + equation.name + "\",\n";
    text += "  \"ExternalIndices\" -> " +
            list(equation.legs,
                 [&](const EquationLeg &leg) {
                   std::vector<Label> labels;
                   for (const LabelId i : leg.indices)
                     labels.push_back(equation.context.labels[i]);
                   const std::string name = equation.leg_name(leg.leg.second);
                   return (equation.leg_names.empty() ? name : "\"" + name + "\"") + " -> {" +
                          momentum(leg.momentum, equation.context.momenta) + ", " + label_list(labels) + "}";
                 }) +
            ",\n";
    text += "  \"Indices\" -> " + index_types(index_labels(equation), theory) + ",\n";

    text += "  \"Diagrams\" -> {";
    for (std::size_t d = 0; d < result.diagrams.size(); ++d) {
      const InsertedDiagram &diagram = result.diagrams[d];
      const MomentumSpace &space = diagram.routed.space;
      const std::vector<std::string> loops(space.names.begin() + space.externals, space.names.end());
      text += std::string(d == 0 ? "" : ",") + "\n    <|\"Skeleton\" -> " +
              skeleton(setup, diagram, result.factors[d], result.pool) + ",\n";
      text += "      \"LoopMomenta\" -> " + list(loops, [](const std::string &l) { return l; }) + ",\n";
      text += "      \"Indices\" -> " + index_types(index_labels(diagram), theory) + ",\n";
      text += "      \"Coefficient\" -> " + product_text(diagram.coefficient, result.factors[d], result.pool) + ",\n";
      text += "      \"Factors\" -> {";
      for (std::size_t f = 0; f < diagram.factors.size(); ++f) {
        const Factor &factor = diagram.factors[f];
        text += std::string(f == 0 ? "" : ",") + "\n        ";
        if (const auto *sum = std::get_if<TensorSum>(&factor))
          text += to_text(*sum, result.pool, theory);
        else
          text += propagator(std::get<PropagatorRef>(factor), diagram.routed, result, theory);
      }
      text += "}|>";
    }
    text += "},\n";

    text += "  \"Contractions\" -> {";
    for (std::size_t c = 0; c < equation.contracts.size(); ++c)
      text += std::string(c == 0 ? "" : ",") + "\n    " +
              contraction(equation.contracts[c], result.placements[c], result.selected[c], result, theory);
    return text + "}|>\n";
  }
} // namespace FunKit
