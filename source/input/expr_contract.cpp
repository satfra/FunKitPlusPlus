#include <algorithm>
#include <deque>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "../text.hpp"
#include "expr/parser.hpp"
#include "readers.hpp"
#include "theory/elaborate.hpp"
#include "theory/theory.hpp"

namespace FunKit::input
{
  namespace
  {
    // The elements of an equation's contractions as tensors that an expression may use: proj[2], or proj[mass] if the
    // basis names its elements, becomes a tensor with the labels of the legs that the contraction places its basis on,
    // so that these are checked and counted like those of any other tensor
    class ElementTensors
    {
    public:
      ElementTensors(const EquationSpec &equation, const ContractSpec &expr, const Theory &theory)
          : equation_(equation), expr_(expr), theory_(theory)
      {
      }

      // The expression with the labels written out
      Ast with_labels(const Ast &expression)
      {
        if (expression.kind == AstKind::Symbol && is_unknown_symbol(expression.text))
          if (const ContractSpec *contract = find(expression.text)) fail_element(expression, *contract);
        if (expression.kind == AstKind::Call && expression.children.front().kind == AstKind::Symbol &&
            !theory_.symbols.find_head(expression.children.front().text))
          if (const ContractSpec *contract = find(expression.children.front().text))
            return tensor(expression, *contract);
        Ast result = expression;
        for (std::size_t i = result.kind == AstKind::Call ? 1 : 0; i < result.children.size(); ++i)
          result.children[i] = with_labels(result.children[i]);
        return result;
      }

      // The heads of the tensors in it; they live as long as this
      std::vector<const Head *> heads() const
      {
        std::vector<const Head *> result;
        for (const Entry &entry : entries_)
          result.push_back(&entry.head);
        return result;
      }

      // The element that a head stands for
      std::optional<ContractElement> element(const Head *head) const
      {
        const auto it = std::ranges::find_if(entries_, [&](const Entry &entry) { return &entry.head == head; });
        return it == entries_.end() ? std::nullopt : std::optional(it->element);
      }

    private:
      struct Entry {
        Head head;
        ContractElement element;
      };

      const EquationSpec &equation_;
      const ContractSpec &expr_;
      const Theory &theory_;
      std::deque<Entry> entries_; // their addresses stay

      const ContractSpec *find(const std::string &name) const
      {
        const auto it = std::ranges::find(equation_.contracts, name, &ContractSpec::name);
        return it == equation_.contracts.end() || &*it == &expr_ ? nullptr : &*it;
      }

      bool is_unknown_symbol(const std::string &name) const
      {
        const ElaborationContext &context = equation_.context;
        return !theory_.symbols.find_value(name) && !theory_.find_group(name) &&
               std::ranges::find(context.momenta, name) == context.momenta.end() &&
               std::ranges::find(context.labels, name, &Label::name) == context.labels.end();
      }

      [[noreturn]] void fail_element(const Ast &expression, const ContractSpec &contract) const
      {
        const std::string text = "'" + to_text(expression) + "' ";
        if (!contract.basis)
          throw InputError(text + "is no element of a basis: the contraction '" + contract.name + "' has none.");
        throw InputError(text + "must give one element, as in " + contract.name + "[" +
                         contract.basis->element_label(contract.elements.front()) + "].");
      }

      Ast tensor(const Ast &call, const ContractSpec &contract)
      {
        if (!contract.basis || call.children.size() != 2 ||
            (call.children[1].kind != AstKind::Integer && call.children[1].kind != AstKind::Symbol))
          fail_element(call, contract);
        const PosIdx element = find_element(*contract.basis, call.children[1].text);
        const auto label_of = [&](PosIdx k) { return contract.basis->element_label(k); };
        if (std::ranges::find(contract.elements, element) == contract.elements.end())
          throw InputError("the contraction '" + contract.name + "' has no element '" + label_of(element) +
                           "' (its 'elements' are " + join(contract.elements, ", ", label_of) + ").");

        Head head{contract.name + "[" + label_of(element) + "]", HeadKind::Tensor, {HeadForm{}}, "", false};
        Ast result{AstKind::Call, "", {Ast{AstKind::Symbol, head.name, {}, call.offset}}, call.offset};
        for (const PosIdx leg : contract.legs)
          for (const LabelId index : equation_.legs[leg].indices) {
            const Label &label = equation_.context.labels[index];
            head.forms.front().slots.push_back(Slot::of_index(label.type));
            result.children.push_back(Ast{AstKind::Symbol, label.name, {}, call.offset});
          }
        const auto position = static_cast<PosIdx>(&contract - equation_.contracts.data());
        if (std::ranges::none_of(entries_, [&](const Entry &entry) { return entry.head.name == head.name; }))
          entries_.push_back({std::move(head), {position, element}});
        return result;
      }
    };

    // Takes the elements out of a term
    std::vector<ContractElement> take_elements(TensorTerm &term, const ElementTensors &tensors)
    {
      std::vector<ContractElement> elements;
      decltype(term.factors) others;
      for (TensorFactor &factor : term.factors)
        if (const auto element = tensors.element(factor.head))
          elements.push_back(*element);
        else
          others.push_back(std::move(factor));
      term.factors = std::move(others);
      std::ranges::sort(elements);
      return elements;
    }
  } // namespace

  void read_expr(const std::string &text, const EquationSpec &equation, ContractSpec &contract, Theory &theory)
  {
    ElementTensors tensors(equation, contract, theory);
    const Ast expression = tensors.with_labels(parse_expr(text));
    ElaborationContext context = equation.context;
    context.tensors = tensors.heads();
    TensorSum sum = Elaborator(theory, std::move(context), theory.pool).tensor(expression);

    for (TensorTerm &term : sum.terms) {
      std::vector<ContractElement> elements = take_elements(term, tensors);
      // Without the labels of the elements
      std::vector<Label> free;
      std::vector<LabelId> position(sum.free.size()); // of each label that is left
      for (const EquationLeg &leg : equation.legs) {
        const bool taken = std::ranges::any_of(elements, [&](const ContractElement &element) {
          const std::vector<PosIdx> &legs = equation.contracts[element.contraction].legs;
          return std::ranges::find(legs, &leg - equation.legs.data()) != legs.end();
        });
        if (taken) continue;
        for (const LabelId index : leg.indices) {
          position[index] = static_cast<LabelId>(free.size());
          free.push_back(sum.free[index]);
        }
      }
      for (TensorFactor &factor : term.factors)
        for (Argument &argument : factor.arguments)
          if (auto *label = std::get_if<LabelId>(&argument))
            *label = *label < sum.free.size() ? position[*label]
                                              : static_cast<LabelId>(*label - sum.free.size() + free.size());

      auto summand = std::ranges::find(contract.summands, elements, &ExprSummand::elements);
      if (summand == contract.summands.end())
        summand = contract.summands.insert(summand, {std::move(elements), {sum.momenta, std::move(free), {}}});
      summand->tensor.terms.push_back(std::move(term));
    }
  }
} // namespace FunKit::input
