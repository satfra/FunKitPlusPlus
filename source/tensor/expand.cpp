#include "tensor/expand.hpp"

#include <algorithm>

#include "exceptions.hpp"
#include "tensor/instantiate.hpp"
#include "theory/elaborate.hpp"
#include "theory/theory.hpp"

namespace FunKit
{
  namespace
  {
    // Momenta numbered in the order the factors use them; unused ones dropped
    void renumber_momenta(TensorTerm &term)
    {
      std::vector<PosIdx> new_ids(term.momenta.size(), UINT32_MAX);
      decltype(term.momenta) used;
      for (TensorFactor &factor : term.factors)
        for (Argument &argument : factor.arguments)
          if (auto *id = std::get_if<MomentumId>(&argument)) {
            if (new_ids[id->value] == UINT32_MAX) {
              new_ids[id->value] = static_cast<PosIdx>(used.size());
              used.push_back(term.momenta[id->value]);
            }
            id->value = new_ids[id->value];
          }
      term.momenta = std::move(used);
    }
  } // namespace

  Expander::Expander(const Theory &theory, const std::set<std::string> &keep, ScalarPool &pool)
  {
    for (const std::string &name : keep) {
      const Head *head = theory.symbols.find_head(name);
      if (!head || head->kind != HeadKind::Tensor ||
          std::ranges::none_of(head->forms, [](const HeadForm &form) { return form.definition.has_value(); }))
        loud_throw("'" + name + "' is not a tensor with a definition, so it cannot be kept.");
    }
    for (const auto &[name, head] : theory.symbols.heads()) {
      if (head.kind != HeadKind::Tensor || keep.contains(name)) continue;
      for (PosIdx f = 0; f < head.forms.size(); ++f) {
        const HeadForm &form = head.forms[f];
        if (!form.definition) continue;
        // A template over the parameters: momenta for momentum slots, labels of the slot's type for index slots
        const HeadDefinition &definition = *form.definition;
        ElaborationContext context;
        for (std::size_t i = 0; i < form.slots.size(); ++i) {
          const Slot &slot = form.slots[i];
          if (slot.kind == SlotKind::Momentum)
            context.momenta.push_back(definition.parameters[i].name);
          else if (slot.kind == SlotKind::Index)
            context.labels.push_back({definition.parameters[i].name, slot.index});
          else
            loud_throw("Internal error: the definition of '" + name + "' has a slot that is no index or momentum.");
        }
        Elaborator elaborator(theory, std::move(context), pool);
        definitions_.emplace(std::pair{&head, f}, elaborator.tensor(definition.body));
      }
    }
  }

  TensorSum Expander::apply(const TensorSum &sum, ScalarPool &pool, FreshLabels &fresh) const
  {
    TensorSum result{sum.momenta, sum.free, {}};
    for (const TensorTerm &term : sum.terms)
      expand(term, sum, pool, fresh, result.terms);
    return result;
  }

  void Expander::expand(TensorTerm term, const TensorSum &sum, ScalarPool &pool, FreshLabels &fresh,
                        std::vector<TensorTerm> &out) const
  {
    // The first factor to expand
    std::size_t k = 0;
    auto found = definitions_.end();
    for (; k < term.factors.size(); ++k)
      if ((found = definitions_.find({term.factors[k].head, term.factors[k].form})) != definitions_.end()) break;
    if (found == definitions_.end()) {
      out.push_back(std::move(term));
      return;
    }
    const TensorSum &definition = found->second;
    const TensorFactor call = term.factors[k];

    // Instantiate with the call's momenta. Its labels are put in by id below, so that a call may contract its own
    // labels (transProj[p, rho, rho]); the binding keeps the definition's own labels.
    Binding binding{sum.momenta, {}, definition.free};
    std::vector<Argument> call_indices; // labels, or components
    for (const Argument &argument : call.arguments) {
      if (const auto *id = std::get_if<MomentumId>(&argument))
        binding.momenta.push_back(term.momenta[id->value]);
      else
        call_indices.push_back(argument);
    }
    const TensorSum instance = instantiate(definition, binding, pool, fresh);

    // Fresh names of the instance that a label of the term already has are drawn again
    const auto taken = [&](const std::string &name) {
      const auto named = [&](const Label &label) { return label.name == name; };
      return std::ranges::any_of(sum.free, named) || std::ranges::any_of(term.dummies, named);
    };
    std::map<std::string, std::string> renamed;
    const auto rename = [&](const std::string &name) -> const std::string & {
      auto it = renamed.find(name);
      if (it != renamed.end()) return it->second;
      std::string new_name = name;
      while (taken(new_name))
        new_name = fresh.make(name.substr(0, name.find('$')));
      return renamed.emplace(name, std::move(new_name)).first->second;
    };

    const std::size_t free_count = sum.free.size(), definition_free = definition.free.size();
    const LabelId first_dummy = static_cast<LabelId>(free_count + term.dummies.size());
    for (const TensorTerm &part : instance.terms) {
      TensorTerm next{pool.mul(term.coefficient, part.coefficient), {}, term.dummies, term.momenta};
      for (const Label &dummy : part.dummies)
        next.dummies.push_back({rename(dummy.name), dummy.type});
      std::vector<PosIdx> momentum_ids;
      for (const Momentum &p : part.momenta) {
        auto it = std::ranges::find(next.momenta, p);
        if (it == next.momenta.end()) it = next.momenta.insert(next.momenta.end(), p);
        momentum_ids.push_back(static_cast<PosIdx>(it - next.momenta.begin()));
      }

      // The factors of the term, with those of the definition in place of the call
      next.factors.insert(next.factors.end(), term.factors.begin(), term.factors.begin() + static_cast<long>(k));
      for (TensorFactor factor : part.factors) {
        for (Argument &argument : factor.arguments) {
          if (const auto *label = std::get_if<LabelId>(&argument))
            argument = *label < definition_free ? call_indices[*label]
                                                : first_dummy + static_cast<LabelId>(*label - definition_free);
          else if (auto *id = std::get_if<MomentumId>(&argument))
            id->value = momentum_ids[id->value];
        }
        next.factors.push_back(std::move(factor));
      }
      next.factors.insert(next.factors.end(), term.factors.begin() + static_cast<long>(k) + 1, term.factors.end());
      renumber_momenta(next);
      expand(std::move(next), sum, pool, fresh, out);
    }
  }
} // namespace FunKit
