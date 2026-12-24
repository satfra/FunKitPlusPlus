#include "trace/closed_term.hpp"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <iterator>
#include <optional>
#include <utility>

#include "exceptions.hpp"
#include "theory/theory.hpp"
#include "trace/spinor_loops.hpp"

namespace FunKit
{
  namespace
  {
    std::string describe(const Label &label, const Theory &theory)
    {
      return label.name + " (" + theory.describe(label.type) + ")";
    }

    // The free labels of all factors, each once, if every one is in exactly two of them
    std::vector<Label> contracted_labels(std::span<const TensorSum> factors, const Theory &theory)
    {
      std::vector<Label> labels;
      std::vector<int> count;
      for (const TensorSum &factor : factors)
        for (const Label &label : factor.free) {
          const auto at = static_cast<std::size_t>(std::ranges::find(labels, label) - labels.begin());
          if (at == labels.size()) {
            labels.push_back(label);
            count.push_back(0);
          }
          if (++count[at] > 2)
            loud_throw("Index '" + label.name + "' (" + theory.describe(label.type) + ") is in more than two factors.");
        }
      std::string open;
      for (std::size_t i = 0; i < labels.size(); ++i)
        if (count[i] == 1) open += (open.empty() ? "" : ", ") + describe(labels[i], theory);
      if (!open.empty()) throw InputError("Cannot trace a product with open indices: " + open + ".");
      return labels;
    }

    // The group whose indices a tensor has, if any
    std::optional<GroupId> group_of(const TensorFactor &factor)
    {
      std::optional<GroupId> group;
      bool spacetime = false, two_groups = false;
      for (const Slot &slot : factor.head->forms[factor.form].slots) {
        if (slot.kind != SlotKind::Index) continue;
        if (slot.index.space == IndexSpace::Group) {
          two_groups = two_groups || (group && *group != slot.index.group);
          group = slot.index.group;
        } else
          spacetime = true;
      }
      if (two_groups || (group && spacetime))
        loud_throw("Tensor '" + factor.head->name + "' has indices of two groups, or of a group and of spacetime.");
      return group;
    }

    bool is_group(const Label &label) { return label.type.space == IndexSpace::Group; }

    // A product of group tensors in a form that is equal for equal products, see close(). LabelIds count the free
    // labels of the sum it is from, then `dummies`.
    struct GroupProduct {
      std::vector<TensorFactor> factors;
      std::vector<Label> dummies;

      bool operator==(const GroupProduct &other) const
      {
        return std::ranges::equal(factors, other.factors, [](const TensorFactor &a, const TensorFactor &b) {
          return a.head == b.head && a.form == b.form && a.arguments == b.arguments;
        });
      }
    };

    GroupProduct group_product(const TensorTerm &term, std::size_t free_count)
    {
      // Order of the arguments, labels before components; dummies are equal until they are numbered
      const auto rank = [&](const Argument &argument) -> std::pair<bool, std::int64_t> {
        if (const auto *label = std::get_if<LabelId>(&argument))
          return {false, static_cast<std::int64_t>(std::min<std::size_t>(*label, free_count))};
        return {true, std::get<Component>(argument).value};
      };
      GroupProduct product;
      for (const TensorFactor &factor : term.factors)
        if (group_of(factor)) {
          TensorFactor &added = product.factors.emplace_back(factor);
          if (factor.head->name == "delta" && rank(added.arguments[1]) < rank(added.arguments[0]))
            std::swap(added.arguments[0], added.arguments[1]);
        }
      std::ranges::stable_sort(product.factors, [&](const TensorFactor &a, const TensorFactor &b) {
        if (a.head != b.head) return a.head->name < b.head->name;
        if (a.form != b.form) return a.form < b.form;
        return std::ranges::lexicographical_compare(a.arguments, b.arguments, std::ranges::less{}, rank, rank);
      });

      std::vector<LabelId> numbered; // the dummies in the order they occur
      for (TensorFactor &factor : product.factors)
        for (Argument &argument : factor.arguments)
          if (auto *label = std::get_if<LabelId>(&argument); label && *label >= free_count) {
            const auto at = std::ranges::find(numbered, *label) - numbered.begin();
            if (at == std::ssize(numbered)) {
              numbered.push_back(*label);
              product.dummies.push_back(term.dummies[*label - free_count]);
            }
            *label = static_cast<LabelId>(free_count + static_cast<std::size_t>(at));
          }
      return product;
    }

    // The part of a factor with one group structure and one way to connect the Dirac indices: coefficient * group *
    // lorentz_dirac
    struct Part {
      GroupProduct group;
      std::vector<LabelId> connections; // see spinor_connections()
      ScalarId coefficient;
      TensorSum lorentz_dirac; // no terms if it is 1
    };

    // The Lorentz and Dirac tensors of a term, as a term of a sum whose free labels are those of `sum` that are no
    // group's
    TensorTerm lorentz_dirac_term(const TensorTerm &term, const TensorSum &sum)
    {
      TensorTerm result{term.coefficient, {}, {}, term.momenta};
      std::vector<LabelId> new_ids;
      LabelId next = 0;
      for (const Label &label : sum.free)
        new_ids.push_back(is_group(label) ? 0 : next++);
      for (const Label &label : term.dummies) {
        new_ids.push_back(is_group(label) ? 0 : next++);
        if (!is_group(label)) result.dummies.push_back(label);
      }
      for (const TensorFactor &factor : term.factors) {
        if (group_of(factor)) continue;
        for (Argument &argument : result.factors.emplace_back(factor).arguments)
          if (auto *label = std::get_if<LabelId>(&argument)) *label = new_ids[*label];
      }
      return result;
    }

    std::vector<Part> split(const TensorSum &sum, ScalarPool &pool)
    {
      const ScalarId one = pool.number(1);
      TensorSum empty{sum.momenta, {}, {}};
      std::ranges::copy_if(sum.free, std::back_inserter(empty.free),
                           [](const Label &label) { return !is_group(label); });

      std::vector<Part> parts;
      for (const TensorTerm &term : sum.terms) {
        GroupProduct group = group_product(term, sum.free.size());
        TensorTerm rest = lorentz_dirac_term(term, sum);
        std::vector<LabelId> connections = spinor_connections(empty, rest);
        auto part = std::ranges::find_if(
            parts, [&](const Part &known) { return known.group == group && known.connections == connections; });
        if (part == parts.end()) part = parts.insert(part, {std::move(group), std::move(connections), one, empty});
        part->lorentz_dirac.terms.push_back(std::move(rest));
      }

      // Scalars go into the coefficient: a sum of them, or that of a single term
      for (Part &part : parts) {
        std::vector<TensorTerm> &terms = part.lorentz_dirac.terms;
        if (std::ranges::all_of(terms, [](const TensorTerm &term) { return term.factors.empty(); })) {
          std::vector<ScalarId> scalars;
          for (const TensorTerm &term : terms)
            scalars.push_back(term.coefficient);
          part.coefficient = pool.add(scalars);
          terms.clear();
        } else if (terms.size() == 1)
          std::swap(part.coefficient, terms.front().coefficient);
      }
      return parts;
    }

    // Multiplies the term by a part of a factor; ids are the positions of the factor's free labels in the dummies of
    // their group
    void multiply(ClosedTerm &term, const Part &by, std::vector<LabelId> ids, ScalarPool &pool)
    {
      term.coefficient = pool.mul(term.coefficient, by.coefficient);
      for (const Label &dummy : by.group.dummies) {
        auto &dummies = term.groups[dummy.type.group].dummies;
        ids.push_back(static_cast<LabelId>(dummies.size()));
        dummies.push_back(dummy);
      }
      for (TensorFactor factor : by.group.factors) {
        for (Argument &argument : factor.arguments)
          if (auto *label = std::get_if<LabelId>(&argument)) *label = ids[*label];
        term.groups[*group_of(factor)].factors.push_back(std::move(factor));
      }
      if (!by.lorentz_dirac.terms.empty()) term.lorentz_dirac.push_back(by.lorentz_dirac);
    }
  } // namespace

  std::vector<ClosedTerm> close(std::span<const TensorSum> factors, const Theory &theory, ScalarPool &pool)
  {
    for (const TensorSum &factor : factors)
      if (factor.momenta != factors.front().momenta)
        loud_throw("The factors of a product have different momentum names.");

    ClosedTerm one;
    one.coefficient = pool.number(1);
    one.groups.resize(theory.groups.size(), {one.coefficient, {}, {}, {}});
    for (const Label &label : contracted_labels(factors, theory))
      if (is_group(label)) one.groups[label.type.group].dummies.push_back(label);
    const std::vector<TensorTerm> contracted = one.groups;

    std::vector<ClosedTerm> result{std::move(one)};
    const ScalarId zero = pool.number(0);
    for (const TensorSum &factor : factors) {
      std::vector<LabelId> ids; // per free label; of no meaning for Lorentz and Dirac labels
      for (const Label &label : factor.free) {
        if (!is_group(label)) {
          ids.push_back(0);
          continue;
        }
        const auto &labels = contracted[label.type.group].dummies;
        ids.push_back(static_cast<LabelId>(std::ranges::find(labels, label) - labels.begin()));
      }
      const std::vector<Part> parts = split(factor, pool);
      std::vector<ClosedTerm> products;
      products.reserve(result.size() * parts.size());
      for (const ClosedTerm &term : result)
        for (const Part &part : parts)
          if (part.coefficient != zero) multiply(products.emplace_back(term), part, ids, pool);
      result = std::move(products);
    }
    return result;
  }

  std::string to_text(std::span<const ClosedTerm> terms, const ScalarPool &pool, const Theory &theory)
  {
    std::string text;
    for (const ClosedTerm &term : terms) {
      if (!text.empty()) text += "\n";
      text += pool.to_text(term.coefficient);
      for (GroupId id = 0; id < term.groups.size(); ++id)
        if (!term.groups[id].factors.empty())
          text += " | " + theory.groups[id].name + ": " + to_text(TensorSum{{}, {}, {term.groups[id]}}, pool, theory);
      if (!term.lorentz_dirac.empty()) text += " | Lorentz, Dirac:";
      for (const TensorSum &sum : term.lorentz_dirac)
        text += " (" + to_text(sum, pool, theory) + ")";
    }
    return text.empty() ? "0" : text;
  }
} // namespace FunKit
