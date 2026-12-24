#include <algorithm>
#include <functional>
#include <iterator>
#include <map>
#include <set>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "../text.hpp"
#include "theory/elaborate.hpp"
#include "theory/theory.hpp"

namespace FunKit
{
  // Resolves the tensor calls of one monomial: which form of its head each call has, and the types of the labels
  class Elaborator::TermBuilder
  {
  public:
    TermBuilder(Elaborator &elaborator, const Monomial &monomial)
        : elaborator_(elaborator), monomial_(monomial), in_(", in '" + elaborator.expression_ + "'.")
    {
    }

    TensorTerm build()
    {
      for (const Ast *ast : monomial_.calls)
        calls_.push_back(read_call(*ast));
      count_labels();
      determine_forms();
      check_components();
      return make_term();
    }

  private:
    // A form a call may have. A form of a group may be called with the group's name in front.
    struct Candidate {
      PosIdx form;
      bool prefixed;
    };
    struct Call {
      const Ast *ast;
      const Head *head;
      std::vector<Candidate> candidates; // the forms not ruled out yet
      std::span<const Ast> args() const { return {ast->children.begin() + 1, ast->children.end()}; }
      const Slot &slot(const Candidate &c, std::size_t i) const { return head->forms[c.form].slots[i]; }
      const Ast &arg(const Candidate &c, std::size_t i) const { return args()[i + (c.prefixed ? 1 : 0)]; }
      std::size_t slot_count(const Candidate &c) const { return head->forms[c.form].slots.size(); }
    };

    const Theory &theory() const { return elaborator_.theory_; }
    const std::vector<Label> &free_labels() const { return elaborator_.context_.labels; }
    [[noreturn]] void fail(const std::string &message) const { elaborator_.fail(message + in_); }

    // The monomial as text, for errors
    std::string term_text() const
    {
      const ScalarPool &pool = elaborator_.pool_;
      std::vector<Ast> factors;
      if (monomial_.coefficient != elaborator_.pool_.number(1)) factors.push_back(pool.to_ast(monomial_.coefficient));
      for (const Ast *call : monomial_.calls)
        factors.push_back(*call);
      if (factors.empty()) return "1";
      if (factors.size() == 1) return to_text(factors.front());
      return to_text(Ast{AstKind::Times, "", std::move(factors), 0});
    }

    // Calls visit(name, type) for each label of a call, slot by slot, with the type it has in form c. The forms of a
    // head agree on which slots hold indices.
    template <typename Visit> static void for_labels(const Call &call, const Candidate &c, const Visit &visit)
    {
      for (std::size_t i = 0; i < call.slot_count(c); ++i)
        if (call.slot(c, i).kind == SlotKind::Index && call.arg(c, i).kind == AstKind::Symbol)
          visit(call.arg(c, i).text, call.slot(c, i).index);
    }

    // ---- 1. The forms each call can have by the shape of its arguments

    Call read_call(const Ast &ast) const
    {
      Call call{&ast, elaborator_.find_head(ast.children.front().text), {}};
      const std::vector<Candidate> forms = forms_by_count(call);
      std::ranges::copy_if(forms, std::back_inserter(call.candidates),
                           [&](const Candidate &c) { return !misplaced_argument(call, c); });
      if (call.candidates.empty()) fail_shape(call, forms);

      // Labels with '$' are made by macros only
      for_labels(call, call.candidates.front(), [&](const std::string &name, const IndexKey &) {
        if (elaborator_.written_dollar_names_.contains(name))
          fail("The label '" + name + "' contains '$', which is reserved for the dummies of macros");
      });
      return call;
    }

    // The forms with as many slots as the call has arguments, and the right group in front
    std::vector<Candidate> forms_by_count(const Call &call) const
    {
      const std::span<const Ast> args = call.args();
      std::vector<Candidate> result;
      for (PosIdx f = 0; f < call.head->forms.size(); ++f) {
        const HeadForm &form = call.head->forms[f];
        if (args.size() == form.slots.size()) result.push_back({f, false});
        if (form.group && args.size() == form.slots.size() + 1 && args[0].kind == AstKind::Symbol &&
            args[0].text == theory().groups[*form.group].name)
          result.push_back({f, true});
      }
      return result;
    }

    // The first argument in an index slot that is neither a label nor a component number; null if there is none
    const Ast *misplaced_argument(const Call &call, const Candidate &c) const
    {
      for (std::size_t i = 0; i < call.slot_count(c); ++i) {
        const Ast &arg = call.arg(c, i);
        if (call.slot(c, i).kind != SlotKind::Index || arg.kind == AstKind::Integer) continue;
        if (arg.kind != AstKind::Symbol || theory().find_group(arg.text)) return &arg;
      }
      return nullptr;
    }

    // The error for a call that has none of its head's forms; `forms` are those with the right number of slots
    [[noreturn]] void fail_shape(const Call &call, const std::vector<Candidate> &forms) const
    {
      std::set<std::size_t> counts; // the numbers of arguments the head takes
      for (const HeadForm &form : call.head->forms) {
        counts.insert(form.slots.size());
        if (form.group) counts.insert(form.slots.size() + 1);
      }
      if (!counts.contains(call.args().size())) {
        std::string listed;
        std::size_t i = 0;
        for (const std::size_t count : counts)
          listed += (i++ == 0 ? "" : i == counts.size() ? " or " : ", ") + std::to_string(count);
        fail("'" + call.head->name + "' takes " + listed + " arguments, but is called with " +
             std::to_string(call.args().size()));
      }
      const Ast *group = nullptr, *no_index = nullptr;
      for (const Candidate &c : forms)
        if (const Ast *arg = misplaced_argument(call, c)) (arg->kind == AstKind::Symbol ? group : no_index) = arg;
      if (group) fail("'" + group->text + "' is a group, not an index label");
      if (no_index)
        fail("'" + to_text(*no_index) + "' in '" + to_text(*call.ast) +
             "' is neither an index label nor a component number");
      fail("The first argument of '" + to_text(*call.ast) + "' must be a group");
    }

    // ---- 2. Each free label exactly once, every other label exactly twice

    void count_labels()
    {
      std::map<std::string, int> counts;
      for (const Call &call : calls_)
        for_labels(call, call.candidates.front(), [&](const std::string &name, const IndexKey &) {
          if (counts[name]++ == 0) labels_.push_back(name);
        });
      const auto times = [](int count) {
        return count == 1 ? std::string("once") : count == 2 ? std::string("twice") : std::to_string(count) + " times";
      };
      for (const Label &label : free_labels()) {
        const int count = counts.contains(label.name) ? counts.at(label.name) : 0;
        if (count == 0) fail("The term '" + term_text() + "' lacks the free label '" + label.name + "'");
        if (count > 1)
          fail("The free label '" + label.name + "' appears " + times(count) + " in '" + term_text() + "'");
      }
      for (const std::string &name : labels_) {
        const int count = counts.at(name);
        if (count == 2 || std::ranges::find(free_labels(), name, &Label::name) != free_labels().end()) continue;
        fail("The label '" + name + "' appears " + times(count) + " in '" + term_text() +
             "'; a label that is not free must appear twice");
      }
    }

    // ---- 3. One form for each call, and one type for each label

    // Each label has a set of possible types, a free label just its own. Drop the forms that do not fit them, narrow
    // them to what the remaining forms allow, and repeat until nothing changes. Where the labels leave several forms,
    // component numbers choose, and it starts again.
    void determine_forms()
    {
      for (const Label &label : free_labels())
        types_[label.name] = {label.type};
      do
        while (narrow_by_labels()) {
        }
      while (narrow_by_components());
      for (const Call &call : calls_)
        if (call.candidates.size() > 1) fail_ambiguous(call);
    }

    // Goes through the calls once; returns whether the possible types of a label changed
    bool narrow_by_labels()
    {
      bool changed = false;
      for (Call &call : calls_) {
        std::erase_if(call.candidates, [&](const Candidate &c) { return !labels_fit(call, c); });
        if (call.candidates.empty()) fail_labels(call);

        std::map<std::string, std::vector<IndexKey>> allowed;
        for (const Candidate &c : call.candidates)
          for_labels(call, c, [&](const std::string &name, const IndexKey &type) {
            auto &types = allowed[name];
            if (std::ranges::find(types, type) == types.end()) types.push_back(type);
          });
        for (auto &[name, types] : allowed) {
          const auto [it, added] = types_.try_emplace(name, types);
          if (!added && types.size() >= it->second.size()) continue;
          it->second = std::move(types);
          changed = true;
        }
      }
      return changed;
    }

    bool labels_fit(const Call &call, const Candidate &c) const
    {
      bool fit = true;
      for_labels(call, c, [&](const std::string &name, const IndexKey &type) {
        const auto it = types_.find(name);
        if (it != types_.end() && std::ranges::find(it->second, type) == it->second.end()) fit = false;
      });
      return fit;
    }

    // Keeps only the forms whose slots can hold the component numbers, if there are any; returns whether some went
    bool narrow_by_components()
    {
      bool narrowed = false;
      for (Call &call : calls_) {
        const auto fit = [&](const Candidate &c) { return components_fit(call, c); };
        if (call.candidates.size() > 1 && std::ranges::any_of(call.candidates, fit))
          narrowed |= std::erase_if(call.candidates, std::not_fn(fit)) > 0;
      }
      return narrowed;
    }

    bool components_fit(const Call &call, const Candidate &c) const
    {
      for (std::size_t i = 0; i < call.slot_count(c); ++i) {
        const Slot &slot = call.slot(c, i);
        const Ast &arg = call.arg(c, i);
        if (slot.kind == SlotKind::Index && arg.kind == AstKind::Integer &&
            !component_fits(slot.index, Rational::parse(arg.text)))
          return false;
      }
      return true;
    }

    // Whether a slot of this type takes this component
    bool component_fits(const IndexKey &type, const Rational &value) const
    {
      switch (type.space) {
      case IndexSpace::Lorentz:
        return value == 0 && theory().spacetime.heat_bath;
      case IndexSpace::Dirac:
        return false;
      case IndexSpace::Group:
        return theory().groups[type.group].explicit_components && 1 <= value && value <= dimension(type);
      }
      return false;
    }

    // The dimension of an explicit group's representation, which is a number
    Rational dimension(const IndexKey &type) const
    {
      return elaborator_.pool_.node(theory().groups[type.group].representations[type.representation].dimension).number;
    }

    // The error for a call none of whose forms fits the types of its labels
    [[noreturn]] void fail_labels(const Call &call) const
    {
      std::vector<std::string> known;
      for (const Ast &arg : call.args()) {
        if (arg.kind != AstKind::Symbol) continue;
        const auto it = types_.find(arg.text);
        if (it == types_.end() || it->second.size() != 1) continue;
        std::string text = arg.text + " is " + theory().describe(it->second.front());
        if (std::ranges::find(known, text) == known.end()) known.push_back(std::move(text));
      }
      fail("No form of '" + call.head->name + "' fits '" + to_text(*call.ast) + "'" +
           (known.empty() ? "" : " (" + join(known, ", ") + ")"));
    }

    // The error for a call that several forms fit
    [[noreturn]] void fail_ambiguous(const Call &call) const
    {
      std::vector<std::string> groups;
      for (const Candidate &c : call.candidates)
        if (const auto group = call.head->forms[c.form].group;
            group && std::ranges::find(groups, theory().groups[*group].name) == groups.end())
          groups.push_back(theory().groups[*group].name);
      if (groups.size() == call.candidates.size()) {
        Ast example = *call.ast;
        example.children.insert(example.children.begin() + 1, Ast{AstKind::Symbol, groups.front(), {}, 0});
        fail("'" + to_text(*call.ast) + "' fits forms of several groups (" + join(groups, ", ") +
             "); name the group in front, e.g. " + to_text(example));
      }
      fail("The types of the labels of '" + to_text(*call.ast) +
           "' are not determined; connect them to labels of known type, or name the group in front");
    }

    // ---- 4. Components: 0 in a Lorentz slot with a heat bath, 1..dim in a slot of an explicit group

    void check_components() const
    {
      for (const Call &call : calls_) {
        const Candidate &c = call.candidates.front();
        for (std::size_t i = 0; i < call.slot_count(c); ++i) {
          const Ast &arg = call.arg(c, i);
          const Slot &slot = call.slot(c, i);
          if (slot.kind == SlotKind::Index && arg.kind == AstKind::Integer &&
              !component_fits(slot.index, Rational::parse(arg.text)))
            fail_component(call, arg.text, slot.index);
        }
      }
    }

    // The error for a component that a slot of this type does not take
    [[noreturn]] void fail_component(const Call &call, const std::string &value, const IndexKey &type) const
    {
      const std::string component = "The component " + value + " in '" + to_text(*call.ast) + "'";
      switch (type.space) {
      case IndexSpace::Lorentz:
        if (Rational::parse(value) != 0)
          fail(component + " is not allowed: a Lorentz slot takes only 0, the heat-bath direction");
        fail(component + " needs heat_bath = true, since 0 is the heat-bath direction");
      case IndexSpace::Dirac:
        fail(component + " is not allowed: a Dirac slot takes no components");
      case IndexSpace::Group:
        break;
      }
      const Group &group = theory().groups[type.group];
      if (!group.explicit_components)
        fail(component + " needs a group with explicit = true, which '" + group.name + "' is not");
      fail(component + " is not between 1 and " + dimension(type).to_string());
    }

    // ---- 5. The term

    // Free labels have their place in the context, dummies come after them in the order they appear
    TensorTerm make_term()
    {
      TensorTerm term{monomial_.coefficient, {}, {}, {}};
      std::map<std::string, LabelId> ids;
      for (const Label &label : free_labels())
        ids.emplace(label.name, static_cast<LabelId>(ids.size()));
      for (const std::string &name : labels_)
        if (ids.try_emplace(name, static_cast<LabelId>(ids.size())).second)
          term.dummies.push_back({name, types_.at(name).front()});

      for (const Call &call : calls_) {
        const Candidate &c = call.candidates.front();
        TensorFactor factor{call.head, c.form, {}};
        for (std::size_t i = 0; i < call.slot_count(c); ++i) {
          const Ast &arg = call.arg(c, i);
          switch (call.slot(c, i).kind) {
          case SlotKind::Index:
            if (arg.kind == AstKind::Integer)
              factor.arguments.emplace_back(Component{Rational::parse(arg.text).num()});
            else
              factor.arguments.emplace_back(ids.at(arg.text));
            break;
          case SlotKind::Momentum: {
            // Equal momenta share one entry
            Momentum momentum = elaborator_.momentum_of(arg);
            auto it = std::ranges::find(term.momenta, momentum);
            if (it == term.momenta.end()) it = term.momenta.insert(term.momenta.end(), std::move(momentum));
            factor.arguments.emplace_back(MomentumId{static_cast<PosIdx>(it - term.momenta.begin())});
            break;
          }
          default:
            fail("The tensor '" + call.head->name + "' has a slot that tensor sums cannot hold");
          }
        }
        term.factors.push_back(std::move(factor));
      }
      return term;
    }

    Elaborator &elaborator_;
    const Monomial &monomial_;
    const std::string in_; // the end of every error message

    std::vector<Call> calls_;                            // in the order written
    std::vector<std::string> labels_;                    // each once, in the order they appear
    std::map<std::string, std::vector<IndexKey>> types_; // the types each label can have
  };

  TensorTerm Elaborator::term_of(const Monomial &monomial) { return TermBuilder(*this, monomial).build(); }
} // namespace FunKit
