#include "rules/insert.hpp"

#include <algorithm>
#include <map>
#include <ranges>
#include <string>

#include "../text.hpp"
#include "exceptions.hpp"
#include "tensor/instantiate.hpp"
#include "theory/macros.hpp"
#include "theory/theory.hpp"

namespace FunKit
{
  namespace
  {
    std::vector<FieldIdx> fields_of(const Object &object)
    {
      std::vector<FieldIdx> result;
      for (const LegT &leg : object.legs)
        result.push_back(leg.first);
      return result;
    }

    std::string describe(const Setup &setup, KeyT type, std::span<const FieldIdx> fields)
    {
      return setup.idx_to_type(type) + " of (" +
             join(fields, ", ", [&](FieldIdx field) { return setup.idx_to_field(field); }) + ")";
    }

    // Leg momenta in a message: "the momenta (p, -p)"
    std::string describe(std::span<const Momentum> momenta, const MomentumSpace &space)
    {
      return "the momenta (" +
             join(momenta, ", ", [&](const Momentum &p) { return to_text(momentum_ast(p, space.names)); }) + ")";
    }

    // The rule of an object with these leg momenta
    RuleMatch match_rule(const Setup &setup, const Object &object, std::span<const Momentum> momenta,
                         const MomentumSpace &space, std::span<const std::string> rule_sets)
    {
      const RuleTable &rules = setup.theory->rules;
      if (auto match = rules.match(setup, object, momenta, space, rule_sets)) return std::move(*match);
      const std::vector<FieldIdx> fields = fields_of(object);
      const std::string problem = "No rule for " + describe(setup, object.type, fields);
      if (!rules.find(object.type, fields, rule_sets).empty())
        throw InputError(problem + " applies to " + describe(momenta, space) + ".");
      const std::vector<std::string> sets = rules.sets(object.type, fields);
      if (object.type == ObjectType::Field)
        throw InputError(problem + "; for vanishing fields, add Field = \"none\" to [truncation].");
      if (sets.empty()) throw InputError(problem + "; add a [[rule]].");
      throw InputError(problem + "; add a [[rule]], or list one of the sets '" + join(sets, "', '") +
                       "' in 'rules' of the equation.");
    }

    // The index labels each superindex of the term stands for, one per index of its field
    class LabelTable
    {
    public:
      // The index labels of the open superindices, named v1, a1, ... by their position k, or as given
      LabelTable(const Setup &setup, const RoutedTerm &routed, const ExternalLabels *given = nullptr)
          : theory_(*setup.theory)
      {
        for (std::size_t k = 0; k < routed.externals.size(); ++k) {
          const Idx sidx = std::abs(routed.externals[k].first);
          const FieldIdx field = field_of(routed.term, sidx);
          externals_.push_back(given ? given_labels(setup, *given, sidx, field) : external(field, k + 1));
          labels_[sidx] = externals_.back();
        }
      }

      // Per external leg, its index labels
      const std::vector<std::vector<Label>> &externals() const { return externals_; }
      // Per superindex met so far, without its sign, its index labels
      const std::map<Idx, std::vector<Label>> &all() const { return labels_; }

      // The index labels of a superindex on a leg with the given field
      const std::vector<Label> &of(Idx sidx, FieldIdx field)
      {
        auto it = labels_.find(std::abs(sidx));
        if (it == labels_.end()) {
          std::vector<Label> line;
          for (const IndexKey &type : theory_.field_index_types(field))
            line.push_back({fresh.make(theory_.label_base(type)), type});
          it = labels_.emplace(std::abs(sidx), std::move(line)).first;
        }
        return it->second;
      }

      FreshLabels fresh; ///< for the lines and the dummies of the rules

    private:
      const Theory &theory_;
      std::map<Idx, std::vector<Label>> labels_; // by superindex, without its sign
      std::vector<std::vector<Label>> externals_;

      static FieldIdx field_of(const FTerm &term, Idx sidx)
      {
        for (const Object &object : term)
          for (const LegT &leg : object.legs)
            if (std::abs(leg.second) == std::abs(sidx)) return leg.first;
        loud_throw("The open superindex " + std::to_string(sidx) + " is on no leg.");
      }

      // The index labels given for an open superindex, checked against its field's indices
      std::vector<Label> given_labels(const Setup &setup, const ExternalLabels &given, Idx sidx, FieldIdx field) const
      {
        const auto it = std::ranges::find(given, sidx, [](const auto &entry) { return entry.first; });
        if (it == given.end())
          loud_throw("The open superindex " + std::to_string(sidx) + " has no given index labels.");
        const auto types = theory_.field_index_types(field);
        if (it->second.size() != types.size())
          loud_throw("Superindex " + std::to_string(sidx) + " is given " + std::to_string(it->second.size()) +
                     " index labels, but its field " + setup.idx_to_field(field) + " has " +
                     std::to_string(types.size()) + " indices.");
        for (std::size_t i = 0; i < types.size(); ++i)
          if (!(it->second[i].type == types[i]))
            loud_throw("The given index label '" + it->second[i].name + "' of superindex " + std::to_string(sidx) +
                       " has the wrong index type.");
        return it->second;
      }

      // mu1, a1, and mu1b for a second index with the letter mu
      std::vector<Label> external(FieldIdx field, std::size_t k) const
      {
        std::vector<Label> result;
        std::map<std::string_view, std::size_t> seen;
        for (const IndexKey &type : theory_.field_index_types(field)) {
          const std::string_view base = theory_.label_base(type);
          const std::size_t repeat = seen[base]++;
          std::string name = std::string(base) + std::to_string(k);
          if (repeat > 0) name += static_cast<char>('a' + repeat);
          result.push_back({std::move(name), type});
        }
        return result;
      }
    };

    // The binding of a rule whose leg r is taken by the object leg filler[r]
    Binding bind_rule(const Rule &rule, const Object &object, std::span<const PosIdx> filler,
                      std::span<const Momentum> momenta, const MomentumSpace &space, LabelTable &labels)
    {
      Binding binding{space.names, {}, {}};
      std::size_t count = 0;
      for (const auto &leg : rule.leg_labels)
        count += leg.size();
      binding.labels.resize(count);
      for (std::size_t r = 0; r < filler.size(); ++r) {
        const LegT &leg = object.legs[filler[r]];
        binding.momenta.push_back(momenta[filler[r]]);
        const std::vector<Label> &leg_labels = labels.of(leg.second, leg.first);
        for (std::size_t j = 0; j < leg_labels.size(); ++j)
          binding.labels[rule.leg_labels[r][j]] = leg_labels[j];
      }
      return binding;
    }

    // A basis rule term's dressing at the binding's momenta
    ScalarId dressing(const RuleTerm &term, const Binding &binding, ScalarPool &pool, FreshLabels &fresh)
    {
      TensorSum scalar{term.tensor.momenta, {}, {TensorTerm{*term.dressing, {}, {}, {}}}};
      const TensorSum result = instantiate(scalar, {binding.momentum_names, binding.momenta, {}}, pool, fresh);
      return result.terms.empty() ? pool.number(Rational(0)) : result.terms.front().coefficient;
    }

    TensorSum vertex(const Rule &rule, const Binding &binding, ScalarPool &pool, FreshLabels &fresh)
    {
      TensorSum result{binding.momentum_names, binding.labels, {}};
      for (const RuleTerm &term : rule.terms) {
        // A rule given by an expression has its dressing in the tensor
        const std::optional<ScalarId> factor =
            term.dressing ? std::optional(dressing(term, binding, pool, fresh)) : std::nullopt;
        for (TensorTerm &instance : instantiate(term.tensor, binding, pool, fresh).terms) {
          if (factor) instance.coefficient = pool.mul(*factor, instance.coefficient);
          result.terms.push_back(std::move(instance));
        }
      }
      return result;
    }

    // The propagator, and its match: per object leg its basis leg, and its sign
    PropagatorRef propagator(const Setup &setup, const Object &object, std::span<const Momentum> momenta,
                             const MomentumSpace &space, std::span<const std::string> rule_sets, LabelTable &labels,
                             ScalarPool &pool, RuleMatch &match)
    {
      Object reversed = object;
      std::ranges::reverse(reversed.legs);
      const std::vector<Momentum> reversed_momenta(momenta.rbegin(), momenta.rend());
      const RuleMatch reversed_match = match_rule(setup, reversed, reversed_momenta, space, rule_sets);
      const Rule &rule = *reversed_match.rule;
      const Theory &theory = *setup.theory;
      if (!std::ranges::equal(theory.field_index_types(rule.fields[0]), theory.field_index_types(rule.fields[1])))
        throw InputError(
            "The rule for " + describe(setup, rule.object, rule.fields) +
            " has legs with different indices and cannot be inverted; give the propagator itself with 'expr'.");

      // Basis leg r is the propagator leg at the two-point function's leg 1 - r: reversed leg 1 - l is leg l
      std::vector<PosIdx> filler(2);
      for (PosIdx l = 0; l < 2; ++l)
        filler[1 - reversed_match.legs[1 - l]] = l;
      match = {&rule, {0, 0}, reversed_match.sign};
      for (PosIdx r = 0; r < 2; ++r)
        match.legs[filler[r]] = r;
      // G^{bc} Γ_{ca} = γ^b_a = (-1)^b δ^b_a, so G = -P if the field at basis leg 1 is Grassmann
      if (setup.field_props(object.legs[filler[0]].first).grassmann) match.sign = -match.sign;

      const Binding binding = bind_rule(rule, object, filler, momenta, space, labels);
      PropagatorRef result{&rule, {}, binding.momenta[0], binding.labels};
      for (const RuleTerm &term : rule.terms)
        result.dressings.push_back(dressing(term, binding, pool, labels.fresh));
      return result;
    }

    InsertedDiagram insert_with(const Setup &setup, const RoutedTerm &routed, ScalarPool &pool,
                                const ExternalLabels *given, std::span<const std::string> rule_sets)
    {
      LabelTable labels(setup, routed, given);
      InsertedDiagram result{routed.term.value, routed, {}, {}, labels.externals()};

      int sign = 1;
      for (std::size_t o = 0; o < routed.term.size(); ++o) {
        const Object &object = routed.term[o];
        RuleMatch match = match_rule(setup, object, routed.legs[o], routed.space, rule_sets);
        if (match.rule->inverse) {
          result.factors.push_back(
              propagator(setup, object, routed.legs[o], routed.space, rule_sets, labels, pool, match));
          sign *= match.sign;
          result.matches.push_back(std::move(match));
          continue;
        }
        sign *= match.sign;
        std::vector<PosIdx> filler(object.legs.size());
        for (PosIdx l = 0; l < filler.size(); ++l)
          filler[match.legs[l]] = l;
        const Binding binding = bind_rule(*match.rule, object, filler, routed.legs[o], routed.space, labels);
        try {
          result.factors.push_back(vertex(*match.rule, binding, pool, labels.fresh));
        } catch (const InputError &error) {
          throw InputError("The rule for " + describe(setup, object.type, fields_of(object)) + " at " +
                           describe(routed.legs[o], routed.space) + ": " + error.what());
        }
        result.matches.push_back(std::move(match));
      }
      result.coefficient = result.coefficient * Rational(sign);
      result.labels = labels.all();
      return result;
    }
  } // namespace

  std::vector<Label> index_labels(const InsertedDiagram &diagram)
  {
    std::vector<Label> labels;
    const auto add = [&](const Label &label) {
      if (std::ranges::none_of(labels, [&](const Label &known) { return known.name == label.name; }))
        labels.push_back(label);
    };
    for (const auto &[sidx, indices] : diagram.labels)
      for (const Label &index : indices)
        add(index);
    for (const Factor &factor : diagram.factors)
      if (const auto *sum = std::get_if<TensorSum>(&factor))
        for (const TensorTerm &term : sum->terms)
          for (const Label &dummy : term.dummies)
            add(dummy);
    return labels;
  }

  InsertedDiagram insert(const Setup &setup, const RoutedTerm &routed, ScalarPool &pool)
  {
    return insert_with(setup, routed, pool, nullptr, {});
  }

  InsertedDiagram insert(const Setup &setup, const RoutedTerm &routed, ScalarPool &pool,
                         const ExternalLabels &externals, std::span<const std::string> rule_sets)
  {
    return insert_with(setup, routed, pool, &externals, rule_sets);
  }
} // namespace FunKit
