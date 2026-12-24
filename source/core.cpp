#include "core.hpp"

#include "exceptions.hpp"
#include "text.hpp"
#include <algorithm>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <optional>

namespace FunKit
{
  void Truncation::update_max_sizes()
  {
    m_max_truncation_size.clear();
    m_max_truncation_size.resize(m_truncation_table.size(), 0);
    for (size_t i = 0; i < m_truncation_table.size(); ++i) {
      // If there are no truncation rules for this type, set the max size to the maximum possible value
      if (m_truncation_table[i].empty()) {
        m_max_truncation_size[i] = std::numeric_limits<KeyT>::max();
        continue;
      }
      for (const auto &rule : m_truncation_table[i]) {
        m_max_truncation_size[i] = std::max(m_max_truncation_size[i], static_cast<KeyT>(rule.size()));
      }
    }
  }

  void Truncation::update_order_truncation_table()
  {
    m_order_truncation_table.clear();
    m_order_truncation_table.resize(m_truncation_table.size() - 1);
    // The first entry corresponds to the Field type, which is handled separately
    for (size_t type_idx = 0; type_idx < m_truncation_table.size() - 1; ++type_idx) {
      if (m_max_truncation_size[1 + type_idx] == 0) {
        // This type is fully truncated, so we add one empty rule
        m_order_truncation_table[type_idx].push_back({std::vector<FieldIdx>{}});
      } else if (m_max_truncation_size[1 + type_idx] < std::numeric_limits<KeyT>::max()) {
        m_order_truncation_table[type_idx].resize(m_max_truncation_size[1 + type_idx]);
        for (Idx order = 1; order <= m_max_truncation_size[1 + type_idx]; ++order) {
          // Filter the truncation rules for the given type index based on the specified order
          std::vector<std::vector<FieldIdx>> filtered_rules;
          for (const auto &rule : m_truncation_table[1 + type_idx]) {
            if (rule.size() == static_cast<size_t>(order)) {
              filtered_rules.push_back(rule);
            }
          }

          // Now build all distinct permutations of the filtered rules
          std::vector<std::vector<FieldIdx>> distinct_permutations;
          for (const auto &rule : filtered_rules) {
            std::vector<FieldIdx> perm = rule;
            do {
              distinct_permutations.push_back(perm);
            } while (std::next_permutation(perm.begin(), perm.end()));
          }

          // If the order is empty, we should add an empty rule to represent the fully truncated case
          if (distinct_permutations.empty()) distinct_permutations.emplace_back();

          m_order_truncation_table[type_idx][order - 1] = std::move(distinct_permutations);
        }
      } else {
        // If it's unrestricted, just keep it empty.
      }
    }
  }

  void Truncation::initialize(const Setup &setup)
  {
    // Wipe the truncation table and resize it to accommodate all object types plus the predefined correlation functions
    m_truncation_table.clear();
    m_max_truncation_size.clear();
    m_order_truncation_table.clear();
    m_truncation_table.resize(setup.objects.size() + 1 + predef_correlation_functions);

    // Precompute all ordered field pairs, used to expand 2pt functions of unrestricted types
    m_all_field_pairs.clear();
    const auto fields = setup.all_fields();
    m_all_field_pairs.reserve(fields.size() * fields.size());
    for (const auto f1 : fields)
      for (const auto f2 : fields)
        m_all_field_pairs.push_back({f1, f2});

    finalized = false;
  }

  void Truncation::add_rule(KeyT type_idx, std::vector<FieldIdx> field_indices)
  {
    if (finalized) loud_throw("Cannot add a rule to a finalized Truncation object.");
    if (m_truncation_table.empty()) loud_throw("truncation table is empty, call initialize() first.");
    for (const auto field_idx : field_indices)
      if (field_idx == AnyField) throw InputError("Truncation rules must not contain AnyField.");
    if (type_idx == ObjectType::Field) {
      if (field_indices.size() > 1) throw InputError("A truncation rule for Field has more than one field.");
      auto &rules = m_truncation_table[0];
      if (!rules.empty() && field_indices.empty() != rules.front().empty())
        throw InputError("The empty truncation rule for Field (no fields) cannot be combined with other rules.");
      if (std::find(rules.begin(), rules.end(), field_indices) == rules.end())
        rules.emplace_back(std::move(field_indices));
    } else if (type_idx >= 0 && 1 + type_idx < std::ssize(m_truncation_table)) {
      // Rules are stored sorted; rules differing only by ordering are the same rule
      std::sort(field_indices.begin(), field_indices.end());
      auto &rules = m_truncation_table[1 + type_idx];
      // An empty rule means "nothing is accepted" and must be the only rule of its type
      if (!rules.empty() && field_indices.empty() != rules.front().empty())
        throw InputError(
            "An empty truncation rule (nothing accepted) cannot be combined with other rules of the object type.");
      if (std::find(rules.begin(), rules.end(), field_indices) == rules.end())
        rules.emplace_back(std::move(field_indices));
    } else
      loud_throw("Unknown object type index: " + std::to_string(type_idx));
  }

  void Truncation::finalize()
  {
    if (m_truncation_table.empty()) loud_throw("Truncation is not initialized, call initialize() before finalizing.");
    if (finalized) loud_throw("Truncation object is already finalized.");
    update_max_sizes();
    update_order_truncation_table();
    finalized = true;
  }

  Truncation Truncation::extended(const std::vector<ObjectFields> &rules) const
  {
    if (!finalized) loud_throw("Cannot extend a non-finalized Truncation object.");
    Truncation result = *this;
    result.finalized = false;
    for (const auto &[type_idx, fields] : rules) {
      const auto &existing = truncation_rules(type_idx);
      if (existing.empty()) loud_throw("The object type " + std::to_string(type_idx) + " is unrestricted already.");
      auto &extended = result.m_truncation_table[type_idx == ObjectType::Field ? 0 : 1 + type_idx];
      if (extended.front().empty()) extended.clear();
      result.add_rule(type_idx, fields);
    }
    result.finalize();
    return result;
  }

  bool Truncation::in_truncation(const Object &object) const
  {
    if (!finalized) loud_throw("Cannot query a non-finalized Truncation object.");

    // Extract the type index and field indices from the object, and sort the field indices for comparison
    const KeyT type_idx = object.type;
    std::vector<FieldIdx> field_indices;
    field_indices.reserve(object.legs.size());
    for (const auto &leg : object.legs) {
      if (leg.first == AnyField) return true; // AnyField is always allowed
      field_indices.emplace_back(leg.first);
    }
    std::sort(field_indices.begin(), field_indices.end());

    if (type_idx == ObjectType::Field) {
      if (m_truncation_table[0].empty()) return true; // No truncation rules means all are allowed
      for (const auto &rule : m_truncation_table[0]) {
        if (rule == field_indices) return true;
      }
    } else if (type_idx >= 0 && 1 + type_idx < std::ssize(m_truncation_table)) {
      if (m_truncation_table[1 + type_idx].empty()) return true; // No truncation rules means all are allowed
      // Rules are stored sorted, so the query must be sorted as well
      for (const auto &rule : m_truncation_table[1 + type_idx]) {
        if (rule == field_indices) return true;
      }
    } else {
      loud_throw("Unknown object type index: " + std::to_string(type_idx));
    }
    return false;
  }

  Idx Truncation::max_truncation(KeyT type_idx) const
  {
    if (!finalized) loud_throw("Cannot query a non-finalized Truncation object.");
    if (type_idx == ObjectType::Field) return 1;
    if (type_idx < 0 || type_idx >= std::ssize(m_truncation_table) - 1)
      loud_throw("Unknown object type index: " + std::to_string(type_idx));
    return m_max_truncation_size[1 + type_idx];
  }

  const std::vector<std::vector<FieldIdx>> &Truncation::truncation_rules(KeyT type_idx) const
  {
    if (!finalized) loud_throw("Cannot query a non-finalized Truncation object.");
    if (type_idx == ObjectType::Field) return m_truncation_table[0];
    if (type_idx < 0 || type_idx >= std::ssize(m_truncation_table) - 1)
      loud_throw("Unknown object type index: " + std::to_string(type_idx));
    return m_truncation_table[1 + type_idx];
  }

  bool Truncation::has_rules(KeyT type_idx, Idx order) const
  {
    const auto &rules = truncation_rules(type_idx, order);
    // An empty list means "unrestricted"; a single empty rule means "nothing accepted at this order"
    return !rules.empty() && !rules.front().empty();
  }

  const std::vector<std::vector<FieldIdx>> &Truncation::truncation_rules(KeyT type_idx, Idx order) const
  {
    static const std::vector<std::vector<FieldIdx>> empty_list_of_empty_list(1, std::vector<FieldIdx>{});
    static const std::vector<std::vector<FieldIdx>> empty_list;
    if (!finalized) loud_throw("Cannot query a non-finalized Truncation object.");
    if (type_idx == ObjectType::Field) {
      if (order == 1)
        return m_truncation_table[0];
      else
        return empty_list_of_empty_list; // Fields only exist at order 1: nothing is accepted
    }
    if (type_idx < 0 || type_idx >= std::ssize(m_truncation_table) - 1)
      loud_throw("Unknown object type index: " + std::to_string(type_idx));

    if (order < 1 || order > m_max_truncation_size[1 + type_idx])
      return empty_list_of_empty_list; // Orders outside the truncation: nothing is accepted

    if (m_max_truncation_size[1 + type_idx] == std::numeric_limits<KeyT>::max())
      return empty_list; // Return an empty vector for unrestricted types

    return m_order_truncation_table[type_idx][order - 1];
  }

  const std::vector<std::vector<FieldIdx>> &Truncation::all_field_pairs() const
  {
    if (!finalized) loud_throw("Cannot query a non-finalized Truncation object.");
    return m_all_field_pairs;
  }

  void Symmetries::add(Symmetry sym)
  {
    if (finalized) loud_throw("Cannot add a symmetry to a finalized Symmetries object.");
    if (sym.factor && *sym.factor != 1 && *sym.factor != -1)
      throw InputError("Symmetry factor must be +1 or -1, got " + std::to_string(*sym.factor) + ".");
    if (sym.cycles.empty()) throw InputError("A symmetry must contain at least one cycle.");

    // Every superindex must be a positive external-leg index, every cycle non-trivial,
    // and the cycles of one symmetry must be disjoint.
    std::vector<Idx> seen;
    for (const auto &cycle : sym.cycles) {
      if (cycle.size() < 2) throw InputError("A symmetry cycle must contain at least two legs.");
      for (const Idx sidx : cycle) {
        if (sidx <= 0) throw InputError("Symmetry superindices must be positive, got " + std::to_string(sidx) + ".");
        if (std::find(seen.begin(), seen.end(), sidx) != seen.end())
          throw InputError("Symmetry superindex " + std::to_string(sidx) + " appears in more than one cycle.");
        seen.push_back(sidx);
      }
    }

    m_symmetries.push_back(std::move(sym));
  }

  void Symmetries::add_exchange(std::vector<Idx> sidxs)
  {
    if (finalized) loud_throw("Cannot add a symmetry to a finalized Symmetries object.");
    if (sidxs.size() < 2) throw InputError("A symmetry exchange must contain at least two legs.");
    std::sort(sidxs.begin(), sidxs.end());
    if (sidxs.front() <= 0)
      throw InputError("Symmetry superindices must be positive, got " + std::to_string(sidxs.front()) + ".");
    if (const auto twice = std::adjacent_find(sidxs.begin(), sidxs.end()); twice != sidxs.end())
      throw InputError("Symmetry superindex " + std::to_string(*twice) + " appears twice in an exchange.");
    m_exchanges.push_back(std::move(sidxs));
  }

  void Symmetries::finalize()
  {
    if (finalized) loud_throw("Symmetries object is already finalized.");
    // Drop exact duplicates while preserving order
    std::vector<Symmetry> unique;
    for (auto &sym : m_symmetries)
      if (std::find(unique.begin(), unique.end(), sym) == unique.end()) unique.push_back(std::move(sym));
    m_symmetries = std::move(unique);
    finalized = true;
  }

  bool Symmetries::empty() const
  {
    if (!finalized) loud_throw("Cannot query a non-finalized Symmetries object.");
    return m_symmetries.empty() && m_exchanges.empty();
  }

  std::size_t Symmetries::size() const
  {
    if (!finalized) loud_throw("Cannot query a non-finalized Symmetries object.");
    return m_symmetries.size() + m_exchanges.size();
  }

  const std::vector<Symmetry> &Symmetries::all() const
  {
    if (!finalized) loud_throw("Cannot query a non-finalized Symmetries object.");
    return m_symmetries;
  }

  namespace
  {
    // The field on the legs with these superindices. They must be open and all carry it: a permutation of superindices
    // across fields can never relate equal terms. `what` names the superindices in errors.
    FieldIdx common_field(const Setup &setup, const std::vector<LegT> &external_legs, const std::vector<Idx> &sidxs,
                          const std::string &what)
    {
      std::optional<FieldIdx> field;
      for (const Idx sidx : sidxs) {
        bool found = false;
        for (const auto &leg : external_legs) {
          if (std::abs(leg.second) != sidx) continue;
          found = true;
          if (!field) field = leg.first;
          if (leg.first != *field)
            throw InputError(what + " mixes legs of different fields (" + setup.idx_to_field(*field) + ", " +
                             setup.idx_to_field(leg.first) + ").");
        }
        if (!found)
          throw InputError(what + " names superindex " + std::to_string(sidx) + ", which is not open in the equation.");
      }
      return field.value();
    }
  } // namespace

  std::vector<std::vector<Idx>> Symmetries::exchange_groups(const Setup &setup,
                                                            const std::vector<LegT> &external_legs) const
  {
    if (!finalized) loud_throw("Cannot build a non-finalized Symmetries object.");
    std::vector<std::vector<Idx>> groups;
    for (std::vector<Idx> sidxs : m_exchanges) {
      common_field(setup, external_legs, sidxs, "A symmetry exchange");
      unite(groups, std::move(sidxs));
    }
    return groups;
  }

  void unite(std::vector<std::vector<Idx>> &groups, std::vector<Idx> sidxs)
  {
    std::erase_if(groups, [&](const std::vector<Idx> &group) {
      if (std::find_first_of(group.begin(), group.end(), sidxs.begin(), sidxs.end()) == group.end()) return false;
      sidxs.insert(sidxs.end(), group.begin(), group.end());
      return true;
    });
    std::sort(sidxs.begin(), sidxs.end());
    sidxs.erase(std::unique(sidxs.begin(), sidxs.end()), sidxs.end());
    groups.push_back(std::move(sidxs));
  }

  std::vector<CompiledSymmetry> Symmetries::build(const Setup &setup, const std::vector<LegT> &external_legs) const
  {
    if (!finalized) loud_throw("Cannot build a non-finalized Symmetries object.");

    // The superindices that move, and each symmetry as a permutation of their positions in this list
    std::vector<Idx> sidxs;
    std::vector<int> signs; // of permuting the Grassmann legs, per symmetry
    for (const auto &sym : m_symmetries) {
      signs.push_back(1);
      for (const auto &cycle : sym.cycles) {
        const FieldIdx field = common_field(setup, external_legs, cycle, "A symmetry cycle");
        if (setup.field_props(field).grassmann && cycle.size() % 2 == 0) signs.back() = -signs.back();
        sidxs.insert(sidxs.end(), cycle.begin(), cycle.end());
      }
    }
    std::sort(sidxs.begin(), sidxs.end());
    sidxs.erase(std::unique(sidxs.begin(), sidxs.end()), sidxs.end());

    using Permutation = std::vector<std::size_t>;
    const auto position = [&](Idx sidx) {
      return static_cast<std::size_t>(std::lower_bound(sidxs.begin(), sidxs.end(), sidx) - sidxs.begin());
    };
    const auto compile = [&](const Permutation &permutation, int factor) {
      CompiledSymmetry compiled{{}, factor};
      for (std::size_t i = 0; i < sidxs.size(); ++i)
        if (permutation[i] != i) compiled.rules.emplace_back(sidxs[i], sidxs[permutation[i]]);
      return compiled;
    };

    Permutation identity(sidxs.size());
    std::iota(identity.begin(), identity.end(), std::size_t{0});
    std::map<Permutation, int> factors = {{identity, 1}};
    std::vector<Permutation> elements = {identity}; // the keys of `factors`, in the order they were found

    // Adds an element, or checks its factor if it is known
    const auto add_element = [&](const Permutation &permutation, int factor) {
      const auto [it, is_new] = factors.emplace(permutation, factor);
      if (!is_new && it->second != factor)
        throw InputError("The symmetries contradict each other: together they give both factors, 1 and -1, to " +
                         to_text(compile(permutation, factor)) + ".");
      if (is_new) elements.push_back(permutation);
      if (elements.size() > max_group_size)
        throw InputError("The symmetries generate more than " + std::to_string(max_group_size) +
                         " permutations. If all permutations of some legs are symmetries, give them as an " +
                         "'exchange' instead.");
      return is_new;
    };

    std::vector<std::pair<Permutation, int>> generators;
    for (std::size_t s = 0; s < m_symmetries.size(); ++s) {
      const Symmetry &sym = m_symmetries[s];
      const int sign = sym.factor.value_or(signs[s]);
      Permutation permutation = identity;
      for (const auto &cycle : sym.cycles) // (a b c) -> a->b, b->c, c->a
        for (std::size_t k = 0; k < cycle.size(); ++k)
          permutation[position(cycle[k])] = position(cycle[(k + 1) % cycle.size()]);
      if (!add_element(permutation, sign)) continue; // follows from the previous ones

      generators.emplace_back(std::move(permutation), sign);
      // Multiply by the generators until nothing new appears; `elements` grows meanwhile
      for (std::size_t e = 0; e < elements.size(); ++e)
        for (const auto &[generator, factor] : generators) {
          Permutation product = elements[e];
          for (std::size_t &image : product)
            image = generator[image];
          add_element(product, factors.at(elements[e]) * factor);
        }
    }

    std::vector<CompiledSymmetry> compiled;
    compiled.reserve(elements.size() - 1);
    for (std::size_t e = 1; e < elements.size(); ++e)
      compiled.push_back(compile(elements[e], factors.at(elements[e])));
    return compiled;
  }

  std::string to_text(const CompiledSymmetry &symmetry)
  {
    if (symmetry.rules.empty()) return "the identity";
    return join(symmetry.rules, ", ",
                [](const auto &rule) { return std::to_string(rule.first) + " -> " + std::to_string(rule.second); });
  }

  std::string sidx_to_string(KeyT _idx)
  {
    if (_idx == 0) loud_throw("Got zero index while parsing");

    bool pos = _idx > 0;
    KeyT idx = pos ? _idx : -1 * _idx;

    // Just go through the alphabet
    char pref = 'a' + ((idx - 1) % 26);
    std::string out = pos ? "" : "-";
    out += std::string(1, pref);
    if (idx > 26) out += std::to_string(idx - 26);
    return out;
  }

  bool Setup::is_correlation_function(KeyT type_idx) const
  {
    return type_idx >= 0 && type_idx < correlation_function_end;
  }
  bool Setup::is_ordered_object(KeyT type_idx) const { return type_idx >= 0 && type_idx < ordered_object_end; }
  bool Setup::is_indexed_object(KeyT type_idx) const { return type_idx >= -5 && type_idx < indexed_object_end; }
  bool Setup::is_noncommuting_object(KeyT type_idx) const
  {
    return type_idx == ObjectType::Field || type_idx == ObjectType::FDOp || is_correlation_function(type_idx);
  }

  void Setup::finalize_fields()
  {
    // Field names must be unique (field_to_idx returns the first match) and may not shadow AnyField
    std::vector<std::string> names;
    for (const auto *fields : {&commuting_fields, &grassmann_fields})
      for (const auto &[first, second] : *fields)
        for (const auto *field : {&first, &second})
          if (!field->name.empty()) names.push_back(field->name);
    std::sort(names.begin(), names.end());
    if (const auto dup = std::adjacent_find(names.begin(), names.end()); dup != names.end())
      throw InputError("The field name '" + *dup + "' is declared more than once.");
    if (std::binary_search(names.begin(), names.end(), "AnyField"))
      throw InputError("'AnyField' is reserved and cannot be used as a field name.");

    // Both partners of a pair carry the same statistics; Default follows the Grassmann parity
    const auto fermi = [](const std::pair<Field, Field> &pair, bool grassmann) {
      const auto &[first, second] = pair;
      if (!second.name.empty() && first.statistics != second.statistics)
        throw InputError("The partners " + first.name + " and " + second.name + " must have the same statistics.");
      if (first.statistics == Statistics::Default) return grassmann;
      return first.statistics == Statistics::Fermi;
    };

    m_field_props.assign(2 * (commuting_fields.size() + grassmann_fields.size()), FieldProps{});
    const auto fill = [&](const std::vector<std::pair<Field, Field>> &fields, Idx source_count, bool grassmann,
                          FieldIdx offset) {
      for (Idx i = 0; i < Idx(fields.size()); ++i) {
        const bool paired = !fields[i].second.name.empty();
        const bool source = i >= Idx(fields.size()) - source_count;
        const bool is_fermi = fermi(fields[i], grassmann);
        const FieldIdx idx = offset + 2 * i;
        m_field_props[idx] = {true, grassmann, source, paired ? idx + 1 : idx, is_fermi};
        if (paired) m_field_props[idx + 1] = {true, grassmann, source, idx, is_fermi};
      }
    };
    fill(commuting_fields, commuting_source_count, false, 0);
    fill(grassmann_fields, grassmann_source_count, true, FieldIdx(2 * commuting_fields.size()));
  }

  const FieldProps &Setup::field_props(FieldIdx field_idx) const
  {
    if (m_field_props.size() != 2 * (commuting_fields.size() + grassmann_fields.size()))
      loud_throw("Field property table is stale, call finalize_fields() after changing the fields.");
    if (field_idx < 0 || field_idx >= FieldIdx(m_field_props.size()))
      loud_throw("Unknown field index " + std::to_string(field_idx) + ", only have " +
                 std::to_string(m_field_props.size()) + " fields.");
    const auto &props = m_field_props[field_idx];
    if (!props.valid) {
      // The padding index of an unpaired field: fetch the field name for the error message
      const auto &pair = field_idx < 2 * FieldIdx(commuting_fields.size())
                             ? commuting_fields[field_idx / 2]
                             : grassmann_fields[(field_idx - 2 * commuting_fields.size()) / 2];
      loud_throw("Field index " + std::to_string(field_idx) + " is the missing partner of the unpaired field " +
                 pair.first.name + ".");
    }
    return props;
  }

  bool Setup::is_commuting_field(FieldIdx field_idx) const { return !field_props(field_idx).grassmann; }

  bool Setup::is_grassmann_field(FieldIdx field_idx) const { return field_props(field_idx).grassmann; }

  bool Setup::is_source_field(FieldIdx field_idx) const { return field_props(field_idx).source; }

  bool Setup::has_fermi_statistics(FieldIdx field_idx) const { return field_props(field_idx).fermi_statistics; }

  std::pair<int, FieldIdx> Setup::leg_sort_key(FieldIdx field_idx) const
  {
    if (field_idx == AnyField) return {0, field_idx};
    return {field_props(field_idx).source ? 1 : 0, field_idx};
  }

  FieldIdx Setup::field_to_idx(const std::string &field_name) const
  {
    if (field_name == "") throw InputError("Got empty field name while parsing");
    if (field_name == "AnyField") return AnyField;
    for (FieldIdx i = 0; i < std::ssize(commuting_fields); ++i) {
      if (commuting_fields[i].first.name == field_name) return 2 * i;
      if (commuting_fields[i].second.name == field_name) return 2 * i + 1;
    }
    for (FieldIdx i = 0; i < std::ssize(grassmann_fields); ++i) {
      if (grassmann_fields[i].first.name == field_name) return 2 * commuting_fields.size() + 2 * i;
      if (grassmann_fields[i].second.name == field_name) return 2 * commuting_fields.size() + 2 * i + 1;
    }
    throw InputError("Unknown field name: " + field_name);
  }

  std::string Setup::idx_to_field(FieldIdx field_idx) const
  {
    if (field_idx == AnyField)
      return "AnyField";
    else if (field_idx >= 0 && field_idx < 2 * std::ssize(commuting_fields)) {
      if (field_idx % 2 == 0) return commuting_fields[field_idx / 2].first.name;
      if (commuting_fields[field_idx / 2].second.name.empty())
        loud_throw("Field index " + std::to_string(field_idx) + " is the missing partner of the unpaired field " +
                   commuting_fields[field_idx / 2].first.name + ".");
      return commuting_fields[field_idx / 2].second.name;
    } else if (field_idx >= 2 * std::ssize(commuting_fields) &&
               field_idx < 2 * (std::ssize(commuting_fields) + std::ssize(grassmann_fields))) {
      FieldIdx g_idx = field_idx - 2 * commuting_fields.size();
      if (g_idx % 2 == 0) return grassmann_fields[g_idx / 2].first.name;
      if (grassmann_fields[g_idx / 2].second.name.empty())
        loud_throw("Field index " + std::to_string(field_idx) + " is the missing partner of the unpaired field " +
                   grassmann_fields[g_idx / 2].first.name + ".");
      return grassmann_fields[g_idx / 2].second.name;
    }
    loud_throw("Unknown field index: " + std::to_string(field_idx));
  }

  std::optional<KeyT> Setup::find_type(const std::string &type_name) const
  {
    if (type_name == "FDOp") return ObjectType::FDOp;
    if (type_name == "FMinus") return ObjectType::FMinus;
    if (type_name == "Field") return ObjectType::Field;
    if (type_name == "gamma") return ObjectType::gamma;
    if (type_name == "SymmFactor") return ObjectType::SymmFactor;
    if (type_name == "Propagator") return ObjectType::Propagator;
    if (type_name == "GammaN") return ObjectType::GammaN;
    const auto it = std::find(objects.begin(), objects.end(), type_name);
    if (it == objects.end()) return std::nullopt;
    return predef_correlation_functions + static_cast<KeyT>(it - objects.begin());
  }

  KeyT Setup::type_to_idx(const std::string &type_name) const
  {
    if (const auto type = find_type(type_name)) return *type;
    throw InputError("Unknown object name: " + type_name);
  }

  Idx Setup::fixed_legs(KeyT type_idx) const
  {
    const KeyT i = type_idx - predef_correlation_functions;
    if (i < 0 || i >= KeyT(fixed_leg_counts.size())) return 0;
    return fixed_leg_counts[i];
  }

  std::string Setup::idx_to_type(KeyT type_idx) const
  {
    if (type_idx == ObjectType::FDOp) return "FDOp";
    if (type_idx == ObjectType::FMinus) return "FMinus";
    if (type_idx == ObjectType::Field) return "Field";
    if (type_idx == ObjectType::gamma) return "gamma";
    if (type_idx == ObjectType::SymmFactor) return "SymmFactor";
    if (type_idx == ObjectType::Propagator) return "Propagator";
    if (type_idx == ObjectType::GammaN) return "GammaN";
    if (type_idx >= predef_correlation_functions && type_idx < predef_correlation_functions + std::ssize(objects))
      return objects[type_idx - predef_correlation_functions];
    loud_throw("Unknown object index: " + std::to_string(type_idx));
  }

  bool Setup::has_partner(FieldIdx field_idx) const { return field_props(field_idx).partner != field_idx; }

  FieldIdx Setup::partner_field(FieldIdx field_idx) const
  {
    // The conjugate partner is the other slot of the same pair, or the field itself if unpaired
    return field_props(field_idx).partner;
  }

  Idx Setup::gamma(const LegT &leg1, const LegT &leg2) const
  {
    // Field-space metric, following metric[] in FEDeriK/Metric.m. The index signs encode the positions.
    const FieldIdx f1 = leg1.first, f2 = leg2.first;
    const bool lower1 = leg1.second < 0, lower2 = leg2.second < 0;
    const auto &props2 = field_props(f2);
    const FieldIdx f2p = props2.partner;
    if (f1 != f2 && f1 != f2p) return 0;
    // gamma_a^b = delta_a^b
    if (f1 == f2 && lower1 && !lower2) return 1;
    // gamma^a_b = (-1)^{ab} delta^a_b
    if (f1 == f2 && !lower1 && lower2) return props2.grassmann ? -1 : 1;
    // gamma_ab = gamma^ab: nonzero only between partner fields
    if (f1 == f2p && lower1 == lower2) {
      if (!props2.grassmann) return 1;
      if (f1 == f2) return 1; // an unpaired Grassmann field is its own partner
      // Pairs are stored (antifield, field): (antifield, field) ordering gives +1, the reverse -1
      return f1 % 2 == 0 ? 1 : -1;
    }
    return 0;
  }

  std::vector<FieldIdx> Setup::all_fields() const
  {
    // All valid field indices, skipping the padding indices of unpaired fields
    // and all source fields (sources never enter the AnyField expansion)
    std::vector<FieldIdx> fields;
    fields.reserve(2 * (commuting_fields.size() + grassmann_fields.size()));
    for (Idx i = 0; i < Idx(commuting_fields.size()) - commuting_source_count; ++i) {
      fields.push_back(2 * i);
      if (!commuting_fields[i].second.name.empty()) fields.push_back(2 * i + 1);
    }
    const FieldIdx offset = 2 * commuting_fields.size();
    for (Idx i = 0; i < Idx(grassmann_fields.size()) - grassmann_source_count; ++i) {
      fields.push_back(offset + 2 * i);
      if (!grassmann_fields[i].second.name.empty()) fields.push_back(offset + 2 * i + 1);
    }
    return fields;
  }

  bool has_FDOp(const FTerm &term)
  {
    for (const auto &obj : term)
      if (obj.type == ObjectType::FDOp) return true;
    return false;
  }

  bool has_FDOp(const FEq &feq)
  {
    for (const auto &term : feq)
      if (has_FDOp(term)) return true;
    return false;
  }

  bool is_sign_factor(const Object &obj)
  {
    return obj.type == ObjectType::FMinus || obj.type == ObjectType::SymmFactor;
  }

  bool has_AnyField(const Object &obj)
  {
    for (const auto &leg : obj.legs)
      if (leg.first == AnyField) return true;
    return false;
  }

  bool has_AnyField(const FTerm &term)
  {
    for (const auto &obj : term)
      if (has_AnyField(obj)) return true;
    return false;
  }
} // namespace FunKit
