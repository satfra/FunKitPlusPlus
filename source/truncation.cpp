#include "truncation.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <iostream>
#include <limits>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "exceptions.hpp"
#include "parallel.hpp"
#include "transformations.hpp"

namespace FunKit
{
  namespace
  {
    // Whether a leg of another object than the one at `except` has the superindex. FMinus and SymmFactor factors repeat
    // superindices without contracting them, so they do not count, and neither do removed objects.
    bool is_contracted_elsewhere(const FTerm &term, Idx sidx, Idx except)
    {
      for (Idx j = 0; j < Idx(term.size()); ++j) {
        if (j == except || term[j].type == ObjectType::None || is_sign_factor(term[j])) continue;
        for (const auto &leg : term[j].legs)
          if (std::abs(leg.second) == std::abs(sidx)) return true;
      }
      return false;
    }

    // Contract the metric at gamma_idx: rename its closed superindex to the other one, everywhere in the term, cf.
    // ReduceGamma (FEDeriK/Metric.m). If both legs of the metric have the same position, the renamed legs switch
    // theirs. Returns false and leaves the term untouched if both superindices are open, since the metric then joins
    // two external legs. The caller multiplies the term by the value of the metric.
    bool contract_gamma(const Setup &setup, FTerm &term, Idx gamma_idx)
    {
      const Idx i1 = term[gamma_idx].legs[0].second;
      const Idx i2 = term[gamma_idx].legs[1].second;
      const bool closed1 = is_contracted_elsewhere(term, i1, gamma_idx);
      if (!closed1 && !is_contracted_elsewhere(term, i2, gamma_idx)) return false;

      const Idx flip = ((i1 < 0) == (i2 < 0)) ? -1 : 1;
      const Idx from = closed1 ? i1 : i2;
      const Idx to = closed1 ? i2 : i1;
      const FieldIdx to_field = term[gamma_idx].legs[closed1 ? 1 : 0].first;
      for (Idx j = 0; j < Idx(term.size()); ++j) {
        if (j == gamma_idx) continue;
        for (auto &leg : term[j].legs) {
          if (std::abs(leg.second) != std::abs(from)) continue;
          leg.second = (leg.second < 0 ? -1 : 1) * flip * std::abs(to);
          // In another metric, a leg which switches its position also takes the other field. gamma^{ab} X_b and
          // X^b gamma_{ba} give no sign, the opposite order of the legs gives (-1)^{aa}. The value of this metric is
          // +-1, so the factor here removes the one of the caller.
          if (flip < 0 && term[j].type == ObjectType::gamma) {
            leg.first = to_field;
            term.value *= setup.gamma(term[gamma_idx].legs[0], term[gamma_idx].legs[1]);
            if ((i1 < 0) != closed1 && setup.is_grassmann_field(to_field)) term.value *= -1;
          }
        }
      }
      return true;
    }

    // Index of the open correlation function or Field object with the fewest legs, or -1 if
    // there is none. Picking the minimal arity walks the truncation order by order: all open
    // Field/1pt objects are expanded before any 2pt, all 2pt before any 3pt, and so on.
    // Expansions never create new AnyField legs, so lower orders cannot reappear once they are
    // exhausted. Lower orders have fewer rules, so this keeps the branching narrow and drops
    // out-of-truncation terms early.
    //
    // Ordered objects that are not correlation functions (R, Rdot, S, and user objects added with
    // FAddOrderedObject) are a second choice. Normally their legs need no expansion at
    // all: they are filled in by push_expanded_term's propagation from an expanded neighbour, which is
    // what happens whenever every leg contracts with a correlator that is itself expanded -- the
    // ordinary Wetterich/DSE case, where R sits between two propagators. That breaks down when a
    // leg contracts with one that is concrete in the input and therefore never expanded, e.g. the
    // source leg of an mSTI vertex GammaN[{AnyField, QA}]: no propagation event ever reaches the
    // R leg opposite it and it stays AnyField. Expanding such an object over its own truncation
    // rules resolves it, as FTruncate does in Mathematica. They come second because propagation is
    // cheaper wherever it suffices.
    Idx first_open_correlator(const Setup &setup, const FTerm &term)
    {
      Idx best = -1, fallback = -1;
      size_t best_arity = std::numeric_limits<size_t>::max();
      size_t fallback_arity = std::numeric_limits<size_t>::max();
      for (Idx i = 0; i < Idx(term.size()); ++i) {
        const auto &obj = term[i];
        if (!has_AnyField(obj)) continue;
        if (setup.is_correlation_function(obj.type) || obj.type == ObjectType::Field) {
          if (obj.legs.size() < best_arity) {
            best = i;
            best_arity = obj.legs.size();
            if (best_arity == 1) break;
          }
        } else if (setup.is_ordered_object(obj.type) && setup.truncation.has_rules(obj.type, Idx(obj.legs.size()))) {
          // Only with a restricted rule list: an unrestricted ordered object would otherwise
          // expand over every field pair, which propagation never did and which no rule prunes.
          if (obj.legs.size() < fallback_arity) {
            fallback = i;
            fallback_arity = obj.legs.size();
          }
        }
      }
      return best != -1 ? best : fallback;
    }

    // Assign the fields (one per leg) to the correlation function at obj_idx, propagate each field
    // to every AnyField leg elsewhere in the term that is contracted with the corresponding leg
    // index (the first matching leg wins on repeated indices), prune, and push the child onto the
    // worklist if it survived. leg_sidxs holds the abs leg indices, saved before the term is consumed.
    void push_expanded_term(const Setup &setup, FTerm &&child, Idx obj_idx, const gch::small_vector<Idx, 4> &leg_sidxs,
                            const std::vector<FieldIdx> &fields, std::vector<FTerm> &work)
    {
      auto &legs = child[obj_idx].legs;
      for (Idx j = 0; j < Idx(legs.size()); ++j)
        legs[j].first = fields[j];

      for (Idx i = 0; i < Idx(child.size()); ++i) {
        if (i == obj_idx) continue;
        for (auto &leg : child[i].legs) {
          if (leg.first != AnyField) continue;
          for (Idx j = 0; j < Idx(leg_sidxs.size()); ++j) {
            if (std::abs(leg.second) != leg_sidxs[j]) continue;
            leg.first = fields[j];
            break;
          }
        }
      }

      // Resolve FMinus and gamma factors with the now-explicit fields; vanished terms are dropped
      prune(setup, child);
      if (!child.value.is_zero()) work.push_back(std::move(child));
    }

    // Expand the open 1pt function or Field object at obj_idx over the order-1 truncation rules
    // and push the pruned children onto the worklist. Consumes the term.
    void expand_1pt(const Setup &setup, FTerm fterm, Idx obj_idx, std::vector<FTerm> &work)
    {
      const auto &obj = fterm[obj_idx];

      // A single empty rule means nothing is accepted at this order: drop the term
      const auto &type_rules = setup.truncation.truncation_rules(obj.type, 1);
      if (!type_rules.empty() && type_rules.front().empty()) return;

      const gch::small_vector<Idx, 4> leg_sidxs = {std::abs(obj.legs[0].second)};

      // An empty rule list means the type is unrestricted: expand over all fields. The open 1pt
      // has its single leg AnyField, so no concrete-leg filter is needed in either branch.
      // Push the children in reverse order so the LIFO worklist processes them in rule order.
      if (type_rules.empty()) {
        const auto fields = setup.all_fields();
        work.reserve(work.size() + fields.size());
        for (Idx r = Idx(fields.size()) - 1; r >= 0; --r) {
          FTerm child = (r == 0) ? std::move(fterm) : fterm;
          push_expanded_term(setup, std::move(child), obj_idx, leg_sidxs, {fields[r]}, work);
        }
        return;
      }

      work.reserve(work.size() + type_rules.size());
      for (Idx r = Idx(type_rules.size()) - 1; r >= 0; --r) {
        FTerm child = (r == 0) ? std::move(fterm) : fterm;
        push_expanded_term(setup, std::move(child), obj_idx, leg_sidxs, type_rules[r], work);
      }
    }

    // Expand the open 2pt function at obj_idx over the order-2 truncation rules and push the
    // pruned children onto the worklist. Consumes the term.
    void expand_2pt(const Setup &setup, FTerm fterm, Idx obj_idx, std::vector<FTerm> &work)
    {
      const auto &first_2pt = fterm[obj_idx];

      // Get the cached truncation rules. A single empty rule means nothing is accepted at this order:
      // drop the term.
      const auto &type_rules = setup.truncation.truncation_rules(first_2pt.type, 2);
      if (!type_rules.empty() && type_rules.front().empty()) return;

      // An empty rule list means the type is unrestricted: expand over all field pairs
      const auto &rules = type_rules.empty() ? setup.truncation.all_field_pairs() : type_rules;

      // If exactly one leg is already specified, only rules matching it apply
      const std::array<bool, 2> anyfield_present = {first_2pt.legs[0].first == AnyField,
                                                    first_2pt.legs[1].first == AnyField};
      const bool filter = anyfield_present[0] != anyfield_present[1];
      const Idx spec_idx = anyfield_present[0] ? 1 : 0;
      const FieldIdx spec_field = first_2pt.legs[spec_idx].first;

      Idx n_applicable = 0;
      for (const auto &rule : rules)
        if (!filter || rule[spec_idx] == spec_field) ++n_applicable;
      if (n_applicable == 0) return; // no rule matches: the term is outside the truncation

      // The contracted indices of the 2pt function; saved before fterm is consumed below
      const gch::small_vector<Idx, 4> leg_sidxs = {std::abs(first_2pt.legs[0].second),
                                                   std::abs(first_2pt.legs[1].second)};

      // Push the children in reverse rule order so the LIFO worklist processes them in rule order
      work.reserve(work.size() + n_applicable);
      for (Idx r = Idx(rules.size()) - 1; r >= 0; --r) {
        const auto &rule = rules[r];
        if (filter && rule[spec_idx] != spec_field) continue;

        // The last applicable rule consumes the term instead of copying it
        --n_applicable;
        FTerm child = (n_applicable == 0) ? std::move(fterm) : fterm;
        push_expanded_term(setup, std::move(child), obj_idx, leg_sidxs, rule, work);
      }
    }

    // Expand the open n-leg (n >= 3) correlation function at obj_idx over the order-n truncation
    // rules and push the pruned children onto the worklist. Consumes the term.
    void expand_npt(const Setup &setup, FTerm fterm, Idx obj_idx, std::vector<FTerm> &work)
    {
      const auto &obj = fterm[obj_idx];
      const Idx n_legs = Idx(obj.legs.size());

      // A single empty rule means nothing is accepted at this order: drop the term. This also
      // covers restricted types whose rules only exist at other orders.
      const auto &type_rules = setup.truncation.truncation_rules(obj.type, n_legs);
      if (!type_rules.empty() && type_rules.front().empty()) return;

      // The leg indices and fields, saved before fterm is consumed below
      gch::small_vector<Idx, 4> leg_sidxs;
      gch::small_vector<FieldIdx, 4> leg_fields;
      for (const auto &leg : obj.legs) {
        leg_sidxs.push_back(std::abs(leg.second));
        leg_fields.push_back(leg.first);
      }

      // An empty rule list means the type is unrestricted: expand the still-open legs over all
      // field combinations, keeping the already-concrete legs fixed
      if (type_rules.empty()) {
        const auto fields = setup.all_fields();
        gch::small_vector<Idx, 4> open; // positions of the AnyField legs
        std::vector<FieldIdx> assignment(n_legs);
        for (Idx j = 0; j < n_legs; ++j) {
          if (leg_fields[j] == AnyField)
            open.push_back(j);
          else
            assignment[j] = leg_fields[j];
        }

        Idx n_children = 1;
        for (size_t k = 0; k < open.size(); ++k)
          n_children *= Idx(fields.size());
        work.reserve(work.size() + n_children);

        // Count the odometer down so the children are pushed in reverse enumeration order and the
        // LIFO worklist processes them in field order, matching the rule-order convention above
        std::vector<Idx> digits(open.size(), Idx(fields.size()) - 1);
        for (Idx c = n_children - 1; c >= 0; --c) {
          for (size_t k = 0; k < open.size(); ++k)
            assignment[open[k]] = fields[digits[k]];
          FTerm child = (c == 0) ? std::move(fterm) : fterm;
          push_expanded_term(setup, std::move(child), obj_idx, leg_sidxs, assignment, work);
          for (Idx k = Idx(open.size()) - 1; k >= 0; --k) {
            if (digits[k] > 0) {
              --digits[k];
              break;
            }
            digits[k] = Idx(fields.size()) - 1;
          }
        }
        return;
      }

      // Only rules matching all already-concrete legs apply
      const auto matches = [&](const std::vector<FieldIdx> &rule) {
        for (Idx j = 0; j < n_legs; ++j)
          if (leg_fields[j] != AnyField && rule[j] != leg_fields[j]) return false;
        return true;
      };

      Idx n_applicable = 0;
      for (const auto &rule : type_rules)
        if (matches(rule)) ++n_applicable;
      if (n_applicable == 0) return; // no rule matches: the term is outside the truncation

      // Push the children in reverse rule order so the LIFO worklist processes them in rule order
      work.reserve(work.size() + n_applicable);
      for (Idx r = Idx(type_rules.size()) - 1; r >= 0; --r) {
        const auto &rule = type_rules[r];
        if (!matches(rule)) continue;

        // The last applicable rule consumes the term instead of copying it
        --n_applicable;
        FTerm child = (n_applicable == 0) ? std::move(fterm) : fterm;
        push_expanded_term(setup, std::move(child), obj_idx, leg_sidxs, rule, work);
      }
    }

    // Truncate a single term, appending the finished terms to out. The worklist buffer is passed in so
    // that it can be reused across terms. Each round expands the open correlation function of the
    // lowest order, so a term is resolved order by order until no AnyField correlator remains.
    void truncate_into(const Setup &setup, FTerm &&fterm, std::vector<FTerm> &work, FEq &out)
    {
      // Expansion children are pruned in push_expanded_term; pruning the incoming term here guarantees
      // that terms needing no expansion also come out resolved and inside the truncation
      prune(setup, fterm);
      if (fterm.value.is_zero()) return;

      work.push_back(std::move(fterm));
      while (!work.empty()) {
        FTerm term = std::move(work.back());
        work.pop_back();

        const Idx obj_idx = first_open_correlator(setup, term);
        if (obj_idx == -1) {
          out.push_back(std::move(term));
          continue;
        }

        switch (term[obj_idx].legs.size()) {
        case 1:
          expand_1pt(setup, std::move(term), obj_idx, work);
          break;
        case 2:
          expand_2pt(setup, std::move(term), obj_idx, work);
          break;
        default:
          expand_npt(setup, std::move(term), obj_idx, work);
          break;
        }
      }
    }
  } // namespace

  void prune(const Setup &setup, FTerm &term)
  {
    if (term.value.is_zero()) {
      term.clear();
      return;
    }

    // We go object by object and check if we can apply truncation rules.
    bool changed = false;
    for (Idx oi = 0; oi < Idx(term.size()); ++oi) {
      Object &obj = term[oi];
      switch (obj.type) {
      case ObjectType::FMinus: {
        if (has_AnyField(obj)) break;
        if (setup.is_grassmann_field(obj.legs[0].first) && setup.is_grassmann_field(obj.legs[1].first))
          term.value *= -1;
        obj.type = ObjectType::None;
        changed = true;
        break;
      }
      case ObjectType::SymmFactor: {
        if (has_AnyField(obj)) break;
        // 1/n! for every group of identical fields, cf. SymmetryFactorFromList (FEDeriK/Metric.m)
        gch::small_vector<FieldIdx, 4> fields;
        for (const auto &leg : obj.legs)
          fields.push_back(leg.first);
        std::sort(fields.begin(), fields.end());
        for (size_t i = 0; i < fields.size();) {
          size_t j = i + 1;
          while (j < fields.size() && fields[j] == fields[i])
            ++j;
          for (size_t n = 2; n <= j - i; ++n)
            term.value /= Rational(std::int64_t(n));
          i = j;
        }
        obj.type = ObjectType::None;
        changed = true;
        break;
      }
      case ObjectType::gamma: {
        // TODO: support this trace. gamma_a^a is the sum over the fields f of T_f, and gamma^a_a the same with a minus
        // sign for Grassmann fields, where T_f = (number of index values) delta(0) int d^dp is not a finite number. It
        // could stay in the term as a gamma with the field f, and only be an error when the term is routed.
        if (const Idx sidx = std::abs(obj.legs[0].second); sidx == std::abs(obj.legs[1].second))
          throw InputError(
              "A term contains the trace of the metric, gamma with the superindex " + std::to_string(sidx) +
              " on both legs, as from the derivative of a field with respect to itself. Such a trace over " +
              "field space is not supported.");
        if (has_AnyField(obj)) break;
        const Idx metric = setup.gamma(obj.legs[0], obj.legs[1]);
        if (metric == 0) {
          term.clear();
          term.value = 0;
          return;
        }
        if (!contract_gamma(setup, term, oi)) break;
        term.value *= metric;
        term[oi].type = ObjectType::None;
        changed = true;
        break;
      }
      default: {
        if (has_AnyField(obj)) break;
        if (!setup.truncation.in_truncation(obj)) {
          term.clear();
          term.value = 0;
          return;
        }
        break;
      }
      }
    }
    // Only sweep out the resolved objects if anything was resolved
    if (changed) reduce(term);
  }

  void prune(const Setup &setup, FEq &feq)
  {
    bool any_vanished = false;
    for (auto &term : feq) {
      prune(setup, term);
      any_vanished |= term.value.is_zero();
    }
    if (any_vanished) std::erase_if(feq, [](const FTerm &term) { return term.value.is_zero(); });
  }

  FEq truncate(const Setup &setup, FTerm fterm)
  {
    FEq out;
    std::vector<FTerm> work;
    truncate_into(setup, std::move(fterm), work, out);
    normalize(setup, out);
    return out;
  }

  void truncate(const Setup &setup, FEq &feq, const Options &options)
  {
    if (options.verbosity > 0) std::cout << "\n===========> Truncating..." << std::endl;

    // One task per chunk of terms: each task truncates its terms serially via a chunk-local worklist,
    // which keeps the task granularity coarse enough to scale.
    constexpr Idx chunk_size = 1024;
    const Idx n_chunks = (Idx(feq.size()) + chunk_size - 1) / chunk_size;
    std::vector<FEq> results(n_chunks);
    ParallelGuard guard;
    const bool parallel = Idx(feq.size()) >= FUNKIT_OMP_MIN;

#pragma omp parallel shared(setup, feq, results, guard) if (parallel)
#pragma omp single
    {
      for (Idx c = 0; c < n_chunks; ++c) {
#pragma omp task shared(setup, feq, results, guard) firstprivate(c) if (parallel)
        guard.run([&] {
          const Idx begin = c * chunk_size;
          const Idx end = std::min<Idx>(begin + chunk_size, Idx(feq.size()));
          std::vector<FTerm> work;
          for (Idx i = begin; i < end; ++i)
            truncate_into(setup, std::move(feq[i]), work, results[c]);
          normalize(setup, results[c]);
        });
      }
    }
    guard.rethrow();

    feq = merge_feq(std::move(results));
  }
} // namespace FunKit
