#include "route/routing.hpp"

#include <algorithm>
#include <cctype>
#include <numeric>
#include <optional>
#include <ranges>
#include <string_view>
#include <tuple>

#include "../text.hpp"
#include "exceptions.hpp"
#include "expr/ast.hpp"
#include "term_graph.hpp"

namespace FunKit
{
  bool fermi_parity(const Momentum &momentum, const MomentumSpace &space)
  {
    if (momentum.coefficients.size() != space.names.size())
      loud_throw("A momentum with " + std::to_string(momentum.coefficients.size()) + " coefficients for " +
                 std::to_string(space.names.size()) + " momenta.");
    bool odd = false;
    for (std::size_t i = 0; i < space.names.size(); ++i) {
      const Rational &c = momentum.coefficients[i];
      if (!c.is_integer())
        loud_throw("The momentum is not an integer combination: its coefficient of " + space.names[i] + " is " +
                   c.to_string() + ", so its Matsubara frequency has no definite parity.");
      if (space.fermi[i] && c.num() % 2 != 0) odd = !odd;
    }
    return odd;
  }

  namespace
  {
    // The object type with this name, if the setup declares it
    std::optional<KeyT> anchor_type(const Setup &setup, const std::string &name)
    {
      const auto it = std::ranges::find(setup.objects, name);
      if (it == setup.objects.end()) return std::nullopt;
      return predef_correlation_functions + static_cast<KeyT>(it - setup.objects.begin());
    }

    Momentum zero(std::size_t size) { return {gch::small_vector<Rational, 4>(size, Rational(0))}; }

    Momentum unit(std::size_t i, std::size_t size)
    {
      Momentum p = zero(size);
      p.coefficients[i] = 1;
      return p;
    }

    void add(Momentum &p, const Momentum &q, const Rational &weight = 1)
    {
      for (std::size_t i = 0; i < p.coefficients.size(); ++i)
        p.coefficients[i] = p.coefficients[i] + weight * q.coefficients[i];
    }

    Momentum negated(Momentum p)
    {
      for (Rational &c : p.coefficients)
        c = -c;
      return p;
    }

    // The given external momenta, checked against the term: each open superindex has one, and the momenta of each
    // connected part add up to zero
    void check_given(const ExternalMomenta &given, const std::vector<std::vector<OpenSidx>> &open)
    {
      const std::size_t n = given.names.size();
      if (given.fermi.size() != n)
        loud_throw("There are " + std::to_string(n) + " external momenta, but " + std::to_string(given.fermi.size()) +
                   " statistics.");
      for (const std::string &name : given.names)
        if (is_loop_momentum_name(name))
          throw InputError("The external momentum '" + name + "' has the name of a loop momentum.");
      for (std::size_t i = 0; i < given.legs.size(); ++i) {
        const auto &[sidx, p] = given.legs[i];
        if (p.coefficients.size() != n)
          loud_throw("The given momentum of superindex " + std::to_string(sidx) + " has " +
                     std::to_string(p.coefficients.size()) + " coefficients, but there are " + std::to_string(n) +
                     " external momenta.");
        for (std::size_t j = 0; j < i; ++j)
          if (given.legs[j].first == sidx) loud_throw("Superindex " + std::to_string(sidx) + " has two given momenta.");
      }
      for (const auto &legs : open)
        for (const OpenSidx &leg : legs)
          if (std::ranges::none_of(given.legs, [&](const auto &g) { return g.first == leg.sidx; }))
            loud_throw("The open superindex " + std::to_string(leg.sidx) + " has no given momentum.");
      for (const auto &[sidx, p] : given.legs)
        if (std::ranges::none_of(open, [&](const auto &legs) {
              return std::ranges::any_of(legs, [&](const OpenSidx &leg) { return leg.sidx == sidx; });
            }))
          loud_throw("Superindex " + std::to_string(sidx) + " has a given momentum, but is not open in the term.");
      for (const auto &legs : open) {
        Momentum total = zero(n);
        for (const OpenSidx &leg : legs)
          add(total, std::ranges::find(given.legs, leg.sidx, [](const auto &g) { return g.first; })->second);
        if (total != zero(n))
          loud_throw("The momenta of the open superindices " +
                     join_numbers(legs | std::views::transform(&OpenSidx::sidx), ", ") + " do not add up to zero.");
      }
    }

    // Routes one term, see route(). Without given external momenta, they are numbered.
    class TermRouter
    {
    public:
      TermRouter(const Setup &setup, const FTerm &term, const ExternalMomenta *given, const std::string &anchor)
          : setup_(setup), term_(term), given_(given), anchor_(anchor_type(setup, anchor))
      {
      }

      RoutedTerm route()
      {
        check_objects();
        graph_ = term_graph(term_);
        check_positions();
        find_loops();
        open_.resize(graph_.components);
        for (const OpenSidx &open : graph_.open_sidxs)
          open_[graph_.component[open.leg.object]].push_back(open);
        if (given_) check_given(*given_, open_);

        // Every leg starts at zero; the external and loop momenta are set, the tree lines follow from conservation
        routed_.term = term_;
        name_momenta();
        for (const Object &object : term_)
          routed_.legs.emplace_back(object.legs.size(), zero(size()));
        set_external_momenta();
        set_loop_momenta();
        set_tree_momenta();
        check_conservation();
        check_statistics();
        return std::move(routed_);
      }

    private:
      void check_objects() const
      {
        for (const Object &object : term_) {
          if (object.type == ObjectType::FDOp || object.type == ObjectType::FMinus ||
              object.type == ObjectType::SymmFactor)
            throw InputError("Cannot route a term with an " + setup_.idx_to_type(object.type) +
                             " object; resolve the derivatives and truncate first.");
          if (has_AnyField(object))
            throw InputError("Cannot route a term with an undetermined field (AnyField); truncate first.");
        }
      }

      // Every line must be raised at one end and lowered at the other
      void check_positions() const
      {
        for (const ClosedSidx &line : graph_.closed_sidxs)
          if (is_raised(line.ends[0]) == is_raised(line.ends[1]))
            throw InputError("The closed superindex " + std::to_string(line.sidx) + " is " +
                             (is_raised(line.ends[0]) ? "raised" : "lowered") +
                             " twice; a closed superindex must be raised once and lowered once.");
      }

      bool is_raised(const LegRef &leg) const { return term_[leg.object].legs[leg.leg].second > 0; }
      LegRef raised_end(const ClosedSidx &line) const { return is_raised(line.ends[0]) ? line.ends[0] : line.ends[1]; }
      bool at_anchor(const ClosedSidx &line) const
      {
        return anchor_ && (term_[line.ends[0].object].type == *anchor_ || term_[line.ends[1].object].type == *anchor_);
      }
      bool has_fermi_statistics(const LegRef &leg) const
      {
        return setup_.has_fermi_statistics(term_[leg.object].legs[leg.leg].first);
      }

      // Grows a spanning forest line by line; a line that closes a loop is a chord and carries a loop momentum
      void find_loops()
      {
        const auto &lines = graph_.closed_sidxs;
        // The lines of the anchor join last, the others by their raised leg
        std::vector<PosIdx> order(lines.size());
        std::iota(order.begin(), order.end(), PosIdx(0));
        std::ranges::sort(order, {}, [&](PosIdx i) {
          const LegRef leg = raised_end(lines[i]);
          return std::tuple(at_anchor(lines[i]), leg.object, leg.leg);
        });

        std::vector<PosIdx> parent(term_.size());
        std::iota(parent.begin(), parent.end(), PosIdx(0));
        const auto root = [&](PosIdx o) {
          while (parent[o] != o)
            o = parent[o] = parent[parent[o]];
          return o;
        };
        in_tree_.assign(lines.size(), true);
        for (const PosIdx i : order) {
          const PosIdx a = root(lines[i].ends[0].object), b = root(lines[i].ends[1].object);
          if (a == b) {
            in_tree_[i] = false;
            loops_.push_back(i);
          } else
            parent[a] = b;
        }

        // Numbered by component, those of the anchor first, then in the order found
        std::ranges::stable_sort(loops_, {}, [&](PosIdx i) {
          return std::pair(graph_.component[lines[i].ends[0].object], !at_anchor(lines[i]));
        });
      }

      // The names and statistics of the momenta: an external momentum has that of its leg's field, a loop momentum
      // that of the field on its chord (for the loop through the anchor, the regulated field)
      void name_momenta()
      {
        MomentumSpace &space = routed_.space;
        if (given_) {
          space.names = given_->names;
          space.fermi = given_->fermi;
        } else
          for (const auto &legs : open_)
            for (std::size_t k = 0; k + 1 < legs.size(); ++k) { // the last one follows from the others
              space.names.push_back("p" + std::to_string(space.names.size() + 1));
              space.fermi.push_back(has_fermi_statistics(legs[k].leg));
            }
        space.externals = static_cast<PosIdx>(space.names.size());
        for (std::size_t k = 0; k < loops_.size(); ++k) {
          const bool fermi = has_fermi_statistics(raised_end(graph_.closed_sidxs[loops_[k]]));
          space.fermi.push_back(fermi);
          space.names.push_back((fermi ? "lf" : "l") + std::to_string(k + 1));
        }
      }

      std::size_t size() const { return routed_.space.names.size(); }
      Momentum &momentum(const LegRef &leg) { return routed_.legs[leg.object][leg.leg]; }

      void set_external_momenta()
      {
        std::size_t next = 0;
        for (const auto &legs : open_) {
          if (given_)
            for (const OpenSidx &open : legs) {
              Momentum p = std::ranges::find(given_->legs, open.sidx, [](const auto &g) { return g.first; })->second;
              p.coefficients.resize(size());
              momentum(open.leg) = std::move(p);
            }
          else if (!legs.empty()) {
            Momentum last = zero(size());
            for (std::size_t k = 0; k + 1 < legs.size(); ++k) {
              momentum(legs[k].leg) = unit(next++, size());
              add(last, momentum(legs[k].leg), -1);
            }
            momentum(legs.back().leg) = std::move(last);
          }
          for (const OpenSidx &open : legs)
            routed_.externals.push_back({open.sidx, momentum(open.leg)});
        }
      }

      void set_loop_momenta()
      {
        for (std::size_t k = 0; k < loops_.size(); ++k) {
          const ClosedSidx &line = graph_.closed_sidxs[loops_[k]];
          const Momentum loop = unit(routed_.space.externals + k, size());
          momentum(raised_end(line)) = loop;
          momentum(other_end(line, raised_end(line))) = negated(loop);
        }
      }

      // An object, and the leg by which a walk along the tree lines reached it; none where the walk started
      struct Visit {
        PosIdx object;
        std::optional<LegRef> reached_at;
      };

      // The objects in depth-first order along the tree lines
      std::vector<Visit> walk_trees() const
      {
        std::vector<std::vector<LegRef>> tree_legs(term_.size()); // per object
        for (std::size_t i = 0; i < in_tree_.size(); ++i)
          if (in_tree_[i])
            for (const LegRef &end : graph_.closed_sidxs[i].ends)
              tree_legs[end.object].push_back(end);

        std::vector<Visit> visits;
        std::vector<bool> seen(term_.size(), false);
        for (PosIdx start = 0; start < term_.size(); ++start) {
          if (seen[start]) continue;
          seen[start] = true;
          std::vector<Visit> stack{{start, std::nullopt}};
          while (!stack.empty()) {
            visits.push_back(stack.back());
            stack.pop_back();
            for (const LegRef &leg : tree_legs[visits.back().object]) {
              const LegRef other = other_end(line_of(leg), leg);
              if (seen[other.object]) continue;
              seen[other.object] = true;
              stack.push_back({other.object, other});
            }
          }
        }
        return visits;
      }

      const ClosedSidx &line_of(const LegRef &leg) const
      {
        return graph_.closed_sidxs[*graph_.find_closed(std::abs(term_[leg.object].legs[leg.leg].second))];
      }

      // The tree lines, from the leaves of each tree inwards: a line's leg at an object takes minus everything else
      // that enters the object, which is known once the lines further out are done
      void set_tree_momenta()
      {
        for (const Visit &visit : walk_trees() | std::views::reverse) {
          if (!visit.reached_at) continue;
          const LegRef here = *visit.reached_at;
          Momentum entering = zero(size());
          for (PosIdx l = 0; l < term_[visit.object].legs.size(); ++l)
            if (l != here.leg) add(entering, routed_.legs[visit.object][l]);
          momentum(here) = negated(entering);
          momentum(other_end(line_of(here), here)) = std::move(entering);
        }
      }

      void check_conservation() const
      {
        for (std::size_t o = 0; o < term_.size(); ++o) {
          Momentum total = zero(size());
          for (const Momentum &p : routed_.legs[o])
            add(total, p);
          if (total != zero(size()))
            loud_throw("Internal error: routing does not conserve momentum at object " + std::to_string(o + 1) +
                       " of " + to_text(setup_, routed_) + ".");
        }
      }

      // Every leg's Matsubara frequency must be odd exactly if its field has Fermi statistics
      void check_statistics() const
      {
        for (PosIdx o = 0; o < term_.size(); ++o)
          for (PosIdx l = 0; l < term_[o].legs.size(); ++l) {
            const bool needs_odd = has_fermi_statistics({o, l});
            if (fermi_parity(routed_.legs[o][l], routed_.space) == needs_odd) continue;
            const std::string fields =
                join(term_[o].legs, ",", [&](const LegT &leg) { return setup_.idx_to_field(leg.first); });
            throw InputError(
                "The routing violates Matsubara statistics: leg " + std::to_string(l + 1) + " of " +
                setup_.idx_to_type(term_[o].type) + "[{" + fields + "},...] (object " + std::to_string(o + 1) +
                ") has the field " + setup_.idx_to_field(term_[o].legs[l].first) + ", which has " +
                (needs_odd ? "Fermi" : "Bose") + " statistics, but its momentum " +
                to_text(momentum_ast(routed_.legs[o][l], routed_.space.names)) + " has an " +
                (needs_odd ? "even" : "odd") +
                " frequency. Every object needs an even number of legs with Fermi statistics; a ghost has Bose "
                "statistics (statistics = \"Bose\" in its field declaration).");
          }
      }

      const Setup &setup_;
      const FTerm &term_;
      const ExternalMomenta *given_; // null if they are to be numbered
      std::optional<KeyT> anchor_;   // the object type whose lines carry the loop momenta if possible

      TermGraph graph_;
      std::vector<bool> in_tree_;               // per line, i.e. closed superindex: whether it is in the forest
      std::vector<PosIdx> loops_;               // the other lines, in the order of their loop momenta
      std::vector<std::vector<OpenSidx>> open_; // per component: its open superindices, by superindex
      RoutedTerm routed_;
    };
  } // namespace

  bool is_loop_momentum_name(std::string_view name)
  {
    if (name.starts_with("lf"))
      name.remove_prefix(2);
    else if (name.starts_with("l"))
      name.remove_prefix(1);
    else
      return false;
    return !name.empty() &&
           std::ranges::all_of(name, [](char c) { return std::isdigit(static_cast<unsigned char>(c)); });
  }

  RoutedTerm route(const Setup &setup, const FTerm &term, const std::string &anchor)
  {
    return TermRouter(setup, term, nullptr, anchor).route();
  }

  RoutedTerm route(const Setup &setup, const FTerm &term, const ExternalMomenta &externals, const std::string &anchor)
  {
    return TermRouter(setup, term, &externals, anchor).route();
  }

  std::vector<RoutedTerm> route(const Setup &setup, const FEq &equation, const std::string &anchor)
  {
    std::vector<RoutedTerm> routed;
    routed.reserve(equation.size());
    for (const FTerm &term : equation)
      routed.push_back(route(setup, term, anchor));
    return routed;
  }

  std::string to_text(const Setup &setup, const RoutedTerm &routed)
  {
    std::string text = "FTerm[" + routed.term.value.to_string();
    for (std::size_t o = 0; o < routed.term.size(); ++o) {
      const Object &object = routed.term[o];
      text +=
          ", " + setup.idx_to_type(object.type) + "[{" +
          join(object.legs, ",", [&](const LegT &leg) { return setup.idx_to_field(leg.first); }) + "},{" +
          join(routed.legs[o], ",", [&](const Momentum &p) { return to_text(momentum_ast(p, routed.space.names)); }) +
          "}]";
    }
    return text + "]";
  }
} // namespace FunKit
