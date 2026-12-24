#include "term_graph.hpp"

#include <algorithm>
#include <cstdlib>
#include <numeric>

#include "exceptions.hpp"

namespace FunKit
{
  std::optional<PosIdx> TermGraph::find_closed(Idx sidx) const
  {
    const auto it = std::ranges::lower_bound(closed_sidxs, sidx, {}, &ClosedSidx::sidx);
    if (it == closed_sidxs.end() || it->sidx != sidx) return std::nullopt;
    return static_cast<PosIdx>(it - closed_sidxs.begin());
  }

  TermGraph term_graph(const FTerm &term)
  {
    // Where each superindex appears. A term has few superindices, so a linear scan of a small table beats a map;
    // simplify runs this on every term.
    struct Use {
      Idx sidx;
      PosIdx count;
      std::array<LegRef, 2> ends;
    };
    gch::small_vector<Use, 16> uses;
    for (PosIdx o = 0; o < term.size(); ++o)
      for (PosIdx l = 0; l < term[o].legs.size(); ++l) {
        const Idx sidx = std::abs(term[o].legs[l].second);
        const auto it = std::ranges::find(uses, sidx, &Use::sidx);
        if (it == uses.end())
          uses.push_back({sidx, 1, {{{o, l}, {}}}});
        else if (it->count++ == 1)
          it->ends[1] = {o, l};
      }
    std::ranges::sort(uses, {}, &Use::sidx);

    TermGraph graph;
    for (const Use &use : uses) {
      if (use.count > 2)
        loud_throw("The superindex " + std::to_string(use.sidx) + " appears " + std::to_string(use.count) +
                   " times; a superindex must appear once (open) or twice (closed).");
      if (use.count == 1)
        graph.open_sidxs.push_back({use.sidx, use.ends[0]});
      else
        graph.closed_sidxs.push_back({use.sidx, use.ends});
    }

    // Components by union-find over the lines, numbered by their first object
    std::vector<PosIdx> parent(term.size());
    std::iota(parent.begin(), parent.end(), PosIdx(0));
    const auto root = [&](PosIdx o) {
      while (parent[o] != o)
        o = parent[o] = parent[parent[o]];
      return o;
    };
    for (const ClosedSidx &line : graph.closed_sidxs)
      parent[root(line.ends[0].object)] = root(line.ends[1].object);
    constexpr PosIdx none = ~PosIdx(0);
    std::vector<PosIdx> number(term.size(), none);
    graph.component.reserve(term.size());
    for (PosIdx o = 0; o < term.size(); ++o) {
      PosIdx &n = number[root(o)];
      if (n == none) n = graph.components++;
      graph.component.push_back(n);
    }
    return graph;
  }

  bool separable(const TermGraph &graph, const std::vector<Idx> &legs, PosIdx max_lines)
  {
    enum class Side { None, Legs, Others };
    std::vector<Side> side(graph.component.size(), Side::None);
    for (const OpenSidx &open : graph.open_sidxs) {
      const Side own = std::ranges::find(legs, open.sidx) != legs.end() ? Side::Legs : Side::Others;
      Side &object = side[open.leg.object];
      if (object != Side::None && object != own) return false;
      object = own;
    }

    // The object at the other end of a line
    const auto across = [&](PosIdx line, PosIdx object) {
      const auto &ends = graph.closed_sidxs[line].ends;
      return ends[0].object == object ? ends[1].object : ends[0].object;
    };

    // The smallest number of lines to cut is the largest number of paths between the two sides that share no line
    // (Menger's theorem). A new path may pass a line of an earlier one in the other direction, which frees the line.
    constexpr PosIdx none = -1;
    const auto lines = static_cast<PosIdx>(graph.closed_sidxs.size());
    std::vector<PosIdx> passed_from(lines, none); // per line: the object from which a path enters it
    for (PosIdx paths = 0; paths <= max_lines; ++paths) {
      std::vector<PosIdx> reached, line_to(side.size(), none);
      std::vector<bool> is_reached(side.size(), false);
      for (std::size_t o = 0; o < side.size(); ++o)
        if (side[o] == Side::Legs) {
          reached.push_back(static_cast<PosIdx>(o));
          is_reached[o] = true;
        }
      PosIdx end = none;
      for (std::size_t r = 0; r < reached.size() && end == none; ++r)
        for (PosIdx line = 0; line < lines && end == none; ++line) {
          const auto &ends = graph.closed_sidxs[line].ends;
          const PosIdx from = reached[r];
          if ((ends[0].object != from && ends[1].object != from) || passed_from[line] == from) continue;
          const PosIdx to = across(line, from);
          if (is_reached[to]) continue;
          is_reached[to] = true;
          line_to[to] = line;
          reached.push_back(to);
          if (side[to] == Side::Others) end = to;
        }
      if (end == none) return true;
      while (line_to[end] != none) {
        const PosIdx line = line_to[end];
        const PosIdx from = across(line, end);
        passed_from[line] = passed_from[line] == none ? from : none;
        end = from;
      }
    }
    return false;
  }

  std::map<Idx, FieldIdx> open_sidxs(const FTerm &term)
  {
    std::map<Idx, int> count;
    std::map<Idx, FieldIdx> field;
    for (const Object &object : term) {
      if (is_sign_factor(object)) continue;
      for (const LegT &leg : object.legs) {
        ++count[std::abs(leg.second)];
        field[std::abs(leg.second)] = leg.first;
      }
    }
    std::erase_if(field, [&](const auto &entry) { return count.at(entry.first) != 1; });
    return field;
  }
} // namespace FunKit
