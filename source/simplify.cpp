#include "simplify.hpp"

#include <algorithm>
#include <iostream>
#include <optional>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "exceptions.hpp"
#include "parallel.hpp"
#include "transformations.hpp"
#include "truncation.hpp"

namespace FunKit
{
  namespace
  {
    void hash_combine(std::uint64_t &seed, std::uint64_t value)
    {
      // From boost::hash_combine
      seed ^= value + 0x9e3779b9 + (seed << 6) + (seed >> 2);
    }

    // Negative values (ObjectType keys, lower indices) widen through int64_t so
    // that the modular conversion to uint64_t is the same on every platform.
    std::uint64_t to_hashable(std::int64_t value) { return static_cast<std::uint64_t>(value); }

    // Calls body(i) for each of n terms, in parallel if there are enough of them
    template <typename Body> void for_each_term(std::size_t n, Body &&body)
    {
      parallel_for(static_cast<std::int64_t>(n), 64, n >= std::size_t(FUNKIT_OMP_MIN), body);
    }

    // Hash of (type, sorted field multiset), indices excluded — the fieldKey of
    // StartPoints/PrecomputeTermData. Identifies "a GammaN with fields {phi,psibar,psi}"
    // regardless of index names and leg order.
    std::uint64_t obj_key(const Object &obj)
    {
      gch::small_vector<FieldIdx, 8> fields;
      for (const auto &leg : obj.legs)
        fields.push_back(leg.first);
      std::sort(fields.begin(), fields.end());

      std::uint64_t key = to_hashable(obj.type);
      for (const FieldIdx field : fields)
        hash_combine(key, to_hashable(field));
      return key;
    }
  } // namespace

  void canonicalize_indices(FTerm &term, Idx min_base)
  {
    // Per-distinct-index table. Terms are small, so a linear-scanned stack vector
    // beats a hashing map: no heap allocation, cache-hot, and every scan is over a
    // handful of entries. `sidx == 0` is the "not yet assigned" sentinel — fresh
    // superindices are always >= base >= 1.
    struct IdxInfo {
      Idx name;
      int count;
      Idx sidx = 0;
    };
    gch::small_vector<IdxInfo, 16> table;
    const auto find = [&table](Idx name) {
      return std::find_if(table.begin(), table.end(), [name](const IdxInfo &e) { return e.name == name; });
    };

    // Pass 1: tally occurrences of each index *name* |leg.second|.
    for (const auto &obj : term)
      for (const auto &leg : obj.legs) {
        const Idx name = std::abs(leg.second);
        const auto it = find(name);
        if (it == table.end())
          table.push_back({name, 1});
        else
          ++it->count;
      }

    // Classify + validate, and derive base = 1 + max over open (count-1) legs.
    // Open superindices are externally visible and never renumbered, so closed superindices
    // must start above all of them.
    Idx base = std::max<Idx>(1, min_base);
    for (const auto &e : table) {
      if (e.count == 1)
        base = std::max(base, e.name + 1);
      else if (e.count != 2)
        // A closed superindex joins exactly two legs
        loud_throw("index " + std::to_string(e.name) + " appears " + std::to_string(e.count) +
                   " times — equation malformed or derivatives unresolved");
    }

    // Pass 2: walk objects in order, legs in order; the first time a closed superindex
    // is seen assign it the next fresh value, rewriting both occurrences and
    // preserving each occurrence's own sign. Open legs pass through untouched.
    Idx next = base;
    for (auto &obj : term)
      for (auto &leg : obj.legs) {
        IdxInfo &e = *find(std::abs(leg.second));
        if (e.count != 2) continue; // open leg: untouched
        if (e.sidx == 0) e.sidx = next++;
        leg.second = (leg.second > 0 ? 1 : -1) * e.sidx;
      }
  }

  void canonicalize_indices(FEq &feq)
  {
    if (feq.empty()) return;

    // Common base above every open superindex of the equation: a symmetry
    // permutation of open superindices can then never collide with a closed superindex,
    // and structurally equal terms get identical closed ranges regardless of
    // which open legs they carry.
    std::vector<Idx> bases(feq.size(), 1); // per term: above its open superindices
    for_each_term(feq.size(), [&](std::size_t i) {
      gch::small_vector<std::pair<Idx, int>, 16> counts;
      for (const auto &obj : feq[i])
        for (const auto &leg : obj.legs) {
          const Idx name = std::abs(leg.second);
          const auto it = std::find_if(counts.begin(), counts.end(), [name](const auto &e) { return e.first == name; });
          if (it == counts.end())
            counts.push_back({name, 1});
          else
            ++it->second;
        }
      for (const auto &[name, count] : counts)
        if (count == 1) bases[i] = std::max(bases[i], name + 1);
    });
    const Idx min_base = std::ranges::max(bases);
    for_each_term(feq.size(), [&](std::size_t i) { canonicalize_indices(feq[i], min_base); });
  }

  namespace
  {
    // Orbits of open superindices that may be exchanged freely (Symmetries::exchange_groups),
    // Grassmann ones with the sign of the permutation. Superindices not in
    // any orbit are only equal to themselves.
    struct OpenOrbits {
      std::vector<std::pair<Idx, Idx>> sidx_to_orbit; // sorted by superindex

      OpenOrbits() = default;
      // One orbit per group; the groups are disjoint
      explicit OpenOrbits(const std::vector<std::vector<Idx>> &groups)
      {
        for (std::size_t g = 0; g < groups.size(); ++g)
          for (const Idx sidx : groups[g])
            sidx_to_orbit.push_back({sidx, static_cast<Idx>(g)});
        std::sort(sidx_to_orbit.begin(), sidx_to_orbit.end());
      }

      // Class of an open superindex: a shared negative id for orbit members, the
      // superindex itself otherwise. Classes of different kinds never collide since
      // superindices are positive.
      Idx class_of(Idx sidx) const
      {
        const auto it = std::lower_bound(sidx_to_orbit.begin(), sidx_to_orbit.end(), sidx,
                                         [](const auto &e, Idx l) { return e.first < l; });
        if (it != sidx_to_orbit.end() && it->first == sidx) return -1 - it->second;
        return sidx;
      }
    };

    // (field, position sign, class): the equality class of an open leg under
    // the orbit symmetries. Two open legs may be matched iff their signatures
    // are equal. Without orbits, the superindices themselves must agree.
    using OpenSig = std::tuple<FieldIdx, Idx, Idx>;

    OpenSig open_sig_of(const LegT &leg, const OpenOrbits &orbits)
    {
      return {leg.first, leg.second > 0 ? 1 : -1, orbits.class_of(std::abs(leg.second))};
    }

    // Per-term lookup tables for the matcher, derived from an FTerm + its
    // TermData (+ the active orbits).
    struct WalkData {
      // leg_closed[o][p]: compact closed-index id of leg p of object o, -1 if open
      std::vector<gch::small_vector<Idx, 4>> leg_closed;
      // open_classes[o][p]: open-leg class of leg p (only meaningful where leg_closed == -1)
      std::vector<gch::small_vector<Idx, 4>> open_classes;
      // open_signature[o]: sorted open-leg signatures of object o (multiset compare)
      std::vector<gch::small_vector<OpenSig, 4>> open_signature;
      // sorted signatures of ALL open legs, and sorted object keys (cheap rejects)
      std::vector<OpenSig> term_signature;
      std::vector<std::uint64_t> sorted_keys;
    };

    WalkData make_walk_data(const FTerm &term, const TermData &data, const OpenOrbits &orbits)
    {
      WalkData w;
      w.leg_closed.resize(term.size());
      w.open_classes.resize(term.size());
      w.open_signature.resize(term.size());
      for (std::size_t o = 0; o < term.size(); ++o) {
        for (const auto &leg : term[o].legs) {
          const Idx name = std::abs(leg.second);
          if (const auto closed = data.graph.find_closed(name)) {
            w.leg_closed[o].push_back(static_cast<Idx>(*closed));
            w.open_classes[o].push_back(0);
          } else {
            const OpenSig sig = open_sig_of(leg, orbits);
            w.leg_closed[o].push_back(-1);
            w.open_classes[o].push_back(std::get<2>(sig));
            w.open_signature[o].push_back(sig);
            w.term_signature.push_back(sig);
          }
        }
        std::sort(w.open_signature[o].begin(), w.open_signature[o].end());
      }
      std::sort(w.term_signature.begin(), w.term_signature.end());
      w.sorted_keys = data.obj_keys;
      std::sort(w.sorted_keys.begin(), w.sorted_keys.end());
      return w;
    }

    // The endpoint of a closed index that is NOT the given (object, leg position).
    std::pair<Idx, Idx> other_end(const ClosedSidx &closed, Idx obj, Idx pos)
    {
      const LegRef end = FunKit::other_end(closed, {static_cast<PosIdx>(obj), static_cast<PosIdx>(pos)});
      return {static_cast<Idx>(end.object), static_cast<Idx>(end.leg)};
    }

    // 1 or -1: the sign of the permutation that maps each pair's first superindex to its second
    int permutation_sign(std::vector<std::pair<Idx, Idx>> map)
    {
      std::sort(map.begin(), map.end());
      int sign = 1;
      for (std::size_t a = 0; a < map.size(); ++a)
        for (std::size_t b = a + 1; b < map.size(); ++b)
          if (map[a].second > map[b].second) sign = -sign;
      return sign;
    }

    // Grassmann sign of aligning object o2's legs with o1's, given a complete
    // map of the closed superindices, closed_map (compact t1 id -> compact t2 id). Builds the leg
    // correspondence sigma (o1 leg -> o2 leg position) and counts inversions of
    // sigma restricted to Grassmann legs. This equals the sign Mathematica's
    // RearrangeFields accumulates one transposition at a time: each adjacent swap
    // of two Grassmann legs is -1, everything else +1, and the parity of the
    // Grassmann-restricted permutation does not depend on the transposition
    // sequence chosen to realize it. Open legs pair within their equality class;
    // the superindices of the Grassmann ones are appended to open_map (o1 superindex -> o2
    // superindex), whose permutation_sign the caller must multiply. Pairing two legs
    // of a class the other way round flips both signs.
    int object_alignment_sign(const Setup &setup, const Object &o1, const Object &o2,
                              const gch::small_vector<Idx, 4> &leg_closed1,
                              const gch::small_vector<Idx, 4> &open_classes1,
                              const gch::small_vector<Idx, 4> &leg_closed2,
                              const gch::small_vector<Idx, 4> &open_classes2, const std::vector<Idx> &closed_map,
                              const TermData &d2, std::vector<std::pair<Idx, Idx>> &open_map)
    {
      const Idx k = static_cast<Idx>(o1.legs.size());
      gch::small_vector<Idx, 4> sigma(k, -1);
      gch::small_vector<char, 4> consumed(o2.legs.size(), 0);

      for (Idx a = 0; a < k; ++a) {
        const LegT &leg1 = o1.legs[a];
        Idx q = -1;
        if (leg_closed1[a] >= 0) {
          // Closed leg: its partner in o2 carries the mapped superindex and the same
          // field. If both ends of a self-loop do, the one with the same position
          // is the partner.
          const Idx sidx2 = d2.graph.closed_sidxs[closed_map[leg_closed1[a]]].sidx;
          for (Idx p = 0; p < static_cast<Idx>(o2.legs.size()); ++p)
            if (!consumed[p] && std::abs(o2.legs[p].second) == sidx2 && o2.legs[p].first == leg1.first &&
                (o2.legs[p].second > 0) == (leg1.second > 0)) {
              q = p;
              break;
            }
          if (q < 0)
            for (Idx p = 0; p < static_cast<Idx>(o2.legs.size()); ++p)
              if (!consumed[p] && std::abs(o2.legs[p].second) == sidx2 && o2.legs[p].first == leg1.first) {
                q = p;
                break;
              }
        } else {
          // Open leg: the first unconsumed leg of the same equality class
          // (field, position sign, orbit class / exact superindex).
          for (Idx p = 0; p < static_cast<Idx>(o2.legs.size()); ++p)
            if (!consumed[p] && leg_closed2[p] == -1 && o2.legs[p].first == leg1.first &&
                (o2.legs[p].second > 0) == (leg1.second > 0) && open_classes2[p] == open_classes1[a]) {
              q = p;
              break;
            }
          if (q >= 0 && setup.field_props(leg1.first).grassmann)
            open_map.emplace_back(std::abs(leg1.second), std::abs(o2.legs[q].second));
        }
        if (q < 0) loud_throw("internal error: no aligned leg for a matched object pair");
        consumed[q] = 1;
        sigma[a] = q;
      }

      // Parity of the permutation that reorders o2's legs into alignment,
      // counted on o2's own fields (each adjacent swap of two Grassmann legs of
      // o2 is one CommuteSign factor). Matched legs carry equal fields, so the
      // parity is the same counted on either side.
      int sign = 1;
      for (Idx a = 0; a < k; ++a)
        for (Idx b = a + 1; b < k; ++b)
          if (sigma[a] > sigma[b] && setup.field_props(o2.legs[sigma[a]].first).grassmann &&
              setup.field_props(o2.legs[sigma[b]].first).grassmann)
            sign = -sign;
      return sign;
    }

    // A term with everything the matcher needs to know about it
    struct TermView {
      const FTerm &term;
      const TermData &data;
      const WalkData &walk;
    };

    // The graph-isomorphism walk over two connected terms, a depth-first search with
    // backtracking. All cheap rejects have already run in the caller. Objects are nodes,
    // closed superindices are edges; the search builds a map of the objects and one of
    // the closed superindices, and the Grassmann sign is computed once afterwards from
    // the completed maps.
    class ConnectedMatcher
    {
    public:
      ConnectedMatcher(const Setup &setup, const TermView &t1, const TermView &t2)
          : setup_(setup), t1_(t1), t2_(t2), object_map_(t1.term.size(), -1), object_used_(t1.term.size(), 0),
            closed_map_(t1.data.graph.closed_sidxs.size(), -1), closed_used_(t1.data.graph.closed_sidxs.size(), 0)
      {
      }

      // The sign relating the terms, nothing if they differ
      std::optional<int> match()
      {
        const Idx s1 = rarest_object();
        for (Idx s2 = 0; s2 < static_cast<Idx>(t2_.term.size()); ++s2) {
          if (!compatible(s1, s2)) continue;
          map_object(s1, s2);
          if (extend()) return sign();
          unmap_object(s1, s2);
        }
        return std::nullopt;
      }

    private:
      // The object of t1 whose key is rarest: it has the fewest candidates in t2, so
      // starting there branches least
      Idx rarest_object() const
      {
        const auto &keys = t1_.data.obj_keys;
        std::size_t rarest = 0;
        auto fewest = std::ssize(keys) + 1;
        for (std::size_t o = 0; o < keys.size(); ++o)
          if (const auto count = std::count(keys.begin(), keys.end(), keys[o]); count < fewest) {
            rarest = o;
            fewest = count;
          }
        return static_cast<Idx>(rarest);
      }

      // Whether the objects may correspond, going by their keys and open legs
      bool compatible(Idx o1, Idx o2) const
      {
        return t1_.data.obj_keys[o1] == t2_.data.obj_keys[o2] &&
               t1_.walk.open_signature[o1] == t2_.walk.open_signature[o2];
      }

      void map_object(Idx o1, Idx o2)
      {
        object_map_[o1] = o2;
        object_used_[o2] = 1;
        stack_.emplace_back(o1, o2);
      }

      // Undoes map_object, for the last pair on the stack
      void unmap_object(Idx o1, Idx o2)
      {
        stack_.pop_back();
        object_map_[o1] = -1;
        object_used_[o2] = 0;
      }

      // The first leg of o1 whose closed superindex is not mapped yet, -1 if there is none
      Idx unmapped_leg(Idx o1) const
      {
        const auto &closed = t1_.walk.leg_closed[o1];
        for (Idx leg = 0; leg < static_cast<Idx>(closed.size()); ++leg)
          if (closed[leg] >= 0 && closed_map_[closed[leg]] == -1) return leg;
        return -1;
      }

      // One step of the search: take the top pair, map its first unmapped closed leg to
      // every compatible leg of the partner object, recurse, undo on failure. A pair with
      // no unmapped legs is popped. On failure the state is restored before returning.
      bool extend()
      {
        if (stack_.empty()) return true;
        const auto [o1, o2] = stack_.back();
        const Idx p = unmapped_leg(o1);

        if (p == -1) { // fully processed
          stack_.pop_back();
          if (extend()) return true;
          stack_.emplace_back(o1, o2);
          return false;
        }

        gch::small_vector<Idx, 4> tried; // a self-loop superindex occurs at two legs of o2
        for (Idx q = 0; q < static_cast<Idx>(t2_.term[o2].legs.size()); ++q) {
          const Idx c2 = t2_.walk.leg_closed[o2][q];
          if (c2 < 0 || closed_used_[c2]) continue;
          if (t2_.term[o2].legs[q].first != t1_.term[o1].legs[p].first) continue;
          if (std::find(tried.begin(), tried.end(), c2) != tried.end()) continue;
          tried.push_back(c2);
          if (extend_along(o1, p, o2, q)) return true;
        }
        return false;
      }

      // Maps the line at leg p of o1 to the line at leg q of o2, with the objects at their
      // other ends, and goes on. The legs carry the same field.
      bool extend_along(Idx o1, Idx p, Idx o2, Idx q)
      {
        const Idx c1 = t1_.walk.leg_closed[o1][p];
        const Idx c2 = t2_.walk.leg_closed[o2][q];
        const auto [n1, p1] = other_end(t1_.data.graph.closed_sidxs[c1], o1, p);
        const auto [n2, p2] = other_end(t2_.data.graph.closed_sidxs[c2], o2, q);
        const LegT &leg1 = t1_.term[o1].legs[p], &end1 = t1_.term[n1].legs[p1];
        const LegT &leg2 = t2_.term[o2].legs[q], &end2 = t2_.term[n2].legs[p2];

        // The other ends must carry the same field, too. The two orientations of a fermion
        // loop therefore differ here; only a symmetry of the equation can identify them.
        if (end1.first != end2.first) return false;
        // Upper/lower position plays no part, except on a Grassmann line with
        // the same field at both ends: X^a Y_a = (-1)^{aa} X_a Y^a, so its
        // ends must not exchange their positions. A line made by contracting a
        // metric has partner fields at its ends, and its sign is already in the
        // coefficient. On a self-loop the exchange only reorders the object's
        // legs, which object_alignment_sign counts.
        if (n1 != o1 && leg1.first == end1.first && setup_.field_props(leg1.first).grassmann &&
            (leg1.second > 0) != (leg2.second > 0))
          return false;

        const bool closes_loop = object_map_[n1] != -1;
        if (closes_loop) {
          if (object_map_[n1] != n2) return false; // both walks must arrive at the same object
        } else {
          if (object_used_[n2] || !compatible(n1, n2)) return false;
          map_object(n1, n2);
        }
        closed_map_[c1] = c2;
        closed_used_[c2] = 1;

        if (extend()) return true;

        closed_map_[c1] = -1;
        closed_used_[c2] = 0;
        if (!closes_loop) unmap_object(n1, n2);
        return false;
      }

      // The Grassmann sign of the completed maps
      int sign() const
      {
        if (std::ranges::find(object_map_, Idx(-1)) != object_map_.end())
          loud_throw("internal error: incomplete object map on a connected term");
        int sign = 1;
        std::vector<std::pair<Idx, Idx>> open_map;
        for (std::size_t o1 = 0; o1 < object_map_.size(); ++o1) {
          const Idx o2 = object_map_[o1];
          sign *= object_alignment_sign(setup_, t1_.term[o1], t2_.term[o2], t1_.walk.leg_closed[o1],
                                        t1_.walk.open_classes[o1], t2_.walk.leg_closed[o2], t2_.walk.open_classes[o2],
                                        closed_map_, t2_.data, open_map);
        }
        return sign * permutation_sign(std::move(open_map));
      }

      const Setup &setup_;
      const TermView &t1_, &t2_;
      std::vector<Idx> object_map_;            // object of t1 -> object of t2, -1 if not mapped yet
      std::vector<char> object_used_;          // whether an object of t2 is mapped to
      std::vector<Idx> closed_map_;            // closed superindex of t1 -> that of t2, as positions; -1 if not yet
      std::vector<char> closed_used_;          // whether a closed superindex of t2 is mapped to
      std::vector<std::pair<Idx, Idx>> stack_; // mapped pairs not yet fully processed
    };

    // The sign relating two terms whose object lists agree leg by leg, except that
    // open superindices may be replaced by others of their class. Sound for any term,
    // since no object moves.
    std::optional<int> match_in_place(const Setup &setup, const FTerm &t1, const WalkData &w1, const FTerm &t2,
                                      const WalkData &w2)
    {
      if (t1.size() != t2.size()) return std::nullopt;
      std::vector<std::pair<Idx, Idx>> open_map;
      for (std::size_t o = 0; o < t1.size(); ++o) {
        if (t1[o].type != t2[o].type || t1[o].legs.size() != t2[o].legs.size()) return std::nullopt;
        for (std::size_t p = 0; p < t1[o].legs.size(); ++p) {
          const LegT &leg1 = t1[o].legs[p];
          const LegT &leg2 = t2[o].legs[p];
          if (leg1.first != leg2.first || (leg1.second > 0) != (leg2.second > 0)) return std::nullopt;
          const bool open = w1.leg_closed[o][p] == -1;
          if (open != (w2.leg_closed[o][p] == -1)) return std::nullopt;
          if (open ? w1.open_classes[o][p] != w2.open_classes[o][p] : leg1.second != leg2.second) return std::nullopt;
          if (open && setup.field_props(leg1.first).grassmann)
            open_map.emplace_back(std::abs(leg1.second), std::abs(leg2.second));
        }
      }
      return permutation_sign(std::move(open_map));
    }

    // Compares two terms from their precomputed data: cheap rejects first, then
    // the walk. Open legs compare by their equality class — exact superindices when
    // no orbits are active.
    std::optional<int> terms_equal_impl(const Setup &setup, const TermView &view1, const TermView &view2)
    {
      const auto &[t1, d1, w1] = view1;
      const auto &[t2, d2, w2] = view2;
      // Objects in the same order: sound for bare Grassmann fields, too
      if (const auto sign = match_in_place(setup, t1, w1, t2, w2)) return sign;

      // Cheap rejects.
      if (t1.size() != t2.size()) return std::nullopt;
      if (d1.graph.closed_sidxs.size() != d2.graph.closed_sidxs.size()) return std::nullopt;
      if (w1.term_signature != w2.term_signature) return std::nullopt;
      if (w1.sorted_keys != w2.sorted_keys) return std::nullopt;
      // No edges to walk and not bit-identical: with orbit matching the open
      // legs may still pair up freely, but only for a single object.
      if (d1.graph.closed_sidxs.empty()) {
        if (t1.size() != 1) return std::nullopt;
        if (d1.obj_keys[0] != d2.obj_keys[0]) return std::nullopt;
        if (w1.open_signature[0] != w2.open_signature[0]) return std::nullopt;
        std::vector<Idx> closed_map; // no closed indices
        std::vector<std::pair<Idx, Idx>> open_map;
        const int sign = object_alignment_sign(setup, t1[0], t2[0], w1.leg_closed[0], w1.open_classes[0],
                                               w2.leg_closed[0], w2.open_classes[0], closed_map, d2, open_map);
        return sign * permutation_sign(std::move(open_map));
      }

      // The walk follows the lines, so it would map one component of a disconnected
      // term and wrongly declare success. Such terms stay unmerged, which is correct
      // but longer than necessary.
      const bool disc1 = d1.graph.components > 1 && t1.size() > 1;
      const bool disc2 = d2.graph.components > 1 && t2.size() > 1;
      if (disc1 || disc2) return std::nullopt;

      // The walk maps objects
      // regardless of their position in the term product, so the sign of commuting
      // bare Grassmann fields past each other is not tracked. Such terms stay
      // unmerged as well.
      if (d1.grassmann_field_count != 0 || d2.grassmann_field_count != 0) return std::nullopt;

      return ConnectedMatcher(setup, view1, view2).match();
    }
  } // namespace

  std::optional<int> terms_equal(const Setup &setup, const FTerm &t1, const TermData &d1, const FTerm &t2,
                                 const TermData &d2)
  {
    if (has_AnyField(t1) || has_AnyField(t2))
      loud_throw("terms_equal requires fully truncated terms (no AnyField); run truncate first");

    // No orbits: open legs must match exactly.
    const OpenOrbits none;
    const WalkData w1 = make_walk_data(t1, d1, none);
    const WalkData w2 = make_walk_data(t2, d2, none);
    return terms_equal_impl(setup, {t1, d1, w1}, {t2, d2, w2});
  }

  std::optional<int> terms_equal(const Setup &setup, FTerm t1, FTerm t2)
  {
    if (has_AnyField(t1) || has_AnyField(t2))
      loud_throw("terms_equal requires fully truncated terms (no AnyField); run truncate first");

    // Compare the tensor structures only: reset the coefficients, then fold the
    // normalization signs (Grassmann leg sorting) into them. The relative sign
    // of the two structures is n1 * n2 * s, since each n is +-1.
    t1.value = 1;
    t2.value = 1;
    normalize(setup, t1);
    normalize(setup, t2);
    canonicalize_indices(t1);
    canonicalize_indices(t2);

    const TermData d1 = precompute_term_data(setup, t1);
    const TermData d2 = precompute_term_data(setup, t2);
    const auto sign = terms_equal(setup, t1, d1, t2, d2);
    if (!sign) return std::nullopt;
    return static_cast<int>(t1.value.num() * t2.value.num()) * *sign;
  }

  bool same_objects(const FTerm &t1, const FTerm &t2)
  {
    // Slice down to the object vectors so FTerm::value stays out of the comparison.
    return static_cast<const std::vector<Object> &>(t1) == static_cast<const std::vector<Object> &>(t2);
  }

  TermData precompute_term_data(const Setup &setup, const FTerm &term)
  {
    TermData data;
    data.graph = term_graph(term);

    // Per-object content keys.
    data.obj_keys.reserve(term.size());
    for (const auto &obj : term)
      data.obj_keys.push_back(obj_key(obj));

    // Bare Field objects carrying a Grassmann field; the matcher refuses terms
    // that have any. AnyField legs are skipped — their Grassmann nature is
    // undetermined, and terms containing them are refused by the matcher anyway.
    data.grassmann_field_count = 0;
    for (const auto &obj : term)
      if (obj.type == ObjectType::Field)
        for (const auto &leg : obj.legs)
          if (leg.first != AnyField && setup.field_props(leg.first).grassmann) ++data.grassmann_field_count;

    return data;
  }

  namespace
  {
    // Order-sensitive structural hash over the full object list including leg
    // indices (coefficient excluded). Used by the exact-duplicate pre-pass;
    // always verified with same_objects before merging.
    std::uint64_t term_hash(const FTerm &term)
    {
      std::uint64_t h = static_cast<std::uint64_t>(term.size());
      for (const auto &obj : term) {
        hash_combine(h, to_hashable(obj.type));
        for (const auto &leg : obj.legs) {
          hash_combine(h, to_hashable(leg.first));
          hash_combine(h, to_hashable(leg.second));
        }
      }
      return h;
    }

    Idx apply_symmetry(Idx signed_idx, const CompiledSymmetry &sym)
    {
      const Idx name = std::abs(signed_idx);
      for (const auto &[from, to] : sym.rules)
        if (from == name) return signed_idx > 0 ? to : -to;
      return signed_idx;
    }

    // Symmetry-transformed copy for a retry comparison. Rules only permute open
    // superindices, and canonicalize_indices(FEq&) keeps all closed superindices above every
    // open superindex, so the TermData (adjacency, object keys, components) stays
    // valid; only the term and its WalkData need rebuilding.
    FTerm apply_symmetry(const FTerm &term, const CompiledSymmetry &sym)
    {
      FTerm ret = term;
      for (auto &obj : ret)
        for (auto &leg : obj.legs)
          leg.second = apply_symmetry(leg.second, sym);
      return ret;
    }

    // splitmix64: spreads a value over all bits, so that sums of mixed values make good hashes
    std::uint64_t mix(std::uint64_t value)
    {
      value += 0x9e3779b97f4a7c15ull;
      value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ull;
      value = (value ^ (value >> 27)) * 0x94d049bb133111ebull;
      return value ^ (value >> 31);
    }

    // A hash that agrees for any two terms terms_equal_impl can match: the matcher
    // pairs objects with equal keys and equal open legs (WalkData::open_signature),
    // so it is a sum over the objects, and within each over its open legs. The objects
    // at the ends of paired lines are paired as well, and the fields there agree, so an
    // object's hash may also contain those of its neighbours. With a symmetry, the hash
    // of the term's image under it.
    std::uint64_t match_hash(const FTerm &term, const TermData &data, const OpenOrbits &orbits,
                             const CompiledSymmetry *symmetry = nullptr)
    {
      gch::small_vector<std::uint64_t, 16> objects(data.obj_keys.begin(), data.obj_keys.end());
      for (const OpenSidx &open : data.graph.open_sidxs) {
        LegT leg = term[open.leg.object].legs[open.leg.leg];
        if (symmetry) leg.second = apply_symmetry(leg.second, *symmetry);
        const auto [field, position, sidx_class] = open_sig_of(leg, orbits);
        std::uint64_t hash = to_hashable(field);
        hash_combine(hash, to_hashable(position));
        hash_combine(hash, to_hashable(sidx_class));
        objects[open.leg.object] += mix(hash);
      }

      // After r rounds, an object's hash knows everything up to r lines away. Few different
      // diagrams still agree after three.
      for (int round = 0; round < 3; ++round) {
        gch::small_vector<std::uint64_t, 16> next;
        for (const std::uint64_t object : objects)
          next.push_back(mix(object));
        const auto add_neighbour = [&](const LegRef &here, const LegRef &there) {
          std::uint64_t hash = objects[there.object];
          hash_combine(hash, to_hashable(term[here.object].legs[here.leg].first));
          hash_combine(hash, to_hashable(term[there.object].legs[there.leg].first));
          next[here.object] += mix(hash);
        };
        for (const ClosedSidx &closed : data.graph.closed_sidxs) {
          add_neighbour(closed.ends[0], closed.ends[1]);
          add_neighbour(closed.ends[1], closed.ends[0]);
        }
        objects = std::move(next);
      }

      std::uint64_t result = 0;
      for (const std::uint64_t object : objects)
        result += mix(object);
      return result;
    }

    // Completes the groups under the symmetries, which form a group themselves: a
    // symmetry maps a group of exchangeable superindices to another such group, and two
    // groups that share a superindex are one. Every combined symmetry is then one of
    // `symmetries` times permutations within the groups.
    void complete_groups(std::vector<std::vector<Idx>> &groups, const std::vector<CompiledSymmetry> &symmetries)
    {
      for (std::size_t g = 0; g < groups.size(); ++g)
        for (const CompiledSymmetry &symmetry : symmetries) {
          std::vector<Idx> image;
          for (const Idx sidx : groups[g])
            image.push_back(apply_symmetry(sidx, symmetry));
          std::sort(image.begin(), image.end());
          if (std::find(groups.begin(), groups.end(), image) != groups.end()) continue;

          unite(groups, std::move(image)); // and start over
          complete_groups(groups, symmetries);
          return;
        }
    }

    // How simplify may permute the open superindices
    struct OpenSymmetries {
      OpenOrbits orbits;                   // superindices exchangeable one by one, handled inside the matcher
      std::vector<CompiledSymmetry> rules; // the other symmetries, tried one after another
      OpenOrbits related;                  // superindices that any symmetry maps to each other
    };

    OpenSymmetries open_symmetries(const Setup &setup, const Symmetries &symmetries, const std::vector<LegT> &external)
    {
      const auto is_grassmann = [&](Idx sidx) {
        const auto leg = std::find_if(external.begin(), external.end(),
                                      [&](const LegT &open) { return std::abs(open.second) == sidx; });
        return setup.field_props(leg->first).grassmann;
      };

      OpenSymmetries result;
      result.rules = symmetries.build(setup, external);
      std::vector<std::vector<Idx>> groups = symmetries.exchange_groups(setup, external);
      // A swap of two superindices with the sign of their field is an exchange. The matcher
      // is much faster with those than with separate symmetries.
      for (const CompiledSymmetry &symmetry : result.rules) {
        if (symmetry.rules.size() != 2) continue;
        const auto [a, b] = symmetry.rules[0];
        if (symmetry.factor == (is_grassmann(a) ? -1 : 1)) unite(groups, {a, b});
      }
      complete_groups(groups, result.rules);
      result.orbits = OpenOrbits(groups);

      for (const Symmetry &symmetry : symmetries.all())
        for (const std::vector<Idx> &cycle : symmetry.cycles)
          unite(groups, cycle);
      result.related = OpenOrbits(groups);

      // The matcher already covers the symmetries that stay within the orbits; their signs must agree
      std::erase_if(result.rules, [&](const CompiledSymmetry &symmetry) {
        std::vector<std::pair<Idx, Idx>> grassmann;
        for (const auto &[from, to] : symmetry.rules) {
          if (result.orbits.class_of(from) != result.orbits.class_of(to)) return false;
          if (is_grassmann(from)) grassmann.emplace_back(from, to);
        }
        if (permutation_sign(std::move(grassmann)) != symmetry.factor)
          throw InputError("The symmetries contradict each other: the cycles give " + to_text(symmetry) +
                           " the factor " + std::to_string(symmetry.factor) + ", the exchanges the opposite.");
        return true;
      });
      return result;
    }

    // The terms of an equation, prepared for comparing any two of them
    struct PreparedTerms {
      OpenSymmetries symmetries;
      std::vector<TermData> data; // per term, like the following
      std::vector<WalkData> walk;
      std::vector<std::uint64_t> hashes; // see match_hash
      std::vector<std::uint64_t> keys;   // hashes that agree for terms related by a symmetry, too
    };

    PreparedTerms prepare_terms(const Setup &setup, const Symmetries &symmetries, const FEq &feq)
    {
      const std::size_t n = feq.size();
      PreparedTerms result;
      result.data.resize(n);
      for_each_term(n, [&](std::size_t i) { result.data[i] = precompute_term_data(setup, feq[i]); });

      std::vector<LegT> external; // the open legs of the equation
      for (std::size_t i = 0; i < n; ++i)
        for (const OpenSidx &open : result.data[i].graph.open_sidxs) {
          const LegT &leg = feq[i][open.leg.object].legs[open.leg.leg];
          if (std::find(external.begin(), external.end(), leg) == external.end()) external.push_back(leg);
        }
      result.symmetries = open_symmetries(setup, symmetries, external);

      result.walk.resize(n);
      result.hashes.resize(n);
      result.keys.resize(n);
      for_each_term(n, [&](std::size_t i) {
        result.walk[i] = make_walk_data(feq[i], result.data[i], result.symmetries.orbits);
        result.hashes[i] = match_hash(feq[i], result.data[i], result.symmetries.orbits);
        result.keys[i] = result.symmetries.rules.empty()
                             ? result.hashes[i]
                             : match_hash(feq[i], result.data[i], result.symmetries.related);
      });
      return result;
    }

    // The terms in groups, each in ascending order: terms of different groups never merge
    std::vector<std::vector<Idx>> make_buckets(const PreparedTerms &prepared)
    {
      std::unordered_map<std::uint64_t, std::vector<Idx>> by_key;
      for (Idx i = 0; i < std::ssize(prepared.keys); ++i)
        by_key[prepared.keys[i]].push_back(i);
      std::vector<std::vector<Idx>> buckets;
      for (auto &[key, bucket] : by_key)
        if (bucket.size() > 1) buckets.push_back(std::move(bucket));
      return buckets;
    }

    // Merges the terms of each bucket that are identical already, which is sound for any
    // Grassmann content. Merged terms get the coefficient 0 and leave their bucket.
    void merge_identical(FEq &feq, std::vector<std::vector<Idx>> &buckets)
    {
      const bool parallel = feq.size() >= std::size_t(FUNKIT_OMP_MIN);
      parallel_for(std::ssize(buckets), 1, parallel, [&](std::int64_t b) { // no term is in two buckets
        std::unordered_map<std::uint64_t, Idx> seen;
        std::erase_if(buckets[b], [&](const Idx i) {
          const auto [it, first] = seen.try_emplace(term_hash(feq[i]), i);
          // Different terms with the same hash are left to find_leaders
          if (first || !same_objects(feq[it->second], feq[i])) return false;
          feq[it->second].value += feq[i].value;
          feq[i].value = 0;
          return true;
        });
      });
    }

    // The sign relating terms i and j, compared as they are, then with j transformed by
    // each symmetry. `image_hashes` holds the match_hash of the images of j, in the order
    // of the symmetries. They do not depend on i, so they are computed when first needed
    // and kept for all i. Only an image with the hash of term i is built and compared.
    std::optional<int> match_with_symmetries(const Setup &setup, const FEq &feq, const PreparedTerms &prepared, Idx i,
                                             Idx j, std::vector<std::uint64_t> &image_hashes)
    {
      const auto &[symmetries, data, walk, hashes, keys] = prepared;
      const TermView term_i{feq[i], data[i], walk[i]};
      if (const auto sign = terms_equal_impl(setup, term_i, {feq[j], data[j], walk[j]})) return sign;
      for (std::size_t s = 0; s < symmetries.rules.size(); ++s) {
        const CompiledSymmetry &symmetry = symmetries.rules[s];
        if (s == image_hashes.size()) image_hashes.push_back(match_hash(feq[j], data[j], symmetries.orbits, &symmetry));
        if (image_hashes[s] != hashes[i]) continue;
        const FTerm image = apply_symmetry(feq[j], symmetry);
        const WalkData image_walk = make_walk_data(image, data[j], symmetries.orbits);
        if (const auto sign = terms_equal_impl(setup, term_i, {image, data[j], image_walk}))
          return *sign * symmetry.factor;
      }
      return std::nullopt;
    }

    // An earlier term that a term equals up to a sign
    struct Leader {
      Idx term = -1; // -1 if there is none
      int sign = 1;
    };

    // For every term, the first earlier term of its bucket that it matches. This only
    // reads the terms, so all can be looked up in parallel.
    std::vector<Leader> find_leaders(const Setup &setup, const FEq &feq, const PreparedTerms &prepared,
                                     const std::vector<std::vector<Idx>> &buckets)
    {
      std::vector<std::pair<std::size_t, std::size_t>> items; // (bucket, position)
      for (std::size_t b = 0; b < buckets.size(); ++b)
        for (std::size_t position = 1; position < buckets[b].size(); ++position)
          items.emplace_back(b, position);

      std::vector<Leader> leaders(feq.size());
      // Each symmetry is one more comparison
      const bool parallel = items.size() * (1 + prepared.symmetries.rules.size()) >= std::size_t(FUNKIT_OMP_MIN);
      parallel_for(std::ssize(items), 8, parallel, [&](std::int64_t k) {
        const auto [b, position] = items[k];
        const Idx j = buckets[b][position];
        std::vector<std::uint64_t> image_hashes;
        for (std::size_t a = 0; a < position; ++a) {
          const Idx i = buckets[b][a];
          if (const auto sign = match_with_symmetries(setup, feq, prepared, i, j, image_hashes)) {
            leaders[j] = {i, *sign};
            return;
          }
        }
      });
      return leaders;
    }

    // Adds every term to the first of its chain of leaders and sets its own coefficient
    // to 0. Equality is transitive: t_j = s1 t_i and t_i = s2 t_r give t_j = s1 s2 t_r.
    void merge_into_leaders(FEq &feq, std::vector<Leader> leaders)
    {
      for (std::size_t j = 0; j < feq.size(); ++j) {
        if (leaders[j].term == -1) continue;
        // Leaders come earlier, so the chain of this one is resolved already
        if (const Leader &next = leaders[leaders[j].term]; next.term != -1)
          leaders[j] = {next.term, leaders[j].sign * next.sign};
        feq[leaders[j].term].value += leaders[j].sign * feq[j].value;
        feq[j].value = 0;
      }
    }
  } // namespace

  void simplify(const Setup &setup, FEq &feq, const Options &options)
  {
    Symmetries none;
    none.finalize();
    simplify(setup, none, feq, options);
  }

  void simplify(const Setup &setup, const Symmetries &symmetries, FEq &feq, const Options &options)
  {
    if (options.verbosity > 0) std::cout << "\n===========> Simplifying..." << std::endl;

    for_each_term(feq.size(), [&](std::size_t i) {
      if (has_AnyField(feq[i]))
        throw InputError("simplify requires a fully truncated equation (no AnyField); run truncate first");
    });

    // Bring every term into normal form. prune resolves leftover sign factors and metrics. It
    // must run before canonicalize_indices, since contracting a metric renames superindices.
    for_each_term(feq.size(), [&](std::size_t i) {
      prune(setup, feq[i]);
      normalize(setup, feq[i]);
      reduce(feq[i]);
    });
    std::erase_if(feq, [](const FTerm &term) { return term.value.is_zero(); });
    canonicalize_indices(feq);
    const std::size_t before = feq.size();
    merge_equal_terms(setup, symmetries, feq);

    if (options.verbosity > 0)
      std::cout << "Simplified " << before << " terms to " << feq.size() << " terms." << std::endl;
  }

  void merge_equal_terms(const Setup &setup, const Symmetries &symmetries, FEq &feq)
  {
    // A vanishing equation has no external legs to check the symmetries against
    if (feq.empty()) return;

    // The steps below run in parallel, but their result does not depend on the number of threads
    const PreparedTerms prepared = prepare_terms(setup, symmetries, feq);
    std::vector<std::vector<Idx>> buckets = make_buckets(prepared);
    merge_identical(feq, buckets);
    merge_into_leaders(feq, find_leaders(setup, feq, prepared, buckets));
    std::erase_if(feq, [](const FTerm &term) { return term.value.is_zero(); });
  }
} // namespace FunKit
