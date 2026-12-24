#include <algorithm>
#include <optional>
#include <stdexcept>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "funkit.hpp"

using namespace FunKit;

// canonicalize_indices renumbers only the *closed* (dummy) indices of a term to
// a compact deterministic range that starts just above the largest open index,
// leaving every open (externally visible) superindex untouched. See simplify.hpp.
//
//   1. Count occurrences of each index *name* |leg.second|.
//   2. count 1 -> open, count 2 -> closed, anything else -> throw.
//   3. base = 1 + max over open legs of |index|   (1 when there are no open legs).
//   4. Walk objects in order, legs in order; the first time a closed superindex is
//      seen assign it base, base+1, ... and rewrite BOTH occurrences, preserving
//      each occurrence's own sign (upper/lower position).

TEST_CASE("Canonicalize: prompt example", "[simplify][canonicalize]")
{
  // Gamma_{a c d} G^{d c} phi_b  with open a=1, b=2 and closed c=5, d=6.
  // Closed legs carry opposite signs on their two occurrences.
  FTerm term;
  term.push_back({ObjectType::GammaN, {{0, 1}, {0, 5}, {0, 6}}}); // Gamma_{a c d}
  term.push_back({ObjectType::Propagator, {{0, -6}, {0, -5}}});   // G^{d c}
  term.push_back({ObjectType::Field, {{0, 2}}});                  // phi_b

  canonicalize_indices(term);

  // base = 1 + max(|open|) = 1 + max(1, 2) = 3.
  // c (first seen +5 in Gamma) -> 3, d (first seen +6 in Gamma) -> 4.
  // Open a=1, b=2 are never touched.
  REQUIRE(term.size() == 3);
  REQUIRE(term[0].legs == decltype(term[0].legs){{0, 1}, {0, 3}, {0, 4}}); // Gamma_{a 3 4}
  REQUIRE(term[1].legs == decltype(term[1].legs){{0, -4}, {0, -3}});       // G^{4 3}
  REQUIRE(term[2].legs == decltype(term[2].legs){{0, 2}});                 // phi_b
}

TEST_CASE("Canonicalize: relabeling invariance", "[simplify][canonicalize]")
{
  // The same diagram written with different closed superindices must canonicalize to
  // the identical bit pattern (this is what lets the hash pre-pass dedupe it).
  FTerm a;
  a.push_back({ObjectType::GammaN, {{0, 1}, {0, 5}, {0, 6}}});
  a.push_back({ObjectType::Propagator, {{0, -6}, {0, -5}}});
  a.push_back({ObjectType::Field, {{0, 2}}});

  FTerm b; // closed superindices x=8, y=9 instead of c=5, d=6
  b.push_back({ObjectType::GammaN, {{0, 1}, {0, 8}, {0, 9}}});
  b.push_back({ObjectType::Propagator, {{0, -9}, {0, -8}}});
  b.push_back({ObjectType::Field, {{0, 2}}});

  canonicalize_indices(a);
  canonicalize_indices(b);

  REQUIRE(a.size() == b.size());
  for (std::size_t i = 0; i < a.size(); ++i)
    REQUIRE(a[i] == b[i]);
}

TEST_CASE("Canonicalize: open superindices untouched, base above max open", "[simplify][canonicalize]")
{
  // Open indices 10 and 7, one closed index c=3. base = 1 + max(10, 7) = 11.
  FTerm term;
  term.push_back({ObjectType::Propagator, {{0, 10}, {0, 3}}}); // open a=10, closed c=+3
  term.push_back({ObjectType::Propagator, {{0, -3}, {0, 7}}}); // closed c=-3, open b=7

  canonicalize_indices(term);

  REQUIRE(term[0].legs == decltype(term[0].legs){{0, 10}, {0, 11}}); // a untouched, c -> 11
  REQUIRE(term[1].legs == decltype(term[1].legs){{0, -11}, {0, 7}}); // c -> -11, b untouched
}

TEST_CASE("Canonicalize: no open legs -> base is 1", "[simplify][canonicalize]")
{
  // A closed self-contraction with no open legs: base falls back to 1.
  FTerm term;
  term.push_back({ObjectType::Propagator, {{0, 4}, {0, -4}}}); // c appears +4 and -4

  canonicalize_indices(term);

  REQUIRE(term[0].legs == decltype(term[0].legs){{0, 1}, {0, -1}});
}

TEST_CASE("Canonicalize: first occurrence sign is preserved", "[simplify][canonicalize]")
{
  // The closed superindex c is first encountered in its *upper* (negative) position;
  // the fresh value must inherit that sign, and the partner the opposite one.
  FTerm term;
  term.push_back({ObjectType::Propagator, {{0, 1}, {0, -5}}}); // open a=1, closed c=-5 first
  term.push_back({ObjectType::Propagator, {{0, 5}, {0, 2}}});  // closed c=+5, open b=2

  canonicalize_indices(term);

  // base = 1 + max(1, 2) = 3; first (negative) occurrence -> -3, partner -> +3.
  REQUIRE(term[0].legs == decltype(term[0].legs){{0, 1}, {0, -3}});
  REQUIRE(term[1].legs == decltype(term[1].legs){{0, 3}, {0, 2}});
}

TEST_CASE("Canonicalize: FEq overload canonicalizes each term", "[simplify][canonicalize]")
{
  // Each term is canonicalized independently; two copies of the same diagram
  // written with different closed superindices must collapse to the same bit pattern.
  FEq feq;
  feq.push_back({});
  feq[0].push_back({ObjectType::GammaN, {{0, 1}, {0, 5}, {0, 6}}});
  feq[0].push_back({ObjectType::Propagator, {{0, -6}, {0, -5}}});
  feq[0].push_back({ObjectType::Field, {{0, 2}}});
  feq.push_back({});
  feq[1].push_back({ObjectType::GammaN, {{0, 1}, {0, 8}, {0, 9}}});
  feq[1].push_back({ObjectType::Propagator, {{0, -9}, {0, -8}}});
  feq[1].push_back({ObjectType::Field, {{0, 2}}});

  canonicalize_indices(feq);

  REQUIRE(feq.size() == 2);
  REQUIRE(feq[0].size() == feq[1].size());
  for (std::size_t i = 0; i < feq[0].size(); ++i)
    REQUIRE(feq[0][i] == feq[1][i]);
  // ...and the shared canonical form is the expected one.
  REQUIRE(feq[0][0].legs == decltype(feq[0][0].legs){{0, 1}, {0, 3}, {0, 4}});
  REQUIRE(feq[0][1].legs == decltype(feq[0][1].legs){{0, -4}, {0, -3}});
}

TEST_CASE("Canonicalize: index appearing 3+ times throws", "[simplify][canonicalize]")
{
  // A closed superindex joins exactly two legs
  FTerm term;
  term.push_back({ObjectType::GammaN, {{0, 5}, {0, 5}, {0, 5}}}); // index 5 appears 3x

  REQUIRE_THROWS_AS(canonicalize_indices(term), std::runtime_error);
}

// precompute_term_data caches everything the matcher needs about a term: the
// sorted closed superindices with their two (object, leg) endpoints, the sorted open
// legs, per-object content keys, connected components,
// and the bare-Grassmann-field count. See simplify.hpp.

TEST_CASE("TermData: classification, adjacency, components", "[simplify][termdata]")
{
  auto [setup, feq] = parse(BOILERPLATE_DIR + "yukawa.toml");
  const FieldIdx phi = setup.field_to_idx("phi");

  // Gamma_{a c d} G^{d c} phi_b: open a=1, b=2, closed c=5, d=6.
  FTerm term;
  term.push_back({ObjectType::GammaN, {{phi, 1}, {phi, 5}, {phi, 6}}});
  term.push_back({ObjectType::Propagator, {{phi, -6}, {phi, -5}}});
  term.push_back({ObjectType::Field, {{phi, 2}}});

  const TermData data = precompute_term_data(setup, term);

  // Endpoints of c=5: leg 1 of the GammaN and leg 1 of the Propagator;
  // endpoints of d=6: leg 2 of the GammaN and leg 0 of the Propagator.
  REQUIRE(data.graph.closed_sidxs == std::vector<FunKit::ClosedSidx>{{5, {{{0, 1}, {1, 1}}}}, {6, {{{0, 2}, {1, 0}}}}});
  REQUIRE(data.graph.open_sidxs == std::vector<FunKit::OpenSidx>{{1, {0, 0}}, {2, {2, 0}}});
  REQUIRE(data.obj_keys.size() == 3);

  // GammaN and Propagator are joined by c and d; the bare field is a singleton.
  REQUIRE(data.graph.components == 2);
  REQUIRE(data.graph.component == std::vector<FunKit::PosIdx>{0, 0, 1});
  REQUIRE(data.grassmann_field_count == 0);
}

TEST_CASE("TermData: object keys depend on type and fields only", "[simplify][termdata]")
{
  auto [setup, feq] = parse(BOILERPLATE_DIR + "yukawa.toml");
  const FieldIdx phi = setup.field_to_idx("phi");
  const FieldIdx psi = setup.field_to_idx("psi");

  FTerm a;
  a.push_back({ObjectType::GammaN, {{phi, 1}, {phi, 5}, {phi, 6}}});
  a.push_back({ObjectType::Propagator, {{phi, -6}, {phi, -5}}});
  a.push_back({ObjectType::Field, {{phi, 2}}});

  // The same diagram with its objects permuted, closed superindices renamed and legs in a different order
  FTerm b;
  b.push_back({ObjectType::Field, {{phi, 2}}});
  b.push_back({ObjectType::Propagator, {{phi, -8}, {phi, -9}}});
  b.push_back({ObjectType::GammaN, {{phi, 9}, {phi, 8}, {phi, 1}}});

  const std::vector<std::uint64_t> keys_a = precompute_term_data(setup, a).obj_keys;
  const std::vector<std::uint64_t> keys_b = precompute_term_data(setup, b).obj_keys;
  REQUIRE(keys_b == std::vector<std::uint64_t>{keys_a[2], keys_a[1], keys_a[0]});

  FTerm c = a;
  c[2].legs[0].first = psi;
  REQUIRE(precompute_term_data(setup, c).obj_keys[2] != keys_a[2]);
}

TEST_CASE("TermData: connected term has one component", "[simplify][termdata]")
{
  auto [setup, feq] = parse(BOILERPLATE_DIR + "yukawa.toml");
  const FieldIdx phi = setup.field_to_idx("phi");

  // A single closed loop: G^{c}{}_{c} traced against a 2-point vertex.
  FTerm term;
  term.push_back({ObjectType::Propagator, {{phi, 1}, {phi, 2}}});
  term.push_back({ObjectType::GammaN, {{phi, -1}, {phi, -2}}});

  const TermData data = precompute_term_data(setup, term);
  REQUIRE(data.graph.components == 1);
  REQUIRE(data.graph.component == std::vector<FunKit::PosIdx>{0, 0});
  REQUIRE(data.graph.open_sidxs.empty());
}

TEST_CASE("TermData: product of two loops", "[simplify][termdata]")
{
  auto [setup, feq] = parse(BOILERPLATE_DIR + "yukawa.toml");
  const FieldIdx phi = setup.field_to_idx("phi");

  // Two disjoint self-contractions.
  FTerm term;
  term.push_back({ObjectType::Propagator, {{phi, 1}, {phi, -1}}});
  term.push_back({ObjectType::Propagator, {{phi, 2}, {phi, -2}}});

  const TermData data = precompute_term_data(setup, term);
  REQUIRE(data.graph.components == 2);
  REQUIRE(data.graph.component == std::vector<FunKit::PosIdx>{0, 1});
  // Self-loop adjacency: both endpoints on the same object.
  REQUIRE(data.graph.closed_sidxs == std::vector<FunKit::ClosedSidx>{{1, {{{0, 0}, {0, 1}}}}, {2, {{{1, 0}, {1, 1}}}}});
}

TEST_CASE("TermData: bare Grassmann field count", "[simplify][termdata]")
{
  auto [setup, feq] = parse(BOILERPLATE_DIR + "yukawa.toml");
  const FieldIdx phi = setup.field_to_idx("phi");
  const FieldIdx psi = setup.field_to_idx("psi");
  const FieldIdx psibar = setup.field_to_idx("psibar");

  FTerm term;
  term.push_back({ObjectType::Field, {{psi, 1}}});
  term.push_back({ObjectType::Field, {{psibar, 2}}});
  term.push_back({ObjectType::Field, {{phi, 3}}});
  // Grassmann legs inside correlation functions do NOT count — only bare fields.
  term.push_back({ObjectType::Propagator, {{psi, 4}, {psibar, -4}}});
  // AnyField bare fields are skipped: their Grassmann nature is undetermined.
  term.push_back({ObjectType::Field, {{AnyField, 5}}});

  const TermData data = precompute_term_data(setup, term);
  REQUIRE(data.grassmann_field_count == 2);
}

TEST_CASE("TermData: index appearing 3+ times throws", "[simplify][termdata]")
{
  auto [setup, feq] = parse(BOILERPLATE_DIR + "yukawa.toml");
  const FieldIdx phi = setup.field_to_idx("phi");

  FTerm term;
  term.push_back({ObjectType::GammaN, {{phi, 5}, {phi, 5}, {phi, 5}}});
  REQUIRE_THROWS_AS(precompute_term_data(setup, term), std::runtime_error);
}

// terms_equal decides whether two terms are the same diagram up to renaming of
// closed indices and reordering of legs within objects, and returns the
// relative Grassmann sign. The convenience overload normalizes and
// canonicalizes copies first, so tests can write terms in any equivalent form.

TEST_CASE("terms_equal: bit-identical terms match with +1", "[simplify][match]")
{
  auto [setup, feq] = parse(BOILERPLATE_DIR + "yukawa.toml");
  const FieldIdx phi = setup.field_to_idx("phi");
  const FieldIdx psi = setup.field_to_idx("psi");

  FTerm t;
  t.push_back({ObjectType::GammaN, {{phi, 1}, {phi, 5}, {phi, 6}}});
  t.push_back({ObjectType::Propagator, {{phi, -6}, {phi, -5}}});

  auto res = terms_equal(setup, t, t);
  REQUIRE(res.has_value());
  REQUIRE(*res == 1.);

  // The fast path is sound even for bare-Grassmann terms: identical strings
  // are trivially equal.
  FTerm g;
  g.push_back({ObjectType::Field, {{psi, 5}}});
  g.push_back({ObjectType::GammaN, {{phi, 1}, {setup.field_to_idx("psibar"), -5}}});
  res = terms_equal(setup, g, g);
  REQUIRE(res.has_value());
  REQUIRE(*res == 1.);
}

TEST_CASE("terms_equal: relabeled and permuted tadpole matches with +1", "[simplify][match]")
{
  auto [setup, feq] = parse(BOILERPLATE_DIR + "yukawa.toml");
  const FieldIdx phi = setup.field_to_idx("phi");

  FTerm t1;
  t1.push_back({ObjectType::GammaN, {{phi, 1}, {phi, 2}, {phi, 5}, {phi, 6}}});
  t1.push_back({ObjectType::Propagator, {{phi, -5}, {phi, -6}}});

  // Same diagram: objects permuted, closed indices relabeled, legs entered in
  // a different order. Bosonic, so no signs anywhere.
  FTerm t2;
  t2.push_back({ObjectType::Propagator, {{phi, -8}, {phi, -7}}});
  t2.push_back({ObjectType::GammaN, {{phi, 7}, {phi, 8}, {phi, 1}, {phi, 2}}});

  const auto res = terms_equal(setup, t1, t2);
  REQUIRE(res.has_value());
  REQUIRE(*res == 1.);
}

TEST_CASE("terms_equal: swapped Grassmann legs give -1", "[simplify][match]")
{
  auto [setup, feq] = parse(BOILERPLATE_DIR + "yukawa.toml");
  const FieldIdx psi = setup.field_to_idx("psi");
  const FieldIdx psibar = setup.field_to_idx("psibar");
  const KeyT rdot = setup.type_to_idx("Rdot");

  // G^{ab} Rdot_{ab} with a fermionic loop.
  FTerm t1;
  t1.push_back({ObjectType::Propagator, {{psi, 5}, {psibar, 6}}});
  t1.push_back({rdot, {{psi, -5}, {psibar, -6}}});

  // The same term with the propagator's two Grassmann legs written in swapped
  // order: as a tensor structure this is -t1.
  FTerm t2;
  t2.push_back({ObjectType::Propagator, {{psibar, 6}, {psi, 5}}});
  t2.push_back({rdot, {{psi, -5}, {psibar, -6}}});

  const auto res = terms_equal(setup, t1, t2);
  REQUIRE(res.has_value());
  REQUIRE(*res == -1.);
}

TEST_CASE("terms_equal: the two fermionic flow channels merge with +1", "[simplify][match]")
{
  auto [setup, feq] = parse(BOILERPLATE_DIR + "yukawa.toml");

  // Truncating 1/2 G^{AB} Rdot_{BA} yields one bosonic and two fermionic
  // channels; the fermionic pair is the same diagram with the loop index
  // relabeled, i.e. G^{ab} Rdot_{ba} summed in the two possible orders.
  const FEq out = truncate(setup, feq[0]);
  REQUIRE(out.size() == 3);

  std::vector<Idx> fermionic, bosonic;
  for (Idx i = 0; i < Idx(out.size()); ++i) {
    const auto &prop =
        *std::find_if(out[i].begin(), out[i].end(), [](const Object &o) { return o.type == ObjectType::Propagator; });
    (setup.is_grassmann_field(prop.legs[0].first) ? fermionic : bosonic).push_back(i);
  }
  REQUIRE(fermionic.size() == 2);
  REQUIRE(bosonic.size() == 1);

  const auto res = terms_equal(setup, out[fermionic[0]], out[fermionic[1]]);
  REQUIRE(res.has_value());
  REQUIRE(*res == 1.);

  // Different field content never matches.
  REQUIRE_FALSE(terms_equal(setup, out[bosonic[0]], out[fermionic[0]]).has_value());
}

TEST_CASE("terms_equal: crossed Grassmann edges give -1 through the walk", "[simplify][match]")
{
  auto [setup, feq] = parse(BOILERPLATE_DIR + "yukawa.toml");
  const FieldIdx phi = setup.field_to_idx("phi");
  const FieldIdx psi = setup.field_to_idx("psi");
  const FieldIdx psibar = setup.field_to_idx("psibar");
  const KeyT rdot = setup.type_to_idx("Rdot");

  // A vertex with two psi legs, one connected to a Propagator and one to an
  // Rdot. In t2 the two edges are crossed: the psi leg that reached the
  // Propagator now reaches the Rdot and vice versa. Relabeling t2 back onto t1
  // swaps the vertex's two Grassmann legs, so the terms are equal with sign -1
  // — and here the sign comes from the walk's alignment permutation, not from
  // normalize (both terms are already in canonical leg order).
  FTerm t1;
  t1.push_back({ObjectType::GammaN, {{psi, 5}, {psi, 6}}});
  t1.push_back({ObjectType::Propagator, {{psibar, -5}, {phi, 1}}});
  t1.push_back({rdot, {{phi, 2}, {psibar, -6}}});

  FTerm t2;
  t2.push_back({ObjectType::GammaN, {{psi, 7}, {psi, 8}}});
  t2.push_back({ObjectType::Propagator, {{psibar, -8}, {phi, 1}}});
  t2.push_back({rdot, {{phi, 2}, {psibar, -7}}});

  const auto res = terms_equal(setup, t1, t2);
  REQUIRE(res.has_value());
  REQUIRE(*res == -1.);
}

// Contracting a metric renames a superindex but leaves the fields, so the ends of the line carry partner fields and the
// position of its legs says nothing. The two fermionic parts of gamma^{ab} GammaN_{phi a b} are therefore equal: with
// gamma^{psi psibar} = -1 and gamma^{psibar psi} = 1 they add up to 2 GammaN_{phi psibar psi}.
TEST_CASE("simplify: the trace of a vertex with the metric does not vanish", "[simplify][match][position]")
{
  auto [setup, feq] = parse(BOILERPLATE_DIR + "yukawa.toml");
  const FieldIdx phi = setup.field_to_idx("phi");
  const FieldIdx psi = setup.field_to_idx("psi");
  const FieldIdx psibar = setup.field_to_idx("psibar");

  FTerm term;
  term.push_back({ObjectType::gamma, {{AnyField, 1}, {AnyField, 2}}});
  term.push_back({ObjectType::GammaN, {{phi, -101}, {AnyField, -1}, {AnyField, -2}}});
  FEq eq = {term};
  truncate(setup, eq);
  REQUIRE(eq.size() == 2);
  simplify(setup, eq);

  REQUIRE(eq.size() == 1);
  REQUIRE(eq[0].size() == 1);
  REQUIRE(eq[0].value == 2);
  const auto &legs = eq[0][0].legs;
  REQUIRE(legs.size() == 3);
  REQUIRE(legs[0].first == phi);
  REQUIRE(legs[1].first == psibar);
  REQUIRE(legs[2].first == psi);
}

// A line with the same Grassmann field at both ends was contracted without a metric: X^a Y_a = (-1)^{aa} X_a Y^a, and
// exchanging the positions relates the psi part of one side to the psibar part of the other, not to its psi part.
TEST_CASE("terms_equal: exchanged positions of a Grassmann line", "[simplify][match][position]")
{
  auto [setup, feq] = parse(BOILERPLATE_DIR + "yukawa.toml");
  const FieldIdx phi = setup.field_to_idx("phi");
  const FieldIdx psi = setup.field_to_idx("psi");
  const FieldIdx psibar = setup.field_to_idx("psibar");
  const KeyT rdot = setup.type_to_idx("Rdot");
  const auto loop = [&](FieldIdx f1, FieldIdx f2, Idx a, Idx b, FieldIdx g1, FieldIdx g2, Idx c, Idx d) {
    FTerm term;
    term.push_back({ObjectType::Propagator, {{f1, a}, {f2, b}}});
    term.push_back({rdot, {{g1, c}, {g2, d}}});
    return term;
  };

  // Same field at both ends: positions must agree. Which leg of an object comes first does not matter.
  const FTerm same = loop(psi, psibar, 1, 2, psi, psibar, -1, -2);
  REQUIRE_FALSE(terms_equal(setup, same, loop(psi, psibar, 1, -2, psi, psibar, -1, 2)).has_value());
  REQUIRE(terms_equal(setup, same, loop(psi, psibar, 7, 5, psi, psibar, -7, -5)) == 1);

  // Partner fields at the ends: positions do not matter
  REQUIRE(terms_equal(setup, loop(psi, psibar, 1, 2, psibar, psi, -1, -2),
                      loop(psi, psibar, -1, 2, psibar, psi, 1, -2)) == 1);

  // Commuting lines have no sign
  REQUIRE(terms_equal(setup, loop(phi, phi, 1, 2, phi, phi, -1, -2), loop(phi, phi, 1, -2, phi, phi, -1, 2)) == 1);

  // Both ends on one object: exchanging the positions reorders two Grassmann legs
  FTerm up_down, down_up;
  up_down.push_back({ObjectType::GammaN, {{phi, -101}, {psi, 1}, {psi, -1}}});
  down_up.push_back({ObjectType::GammaN, {{phi, -101}, {psi, -1}, {psi, 1}}});
  REQUIRE(terms_equal(setup, up_down, down_up) == -1);
}

TEST_CASE("terms_equal: sunset does not match double-bubble", "[simplify][match]")
{
  auto [setup, feq] = parse(BOILERPLATE_DIR + "yukawa.toml");
  const FieldIdx phi = setup.field_to_idx("phi");

  // The same objects (two GammaN{phi,phi,phi}, three closed indices, no open
  // legs) but different topology: three parallel edges vs. one edge plus a
  // self-loop on each vertex.
  FTerm sunset;
  sunset.push_back({ObjectType::GammaN, {{phi, 5}, {phi, 6}, {phi, 7}}});
  sunset.push_back({ObjectType::GammaN, {{phi, -5}, {phi, -6}, {phi, -7}}});

  FTerm bubbles;
  bubbles.push_back({ObjectType::GammaN, {{phi, 5}, {phi, -5}, {phi, 7}}});
  bubbles.push_back({ObjectType::GammaN, {{phi, 6}, {phi, -6}, {phi, -7}}});

  REQUIRE_FALSE(terms_equal(setup, sunset, bubbles).has_value());

  // Control: the sunset matches its own permuted, relabeled, scrambled copy —
  // this exercises the backtracking over the 3! pairings of parallel edges.
  FTerm sunset2;
  sunset2.push_back({ObjectType::GammaN, {{phi, -11}, {phi, -9}, {phi, -10}}});
  sunset2.push_back({ObjectType::GammaN, {{phi, 9}, {phi, 10}, {phi, 11}}});

  const auto res = terms_equal(setup, sunset, sunset2);
  REQUIRE(res.has_value());
  REQUIRE(*res == 1.);
}

TEST_CASE("terms_equal: same open legs on different objects do not match", "[simplify][match]")
{
  auto [setup, feq] = parse(BOILERPLATE_DIR + "yukawa.toml");
  const FieldIdx phi = setup.field_to_idx("phi");

  // Both terms carry open legs {1, 2} and identical object content, but leg 1
  // sits on the vertex in t1 and on the propagator in t2.
  FTerm t1;
  t1.push_back({ObjectType::GammaN, {{phi, 1}, {phi, 5}}});
  t1.push_back({ObjectType::Propagator, {{phi, 2}, {phi, -5}}});

  FTerm t2;
  t2.push_back({ObjectType::GammaN, {{phi, 2}, {phi, 5}}});
  t2.push_back({ObjectType::Propagator, {{phi, 1}, {phi, -5}}});

  REQUIRE_FALSE(terms_equal(setup, t1, t2).has_value());
}

TEST_CASE("terms_equal: multi-edge bubble matches its permuted copy", "[simplify][match]")
{
  auto [setup, feq] = parse(BOILERPLATE_DIR + "yukawa.toml");
  const FieldIdx phi = setup.field_to_idx("phi");

  FTerm t1;
  t1.push_back({ObjectType::GammaN, {{phi, 1}, {phi, 5}, {phi, 6}}});
  t1.push_back({ObjectType::GammaN, {{phi, 2}, {phi, -5}, {phi, -6}}});

  FTerm t2;
  t2.push_back({ObjectType::GammaN, {{phi, 2}, {phi, -7}, {phi, -8}}});
  t2.push_back({ObjectType::GammaN, {{phi, 1}, {phi, 7}, {phi, 8}}});

  const auto res = terms_equal(setup, t1, t2);
  REQUIRE(res.has_value());
  REQUIRE(*res == 1.);
}

TEST_CASE("terms_equal: guards", "[simplify][match]")
{
  auto [setup, feq] = parse(BOILERPLATE_DIR + "yukawa.toml");
  const FieldIdx phi = setup.field_to_idx("phi");
  const FieldIdx psi = setup.field_to_idx("psi");
  const FieldIdx psibar = setup.field_to_idx("psibar");

  // AnyField makes equality undecidable: require full truncation first.
  FTerm any;
  any.push_back({ObjectType::Propagator, {{AnyField, 1}, {AnyField, 2}}});
  REQUIRE_THROWS_AS(terms_equal(setup, any, any), std::runtime_error);

  // Connected terms with bare Grassmann fields are refused unless bit-identical:
  // the walk does not track the sign of commuting bare fields past each other.
  FTerm g1;
  g1.push_back({ObjectType::Field, {{psi, 5}}});
  g1.push_back({ObjectType::GammaN, {{phi, 1}, {psibar, -5}}});
  FTerm g2;
  g2.push_back({ObjectType::GammaN, {{phi, 1}, {psibar, -5}}});
  g2.push_back({ObjectType::Field, {{psi, 5}}});
  REQUIRE_FALSE(terms_equal(setup, g1, g2).has_value());

  // Disconnected terms are refused as well: the walk would map one component only.
  FTerm d1;
  d1.push_back({ObjectType::Propagator, {{phi, 5}, {phi, -5}}});
  d1.push_back({ObjectType::GammaN, {{phi, 6}, {phi, 7}}});
  d1.push_back({ObjectType::Propagator, {{phi, -6}, {phi, -7}}});
  FTerm d2;
  d2.push_back({ObjectType::GammaN, {{phi, 8}, {phi, 9}}});
  d2.push_back({ObjectType::Propagator, {{phi, -8}, {phi, -9}}});
  d2.push_back({ObjectType::Propagator, {{phi, 10}, {phi, -10}}});
  REQUIRE_FALSE(terms_equal(setup, d1, d2).has_value());
}

// simplify(setup, feq) is the driver: prune -> normalize -> canonicalize ->
// buckets by hash -> per-bucket merging (exact-duplicate pre-pass + the
// pairwise matcher), then compaction of survivors with non-vanishing
// coefficients.

TEST_CASE("simplify: relabeled copies merge into one term", "[simplify][driver]")
{
  // Scalar fixture: its truncation contains the pure-phi vertices used below
  // (simplify prunes anything outside the truncation).
  auto [setup, feq] = parse(BOILERPLATE_DIR + "scalar.toml");
  const FieldIdx phi = setup.field_to_idx("phi");

  // Three copies of the same tadpole: closed indices relabeled, objects
  // permuted, legs scrambled.
  FEq eq;
  eq.push_back({});
  eq[0].push_back({ObjectType::GammaN, {{phi, 1}, {phi, 2}, {phi, 5}, {phi, 6}}});
  eq[0].push_back({ObjectType::Propagator, {{phi, -5}, {phi, -6}}});
  eq[0].value = Rational(1, 2);
  eq.push_back({});
  eq[1].push_back({ObjectType::GammaN, {{phi, 1}, {phi, 2}, {phi, 8}, {phi, 7}}});
  eq[1].push_back({ObjectType::Propagator, {{phi, -7}, {phi, -8}}});
  eq[1].value = Rational(1, 4);
  eq.push_back({});
  eq[2].push_back({ObjectType::Propagator, {{phi, -9}, {phi, -11}}});
  eq[2].push_back({ObjectType::GammaN, {{phi, 2}, {phi, 11}, {phi, 1}, {phi, 9}}});
  eq[2].value = Rational(1, 8);

  simplify(setup, eq);
  REQUIRE(eq.size() == 1);
  REQUIRE(eq[0].value == Rational(7, 8));
}

TEST_CASE("simplify: cancelling terms vanish", "[simplify][driver]")
{
  auto [setup, feq] = parse(BOILERPLATE_DIR + "scalar.toml");
  const FieldIdx phi = setup.field_to_idx("phi");

  FEq eq;
  eq.push_back({});
  eq[0].push_back({ObjectType::GammaN, {{phi, 1}, {phi, 5}, {phi, 6}}});
  eq[0].push_back({ObjectType::Propagator, {{phi, -5}, {phi, -6}}});
  eq[0].value = Rational(3, 4);
  eq.push_back({});
  eq[1].push_back({ObjectType::Propagator, {{phi, -7}, {phi, -8}}});
  eq[1].push_back({ObjectType::GammaN, {{phi, 1}, {phi, 8}, {phi, 7}}});
  eq[1].value = Rational(-3, 4);

  simplify(setup, eq);
  REQUIRE(eq.empty());
}

TEST_CASE("simplify: throws on an untruncated equation", "[simplify][driver]")
{
  auto [setup, feq] = parse(BOILERPLATE_DIR + "yukawa.toml");
  // The master equation carries AnyField trace legs.
  REQUIRE_THROWS_AS(simplify(setup, feq), std::runtime_error);

  // Also from the parallel loop, which more terms take
  FTerm resolved;
  resolved.push_back({ObjectType::Propagator, {{0, 1}, {0, 2}}});
  FEq many(1000, resolved);
  many[700] = feq[0];
  REQUIRE_THROWS_WITH(simplify(setup, many), Catch::Matchers::ContainsSubstring("AnyField"));
}

TEST_CASE("simplify: bare-Grassmann terms merge only when bit-identical", "[simplify][driver]")
{
  auto [setup, feq] = parse(BOILERPLATE_DIR + "yukawa.toml");
  const FieldIdx psi = setup.field_to_idx("psi");
  const FieldIdx psibar = setup.field_to_idx("psibar");

  // Two identical connected terms with a bare Grassmann field: the canonical
  // form makes them bit-identical, so the exact-duplicate pre-pass sums them.
  // The GammaN carries fields {psibar, psi} — inside the yukawa truncation.
  FEq eq;
  eq.push_back({});
  eq[0].push_back({ObjectType::Field, {{psi, 5}}});
  eq[0].push_back({ObjectType::GammaN, {{psibar, -5}, {psi, 1}}});
  eq[0].value = 1;
  eq.push_back({});
  eq[1].push_back({ObjectType::Field, {{psi, 7}}});
  eq[1].push_back({ObjectType::GammaN, {{psibar, -7}, {psi, 1}}});
  eq[1].value = 2;

  // The same content with the objects in swapped order is NOT merged: the
  // matcher cannot track the sign of commuting bare Grassmann fields.
  eq.push_back({});
  eq[2].push_back({ObjectType::GammaN, {{psibar, -6}, {psi, 1}}});
  eq[2].push_back({ObjectType::Field, {{psi, 6}}});
  eq[2].value = 4;

  simplify(setup, eq);
  REQUIRE(eq.size() == 2);
  REQUIRE(eq[0].value == 3);
  REQUIRE(eq[1].value == 4);
}

TEST_CASE("simplify: scalar 2-point flow", "[simplify][driver][integration]")
{
  // Full pipeline on the scalar fixture: two phi-derivatives of the Wetterich
  // RHS 1/2 G^{ab} Rdot_{ba}, truncated, then simplified. The two polarization
  // diagrams (P G3 P G3 P Rdot, +1/2 each) merge to coefficient 1; the tadpole
  // (P G4 P Rdot, -1/2) stays. This reproduces the textbook flow of the scalar
  // two-point function, Tr[G G3 G G3 G Rdot] - 1/2 Tr[G G4 G Rdot].
  auto [setup, feq] = parse(BOILERPLATE_DIR + "scalar.toml");
  FTerm &term = feq[0];
  const FieldIdx phi = setup.field_to_idx("phi");
  term.insert(term.begin(), {ObjectType::FDOp, {{phi, 4}}});
  term.insert(term.begin(), {ObjectType::FDOp, {{phi, 3}}});

  resolve_derivatives(setup, feq);
  truncate(setup, feq);
  REQUIRE(feq.size() == 3);

  simplify(setup, feq);
  REQUIRE(feq.size() == 2);

  std::vector<double> values;
  std::vector<std::size_t> sizes;
  for (const auto &t : feq) {
    values.push_back(t.value.to_double());
    sizes.push_back(t.size());
  }
  std::sort(values.begin(), values.end());
  std::sort(sizes.begin(), sizes.end());
  REQUIRE(values == std::vector<double>{-0.5, 1.});
  REQUIRE(sizes == std::vector<std::size_t>{4, 6}); // tadpole, polarization

  // Idempotence, semantically: a second pass merges nothing further and keeps
  // every term equal to its snapshot up to the canonical form. (Bit-level
  // identity is not guaranteed: renumbering can change the relative order of
  // equal-field legs, which the next normalize re-sorts.)
  const FEq snapshot = feq;
  simplify(setup, feq);
  REQUIRE(feq.size() == snapshot.size());
  for (std::size_t i = 0; i < feq.size(); ++i) {
    REQUIRE(feq[i].value == snapshot[i].value);
    const auto res = terms_equal(setup, feq[i], snapshot[i]);
    REQUIRE(res.has_value());
    REQUIRE(*res == 1.);
  }
}

TEST_CASE("simplify: yukawa 2-point flow", "[simplify][driver][integration]")
{
  // Two phi-derivatives of the yukawa flow: the four fermion-loop polarization
  // terms (-1/2 each) merge pairwise into the two loop orientations at -1
  // each. The orientations are genuinely different index structures with the
  // external legs i1, i2 fixed; identifying them requires the external-leg
  // exchange symmetry i1 <-> i2, which is not declared here.
  // Mathematica declares it by itself and gets 1 term at -2; without it, it gets
  // the same as here.
  auto [setup, feq] = parse(BOILERPLATE_DIR + "yukawa.toml");
  FTerm &term = feq[0];
  const FieldIdx phi = setup.field_to_idx("phi");
  term.insert(term.begin(), {ObjectType::FDOp, {{phi, 4}}});
  term.insert(term.begin(), {ObjectType::FDOp, {{phi, 3}}});

  resolve_derivatives(setup, feq);
  truncate(setup, feq);
  REQUIRE(feq.size() == 4);

  simplify(setup, feq);
  REQUIRE(feq.size() == 2);
  for (const auto &t : feq) {
    REQUIRE(t.value == -1);
    REQUIRE(t.size() == 6);
  }
}

TEST_CASE("simplify: flow matrix cross-validated against Mathematica", "[simplify][driver][integration]")
{
  // Full pipeline (derivatives -> truncate -> simplify) for 2-, 3-, and
  // 4-point Wetterich flows of all three fixtures, without symmetries. Term
  // counts and coefficients are those of Mathematica with
  // FSetAutoBuildSymmetryList[False] and FSetAutoSimplify[False], and the
  // "Symmetries" annotations removed before FTruncate. The matrix with
  // symmetries is further below.
  struct Flow {
    std::string file;
    std::vector<std::string> derivs;
    std::size_t truncated;      // terms after truncate
    std::vector<double> coeffs; // sorted coefficient multiset after simplify
  };
  const std::vector<Flow> flows = {
      // scalar
      {"scalar.toml", {"phi", "phi"}, 3, {-0.5, 1.}},
      {"scalar.toml", {"phi", "phi", "phi"}, 12, {-1., -1., -1., 1., 1., 1.}},
      {"scalar.toml", {"phi", "phi", "phi", "phi"}, 66, {-1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1.,
                                                         -1., -1., -1., -1., -1., -1., -1., 1.,  1.,  1.,  1.,
                                                         1.,  1.,  1.,  1.,  1.,  1.,  1.,  1.,  1.,  1.,  1.}},
      // yukawa
      {"yukawa.toml", {"phi", "phi"}, 4, {-1., -1.}},
      {"yukawa.toml", {"psibar", "psi"}, 4, {-1., -1.}},
      {"yukawa.toml", {"psibar", "psi", "phi"}, 6, {-1., -1., -1.}},
      {"yukawa.toml", {"phi", "phi", "phi"}, 12, {-1., -1., -1., -1., -1., -1.}},
      {"yukawa.toml", {"phi", "phi", "phi", "phi"}, 48, {-1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1.,
                                                         -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1.}},
      // yang-mills
      {"yang-mills.toml", {"A", "A"}, 7, {-1., -1., -0.5, 1.}},
      {"yang-mills.toml", {"cb", "c"}, 4, {-1., -1.}},
      {"yang-mills.toml", {"cb", "c", "A"}, 12, {-1., -1., -1., 1., 1., 1.}},
      {"yang-mills.toml", {"A", "A", "A"}, 24, {-1., -1., -1., -1., -1., -1., -1., -1., -1., 1., 1., 1.}},
      {"yang-mills.toml", {"A", "A", "A", "A"}, 114, {-1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1.,
                                                      -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1.,
                                                      -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1.,
                                                      -1., -1., -1., -1., -1., -1., 1.,  1.,  1.,  1.,  1.,  1.,
                                                      1.,  1.,  1.,  1.,  1.,  1.,  1.,  1.,  1.}},
  };

  for (const auto &flow : flows) {
    CAPTURE(flow.file, flow.derivs);
    auto [setup, feq] = parse(BOILERPLATE_DIR + flow.file);
    FTerm &term = feq[0];
    for (std::size_t i = flow.derivs.size(); i-- > 0;)
      term.insert(term.begin(), {ObjectType::FDOp, {{setup.field_to_idx(flow.derivs[i]), Idx(101 + i)}}});

    resolve_derivatives(setup, feq);
    truncate(setup, feq);
    REQUIRE(feq.size() == flow.truncated);

    simplify(setup, feq);
    std::vector<double> coeffs;
    for (const auto &t : feq)
      coeffs.push_back(t.value.to_double());
    std::sort(coeffs.begin(), coeffs.end());
    REQUIRE(coeffs == flow.coeffs);
  }
}

// ---- Symmetry-aware simplification -------------------------------------------
// The user declares the symmetries of an equation (`symmetries` in [[equation]]):
// whether the equation is invariant under permuting its external legs is
// analytic information about where the master equation came from and cannot be
// decided from the equation alone. simplify() compiles them against the
// equation's external legs (Symmetries::build) and retries failed pair
// comparisons under each transformation, multiplying in the symmetry factor.

namespace
{
  Symmetries make_symmetries(const std::vector<Symmetry> &list, const std::vector<std::vector<Idx>> &exchanges = {})
  {
    Symmetries syms;
    for (const auto &sidxs : exchanges)
      syms.add_exchange(sidxs);
    for (const auto &sym : list)
      syms.add(sym);
    syms.finalize();
    return syms;
  }
} // namespace

TEST_CASE("Symmetries::build compiles cycles against external legs", "[simplify][symmetry]")
{
  auto [setup, feq] = parse(BOILERPLATE_DIR + "yukawa.toml");
  const FieldIdx phi = setup.field_to_idx("phi");
  const FieldIdx psi = setup.field_to_idx("psi");
  const FieldIdx psibar = setup.field_to_idx("psibar");

  const std::vector<LegT> external = {{phi, 1}, {phi, -2}, {phi, 3}, {psibar, 4}, {psi, 5}};

  // (1 2 3) -> 1->2, 2->3, 3->1; position signs of the legs are irrelevant. Its square comes with it, but no
  // exchange of two legs.
  const auto rotations = make_symmetries({{{{1, 2, 3}}, 1}}).build(setup, external);
  REQUIRE(rotations.size() == 2);
  REQUIRE(rotations[0].rules == std::vector<std::pair<Idx, Idx>>{{1, 2}, {2, 3}, {3, 1}});
  REQUIRE(rotations[0].factor == 1);
  REQUIRE(rotations[1].rules == std::vector<std::pair<Idx, Idx>>{{1, 3}, {2, 1}, {3, 2}});
  REQUIRE(rotations[1].factor == 1);

  // An exchange of two pairs at once does not give the exchange of one pair
  const std::vector<LegT> pairs = {{psibar, 1}, {psi, 2}, {psibar, 3}, {psi, 4}};
  REQUIRE(make_symmetries({{{{1, 3}, {2, 4}}, 1}}).build(setup, pairs).size() == 1);

  // The product of two symmetries carries the product of their factors
  const auto product = make_symmetries({{{{1, 3}}, -1}, {{{2, 4}}, -1}}).build(setup, pairs);
  REQUIRE(product.size() == 3);
  const auto both = std::find_if(product.begin(), product.end(), [](const auto &s) { return s.rules.size() == 4; });
  REQUIRE(both != product.end());
  REQUIRE(both->rules == std::vector<std::pair<Idx, Idx>>{{1, 3}, {2, 4}, {3, 1}, {4, 2}});
  REQUIRE(both->factor == 1);

  // Rotation and exchange generate all of S_3, with the sign of the permutation
  const auto s3 = make_symmetries({{{{1, 2, 3}}, 1}, {{{1, 2}}, -1}}).build(setup, external);
  REQUIRE(s3.size() == 5);
  REQUIRE(std::count_if(s3.begin(), s3.end(), [](const auto &s) { return s.factor == -1; }) == 3);

  // Unknown superindex and mixed-field cycles are user errors.
  REQUIRE_THROWS_AS(make_symmetries({{{{1, 9}}, 1}}).build(setup, external), std::runtime_error);
  REQUIRE_THROWS_AS(make_symmetries({{{{4, 5}}, -1}}).build(setup, external), std::runtime_error);
}

TEST_CASE("Symmetries::build: without a factor, a symmetry has the sign of its fields", "[simplify][symmetry]")
{
  auto [setup, feq] = parse(BOILERPLATE_DIR + "yukawa.toml");
  const FieldIdx phi = setup.field_to_idx("phi");
  const FieldIdx psibar = setup.field_to_idx("psibar");
  const std::vector<LegT> external = {{phi, 1}, {phi, 2}, {phi, 3}, {psibar, 4}, {psibar, 5}, {psibar, 6}, {psibar, 7}};

  struct Case {
    std::vector<std::vector<Idx>> cycles;
    int factor;
  };
  const std::vector<Case> cases = {
      {{{1, 2}}, 1},        {{{1, 2, 3}}, 1},      {{{4, 5}}, -1},         {{{4, 5, 6}}, 1},
      {{{4, 5, 6, 7}}, -1}, {{{4, 5}, {6, 7}}, 1}, {{{1, 2}, {4, 5}}, -1},
  };
  for (const auto &[cycles, factor] : cases) {
    CAPTURE(cycles);
    Symmetry symmetry;
    symmetry.cycles = cycles;
    REQUIRE(make_symmetries({symmetry}).build(setup, external).front().factor == factor);
  }

  // A given factor is kept
  REQUIRE(make_symmetries({{{{4, 5}}, 1}}).build(setup, external).front().factor == 1);
}

TEST_CASE("Symmetries::build rejects contradictory and too many symmetries", "[simplify][symmetry]")
{
  using Catch::Matchers::ContainsSubstring;
  auto [setup, feq] = parse(BOILERPLATE_DIR + "yukawa.toml");
  const FieldIdx phi = setup.field_to_idx("phi");
  std::vector<LegT> external;
  for (Idx sidx = 1; sidx <= 8; ++sidx)
    external.push_back({phi, sidx});

  const auto contradiction = ContainsSubstring("contradict");
  REQUIRE_THROWS_WITH(make_symmetries({{{{1, 2}}, 1}, {{{1, 2}}, -1}}).build(setup, external), contradiction);
  // Three times the rotation is the identity
  REQUIRE_THROWS_WITH(make_symmetries({{{{1, 2, 3}}, -1}}).build(setup, external), contradiction);
  // (1 2)(2 3) is a rotation, with +1
  REQUIRE_THROWS_WITH(make_symmetries({{{{1, 2}}, 1}, {{{2, 3}}, -1}}).build(setup, external), contradiction);

  // All permutations of 7 legs are accepted, of 8 legs not
  REQUIRE(make_symmetries({{{{1, 2}}, 1}, {{{1, 2, 3, 4, 5, 6, 7}}, 1}}).build(setup, external).size() == 5039);
  REQUIRE_THROWS_WITH(make_symmetries({{{{1, 2}}, 1}, {{{1, 2, 3, 4, 5, 6, 7, 8}}, 1}}).build(setup, external),
                      ContainsSubstring("'exchange'"));
}

namespace
{
  // Three connected objects that can be told apart, with the open legs a, b, c of `field` on them. With `partner`,
  // each object also has an open leg of that field, always with the same superindex.
  FTerm three_objects(const Setup &setup, FieldIdx field, std::optional<FieldIdx> partner, Idx a, Idx b, Idx c)
  {
    const KeyT vertex = setup.type_to_idx("V");
    const FieldIdx phi = setup.field_to_idx("phi");
    FTerm term;
    term.push_back({vertex, {{field, a}, {phi, 1}}});
    term.push_back({vertex, {{field, b}, {phi, -1}, {phi, 2}}});
    term.push_back({vertex, {{field, c}, {phi, -2}, {phi, 3}, {phi, -3}}});
    if (partner)
      for (Idx o = 0; o < 3; ++o)
        term[o].legs.push_back({*partner, 201 + o});
    return term;
  }

  // The coefficients of an equation after simplify, in order of its terms
  std::vector<double> simplified(const Setup &setup, const Symmetries &symmetries, FEq equation)
  {
    simplify(setup, symmetries, equation);
    std::vector<double> coeffs;
    for (const FTerm &term : equation)
      coeffs.push_back(term.value.to_double());
    return coeffs;
  }
} // namespace

TEST_CASE("simplify: only symmetries that follow from the given ones are used", "[simplify][symmetry][driver]")
{
  auto [setup, feq] = parse(BOILERPLATE_DIR + "yukawa-vertices.toml");
  const FieldIdx phi = setup.field_to_idx("phi");
  const auto term = [&](Idx a, Idx b, Idx c) { return three_objects(setup, phi, std::nullopt, a, b, c); };

  // The rotated terms merge in every order, a term with two legs exchanged stays
  const Symmetries rotation = make_symmetries({{{{101, 102, 103}}, 1}});
  REQUIRE(simplified(setup, rotation, {term(101, 102, 103), term(102, 103, 101)}) == std::vector<double>{2.});
  REQUIRE(simplified(setup, rotation, {term(102, 103, 101), term(101, 102, 103)}) == std::vector<double>{2.});
  REQUIRE(simplified(setup, rotation, {term(101, 102, 103), term(102, 101, 103)}) == std::vector<double>{1., 1.});

  // An exchange concerns the listed legs only
  const Symmetries exchange = make_symmetries({}, {{101, 102}});
  REQUIRE(simplified(setup, exchange, {term(101, 102, 103), term(102, 101, 103)}) == std::vector<double>{2.});
  REQUIRE(simplified(setup, exchange, {term(101, 102, 103), term(101, 103, 102)}) == std::vector<double>{1., 1.});

  // The exchanges of 101, 102 and of 102, 103 give all permutations, in either form
  for (const Symmetries &both :
       {make_symmetries({{{{102, 103}}, 1}}, {{101, 102}}), make_symmetries({}, {{101, 102}, {102, 103}})}) {
    std::vector<Idx> sidxs = {101, 102, 103};
    do {
      CAPTURE(sidxs);
      REQUIRE(simplified(setup, both, {term(101, 102, 103), term(sidxs[0], sidxs[1], sidxs[2])}) ==
              std::vector<double>{2.});
    } while (std::next_permutation(sidxs.begin(), sidxs.end()));
  }
}

TEST_CASE("simplify: exchanged Grassmann legs", "[simplify][symmetry][driver]")
{
  auto [setup, feq] = parse(BOILERPLATE_DIR + "yukawa-vertices.toml");
  const FieldIdx psi = setup.field_to_idx("psi");
  const FieldIdx psibar = setup.field_to_idx("psibar");

  // Every permutation merges with its sign, given as one exchange or as cycles
  const Symmetries exchange = make_symmetries({}, {{101, 102, 103}});
  const Symmetries cycles = make_symmetries({{{{101, 102}}, -1}, {{{102, 103}}, -1}});
  for (const bool as_exchange : {true, false}) {
    const Symmetries &symmetries = as_exchange ? exchange : cycles;
    std::vector<Idx> sidxs = {101, 102, 103};
    do {
      CAPTURE(as_exchange, sidxs);
      int sign = 1;
      for (std::size_t i = 0; i < 3; ++i)
        for (std::size_t j = i + 1; j < 3; ++j)
          if (sidxs[i] > sidxs[j]) sign = -sign;
      FTerm permuted = three_objects(setup, psi, psibar, sidxs[0], sidxs[1], sidxs[2]);
      permuted.value = 3;
      const FTerm reference = three_objects(setup, psi, psibar, 101, 102, 103);
      const double alone = simplified(setup, symmetries, {reference}).at(0); // 1 or -1, from sorting the legs
      REQUIRE(simplified(setup, symmetries, {reference, permuted}) == std::vector<double>{alone * (1. + 3. * sign)});
    } while (std::next_permutation(sidxs.begin(), sidxs.end()));
  }
}

TEST_CASE("simplify: merging by symmetry keeps the antisymmetrised result", "[simplify][symmetry][integration]")
{
  // Summed over all permutations of the identical legs with their signs, the merged equation and the unmerged one
  // must agree. The comparison itself uses no symmetries. No two terms of the merged equation may be related by a
  // symmetry still.
  struct Case {
    std::string file;
    std::vector<std::string> fields; // of the legs 101, 102, ...
    std::vector<Symmetry> cycles;
  };
  const std::vector<Case> cases = {
      {"yukawa.toml", {"psibar", "psi", "psibar", "psi"}, {{{{101, 103}}, -1}, {{{102, 104}}, -1}}},
      {"yang-mills.toml", {"cb", "c", "cb", "c"}, {{{{101, 103}}, -1}, {{{102, 104}}, -1}}},
      {"yang-mills.toml", {"A", "cb", "c", "A"}, {{{{101, 104}}, 1}}},
      {"yukawa.toml",
       {"psibar", "psi", "psibar", "psi", "psibar", "psi"},
       {{{{101, 103}}, -1}, {{{103, 105}}, -1}, {{{102, 104}}, -1}, {{{104, 106}}, -1}}},
      // These do not give all permutations of the identical legs
      {"yang-mills.toml", {"A", "A", "A", "A"}, {{{{101, 102, 103, 104}}, 1}}},
      {"yang-mills.toml", {"A", "A", "A", "A"}, {{{{101, 102}, {103, 104}}, 1}}},
      {"yang-mills.toml", {"A", "A", "A", "A"}, {{{{101, 102}}, 1}, {{{101, 103}, {102, 104}}, 1}}},
      {"yukawa.toml", {"psibar", "psi", "psibar", "psi"}, {{{{101, 103}, {102, 104}}, 1}}},
  };
  for (const auto &[file, fields, cycles] : cases) {
    CAPTURE(file, fields);
    auto [setup, equation] = parse(BOILERPLATE_DIR + file);
    std::vector<LegT> legs;
    for (std::size_t i = 0; i < fields.size(); ++i)
      legs.push_back({setup.field_to_idx(fields[i]), Idx(101 + i)});
    for (std::size_t i = legs.size(); i-- > 0;)
      equation[0].insert(equation[0].begin(), {ObjectType::FDOp, {legs[i]}});
    resolve_derivatives(setup, equation);
    truncate(setup, equation);
    FEq unmerged = equation;
    simplify(setup, unmerged);

    std::vector<CompiledSymmetry> group = make_symmetries(cycles).build(setup, legs);
    group.push_back({}); // the identity
    const auto image = [](FTerm term, const CompiledSymmetry &symmetry) {
      for (Object &object : term)
        for (LegT &leg : object.legs)
          for (const auto &[from, to] : symmetry.rules)
            if (std::abs(leg.second) == from) {
              leg.second = leg.second > 0 ? to : -to;
              break;
            }
      return term;
    };
    const auto antisymmetrised = [&](const FEq &eq, int factor, FEq &sum) {
      for (const CompiledSymmetry &symmetry : group)
        for (const FTerm &term : eq) {
          sum.push_back(image(term, symmetry));
          sum.back().value *= factor * symmetry.factor;
        }
    };

    std::vector<Symmetries> forms = {make_symmetries(cycles)};
    if (std::ranges::all_of(cycles,
                            [](const Symmetry &s) { return s.cycles.size() == 1 && s.cycles[0].size() == 2; })) {
      std::vector<std::vector<Idx>> pairs; // those with a shared superindex are united
      for (const Symmetry &pair : cycles)
        pairs.push_back(pair.cycles[0]);
      forms.push_back(make_symmetries({}, pairs));
    }
    for (const Symmetries &symmetries : forms) {
      CAPTURE(symmetries.all().size());
      FEq merged = equation;
      simplify(setup, symmetries, merged);
      REQUIRE(merged.size() < unmerged.size());

      bool related = false;
      for (std::size_t i = 0; i < merged.size(); ++i)
        for (const CompiledSymmetry &symmetry : group)
          for (std::size_t j = 0; j < i; ++j)
            related |= terms_equal(setup, image(merged[i], symmetry), merged[j]).has_value();
      REQUIRE_FALSE(related);

      FEq difference;
      antisymmetrised(merged, 1, difference);
      REQUIRE_FALSE(difference.empty());
      antisymmetrised(unmerged, -1, difference);
      simplify(setup, difference);
      REQUIRE(difference.empty());
    }
  }
}

TEST_CASE("simplify: a pair of legs with the sign opposite to its field", "[simplify][symmetry][driver]")
{
  // Commuting legs may be antisymmetric: the swap is then not an exchange, and keeps its factor
  auto [setup, feq] = parse(BOILERPLATE_DIR + "yukawa-vertices.toml");
  const FieldIdx phi = setup.field_to_idx("phi");
  const auto term = [&](Idx a, Idx b, Idx c) { return three_objects(setup, phi, std::nullopt, a, b, c); };
  const Symmetries odd = make_symmetries({{{{101, 102}}, -1}});
  REQUIRE(simplified(setup, odd, {term(101, 102, 103), term(102, 101, 103)}).empty());
  REQUIRE(simplified(setup, odd, {term(101, 102, 103), term(101, 103, 102)}) == std::vector<double>{1., 1.});
}

TEST_CASE("simplify: exchanged legs on a disconnected product", "[simplify][symmetry][driver]")
{
  auto [setup, feq] = parse(BOILERPLATE_DIR + "yukawa-vertices.toml");
  const FieldIdx psi = setup.field_to_idx("psi");
  const FieldIdx psibar = setup.field_to_idx("psibar");
  const KeyT vertex = setup.type_to_idx("V");
  const auto product = [&](Idx a, Idx b) {
    FTerm term;
    term.push_back({vertex, {{psi, a}, {psibar, 201}}});
    term.push_back({ObjectType::GammaN, {{psi, b}, {psibar, 202}}});
    return term;
  };
  FTerm second = product(102, 101);
  second.value = 3;
  REQUIRE(simplified(setup, make_symmetries({}, {{101, 102}}), {product(101, 102), second}) ==
          std::vector<double>{-2.});
}

TEST_CASE("simplify: exchanges that cannot hold are an error", "[simplify][symmetry][driver]")
{
  auto [setup, feq] = parse(BOILERPLATE_DIR + "yukawa-vertices.toml");
  const FieldIdx psi = setup.field_to_idx("psi");
  const FieldIdx psibar = setup.field_to_idx("psibar");
  REQUIRE_THROWS_WITH(simplified(setup, make_symmetries({{{{101, 102}}, 1}}, {{101, 102, 103}}),
                                 {three_objects(setup, psi, psibar, 101, 102, 103)}),
                      Catch::Matchers::ContainsSubstring("contradict"));
  REQUIRE_THROWS_WITH(
      simplified(setup, make_symmetries({}, {{101, 201}}), {three_objects(setup, psi, psibar, 101, 102, 103)}),
      Catch::Matchers::ContainsSubstring("mixes legs of different fields"));
  REQUIRE_THROWS_WITH(
      simplified(setup, make_symmetries({}, {{101, 7}}), {three_objects(setup, psi, psibar, 101, 102, 103)}),
      Catch::Matchers::ContainsSubstring("names superindex 7, which is not open"));
}

TEST_CASE("simplify: symmetry merge carries the factor", "[simplify][symmetry][driver]")
{
  auto [setup, feq] = parse(BOILERPLATE_DIR + "yukawa-vertices.toml");
  const FieldIdx psi = setup.field_to_idx("psi");
  const FieldIdx psibar = setup.field_to_idx("psibar");

  // Two terms related exactly by the external swap 101 <-> 102 (both legs psi,
  // so the swap is field-consistent). The distinct object types (Rdot vs
  // GammaN) pin which external leg sits on which object, so they do NOT merge
  // without the symmetry.
  const KeyT vertex = setup.type_to_idx("V");
  const auto build_eq = [&]() {
    FEq eq;
    eq.push_back({});
    eq[0].push_back({vertex, {{psi, 101}, {psibar, 6}}});
    eq[0].push_back({ObjectType::GammaN, {{psi, 102}, {psibar, -6}}});
    eq[0].value = 1;
    eq.push_back({});
    eq[1].push_back({vertex, {{psi, 102}, {psibar, 7}}});
    eq[1].push_back({ObjectType::GammaN, {{psi, 101}, {psibar, -7}}});
    eq[1].value = 1;
    return eq;
  };

  FEq no_sym = build_eq();
  simplify(setup, no_sym);
  REQUIRE(no_sym.size() == 2);

  // Antisymmetric under the swap: the pair cancels.
  const Symmetries odd = make_symmetries({{{{101, 102}}, -1}});
  FEq cancels = build_eq();
  simplify(setup, odd, cancels);
  REQUIRE(cancels.empty());

  // Symmetric under the swap: the pair merges to coefficient 2.
  const Symmetries even = make_symmetries({{{{101, 102}}, 1}});
  FEq merges = build_eq();
  simplify(setup, even, merges);
  REQUIRE(merges.size() == 1);
  REQUIRE(merges[0].value == 2);
}

TEST_CASE("simplify: empty equation with symmetries", "[simplify][symmetry][driver]")
{
  // E.g. the psi-psi 2-point flow, which vanishes in a charge-conserving
  // truncation: no terms, hence no external legs to resolve superindices against.
  auto [setup, feq] = parse(BOILERPLATE_DIR + "yukawa.toml");
  const Symmetries symmetries = make_symmetries({{{{101, 102}}, -1}}, {{103, 104}});

  FEq eq;
  REQUIRE_NOTHROW(simplify(setup, symmetries, eq));
  REQUIRE(eq.empty());
}

TEST_CASE("simplify: flow matrix with symmetries matches the default Mathematica pipeline",
          "[simplify][symmetry][driver][integration]")
{
  // Same flows as the no-symmetry matrix, but symmetric under all
  // permutations of the derivative legs — the same information FTakeDerivatives auto-builds and the Mathematica
  // pipeline consumes by default. Reference values:
  //   FTakeDerivatives[setup, WetterichEquation, dlist] // FTruncate // FSimplify
  struct Flow {
    std::string file;
    std::vector<std::string> derivs;
    std::vector<double> coeffs; // sorted coefficient multiset after simplify
  };
  const std::vector<Flow> flows = {
      {"scalar.toml", {"phi", "phi"}, {-0.5, 1.}},
      {"scalar.toml", {"phi", "phi", "phi"}, {-3., 3.}},
      {"scalar.toml", {"phi", "phi", "phi", "phi"}, {-12., -6., 3., 12.}},
      {"yukawa.toml", {"phi", "phi"}, {-2.}},
      {"yukawa.toml", {"phi", "phi", "phi"}, {-6.}},
      {"yukawa.toml", {"phi", "phi", "phi", "phi"}, {-24.}},
      {"yang-mills.toml", {"A", "A"}, {-2., -0.5, 1.}},
      {"yang-mills.toml", {"A", "A", "A"}, {-6., -3., 3.}},
      {"yang-mills.toml", {"A", "A", "A", "A"}, {-24., -12., -6., 3., 12.}},
  };

  // Each flow runs twice: once with the derivative legs as one exchange, once with
  // cycles that swap neighbouring legs, which generate all permutations. Both must
  // give the reference result.
  for (const bool use_orbits : {true, false}) {
    for (const auto &flow : flows) {
      CAPTURE(use_orbits, flow.file, flow.derivs);
      auto [setup, feq] = parse(BOILERPLATE_DIR + flow.file);
      FTerm &term = feq[0];
      std::vector<LegT> derivative_legs;
      for (std::size_t i = flow.derivs.size(); i-- > 0;) {
        const LegT leg = {setup.field_to_idx(flow.derivs[i]), Idx(101 + i)};
        term.insert(term.begin(), {ObjectType::FDOp, {leg}});
        derivative_legs.push_back(leg);
      }
      Symmetries symmetries;
      if (use_orbits) {
        std::vector<Idx> sidxs;
        for (const LegT &leg : derivative_legs)
          sidxs.push_back(leg.second);
        symmetries = make_symmetries({}, {sidxs});
      } else {
        std::vector<Symmetry> neighbours;
        for (std::size_t i = 0; i + 1 < derivative_legs.size(); ++i)
          neighbours.push_back({{{derivative_legs[i].second, derivative_legs[i + 1].second}}, 1});
        symmetries = make_symmetries(neighbours);
      }

      resolve_derivatives(setup, feq);
      truncate(setup, feq);
      simplify(setup, symmetries, feq);

      std::vector<double> coeffs;
      for (const auto &t : feq)
        coeffs.push_back(t.value.to_double());
      std::sort(coeffs.begin(), coeffs.end());
      REQUIRE(coeffs == flow.coeffs);
    }
  }
}

TEST_CASE("simplify: fully file-driven flow with symmetries", "[simplify][symmetry][integration]")
{
  // scalar-flow.toml carries the FDOps in the equation and the
  // exchange of the two legs 101, 102. No programmatic setup needed.
  const Input input = read_input(BOILERPLATE_DIR + "scalar-flow.toml");
  const Setup &setup = input.setup;
  const Symmetries &symmetries = input.equations.at(0).symmetries;
  FEq feq = input.equations[0].terms;
  const std::vector<LegT> open = {{setup.field_to_idx("phi"), 101}, {setup.field_to_idx("phi"), 102}};
  REQUIRE(symmetries.exchange_groups(setup, open) == std::vector<std::vector<Idx>>{{101, 102}});

  resolve_derivatives(setup, feq);
  truncate(setup, feq);
  simplify(setup, symmetries, feq);

  std::vector<double> coeffs;
  for (const auto &t : feq)
    coeffs.push_back(t.value.to_double());
  std::sort(coeffs.begin(), coeffs.end());
  REQUIRE(coeffs == std::vector<double>{-0.5, 1.});
}

TEST_CASE("Simplify sums constant terms", "[simplify]")
{
  auto [setup, unused] = FunKit::parse(BOILERPLATE_DIR + "scalar.toml");
  FTerm half, third;
  half.value = Rational(1, 2);
  third.value = Rational(1, 3);

  FEq eq = {half, third};
  simplify(setup, eq);
  REQUIRE(eq.size() == 1);
  REQUIRE(eq[0].empty());
  REQUIRE(eq[0].value == Rational(5, 6));

  // Constants that cancel vanish
  FTerm minus_half = half;
  minus_half.value = Rational(-1, 2);
  eq = {half, minus_half};
  simplify(setup, eq);
  REQUIRE(eq.empty());
}

TEST_CASE("same_objects ignores the coefficient", "[simplify]")
{
  FTerm a;
  a.push_back({ObjectType::Propagator, {{0, 1}, {0, 2}}});
  a.value = 1;

  FTerm b = a;
  b.value = Rational(-7, 2);
  REQUIRE(same_objects(a, b));

  // Any structural difference breaks equality: leg index, field, type, count.
  FTerm c = a;
  c[0].legs[1].second = 3;
  REQUIRE_FALSE(same_objects(a, c));

  FTerm d = a;
  d.push_back({ObjectType::Field, {{0, 3}}});
  REQUIRE_FALSE(same_objects(a, d));
}
