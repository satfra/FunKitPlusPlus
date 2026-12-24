#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <optional>
#include <vector>

#include "term_graph.hpp"

using Catch::Matchers::ContainsSubstring;
using FunKit::ClosedSidx;
using FunKit::LegRef;
using FunKit::OpenSidx;
using FunKit::PosIdx;

namespace
{
  // A term of one field (index 0) whose objects have the given superindices; the graph ignores types and fields
  FunKit::FTerm term(const std::vector<std::vector<FunKit::Idx>> &objects)
  {
    FunKit::FTerm result;
    for (const auto &sidxs : objects) {
      FunKit::Object object{FunKit::ObjectType::GammaN, {}};
      for (const FunKit::Idx sidx : sidxs)
        object.legs.push_back({0, sidx});
      result.push_back(object);
    }
    return result;
  }
} // namespace

TEST_CASE("Graph of a connected term", "[term_graph]")
{
  // The gluon loop of the Yang-Mills two-point flow, superindices a = 1, b = 2, ...:
  // Propagator{e,f} GammaN{-g,-e,-d} Propagator{g,h} GammaN{-i,-h,-c} Propagator{i,j} Rdot{-j,-f}
  const FunKit::TermGraph graph =
      FunKit::term_graph(term({{5, 6}, {-7, -5, -4}, {7, 8}, {-9, -8, -3}, {9, 10}, {-10, -6}}));
  // The ends of each closed superindex in the order they appear in the term
  REQUIRE(graph.closed_sidxs == std::vector<ClosedSidx>{{5, {{{0, 0}, {1, 1}}}},
                                                        {6, {{{0, 1}, {5, 1}}}},
                                                        {7, {{{1, 0}, {2, 0}}}},
                                                        {8, {{{2, 1}, {3, 1}}}},
                                                        {9, {{{3, 0}, {4, 0}}}},
                                                        {10, {{{4, 1}, {5, 0}}}}});
  REQUIRE(graph.open_sidxs == std::vector<OpenSidx>{{3, {3, 2}}, {4, {1, 2}}});
  REQUIRE(graph.component == std::vector<PosIdx>(6, 0));
  REQUIRE(graph.components == 1);

  REQUIRE(graph.find_closed(8) == PosIdx(3));
  REQUIRE(graph.find_closed(3) == std::nullopt);
  REQUIRE(graph.find_closed(11) == std::nullopt);
  REQUIRE(FunKit::other_end(graph.closed_sidxs[3], {2, 1}) == LegRef{3, 1});
  REQUIRE(FunKit::other_end(graph.closed_sidxs[3], {3, 1}) == LegRef{2, 1});
}

TEST_CASE("Graph of a disconnected term", "[term_graph]")
{
  // Components are numbered by their first object; open legs do not connect; an object without closed legs is a
  // component of its own; a superindex may join two legs of one object
  const FunKit::TermGraph graph = FunKit::term_graph(term({{-1, -5}, {6, 7}, {-7, -6}, {5, 2}, {3}, {8, -8}}));
  REQUIRE(graph.component == std::vector<PosIdx>{0, 1, 1, 0, 2, 3});
  REQUIRE(graph.components == 4);
  REQUIRE(graph.open_sidxs == std::vector<OpenSidx>{{1, {0, 0}}, {2, {3, 1}}, {3, {4, 0}}});
  REQUIRE(graph.closed_sidxs.back() == ClosedSidx{8, {{{5, 0}, {5, 1}}}});
}

TEST_CASE("Graph of a term with a superindex used three times", "[term_graph]")
{
  REQUIRE_THROWS_WITH(
      FunKit::term_graph(term({{1, 2}, {-1, -2, -1}})),
      ContainsSubstring("The superindex 1 appears 3 times; a superindex must appear once (open) or twice"));
}
