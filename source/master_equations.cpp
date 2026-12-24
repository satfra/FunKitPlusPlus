#include "master_equations.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "derivatives.hpp"
#include "exceptions.hpp"
#include "transformations.hpp"

namespace FunKit
{
  namespace
  {
    constexpr std::array names{"Wetterich", "GeneralizedFlow", "RGInvGeneralizedFlow", "DSE"};

    FTerm product(Rational value, std::vector<Object> objects)
    {
      FTerm term;
      term.value = value;
      term.assign(objects.begin(), objects.end());
      return term;
    }

    FEq flow_equation(const Setup &setup, const std::string &name)
    {
      const auto any = [](Idx sidx) { return LegT{AnyField, sidx}; };
      const Object propagator{ObjectType::Propagator, {any(1), any(2)}};

      FEq equation;
      if (name != "Wetterich")
        equation.push_back(product(-1, {{setup.type_to_idx("Phidot"), {any(1)}}, {ObjectType::GammaN, {any(-1)}}}));
      equation.push_back(product({1, 2}, {propagator, {setup.type_to_idx("Rdot"), {any(-1), any(-2)}}}));
      if (name == "GeneralizedFlow")
        equation.push_back(product(1, {propagator,
                                       {setup.type_to_idx("Phidot"), {any(-2), any(3)}},
                                       {setup.type_to_idx("R"), {any(-1), any(-3)}}}));
      return equation;
    }

    // The derivative of S with respect to a field, for the vertex S_{fn...f1} f1...fn / (the number of permutations of
    // equal fields): S_{fn...a...f1} times the other fields. `fields` is in canonical order and contains the field.
    FTerm derivative_of_vertex(const Setup &setup, KeyT action, const std::vector<FieldIdx> &fields, const LegT &leg)
    {
      const auto [field, sidx] = leg;
      const auto at = std::ranges::find(fields, field) - fields.begin();

      FTerm term;
      Object vertex{action, {}};
      for (std::size_t i = fields.size(); i-- > 0;)
        vertex.legs.push_back({fields[i], std::cmp_equal(i, at) ? -sidx : -(sidx + static_cast<Idx>(i) + 1)});
      term.push_back(vertex);
      for (std::size_t i = 0; i < fields.size(); ++i) {
        if (std::cmp_equal(i, at)) continue;
        // The derivative is taken of the first of equal fields; it passes the fields before
        if (std::cmp_less(i, at)) term.value *= std::get<0>(commute_sign(setup, leg, {fields[i], 0}));
        term.push_back({ObjectType::Field, {{fields[i], sidx + static_cast<Idx>(i) + 1}}});
      }

      // Each of the m equal fields gives the same, so 1/m! becomes 1/(m-1)!; the others keep their 1/m!
      for (std::size_t i = 0, equal = 0; i < fields.size(); ++i) {
        equal = i > 0 && fields[i] == fields[i - 1] ? equal + 1 : 1;
        const std::size_t factor = fields[i] == field ? equal - 1 : equal;
        if (factor > 1) term.value *= Rational(1, static_cast<Idx>(factor));
      }
      return term;
    }

    // φ^a -> φ^a + G^{ab} δ/δφ^b for every field of the term that is not a source, with the derivatives taken
    FEq with_fluctuations(const Setup &setup, const FTerm &term)
    {
      FEq sum(1);
      sum[0].value = term.value;
      LegT derivative = fresh_sidx(term);
      for (const Object &object : term) {
        FEq next;
        for (const FTerm &factors : sum) {
          next.push_back(factors);
          next.back().push_back(object);
        }
        if (object.type == ObjectType::Field && !setup.is_source_field(object.legs[0].first)) {
          for (const FTerm &factors : sum) {
            next.push_back(factors);
            next.back().push_back({ObjectType::Propagator, {object.legs[0], derivative}});
            next.back().push_back({ObjectType::FDOp, {derivative}});
          }
          ++derivative.second;
        }
        sum = std::move(next);
      }
      // A derivative at the end of a term has nothing to act on
      std::erase_if(sum, [](const FTerm &factors) { return factors.back().type == ObjectType::FDOp; });
      Options options;
      options.truncate = false; // the truncation is applied to the whole equation
      resolve_derivatives(setup, sum, options);
      return sum;
    }

    FEq dyson_schwinger_equation(const Setup &setup, const LegT &leg)
    {
      const KeyT action = setup.type_to_idx("S");
      if (leg.first == AnyField) throw InputError("The leg of 'DSE' needs a field, not AnyField.");
      if (leg.second <= 0) throw InputError("The leg of 'DSE' needs an upper index, as for a derivative.");
      if (setup.is_correlation_function(action))
        throw InputError("'DSE' needs S as a constant type, not in 'correlators'.");
      const auto &vertices = setup.truncation.truncation_rules(action);
      if (vertices.empty())
        throw InputError("'DSE' needs the vertices of the classical action: add S to [truncation].");

      std::vector<FEq> parts;
      for (std::vector<FieldIdx> fields : vertices) {
        if (std::ranges::find(fields, leg.first) == fields.end()) continue;
        std::ranges::sort(fields, {}, [&](FieldIdx field) { return setup.leg_sort_key(field); });
        parts.push_back(with_fluctuations(setup, derivative_of_vertex(setup, action, fields, leg)));
      }
      if (parts.empty())
        throw InputError("No vertex of S in [truncation] has the field '" + setup.idx_to_field(leg.first) +
                         "' of 'DSE'.");
      return merge_feq(std::move(parts));
    }
  } // namespace

  bool is_master_equation(const std::string &name) { return std::ranges::find(names, name) != names.end(); }

  FEq master_equation(const Setup &setup, const std::string &name, const std::vector<LegT> &legs)
  {
    if (!is_master_equation(name)) loud_throw("There is no master equation '" + name + "'.");
    if (name == "DSE") {
      if (legs.size() != 1)
        throw InputError("'DSE' needs 1 leg, the field and index of its derivative, got " +
                         std::to_string(legs.size()) + ".");
      return dyson_schwinger_equation(setup, legs[0]);
    }
    if (!legs.empty()) throw InputError("'" + name + "' has no legs, got " + std::to_string(legs.size()) + ".");
    return flow_equation(setup, name);
  }
} // namespace FunKit
