#include "derivatives.hpp"

#include <algorithm>
#include <string>
#include <utility>
#include <vector>

#include "core.hpp"
#include "exceptions.hpp"
#include "io.hpp"
#include "parallel.hpp"
#include "transformations.hpp"

namespace FunKit
{
  namespace
  {
    // Whether an object of this type and number of legs is dropped, because the equation is truncated afterwards
    bool exceeds_truncation(const Setup &setup, KeyT type, std::size_t legs, const Options &options)
    {
      return options.truncate && std::cmp_greater(legs, setup.truncation.max_truncation(type));
    }

    // d/dPhi^f G^ba = (-1)(-1)^{bf}(-1)^{dd}G^{bc}GammaN_{cfd}G^{da}
    FTerm derivative_of_propagator(const Setup &setup, const FTerm &term, Idx fdop_idx, const Options &options)
    {
      const Object &propagator = term[fdop_idx + 1];
      const LegT b = propagator.legs[0];
      const LegT a = propagator.legs[1];
      const LegT f = term[fdop_idx].legs[0];
      const LegT c = fresh_sidx(term, f);
      const LegT d = fresh_sidx(term, f, c);
      assert_upper_index(b);
      assert_upper_index(a);
      assert_index(f);

      if (exceeds_truncation(setup, ObjectType::GammaN, 3, options)) {
        if (options.verbosity > 1) {
          std::cout << "------ Skipping derivative of ";
          print(setup, propagator);
          std::cout << " because GammaN would exceed the truncation order.\n";
        }
        return FTerm::zero();
      }

      // (-1)^{bf}: a number if both fields are known, a symbolic FMinus if either is an AnyField
      const auto [sign_bf, fminus_bf] = commute_sign(setup, b, f);

      FTerm result;
      result.value = term.value;
      result.value *= -sign_bf;
      result.reserve(term.size() + 3);
      result.insert(result.end(), term.begin(), term.begin() + fdop_idx);
      if (fminus_bf.type != ObjectType::None) result.push_back(fminus_bf);
      result.push_back({ObjectType::FMinus, {d, d}});
      result.push_back({ObjectType::Propagator, {b, c}});
      result.push_back({ObjectType::GammaN, {-c, -f, -d}});
      result.push_back({ObjectType::Propagator, {d, a}});
      result.insert(result.end(), term.begin() + fdop_idx + 2, term.end());
      return result;
    }

    // d/dPhi^a Phi^b = gamma_a^b and d/dPhi^a Phi_b = gamma_{ab}
    FTerm derivative_of_field(const Setup &setup, const FTerm &term, Idx fdop_idx)
    {
      const LegT a = term[fdop_idx].legs[0];
      const LegT b = term[fdop_idx + 1].legs[0];
      assert_index(a);
      assert_index(b);
      if (b.second < 0 && (b.first == AnyField || setup.has_partner(b.first))) {
        const std::string field = setup.idx_to_field(b.first);
        const std::string partner = b.first == AnyField ? field : setup.idx_to_field(setup.partner_field(b.first));
        throw InputError("The derivative of the field '" + field +
                         "' with a lower index is ambiguous: lowering an index exchanges a field and its partner, and "
                         "the name does not show which of the two is meant. Use an upper index and the metric instead, "
                         "as in gamma[" +
                         partner + "[-a], " + field + "[-b]] Field[" + field + "[b]].");
      }

      FTerm result;
      result.value = term.value;
      result.reserve(term.size() - 1);
      result.insert(result.end(), term.begin(), term.begin() + fdop_idx);
      result.push_back({ObjectType::gamma, {-a, b}});
      result.insert(result.end(), term.begin() + fdop_idx + 2, term.end());
      return result;
    }

    // d/dPhi^f F_{ab...} = F_{fab...}
    FTerm derivative_of_correlation_function(const Setup &setup, const FTerm &term, Idx fdop_idx,
                                             const Options &options)
    {
      const Object &function = term[fdop_idx + 1];
      const LegT f = term[fdop_idx].legs[0];
      assert_index(f);

      if (exceeds_truncation(setup, function.type, function.legs.size() + 1, options)) {
        if (options.verbosity > 1) {
          std::cout << "------ Skipping derivative of object ";
          print(setup, function);
          std::cout << " because it would exceed the truncation order.\n";
        }
        return FTerm::zero();
      }

      FTerm result;
      result.value = term.value;
      result.reserve(term.size() - 1);
      result.insert(result.end(), term.begin(), term.begin() + fdop_idx);
      result.insert(result.end(), term.begin() + fdop_idx + 1, term.end());
      auto &legs = result[fdop_idx].legs;
      legs.insert(legs.begin(), -f);
      return result;
    }
  } // namespace

  FTerm functionalD(const Setup &setup, const FTerm &term, Idx fdop_idx, const Options &options)
  {
    const Object &object = term[fdop_idx + 1];
    if (!setup.is_correlation_function(object.type) && object.type != ObjectType::Field) return FTerm::zero();

    if (options.verbosity > 1) {
      std::cout << "------ Taking derivative of object ";
      print(setup, object);
      std::cout << "\n";
    }

    if (object.type == ObjectType::Propagator) return derivative_of_propagator(setup, term, fdop_idx, options);
    if (object.type == ObjectType::Field) return derivative_of_field(setup, term, fdop_idx);
    return derivative_of_correlation_function(setup, term, fdop_idx, options);
  }

  FEq resolve_fdop(const Setup &setup, FTerm in_term, const Options &options)
  {
    // Find the last FDOp object in the term
    auto it =
        std::find_if(in_term.rbegin(), in_term.rend(), [](const Object &obj) { return obj.type == ObjectType::FDOp; });

    // No FDOp found, nothing to do
    if (it == in_term.rend()) {
      FEq result;
      result.push_back(std::move(in_term));
      return result;
    }

    // Otherwise, we have found an FDOp object.
    // Get the index of the FDOp object
    Idx fdop_idx = std::distance(in_term.begin(), it.base()) - 1;

    // Pre-allocate the space we'll need
    FEq result_terms(in_term.size() - 1 - fdop_idx);

    if (options.verbosity > 1) {
      std::cout << "-- Taking derivative ";
      print(setup, *it);
      std::cout << "\n";
    }

    Idx mem_idx = 0;
    while (fdop_idx < std::ssize(in_term) - 1) {

      if (options.verbosity > 1) {
        std::cout << "---- Taking derivative at idx=" << fdop_idx << "\n";
      }

      result_terms[mem_idx] = functionalD(setup, in_term, fdop_idx, options);
      ++mem_idx;

      // Commute the FDOp towards the next object
      if (fdop_idx < std::ssize(in_term) - 2) {
        in_term = commute_forward(setup, in_term, fdop_idx);

        it = std::find_if(in_term.rbegin(), in_term.rend(),
                          [](const Object &obj) { return obj.type == ObjectType::FDOp; });
        if (options.verbosity > 1) {
          std::cout << "---- Commuted FDOp forward from position " << fdop_idx << ". New term length is "
                    << in_term.size() << ", new fdop_idx=" << std::distance(in_term.begin(), it.base()) - 1 << "\n";
        }
        fdop_idx = std::distance(in_term.begin(), it.base()) - 1;
      } else {
        // If the FDOp is already at the last element, the next commutation will simply yield a term that evaluates to 0
        break;
      }
    }

    // The loop may stop early, leaving unused slots behind
    result_terms.resize(mem_idx);
    reduce(result_terms);
    return result_terms;
  }

  void resolve_last_derivatives(const Setup &setup, FEq &feq, const Options &options)
  {
    std::vector<FEq> results(feq.size());
    // From verbosity 2 on, resolve_fdop prints, so the terms are resolved one after another
    const bool parallel = options.verbosity <= 1 && Idx(feq.size()) >= FUNKIT_OMP_MIN;
    parallel_for(std::ssize(feq), 64, parallel,
                 [&](std::int64_t i) { results[i] = resolve_fdop(setup, std::move(feq[i]), options); });
    feq = merge_feq(std::move(results));
  }

  FEq &resolve_derivatives(const Setup &setup, FEq &feq, const Options &options)
  {
    if (options.verbosity > 0) std::cout << "\n===========> Resolving derivatives..." << std::endl;
    while (has_FDOp(feq))
      resolve_last_derivatives(setup, feq, options);
    return feq;
  }
} // namespace FunKit
