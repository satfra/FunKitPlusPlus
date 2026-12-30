#include <algorithm>
#include <atomic>
#include <chrono>
#include <format>
#include <iostream>
#include <iterator>
#include <utility>
#include <vector>

#include "../parallel.hpp"
#include "../text.hpp"
#include "derivatives.hpp"
#include "io.hpp"
#include "rules/equation.hpp"
#include "simplify.hpp"
#include "theory/theory.hpp"
#include "transformations.hpp"
#include "truncation.hpp"

namespace FunKit
{
  namespace
  {
    // Runs `stage`; at verbosity 1 and above, prints how long it took
    template <typename Stage> void timed(const Options &options, const std::string &name, Stage &&stage)
    {
      const auto start = std::chrono::steady_clock::now();
      stage();
      const std::chrono::duration<double> seconds = std::chrono::steady_clock::now() - start;
      if (options.verbosity > 0)
        std::cout << "Time taken for " << name << ": "
                  << (seconds.count() < 1 ? std::format("{:.0f} ms", 1000 * seconds.count())
                                          : std::format("{:.1f} s", seconds.count()))
                  << std::endl;
    }

    // Takes all derivatives, truncates and simplifies, with the same result as one stage after
    // the other on all terms. A step that leaves many terms is followed by a split: the chunks are
    // finished one by one, again with splits, and then merged. Most terms merge in the end, so
    // the equation never exists as a whole before it is simplified.
    // `n_truncated` counts the terms after truncation, `outermost` is false for a chunk.
    void derive_terms(const Setup &setup, const Symmetries &symmetries, FEq &feq, const Options &options,
                      std::atomic<std::size_t> &n_truncated, bool outermost = true)
    {
      constexpr std::int64_t split_size = 64;
      while (has_FDOp(feq) && std::ssize(feq) < split_size)
        resolve_last_derivatives(setup, feq, options);

      if (!has_FDOp(feq)) {
        truncate(setup, feq, options);
        n_truncated += feq.size();
        simplify(setup, symmetries, feq, options);
        return;
      }

      // The outermost chunks are spread over the threads, so there should be many of them
      const std::int64_t n = std::ssize(feq);
      const std::int64_t chunk = outermost ? std::clamp<std::int64_t>(n / 256, 1, 32) : 32;
      std::vector<FEq> results((n + chunk - 1) / chunk);
      parallel_for(std::ssize(results), 1, outermost, [&](std::int64_t c) {
        const auto begin = feq.begin() + c * chunk;
        const auto end = feq.begin() + std::min(n, (c + 1) * chunk);
        FEq part(std::make_move_iterator(begin), std::make_move_iterator(end));
        derive_terms(setup, symmetries, part, options, n_truncated, false);
        part.shrink_to_fit();
        results[c] = std::move(part);
      });
      feq = merge_feq(std::move(results));
      merge_equal_terms(setup, symmetries, feq);
    }

    // Finds the terms each contraction takes, and removes those that none takes
    void select_terms(EquationResult &result)
    {
      const std::vector<ContractSpec> &contracts = result.spec->contracts;
      result.selected.resize(contracts.size());
      FEq taken;
      std::vector<ScalarId> factors;
      for (std::size_t t = 0; t < result.terms.size(); ++t) {
        const auto position = static_cast<PosIdx>(taken.size());
        bool is_taken = false;
        for (std::size_t c = 0; c < contracts.size(); ++c) {
          if (contracts[c].diagrams && !selects(*contracts[c].diagrams, result.terms[t])) continue;
          result.selected[c].push_back(position);
          is_taken = true;
        }
        if (!is_taken) continue;
        taken.push_back(std::move(result.terms[t]));
        factors.push_back(result.factors[t]);
      }
      result.left_out = result.terms.size() - taken.size();
      result.terms = std::move(taken);
      result.factors = std::move(factors);

      for (std::size_t c = 0; c < contracts.size(); ++c)
        if (contracts[c].diagrams && result.selected[c].empty())
          throw InputError("In equation '" + result.spec->name + "', contraction '" + contracts[c].name +
                           "': no diagram of the equation fits 'diagrams'.");
    }
  } // namespace

  Setup setup_of(const Setup &setup, const EquationSpec &equation)
  {
    Setup result = setup;
    if (equation.truncation) result.truncation = *equation.truncation;
    return result;
  }

  EquationResult derive(const Setup &shared_setup, const EquationSpec &equation, const Options &options)
  {
    const Setup setup = setup_of(shared_setup, equation);
    EquationResult result{
        .spec = &equation, .terms = equation.terms, .factors = equation.factors, .pool = setup.theory->pool};
    if (options.verbosity > 0) {
      std::cout << "\nEquation " << equation.name << ":\n";
      if (equation.truncation) {
        std::cout << "With its own truncation:\n";
        print(setup);
        std::cout << "\n";
      }
      print(setup, result);
      std::cout << std::endl;
      print(equation.symmetries);
    }

    // The terms by their symbolic factor. The stages run on each part by itself, since only terms with the same factor
    // can merge.
    std::vector<std::pair<ScalarId, FEq>> parts;
    for (std::size_t t = 0; t < result.terms.size(); ++t) {
      auto part = std::ranges::find(parts, result.factors[t], &std::pair<ScalarId, FEq>::first);
      if (part == parts.end()) part = parts.insert(part, {result.factors[t], {}});
      part->second.push_back(std::move(result.terms[t]));
    }
    const auto run = [&](const std::string &name, const auto &stage) {
      timed(options, name, [&] {
        for (auto &[factor, terms] : parts)
          stage(terms);
      });
    };

    // From verbosity 2 on, the stages print what they do and run one after the other
    std::atomic<std::size_t> n_truncated = 0;
    const bool in_one_go = options.truncate && options.simplify && options.verbosity <= 1;
    if (in_one_go) {
      Options quiet = options;
      quiet.verbosity = 0;
      run("derivatives, truncation and simplification",
          [&](FEq &terms) { derive_terms(setup, equation.symmetries, terms, quiet, n_truncated); });
    } else {
      run("derivatives", [&](FEq &terms) { resolve_derivatives(setup, terms, options); });
      if (options.truncate) run("truncation", [&](FEq &terms) { truncate(setup, terms, options); });
      if (options.simplify)
        run("simplification", [&](FEq &terms) { simplify(setup, equation.symmetries, terms, options); });
    }
    result.terms.clear();
    result.factors.clear();
    for (auto &[factor, terms] : parts) {
      result.factors.insert(result.factors.end(), terms.size(), factor);
      std::ranges::move(terms, std::back_inserter(result.terms));
    }
    if (in_one_go && options.verbosity > 0)
      std::cout << "Simplified " << n_truncated << " terms to " << result.terms.size() << " terms." << std::endl;
    if (!equation.has_diagrams()) return result;
    select_terms(result);

    // The open legs carry the equation's momenta and index labels
    const ExternalMomenta momenta = external_momenta(setup, equation);
    ExternalLabels labels;
    for (const EquationLeg &leg : equation.legs) {
      std::vector<Label> names;
      for (const LabelId i : leg.indices)
        names.push_back(equation.context.labels[i]);
      labels.emplace_back(leg.leg.second, std::move(names));
    }

    for (const FTerm &term : result.terms)
      result.diagrams.push_back(insert(setup, route(setup, term, momenta, equation.routing_anchor), result.pool, labels,
                                       {equation.rules, equation.name}));

    for (const ContractSpec &contract : equation.contracts)
      result.placements.push_back(contract.basis ? place_basis(equation, contract, contract.legs)
                                                 : std::vector<LegBinding>{});
    return result;
  }

  std::vector<LegBinding> place_basis(const EquationSpec &equation, const ContractSpec &contract,
                                      std::span<const PosIdx> legs)
  {
    std::vector<LegBinding> placement;
    for (std::size_t r = 0; r < legs.size(); ++r) {
      const EquationLeg &leg = equation.legs[legs[r]];
      LegBinding &binding = placement.emplace_back(leg.momentum);
      if (const auto dependent = contract.basis->dependent_momentum;
          dependent && equation.leaves_legs_open(contract) && legs[r] == contract.legs[*dependent]) {
        std::ranges::fill(binding.momentum.coefficients, Rational(0));
        for (const PosIdx other : legs)
          if (other != legs[r])
            for (std::size_t i = 0; i < binding.momentum.coefficients.size(); ++i)
              binding.momentum.coefficients[i] =
                  binding.momentum.coefficients[i] + -equation.legs[other].momentum.coefficients[i];
      }
      for (const PosIdx index : contract.fit.indices[r]) // the field's index that the basis' next one is
        binding.labels.push_back(equation.context.labels[leg.indices[index]]);
    }
    return placement;
  }

  namespace
  {
    // By name or number, comma-separated: "kinetic, mass", "1, 2"
    std::string elements_text(const Basis &basis, const std::vector<PosIdx> &elements)
    {
      return join(elements, ", ", [&](PosIdx element) { return basis.element_label(element); });
    }

    // What a contraction contracts with, e.g. "projector AA, elements 1 (dual basis of 1, 2), prefactor 1/sp[p, p]"
    std::string contraction_text(const Setup &setup, const EquationResult &result, const ContractSpec &contract)
    {
      std::string text;
      switch (contract.kind) {
      case ContractSpec::Kind::Projector:
        text = "projector " + contract.basis->name + ", elements " + elements_text(*contract.basis, contract.elements) +
               " (dual basis of " + elements_text(*contract.basis, contract.keep) + ")";
        break;
      case ContractSpec::Kind::Vertex:
        text = "vertex " + contract.basis->name + ", elements " + elements_text(*contract.basis, contract.elements) +
               (contract.gram ? ", with their Gram matrix" : "");
        break;
      case ContractSpec::Kind::Expr:
        text = "expr " + expr_text(
                             contract,
                             [&](const ContractElement &element) {
                               const ContractSpec &other = result.spec->contracts[element.contraction];
                               return other.name + "[" + other.basis->element_label(element.element) + "]";
                             },
                             result.pool, *setup.theory);
        break;
      case ContractSpec::Kind::None:
        return "none";
      }
      const ScalarNode prefactor = result.pool.node(contract.prefactor);
      if (prefactor.kind != ScalarKind::Number || prefactor.number != Rational(1))
        text += ", prefactor " + result.pool.to_text(contract.prefactor);
      if (contract.sign == -1) text += ", gives minus the equation for the dressings";
      return text;
    }
  } // namespace

  std::string summary(const Setup &setup, const EquationResult &result)
  {
    const EquationSpec &equation = *result.spec;
    if (!equation.has_diagrams())
      return "Equation " + equation.name + ": " + std::to_string(result.terms.size()) + " terms\n";
    std::string text = "Equation " + equation.name + ": " + std::to_string(result.diagrams.size()) + " diagrams";
    if (result.left_out > 0) text += ", without " + std::to_string(result.left_out) + " that no contraction takes";
    text += "\n";
    for (std::size_t c = 0; c < equation.contracts.size(); ++c) {
      const ContractSpec &contract = equation.contracts[c];
      text += "  " + contract.name + ": " + contraction_text(setup, result, contract);
      if (contract.diagrams) text += "; " + std::to_string(result.selected[c].size()) + " of the diagrams";
      text += "\n";
      for (std::size_t r = 0; r < contract.legs.size(); ++r) {
        const EquationLeg &leg = equation.legs[contract.legs[r]];
        const LegBinding &binding = result.placements[c][r];
        text += "    basis leg " + std::to_string(r + 1) + " (" + setup.idx_to_field(leg.leg.first) + ") on " +
                equation.describe_leg(leg.leg.second) + ": " +
                to_text(momentum_ast(binding.momentum, equation.context.momenta)) + "; " +
                join(binding.labels, ", ", &Label::name) + "\n";
      }
    }
    return text;
  }
} // namespace FunKit
