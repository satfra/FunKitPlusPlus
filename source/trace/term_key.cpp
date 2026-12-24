#include "term_key.hpp"

#include <algorithm>
#include <array>
#include <string_view>
#include <vector>

namespace FunKit
{
  std::optional<ProjectorKind> projector_kind(const TensorFactor &factor)
  {
    constexpr std::array<std::pair<std::string_view, ProjectorKind>, 4> kinds{
        {{"transProj", ProjectorKind::Transverse},
         {"longProj", ProjectorKind::Longitudinal},
         {"transProjMagnetic", ProjectorKind::Magnetic},
         {"transProjElectric", ProjectorKind::Electric}}};
    const std::vector<Slot> &slots = factor.head->forms[factor.form].slots;
    if (factor.head->name == "delta" && slots[0].index.space == IndexSpace::Lorentz) return ProjectorKind::Identity;
    for (const auto &[name, kind] : kinds)
      if (factor.head->name == name && slots.size() == 3) return kind; // not transProj with two momenta
    return std::nullopt;
  }

  std::string term_key(const TensorTerm &term, std::size_t free_count, const TensorFactor *any_momentum)
  {
    const auto text = [&](const TensorFactor &factor, const auto &label_text) {
      std::string result = factor.head->name + "/" + std::to_string(factor.form);
      std::vector<std::string> labels;
      for (const Argument &argument : factor.arguments)
        if (const auto *label = std::get_if<LabelId>(&argument))
          labels.push_back(" " + label_text(*label));
        else if (const auto *component = std::get_if<Component>(&argument))
          labels.push_back(" =" + std::to_string(component->value));
        else if (&factor == any_momentum)
          result += " (any)";
        else {
          result += " (";
          for (const Rational &c : term.momenta[std::get<MomentumId>(argument).value].coefficients)
            result += c.to_string() + ",";
          result += ")";
        }
      if (projector_kind(factor) || factor.head->name == "delta") std::ranges::sort(labels);
      for (const std::string &label : labels)
        result += label;
      return result + ";";
    };
    // Sorted with all dummies alike, then these are numbered in the order they occur
    const auto masked = [&](LabelId label) { return label < free_count ? std::to_string(label) : std::string("$"); };
    std::vector<std::pair<std::string, const TensorFactor *>> factors;
    for (const TensorFactor &factor : term.factors)
      factors.emplace_back(text(factor, masked), &factor);
    std::ranges::stable_sort(factors, {}, &std::pair<std::string, const TensorFactor *>::first);
    std::vector<LabelId> numbered;
    const auto number = [&](LabelId label) {
      if (label < free_count) return std::to_string(label);
      const auto at = std::ranges::find(numbered, label) - numbered.begin();
      if (at == std::ssize(numbered)) numbered.push_back(label);
      return "$" + std::to_string(at);
    };
    std::string result;
    for (const auto &factor : factors)
      result += text(*factor.second, number);
    return result;
  }

  std::pair<Rational, ScalarId> split_number(ScalarId scalar, ScalarPool &pool)
  {
    const ScalarNode node = pool.node(scalar);
    Rational number = 1;
    if (node.kind == ScalarKind::Number) return {node.number, pool.number(1)};
    if (node.kind == ScalarKind::Add)
      number = node.weights[0];
    else if (node.kind == ScalarKind::Mul) {
      if (node.number.is_zero()) return {Rational(1), scalar};
      number = node.number;
      // The view into the pool does not survive new scalars
      const std::vector<ScalarId> bases(node.args.begin(), node.args.end());
      const std::vector<Rational> exponents(node.weights.begin(), node.weights.end());
      std::vector<ScalarId> factors;
      for (std::size_t i = 0; i < bases.size(); ++i) {
        ScalarId base = bases[i];
        if (exponents[i].is_integer() && pool.node(base).kind == ScalarKind::Add) {
          const auto [inner, rest] = split_number(base, pool);
          base = rest;
          for (std::int64_t n = std::abs(exponents[i].num()); n > 0; --n)
            number = exponents[i].num() > 0 ? number * inner : number / inner;
        }
        factors.push_back(pool.pow(base, exponents[i]));
      }
      return {number, pool.mul(factors)};
    }
    return {number, pool.mul(pool.number(Rational(1) / number), scalar)};
  }
} // namespace FunKit
