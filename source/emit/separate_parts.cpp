#include "separate_parts.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <utility>

#include "theory/symbols.hpp"

namespace FunKit
{
  namespace
  {
    class PartSeparator
    {
    public:
      PartSeparator(std::span<const std::string> variables, std::string_view prefix, WorthNaming worth,
                    ScalarPool &pool)
          : variables_(variables), prefix_(prefix), worth_(worth), pool_(pool)
      {
      }

      // The scalar with symbols for its parts
      ScalarId operator()(ScalarId scalar)
      {
        if (content(scalar) != Content::Variables) return named(scalar);
        if (const auto it = replaced_.find(scalar); it != replaced_.end()) return it->second;
        const ScalarId result = replace_parts(scalar);
        replaced_.emplace(scalar, result);
        return result;
      }

      std::vector<ScalarId> parts() && { return std::move(parts_); }

    private:
      // What a scalar contains; more comes later. Others are symbols and functions that are not the variables.
      enum class Content : std::uint8_t { Numbers, Others, Variables };

      std::span<const std::string> variables_;
      std::string_view prefix_;
      WorthNaming worth_;
      ScalarPool &pool_;
      std::unordered_map<ScalarId, Content> contents_;
      std::unordered_map<ScalarId, bool> has_function_;
      std::unordered_map<ScalarId, ScalarId> replaced_, names_;
      std::vector<ScalarId> parts_;

      bool is_builtin(const ScalarNode &call) const { return builtin_functions().contains(pool_.name(call)); }

      bool has_function(ScalarId scalar)
      {
        if (const auto it = has_function_.find(scalar); it != has_function_.end()) return it->second;
        const ScalarNode node = pool_.node(scalar);
        const bool result = (node.kind == ScalarKind::Call && !is_builtin(node)) ||
                            std::ranges::any_of(node.args, [&](ScalarId argument) { return has_function(argument); });
        has_function_.emplace(scalar, result);
        return result;
      }

      // The content without that of the arguments
      Content own_content(const ScalarNode &node) const
      {
        if (node.kind == ScalarKind::Call) return is_builtin(node) ? Content::Numbers : Content::Others;
        if (node.kind != ScalarKind::Symbol) return Content::Numbers;
        const std::string &name = pool_.name(node);
        if (name == "Pi") return Content::Numbers;
        return std::ranges::find(variables_, name) != variables_.end() ? Content::Variables : Content::Others;
      }

      Content content(ScalarId scalar)
      {
        if (const auto it = contents_.find(scalar); it != contents_.end()) return it->second;
        const ScalarNode node = pool_.node(scalar);
        Content result = own_content(node);
        for (const ScalarId argument : node.args)
          result = std::max(result, content(argument));
        contents_.emplace(scalar, result);
        return result;
      }

      // Whether a scalar takes at most one addition or multiplication
      bool is_cheap(ScalarId scalar) const
      {
        const ScalarNode node = pool_.node(scalar);
        if (node.kind == ScalarKind::Symbol || node.kind == ScalarKind::Number) return true;
        if (node.kind != ScalarKind::Add && node.kind != ScalarKind::Mul) return false;
        const bool is_sum = node.kind == ScalarKind::Add;
        Rational operands = node.number == (is_sum ? 0 : 1) ? 0 : 1;
        for (std::size_t i = 0; i < node.args.size(); ++i) {
          const Rational weight = node.weights[i];
          if (pool_.node(node.args[i]).kind != ScalarKind::Symbol) return false;
          if (is_sum ? weight != 1 && weight != -1 : !weight.is_integer() || weight < 0) return false;
          operands += (is_sum ? Rational(1) : weight);
        }
        return !(operands > 2);
      }

      // The symbol for a scalar without variables, or the scalar if it needs none
      ScalarId named(ScalarId scalar)
      {
        if (content(scalar) == Content::Numbers) return scalar;
        if (worth_ == WorthNaming::Functions ? !has_function(scalar) : is_cheap(scalar)) return scalar;
        const auto [it, is_new] = names_.try_emplace(scalar);
        if (is_new) {
          parts_.push_back(scalar);
          it->second = pool_.symbol(std::string(prefix_) + std::to_string(parts_.size()));
        }
        return it->second;
      }

      ScalarId replace_parts(ScalarId scalar)
      {
        const ScalarNode node = pool_.node(scalar);
        const ScalarKind kind = node.kind;
        const std::string name = kind == ScalarKind::Call ? pool_.name(node) : "";
        // The node is a view into the pool, which grows below
        const ScalarId number = pool_.number(node.number);
        std::vector<ScalarId> args(node.args.begin(), node.args.end());
        const std::vector<Rational> weights(node.weights.begin(), node.weights.end());

        if (kind == ScalarKind::Add || kind == ScalarKind::Mul) {
          const bool is_sum = kind == ScalarKind::Add;
          std::vector<ScalarId> with_variables, without;
          for (std::size_t i = 0; i < args.size(); ++i) {
            const Content part = content(args[i]);
            const ScalarId operand = part == Content::Variables ? (*this)(args[i]) : args[i];
            // A number belongs to the others in a sum, but is multiplied last, so that parts agree more often
            (part == Content::Others || (is_sum && part == Content::Numbers) ? without : with_variables)
                .push_back(is_sum ? pool_.mul(pool_.number(weights[i]), operand) : pool_.pow(operand, weights[i]));
          }
          (is_sum ? without : with_variables).push_back(number);
          with_variables.push_back(named(is_sum ? pool_.add(without) : pool_.mul(without)));
          return is_sum ? pool_.add(with_variables) : pool_.mul(with_variables);
        }

        if (kind != ScalarKind::Call && kind != ScalarKind::Pow) return scalar;
        for (ScalarId &argument : args)
          argument = (*this)(argument);
        return kind == ScalarKind::Call ? pool_.call(name, std::move(args)) : pool_.pow(args[0], args[1]);
      }
    };
  } // namespace

  SeparatedParts separate_parts(std::span<const ScalarId> scalars, std::span<const std::string> variables,
                                std::string_view prefix, WorthNaming worth, ScalarPool &pool)
  {
    PartSeparator separate(variables, prefix, worth, pool);
    SeparatedParts result;
    for (const ScalarId scalar : scalars)
      result.scalars.push_back(separate(scalar));
    result.parts = std::move(separate).parts();
    return result;
  }
} // namespace FunKit
