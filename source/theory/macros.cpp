#include "theory/macros.hpp"

#include <algorithm>
#include <map>
#include <ranges>
#include <set>
#include <utility>
#include <vector>

#include "../dependency_order.hpp"
#include "../text.hpp"
#include "exceptions.hpp"
#include "expr/parser.hpp"
#include "theory/theory.hpp"

namespace FunKit
{
  std::string FreshLabels::make(std::string_view base) { return std::string(base) + "$" + std::to_string(++count_); }

  namespace
  {
    std::string arguments(std::size_t count)
    {
      return std::to_string(count) + (count == 1 ? " argument" : " arguments");
    }

    // "2", "3 or 4", "2, 3 or 4"
    std::string alternatives(std::set<std::size_t> counts)
    {
      std::string text;
      std::size_t i = 0;
      for (std::size_t count : counts) {
        if (i > 0) text += (i + 1 == counts.size()) ? " or " : ", ";
        text += std::to_string(count);
        ++i;
      }
      return text;
    }

    // The numbers of arguments a head can be called with: a form tagged with a group may get the group first
    std::set<std::size_t> arities(const Head &head, const SymbolTable &symbols)
    {
      std::set<std::size_t> counts;
      for (const HeadDefinition &macro : symbols.find_macros(head.name))
        counts.insert(macro.parameters.size());
      for (const HeadForm &form : head.forms) {
        counts.insert(form.slots.size());
        if (form.group) counts.insert(form.slots.size() + 1);
      }
      return counts;
    }

    [[noreturn]] void fail_count(const std::string &macro, const std::string &head, std::size_t count,
                                 const std::set<std::size_t> &counts)
    {
      throw InputError("The macro '" + macro + "' calls '" + head + "' with " + arguments(count) + ", but it takes " +
                       alternatives(counts) + ".");
    }

    // Finds the index labels of a macro body, and the symbols it uses otherwise
    class BodyScan
    {
    public:
      BodyScan(const Theory &theory, const std::string &macro) : theory_(theory), macro_(macro) {}

      std::set<std::string> labels, others;

      void scan(const Ast &node)
      {
        switch (node.kind) {
        case AstKind::Symbol:
          others.insert(node.text);
          return;
        case AstKind::Pattern:
          throw InputError("The macro '" + macro_ + "' contains the pattern " + node.text +
                           "_; patterns belong on the left-hand side.");
        case AstKind::Call:
          scan_call(node);
          return;
        default:
          for (const Ast &child : node.children)
            scan(child);
        }
      }

    private:
      const Theory &theory_;
      const std::string &macro_;

      void scan_call(const Ast &call)
      {
        const Ast &head_ast = call.children.front();
        if (head_ast.kind != AstKind::Symbol)
          throw InputError("The macro '" + macro_ + "' calls something other than a name: " + to_text(head_ast) + ".");
        const Head *head = theory_.symbols.find_head(head_ast.text);
        if (!head) throw InputError("The macro '" + macro_ + "' calls '" + head_ast.text + "', which is not defined.");

        const std::size_t count = call.children.size() - 1;
        const std::set<std::size_t> counts = arities(*head, theory_.symbols);
        if (!counts.contains(count)) fail_count(macro_, head->name, count, counts);

        const std::vector<bool> label = label_positions(*head, call);
        for (std::size_t i = 0; i < count; ++i) {
          const Ast &argument = call.children[i + 1];
          if (label[i])
            labels.insert(argument.text);
          else
            scan(argument);
        }
      }

      // Which arguments of a call are index labels: bare symbols, other than group names, in a slot that is an
      // index in some form of the head with this many arguments
      std::vector<bool> label_positions(const Head &head, const Ast &call) const
      {
        const std::size_t count = call.children.size() - 1;
        std::vector<bool> index(count, false);
        if (head.kind == HeadKind::Macro) {
          for (const HeadDefinition &macro : theory_.symbols.find_macros(head.name))
            if (macro.parameters.size() == count)
              for (std::size_t i = 0; i < count; ++i)
                index[i] = macro.parameters[i].label;
        } else if (head.kind == HeadKind::Tensor) {
          for (const HeadForm &form : head.forms) {
            const auto mark = [&](std::size_t first) {
              for (std::size_t i = 0; i < form.slots.size(); ++i)
                if (form.slots[i].kind == SlotKind::Index) index[first + i] = true;
            };
            if (form.slots.size() == count) mark(0);
            if (form.group && form.slots.size() + 1 == count) mark(1);
          }
        }
        for (std::size_t i = 0; i < count; ++i) {
          const Ast &argument = call.children[i + 1];
          index[i] = index[i] && argument.kind == AstKind::Symbol && !theory_.find_group(argument.text);
        }
        return index;
      }
    };

    // The body with the parameters replaced by the arguments and the dummies by fresh labels, in one pass so
    // that nothing put in is replaced again. The body's own nodes take the position of the call.
    Ast substitute(const Ast &node, const HeadDefinition &macro, const std::vector<Ast> &arguments,
                   const std::vector<std::string> &dummies, std::size_t offset)
    {
      if (node.kind == AstKind::Symbol) {
        for (std::size_t i = 0; i < macro.parameters.size(); ++i)
          if (node.text == macro.parameters[i].name) return arguments[i];
        for (std::size_t i = 0; i < macro.dummies.size(); ++i)
          if (node.text == macro.dummies[i]) return {AstKind::Symbol, dummies[i], {}, offset};
      }
      Ast result{node.kind, node.text, {}, offset};
      result.children.reserve(node.children.size());
      for (const Ast &child : node.children)
        result.children.push_back(substitute(child, macro, arguments, dummies, offset));
      return result;
    }
  } // namespace

  namespace
  {
    // Parse name[x_, ...] = body; returns the name and the definition, without the labels and dummies of the body
    std::pair<std::string, HeadDefinition> parse_definition(std::string_view lhs, std::string_view rhs,
                                                            const std::string &origin)
    {
      const std::string name_text(lhs);
      const std::string form_error =
          "The macro '" + name_text + "' in " + origin + " must be written as name[x_, y_, ...], e.g. \"pabs[p_]\".";
      Ast left;
      try {
        left = parse_expr(lhs);
      } catch (const ParseError &) {
        throw InputError(form_error);
      }
      if (left.kind != AstKind::Call || left.children.front().kind != AstKind::Symbol) throw InputError(form_error);

      HeadDefinition definition;
      for (std::size_t i = 1; i < left.children.size(); ++i) {
        const Ast &parameter = left.children[i];
        if (parameter.kind != AstKind::Pattern) throw InputError(form_error);
        if (std::ranges::find(definition.parameters, parameter.text, &HeadDefinition::Parameter::name) !=
            definition.parameters.end())
          throw InputError("The parameter '" + parameter.text + "' appears twice in the macro '" + name_text + "'.");
        definition.parameters.push_back({parameter.text, false});
      }

      try {
        definition.body = parse_expr(rhs);
      } catch (const ParseError &error) {
        throw InputError("In the macro '" + name_text + "' in " + origin + ": " + error.what());
      }
      return {left.children.front().text, std::move(definition)};
    }

    // Find the labels and dummies of the body, whose heads must be in the theory; `lhs` is for messages
    void resolve_labels(HeadDefinition &definition, const Theory &theory, const std::string &lhs)
    {
      BodyScan scan(theory, lhs);
      scan.scan(definition.body);
      for (HeadDefinition::Parameter &parameter : definition.parameters)
        parameter.label = scan.labels.contains(parameter.name);
      for (const std::string &label : scan.labels) {
        if (std::ranges::find(definition.parameters, label, &HeadDefinition::Parameter::name) !=
            definition.parameters.end())
          continue;
        if (scan.others.contains(label))
          throw InputError("The macro '" + lhs + "' uses '" + label + "' both as an index label and as a value.");
        definition.dummies.push_back(label);
      }
    }

    // Name and number of arguments of each call in an expression
    void collect_calls(const Ast &node, std::set<std::pair<std::string, std::size_t>> &calls)
    {
      if (node.kind == AstKind::Call && node.children.front().kind == AstKind::Symbol)
        calls.emplace(node.children.front().text, node.children.size() - 1);
      for (const Ast &child : node.children)
        collect_calls(child, calls);
    }
  } // namespace

  void define_macros(Theory &theory, const std::vector<MacroText> &macros)
  {
    std::vector<std::pair<std::string, HeadDefinition>> definitions;
    std::vector<std::string> names;                                      // as written, for messages
    std::map<std::string, std::map<std::size_t, std::size_t>> positions; // name -> number of arguments -> position
    for (const MacroText &macro : macros)
      prefixed(macro.where, [&] {
        const auto &[name, definition] = definitions.emplace_back(parse_definition(macro.lhs, macro.rhs, macro.origin));
        theory.symbols.check_new_head(name, macro.origin);
        positions[name].emplace(definition.parameters.size(), names.size());
        names.push_back(macro.lhs);
      });

    std::vector<std::vector<std::size_t>> uses;
    for (std::size_t i = 0; i < macros.size(); ++i) {
      std::set<std::pair<std::string, std::size_t>> calls;
      collect_calls(definitions[i].second.body, calls);
      uses.emplace_back();
      for (const auto &[name, count] : calls) {
        const auto called = positions.find(name);
        if (called == positions.end()) continue; // for resolve_labels()
        const auto position = called->second.find(count);
        if (position == called->second.end())
          prefixed(macros[i].where, [&] {
            const auto counts = std::views::keys(called->second);
            fail_count(names[i], name, count, {counts.begin(), counts.end()});
          });
        uses.back().push_back(position->second);
      }
    }

    for (const std::size_t i : dependency_order(names, uses, "[macros]"))
      prefixed(macros[i].where, [&] {
        auto &[name, definition] = definitions[i];
        resolve_labels(definition, theory, names[i]);
        theory.symbols.add_macro(name, std::move(definition), macros[i].origin);
      });
  }

  void declare_prelude(Theory &theory)
  {
    // Tensors that backends may know natively: kept by elaboration, with their definition for those that do not
    const Slot lorentz = Slot::of_index({IndexSpace::Lorentz}), dirac = Slot::of_index({IndexSpace::Dirac});
    const Slot momentum = Slot::of_momentum();
    const auto tensor = [&](std::string_view lhs, std::string_view rhs, std::vector<Slot> slots) {
      auto [name, definition] = parse_definition(lhs, rhs, "the spacetime");
      resolve_labels(definition, theory, std::string(lhs));
      for (std::size_t i = 0; i < slots.size(); ++i)
        if (definition.parameters.at(i).label != (slots[i].kind == SlotKind::Index))
          loud_throw("Internal error: the slots of '" + name + "' do not match its definition.");
      theory.symbols.add_builtin(name, HeadKind::Tensor, {std::move(slots), std::nullopt, 0, std::move(definition)},
                                 "the spacetime");
    };
    tensor("transProj[p_, mu_, nu_]", "delta[mu, nu] - vec[p, mu] vec[p, nu]/sp[p, p]", {momentum, lorentz, lorentz});
    tensor("transProj[p_, q_, mu_, nu_]", "delta[mu, nu] - vec[p, mu] vec[q, nu]/sp[p, q]",
           {momentum, momentum, lorentz, lorentz});
    tensor("longProj[p_, mu_, nu_]", "vec[p, mu] vec[p, nu]/sp[p, p]", {momentum, lorentz, lorentz});
    tensor("sigma[mu_, nu_, i_, j_]", "I/2 (gamma[mu, i, k] gamma[nu, k, j] - gamma[nu, i, k] gamma[mu, k, j])",
           {lorentz, lorentz, dirac, dirac});
    tensor("slash[p_, i_, j_]", "gamma[mu, i, j] vec[p, mu]", {momentum, dirac, dirac});
    if (theory.spacetime.heat_bath) {
      tensor("slashs[p_, i_, j_]", "gamma[mu, i, j] vecs[p, mu]", {momentum, dirac, dirac});
      tensor("transProjMagnetic[p_, mu_, nu_]",
             "delta[mu, nu] - vecs[p, mu] vecs[p, nu]/sps[p, p] - delta[mu, 0] delta[nu, 0]",
             {momentum, lorentz, lorentz});
      tensor("transProjElectric[p_, mu_, nu_]",
             "delta[mu, 0] delta[nu, 0] - vec[p, mu] vec[p, nu]/sp[p, p] + vecs[p, mu] vecs[p, nu]/sps[p, p]",
             {momentum, lorentz, lorentz});
    }

    // Scalar shorthands, expanded like the user's macros
    const auto macro = [&](std::string_view lhs, std::string_view rhs) {
      const std::string origin = "the built-in macros";
      auto [name, definition] = parse_definition(lhs, rhs, origin);
      resolve_labels(definition, theory, std::string(lhs));
      theory.symbols.add_macro(name, std::move(definition), origin, true);
    };
    macro("pabs[p_]", "Sqrt[sp[p, p]]");
    // symPoint[p1, ..., pn] = Sqrt[(sp[p1, p1] + ... + sp[pn, pn])/n]
    for (int n = 2; n <= 8; ++n) {
      std::string lhs = "symPoint[", sum;
      for (int i = 1; i <= n; ++i) {
        const std::string p = "p" + std::to_string(i);
        lhs += p + "_" + (i < n ? ", " : "]");
        sum += (i > 1 ? " + " : "") + ("sp[" + p + ", " + p + "]");
      }
      macro(lhs, "Sqrt[(" + sum + ")/" + std::to_string(n) + "]");
    }
  }

  Ast expand_macros(const Ast &ast, const SymbolTable &symbols, FreshLabels &fresh)
  {
    if (ast.kind == AstKind::Call && ast.children.front().kind == AstKind::Symbol) {
      const std::string &name = ast.children.front().text;
      const std::span<const HeadDefinition> definitions = symbols.find_macros(name);
      if (!definitions.empty()) {
        const std::size_t count = ast.children.size() - 1;
        const auto macro = std::ranges::find_if(
            definitions, [&](const HeadDefinition &definition) { return definition.parameters.size() == count; });
        if (macro == definitions.end()) {
          std::set<std::size_t> counts;
          for (const HeadDefinition &definition : definitions)
            counts.insert(definition.parameters.size());
          const bool one = counts == std::set<std::size_t>{1};
          throw InputError("The macro '" + name + "' takes " + alternatives(counts) +
                           (one ? " argument" : " arguments") + ", but is called with " + std::to_string(count) + ".");
        }
        std::vector<std::string> dummies;
        for (const std::string &dummy : macro->dummies)
          dummies.push_back(fresh.make(dummy));
        const std::vector<Ast> arguments_given(ast.children.begin() + 1, ast.children.end());
        // No macro calls itself, not even through others, so expanding the result ends
        return expand_macros(substitute(macro->body, *macro, arguments_given, dummies, ast.offset), symbols, fresh);
      }
    }
    Ast result{ast.kind, ast.text, {}, ast.offset};
    result.children.reserve(ast.children.size());
    for (const Ast &child : ast.children)
      result.children.push_back(expand_macros(child, symbols, fresh));
    return result;
  }
} // namespace FunKit
