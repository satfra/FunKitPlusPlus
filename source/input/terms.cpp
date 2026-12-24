#include <algorithm>
#include <iterator>
#include <map>
#include <optional>
#include <ranges>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "../text.hpp"
#include "../trace/term_key.hpp"
#include "expr/parser.hpp"
#include "master_equations.hpp"
#include "readers.hpp"
#include "term_graph.hpp"
#include "theory/elaborate.hpp"
#include "theory/theory.hpp"

namespace FunKit::input
{
  namespace
  {
    void check_leg_count(const Object &object, const std::string &type)
    {
      const std::size_t legs = object.legs.size();
      std::size_t needed = 0; // 0: any number but none
      switch (object.type) {
      case ObjectType::Propagator:
      case ObjectType::gamma:
      case ObjectType::FMinus:
        needed = 2;
        break;
      case ObjectType::FDOp:
      case ObjectType::Field:
        needed = 1;
        break;
      }
      if (needed == 0 ? legs > 0 : legs == needed) return;
      throw InputError("'" + type + "' needs " +
                       (needed == 0   ? "at least 1 leg"
                        : needed == 1 ? "1 leg"
                                      : "2 legs") +
                       ", got " + std::to_string(legs) + ".");
    }

    // A term as the input writes it: a product of objects and master equations with a prefactor
    struct WrittenTerm {
      struct Factor {
        std::string master; // the name of a master equation; empty for an object
        Object object;      // of a master equation only the legs
      };
      ScalarId prefactor;
      std::vector<Factor> factors;
    };

    // On how many legs of the term each superindex is. Sign factors repeat superindices and do not count.
    std::map<Idx, int> leg_counts(const WrittenTerm &term)
    {
      std::map<Idx, int> counts;
      for (const WrittenTerm::Factor &factor : term.factors)
        if (!factor.master.empty() || !is_sign_factor(factor.object))
          for (const LegT &leg : factor.object.legs)
            ++counts[std::abs(leg.second)];
      return counts;
    }

    // Every superindex must be on one or two legs of a term, and every term must have the same open superindices,
    // which name the external legs of the result. Messages use the names in `equation`.
    void check_open_sidxs(const std::vector<WrittenTerm> &terms, const EquationSpec &equation)
    {
      const bool named = !equation.leg_names.empty();
      std::optional<std::string> first;
      for (std::size_t t = 0; t < terms.size(); ++t) {
        const std::string term = "term " + std::to_string(t + 1);
        std::vector<Idx> open;
        for (const auto &[sidx, legs] : leg_counts(terms[t])) {
          if (legs > 2)
            throw InputError(term + " has the " + equation.describe_leg(sidx) + " on " + std::to_string(legs) +
                             " legs; " + (named ? "an index" : "a superindex") +
                             " must appear once (open) or twice (closed).");
          if (legs == 1) open.push_back(sidx);
        }
        const std::string sidxs =
            open.empty() ? "none" : join(open, ", ", [&](Idx sidx) { return equation.leg_name(sidx); });
        if (!first) first = sidxs;
        if (sidxs == *first) continue;
        const std::string indices = named ? "open indices" : "open superindices";
        throw InputError("All terms of an equation must have the same " + indices + ": " + term + " has the " +
                         indices + " " + sidxs + ", but term 1 has " + *first + ".");
      }
    }

    std::vector<LegT> read_object_legs(const json &object, const Setup &setup)
    {
      std::vector<LegT> legs;
      for (const auto &leg : expect_array(object.at("legs"), "'legs'")) {
        if (!leg.is_array() || leg.size() != 2)
          throw InputError("Each leg must be a [field, index] pair in object " + describe(object) + ".");
        legs.emplace_back(setup.field_to_idx(as_string(leg[0], "A leg's field")),
                          as_sidx(leg[1], "A leg's superindex"));
      }
      return legs;
    }

    std::set<Idx> sidxs_of(const FTerm &term)
    {
      std::set<Idx> sidxs;
      for (const Object &object : term)
        for (const LegT &leg : object.legs)
          sidxs.insert(std::abs(leg.second));
      return sidxs;
    }

    // Gives the closed superindices of the term the smallest numbers that are not used
    void rename_closed_sidxs(FTerm &term, std::set<Idx> used)
    {
      const std::map<Idx, FieldIdx> open = open_sidxs(term);
      std::map<Idx, Idx> renamed;
      Idx unused = 1;
      for (Object &object : term)
        for (LegT &leg : object.legs) {
          const Idx sidx = std::abs(leg.second);
          if (open.contains(sidx)) continue;
          const auto [it, is_new] = renamed.try_emplace(sidx);
          if (is_new) {
            while (used.contains(unused))
              ++unused;
            it->second = unused++;
          }
          leg.second = leg.second < 0 ? -it->second : it->second;
        }
    }

    // An object, or a master equation: a sum of terms whose closed superindices are not those of the input
    struct Factor {
      FEq terms;
      bool is_master = false;
    };

    // The product of the factors. `given` are the superindices of the input, which those of a master equation must not
    // repeat.
    FEq multiplied_out(const Rational &value, const std::vector<Factor> &factors, const std::set<Idx> &given)
    {
      FEq terms(1);
      terms[0].value = value;
      for (const Factor &factor : factors) {
        FEq product;
        for (const FTerm &left : terms)
          for (FTerm right : factor.terms) {
            if (factor.is_master) {
              std::set<Idx> used = sidxs_of(left);
              used.insert(given.begin(), given.end());
              rename_closed_sidxs(right, std::move(used));
            }
            FTerm term = left;
            term.value *= right.value;
            term.insert(term.end(), right.begin(), right.end());
            product.push_back(std::move(term));
          }
        terms = std::move(product);
      }
      return terms;
    }

    // A number, or an expression without momenta
    ScalarId read_prefactor(const json &value, Theory &theory)
    {
      if (!value.is_string() && !value.is_number())
        throw InputError("'prefactor' must be a number or an expression such as \"g^2/2\", got " + describe(value) +
                         ".");
      if (value.is_number()) return theory.pool.number(as_rational(value, "'prefactor'"));
      return prefixed("'prefactor': ",
                      [&] { return Elaborator(theory, {}, theory.pool).scalar(parse_expr(value.get<std::string>())); });
    }

    bool is_factor(const std::string &type, const Setup &setup)
    {
      return is_master_equation(type) || setup.find_type(type).has_value();
    }

    // What the types of a term's factors may be, for messages
    std::string factor_types(const Setup &setup)
    {
      return "an object type (Propagator, GammaN, Field, FDOp, " + join(setup.objects, ", ") +
             ") or a master equation, such as Wetterich or DSE";
    }

    // An object with this type and these legs, or a master equation
    WrittenTerm::Factor make_factor(const std::string &type, const std::vector<LegT> &legs, const Setup &setup)
    {
      WrittenTerm::Factor factor;
      factor.object.legs.assign(legs.begin(), legs.end());
      if (is_master_equation(type)) {
        factor.master = type;
        return factor;
      }
      factor.object.type = setup.type_to_idx(type);
      check_leg_count(factor.object, type);
      return factor;
    }

    // A term written as a list of prefactors { prefactor }, objects { type, legs } and master equations { type }
    WrittenTerm read_object_list(const json &entries, const Setup &setup, Theory &theory)
    {
      WrittenTerm term{theory.pool.number(1), {}};
      for (const auto &object : expect_array(entries, "Each term in 'terms'")) {
        expect_object(object, "Each entry of a term");
        if (object.contains("prefactor")) {
          if (object.contains("type"))
            throw InputError("An entry of a term has either a 'prefactor' or a 'type', not both: " + describe(object) +
                             ".");
          check_keys(object, {"prefactor"}, "a prefactor entry");
          term.prefactor = theory.pool.mul(term.prefactor, read_prefactor(object.at("prefactor"), theory));
          continue;
        }
        if (!object.contains("type")) throw InputError("Missing 'type' in object " + describe(object) + ".");
        const std::string type = as_string(object.at("type"), "An object's 'type'");
        if (!is_factor(type, setup))
          throw InputError("Unknown type '" + type + "': it must be " + factor_types(setup) + ".");
        if (!is_master_equation(type) && !object.contains("legs"))
          throw InputError("Missing 'legs' in object " + describe(object) + ".");
        check_keys(object, {"type", "legs"}, "an object of a term");
        term.factors.push_back(
            make_factor(type, object.contains("legs") ? read_object_legs(object, setup) : std::vector<LegT>{}, setup));
      }
      return term;
    }

    // Reads terms written as expressions, e.g. "1/2 GammaN[phi[a], phi[x]] Field[phi[-a]] + ..."
    class ExpressionReader
    {
    public:
      ExpressionReader(const Setup &setup, Theory &theory) : setup_(setup), theory_(theory) {}

      // Adds the terms of the expression, multiplied out
      void read(const std::string &expression)
      {
        std::ranges::move(terms_of(parse_expr(expression)), std::back_inserter(terms_));
      }

      // The terms read. The indices are numbered in the order they appear, the open ones of the first term from 101 and
      // the others from 1; their names go into the equation.
      std::vector<WrittenTerm> finish(EquationSpec &equation)
      {
        const std::map<Idx, int> counts = leg_counts(terms_.at(0));
        const auto is_open = [&](std::size_t name) {
          const auto count = counts.find(static_cast<Idx>(name + 1));
          return count != counts.end() && count->second == 1;
        };
        std::vector<Idx> numbers(names_.size());
        Idx number = 0;
        for (const bool open : {false, true}) {
          if (open) number = std::max(number, Idx{100});
          for (std::size_t i = 0; i < names_.size(); ++i)
            if (is_open(i) == open) {
              numbers[i] = ++number;
              equation.leg_names[number] = names_[i];
            }
        }
        for (WrittenTerm &term : terms_)
          for (WrittenTerm::Factor &factor : term.factors)
            for (LegT &leg : factor.object.legs) {
              const Idx sidx = numbers[static_cast<std::size_t>(std::abs(leg.second)) - 1];
              leg.second = leg.second < 0 ? -sidx : sidx;
            }
        return std::move(terms_);
      }

    private:
      const Setup &setup_;
      Theory &theory_;
      std::vector<std::string> names_; // of the indices; until finish(), an index is numbered by its position from 1
      std::vector<WrittenTerm> terms_;

      // The name that a node calls or is, empty if there is none
      static std::string name_of(const Ast &node)
      {
        const Ast &head = node.kind == AstKind::Call ? node.children.front() : node;
        return head.kind == AstKind::Symbol ? head.text : "";
      }

      bool contains_factor(const Ast &node) const
      {
        return is_factor(name_of(node), setup_) ||
               std::ranges::any_of(node.children, [&](const Ast &child) { return contains_factor(child); });
      }

      LegT read_leg(const Ast &leg, const Ast &object)
      {
        const bool is_call = leg.kind == AstKind::Call && !name_of(leg).empty() && leg.children.size() == 2;
        const bool lower = is_call && leg.children[1].kind == AstKind::Neg;
        const Ast *index = !is_call ? nullptr : lower ? &leg.children[1].children.front() : &leg.children[1];
        if (!index || index->kind != AstKind::Symbol)
          throw InputError("A leg is written as field[a], or field[-a] for a lower index, got '" + to_text(leg) +
                           "' in '" + to_text(object) + "'.");
        const auto name = std::ranges::find(names_, index->text);
        const auto sidx = static_cast<Idx>(name - names_.begin() + 1);
        if (name == names_.end()) names_.push_back(index->text);
        return {setup_.field_to_idx(name_of(leg)), lower ? -sidx : sidx};
      }

      std::vector<WrittenTerm> terms_of(const Ast &node)
      {
        const std::string name = name_of(node);
        if (is_factor(name, setup_)) {
          std::vector<LegT> legs;
          for (std::size_t i = 1; i < node.children.size(); ++i)
            legs.push_back(read_leg(node.children[i], node));
          return {{theory_.pool.number(1), {make_factor(name, legs, setup_)}}};
        }
        if (node.kind == AstKind::Neg) {
          std::vector<WrittenTerm> terms = terms_of(node.children.front());
          for (WrittenTerm &term : terms)
            term.prefactor = theory_.pool.mul(theory_.pool.number(-1), term.prefactor);
          return terms;
        }
        if (node.kind == AstKind::Times) {
          std::vector<WrittenTerm> product{{theory_.pool.number(1), {}}};
          for (const Ast &child : node.children) {
            const std::vector<WrittenTerm> sum = terms_of(child);
            std::vector<WrittenTerm> next;
            for (const WrittenTerm &left : product)
              for (const WrittenTerm &right : sum) {
                WrittenTerm &term = next.emplace_back(left);
                term.prefactor = theory_.pool.mul(left.prefactor, right.prefactor);
                term.factors.insert(term.factors.end(), right.factors.begin(), right.factors.end());
              }
            product = std::move(next);
          }
          return product;
        }
        if (contains_factor(node)) {
          if (node.kind != AstKind::Plus)
            throw InputError("Objects can only be multiplied and added, not as in '" + to_text(node) + "'.");
          std::vector<WrittenTerm> terms;
          for (const Ast &child : node.children)
            std::ranges::move(terms_of(child), std::back_inserter(terms));
          return terms;
        }
        const SymbolTable &symbols = theory_.symbols;
        if (!name.empty() &&
            !(node.kind == AstKind::Call ? symbols.find_head(name) != nullptr : symbols.find_value(name).has_value()))
          throw InputError("Unknown name '" + name + "': it must be " + factor_types(setup_) +
                           ", or be declared in [symbols].");
        return {{Elaborator(theory_, {}, theory_.pool).scalar(node), {}}};
      }
    };

    std::vector<WrittenTerm> read_written_terms(const json &value, const Setup &setup, Theory &theory,
                                                EquationSpec &equation)
    {
      const json single = value.is_string() ? json::array({value}) : json();
      const json &entries = value.is_string() ? single : expect_array(value, "'terms'");
      const auto expressions = std::ranges::count_if(entries, [](const json &entry) { return entry.is_string(); });
      std::vector<WrittenTerm> terms;
      if (expressions == 0) {
        for (const json &entry : entries)
          terms.push_back(read_object_list(entry, setup, theory));
        return terms;
      }
      if (!std::cmp_equal(expressions, entries.size()))
        throw InputError("'terms' has both expressions and lists of objects; write all terms in one of the two ways.");
      ExpressionReader reader(setup, theory);
      for (const json &entry : entries)
        prefixed("'terms': ", [&] { reader.read(entry.get<std::string>()); });
      return reader.finish(equation);
    }

    // The term with its master equations written out and multiplied out, and its prefactor without the number in it. A
    // term without a master equation stays one term.
    std::pair<FEq, ScalarId> written_out(const WrittenTerm &term, const Setup &setup, Theory &theory)
    {
      std::vector<Factor> factors;
      std::set<Idx> given;
      for (const auto &[master, object] : term.factors) {
        for (const LegT &leg : object.legs)
          given.insert(std::abs(leg.second));
        if (master.empty())
          factors.push_back({.terms = {FTerm{{object}, 1}}});
        else
          factors.push_back(
              {.terms = master_equation(setup, master, {object.legs.begin(), object.legs.end()}), .is_master = true});
      }
      const auto [number, prefactor] = split_number(term.prefactor, theory.pool);
      return {multiplied_out(number, factors, given), prefactor};
    }
  } // namespace

  void read_terms(const json &value, const Setup &setup, Theory &theory, EquationSpec &equation)
  {
    const std::vector<WrittenTerm> written = read_written_terms(value, setup, theory, equation);
    for (const WrittenTerm &term : written) {
      auto [terms, factor] = written_out(term, setup, theory);
      equation.factors.insert(equation.factors.end(), terms.size(), factor);
      std::ranges::move(terms, std::back_inserter(equation.terms));
    }
    check_open_sidxs(written, equation);
    // Only the open superindices keep their names; the others are renamed by the derivation
    if (!written.empty())
      std::erase_if(equation.leg_names, [counts = leg_counts(written[0])](const auto &leg) {
        return !counts.contains(leg.first) || counts.at(leg.first) != 1;
      });
  }

  Idx read_leg(const json &value, const EquationSpec &equation, const std::string &what)
  {
    if (equation.leg_names.empty()) return as_sidx(value, what);
    if (!value.is_string())
      throw InputError(what + " must be the name of an open index of the terms, got " + describe(value) + ".");
    const std::string name = value.get<std::string>();
    const auto leg = std::ranges::find(equation.leg_names, name, &std::pair<const Idx, std::string>::second);
    if (leg == equation.leg_names.end()) throw InputError(what + ": the terms have no open index '" + name + "'.");
    return leg->first;
  }

  Symmetries read_symmetries(const json &value, const EquationSpec &equation)
  {
    Symmetries symmetries;
    for (const auto &entry : expect_array(value, "'symmetries'")) {
      if (!entry.is_object() || entry.contains("cycles") == entry.contains("exchange"))
        throw InputError("Each symmetry must have either 'cycles' or 'exchange', got " + describe(entry) + ".");
      std::set<Idx> seen;
      const auto sidxs = [&](const json &list, const std::string &what) {
        std::vector<Idx> result;
        for (const auto &value : expect_array(list, what)) {
          result.push_back(read_leg(value, equation, "An entry of " + what));
          if (!seen.insert(result.back()).second)
            throw InputError("The " + equation.describe_leg(result.back()) + " appears twice in a symmetry.");
        }
        return result;
      };
      if (entry.contains("exchange")) {
        check_keys(entry, {"exchange"}, "an [[equation.symmetries]] entry with 'exchange'");
        symmetries.add_exchange(sidxs(entry.at("exchange"), "a symmetry's 'exchange'"));
        continue;
      }
      check_keys(entry, {"cycles", "factor"}, "an [[equation.symmetries]] entry with 'cycles'");
      Symmetry sym;
      for (const auto &cycle : expect_array(entry.at("cycles"), "A symmetry's 'cycles'"))
        sym.cycles.push_back(sidxs(cycle, "a symmetry cycle"));
      if (entry.contains("factor")) sym.factor = as_int32(entry.at("factor"), "'factor'");
      symmetries.add(std::move(sym));
    }
    symmetries.finalize();
    return symmetries;
  }
} // namespace FunKit::input
