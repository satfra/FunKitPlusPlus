#ifdef FUNKIT_HAS_NUMTRACER

#include "numtracer_momenta.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <complex>
#include <functional>
#include <limits>
#include <set>
#include <unordered_map>

#include "../expanded_terms.hpp"
#include "../parallel.hpp"
#include "../text.hpp"
#include "exceptions.hpp"
#include "numtracer/codegen/trace_table.hpp"
#include "theory/symbols.hpp"
#include "trace/scalar_value.hpp"

namespace FunKit
{
  using numtracer::Cx;
  using numtracer::DressedPoly;
  using numtracer::Poly;

  double to_double(const Rational &x) { return static_cast<double>(x.num()) / static_cast<double>(x.den()); }

  namespace
  {
    // Without the terms that are round-off, by the same measure as when NumTracer writes the operations of a polynomial
    Poly without_noise(Poly polynomial)
    {
      const double threshold = numtracer::noiseThreshold(polynomial.terms);
      std::erase_if(polynomial.terms, [&](const auto &term) { return numtracer::maxPart(term.second) < threshold; });
      return polynomial;
    }

    // Numbers and what is made of them, such as Sqrt[3] Pi. Function calls are not included.
    bool is_number(ScalarId scalar, const ScalarPool &pool)
    {
      const ScalarNode node = pool.node(scalar);
      if (node.kind == ScalarKind::Symbol) return pool.name(node) == "Pi";
      return node.kind != ScalarKind::Call &&
             std::ranges::all_of(node.args, [&](ScalarId a) { return is_number(a, pool); });
    }

    // The scalar with products of sums multiplied out
    ScalarId expanded(ScalarId scalar, ScalarPool &pool)
    {
      std::vector<ScalarId> terms;
      add_terms(scalar, pool, terms);
      return pool.add(terms);
    }

    // x for x^2, where x is a product of symbols and a number; none for other scalars
    std::optional<ScalarId> root(ScalarId square, ScalarPool &pool)
    {
      const ScalarNode node = pool.node(square);
      if (node.kind != ScalarKind::Mul || node.number < 0) return std::nullopt;
      // The node is a view into the pool, which grows below
      const std::vector<ScalarId> bases(node.args.begin(), node.args.end());
      const std::vector<Rational> exponents(node.weights.begin(), node.weights.end());
      ScalarId result = pool.pow(pool.number(node.number), Rational(1, 2));
      for (std::size_t i = 0; i < bases.size(); ++i) {
        const Rational half = exponents[i] * Rational(1, 2);
        if (!half.is_integer() || pool.node(bases[i]).kind != ScalarKind::Symbol) return std::nullopt;
        result = pool.mul(result, pool.pow(bases[i], half));
      }
      return result;
    }

    // The length of a vector, if it is a product of symbols
    std::optional<ScalarId> length(std::span<const ScalarId> components, ScalarPool &pool)
    {
      std::vector<ScalarId> squares;
      for (const ScalarId component : components)
        squares.push_back(expanded(pool.pow(component, Rational(2)), pool));
      return root(pool.add(squares), pool);
    }

    // The components that make a unit vector with the given one, none if it has not the form for that
    std::vector<ScalarId> other_components(ScalarId symbol, ScalarPool &pool)
    {
      const ScalarNode node = pool.node(symbol);
      if (node.kind == ScalarKind::Call && pool.name(node) == "Sin") return {pool.call("Cos", {node.args[0]})};
      if (node.kind != ScalarKind::Mul || node.args.size() != 1 || node.weights[0] != Rational(1, 2)) return {};
      const ScalarNode sum = pool.node(node.args[0]);
      if (sum.kind != ScalarKind::Add || sum.number != 1) return {};
      std::vector<ScalarId> others;
      for (std::size_t i = 0; i < sum.args.size(); ++i) {
        const ScalarNode square = pool.node(sum.args[i]);
        if (sum.weights[i] != -1 || square.kind != ScalarKind::Mul || square.args.size() != 1 || square.weights[0] != 2)
          return {};
        others.push_back(square.args[0]);
      }
      return others;
    }

    // The components of a momentum that make up its length: all, or those from 1 on. None if there is no length.
    struct Direction {
      std::size_t first;
      ScalarId length;
    };
    std::optional<Direction> direction_of(std::span<const ScalarId> components, ScalarPool &pool)
    {
      for (std::size_t first = 0; first < std::min<std::size_t>(2, components.size()); ++first)
        if (const auto size = length(components.subspan(first), pool)) return Direction{first, *size};
      return std::nullopt;
    }

    // The components of a unit vector that are not 0, sorted for NumTracer, which eliminates the square of the last
    // one: best one that is in no scalar product with a momentum of the frame, other than `own`.
    std::vector<ScalarId> sorted_unit_vector(std::span<const ScalarId> unit_vector, const Direction &direction,
                                             const std::vector<ScalarId> &own, const Frame &frame,
                                             const ScalarPool &pool)
    {
      const auto is_zero = [&](ScalarId x) {
        return pool.node(x).kind == ScalarKind::Number && pool.node(x).number == 0;
      };
      std::vector<ScalarId> in_products, others;
      for (std::size_t i = 0; i < unit_vector.size(); ++i) {
        if (is_zero(unit_vector[i])) continue;
        const std::size_t mu = direction.first + i;
        const bool in_product = std::ranges::any_of(frame.momenta, [&](const Frame::Entry &other) {
          return !is_zero(other.components[mu]) && other.components[mu] != own[mu];
        });
        (in_product ? in_products : others).push_back(unit_vector[i]);
      }
      in_products.insert(in_products.end(), others.begin(), others.end());
      return in_products;
    }

    // A term of a component: a number times a product, and the bases of the powers in the product
    struct Term {
      ScalarId number, product;
      std::vector<ScalarId> bases;
    };
    std::vector<Term> terms_of(ScalarId component, ScalarPool &pool)
    {
      std::vector<ScalarId> terms;
      add_terms(component, pool, terms);
      std::vector<Term> result;
      for (const ScalarId term : terms) {
        if (term == pool.number(0)) continue;
        const ScalarNode node = pool.node(term);
        // The node is a view into the pool, which grows below
        std::vector<ScalarId> factors{term};
        std::vector<Rational> exponents{1};
        Term &parts = result.emplace_back(pool.number(1), pool.number(1));
        if (node.kind == ScalarKind::Mul) {
          factors.assign(node.args.begin(), node.args.end());
          exponents.assign(node.weights.begin(), node.weights.end());
          parts.number = pool.number(node.number);
        }
        for (std::size_t i = 0; i < factors.size(); ++i) {
          const bool in_number = is_number(factors[i], pool);
          ScalarId &part = in_number ? parts.number : parts.product;
          part = pool.mul(part, pool.pow(factors[i], exponents[i]));
          if (!in_number) parts.bases.push_back(factors[i]);
        }
      }
      return result;
    }

    // Whether a scalar is made of numbers and some variables, with no other symbols or functions
    bool depends_only_on(std::span<const ScalarId> variables, ScalarId scalar, const ScalarPool &pool)
    {
      if (std::ranges::find(variables, scalar) != variables.end()) return true;
      const ScalarNode node = pool.node(scalar);
      if (node.kind == ScalarKind::Symbol) return pool.name(node) == "Pi";
      if (node.kind == ScalarKind::Call && !builtin_functions().contains(pool.name(node))) return false;
      return std::ranges::all_of(node.args, [&](ScalarId a) { return depends_only_on(variables, a, pool); });
    }
  } // namespace

  std::vector<std::string> loop_momenta(const Frame &frame, ScalarPool &pool)
  {
    std::vector<ScalarId> variables;
    for (const std::string &name : frame.loop)
      variables.push_back(pool.symbol(name));
    const auto depends = [&](const auto &self, ScalarId scalar) -> bool {
      return std::ranges::find(variables, scalar) != variables.end() ||
             std::ranges::any_of(pool.node(scalar).args, [&](ScalarId argument) { return self(self, argument); });
    };
    std::vector<std::string> result;
    for (const Frame::Entry &entry : frame.momenta)
      if (std::ranges::any_of(entry.components, [&](ScalarId component) { return depends(depends, component); }))
        result.push_back(entry.momentum);
    return result;
  }

  std::optional<Rational> dimension(ScalarId scalar, std::span<const ScalarId> lengths, const ScalarPool &pool)
  {
    const ScalarNode node = pool.node(scalar);
    if (node.kind == ScalarKind::Symbol) return std::ranges::find(lengths, scalar) == lengths.end() ? 0 : 1;
    std::vector<Rational> of_arguments;
    for (const ScalarId argument : node.args) {
      const std::optional<Rational> own = dimension(argument, lengths, pool);
      if (!own) return std::nullopt;
      of_arguments.push_back(*own);
    }
    if (node.kind == ScalarKind::Mul) {
      Rational sum = 0;
      for (std::size_t i = 0; i < of_arguments.size(); ++i)
        sum += node.weights[i] * of_arguments[i];
      return sum;
    }
    // Terms of a sum have the same dimension, and all other functions need numbers
    const Rational expected = node.kind == ScalarKind::Add && node.number.is_zero() ? of_arguments.at(0) : Rational(0);
    if (std::ranges::any_of(of_arguments, [&](const Rational &own) { return own != expected; })) return std::nullopt;
    return expected;
  }

  std::vector<ScalarId> all_lengths(const Frame &frame, ScalarPool &pool)
  {
    std::vector<ScalarId> variables;
    for (const std::string &name : frame.variables())
      variables.push_back(pool.symbol(name));
    if (variables.size() > 16) return {}; // more than any frame has, and too many to try
    for (std::size_t choice = 1; choice < std::size_t(1) << variables.size(); ++choice) {
      std::vector<ScalarId> lengths;
      for (std::size_t i = 0; i < variables.size(); ++i)
        if ((choice >> i & 1) != 0) lengths.push_back(variables[i]);
      const bool fits = std::ranges::all_of(frame.momenta, [&](const Frame::Entry &entry) {
        return std::ranges::all_of(entry.components, [&](ScalarId component) {
          return component == pool.number(0) || dimension(component, lengths, pool) == Rational(1);
        });
      });
      if (fits) return lengths;
    }
    return {};
  }

  std::optional<Lengths> find_lengths(const Frame &frame, const LengthCandidates &candidates, ScalarPool &pool)
  {
    std::vector<ScalarId> integrated, external;
    for (const std::string &name : candidates.integrated)
      integrated.push_back(pool.symbol(name));
    for (const std::string &name : candidates.external)
      external.push_back(pool.symbol(name));

    std::vector<std::vector<ScalarId>> momenta; // the terms of all components of each, without numbers
    for (const Frame::Entry &entry : frame.momenta) {
      std::vector<ScalarId> &products = momenta.emplace_back();
      for (const ScalarId component : entry.components)
        for (const Term &term : terms_of(component, pool))
          products.push_back(term.product);
    }
    // Whether each momentum is one of the lengths times a vector without them, and none of the lengths is superfluous
    const auto fits = [&](const std::vector<ScalarId> &lengths) {
      std::vector<ScalarId> rest = integrated;
      rest.insert(rest.end(), external.begin(), external.end());
      std::erase_if(rest, [&](ScalarId x) { return std::ranges::find(lengths, x) != lengths.end(); });
      std::set<ScalarId> used;
      for (const std::vector<ScalarId> &products : momenta) {
        if (products.empty()) continue;
        const auto length = std::ranges::find_if(lengths, [&](ScalarId x) {
          return std::ranges::all_of(products, [&](ScalarId product) {
            return depends_only_on(rest, pool.mul(product, pool.pow(x, Rational(-1))), pool);
          });
        });
        if (length == lengths.end()) return false;
        used.insert(*length);
      }
      return used.size() == lengths.size();
    };
    for (const ScalarId loop : integrated) {
      for (const ScalarId other : external)
        if (fits({loop, other})) return Lengths{loop, other};
      if (fits({loop})) return Lengths{loop, std::nullopt};
    }
    return std::nullopt;
  }

  Frame with_values(Frame frame, std::span<const std::pair<std::string, Rational>> values, ScalarPool &pool)
  {
    std::unordered_map<ScalarId, ScalarId> replacements;
    for (const auto &[symbol, value] : values)
      replacements.emplace(pool.symbol(symbol), pool.number(value));
    for (Frame::Entry &entry : frame.momenta)
      for (ScalarId &component : entry.components)
        component = substitute(component, replacements, pool);
    return frame;
  }

  ComponentSymbols name_products(Frame &frame, const std::optional<Lengths> &lengths, ScalarPool &pool)
  {
    // The length that stays in front of a product
    const auto length = [&](const Term &term) {
      if (lengths)
        for (const ScalarId x : {lengths->loop, lengths->external.value_or(lengths->loop)})
          if (std::ranges::find(term.bases, x) != term.bases.end()) return x;
      return pool.number(1);
    };
    const auto named = [&](const Term &term) { return pool.mul(term.product, pool.pow(length(term), Rational(-1))); };
    // Products that have bases in common, directly or through others
    struct Group {
      std::set<ScalarId> products, bases;
    };
    std::vector<Group> groups;
    for (const Frame::Entry &entry : frame.momenta)
      for (const ScalarId component : entry.components)
        for (const Term &term : terms_of(component, pool)) {
          Group merged{{named(term)}, {term.bases.begin(), term.bases.end()}};
          std::erase_if(groups, [&](const Group &group) {
            const bool connected =
                std::ranges::any_of(group.bases, [&](ScalarId base) { return merged.bases.contains(base); });
            if (connected) {
              merged.products.insert(group.products.begin(), group.products.end());
              merged.bases.insert(group.bases.begin(), group.bases.end());
            }
            return connected;
          });
          groups.push_back(std::move(merged));
        }

    ComponentSymbols result;
    std::unordered_map<ScalarId, ScalarId> symbols; // of the products
    for (const Group &group : groups) {
      // x and Sqrt[1 - x^2], or Cos[x] and Sin[x], are one variable
      const auto depends_on_others = [&](ScalarId base) {
        for (const ScalarId component : {base, pool.pow(base, Rational(1, 2))}) {
          const std::vector<ScalarId> others = other_components(component, pool);
          if (!others.empty() && std::ranges::all_of(others, [&](ScalarId x) { return group.bases.contains(x); }))
            return true;
        }
        return false;
      };
      const auto variables = std::ranges::count_if(group.bases, std::not_fn(depends_on_others));
      if (std::ssize(group.products) >= variables) continue;
      for (const ScalarId product : group.products) {
        const ScalarId symbol = pool.symbol("C$" + std::to_string(symbols.size() + 1));
        symbols.emplace(product, symbol);
        result.meanings.emplace(symbol, product);
      }
    }
    if (symbols.empty()) return result;
    for (Frame::Entry &entry : frame.momenta)
      for (ScalarId &component : entry.components) {
        std::vector<ScalarId> terms;
        for (const Term &term : terms_of(component, pool)) {
          const auto symbol = symbols.find(named(term));
          terms.push_back(
              pool.mul(term.number, symbol == symbols.end() ? term.product : pool.mul(length(term), symbol->second)));
        }
        component = pool.add(terms);
      }
    return result;
  }

  ComponentSymbols name_directions(Frame &frame, ScalarPool &pool)
  {
    const Frame original = frame;
    const ScalarId zero = pool.number(0), minus_one = pool.number(-1);
    ComponentSymbols result;
    std::map<std::vector<ScalarId>, std::vector<ScalarId>> known; // the symbols of a direction
    for (Frame::Entry &entry : frame.momenta) {
      const std::optional<Direction> found = direction_of(entry.components, pool);
      if (!found) continue;
      const std::vector<ScalarId> own = entry.components;
      const std::span<ScalarId> components = std::span(entry.components).subspan(found->first);

      std::vector<ScalarId> direction, opposite;
      for (const ScalarId component : components) {
        direction.push_back(pool.mul(component, pool.pow(found->length, Rational(-1))));
        opposite.push_back(pool.mul(minus_one, direction.back()));
      }
      const auto is_fixed = [&](ScalarId x) { return x != zero && is_number(x, pool); };
      const auto is_composite = [&](ScalarId x) {
        const ScalarNode node = pool.node(x);
        return node.kind == ScalarKind::Add || (node.kind == ScalarKind::Mul && node.args.size() > 1);
      };
      if (std::ranges::any_of(direction, is_fixed) || std::ranges::none_of(direction, is_composite)) continue;

      // The opposite of a known direction has its symbols too: otherwise nothing would cancel between q and -q
      const bool reversed = known.contains(opposite);
      std::vector<ScalarId> &symbols = known[reversed ? opposite : direction];
      if (symbols.empty()) {
        for (const ScalarId x : direction) {
          symbols.push_back(x == zero ? zero : pool.symbol("U$" + std::to_string(result.meanings.size() + 1)));
          if (x != zero) result.meanings.emplace(symbols.back(), x);
        }
        result.unit_vectors.push_back(sorted_unit_vector(symbols, *found, own, original, pool));
      }
      for (std::size_t i = 0; i < components.size(); ++i)
        components[i] = pool.mul(reversed ? pool.mul(minus_one, found->length) : found->length, symbols[i]);
    }
    return result;
  }

  void add_line(Frame &frame, const LineMomentum &line, const Frame &original, ComponentSymbols &names,
                ScalarPool &pool)
  {
    const ScalarId zero = pool.number(0);
    std::vector<ScalarId> components = original.find(line.loop)->components;
    const std::size_t first = direction_of(components, pool).value_or(Direction{1, zero}).first;
    for (const auto &[momentum, factor] : line.added) {
      const std::vector<ScalarId> &others = original.find(momentum)->components;
      for (std::size_t mu = 0; mu < components.size(); ++mu)
        components[mu] = pool.add({components[mu], pool.mul(pool.number(factor), others[mu])});
    }

    const auto symbol = [&](const std::string &name, ScalarId meaning) {
      const ScalarId result = pool.symbol("K$" + line.loop + name);
      names.meanings.emplace(result, meaning);
      return result;
    };
    std::vector<ScalarId> squares;
    for (std::size_t mu = first; mu < components.size(); ++mu)
      squares.push_back(pool.pow(components[mu], Rational(2)));
    const ScalarId size = pool.pow(pool.add(squares), Rational(1, 2)), length = symbol("", size);
    std::vector<ScalarId> unit_vector;
    for (std::size_t mu = 0; mu < components.size(); ++mu) {
      const ScalarId component = components[mu];
      if (component != zero)
        components[mu] = symbol("$" + std::to_string(mu),
                                mu < first ? component : pool.mul(component, pool.pow(size, Rational(-1))));
      if (mu < first) continue;
      unit_vector.push_back(components[mu]);
      components[mu] = pool.mul(length, components[mu]);
    }

    std::erase_if(frame.momenta, [&](const Frame::Entry &entry) { return entry.momentum == line.loop; });
    names.unit_vectors.push_back(sorted_unit_vector(unit_vector, {first, length}, components, frame, pool));
    frame.momenta.push_back({line.name(), std::move(components)});
  }

  Momenta::Momenta(Frame frame, ComponentSymbols names, bool heat_bath, ScalarPool &pool)
      : frame_(std::move(frame)), names_(std::move(names)), pool_(pool)
  {
    std::vector<std::array<ScalarId, 4>> scalars;
    std::vector<std::array<std::vector<Monomial>, 4>> components;
    for (const Frame::Entry &entry : frame_.momenta) {
      scalars.emplace_back().fill(pool.number(0));
      components.emplace_back();
      for (std::size_t mu = 0; mu < std::min<std::size_t>(4, entry.components.size()); ++mu) {
        scalars.back()[mu] = entry.components[mu];
        components.back()[mu] = monomials(scalars.back()[mu], entry.momentum);
      }
    }
    units_ = unit_vectors();

    const std::size_t n = scalars.size();
    for (const bool spatial : heat_bath ? std::vector{true, false} : std::vector{false})
      for (std::size_t a = 0; a < n; ++a)
        for (std::size_t b = a + 1; b < n; ++b) {
          std::vector<ScalarId> terms;
          for (std::size_t mu = spatial ? 1 : 0; mu < 4; ++mu)
            add_terms(pool.mul(scalars[a][mu], scalars[b][mu]), pool, terms);
          if (auto product = scalar_product(pool.add(terms), frame_.momenta[a].momentum))
            products_.push_back(std::move(*product));
        }
    // Those that depend on most symbols first: the last angle of a loop momentum before the others
    std::ranges::stable_sort(products_, std::greater{}, [](const Product &product) {
      std::size_t most = 0;
      for (const Monomial &term : product.terms)
        most = std::max(most, term.powers.size());
      return most;
    });

    // Each momentum, each with component 0 set to 0, and the unit vector of the heat bath
    std::vector<std::string> symbol_names;
    for (const ScalarId symbol : symbols_)
      symbol_names.push_back(pool.to_text(symbol));
    engine_.emplace(std::move(symbol_names), units_, static_cast<int>(2 * n + 1));
    components_.assign(2 * n + 1, {engine_->zero(), engine_->zero(), engine_->zero(), engine_->zero()});
    for (std::size_t m = 0; m < n; ++m)
      for (std::size_t mu = 0; mu < 4; ++mu) {
        components_[m][mu] = polynomial(components[m][mu]);
        if (mu > 0) components_[n + m][mu] = components_[m][mu];
      }
    components_[2 * n][0] = engine_->constant(1.);
    for (std::size_t v = 0; v < components_.size(); ++v)
      for (std::size_t mu = 0; mu < 4; ++mu)
        engine_->set_component(static_cast<int>(v), static_cast<int>(mu), components_[v][mu]);

    for (Product &product : products_)
      if (product.terms.size() > 1) add_fraction(product);
  }

  numtracer::Momentum Momenta::operator()(const Momentum &p, const std::vector<std::string> &names, bool spatial) const
  {
    numtracer::Momentum result;
    for (std::size_t i = 0; i < names.size(); ++i)
      if (!p.coefficients[i].is_zero())
        result = result + to_double(p.coefficients[i]) * numtracer::Momentum{{{1., position(names[i], spatial)}}};
    return result;
  }

  numtracer::Momentum Momenta::heat_bath() const { return {{{1., static_cast<int>(components_.size()) - 1}}}; }

  Poly Momenta::product(const numtracer::Momentum &p, const numtracer::Momentum &q) const
  {
    Poly result = engine_->zero();
    for (const auto &[a, v] : p.lc)
      for (const auto &[b, w] : q.lc)
        for (std::size_t mu = 0; mu < 4; ++mu)
          result = result + engine_->constant(a * b) * components_[static_cast<std::size_t>(v)][mu] *
                                components_[static_cast<std::size_t>(w)][mu];
    return numtracer::reduce_units(std::move(result), units_);
  }

  void Momenta::check(const std::vector<std::string> &names) const
  {
    for (const std::string &name : names)
      position(name, false);
  }

  std::size_t number_of_terms(const DressedPoly &trace)
  {
    std::size_t result = 0;
    for (const auto &[dressings, polynomial] : trace.terms)
      result += polynomial.terms.size();
    return result;
  }

  std::vector<std::vector<Momenta::Form>> Momenta::forms(std::span<const DressedPoly> traces,
                                                         std::size_t most_terms_in_cosines) const
  {
    const ScalarId one = pool_.number(1);
    // This is the slow part, and it does not use the pool
    std::vector<std::vector<Form>> starts(traces.size());
    std::vector<std::optional<Form>> over_denominators(traces.size());
    parallel_for(std::ssize(traces), 1, traces.size() > 1, [&](std::int64_t i) {
      const auto trace = static_cast<std::size_t>(i);
      const Form given{one, traces[trace], symbols_};
      if (number_of_terms(given.trace) <= most_terms_in_cosines) starts[trace] = with_cosines(given);
      over_denominators[trace] = over_common_denominators(given, engine_->denominators(), units_);
    });
    const auto same_term = [](const auto &a, const auto &b) {
      return a.first == b.first && a.second.re == b.second.re && a.second.im == b.second.im;
    };
    const auto same = [&](const Form &a, const Form &b) {
      return a.factor == b.factor && a.symbols == b.symbols &&
             std::ranges::equal(a.trace.terms, b.trace.terms, [&](const auto &of_a, const auto &of_b) {
               return of_a.first == of_b.first && std::ranges::equal(of_a.second.terms, of_b.second.terms, same_term);
             });
    };
    std::vector<std::vector<Form>> result;
    for (std::size_t t = 0; t < traces.size(); ++t) {
      std::vector<Form> &forms = result.emplace_back();
      const auto add = [&](Form form) {
        if (std::ranges::none_of(forms, [&](const Form &other) { return same(form, other); }))
          forms.push_back(std::move(form));
      };
      add({one, traces[t], symbols_});
      add(std::move(*over_denominators[t]));
      for (const Form &start : starts[t]) {
        add(start);
        for (const auto inverse_lengths : {InverseLengths::None, InverseLengths::InFront, InverseLengths::InTerms})
          add(with_products(start, inverse_lengths));
      }
      for (Form &form : forms) {
        form.factor = without_names(form.factor);
        for (ScalarId &symbol : form.symbols)
          symbol = without_names(symbol);
      }
    }
    return result;
  }
  Momenta::Form Momenta::over_common_denominators(Form form, const std::vector<Poly> &denominators,
                                                  const std::vector<std::vector<int>> &units) const
  {
    std::vector<Poly *> polynomials;
    for (auto &[dressings, polynomial] : form.trace.terms)
      polynomials.push_back(&polynomial);
    parallel_for(std::ssize(polynomials), 1, polynomials.size() > 1, [&](std::int64_t i) {
      Poly &polynomial = *polynomials[static_cast<std::size_t>(i)];
      polynomial = with_common_denominators(std::move(polynomial), denominators, units);
    });
    return form;
  }

  // Puts in the cosines of all sums where that is possible, and also brings the result over common denominators
  std::vector<Momenta::Form> Momenta::with_cosines(Form form) const
  {
    std::vector<Poly> denominators = engine_->denominators(); // in the symbols of the form
    std::vector<std::vector<int>> units = units_;             // of symbols that still have their first meaning
    for (const Product &product : products_) {
      if (product.terms.size() == 1) continue;
      const auto unchanged = [&](std::size_t symbol) { return form.symbols[symbol] == symbols_[symbol]; };
      // The sum must still have its first meaning, and so must the unit vectors that its fraction was reduced with
      const auto usable = [&](std::size_t symbol) {
        return unchanged(symbol) && std::ranges::all_of(units_, [&](const std::vector<int> &unit) {
                 return std::ranges::find(unit, static_cast<int>(symbol)) == unit.end() ||
                        std::ranges::all_of(unit, unchanged);
               });
      };
      if (!std::ranges::all_of(product.terms, [&](const Monomial &term) {
            return std::ranges::all_of(term.powers, [&](const auto &power) { return usable(power.first); });
          }))
        continue;
      std::vector<std::vector<int>> new_units = units;
      std::erase_if(new_units, [&](const std::vector<int> &unit) {
        return std::ranges::find(unit, static_cast<int>(product.eliminated)) != unit.end();
      });
      DressedPoly result = engine_->dzero();
      std::vector<Poly> new_denominators;
      bool possible = true;
      for (const Poly &denominator : denominators) {
        const std::optional<Poly> other = with_cosine(denominator, product, denominators, new_units);
        possible = possible && other.has_value();
        if (possible) new_denominators.push_back(*other);
      }
      if (!possible) continue;
      std::vector<std::pair<const numtracer::DressingMono *, const Poly *>> terms;
      for (const auto &[dressings, polynomial] : form.trace.terms)
        terms.push_back({&dressings, &polynomial});
      std::vector<std::optional<Poly>> others(terms.size());
      std::atomic<bool> all_possible = true;
      parallel_for(std::ssize(terms), 1, terms.size() > 1, [&](std::int64_t i) {
        const auto term = static_cast<std::size_t>(i);
        if (!all_possible) return;
        others[term] = with_cosine(*terms[term].second, product, denominators, new_units);
        if (!others[term]) all_possible = false;
      });
      if (!all_possible) continue;
      for (std::size_t term = 0; term < terms.size(); ++term)
        result.add(*terms[term].first, *others[term]);
      form.trace = std::move(result);
      form.symbols[product.eliminated] = product.cosine;
      denominators = std::move(new_denominators);
      units = std::move(new_units);
    }
    Form other = over_common_denominators(form, denominators, units);
    return {std::move(form), std::move(other)};
  }

  std::vector<Momenta::PowersOfLengths> Momenta::powers_of_lengths(const Poly &polynomial, const Lengths &lengths) const
  {
    const auto position = [&](ScalarId length) {
      return static_cast<int>(std::ranges::find(symbols_, length) - symbols_.begin());
    };
    const numtracer::TableScales scales{position(lengths.loop), lengths.external ? position(*lengths.external) : -1};
    // Terms of different dimension, such as a and l^2 in (a delta[mu, nu] + vec[l, mu] vec[l, nu]) with a number a
    std::map<int, numtracer::PolyScratch> by_dimension;
    for (const auto &term : without_noise(polynomial).terms) {
      const auto &[exponents, inverses] = term.first;
      const int external = scales.external < 0 ? 0 : exponents[scales.external];
      by_dimension[exponents[scales.radial] + external - 2 * static_cast<int>(inverses.size())].push_back(term);
    }

    std::vector<PowersOfLengths> result;
    for (auto &[dimension, terms] : by_dimension) {
      const auto table = numtracer::table_form(numtracer::PolyFactory::from_scratch(engine_->nsym(), std::move(terms)),
                                               engine_->denominators(), scales);
      if (!table) loud_throw("The coefficients of a trace are not real.");
      PowersOfLengths powers{table->D, table->n0, {}, {}};
      double largest = 0;
      for (const Poly &coefficient : table->coeff)
        for (const auto &[monomial, number] : coefficient.terms)
          largest = std::max(largest, std::abs(number.re));
      for (const Poly &coefficient : table->coeff) {
        Poly &reduced = powers.coefficients.emplace_back(numtracer::reduce_units(coefficient, units_));
        std::erase_if(reduced.terms, [&](const auto &term) {
          return std::abs(term.second.re) < numtracer::kNoisePruneRelTol * largest;
        });
      }
      const auto vanishes = [](const Poly &coefficient) { return coefficient.empty(); };
      const auto first = std::ranges::find_if_not(powers.coefficients, vanishes);
      powers.lowest += static_cast<int>(first - powers.coefficients.begin());
      powers.coefficients.erase(powers.coefficients.begin(), first);
      while (!powers.coefficients.empty() && vanishes(powers.coefficients.back()))
        powers.coefficients.pop_back();
      if (powers.coefficients.empty()) continue;
      for (const auto &inverse : table->inv)
        powers.inverses.emplace_back(inverse.atom, inverse.m);
      result.push_back(std::move(powers));
    }
    return result;
  }

  // The position of a momentum in components_
  int Momenta::position(const std::string &name, bool spatial) const
  {
    const Frame::Entry *entry = frame_.find(name);
    if (!entry)
      throw InputError("the frame '" + frame_.name + "' has no momentum '" + name +
                       "' (it has: " + join(frame_.momenta, ", ", &Frame::Entry::momentum) + ").");
    return static_cast<int>(entry - frame_.momenta.data() +
                            (spatial ? static_cast<std::ptrdiff_t>(frame_.momenta.size()) : 0));
  }

  // Adds the symbols it needs
  Momenta::Monomial Momenta::monomial(ScalarId term, const std::string &momentum)
  {
    const ScalarNode node = pool_.node(term);
    // The node is a view into the pool, which grows below
    std::vector<ScalarId> bases(node.args.begin(), node.args.end());
    std::vector<Rational> exponents(node.weights.begin(), node.weights.end());
    Monomial result;
    if (node.kind == ScalarKind::Mul)
      result.coefficient = to_double(node.number);
    else {
      bases = {term};
      exponents = {1};
    }
    for (std::size_t i = 0; i < bases.size(); ++i) {
      const Rational &exponent = exponents[i];
      if (is_number(bases[i], pool_)) {
        const std::complex<double> value = ScalarEvaluator(pool_, {})(pool_.pow(bases[i], exponent));
        if (value.imag() != 0)
          throw InputError("the frame '" + frame_.name + "' has a component of '" + momentum + "' that is not real.");
        result.coefficient *= value.real();
        continue;
      }
      // x^(-3/2) is the third power of the symbol 1/Sqrt[x]
      const ScalarId symbol = pool_.pow(bases[i], Rational(exponent < 0 ? -1 : 1, exponent.den()));
      auto it = std::ranges::find(symbols_, symbol);
      if (it == symbols_.end()) it = symbols_.insert(it, symbol);
      result.powers[static_cast<std::size_t>(it - symbols_.begin())] += static_cast<int>(std::abs(exponent.num()));
    }
    return result;
  }

  std::vector<Momenta::Monomial> Momenta::monomials(ScalarId scalar, const std::string &momentum)
  {
    std::vector<ScalarId> terms;
    add_terms(scalar, pool_, terms);
    std::vector<Monomial> result;
    for (const ScalarId term : terms)
      if (term != pool_.number(0)) result.push_back(monomial(term, momentum));
    return result;
  }

  Poly Momenta::polynomial(const std::vector<Monomial> &terms) const
  {
    Poly result = engine_->zero();
    for (const Monomial &term : terms) {
      std::vector<int> exponents(symbols_.size(), 0);
      for (const auto &[symbol, power] : term.powers)
        exponents[symbol] = power;
      result = result + engine_->mono(exponents, Cx{term.coefficient, 0});
    }
    return result;
  }

  // The groups of symbols whose squares add up to 1: directions; Cos[x] and Sin[x]; x, y, ... and
  // Sqrt[1 - x^2 - y^2 - ...].
  // NumTracer eliminates the square of the last one.
  std::vector<std::vector<int>> Momenta::unit_vectors() const
  {
    std::vector<std::vector<int>> groups;
    for (const std::vector<ScalarId> &vector : names_.unit_vectors) {
      std::vector<int> &group = groups.emplace_back();
      for (const ScalarId symbol : vector)
        group.push_back(static_cast<int>(std::ranges::find(symbols_, symbol) - symbols_.begin()));
    }
    for (const ScalarId symbol : symbols_) {
      std::vector<ScalarId> others = other_components(symbol, pool_);
      std::vector<int> group;
      others.push_back(symbol);
      for (const ScalarId other : others)
        if (const auto it = std::ranges::find(symbols_, other); it != symbols_.end())
          group.push_back(static_cast<int>(it - symbols_.begin()));
      if (others.size() > 1 && group.size() == others.size()) groups.push_back(std::move(group));
    }
    return groups;
  }

  ScalarId Momenta::without_names(ScalarId scalar) const
  {
    return names_.meanings.empty() ? scalar : substitute(scalar, names_.meanings, pool_);
  }

  // Reads a scalar product of two momenta; none if no symbol in it can be eliminated
  std::optional<Momenta::Product> Momenta::scalar_product(ScalarId scalar, const std::string &momentum)
  {
    Product product{scalar, {}, pool_.number(1), monomials(scalar, momentum), 0, true, {}, {}};
    // As it is in the angles, where it can be much shorter
    const auto in_angles = [&](ScalarId sum) {
      const ScalarId result = without_names(sum);
      return result == sum ? sum : expanded(result, pool_);
    };
    product.scalar = in_angles(scalar);
    if (product.terms.empty()) return std::nullopt;
    const auto is_last = [&](std::size_t symbol) {
      return std::ranges::any_of(units_, [&](const auto &unit) { return unit.back() == static_cast<int>(symbol); });
    };
    const auto is_angle = [&](std::size_t symbol) {
      return std::ranges::any_of(
          units_, [&](const auto &unit) { return std::ranges::find(unit, static_cast<int>(symbol)) != unit.end(); });
    };

    if (product.terms.size() == 1) {
      product.lengths = product.terms[0];
      std::optional<std::size_t> cosine;
      for (const auto &[symbol, power] : product.lengths.powers)
        if (power == 1 && is_angle(symbol) && !is_last(symbol)) cosine = symbol;
      if (!cosine) return std::nullopt;
      product.lengths.powers.erase(*cosine);
      product.terms = {Monomial{1, {{*cosine, 1}}}};
      product.eliminated = *cosine;
      product.cosine = symbols_[*cosine];
      return product;
    }

    ScalarId lengths = pool_.number(1);
    for (const auto &[symbol, first] : std::map(product.terms[0].powers)) {
      int power = first;
      for (const Monomial &term : product.terms) {
        const auto it = term.powers.find(symbol);
        power = std::min(power, it == term.powers.end() ? 0 : it->second);
      }
      if (power == 0) continue;
      product.lengths.powers[symbol] = power;
      lengths = pool_.mul(lengths, pool_.pow(symbols_[symbol], Rational(power)));
      for (Monomial &term : product.terms)
        if ((term.powers[symbol] -= power) == 0) term.powers.erase(symbol);
    }
    std::vector<ScalarId> cosine;
    add_terms(scalar, pool_, cosine);
    for (ScalarId &term : cosine)
      term = pool_.mul(term, pool_.pow(lengths, Rational(-1)));
    product.cosine = in_angles(pool_.add(cosine));

    // The last symbol that is only in one term, one with most symbols, and not in the lengths
    const auto number_of_symbols = [](const Monomial &term) { return term.powers.size(); };
    const std::size_t most = number_of_symbols(*std::ranges::max_element(product.terms, {}, number_of_symbols));
    std::optional<std::size_t> eliminated;
    for (const Monomial &term : product.terms) {
      if (eliminated || number_of_symbols(term) < most) continue;
      for (const auto &[symbol, power] : term.powers)
        if (power == 1 && !is_last(symbol) && !product.lengths.powers.contains(symbol) &&
            std::ranges::count_if(product.terms,
                                  [&](const Monomial &other) { return other.powers.contains(symbol); }) == 1)
          eliminated = symbol;
    }
    if (!eliminated) return std::nullopt;
    product.eliminated = *eliminated;
    product.only_angles = std::ranges::all_of(product.terms, [&](const Monomial &term) {
      return std::ranges::all_of(term.powers, [&](const auto &power) { return is_angle(power.first); });
    });
    return product;
  }

  // cosine = a m x + rest, so x = (cosine - rest) m/(a m^2)
  void Momenta::add_fraction(Product &product) const
  {
    std::vector<Monomial> rest = product.terms;
    const auto leading =
        std::ranges::find_if(rest, [&](const Monomial &term) { return term.powers.contains(product.eliminated); });
    Monomial m = *leading;
    rest.erase(leading);
    m.powers.erase(product.eliminated);
    const double a = std::exchange(m.coefficient, 1.);
    const Poly cosine = engine_->var(static_cast<int>(product.eliminated));
    product.numerator = (cosine - polynomial(rest)) * polynomial({m}) * (1 / a);
    product.denominator = numtracer::reduce_units(polynomial({m}) * polynomial({m}), units_);
  }

  // Replaces the eliminated symbol by the cosine; none if a denominator stays, or if the polynomial gets so long that
  // this is to be expected. `units` are the unit vectors without that symbol.
  std::optional<Poly> Momenta::with_cosine(const Poly &polynomial, const Product &product,
                                           std::vector<Poly> denominators,
                                           const std::vector<std::vector<int>> &units) const
  {
    const auto x = static_cast<int>(product.eliminated);
    std::map<int, numtracer::PolyScratch> parts; // by the power of the symbol
    for (auto [monomial, coefficient] : without_noise(polynomial).terms) {
      const int power = monomial.e[x];
      monomial.e[x] = 0;
      parts[power].push_back({std::move(monomial), coefficient});
    }
    if (parts.empty() || parts.rbegin()->first == 0) return polynomial;

    const auto own = static_cast<int>(denominators.size());
    denominators.push_back(product.denominator);
    const auto without_own_denominator = [&](Poly result) -> std::optional<Poly> {
      result = without_noise(numtracer::reduce_units(std::move(result), units));
      result = numtracer::divThroughMonomialAtoms(std::move(result), denominators);
      result = without_noise(numtracer::divThroughPolyAtoms(std::move(result), denominators));
      for (const auto &[monomial, coefficient] : result.terms)
        if (std::ranges::find(monomial.atoms, own) != monomial.atoms.end()) return std::nullopt;
      return result;
    };
    // The highest power of the symbol gives that of the cosine, so its denominators must cancel among themselves. It
    // has few terms, and shows at once that a long trace cannot be written in this way.
    const auto &[highest, its_terms] = *parts.rbegin();
    Poly factor_of_cosine = product.numerator;
    std::erase_if(factor_of_cosine.terms, [&](const auto &term) { return term.first.e[x] == 0; });
    for (auto &[monomial, coefficient] : factor_of_cosine.terms)
      monomial.e[x] = 0;
    factor_of_cosine = factor_of_cosine * engine_->inv_denominator(own);
    Poly of_highest = numtracer::PolyFactory::from_scratch(engine_->nsym(), its_terms);
    for (int power = 0; power < highest; ++power)
      of_highest = numtracer::reduce_units(of_highest * factor_of_cosine, units);
    if (!without_own_denominator(std::move(of_highest))) return std::nullopt;

    const Poly value = product.numerator * engine_->inv_denominator(own);
    // With lengths in the sum, as in omega1 omega2 + L P cos1, denominators often stay, and dividing by them can take
    // minutes. This shows early: the terms multiply by 30 to 100 then, but by less than 5 where the denominators
    // cancel.
    const std::size_t most_products = product.only_angles
                                          ? std::numeric_limits<std::size_t>::max()
                                          : std::max<std::size_t>(100'000, 10 * polynomial.terms.size());
    std::size_t products = 0;
    Poly result = engine_->zero(), power_of_value = engine_->constant(1.);
    int power = 0;
    for (auto &[wanted, part] : parts) {
      for (; power < wanted; ++power)
        power_of_value = numtracer::reduce_units(power_of_value * value, units);
      products += part.size() * power_of_value.terms.size();
      if (products > most_products) return std::nullopt;
      result = result + numtracer::PolyFactory::from_scratch(engine_->nsym(), std::move(part)) * power_of_value;
    }
    return without_own_denominator(std::move(result));
  }

  // Brings the terms over a common denominator if that makes them fewer: l.l - (l.k)^2/k.k with k = p - l has 4 terms,
  // and ((l.l) (p.p) - (l.p)^2)/k.k has 2
  Poly Momenta::with_common_denominators(Poly polynomial, const std::vector<Poly> &denominators,
                                         const std::vector<std::vector<int>> &units) const
  {
    for (int atom = 0; atom < static_cast<int>(denominators.size()); ++atom) {
      const auto power = [&](const auto &monomial) { return std::ranges::count(monomial.atoms, atom); };
      std::map<std::ptrdiff_t, numtracer::PolyScratch> parts; // by the power of the inverse square
      for (const auto &term : polynomial.terms)
        parts[power(term.first)].push_back(term);
      if (parts.size() < 2) continue;
      const Poly one = denominators[static_cast<std::size_t>(atom)] * engine_->inv_denominator(atom);
      Poly result = engine_->zero();
      for (std::ptrdiff_t k = parts.begin()->first; k <= parts.rbegin()->first; ++k) {
        result = result * (k == parts.begin()->first ? engine_->constant(1.) : one);
        if (const auto part = parts.find(k); part != parts.end())
          result = result + numtracer::PolyFactory::from_scratch(engine_->nsym(), std::move(part->second));
      }
      result = without_noise(numtracer::reduce_units(std::move(result), units));
      if (result.terms.size() < polynomial.terms.size()) polynomial = std::move(result);
    }
    return polynomial;
  }

  // Replaces cosines by scalar products and lengths by their squares. If a term lacks the lengths for a scalar product,
  // `inverse_lengths` says what happens.
  Momenta::Form Momenta::with_products(Form form, InverseLengths inverse_lengths) const
  {
    const auto for_each_monomial = [&](const auto &visit) {
      for (auto &[dressings, polynomial] : form.trace.terms)
        for (auto &[monomial, coefficient] : polynomial.terms)
          visit(monomial.e, coefficient);
    };
    const auto change = [](numtracer::MonoExp &exponents, std::size_t symbol, int by) {
      const auto i = static_cast<int>(symbol);
      exponents[i] = static_cast<numtracer::MonoExpT>(exponents[i] + by);
    };
    // The lowest power of each symbol, negative below for inverse lengths
    const auto lowest = [&](std::size_t symbol) {
      int power = std::numeric_limits<int>::max();
      for_each_monomial([&](const numtracer::MonoExp &exponents, const Cx &) {
        power = std::min<int>(power, exponents[static_cast<int>(symbol)]);
      });
      return power;
    };
    for (const Product &product : products_) {
      if (form.symbols[product.eliminated] != product.cosine) continue;
      const auto x = static_cast<int>(product.eliminated);
      bool complete = true;
      for_each_monomial([&](const numtracer::MonoExp &exponents, const Cx &) {
        for (const auto &[symbol, length] : product.lengths.powers)
          complete &= exponents[static_cast<int>(symbol)] >= exponents[x] * length;
      });
      if (!complete && inverse_lengths == InverseLengths::None) continue;
      for_each_monomial([&](numtracer::MonoExp &exponents, Cx &coefficient) {
        for (const auto &[symbol, length] : product.lengths.powers)
          change(exponents, symbol, -exponents[x] * length);
        const double factor = std::pow(product.lengths.coefficient, -exponents[x]);
        coefficient = Cx{coefficient.re * factor, coefficient.im * factor};
      });
      form.symbols[product.eliminated] = product.scalar;
    }
    for (int symbol = 0; symbol < engine_->nsym(); ++symbol) {
      bool even = true;
      for_each_monomial([&](const numtracer::MonoExp &exponents, const Cx &) { even &= exponents[symbol] % 2 == 0; });
      if (!even) continue;
      for_each_monomial([&](numtracer::MonoExp &exponents, Cx &) {
        exponents[symbol] = static_cast<numtracer::MonoExpT>(exponents[symbol] / 2);
      });
      ScalarId &meaning = form.symbols[static_cast<std::size_t>(symbol)];
      meaning = pool_.pow(meaning, Rational(2));
    }
    // Inverse lengths go in front of the trace, or take the place of a symbol that does not occur any more
    std::vector<std::size_t> unused;
    for (std::size_t symbol = 0; symbol < form.symbols.size(); ++symbol) {
      bool occurs = false;
      for_each_monomial(
          [&](const numtracer::MonoExp &exponents, const Cx &) { occurs |= exponents[static_cast<int>(symbol)] != 0; });
      if (!occurs) unused.push_back(symbol);
    }
    for (std::size_t symbol = 0; symbol < form.symbols.size(); ++symbol) {
      const int power = lowest(symbol);
      if (power >= 0) continue;
      if (inverse_lengths == InverseLengths::InTerms && !unused.empty()) {
        const std::size_t inverse = unused.back();
        unused.pop_back();
        form.symbols[inverse] = pool_.pow(form.symbols[symbol], Rational(-1));
        for_each_monomial([&](numtracer::MonoExp &exponents, Cx &) {
          if (const int own = exponents[static_cast<int>(symbol)]; own < 0) {
            change(exponents, inverse, -own);
            change(exponents, symbol, -own);
          }
        });
      } else {
        form.factor = pool_.mul(form.factor, pool_.pow(form.symbols[symbol], Rational(power)));
        for_each_monomial([&](numtracer::MonoExp &exponents, Cx &) { change(exponents, symbol, -power); });
      }
    }
    // The exponents changed, and with them the order of the terms
    for (auto &[dressings, polynomial] : form.trace.terms) {
      numtracer::PolyScratch terms;
      for (auto &term : polynomial.terms)
        terms.push_back(std::move(term));
      polynomial = numtracer::PolyFactory::from_scratch(engine_->nsym(), std::move(terms));
    }
    return form;
  }
} // namespace FunKit

#endif
