#include "export/json.hpp"

#include <algorithm>
#include <map>
#include <variant>

#include "exceptions.hpp"
#include "theory/theory.hpp"

namespace FunKit
{
  namespace
  {
    using json = nlohmann::ordered_json;

    json rational(const Rational &value) { return value.is_integer() ? json(value.num()) : json(value.to_string()); }

    // Positions from 0 as positions from 1
    json numbers(const std::vector<PosIdx> &positions)
    {
      json list = json::array();
      for (const PosIdx position : positions)
        list.push_back(position + 1);
      return list;
    }

    json names(const std::vector<Label> &labels)
    {
      json list = json::array();
      for (const Label &label : labels)
        list.push_back(label.name);
      return list;
    }

    // Writes one equation; scalars, momentum names and index types are collected as they are met
    class Writer
    {
    public:
      Writer(const Setup &setup, const EquationResult &result)
          : setup_(setup), theory_(*setup.theory), result_(result), equation_(*result.spec)
      {
        // The equation's momenta, then each loop momentum the first time a diagram uses it
        const ExternalMomenta externals = external_momenta(setup, equation_);
        for (std::size_t i = 0; i < externals.names.size(); ++i)
          momenta_.push_back({{"name", externals.names[i]}, {"fermi", bool(externals.fermi[i])}, {"external", true}});
        names_ = externals.names;
        for (const InsertedDiagram &diagram : result.diagrams) {
          const MomentumSpace &space = diagram.routed.space;
          for (std::size_t i = space.externals; i < space.names.size(); ++i)
            if (std::ranges::find(names_, space.names[i]) == names_.end()) {
              names_.push_back(space.names[i]);
              momenta_.push_back({{"name", space.names[i]}, {"fermi", bool(space.fermi[i])}, {"external", false}});
            }
        }
      }

      json write()
      {
        json external_indices = json::array();
        json indices = json::object();
        for (const EquationLeg &leg : equation_.legs) {
          std::vector<Label> labels;
          for (const LabelId i : leg.indices)
            labels.push_back(equation_.context.labels[i]);
          external_indices.push_back({{"superindex", leg.leg.second},
                                      {"field", setup_.idx_to_field(leg.leg.first)},
                                      {"momentum", momentum(leg.momentum, equation_.context.momenta)},
                                      {"indices", names(labels)}});
          if (equation_.leg_names.contains(leg.leg.second))
            external_indices.back()["name"] = equation_.leg_name(leg.leg.second);
        }
        for (const Label &label : index_labels(equation_))
          note(indices, label);

        json diagrams = json::array();
        for (std::size_t d = 0; d < result_.diagrams.size(); ++d) {
          diagrams.push_back(diagram(result_.diagrams[d]));
          if (const ScalarId factor = result_.factors[d]; result_.pool.node(factor).kind != ScalarKind::Number)
            diagrams.back()["factor"] = scalar(factor);
        }
        json contractions = json::array();
        for (std::size_t c = 0; c < equation_.contracts.size(); ++c)
          contractions.push_back(contraction(equation_.contracts[c], result_.placements[c], result_.selected[c]));
        json theory = this->theory();

        return {{"format", "funkit-equation"},
                {"version", 1},
                {"equation", equation_.name},
                {"theory", std::move(theory)},
                {"momenta", momenta_},
                {"scalars", scalars_},
                {"external_indices", std::move(external_indices)},
                {"indices", std::move(indices)},
                {"diagrams", std::move(diagrams)},
                {"contractions", std::move(contractions)}};
      }

    private:
      const Setup &setup_;
      const Theory &theory_;
      const EquationResult &result_;
      const EquationSpec &equation_;
      std::vector<std::string> names_;     // the momentum names, as in momenta_
      json momenta_ = json::array();       // per name: name, fermi, external
      json scalars_ = json::array();       // the nodes written so far
      std::map<ScalarId, std::size_t> at_; // per node written, its position in scalars_
      std::vector<IndexKey> types_;        // the index types met, in order

      // The position of a scalar of the equation's pool in scalars_, writing it and its parts first
      std::size_t scalar(ScalarId id)
      {
        if (const auto it = at_.find(id); it != at_.end()) return it->second;
        const ScalarPool &pool = result_.pool;
        const ScalarNode node = pool.node(id);
        json written;
        switch (node.kind) {
        case ScalarKind::Number:
          written = {{"kind", "number"}, {"value", rational(node.number)}};
          break;
        case ScalarKind::Imag:
          written = {{"kind", "I"}};
          break;
        case ScalarKind::Symbol:
          written = {{"kind", "symbol"}, {"name", pool.name(node)}};
          break;
        case ScalarKind::Call: {
          const std::string &head = pool.name(node);
          if (std::ranges::find(scalar_product_heads, head) != scalar_product_heads.end()) {
            json arguments = json::array();
            for (const ScalarId argument : node.args)
              arguments.push_back(momentum(momentum_from(pool, argument, names_), names_));
            written = {{"kind", "sp"}, {"head", head}, {"momenta", std::move(arguments)}};
            break;
          }
          json arguments = json::array();
          for (const ScalarId argument : node.args)
            arguments.push_back(scalar(argument));
          written = {{"kind", "call"}, {"head", head}, {"args", std::move(arguments)}};
          break;
        }
        case ScalarKind::Add:
        case ScalarKind::Mul: {
          json parts = json::array();
          for (std::size_t i = 0; i < node.args.size(); ++i)
            parts.push_back({scalar(node.args[i]), rational(node.weights[i])});
          written = node.kind == ScalarKind::Add
                        ? json{{"kind", "add"}, {"constant", rational(node.number)}, {"terms", std::move(parts)}}
                        : json{{"kind", "mul"}, {"coefficient", rational(node.number)}, {"factors", std::move(parts)}};
          break;
        }
        case ScalarKind::Pow:
          written = {{"kind", "pow"}, {"base", scalar(node.args[0])}, {"exponent", scalar(node.args[1])}};
          break;
        }
        scalars_.push_back(std::move(written));
        return at_[id] = scalars_.size() - 1;
      }

      // A momentum over the names `over` as its coefficients over all names
      json momentum(const Momentum &p, const std::vector<std::string> &over) const
      {
        std::vector<Rational> coefficients(names_.size());
        for (std::size_t i = 0; i < p.coefficients.size(); ++i) {
          const auto at = std::ranges::find(names_, over.at(i));
          if (at == names_.end()) loud_throw("The momentum " + over[i] + " is not among the equation's momenta.");
          coefficients[at - names_.begin()] = coefficients[at - names_.begin()] + p.coefficients[i];
        }
        json array = json::array();
        for (const Rational &c : coefficients)
          array.push_back(rational(c));
        return array;
      }

      // Adds a label and its type to a map of indices
      void note(json &indices, const Label &label)
      {
        if (std::ranges::find(types_, label.type) == types_.end()) types_.push_back(label.type);
        if (!indices.contains(label.name)) indices[label.name] = theory_.describe(label.type);
      }

      json tensor(const TensorSum &sum)
      {
        json terms = json::array();
        for (const TensorTerm &term : sum.terms) {
          const auto label = [&](LabelId id) {
            return id < sum.free.size() ? sum.free[id] : term.dummies[id - sum.free.size()];
          };
          json factors = json::array();
          for (const TensorFactor &factor : term.factors) {
            json written = {{"head", factor.head->name}};
            if (const auto group = factor.head->forms[factor.form].group)
              written["group"] = theory_.groups[*group].name;
            json arguments = json::array();
            for (const Argument &argument : factor.arguments)
              if (const auto *id = std::get_if<LabelId>(&argument))
                arguments.push_back({{"index", label(*id).name}});
              else if (const auto *component = std::get_if<Component>(&argument))
                arguments.push_back({{"component", component->value}});
              else
                arguments.push_back(
                    {{"momentum", momentum(term.momenta[std::get<MomentumId>(argument).value], sum.momenta)}});
            written["args"] = std::move(arguments);
            factors.push_back(std::move(written));
          }
          terms.push_back({{"coefficient", scalar(term.coefficient)}, {"factors", std::move(factors)}});
        }
        return terms;
      }

      // {"color": "colour"}: the basis' formal groups and the theory groups they stand for
      json groups(const Basis &basis, const std::vector<GroupId> &bound) const
      {
        json map = json::object();
        for (std::size_t g = 0; g < basis.groups.size(); ++g)
          map[basis.groups[g].name] = theory_.groups[bound[g]].name;
        return map;
      }

      json diagram(const InsertedDiagram &diagram)
      {
        const RoutedTerm &routed = diagram.routed;
        const MomentumSpace &space = routed.space;
        json indices = json::object();
        for (const Label &label : index_labels(diagram))
          note(indices, label);

        json objects = json::array();
        for (std::size_t o = 0; o < routed.term.size(); ++o) {
          const Object &object = routed.term[o];
          json fields = json::array();
          json legs = json::array();
          for (std::size_t l = 0; l < object.legs.size(); ++l) {
            const auto &[field, sidx] = object.legs[l];
            fields.push_back(setup_.idx_to_field(field));
            legs.push_back({{"superindex", sidx},
                            {"momentum", momentum(routed.legs[o][l], space.names)},
                            {"indices", names(diagram.labels.at(std::abs(sidx)))}});
          }
          objects.push_back(
              {{"type", setup_.idx_to_type(object.type)}, {"fields", std::move(fields)}, {"legs", std::move(legs)}});
        }

        json factors = json::array();
        for (const Factor &factor : diagram.factors) {
          if (const auto *sum = std::get_if<TensorSum>(&factor)) {
            factors.push_back({{"tensor", tensor(*sum)}});
            continue;
          }
          const PropagatorRef &ref = std::get<PropagatorRef>(factor);
          const Rule &rule = *ref.rule;
          std::vector<PosIdx> elements;
          json dressings = json::array();
          for (std::size_t t = 0; t < rule.terms.size(); ++t) {
            elements.push_back(rule.terms[t].element);
            dressings.push_back(scalar(ref.dressings[t]));
          }
          // The labels go basis leg by basis leg
          json legs = json::array();
          std::size_t next = 0;
          for (const BasisLeg &leg : rule.basis->legs) {
            legs.push_back(names({ref.labels.begin() + next, ref.labels.begin() + next + leg.indices.size()}));
            next += leg.indices.size();
          }
          factors.push_back({{"propagator",
                              {{"basis", rule.basis->name},
                               {"groups", groups(*rule.basis, rule.groups)},
                               {"elements", numbers(elements)},
                               {"inverse_dressings", std::move(dressings)},
                               {"momentum", momentum(ref.momentum, space.names)},
                               {"legs", std::move(legs)}}}});
        }

        json loops = json::array();
        for (std::size_t i = space.externals; i < space.names.size(); ++i)
          loops.push_back(space.names[i]);
        return {{"skeleton", {{"coefficient", rational(routed.term.value)}, {"objects", std::move(objects)}}},
                {"loop_momenta", std::move(loops)},
                {"indices", std::move(indices)},
                {"coefficient", rational(diagram.coefficient)},
                {"factors", std::move(factors)}};
      }

      json contraction(const ContractSpec &contract, const std::vector<LegBinding> &placement,
                       const std::vector<PosIdx> &selected)
      {
        json written = {{"name", contract.name}};
        if (contract.diagrams) written["diagrams"] = numbers(selected);
        switch (contract.kind) {
        case ContractSpec::Kind::None:
          return written;
        case ContractSpec::Kind::Expr:
          written["tensor"] = json::array();
          for (const ExprSummand &summand : contract.summands) {
            json elements = json::array();
            for (const auto &[contraction, element] : summand.elements)
              elements.push_back({{"contraction", equation_.contracts[contraction].name}, {"element", element + 1}});
            for (json &term : tensor(summand.tensor)) {
              if (!elements.empty()) term["elements"] = elements;
              written["tensor"].push_back(std::move(term));
            }
          }
          break;
        case ContractSpec::Kind::Projector:
        case ContractSpec::Kind::Vertex: {
          const bool projector = contract.kind == ContractSpec::Kind::Projector;
          written[projector ? "projector" : "vertex"] = contract.basis->name;
          written["groups"] = groups(*contract.basis, contract.fit.groups);
          written["elements"] = numbers(contract.elements);
          if (projector)
            written["keep"] = numbers(contract.keep);
          else
            written["gram"] = contract.gram;
          json legs = json::array();
          for (const LegBinding &binding : placement)
            legs.push_back({{"momentum", momentum(binding.momentum, equation_.context.momenta)},
                            {"indices", names(binding.labels)}});
          written["legs"] = std::move(legs);
          break;
        }
        }
        written["prefactor"] = scalar(contract.prefactor);
        return written;
      }

      // The groups, and the index types met: their dimensions and, for a group, group and representation
      json theory()
      {
        json groups = json::object();
        for (const Group &group : theory_.groups) {
          json written = {{"algebra", std::string(group.algebra->kind())}};
          if (group.algebra->has_rank()) written["N"] = scalar(group.rank);
          groups[group.name] = std::move(written);
        }
        json index_types = json::object();
        for (const IndexKey &key : types_) {
          json written = json::object();
          ScalarId dimension = theory_.spacetime.dimension;
          if (key.space == IndexSpace::Dirac) dimension = theory_.spacetime.dirac_dimension;
          if (key.space == IndexSpace::Group) {
            const Group &group = theory_.groups[key.group];
            written["group"] = group.name;
            written["representation"] = group.representations[key.representation].name;
            dimension = group.representations[key.representation].dimension;
          }
          written["dimension"] = scalar(dimension);
          index_types[theory_.describe(key)] = std::move(written);
        }
        return {{"groups", std::move(groups)}, {"index_types", std::move(index_types)}};
      }
    };
  } // namespace

  nlohmann::ordered_json to_json(const Setup &setup, const EquationResult &result)
  {
    return Writer(setup, result).write();
  }
} // namespace FunKit
