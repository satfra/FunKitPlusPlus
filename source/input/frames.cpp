#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "../dependency_order.hpp"
#include "expr/parser.hpp"
#include "readers.hpp"
#include "route/routing.hpp"
#include "theory/elaborate.hpp"
#include "theory/theory.hpp"

namespace FunKit::input
{
  namespace
  {
    // Adds the variables of a frame to the symbols its components may use. A variable may be a parameter from [symbols]
    // too, such as the temperature: it is the same symbol then.
    void declare_variables(const Frame &frame, Theory &extended, ScalarPool &pool, const std::string &where)
    {
      const std::vector<std::string> names = frame.variables();
      for (auto it = names.begin(); it != names.end(); ++it) {
        const std::string what = where + "the variable '" + *it + "' ";
        if (!is_symbol_name(*it) || it->find('$') != std::string::npos)
          throw InputError(what + "must be a symbol such as \"cosL\".");
        if (std::find(names.begin(), it, *it) != it) throw InputError(what + "appears twice.");
        if (is_loop_momentum_name(*it)) throw InputError(what + "has the name of a loop momentum.");
        // Tensors may share a name with a variable, as T and T[a, i, j], but functions are arguments of the kernel too
        if (const Head *head = extended.symbols.find_head(*it); head && head->kind == HeadKind::Function)
          throw InputError(what + "is already a function.");
        prefixed(where, [&] { extended.symbols.add_value(*it, pool.symbol(*it), "the variables of the frame"); });
      }
    }

    // Reads the momenta that have a list of components. `frame` has the names of all momenta
    void read_components(const json &momenta, Frame &frame, const Theory &extended, ScalarPool &pool,
                         const std::string &where)
    {
      Elaborator elaborator(extended, {}, pool);
      const ScalarNode dimension = pool.node(extended.spacetime.dimension);
      const Frame::Entry *first = nullptr;
      for (Frame::Entry &entry : frame.momenta) {
        const std::string what = where + "the momentum '" + entry.momentum + "' ";
        const json &given = momenta.at(entry.momentum);
        if (given.is_string()) continue;
        if (!given.is_array())
          throw InputError(what + "must be a list of components, or a sum of other momenta such as \"-p1 - p2\", got " +
                           describe(given) + ".");
        for (const json &component : given) {
          const std::string text = as_string(component, what + "has a component that");
          entry.components.push_back(
              prefixed(what + "has a wrong component: ", [&] { return elaborator.scalar(parse_expr(text)); }));
        }
        const std::string count = std::to_string(entry.components.size());
        if (dimension.kind == ScalarKind::Number &&
            Rational(static_cast<std::int64_t>(entry.components.size())) != dimension.number)
          throw InputError(what + "has " + count + " components, but the spacetime dimension is " +
                           dimension.number.to_string() + ".");
        if (!first) first = &entry;
        if (entry.components.size() != first->components.size())
          throw InputError(what + "has " + count + " components, but '" + first->momentum + "' has " +
                           std::to_string(first->components.size()) + ".");
      }
      if (!first) throw InputError(where + "no momentum has components.");
    }

    // Computes the momenta that are sums of others, such as "-p1 - p2", after read_components()
    void read_sums(const json &momenta, Frame &frame, const std::vector<std::string> &names, Elaborator &elaborator,
                   ScalarPool &pool, const std::string &where)
    {
      std::vector<std::optional<Momentum>> sums(names.size());
      std::vector<std::vector<std::size_t>> uses(names.size());
      std::size_t dimension = 0;
      for (std::size_t i = 0; i < names.size(); ++i) {
        dimension = std::max(dimension, frame.momenta[i].components.size());
        const json &given = momenta.at(names[i]);
        if (!given.is_string()) continue;
        sums[i] = prefixed(where + "the momentum '" + names[i] + "' is wrong: ",
                           [&] { return elaborator.momentum(parse_expr(given.get<std::string>())); });
        for (std::size_t j = 0; j < names.size(); ++j)
          if (!sums[i]->coefficients[j].is_zero()) uses[i].push_back(j);
      }
      for (const std::size_t i : prefixed(where, [&] { return dependency_order(names, uses, "the momenta"); })) {
        if (!sums[i]) continue;
        for (std::size_t component = 0; component < dimension; ++component) {
          std::vector<ScalarId> terms;
          for (const std::size_t j : uses[i])
            terms.push_back(pool.mul(pool.number(sums[i]->coefficients[j]), frame.momenta[j].components[component]));
          frame.momenta[i].components.push_back(pool.add(terms));
        }
      }
    }

    // In vacuum, the momentum of a fermion in the loop is that of a boson: lf1 is l1 unless the frame gives it
    void add_fermionic_loop_momenta(Frame &frame)
    {
      std::vector<Frame::Entry> momenta;
      for (const Frame::Entry &entry : frame.momenta) {
        momenta.push_back(entry);
        if (!is_loop_momentum_name(entry.momentum) || entry.momentum.starts_with("lf")) continue;
        const std::string fermionic = "lf" + entry.momentum.substr(1);
        if (!frame.find(fermionic)) momenta.push_back({fermionic, entry.components});
      }
      frame.momenta = std::move(momenta);
    }

    Frame read_frame(const std::string &name, const json &table, Theory &theory)
    {
      check_file_name(name, "frame name");
      const std::string where = "In [frame." + name + "]: ";
      expect_object(table, "[frame." + name + "]");
      check_keys(table, {"loop", "external", "parameters", "momenta"}, "[frame." + name + "]");
      if (!table.contains("momenta")) throw InputError(where + "a frame needs 'momenta'.");

      Frame frame;
      frame.name = name;
      const auto read_variables = [&](const std::string &key, std::vector<std::string> &variables) {
        if (!table.contains(key)) return;
        for (const json &variable : expect_array(table.at(key), where + "'" + key + "'"))
          variables.push_back(as_string(variable, where + "A variable"));
      };
      read_variables("loop", frame.loop);
      read_variables("external", frame.external);
      read_variables("parameters", frame.parameters);
      const std::vector<std::string> variables = frame.variables();
      Theory extended = theory;
      declare_variables(frame, extended, theory.pool, where);

      const json &momenta = expect_object(table.at("momenta"), where + "'momenta'");
      if (momenta.empty()) throw InputError(where + "'momenta' is empty.");
      std::vector<std::string> names;
      for (const auto &[momentum, given] : momenta.items()) {
        if (std::ranges::find(variables, momentum) != variables.end())
          throw InputError(where + "the momentum '" + momentum + "' is also a variable.");
        names.push_back(momentum);
        frame.momenta.push_back({momentum, {}});
      }
      Elaborator elaborator =
          prefixed(where, [&] { return Elaborator(extended, {names}, theory.pool); }); // checks them
      read_components(momenta, frame, extended, theory.pool, where);
      read_sums(momenta, frame, names, elaborator, theory.pool, where);
      if (!theory.spacetime.heat_bath) add_fermionic_loop_momenta(frame);
      return frame;
    }

    // The frame `name` from the file `filename`, which must define it and nothing else
    Frame read_frame_file(const std::string &name, const std::string &filename, Theory &theory)
    {
      const json file = read_tree(filename);
      if (!file.is_object() || file.size() != 1 || !file.contains("frame") || !file.at("frame").is_object() ||
          file.at("frame").size() != 1 || !file.at("frame").contains(name))
        throw InputError(filename + " must define the frame '" + name + "' and nothing else, as [frame." + name + "].");
      return read_frame(name, file.at("frame").at(name), theory);
    }
  } // namespace

  Frame replace_variables(Frame frame, const std::map<std::string, std::string> &values, Theory &theory)
  {
    for (std::vector<std::string> *variables : {&frame.loop, &frame.external, &frame.parameters})
      std::erase_if(*variables, [&](const std::string &variable) { return values.contains(variable); });
    Theory extended = theory;
    declare_variables(frame, extended, theory.pool, "");
    Elaborator elaborator(extended, {}, theory.pool);
    std::unordered_map<ScalarId, ScalarId> replacements;
    for (const auto &[variable, value] : values)
      prefixed("'" + variable + "' in 'values': ",
               [&] { replacements.emplace(theory.pool.symbol(variable), elaborator.scalar(parse_expr(value))); });
    for (Frame::Entry &entry : frame.momenta)
      for (ScalarId &component : entry.components)
        component = prefixed("With 'values', the momentum '" + entry.momentum + "' has a wrong component: ",
                             [&] { return substitute(component, replacements, theory.pool); });
    return frame;
  }

  void read_frames(const json &table, Theory &theory)
  {
    for (const auto &[name, frame] : expect_object(table, "'frame'").items())
      theory.frames.push_back(read_frame(name, frame, theory));
  }

  const Frame &named_frame(const std::string &name, Theory &theory)
  {
    if (const Frame *known = theory.find_frame(name)) return *known;
    check_file_name(name, "frame name");
    const std::string filename = find_file(name, "frame", "frames", theory.search_roots).string();
    return theory.frames.emplace_back(read_frame_file(name, filename, theory));
  }
} // namespace FunKit::input
