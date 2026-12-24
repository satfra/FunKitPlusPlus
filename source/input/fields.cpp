#include <string>
#include <utility>
#include <vector>

#include "../text.hpp"
#include "readers.hpp"
#include "theory/theory.hpp"

namespace FunKit::input
{
  namespace
  {
    Statistics read_statistics(const json &value, const std::string &what)
    {
      const std::string name = as_string(value, what);
      if (name == "Bose") return Statistics::Bose;
      if (name == "Fermi") return Statistics::Fermi;
      throw InputError(what + " must be \"Bose\" or \"Fermi\", got \"" + name + "\".");
    }

    // One field declaration: exactly one of `name` (an unpaired field) or `pair = [antifield, field]`,
    // plus optional `indices` (shared by both partners) and `statistics`.
    std::pair<Field, Field> read_field_entry(const json &entry, const std::string &table, bool source)
    {
      const std::string where = "an entry of [[fields." + table + "]]";
      expect_object(entry, "Each entry of [[fields." + table + "]]");
      check_keys(entry, {"name", "pair", "indices", "statistics", "charges"}, where);
      if (entry.contains("name") == entry.contains("pair"))
        throw InputError("Each entry of [[fields." + table + "]] needs exactly one of 'name' or 'pair', got " +
                         describe(entry) + ".");
      if (source && entry.contains("pair"))
        throw InputError("Source fields are never paired, but [[fields." + table + "]] has " + describe(entry) + ".");

      Field first, second;
      if (entry.contains("name"))
        first.name = as_string(entry.at("name"), "'name' in " + where);
      else {
        const json &pair = expect_array(entry.at("pair"), "'pair' in " + where);
        if (pair.size() != 2)
          throw InputError("'pair' in " + where + " must list two fields, got " + describe(pair) + ".");
        first.name = as_string(pair[0], "The antifield in 'pair'");
        second.name = as_string(pair[1], "The field in 'pair'");
      }
      if (entry.contains("indices"))
        for (const auto &index : expect_array(entry.at("indices"), "'indices' of field '" + first.name + "'"))
          first.indices.push_back(as_string(index, "An index name of field '" + first.name + "'"));
      if (entry.contains("statistics"))
        first.statistics = read_statistics(entry.at("statistics"), "'statistics' of field '" + first.name + "'");
      if (entry.contains("charges")) {
        // Charges belong to the field, the second partner of a pair; a real (unpaired) field has none
        Field &owner = second.name.empty() ? first : second;
        for (const auto &[group, value] :
             expect_object(entry.at("charges"), "'charges' of field '" + owner.name + "'").items()) {
          if (second.name.empty())
            throw InputError("Field '" + first.name + "' is unpaired, so it cannot carry the charge of '" + group +
                             "'. Declare it as a pair.");
          owner.charges.emplace_back(group,
                                     as_rational(value, "The charge of '" + group + "' of field '" + owner.name + "'"));
        }
      }
      if (!second.name.empty()) {
        second.indices = first.indices;
        second.statistics = first.statistics;
      }
      return {first, second};
    }

    // The charges of a field pair or unpaired field, as declared for the field (the second partner of a pair)
    std::vector<std::pair<GroupId, Rational>> resolve_charges(const Field &field, const Theory &theory)
    {
      std::vector<std::pair<GroupId, Rational>> charges;
      for (const auto &[group_name, value] : field.charges) {
        const auto group = theory.find_group(group_name);
        if (!group)
          throw InputError("Field '" + field.name + "' has a charge of the unknown group '" + group_name + "'.");
        const Algebra &algebra = *theory.groups[*group].algebra;
        if (!algebra.has_charges())
          throw InputError("Field '" + field.name + "' has a charge of '" + group_name + "', whose algebra " +
                           std::string(algebra.kind()) + " has no charges.");
        charges.emplace_back(*group, value);
      }
      return charges;
    }
  } // namespace

  void read_fields(const json &fields, Setup &setup)
  {
    expect_object(fields, "'fields'");
    check_keys(fields, {"commuting", "grassmann", "commuting_source", "grassmann_source"}, "[fields]");
    const auto read = [&](const char *table, bool source, std::vector<std::pair<Field, Field>> &out) {
      if (!fields.contains(table)) return Idx(0);
      const json &list = expect_array(fields.at(table), std::string("[[fields.") + table + "]]");
      for (const auto &entry : list)
        out.push_back(read_field_entry(entry, table, source));
      return Idx(list.size());
    };
    read("commuting", false, setup.commuting_fields);
    read("grassmann", false, setup.grassmann_fields);
    setup.commuting_source_count = read("commuting_source", true, setup.commuting_fields);
    setup.grassmann_source_count = read("grassmann_source", true, setup.grassmann_fields);
    setup.finalize_fields();
  }

  void resolve_fields(const Setup &setup, Theory &theory)
  {
    const std::vector<IndexKey> spaces = theory.index_spaces();
    theory.fields.assign(2 * (setup.commuting_fields.size() + setup.grassmann_fields.size()), std::nullopt);
    for (const auto *fields : {&setup.commuting_fields, &setup.grassmann_fields})
      for (const auto &[first, second] : *fields) {
        const bool paired = !second.name.empty();
        FieldInfo info;
        for (const std::string &index : first.indices) {
          const auto space =
              std::ranges::find_if(spaces, [&](const IndexKey &key) { return theory.describe(key) == index; });
          if (space != spaces.end())
            info.index_types.push_back(*space);
          else if (info.free_index.empty())
            info.free_index = index;
        }
        info.charges = resolve_charges(paired ? second : first, theory);
        if (paired) {
          info.name = second.name;
          theory.fields[std::size_t(setup.field_to_idx(second.name))] = info;
          for (auto &charge : info.charges)
            charge.second = -charge.second;
        }
        info.name = first.name;
        theory.fields[std::size_t(setup.field_to_idx(first.name))] = std::move(info);
      }
  }
} // namespace FunKit::input
