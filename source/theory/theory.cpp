#include "theory/theory.hpp"

#include "../text.hpp"
#include "exceptions.hpp"

namespace FunKit
{
  Theory::Theory()
  {
    spacetime.dimension = pool.number(4);
    spacetime.dirac_dimension = spacetime.dimension;
  }

  std::optional<GroupId> Theory::find_group(std::string_view name) const
  {
    for (GroupId id = 0; id < groups.size(); ++id)
      if (groups[id].name == name) return id;
    return std::nullopt;
  }

  const Basis *Theory::find_basis(std::string_view name) const
  {
    for (const Basis &basis : bases)
      if (basis.name == name) return &basis;
    return nullptr;
  }

  const Frame *Theory::find_frame(std::string_view name) const
  {
    for (const Frame &frame : frames)
      if (frame.name == name) return &frame;
    return nullptr;
  }

  std::vector<IndexKey> Theory::index_spaces() const
  {
    std::vector<IndexKey> spaces{{IndexSpace::Lorentz}, {IndexSpace::Dirac}};
    for (GroupId group = 0; group < groups.size(); ++group)
      for (PosIdx r = 0; r < groups[group].representations.size(); ++r)
        spaces.push_back({IndexSpace::Group, group, r});
    return spaces;
  }

  std::string Theory::describe(const IndexKey &key) const
  {
    switch (key.space) {
    case IndexSpace::Lorentz:
      return "Lorentz";
    case IndexSpace::Dirac:
      return "Dirac";
    case IndexSpace::Group:
      break;
    }
    const Group &group = groups.at(key.group);
    return group.representations.at(key.representation).name + "(" + group.name + ")";
  }

  std::string_view Theory::label_base(const IndexKey &key) const
  {
    switch (key.space) {
    case IndexSpace::Lorentz:
      return "mu";
    case IndexSpace::Dirac:
      return "d";
    case IndexSpace::Group:
      break;
    }
    return groups.at(key.group).representations.at(key.representation).name == "adj" ? "a" : "i";
  }

  ScalarId Theory::dimension(const IndexKey &key) const
  {
    switch (key.space) {
    case IndexSpace::Lorentz:
      return spacetime.dimension;
    case IndexSpace::Dirac:
      return spacetime.dirac_dimension;
    case IndexSpace::Group:
      return groups.at(key.group).representations.at(key.representation).dimension;
    }
    loud_throw("Unknown index space.");
  }

  const FieldInfo &Theory::field_info(FieldIdx field) const
  {
    if (field < 0 || std::size_t(field) >= fields.size() || !fields[std::size_t(field)])
      loud_throw("The field index " + std::to_string(field) + " is not a field.");
    return *fields[std::size_t(field)];
  }

  std::span<const IndexKey> Theory::field_index_types(FieldIdx field) const
  {
    const FieldInfo &info = field_info(field);
    if (!info.free_index.empty())
      throw InputError("The field '" + info.name + "' has the index '" + info.free_index +
                       "', which is not an index space. Rules and contractions need one of: " +
                       join(index_spaces(), ", ", [&](const IndexKey &key) { return "\"" + describe(key) + "\""; }) +
                       ".");
    return info.index_types;
  }

  Rational Theory::charge(FieldIdx field, GroupId group) const
  {
    const Group &g = groups.at(group);
    if (!g.algebra->has_charges())
      loud_throw("Group '" + g.name + "' has no charges: its algebra " + std::string(g.algebra->kind()) +
                 " gives fields indices instead.");
    for (const auto &[charged_group, value] : field_info(field).charges)
      if (charged_group == group) return value;
    return 0;
  }
} // namespace FunKit
