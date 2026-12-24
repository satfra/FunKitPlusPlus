#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

#include "funkit.hpp"
#include "theory/bound_basis.hpp"
#include "theory/theory.hpp"

namespace
{
  namespace fs = std::filesystem;

  // One input file per process: ctest runs the test cases in parallel
  FunKit::Setup load(const std::string &toml)
  {
    const auto path = fs::temp_directory_path() / ("funkit_shipped_bases_test_" + std::to_string(getpid()) + ".toml");
    std::ofstream(path) << "equation = [ { name = \"E\", terms = [ ] } ]\n" << toml;
    return std::get<0>(FunKit::parse(path.string()));
  }

  // A theory that meets what the basis needs, with a group of the same name for each formal group: an integer rank
  // where it asks for one, 3 for explicit components otherwise, a symbolic rank else
  std::string theory_for(const FunKit::Basis &basis)
  {
    std::string toml = std::string("[spacetime]\nheat_bath = ") + (basis.heat_bath ? "true" : "false") + "\n";
    for (const FunKit::FormalGroup &group : basis.groups) {
      toml += "[groups." + group.name + "]\nalgebra = \"" + std::string(group.algebra->kind()) + "\"\n";
      if (!group.algebra->has_rank()) continue;
      if (group.rank)
        toml += "N = " + std::to_string(*group.rank) + "\n";
      else if (group.explicit_components)
        toml += "N = 3\n";
      else
        toml += "N = \"N" + group.name + "\"\n";
      if (group.explicit_components) toml += "explicit = true\n";
    }
    return toml;
  }
} // namespace

TEST_CASE("Shipped bases load and bind", "[basis][shipped]")
{
  std::vector<std::string> names;
  for (const auto &entry : fs::directory_iterator(fs::path(FUNKIT_DATA_DIR) / "bases"))
    if (entry.path().extension() == ".toml") names.push_back(entry.path().stem().string());
  std::ranges::sort(names);
  REQUIRE(names.size() >= 25);

  for (const std::string &name : names) {
    INFO(name);
    const FunKit::Basis basis =
        FunKit::read_basis_file((fs::path(FUNKIT_DATA_DIR) / "bases" / (name + ".toml")).string());

    // Binding elaborates every element: heads, label types and counts, the momenta
    const auto setup = load(theory_for(basis));
    const FunKit::Theory &theory = *setup.theory;
    std::vector<FunKit::GroupId> groups;
    for (const FunKit::FormalGroup &group : basis.groups)
      groups.push_back(*theory.find_group(group.name));
    FunKit::ScalarPool pool = theory.pool;
    const auto bound = FunKit::bind_basis(basis, theory, groups, pool);
    REQUIRE(bound.elements.size() == basis.elements.size());
    for (const FunKit::TensorSum &element : bound.elements)
      REQUIRE_FALSE(element.terms.empty());
  }
}
