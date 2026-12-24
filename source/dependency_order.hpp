#pragma once

// Private header: sorts definitions that may use each other.

#include <algorithm>
#include <cstddef>
#include <string>
#include <vector>

#include "exceptions.hpp"

namespace FunKit
{
  /**
   * @brief The positions of items such that each comes after those it uses, and otherwise in the order given.
   * @param names what to call the items in the error
   * @param uses for each item, the positions of those it uses
   * @param where what holds the items, for the error, e.g. "[macros]"
   * @throws InputError if an item uses itself, also if it does so through others
   */
  inline std::vector<std::size_t> dependency_order(const std::vector<std::string> &names,
                                                   const std::vector<std::vector<std::size_t>> &uses,
                                                   const std::string &where)
  {
    std::vector<std::size_t> order;
    std::vector<bool> done(names.size(), false);
    std::vector<std::size_t> path; // from an item to the current one, each uses the next
    const auto visit = [&](const auto &self, std::size_t item) -> void {
      if (done[item]) return;
      if (auto it = std::ranges::find(path, item); it != path.end()) {
        std::string cycle;
        for (; it != path.end(); ++it)
          cycle += names[*it] + " -> ";
        throw InputError("There is a cycle in " + where + ": " + cycle + names[item] + ".");
      }
      path.push_back(item);
      for (const std::size_t used : uses[item])
        self(self, used);
      path.pop_back();
      done[item] = true;
      order.push_back(item);
    };
    for (std::size_t item = 0; item < names.size(); ++item)
      visit(visit, item);
    return order;
  }
} // namespace FunKit
