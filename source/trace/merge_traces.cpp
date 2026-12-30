#include "trace/merge_traces.hpp"

#include <map>
#include <utility>

#include "term_key.hpp"

namespace FunKit
{
  std::vector<std::vector<ClosedTerm>> merge_traces(std::span<const ClosedTerm> traces,
                                                    std::vector<KernelOutput> &outputs, ScalarPool &pool)
  {
    // Where a trace is used: the output, the coefficient without its number, this number relative to the first use, and
    // whether it is only the real part
    struct Use {
      std::size_t output;
      ScalarId rest;
      Rational ratio;
      bool real_part;
      auto operator<=>(const Use &) const = default;
    };
    std::vector<std::vector<Use>> uses(traces.size());
    std::vector<Rational> numbers(traces.size()); // of the first use
    for (std::size_t o = 0; o < outputs.size(); ++o)
      for (const auto &[coefficient, trace, real_part] : outputs[o].terms) {
        if (coefficient == pool.number(0)) continue;
        const auto [number, rest] = split_number(coefficient, pool);
        if (uses[trace].empty()) numbers[trace] = number;
        uses[trace].push_back({o, rest, number / numbers[trace], real_part});
      }

    std::vector<std::vector<ClosedTerm>> joined;
    std::map<std::vector<Use>, PosIdx> positions;
    for (KernelOutput &output : outputs)
      output.terms.clear();
    for (std::size_t t = 0; t < traces.size(); ++t) {
      if (uses[t].empty()) continue;
      const auto [it, added] = positions.try_emplace(uses[t], static_cast<PosIdx>(joined.size()));
      if (added) {
        joined.emplace_back();
        for (const Use &use : uses[t])
          outputs[use.output].terms.push_back({pool.mul(pool.number(use.ratio), use.rest), it->second, use.real_part});
      }
      joined[it->second].push_back(traces[t]);
      joined[it->second].back().coefficient = pool.number(numbers[t]);
    }
    return joined;
  }
} // namespace FunKit
