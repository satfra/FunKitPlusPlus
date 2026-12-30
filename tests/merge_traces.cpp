#include <catch2/catch_test_macros.hpp>

#include <string>
#include <vector>

#include "explicit_values.hpp"
#include "trace/merge_traces.hpp"

using FunKit::KernelOutput;

namespace
{
  // One output per list of coefficients, of the traces 0, 1, ...; "0" for a trace that is not used, and "Re " in front
  // for the real part of the product. Returns the outputs and traces after merging, e.g. "a #0; b #0 | 1 #0 + 2 #1".
  std::string merged(const std::vector<std::vector<std::string>> &coefficients)
  {
    Fixture f;
    std::vector<ClosedTerm> traces;
    for (const std::string text : {"vec[p, mu]", "vec[l1, mu]", "vec[q, mu]", "vec[p - q, mu]"})
      traces.push_back(f.close({f.sum(text, {"mu"}), f.sum("vec[l1, mu]", {"mu"})}).at(0));
    const auto name = [&](const ClosedTerm &trace) {
      std::size_t t = 0;
      while (std::abs(f.value({trace}) - f.scalar(trace.coefficient) * f.value({traces.at(t)})) > 1e-12)
        ++t;
      return " #" + std::to_string(t);
    };
    std::vector<KernelOutput> outputs;
    std::vector<Complex> before;
    for (const auto &output : coefficients) {
      outputs.push_back({"", {}});
      before.emplace_back();
      for (FunKit::PosIdx t = 0; t < output.size(); ++t)
        if (output[t] != "0") {
          const bool real_part = output[t].starts_with("Re ");
          const FunKit::ScalarId coefficient = f.sum(output[t].substr(real_part ? 3 : 0), {}).terms.at(0).coefficient;
          outputs.back().terms.push_back({coefficient, t, real_part});
          const Complex value = f.scalar(coefficient) * f.value({traces[t]});
          before.back() += real_part ? value.real() : value;
        }
    }
    const auto joined = merge_traces(traces, outputs, f.pool);
    std::string text;
    for (std::size_t o = 0; o < outputs.size(); ++o) {
      Complex after = 0;
      std::string sum;
      for (const auto &[coefficient, trace, real_part] : outputs[o].terms) {
        const Complex value = f.scalar(coefficient) * f.value(joined.at(trace));
        after += real_part ? value.real() : value;
        sum += (sum.empty() ? "" : " + ") + std::string(real_part ? "Re " : "") + f.pool.to_text(coefficient) + " #" +
               std::to_string(trace);
      }
      REQUIRE(std::abs(after - before[o]) < 1e-12);
      text += (o > 0 ? "; " : "") + sum;
    }
    for (std::size_t t = 0; t < joined.size(); ++t) {
      text += " | ";
      for (std::size_t i = 0; i < joined[t].size(); ++i)
        text += (i > 0 ? " + " : "") + f.pool.to_text(joined[t][i].coefficient) + name(joined[t][i]);
    }
    return text;
  }
} // namespace

TEST_CASE("Traces with equal coefficients are merged", "[trace][merge_traces]")
{
  // Numbers may differ
  REQUIRE(merged({{"2 a", "-3 a", "b", "a/2"}}) == "a #0 + b #1 | 2 #0 + -3 #1 + 1/2 #3 | 1 #2");
  REQUIRE(merged({{"a - 2 b", "4 b - 2 a"}}) == "a - 2 b #0 | 1 #0 + -2 #1");
  // The same number in all outputs
  REQUIRE(merged({{"a", "2 a"}, {"3 b", "6 b"}}) == "a #0; 3 b #0 | 1 #0 + 2 #1");
  REQUIRE(merged({{"a", "2 a"}, {"3 b", "5 b"}}) == "a #0 + a #1; 3 b #0 + 5 b/2 #1 | 1 #0 | 2 #1");
  REQUIRE(merged({{"a", "a"}, {"b", "0"}}) == "a #0 + a #1; b #0 | 1 #0 | 1 #1");
  // Real parts of products only with each other
  REQUIRE(merged({{"Re I a", "Re 2 I a", "I a"}}) == "Re I a #0 + I a #1 | 1 #0 + 2 #1 | 1 #2");
  // A trace that is not used
  REQUIRE(merged({{"0", "a", "0", "b"}}) == "a #0 + b #1 | 1 #1 | 1 #3");
  REQUIRE(merged({}) == "");
}
