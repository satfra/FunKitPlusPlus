#include "trace/close_diagram.hpp"

#include <algorithm>
#include <ranges>
#include <utility>

#include "exceptions.hpp"

namespace FunKit
{
  namespace
  {
    // A momentum with zeros for names added behind its own
    Momentum extended(Momentum p, std::size_t names)
    {
      p.coefficients.resize(names, Rational(0));
      return p;
    }
  } // namespace

  std::vector<ClosedTerm> close(const InsertedDiagram &diagram, std::span<const TensorSum> tensors,
                                const Propagators &propagators, const Theory &theory, ScalarPool &pool)
  {
    const std::vector<std::string> &names = diagram.routed.space.names;
    std::vector<TensorSum> factors;
    for (const Factor &factor : diagram.factors)
      if (const auto *sum = std::get_if<TensorSum>(&factor))
        factors.push_back(*sum);
      else
        factors.push_back(propagators(std::get<PropagatorRef>(factor), names, pool));

    for (const TensorSum &tensor : tensors) {
      if (tensor.momenta.size() > names.size() ||
          !std::ranges::equal(tensor.momenta, names | std::views::take(tensor.momenta.size())))
        loud_throw("A tensor a diagram is contracted with has other momentum names than the diagram.");
      TensorSum &factor = factors.emplace_back(tensor);
      factor.momenta = names;
      for (TensorTerm &term : factor.terms)
        for (Momentum &p : term.momenta)
          p = extended(std::move(p), names.size());
    }

    std::vector<ClosedTerm> terms = close(factors, theory, pool);
    for (ClosedTerm &term : terms)
      term.coefficient = pool.mul(pool.number(diagram.coefficient), term.coefficient);
    return terms;
  }
} // namespace FunKit
