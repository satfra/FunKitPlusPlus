#pragma once

#include <map>
#include <span>
#include <string>
#include <vector>

#include "expr/scalar.hpp"
#include "trace/closed_term.hpp"
#include "trace/traced_kernel.hpp"

namespace FunKit
{
  /**
   * @brief The traces of a kernel, each once.
   *
   * Two products are the same trace if they agree up to a number and
   * - the names of the indices, the order of the factors, and the order of the terms and tensors in them,
   * - the direction in which a spinor loop is run through. With the charge conjugation C, for which
   *   C gamma[mu]^T C^-1 = -gamma[mu], tr(gamma[mu] slash[p] gamma[nu] slash[q]) = tr(slash[q] gamma[nu] slash[p]
   *   gamma[mu]). So the two directions of a quark loop are one trace. Loops with C itself are not turned around.
   *
   * The momenta must agree as they are, by name; the loop momentum is not shifted.
   */
  class TraceTable
  {
  public:
    /**
     * @brief Writes a sum of closed terms in terms of the traces, adding those that are new.
     * @param terms the terms, without group tensors (see combine()) and after simplify()
     * @param pool the pool of the coefficients
     * @return the coefficient of each trace, without those that are 0
     */
    std::vector<KernelOutput::Term> add(std::span<const ClosedTerm> terms, ScalarPool &pool);

    /// @brief The traces, as terms with coefficient 1, by KernelOutput::Term::trace.
    const std::vector<ClosedTerm> &traces() const { return traces_; }

  private:
    std::vector<ClosedTerm> traces_;
    /// By a text that equal traces share: the positions in traces_
    std::map<std::string, std::vector<PosIdx>> by_shape_;
  };
} // namespace FunKit
