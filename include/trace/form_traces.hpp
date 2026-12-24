#pragma once

#include <span>
#include <vector>

#include "trace/closed_term.hpp"
#include "trace/form_runner.hpp"
#include "trace/traced_kernel.hpp"

namespace FunKit
{
  struct Theory;

  /**
   * @brief Computes the Lorentz and Dirac traces of a kernel with FORM.
   *
   * Appends the value of each term's `lorentz_dirac` to TracedKernel::traces, in their order, and the scalars these use
   * to TracedKernel::inputs, each once. The inputs are
   * - scalar products of the single momenta and their inverses; those of sums of momenta are written out, except in a
   *   denominator. With a heat bath also sps and the frequencies, written vec[p, 0];
   * - functions, symbols and all other scalars in front of the tensors, unexpanded, see NamedScalars.
   *
   * There is one FORM program per trace. Squares of momenta are cancelled against their inverses, and the result is
   * optimised for few operations by FORM.
   *
   * The Dirac matrices are Hermitian, gamma[mu] gamma[nu] + gamma[nu] gamma[mu] = 2 delta[mu, nu], and
   * tr(gamma5 gamma[mu] gamma[nu] gamma[rho] gamma[sig]) = 4 eps[mu, nu, rho, sig]. The charge conjugation C fulfils
   * C^T = C^-1 = -C, C gamma[mu]^T C^-1 = -gamma[mu] and C gamma5^T C^-1 = gamma5.
   * @param terms the products, e.g. TraceTable::traces(). Their ClosedTerm::coefficient is not included; they must not
   * have group tensors
   * @param theory the theory they belong to
   * @param form runs FORM
   * @param kernel takes the results; TracedKernel::scalars is the pool of the terms
   * @throws InputError if a trace needs something FORM cannot do or that is no function of scalar products:
   * - gamma5 or C outside four dimensions, or for spinors with other than four components,
   * - spinors in an odd dimension d with 2^((d-1)/2) components, where d gamma matrices have a trace,
   * - C in only some terms of a sum, or an odd number of them in a trace,
   * - eps contracted with linearly independent momenta only
   * @throws std::runtime_error for the errors of FormRunner::run
   */
  void trace_with_form(std::span<const ClosedTerm> terms, const Theory &theory, const FormRunner &form,
                       TracedKernel &kernel);

  /**
   * @brief The values of the same traces as scalars, with exact numbers, for objects that are computed with further,
   * such as a Gram matrix.
   *
   * They are polynomials in what trace_with_form() has as inputs, multiplied out.
   * @param terms the products, as for trace_with_form(); their ClosedTerm::coefficient is not included
   * @param theory the theory they belong to
   * @param form runs FORM
   * @param pool the pool of the terms, which takes the results
   * @return one value per term
   * @throws InputError for the errors of trace_with_form()
   * @throws std::runtime_error for the errors of FormRunner::run, and if a number does not fit a Rational
   */
  std::vector<ScalarId> trace_exactly(std::span<const ClosedTerm> terms, const Theory &theory, const FormRunner &form,
                                      ScalarPool &pool);
} // namespace FunKit
