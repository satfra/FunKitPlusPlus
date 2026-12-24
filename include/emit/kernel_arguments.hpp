#pragma once

#include "rules/equation.hpp"
#include "trace/form_runner.hpp"
#include "trace/traced_kernel.hpp"

namespace FunKit
{
  /**
   * @brief Writes all scalars of a kernel in the kernel's arguments: the variables of its frame and
   * KernelSpec::arguments.
   *
   * The scalar products and frequencies of the momenta are computed from the frame's components, e.g. sp[l1, l1] = L^2
   * for l1 = (L cosL, L Sqrt[1 - cosL^2], 0, 0). They are written as fractions in lowest terms where this is shorter:
   * then no large terms cancel each other, which would cost digits in kernels with `float`. KernelSpec::values are put
   * in, also into the components. Outputs lose the terms that vanish.
   * @param kernel a kernel from trace_kernel()
   * @param spec what it was traced for
   * @param theory the theory of `spec`
   * @param form runs FORM, which reduces the fractions
   * @throws InputError if the scalars contain a symbol or function that is no argument of the kernel, naming all of
   * them; if the frame lacks a momentum; or if a denominator is 0 at the momenta of the frame
   */
  void express_in_arguments(TracedKernel &kernel, const KernelSpec &spec, const Theory &theory, const FormRunner &form);
} // namespace FunKit
