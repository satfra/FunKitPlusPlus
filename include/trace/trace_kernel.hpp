#pragma once

#include <map>

#include "rules/equation.hpp"
#include "trace/form_runner.hpp"
#include "trace/traced_kernel.hpp"

namespace FunKit
{
  /**
   * @brief Computes the contractions of derived equations for a kernel, up to the values of its dressings and momenta.
   *
   * The outputs are, for each of KernelSpec::contracts in their order,
   * - projector: per element i of ContractSpec::elements the equation's coefficient of that element, "<contract>[i]";
   * - vertex: per element i the contraction with its vertex, "<contract>[i]"; with ContractSpec::gram then the entries
   *   of the Gram matrix, row by row, "<contract>.gram[i, j]";
   * - expr: the contraction, "<contract>".
   *
   * Elements count from 1. With several equations, "<equation>." is in front of these names. The results include
   * ContractSpec::prefactor, but not ContractSpec::sign. With KernelSpec::outputs, the outputs are these formulas
   * instead. The symbols in KernelSpec::values are replaced by their numbers.
   *
   * With the backend FORM, the scalars are in the momenta of the diagrams; the frame's components are not put in. With
   * NumTracer they are partly in the variables of the frame, so the results hold only for its momenta. The Gram
   * matrices and propagators come from FORM for both.
   * @param setup the setup the equations were derived with
   * @param results at least KernelSpec::equations(), derived, by their position in Input::equations
   * @param kernel the kernel
   * @param form runs FORM
   * @throws InputError if the frame lacks a loop momentum, the kept elements of a projector are linearly dependent at
   * the momenta of the frame, this library was built without the backend, or for the errors of close(), Propagators,
   * projector_coefficients(), group_factors() and trace_with_form(), or numtracer_group_factors() and
   * trace_with_numtracer()
   */
  TracedKernel trace_kernel(const Setup &setup, const std::map<PosIdx, EquationResult> &results,
                            const KernelSpec &kernel, const FormRunner &form);
} // namespace FunKit
