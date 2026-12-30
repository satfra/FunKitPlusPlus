#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "rules/equation.hpp"
#include "trace/form_runner.hpp"
#include "trace/traced_kernel.hpp"

namespace FunKit
{
  /**
   * @brief The C++ header of a kernel: a class \<name\>_kernel with the static function kernel().
   *
   * Its arguments are the variables of the frame and KernelSpec::arguments, in this order: numbers as double,
   * functions as anything that can be called with doubles. It returns a double, or a std::array with one entry per
   * output if there are several. If an output has an imaginary part, all are std::complex<double>; there is none in
   * terms with KernelOutput::Term::real_part. Each trace is a function of its own. The header needs only the standard
   * library.
   * @param kernel a kernel from trace_kernel()
   * @param spec what it was traced for, without settings for DiFfRG
   * @param theory the theory of `spec`
   * @param form runs FORM, see express_in_arguments()
   * @throws InputError for the errors of express_in_arguments(), complex_parts() and check_cpp_name(), and if a trace
   * depends on a complex scalar
   */
  std::string write_kernel(TracedKernel kernel, const KernelSpec &spec, const Theory &theory, const FormRunner &form);

  /// @brief The two headers of a kernel for DiFfRG, and what the code that calls it has to know.
  struct DiffrgKernelCode {
    std::string declaration;    ///< kernel.hh: the class, with the bodies of its traces and of kernel() left out
    std::string implementation; ///< kernel_impl.hh: these bodies; it includes kernel.hh
    /// How many numbers precompute() returns, the last arguments of kernel(); without any, there is no precompute()
    std::size_t precomputed = 0;
    std::vector<std::string> outputs = {}; ///< the names of the results, in order
    /// Whether a long trace is computed as TraceResult::matrix_products, and not from a table
    bool long_products = false;
  };

  /**
   * @brief The C++ headers of a kernel that DiFfRG integrates: a class template DiFfRG::\<name\>_kernel\<Regulator\>.
   *
   * Its functions run on the GPU too. The arguments of kernel() are Frame::loop, Frame::external and
   * KernelSpec::arguments, in this order; constant(), which takes the same without the first ones, returns what is
   * added to the integral, KernelOutput::constant. The interpolators are passed as DiFfRG's handles. What depends only
   * on KernelSpec::arguments, e.g. ZA[k], is the same at all points: precompute() returns it for the arguments, and
   * kernel() takes these numbers as further arguments. All computations use DiffrgSettings::number, and the
   * regulator_functions are those of the regulator. With several outputs, the result is a DiFfRG::MultiValue, in their
   * order.
   *
   * DiFfRG calls these functions once for all values of the variables they do not depend on, with `a` the arguments of
   * kernel():
   * - `pre(a)`, if a lookup or a regulator depends only on the first variable of integration (in a heat bath, also on
   *   the last one, the frequency). Then `kernel(a) = post(pre(a), a)`.
   * - `split(P, a)`, in the vacuum, if a lookup does not depend on the last variable of integration. Then
   *   `post(P, a) = post_split(P, split(P, a), a)`.
   *
   * In a heat bath, the last variable is the frequency, unless a spatial component of a momentum depends on it. Then
   * the class has these members where they apply, or else comments that say what prevents them:
   * - `matsubara_rational = true`, if kernel() is a rational function of the frequency, which DiFfRG can sum over with
   *   fewer points. For this, regulators and dressings must depend on spatial momenta only, and no external frequency
   *   may be left in the frame: KernelSpec::values can fix it, e.g. to 0 or -Pi T.
   * - `matsubara_even = true`, if kernel() is even in the frequency, so that DiFfRG computes it only for positive ones.
   *   This holds for bosonic loops with external frequencies 0, if it follows from the parts of the kernel, see
   *   ParityFinder.
   * - `matsubara_finite_extent`, if each term of kernel() has a factor of the regulator that depends on the frequency,
   *   see is_cut_off(). It is true if the regulator has the member `cuts_off = true`, as those of DiFfRG do. DiFfRG
   *   then leaves out frequencies above the cutoff.
   * - `matsubara_split`, if that holds for a part of kernel() only, and for the same regulators. This part is
   *   `kernel_finite_extent(a)`, the rest `kernel_tail(a)`, which DiFfRG sums over with more points. Traces that both
   *   parts would need are in the rest.
   *
   * If the last variable besides the frequency is an azimuthal angle phi, i.e. if a momentum contains Cos[phi], the
   * class also has `phi_even = true` if kernel() is the same for phi and 2 Pi - phi, or a comment that says what
   * prevents it. DiFfRG then computes it only for phi from 0 to Pi.
   *
   * If traces have a table (TracedKernel::tables), the class also has what DiFfRG needs to keep one: tab() writes the
   * coefficients, in double, and kernel_tab(), post_tab(), ... are the functions above with these traces taken from
   * them.
   * @param kernel a kernel from trace_kernel()
   * @param spec what it was traced for, with settings for DiFfRG
   * @param theory the theory of `spec`
   * @param form runs FORM, see express_in_arguments()
   * @throws InputError for the errors of write_kernel(), and if an output is complex
   */
  DiffrgKernelCode write_diffrg_kernel(TracedKernel kernel, const KernelSpec &spec, const Theory &theory,
                                       const FormRunner &form);
} // namespace FunKit
