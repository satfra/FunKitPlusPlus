#pragma once

#include <vector>

#include "expr/scalar.hpp"
#include "trace/closed_term.hpp"

namespace FunKit
{
  struct Theory;

  /**
   * @brief Shortens closed terms before a trace, without multiplying out any sum.
   *
   * - Projectors on a line are merged: two of transProj, longProj, transProjMagnetic, transProjElectric with the same
   *   momentum, contracted with each other, become one or 0, e.g. transProj[p, mu, x] transProj[-p, x, nu] =
   *   transProj[p, mu, nu]. So propagator, regulator and propagator become one projector, and a projector is absorbed
   *   by a vertex that has one on the same leg in each of its terms.
   * - A projector that a vertex has on an index is dropped if a neighbouring factor has the same one on that index in
   *   each of its terms, since P P = P.
   * - Factors a + b slash[p] on a spinor line with the same p are multiplied, since slash[p] slash[p] = sp[p, p]:
   *   propagator, regulator and propagator become one such factor.
   * - A Lorentz delta is contracted if it is a factor of its own or has a dummy index.
   * - Terms of a sum that are equal are added up. They are compared up to the order of the tensors, the names of
   *   dummies, the symmetry of delta and of the projectors, and factors and signs of momenta: vec[-p, mu] is
   *   -vec[p, mu], and a projector does not depend on them.
   * - Terms that only differ in one vector are combined: vec[p, mu] - vec[q, mu] is vec[p - q, mu]; also in vecs, slash
   *   and slashs.
   * - A vector contracted with a transverse, magnetic or electric projector of momentum k is shortened by a multiple of
   *   k, on which the projector vanishes: transProj[p + q, mu, nu] vec[p - q, nu] becomes
   *   -2 transProj[p + q, mu, nu] vec[q, nu].
   * - Scalar factors that all terms of a sum have, such as the dressing of a vertex with one tensor, are moved to
   *   ClosedTerm::coefficient, out of the trace.
   *
   * Sums are only joined where no term becomes several. Call it before name_scalars(), which would hide that
   * coefficients add up.
   * @param terms the terms; those that are found to be 0 are removed
   * @param theory the theory they belong to
   * @param pool the pool their coefficients live in
   */
  void simplify(std::vector<ClosedTerm> &terms, const Theory &theory, ScalarPool &pool);
} // namespace FunKit
