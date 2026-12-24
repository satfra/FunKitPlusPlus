#pragma once

#include <string>
#include <vector>

#include "core.hpp"

namespace FunKit
{
  /// @brief Whether this is the name of a master equation: Wetterich, GeneralizedFlow, RGInvGeneralizedFlow or DSE.
  bool is_master_equation(const std::string &name);

  /**
   * @brief A master equation written out as a sum of terms, without derivative operators.
   *
   * With G the Propagator, Γ the GammaN, Ṙ = Rdot, φ̇ = Phidot, and the superindices a, b, c summed over:
   * - Wetterich: ½ G^{ab} Ṙ_{ab}
   * - RGInvGeneralizedFlow: -φ̇^a Γ_a + ½ G^{ab} Ṙ_{ab}
   * - GeneralizedFlow: -φ̇^a Γ_a + ½ G^{ab} Ṙ_{ab} + G^{ab} φ̇_b^c R_{ac}
   * - DSE: the Dyson-Schwinger equation of a field φ^a, δS/δφ^a with φ^b -> φ^b + G^{bc} δ/δφ^c for every field that is
   *   not a source. The classical action S has the vertices S has in the truncation.
   *
   * @param setup the fields, the object types and, for DSE, the truncation
   * @param name the master equation
   * @param legs none; for DSE the field and the superindex a, positive as for a derivative operator
   * @return the terms. Their only open superindex is that of `legs`; the closed ones are arbitrary.
   * @throws InputError if the legs are wrong, or the truncation has no vertices of S with the field
   */
  FEq master_equation(const Setup &setup, const std::string &name, const std::vector<LegT> &legs);
} // namespace FunKit
