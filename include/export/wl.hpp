#pragma once

#include <string>

#include "core.hpp"
#include "rules/equation.hpp"

namespace FunKit
{
  /**
   * @brief A derived equation as Wolfram Language text: one association that Get reads, untraced.
   *
   * Its keys are "Equation", "ExternalIndices" (per open leg of the equation, by its superindex or its name as a
   * string, {momentum, {index labels}}),
   * "Diagrams" and "Contractions". Per diagram: "Skeleton", the routed term with every leg {momentum, {index labels}}
   * as FunKit's FRoute writes it; "LoopMomenta"; "Coefficient", the skeleton's coefficient times the signs of matching
   * its objects to rules, both with the term's symbolic factor; "Factors", one per object of the skeleton, a tensor
   * expression or a PropagatorRef. The diagram is Coefficient * Times @@ Factors. Per contraction its kind and data,
   * and for a basis "Legs", per basis leg {momentum, {index labels in the basis' order}}. In the "Tensor" of an expr
   * contraction, ContractionElement["\<name\>", k] is what the contraction of this name contracts with for element k of
   * its basis, with its prefactor and the labels of its legs. A contraction with only some of the diagrams has
   * "Diagrams", their positions in the list of diagrams from 1. Heads, scalars and labels are written as cpplib writes
   * them.
   * @param setup the setup the equation was derived with
   * @param result the derived equation
   * @throws std::runtime_error if a name the user chose (a field, object, group, function, tensor, parameter,
   * momentum or index label) is a Wolfram built-in, which the text would read back as
   */
  std::string to_wl(const Setup &setup, const EquationResult &result);
} // namespace FunKit
