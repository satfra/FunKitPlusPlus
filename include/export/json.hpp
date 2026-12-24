#pragma once

#include "nlohmann/json.hpp"

#include "core.hpp"
#include "rules/equation.hpp"

namespace FunKit
{
  /**
   * @brief A derived equation as JSON, the machine format: the content of to_wl(), with nothing left to parse.
   *
   * The keys are "format" ("funkit-equation"), "version" (1), "equation", "theory" (per group its algebra and rank, per
   * index type used its dimension and, for a group, group and representation), "momenta" (the equation's momenta, then
   * the loop momenta of all diagrams, each with "fermi" and "external"), "scalars", "external_indices" (per open
   * leg its superindex, field, momentum and index labels, and "name" if the input names the legs), "indices" (the types
   * of the equation's index labels), "diagrams" and "contractions".
   *
   * A scalar is its position in "scalars", a list of nodes that holds each node after its parts: "number", "I",
   * "symbol", "call", "add" (a constant and [node, coefficient] pairs), "mul" (a coefficient and [node, exponent]
   * pairs), "pow", and "sp" (a scalar product, head "sp" or "sps", its arguments as momenta). A momentum is its
   * coefficient array over "momenta". A rational is a JSON integer if it is one, else the string "p/q". Positions of
   * basis elements count from 1.
   *
   * Per diagram: "skeleton" (the coefficient and per object its type, fields and per leg its signed superindex,
   * momentum and index labels), "loop_momenta", "indices" (the types of its index labels), "coefficient" (the
   * skeleton's times the signs of matching objects to rules), "factors", one per object: {"tensor": terms} or
   * {"propagator": ...}, and "factor", a scalar that multiplies both coefficients, if the term has a symbolic one. A
   * term is {"coefficient", "factors"}, a factor {"head", "group" (for a group's head), "args"}, an argument {"index"},
   * {"component"} or {"momentum"}. In the "tensor" of an expr contraction, a term may have "elements", a list of
   * {"contraction", "element"}: factors that are what the contraction of this name contracts with for this element of
   * its basis, with its prefactor and the labels of its legs. A contraction with only some of the diagrams has
   * "diagrams", their positions in the list of diagrams from 1. Heads that are not primitives, such as transProj, keep
   * their names.
   * @param setup the setup the equation was derived with
   * @param result the derived equation
   */
  nlohmann::ordered_json to_json(const Setup &setup, const EquationResult &result);
} // namespace FunKit
