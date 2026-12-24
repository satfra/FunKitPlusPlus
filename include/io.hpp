#pragma once

#include "core.hpp"

#include <iostream>

namespace FunKit
{
  struct EquationResult;
  struct Input;

  /// @brief Appends an object as text, e.g. Propagator[{A,A},{a,-b}]: its fields, then its superindices.
  void print(const Setup &setup, const Object &object, std::string &os);
  /// @brief Writes an object as text.
  void print(const Setup &setup, const Object &object, std::ostream &os = std::cout);

  /// @brief Appends a term as text: FTerm[coefficient,object,...].
  void print(const Setup &setup, const FTerm &term, std::string &os);
  /// @brief Writes a term as text.
  void print(const Setup &setup, const FTerm &term, std::ostream &os = std::cout);

  /// @brief Appends an equation as text: FEq[...] with one term per line.
  void print(const Setup &setup, const FEq &feq, std::string &os);
  /// @brief Writes an equation as text, in pieces of at most a few MB.
  void print(const Setup &setup, const FEq &feq, std::ostream &os = std::cout);

  /// @brief Writes a derived equation in superindices, FEq[...], with the symbolic factors of its terms in their
  /// coefficients and its open legs by their names, if they have some.
  void print(const Setup &setup, const EquationResult &result, std::ostream &os = std::cout);

  /// @brief Writes the object types, fields and truncation of a setup.
  void print(const Setup &setup, std::ostream &os = std::cout);

  /// @brief The symmetries, one per line: the permutations as cycles with their factor, then the exchanges. Prints
  /// nothing if there are none.
  void print(const Symmetries &symmetries, std::ostream &os = std::cout);

  /**
   * @brief Writes a derived equation in superindices as JSON, in pieces of at most a few MB: `equation`, laid out as
   * the `terms` of an input, with the name of the input file, the stages that were run and, if the open legs have
   * names, the superindex of each (`legs`). The layout is described in cpplib/README.md.
   * @param input the input the equation comes from
   * @param result the equation
   * @param os where to write it
   */
  void print_json(const Input &input, const EquationResult &result, std::ostream &os = std::cout);
} // namespace FunKit
