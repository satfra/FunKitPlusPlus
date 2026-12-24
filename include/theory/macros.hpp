#pragma once

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

#include "expr/ast.hpp"

namespace FunKit
{
  struct Theory;
  class SymbolTable;

  /**
   * @brief Makes index labels for the dummies of macros: base$1, base$2, ...
   *
   * The counter runs over all bases, so every label made by one instance is new. Written labels must not
   * contain '$', which keeps them apart.
   */
  class FreshLabels
  {
  public:
    /// @brief A new label, e.g. "k$3" for "k".
    std::string make(std::string_view base);

  private:
    std::size_t count_ = 0;
  };

  /// @brief A macro as an input gives it.
  struct MacroText {
    std::string lhs;    ///< the left-hand side name[x_, y_, ...], e.g. "pabs[p_]"
    std::string rhs;    ///< the body, any expression, e.g. "Sqrt[sp[p, p]]"
    std::string origin; ///< who defines it, for messages, e.g. "[macros]"
    std::string where;  ///< how messages about it start, e.g. "In rules.toml: "; can be empty
  };

  /**
   * @brief Parse macros and add them to the theory's symbols.
   *
   * The bodies may call each other in any order, but no macro may call itself, not even through others, so expansion
   * always ends. The index labels of a body are found from the slots they sit in (see HeadDefinition): labels that are
   * not parameters become dummies, renamed at each expansion.
   * @param theory the theory whose symbols gain the macros and resolve the other heads of the bodies
   * @param macros all macros of the input; one name can have several, with different numbers of arguments
   * @throws InputError if a macro is malformed, calls itself, an unknown head or a head with a wrong number of
   * arguments, or uses a dummy also as a value, or if its name clashes (SymbolTable::add_macro).
   */
  void define_macros(Theory &theory, const std::vector<MacroText> &macros);

  /**
   * @brief Add the built-in tensors that have a definition, and the built-in macros.
   *
   * The tensors are transProj[p, mu, nu] and transProj[p, q, mu, nu], longProj[p, mu, nu], sigma[mu, nu, i, j], and
   * with a heat bath transProjMagnetic[p, mu, nu] and transProjElectric[p, mu, nu]. Backends such as NumTracer know
   * them, so elaboration keeps them; each form carries its definition (HeadForm::definition) for consumers that do
   * not. The macros are the scalars pabs[p] (the length of p) and symPoint[p1, ..., pn] for n = 2..8 (the
   * symmetric-point momentum), which are expanded. Names and definitions are those of TensorBases, so that exported
   * bases need no renaming. Called by declare_theory_symbols.
   */
  void declare_prelude(Theory &theory);

  /**
   * @brief Replace every macro call in `ast` by its body, with the arguments put in for the parameters and fresh
   * labels for the dummies, until no macro call is left.
   * @throws std::runtime_error if a macro is called with a number of arguments it has no definition for.
   */
  Ast expand_macros(const Ast &ast, const SymbolTable &symbols, FreshLabels &fresh);
} // namespace FunKit
