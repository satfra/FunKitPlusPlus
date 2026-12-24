#pragma once

#include <optional>
#include <set>
#include <vector>

#include "core.hpp"
#include "emit/diffrg_settings.hpp"
#include "rules/equation.hpp"
#include "theory/basis.hpp"
#include "trace/form_runner.hpp"

namespace FunKit
{
  /**
   * @brief Read an input file (.toml or .json) with exactly one [[equation]] into a setup and that equation.
   *
   * The options and the symmetries, legs and contractions of the equation are dropped; read_input() keeps them. A
   * truncation of the equation's own becomes that of the setup.
   * @throws std::runtime_error as read_input(), and if there are several equations.
   */
  std::tuple<Setup, FEq> parse(const std::string &filename);

  /// @brief An input file as read: a setup, options, the equations to derive with it, and where to write the results.
  struct Input {
    std::string file; ///< name of the input file, as given
    Options options;  ///< how to run the derivations
    Setup setup;      ///< the theory, fields, truncation and rules
    /// The object types whose allowed fields [truncation], or a table in it, takes from the rules
    std::set<KeyT> truncation_from_rules;
    std::vector<EquationSpec> equations; ///< the [[equation]] entries, in the order of the file; at least one
    std::vector<KernelSpec> kernels;     ///< the kernels of each equation, then the [[kernel]] entries
    std::optional<OutputSpec> output;    ///< [output]; without it, equations without contractions are printed
    FormOptions form;                    ///< [form]: how to run FORM, for the kernels
    std::optional<FlowsSpec> flows; ///< [flows]: the DiFfRG library to write; there if a kernel has DiFfRG settings
  };

  /**
   * @brief Read an input file (.toml or .json). The layout is described in cpplib/README.md.
   *
   * Unknown keys are rejected at every level.
   * @throws std::runtime_error if the file cannot be read or does not follow the layout.
   */
  Input read_input(const std::string &filename);

  /**
   * @brief Read a basis file, \<Name\>.toml or .json in any directory, which must define the basis \<Name\> and nothing
   * else.
   *
   * The elements are parsed, not elaborated: that needs a theory to bind the basis to.
   * @throws std::runtime_error if the file cannot be read or does not define exactly that basis.
   */
  Basis read_basis_file(const std::string &filename);
} // namespace FunKit
