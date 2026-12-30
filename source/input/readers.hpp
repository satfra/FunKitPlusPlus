#pragma once

// Private header: the public interface is parse.hpp. The readers are in the source file named after the part they read.

#include <filesystem>
#include <initializer_list>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "accessors.hpp"
#include "core.hpp"
#include "emit/diffrg_settings.hpp"
#include "rules/equation.hpp"
#include "theory/basis.hpp"
#include "theory/elaborate.hpp"
#include "trace/form_runner.hpp"

namespace FunKit::input
{
  /// @brief The tree of one TOML or JSON file, its includes not resolved
  json read_tree(const std::string &filename);

  /// @brief An input file and the files it includes
  struct InputFiles {
    /// @brief One of the files
    struct File {
      std::string name; ///< its path, for messages
      json entries;     ///< its own entries, without 'include' and values that another file replaces
    };
    std::vector<File> files;      ///< each file once, after those it includes; the input file is the last one
    json merged = json::object(); ///< the entries of all files as one tree

    /// @brief The names of the files with the entry at this path of keys, e.g. {"spacetime", "dimension"}
    std::vector<std::string> giving(const std::vector<std::string> &path) const;
    /// @brief The start of a message about these top-level entries: "In <file>: ", with every file that gives one of
    /// them; empty if that is only the input file, which the caller of read_input() names.
    std::string where(const std::vector<std::string> &keys) const;
    /// @brief The start of a message about an entry of this file, as above
    std::string where_in(const File &file) const;
  };

  /**
   * @brief Reads an input file and the files it includes, recursively.
   *
   * Each file's includes come first, in the order given, then the file itself; a file that is included again is not
   * read again. In the merged tree, tables merge key by key and lists concatenate; any other value of a file replaces
   * that of the files it includes, also through others. Include paths, and the 'search_paths' of an included file, are
   * relative to the file that gives them.
   * @throws InputError if includes form a cycle, or if two files give the same value and neither includes the other
   */
  InputFiles read_files(const std::string &filename);

  /// @brief A path that the input file `filename` gives relative to itself, as a path from the working directory;
  /// an absolute path stays.
  std::filesystem::path from_file(const std::string &filename, const std::string &path);

  /// @brief The roots searched for the files an input names by name, such as bases (in \<root\>/bases): those of
  /// 'search_paths', relative to the input file's directory, then that directory, then the data directory.
  std::vector<std::filesystem::path> search_roots(const json &data, const std::string &filename);

  /// @brief The first \<root\>/\<directory\>/\<name\>.toml or .json, for a name that the input does not define itself;
  /// `kind` says what is searched, e.g. "basis".
  std::filesystem::path find_file(const std::string &name, const std::string &kind, const std::string &directory,
                                  const std::vector<std::filesystem::path> &roots);

  /// @brief [spacetime]: dimension, heat_bath and dirac = { dimension }
  void read_spacetime(const json &table, Theory &theory);

  /// @brief [groups.\<name\>]: algebra = "\<kind\>", N = \<rank\>. The algebra adds representations and constants.
  void read_groups(const json &table, Theory &theory);

  /// @brief [symbols]: parameters = ["k", ...] and functions = ["ZA[p]", ...], each function with names for its
  /// arguments. Called after declare_theory_symbols, so that clashes with the theory's symbols are caught.
  void read_symbols(const json &table, Theory &theory);

  /// @brief [macros] of all files: "name[x_, y_]" = "body", where a body may use any other macro
  void read_macros(const InputFiles &files, Theory &theory);

  /// @brief Fill commuting_fields/grassmann_fields from the [[fields.*]] tables. Sources are appended after the regular
  /// fields of the same parity, whatever the order of the tables in the file, so that the AnyField expansion never
  /// produces them.
  void read_fields(const json &fields, Setup &setup);

  /// @brief What the indices of every field range over, and its charges, by field index. A pair's charges are declared
  /// for the field; the antifield carries the opposite charges.
  void resolve_fields(const Setup &setup, Theory &theory);

  /// @brief The bases defined in the input, [basis.\<name\>].
  void read_bases(const InputFiles &input, Theory &theory);

  /// @brief Theory::basis_groups from the table [basis_groups]. Needs the groups.
  void read_basis_groups(const json &table, Theory &theory);

  /**
   * @brief The basis that a rule or contraction names: the one defined in the input, or else the one from the first
   * bases/\<name\>.toml or .json in Theory::search_roots, which is added to the theory.
   * @throws InputError if there is none, or if its file is wrong
   */
  const Basis &named_basis(const std::string &name, Theory &theory);

  /// @brief The frames defined in the input, `table` with the entries [frame.\<name\>]. Needs the spacetime and the
  /// symbols.
  void read_frames(const json &table, Theory &theory);

  /// @brief The frame that a kernel names, found as in named_basis(), with files in frames/
  /// @throws InputError if there is none, or if its file is wrong
  const Frame &named_frame(const std::string &name, Theory &theory);

  /**
   * @brief Adds variables of a frame to the symbols that expressions may use. A variable may be a parameter from
   * [symbols] too, such as the temperature: it is the same symbol then.
   * @param names the variables
   * @param extended a copy of the theory, which gets them
   * @param pool the pool of the theory, which gets their symbols
   * @param where the start of error messages
   * @throws InputError if a name is wrong or taken
   */
  void declare_variables(const std::vector<std::string> &names, Theory &extended, ScalarPool &pool,
                         const std::string &where);

  /**
   * @brief A frame with some of its variables replaced.
   * @param frame the frame
   * @param values for each of these variables an expression in the others, in parameters and functions
   * @param theory the theory of the frame; its pool takes the new components
   * @throws InputError if an expression is wrong or uses a variable that is replaced itself
   */
  Frame replace_variables(Frame frame, const std::map<std::string, std::string> &values, Theory &theory);

  /// @brief What several kernels may refer to by name.
  struct SharedKernelInput {
    std::map<std::string, std::string> types;                 ///< [cpp_types]: name -> C++ type
    std::map<std::string, std::vector<KernelArgument>> lists; ///< [argument_lists]
    std::map<std::string, json> settings;                     ///< [diffrg_settings.\<name\>], keys checked
    json defaults = json::object();                           ///< [kernel_defaults], keys checked
  };

  /// @brief The tables [cpp_types], [argument_lists], [diffrg_settings] and [kernel_defaults] of an input
  SharedKernelInput read_shared_kernel_input(const json &data);

  /// @brief Parameters written out: an array of names, { names, type, shared_grid } and { list = "\<name\>" }
  std::vector<KernelArgument> read_arguments(const json &entries, const SharedKernelInput &shared);

  /// @brief The table 'diffrg' of a kernel whose frame and arguments are read. Keys it does not have come from the
  /// settings it refers to, and then from [kernel_defaults]. Checks them against each other.
  DiffrgSettings read_diffrg_settings(const json &table, const KernelSpec &kernel, const SymbolTable &symbols,
                                      const SharedKernelInput &shared);

  /// @brief The [flows] table; 'dir' is relative to the input file `filename`.
  FlowsSpec read_flows(const json &flows, const std::string &filename);

  /**
   * @brief Appends kernels to `kernels`, whose names must all differ. Needs the frames.
   * @param entries [[equation.kernel]] or [[kernel]] entries
   * @param equations the equations, with their contractions
   * @param own the position of the equation that the entries belong to, none for [[kernel]] entries
   * @param theory the theory
   * @param shared what the entries may refer to
   * @param kernels the kernels so far
   */
  void read_kernels(const json &entries, std::span<const EquationSpec> equations, std::optional<PosIdx> own,
                    Theory &theory, const SharedKernelInput &shared, std::vector<KernelSpec> &kernels);

  /// @brief The `expr` of an expr contraction, into ContractSpec::summands. It may use the elements of the equation's
  /// contractions with a basis, which must be read already, e.g. proj[2] for element 2 of the contraction 'proj'.
  void read_expr(const std::string &text, const EquationSpec &equation, ContractSpec &contract, Theory &theory);

  /// @brief The lists of fields given for an object type, e.g. GammaN = [["A", "A"], ["cb", "c"]].
  std::vector<ObjectFields> read_object_fields(const std::string &type, const json &lists, const Setup &setup);

  /// @brief What several equations may refer to by name.
  struct SharedEquationInput {
    /// [truncation.\<name\>]: rules that an equation adds to those of [truncation]
    std::map<std::string, std::vector<ObjectFields>> truncations;
    SharedKernelInput kernels; ///< for their kernels
  };

  /**
   * @brief The `terms` of an equation, into EquationSpec::terms, factors and leg_names. Needs the truncation.
   *
   * They are expressions, e.g. "FDOp[phi[x]] (Wetterich + g/2 GammaN[phi[a], phi[-a]])", or a list of terms, each a
   * list of objects { type, legs }, prefactors { prefactor } and master equations { type } or { type = "DSE", legs }.
   * Master equations are written out.
   * @param value a string, a list of strings, or a list of lists of tables
   * @param setup the setup of the equation (setup_of())
   * @param theory the theory, whose pool takes the prefactors
   * @param equation the equation the terms are added to
   */
  void read_terms(const json &value, const Setup &setup, Theory &theory, EquationSpec &equation);

  /// @brief The superindex of a leg that the input refers to, e.g. in `symmetries`: by its name if the terms of the
  /// equation name their indices, else by its number. `what` names the reference in messages.
  Idx read_leg(const json &value, const EquationSpec &equation, const std::string &what);

  /// @brief A list of symmetries, each { cycles = [[leg, ...], ...] }, optionally with factor = ±1, or
  /// { exchange = [leg, ...] }, finalized; for the legs, see read_leg()
  Symmetries read_symmetries(const json &value, const EquationSpec &equation);

  /// @brief The element of a basis that the input calls `name`: by its number from 1, or by its name if it has one
  PosIdx find_element(const Basis &basis, const std::string &name);

  /// @brief A table formal group -> theory group, as in `groups` of a [[rule]] or [basis_groups]
  std::map<std::string, std::string> read_group_names(const json &value, const std::string &where);

  /// @brief The labels a leg table names for the indices of `field`, e.g. { Lorentz = "mu", colour = "a" }: by index
  /// space, in the field's order, exactly one per index. The name of a group is short for its representation, e.g.
  /// "adj(colour)", if the field has only one. Keys in `other` are not index spaces. `leg` names the leg.
  std::vector<Label> read_leg_labels(const json &table, FieldIdx field, std::initializer_list<std::string_view> other,
                                     const Theory &theory, const std::string &leg, const std::string &where);

  /// @brief The basis of the table [basis.\<name\>] (see Basis), read from the file `origin`.
  Basis read_basis(const std::string &name, const json &table, const std::string &origin);

  /// @brief The [[rule]] entries (see Rule) of one file into theory.rules, their templates into theory.pool. Needs the
  /// fields, the object types and the bases. `file` is the file if the input has several, otherwise empty.
  void read_rules(const json &rules, const std::string &file, const Setup &setup, Theory &theory);

  /// @brief Appends the [[equation]] entries (see EquationSpec) to `equations` and their kernels to `kernels`; their
  /// expressions go into theory.pool. Needs the rules. The names must differ from those that are there already.
  void read_equations(const json &entries, const Setup &setup, const SharedEquationInput &shared, Theory &theory,
                      std::vector<EquationSpec> &equations, std::vector<KernelSpec> &kernels);

  /// @brief The [output] table; 'dir' is relative to the input file `filename`.
  OutputSpec read_output(const json &output, const std::string &filename);

  /// @brief The [form] table, null if there is none; its paths are relative to the input file `filename`.
  FormOptions read_form(const json &form, const std::string &filename);
} // namespace FunKit::input
