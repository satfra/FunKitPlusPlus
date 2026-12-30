#pragma once

#include <functional>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "core.hpp"
#include "emit/diffrg_settings.hpp"
#include "expr/scalar.hpp"
#include "route/routing.hpp"
#include "rules/insert.hpp"
#include "tensor/momentum.hpp"
#include "tensor/tensor_sum.hpp"
#include "theory/basis.hpp"
#include "theory/bound_basis.hpp"
#include "theory/elaborate.hpp"
#include "theory/frame.hpp"

namespace FunKit
{
  /**
   * @brief One open leg of an equation, named explicitly: an entry of its `legs`.
   *
   * The names belong to the equation's EquationSpec::context: the routing gives this leg this momentum, contractions
   * and prefactors are written in these names.
   */
  struct EquationLeg {
    LegT leg;          ///< the field and the superindex it carries in the equation
    Momentum momentum; ///< over EquationSpec::context momenta; those of all legs add up to zero
    /// Per index of the field, in the field's order: the position of its label in EquationSpec::context labels
    std::vector<LabelId> indices;
  };

  /// @brief An element of a contraction with a basis, e.g. proj[2].
  struct ContractElement {
    PosIdx contraction; ///< the position in EquationSpec::contracts
    PosIdx element;     ///< the position in Basis::elements, one of ContractSpec::elements

    /// @brief By contraction, then by element.
    friend auto operator<=>(const ContractElement &, const ContractElement &) = default;
  };

  /// @brief A summand of an expr contraction: a tensor times elements of other contractions, e.g. proj[2] delta[a, b].
  struct ExprSummand {
    /// The elements, ascending. Each stands for the tensor that its contraction contracts the equation with,
    /// ContractSpec::prefactor included, and has the labels of its contraction's legs.
    std::vector<ContractElement> elements;
    TensorSum tensor; ///< the other factors; its free labels are the EquationSpec::context labels of the other legs
  };

  /// @brief Things a diagram can have: objects with given fields, and channels.
  struct DiagramFeatures {
    std::vector<ObjectFields> objects; ///< in any order of the fields
    /// Superindices of open legs: the diagram is in this channel if cutting at most two lines separates exactly these
    /// legs from the other open ones
    std::vector<std::vector<Idx>> channels;

    /// @brief Whether there are none.
    bool empty() const { return objects.empty() && channels.empty(); }
  };

  /// @brief A selection of diagrams: the `diagrams` of an [[equation.contract]] entry.
  struct DiagramSelection {
    DiagramFeatures containing; ///< a diagram has at least one of these; if empty, this is no condition
    DiagramFeatures without;    ///< a diagram has none of these
  };

  /// @brief Whether a selection takes a term, whose legs must not be AnyField.
  bool selects(const DiagramSelection &selection, const FTerm &term);

  /**
   * @brief One way to contract an equation: an [[equation.contract]] entry of the input.
   *
   * The contraction is a plain sum over the equation's open indices, so it needs no reordering sign. A basis is placed
   * on the equation's legs by position, as TBGetProjector: basis leg r takes the momentum and indices of the open leg
   * `legs[r]`, whose field must fit it (`fit`). Which vertex leg each basis leg meets is `vertex_legs`. If it leaves
   * some of the equation's legs open, its elements are only good for an expr contraction.
   */
  struct ContractSpec {
    /// @brief What the equation is contracted with.
    enum class Kind {
      Projector, ///< the projector onto a basis element: the dual basis of the kept elements under the inner product
      Vertex,    ///< the vertex of a basis element, as TensorBases' TBGetVertex
      Expr,      ///< a tensor given as an expression
      None       ///< nothing: the equation with its indices open
    };

    std::string name;       ///< unique within the equation
    Kind kind = Kind::None; ///< what the equation is contracted with

    const Basis *basis = nullptr; ///< Projector, Vertex: the basis
    /// Projector, Vertex: per basis leg, the position in EquationSpec::legs of the open leg it is placed on
    std::vector<PosIdx> legs;
    BasisFit fit;                 ///< Projector, Vertex: how the basis fits the fields of the open legs it is placed on
    std::vector<PosIdx> elements; ///< Projector, Vertex: the elements to contract with, ascending, from 0
    std::vector<PosIdx> keep;     ///< Projector: the elements the dual basis is taken in, ascending, from 0
    /// Vertex: whether the Gram matrix of `elements` is wanted too. Its entry G_kj is the vertex of element k
    /// contracted with that of element j, each leg with the leg of its field's partner, so that for the dressings c_j
    /// the contraction with vertex k gives sum_j G_kj c_j.
    bool gram = false;
    /**
     * Projector, Vertex: per vertex leg, in the basis' leg order, the position in EquationSpec::legs of the open leg
     * it stands for.
     *
     * Basis leg r meets the vertex leg of its field's partner, the k-th occurrence of a field the k-th occurrence of
     * its partner; that vertex leg stands for the open leg r is placed on.
     */
    std::vector<PosIdx> vertex_legs;
    /// Projector, Vertex: -1 if the contraction gives minus the equation for the dressings, else 1: the sign of the
    /// Grassmann legs in `vertex_legs` against EquationSpec::derivative_order. A vertex has its legs in the basis'
    /// order, the result is the correlation function in derivative order. 1 if legs are left open.
    int sign = 1;

    /// Expr: the tensor, a sum in the equation's names, with one summand for each choice of elements that occurs
    std::vector<ExprSummand> summands;

    /// A factor in the equation's momenta, in Theory::pool; 1 if none was given. None: always 1.
    ScalarId prefactor = 0;

    std::optional<DiagramSelection> diagrams; ///< the contraction is only with these diagrams; none for all of them
  };

  /// @brief What does the traces of a kernel.
  enum class TraceBackend {
    Form,     ///< FORM, symbolically
    NumTracer ///< the NumTracer library
  };

  /// @brief A contraction of one of the equations of a run.
  struct ContractRef {
    PosIdx equation;    ///< the position in Input::equations
    PosIdx contraction; ///< the position in EquationSpec::contracts

    /// @brief Equal if both positions are.
    friend bool operator==(const ContractRef &, const ContractRef &) = default;
  };

  /// @brief A result of a kernel that the input gives as a formula: one of the `outputs` of a kernel.
  struct OutputFormula {
    /// @brief A contraction times a factor.
    struct Term {
      ScalarId factor;         ///< in the external momenta, the variables of the frame, parameters and functions
      ContractRef contraction; ///< the contraction
      PosIdx element = 0;      ///< with a basis, one of its ContractSpec::elements
      bool real_part = false;  ///< whether it is only the real part of this product; then the factor may be complex
    };
    std::string name;                 ///< unique in the kernel
    std::vector<Term> integrand;      ///< the terms with a contraction, which are integrated over the loop momentum
    std::optional<ScalarId> constant; ///< the sum of the others, which is added to the integral; none for 0
  };

  /**
   * @brief A C++ function that computes contractions: an [[equation.kernel]] entry of the input, for contractions of
   * this equation, or a [[kernel]] entry, for those of any equations.
   *
   * Its arguments are the frame's variables, then `arguments`.
   */
  struct KernelSpec {
    std::string name;                   ///< unique within the run; the name of the function's file
    std::vector<ContractRef> contracts; ///< the contractions; at least one
    TraceBackend backend;               ///< what does the traces
    /// Has the components of all external momenta of its equations. The variables that the input gives a value are
    /// replaced. With `diffrg`, the external variables that are in `arguments` are parameters of the frame.
    Frame frame;
    /// Symbols of the theory that are replaced by numbers, such as a rank
    std::vector<std::pair<std::string, Rational>> values;
    /// The parameters and functions from [symbols], symbolic ranks and dimensions that are arguments; the kernel need
    /// not use all of them. With `diffrg`, also the frame's parameters.
    std::vector<KernelArgument> arguments;
    std::optional<DiffrgSettings> diffrg; ///< how DiFfRG integrates the kernel; none for a plain function
    /// The results, with scalars in Theory::pool. If empty, each element of each contraction is one.
    std::vector<OutputFormula> outputs = {};

    /// @brief The equations it has contractions of, as positions in Input::equations, in the order of `contracts`.
    std::vector<PosIdx> equations() const;
    /// @brief Whether a result needs this element of one of `contracts`.
    bool needs(const ContractRef &contraction, PosIdx element) const;
  };

  /**
   * @brief One equation of a run: an [[equation]] entry of the input.
   *
   * With contractions, each open superindex of the equation (those of the FDOps and any other left open) is named in
   * `legs`, and the result is a list of diagrams with momenta and rules. Without, `legs` and what follows it are empty,
   * and the result stays in superindices.
   */
  struct EquationSpec {
    std::string name;                     ///< unique within the run; the name of its output files
    std::optional<Truncation> truncation; ///< if the equation adds rules to Setup::truncation: all rules it has then
    FEq terms;                            ///< with their FDOps
    std::vector<ScalarId> factors;        ///< per term, its prefactor without the number in it, in Theory::pool
    std::map<Idx, std::string> leg_names; ///< the names of the open superindices, empty if the input numbers them
    Symmetries symmetries;                ///< permutations every contraction is covariant under; finalized
    std::vector<EquationLeg> legs;        ///< the open legs, in the order given
    /// The open legs (positions in `legs`) in the order they appear in the equation's first term: the FDOps'
    /// superindices in derivative order, then one the equation leaves open otherwise, such as a DSE's. The result is
    /// the correlation function with its legs in this order.
    std::vector<PosIdx> derivative_order;
    std::string routing_anchor = default_routing_anchor; ///< the object type that carries a bare loop momentum
    std::vector<std::string> rules;                      ///< the sets of rules it lists
    ElaborationContext context;          ///< the names of the momenta, in leg order, and the index labels, leg by leg
    std::vector<ContractSpec> contracts; ///< what to contract the result with

    /// @brief Whether the result is a list of diagrams rather than an equation in superindices.
    bool has_diagrams() const { return !contracts.empty(); }
    /// @brief What the input calls a superindex: "x", or "101" if it has no name.
    std::string leg_name(Idx sidx) const;
    /// @brief A superindex in a message: "index 'x'", or "superindex 101" if it has no name.
    std::string describe_leg(Idx sidx) const;
    /// @brief Whether a contraction with a basis leaves some of the legs open.
    bool leaves_legs_open(const ContractSpec &contract) const
    {
      return contract.basis && contract.legs.size() < legs.size();
    }
  };

  /// @brief The setup an equation is derived with: with its own truncation, if it has one.
  Setup setup_of(const Setup &setup, const EquationSpec &equation);

  /**
   * @brief The external momenta an equation is routed with: its momentum names, each with the statistics of the field
   * of the leg it is the momentum of, and the momentum of each leg.
   */
  ExternalMomenta external_momenta(const Setup &setup, const EquationSpec &equation);

  /**
   * @brief The index labels of an equation, each name once: those of its legs, in their order, then the dummies of its
   * expr contractions.
   */
  std::vector<Label> index_labels(const EquationSpec &equation);

  /**
   * @brief The tensor of an expr contraction as readable text, e.g. "proj[2] + proj[1] (-sp[p, q]/sp[p, p])".
   * @param contract the contraction
   * @param element writes an element
   * @param pool the pool of the tensor's coefficients
   * @param theory the theory of the equation
   */
  std::string expr_text(const ContractSpec &contract,
                        const std::function<std::string(const ContractElement &)> &element, const ScalarPool &pool,
                        const Theory &theory);

  /// @brief The momentum and index labels a basis leg is bound to.
  struct LegBinding {
    Momentum momentum;         ///< over the equation's momentum names (EquationSpec::context)
    std::vector<Label> labels; ///< one per index of the basis leg, in the basis' order
  };

  /// @brief A derived equation, and with contractions its diagrams in the equation's names and where its bases sit.
  struct EquationResult {
    const EquationSpec *spec = nullptr; ///< the equation, which must outlive this
    /// Derived, truncated and simplified, in superindices. With contractions, only what at least one of them takes
    FEq terms;
    /// Per term, the symbolic factor it has besides its coefficient (EquationSpec::factors)
    std::vector<ScalarId> factors;
    ScalarPool pool;                       ///< a copy of Theory::pool, grown by the diagrams
    std::vector<InsertedDiagram> diagrams; ///< one per term, in their order
    /// Per contraction of the equation: for a basis, per basis leg, what it is bound to; empty for expr and none
    std::vector<std::vector<LegBinding>> placements;
    /// Per contraction of the equation: the diagrams it is with (ContractSpec::diagrams), as positions in `diagrams`
    std::vector<std::vector<PosIdx>> selected;
    std::size_t left_out = 0; ///< how many terms no contraction takes
  };

  /**
   * @brief What the legs of a contraction's basis are bound to when basis leg r is placed on the open leg legs[r].
   *
   * If the contraction leaves legs of the equation open and its basis has momentum conservation, the open leg that its
   * dependent leg is placed on by ContractSpec::legs gets minus the sum of the contraction's other momenta.
   * @param equation the equation
   * @param contract one of its contractions, with a basis
   * @param legs positions in EquationSpec::legs, e.g. ContractSpec::legs or ContractSpec::vertex_legs
   */
  std::vector<LegBinding> place_basis(const EquationSpec &equation, const ContractSpec &contract,
                                      std::span<const PosIdx> legs);

  /**
   * @brief Derives an equation: resolves its derivatives, truncates and simplifies it. Terms with different symbolic
   * factors are derived separately, so they do not merge. With contractions, also routes
   * each term with the given momenta and replaces its objects by their rules, with the index labels of the open legs.
   * @param setup the setup the equation was read with
   * @param equation the equation
   * @param options which steps to run, and how much to print
   * @throws std::runtime_error for the errors of the steps, e.g. a term that cannot be routed or an object without a
   * rule
   */
  EquationResult derive(const Setup &setup, const EquationSpec &equation, const Options &options = {});

  /**
   * @brief A readable summary of a derived equation, one line each: its name and number of diagrams, then per
   * contraction what it contracts with and, for a basis, what each basis leg is bound to, e.g. "basis leg 1 (A) on
   * index 'y': -p; nu, b".
   * @param setup the setup the equation was derived with
   * @param result the derived equation
   */
  std::string summary(const Setup &setup, const EquationResult &result);

  /// @brief Where a run writes the kernels that are not for DiFfRG, and in which formats the equations, if at all: the
  /// [output] table of the input.
  struct OutputSpec {
    std::string dir;   ///< the directory, as a path from the working directory
    bool wl = false;   ///< write \<dir\>/\<name\>.wl
    bool json = false; ///< write \<dir\>/\<name\>.json
  };
} // namespace FunKit
