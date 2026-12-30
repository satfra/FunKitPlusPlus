#pragma once

// Private header, only with NumTracer: the momenta of a frame

#include <array>
#include <cstddef>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "numtracer/engine/frame.hpp"

#include "expr/rational.hpp"
#include "expr/scalar.hpp"
#include "line_momenta.hpp"
#include "tensor/momentum.hpp"
#include "theory/frame.hpp"
#include "trace/numtracer_traces.hpp"
#include "trace/traced_kernel.hpp"

namespace FunKit
{
  /// @brief The floating-point value of a rational number.
  double to_double(const Rational &x);

  /// @brief A frame with numbers put in for some symbols, as KernelSpec::values.
  Frame with_values(Frame frame, std::span<const std::pair<std::string, Rational>> values, ScalarPool &pool);

  /// @brief The momenta of a frame that depend on the variables to integrate over, Frame::loop.
  std::vector<std::string> loop_momenta(const Frame &frame, ScalarPool &pool);

  /**
   * @brief The power of some lengths that a scalar is proportional to, e.g. 2 for L^2 + L P cos1.
   * @param scalar the scalar
   * @param lengths variables that change by a common factor
   * @param pool the pool of the scalar
   * @return none if the scalar is proportional to no power, as in 1 + L
   */
  std::optional<Rational> dimension(ScalarId scalar, std::span<const ScalarId> lengths, const ScalarPool &pool);
  /// @brief Variables of a frame to whose common factor all momenta are proportional, e.g. L and P but not cos1; empty
  /// if there are none.
  std::vector<ScalarId> all_lengths(const Frame &frame, ScalarPool &pool);

  /**
   * @brief The lengths of the momenta of a frame, see Lengths.
   *
   * E.g. L and S for l1 = (L cos1, L Sqrt[1 - cos1^2], 0, 0) and p = (S Sqrt[1 - x^2], S x, 0, 0). A length is found if
   * it is a factor of each term of the components, but not if it is in a function, as in Sqrt[S^2 (1 - x^2)].
   * @param frame a frame, with numbers put in
   * @param candidates the variables to choose from; the momenta may contain no others
   * @param pool the pool of the frame's scalars
   * @return the first choice that works, none if there is none
   */
  std::optional<Lengths> find_lengths(const Frame &frame, const LengthCandidates &candidates, ScalarPool &pool);

  /// @brief Symbols that stand for components of momenta, or for parts of these.
  struct ComponentSymbols {
    std::unordered_map<ScalarId, ScalarId> meanings; ///< what each symbol stands for
    std::vector<std::vector<ScalarId>> unit_vectors; ///< those that are a unit vector, without components that are 0
  };
  /**
   * @brief Names the products in the components of a frame, if there are fewer of them than variables in them.
   *
   * E.g. p = (S Sqrt[1 - x y], 0, 0, 0) and q = (S x z/Sqrt[1 - x y], S Sqrt[1 - x^2]/Sqrt[1 - x y], 0, 0) have four
   * variables, but three components; traces are shorter in these. Momenta in polar coordinates have as many components
   * as variables, and stay as they are.
   * @param frame its components are replaced
   * @param lengths the lengths of the frame, if they shall stay in front of the names: p = S u with u for Sqrt[1 - x y]
   * @param pool the pool of the frame's scalars
   * @return the symbols, none if the frame stays as it is
   */
  ComponentSymbols name_products(Frame &frame, const std::optional<Lengths> &lengths, ScalarPool &pool);
  /**
   * @brief Writes momenta of a frame as their length times a unit vector with symbols as components.
   *
   * E.g. l1 = L (Sqrt[1 - cos1^2] cos2, Sqrt[1 - cos1^2] Sqrt[1 - cos2^2], cos1, 0) becomes L (x, y, z, 0). With
   * several other momenta that are not along the axis of the angles, traces are often shorter in x, y and z. If a
   * momentum has no length in this sense, such as (omega, L cos1, ...), its components 1 to 3 are tried. Those with a
   * fixed direction, or with components that are single symbols already, stay as they are. Momenta in the same or in
   * opposite directions share the symbols.
   * @param frame its components are replaced
   * @param pool the pool of the frame's scalars
   * @return the symbols, none if the frame stays as it is
   */
  ComponentSymbols name_directions(Frame &frame, ScalarPool &pool);
  /**
   * @brief Puts the momentum of a line into a frame, in the place of its loop momentum.
   *
   * It is written as its length times a unit vector with symbols as components, as in name_directions(). If the loop
   * momentum has no length, such as (omega, L cos1, ...) with a heat bath, this is done for its components 1 to 3.
   * @param frame the frame
   * @param line the line, with momenta that are all in `original`
   * @param original the components of the momenta, without names for parts of them
   * @param names the symbols in the frame, to which those of the line are added
   * @param pool the pool of the frames' scalars
   */
  void add_line(Frame &frame, const LineMomentum &line, const Frame &original, ComponentSymbols &names,
                ScalarPool &pool);

  /// @brief The number of terms of a trace, with all its products of dressings.
  std::size_t number_of_terms(const numtracer::DressedPoly &trace);

  /**
   * @brief The momenta of a frame for NumTracer.
   *
   * Their components are polynomials in "symbols": the variables of the frame, and what is no polynomial in these, such
   * as Sqrt[1 - cosL^2]. Unit vectors among the symbols, such as {cosL, Sqrt[1 - cosL^2]} or {Cos[phi], Sin[phi]}, are
   * recognised, so that squares of momenta become short.
   *
   * A trace that depends on scalar products only can be written shorter in cosines and scalar products, see forms().
   */
  class Momenta
  {
  public:
    /**
     * @brief Reads the components of a frame.
     * @param frame the frame
     * @param names the symbols of name_products() and name_directions() in the frame; they do not occur in forms()
     * @param heat_bath whether traces can depend on the spatial parts of the momenta alone
     * @param pool the pool of the frame's scalars, which must outlive this object
     * @throws InputError if a component is not real
     */
    Momenta(Frame frame, ComponentSymbols names, bool heat_bath, ScalarPool &pool);

    /// @brief The name of the frame.
    const std::string &name() const { return frame_.name; }
    /// @brief NumTracer's frame, with these momenta and symbols.
    numtracer::Frame &engine() { return *engine_; }
    /// @brief NumTracer's frame, with these momenta and symbols.
    const numtracer::Frame &engine() const { return *engine_; }

    /// @brief A combination of the named momenta, or its spatial part.
    /// @throws InputError if the frame lacks one of them
    numtracer::Momentum operator()(const Momentum &p, const std::vector<std::string> &names, bool spatial) const;
    /// @brief The unit vector in the direction 0.
    numtracer::Momentum heat_bath() const;
    /// @brief The scalar product of two momenta.
    numtracer::Poly product(const numtracer::Momentum &p, const numtracer::Momentum &q) const;
    /// @throws InputError if the frame lacks one of these momenta
    void check(const std::vector<std::string> &names) const;

    /// @brief A trace as a polynomial in some scalars, times a factor.
    struct Form {
      ScalarId factor;
      numtracer::DressedPoly trace;
      std::vector<ScalarId> symbols; ///< what each symbol of the polynomial stands for
    };
    /**
     * @brief Equal polynomials for a trace, of which one may be much shorter.
     *
     * In a frame, r.l can be a sum such as R L (cosR cos1 + Sqrt[1 - cosR^2] Sqrt[1 - cos1^2] cos2), which the trace
     * has multiplied out, often to high powers. With S for the bracket, cos2 = (S - cosR cos1)/(Sqrt[1 - cosR^2] Sqrt[1
     * - cos1^2]) can be eliminated. If the trace depends on scalar products only, the denominators cancel, and the
     * square roots go away too.
     * @param traces traces in symbols(), worked on in parallel
     * @param most_terms_in_cosines traces with more terms are given only as they are and over common denominators,
     * since dividing them by such denominators can take hours
     * @return for each, the trace as it is, and over common denominators; then both with such S. The last two then also
     * with scalar products such as r.l for R L S, and squares such as L^2. Where a term lacks the lengths for a scalar
     * product, there is one form with the cosine, one with an inverse length such as 1/L^2 in front of the trace, and
     * one with it in the terms. A replacement that would leave another denominator, or that takes too long, is not
     * made. Forms that are equal are given only once.
     */
    std::vector<std::vector<Form>> forms(std::span<const numtracer::DressedPoly> traces,
                                         std::size_t most_terms_in_cosines) const;

    /// @brief A polynomial over a common denominator, sorted by the powers of the lengths, see TraceFromTable::Part.
    struct PowersOfLengths {
      int degree;                                ///< the power of both lengths together
      int lowest;                                ///< the lowest power of the loop momentum's length
      std::vector<numtracer::Poly> coefficients; ///< for this and all higher powers, in the other symbols
      std::vector<std::pair<int, int>> inverses; ///< the inverse squares by number, with their powers
    };
    /**
     * @brief Sorts a real polynomial in symbols() by the powers of the lengths.
     * @param polynomial with inverse squares of the engine's denominators
     * @param lengths the lengths of the frame, see find_lengths()
     * @return the polynomial is the sum of these
     */
    std::vector<PowersOfLengths> powers_of_lengths(const numtracer::Poly &polynomial, const Lengths &lengths) const;

    /// @brief What a symbol of the engine stands for.
    ScalarId meaning(int symbol) const { return without_names(symbols_.at(static_cast<std::size_t>(symbol))); }

  private:
    // Whether scalar products may bring inverse lengths, and if so whether these are kept in the terms that have them
    enum class InverseLengths { None, InFront, InTerms };
    // A number times powers of symbols
    struct Monomial {
      double coefficient = 1;
      std::map<std::size_t, int> powers;
    };
    // A scalar product of two momenta, as lengths times a sum with the symbol `eliminated` in one term. For a sum of
    // one term, which is the symbol itself, `numerator` and `denominator` are not used.
    struct Product {
      ScalarId scalar;
      Monomial lengths;
      ScalarId cosine; // the sum
      std::vector<Monomial> terms;
      std::size_t eliminated;
      bool only_angles; // whether the sum has no lengths, unlike omega1 omega2 + L P cos1
      // The eliminated symbol, with its own position in the numerator standing for the cosine
      numtracer::Poly numerator, denominator;
    };

    Frame frame_;
    ComponentSymbols names_;
    ScalarPool &pool_;
    std::vector<ScalarId> symbols_;
    std::vector<std::vector<int>> units_; // groups of symbols whose squares add up to 1
    std::vector<std::array<numtracer::Poly, 4>> components_;
    std::vector<Product> products_;
    std::optional<numtracer::Frame> engine_;

    int position(const std::string &name, bool spatial) const;
    Monomial monomial(ScalarId term, const std::string &momentum);
    std::vector<Monomial> monomials(ScalarId scalar, const std::string &momentum);
    numtracer::Poly polynomial(const std::vector<Monomial> &terms) const;
    std::vector<std::vector<int>> unit_vectors() const;
    ScalarId without_names(ScalarId scalar) const;
    std::optional<Product> scalar_product(ScalarId scalar, const std::string &momentum);
    void add_fraction(Product &product) const;
    std::vector<Form> with_cosines(Form form) const;
    Form over_common_denominators(Form form, const std::vector<numtracer::Poly> &denominators,
                                  const std::vector<std::vector<int>> &units) const;
    std::optional<numtracer::Poly> with_cosine(const numtracer::Poly &polynomial, const Product &product,
                                               std::vector<numtracer::Poly> denominators,
                                               const std::vector<std::vector<int>> &units) const;
    numtracer::Poly with_common_denominators(numtracer::Poly polynomial,
                                             const std::vector<numtracer::Poly> &denominators,
                                             const std::vector<std::vector<int>> &units) const;
    Form with_products(Form form, InverseLengths inverse_lengths) const;
  };
} // namespace FunKit
