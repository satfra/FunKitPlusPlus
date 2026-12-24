#include "theory/algebra.hpp"

#include "algebras/builtin.hpp"
#include "exceptions.hpp"

namespace FunKit
{
  std::optional<PosIdx> Group::find_representation(std::string_view representation) const
  {
    for (PosIdx i = 0; i < representations.size(); ++i)
      if (representations[i].name == representation) return i;
    return std::nullopt;
  }

  std::optional<ScalarId> Group::constant(std::string_view constant_name) const
  {
    for (const auto &[stored_name, value] : constants)
      if (stored_name == constant_name) return value;
    return std::nullopt;
  }

  void Algebra::declare_symbols(const Group &, GroupId, SymbolTable &) const {}

  std::string Algebra::form_reduction(const Group &) const { return ""; }

  std::string form_generator_reduction(const Rational &TF, const std::string &fierz, const std::string &finish)
  {
    // f^abc = -I/TF tr([T^a, T^b] T^c) and d^abc = 1/TF tr({T^a, T^b} T^c), one of them at a time, so that the terms of
    // the previous ones are collected first
    const std::string inverse = (Rational(1) / TF).to_string();
    const auto traces = [&](const std::string &factor, const char *sign) {
      return inverse + "*" + factor + "(T(a1,j1,j2)*T(a2,j2,j3) " + sign + " T(a2,j1,j2)*T(a1,j2,j3))*T(a3,j3,j1);\n";
    };
    const std::string sum = "sum j1,j2,j3;\n";
    return "#do again = 1,1\n"
           "id once f(a1?,a2?,a3?) = -" +
           traces("I*", "-") + sum + "id once d(a1?,a2?,a3?) = " + traces("", "+") + sum +
           "repeat id once T(a1?,j1?,j2?)*T(a1?,j3?,j4?) = " + fierz +
           ";\n"
           "id I^2 = -1;\n"
           "if (match(f(a1?,a2?,a3?)) || match(d(a1?,a2?,a3?))) redefine again \"0\";\n"
           ".sort\n"
           "#enddo\n" +
           finish + ".sort\n";
  }

  std::string form_eps_reduction(const Group &group)
  {
    if (!group.integer_rank) return "";
    // What is left has components only
    std::string components;
    for (std::int64_t n = 1; n <= *group.integer_rank; ++n)
      components += (n == 1 ? "" : ",") + std::to_string(n);
    // A contract statement takes one pair of eps
    return "#do again = 1,1\n"
           "contract;\n"
           "if (count(e_,1) > 1) redefine again \"0\";\n"
           ".sort\n"
           "#enddo\n"
           "id e_(" +
           components + ") = 1;\n";
  }

  void add_group_tensor(SymbolTable &symbols, const Group &group, GroupId id, const std::string &head,
                        const std::vector<std::string_view> &representations)
  {
    HeadForm form{{}, id};
    for (std::string_view representation : representations)
      form.slots.push_back(Slot::of_index({IndexSpace::Group, id, group.find_representation(representation).value()}));
    symbols.add_builtin(head, HeadKind::Tensor, std::move(form), "group '" + group.name + "'");
  }

  void add_generator_tensors(SymbolTable &symbols, const Group &group, GroupId id, bool with_eps)
  {
    add_group_tensor(symbols, group, id, "T", {"adj", "fund", "fund"});
    add_group_tensor(symbols, group, id, "f", {"adj", "adj", "adj"});
    add_group_tensor(symbols, group, id, "d", {"adj", "adj", "adj"});
    if (with_eps && group.integer_rank)
      add_group_tensor(symbols, group, id, "eps",
                       std::vector<std::string_view>(static_cast<std::size_t>(*group.integer_rank), "fund"));
  }

  namespace
  {
    // The registered algebras. The built-in kinds are added on first use: registering them from static
    // initialisers would not work in a static library, which drops objects that nothing references.
    std::vector<std::unique_ptr<Algebra>> &registry()
    {
      static std::vector<std::unique_ptr<Algebra>> algebras = [] {
        std::vector<std::unique_ptr<Algebra>> builtin;
        builtin.push_back(make_su_algebra());
        builtin.push_back(make_so_algebra());
        builtin.push_back(make_sp_algebra());
        builtin.push_back(make_u1_algebra());
        return builtin;
      }();
      return algebras;
    }
  } // namespace

  const Algebra *find_algebra(std::string_view kind)
  {
    for (const auto &algebra : registry())
      if (algebra->kind() == kind) return algebra.get();
    return nullptr;
  }

  std::vector<std::string> algebra_kinds()
  {
    std::vector<std::string> kinds;
    for (const auto &algebra : registry())
      kinds.emplace_back(algebra->kind());
    return kinds;
  }

  void register_algebra(std::unique_ptr<Algebra> algebra)
  {
    if (find_algebra(algebra->kind()))
      loud_throw("The algebra '" + std::string(algebra->kind()) + "' is already registered.");
    registry().push_back(std::move(algebra));
  }
} // namespace FunKit
