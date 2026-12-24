#include "builtin.hpp"

namespace FunKit
{
  namespace
  {
    // U(1): no rank, no representations; fields carry charges instead
    class U1Algebra : public Algebra
    {
    public:
      std::string_view kind() const override { return "U1"; }
      bool has_rank() const override { return false; }
      bool has_charges() const override { return true; }
      void define(Group &, ScalarPool &) const override {}
    };
  } // namespace

  std::unique_ptr<Algebra> make_u1_algebra() { return std::make_unique<U1Algebra>(); }
} // namespace FunKit
