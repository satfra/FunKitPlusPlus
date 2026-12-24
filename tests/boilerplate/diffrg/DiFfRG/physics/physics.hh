#pragma once

// Stands in for DiFfRG in the tests, see interpolation.hh.

namespace DiFfRG
{
  struct TestRegulator {
    template <typename T> static T RB(const T k2, const T q2) { return k2 / (1 + q2); }
    template <typename T> static T RBdot(const T k2, const T q2) { return 2 * k2 / (1 + q2); }
  };
} // namespace DiFfRG
