#pragma once

// Private header: comparing the terms of a TensorSum

#include <optional>
#include <string>
#include <utility>

#include "tensor/tensor_sum.hpp"

namespace FunKit
{
  /// @brief The symmetric Lorentz tensors that are projectors, with delta as the identity among them.
  enum class ProjectorKind { Identity, Transverse, Longitudinal, Magnetic, Electric };

  /// @brief Which projector a tensor is, if any.
  std::optional<ProjectorKind> projector_kind(const TensorFactor &factor);

  /// @brief A text that is the same for terms that are equal up to their coefficient: up to the order of the tensors,
  /// the names of dummies and the symmetry of delta and of the projectors.
  /// @param term the term
  /// @param free_count the number of free labels of its sum
  /// @param any_momentum a factor of the term whose momentum is left out, or nullptr
  std::string term_key(const TensorTerm &term, std::size_t free_count, const TensorFactor *any_momentum = nullptr);

  /// @brief A scalar as a number times the rest, which is the same for scalars that differ by a number: 2 a - 4 b is 2
  /// times a - 2 b, also as a factor of a product.
  std::pair<Rational, ScalarId> split_number(ScalarId scalar, ScalarPool &pool);
} // namespace FunKit
