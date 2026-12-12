/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

/// @file DDAdapter.h
/// Conversion from canonical QCO matrices to decision diagrams.

#pragma once

#include "dd/DDDefinitions.hpp"
#include "dd/Package_fwd.hpp"
#include "mqt/Dialect/QCO/Utils/Matrix.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/Support/Error.h"

#include <array>
#include <cstddef>
#include <span>
#include <tuple>

namespace mlir::qco {

/// Build a standard gate matrix from a statically sized parameter list.
///
/// The gate factory checks arity at compile time.
template <typename GateOp, size_t N>
[[nodiscard]] auto
getStandardGateMatrix(const std::array<double, N>& parameters) {
  if constexpr (N == 0) {
    return GateOp::getUnitaryMatrix();
  } else {
    return std::apply(
        [](auto... values) { return GateOp::unitaryMatrix(values...); },
        parameters);
  }
}

/// Embed a QCO unitary matrix into a DD package.
///
/// @param package DD package used to construct the operation.
/// @param matrix Local unitary in QCO operand order.
/// @param targets Target wires in matrix-operand order.
/// @param controls Sparse DD controls applied to the local matrix.
/// @return A matrix decision diagram for the embedded operation.
/// Returns an error if targets or controls are invalid, the matrix dimension
/// and target count differ, or sparse controls have fewer than one or more
/// than three targets.
[[nodiscard]] auto
makeGateDD(dd::Package& package, std::span<const Complex> matrix,
           llvm::ArrayRef<dd::Qubit> targets, const dd::Controls& controls = {})
    -> llvm::Expected<dd::MatrixDD>;

template <typename Matrix>
  requires requires(const Matrix& matrix) { matrix.entries(); }
[[nodiscard]] auto makeGateDD(dd::Package& package, const Matrix& matrix,
                              llvm::ArrayRef<dd::Qubit> targets,
                              const dd::Controls& controls = {})
    -> llvm::Expected<dd::MatrixDD> {
  return makeGateDD(package, matrix.entries(), targets, controls);
}

} // namespace mlir::qco
