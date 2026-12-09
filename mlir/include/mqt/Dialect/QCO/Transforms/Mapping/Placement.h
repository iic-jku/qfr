/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#pragma once

#include "mlir/Support/LLVM.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"

#include <cstddef>
#include <optional>

namespace mlir {
class CompilerTarget;

namespace qco {
/// One neighbor in the weighted interaction graph of the program qubits.
struct Interaction {
  size_t neighbor;
  size_t weight;
};

/// Map a simple undirected interaction graph to adjacent target sites.
///
/// Include only edges whose weight exceeds @p cutoff. Complete the
/// permutation with the unused sites.
/// Stop after @p maxCandidates attempted program-wire assignments.
[[nodiscard]] std::optional<SmallVector<size_t>>
findTopologyLayout(ArrayRef<SmallVector<Interaction>> interactions,
                   const CompilerTarget& target, size_t maxCandidates,
                   size_t cutoff = 0);

} // namespace qco
} // namespace mlir
