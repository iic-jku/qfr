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
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <cstddef>
#include <optional>

namespace mlir {
class CompilerTarget;

namespace qco {
/// Assign distinct dense target sites to the vertices of a simple undirected
/// interaction graph and complete the permutation with the unused sites.
/// Stop after @p maxCandidates attempted program-wire assignments.
[[nodiscard]] std::optional<SmallVector<size_t>>
findTopologyLayout(ArrayRef<SmallVector<size_t>> interactions,
                   const CompilerTarget& target, size_t maxCandidates);

/// Visit injective assignments for all program wires within the given budget.
/// The borrowed layout is valid during the callback. Returning true stops the
/// search.
void enumerateTopologyLayouts(ArrayRef<SmallVector<size_t>> interactions,
                              const CompilerTarget& target,
                              size_t maxCandidates,
                              function_ref<bool(ArrayRef<size_t>)> visit);

} // namespace qco
} // namespace mlir
