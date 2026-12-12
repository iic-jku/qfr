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

#include "mqt/Dialect/CBit/IR/CBitAttributes.h"
#include "mqt/Dialect/CBit/IR/CBitDialect.h"

#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Value.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "llvm/ADT/DenseSet.h"

#include <cstdint>
#include <variant>

#define GET_OP_CLASSES
#include "mqt/Dialect/CBit/IR/CBitOps.h.inc" // IWYU pragma: export

namespace mlir::cbit {

/// Validates a static index used by a CBit register builder operation.
void validateStaticRegisterIndex(Value reg,
                                 const std::variant<int64_t, Value>& index);

/// Checks whether an access may observe the allocation's initial zero.
///
/// If so, `overwritten` receives the static indices already written before
/// the first potentially observing access.
[[nodiscard]] bool
mayObserveInitialZero(AllocOp alloc,
                      llvm::SmallDenseSet<int64_t>* overwritten = nullptr);

/// Populates patterns that decompose whole-register operations into static
/// bit loads, stores, and ordinary integer arithmetic.
void populateCBitDecompositionPatterns(RewritePatternSet& patterns);

/// Lower wide register comparisons to Boolean operations at the snapshot point.
///
/// For promotion, restrict expansion to bounded local registers with static
/// accesses whose reads only feed constant comparisons. Other consumers retain
/// packed snapshots.
void populateRegisterComparisonPatterns(RewritePatternSet& patterns,
                                        bool forPromotion = false);

} // namespace mlir::cbit
