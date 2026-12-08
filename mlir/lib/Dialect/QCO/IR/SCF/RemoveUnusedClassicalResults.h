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

#include "mlir/IR/Block.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Region.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/BitVector.h"
#include "llvm/Support/Casting.h"

#include <cstdint>

namespace mlir::qco {

/// Drop dead classical results and their yields, preserving the linear wires.
template <typename Op>
LogicalResult removeUnusedClassicalResults(Op op, PatternRewriter& rewriter) {
  auto classical = op.getClassicalResults();
  if (classical.empty()) {
    return failure();
  }
  llvm::BitVector dead(op.getNumResults());
  for (OpResult result : classical) {
    if (result.use_empty()) {
      dead.set(result.getResultNumber());
    }
  }
  if (dead.none()) {
    return failure();
  }
  const auto remaining = static_cast<int32_t>(classical.size() - dead.count());
  for (Region& region : op->getRegions()) {
    auto* yield = region.front().getTerminator();
    rewriter.modifyOpInPlace(yield, [&] { yield->eraseOperands(dead); });
  }
  auto replacement = cast<Op>(rewriter.eraseOpResults(op, dead));
  rewriter.modifyOpInPlace(replacement, [&] {
    replacement.getProperties().resultSegmentSizes[0] = remaining;
  });
  return success();
}

} // namespace mlir::qco
