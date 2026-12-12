/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Dialect/MQT/Utils/ConstantFolding.h"
#include "mqt/Dialect/MQT/Utils/Modifiers.h"
#include "mqt/Dialect/QCO/IR/QCOInterfaces.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/Transforms/Decomposition/Euler.h"
#include "mqt/Dialect/QCO/Transforms/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h" // IWYU pragma: keep (Passes.h.inc)
#include "mlir/Dialect/Math/IR/Math.h"   // IWYU pragma: keep (Passes.h.inc)
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Iterators.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/SmallVector.h"

#include <algorithm>

namespace mlir::qco {

#define GEN_PASS_DEF_COMMUTEROTATIONSTHROUGHCX
#include "mqt/Dialect/QCO/Transforms/Passes.h.inc"

template <typename RotationOp>
static void mergeAcrossCX(RotationOp last, unsigned wire,
                          IRRewriter& rewriter) {
  Value input = last.getQubitIn();
  SmallVector<Value> angles;
  while (auto cx = input.getDefiningOp<CtrlOp>()) {
    if (cx->getBlock() != last->getBlock() || cx.getNumControls() != 1 ||
        cx.getNumTargets() != 1 || cx.getOutputQubit(wire) != input) {
      break;
    }
    auto before = cx.getInputQubit(wire).getDefiningOp<RotationOp>();
    if (!before || before->getBlock() != last->getBlock() ||
        !isa_and_present<XOp>(
            mqt::getSoleBodyUnitary<UnitaryOpInterface>(*cx.getBody())
                .getOperation())) {
      break;
    }
    angles.push_back(before.getTheta());
    input = before.getQubitIn();
    rewriter.replaceOp(before, input);
  }
  if (angles.empty()) {
    return;
  }
  std::ranges::reverse(angles);
  angles.push_back(last.getTheta());
  // All parameters dominate the last rotation, including those computed after a
  // CX.
  rewriter.setInsertionPoint(last);
  Value sum = decomposition::sumRotationAngles(rewriter, last.getLoc(), angles);
  if (mqt::valueToConstantDouble(sum) == 0.) {
    rewriter.replaceOp(last, last.getQubitIn());
  } else {
    rewriter.modifyOpInPlace(last, [&] { last.getThetaMutable().assign(sum); });
  }
}

namespace {

struct CommuteRotationsThroughCX final
    : impl::CommuteRotationsThroughCXBase<CommuteRotationsThroughCX> {
protected:
  void runOnOperation() override {
    IRRewriter rewriter(&getContext());
    // Start at the end of each run so its runtime angles are summed once.
    getOperation()->walk<WalkOrder::PostOrder, ReverseIterator>(
        [&](Operation* op) {
          if (auto rz = dyn_cast<RZOp>(op)) {
            mergeAcrossCX(rz, 0, rewriter);
          } else if (auto rx = dyn_cast<RXOp>(op)) {
            mergeAcrossCX(rx, 1, rewriter);
          }
        });
  }
};

} // namespace
} // namespace mlir::qco
