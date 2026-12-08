/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Dialect/MQT/Utils/Angles.h"
#include "mqt/Dialect/MQT/Utils/ConstantFolding.h"
#include "mqt/Dialect/MQT/Utils/Modifiers.h"
#include "mqt/Dialect/QCO/IR/QCODialect.h"
#include "mqt/Dialect/QCO/IR/QCOInterfaces.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/QCOUtils.h"
#include "mqt/Dialect/QCO/Utils/Matrix.h"

#include "ModifierUtils.h"

#include "mlir/IR/Block.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/SmallVectorExtras.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/ErrorHandling.h"

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <optional>

using namespace mlir;
using namespace mlir::qco;

namespace {

/// Expose adjacent controlled inverse or rotation pairs to gate simplification.
struct SimplifyAdjacentControls final : OpRewritePattern<CtrlOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(CtrlOp op,
                                PatternRewriter& rewriter) const override {
    if (op.getNumControls() == 0) {
      return failure();
    }
    auto next = dyn_cast<CtrlOp>(*op.getOutputControl(0).user_begin());
    if (!next || next->getBlock() != op->getBlock() ||
        op.getNumControls() != next.getNumControls() ||
        !llvm::equal(op.getOutputQubits(), next.getInputQubits())) {
      return failure();
    }
    auto first = mqt::getSoleBodyUnitary<UnitaryOpInterface>(*op.getBody());
    auto second = mqt::getSoleBodyUnitary<UnitaryOpInterface>(*next.getBody());
    if (!first || !second ||
        !llvm::equal(first.getInputQubits(), op.getBody()->getArguments()) ||
        !llvm::equal(second.getInputQubits(), next.getBody()->getArguments())) {
      return failure();
    }
    const auto inverse =
        TypeSwitch<Operation*, bool>(first)
            .Case<HOp, XOp, YOp, ZOp, SWAPOp, ECROp, RCCXOp>([&](auto gate) {
              return isa<decltype(gate)>(second.getOperation());
            })
            .Case([&](SOp) { return isa<SdgOp>(second.getOperation()); })
            .Case([&](SdgOp) { return isa<SOp>(second.getOperation()); })
            .Case([&](TOp) { return isa<TdgOp>(second.getOperation()); })
            .Case([&](TdgOp) { return isa<TOp>(second.getOperation()); })
            .Case([&](SXOp) { return isa<SXdgOp>(second.getOperation()); })
            .Case([&](SXdgOp) { return isa<SXOp>(second.getOperation()); })
            .Default(false);
    const auto rotation =
        TypeSwitch<Operation*, bool>(first)
            .Case<POp, RXOp, RYOp, RZOp, RXXOp, RYYOp, RZZOp, RZXOp>(
                [&](auto gate) {
                  auto other = dyn_cast<decltype(gate)>(second.getOperation());
                  if (!other) {
                    return false;
                  }
                  const auto lhs = mqt::valueToDouble(gate.getTheta());
                  const auto rhs = mqt::valueToDouble(other.getTheta());
                  return lhs && rhs && mqt::addConstantAngles(*lhs, *rhs);
                })
            .Default(false);
    if (!inverse && !rotation) {
      return failure();
    }
    if (!inverse) {
      auto moduleOp = op->getParentOfType<ModuleOp>();
      // Target-aware combining preserves native fixed-angle gates.
      if (moduleOp && moduleOp->hasAttr("mqt.target_env")) {
        return failure();
      }
    }

    // Moving the shell preserves dominance of the second body's parameters.
    rewriter.moveOpBefore(op, next);
    rewriter.modifyOpInPlace(op, [&] {
      auto* yield = op.getBody()->getTerminator();
      SmallVector<Value> values(yield->getOperands());
      rewriter.inlineBlockBefore(next.getBody(), yield, values);
      rewriter.eraseOp(yield);
    });
    rewriter.replaceOp(next, op.getResults());
    return success();
  }
};

/// Merge nested control modifiers into a single one.
struct MergeNestedCtrl final : OpRewritePattern<CtrlOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(CtrlOp op,
                                PatternRewriter& rewriter) const override {
    // Require at least one control
    // Trivial case is handled by ReduceCtrl
    if (op.getNumControls() == 0) {
      return failure();
    }

    auto inner = mqt::getSoleBodyUnitary<UnitaryOpInterface>(*op.getBody());
    if (!inner) {
      return failure();
    }
    auto innerCtrlOp = dyn_cast<CtrlOp>(inner.getOperation());
    if (!innerCtrlOp) {
      return failure();
    }

    // The rewrite hands the qubits of the modifier to the inner operation, so
    // it must act on all of them.
    if (innerCtrlOp.getNumQubits() != op.getNumTargets()) {
      return failure();
    }

    // The inner control's controls and targets are block arguments of the outer
    // body that alias outer targets. Re-resolve them to the outer qubits: inner
    // controls join the outer controls, inner targets become the merged
    // targets. Inner-target order is kept so the inner body's block arguments
    // line up with the merged targets and the body can be reused verbatim.
    auto outerTargets = op.getTargetsIn();
    auto innerControls = innerCtrlOp.getControlsIn();
    auto innerTargets = innerCtrlOp.getTargetsIn();

    SmallVector<Value> controls(op.getControlsIn());
    for (auto control : innerControls) {
      controls.push_back(mqt::getValueFromBlockArgument(control, outerTargets));
    }
    const auto targets = llvm::map_to_vector(innerTargets, [&](Value t) {
      return mqt::getValueFromBlockArgument(t, outerTargets);
    });

    mqt::hoistSupportingOpsBefore(*op.getBody(), innerCtrlOp, op, rewriter);

    auto merged =
        CtrlOp::create(rewriter, op.getLoc(), controls, targets,
                       [&](ValueRange mergedTargets) -> SmallVector<Value> {
                         return mqt::inlineBodyReturningYields(
                             *innerCtrlOp.getBody(), mergedTargets, rewriter);
                       });

    // Every qubit output of the original control follows its input qubit to the
    // corresponding output of the merged control.
    qco::detail::replacePermutedModifier(op, merged, rewriter);
    return success();
  }
};

/// Reduce controls for well-known gates.
///
/// Removes empty control ops and handles controlled IdOp, GPhaseOp and
/// BarrierOp.
struct ReduceCtrl final : OpRewritePattern<CtrlOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(CtrlOp op,
                                PatternRewriter& rewriter) const override {
    if (op.getNumControls() == 0) {
      mqt::inlineModifierBody(op, *op.getBody(), op.getTargetsIn(), rewriter);
      return success();
    }

    auto inner = mqt::getSoleBodyUnitary<UnitaryOpInterface>(*op.getBody());
    if (!inner) {
      return failure();
    }
    auto* innerOp = inner.getOperation();
    // The modifier is replaced by a single operation, so it must not act on
    // more qubits than its body.
    if (inner.getNumQubits() != op.getNumTargets()) {
      return failure();
    }

    // Control does not change an identity gate or barrier.
    if (isa<IdOp, BarrierOp>(innerOp)) {
      auto* body = op.getBody();
      auto* terminator = body->getTerminator();
      // Controls are pass-through results outside the body yield, so the
      // generic inlineModifierBody result mapping does not apply here.
      SmallVector<Value> outputs(op.getControlsIn());
      llvm::append_range(outputs, terminator->getOperands());
      rewriter.inlineBlockBefore(body, op, op.getTargetsIn());
      rewriter.eraseOp(terminator);
      rewriter.replaceOp(op, outputs);
      return success();
    }

    // The remaining code explicitly handles GPhaseOp and nothing else
    auto gPhaseOp = dyn_cast<GPhaseOp>(innerOp);
    if (!gPhaseOp) {
      return failure();
    }

    mqt::hoistSupportingOpsBefore(*op.getBody(), gPhaseOp, op, rewriter);

    // Special case for single control: replace with a single POp
    if (op.getNumControls() == 1) {
      auto pOp = POp::create(rewriter, op.getLoc(), op.getInputControl(0),
                             gPhaseOp.getTheta());
      // The phase acts only on the control; every target passes through.
      SmallVector<Value> outputs{pOp.getOutputQubit(0)};
      llvm::append_range(outputs, op.getTargetsIn());
      rewriter.replaceOp(op, outputs);
      return success();
    }

    // The last control becomes the phase target, retaining its result position.
    rewriter.replaceOpWithNewOp<CtrlOp>(
        op, op.getControlsIn().drop_back(), op.getControlsIn().back(),
        [&](Value target) -> Value {
          return POp::create(rewriter, gPhaseOp.getLoc(), target,
                             gPhaseOp.getTheta())
              .getResult();
        });

    return success();
  }
};

/// Drop the target qubits that the body does not use.
struct DropUnusedTargets final : OpRewritePattern<CtrlOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(CtrlOp op,
                                PatternRewriter& rewriter) const override {
    auto* body = op.getBody();
    const auto used = qco::detail::getUsedQubitIndices(*body);
    if (used.size() == op.getNumTargets()) {
      return failure();
    }

    const auto targets = llvm::map_to_vector(
        used, [&](const size_t index) { return op.getTargetsIn()[index]; });
    auto newOp =
        CtrlOp::create(rewriter, op.getLoc(), op.getControlsIn(), targets,
                       [&](ValueRange args) -> SmallVector<Value> {
                         return qco::detail::inlineNarrowedBody(
                             *body, op.getTargetsIn(), used, args, rewriter);
                       });

    SmallVector<Value> results(newOp.getControlsOut());
    llvm::append_range(results,
                       qco::detail::restoreUnusedQubits(op.getTargetsIn(), used,
                                                        newOp.getTargetsOut()));
    rewriter.replaceOp(op, results);
    return success();
  }
};

} // namespace

size_t CtrlOp::getNumBodyUnitaries() {
  return mqt::getNumBodyUnitaries<UnitaryOpInterface>(*getBody());
}

UnitaryOpInterface CtrlOp::getBodyUnitary(const size_t i) {
  return mqt::getBodyUnitary<UnitaryOpInterface>(*getBody(), i);
}

Value CtrlOp::getInputForOutput(Value output) {
  if (auto result = dyn_cast<OpResult>(output);
      result && result.getOwner() == getOperation()) {
    return getInputQubit(result.getResultNumber());
  }
  llvm::reportFatalUsageError("Given qubit is not an output of the operation");
}

Value CtrlOp::getOutputForInput(Value input) {
  for (auto [in, out] : llvm::zip_equal(getInputQubits(), getOutputQubits())) {
    if (in == input) {
      return out;
    }
  }
  llvm::reportFatalUsageError("Given qubit is not an input of the operation");
}

void CtrlOp::build(OpBuilder& odsBuilder, OperationState& odsState,
                   ValueRange controls, ValueRange targets,
                   function_ref<SmallVector<Value>(ValueRange)> bodyBuilder) {
  build(odsBuilder, odsState, controls, targets);
  mqt::buildModifierBody<QubitType>(odsBuilder, odsState, targets.size(),
                                    [&](OpBuilder& builder, Block& block) {
                                      YieldOp::create(
                                          builder, odsState.location,
                                          bodyBuilder(block.getArguments()));
                                    });
}

void CtrlOp::build(OpBuilder& odsBuilder, OperationState& odsState,
                   ValueRange controls, Value target,
                   function_ref<Value(Value)> bodyBuilder) {
  build(odsBuilder, odsState, controls.getTypes(), target.getType(), controls,
        target);
  mqt::buildModifierBody<QubitType>(
      odsBuilder, odsState, 1, [&](OpBuilder& builder, Block& block) {
        YieldOp::create(builder, odsState.location,
                        bodyBuilder(block.getArgument(0)));
      });
}

void CtrlOp::build(OpBuilder& odsBuilder, OperationState& odsState,
                   Value control, Value target,
                   function_ref<Value(Value)> bodyBuilder) {
  build(odsBuilder, odsState, ValueRange{control}, target, bodyBuilder);
}

LogicalResult CtrlOp::verifyRegions() {
  if (getControlsIn().size() != getControlsOut().size()) {
    return emitOpError("number of output controls must match input controls");
  }
  return detail::verifyModifierBody(getOperation(), *getBody());
}

void CtrlOp::getLoweringPatterns(RewritePatternSet& results,
                                 MLIRContext* context) {
  results.add<MergeNestedCtrl, ReduceCtrl>(context);
  getCanonicalizationPatterns(results, context);
}

bool CtrlOp::hasCompileTimeKnownUnitaryMatrix() {
  return all_of(getBody()->getOps<UnitaryOpInterface>(),
                [](UnitaryOpInterface op) {
                  return op.hasCompileTimeKnownUnitaryMatrix();
                });
}

std::optional<DynamicMatrix> CtrlOp::getUnitaryMatrix() {
  if (getNumQubits() > kMaxModifierTargetQubits) {
    return std::nullopt;
  }

  const auto numControls = getNumControls();

  // Build `I_{2^controls} ⊗ U` by placing the target block in the bottom-right
  // corner of a `2^controls * targetDim` identity.
  const auto controlledMatrix =
      [numControls](const int64_t targetDim,
                    const auto& targetBlock) -> DynamicMatrix {
    auto matrix = DynamicMatrix::identity(static_cast<int64_t>(
        (1ULL << numControls) * static_cast<size_t>(targetDim)));
    matrix.setBottomRightCorner(targetBlock);
    return matrix;
  };

  if (const auto composed = composeBodyMatrix(*getBody(), getNumTargets())) {
    return controlledMatrix(composed->rows(), *composed);
  }

  return std::nullopt;
}

void CtrlOp::getCanonicalizationPatterns(RewritePatternSet& results,
                                         MLIRContext* context) {
  results.add(mqt::eraseEmptyModifier<UnitaryOpInterface, CtrlOp>);
  results.add<DropUnusedTargets>(context);
}

void CtrlOp::getOptimizationPatterns(RewritePatternSet& results,
                                     MLIRContext* context) {
  getLoweringPatterns(results, context);
  results.add<SimplifyAdjacentControls>(context);
}
