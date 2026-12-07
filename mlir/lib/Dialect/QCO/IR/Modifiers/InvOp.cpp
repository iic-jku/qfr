/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Dialect/MQT/Utils/ModifierPatterns.h"
#include "mqt/Dialect/MQT/Utils/Modifiers.h"
#include "mqt/Dialect/QCO/IR/QCODialect.h"
#include "mqt/Dialect/QCO/IR/QCOInterfaces.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/QCOUtils.h"
#include "mqt/Dialect/QCO/Utils/Matrix.h"

#include "ModifierUtils.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/SmallVectorExtras.h"
#include "llvm/Support/ErrorHandling.h"

#include <cassert>
#include <cstddef>
#include <optional>

using namespace mlir;
using namespace mlir::qco;

namespace {

/// Move nested control modifiers outside, i.e., `inv(ctrl(x)) → ctrl(inv(x))`.
struct MoveCtrlOutsideInv final : OpRewritePattern<InvOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(InvOp op,
                                PatternRewriter& rewriter) const override {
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
    if (innerCtrlOp.getNumQubits() != op.getNumQubits()) {
      return failure();
    }

    // inv(ctrl(x)) == ctrl(inv(x)). The inner control's controls and targets
    // are block arguments aliasing the inverse modifier's qubits. Pull the
    // controls out to a new control modifier and wrap the inner body in an
    // inverse modifier whose block arguments match the inner targets, so the
    // inner body is reused verbatim.
    auto outerQubits = op.getQubitsIn();
    const auto controls =
        llvm::map_to_vector(innerCtrlOp.getControlsIn(), [&](Value c) {
          return mqt::getValueFromBlockArgument(c, outerQubits);
        });
    const auto targets =
        llvm::map_to_vector(innerCtrlOp.getTargetsIn(), [&](Value t) {
          return mqt::getValueFromBlockArgument(t, outerQubits);
        });

    mqt::hoistSupportingOpsBefore(*op.getBody(), innerCtrlOp, op, rewriter);

    auto newCtrl =
        CtrlOp::create(rewriter, op.getLoc(), controls, targets,
                       [&](ValueRange targetArgs) -> SmallVector<Value> {
                         auto innerInv = InvOp::create(
                             rewriter, op.getLoc(), targetArgs,
                             [&](ValueRange invArgs) -> SmallVector<Value> {
                               return mqt::inlineBodyReturningYields(
                                   *innerCtrlOp.getBody(), invArgs, rewriter);
                             });
                         return innerInv.getResults();
                       });

    // Each qubit output of the inverse modifier follows its input qubit to the
    // corresponding output of the new control modifier.
    qco::detail::replacePermutedModifier(op, newCtrl, rewriter);
    return success();
  }
};

/// Drop the qubits that the body does not use.
struct DropUnusedInvQubits final : OpRewritePattern<InvOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(InvOp op,
                                PatternRewriter& rewriter) const override {
    auto* body = op.getBody();
    auto qubits = op.getQubitsIn();
    return qco::detail::dropUnusedQubits(
        op, *body, qubits,
        [&](ValueRange narrowedQubits, ArrayRef<size_t> used) -> Operation* {
          auto newOp =
              InvOp::create(rewriter, op.getLoc(), narrowedQubits,
                            [&](ValueRange args) -> SmallVector<Value> {
                              return qco::detail::inlineNarrowedBody(
                                  *body, qubits, used, args, rewriter);
                            });
          return newOp;
        },
        rewriter);
  }
};

} // namespace

size_t InvOp::getNumBodyUnitaries() {
  return mqt::getNumBodyUnitaries<UnitaryOpInterface>(*getBody());
}

UnitaryOpInterface InvOp::getBodyUnitary(const size_t i) {
  return mqt::getBodyUnitary<UnitaryOpInterface>(*getBody(), i);
}

Value InvOp::getInputForOutput(Value output) {
  if (auto result = dyn_cast<OpResult>(output);
      result && result.getOwner() == getOperation()) {
    return getInputQubit(result.getResultNumber());
  }
  llvm::reportFatalUsageError("Given qubit is not an output of the operation");
}

Value InvOp::getOutputForInput(Value input) {
  for (auto [in, out] : llvm::zip_equal(getInputQubits(), getOutputQubits())) {
    if (in == input) {
      return out;
    }
  }
  llvm::reportFatalUsageError("Given qubit is not an input of the operation");
}

void InvOp::build(OpBuilder& odsBuilder, OperationState& odsState,
                  ValueRange qubits,
                  function_ref<SmallVector<Value>(ValueRange)> bodyBuilder) {
  build(odsBuilder, odsState, qubits);
  mqt::buildModifierBody<QubitType>(odsBuilder, odsState, qubits.size(),
                                    [&](OpBuilder& builder, Block& block) {
                                      YieldOp::create(
                                          builder, odsState.location,
                                          bodyBuilder(block.getArguments()));
                                    });
}

void InvOp::build(OpBuilder& odsBuilder, OperationState& odsState, Value qubit,
                  function_ref<Value(Value)> bodyBuilder) {
  build(odsBuilder, odsState, qubit.getType(), qubit);
  mqt::buildModifierBody<QubitType>(
      odsBuilder, odsState, 1, [&](OpBuilder& builder, Block& block) {
        YieldOp::create(builder, odsState.location,
                        bodyBuilder(block.getArgument(0)));
      });
}

LogicalResult InvOp::verifyRegions() {
  return detail::verifyModifierBody(getOperation(), *getBody());
}

void InvOp::getLoweringPatterns(RewritePatternSet& results,
                                MLIRContext* context) {
  results.add<MoveCtrlOutsideInv, mqt::InvPowToNegPow<detail::PatternOps>,
              mqt::InlineSelfAdjoint<detail::PatternOps>,
              mqt::ReplaceWithKnownGates<detail::PatternOps>,
              mqt::CancelNestedInv<detail::PatternOps>>(context);
  getCanonicalizationPatterns(results, context);
}

bool InvOp::hasCompileTimeKnownUnitaryMatrix() {
  return all_of(getBody()->getOps<UnitaryOpInterface>(),
                [](UnitaryOpInterface op) {
                  return op.hasCompileTimeKnownUnitaryMatrix();
                });
}

std::optional<DynamicMatrix> InvOp::getUnitaryMatrix() {
  if (const auto composed = composeBodyMatrix(*getBody(), getNumTargets())) {
    return composed->adjoint();
  }
  return std::nullopt;
}

void InvOp::getCanonicalizationPatterns(RewritePatternSet& results,
                                        MLIRContext* context) {
  results.add(mqt::eraseEmptyModifier<UnitaryOpInterface, InvOp>);
  results.add<DropUnusedInvQubits>(context);
}
