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
#include "mqt/Dialect/QC/IR/QCDialect.h"
#include "mqt/Dialect/QC/IR/QCInterfaces.h"
#include "mqt/Dialect/QC/IR/QCOps.h"

#include "ModifierUtils.h"

#include "mlir/IR/Block.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/SmallVectorExtras.h"

#include <cassert>
#include <cstddef>
#include <tuple>

using namespace mlir;
using namespace mlir::qc;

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

    // The inner control's controls and targets are block arguments aliasing the
    // inverse modifier's qubits. Pull the controls out to a new control
    // modifier and wrap the inner body in an inverse modifier whose block
    // arguments match the inner targets, so the inner body is reused verbatim.
    auto outerQubits = op.getQubits();
    const auto controls =
        llvm::map_to_vector(innerCtrlOp.getControls(), [&](Value c) {
          return mqt::getValueFromBlockArgument(c, outerQubits);
        });
    const auto targets =
        llvm::map_to_vector(innerCtrlOp.getTargets(), [&](Value t) {
          return mqt::getValueFromBlockArgument(t, outerQubits);
        });

    mqt::hoistSupportingOpsBefore(*op.getBody(), innerCtrlOp, op, rewriter);

    rewriter.replaceOpWithNewOp<CtrlOp>(
        op, controls, targets, [&](ValueRange targetArgs) {
          InvOp::create(rewriter, op.getLoc(), targetArgs,
                        [&](ValueRange invArgs) {
                          std::ignore = mqt::inlineBodyReturningYields(
                              *innerCtrlOp.getBody(), invArgs, rewriter);
                        });
        });

    return success();
  }
};

/// Drop the qubits that the body does not use.
struct DropUnusedInvQubits final : OpRewritePattern<InvOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(InvOp op,
                                PatternRewriter& rewriter) const override {
    auto* body = op.getBody();
    auto qubits = op.getQubits();
    return qc::detail::dropUnusedQubits(
        op, *body, qubits,
        [&](ValueRange narrowedQubits, ArrayRef<size_t> used) {
          InvOp::create(rewriter, op.getLoc(), narrowedQubits,
                        [&](ValueRange args) {
                          qc::detail::inlineNarrowedBody(*body, qubits, used,
                                                         args, rewriter);
                        });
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

void InvOp::build(OpBuilder& odsBuilder, OperationState& odsState,
                  ValueRange qubits,
                  const function_ref<void(ValueRange)>& body) {
  build(odsBuilder, odsState, qubits);
  mqt::buildModifierBody<QubitType>(odsBuilder, odsState, qubits.size(),
                                    [&](OpBuilder& builder, Block& block) {
                                      body(block.getArguments());
                                      YieldOp::create(builder,
                                                      odsState.location);
                                    });
}

void InvOp::build(OpBuilder& odsBuilder, OperationState& odsState, Value qubit,
                  const function_ref<void(Value)>& bodyBuilder) {
  odsState.addOperands(qubit);
  odsState.addRegion();
  mqt::buildModifierBody<QubitType>(
      odsBuilder, odsState, 1, [&](OpBuilder& builder, Block& block) {
        bodyBuilder(block.getArgument(0));
        YieldOp::create(builder, odsState.location);
      });
}

LogicalResult InvOp::verify() {
  return detail::verifyModifierBody(getOperation(), *getBody());
}

void InvOp::getLoweringPatterns(RewritePatternSet& results,
                                MLIRContext* context) {
  results.add<mqt::CancelNestedInv<detail::PatternOps>, MoveCtrlOutsideInv,
              mqt::InvPowToNegPow<detail::PatternOps>,
              mqt::InlineSelfAdjoint<detail::PatternOps>,
              mqt::ReplaceWithKnownGates<detail::PatternOps>>(context);
  getCanonicalizationPatterns(results, context);
}

void InvOp::getCanonicalizationPatterns(RewritePatternSet& results,
                                        MLIRContext* context) {
  results.add(mqt::eraseEmptyModifier<UnitaryOpInterface, InvOp>);
  results.add<DropUnusedInvQubits>(context);
}
