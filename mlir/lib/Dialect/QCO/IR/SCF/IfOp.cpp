/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/QCOUtils.h"

#include "RemoveUnusedClassicalResults.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <utility>

using namespace mlir;
using namespace mlir::qco;

void IfOp::build(OpBuilder& odsBuilder, OperationState& odsState,
                 Value condition, ValueRange qubits,
                 function_ref<SmallVector<Value>(ValueRange)> thenBuilder,
                 function_ref<SmallVector<Value>(ValueRange)> elseBuilder) {
  // Build the empty operation
  build(odsBuilder, odsState, TypeRange{}, qubits.getTypes(), condition,
        qubits);

  // Add the blocks to the regions
  auto& thenBlock = odsState.regions.front()->emplaceBlock();
  auto& elseBlock = odsState.regions.back()->emplaceBlock();

  const OpBuilder::InsertionGuard guard(odsBuilder);
  // Add the block arguments and insert the yield operation
  thenBlock.addArguments(qubits.getTypes(),
                         SmallVector(qubits.size(), odsState.location));
  odsBuilder.setInsertionPointToStart(&thenBlock);
  YieldOp::create(odsBuilder, odsState.location,
                  thenBuilder(thenBlock.getArguments()));
  elseBlock.addArguments(qubits.getTypes(),
                         SmallVector(qubits.size(), odsState.location));
  odsBuilder.setInsertionPointToStart(&elseBlock);
  if (elseBuilder) {
    YieldOp::create(odsBuilder, odsState.location,
                    elseBuilder(elseBlock.getArguments()));
  } else {
    YieldOp::create(odsBuilder, odsState.location, elseBlock.getArguments());
  }
}

void IfOp::build(OpBuilder& odsBuilder, OperationState& odsState,
                 Value condition, Value input,
                 function_ref<Value(Value)> thenBuilder,
                 function_ref<Value(Value)> elseBuilder) {
  const SmallVector<Type> linearResultTypes{input.getType()};
  build(odsBuilder, odsState, TypeRange{}, linearResultTypes, condition, input);

  auto& thenBlock = odsState.regions.front()->emplaceBlock();
  auto& elseBlock = odsState.regions.back()->emplaceBlock();

  const OpBuilder::InsertionGuard guard(odsBuilder);
  const auto location = odsState.location;
  auto thenArgument = thenBlock.addArgument(input.getType(), location);
  odsBuilder.setInsertionPointToStart(&thenBlock);
  YieldOp::create(odsBuilder, location, thenBuilder(thenArgument));

  auto elseArgument = elseBlock.addArgument(input.getType(), location);
  odsBuilder.setInsertionPointToStart(&elseBlock);
  YieldOp::create(odsBuilder, location,
                  elseBuilder ? elseBuilder(elseArgument) : elseArgument);
}

// Adjusted from
// https://github.com/llvm/llvm-project/blob/llvmorg-23.1.0/mlir/lib/Dialect/SCF/IR/SCF.cpp

void IfOp::getSuccessorRegions(RegionBranchPoint point,
                               SmallVectorImpl<RegionSuccessor>& regions) {
  // The `then` and the `else` region branch back to the parent operation or
  // one of the recursive parent operations (early exit case).
  if (!point.isParent()) {
    regions.push_back(RegionSuccessor(getOperation()));
    return;
  }

  regions.push_back(RegionSuccessor(&getThenRegion()));

  regions.push_back(RegionSuccessor(&getElseRegion()));
}

void IfOp::getEntrySuccessorRegions(ArrayRef<Attribute> operands,
                                    SmallVectorImpl<RegionSuccessor>& regions) {
  FoldAdaptor adaptor(operands, *this);
  auto boolAttr = dyn_cast_or_null<BoolAttr>(adaptor.getCondition());
  if (!boolAttr || boolAttr.getValue()) {
    regions.push_back(RegionSuccessor(&getThenRegion()));
  }

  if (!boolAttr || !boolAttr.getValue()) {
    regions.push_back(RegionSuccessor(&getElseRegion()));
  }
}

ValueRange IfOp::getSuccessorInputs(RegionSuccessor successor) {
  if (successor.isOperation()) {
    return getResults();
  }
  return successor.getSuccessor()->getArguments();
}

OperandRange IfOp::getEntrySuccessorOperands(RegionSuccessor /*successor*/) {
  return getQubits();
}
void IfOp::getRegionInvocationBounds(
    ArrayRef<Attribute> operands,
    SmallVectorImpl<InvocationBounds>& invocationBounds) {
  if (auto cond = dyn_cast_or_null<BoolAttr>(operands[0])) {
    // If the condition is known, then one region is known to be executed once
    // and the other zero times.
    invocationBounds.emplace_back(0, cond.getValue() ? 1 : 0);
    invocationBounds.emplace_back(0, cond.getValue() ? 0 : 1);
  } else {
    // Non-constant condition. Each region may be executed 0 or 1 times.
    invocationBounds.assign(2, {0, 1});
  }
}

/// Replace an operation with the contents of a single-block region.
///
/// Use the block terminator operands to replace the operation results.
static void replaceOpWithRegion(PatternRewriter& rewriter, Operation* op,
                                Region& region, ValueRange blockArgs = {}) {
  assert(llvm::hasSingleElement(region) && "expected single-region block");
  Block* block = &region.front();
  Operation* terminator = block->getTerminator();
  auto results = terminator->getOperands();
  rewriter.inlineBlockBefore(block, op, blockArgs);
  rewriter.replaceOp(op, results);
  rewriter.eraseOp(terminator);
}

namespace {

/// Replace an if with a static condition by its selected branch.
struct RemoveStaticCondition : public OpRewritePattern<IfOp> {
  using OpRewritePattern<IfOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(IfOp op,
                                PatternRewriter& rewriter) const override {
    BoolAttr condition;
    if (!matchPattern(op.getCondition(), m_Constant(&condition))) {
      return failure();
    }

    if (condition.getValue()) {
      replaceOpWithRegion(rewriter, op, op.getThenRegion(), op.getQubits());
    } else {
      replaceOpWithRegion(rewriter, op, op.getElseRegion(), op.getQubits());
    }

    return success();
  }
};

/// Remove branches that only forward their input quantum values.
struct RemoveIdentityBranches : public OpRewritePattern<IfOp> {
  using OpRewritePattern<IfOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(IfOp op,
                                PatternRewriter& rewriter) const override {
    for (Block* block : {op.thenBlock(), op.elseBlock()}) {
      if (!llvm::hasSingleElement(*block) ||
          !llvm::equal(block->getTerminator()->getOperands(),
                       block->getArguments())) {
        return failure();
      }
    }
    rewriter.replaceOp(op, op.getQubits());
    return success();
  }
};

/// Forward redundant classical results.
///
/// Replace a result with a value yielded by both branches or with an earlier
/// result whose pair of yielded values is identical. A separate pattern removes
/// unused results. Linear results retain their explicit quantum dataflow.
struct ForwardClassicalResults : public OpRewritePattern<IfOp> {
  using OpRewritePattern<IfOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(IfOp op,
                                PatternRewriter& rewriter) const override {
    auto classicalResults = op.getClassicalResults();
    if (classicalResults.empty()) {
      return failure();
    }

    auto thenValues =
        op.thenYield().getTargets().take_front(classicalResults.size());
    auto elseValues =
        op.elseYield().getTargets().take_front(classicalResults.size());

    DenseMap<std::pair<Value, Value>, Value> representatives;
    bool changed = false;
    for (auto [index, result] : llvm::enumerate(classicalResults)) {
      Value replacement;
      if (thenValues[index] == elseValues[index]) {
        replacement = thenValues[index];
      } else {
        auto [representative, inserted] = representatives.try_emplace(
            std::pair{thenValues[index], elseValues[index]}, result);
        if (!inserted) {
          replacement = representative->second;
        }
      }

      if (replacement && !result.use_empty()) {
        rewriter.replaceAllUsesWith(result, replacement);
        changed = true;
      }
    }
    return success(changed);
  }
};

} // namespace

void IfOp::getCanonicalizationPatterns(RewritePatternSet& results,
                                       MLIRContext* context) {
  populateFoldStaticIfPatterns(results);
  results.add<RemoveIdentityBranches, ForwardClassicalResults>(context);
  results.add(removeUnusedClassicalResults<IfOp>);
}

void mlir::qco::populateFoldStaticIfPatterns(RewritePatternSet& patterns) {
  patterns.add<RemoveStaticCondition>(patterns.getContext());
}

LogicalResult IfOp::verify() {
  auto inputQubits = getQubits();
  const auto numInputQubits = inputQubits.size();
  auto outputQubits = getLinearResults();
  const auto numOutputQubits = outputQubits.size();

  const auto numThenArgs = thenBlock()->getNumArguments();
  const auto numElseArgs = elseBlock()->getNumArguments();

  if (numThenArgs != numElseArgs) {
    return emitOpError(
        "Both regions must have the same number of qubits as arguments.");
  }
  if (numThenArgs != numInputQubits) {
    return emitOpError("Both regions must have the same number of qubits as "
                       "arguments as the number of input qubits");
  }
  if (numInputQubits != numOutputQubits) {
    return emitOpError("Operation must return the same number of qubits as the "
                       "number of input qubits.");
  }
  for (Type type : getClassicalResults().getTypes()) {
    if (isLinearQubitType(type)) {
      return emitOpError("classical results must not use QCO linear types");
    }
  }
  for (auto [inputQubitType, outputQubitType] :
       llvm::zip_equal(inputQubits.getTypes(), outputQubits.getTypes())) {
    if (inputQubitType != outputQubitType) {
      return emitOpError("Operation must return the same qubit types as its "
                         "input qubit types.");
    }
  }
  for (const auto [inputType, thenType, elseType] :
       llvm::zip_equal(inputQubits.getTypes(), thenBlock()->getArgumentTypes(),
                       elseBlock()->getArgumentTypes())) {
    if (inputType != thenType || inputType != elseType) {
      return emitOpError(
          "branch argument types must match the input qubit types");
    }
  }
  SmallPtrSet<Value, 4> uniqueQubitsIn;
  for (auto qubit : inputQubits) {
    if (!uniqueQubitsIn.insert(qubit).second) {
      return emitOpError("Input qubits must be unique.");
    }
  }

  return success();
}

OpResult IfOp::getTiedResult(OpOperand* qubit) {
  if (qubit->getOwner() != getOperation() || qubit->getOperandNumber() == 0) {
    return {};
  }
  // Because the first operand is the if-condition, subtract one.
  return getLinearResults()[qubit->getOperandNumber() - 1];
}

Value IfOp::getInputForOutput(Value output) {
  if (auto result = dyn_cast<OpResult>(output)) {
    return getTiedQubit(result)->get();
  }
  return {};
}

Value IfOp::getOutputForInput(Value input) {
  return getTiedResult(&*input.use_begin());
}

OpOperand* IfOp::getTiedQubit(OpResult result) {
  if (result.getDefiningOp() != getOperation()) {
    return nullptr;
  }
  const auto numClassicalResults = getClassicalResults().size();
  if (result.getResultNumber() < numClassicalResults) {
    return nullptr;
  }
  return &getQubitsMutable()[result.getResultNumber() - numClassicalResults];
}

BlockArgument IfOp::getTiedThenBlockArgument(OpOperand* qubit) {
  if (qubit->getOwner() != getOperation() || qubit->getOperandNumber() == 0) {
    return {};
  }
  // Because the first operand is the if-condition, subtract one.
  return thenBlock()->getArguments()[qubit->getOperandNumber() - 1];
}

BlockArgument IfOp::getTiedElseBlockArgument(OpOperand* qubit) {
  if (qubit->getOwner() != getOperation() || qubit->getOperandNumber() == 0) {
    return {};
  }
  // Because the first operand is the if-condition, subtract one.
  return elseBlock()->getArguments()[qubit->getOperandNumber() - 1];
}

OpOperand* IfOp::getTiedThenYieldedValue(BlockArgument bbArg) {
  if (bbArg.getOwner() != thenBlock()) {
    return nullptr;
  }
  return &thenYield().getTargetsMutable()[getClassicalResults().size() +
                                          bbArg.getArgNumber()];
}

OpOperand* IfOp::getTiedElseYieldedValue(BlockArgument bbArg) {
  if (bbArg.getOwner() != elseBlock()) {
    return nullptr;
  }
  return &elseYield().getTargetsMutable()[getClassicalResults().size() +
                                          bbArg.getArgNumber()];
}

IfOp IfOp::replaceWithAdditionalQubits(RewriterBase& rewriter,
                                       ValueRange addons) {
  if (addons.empty()) {
    return *this;
  }

  auto qubits = getQubits();

  SmallVector<Value> newQubits;
  newQubits.reserve(qubits.size() + addons.size());
  newQubits.append(qubits.begin(), qubits.end());
  newQubits.append(addons.begin(), addons.end());
  const auto allQubitTypes = ValueRange(newQubits).getTypes();

  auto newIfOp =
      create(rewriter, getLoc(), getClassicalResults().getTypes(),
             ValueRange(newQubits).getTypes(), getCondition(), newQubits);

  const auto rewriteRegion = [&](Region& oldRegion, Region& newRegion) {
    auto* oldBlock = &oldRegion.front();
    const auto numOldArgs = oldBlock->getNumArguments();
    auto* newBlock =
        rewriter.createBlock(&newRegion, {}, allQubitTypes,
                             SmallVector<Location>(newQubits.size(), getLoc()));
    const auto oldArgs = newBlock->getArguments().take_front(numOldArgs);
    const auto addonArgs = newBlock->getArguments().drop_front(numOldArgs);

    rewriter.mergeBlocks(oldBlock, newBlock, oldArgs);

    auto yield = cast<YieldOp>(newBlock->getTerminator());
    SmallVector<Value> yieldedValues;
    yieldedValues.reserve(yield.getTargets().size() + addons.size());
    yieldedValues.append(yield.getTargets().begin(), yield.getTargets().end());
    yieldedValues.append(addonArgs.begin(), addonArgs.end());
    rewriter.replaceOpWithNewOp<YieldOp>(yield, yieldedValues);
  };

  rewriteRegion(getThenRegion(), newIfOp.getThenRegion());
  rewriteRegion(getElseRegion(), newIfOp.getElseRegion());

  rewriter.replaceOp(*this, newIfOp.getResults().take_front(getNumResults()));

  return newIfOp;
}
