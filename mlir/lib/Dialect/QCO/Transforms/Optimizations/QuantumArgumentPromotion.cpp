/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Dialect/QCO/IR/QCODialect.h"
#include "mqt/Dialect/QCO/Transforms/Passes.h"
#include "mqt/Dialect/QCO/Utils/LinearityUtils.h"
#include "mqt/Dialect/QTensor/IR/QTensorDialect.h"
#include "mqt/Dialect/QTensor/IR/QTensorOps.h"

#include "DirectCallUtils.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <cstdint>
#include <optional>
#include <utility>

namespace mlir::qco {

#define GEN_PASS_DEF_QUANTUMARGUMENTPROMOTION
#include "mqt/Dialect/QCO/Transforms/Passes.h.inc"

namespace {
struct Slot {
  qtensor::ExtractOp extract;
  qtensor::InsertOp insert;
  int64_t index;
};

struct Promotion {
  SmallVector<Slot> slots;
  unsigned resultIndex;
};
} // namespace

/// Only constant slots restored to the same register can cross the boundary.
static std::optional<Promotion>
analyzeArgument(BlockArgument argument, const DenseMap<Value, Value>& origins) {
  SmallVector<Slot> slots;
  DenseMap<Value, unsigned> extracts;
  DenseSet<int64_t> indices;
  unsigned repaired = 0;
  auto tensor = Value(argument);
  while (tensor.hasOneUse()) {
    auto& use = *tensor.use_begin();
    if (auto extract = dyn_cast<qtensor::ExtractOp>(use.getOwner())) {
      auto index = getConstantIntValue(extract.getIndex());
      if (!index || !indices.insert(*index).second) {
        return {};
      }
      extracts.try_emplace(extract.getResult(), slots.size());
      slots.push_back({extract, {}, *index});
      tensor = extract.getOutTensor();
    } else if (auto insert = dyn_cast<qtensor::InsertOp>(use.getOwner())) {
      auto scalar = insert.getScalar();
      auto source = origins.lookup(scalar);
      auto match = extracts.find(source ? source : scalar);
      if (match == extracts.end() ||
          getConstantIntValue(insert.getIndex()) !=
              slots[match->second].index ||
          slots[match->second].insert) {
        return {};
      }
      slots[match->second].insert = insert;
      ++repaired;
      tensor = insert.getResult();
    } else if (isa<func::ReturnOp>(use.getOwner()) && !slots.empty() &&
               slots.size() == repaired) {
      return Promotion{std::move(slots), use.getOperandNumber()};
    } else {
      return {};
    }
  }
  return {};
}

static LogicalResult promoteArgument(func::FuncOp function, BlockArgument arg,
                                     Promotion& promotion, func::CallOp& call) {
  const auto argIndex = arg.getArgNumber();
  const auto resultIndex = promotion.resultIndex;
  const auto width = promotion.slots.size();
  auto qubitType = cast<RankedTensorType>(arg.getType()).getElementType();
  SmallVector<Type> types(width, qubitType);
  SmallVector<DictionaryAttr> attrs(width);
  SmallVector<Location> locs(width, arg.getLoc());
  if (failed(function.insertArguments(
          SmallVector<unsigned>(width, argIndex + 1), types, attrs, locs)) ||
      failed(function.insertResults(
          SmallVector<unsigned>(width, resultIndex + 1), types, attrs))) {
    return failure();
  }

  auto returnOp =
      cast<func::ReturnOp>(function.getBody().front().getTerminator());
  SmallVector<Value> returned(returnOp.getOperands().take_front(resultIndex));
  for (auto [offset, slot] : llvm::enumerate(promotion.slots)) {
    slot.extract.getResult().replaceAllUsesWith(
        function.getArgument(argIndex + 1 + offset));
    returned.push_back(slot.insert.getScalar());
    slot.extract.getOutTensor().replaceAllUsesWith(slot.extract.getTensor());
    slot.insert.getResult().replaceAllUsesWith(slot.insert.getDest());
    slot.insert.erase();
    slot.extract.erase();
  }
  llvm::append_range(returned,
                     returnOp.getOperands().drop_front(resultIndex + 1));
  returnOp->setOperands(returned);
  if (failed(function.eraseArgument(argIndex)) ||
      failed(function.eraseResult(resultIndex))) {
    return failure();
  }

  OpBuilder builder(call);
  auto loc = call.getLoc();
  Value tensor = call.getOperand(argIndex);
  SmallVector<Value> operands(call.getOperands().take_front(argIndex));
  SmallVector<Value> indices;
  for (auto& slot : promotion.slots) {
    Value index = arith::ConstantIndexOp::create(builder, loc, slot.index);
    indices.push_back(index);
    auto extract = qtensor::ExtractOp::create(builder, loc, tensor, index);
    tensor = extract.getOutTensor();
    operands.push_back(extract.getResult());
  }
  llvm::append_range(operands, call.getOperands().drop_front(argIndex + 1));
  auto replacement = func::CallOp::create(builder, loc, function, operands);
  replacement->setAttrs(call->getAttrs());
  for (auto [result, index] : llvm::zip_equal(
           replacement.getResults().slice(resultIndex, width), indices)) {
    tensor = qtensor::InsertOp::create(builder, loc, result, tensor, index);
  }
  SmallVector<Value> results(replacement.getResults().take_front(resultIndex));
  results.push_back(tensor);
  llvm::append_range(results,
                     replacement.getResults().drop_front(resultIndex + width));
  call->replaceAllUsesWith(results);
  call.erase();
  call = replacement;
  return success();
}

namespace {
struct QuantumArgumentPromotion final
    : impl::QuantumArgumentPromotionBase<QuantumArgumentPromotion> {
  using impl::QuantumArgumentPromotionBase<
      QuantumArgumentPromotion>::QuantumArgumentPromotionBase;

protected:
  void runOnOperation() override {
    auto moduleOp = getOperation();
    DirectCallInventory callSites(moduleOp);
    // Visit the module's functions in symbol order without crossing into
    // nested symbol tables.
    for (auto function : moduleOp.getOps<func::FuncOp>()) {
      if (!function.isPrivate() || function.isDeclaration() ||
          !function.getBody().hasOneBlock() ||
          llvm::none_of(function.getArgumentTypes(), [](Type type) {
            auto tensor = dyn_cast<RankedTensorType>(type);
            return tensor && isa<QubitType>(tensor.getElementType());
          })) {
        continue;
      }

      auto calls = callSites.getCalls(function);
      if (calls.size() != 1) {
        continue;
      }
      auto call = calls.front();

      DenseMap<Value, Value> origins;
      if (failed(qco::verifyLinearity(function, origins))) {
        return signalPassFailure();
      }
      // Walk right to left so earlier argument and result indices stay stable.
      for (unsigned index = function.getNumArguments(); index > 0; --index) {
        auto arg = function.getArgument(index - 1);
        auto tensor = dyn_cast<RankedTensorType>(arg.getType());
        auto attributes = function.getArgAttrDict(index - 1);
        if (!tensor || !isa<QubitType>(tensor.getElementType()) ||
            (attributes && !attributes.empty())) {
          continue;
        }
        auto promotion = analyzeArgument(arg, origins);
        if (!promotion ||
            !function.getResultAttrs(promotion->resultIndex).empty()) {
          continue;
        }
        // An eligible tensor chain cannot use a call on this tensor. Rewriting
        // earlier calls can change scalar SSA values, so refresh origins.
        if (failed(promoteArgument(function, arg, *promotion, call))) {
          return signalPassFailure();
        }
        if (index > 1 && failed(qco::verifyLinearity(function, origins))) {
          return signalPassFailure();
        }
      }
    }
  }
};
} // namespace

} // namespace mlir::qco
