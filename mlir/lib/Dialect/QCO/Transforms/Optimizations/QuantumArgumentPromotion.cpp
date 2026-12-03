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
#include "mlir/IR/Operation.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>

namespace mlir::qco {

#define GEN_PASS_DEF_QUANTUMARGUMENTPROMOTION
#include "mqt/Dialect/QCO/Transforms/Passes.h.inc"

namespace {
struct Access {
  qtensor::ExtractOp extract;
  qtensor::InsertOp insert;
};

struct Slot {
  int64_t index;
  SmallVector<Access, 1> accesses;
  Value callerIndex;
};

struct Promotion {
  SmallVector<Slot> slots;
  unsigned resultIndex;
};
} // namespace

/// Only constant slots restored to the same register can cross the boundary.
static std::optional<Promotion>
analyzeArgument(BlockArgument argument, const DenseMap<Value, Value>& origins,
                size_t numCalls) {
  SmallVector<Slot> slots;
  DenseMap<int64_t, unsigned> indices;
  size_t restored = 0;
  size_t extracted = 0;
  auto tensor = Value(argument);
  while (tensor.hasOneUse()) {
    auto& use = *tensor.use_begin();
    if (auto extract = dyn_cast<qtensor::ExtractOp>(use.getOwner())) {
      auto index = getConstantIntValue(extract.getIndex());
      if (!index) {
        return {};
      }
      auto [it, first] = indices.try_emplace(*index, slots.size());
      if (first) {
        slots.push_back({*index, {}, {}});
      }
      slots[it->second].accesses.push_back({extract, {}});
      ++extracted;
      tensor = extract.getOutTensor();
    } else if (auto insert = dyn_cast<qtensor::InsertOp>(use.getOwner())) {
      auto index = getConstantIntValue(insert.getIndex());
      auto slot = index ? indices.find(*index) : indices.end();
      if (slot == indices.end()) {
        return {};
      }
      auto& access = slots[slot->second].accesses.back();
      auto scalar = insert.getScalar();
      auto source = origins.lookup(scalar);
      if (access.insert ||
          (source ? source : scalar) != access.extract.getResult()) {
        return {};
      }
      access.insert = insert;
      ++restored;
      tensor = insert.getResult();
    } else if (isa<func::ReturnOp>(use.getOwner()) && !slots.empty() &&
               extracted == restored && numCalls <= restored / slots.size()) {
      // Each caller needs one extract/insert pair per distinct slot.
      return Promotion{std::move(slots), use.getOperandNumber()};
    } else {
      return {};
    }
  }
  return {};
}

// Build the replacement entry block in signature order. Repeated positional
// insertion into an MLIR block shifts and renumbers the remaining arguments.
static void
promoteArguments(func::FuncOp function, ArrayRef<func::CallOp> calls,
                 MutableArrayRef<std::optional<Promotion>> arguments) {
  Block& entry = function.getBody().front();
  auto returnOp = cast<func::ReturnOp>(entry.getTerminator());
  OpBuilder builder(function.getContext());
  auto* newEntry = builder.createBlock(&function.getBody());
  SmallVector<DictionaryAttr> argAttrs;
  SmallVector<DictionaryAttr> resultAttrs;
  SmallVector<Value> returned;
  SmallVector<Promotion*> byResult(function.getNumResults());

  for (auto [argument, promotion] :
       llvm::zip_equal(entry.getArguments(), arguments)) {
    auto index = argument.getArgNumber();
    if (!promotion) {
      auto replacement =
          newEntry->addArgument(argument.getType(), argument.getLoc());
      argument.replaceAllUsesWith(replacement);
      argAttrs.push_back(function.getArgAttrDict(index));
      continue;
    }

    auto qubitType =
        cast<RankedTensorType>(argument.getType()).getElementType();
    for (auto& slot : promotion->slots) {
      Value scalar = newEntry->addArgument(qubitType, argument.getLoc());
      for (auto [extract, insert] : slot.accesses) {
        extract.getResult().replaceAllUsesWith(scalar);
        scalar = insert.getScalar();
      }
      argAttrs.emplace_back();
    }
    byResult[promotion->resultIndex] = &*promotion;
  }

  for (auto [index, result] : llvm::enumerate(returnOp.getOperands())) {
    if (auto* promotion = byResult[index]; promotion != nullptr) {
      for (auto& slot : promotion->slots) {
        returned.push_back(slot.accesses.back().insert.getScalar());
        resultAttrs.emplace_back();
        for (auto [extract, insert] : slot.accesses) {
          extract.getOutTensor().replaceAllUsesWith(extract.getTensor());
          insert.getResult().replaceAllUsesWith(insert.getDest());
          insert.erase();
          extract.erase();
        }
      }
    } else {
      returned.push_back(result);
      resultAttrs.push_back(function.getResultAttrDict(index));
    }
  }
  returnOp->setOperands(returned);
  newEntry->getOperations().splice(newEntry->end(), entry.getOperations());
  entry.erase();
  function.setType(FunctionType::get(function.getContext(),
                                     newEntry->getArgumentTypes(),
                                     returnOp.getOperandTypes()));
  function.setAllArgAttrs(argAttrs);
  function.setAllResultAttrs(resultAttrs);

  for (auto call : calls) {
    // The call can be recursive. Read its scalar operands only after replacing
    // block arguments and extract results above.
    builder.setInsertionPoint(call);
    SmallVector<Value> operands;
    operands.reserve(function.getNumArguments());
    SmallVector<Value> residuals(byResult.size());
    for (auto [input, promotion] :
         llvm::zip_equal(call.getOperands(), arguments)) {
      if (!promotion) {
        operands.push_back(input);
        continue;
      }
      auto tensor = input;
      for (auto& slot : promotion->slots) {
        slot.callerIndex =
            arith::ConstantIndexOp::create(builder, call.getLoc(), slot.index);
        auto extract = qtensor::ExtractOp::create(builder, call.getLoc(),
                                                  tensor, slot.callerIndex);
        tensor = extract.getOutTensor();
        operands.push_back(extract.getResult());
      }
      residuals[promotion->resultIndex] = tensor;
    }

    auto replacement =
        func::CallOp::create(builder, call.getLoc(), function, operands);
    replacement->setAttrs(call->getAttrs());
    SmallVector<Value> results;
    unsigned resultIndex = 0;
    for (auto [index, promotion] : llvm::enumerate(byResult)) {
      if (promotion == nullptr) {
        results.push_back(replacement.getResult(resultIndex++));
        continue;
      }
      auto tensor = residuals[index];
      for (auto& slot : promotion->slots) {
        tensor = qtensor::InsertOp::create(builder, call.getLoc(),
                                           replacement.getResult(resultIndex++),
                                           tensor, slot.callerIndex);
      }
      results.push_back(tensor);
    }
    call->replaceAllUsesWith(results);
    call.erase();
  }
}

namespace {
struct QuantumArgumentPromotion final
    : impl::QuantumArgumentPromotionBase<QuantumArgumentPromotion> {
  using impl::QuantumArgumentPromotionBase<
      QuantumArgumentPromotion>::QuantumArgumentPromotionBase;

protected:
  void runOnOperation() override {
    auto moduleOp = getOperation();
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

      auto calls = getAnalysis<DirectCallInventory>().getCalls(function);
      if (calls.empty()) {
        continue;
      }

      DenseMap<Value, Value> origins;
      if (failed(qco::verifyLinearity(function, origins))) {
        return signalPassFailure();
      }
      SmallVector<std::optional<Promotion>> promotions(
          function.getNumArguments());
      auto needsPromotion = false;
      for (auto arg : function.getArguments()) {
        auto index = arg.getArgNumber();
        auto tensor = dyn_cast<RankedTensorType>(arg.getType());
        auto attributes = function.getArgAttrDict(index);
        if (!tensor || !isa<QubitType>(tensor.getElementType()) ||
            (attributes && !attributes.empty())) {
          continue;
        }
        auto promotion = analyzeArgument(arg, origins, calls.size());
        if (promotion &&
            function.getResultAttrs(promotion->resultIndex).empty()) {
          promotions[index] = std::move(promotion);
          needsPromotion = true;
        }
      }
      if (needsPromotion) {
        promoteArguments(function, calls, promotions);
      }
    }
  }
};
} // namespace

} // namespace mlir::qco
