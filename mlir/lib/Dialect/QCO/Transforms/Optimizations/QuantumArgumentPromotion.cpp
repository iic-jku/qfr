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

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/TypeID.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/MapVector.h"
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
/// Index uses of top-level symbols once, without entering nested symbol tables.
class DirectCallInventory {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(DirectCallInventory)

  explicit DirectCallInventory(ModuleOp moduleOp) {
    auto uses = SymbolTable::getSymbolUses(&moduleOp.getBodyRegion());
    if (!uses) {
      return;
    }
    // The region scan excludes attributes on the module itself.
    if (auto attributes = SymbolTable::getSymbolUses(moduleOp)) {
      for (auto use : *attributes) {
        calls_.try_emplace(use.getSymbolRef().getRootReference(), std::nullopt);
      }
    }
    for (auto use : *uses) {
      auto symbol = use.getSymbolRef();
      auto& calls = calls_.try_emplace(symbol.getRootReference(), std::in_place)
                        .first->second;
      if (!calls) {
        continue;
      }
      auto call = dyn_cast<func::CallOp>(use.getUser());
      if (isDirectCall(call, symbol)) {
        calls->push_back(call);
      } else {
        calls.reset();
      }
    }
  }

  /// The view lasts until the callee's calls are replaced.
  [[nodiscard]] ArrayRef<func::CallOp> getCalls(func::FuncOp callee) const {
    auto it = calls_.find(callee.getSymNameAttr());
    return it != calls_.end() && it->second
               ? ArrayRef<func::CallOp>(*it->second)
               : ArrayRef<func::CallOp>();
  }

private:
  [[nodiscard]] static bool isDirectCall(func::CallOp call,
                                         SymbolRefAttr symbol) {
    if (!call || call.getCalleeAttr() != symbol || call.getArgAttrsAttr() ||
        call.getResAttrsAttr()) {
      return false;
    }
    auto attributes = call->getDiscardableAttrDictionary();
    if (attributes.empty()) {
      return true;
    }
    // A symbol-use walk reports identical attribute values only once.
    // Check that metadata does not repeat the callee reference.
    return !attributes
                .walk<WalkOrder::PreOrder>([&](SymbolRefAttr attr) {
                  return attr == symbol ? WalkResult::interrupt()
                                        : WalkResult::skip();
                })
                .wasInterrupted();
  }

  DenseMap<StringAttr, std::optional<SmallVector<func::CallOp>>> calls_;
};

struct Access {
  qtensor::ExtractOp extract;
  qtensor::InsertOp insert;
};

struct Promotion {
  llvm::SmallMapVector<int64_t, SmallVector<Access, 1>, 2> slots;
  uint32_t argumentIndex;
  uint32_t resultIndex;
};
} // namespace

/// Only constant slots restored to the same register can cross the boundary.
static std::optional<Promotion>
analyzeArgument(BlockArgument argument, const DenseMap<Value, Value>& origins,
                size_t numCalls) {
  Promotion promotion;
  auto& slots = promotion.slots;
  size_t pairs = 0;
  size_t open = 0;
  auto tensor = Value(argument);
  while (true) {
    auto& use = *tensor.use_begin();
    if (auto extract = dyn_cast<qtensor::ExtractOp>(use.getOwner())) {
      auto index = getConstantIntValue(extract.getIndex());
      if (!index) {
        return {};
      }
      slots[*index].push_back({extract, {}});
      ++open;
      tensor = extract.getOutTensor();
    } else if (auto insert = dyn_cast<qtensor::InsertOp>(use.getOwner())) {
      auto index = getConstantIntValue(insert.getIndex());
      auto* slot = index ? slots.find(*index) : slots.end();
      if (slot == slots.end()) {
        return {};
      }
      auto& access = slot->second.back();
      auto scalar = insert.getScalar();
      auto source = origins.lookup(scalar);
      if (access.insert ||
          (source ? source : scalar) != access.extract.getResult()) {
        return {};
      }
      access.insert = insert;
      ++pairs;
      --open;
      tensor = insert.getResult();
    } else if (isa<func::ReturnOp>(use.getOwner()) && !slots.empty() &&
               open == 0 && numCalls <= pairs / slots.size()) {
      // Each caller needs one extract/insert pair per distinct slot.
      promotion.argumentIndex = argument.getArgNumber();
      promotion.resultIndex = use.getOperandNumber();
      return promotion;
    } else {
      return {};
    }
  }
}

// Build the replacement entry block in signature order. Repeated positional
// insertion into an MLIR block shifts and renumbers the remaining arguments.
static void promoteArguments(func::FuncOp function,
                             ArrayRef<func::CallOp> calls,
                             ArrayRef<Promotion> promotions) {
  Block& entry = function.getBody().front();
  auto returnOp = cast<func::ReturnOp>(entry.getTerminator());
  IRRewriter rewriter(function.getContext());
  auto* newEntry = rewriter.createBlock(&function.getBody());
  SmallVector<DictionaryAttr> argAttrs;
  SmallVector<DictionaryAttr> resultAttrs;
  SmallVector<Value> returned;
  SmallVector<Value> replacements(entry.getNumArguments());
  SmallVector<const Promotion*> byArgument(function.getNumArguments());
  SmallVector<const Promotion*> byResult(function.getNumResults());
  for (const auto& promotion : promotions) {
    byArgument[promotion.argumentIndex] = &promotion;
    byResult[promotion.resultIndex] = &promotion;
  }

  for (auto [argument, promotion] :
       llvm::zip_equal(entry.getArguments(), byArgument)) {
    auto index = argument.getArgNumber();
    if (promotion == nullptr) {
      replacements[index] =
          newEntry->addArgument(argument.getType(), argument.getLoc());
      argAttrs.push_back(function.getArgAttrDict(index));
      continue;
    }

    auto qubitType = QubitType::get(function.getContext());
    for (const auto& [index, accesses] : promotion->slots) {
      Value scalar = newEntry->addArgument(qubitType, argument.getLoc());
      for (auto [extract, insert] : accesses) {
        extract.getResult().replaceAllUsesWith(scalar);
        scalar = insert.getScalar();
      }
      argAttrs.emplace_back();
    }
  }

  for (auto [index, result] : llvm::enumerate(returnOp.getOperands())) {
    if (const auto* promotion = byResult[index]) {
      for (const auto& [index, accesses] : promotion->slots) {
        auto last = accesses.back().insert;
        returned.push_back(last.getScalar());
        resultAttrs.emplace_back();
        for (auto [extract, insert] : accesses) {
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
  rewriter.mergeBlocks(&entry, newEntry, replacements);
  function.setType(FunctionType::get(function.getContext(),
                                     newEntry->getArgumentTypes(),
                                     returnOp.getOperandTypes()));
  function.setAllArgAttrs(argAttrs);
  function.setAllResultAttrs(resultAttrs);

  for (auto call : calls) {
    // The call can be recursive. Read its scalar operands only after replacing
    // block arguments and extract results above.
    rewriter.setInsertionPoint(call);
    SmallVector<Value> operands;
    operands.reserve(function.getNumArguments());
    SmallVector<Value> residuals(byResult.size());
    llvm::SmallDenseMap<int64_t, Value, 4> indices;
    for (auto [input, promotion] :
         llvm::zip_equal(call.getOperands(), byArgument)) {
      if (promotion == nullptr) {
        operands.push_back(input);
        continue;
      }
      auto tensor = input;
      for (const auto& [index, accesses] : promotion->slots) {
        auto& offset = indices[index];
        if (!offset) {
          offset =
              arith::ConstantIndexOp::create(rewriter, call.getLoc(), index);
        }
        auto extract =
            qtensor::ExtractOp::create(rewriter, call.getLoc(), tensor, offset);
        tensor = extract.getOutTensor();
        operands.push_back(extract.getResult());
      }
      residuals[promotion->resultIndex] = tensor;
    }

    auto replacement =
        func::CallOp::create(rewriter, call.getLoc(), function, operands);
    replacement->setAttrs(call->getAttrs());
    SmallVector<Value> results;
    uint32_t resultIndex = 0;
    for (auto [index, promotion] : llvm::enumerate(byResult)) {
      if (promotion == nullptr) {
        results.push_back(replacement.getResult(resultIndex++));
        continue;
      }
      auto tensor = residuals[index];
      for (const auto& [slotIndex, accesses] : promotion->slots) {
        tensor = qtensor::InsertOp::create(rewriter, call.getLoc(),
                                           replacement.getResult(resultIndex++),
                                           tensor, indices.lookup(slotIndex));
      }
      results.push_back(tensor);
    }
    rewriter.replaceOp(call, results);
  }
}

// Reject dynamic slots before indexing calls or tracing wire origins.
static bool startsWithConstantExtract(BlockArgument arg) {
  if (arg.use_empty()) {
    return false;
  }
  auto extract = dyn_cast<qtensor::ExtractOp>(*arg.user_begin());
  return extract && extract.getTensor() == arg &&
         getConstantIntValue(extract.getIndex()).has_value();
}

namespace {
struct QuantumArgumentPromotion final
    : impl::QuantumArgumentPromotionBase<QuantumArgumentPromotion> {
  using impl::QuantumArgumentPromotionBase<
      QuantumArgumentPromotion>::QuantumArgumentPromotionBase;

protected:
  void runOnOperation() override {
    auto moduleOp = getOperation();
    bool changed = false;
    // Visit the module's functions in symbol order without crossing into
    // nested symbol tables.
    for (auto function : moduleOp.getOps<func::FuncOp>()) {
      if (!function.isPrivate() || !function.getBody().hasOneBlock() ||
          llvm::none_of(function.getArguments(), startsWithConstantExtract)) {
        continue;
      }

      auto calls = getAnalysis<DirectCallInventory>().getCalls(function);
      if (calls.empty()) {
        continue;
      }

      DenseMap<Value, Value> origins;
      if (failed(collectWireOrigins(function, origins))) {
        return signalPassFailure();
      }
      SmallVector<Promotion, 1> promotions;
      for (auto arg : function.getArguments()) {
        auto attrs = function.getArgAttrDict(arg.getArgNumber());
        if (!startsWithConstantExtract(arg) || (attrs && !attrs.empty())) {
          continue;
        }
        auto promotion = analyzeArgument(arg, origins, calls.size());
        if (promotion &&
            function.getResultAttrs(promotion->resultIndex).empty()) {
          promotions.push_back(std::move(*promotion));
        }
      }
      if (!promotions.empty()) {
        promoteArguments(function, calls, promotions);
        changed = true;
      }
    }
    if (!changed) {
      markAllAnalysesPreserved();
    }
  }
};
} // namespace

} // namespace mlir::qco
