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
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/Transforms/Passes.h"
#include "mqt/Dialect/QCO/Utils/LinearityUtils.h"
#include "mqt/Dialect/QTensor/IR/QTensorDialect.h" // IWYU pragma: keep
#include "mqt/Dialect/QTensor/IR/QTensorOps.h"

#include "DirectCallUtils.h"

#include "mlir/Analysis/CallGraph.h"
#include "mlir/Dialect/Arith/IR/Arith.h" // IWYU pragma: keep
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/SCCIterator.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <cstddef>
#include <iterator>
#include <utility>

namespace mlir::qco {

#define GEN_PASS_DEF_AUXILIARYQUBITHOISTING
#include "mqt/Dialect/QCO/Transforms/Passes.h.inc"

namespace {
using ScratchScope = std::pair<AllocOp, SinkOp>;
} // namespace

// Hoisting keeps all scratch live for the entire call. Require the original
// lifetimes to overlap and check that other allocations happen during that
// overlap, since peak scratch use can only increase at an allocation.
[[nodiscard]] static bool preservesScratchPeak(Block& block,
                                               ArrayRef<ScratchScope> scopes) {
  auto lastAllocation = scopes.back().first;
  auto firstRelease =
      llvm::min_element(scopes, [](const auto& a, const auto& b) {
        return a.second->isBeforeInBlock(b.second);
      })->second;
  if (!lastAllocation->isBeforeInBlock(firstRelease)) {
    return false;
  }

  const auto mayAllocate = [](Operation& op) {
    if (isa<AllocOp>(op)) {
      return false;
    }
    return op
        .walk<WalkOrder::PreOrder>([](Operation* nested) {
          if (isa<UnitaryOpInterface>(nested)) {
            return WalkResult::skip();
          }
          return isa<AllocOp, qtensor::AllocOp, CallOpInterface>(nested)
                     ? WalkResult::interrupt()
                     : WalkResult::advance();
        })
        .wasInterrupted();
  };
  return llvm::none_of(
             llvm::make_range(block.begin(), lastAllocation->getIterator()),
             mayAllocate) &&
         llvm::none_of(llvm::make_range(std::next(firstRelease->getIterator()),
                                        block.end()),
                       mayAllocate);
}

static LogicalResult hoist(func::FuncOp function,
                           ArrayRef<CallOpInterface> calls,
                           ArrayRef<ScratchScope> scopes) {
  SmallVector<Type> types(scopes.size(), QubitType::get(function.getContext()));
  auto locations = llvm::map_to_vector(
      scopes, [](ScratchScope scope) { return scope.first.getLoc(); });
  const auto originalArguments = function.getNumArguments();
  const auto originalResults = function.getNumResults();
  SmallVector<DictionaryAttr> attrs(scopes.size());
  if (failed(function.insertArguments(
          SmallVector<unsigned>(scopes.size(), originalArguments), types, attrs,
          locations)) ||
      failed(function.insertResults(
          SmallVector<unsigned>(scopes.size(), originalResults), types,
          attrs))) {
    return failure();
  }

  auto returnOp =
      cast<func::ReturnOp>(function.getBody().front().getTerminator());
  SmallVector<Value> returned(returnOp.getOperands());
  for (auto [index, scoped] : llvm::enumerate(scopes)) {
    auto [alloc, sink] = scoped;
    alloc.getResult().replaceAllUsesWith(
        function.getArgument(originalArguments + index));
    returned.push_back(sink.getQubit());
    sink.erase();
    alloc.erase();
  }
  returnOp->setOperands(returned);

  for (auto call : calls) {
    OpBuilder builder(call);
    auto loc = call.getLoc();
    SmallVector<Value> operands(call.getArgOperands());
    for (size_t i = 0; i < scopes.size(); ++i) {
      operands.push_back(AllocOp::create(builder, loc));
    }
    auto replacement = func::CallOp::create(builder, loc, function, operands);
    replacement->setAttrs(call->getAttrs());
    for (Value scratch : replacement.getResults().drop_front(originalResults)) {
      SinkOp::create(builder, loc, scratch);
    }
    call->replaceAllUsesWith(
        replacement.getResults().take_front(originalResults));
    call->erase();
  }
  return success();
}

namespace {
struct AuxiliaryQubitHoisting final
    : impl::AuxiliaryQubitHoistingBase<AuxiliaryQubitHoisting> {
  using impl::AuxiliaryQubitHoistingBase<
      AuxiliaryQubitHoisting>::AuxiliaryQubitHoistingBase;

protected:
  void runOnOperation() override {
    auto moduleOp = getOperation();
    // Only an allocation in a private helper can start a hoisting chain.
    if (llvm::none_of(moduleOp.getOps<func::FuncOp>(), [](func::FuncOp func) {
          return func.isPrivate() && func.getBody().hasOneBlock() &&
                 !func.getBody().front().getOps<AllocOp>().empty();
        })) {
      markAllAnalysesPreserved();
      return;
    }
    const auto& graph = getAnalysis<CallGraph>();
    // Charge for every scratch operand introduced at a call site, even when
    // its allocation is later hoisted again. This bounds fanout in the call
    // DAG.
    size_t remaining = 0;
    moduleOp.walk([&](Operation* op) {
      remaining += static_cast<size_t>(isa<AllocOp, func::CallOp>(op));
    });
    bool changed = false;
    for (auto scc = llvm::scc_begin(&graph); !scc.isAtEnd(); ++scc) {
      if (remaining == 0) {
        break;
      }
      if (scc.hasCycle()) {
        continue;
      }
      auto* node = scc->front();
      if (node->isExternal()) {
        continue;
      }
      auto function =
          dyn_cast<func::FuncOp>(node->getCallableRegion()->getParentOp());
      if (!function || function->getParentOp() != moduleOp ||
          !function.isPrivate() || !function.getBody().hasOneBlock() ||
          !isa<func::ReturnOp>(function.front().getTerminator())) {
        continue;
      }
      auto& entry = function.front();
      const auto count = llvm::range_size(entry.getOps<AllocOp>());
      if (count == 0 || count > remaining) {
        continue;
      }
      auto calls = getAnalysis<DirectCallInventory>().getCalls(function);
      if (calls.empty() || count > remaining / calls.size()) {
        continue;
      }
      SmallVector<ScratchScope> scopes;
      scopes.reserve(count);
      if (failed(collectScopedQubitReleases(function, scopes))) {
        return signalPassFailure();
      }
      if (scopes.size() != count || !preservesScratchPeak(entry, scopes)) {
        continue;
      }
      remaining -= scopes.size() * calls.size();
      if (failed(hoist(function, calls, scopes))) {
        return signalPassFailure();
      }
      changed = true;
    }
    if (changed) {
      // Rebuilt calls still connect the same regions.
      markAnalysesPreserved<CallGraph>();
    } else {
      markAllAnalysesPreserved();
    }
  }
};
} // namespace

} // namespace mlir::qco
