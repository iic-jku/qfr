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

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir::qco {

/// Check whether the referenced signature is used only as the call target.
/// Symbol-use walks can report repeated references on one operation only once.
[[nodiscard]] inline bool canRewriteDirectCall(func::CallOp call,
                                               SymbolRefAttr callee) {
  if (!call || call.getCalleeAttr() != callee || call.getArgAttrsAttr() ||
      call.getResAttrsAttr()) {
    return false;
  }
  auto alias =
      call->getDiscardableAttrDictionary().walk([&](SymbolRefAttr reference) {
        return reference.getRootReference() == callee.getRootReference()
                   ? WalkResult::interrupt()
                   : WalkResult::advance();
      });
  return !alias.wasInterrupted();
}

/// Index uses of top-level symbols once before rewriting direct calls.
class DirectCallInventory {
public:
  explicit DirectCallInventory(ModuleOp moduleOp) {
    auto uses = SymbolTable::getSymbolUses(&moduleOp->getRegion(0));
    if (!uses) {
      return;
    }
    DenseSet<Operation*> directCalls;
    for (auto use : *uses) {
      auto symbol = use.getSymbolRef();
      auto name = symbol.getRootReference();
      auto call = dyn_cast<func::CallOp>(use.getUser());
      if (!canRewriteDirectCall(call, symbol)) {
        unsupported_.insert(name);
      } else if (directCalls.insert(call).second) {
        calls_[name].push_back(call);
      }
    }
  }

  /// The view lasts until the callee's calls are replaced.
  [[nodiscard]] ArrayRef<func::CallOp> getCalls(func::FuncOp callee) const {
    auto name = callee.getSymNameAttr();
    auto calls = calls_.find(name);
    if (calls == calls_.end() || unsupported_.contains(name)) {
      return {};
    }
    return calls->second;
  }

private:
  DenseMap<StringAttr, SmallVector<func::CallOp>> calls_;
  DenseSet<StringAttr> unsupported_;
};

} // namespace mlir::qco
