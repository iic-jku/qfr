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
#include "llvm/ADT/SmallVector.h"

#include <optional>

namespace mlir::qco {

/// Index uses of top-level symbols once, without entering nested symbol tables.
class DirectCallInventory {
public:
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

} // namespace mlir::qco
