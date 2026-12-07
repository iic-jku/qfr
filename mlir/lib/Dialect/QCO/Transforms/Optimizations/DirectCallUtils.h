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

#include "mqt/Dialect/QCO/IR/QCOOps.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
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
      auto call = dyn_cast<CallOpInterface>(use.getUser());
      if (isDirectCall(call, symbol)) {
        calls->push_back(call);
      } else {
        calls.reset();
      }
    }
  }

  /// The view lasts until the callee's calls are replaced.
  [[nodiscard]] ArrayRef<CallOpInterface> getCalls(func::FuncOp callee) const {
    auto it = calls_.find(callee.getSymNameAttr());
    if (it == calls_.end() || !it->second) {
      return {};
    }
    return *it->second;
  }

  /// Signature changes can rebuild ordinary function calls.
  [[nodiscard]] ArrayRef<CallOpInterface>
  getFunctionCalls(func::FuncOp callee) const {
    auto calls = getCalls(callee);
    if (llvm::any_of(calls, [](CallOpInterface call) {
          return !isa<func::CallOp>(call.getOperation());
        })) {
      return {};
    }
    return calls;
  }

private:
  [[nodiscard]] static bool isDirectCall(CallOpInterface call,
                                         SymbolRefAttr symbol) {
    if (!call || !isa<func::CallOp, qco::CallOp>(call.getOperation()) ||
        cast<SymbolRefAttr>(call.getCallableForCallee()) != symbol ||
        call.getArgAttrsAttr() || call.getResAttrsAttr()) {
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

  DenseMap<StringAttr, std::optional<SmallVector<CallOpInterface>>> calls_;
};

} // namespace mlir::qco
