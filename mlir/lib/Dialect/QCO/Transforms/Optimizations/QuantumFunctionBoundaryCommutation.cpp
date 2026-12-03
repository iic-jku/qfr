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
#include "mqt/Dialect/QCO/Transforms/Passes.h"

#include "DirectCallUtils.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <cstddef>

namespace mlir::qco {

#define GEN_PASS_DEF_QUANTUMFUNCTIONBOUNDARYCOMMUTATION
#include "mqt/Dialect/QCO/Transforms/Passes.h.inc"

// A plain self-inverse gate acts on its wire exactly once at this boundary.
static Operation* boundaryGate(Value value, Block* block, bool producer) {
  if (!value.hasOneUse()) {
    return nullptr;
  }
  auto* gate = producer ? value.getDefiningOp() : *value.user_begin();
  if (isa_and_nonnull<XOp, YOp, ZOp, HOp>(gate) && gate->getBlock() == block) {
    return gate;
  }
  return nullptr;
}

static void eraseGate(Operation* gate) {
  gate->getResult(0).replaceAllUsesWith(gate->getOperand(0));
  gate->erase();
}

// Read each wire again after removing a pair: replacing a return operand
// can expose the preceding gate on that same wire.
static bool cancelBoundary(ValueRange wires, Block& entry,
                           ArrayRef<CallOpInterface> calls, bool atReturn) {
  bool changed = false;
  SmallVector<Operation*> matches;
  for (size_t index = 0; index < wires.size(); ++index) {
    while (auto* inner = boundaryGate(wires[index], &entry, atReturn)) {
      matches.clear();
      for (auto call : calls) {
        Value wire =
            atReturn ? call->getResult(index) : call.getArgOperands()[index];
        auto* outer = boundaryGate(wire, call->getBlock(), !atReturn);
        if (outer == nullptr || outer->getName() != inner->getName()) {
          break;
        }
        matches.push_back(outer);
      }
      if (matches.size() != calls.size()) {
        break;
      }
      eraseGate(inner);
      for (auto* outer : matches) {
        eraseGate(outer);
      }
      changed = true;
    }
  }
  return changed;
}

namespace {
struct QuantumFunctionBoundaryCommutation final
    : impl::QuantumFunctionBoundaryCommutationBase<
          QuantumFunctionBoundaryCommutation> {
  using impl::QuantumFunctionBoundaryCommutationBase<
      QuantumFunctionBoundaryCommutation>::
      QuantumFunctionBoundaryCommutationBase;

protected:
  void runOnOperation() override {
    auto moduleOp = getOperation();
    bool changed = false;
    for (auto callee : moduleOp.getOps<func::FuncOp>()) {
      if (!callee.isPrivate() || callee.isExternal()) {
        continue;
      }
      auto& entry = callee.getBody().front();
      auto ret = dyn_cast<func::ReturnOp>(entry.getTerminator());
      ValueRange results = ret ? ret.getOperands() : ValueRange{};
      if (llvm::none_of(entry.getArguments(),
                        [&](Value wire) {
                          return boundaryGate(wire, &entry, /*producer=*/false);
                        }) &&
          llvm::none_of(results, [&](Value wire) {
            return boundaryGate(wire, &entry, /*producer=*/true);
          })) {
        continue;
      }
      auto calls =
          getAnalysis<DirectCallInventory<CallOpInterface>>().getCalls(callee);
      if (calls.empty() || llvm::any_of(calls, [&](CallOpInterface call) {
            return call->getParentOfType<func::FuncOp>() == callee;
          })) {
        continue;
      }
      changed |= cancelBoundary(entry.getArguments(), entry, calls,
                                /*atReturn=*/false);
      changed |= cancelBoundary(results, entry, calls, /*atReturn=*/true);
    }
    if (!changed) {
      markAllAnalysesPreserved();
    }
  }
};
} // namespace

} // namespace mlir::qco
