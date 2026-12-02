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
#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir::qco {

#define GEN_PASS_DEF_QUANTUMFUNCTIONBOUNDARYCOMMUTATION
#include "mqt/Dialect/QCO/Transforms/Passes.h.inc"

// A plain self-inverse gate acts on its wire exactly once at this boundary.
static Operation* boundaryGate(Value value, Block* block) {
  if (!value.hasOneUse()) {
    return nullptr;
  }
  auto* gate = value.getDefiningOp();
  if (isa<BlockArgument>(value)) {
    gate = *value.user_begin();
  }
  if (isa_and_nonnull<XOp, YOp, ZOp, HOp>(gate) && gate->getBlock() == block) {
    return gate;
  }
  return nullptr;
}

static void eraseGate(Operation* gate) {
  gate->getResult(0).replaceAllUsesWith(gate->getOperand(0));
  gate->erase();
}

namespace {
/// Cancels a self-inverse gate in front of a call against the same gate at the
/// start of the callee.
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
      auto arguments = entry.getArguments();
      auto* first = llvm::find_if(arguments, [&](BlockArgument argument) {
        return boundaryGate(argument, &entry) != nullptr;
      });
      if (first == arguments.end()) {
        continue;
      }

      auto calls =
          getAnalysis<DirectCallInventory<CallOpInterface>>().getCalls(callee);
      if (calls.empty() || llvm::any_of(calls, [&](CallOpInterface call) {
            return call->getParentOfType<func::FuncOp>() == callee;
          })) {
        continue;
      }

      SmallVector<Operation*> producers;
      for (auto argument : llvm::make_range(first, arguments.end())) {
        // Removing a pair can expose another pair on the same wire. Consume
        // the adjacent chains here, without rescanning the module or calls.
        while (auto* consumer = boundaryGate(argument, &entry)) {
          producers.clear();
          for (auto call : calls) {
            auto* gate =
                boundaryGate(call.getArgOperands()[argument.getArgNumber()],
                             call->getBlock());
            if (gate == nullptr || gate->getName() != consumer->getName()) {
              break;
            }
            producers.push_back(gate);
          }
          if (producers.size() != calls.size()) {
            break;
          }
          changed = true;
          eraseGate(consumer);
          for (auto* gate : producers) {
            eraseGate(gate);
          }
        }
      }
    }
    if (!changed) {
      markAllAnalysesPreserved();
    }
  }
};
} // namespace

} // namespace mlir::qco
