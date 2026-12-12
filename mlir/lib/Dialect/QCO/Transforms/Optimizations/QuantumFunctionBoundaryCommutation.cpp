/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Dialect/MQT/Utils/ConstantFolding.h"
#include "mqt/Dialect/QCO/IR/QCOInterfaces.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/QCOUtils.h"
#include "mqt/Dialect/QCO/Transforms/Passes.h"

#include "DirectCallUtils.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/TypeID.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"

#include <cmath>
#include <cstddef>
#include <optional>
#include <utility>

namespace mlir::qco {

#define GEN_PASS_DEF_QUANTUMFUNCTIONBOUNDARYCOMMUTATION
#include "mqt/Dialect/QCO/Transforms/Passes.h.inc"

static Operation* adjacentQubitOp(Value wire, Block* block, bool producer) {
  auto* op = producer ? wire.getDefiningOp() : *wire.user_begin();
  return op != nullptr && op->getBlock() == block ? op : nullptr;
}

static Operation* boundaryOp(Value wire, Block* block, bool producer) {
  return isa<QubitType>(wire.getType()) ? adjacentQubitOp(wire, block, producer)
                                        : nullptr;
}

// Standard gates with an exact inverse of the same or another named kind.
static std::optional<TypeID> getInverseType(Operation* op) {
  if (op == nullptr) {
    return std::nullopt;
  }
  if (auto inverse = getFixedGateInverseType(op)) {
    return inverse;
  }
  if (isa<DCXOp, RXOp, RYOp, RZOp, POp, RXXOp, RYYOp, RZXOp, RZZOp>(op)) {
    return op->getName().getTypeID();
  }
  return std::nullopt;
}

static std::pair<Value, bool> stripNegation(Value angle) {
  if (auto neg = angle.getDefiningOp<arith::NegFOp>()) {
    return {neg.getOperand(), true};
  }
  return {angle, false};
}

// Match the callee's angle in the caller's context. Match direct constants
// exactly so cancellation preserves phase under coherent control.
static bool areOppositeAngles(Value inner, Value outer, Block& entry,
                              ValueRange operands) {
  auto [innerValue, innerNegative] = stripNegation(inner);
  if (auto arg = dyn_cast<BlockArgument>(innerValue);
      arg && arg.getOwner() == &entry) {
    auto [value, negative] = stripNegation(operands[arg.getArgNumber()]);
    innerValue = value;
    innerNegative = innerNegative != negative;
  }
  auto [outerValue, outerNegative] = stripNegation(outer);
  auto lhs = mqt::valueToDouble(innerValue);
  if (innerValue == outerValue && innerNegative != outerNegative) {
    return !lhs || std::isfinite(*lhs);
  }
  auto rhs = mqt::valueToDouble(outerValue);
  return lhs && rhs && std::isfinite(*lhs) &&
         *lhs == (innerNegative == outerNegative ? -*rhs : *rhs);
}

// An adjacent multi-qubit gate must reach the same boundary on all its wires.
static bool getBoundaryPorts(UnitaryOpInterface gate, Block& entry,
                             bool atReturn, SmallVectorImpl<size_t>& ports) {
  ports.clear();
  if (atReturn) {
    for (auto wire : gate.getOutputQubits()) {
      auto& use = *wire.use_begin();
      if (use.getOwner() != entry.getTerminator()) {
        return false;
      }
      ports.push_back(use.getOperandNumber());
    }
  } else {
    for (auto wire : gate.getInputQubits()) {
      auto arg = dyn_cast<BlockArgument>(wire);
      if (!arg || arg.getOwner() != &entry) {
        return false;
      }
      ports.push_back(arg.getArgNumber());
    }
  }
  return true;
}

static Operation* findInverse(Operation* inner, TypeID type, Value angle,
                              ArrayRef<size_t> ports, Block& entry,
                              CallOpInterface call, bool atReturn) {
  const auto wireAt = [&](size_t index) {
    return atReturn ? call->getResult(index) : call->getOperand(index);
  };
  auto* outer =
      adjacentQubitOp(wireAt(ports.front()), call->getBlock(), !atReturn);
  if (outer == nullptr || outer->getName().getTypeID() != type ||
      (angle && !areOppositeAngles(
                    angle, cast<UnitaryOpInterface>(outer).getParameter(0),
                    entry, call.getArgOperands()))) {
    return nullptr;
  }
  if (ports.size() == 1) {
    return outer;
  }
  auto gate = cast<UnitaryOpInterface>(outer);
  ValueRange wires = atReturn ? ValueRange(gate.getInputQubits())
                              : ValueRange(gate.getOutputQubits());
  if (!isa<DCXOp>(inner) &&
      llvm::equal(wires, llvm::map_range(ports, wireAt))) {
    return outer;
  }
  // DCX requires reversed operands. Symmetric gates accept either order.
  if (isa<DCXOp, SWAPOp, RXXOp, RYYOp, RZZOp>(inner) &&
      wires[0] == wireAt(ports[1]) && wires[1] == wireAt(ports[0])) {
    return outer;
  }
  return nullptr;
}

static void eraseGate(Operation* op) {
  // Standard gates list their qubit inputs first and return them in order.
  op->replaceAllUsesWith(op->getOperands().take_front(op->getNumResults()));
  op->erase();
}

using MovedInputs = llvm::SmallSetVector<BlockArgument, 4>;

namespace {
struct QuantumFunctionBoundaryCommutation final
    : impl::QuantumFunctionBoundaryCommutationBase<
          QuantumFunctionBoundaryCommutation> {
  using impl::QuantumFunctionBoundaryCommutationBase<
      QuantumFunctionBoundaryCommutation>::
      QuantumFunctionBoundaryCommutationBase;

private:
  bool cancelBoundary(func::FuncOp callee, ValueRange wires, bool atReturn,
                      MovedInputs& moved,
                      std::optional<size_t> only = std::nullopt) {
    auto& entry = callee.front();
    ArrayRef<CallOpInterface> calls;
    SmallVector<size_t, 3> pending;
    size_t next = only.value_or(0);
    const size_t end = only ? next + 1 : wires.size();
    bool changed = false;
    SmallVector<size_t, 3> ports;
    SmallVector<Operation*> matches;
    while (next < end || !pending.empty()) {
      const auto index = pending.empty() ? next++ : pending.pop_back_val();
      auto* inner = boundaryOp(wires[index], &entry, atReturn);
      auto type = getInverseType(inner);
      if (!type) {
        continue;
      }
      auto gate = cast<UnitaryOpInterface>(inner);
      if (!getBoundaryPorts(gate, entry, atReturn, ports)) {
        continue;
      }
      if (calls.empty()) {
        calls = getAnalysis<DirectCallInventory>().getCalls(callee);
        if (calls.empty() || llvm::any_of(calls, [&](CallOpInterface call) {
              return call->getParentOfType<func::FuncOp>() == callee;
            })) {
          return false;
        }
        matches.reserve(calls.size());
      }
      auto angle = gate.getNumParams() != 0 ? gate.getParameter(0) : Value{};
      // Moving a leading fixed single-qubit gate to the unmatched calls costs
      // one gate per miss and removes one per match plus the gate in the
      // helper.
      const size_t maxMisses =
          !atReturn && ports.size() == 1 && !angle ? (calls.size() + 1) / 2 : 0;
      size_t misses = 0;
      matches.clear();
      for (auto call : calls) {
        auto* outer =
            findInverse(inner, *type, angle, ports, entry, call, atReturn);
        if (outer == nullptr && ++misses > maxMisses) {
          break;
        }
        matches.push_back(outer);
      }
      if (matches.size() != calls.size() || misses == calls.size()) {
        continue;
      }
      for (auto [call, outer] : llvm::zip_equal(calls, matches)) {
        if (outer != nullptr) {
          eraseGate(outer);
        } else {
          auto& operand = call->getOpOperand(ports.front());
          if (auto arg = dyn_cast<BlockArgument>(operand.get())) {
            moved.insert(arg);
          }
          IRMapping mapping;
          mapping.map(inner->getOperand(0), operand.get());
          OpBuilder builder(call);
          operand.set(builder.clone(*inner, mapping)->getResult(0));
        }
      }
      eraseGate(inner);
      // A gate cancellation can expose another gate on each of its wires.
      llvm::append_range(pending, llvm::reverse(ports));
      changed = true;
    }
    return changed;
  }

protected:
  void runOnOperation() override {
    auto moduleOp = getOperation();
    MovedInputs moved;
    bool changed = false;
    for (auto callee : moduleOp.getOps<func::FuncOp>()) {
      if (!callee.isPrivate() || callee.isExternal()) {
        continue;
      }
      changed |= cancelBoundary(callee, callee.getArguments(),
                                /*atReturn=*/false, moved);
      if (auto ret = dyn_cast<func::ReturnOp>(callee.front().getTerminator())) {
        changed |=
            cancelBoundary(callee, ret.getOperands(), /*atReturn=*/true, moved);
      }
    }
    // A move can expose a gate in a helper we have already visited.
    // Revisit each such input at most once, even in recursive call graphs.
    size_t next = 0;
    while (next < moved.size()) {
      auto arg = moved[next++];
      auto callee = dyn_cast<func::FuncOp>(arg.getOwner()->getParentOp());
      if (callee && callee->getParentOp() == moduleOp && callee.isPrivate() &&
          arg.getOwner()->isEntryBlock()) {
        changed |=
            cancelBoundary(callee, callee.getArguments(), /*atReturn=*/false,
                           moved, arg.getArgNumber());
      }
    }
    if (!changed) {
      markAllAnalysesPreserved();
    }
  }
};
} // namespace

} // namespace mlir::qco
