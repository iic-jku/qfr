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
  const auto matches = [&](ArrayRef<size_t> orderedPorts) {
    return llvm::all_of(llvm::zip_equal(wires, orderedPorts), [&](auto pair) {
      auto [wire, index] = pair;
      return wire == wireAt(index);
    });
  };
  if (isa<DCXOp>(inner) ||
      (isa<SWAPOp, RXXOp, RYYOp, RZZOp>(inner) && !matches(ports))) {
    // DCX's inverse exchanges its two operands. Symmetric gates accept either
    // order.
    return wires[0] == wireAt(ports[1]) && wires[1] == wireAt(ports[0])
               ? outer
               : nullptr;
  }
  return matches(ports) ? outer : nullptr;
}

static void eraseGate(Operation* op) {
  // Standard gates list their qubit inputs first and return them in order.
  op->replaceAllUsesWith(op->getOperands().take_front(op->getNumResults()));
  op->erase();
}

static bool cancelBoundary(ValueRange wires, Block& entry,
                           ArrayRef<CallOpInterface> calls, bool atReturn) {
  bool changed = false;
  SmallVector<size_t> pending;
  for (size_t i = wires.size(); i != 0; --i) {
    pending.push_back(i - 1);
  }
  SmallVector<size_t, 3> ports;
  SmallVector<Operation*> matches;
  matches.reserve(calls.size());
  while (!pending.empty()) {
    auto* inner = boundaryOp(wires[pending.pop_back_val()], &entry, atReturn);
    auto type = getInverseType(inner);
    if (!type) {
      continue;
    }
    auto gate = cast<UnitaryOpInterface>(inner);
    if (!getBoundaryPorts(gate, entry, atReturn, ports)) {
      continue;
    }
    auto angle = gate.getNumParams() != 0 ? gate.getParameter(0) : Value{};
    // Moving a leading fixed single-qubit gate to the unmatched calls costs
    // one gate per miss and removes one per match plus the gate in the helper.
    const size_t maxMisses =
        !atReturn && inner->getNumOperands() == 1 ? (calls.size() + 1) / 2 : 0;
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
                          return getInverseType(boundaryOp(wire, &entry,
                                                           /*producer=*/false))
                              .has_value();
                        }) &&
          llvm::none_of(results, [&](Value wire) {
            return getInverseType(boundaryOp(wire, &entry, /*producer=*/true))
                .has_value();
          })) {
        continue;
      }
      auto calls = getAnalysis<DirectCallInventory>().getCalls(callee);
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
