/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Dialect/QC/Translation/StandardGate.h"

#include "mqt/Dialect/QC/IR/QCOps.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/Twine.h"

#include <array>
#include <cstddef>
#include <optional>
#include <string>

namespace mlir::qc {

template <typename OpT>
static constexpr StandardGateDescriptor
describe(StandardGate gate, size_t parameterCount, size_t targetCount) {
  return {
      .gate = gate,
      .operationSymbol = OpT::getBaseSymbol(),
      .operationName = OpT::getOperationName(),
      .parameterCount = parameterCount,
      .targetCount = targetCount,
  };
}

namespace {

constexpr std::array DESCRIPTORS{
    describe<GPhaseOp>(StandardGate::GPhase, 1, 0),
#define MQT_GATE(KEY, NAME, GETTER, TARGETS, PARAMS, SUFFIX, CTL_SUFFIX)       \
  describe<KEY##Op>(StandardGate::KEY, PARAMS, TARGETS),
#include "mqt/Conversion/GateTable.def"
    StandardGateDescriptor{
        .gate = StandardGate::BuiltinU,
        .operationSymbol = "U",
        .parameterCount = 3,
        .targetCount = 1,
    },
    StandardGateDescriptor{
        .gate = StandardGate::CU,
        .operationSymbol = "cu",
        .parameterCount = 4,
        .controlCount = 1,
        .targetCount = 1,
    },
};

static_assert(
    [] {
      for (size_t index = 0; index < DESCRIPTORS.size(); ++index) {
        if (static_cast<size_t>(DESCRIPTORS[index].gate) != index) {
          return false;
        }
      }
      return true;
    }(),
    "standard-gate descriptors must follow enum order");

} // namespace

const StandardGateDescriptor&
getStandardGateDescriptor(const StandardGate gate) {
  return DESCRIPTORS.at(static_cast<size_t>(gate));
}

const StandardGateDescriptor*
lookupStandardGateByOperationSymbol(const llvm::StringRef symbol) {
  for (const auto& descriptor : DESCRIPTORS) {
    if (descriptor.operationSymbol == symbol) {
      return &descriptor;
    }
  }
  return nullptr;
}

std::optional<StandardGate> getStandardGate(Operation* op) {
  const auto name = op->getName().getStringRef();
  for (const auto& descriptor : DESCRIPTORS) {
    if (descriptor.operationName == name) {
      return descriptor.gate;
    }
  }
  return std::nullopt;
}

std::string controlledGateName(const llvm::StringRef base,
                               const size_t numControls) {
  if (base == "u" && numControls == 1) {
    return "cu3";
  }
  if (numControls != 1 && numControls != 2) {
    return {};
  }
  return (llvm::Twine(numControls == 1 ? "c" : "cc") + base).str();
}

LogicalResult emitStandardGate(OpBuilder& builder, const Location loc,
                               const StandardGate gate, ValueRange parameters,
                               ValueRange qubits) {
  const auto& descriptor = getStandardGateDescriptor(gate);
  if (parameters.size() != descriptor.parameterCount ||
      qubits.size() != descriptor.controlCount + descriptor.targetCount) {
    return failure();
  }
  if (gate == StandardGate::CU) {
    POp::create(builder, loc, qubits.front(), parameters[3]);
    CtrlOp::create(builder, loc, qubits.take_front(), qubits.drop_front(),
                   [&](ValueRange targets) {
                     UOp::create(builder, loc, targets.front(), parameters[0],
                                 parameters[1], parameters[2]);
                   });
    return success();
  }
  if (descriptor.operationName.empty()) {
    return failure();
  }
  OperationState state(loc, descriptor.operationName);
  state.addOperands(qubits);
  state.addOperands(parameters);
  builder.create(state);
  return success();
}

} // namespace mlir::qc
