/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "TerminalReadout.h"

#include "mqt/Dialect/CBit/IR/CBitOps.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/QC/IR/QCDialect.h"
#include "mqt/Dialect/QC/IR/QCInterfaces.h"
#include "mqt/Dialect/QC/IR/QCOps.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/SymbolTable.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Error.h"

#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <utility>

namespace mlir {

namespace {

struct TerminalReadoutPlan {
  func::ReturnOp returnOp;
  std::map<size_t, Value> measuredSites;
  SmallVector<Operation*> oldReadout;
  ResultLayout layout;
};

} // namespace

static FailureOr<TerminalReadoutPlan>
analyzeTerminalReadout(func::FuncOp function) {
  if (!llvm::hasSingleElement(function.getBody())) {
    return failure();
  }
  auto& block = function.getBody().front();
  auto returnOp = dyn_cast<func::ReturnOp>(block.getTerminator());
  if (!returnOp || returnOp.getNumOperands() == 0) {
    return failure();
  }

  struct Register {
    SmallVector<std::optional<size_t>> sites;
    bool zeroInitialized;
  };
  DenseMap<Value, Register> registers;
  std::map<size_t, Value> measuredSites;
  SmallVector<Operation*> oldReadout;
  SymbolTableCollection symbols;
  for (auto& operation : block.without_terminator()) {
    if (isa<arith::ConstantOp, qc::StaticOp>(operation)) {
      continue;
    }
    if (auto measurement = dyn_cast<qc::MeasureOp>(operation)) {
      auto qubit = measurement.getQubit().getDefiningOp<qc::StaticOp>();
      if (!qubit) {
        return failure();
      }
      if (!llvm::all_of(
              measurement.getResult().getUsers(), [&](Operation* user) {
                return isa<cbit::StoreOp>(user) && user->getBlock() == &block;
              })) {
        return failure();
      }
      const auto site = static_cast<size_t>(qubit.getIndex());
      measuredSites.try_emplace(site, qubit.getQubit());
      oldReadout.push_back(&operation);
    } else if (auto allocation = dyn_cast<cbit::AllocOp>(operation)) {
      registers.try_emplace(
          allocation.getResult(),
          Register{
              SmallVector<std::optional<size_t>>(
                  allocation.getResult().getType().getWidth()),
              allocation.getInitialization() == cbit::Initialization::Zero,
          });
      oldReadout.push_back(&operation);
    } else if (auto store = dyn_cast<cbit::StoreOp>(operation)) {
      const auto index = getConstantIntValue(store.getIndex());
      auto reg = registers.find(store.getReg());
      auto measurement = store.getValue().getDefiningOp<qc::MeasureOp>();
      if (!index || *index < 0 || reg == registers.end() ||
          static_cast<size_t>(*index) >= reg->second.sites.size() ||
          !measurement) {
        return failure();
      }
      reg->second.sites[static_cast<size_t>(*index)] = static_cast<size_t>(
          measurement.getQubit().getDefiningOp<qc::StaticOp>().getIndex());
      oldReadout.push_back(&operation);
    } else {
      if (auto call = dyn_cast<func::CallOp>(operation)) {
        auto callee = symbols.lookupNearestSymbolFrom<func::FuncOp>(
            call, call.getCalleeAttr());
        // Defined functions can hide sites or classical references. Native
        // declarations act only on their explicit qubit operands.
        if (!callee || !callee.isExternal() || call.getNumResults() != 0 ||
            !llvm::all_of(call.getOperandTypes(), [](Type type) {
              return type.isF64() || isa<qc::QubitType>(type);
            })) {
          return failure();
        }
      } else if (!isa<qc::UnitaryOpInterface, qc::ResetOp>(operation)) {
        return failure();
      }
      for (auto operand : operation.getOperands()) {
        if (!isa<qc::QubitType>(operand.getType())) {
          continue;
        }
        auto qubit = operand.getDefiningOp<qc::StaticOp>();
        if (!qubit || measuredSites.contains(qubit.getIndex())) {
          return failure();
        }
      }
    }
  }
  ResultLayout layout;
  for (auto output : returnOp.getOperands()) {
    auto reg = registers.find(output);
    if (reg == registers.end()) {
      return failure();
    }
    for (auto site : reg->second.sites) {
      if (!site && !reg->second.zeroInitialized) {
        return failure();
      }
      layout.bits.push_back(site);
    }
  }

  return TerminalReadoutPlan{
      returnOp,
      std::move(measuredSites),
      std::move(oldReadout),
      std::move(layout),
  };
}

void scheduleTerminalReadout(ModuleOp moduleOp) {
  auto plan = analyzeTerminalReadout(mqt::getEntryPoint(moduleOp));
  if (failed(plan)) {
    return;
  }
  for (auto* operation : plan->oldReadout) {
    if (isa<qc::MeasureOp, cbit::StoreOp>(operation)) {
      operation->moveBefore(plan->returnOp);
    }
  }
}

llvm::Expected<std::optional<ResultLayout>>
normalizeTerminalReadout(func::FuncOp entry) {
  llvm::DenseSet<Value> measuredQubits;
  llvm::DenseSet<uint64_t> measuredIndices;
  bool nativeAfterMeasurement = false;
  SymbolTableCollection symbols;
  const auto nativeReuse = entry.walk([&](Operation* operation) {
    if (auto measurement = dyn_cast<qc::MeasureOp>(operation)) {
      measuredQubits.insert(measurement.getQubit());
      if (auto site = measurement.getQubit().getDefiningOp<qc::StaticOp>()) {
        measuredIndices.insert(site.getIndex());
      }
    } else if (auto call = dyn_cast<func::CallOp>(operation)) {
      auto callee = symbols.lookupNearestSymbolFrom<func::FuncOp>(
          call, call.getCalleeAttr());
      if (callee && callee.isExternal()) {
        nativeAfterMeasurement |= !measuredQubits.empty();
        for (auto operand : call.getOperands()) {
          auto site = operand.getDefiningOp<qc::StaticOp>();
          if (measuredQubits.contains(operand) ||
              (site && measuredIndices.contains(site.getIndex()))) {
            return WalkResult::interrupt();
          }
        }
      }
    }
    return WalkResult::advance();
  });
  if (nativeReuse.wasInterrupted()) {
    return llvm::createStringError(
        "native calls cannot reuse a measured qubit");
  }
  auto plan = analyzeTerminalReadout(entry);
  if (failed(plan)) {
    if (nativeAfterMeasurement) {
      return llvm::createStringError(
          "native calls after measurements require static terminal readout");
    }
    return std::nullopt;
  }
  auto& [returnOp, measuredSites, oldReadout, layout] = *plan;
  if (measuredSites.empty()) {
    return std::nullopt;
  }
  OpBuilder builder(returnOp);
  auto raw = cbit::AllocOp::create(
      builder, returnOp.getLoc(),
      cbit::RegisterType::get(entry.getContext(),
                              static_cast<int64_t>(measuredSites.size())),
      cbit::Initialization::Undefined);
  raw->setAttr(mqt::MQTDialect::RegisterNameAttrHelper::getNameStr(),
               builder.getStringAttr("c"));
  DenseMap<size_t, size_t> slots;
  for (auto [site, qubit] : measuredSites) {
    const auto index = slots.size();
    slots.try_emplace(site, index);
    auto offset = arith::ConstantIndexOp::create(builder, returnOp.getLoc(),
                                                 static_cast<int64_t>(index));
    auto bit = qc::MeasureOp::create(builder, returnOp.getLoc(), qubit);
    cbit::StoreOp::create(builder, returnOp.getLoc(), bit, raw, offset);
  }
  layout.rawWidth = slots.size();
  for (auto& site : layout.bits) {
    if (site) {
      *site = slots.at(*site);
    }
  }
  returnOp.getOperandsMutable().assign(raw.getResult());
  entry.removeResAttrsAttr();
  entry.setFunctionType(
      builder.getFunctionType(entry.getArgumentTypes(), {raw.getType()}));
  for (auto* operation : llvm::reverse(oldReadout)) {
    operation->erase();
  }
  return std::move(layout);
}

} // namespace mlir
