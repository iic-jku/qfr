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
#include "mqt/Dialect/QTensor/IR/QTensorOps.h"

#include "KnownQubitState.h"

#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/RegionKindInterface.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"

#include <cstddef>
#include <cstdint>

namespace mlir::qco {

/// Check whether a caller supplies the input state needed for an edit.
class CallerQubitStates {
public:
  // Pull the requested final states back through the same gate at once.
  // Stop as soon as none of them has a tracked predecessor.
  [[nodiscard]] KnownQubitState match(Value qubit, QubitStateMap needed) {
    using State = KnownQubitState;
    while (qubit) {
      auto* defining = qubit.getDefiningOp();
      if (isa_and_nonnull<AllocOp, ResetOp, qtensor::AllocOp>(defining)) {
        auto* it = llvm::find(needed, State::Zero);
        return it == needed.end() ? State::Unknown
                                  : static_cast<State>(it - needed.begin());
      }
      if (const auto* gate = getQubitStateTransition(defining)) {
        needed = compose(needed, gate->inputs);
        if (needed == QubitStateMap{}) {
          break;
        }
        qubit = defining->getOperand(0);
      } else if (auto extract =
                     dyn_cast_or_null<qtensor::ExtractOp>(defining)) {
        qubit = getSlotSource(extract);
      } else if (auto barrier = dyn_cast_or_null<BarrierOp>(defining)) {
        qubit = barrier.getOperand(cast<OpResult>(qubit).getResultNumber());
      } else if (auto swap = dyn_cast_or_null<SWAPOp>(defining)) {
        qubit = swap.getOperand(1U - cast<OpResult>(qubit).getResultNumber());
      } else if (auto argument = dyn_cast<BlockArgument>(qubit)) {
        qubit = getModifierInput(argument);
      } else {
        break;
      }
    }
    return State::Unknown;
  }

private:
  [[nodiscard]] static Value getModifierInput(BlockArgument argument) {
    auto* parent = argument.getOwner()->getParentOp();
    if (auto control = dyn_cast<CtrlOp>(parent)) {
      return control.getTargetsIn()[argument.getArgNumber()];
    }
    if (auto power = dyn_cast<PowOp>(parent);
        power && power.getExponentValue() == 1.) {
      return power.getQubitsIn()[argument.getArgNumber()];
    }
    return {};
  }

  [[nodiscard]] Value getSlotSource(qtensor::ExtractOp extract) {
    // In a graph region the residual tensor can feed an earlier extract.
    if (mayBeGraphRegion(*extract->getParentRegion())) {
      return {};
    }
    if (auto it = slotSources_.find(extract.getResult());
        it != slotSources_.end()) {
      return it->second;
    }

    auto root = extract.getTensor();
    for (;;) {
      if (auto producer = root.getDefiningOp<qtensor::ExtractOp>()) {
        root = producer.getTensor();
      } else if (auto insert = root.getDefiningOp<qtensor::InsertOp>()) {
        root = insert.getDest();
      } else {
        break;
      }
    }

    // Index the complete linear chain once, including subsequent extracts.
    auto fromElements = root.getDefiningOp<qtensor::FromElementsOp>();
    Value fresh = root.getDefiningOp<qtensor::AllocOp>() ? root : Value{};
    llvm::SmallDenseMap<int64_t, Value, 4> slots;
    qtensor::InsertOp lastDynamicInsert;
    for (auto tensor = root;;) {
      auto* user = *tensor.user_begin();
      if (auto insert = dyn_cast<qtensor::InsertOp>(user)) {
        if (auto index = getConstantIntValue(insert.getIndex())) {
          slots.insert_or_assign(*index, insert.getScalar());
          lastDynamicInsert = {};
        } else {
          slots.clear();
          fresh = {};
          fromElements = {};
          lastDynamicInsert = insert;
        }
        tensor = insert.getResult();
        continue;
      }
      auto next = dyn_cast<qtensor::ExtractOp>(user);
      if (!next) {
        break;
      }
      Value source;
      if (auto index = getConstantIntValue(next.getIndex())) {
        source = slots.lookup(*index);
        if (!source) {
          source = fromElements
                       ? fromElements.getElements()[static_cast<size_t>(*index)]
                       : fresh;
        }
      } else if (lastDynamicInsert &&
                 lastDynamicInsert.getIndex() == next.getIndex()) {
        source = lastDynamicInsert.getScalar();
      } else if (slots.empty()) {
        source = fresh;
      }
      slotSources_.try_emplace(next.getResult(), source);
      tensor = next.getOutTensor();
    }
    return slotSources_.lookup(extract.getResult());
  }

  DenseMap<Value, Value> slotSources_;
};
} // namespace mlir::qco
