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
#include "llvm/ADT/SmallVector.h"

#include <cstddef>
#include <cstdint>

namespace mlir::qco {

/// Infer state at a call operand from the caller's unchanged quantum history.
class CallerQubitStates {
public:
  [[nodiscard]] KnownQubitState get(Value qubit) {
    using State = KnownQubitState;
    if (isa_and_nonnull<AllocOp, ResetOp>(qubit.getDefiningOp())) {
      return State::Zero;
    }
    SmallVector<const QubitStateTransition*, 4> transitions;
    while (qubit) {
      auto* defining = qubit.getDefiningOp();
      if (isa_and_nonnull<AllocOp, ResetOp, qtensor::AllocOp>(defining)) {
        auto state = State::Zero;
        for (const auto* transition : llvm::reverse(transitions)) {
          state = transition->forward(state);
        }
        return state;
      }
      if (const auto* transition = getQubitStateTransition(defining)) {
        transitions.push_back(transition);
        // All transitions describe single-qubit gates with the qubit first.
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

    indexSlots(root);
    return slotSources_.lookup(extract.getResult());
  }

  // Index each linear tensor chain once. A write through a dynamic index
  // may change any constant slot, so discard the earlier contents.
  void indexSlots(Value root) {
    auto fromElements = root.getDefiningOp<qtensor::FromElementsOp>();
    const bool fresh = root.getDefiningOp<qtensor::AllocOp>() != nullptr;
    llvm::SmallDenseMap<int64_t, Value, 4> slots;
    bool originalSlotsKnown = true;
    qtensor::InsertOp lastDynamicInsert;
    for (auto tensor = root;;) {
      auto* user = *tensor.user_begin();
      if (auto insert = dyn_cast<qtensor::InsertOp>(user)) {
        if (auto index = getConstantIntValue(insert.getIndex())) {
          slots.insert_or_assign(*index, insert.getScalar());
          lastDynamicInsert = {};
        } else {
          slots.clear();
          originalSlotsKnown = false;
          lastDynamicInsert = insert;
        }
        tensor = insert.getResult();
        continue;
      }
      auto extract = dyn_cast<qtensor::ExtractOp>(user);
      if (!extract) {
        break;
      }
      Value source;
      if (auto index = getConstantIntValue(extract.getIndex())) {
        if (auto slot = slots.find(*index); slot != slots.end()) {
          source = slot->second;
        } else if (originalSlotsKnown) {
          if (fresh) {
            source = root;
          } else if (fromElements) {
            source = fromElements.getElements()[static_cast<size_t>(*index)];
          }
        }
      } else if (lastDynamicInsert &&
                 lastDynamicInsert.getIndex() == extract.getIndex()) {
        source = lastDynamicInsert.getScalar();
      } else if (fresh && originalSlotsKnown && slots.empty()) {
        source = root;
      }
      slotSources_.try_emplace(extract.getResult(), source);
      tensor = extract.getOutTensor();
    }
  }

  DenseMap<Value, Value> slotSources_;
};
} // namespace mlir::qco
