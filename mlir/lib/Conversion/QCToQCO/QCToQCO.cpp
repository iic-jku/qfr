/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Conversion/QCToQCO/QCToQCO.h"

#include "mqt/Dialect/CBit/IR/CBitDialect.h"
#include "mqt/Dialect/CBit/IR/CBitOps.h"
#include "mqt/Dialect/MQT/IR/MQTAttributes.h"
#include "mqt/Dialect/MQT/Utils/ConstantFolding.h"
#include "mqt/Dialect/QC/IR/QCDialect.h"
#include "mqt/Dialect/QC/IR/QCInterfaces.h"
#include "mqt/Dialect/QC/IR/QCOps.h"
#include "mqt/Dialect/QCO/IR/QCODialect.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QTensor/IR/QTensorDialect.h"
#include "mqt/Dialect/QTensor/IR/QTensorOps.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Region.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Rewrite/PatternApplicator.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Support/WalkResult.h"
#include "mlir/Transforms/RegionUtils.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/TypeSwitch.h"

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <tuple>
#include <utility>

namespace mlir {

using namespace qco;
using namespace qc;

#define GEN_PASS_DEF_QCTOQCO
#include "mqt/Conversion/QCToQCO/QCToQCO.h.inc"

namespace {

using RegisterId = std::size_t;

/// Provenance for a register-backed QC qubit reference
struct RegisterAccess {
  /// Stable identifier of the register the qubit belongs to
  RegisterId reg;
  /// Index of the qubit within its register
  Value index;
};

/// Indices already used for one register by a quantum operation.
struct SeenRegisterIndices {
  DenseSet<int64_t> constants;
  SmallVector<Value, 4> dynamicValues;
};

/// Qubit allocation mode
enum class AllocationMode : std::uint8_t {
  Unset,   //!< No allocation mode has been established yet.
  Static,  //!< The module uses static qubit allocation.
  Dynamic, //!< The module uses dynamic qubit allocation.
};

/// Track the latest QCO SSA value for each QC qubit reference and register,
/// with separate mappings for each region.
struct LoweringState {
  /// Original quantum arguments, retained while signatures are rewritten.
  DenseMap<Operation*, SmallVector<Value>> functionQubitArguments;
  /// A constant register position that a structured operation carries as a
  /// single qubit. The index stays null until it is materialized outside the
  /// operation.
  struct SlotCapture {
    RegisterId reg;
    int64_t position;
    Value index;
  };
  /// Quantum values a structured operation carries, in operand order: complete
  /// register tensors, single register slots, then standalone qubits.
  struct StructuredValues {
    SmallVector<Value> qubits;
    SmallVector<RegisterId> registers;
    SmallVector<SlotCapture> slots;
  };

  /// Per-region map from original QC qubit reference to its latest QCO SSA
  /// value.
  ///
  /// Consumed qubits retain a null entry to avoid linear-time erasure from the
  /// ordered map; the entries are discarded with the region.
  ///
  /// Keys are `Operation::getParentRegion()` for ops being converted (typically
  /// a `func.func` body or a modifier region).
  DenseMap<Region*, llvm::MapVector<Value, Value>> qubitMap;

  /// Per-region map from stable register identifiers to their latest QTensor
  /// SSA values.
  DenseMap<Region*, DenseMap<RegisterId, Value>> tensorMap;

  /// Transient map from source QC register values to stable identifiers.
  DenseMap<Value, RegisterId> registerIds;

  /// Transient provenance for register-backed QC qubit references.
  DenseMap<Value, RegisterAccess> registerAccesses;

  /// A register qubit taken out of its tensor, with the index to reinsert it.
  struct OpenSlot {
    Value index;
    Value qubit;
  };
  /// Constant-index register qubits kept in SSA form until the tensor itself
  /// is needed, keyed by the region owning the tensor mapping. First-use order
  /// makes reinsertion deterministic.
  DenseMap<std::pair<Region*, RegisterId>, llvm::MapVector<int64_t, OpenSlot>>
      openSlots;

  /// Immutable qubit reference buffers, in slot order.
  DenseMap<Value, SmallVector<Value>> referenceBuffers;
  /// Local tensors released at function return, in allocation order.
  DenseMap<Region*, SmallVector<RegisterId>> localReferenceRegisters;

  /// Original QC capture order for source and converted structured operations.
  DenseMap<Operation*, StructuredValues> structuredValues;

  /// The qubit allocation mode used in the module
  AllocationMode allocationMode = AllocationMode::Unset;

  /// Sets or validates the allocation mode, or emits an error if it conflicts.
  [[nodiscard]] LogicalResult ensureAllocationMode(AllocationMode requestedMode,
                                                   Operation* op) {
    if (allocationMode == AllocationMode::Unset) {
      allocationMode = requestedMode;
      return success();
    }
    if (allocationMode == requestedMode) {
      return success();
    }
    return op->emitOpError(
        "cannot mix static and dynamic qubit allocation modes in QC program");
  }
};

/// Share qubit and register mappings across conversion patterns.
template <typename OpType>
class LoweringPattern : public OpRewritePattern<OpType> {

public:
  LoweringPattern(MLIRContext* context, LoweringState* state)
      : OpRewritePattern<OpType>(context), state_(state) {}

  [[nodiscard]] LoweringState& getState() const { return *state_; }

private:
  LoweringState* state_;
};
} // namespace

/// Returns whether a type is ranked or unranked QC qubit storage.
[[nodiscard]] static bool isQubitMemrefType(const Type type) {
  const auto memref = dyn_cast<BaseMemRefType>(type);
  return memref && isa<qc::QubitType>(memref.getElementType());
}

/// Resolves the stable identifier for a source QC register value.
[[nodiscard]] static RegisterId lookupRegisterId(const LoweringState& state,
                                                 Value memref) {
  const auto it = state.registerIds.find(memref);
  assert(it != state.registerIds.end() && "QC register not found");
  return it->second;
}

/// Finds the nearest region-local map containing @p reference and
/// returns the pair containing the map and a mutable reference to the value in
/// the map.
template <typename Map, typename Key>
[[nodiscard]] static std::pair<Map*, Value*>
findRegionLocalMap(DenseMap<Region*, Map>& map, Operation* anchor,
                   Key reference) {
  for (auto* current = anchor->getParentRegion(); current != nullptr;
       current = current->getParentRegion()) {
    if (auto it = map.find(current); it != map.end()) {
      auto& regionMap = it->second;
      if (auto valueIt = regionMap.find(reference);
          valueIt != regionMap.end() && valueIt->second) {
        return {&regionMap, &valueIt->second};
      }
      return {&regionMap, nullptr};
    }
  }
  return {nullptr, nullptr};
}

/// Resolves the latest QCO SSA value for a QC qubit reference.
[[nodiscard]] static Value lookupMappedQubit(LoweringState& state,
                                             Operation* anchor, Value qcQubit) {
  const auto& [qubitMap, qubitValue] =
      findRegionLocalMap(state.qubitMap, anchor, qcQubit);
  assert(qubitMap != nullptr && qubitValue != nullptr && "QC qubit not found");
  return *qubitValue;
}

/// Resolves the latest QTensor SSA value for a QC register.
[[nodiscard]] static Value lookupMappedTensor(LoweringState& state,
                                              Operation* anchor,
                                              const RegisterId reg) {
  const auto& [tensorMap, tensorValue] =
      findRegionLocalMap(state.tensorMap, anchor, reg);
  assert(tensorMap != nullptr && tensorValue != nullptr &&
         "QC register not found");
  return *tensorValue;
}

/// Updates the latest QCO SSA value for a QC qubit reference.
static void assignMappedQubit(LoweringState& state, Operation* anchor,
                              Value qcQubit, Value qcoQubit) {
  auto [qubitMap, qubitValue] =
      findRegionLocalMap(state.qubitMap, anchor, qcQubit);
  if (qubitValue != nullptr) {
    *qubitValue = qcoQubit;
    return;
  }
  if (qubitMap != nullptr) {
    (*qubitMap)[qcQubit] = qcoQubit;
    return;
  }

  state.qubitMap[anchor->getParentRegion()][qcQubit] = qcoQubit;
}

/// Updates the latest QTensor SSA value for a QC register.
static void assignMappedTensor(LoweringState& state, Operation* anchor,
                               const RegisterId reg, Value tensor) {
  auto [tensorMap, tensorValue] =
      findRegionLocalMap(state.tensorMap, anchor, reg);

  if (tensorValue != nullptr) {
    *tensorValue = tensor;
    return;
  }
  if (tensorMap != nullptr) {
    (*tensorMap)[reg] = tensor;
    return;
  }
  state.tensorMap[anchor->getParentRegion()][reg] = tensor;
}

/// Returns the region whose tensor map holds the register visible at anchor.
[[nodiscard]] static Region* tensorRegion(LoweringState& state,
                                          Operation* anchor) {
  for (auto* region = anchor->getParentRegion(); region != nullptr;
       region = region->getParentRegion()) {
    if (state.tensorMap.contains(region)) {
      return region;
    }
  }
  return nullptr;
}

/// Reinserts open slots and returns the complete QTensor of a register.
[[nodiscard]] static Value flushTensor(LoweringState& state, Operation* anchor,
                                       const RegisterId reg,
                                       OpBuilder& builder) {
  auto tensor = lookupMappedTensor(state, anchor, reg);
  const auto slots = state.openSlots.find({tensorRegion(state, anchor), reg});
  if (slots == state.openSlots.end()) {
    return tensor;
  }
  for (auto& slot : llvm::make_second_range(slots->second)) {
    assert(slot.qubit && "open slot without qubit");
    assert(slot.index && "open slot without index");
    tensor = qtensor::InsertOp::create(builder, anchor->getLoc(), slot.qubit,
                                       tensor, slot.index)
                 .getResult();
  }
  state.openSlots.erase(slots);
  assignMappedTensor(state, anchor, reg, tensor);
  return tensor;
}

/// Resolves a range of QC qubits to their latest QCO values.
template <typename Range>
[[nodiscard]] static SmallVector<Value>
resolveMappedQubits(LoweringState& state, Operation* anchor,
                    const Range& qcQubits) {
  return llvm::map_to_vector(qcQubits, [&](Value qcQubit) {
    return lookupMappedQubit(state, anchor, qcQubit);
  });
}

/// Returns the structured parent whose quantum values a terminator yields.
[[nodiscard]] static Operation* structuredValueOwner(Operation* operation) {
  if (isa<scf::YieldOp, scf::ConditionOp>(operation)) {
    return operation->getParentOp();
  }
  return operation;
}

/// Bind the appended quantum operands in the same order as resolveAllValues.
static void bindCaptures(LoweringState& state, Region* region,
                         const LoweringState::StructuredValues& captures,
                         ValueRange values) {
  auto& tensors = state.tensorMap[region];
  auto& qubits = state.qubitMap[region];
  for (auto reg : captures.registers) {
    tensors[reg] = values.front();
    values = values.drop_front();
  }
  for (const auto& slot : captures.slots) {
    state.openSlots[{region, slot.reg}][slot.position] = {
        .index = slot.index,
        .qubit = values.front(),
    };
    values = values.drop_front();
  }
  for (auto [ref, value] : llvm::zip_equal(captures.qubits, values)) {
    qubits[ref] = value;
  }
}

/// Keep the capture layout for the replacement operation's terminators.
static const LoweringState::StructuredValues&
bindStructuredResults(LoweringState& state, Operation* source,
                      Operation* replacement, ValueRange results) {
  auto it = state.structuredValues.find(source);
  auto captures = std::move(it->second);
  state.structuredValues.erase(it);
  bindCaptures(state, source->getParentRegion(), captures, results);
  return state.structuredValues.try_emplace(replacement, std::move(captures))
      .first->second;
}

/// Extract a register qubit and retain the tensor with that slot open.
static Value extractQubit(LoweringState& state, Operation* anchor,
                          RegisterId reg, Value index, OpBuilder& builder) {
  auto extract = qtensor::ExtractOp::create(
      builder, anchor->getLoc(), lookupMappedTensor(state, anchor, reg), index);
  assignMappedTensor(state, anchor, reg, extract.getOutTensor());
  return extract.getResult();
}

/// Reuse an open slot or extract it with an index visible at the anchor.
static LoweringState::OpenSlot& getOrOpenSlot(LoweringState& state,
                                              Operation* anchor, RegisterId reg,
                                              int64_t position, Value index,
                                              OpBuilder& builder) {
  auto& slot = state.openSlots[{tensorRegion(state, anchor), reg}][position];
  if (!slot.qubit) {
    if (!index) {
      index =
          arith::ConstantIndexOp::create(builder, anchor->getLoc(), position);
    }
    slot.index = index;
    slot.qubit = extractQubit(state, anchor, reg, slot.index, builder);
  }
  return slot;
}

/// QCO operands and register provenance materialized for a QC op.
namespace {
struct MaterializedQubits {
  SmallVector<Value> values;
  SmallVector<std::optional<RegisterAccess>> accesses;
};
} // namespace

/// Materializes register-backed qubits immediately before a quantum op.
[[nodiscard]] static MaterializedQubits
materializeQubits(LoweringState& state, Operation* anchor, ValueRange qcQubits,
                  PatternRewriter& rewriter) {
  MaterializedQubits materialized;
  materialized.values.reserve(qcQubits.size());
  materialized.accesses.reserve(qcQubits.size());

  // A dynamic index may alias any open slot, so close those registers before
  // this operation claims constant slots of the same register.
  for (auto qcQubit : qcQubits) {
    if (const auto access = state.registerAccesses.find(qcQubit);
        access != state.registerAccesses.end() &&
        !getConstantIntValue(access->second.index)) {
      std::ignore = flushTensor(state, anchor, access->second.reg, rewriter);
    }
  }

  for (auto qcQubit : qcQubits) {
    const auto accessIt = state.registerAccesses.find(qcQubit);
    if (accessIt == state.registerAccesses.end()) {
      materialized.values.push_back(lookupMappedQubit(state, anchor, qcQubit));
      materialized.accesses.emplace_back();
      continue;
    }

    const auto access = accessIt->second;
    const auto constant = getConstantIntValue(access.index);
    auto qubit = constant ? getOrOpenSlot(state, anchor, access.reg, *constant,
                                          access.index, rewriter)
                                .qubit
                          : extractQubit(state, anchor, access.reg,
                                         access.index, rewriter);
    materialized.values.push_back(qubit);
    materialized.accesses.emplace_back(access);
  }

  return materialized;
}

/// Commits quantum-operation results to standalone mappings or QTensor.
static void commitQubits(LoweringState& state, Operation* anchor,
                         ValueRange qcQubits, ValueRange qcoQubits,
                         const MaterializedQubits& materialized,
                         PatternRewriter& rewriter) {
  assert(qcQubits.size() == qcoQubits.size());
  assert(qcQubits.size() == materialized.accesses.size());

  for (std::size_t i = qcQubits.size(); i > 0; --i) {
    const auto position = i - 1;
    const auto& access = materialized.accesses[position];
    if (!access) {
      assignMappedQubit(state, anchor, qcQubits[position], qcoQubits[position]);
      continue;
    }

    if (const auto constant = getConstantIntValue(access->index)) {
      state.openSlots[{tensorRegion(state, anchor), access->reg}][*constant]
          .qubit = qcoQubits[position];
      continue;
    }
    auto tensor = lookupMappedTensor(state, anchor, access->reg);
    auto insert = qtensor::InsertOp::create(
        rewriter, anchor->getLoc(), qcoQubits[position], tensor, access->index);
    assignMappedTensor(state, anchor, access->reg, insert.getResult());
  }
}

/// Resolves all structured QC state to QCO and QTensor values.
[[nodiscard]] static SmallVector<Value>
resolveAllValues(LoweringState& state, Operation* anchor, OpBuilder& builder) {
  auto* owner = structuredValueOwner(anchor);
  auto& captures = state.structuredValues.find(owner)->second;
  SmallVector<Value> values;
  values.reserve(captures.registers.size() + captures.slots.size() +
                 captures.qubits.size());
  for (auto reg : captures.registers) {
    values.push_back(flushTensor(state, anchor, reg, builder));
  }
  for (auto& slot : captures.slots) {
    auto& entry = getOrOpenSlot(state, anchor, slot.reg, slot.position,
                                slot.index, builder);
    slot.index = entry.index;
    values.push_back(entry.qubit);
  }
  for (auto qubit : captures.qubits) {
    values.push_back(lookupMappedQubit(state, anchor, qubit));
  }
  if (owner != anchor) {
    for (const auto& slot : captures.slots) {
      state.openSlots.erase({anchor->getParentRegion(), slot.reg});
    }
  }
  return values;
}

/// Hoist static qubit references into their function's entry block and keep
/// one reference per index, so each physical qubit has a single QC value.
static void normalizeStaticQubits(ArrayRef<qc::StaticOp> statics) {
  DenseMap<std::pair<Operation*, uint64_t>, qc::StaticOp> canonical;
  for (auto op : statics) {
    auto function = op->getParentOfType<func::FuncOp>();
    if (!function ||
        op->getParentWithTrait<OpTrait::IsIsolatedFromAbove>() != function) {
      continue;
    }
    // Pre-order collection visits a dominating reference first.
    const auto [kept, inserted] =
        canonical.try_emplace({function, op.getIndex()}, op);
    if (!inserted) {
      op.getQubit().replaceAllUsesWith(kept->second.getQubit());
      op.erase();
      continue;
    }
    auto& entry = function.getBody().front();
    if (op->getBlock() != &entry) {
      op->moveBefore(&entry, entry.begin());
    }
  }
}

static bool supportedStructuredControlFlow(Operation* operation) {
  return isa<scf::ForOp, scf::WhileOp, scf::IfOp, scf::IndexSwitchOp>(
      operation);
}

/// Rejects input unsupported by the lowering state.
[[nodiscard]] static LogicalResult
validateSupportedInput(Operation* root,
                       SmallVectorImpl<qc::StaticOp>& statics) {
  const auto result = root->walk<WalkOrder::PreOrder>([&](Operation*
                                                              operation) {
    if (auto ref = dyn_cast<qc::StaticOp>(operation)) {
      statics.push_back(ref);
      return WalkResult::advance();
    }
    if (operation->getNumSuccessors() != 0) {
      operation->emitOpError(
          "QC-to-QCO does not support unstructured control flow; use SCF "
          "operations");
      return WalkResult::interrupt();
    }
    if (auto function = dyn_cast<func::FuncOp>(operation)) {
      for (auto type : function.getArgumentTypes()) {
        if (!isQubitMemrefType(type)) {
          continue;
        }
        auto memref = dyn_cast<MemRefType>(type);
        if (!function.isPrivate() || !memref || memref.getRank() != 1 ||
            !memref.hasStaticShape() || !memref.getLayout().isIdentity() ||
            memref.getMemorySpace()) {
          function.emitOpError(
              "borrowed registers require private functions and fixed-size "
              "rank-one memrefs with identity layout and default memory space");
          return WalkResult::interrupt();
        }
      }
    }
    if (auto returnOp = dyn_cast<func::ReturnOp>(operation)) {
      auto function = returnOp->getParentOfType<func::FuncOp>();
      for (Value value : returnOp.getOperands()) {
        if (!isa<qc::QubitType>(value.getType())) {
          continue;
        }
        if (auto argument = dyn_cast<BlockArgument>(value);
            argument && argument.getOwner() == &function.getBody().front()) {
          returnOp.emitOpError(
              "cannot return a borrowed qubit argument explicitly; QC-to-QCO "
              "returns borrowed qubits implicitly");
          return WalkResult::interrupt();
        }
      }
      if (failed(qc::verifyDistinctQubitOperands(returnOp,
                                                 returnOp.getOperands()))) {
        return WalkResult::interrupt();
      }
    }

    if (isa<qc::AllocOp>(operation) ||
        (isa<memref::AllocOp, memref::AllocaOp>(operation) &&
         isQubitMemrefType(operation->getResult(0).getType()))) {
      auto function = operation->getParentOfType<func::FuncOp>();
      const bool atEntry =
          function && operation->getBlock() == &function.getBody().front();
      if (!atEntry &&
          (!function || isa<memref::AllocaOp>(operation) ||
           !supportedStructuredControlFlow(operation->getParentOp()) ||
           !qc::hasLocalRelease(operation))) {
        operation->emitOpError(
            "only quantum allocations released in the same block of "
            "supported SCF control flow may appear outside a function's "
            "entry block");
        return WalkResult::interrupt();
      }
    }

    Value released;
    if (auto dealloc = dyn_cast<qc::DeallocOp>(operation)) {
      released = dealloc.getQubit();
      if (auto load = released.getDefiningOp<memref::LoadOp>()) {
        released = load.getMemref();
      }
    } else if (auto memrefDealloc = dyn_cast<memref::DeallocOp>(operation);
               memrefDealloc &&
               isQubitMemrefType(memrefDealloc.getMemref().getType())) {
      released = memrefDealloc.getMemref();
    }
    if (released) {
      auto* region = released.getParentRegion();
      if (released.getDefiningOp<qc::StaticOp>()) {
        // Normalization hoists static references into their function.
        if (auto function = operation->getParentOfType<func::FuncOp>()) {
          region = &function.getBody();
        }
      }
      if (region != operation->getParentRegion()) {
        operation->emitOpError("cannot release a captured quantum reference");
        return WalkResult::interrupt();
      }
    }

    const bool isModifier = isa<qc::InvOp, qc::CtrlOp, qc::PowOp>(operation);
    for (Region& region : operation->getRegions()) {
      for (Block& block : region) {
        for (auto argument : block.getArguments()) {
          const bool isQubit = isa<qc::QubitType>(argument.getType());
          const bool isFunctionArgument =
              isa<func::FuncOp>(operation) &&
              &region == &cast<func::FuncOp>(operation).getBody() &&
              &block == &region.front();
          if (isFunctionArgument && isQubitMemrefType(argument.getType())) {
            for (auto* user : argument.getUsers()) {
              if (!isa<memref::LoadOp, memref::StoreOp, func::CallOp>(user)) {
                user->emitOpError("borrowed registers require loads, stores, "
                                  "or helper calls");
                return WalkResult::interrupt();
              }
            }
            continue;
          }
          if ((!isQubit && !isQubitMemrefType(argument.getType())) ||
              (isModifier && isQubit) || (isFunctionArgument && isQubit)) {
            continue;
          }

          operation->emitOpError(
              "cannot convert arbitrary qubit or qubit-register block "
              "arguments; only QC modifier qubit arguments are supported");
          return WalkResult::interrupt();
        }
      }
    }

    for (auto value : operation->getResults()) {
      if (isQubitMemrefType(value.getType())) {
        if (!isa<memref::AllocOp, memref::AllocaOp>(operation)) {
          operation->emitOpError(
              "requires a directly allocated qubit register");
          return WalkResult::interrupt();
        }
        if (cast<MemRefType>(value.getType()).getRank() != 1) {
          operation->emitOpError(
              "requires one-dimensional qubit register storage");
          return WalkResult::interrupt();
        }
        continue;
      }

      if (isa<qc::QubitType>(value.getType()) &&
          !isa<qc::AllocOp, qc::StaticOp, memref::LoadOp, func::CallOp>(
              operation)) {
        operation->emitOpError(
            "produces an unsupported qubit reference; use qc.alloc, "
            "qc.static, a qubit-register load, or a QC modifier "
            "argument");
        return WalkResult::interrupt();
      }
    }

    const bool supportsQuantumCaptures =
        isModifier || supportedStructuredControlFlow(operation);
    if (!supportsQuantumCaptures && operation->getNumRegions() != 0) {
      SetVector<Value> captures;
      getUsedValuesDefinedAbove(operation->getRegions(), captures);
      if (llvm::any_of(captures, [](Value value) {
            return isa<qc::QubitType>(value.getType()) ||
                   isQubitMemrefType(value.getType());
          })) {
        operation->emitOpError(
            "cannot capture quantum values in an unsupported region-bearing "
            "operation; use scf.for, scf.while, scf.if, or scf.index_switch");
        return WalkResult::interrupt();
      }
    }
    return WalkResult::advance();
  });
  return success(!result.wasInterrupted());
}

/// Gate-set programs can own fresh qubits returned by helpers.
static bool isOwnedBufferElement(Value qubit) {
  if (auto call = qubit.getDefiningOp<func::CallOp>()) {
    return mqt::preservesProgramQubits(call);
  }
  return isa_and_nonnull<qc::AllocOp>(qubit.getDefiningOp());
}

/// Returns a register index as a constant, folding constant index arithmetic.
[[nodiscard]] static std::optional<int64_t> constantIndex(Value index) {
  if (const auto constant = getConstantIntValue(index)) {
    return constant;
  }
  if (auto attr =
          dyn_cast_if_present<IntegerAttr>(mqt::valueToConstantAttr(index))) {
    return attr.getInt();
  }
  return std::nullopt;
}

/// Returns whether two index values compute the same value, as CSE would find.
[[nodiscard]] static bool sameIndexComputation(Value lhs, Value rhs) {
  if (lhs == rhs) {
    return true;
  }
  if (isa<BlockArgument>(lhs) || isa<BlockArgument>(rhs)) {
    return false;
  }
  // Compare each pair of SSA producers once, even when both operands of an
  // expression reuse the same subexpression.
  llvm::SmallSetVector<std::pair<Value, Value>, 8> pending;
  pending.insert({lhs, rhs});
  for (size_t i = 0; i < pending.size(); ++i) {
    auto [a, b] = pending[i];
    if (a == b) {
      continue;
    }
    auto* aOp = a.getDefiningOp();
    auto* bOp = b.getDefiningOp();
    if (aOp == nullptr || bOp == nullptr ||
        cast<OpResult>(a).getResultNumber() !=
            cast<OpResult>(b).getResultNumber() ||
        !isMemoryEffectFree(aOp) || !isMemoryEffectFree(bOp) ||
        !OperationEquivalence::isEquivalentTo(
            aOp, bOp,
            [&](Value x, Value y) {
              pending.insert({x, y});
              return success();
            },
            nullptr, OperationEquivalence::IgnoreLocations)) {
      return false;
    }
  }
  return true;
}

/// Validates a static reference buffer and records its slots.
[[nodiscard]] static LogicalResult
collectReferenceBuffer(memref::AllocaOp allocation, LoweringState& state,
                       DominanceInfo& dominance) {
  auto type = allocation.getType();
  auto function = allocation->getParentOfType<func::FuncOp>();
  if (!function || allocation->getBlock() != &function.getBody().front() ||
      !type.hasStaticShape() || type.getDimSize(0) <= 0 ||
      !type.getLayout().isIdentity() || type.getMemorySpace()) {
    return allocation.emitOpError(
        "requires an entry-block, non-empty static "
        "qubit reference buffer with identity layout");
  }
  // A slot can have later identity stores. Find its first initializer among
  // this buffer's own uses, which MLIR does not keep in program order.
  SmallVector<memref::StoreOp> initializers(
      static_cast<size_t>(type.getDimSize(0)));
  for (auto* user : allocation->getUsers()) {
    auto store = dyn_cast<memref::StoreOp>(user);
    if (!store || store->getBlock() != allocation->getBlock() ||
        (!store.getValue().getDefiningOp<qc::StaticOp>() &&
         !isOwnedBufferElement(store.getValue()))) {
      continue;
    }
    const auto index = getConstantIntValue(store.getIndices().front());
    if (index && *index >= 0 && *index < type.getDimSize(0)) {
      auto& first = initializers[*index];
      if (!first || store->isBeforeInBlock(first)) {
        first = store;
      }
    }
  }

  const auto reg = state.registerIds.size();
  state.registerIds.try_emplace(allocation, reg);
  auto& elements = state.referenceBuffers[allocation];
  elements.reserve(initializers.size());
  Operation* finalInitialization = nullptr;
  for (auto store : initializers) {
    if (!store) {
      return allocation.emitOpError(
          "reference buffers must be fully initialized");
    }
    auto qubit = store.getValue();
    if (!state.registerAccesses
             .try_emplace(qubit,
                          RegisterAccess{
                              .reg = reg,
                              .index = store.getIndices().front(),
                          })
             .second) {
      return store.emitOpError("reference buffers require distinct qubits "
                               "initialized once per slot");
    }
    elements.push_back(qubit);
    if (finalInitialization == nullptr ||
        finalInitialization->isBeforeInBlock(store)) {
      finalInitialization = store;
    }
  }
  for (auto reference : elements) {
    const bool owned = !reference.getDefiningOp<qc::StaticOp>();
    if (owned && !dominance.properlyDominates(reference.getDefiningOp(),
                                              allocation.getOperation())) {
      return allocation.emitOpError(
          "owned reference buffers require their qubits before storage");
    }
    for (auto* user : reference.getUsers()) {
      if ((!owned || isa<qc::DeallocOp>(user)) &&
          !dominance.properlyDominates(allocation.getOperation(), user)) {
        return user->emitOpError(
            "reference buffers must precede physical qubit uses and owned "
            "qubit releases");
      }
    }
  }
  for (auto* user : allocation->getUsers()) {
    if (isa<memref::StoreOp>(user)) {
      continue;
    }
    if (!isa<memref::LoadOp, func::CallOp>(user) ||
        !dominance.properlyDominates(finalInitialization, user)) {
      return user->emitOpError("reference initialization must precede "
                               "all register loads and helper calls");
    }
  }
  return success();
}

/// Rejects register-backed operands that alias within one operation.
[[nodiscard]] static LogicalResult
checkDistinctOperands(Operation* operation, const LoweringState& state) {
  ValueRange operands;
  DenseSet<RegisterId> borrowedRegisters;
  if (auto unitary = dyn_cast<qc::UnitaryOpInterface>(operation)) {
    operands = unitary.getQubits();
  } else if (auto call = dyn_cast<func::CallOp>(operation)) {
    operands = call.getOperands();
    for (auto operand : call.getOperands()) {
      if (isQubitMemrefType(operand.getType()) &&
          !borrowedRegisters.insert(lookupRegisterId(state, operand)).second) {
        return call.emitOpError("requires distinct borrowed register operands");
      }
    }
  }
  if (operands.size() < 2 && borrowedRegisters.empty()) {
    return success();
  }
  if (failed(qc::verifyDistinctQubitOperands(operation, operands))) {
    return failure();
  }
  DenseMap<RegisterId, SeenRegisterIndices> registerIndices;
  for (auto qubit : operands) {
    if (!isa<qc::QubitType>(qubit.getType())) {
      continue;
    }
    const auto access = state.registerAccesses.find(qubit);
    if (access == state.registerAccesses.end()) {
      continue;
    }
    if (borrowedRegisters.contains(access->second.reg)) {
      return operation->emitOpError(
          "cannot borrow a register together with one of its qubits");
    }
    auto& seen = registerIndices[access->second.reg];
    if (const auto constant = constantIndex(access->second.index)) {
      if (!seen.constants.insert(*constant).second) {
        return operation->emitOpError(
            "requires distinct qubit operands; register-backed operands "
            "have the same constant index");
      }
      continue;
    }
    if (llvm::any_of(seen.dynamicValues, [&](Value index) {
          return sameIndexComputation(index, access->second.index);
        })) {
      return operation->emitOpError(
          "requires distinct qubit operands; register-backed operands use "
          "the same dynamic index");
    }
    seen.dynamicValues.push_back(access->second.index);
  }
  return success();
}

/// Rejects stores that move a qubit to another register slot.
[[nodiscard]] static LogicalResult checkRegisterStore(memref::StoreOp store,
                                                      LoweringState& state) {
  if (!isa<qc::QubitType>(store.getValue().getType())) {
    return success();
  }
  const auto access = state.registerAccesses.find(store.getValue());
  if (access == state.registerAccesses.end() ||
      access->second.reg != lookupRegisterId(state, store.getMemref())) {
    return store.emitOpError(
        "cannot replace a qubit in a stable register slot");
  }
  const auto source = constantIndex(access->second.index);
  const auto dest = constantIndex(store.getIndices().front());
  if (source && dest && *source != *dest) {
    return store.emitOpError(
        "cannot replace a qubit in a stable register slot");
  }
  return success();
}

/// Collects stable register identifiers and load provenance, and validates
/// register use, in one pre-order walk: registers and loads dominate their
/// uses, so each check sees the accesses it needs.
[[nodiscard]] static LogicalResult
collectRegisterAccesses(ModuleOp moduleOp, LoweringState& state) {
  DominanceInfo dominance(moduleOp);
  const auto result = moduleOp.walk<WalkOrder::PreOrder>(
      [&](Operation* operation) -> WalkResult {
        const auto status =
            llvm::TypeSwitch<Operation*, LogicalResult>(operation)
                .Case([&](func::FuncOp function) {
                  for (auto argument : function.getArguments()) {
                    if (isQubitMemrefType(argument.getType())) {
                      const auto reg = state.registerIds.size();
                      state.registerIds.try_emplace(argument, reg);
                    }
                  }
                  return success();
                })
                .Case([&](memref::AllocOp op) {
                  if (isa<qc::QubitType>(op.getType().getElementType())) {
                    const auto reg = state.registerIds.size();
                    state.registerIds.try_emplace(op.getResult(), reg);
                  }
                  return success();
                })
                .Case([&](memref::AllocaOp op) {
                  return isa<qc::QubitType>(op.getType().getElementType())
                             ? collectReferenceBuffer(op, state, dominance)
                             : success();
                })
                .Case([&](memref::LoadOp op) -> LogicalResult {
                  if (!isa<qc::QubitType>(
                          op.getMemRefType().getElementType())) {
                    return success();
                  }
                  if (op.getMemRefType().getRank() != 1 ||
                      op.getIndices().size() != 1) {
                    return op.emitOpError(
                        "requires one-dimensional qubit register storage");
                  }
                  const auto regIt = state.registerIds.find(op.getMemref());
                  if (regIt == state.registerIds.end()) {
                    return op.emitOpError(
                        "requires a directly allocated qubit register");
                  }
                  state.registerAccesses.try_emplace(
                      op.getResult(), RegisterAccess{
                                          .reg = regIt->second,
                                          .index = op.getIndices().front(),
                                      });
                  return success();
                })
                .Case([&](memref::StoreOp store) {
                  return checkRegisterStore(store, state);
                })
                .Default([&](Operation* op) {
                  return checkDistinctOperands(op, state);
                });
        return failed(status) ? WalkResult::interrupt() : WalkResult::advance();
      });
  if (result.wasInterrupted()) {
    return failure();
  }

  for (auto qubit : llvm::make_first_range(state.registerAccesses)) {
    for (auto* user : qubit.getUsers()) {
      auto load = qubit.getDefiningOp<memref::LoadOp>();
      const bool consumesReference =
          isa<qc::DeallocOp>(user) &&
          (isOwnedBufferElement(qubit) ||
           (load && load.getMemref().getDefiningOp<memref::AllocaOp>()));
      if (!consumesReference &&
          !isa<qc::UnitaryOpInterface, qc::MeasureOp, qc::ResetOp, qc::DelayOp,
               func::CallOp, memref::StoreOp>(user)) {
        return user->emitOpError("cannot consume or return a register-backed "
                                 "qubit reference");
      }
    }
  }
  return success();
}

/// Classify captures using the register bindings live at this operation.
static bool collectStructuredCaptures(Operation* operation,
                                      LoweringState& state) {
  struct RegisterUses {
    llvm::MapVector<int64_t, Value> positions;
    size_t slotCountAcrossArms = 0;
    bool needsTensor = false;
  };
  llvm::MapVector<RegisterId, RegisterUses> registers;
  SetVector<Value> qubits;
  const bool isMultiwaySwitch = operation->getNumRegions() > 2;
  llvm::SmallDenseSet<std::pair<RegisterId, int64_t>> slotsInArm;
  auto collectUse = [&](OpOperand* use) {
    auto value = use->get();
    RegisterId reg;
    Value index;
    if (auto access = state.registerAccesses.find(value);
        access != state.registerAccesses.end()) {
      reg = access->second.reg;
      index = access->second.index;
    } else if (isQubitMemrefType(value.getType())) {
      reg = lookupRegisterId(state, value);
      if (auto load = dyn_cast<memref::LoadOp>(use->getOwner())) {
        if (load.getResult().use_empty()) {
          return;
        }
        index = load.getIndices().front();
      }
    } else {
      if (isa<qc::QubitType>(value.getType())) {
        qubits.insert(value);
      }
      return;
    }
    auto& entry = registers[reg];
    if (entry.needsTensor) {
      return;
    }
    auto position = index ? getConstantIntValue(index) : std::nullopt;
    if (!position) {
      entry.needsTensor = true;
      return;
    }
    if (isMultiwaySwitch && slotsInArm.insert({reg, *position}).second) {
      ++entry.slotCountAcrossArms;
    }
    if (!index.getParentRegion()->isAncestor(operation->getParentRegion())) {
      index = {};
    }
    entry.positions.try_emplace(*position, index);
  };
  for (Region& region : operation->getRegions()) {
    slotsInArm.clear();
    visitUsedValuesDefinedAbove(region, region, collectUse);
  }
  if (qubits.empty() && registers.empty()) {
    return false;
  }
  // A nested switch can need the complete register even when all its indices
  // are constant. Keep it available if this operation would split the register.
  const bool hasNestedSwitch =
      llvm::any_of(registers,
                   [](const auto& reg) {
                     return !reg.second.needsTensor &&
                            reg.second.positions.size() > 1;
                   }) &&
      operation
          ->walk([&](scf::IndexSwitchOp candidate) {
            return candidate != operation && candidate->getNumRegions() > 2
                       ? WalkResult::interrupt()
                       : WalkResult::advance();
          })
          .wasInterrupted();
  auto& captures = state.structuredValues[operation];
  captures.qubits = qubits.takeVector();
  for (auto& [reg, entry] : registers) {
    // Every arm receives every slot. Each arm can save one extract/insert
    // pair per slot it uses, even if several gates act on that slot.
    if (entry.needsTensor || (hasNestedSwitch && entry.positions.size() > 1) ||
        (isMultiwaySwitch &&
         entry.positions.size() - 1 >
             2 * entry.slotCountAcrossArms / operation->getNumRegions())) {
      captures.registers.push_back(reg);
      continue;
    }
    // A register already split by an enclosing operation has only slot mappings
    // here.
    auto* tensor = findRegionLocalMap(state.tensorMap, operation, reg).second;
    if (tensor != nullptr) {
      // Moving a load out of a region requires a statically in-bounds slot.
      const auto extent =
          cast<RankedTensorType>(tensor->getType()).getDimSize(0);
      if (llvm::any_of(entry.positions, [extent](const auto& slot) {
            return slot.first < 0 || slot.first >= extent;
          })) {
        captures.registers.push_back(reg);
        continue;
      }
    }
    for (auto [position, index] : entry.positions) {
      captures.slots.push_back({reg, position, index});
    }
  }
  return true;
}

// Keep the block and its argument identities; only their types change. All
// uses inside the moved body are lowered before the pass verifier runs.
static void moveModifierRegion(Region& source, Region& destination,
                               PatternRewriter& rewriter) {
  rewriter.inlineRegionBefore(source, destination, destination.end());
  // Modifier arguments are qubits by contract. Preserve their identities so
  // the original child operations remain in the traversal worklist.
  for (auto argument : destination.front().getArguments()) {
    argument.setType(qco::QubitType::get(rewriter.getContext()));
  }
}

static void initializeModifierRegionState(Operation* op, LoweringState& state) {
  auto& region = op->getRegion(0);
  auto args = region.front().getArguments();
  state.tensorMap[&region];
  auto& qubits = state.qubitMap[&region];
  for (auto arg : args) {
    qubits[arg] = arg;
  }
}

/// Returns whether the type changes when lowering QC references to QCO values.
[[nodiscard]] static bool isQCType(Type type) {
  auto memref = dyn_cast<MemRefType>(type);
  return isa<qc::QubitType>(type) ||
         (memref && isa<qc::QubitType>(memref.getElementType()));
}

[[nodiscard]] static Type convertQCType(Type type) {
  if (isa<qc::QubitType>(type)) {
    return qco::QubitType::get(type.getContext());
  }
  if (auto memref = dyn_cast<MemRefType>(type);
      memref && isa<qc::QubitType>(memref.getElementType())) {
    return RankedTensorType::get(memref.getShape(),
                                 qco::QubitType::get(type.getContext()));
  }
  return type;
}

namespace {

/// Converts func.return and sinks remaining live qubits.
///
/// QC uses reference semantics and does not enforce linear semantics for
/// qubits. After conversion, QCO requires that every qubit SSA value is
/// consumed exactly once. For allocations (including static qubits), the sink
/// is `qco.sink`. This pattern inserts `qco.sink` operations for all still-live
/// qubits tracked in the lowering state right before the return.
struct ConvertFuncReturnOp final : LoweringPattern<func::ReturnOp> {
  using LoweringPattern::LoweringPattern;

  LogicalResult matchAndRewrite(func::ReturnOp op,
                                PatternRewriter& rewriter) const override {
    auto& state = getState();
    auto* funcRegion = op->getParentRegion();
    auto& map = state.qubitMap[funcRegion];

    // Build return values from qubitMap and collect live qubit information.
    // A qubit from the current scope is considered alive if it is returned
    // from the function. Otherwise, it is considered dead.
    SmallVector<Value> returnValues;
    returnValues.reserve(op.getNumOperands());
    DenseSet<Value> liveQubits;
    for (auto qcOperand : op.getOperands()) {
      if (auto* it = map.find(qcOperand); it != map.end() && it->second) {
        auto latest = it->second;
        returnValues.emplace_back(latest);
        liveQubits.insert(latest);
      } else {
        returnValues.emplace_back(qcOperand);
      }
    }
    auto function = op->getParentOfType<func::FuncOp>();
    for (Value argument : state.functionQubitArguments[function]) {
      if (auto reg = state.registerIds.find(argument);
          reg != state.registerIds.end()) {
        returnValues.emplace_back(
            flushTensor(state, op, reg->second, rewriter));
        continue;
      }
      auto* const current = map.find(argument);
      if (current == map.end() || !current->second) {
        return op.emitOpError(
            "cannot convert a function that consumes a qubit argument");
      }
      returnValues.emplace_back(current->second);
      liveQubits.insert(current->second);
    }

    // Deallocate dead qubit values
    for (auto qcoQubit : llvm::make_second_range(map)) {
      if (qcoQubit && !liveQubits.contains(qcoQubit)) {
        SinkOp::create(rewriter, op.getLoc(), qcoQubit);
      }
    }
    for (auto reg : state.localReferenceRegisters[funcRegion]) {
      qtensor::DeallocOp::create(rewriter, op.getLoc(),
                                 flushTensor(state, op, reg, rewriter));
    }
    state.localReferenceRegisters.erase(funcRegion);
    state.qubitMap.erase(funcRegion);
    state.tensorMap.erase(funcRegion);
    state.functionQubitArguments.erase(function);

    rewriter.replaceOpWithNewOp<func::ReturnOp>(op, returnValues);
    return success();
  }
};

struct ConvertFuncOp final : LoweringPattern<func::FuncOp> {
  using LoweringPattern::LoweringPattern;

  LogicalResult matchAndRewrite(func::FuncOp op,
                                PatternRewriter& rewriter) const override {
    if (llvm::none_of(op.getArgumentTypes(), isQCType) &&
        llvm::none_of(op.getResultTypes(), isQCType)) {
      return failure();
    }

    auto inputs = llvm::map_to_vector(op.getArgumentTypes(), convertQCType);
    auto results = llvm::map_to_vector(op.getResultTypes(), convertQCType);

    SmallVector<unsigned> qubitArguments;
    SmallVector<DictionaryAttr> resultAttrs;
    for (unsigned index = 0; index < op.getNumResults(); ++index) {
      resultAttrs.emplace_back(op.getResultAttrDict(index));
    }
    for (auto [index, type] : llvm::enumerate(op.getArgumentTypes())) {
      if (isa<qc::QubitType>(type) || isQubitMemrefType(type)) {
        qubitArguments.emplace_back(index);
        results.emplace_back(inputs[index]);
        resultAttrs.emplace_back(DictionaryAttr::get(op.getContext()));
      }
    }

    SmallVector<Value> originalArguments(op.getArguments());
    rewriter.modifyOpInPlace(op, [&] {
      op.setType(rewriter.getFunctionType(inputs, results));
      function_interface_impl::setAllResultAttrDicts(op, resultAttrs);
    });

    if (op.isExternal()) {
      return success();
    }
    // Append the full signature to preserve interleaved order without shifting
    // arguments. Keep source QC identities until their users are lowered.
    auto& block = op.getBody().front();
    const auto numOriginalArguments = block.getNumArguments();
    for (auto [source, type] : llvm::zip_equal(originalArguments, inputs)) {
      auto converted = block.addArgument(type, source.getLoc());
      if (source.getType() == type) {
        rewriter.replaceAllUsesWith(source, converted);
      }
    }
    auto& map = getState().qubitMap[&op.getBody()];
    auto& functionArguments = getState().functionQubitArguments[op];
    for (unsigned index : qubitArguments) {
      Value converted = block.getArgument(numOriginalArguments + index);
      if (auto reg = getState().registerIds.find(originalArguments[index]);
          reg != getState().registerIds.end()) {
        const auto id = reg->second;
        getState().tensorMap[&op.getBody()][id] = converted;
        getState().registerIds.try_emplace(converted, id);
      } else {
        map[originalArguments[index]] = converted;
      }
      functionArguments.emplace_back(originalArguments[index]);
    }
    return success();
  }
};

struct ConvertFuncCallOp final : LoweringPattern<func::CallOp> {
  using LoweringPattern::LoweringPattern;

  LogicalResult matchAndRewrite(func::CallOp op,
                                PatternRewriter& rewriter) const override {
    auto& state = getState();
    SmallVector<Value> qcQubits;
    for (auto operand : op.getOperands()) {
      if (isa<qc::QubitType, qco::QubitType>(operand.getType())) {
        qcQubits.emplace_back(operand);
      }
    }
    auto resultTypes = llvm::map_to_vector(op.getResultTypes(), convertQCType);
    auto materialized = materializeQubits(state, op, qcQubits, rewriter);
    SmallVector<Value> operands(op.getOperands());
    SmallVector<unsigned> quantumArguments;
    size_t qubitIndex = 0;
    for (auto [index, source] : llvm::enumerate(op.getOperands())) {
      if (auto reg = state.registerIds.find(source);
          reg != state.registerIds.end()) {
        operands[index] = flushTensor(state, op, reg->second, rewriter);
      } else if (isa<qc::QubitType, qco::QubitType>(source.getType())) {
        operands[index] = materialized.values[qubitIndex++];
      } else {
        continue;
      }
      quantumArguments.emplace_back(index);
      resultTypes.emplace_back(operands[index].getType());
    }
    auto call = func::CallOp::create(rewriter, op.getLoc(), op.getCallee(),
                                     resultTypes, operands);
    call->setAttrs(op->getAttrs());
    if (auto attrs = op.getResAttrsAttr()) {
      SmallVector<Attribute> resultAttrs(attrs.getValue());
      resultAttrs.append(quantumArguments.size(),
                         rewriter.getDictionaryAttr({}));
      call.setResAttrsAttr(rewriter.getArrayAttr(resultAttrs));
    }

    for (auto [index, source] : llvm::enumerate(op.getResults())) {
      if (isa<qc::QubitType>(source.getType())) {
        state.qubitMap[op->getParentRegion()][source] = call.getResult(index);
      }
    }
    SmallVector<Value> qubitResults;
    for (auto [index, result] :
         llvm::zip_equal(quantumArguments,
                         call.getResults().drop_front(op.getNumResults()))) {
      if (auto reg = state.registerIds.find(op.getOperand(index));
          reg != state.registerIds.end()) {
        assignMappedTensor(state, op, reg->second, result);
      } else {
        qubitResults.emplace_back(result);
      }
    }
    commitQubits(state, op, qcQubits, qubitResults, materialized, rewriter);
    // Classical values use normal SSA replacement; QC references keep their
    // identity and resolve through the state map until deferred source erasure.
    for (auto [source, result] :
         llvm::zip_equal(op.getResults(),
                         call.getResults().take_front(op.getNumResults()))) {
      if (!isa<qc::QubitType>(source.getType())) {
        rewriter.replaceAllUsesWith(source, result);
      }
    }
    if (llvm::none_of(op.getResultTypes(), isQCType)) {
      rewriter.eraseOp(op);
    }
    return success();
  }
};

struct ConvertQCCallOp final : LoweringPattern<qc::CallOp> {
  using LoweringPattern::LoweringPattern;

  LogicalResult matchAndRewrite(qc::CallOp op,
                                PatternRewriter& rewriter) const override {
    auto& state = getState();
    const auto firstQubit = llvm::find_if(op.getOperands(), [](Value operand) {
      return isa<qc::QubitType, qco::QubitType>(operand.getType());
    });
    const auto numParams = static_cast<size_t>(
        std::distance(op.getOperands().begin(), firstQubit));
    auto qcQubits = op.getOperands().drop_front(numParams);
    auto materialized = materializeQubits(state, op, qcQubits, rewriter);
    SmallVector<Value> operands(op.getOperands().take_front(numParams));
    llvm::append_range(operands, materialized.values);
    auto call = qco::CallOp::create(rewriter, op.getLoc(), op.getCalleeAttr(),
                                    operands);
    call->setAttrs(op->getAttrs());
    call.removeResAttrsAttr();
    commitQubits(state, op, qcQubits, call.getOutputQubits(), materialized,
                 rewriter);
    rewriter.eraseOp(op);
    return success();
  }
};

struct ConvertMemRefAllocOp final : LoweringPattern<memref::AllocOp> {
  using LoweringPattern::LoweringPattern;

  LogicalResult matchAndRewrite(memref::AllocOp op,
                                PatternRewriter& rewriter) const override {
    if (!isa<qc::QubitType>(op.getType().getElementType())) {
      return failure();
    }

    auto shape = op.getType().getShape();
    if (shape.size() != 1) {
      return failure();
    }
    if (failed(getState().ensureAllocationMode(AllocationMode::Dynamic,
                                               op.getOperation()))) {
      return failure();
    }

    qtensor::AllocOp alloc;
    if (shape[0] == ShapedType::kDynamic) {
      alloc = qtensor::AllocOp::create(rewriter, op.getLoc(),
                                       op.getDynamicSizes()[0]);
    } else {
      auto size =
          arith::ConstantIndexOp::create(rewriter, op.getLoc(), shape[0]);
      alloc = qtensor::AllocOp::create(rewriter, op.getLoc(), size.getResult());
    }
    alloc->setDiscardableAttrs(op->getDiscardableAttrDictionary());

    auto& state = getState();
    auto memref = op.getResult();
    state.tensorMap[op->getParentRegion()][lookupRegisterId(state, memref)] =
        alloc.getResult();
    // Source identity retained until all QC users are lowered.

    return success();
  }
};

/// Rebuild an immutable reference buffer as a qubit tensor.
struct ConvertMemRefAllocaOp final : LoweringPattern<memref::AllocaOp> {
  using LoweringPattern::LoweringPattern;

  LogicalResult matchAndRewrite(memref::AllocaOp op,
                                PatternRewriter& rewriter) const override {
    auto& state = getState();
    const auto buffer = state.referenceBuffers.find(op.getResult());
    if (buffer == state.referenceBuffers.end()) {
      return failure();
    }
    const auto reg = lookupRegisterId(state, op.getResult());
    SmallVector<Value> qubits;
    qubits.reserve(buffer->second.size());
    for (auto [index, element] : llvm::enumerate(buffer->second)) {
      if (auto physical = element.getDefiningOp<qc::StaticOp>()) {
        if (failed(state.ensureAllocationMode(AllocationMode::Static, op))) {
          return failure();
        }
        qubits.push_back(
            qco::StaticOp::create(rewriter, op.getLoc(), physical.getIndex()));
      } else {
        qubits.push_back(lookupMappedQubit(state, op, element));
        assignMappedQubit(state, op, element, nullptr);
      }
      auto offset = arith::ConstantIndexOp::create(rewriter, op.getLoc(),
                                                   static_cast<int64_t>(index));
      state.registerAccesses[element] = {.reg = reg, .index = offset};
    }
    auto tensor =
        qtensor::FromElementsOp::create(rewriter, op.getLoc(), qubits);
    tensor->setDiscardableAttrs(op->getDiscardableAttrDictionary());
    assignMappedTensor(state, op, reg, tensor.getResult());
    state.localReferenceRegisters[op->getParentRegion()].push_back(reg);
    // Source identity retained until all QC users are lowered.
    return success();
  }
};

/// A valid register store preserves the reference already in that slot.
struct ConvertMemRefStoreOp final : LoweringPattern<memref::StoreOp> {
  using LoweringPattern::LoweringPattern;

  LogicalResult matchAndRewrite(memref::StoreOp op,
                                PatternRewriter& rewriter) const override {
    if (!isa<qc::QubitType>(op.getValue().getType())) {
      return failure();
    }
    rewriter.eraseOp(op);
    return success();
  }
};

struct ConvertMemRefDeallocOp final : LoweringPattern<memref::DeallocOp> {
  using LoweringPattern::LoweringPattern;

  LogicalResult matchAndRewrite(memref::DeallocOp op,
                                PatternRewriter& rewriter) const override {
    auto memref = op.getMemref();
    if (!isa<qc::QubitType>(memref.getType().getElementType())) {
      return failure();
    }

    auto& state = getState();
    const auto reg = lookupRegisterId(state, memref);
    auto qtensor = flushTensor(state, op.getOperation(), reg, rewriter);
    state.tensorMap[op->getParentRegion()].erase(reg);

    rewriter.replaceOpWithNewOp<qtensor::DeallocOp>(op, qtensor);
    return success();
  }
};

/// Sink the latest mapped qubit value and mark its QC reference as consumed.
struct ConvertQCDeallocOp final : LoweringPattern<DeallocOp> {
  using LoweringPattern::LoweringPattern;

  LogicalResult matchAndRewrite(DeallocOp op,
                                PatternRewriter& rewriter) const override {
    auto& state = getState();
    auto& qubitMap = state.qubitMap[op->getParentRegion()];
    auto* operation = op.getOperation();

    auto qcQubit = op.getQubit();
    if (mqt::preservesProgramQubits(op) &&
        state.registerAccesses.contains(qcQubit)) {
      // Program allocations share the reference buffer's function lifetime.
      rewriter.eraseOp(op);
      return success();
    }
    const SmallVector<Value, 1> qcQubits{qcQubit};
    auto materialized = materializeQubits(state, operation, qcQubits, rewriter);

    rewriter.replaceOpWithNewOp<SinkOp>(op, materialized.values.front());

    // Retain the slot so deallocation does not shift the ordered map.
    qubitMap[qcQubit] = nullptr;

    return success();
  }
};

/// Measure the latest mapped qubit, retain its output in the lowering state,
/// and replace the QC measurement's classical result.
struct ConvertQCMeasureOp final : LoweringPattern<qc::MeasureOp> {
  using LoweringPattern::LoweringPattern;

  LogicalResult matchAndRewrite(qc::MeasureOp op,
                                PatternRewriter& rewriter) const override {
    auto& state = getState();
    auto* operation = op.getOperation();
    auto qcQubit = op.getQubit();
    const SmallVector<Value, 1> qcQubits{qcQubit};
    auto materialized = materializeQubits(state, operation, qcQubits, rewriter);

    // Create qco.measure (returns both output qubit and bit result)
    auto qcoOp =
        qco::MeasureOp::create(rewriter, op.getLoc(), materialized.values[0]);

    const SmallVector<Value, 1> qcoQubits{qcoOp.getQubitOut()};
    commitQubits(state, operation, qcQubits, qcoQubits, materialized, rewriter);

    rewriter.replaceOp(op, qcoOp.getResult());

    return success();
  }
};

struct ConvertQCDelayOp final : LoweringPattern<qc::DelayOp> {
  using LoweringPattern::LoweringPattern;

  LogicalResult matchAndRewrite(qc::DelayOp op,
                                PatternRewriter& rewriter) const override {
    auto& state = getState();
    auto inputs = op->getOperands();
    auto materialized = materializeQubits(state, op, inputs, rewriter);
    auto delay =
        qco::DelayOp::create(rewriter, op.getLoc(), materialized.values.front(),
                             op.getDuration(), op.getUnitAttr());
    commitQubits(state, op, inputs, delay->getResults(), materialized,
                 rewriter);
    rewriter.eraseOp(op);
    return success();
  }
};

/// Reset the latest mapped qubit and retain its output in the lowering state.
struct ConvertQCResetOp final : LoweringPattern<qc::ResetOp> {
  using LoweringPattern::LoweringPattern;

  LogicalResult matchAndRewrite(qc::ResetOp op,
                                PatternRewriter& rewriter) const override {
    auto& state = getState();
    auto* operation = op.getOperation();
    auto qcQubit = op.getQubit();
    const SmallVector<Value, 1> qcQubits{qcQubit};
    auto materialized = materializeQubits(state, operation, qcQubits, rewriter);

    auto qcoOp =
        qco::ResetOp::create(rewriter, op.getLoc(), materialized.values[0]);

    const SmallVector<Value, 1> qcoQubits{qcoOp.getQubitOut()};
    commitQubits(state, operation, qcQubits, qcoQubits, materialized, rewriter);

    rewriter.eraseOp(op);

    return success();
  }
};

template <typename QCOpType, typename QCOOpType, std::size_t NumTargets,
          std::size_t NumParams>
struct ConvertQCGateToQCO final : LoweringPattern<QCOpType> {
  using LoweringPattern<QCOpType>::LoweringPattern;

  template <std::size_t... TargetIndices, std::size_t... ParamIndices>
  auto createGate(PatternRewriter& rewriter, QCOpType op, ValueRange qcoTargets,
                  std::index_sequence<TargetIndices...> /*targets*/,
                  std::index_sequence<ParamIndices...> /*params*/) const {
    auto params = op.getParameters();
    return QCOOpType::create(rewriter, op.getLoc(),
                             qcoTargets[TargetIndices]...,
                             params[ParamIndices]...);
  }

  LogicalResult matchAndRewrite(QCOpType op,
                                PatternRewriter& rewriter) const override {
    auto& state = this->getState();
    auto qcTargets = op.getTargets();
    auto materialized = materializeQubits(state, op, qcTargets, rewriter);
    auto qcoOp = createGate(rewriter, op, materialized.values,
                            std::make_index_sequence<NumTargets>{},
                            std::make_index_sequence<NumParams>{});

    commitQubits(state, op, qcTargets, qcoOp.getOutputTargets(), materialized,
                 rewriter);

    rewriter.eraseOp(op);

    return success();
  }
};

/// Converts a variadic dense qc.unitary to its value-semantics form.
struct ConvertQCUnitaryOp final : LoweringPattern<qc::UnitaryOp> {
  using LoweringPattern::LoweringPattern;

  LogicalResult matchAndRewrite(qc::UnitaryOp op,
                                PatternRewriter& rewriter) const override {
    auto& state = getState();
    auto* operation = op.getOperation();
    auto qcQubits = op.getQubits();
    auto materialized = materializeQubits(state, operation, qcQubits, rewriter);
    auto qcoOp = qco::UnitaryOp::create(rewriter, op.getLoc(),
                                        materialized.values, op.getMatrix());

    commitQubits(state, operation, qcQubits, qcoOp.getQubitsOut(), materialized,
                 rewriter);
    rewriter.eraseOp(op);
    return success();
  }
};

struct ConvertQCBarrierOp final : LoweringPattern<qc::BarrierOp> {
  using LoweringPattern::LoweringPattern;

  LogicalResult matchAndRewrite(qc::BarrierOp op,
                                PatternRewriter& rewriter) const override {
    auto& state = getState();
    auto* operation = op.getOperation();
    auto qcQubits = op.getQubits();
    auto materialized = materializeQubits(state, operation, qcQubits, rewriter);

    auto qcoOp = qco::BarrierOp::create(rewriter, op.getLoc(),
                                        materialized.values, op.getLabelAttr());

    commitQubits(state, operation, qcQubits, qcoOp.getQubitsOut(), materialized,
                 rewriter);

    rewriter.eraseOp(op);
    return success();
  }
};

struct ConvertQCCtrlOp final : LoweringPattern<qc::CtrlOp> {
  using LoweringPattern::LoweringPattern;

  LogicalResult matchAndRewrite(qc::CtrlOp op,
                                PatternRewriter& rewriter) const override {
    auto& state = getState();
    auto* operation = op.getOperation();
    auto qcControls = op.getControls();
    auto qcQubits = op.getQubits();
    auto materialized = materializeQubits(state, operation, qcQubits, rewriter);
    auto qcoControls =
        ValueRange(materialized.values).take_front(qcControls.size());
    auto qcoTargets =
        ValueRange(materialized.values).drop_front(qcControls.size());

    auto qcoOp =
        qco::CtrlOp::create(rewriter, op.getLoc(), qcoControls, qcoTargets);

    SmallVector<Value> qcoQubits;
    llvm::append_range(qcoQubits, qcoOp.getControlsOut());
    llvm::append_range(qcoQubits, qcoOp.getTargetsOut());
    commitQubits(state, operation, qcQubits, qcoQubits, materialized, rewriter);

    // Inline region and convert the block signature to QCO types.
    moveModifierRegion(op.getRegion(), qcoOp.getRegion(), rewriter);

    initializeModifierRegionState(qcoOp, state);

    rewriter.eraseOp(op);
    return success();
  }
};

struct ConvertQCInvOp final : LoweringPattern<qc::InvOp> {
  using LoweringPattern::LoweringPattern;

  LogicalResult matchAndRewrite(qc::InvOp op,
                                PatternRewriter& rewriter) const override {
    auto& state = getState();
    auto* operation = op.getOperation();
    auto qcTargets = op.getTargets();
    auto materialized =
        materializeQubits(state, operation, qcTargets, rewriter);

    auto qcoOp = qco::InvOp::create(rewriter, op.getLoc(), materialized.values);

    commitQubits(state, operation, qcTargets, qcoOp.getOutputTargets(),
                 materialized, rewriter);

    // Inline region and convert the block signature to QCO types.
    moveModifierRegion(op.getRegion(), qcoOp.getRegion(), rewriter);

    initializeModifierRegionState(qcoOp, state);

    rewriter.eraseOp(op);
    return success();
  }
};

struct ConvertQCPowOp final : LoweringPattern<qc::PowOp> {
  using LoweringPattern::LoweringPattern;

  LogicalResult matchAndRewrite(qc::PowOp op,
                                PatternRewriter& rewriter) const override {
    auto& state = getState();
    auto* operation = op.getOperation();
    auto qcTargets = op.getTargets();
    auto materialized =
        materializeQubits(state, operation, qcTargets, rewriter);

    auto qcoOp = qco::PowOp::create(rewriter, op.getLoc(), materialized.values,
                                    op.getExponent());

    commitQubits(state, operation, qcTargets, qcoOp.getQubitsOut(),
                 materialized, rewriter);

    // Inline region and convert the block signature to QCO types.
    moveModifierRegion(op.getRegion(), qcoOp.getRegion(), rewriter);

    initializeModifierRegionState(qcoOp, state);

    rewriter.eraseOp(op);
    return success();
  }
};

struct ConvertQCYieldOp final : LoweringPattern<qc::YieldOp> {
  using LoweringPattern::LoweringPattern;

  LogicalResult matchAndRewrite(qc::YieldOp op,
                                PatternRewriter& rewriter) const override {
    if (!isa<qco::CtrlOp, qco::InvOp, qco::PowOp>(op->getParentOp())) {
      return rewriter.notifyMatchFailure(op,
                                         "expected a converted QC modifier");
    }
    auto& state = getState();
    auto* operation = op.getOperation();
    auto* region = op->getParentRegion();
    auto targets =
        resolveMappedQubits(state, operation, region->front().getArguments());
    rewriter.replaceOpWithNewOp<qco::YieldOp>(op, targets);
    state.qubitMap.erase(region);
    state.tensorMap.erase(region);
    return success();
  }
};

/// Append captured quantum state to the existing loop-carried values.
struct ConvertSCFForOp final : LoweringPattern<scf::ForOp> {
  using LoweringPattern::LoweringPattern;

  LogicalResult matchAndRewrite(scf::ForOp op,
                                PatternRewriter& rewriter) const override {
    auto& state = getState();
    auto* operation = op.getOperation();

    auto qcoTargets = resolveAllValues(state, operation, rewriter);
    const auto numOriginalResults = op.getNumResults();
    SmallVector<Value> initArgs(op.getInitArgs());
    llvm::append_range(initArgs, qcoTargets);

    auto newForOp = scf::ForOp::create(
        rewriter, op.getLoc(), op.getLowerBound(), op.getUpperBound(),
        op.getStep(), initArgs, nullptr, op.getUnsignedCmp());
    newForOp->setDiscardableAttrs(op->getDiscardableAttrDictionary());

    const auto& captures = bindStructuredResults(
        state, op, newForOp,
        newForOp.getResults().drop_front(numOriginalResults));

    // Move the contents from the old block into the new block
    auto& srcBlock = op.getRegion().front();
    auto& dstBlock = newForOp.getRegion().front();
    dstBlock.getOperations().splice(dstBlock.end(), srcBlock.getOperations());
    for (auto [oldArgument, newArgument] : llvm::zip_equal(
             srcBlock.getArguments(),
             dstBlock.getArguments().take_front(srcBlock.getNumArguments()))) {
      rewriter.replaceAllUsesWith(oldArgument, newArgument);
    }

    bindCaptures(state, &newForOp.getRegion(), captures,
                 dstBlock.getArguments().drop_front(1 + numOriginalResults));

    rewriter.replaceOp(op,
                       newForOp.getResults().take_front(numOriginalResults));

    return success();
  }
};

struct ConvertSCFWhileOp final : LoweringPattern<scf::WhileOp> {
  using LoweringPattern::LoweringPattern;

  LogicalResult matchAndRewrite(scf::WhileOp op,
                                PatternRewriter& rewriter) const override {
    auto& state = getState();
    auto* operation = op.getOperation();

    auto qcoTargets = resolveAllValues(state, operation, rewriter);
    const auto numOriginalInits = op.getInits().size();
    const auto numOriginalResults = op.getNumResults();
    SmallVector<Value> initArgs(op.getInits());
    llvm::append_range(initArgs, qcoTargets);
    SmallVector<Type> resultTypes(op.getResultTypes());
    llvm::append_range(resultTypes,
                       llvm::map_range(qcoTargets, [](Value value) {
                         return value.getType();
                       }));

    auto newWhileOp =
        scf::WhileOp::create(rewriter, op.getLoc(), resultTypes, initArgs);
    const auto& captures = bindStructuredResults(
        state, op, newWhileOp,
        newWhileOp.getResults().drop_front(numOriginalResults));

    auto& newBeforeRegion = newWhileOp.getBefore();
    auto& newAfterRegion = newWhileOp.getAfter();

    const SmallVector beforeLocs(initArgs.size(), op->getLoc());
    const SmallVector afterLocs(resultTypes.size(), op->getLoc());

    // Create the new blocks and move the contents from the old blocks into the
    // new ones
    auto* newBeforeBlock = rewriter.createBlock(
        &newBeforeRegion, {}, ValueRange(initArgs).getTypes(), beforeLocs);
    auto* newAfterBlock = rewriter.createBlock(
        &newAfterRegion, {}, TypeRange(resultTypes), afterLocs);
    auto* oldBeforeBlock = op.getBeforeBody();
    auto* oldAfterBlock = op.getAfterBody();
    newBeforeBlock->getOperations().splice(newBeforeBlock->end(),
                                           oldBeforeBlock->getOperations());
    newAfterBlock->getOperations().splice(newAfterBlock->end(),
                                          oldAfterBlock->getOperations());
    for (auto [oldArgument, newArgument] :
         llvm::zip_equal(oldBeforeBlock->getArguments(),
                         newBeforeBlock->getArguments().take_front(
                             oldBeforeBlock->getNumArguments()))) {
      rewriter.replaceAllUsesWith(oldArgument, newArgument);
    }
    for (auto [oldArgument, newArgument] :
         llvm::zip_equal(oldAfterBlock->getArguments(),
                         newAfterBlock->getArguments().take_front(
                             oldAfterBlock->getNumArguments()))) {
      rewriter.replaceAllUsesWith(oldArgument, newArgument);
    }

    bindCaptures(state, &newBeforeRegion, captures,
                 newBeforeBlock->getArguments().drop_front(numOriginalInits));
    bindCaptures(state, &newAfterRegion, captures,
                 newAfterBlock->getArguments().drop_front(numOriginalResults));

    rewriter.replaceOp(op,
                       newWhileOp.getResults().take_front(numOriginalResults));
    return success();
  }
};

struct ConvertSCFIfOp final : LoweringPattern<scf::IfOp> {
  using LoweringPattern::LoweringPattern;

  LogicalResult matchAndRewrite(scf::IfOp op,
                                PatternRewriter& rewriter) const override {
    auto& state = getState();
    auto* operation = op.getOperation();

    auto qcoTargets = resolveAllValues(state, operation, rewriter);

    auto newIfOp = IfOp::create(rewriter, op.getLoc(), op.getResultTypes(),
                                ValueRange(qcoTargets).getTypes(),
                                op.getCondition(), qcoTargets);
    const auto& captures =
        bindStructuredResults(state, op, newIfOp, newIfOp.getLinearResults());

    auto& thenRegion = newIfOp.getThenRegion();
    auto& elseRegion = newIfOp.getElseRegion();

    const SmallVector locs(qcoTargets.size(), op->getLoc());

    // Create the new blocks and move the contents from the old blocks into the
    // new ones
    const auto qcoTargetTypes = ValueRange(qcoTargets).getTypes();
    auto* thenBlock =
        rewriter.createBlock(&thenRegion, {}, qcoTargetTypes, locs);
    auto* elseBlock =
        rewriter.createBlock(&elseRegion, {}, qcoTargetTypes, locs);

    thenBlock->getOperations().splice(
        thenBlock->end(), op.getThenRegion().front().getOperations());

    if (!op.getElseRegion().empty()) {
      elseBlock->getOperations().splice(
          elseBlock->end(), op.getElseRegion().front().getOperations());
      bindCaptures(state, &newIfOp.getElseRegion(), captures,
                   elseBlock->getArguments());

    } else {
      // If the else block is empty, just create the new qco::YieldOp
      rewriter.setInsertionPointToEnd(elseBlock);
      qco::YieldOp::create(rewriter, op->getLoc(), elseBlock->getArguments());
    }

    bindCaptures(state, &newIfOp.getThenRegion(), captures,
                 thenBlock->getArguments());

    rewriter.replaceOp(op, newIfOp.getClassicalResults());
    return success();
  }
};

struct ConvertSCFIndexSwitchOp final : LoweringPattern<scf::IndexSwitchOp> {
  using LoweringPattern::LoweringPattern;

  LogicalResult matchAndRewrite(scf::IndexSwitchOp op,
                                PatternRewriter& rewriter) const override {
    auto& state = getState();
    auto* operation = op.getOperation();

    const auto targets = resolveAllValues(state, operation, rewriter);
    const auto linearResultTypes = ValueRange(targets).getTypes();
    const SmallVector locs(targets.size(), op.getLoc());

    auto newOp = IndexSwitchOp::create(
        rewriter, op.getLoc(), op.getResultTypes(), linearResultTypes,
        op.getArg(), op.getCases(), targets, op.getNumCases());

    const auto& captures =
        bindStructuredResults(state, op, newOp, newOp.getLinearResults());

    const auto newCaseRegions = newOp.getCaseRegions();
    const auto oldCaseRegions = op.getCaseRegions();
    const auto buildRegion = [&](Region& oldRegion, Region& newRegion) {
      auto* oldBlock = &oldRegion.front();
      auto* newBlock = rewriter.createBlock(
          &newRegion, {}, newOp.getLinearResults().getTypes(), locs);
      newBlock->getOperations().splice(newBlock->end(),
                                       oldBlock->getOperations());

      bindCaptures(state, &newRegion, captures, newBlock->getArguments());
    };

    for (auto [oldRegion, newRegion] :
         llvm::zip_equal(oldCaseRegions, newCaseRegions)) {
      buildRegion(oldRegion, newRegion);
    }
    buildRegion(op.getDefaultRegion(), newOp.getDefaultRegion());

    rewriter.replaceOp(op, newOp.getClassicalResults());
    return success();
  }
};

struct ConvertSCFYieldOp final : LoweringPattern<scf::YieldOp> {
  using LoweringPattern::LoweringPattern;

  LogicalResult matchAndRewrite(scf::YieldOp op,
                                PatternRewriter& rewriter) const override {
    auto& state = getState();
    auto* operation = op.getOperation();

    SmallVector<Value> targets(op.getResults());
    llvm::append_range(targets, resolveAllValues(state, operation, rewriter));
    state.qubitMap.erase(op->getParentRegion());
    state.tensorMap.erase(op->getParentRegion());

    if (isa<IfOp, IndexSwitchOp>(op->getParentOp())) {
      rewriter.replaceOpWithNewOp<qco::YieldOp>(op, targets);
    } else {
      rewriter.replaceOpWithNewOp<scf::YieldOp>(op, targets);
    }

    return success();
  }
};

struct ConvertSCFConditionOp final : LoweringPattern<scf::ConditionOp> {
  using LoweringPattern::LoweringPattern;

  LogicalResult matchAndRewrite(scf::ConditionOp op,
                                PatternRewriter& rewriter) const override {
    auto& state = getState();
    auto* operation = op.getOperation();

    SmallVector<Value> targets(op.getArgs());
    llvm::append_range(targets, resolveAllValues(state, operation, rewriter));
    state.qubitMap.erase(op->getParentRegion());
    state.tensorMap.erase(op->getParentRegion());

    rewriter.replaceOpWithNewOp<scf::ConditionOp>(op, op.getCondition(),
                                                  targets);
    return success();
  }
};

} // namespace

/// Convert QC references to QCO values in source order, threading quantum state
/// through functions and structured control flow.
///
/// Lower terminators after preceding operations so they yield the final mapped
/// values.
static LogicalResult lowerToQCO(ModuleOp moduleOp) {
  LoweringState state;
  SmallVector<qc::StaticOp> statics;
  if (failed(validateSupportedInput(moduleOp, statics)) ||
      failed(qc::verifyQuantumReleaseOrder(moduleOp))) {
    return failure();
  }
  normalizeStaticQubits(statics);
  if (failed(collectRegisterAccesses(moduleOp, state))) {
    return failure();
  }
  // Preflight needs every alias. During lowering an owned qubit stays scalar
  // until its reference buffer is assembled.
  for (auto& elements : llvm::make_second_range(state.referenceBuffers)) {
    for (Value qubit : elements) {
      if (!qubit.getDefiningOp<qc::StaticOp>()) {
        state.registerAccesses.erase(qubit);
      }
    }
  }
  auto* ctx = moduleOp.getContext();
  auto* qcDialect = ctx->getLoadedDialect<qc::QCDialect>();
  auto* memrefDialect = ctx->getLoadedDialect<memref::MemRefDialect>();
  RewritePatternSet patterns(ctx);
  patterns
      .add<ConvertQCDeallocOp, ConvertQCMeasureOp, ConvertQCResetOp,
           ConvertQCDelayOp, ConvertQCUnitaryOp, ConvertQCBarrierOp,
           ConvertQCCtrlOp, ConvertQCInvOp, ConvertQCPowOp, ConvertQCYieldOp,
           ConvertSCFForOp, ConvertSCFWhileOp, ConvertSCFIfOp,
           ConvertSCFIndexSwitchOp, ConvertSCFYieldOp, ConvertSCFConditionOp,
           ConvertFuncReturnOp, ConvertMemRefAllocOp, ConvertMemRefAllocaOp,
           ConvertMemRefStoreOp, ConvertMemRefDeallocOp, ConvertFuncOp,
           ConvertFuncCallOp, ConvertQCCallOp>(ctx, &state);
  patterns.add<ConvertQCGateToQCO<qc::GPhaseOp, qco::GPhaseOp, 0, 1>>(ctx,
                                                                      &state);
#define MQT_GATE(KEY, NAME, GETTER, TARGETS, PARAMS, SUFFIX, CTL_SUFFIX)       \
  patterns.add<                                                                \
      ConvertQCGateToQCO<qc::KEY##Op, qco::KEY##Op, (TARGETS), (PARAMS)>>(     \
      ctx, &state);
#include "mqt/Conversion/GateTable.def"
  FrozenRewritePatternSet frozen(std::move(patterns));
  PatternApplicator applicator(frozen);
  applicator.applyDefaultCostModel();
  PatternRewriter rewriter(ctx);
  SmallVector<Operation*> order, sources;
  SmallVector<std::pair<Block*, unsigned>> sourceArgumentBlocks;
  moduleOp.walk<WalkOrder::PreOrder>(
      [&](Operation* op) { order.push_back(op); });
  // Structural patterns move original children, never delete them. New ops
  // need no worklist: each source operation is handled exactly once.
  for (auto* operation : order) {
    rewriter.setInsertionPoint(operation);
    if (auto alloc = dyn_cast<qc::AllocOp>(operation)) {
      if (failed(state.ensureAllocationMode(AllocationMode::Dynamic, alloc))) {
        return failure();
      }
      auto out = qco::AllocOp::create(rewriter, alloc.getLoc());
      state.qubitMap[alloc->getParentRegion()][alloc.getResult()] =
          out.getResult();
      sources.push_back(alloc);
      continue;
    }
    if (auto ref = dyn_cast<qc::StaticOp>(operation)) {
      if (failed(state.ensureAllocationMode(AllocationMode::Static, ref))) {
        return failure();
      }
      if (state.registerAccesses.contains(ref.getQubit())) {
        sources.push_back(ref);
        continue;
      }
      auto out = qco::StaticOp::create(rewriter, ref.getLoc(), ref.getIndex());
      assignMappedQubit(state, out, ref.getQubit(), out.getQubit());
      sources.push_back(ref);
      continue;
    }
    bool required = operation->getDialect() == qcDialect;
    if (auto function = dyn_cast<func::FuncOp>(operation)) {
      required = llvm::any_of(function.getArgumentTypes(), isQCType) ||
                 llvm::any_of(function.getResultTypes(), isQCType);
      if (required && !function.isExternal()) {
        sourceArgumentBlocks.emplace_back(&function.getBody().front(),
                                          function.getNumArguments());
      }
    }
    if (isa<func::CallOp>(operation)) {
      const bool hasQCResults =
          llvm::any_of(operation->getResultTypes(), isQCType);
      required =
          hasQCResults || llvm::any_of(operation->getOperandTypes(), isQCType);
      if (hasQCResults) {
        sources.push_back(operation);
      }
    }
    if (isa<func::ReturnOp>(operation)) {
      auto* region = operation->getParentRegion();
      auto it = state.qubitMap.find(region);
      required = llvm::any_of(operation->getOperandTypes(), isQCType) ||
                 state.functionQubitArguments.contains(
                     operation->getParentOfType<func::FuncOp>()) ||
                 state.localReferenceRegisters.contains(region) ||
                 (it != state.qubitMap.end() && !it->second.empty());
    }
    if (operation->getDialect() == memrefDialect) {
      required =
          llvm::any_of(operation->getOperandTypes(), isQubitMemrefType) ||
          llvm::any_of(operation->getResultTypes(), isQubitMemrefType);
      if (required &&
          isa<memref::AllocOp, memref::AllocaOp, memref::LoadOp>(operation)) {
        sources.push_back(operation);
        if (auto load = dyn_cast<memref::LoadOp>(operation)) {
          // Earlier signature rewrites may have replaced the index value.
          const auto access = state.registerAccesses.find(load.getResult());
          assert(access != state.registerAccesses.end() &&
                 "qubit load provenance not found");
          access->second.index = load.getIndices().front();
          continue;
        }
      }
    }
    if (supportedStructuredControlFlow(operation)) {
      required = collectStructuredCaptures(operation, state);
    }
    if (isa<scf::YieldOp, scf::ConditionOp>(operation)) {
      required = state.structuredValues.contains(operation->getParentOp());
      if (!required) {
        state.qubitMap.erase(operation->getParentRegion());
        state.tensorMap.erase(operation->getParentRegion());
      }
    }
    if (required && failed(applicator.matchAndRewrite(operation, rewriter))) {
      return operation->emitError("cannot lower operation to QCO");
    }
  }
  for (auto* op : llvm::reverse(sources)) {
    if (!op->use_empty()) {
      return op->emitError("unconverted QC reference uses");
    }
    rewriter.eraseOp(op);
  }
  for (auto [block, count] : sourceArgumentBlocks) {
    if (llvm::any_of(
            block->getArguments().take_front(count),
            [](BlockArgument argument) { return !argument.use_empty(); })) {
      return moduleOp.emitError("unconverted QC argument uses");
    }
    block->eraseArguments(0, count);
  }
  return success();
}

namespace {

struct QCToQCO final : impl::QCToQCOBase<QCToQCO> {
  using QCToQCOBase::QCToQCOBase;

protected:
  void runOnOperation() override {
    if (failed(lowerToQCO(getOperation()))) {
      signalPassFailure();
    }
  }
};

} // namespace

} // namespace mlir
