/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Dialect/QC/IR/QCDialect.h"
#include "mqt/Dialect/QC/IR/QCOps.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/BlockSupport.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Region.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"

#include <cstdint>

using namespace mlir;

namespace {

struct ReferenceSlot {
  memref::StoreOp initializer;
  bool replaced = false;
  SmallVector<Value> loads;
};

struct ReferenceBuffer {
  DenseMap<int64_t, ReferenceSlot> slots;
  llvm::SmallMapVector<Block*, Operation*, 2> lastCalls;
  bool ambiguousForwarding = false;

  [[nodiscard]] const ReferenceSlot* getSlot(ValueRange indices) const {
    auto index = getConstantIntValue(indices.front());
    if (!index) {
      return nullptr;
    }
    auto slot = slots.find(*index);
    if (slot == slots.end() || slot->second.replaced ||
        slot->second.initializer == nullptr) {
      return nullptr;
    }
    return &slot->second;
  }
};

class ReleaseAnalysis {
public:
  explicit ReleaseAnalysis(Operation* root) : root_(root) {}

  const ReferenceBuffer* getBuffer(Value storage);
  ArrayRef<Value> getStaticReferences(qc::StaticOp reference);
  Value getForwardedSource(Value value);
  bool hasUnknownStorage(Value value);
  bool reaches(Block* from, Block* to, Block* allocation);

private:
  Value getStorageSource(Value storage);
  Operation* root_;
  DenseMap<Value, ReferenceBuffer> buffers_;
  DenseMap<Region*, DenseMap<Block*, Block*>> chainTails_;
  DenseMap<Value, Value> forwardedSources_;
  DenseMap<Operation*, DenseMap<uint64_t, SmallVector<Value>>> staticSites_;
};

} // namespace

ArrayRef<Value> ReleaseAnalysis::getStaticReferences(qc::StaticOp reference) {
  auto function = reference->getParentOfType<func::FuncOp>();
  auto* scope = function ? function.getOperation() : root_;
  auto [entry, inserted] = staticSites_.try_emplace(scope);
  auto& sites = entry->second;
  if (inserted) {
    scope->walk([&](qc::StaticOp candidate) {
      if (candidate->getParentOfType<func::FuncOp>() == function) {
        sites[candidate.getIndex()].push_back(candidate.getQubit());
      }
    });
  }
  return sites[reference.getIndex()];
}

static bool isCFGArgument(BlockArgument argument) {
  return argument && !argument.getOwner()->isEntryBlock();
}

static RegionBranchOpInterface getRegionBranch(Value value) {
  if (auto argument = dyn_cast<BlockArgument>(value)) {
    return dyn_cast_or_null<RegionBranchOpInterface>(
        argument.getOwner()->getParentOp());
  }
  return value.getDefiningOp<RegionBranchOpInterface>();
}

static bool isForwarded(Value value) {
  return isCFGArgument(dyn_cast<BlockArgument>(value)) ||
         getRegionBranch(value);
}

// Follow the operand on its own edge. Different arms can yield different
// references to the same result.
static SmallVector<Value, 1> forwardedSuccessors(OpOperand& operand) {
  auto* user = operand.getOwner();
  if (auto branch = dyn_cast<BranchOpInterface>(user)) {
    if (auto arg =
            branch.getSuccessorBlockArgument(operand.getOperandNumber())) {
      return {*arg};
    }
    return {};
  }
  auto branch = dyn_cast<RegionBranchOpInterface>(user);
  auto point = RegionBranchPoint::parent();
  if (auto terminator = dyn_cast<RegionBranchTerminatorOpInterface>(user)) {
    branch = dyn_cast_or_null<RegionBranchOpInterface>(user->getParentOp());
    point = terminator;
  }
  SmallVector<Value, 1> values;
  if (branch) {
    SmallVector<RegionSuccessor> successors;
    branch.getSuccessorRegions(point, successors);
    for (auto dest : successors) {
      auto operands = branch.getSuccessorOperands(point, dest);
      if (!operands.empty()) {
        auto offset =
            operand.getOperandNumber() - operands.getBeginOperandIndex();
        if (offset < operands.size()) {
          values.push_back(branch.getSuccessorInputs(dest)[offset]);
        }
      }
    }
  }
  return values;
}

static void getForwardedInputs(Value value, SmallVectorImpl<Value>& inputs) {
  inputs.clear();
  auto arg = dyn_cast<BlockArgument>(value);
  if (isCFGArgument(arg)) {
    for (auto& edge : arg.getOwner()->getUses()) {
      auto branch = dyn_cast<BranchOpInterface>(edge.getOwner());
      inputs.push_back(branch ? branch.getSuccessorOperands(
                                    edge.getOperandNumber())[arg.getArgNumber()]
                              : Value{});
    }
    return;
  }
  auto branch = getRegionBranch(value);
  auto dest = arg ? RegionSuccessor(arg.getParentRegion())
                  : RegionSuccessor(branch.getOperation());
  auto forwarded = branch.getSuccessorInputs(dest);
  if (forwarded.empty()) {
    return;
  }
  // SCF forwards a contiguous slice. The induction variable of scf.for
  // precedes its carried inputs. Other operations may select arbitrary inputs.
  auto number = [](Value input) {
    if (auto result = dyn_cast<OpResult>(input)) {
      return result.getResultNumber();
    }
    return cast<BlockArgument>(input).getArgNumber();
  };
  auto index = number(value) - number(forwarded.front());
  if (index >= forwarded.size() || forwarded[index] != value) {
    auto found = llvm::find(forwarded, value);
    if (found == forwarded.end()) {
      return;
    }
    index = static_cast<unsigned>(found - forwarded.begin());
  }
  branch.getPredecessorValues(dest, static_cast<int>(index), inputs);
}

// Trace control-flow results and block arguments to a single SSA source.
Value ReleaseAnalysis::getForwardedSource(Value value) {
  auto [entry, inserted] = forwardedSources_.try_emplace(value);
  if (!inserted) {
    return entry->second;
  }

  Value origin;
  SmallVector<Value> pending{value};
  SmallVector<Value> inputs;
  DenseSet<Value> visited{value};
  while (!pending.empty()) {
    auto current = pending.pop_back_val();
    getForwardedInputs(current, inputs);
    if (inputs.empty()) {
      return {};
    }
    for (auto input : inputs) {
      if (input && isForwarded(input)) {
        auto known = forwardedSources_.find(input);
        if (input != value && known != forwardedSources_.end()) {
          input = known->second;
        } else {
          if (visited.insert(input).second) {
            pending.push_back(input);
          }
          continue;
        }
      }
      if (!input || (origin && origin != input)) {
        return {};
      }
      origin = input;
    }
  }
  entry->second = origin;
  return origin;
}

static bool isQuantumReference(Type type) {
  return isa<qc::QubitType>(getElementTypeOrSelf(type));
}

bool ReleaseAnalysis::hasUnknownStorage(Value value) {
  auto source = getStorageSource(value);
  auto* definition = source ? source.getDefiningOp() : nullptr;
  return !source || (definition != nullptr &&
                     !isa<memref::AllocOp, memref::AllocaOp>(definition));
}

Value ReleaseAnalysis::getStorageSource(Value storage) {
  if (!isForwarded(storage)) {
    return storage;
  }
  auto source = getForwardedSource(storage);
  return source && source.getType() == storage.getType() ? source : Value{};
}

const ReferenceBuffer* ReleaseAnalysis::getBuffer(Value storage) {
  storage = getStorageSource(storage);
  if (!storage) {
    return nullptr;
  }
  auto allocation = storage.getDefiningOp<memref::AllocaOp>();
  if (!allocation || allocation.getType().getRank() != 1 ||
      !isa<qc::QubitType>(allocation.getType().getElementType())) {
    return nullptr;
  }

  auto [entry, inserted] = buffers_.try_emplace(storage);
  auto& buffer = entry->second;
  if (!inserted) {
    return &buffer;
  }

  // Every uniquely forwarded handle addresses the same slots. Index its uses
  // together with the original handle so each buffer is scanned once.
  SmallVector<Value> pending{storage};
  DenseSet<Value> visited{storage};
  while (!pending.empty()) {
    auto handle = pending.pop_back_val();
    for (auto& use : handle.getUses()) {
      auto* user = use.getOwner();
      if (auto store = dyn_cast<memref::StoreOp>(user);
          store && store.getMemref() == handle) {
        // A load written back to its own slot preserves identity.
        if (auto load = store.getValue().getDefiningOp<memref::LoadOp>();
            load && getStorageSource(load.getMemref()) == storage &&
            isEqualConstantIntOrValue(load.getIndices().front(),
                                      store.getIndices().front())) {
          continue;
        }
        auto index = getConstantIntValue(store.getIndices().front());
        if (!index) {
          buffer.slots.clear();
          return &buffer;
        }
        auto& slot = buffer.slots[*index];
        if (!slot.initializer) {
          slot.initializer = store;
        } else {
          slot.replaced |= slot.initializer.getValue() != store.getValue();
        }
      } else if (auto load = dyn_cast<memref::LoadOp>(user)) {
        if (auto index = getConstantIntValue(load.getIndices().front())) {
          buffer.slots[*index].loads.push_back(load.getResult());
        }
      } else if (isa<func::CallOp>(user)) {
        buffer.ambiguousForwarding |=
            llvm::any_of(user->getResultTypes(), isQuantumReference);
        // Calls in one block have the same CFG and region relationship to a
        // release. Only the last call can extend that block's use of the
        // buffer.
        auto [last, added] =
            buffer.lastCalls.try_emplace(user->getBlock(), user);
        if (!added && last->second != user &&
            last->second->isBeforeInBlock(user)) {
          last->second = user;
        }
      } else if (user->getNumRegions() != 0 ||
                 user->hasTrait<OpTrait::IsTerminator>()) {
        for (auto successor : forwardedSuccessors(use)) {
          if (getStorageSource(successor) != storage) {
            buffer.ambiguousForwarding = true;
          } else if (visited.insert(successor).second) {
            pending.push_back(successor);
          }
        }
      } else {
        buffer.ambiguousForwarding |=
            llvm::any_of(user->getResultTypes(), isQuantumReference);
      }
    }
  }
  return &buffer;
}

static Value getReleasedQuantumReference(Operation* operation) {
  if (operation->getNumOperands() != 1) {
    return {};
  }
  auto reference = operation->getOperand(0);
  if (isa<qc::DeallocOp>(operation) &&
      isa<qc::QubitType>(reference.getType())) {
    return reference;
  }
  if (isa<memref::DeallocOp>(operation)) {
    if (auto type = dyn_cast<MemRefType>(reference.getType());
        type && isa<qc::QubitType>(type.getElementType())) {
      return reference;
    }
  }
  return {};
}

static Value getQuantumViewSource(Operation* operation) {
  if (auto cast = dyn_cast_or_null<UnrealizedConversionCastOp>(operation);
      cast && cast.getNumOperands() == 1 && cast.getNumResults() == 1) {
    return cast.getOperand(0);
  }
  if (auto cast = dyn_cast_or_null<memref::CastOp>(operation)) {
    return cast.getSource();
  }
  if (auto view = dyn_cast_or_null<ViewLikeOpInterface>(operation)) {
    return view.getViewSource();
  }
  return {};
}

static Block* chainSuccessor(Block* block) {
  if (!block->mightHaveTerminator() || block->getNumSuccessors() != 1) {
    return nullptr;
  }
  auto* next = block->getSuccessor(0);
  return next->getSinglePredecessor() == block ? next : nullptr;
}

// Paths out of a straight-line chain, including backedges to its head, go
// through its tail. Skip that segment unless it may contain the allocation
// that starts a fresh lifetime or the target of the search.
bool ReleaseAnalysis::reaches(Block* from, Block* to, Block* allocation) {
  if (to == allocation || to->hasNoPredecessors() ||
      !from->mightHaveTerminator() || from->getNumSuccessors() == 0) {
    return false;
  }
  if (chainSuccessor(from) != nullptr) {
    auto [entry, inserted] = chainTails_.try_emplace(from->getParent());
    auto& tails = entry->second;
    if (inserted) {
      for (auto& end : *from->getParent()) {
        if (chainSuccessor(&end) != nullptr) {
          continue;
        }
        auto* member = &end;
        do {
          tails.try_emplace(member, &end);
          auto* prev = member->getSinglePredecessor();
          member = prev != nullptr && chainSuccessor(prev) == member ? prev
                                                                     : nullptr;
        } while (member != nullptr);
      }
    }
    if (auto* tail = tails.lookup(from);
        tail != nullptr && (from == to || tail != tails.lookup(to)) &&
        tail != tails.lookup(allocation)) {
      from = tail;
    }
  }
  return from->isReachable(to, {allocation});
}

static LogicalResult verifyQuantumRelease(Operation* operation, Value reference,
                                          ReleaseAnalysis& analysis) {
  auto owner = reference;
  llvm::SmallDenseSet<Value, 4> ownerPath;
  for (;;) {
    if (!ownerPath.insert(owner).second) {
      return operation->emitOpError("cannot trace cyclic quantum references");
    }
    if (isForwarded(owner)) {
      owner = analysis.getForwardedSource(owner);
      if (!owner) {
        return operation->emitOpError(
            "cannot determine ownership of the released reference across a "
            "control-flow merge");
      }
      continue;
    }
    auto* definition = owner.getDefiningOp();
    if (auto load = dyn_cast_or_null<memref::LoadOp>(definition)) {
      auto storage = load.getMemref();
      if (const auto* buffer = analysis.getBuffer(storage)) {
        if (const auto* slot = buffer->getSlot(load.getIndices())) {
          auto initializer = slot->initializer;
          owner = initializer.getValue();
          continue;
        }
        return operation->emitOpError(
            "cannot identify the owner of the released buffer slot");
      }
      return operation->emitOpError(
          "cannot deallocate a register element independently");
    }
    if (auto source = getQuantumViewSource(definition)) {
      owner = source;
      continue;
    }
    auto call = dyn_cast_or_null<func::CallOp>(definition);
    if (definition != nullptr &&
        !isa<qc::AllocOp, qc::StaticOp, memref::AllocOp, memref::AllocaOp>(
            definition) &&
        (!call || llvm::any_of(call.getOperandTypes(), isQuantumReference))) {
      return operation->emitOpError(
                 "cannot determine ownership of the released reference from ")
             << definition->getName();
    }
    break;
  }
  if (isa<memref::DeallocOp>(operation) &&
      owner.getDefiningOp<memref::AllocaOp>()) {
    return operation->emitOpError(
        "cannot deallocate a stack-allocated reference buffer");
  }
  if (auto argument = dyn_cast<BlockArgument>(owner);
      argument && isa<func::FuncOp>(argument.getOwner()->getParentOp()) &&
      argument.getOwner() == &argument.getOwner()->getParent()->front()) {
    return operation->emitOpError(
        "cannot deallocate a borrowed quantum argument");
  }
  if (auto* repeated = getEnclosingRepetitiveRegion(operation);
      repeated != nullptr && repeated != getEnclosingRepetitiveRegion(owner)) {
    return operation->emitOpError(
        "cannot deallocate a captured quantum reference in a repeated region");
  }

  auto* alloc = owner.getDefiningOp();
  auto* reset = isa_and_nonnull<qc::AllocOp, memref::AllocOp>(alloc)
                    ? alloc->getBlock()
                    : nullptr;
  const auto mayEnterBeforeRelease = [&](BlockArgument argument) {
    auto* block = argument.getOwner();
    auto* region = block->getParent();
    auto* release = region->findAncestorOpInRegion(*operation);
    if (!release || block == release->getBlock()) {
      return true;
    }
    // Only paths starting with this incoming alias can affect its lifetime.
    return analysis.reaches(block, release->getBlock(), reset);
  };
  const auto checkUse = [&](Operation* user) -> LogicalResult {
    auto* release = operation;
    auto* ancestor = user;
    if (user->getBlock() != release->getBlock() &&
        user->getParentRegion() != release->getParentRegion()) {
      if (insideMutuallyExclusiveRegions(user, release)) {
        return success();
      }
      for (; release->getParentRegion() != nullptr;
           release = release->getParentOp()) {
        ancestor = release->getParentRegion()->findAncestorOpInRegion(*user);
        if (ancestor != nullptr) {
          break;
        }
      }
      if (ancestor == nullptr) {
        return success();
      }
    }
    auto* block = release->getBlock();
    auto* target = ancestor->getBlock();
    if ((block == target && release != ancestor &&
         release->isBeforeInBlock(ancestor)) ||
        analysis.reaches(block, target, reset)) {
      return user->emitOpError("quantum reference used after deallocation");
    }
    return success();
  };
  llvm::SmallDenseSet<Value, 4> checkedBuffers;
  SmallVector<Value> references{owner};
  if (auto site = owner.getDefiningOp<qc::StaticOp>()) {
    llvm::append_range(references, analysis.getStaticReferences(site));
  }
  llvm::SmallDenseSet<Value, 8> visited;
  while (!references.empty()) {
    auto current = references.pop_back_val();
    if (!visited.insert(current).second) {
      continue;
    }
    for (auto& use : current.getUses()) {
      auto* user = use.getOwner();
      if (failed(checkUse(user))) {
        return failure();
      }
      if (isa<qc::UnitaryOpInterface>(user)) {
        continue;
      }
      if (user->getNumRegions() != 0 ||
          user->hasTrait<OpTrait::IsTerminator>()) {
        for (auto successor : forwardedSuccessors(use)) {
          if (auto argument = dyn_cast<BlockArgument>(successor);
              isCFGArgument(argument)) {
            if (analysis.getForwardedSource(argument) ||
                mayEnterBeforeRelease(argument)) {
              references.push_back(argument);
            }
          } else if (!insideMutuallyExclusiveRegions(user, operation)) {
            references.push_back(successor);
          }
        }
      }
      if (auto store = dyn_cast<memref::StoreOp>(user);
          store && store.getValue() == current) {
        auto storage = store.getMemref();
        if (analysis.hasUnknownStorage(storage)) {
          return operation->emitOpError("cannot verify a release through a "
                                        "merged quantum reference buffer");
        }
        if (const auto* buffer = analysis.getBuffer(storage)) {
          if (const auto* slot = buffer->getSlot(store.getIndices());
              slot != nullptr && slot->initializer == store) {
            if (buffer->ambiguousForwarding) {
              return operation->emitOpError("cannot verify a release through a "
                                            "merged quantum reference buffer");
            }
            llvm::append_range(references, slot->loads);
            if (checkedBuffers.insert(storage).second &&
                llvm::any_of(buffer->lastCalls, [&](const auto& entry) {
                  return failed(checkUse(entry.second));
                })) {
              return failure();
            }
          }
        }
      }
      // A register release affects its elements. An element release does not
      // affect other slots, so the slot traversal never enqueues its buffer.
      // An opaque producer may forward a reference supplied to it.
      if (!isa<RegionBranchOpInterface>(user)) {
        for (auto result : user->getResults()) {
          if (isQuantumReference(result.getType()) ||
              isa<UnrealizedConversionCastOp>(user)) {
            references.push_back(result);
          }
        }
      }
    }
  }
  return success();
}

bool mlir::qc::hasLocalRelease(Operation* allocation) {
  if (allocation->getNumResults() != 1) {
    return false;
  }
  auto reference = allocation->getResult(0);
  return llvm::any_of(reference.getUsers(), [&](Operation* user) {
    return user->getBlock() == allocation->getBlock() &&
           getReleasedQuantumReference(user) == reference;
  });
}

LogicalResult mlir::qc::verifyQuantumReleaseOrder(Operation* root) {
  ReleaseAnalysis analysis(root);
  auto result = root->walk([&](Operation* operation) {
    auto reference = getReleasedQuantumReference(operation);
    return reference &&
                   failed(verifyQuantumRelease(operation, reference, analysis))
               ? WalkResult::interrupt()
               : WalkResult::advance();
  });
  return success(!result.wasInterrupted());
}
