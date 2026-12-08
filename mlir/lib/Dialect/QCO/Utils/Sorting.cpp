/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Dialect/QCO/Utils/Sorting.h"

#include "mqt/Dialect/CBit/IR/CBitOps.h"

#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <cassert>
#include <cstddef>

namespace mlir::qco {

/// Check whether CBit or MemRef effects may access aliased storage.
///
/// Direct allocations own distinct storage. Other handles may alias them.
static bool hasPotentialClassicalAliases(Block& block) {
  for (Operation& op : block) {
    const auto effects = getEffectsRecursively(&op);
    if (effects && any_of(*effects, [](const auto& effect) {
          auto value = effect.getValue();
          return value &&
                 isa<cbit::RegisterType, BaseMemRefType>(value.getType()) &&
                 !isa_and_nonnull<cbit::AllocOp, memref::AllocOp,
                                  memref::AllocaOp>(value.getDefiningOp());
        })) {
      return true;
    }
  }
  return false;
}

void walkOperationDependencies(
    Block& block, function_ref<void(Operation*, Operation*)> addDependency) {
  DenseMap<Value, Operation*> lastEffect;
  const bool mayAlias = hasPotentialClassicalAliases(block);

  for (Operation& op : block) {
    // Preserve the order of effects on each SSA value, including nested
    // effects.
    const auto effects = getEffectsRecursively(&op);
    if (effects) {
      for (const auto& effect : *effects) {
        auto value = effect.getValue();
        if (!value) {
          continue;
        }
        if (mayAlias &&
            isa<cbit::RegisterType, BaseMemRefType>(value.getType())) {
          // Potentially aliased storage shares one effect chain.
          value = {};
        }
        auto [it, inserted] = lastEffect.try_emplace(value, &op);
        if (!inserted && it->second != &op) {
          addDependency(it->second, &op);
          it->second = &op;
        }
      }
    }

    // An effect edge need not lead back to the value's defining operation.
    // Always retain SSA dependencies, including those of effect-bearing
    // inputs.
    for (auto v : op.getOperands()) {
      Operation* def = v.getDefiningOp();
      if (def != nullptr && v.getParentBlock() == &block) {
        addDependency(def, &op);
      }
    }

    // A nested capture makes its enclosing operation depend on the producer.
    for (Operation* user : op.getUsers()) {
      if (user->getBlock() == &block) {
        continue;
      }

      if (Operation* parent = block.findAncestorOpInBlock(*user);
          parent != nullptr) {
        addDependency(&op, parent);
      }
    }
  }
}

void reorderTopologically(Block& block, IRRewriter& rewriter) {
  Operation* const terminator = block.getTerminator();

  struct Dependencies {
    size_t pending = 0;
    // Keep per-operation storage compact.
    SmallVector<Operation*, 2> successors;
  };
  const auto numOperations = llvm::range_size(block);
  DenseMap<Operation*, Dependencies> dependencies;
  dependencies.reserve(numOperations);
  for (Operation& op : block) {
    dependencies.try_emplace(&op);
  }

  // Count repeated edges on both ends instead of maintaining deduplication
  // sets.
  const auto addDependency = [&](Operation* predecessor, Operation* successor) {
    assert(predecessor != successor);
    ++dependencies[successor].pending;
    dependencies[predecessor].successors.push_back(successor);
  };

  walkOperationDependencies(block, addDependency);

  assert(dependencies.size() == numOperations);

  SmallVector<Operation*> worklist;
  worklist.reserve(numOperations);
  for (Operation& op : block) {
    if (dependencies[&op].pending == 0) {
      worklist.emplace_back(&op);
    }
  }

  for (size_t cursor = 0; cursor < worklist.size(); ++cursor) {
    Operation* ready = worklist[cursor];

    rewriter.moveOpBefore(ready, &block, block.end());

    for (Operation* user : dependencies[ready].successors) {
      if (--dependencies[user].pending == 0) {
        worklist.push_back(user);
      }
    }
  }

  assert(worklist.size() == numOperations && "cyclic operation dependencies");

  rewriter.moveOpBefore(terminator, &block, block.end());
}
} // namespace mlir::qco
