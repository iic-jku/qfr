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

#include "mqt/Compiler/Target.h"
#include "mqt/Dialect/QCO/Transforms/Decomposition/Weyl.h"
#include "mqt/Dialect/QCO/Utils/Matrix.h"
#include "mqt/Dialect/QCO/Utils/WireIterator.h"

#include "mlir/Support/LLVM.h"

#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

namespace mlir::qco {

class UnitaryOpInterface;
namespace decomposition {
struct PauliRotationCounts;
} // namespace decomposition

/// Immutable Weyl coordinates prepared once before routing trials.
///
/// Construction requires linear QCO IR. No IR handles survive construction;
/// target support and operand direction remain the caller's responsibility.
class NativeCostTable {
public:
  static std::unique_ptr<const NativeCostTable> precompute(Operation* root,
                                                           uint64_t seed);

private:
  friend class NativeCostAnalysis;
  struct Entry {
    Matrix4x4 matrix;
    std::optional<std::array<double, 3>> coordinates;
  };

  [[nodiscard]] const std::optional<std::array<double, 3>>*
  lookup(const Matrix4x4& matrix, uint64_t hash) const;

  uint64_t seed_ = 0;
  std::vector<Entry> entries_;
  DenseMap<uint64_t, size_t> index_;
};

/// Read-only native synthesis decisions with bounded numerical caches.
///
/// Keep instances local to a routing state or synthesis invocation. They retain
/// no IR handles or target state. Supplied sites follow operand order and match
/// the operation's arity. Unavailable results cover unsupported lowering and
/// numerical failure.
class NativeCostAnalysis {
public:
  using Sites = std::optional<ArrayRef<CompilerTarget::SiteId>>;

  /// The optional shared table must outlive this analysis.
  ///
  /// Routing uses compact coordinates with a local fallback; emission caches
  /// full decompositions.
  explicit NativeCostAnalysis(uint64_t seed,
                              const NativeCostTable* shared = nullptr)
      : seed_(seed), shared_(shared) {}

  /// Whether an operation is native, and whether its operands must be reversed.
  ///
  /// Only operand-swap-invariant operations can use reversed native support.
  static std::optional<bool> nativeOrientation(UnitaryOpInterface operation,
                                               const CompilerTarget& target,
                                               Sites sites);

  /// Recipe direction for a synthesis entangler, or unavailable placement.
  ///
  /// Symmetric entanglers use program order; native operands are legalized
  /// separately.
  static std::optional<bool>
  entanglerOrientation(const CompilerTarget& target,
                       CompilerTarget::Entangler entangler, Sites sites);

  /// Construct a recipe only if its count passes the optional benefit test.
  ///
  /// The returned reference is invalidated by the next decomposition query.
  const std::optional<decomposition::TwoQubitNativeDecomposition>&
  decompose(const Matrix4x4& matrix, CompilerTarget::Entangler entangler,
            function_ref<bool(size_t)> improves = {});

  struct Selection {
    CompilerTarget::Entangler entangler;
    bool reverse;
    size_t count;
  };

  struct SelectedDecomposition {
    Selection selection;
    const decomposition::TwoQubitNativeDecomposition* native;
  };

  /// Choose the lowest two-qubit count; preserve target order on ties.
  [[nodiscard]] std::optional<Selection>
  select(const Matrix4x4& matrix, const CompilerTarget& target, Sites sites);
  [[nodiscard]] static std::optional<Selection>
  select(decomposition::PauliRotationCounts rotations,
         const CompilerTarget& target, Sites sites);

  /// Construct the cheapest supported recipe, trying the next on failure.
  ///
  /// The optional benefit test runs before factor construction. Rejection
  /// stops selection, so accepting a count must also accept smaller counts.
  /// The returned native pointer is invalidated by the next decomposition
  /// query.
  [[nodiscard]] std::optional<SelectedDecomposition>
  decompose(const Matrix4x4& matrix, const CompilerTarget& target, Sites sites,
            function_ref<bool(size_t)> improves = {});

  /// Native two-qubit count.
  ///
  /// Unavailable lowering is never a zero-cost gate.
  std::optional<size_t> operationCost(UnitaryOpInterface operation,
                                      const CompilerTarget& target,
                                      Sites sites);
  std::optional<size_t> matrixCost(const Matrix4x4& matrix,
                                   const CompilerTarget& target, Sites sites);
  std::optional<size_t> swapCost(const CompilerTarget& target,
                                 ArrayRef<CompilerTarget::SiteId> sites);

  /// Preserve individual lowering unless resynthesis strictly reduces count.
  size_t runCost(const Matrix4x4& matrix, size_t separateCost,
                 const CompilerTarget& target, Sites sites);

private:
  std::optional<std::array<double, 3>> coordinates(
      const Matrix4x4& matrix,
      std::optional<decomposition::TwoQubitWeylDecomposition>* computed =
          nullptr);
  SmallVector<Selection, 9> candidates(
      const Matrix4x4& matrix, const CompilerTarget& target, Sites sites,
      MutableArrayRef<std::optional<decomposition::TwoQubitWeylDecomposition>>
          computed = {});
  const std::optional<decomposition::TwoQubitNativeDecomposition>&
  cachedDecompose(const Matrix4x4& matrix, CompilerTarget::Entangler entangler,
                  std::optional<decomposition::TwoQubitWeylDecomposition>& weyl,
                  function_ref<bool(size_t)> improves = {});

  struct DecompositionEntry {
    Matrix4x4 matrix;
    CompilerTarget::Entangler entangler;
    std::optional<decomposition::TwoQubitNativeDecomposition> native;
  };
  static constexpr size_t CACHE_SIZE = 64;
  uint64_t seed_;
  const NativeCostTable* shared_;
  std::vector<NativeCostTable::Entry> coordinates_;
  std::vector<uint64_t> coordinateHashes_;
  size_t nextCoordinates_ = 0;
  std::optional<NativeCostTable::Entry> lastCoordinates_;
  std::vector<DecompositionEntry> decompositions_;
  std::vector<uint64_t> decompositionHashes_;
  size_t nextDecomposition_ = 0;
  size_t lastDecomposition_ = 0;
};

/// Estimate a routed block without building IR.
///
/// Vertices use the target's dense numbering. Pending runs occupy disjoint
/// physical pairs; state is O(sites). Depth counts qubit dependencies only,
/// without classical scheduling.
class NativeCostTracker {
public:
  NativeCostTracker(const CompilerTarget& target, uint64_t seed,
                    const NativeCostTable* shared = nullptr);

  /// Start a traversal with empty accounting state, retaining numerical caches.
  void reset(WireDirection direction);

  /// Observe one original operation in traversal order, with vertices in its
  /// operand order.
  ///
  /// Matrices always represent forward circuit execution.
  void append(Operation* operation, ArrayRef<size_t> vertices);
  /// Observe a routing SWAP before updating the logical-to-physical layout.
  void appendSwap(size_t first, size_t second);
  /// End pending runs before entering another region; retain this block's
  /// depth.
  void flush();
  /// Include a finished nested block once, without execution-frequency weights.
  void merge(NativeCostTracker& child);
  /// Finish pending runs and return count/depth, or unavailable lowering.
  std::optional<std::pair<size_t, size_t>> score();
  /// Signed first-SWAP adjustment: extended run minus current and standalone
  /// costs.
  ///
  /// Append in forward traversal; prepend in backward traversal. May be
  /// positive. Does not consume the pending run. Assumes first < second.
  int64_t swapCostAdjustment(size_t first, size_t second,
                             size_t standaloneCost);

private:
  friend class RoutingCosts;
  struct Inverse {
    Operation* operation = nullptr;
    bool reversed = false;
  };
  static Inverse findInverse(UnitaryOpInterface gate, const Matrix4x4& matrix,
                             WireDirection direction);
  void append(Operation* operation, ArrayRef<size_t> vertices,
              const std::optional<Matrix4x4>& matrix,
              const Inverse* knownInverse);
  struct Run {
    Matrix4x4 matrix;
    size_t separateCost = 0;
    bool canFuse = false;
  };

  /// Include the single-qubit suffix encountered first in backward traversal.
  ///
  /// Its matrix remains in forward circuit order.
  [[nodiscard]] Matrix4x4 withTrailingGates(Matrix4x4 matrix, size_t a,
                                            size_t b) const;
  [[nodiscard]] Run orderedGate(const Matrix4x4& matrix, size_t cost, size_t a,
                                size_t b) const;
  size_t pendingCost(const Run& run, size_t a, size_t b);
  void appendOrderedGate(const Run& gate, size_t a, size_t b);
  void resolveInverse(Operation* inverse, bool cancel);
  void commitOverlapping(size_t vertex);
  void flush(size_t vertex);
  void appendPair(const Matrix4x4& matrix, size_t cost, size_t a, size_t b);
  void charge(size_t cost, size_t a, size_t b);

  const CompilerTarget& target_;
  NativeCostAnalysis analysis_;
  // Keep per-site matrix buffers on the heap to limit each tracker's size.
  SmallVector<Run, 0> runs_;
  SmallVector<size_t> partners_;
  SmallVector<size_t> depths_;
  SmallVector<std::optional<Matrix2x2>, 0> trailingGates_;
  WireDirection direction_ = WireDirection::Forward;
  struct DeferredGate {
    // The prospective inverse's physical vertices, in its operand order.
    std::array<size_t, 2> vertices;
    // A gate with no standalone lowering is still eligible for cancellation.
    std::optional<Run> gate;
  };
  DenseMap<Operation*, DeferredGate> deferred_;
  SmallVector<Operation*, 0> inverseAt_;
  size_t count_ = 0;
  size_t depth_ = 0;
  bool available_ = true;
};

/// Track observed routed gates and a projection that removes original inverse
/// pairs when choosing SWAPs. Both estimates use the same traversal.
class RoutingCosts {
public:
  RoutingCosts(const CompilerTarget& target, uint64_t seed,
               const NativeCostTable* shared = nullptr)
      : physical_(target, seed, shared) {}
  void reset(WireDirection direction);
  void append(Operation* operation, ArrayRef<size_t> vertices);
  void appendSwap(size_t first, size_t second);
  void flush();
  void merge(RoutingCosts& child);
  auto score() { return physical_.score(); }
  auto scores() {
    const auto physical = score();
    return std::pair{physical, projected_ ? projected_->score() : physical};
  }
  int64_t swapCostAdjustment(size_t first, size_t second,
                             size_t standaloneCost) {
    return projection().swapCostAdjustment(first, second, standaloneCost);
  }

private:
  NativeCostTracker& projection() {
    return projected_ ? *projected_ : physical_;
  }
  void forkProjection();
  NativeCostTracker physical_;
  std::unique_ptr<NativeCostTracker> projected_;
  SmallPtrSet<Operation*, 4> projectedInverses_;
};

} // namespace mlir::qco
