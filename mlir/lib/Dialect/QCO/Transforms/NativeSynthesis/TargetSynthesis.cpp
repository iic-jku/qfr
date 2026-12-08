/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Compiler/Target.h"
#include "mqt/Compiler/TargetEnvironment.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/MQT/IR/PayloadVersion.h"
#include "mqt/Dialect/MQT/Transforms/GlobalPhaseNormalization.h"
#include "mqt/Dialect/MQT/Utils/ConstantFolding.h"
#include "mqt/Dialect/MQT/Utils/Modifiers.h"
#include "mqt/Dialect/QCO/IR/QCODialect.h"
#include "mqt/Dialect/QCO/IR/QCOInterfaces.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/Transforms/Decomposition/Euler.h"
#include "mqt/Dialect/QCO/Transforms/Decomposition/Pauli.h"
#include "mqt/Dialect/QCO/Transforms/Decomposition/Weyl.h"
#include "mqt/Dialect/QCO/Transforms/NativeSynthesis/NativeCost.h"
#include "mqt/Dialect/QCO/Transforms/NativeSynthesis/SingleQubitFusion.h"
#include "mqt/Dialect/QCO/Transforms/Passes.h"
#include "mqt/Dialect/QCO/Utils/Matrix.h"
#include "mqt/Dialect/QTensor/IR/QTensorOps.h"
#include "mqt/Support/RandomSeed.h"

#include "mlir/Dialect/Arith/IR/Arith.h" // IWYU pragma: keep (Passes.h.inc)
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/Iterators.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Support/TypeID.h"
#include "mlir/Support/WalkResult.h"
#include "mlir/Transforms/CSE.h"
#include "mlir/Transforms/FoldUtils.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/Passes.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/xxhash.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <numbers>
#include <optional>
#include <span>
#include <utility>

namespace mlir::qco {

using decomposition::countUnitary2QWeyl;
using decomposition::decomposeUnitary2QWeyl;
using decomposition::emitUnitary2QWeyl;

#define GEN_PASS_DEF_TARGETNATIVESYNTHESIS
#define GEN_PASS_DEF_VERIFYTARGETCONFORMANCE
#define GEN_PASS_DEF_FUSETWOQUBITGATES
#include "mqt/Dialect/QCO/Transforms/Passes.h.inc"

namespace {

/// Composed unitary and metadata for a fusable two-qubit run.
struct FusableTwoQubitRun {
  SmallVector<Operation*> ops; ///< Members in dependency order.
  Matrix4x4 composed = Matrix4x4::identity();
  size_t numTwoQ = 0; ///< Number of two-qubit members.
  Value tailA;        ///< Current output wires of the run's tail.
  Value tailB;
};

} // namespace

// --- Run membership ------------------------------------------------------- //

/// Whether `op` is nested under a modifier body.
///
/// Such unitaries are handled through their shell op, so the top-level walk
/// skips them.
static bool isExcludedFromTopLevelUnitaryWalk(Operation* op) {
  return op->getParentOfType<CtrlOp, InvOp, PowOp>() != nullptr;
}

/// Whether `op` is a unitary shell the pass may rewrite at top level.
static bool isWalkableUnitaryShell(Operation* op) {
  return !isa<BarrierOp, GPhaseOp>(op) &&
         !isExcludedFromTopLevelUnitaryWalk(op);
}

/// Multi-target control bodies lack a supported operand-to-matrix mapping.
static bool assignTwoQubitOpMatrix(UnitaryOpInterface op, Matrix4x4& matrix) {
  return (!isa<CtrlOp>(op) || op.getNumControls() == 1) &&
         op.getUnitaryMatrix4x4(matrix);
}

static Operation* singleControlledGate(Operation* operation) {
  auto controlled = dyn_cast<CtrlOp>(operation);
  if (!controlled || controlled.getNumControls() != 1 ||
      controlled.getNumTargets() != 1) {
    return nullptr;
  }
  return mqt::getSoleBodyUnitary<UnitaryOpInterface>(*controlled.getBody())
      .getOperation();
}

/// Return the constant matrix when `unitary` is a single-qubit run member.
static std::optional<Matrix2x2>
oneQubitRunMemberMatrix(UnitaryOpInterface unitary) {
  if (!unitary || !unitary.isSingleQubit() ||
      !isWalkableUnitaryShell(unitary.getOperation())) {
    return std::nullopt;
  }
  return unitary.getUnitaryMatrix<Matrix2x2>();
}

/// Return the constant matrix when `unitary` is a two-qubit run member.
static std::optional<Matrix4x4>
twoQubitRunMemberMatrix(UnitaryOpInterface unitary) {
  if (!unitary || !unitary.isTwoQubit() ||
      !isWalkableUnitaryShell(unitary.getOperation())) {
    return std::nullopt;
  }
  Matrix4x4 matrix;
  if (!assignTwoQubitOpMatrix(unitary, matrix)) {
    return std::nullopt;
  }
  return matrix;
}

// --- Wire navigation ------------------------------------------------------ //

/// Qubit linearity gives each run tail a single consumer.
static UnitaryOpInterface uniqueUnitaryUser(Value wire) {
  return dyn_cast<UnitaryOpInterface>(*wire.user_begin());
}

/// Follow numeric one-qubit gates back to the operation that starts the wire.
static UnitaryOpInterface previousRunBoundary(Value wire) {
  auto gate = wire.getDefiningOp<UnitaryOpInterface>();
  while (oneQubitRunMemberMatrix(gate)) {
    gate = gate.getInputQubit(0).getDefiningOp<UnitaryOpInterface>();
  }
  return gate;
}

static bool feedsFromSameTwoQubitRun(UnitaryOpInterface op) {
  auto gate = previousRunBoundary(op.getInputQubit(0));
  return gate && gate.isTwoQubit() &&
         gate == previousRunBoundary(op.getInputQubit(1)) &&
         twoQubitRunMemberMatrix(gate).has_value();
}

// --- Run scanning --------------------------------------------------------- //

/// Appends a two-qubit gate to `run`, composing its matrix.
///
/// The same gate consumes both run tails, in either operand order.
static void absorbTwoQubitIntoRun(FusableTwoQubitRun& run,
                                  UnitaryOpInterface op,
                                  const Matrix4x4& opMatrix) {
  const size_t first = op.getInputQubit(0) == run.tailA ? 0 : 1;
  run.tailA = op.getOutputQubit(first);
  run.tailB = op.getOutputQubit(1 - first);
  run.composed.premultiplyBy(opMatrix.reorderForQubits(first, 1 - first));
  run.ops.push_back(op.getOperation());
  ++run.numTwoQ;
}

/// Appends a single-qubit gate on run wire `wireIndex` (0 = A, 1 = B).
static void absorbOneQubitIntoRun(FusableTwoQubitRun& run,
                                  UnitaryOpInterface op,
                                  const Matrix2x2& opMatrix,
                                  unsigned wireIndex) {
  run.composed.premultiplyBy(opMatrix.embedInTwoQubit(wireIndex));
  run.ops.push_back(op.getOperation());
  (wireIndex == 0 ? run.tailA : run.tailB) = op.getOutputQubit(0);
}

/// Walks forward from `head`, composing the run's matrix and metadata.
///
/// Absorbs a following two-qubit gate when it keeps both run wires together,
/// otherwise single-qubit gates on either wire; stops at the first boundary
/// that would split the run's two wires.
static FusableTwoQubitRun scanFusableTwoQubitRun(UnitaryOpInterface head,
                                                 const Matrix4x4& headMatrix) {
  FusableTwoQubitRun run;
  run.composed = headMatrix;
  run.tailA = head.getOutputQubit(0);
  run.tailB = head.getOutputQubit(1);
  run.ops.push_back(head.getOperation());
  run.numTwoQ = 1;

  while (true) {
    auto nextA = uniqueUnitaryUser(run.tailA);
    auto nextB = uniqueUnitaryUser(run.tailB);
    if (nextA && nextA == nextB) {
      auto matrix = twoQubitRunMemberMatrix(nextA);
      if (!matrix) {
        break;
      }
      absorbTwoQubitIntoRun(run, nextA, *matrix);
    } else if (auto matrixA = oneQubitRunMemberMatrix(nextA)) {
      // Gates on distinct wires in the same block commute.
      if (nextB && nextA->getBlock() != nextB->getBlock() &&
          oneQubitRunMemberMatrix(nextB)) {
        break;
      }
      absorbOneQubitIntoRun(run, nextA, *matrixA, 0);
    } else if (auto matrixB = oneQubitRunMemberMatrix(nextB)) {
      absorbOneQubitIntoRun(run, nextB, *matrixB, 1);
    } else {
      break;
    }
  }
  return run;
}

/// Erases all run members, successors first so each is dead when erased.
static void eraseFusableRun(RewriterBase& rewriter,
                            const FusableTwoQubitRun& run) {
  for (Operation* member : llvm::reverse(run.ops)) {
    rewriter.eraseOp(member);
  }
}

namespace {

using SiteId = CompilerTarget::SiteId;
/// A runtime-selected wire has no statically known site.
inline constexpr SiteId DYNAMIC_SITE = -1;
using SiteMap = DenseMap<Value, SiteId>;

} // namespace

static SmallVector<Value> getQubitValues(ValueRange values,
                                         bool includeTensors = false) {
  return llvm::filter_to_vector(values, [includeTensors](Value value) {
    auto type = value.getType();
    auto tensor = dyn_cast<RankedTensorType>(type);
    return isa<QubitType>(type) || (includeTensors && tensor &&
                                    isa<QubitType>(tensor.getElementType()));
  });
}

/// Resolve input sites, leaving runtime selections marked as dynamic.
static SmallVector<SiteId, 2> getOperationSites(OperandRange wires,
                                                const SiteMap* sites) {
  SmallVector<SiteId, 2> result;
  if (sites != nullptr) {
    for (Value wire : wires) {
      auto found = sites->find(wire);
      if (found == sites->end()) {
        return {};
      }
      result.push_back(found->second);
    }
  }
  return result;
}

static std::optional<ArrayRef<SiteId>> knownSites(ArrayRef<SiteId> sites) {
  return sites.empty() || llvm::is_contained(sites, DYNAMIC_SITE)
             ? std::nullopt
             : std::optional{sites};
}

/// Propagate exact sites, rejecting unknown inputs or inconsistent joins.
static LogicalResult propagateSites(ValueRange inputs, ValueRange outputs,
                                    SiteMap& sites) {
  if (inputs.size() != outputs.size()) {
    return failure();
  }
  for (auto [input, output] : llvm::zip_equal(inputs, outputs)) {
    auto found = sites.find(input);
    if (found == sites.end()) {
      return failure();
    }
    const auto site = found->second;
    const auto [position, inserted] = sites.try_emplace(output, site);
    if (!inserted && position->second != site) {
      return failure();
    }
  }
  return success();
}

static void reorderTwoQubitOperation(IRRewriter& rewriter,
                                     UnitaryOpInterface unitary) {
  auto* operation = unitary.getOperation();
  auto inputs = unitary.getInputQubits();
  auto& firstUse = *unitary.getOutputQubit(0).use_begin();
  auto& secondUse = *unitary.getOutputQubit(1).use_begin();
  rewriter.modifyOpInPlace(operation, [&] {
    auto first = inputs[0];
    operation->setOperand(inputs.getBeginOperandIndex(), inputs[1]);
    operation->setOperand(inputs.getBeginOperandIndex() + 1, first);
  });
  rewriter.modifyOpInPlace(firstUse.getOwner(),
                           [&] { firstUse.set(unitary.getOutputQubit(1)); });
  rewriter.modifyOpInPlace(secondUse.getOwner(),
                           [&] { secondUse.set(unitary.getOutputQubit(0)); });
}

static LogicalResult verifyTopology(Operation* operation,
                                    ArrayRef<SiteId> sites,
                                    const CompilerTarget& target) {
  if (sites.size() != 2 || isa<BarrierOp>(operation)) {
    return success();
  }
  const auto first = target.vertexForSite(sites[0]);
  const auto second = target.vertexForSite(sites[1]);
  if (first && second && target.areAdjacent(*first, *second)) {
    return success();
  }
  return operation->emitError(
      "two-qubit operation does not fit target topology");
}

/// The check may reorder the operation and its corresponding sites.
using PlacementCheck =
    function_ref<LogicalResult(Operation*, MutableArrayRef<SiteId>)>;

/// Propagate sites through wires and check agreement at regional joins.
static FailureOr<SiteMap> collectStaticSites(Operation* root, bool indexed,
                                             PlacementCheck check) {
  SiteMap sites;
  auto result = root->walk([&](Operation* operation, const WalkStage& stage) {
    const auto badSites = [&] {
      operation->emitError("target compilation requires known, consistent "
                           "static sites across branches and loop backedges");
      return WalkResult::interrupt();
    };
    if (auto wire = dyn_cast<WireOpInterface>(operation);
        wire && !isa<IfOp, IndexSwitchOp>(operation)) {
      auto inputs = wire.getInputQubits();
      auto placement = getOperationSites(inputs, &sites);
      if (placement.size() != inputs.size()) {
        return badSites();
      }
      if (failed(check(operation, placement))) {
        return WalkResult::interrupt();
      }
      for (auto [output, site] :
           llvm::zip_equal(wire.getOutputQubits(), placement)) {
        sites.try_emplace(output, site);
      }
      return WalkResult::skip();
    }
    if (auto function = dyn_cast<FunctionOpInterface>(operation);
        function &&
        llvm::any_of(function.getArgumentTypes(), [](const auto type) {
          if (isa<QubitType>(type)) {
            return true;
          }
          const auto tensor = dyn_cast<RankedTensorType>(type);
          return tensor && isa<QubitType>(tensor.getElementType());
        })) {
      function.emitError()
          << "target compilation requires quantum function inputs to be "
             "assigned to qco.static target sites";
      return WalkResult::interrupt();
    }
    if (isa<AllocOp, qtensor::AllocOp>(operation)) {
      operation->emitError()
          << "target compilation requires qubits to be assigned to "
             "qco.static target sites";
      return WalkResult::interrupt();
    }
    if (auto staticOp = dyn_cast<StaticOp>(operation)) {
      sites.try_emplace(staticOp.getQubit(), staticOp.getIndex());
      return failed(check(operation, {})) ? WalkResult::interrupt()
                                          : WalkResult::advance();
    }
    if (indexed &&
        isa<qtensor::FromElementsOp, qtensor::ExtractOp, qtensor::InsertOp>(
            operation)) {
      for (auto input : getQubitValues(operation->getOperands(), true)) {
        if (!sites.contains(input)) {
          operation->emitError("indexed tensor operands must originate from "
                               "placed qubits");
          return WalkResult::interrupt();
        }
      }
      for (auto output : operation->getResults()) {
        sites.try_emplace(output, DYNAMIC_SITE);
      }
    } else if (isa<IfOp, IndexSwitchOp, scf::ForOp, scf::WhileOp>(operation)) {
      const auto propagateQubits = [&](ValueRange inputs, ValueRange outputs) {
        return succeeded(propagateSites(getQubitValues(inputs, indexed),
                                        getQubitValues(outputs, indexed),
                                        sites))
                   ? WalkResult::advance()
                   : badSites();
      };
      if (!stage.isBeforeAllRegions()) {
        auto& region = operation->getRegion(stage.getNextRegion() - 1);
        auto yielded = region.front().getTerminator()->getOperands();
        if (isa<scf::ForOp>(operation) &&
            propagateQubits(yielded, region.getArguments()).wasInterrupted()) {
          return WalkResult::interrupt();
        }
        auto outputs = isa<scf::WhileOp>(operation) && stage.isAfterRegion(1)
                           ? ValueRange(operation->getRegion(0).getArguments())
                           : ValueRange(operation->getResults());
        if (propagateQubits(yielded, outputs).wasInterrupted()) {
          return WalkResult::interrupt();
        }
      }
      if (!stage.isAfterAllRegions()) {
        auto& region = operation->getRegion(stage.getNextRegion());
        if (!region.hasOneBlock()) {
          operation->emitError("target compilation requires single-block "
                               "structured control flow");
          return WalkResult::interrupt();
        }
        auto inputs =
            isa<scf::WhileOp>(operation) && stage.isBeforeRegion(1)
                ? operation->getRegion(0).front().getTerminator()->getOperands()
                : operation->getOperands();
        return propagateQubits(inputs, region.getArguments());
      }
    }
    return WalkResult::advance();
  });
  return result.wasInterrupted() ? FailureOr<SiteMap>{failure()}
                                 : std::move(sites);
}

/// Normalize relative phase effects and discard only the unobservable global
/// phase of an entry point when the target cannot represent it.
static LogicalResult prepareGlobalPhases(ModuleOp moduleOp,
                                         const bool dropEntryPhase,
                                         RewriterBase* rewriter = nullptr) {
  IRRewriter defaultRewriter(moduleOp.getContext());
  auto& activeRewriter = rewriter != nullptr ? *rewriter : defaultRewriter;
  return dropEntryPhase
             ? mqt::normalizeAndDropEntryPhase(moduleOp, activeRewriter)
             : mqt::normalizeGlobalPhases(moduleOp, activeRewriter);
}

static bool isOperandSwapInvariant(UnitaryOpInterface unitary) {
  Operation* operation = unitary.getOperation();
  if (isa<SWAPOp, iSWAPOp, RXXOp, RYYOp, RZZOp, XXMinusYYOp>(operation)) {
    return true;
  }
  if (isa<XXPlusYYOp>(operation)) {
    return mqt::valueToConstantDouble(unitary.getParameter(1)) == 0.;
  }
  // A controlled phase shift only changes the |11> amplitude.
  return isa_and_present<POp, ZOp, SOp, SdgOp, TOp, TdgOp>(
      singleControlledGate(operation));
}

std::optional<bool> NativeCostAnalysis::nativeOrientation(
    UnitaryOpInterface operation, const CompilerTarget& target, Sites sites) {
  if (sites ? target.supports(operation.getOperation(), *sites)
            : target.supports(operation.getOperation())) {
    return false;
  }
  if (sites && operation.isTwoQubit() && isOperandSwapInvariant(operation) &&
      target.supports(operation.getOperation(),
                      std::array{(*sites)[1], (*sites)[0]})) {
    return true;
  }
  return std::nullopt;
}

std::optional<bool>
NativeCostAnalysis::entanglerOrientation(const CompilerTarget& target,
                                         CompilerTarget::Entangler entangler,
                                         Sites sites) {
  if (sites ? target.supports(entangler, *sites) : target.supports(entangler)) {
    return false;
  }
  if (sites &&
      target.supports(entangler, std::array{(*sites)[1], (*sites)[0]})) {
    // Symmetric recipes retain program order; legalization orders native gates.
    return entangler.gate == CompilerTarget::GateKind::CX ||
           entangler.gate == CompilerTarget::GateKind::ECR ||
           entangler.gate == CompilerTarget::GateKind::RZX;
  }
  return std::nullopt;
}

/// Hashes only accelerate lookup.
///
/// Bitwise equality below keeps collisions, signed zeros, and non-finite
/// numerical failures from producing false hits.
static uint64_t matrixHash(const Matrix4x4& matrix) {
  return llvm::xxh3_64bits(reinterpret_cast<const uint8_t*>(matrix.data.data()),
                           sizeof(matrix.data));
}

static bool sameMatrix(const Matrix4x4& a, const Matrix4x4& b) {
  const auto aBytes = std::as_bytes(std::span(a.data));
  const auto bBytes = std::as_bytes(std::span(b.data));
  return std::memcmp(aBytes.data(), bBytes.data(), aBytes.size()) == 0;
}

const std::optional<std::array<double, 3>>*
NativeCostTable::lookup(const Matrix4x4& matrix, uint64_t hash) const {
  const auto it = index_.find(hash);
  if (it == index_.end()) {
    return nullptr;
  }
  const auto& entry = entries_[it->second];
  return sameMatrix(entry.matrix, matrix) ? &entry.coordinates : nullptr;
}

static std::optional<std::array<double, 3>>
weylCoordinates(const Matrix4x4& matrix, uint64_t seed) {
  const auto weyl = decomposition::TwoQubitWeylDecomposition::create(
      matrix, decomposition::WEYL_DEFAULT_FIDELITY, seed);
  return weyl ? std::optional{weyl->coordinates()} : std::nullopt;
}

std::unique_ptr<const NativeCostTable>
NativeCostTable::precompute(Operation* root, uint64_t seed) {
  constexpr size_t capacity = 1024;
  auto result = std::make_unique<NativeCostTable>();
  result->seed_ = seed;
  const auto add = [&](const Matrix4x4& key, const Matrix4x4& equivalent) {
    if (result->entries_.size() == capacity) {
      return;
    }
    const auto hash = matrixHash(key);
    // Keep one entry per fingerprint; collisions remain cache misses.
    if (result->index_.contains(hash)) {
      return;
    }
    const auto* cached = result->lookup(equivalent, matrixHash(equivalent));
    const auto coordinates = cached ? *cached : weylCoordinates(key, seed);
    result->index_.try_emplace(hash, result->entries_.size());
    result->entries_.push_back({.matrix = key, .coordinates = coordinates});
  };
  const auto swap = SWAPOp::getUnitaryMatrix();
  const auto addOrientations = [&](const Matrix4x4& matrix) {
    if (result->lookup(matrix, matrixHash(matrix))) {
      return;
    }
    // The four input/output wire orders form two SWAP-conjugate pairs.
    const auto swapped = swap * matrix;
    add(matrix, matrix);
    add(matrix.reorderForQubits(1, 0), matrix);
    add(swapped, swapped);
    add(matrix * swap, swapped);
  };
  add(Matrix4x4::identity(), Matrix4x4::identity());
  add(swap, swap);
  root->walk([&](Operation* op) {
    if (result->entries_.size() == capacity) {
      return WalkResult::interrupt();
    }
    auto unitary = dyn_cast<UnitaryOpInterface>(op);
    const auto matrix = twoQubitRunMemberMatrix(unitary);
    if (!matrix) {
      return WalkResult::advance();
    }
    addOrientations(*matrix);
    if (!feedsFromSameTwoQubitRun(unitary)) {
      addOrientations(scanFusableTwoQubitRun(unitary, *matrix).composed);
    }
    return WalkResult::advance();
  });
  return result;
}

const std::optional<decomposition::TwoQubitNativeDecomposition>&
NativeCostAnalysis::decompose(const Matrix4x4& matrix,
                              CompilerTarget::Entangler entangler,
                              function_ref<bool(size_t)> improves) {
  std::optional<decomposition::TwoQubitWeylDecomposition> weyl;
  return cachedDecompose(matrix, entangler, weyl, improves);
}

const std::optional<decomposition::TwoQubitNativeDecomposition>&
NativeCostAnalysis::cachedDecompose(
    const Matrix4x4& matrix, CompilerTarget::Entangler entangler,
    std::optional<decomposition::TwoQubitWeylDecomposition>& weyl,
    function_ref<bool(size_t)> improves) {
  static const std::optional<decomposition::TwoQubitNativeDecomposition>
      UNAVAILABLE;
  const auto accepted = [&](const auto& native) -> const auto& {
    return native && improves && !improves(native->numBasisUses) ? UNAVAILABLE
                                                                 : native;
  };
  if (!decompositions_.empty()) {
    const auto& entry = decompositions_[lastDecomposition_];
    if (entry.entangler == entangler && sameMatrix(entry.matrix, matrix)) {
      return accepted(entry.native);
    }
  }
  const auto hash = matrixHash(matrix) ^ static_cast<uint64_t>(entangler.gate) ^
                    (static_cast<uint64_t>(entangler.angles) << 8U);
  for (size_t i = 0; i < decompositionHashes_.size(); ++i) {
    const auto& entry = decompositions_[i];
    if (decompositionHashes_[i] == hash && entry.entangler == entangler &&
        sameMatrix(entry.matrix, matrix)) {
      lastDecomposition_ = i;
      return accepted(entry.native);
    }
  }
  if (improves) {
    const auto canonical = coordinates(matrix, &weyl);
    if (!canonical || !improves(countUnitary2QWeyl(*canonical, entangler))) {
      return UNAVAILABLE;
    }
  }
  if (!weyl) {
    weyl = decomposition::TwoQubitWeylDecomposition::create(
        matrix, decomposition::WEYL_DEFAULT_FIDELITY, seed_);
  }
  if (decompositions_.empty()) {
    decompositions_.reserve(CACHE_SIZE);
    decompositionHashes_.reserve(CACHE_SIZE);
  }
  DecompositionEntry entry{
      .matrix = matrix,
      .entangler = entangler,
      .native =
          weyl ? decomposeUnitary2QWeyl(*weyl, entangler, seed_) : std::nullopt,
  };
  if (decompositions_.size() < CACHE_SIZE) {
    lastDecomposition_ = decompositions_.size();
    decompositions_.push_back(std::move(entry));
    decompositionHashes_.push_back(hash);
  } else {
    lastDecomposition_ = nextDecomposition_;
    decompositions_[nextDecomposition_] = std::move(entry);
    decompositionHashes_[nextDecomposition_] = hash;
    nextDecomposition_ = (nextDecomposition_ + 1) % CACHE_SIZE;
  }
  return decompositions_[lastDecomposition_].native;
}

std::optional<std::array<double, 3>> NativeCostAnalysis::coordinates(
    const Matrix4x4& matrix,
    std::optional<decomposition::TwoQubitWeylDecomposition>* computed) {
  if (lastCoordinates_ && sameMatrix(lastCoordinates_->matrix, matrix)) {
    return lastCoordinates_->coordinates;
  }
  const auto hash = matrixHash(matrix);
  if (shared_ != nullptr && shared_->seed_ == seed_) {
    if (const auto* cached = shared_->lookup(matrix, hash)) {
      lastCoordinates_ = {.matrix = matrix, .coordinates = *cached};
      return *cached;
    }
  }
  for (size_t i = 0; i < coordinateHashes_.size(); ++i) {
    const auto& entry = coordinates_[i];
    if (coordinateHashes_[i] == hash && sameMatrix(entry.matrix, matrix)) {
      lastCoordinates_ = entry;
      return entry.coordinates;
    }
  }
  const auto weyl = decomposition::TwoQubitWeylDecomposition::create(
      matrix, decomposition::WEYL_DEFAULT_FIDELITY, seed_);
  lastCoordinates_ = {
      .matrix = matrix,
      .coordinates = weyl ? std::optional{weyl->coordinates()} : std::nullopt,
  };
  if (computed != nullptr) {
    *computed = weyl;
  }
  if (coordinates_.empty()) {
    coordinates_.reserve(CACHE_SIZE);
    coordinateHashes_.reserve(CACHE_SIZE);
  }
  if (coordinates_.size() < CACHE_SIZE) {
    coordinates_.push_back(*lastCoordinates_);
    coordinateHashes_.push_back(hash);
  } else {
    coordinates_[nextCoordinates_] = *lastCoordinates_;
    coordinateHashes_[nextCoordinates_] = hash;
    nextCoordinates_ = (nextCoordinates_ + 1) % CACHE_SIZE;
  }
  return lastCoordinates_->coordinates;
}

SmallVector<NativeCostAnalysis::Selection, 9> NativeCostAnalysis::candidates(
    const Matrix4x4& matrix, const CompilerTarget& target, Sites sites,
    MutableArrayRef<std::optional<decomposition::TwoQubitWeylDecomposition>>
        computed) {
  SmallVector<Selection, 9> result;
  for (const auto entangler : target.synthesisEntanglers()) {
    const auto reverse = entanglerOrientation(target, entangler, sites);
    if (!reverse) {
      continue;
    }
    const auto canonical = coordinates(
        *reverse ? matrix.reorderForQubits(1, 0) : matrix,
        computed.empty() ? nullptr : &computed[static_cast<size_t>(*reverse)]);
    if (canonical) {
      result.push_back({
          .entangler = entangler,
          .reverse = *reverse,
          .count = countUnitary2QWeyl(*canonical, entangler),
      });
    }
  }
  return result;
}

std::optional<NativeCostAnalysis::Selection>
NativeCostAnalysis::select(const Matrix4x4& matrix,
                           const CompilerTarget& target, Sites sites) {
  const auto choices = candidates(matrix, target, sites);
  if (choices.empty()) {
    return std::nullopt;
  }
  return *llvm::min_element(
      choices, [](const auto& a, const auto& b) { return a.count < b.count; });
}

std::optional<NativeCostAnalysis::Selection>
NativeCostAnalysis::select(decomposition::PauliRotationCounts rotations,
                           const CompilerTarget& target, Sites sites) {
  std::optional<Selection> best;
  for (const auto entangler : target.synthesisEntanglers()) {
    const auto reverse = entanglerOrientation(target, entangler, sites);
    if (!reverse) {
      continue;
    }
    const auto count =
        decomposition::pauliRotationEntanglerCount(rotations, entangler);
    if (!best || count < best->count) {
      best = Selection{
          .entangler = entangler,
          .reverse = *reverse,
          .count = count,
      };
    }
  }
  return best;
}

std::optional<NativeCostAnalysis::SelectedDecomposition>
NativeCostAnalysis::decompose(const Matrix4x4& matrix,
                              const CompilerTarget& target, Sites sites,
                              function_ref<bool(size_t)> improves) {
  std::array<std::optional<decomposition::TwoQubitWeylDecomposition>, 2> weyl;
  auto choices = candidates(matrix, target, sites, weyl);
  while (!choices.empty()) {
    auto* const best =
        llvm::min_element(choices, [](const auto& a, const auto& b) {
          return a.count < b.count;
        });
    if (improves && !improves(best->count)) {
      return std::nullopt;
    }
    const auto& native = cachedDecompose(
        best->reverse ? matrix.reorderForQubits(1, 0) : matrix, best->entangler,
        weyl[static_cast<size_t>(best->reverse)]);
    if (native) {
      return SelectedDecomposition{.selection = *best, .native = &*native};
    }
    choices.erase(best);
  }
  return std::nullopt;
}

/// Canonicalization can shorten native controlled U(pi/2, phi, lambda) to U2.
static U2Op nativeControlledU2(Operation* operation,
                               const CompilerTarget& target,
                               NativeCostAnalysis::Sites sites) {
  auto u2 = dyn_cast_if_present<U2Op>(singleControlledGate(operation));
  if (!u2) {
    return {};
  }
  const auto match = target.findOperation(
      "u", 2, 3,
      [&](size_t index) {
        return index == 0
                   ? std::numbers::pi / 2.
                   : mqt::valueToConstantDouble(u2.getParameter(index - 1));
      },
      sites, 1);
  return match.capability != nullptr ? u2 : U2Op{};
}

std::optional<size_t>
NativeCostAnalysis::operationCost(UnitaryOpInterface operation,
                                  const CompilerTarget& target, Sites sites) {
  if (!operation.isSingleQubit() && !operation.isTwoQubit()) {
    return std::nullopt;
  }
  if (nativeOrientation(operation, target, sites) ||
      nativeControlledU2(operation, target, sites)) {
    return operation.isTwoQubit() ? 1 : 0;
  }
  if (!target.synthesisBasis()) {
    return std::nullopt;
  }
  if (operation.isSingleQubit()) {
    if (operation.getUnitaryMatrix<Matrix2x2>() ||
        decomposition::canSynthesizeParameterizedUnitary1Q(
            operation.getOperation())) {
      return 0;
    }
    return std::nullopt;
  }
  if (const auto sequence = decomposition::getPauliRotations(operation)) {
    const auto counts = decomposition::countPauliRotations(*sequence);
    if (const auto choice =
            counts ? select(*counts, target, sites) : std::nullopt) {
      return choice->count;
    }
  }
  Matrix4x4 matrix;
  if (!assignTwoQubitOpMatrix(operation, matrix)) {
    return std::nullopt;
  }
  return matrixCost(matrix, target, sites);
}

std::optional<size_t>
NativeCostAnalysis::matrixCost(const Matrix4x4& matrix,
                               const CompilerTarget& target, Sites sites) {
  const auto choice = select(matrix, target, sites);
  return choice ? std::optional{choice->count} : std::nullopt;
}

size_t NativeCostAnalysis::runCost(const Matrix4x4& matrix, size_t separateCost,
                                   const CompilerTarget& target, Sites sites) {
  const auto fused = matrixCost(matrix, target, sites);
  return fused && *fused < separateCost ? *fused : separateCost;
}

std::optional<size_t>
NativeCostAnalysis::swapCost(const CompilerTarget& target,
                             ArrayRef<CompilerTarget::SiteId> sites) {
  if (target.supportsOperation("swap", 2, 0, sites) ||
      target.supportsOperation("swap", 2, 0, std::array{sites[1], sites[0]})) {
    return 1;
  }
  return matrixCost(SWAPOp::getUnitaryMatrix(), target, sites);
}

NativeCostTracker::NativeCostTracker(const CompilerTarget& target,
                                     uint64_t seed,
                                     const NativeCostTable* shared)
    : target_(target), analysis_(seed, shared), runs_(target.numSites()),
      partners_(target.numSites(), target.numSites()),
      depths_(target.numSites()) {}

void NativeCostTracker::reset(WireDirection direction) {
  direction_ = direction;
  std::ranges::fill(partners_, partners_.size());
  std::ranges::fill(depths_, 0);
  trailingGates_.clear();
  if (direction == WireDirection::Backward) {
    trailingGates_.resize(partners_.size());
  }
  cancellations_.clear();
  count_ = depth_ = 0;
  available_ = true;
}

Matrix4x4 NativeCostTracker::withTrailingGates(Matrix4x4 matrix, size_t a,
                                               size_t b) const {
  for (size_t vertex : {a, b}) {
    if (const auto& gate = trailingGates_[vertex]) {
      matrix.premultiplyBy(gate->embedInTwoQubit(vertex == a ? 0 : 1));
    }
  }
  return matrix;
}

void NativeCostTracker::charge(size_t cost, size_t a, size_t b) {
  count_ += cost;
  if (cost != 0) {
    depths_[a] = depths_[b] = std::max(depths_[a], depths_[b]) + cost;
    depth_ = std::max(depth_, depths_[a]);
  }
}

size_t NativeCostTracker::pendingCost(size_t a, size_t b) {
  const auto& run = runs_[a];
  // Emission preserves a lone native gate, even if its matrix is local.
  return run.canFuse ? analysis_.runCost(run.matrix, run.separateCost, target_,
                                         std::array{
                                             target_.siteForVertex(a),
                                             target_.siteForVertex(b),
                                         })
                     : run.separateCost;
}

void NativeCostTracker::flush(size_t vertex) {
  if (partners_[vertex] == partners_.size()) {
    return;
  }
  const size_t partner = partners_[vertex];
  const auto [a, b] = std::minmax(vertex, partner);
  charge(pendingCost(a, b), a, b);
  partners_[a] = partners_[b] = partners_.size();
}

void NativeCostTracker::flush() {
  for (size_t vertex = 0; vertex < partners_.size(); ++vertex) {
    flush(vertex);
  }
  std::ranges::fill(trailingGates_, std::nullopt);
}

void NativeCostTracker::appendPair(const Matrix4x4& matrix, size_t cost,
                                   size_t a, size_t b) {
  const auto [first, second] = std::minmax(a, b);
  auto ordered = a < b ? matrix : matrix.reorderForQubits(1, 0);
  bool hasTrailingGates = false;
  if (direction_ == WireDirection::Backward) {
    hasTrailingGates = trailingGates_[a] || trailingGates_[b];
    ordered = withTrailingGates(ordered, first, second);
    trailingGates_[a].reset();
    trailingGates_[b].reset();
  }
  if (partners_[a] != b) {
    flush(a);
    flush(b);
    runs_[first] = {
        .matrix = ordered,
        .separateCost = cost,
        .canFuse = hasTrailingGates,
    };
    partners_[a] = b;
    partners_[b] = a;
    return;
  }
  auto& run = runs_[first];
  run.matrix = direction_ == WireDirection::Forward ? ordered * run.matrix
                                                    : run.matrix * ordered;
  run.separateCost += cost;
  run.canFuse = true;
}

void NativeCostTracker::append(Operation* operation,
                               ArrayRef<size_t> vertices) {
  if (!available_ || cancellations_.erase(operation)) {
    return;
  }
  SmallVector<CompilerTarget::SiteId, 2> sites;
  for (size_t vertex : vertices) {
    sites.push_back(target_.siteForVertex(vertex));
  }
  auto unitary = dyn_cast<UnitaryOpInterface>(operation);
  if (!unitary || isa<BarrierOp>(operation)) {
    size_t depth = 0;
    for (size_t vertex : vertices) {
      flush(vertex);
      if (direction_ == WireDirection::Backward) {
        trailingGates_[vertex].reset();
      }
      depth = std::max(depth, depths_[vertex]);
    }
    for (size_t vertex : vertices) {
      depths_[vertex] = depth;
    }
    if (isa<MeasureOp, ResetOp, DelayOp>(operation) &&
        !target_.supports(operation, sites)) {
      available_ = false;
    }
    return;
  }
  // Adjacent inverses must not split an earlier pending run on another pair.
  // Their shared wires keep both gates together in either traversal direction.
  const auto twoQubitMatrix = twoQubitRunMemberMatrix(unitary);
  if (twoQubitMatrix) {
    const auto neighbour = [&](unsigned index) {
      return direction_ == WireDirection::Forward
                 ? uniqueUnitaryUser(unitary.getOutputQubit(index))
                 : dyn_cast_if_present<UnitaryOpInterface>(
                       unitary.getInputQubit(index).getDefiningOp());
    };
    auto next = neighbour(0);
    if (next && next == neighbour(1)) {
      if (auto inverse = twoQubitRunMemberMatrix(next)) {
        const bool reversed =
            direction_ == WireDirection::Forward
                ? next.getInputQubit(0) != unitary.getOutputQubit(0)
                : next.getOutputQubit(0) != unitary.getInputQubit(0);
        if (reversed) {
          inverse = inverse->reorderForQubits(1, 0);
        }
        const auto product = direction_ == WireDirection::Forward
                                 ? *inverse * *twoQubitMatrix
                                 : *twoQubitMatrix * *inverse;
        if (product.isApprox(Matrix4x4::identity())) {
          cancellations_.insert(next.getOperation());
          return;
        }
      }
    }
  }
  const auto cost = analysis_.operationCost(unitary, target_, sites);
  if (!cost) {
    available_ = false;
    return;
  }
  if (unitary.isSingleQubit()) {
    const size_t vertex = vertices.front();
    const auto matrix = oneQubitRunMemberMatrix(unitary);
    if (!matrix) {
      flush(vertex);
      if (direction_ == WireDirection::Backward) {
        trailingGates_[vertex].reset();
      }
    } else if (direction_ == WireDirection::Backward) {
      auto& trailing = trailingGates_[vertex];
      trailing = trailing ? *trailing * *matrix : *matrix;
    } else if (const size_t partner = partners_[vertex];
               partner != partners_.size()) {
      auto& run = runs_[std::min(vertex, partner)];
      run.matrix.premultiplyBy(
          matrix->embedInTwoQubit(vertex < partner ? 0 : 1));
      run.canFuse = true;
    }
    return;
  }
  const size_t a = vertices[0];
  const size_t b = vertices[1];
  if (twoQubitMatrix) {
    appendPair(*twoQubitMatrix, *cost, a, b);
  } else {
    flush(a);
    flush(b);
    if (direction_ == WireDirection::Backward) {
      trailingGates_[a].reset();
      trailingGates_[b].reset();
    }
    charge(*cost, a, b);
  }
}

void NativeCostTracker::appendSwap(size_t first, size_t second) {
  if (!available_) {
    return;
  }

  const auto cost =
      analysis_.swapCost(target_, std::array{
                                      target_.siteForVertex(first),
                                      target_.siteForVertex(second),
                                  });
  if (!cost) {
    available_ = false;
    return;
  }

  appendPair(SWAPOp::getUnitaryMatrix(), *cost, first, second);
}

void NativeCostTracker::merge(NativeCostTracker& child) {
  child.flush();
  count_ += child.count_;
  depth_ = std::max(depth_, child.depth_);
  available_ = available_ && child.available_;
}

std::optional<std::pair<size_t, size_t>> NativeCostTracker::score() {
  flush();
  return available_ ? std::optional(std::pair{count_, depth_}) : std::nullopt;
}

int64_t NativeCostTracker::swapCostAdjustment(size_t first, size_t second,
                                              size_t standaloneCost) {
  if (!available_ || partners_[first] != second) {
    return 0;
  }

  const std::array sites{
      target_.siteForVertex(first),
      target_.siteForVertex(second),
  };
  const auto& run = runs_[first];
  const size_t before = pendingCost(first, second);
  const auto swap = SWAPOp::getUnitaryMatrix();
  const auto matrix = direction_ == WireDirection::Forward
                          ? swap * run.matrix
                          : run.matrix * withTrailingGates(swap, first, second);
  const size_t after = analysis_.runCost(
      matrix, run.separateCost + standaloneCost, target_, sites);
  return static_cast<int64_t>(after) - static_cast<int64_t>(before) -
         static_cast<int64_t>(standaloneCost);
}

static LogicalResult
lowerDiscreteRoutingOperation(IRRewriter& rewriter, UnitaryOpInterface op,
                              const CompilerTarget& target,
                              std::optional<ArrayRef<SiteId>> sites) {
  const bool swap = isa<SWAPOp>(op.getOperation());
  if (!swap && !isa_and_nonnull<XOp>(singleControlledGate(op.getOperation()))) {
    return failure();
  }
  const auto supportsCX = [&](size_t control) {
    if (!sites) {
      return target.findOperation("x", 2, {}, std::nullopt, 1).capability !=
             nullptr;
    }
    const std::array ordered{(*sites)[control], (*sites)[1 - control]};
    return target.findOperation("x", 2, {}, knownSites(ordered), 1)
               .capability != nullptr;
  };
  const bool forward = supportsCX(0);
  const std::array direct{forward, sites ? supportsCX(1) : forward};
  if (!direct[0] && !direct[1]) {
    return failure();
  }
  // Reversing a CX needs H on both sites.
  if (sites && (!direct[0] || (swap && !direct[1])) &&
      !llvm::all_of(*sites, [&](SiteId site) {
        return target.supportsOperation("h", 1, 0, std::array{site});
      })) {
    return failure();
  }
  rewriter.setInsertionPoint(op);
  const auto loc = op->getLoc();
  std::array wires{op.getInputQubit(0), op.getInputQubit(1)};
  const auto emitCX = [&](size_t control) {
    const bool reverse = !direct[control];
    const auto applyHadamards = [&] {
      for (auto& wire : wires) {
        wire = HOp::create(rewriter, loc, wire).getOutputQubit(0);
      }
    };
    if (reverse) {
      applyHadamards();
      control = 1 - control;
    }
    auto cx = CtrlOp::create(
        rewriter, loc, wires[control], wires[1 - control], [&](Value wire) {
          return XOp::create(rewriter, loc, wire).getOutputQubit(0);
        });
    wires[control] = cx.getOutputControl(0);
    wires[1 - control] = cx.getOutputTarget(0);
    if (reverse) {
      applyHadamards();
    }
  };
  const size_t first = swap && !direct[0] ? 1 : 0;
  emitCX(first);
  if (swap) {
    emitCX(1 - first);
    emitCX(first);
  }
  rewriter.replaceOp(op, wires);
  return success();
}

// Plan the complete gate sequence before replacing an operation.
static LogicalResult
synthesizeExactCliffordT(IRRewriter& rewriter, UnitaryOpInterface op,
                         const CompilerTarget& target,
                         std::optional<ArrayRef<SiteId>> sites,
                         decomposition::SynthesisPhases& phases) {
  enum class CliffordGate : uint8_t { H, T, Tdg, S, Sdg, Z, CX };
  using decomposition::PauliAxis;
  auto sequence = decomposition::getPauliRotations(op.getOperation());
  std::optional<double> angle;
  SmallVector<decomposition::PauliRotation, 3> rotations;
  double phaseScale = 0.;
  if (sequence) {
    angle = mqt::valueToConstantDouble(sequence->angle);
    rotations = sequence->rotations;
    phaseScale = sequence->globalPhaseScale;
  } else {
    auto body = op;
    auto controlled = dyn_cast<CtrlOp>(op.getOperation());
    if (controlled) {
      if (controlled.getNumControls() != 1 || controlled.getNumTargets() != 1) {
        return failure();
      }
      body = mqt::getSoleBodyUnitary<UnitaryOpInterface>(*controlled.getBody());
      if (!body) {
        return failure();
      }
    }
    using Fixed = std::optional<std::pair<PauliAxis, double>>;
    const auto fixed =
        TypeSwitch<Operation*, Fixed>(body.getOperation())
            .Case(
                [](XOp) -> Fixed { return {{PauliAxis::X, std::numbers::pi}}; })
            .Case(
                [](YOp) -> Fixed { return {{PauliAxis::Y, std::numbers::pi}}; })
            .Case(
                [](ZOp) -> Fixed { return {{PauliAxis::Z, std::numbers::pi}}; })
            .Case([](SXOp) -> Fixed {
              return {{PauliAxis::X, std::numbers::pi / 2.}};
            })
            .Case([](SXdgOp) -> Fixed {
              return {{PauliAxis::X, -std::numbers::pi / 2.}};
            })
            .Case([](SOp) -> Fixed {
              return {{PauliAxis::Z, std::numbers::pi / 2.}};
            })
            .Case([](SdgOp) -> Fixed {
              return {{PauliAxis::Z, -std::numbers::pi / 2.}};
            })
            .Case([](TOp) -> Fixed {
              return {{PauliAxis::Z, std::numbers::pi / 4.}};
            })
            .Case([](TdgOp) -> Fixed {
              return {{PauliAxis::Z, -std::numbers::pi / 4.}};
            })
            .Default([](Operation*) -> Fixed { return std::nullopt; });
    if (!fixed) {
      return failure();
    }
    angle = fixed->second;
    rotations.push_back({.axes = {fixed->first, PauliAxis::I}});
    phaseScale = 0.5;
    if (controlled) {
      rotations = {
          {.axes = {PauliAxis::I, fixed->first}, .angleScale = 0.5},
          {.axes = {PauliAxis::Z, fixed->first}, .angleScale = -0.5},
          {.axes = {PauliAxis::Z, PauliAxis::I}, .angleScale = 0.5},
      };
      phaseScale = 0.25;
    }
  }
  if (!angle || !std::isfinite(*angle)) {
    return failure();
  }
  // Preserve the SU(2) sign without dividing large angles by an approximate pi.
  *angle = 2. * std::atan2(std::sin(*angle / 2.), std::cos(*angle / 2.));
  constexpr std::array<StringLiteral, 7> names{
      "h", "t", "tdg", "s", "sdg", "z", "x",
  };
  SmallVector<std::pair<CliffordGate, size_t>, 16> plan;
  const auto supports = [&](CliffordGate gate, size_t wire) {
    SmallVector<SiteId, 2> ordered;
    if (sites) {
      ordered.push_back((*sites)[wire]);
      if (gate == CliffordGate::CX) {
        ordered.push_back((*sites)[1 - wire]);
      }
    }
    const bool cx = gate == CliffordGate::CX;
    return target
               .findOperation(names[static_cast<size_t>(gate)], cx ? 2 : 1, {},
                              knownSites(ordered), cx ? 1 : 0)
               .capability != nullptr;
  };
  const auto single = [&](CliffordGate gate, size_t wire) {
    if (!supports(gate, wire)) {
      return false;
    }
    plan.emplace_back(gate, wire);
    return true;
  };
  const auto phase = [&](int power, size_t wire) {
    power = (power % 8 + 8) % 8;
    if (power == 0) {
      return true;
    }
    constexpr std::array steps{1, 7, 2, 6, 4};
    constexpr std::array gates{
        CliffordGate::T,   CliffordGate::Tdg, CliffordGate::S,
        CliffordGate::Sdg, CliffordGate::Z,
    };
    std::array<bool, 5> available{};
    for (size_t i = 0; i < gates.size(); ++i) {
      available[i] = supports(gates[i], wire);
    }
    std::array<int, 8> previous;
    previous.fill(-1);
    std::array<size_t, 8> via{};
    SmallVector<int, 8> queue{0};
    previous[0] = 0;
    for (size_t i = 0; i < queue.size() && previous[power] < 0; ++i) {
      for (size_t j = 0; j < gates.size(); ++j) {
        const int next = (queue[i] + steps[j]) % 8;
        if (available[j] && previous[next] < 0) {
          previous[next] = queue[i];
          via[next] = j;
          queue.push_back(next);
        }
      }
    }
    if (previous[power] < 0) {
      return false;
    }
    // These gates are powers of T on one wire, so they commute.
    for (int next = power; next != 0; next = previous[next]) {
      plan.emplace_back(gates[via[next]], wire);
    }
    return true;
  };
  const auto cx = [&] {
    if (supports(CliffordGate::CX, 0)) {
      plan.emplace_back(CliffordGate::CX, 0);
      return true;
    }
    if (!supports(CliffordGate::CX, 1) || !single(CliffordGate::H, 0) ||
        !single(CliffordGate::H, 1)) {
      return false;
    }
    plan.emplace_back(CliffordGate::CX, 1);
    plan.emplace_back(CliffordGate::H, 0);
    plan.emplace_back(CliffordGate::H, 1);
    return true;
  };
  const auto frame = [&](PauliAxis axis, size_t wire, bool inverse) {
    if (inverse && axis == PauliAxis::Y && !phase(-2, wire)) {
      return false;
    }
    if ((axis == PauliAxis::X || axis == PauliAxis::Y) &&
        !single(CliffordGate::H, wire)) {
      return false;
    }
    return inverse || axis != PauliAxis::Y || phase(2, wire);
  };
  double globalPhase = *angle * phaseScale;
  for (const auto& rotation : rotations) {
    const double theta = *angle * rotation.angleScale;
    const double ticks = std::round(theta / (std::numbers::pi / 4.));
    if (std::abs(theta - ticks * (std::numbers::pi / 4.)) >
        mqt::PARAMETER_COMPARISON_TOLERANCE) {
      return failure();
    }
    const int power = static_cast<int>(ticks);
    globalPhase -= theta / 2.;
    if (power % 8 == 0) {
      continue;
    }
    const bool entangling =
        rotation.axes[0] != PauliAxis::I && rotation.axes[1] != PauliAxis::I;
    const size_t wire = rotation.axes[0] == PauliAxis::I || entangling ? 1 : 0;
    for (size_t i = 0; i < op.getNumQubits(); ++i) {
      if (!frame(rotation.axes[i], i, true)) {
        return failure();
      }
    }
    if ((entangling && !cx()) || !phase(power, wire) || (entangling && !cx())) {
      return failure();
    }
    for (size_t i = 0; i < op.getNumQubits(); ++i) {
      if (!frame(rotation.axes[i], i, false)) {
        return failure();
      }
    }
  }
  rewriter.setInsertionPoint(op);
  SmallVector<Value, 2> wires(op.getInputQubits());
  auto loc = op->getLoc();
  for (const auto [gate, wire] : plan) {
    switch (gate) {
    case CliffordGate::H:
      wires[wire] = HOp::create(rewriter, loc, wires[wire]).getOutputQubit(0);
      break;
    case CliffordGate::T:
      wires[wire] = TOp::create(rewriter, loc, wires[wire]).getOutputQubit(0);
      break;
    case CliffordGate::Tdg:
      wires[wire] = TdgOp::create(rewriter, loc, wires[wire]).getOutputQubit(0);
      break;
    case CliffordGate::S:
      wires[wire] = SOp::create(rewriter, loc, wires[wire]).getOutputQubit(0);
      break;
    case CliffordGate::Sdg:
      wires[wire] = SdgOp::create(rewriter, loc, wires[wire]).getOutputQubit(0);
      break;
    case CliffordGate::Z:
      wires[wire] = ZOp::create(rewriter, loc, wires[wire]).getOutputQubit(0);
      break;
    case CliffordGate::CX: {
      auto controlled = CtrlOp::create(
          rewriter, loc, wires[wire], wires[1 - wire], [&](Value value) {
            return XOp::create(rewriter, loc, value).getOutputQubit(0);
          });
      wires[wire] = controlled.getOutputControl(0);
      wires[1 - wire] = controlled.getOutputTarget(0);
      break;
    }
    }
  }
  decomposition::emitGPhaseIfNeeded(rewriter, loc, globalPhase, &phases);
  rewriter.replaceOp(op, wires);
  return success();
}

static LogicalResult synthesizeTargetOperation(
    IRRewriter& rewriter, UnitaryOpInterface op, const CompilerTarget& target,
    std::optional<CompilerTarget::SynthesisBasis> basis,
    std::optional<ArrayRef<SiteId>> sites, NativeCostAnalysis& analysis,
    bool canEmitRuntimeBranches, decomposition::SynthesisPhases& phases) {
  Operation* const operation = op.getOperation();
  if (const auto reverse = analysis.nativeOrientation(op, target, sites)) {
    if (*reverse) {
      reorderTwoQubitOperation(rewriter, op);
    }
    return success();
  }
  if (auto u2 = nativeControlledU2(operation, target, sites)) {
    rewriter.setInsertionPoint(u2);
    rewriter.replaceOpWithNewOp<UOp>(u2, u2.getQubitIn(), std::numbers::pi / 2.,
                                     u2.getPhi(), u2.getLambda());
    return success();
  }
  const auto unsupported = [&](StringRef reason) -> LogicalResult {
    return operation->emitError()
           << "target-native synthesis cannot lower operation '"
           << operation->getName() << "': " << reason;
  };
  if (!basis) {
    if (op.isTwoQubit() &&
        succeeded(lowerDiscreteRoutingOperation(rewriter, op, target, sites))) {
      return success();
    }
    if (succeeded(
            synthesizeExactCliffordT(rewriter, op, target, sites, phases))) {
      return success();
    }
    return unsupported("the target has no usable synthesis basis");
  }
  rewriter.setInsertionPoint(operation);
  if (op.isSingleQubit()) {
    Matrix2x2 matrix;
    if (!op.getUnitaryMatrix2x2(matrix)) {
      if (!decomposition::canSynthesizeParameterizedUnitary1Q(operation)) {
        return unsupported(
            "its unitary matrix is not available at compile time");
      }
      decomposition::synthesizeParameterizedUnitary1Q(rewriter, operation,
                                                      *basis);
      return success();
    }
    const auto synthesized = decomposition::synthesizeUnitary1QEuler(
        rewriter, operation->getLoc(), op.getInputQubit(0), matrix,
        /*runSize=*/1, /*hasNonBasisGate=*/true, *basis);
    if (!synthesized) {
      llvm::reportFatalInternalError(
          "target single-qubit basis failed to synthesize a unitary matrix");
    }
    decomposition::emitGPhaseIfNeeded(rewriter, operation->getLoc(),
                                      synthesized->globalPhase, &phases);
    rewriter.replaceOp(operation, synthesized->qubit);
    return success();
  }

  if (!basis->entangler) {
    return unsupported("the target has no usable two-qubit entangler");
  }
  if (const auto sequence = decomposition::getPauliRotations(operation)) {
    const auto counts = decomposition::countPauliRotations(*sequence);
    if (const auto choice =
            counts ? analysis.select(*counts, target, sites) : std::nullopt) {
      basis->entangler = choice->entangler;
      rewriter.replaceOp(operation,
                         decomposition::emitPauliRotations(
                             rewriter, operation, *sequence, *basis,
                             choice->reverse, canEmitRuntimeBranches));
      return success();
    }
  }
  Matrix4x4 matrix;
  if (!assignTwoQubitOpMatrix(op, matrix)) {
    return unsupported("its unitary matrix is not available at compile time");
  }
  const auto selected = analysis.decompose(matrix, target, sites);
  if (!selected) {
    return unsupported("its unitary matrix could not be numerically decomposed "
                       "in a supported placement");
  }
  basis->entangler = selected->selection.entangler;
  const bool reverseEntangler = selected->selection.reverse;
  Value input0 = op.getInputQubit(0);
  Value input1 = op.getInputQubit(1);
  if (reverseEntangler) {
    std::swap(input0, input1);
  }
  const auto synthesized = emitUnitary2QWeyl(
      rewriter, operation->getLoc(), input0, input1, *selected->native, *basis);
  decomposition::emitGPhaseIfNeeded(rewriter, operation->getLoc(),
                                    synthesized.globalPhase, &phases);
  if (reverseEntangler) {
    rewriter.replaceOp(operation,
                       ValueRange{synthesized.qubit1, synthesized.qubit0});
  } else {
    rewriter.replaceOp(operation,
                       ValueRange{synthesized.qubit0, synthesized.qubit1});
  }
  return success();
}

/// Compare with individual native lowering, stopping once fusion wins.
static bool reducesNativeCost(const FusableTwoQubitRun& run, size_t fusedCost,
                              const CompilerTarget& target,
                              const SiteMap* sites,
                              NativeCostAnalysis& analysis) {
  size_t cost = 0;
  for (Operation* operation : run.ops) {
    auto unitary = cast<UnitaryOpInterface>(operation);
    if (!unitary.isTwoQubit()) {
      continue;
    }
    auto siteValues = getOperationSites(unitary.getInputQubits(), sites);
    const auto operationSites = knownSites(siteValues);
    const auto individual =
        analysis.operationCost(unitary, target, operationSites);
    if (!individual) {
      return false;
    }
    cost += *individual;
    if (cost > fusedCost) {
      return true;
    }
  }
  return false;
}

/// Fuses a constant run only when resynthesis reduces its two-qubit cost.
///
/// Without a target, the original operation count is a conservative bound.
static bool fuseTwoQubitGateRun(IRRewriter& rewriter, UnitaryOpInterface head,
                                const Matrix4x4& headMatrix,
                                CompilerTarget::SynthesisBasis basis,
                                const CompilerTarget* target,
                                const SiteMap* sites,
                                NativeCostAnalysis& analysis, bool shrinkOnly) {
  auto run = scanFusableTwoQubitRun(head, headMatrix);
  if (run.ops.size() < 2) {
    return false;
  }
  std::optional<size_t> acceptedCost;
  const auto improves = [&](size_t count) {
    if (acceptedCost == count) {
      return true;
    }
    if ((shrinkOnly && count >= run.numTwoQ) ||
        (target != nullptr
             ? !reducesNativeCost(run, count, *target, sites, analysis)
             : count >= run.numTwoQ)) {
      return false;
    }
    acceptedCost = count;
    return true;
  };
  bool reverseEntangler = false;
  const decomposition::TwoQubitNativeDecomposition* native = nullptr;
  if (target != nullptr) {
    const auto placement = getOperationSites(head.getInputQubits(), sites);
    const auto selected = analysis.decompose(run.composed, *target,
                                             knownSites(placement), improves);
    if (!selected) {
      return false;
    }
    basis.entangler = selected->selection.entangler;
    reverseEntangler = selected->selection.reverse;
    native = selected->native;
  } else {
    const auto& cached =
        analysis.decompose(run.composed, *basis.entangler, improves);
    native = cached ? &*cached : nullptr;
  }
  if (native == nullptr || !improves(native->numBasisUses)) {
    return false;
  }

  Value input0 = head.getInputQubit(0);
  Value input1 = head.getInputQubit(1);
  if (reverseEntangler) {
    std::swap(input0, input1);
  }
  rewriter.setInsertionPoint(head);
  const auto synthesized = emitUnitary2QWeyl(rewriter, head.getLoc(), input0,
                                             input1, *native, basis);
  decomposition::emitGPhaseIfNeeded(rewriter, head.getLoc(),
                                    synthesized.globalPhase);
  rewriter.replaceAllUsesWith(run.tailA, reverseEntangler ? synthesized.qubit1
                                                          : synthesized.qubit0);
  rewriter.replaceAllUsesWith(run.tailB, reverseEntangler ? synthesized.qubit0
                                                          : synthesized.qubit1);
  eraseFusableRun(rewriter, run);
  return true;
}

/// Compose native runs from their candidate operations.
static LogicalResult
composeNativeSingleQubitRuns(ModuleOp moduleOp,
                             const FrozenRewritePatternSet& patterns,
                             GreedyRewriteConfig config) {
  SmallVector<Operation*> worklist;
  const auto collect = [&](Operation* op) {
    auto gate = dyn_cast<UnitaryOpInterface>(op);
    if (gate && gate.isSingleQubit()) {
      auto next =
          dyn_cast<UnitaryOpInterface>(*gate.getOutputQubit(0).user_begin());
      if (next && next.isSingleQubit()) {
        worklist.push_back(op);
      }
    } else if (isOpTriviallyDead(op)) {
      // Seed dead operations with no gate rewrite to put them on the worklist.
      worklist.push_back(op);
    }
  };
  auto& region = moduleOp.getBodyRegion();
  // Visit each block in reverse so the LIFO worklist starts at run heads.
  region.walk<WalkOrder::PostOrder, ReverseIterator>(collect);
  return applyOpPatternsGreedily(worklist, patterns, config.setScope(&region));
}

/// Returns whether two-qubit fusion changed the IR.
static FailureOr<bool>
fuseGateRuns(IRRewriter& rewriter, ModuleOp moduleOp,
             const CompilerTarget::SynthesisBasis& basis,
             NativeCostAnalysis& analysis,
             const CompilerTarget* target = nullptr,
             const SiteMap* sites = nullptr, bool shrinkOnly = false,
             decomposition::SingleQubitRunFusion* oneQubitFusion = nullptr) {
  bool twoQubitChanged = false;
  // A run's successors have already been visited when its head erases them.
  const auto result = moduleOp->walk<WalkOrder::PostOrder, ReverseIterator>(
      [&](Operation* operation) {
        auto unitary = dyn_cast<UnitaryOpInterface>(operation);
        if (oneQubitFusion != nullptr && unitary && unitary.isSingleQubit()) {
          return failed(oneQubitFusion->apply(operation))
                     ? WalkResult::interrupt()
                     : WalkResult::advance();
        }
        if (!basis.entangler) {
          return WalkResult::advance();
        }
        const auto matrix = twoQubitRunMemberMatrix(unitary);
        if (matrix && !feedsFromSameTwoQubitRun(unitary)) {
          twoQubitChanged |=
              fuseTwoQubitGateRun(rewriter, unitary, *matrix, basis, target,
                                  sites, analysis, shrinkOnly);
        }
        return WalkResult::advance();
      });
  if (result.wasInterrupted()) {
    return failure();
  }
  return twoQubitChanged;
}

/// With only wire operations left, angle literals are the sole CSE candidates.
/// Delegate classical expressions and control flow to MLIR.
static bool cleanupWireLiterals(Operation& topLevel, IRRewriter& rewriter) {
  auto function = dyn_cast<func::FuncOp>(topLevel);
  if (!function || !function.getBody().hasOneBlock()) {
    return false;
  }
  auto* block = &function.front();
  DenseMap<Attribute, arith::ConstantOp> literals;
  const auto result = block->walk([&](Operation* op) {
    if (auto literal = dyn_cast<arith::ConstantOp>(op)) {
      if (literal->getBlock() != block ||
          !literal->getDiscardableAttrs().empty()) {
        return WalkResult::interrupt();
      }
      if (literal->use_empty()) {
        rewriter.eraseOp(literal);
      } else {
        const auto [it, inserted] =
            literals.try_emplace(literal.getValue(), literal);
        if (!inserted) {
          auto previous = it->second;
          if (isa<UnknownLoc>(previous.getLoc())) {
            previous->setLoc(literal.getLoc());
          }
          rewriter.replaceOp(literal, previous.getResult());
        }
      }
    } else if (!isa<UnitaryOpInterface, StaticOp, AllocOp, SinkOp, MeasureOp,
                    ResetOp, DelayOp, YieldOp, func::ReturnOp>(op)) {
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  return !result.wasInterrupted();
}

namespace {

struct FuseTwoQubitGatesPass final
    : impl::FuseTwoQubitGatesBase<FuseTwoQubitGatesPass> {
  using Base::Base;

  FuseTwoQubitGatesPass() = default;
  explicit FuseTwoQubitGatesPass(const CompilerTarget& target)
      : target_(target) {}

protected:
  void runOnOperation() override {
    ModuleOp moduleOp = getOperation();
    const auto* target = target_ ? &*target_ : nullptr;
    if (useTarget) {
      const auto& environment = getAnalysis<TargetEnvironmentAnalysis>();
      if (!environment) {
        moduleOp.emitError()
            << "expected a valid mqt.target_env: " << environment.error();
        signalPassFailure();
        return;
      }
      target = &environment.environment().target();
    }
    const std::optional defaultBasis{CompilerTarget::SynthesisBasis{
        .singleQubit = CompilerTarget::SingleQubitBasis::U,
        .entangler =
            CompilerTarget::Entangler{.gate = CompilerTarget::GateKind::CZ},
    }};
    const auto& basis =
        target != nullptr ? target->synthesisBasis() : defaultBasis;
    if (!basis || !basis->entangler) {
      return;
    }
    IRRewriter rewriter(&getContext());
    decomposition::mergeDiagonalRotations(rewriter, moduleOp);
    NativeCostAnalysis analysis(compilationSeed(moduleOp, 2023));
    const auto changed = fuseGateRuns(rewriter, moduleOp, *basis, analysis,
                                      target, nullptr, true);
    if (failed(changed) ||
        (*changed && failed(mlir::mqt::normalizeGlobalPhases(moduleOp)))) {
      signalPassFailure();
    }
  }

private:
  std::optional<CompilerTarget> target_;
};

/// Track generated wire sites during fusion. Standalone synthesis interns its
/// newly emitted constants while preserving untouched input operations.
class SynthesisListener final : public RewriterBase::Listener {
public:
  SynthesisListener(SiteMap& sites, bool standalone)
      : sites_(sites), standalone_(standalone) {}

  void notifyOperationInserted(Operation* operation,
                               OpBuilder::InsertPoint previous) override {
    if (previous.isSet()) {
      return;
    }
    if (!sites_.empty()) {
      if (auto gate = dyn_cast<UnitaryOpInterface>(operation)) {
        for (auto [input, output] :
             llvm::zip_equal(gate.getInputQubits(), gate.getOutputQubits())) {
          if (auto found = sites_.find(input); found != sites_.end()) {
            const auto site = found->second;
            sites_.insert_or_assign(output, site);
          }
        }
      }
    }
    if (standalone_ && isa<arith::ConstantOp>(operation)) {
      generated_.insert(operation);
    }
  }

  void notifyOperationErased(Operation* operation) override {
    if (standalone_) {
      generated_.erase(operation);
    }
  }

  void foldLiterals(ModuleOp moduleOp) const {
    if (standalone_ && generated_.empty()) {
      return;
    }
    OperationFolder folder(moduleOp.getContext());
    moduleOp.walk([&](arith::ConstantOp literal) {
      // Share branch-local angles in their enclosing materialization scope.
      if (standalone_ ? generated_.contains(literal)
                      : !isa<func::FuncOp>(literal->getParentOp()) &&
                            literal->getDiscardableAttrs().empty()) {
        folder.insertKnownConstant(literal, literal.getValue());
      }
    });
  }

private:
  SiteMap& sites_;
  bool standalone_;
  DenseSet<Operation*> generated_;
};

struct ComposePauliRotations final
    : OpInterfaceRewritePattern<UnitaryOpInterface> {
  ComposePauliRotations(MLIRContext* context,
                        const CompilerTarget::SynthesisBasis& basis,
                        const CompilerTarget& target,
                        NativeCostAnalysis& analysis, const SiteMap* sites)
      : OpInterfaceRewritePattern(context), basis(basis), target(target),
        analysis(analysis), sites(sites) {}

  CompilerTarget::SynthesisBasis basis;
  const CompilerTarget& target;
  NativeCostAnalysis& analysis;
  const SiteMap* sites;

  LogicalResult matchAndRewrite(UnitaryOpInterface op,
                                PatternRewriter& rewriter) const override {
    if (!op.isTwoQubit() || !isWalkableUnitaryShell(op.getOperation())) {
      return failure();
    }
    auto placement = getOperationSites(op.getInputQubits(), sites);
    const auto operationSites = knownSites(placement);
    return decomposition::fusePauliRotationRun(rewriter, op, basis, target,
                                               operationSites, analysis);
  }
};

struct TargetNativeSynthesisPass final
    : impl::TargetNativeSynthesisBase<TargetNativeSynthesisPass> {
  using TargetNativeSynthesisBase::TargetNativeSynthesisBase;

  explicit TargetNativeSynthesisPass(bool cleanup) : cleanup_(cleanup) {}

protected:
  void runOnOperation() override {
    ModuleOp moduleOp = getOperation();
    const auto& environment = getAnalysis<TargetEnvironmentAnalysis>();
    if (!environment) {
      moduleOp.emitError()
          << "target-native synthesis requires a valid mqt.target_env: "
          << environment.error();
      signalPassFailure();
      return;
    }
    const CompilerTarget& target = environment.environment().target();
    const bool dropGlobalPhases = environment.environment().dropsGlobalPhases();
    const auto& targetBasis = target.synthesisBasis();
    auto emissionBasis = targetBasis;
    const bool equatorial =
        targetBasis &&
        targetBasis->singleQubit == CompilerTarget::SingleQubitBasis::R;
    if (equatorial) {
      // Keep local factors compact until their Z frames can be propagated.
      emissionBasis->singleQubit = CompilerTarget::SingleQubitBasis::ZYZ;
    }
    // Preserve native operations outside the explicit composition patterns.
    // Gate composition does not change control flow; avoid repeated CFG
    // cleanup.
    const auto compositionConfig =
        GreedyRewriteConfig{}
            .setUseTopDownTraversal()
            .setRegionSimplificationLevel(GreedySimplifyRegionLevel::Disabled)
            .enableFolding(false)
            .enableConstantCSE(false);
    if (failed(prepareGlobalPhases(moduleOp, dropGlobalPhases))) {
      signalPassFailure();
      return;
    }
    const bool indexed = environment.environment().supportsIndexedQubits();
    const auto& payload = environment.environment().payloadSpecification();
    const auto& format = payload.format();
    const bool supportsFloatBranches =
        (format.id == mqt::QIR_FORMAT_ID &&
         format.profile == mqt::QIR_ADAPTIVE_PROFILE) ||
        (format.id == mqt::OPENQASM_FORMAT_ID && payload.versionRange() &&
         payload.versionRange()->withinMajor(3));
    const bool canEmitRuntimeBranches =
        supportsFloatBranches &&
        llvm::any_of(payload.capabilities(), [](const auto& capability) {
          return capability.id == ProgramCapability::FORWARD_BRANCHING &&
                 capability.value == 0 && capability.constraints.empty();
        });
    const bool checkTopology =
        !indexed && target.connectivityKind() ==
                        CompilerTarget::Connectivity::Kind::Explicit;
    const auto topology = [&](Operation* op, ArrayRef<SiteId> placement) {
      return checkTopology ? verifyTopology(op, placement, target) : success();
    };
    auto sites = target.hasDeviceConstraints()
                     ? collectStaticSites(moduleOp, indexed, topology)
                     : FailureOr<SiteMap>(SiteMap{});
    if (failed(sites)) {
      signalPassFailure();
      return;
    }

    SynthesisListener listener(*sites, !cleanup_);
    IRRewriter rewriter(&getContext(), &listener);
    NativeCostAnalysis analysis(compilationSeed(moduleOp, seed));
    if (targetBasis) {
      RewritePatternSet patterns(&getContext());
      decomposition::populateRotationCompositionPatterns(patterns);
      if (targetBasis->entangler) {
        patterns.add<ComposePauliRotations>(&getContext(), *emissionBasis,
                                            target, analysis, &*sites);
      }
      auto config = compositionConfig;
      if (failed(applyPatternsGreedily(moduleOp, std::move(patterns),
                                       config.setListener(&listener)))) {
        signalPassFailure();
        return;
      }
      decomposition::SingleQubitRunFusion fusion(
          *targetBasis, &target, GreedyRewriteConfig{}.setListener(&listener));
      if (failed(fuseGateRuns(rewriter, moduleOp, *emissionBasis, analysis,
                              &target, &*sites, false,
                              equatorial ? nullptr : &fusion))) {
        signalPassFailure();
        return;
      }
    }
    if (targetBasis &&
        failed(prepareGlobalPhases(moduleOp, dropGlobalPhases, &rewriter))) {
      signalPassFailure();
      return;
    }
    decomposition::SynthesisPhases phases(
        dropGlobalPhases ? mqt::getEntryPoint(moduleOp) : nullptr);
    auto* emissionListener = cleanup_ ? nullptr : &listener;
    rewriter.setListener(emissionListener);
    // Rewrite users before producers so each unvisited operation retains its
    // original operands and their collected sites. Orientation rebuilds
    // placement after emission, including new block arguments.
    const auto result = moduleOp->walk<WalkOrder::PreOrder, ReverseIterator>(
        [&, inputSites =
                std::exchange(*sites, SiteMap{})](UnitaryOpInterface unitary) {
          if (isa<BarrierOp, GPhaseOp>(unitary.getOperation()) ||
              (!unitary.isSingleQubit() && !unitary.isTwoQubit()) ||
              (equatorial && unitary.isSingleQubit())) {
            return WalkResult::skip();
          }
          auto operationSites =
              getOperationSites(unitary.getInputQubits(), &inputSites);
          const auto synthesized = synthesizeTargetOperation(
              rewriter, unitary, target, emissionBasis,
              knownSites(operationSites), analysis, canEmitRuntimeBranches,
              phases);
          return failed(synthesized) ? WalkResult::interrupt()
                                     : WalkResult::skip();
        });
    if (result.wasInterrupted()) {
      signalPassFailure();
      return;
    }
    if (llvm::any_of(target.operations(), [](const auto& operation) {
          return llvm::any_of(operation.siteTuples(), [](const auto& tuple) {
            return tuple.sites().size() == 2;
          });
        })) {
      const auto orient =
          [&](Operation* operation,
              MutableArrayRef<SiteId> placement) -> LogicalResult {
        if (placement.size() != 2 || isa<BarrierOp>(operation)) {
          return success();
        }
        auto gate = cast<UnitaryOpInterface>(operation);
        const auto reverse = NativeCostAnalysis::nativeOrientation(
            gate, target, knownSites(placement));
        if (!reverse) {
          return gate.emitError(
              "generated operation has no supported native locus");
        }
        if (*reverse) {
          reorderTwoQubitOperation(rewriter, gate);
          std::swap(placement[0], placement[1]);
        }
        return success();
      };
      // Synthesis can introduce branches with new placed block arguments.
      if (failed(collectStaticSites(moduleOp, indexed, orient))) {
        signalPassFailure();
        return;
      }
    }
    // Local composition and frame propagation use the selected basis directly.
    if (targetBasis && !equatorial) {
      RewritePatternSet patterns(&getContext());
      decomposition::populateRotationCompositionPatterns(patterns, &target);
      decomposition::populateFuseSingleQubitUnitaryRunsPatterns(
          patterns, *targetBasis, &target, &phases);
      auto config = compositionConfig;
      if (failed(composeNativeSingleQubitRuns(
              moduleOp, std::move(patterns),
              config.setListener(emissionListener)))) {
        signalPassFailure();
        return;
      }
    }
    phases.flush(rewriter);
    // Propagate frames after local fusion: resynthesizing the shifted runs
    // can trade virtual Z gates for additional physical rotations.
    if (targetBasis) {
      if (failed(decomposition::propagateZFrames(rewriter, moduleOp, target))) {
        signalPassFailure();
        return;
      }
    }
    if (failed(prepareGlobalPhases(moduleOp, dropGlobalPhases, &rewriter))) {
      signalPassFailure();
      return;
    }
    if (cleanup_ && llvm::all_of(moduleOp.getOps(), [&](Operation& op) {
          return cleanupWireLiterals(op, rewriter);
        })) {
      return;
    }
    listener.foldLiterals(moduleOp);
    if (cleanup_) {
      DominanceInfo dominance;
      eliminateCommonSubExpressions(rewriter, dominance, moduleOp);
    }
  }

private:
  bool cleanup_ = false;
};

struct VerifyTargetConformancePass final
    : impl::VerifyTargetConformanceBase<VerifyTargetConformancePass> {

protected:
  void runOnOperation() override {
    ModuleOp moduleOp = getOperation();
    const auto& environment = getAnalysis<TargetEnvironmentAnalysis>();
    if (!environment) {
      moduleOp.emitError()
          << "target conformance requires a valid mqt.target_env: "
          << environment.error();
      signalPassFailure();
      return;
    }
    const CompilerTarget& target = environment.environment().target();
    const bool indexed = environment.environment().supportsIndexedQubits();
    const bool checkTopology =
        !indexed && target.connectivityKind() ==
                        CompilerTarget::Connectivity::Kind::Explicit;
    const auto verify = [&](Operation* operation,
                            ArrayRef<SiteId> placement) -> LogicalResult {
      if (auto staticOp = dyn_cast<StaticOp>(operation)) {
        const auto site = static_cast<SiteId>(staticOp.getIndex());
        return target.vertexForSite(site)
                   ? success()
                   : staticOp.emitError()
                         << "target does not contain static site " << site;
      }
      auto gate = dyn_cast<UnitaryOpInterface>(operation);
      if (!gate && !isa<DelayOp, MeasureOp, ResetOp>(operation)) {
        return success();
      }
      if (const auto sites = knownSites(placement);
          sites ? target.supports(operation, *sites)
                : target.supports(operation)) {
        return success();
      }
      if (checkTopology &&
          failed(verifyTopology(operation, placement, target))) {
        return failure();
      }
      const auto arity = gate ? gate.getNumQubits() : 1;
      const auto parameterCount =
          gate ? gate.getNumParams() : size_t{isa<DelayOp>(operation)};
      return operation->emitError()
             << "target does not support operation '" << operation->getName()
             << "' with arity " << arity << " and " << parameterCount
             << " parameter(s)";
    };
    if (target.hasDeviceConstraints()
            ? failed(collectStaticSites(moduleOp, indexed, verify))
            : moduleOp
                  .walk<WalkOrder::PreOrder>([&](Operation* operation) {
                    if (failed(verify(operation, {}))) {
                      return WalkResult::interrupt();
                    }
                    return isa<UnitaryOpInterface>(operation)
                               ? WalkResult::skip()
                               : WalkResult::advance();
                  })
                  .wasInterrupted()) {
      signalPassFailure();
    }
  }
};

} // namespace

std::unique_ptr<Pass> createFuseTwoQubitGates(const CompilerTarget& target) {
  return std::make_unique<FuseTwoQubitGatesPass>(target);
}

void populateTargetNativeSynthesisPipeline(OpPassManager& pm) {
  pm.addPass(createCanonicalizerPass());
  // Reuse unchanged classical reads before native synthesis splits their uses.
  pm.addPass(createCSEPass());
  pm.addPass(std::make_unique<TargetNativeSynthesisPass>(true));
  pm.addPass(createVerifyTargetConformance());
}

} // namespace mlir::qco
