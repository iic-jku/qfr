/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Dialect/QCO/Transforms/Mapping/Mapping.h"

#include "mqt/Compiler/Target.h"
#include "mqt/Compiler/TargetEnvironment.h"
#include "mqt/Dialect/CBit/IR/CBitDialect.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/MQT/IR/QubitLayout.h"
#include "mqt/Dialect/QCO/IR/QCODialect.h"
#include "mqt/Dialect/QCO/IR/QCOInterfaces.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/QCOUtils.h"
#include "mqt/Dialect/QCO/Transforms/Mapping/Placement.h"
#include "mqt/Dialect/QCO/Transforms/NativeSynthesis/NativeCost.h"
#include "mqt/Dialect/QCO/Transforms/Passes.h"
#include "mqt/Dialect/QCO/Utils/Drivers.h"
#include "mqt/Dialect/QCO/Utils/FunctionUtils.h"
#include "mqt/Dialect/QCO/Utils/Graph.h"
#include "mqt/Dialect/QCO/Utils/Layout.h"
#include "mqt/Dialect/QCO/Utils/LinearityUtils.h"
#include "mqt/Dialect/QCO/Utils/Sorting.h"
#include "mqt/Dialect/QCO/Utils/WireIterator.h"
#include "mqt/Dialect/QTensor/IR/QTensorDialect.h"
#include "mqt/Dialect/QTensor/IR/QTensorOps.h"
#include "mqt/Support/RandomSeed.h"

#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Region.h"
#include "mlir/IR/Threading.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/WalkResult.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/Hashing.h"
#include "llvm/ADT/PriorityQueue.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallBitVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <iterator>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <ranges>
#include <tuple>
#include <utility>
#include <vector>

#define DEBUG_TYPE "mapping-pass"

namespace mlir::qco {

using namespace mlir::qtensor;

#define GEN_PASS_DEF_PLACEMENTPASS
#define GEN_PASS_DEF_MAPPINGPASS
#define GEN_PASS_DEF_PLACEMENTPASS
#include "mqt/Dialect/QCO/Transforms/Passes.h.inc"

namespace {

using Wires = SmallVector<WireIterator>;

/// Widen this alias when targets need more than 65,535 sites.
using QubitIndex = uint16_t;
using QubitIndexPair = std::pair<QubitIndex, QubitIndex>;

struct TensorAllocation {
  qtensor::AllocOp allocation;
  SmallVector<Operation*> operations;
};

struct Computation {
  Wires wires;
  SmallVector<AllocOp> scalarAllocations;
  SmallVector<TensorAllocation> tensorAllocations;
};

/// Consume source labels while the existing placement loop replaces roots.
class LayoutRecorder {
public:
  LayoutRecorder(func::FuncOp func, const CompilerTarget& target)
      : module_(func->getParentOfType<ModuleOp>()) {
    auto count =
        module_->getAttrOfType<IntegerAttr>(mqt::kSourceQubitCountAttr);
    if (!count) {
      return;
    }
    layout_.emplace();
    layout_->initial.assign(target.numSites(), -1);
    layout_->inputCount = count.getInt();
    layout_->sites.emplace(target.siteIds().begin(), target.siteIds().end());
    valid_ = count.getInt() >= 0 &&
             std::cmp_less_equal(count.getInt(), target.numSites());
  }

  void record(Operation* root, std::optional<int64_t> slot, size_t vertex) {
    if (!layout_ || !valid_) {
      return;
    }
    auto indices =
        root->getAttrOfType<DenseI64ArrayAttr>(mqt::kSourceQubitIndicesAttr);
    if (!indices || !slot || *slot < 0 || *slot >= indices.size() ||
        vertex >= layout_->initial.size()) {
      valid_ = false;
      return;
    }
    const auto source = indices[*slot];
    if (source < 0 || source >= layout_->inputCount ||
        layout_->initial[source] != -1) {
      valid_ = false;
      return;
    }
    layout_->initial[source] = static_cast<int64_t>(vertex);
  }

  LogicalResult finish() {
    module_->removeAttr(mqt::kSourceQubitCountAttr);
    if (!valid_) {
      return module_.emitError(
          "input qubit identity was lost during placement");
    }
    if (!layout_) {
      return success();
    }
    llvm::SmallBitVector used(layout_->initial.size());
    for (const auto vertex : layout_->initial) {
      if (vertex >= 0) {
        if (used[vertex]) {
          return module_.emitError("input qubits share a physical site");
        }
        used[vertex] = true;
      }
    }
    size_t next = 0;
    for (auto& vertex : layout_->initial) {
      if (vertex < 0) {
        while (used[next]) {
          ++next;
        }
        vertex = static_cast<int64_t>(next);
        used[next] = true;
      }
    }
    // Source wires now have sites. Compose the circuit-wire layout, whose
    // positions are those wires, including permutations of elided SWAPs.
    auto circuit = mqt::getCircuitLayout(module_, layout_->inputCount);
    if (failed(circuit)) {
      return failure();
    }
    const auto sites = layout_->initial;
    for (auto [program, wire] : llvm::enumerate(circuit->initial)) {
      layout_->initial[program] = sites[wire];
    }
    layout_->inputCount = circuit->inputCount;
    if (circuit->routing) {
      auto& routing = layout_->routing.emplace(sites.size());
      std::iota(routing.begin(), routing.end(), int64_t{0});
      for (auto [wire, destination] : llvm::enumerate(*circuit->routing)) {
        routing[sites[wire]] = sites[destination];
      }
    }
    module_->setAttr(mqt::kLayoutAttr, layout_->toAttr(module_.getContext()));
    return success();
  }

private:
  ModuleOp module_;
  std::optional<mqt::QubitLayout> layout_;
  bool valid_ = true;
};

} // namespace

/// Check the structural input contract before traversing qubit wires.
static LogicalResult validateRoutingOperations(func::FuncOp func) {
  if (!llvm::hasSingleElement(func.getBody())) {
    return func.emitError("mapping requires a single-block entry function");
  }

  const auto result =
      func.walk([](Operation* op) {
        if (isa<CallOpInterface>(op) &&
            (llvm::any_of(op->getOperandTypes(), isLinearQubitType) ||
             llvm::any_of(op->getResultTypes(), isLinearQubitType))) {
          op->emitError("inline calls that carry qubits before mapping");
          return WalkResult::interrupt();
        }

        if (op->getNumRegions() == 0 &&
            !isa<QCODialect, qtensor::QTensorDialect, cbit::CBitDialect>(
                op->getDialect()) &&
            !isMemoryEffectFree(op)) {
          const auto effects = getEffectsRecursively(op);
          if ((!isa<memref::MemRefDialect>(op->getDialect()) &&
               !isa<bufferization::MaterializeInDestinationOp>(op)) ||
              !effects || llvm::any_of(*effects, [](const auto& effect) {
                auto value = effect.getValue();
                return !value || !isa<BaseMemRefType>(value.getType());
              })) {
            op->emitError(
                "mapping supports classical side effects only through CBit "
                "operations, MemRef operations, or tensor initializers with "
                "value-associated MemRef effects; lower other side effects "
                "before mapping");
            return WalkResult::interrupt();
          }
        }

        if (auto unitary = dyn_cast<UnitaryOpInterface>(op);
            unitary && !isa<BarrierOp>(op) && unitary.getNumQubits() > 2) {
          unitary.emitError()
              << "cannot route an operation acting on "
              << unitary.getNumQubits()
              << " qubits; decompose it to one- and two-qubit operations first";
          return WalkResult::interrupt();
        }

        return WalkResult::advance();
      });

  return result.wasInterrupted() ? failure() : success();
}

/// Discover the dynamic qubit roots of the entry function.
///
/// Scalar `qco.alloc` operations define program qubits directly. For
/// `qtensor` allocations, placement assumes an extraction and insertion phase
/// where the i-th extract defines the i-th tensor-backed program qubit. Thus,
/// supported tensor programs have the following structure:
///
///   T ⨉ [qtensor::AllocOp]
/// → N ⨉ [qtensor::ExtractOp]
/// → (Computation)
/// → N ⨉ [qtensor::InsertOp]
/// → T ⨉ [qtensor::DeallocOp]
///
/// If any of the above assumptions are violated, the function returns
/// failure without changing the IR.
static FailureOr<Computation> discoverComputation(func::FuncOp func) {
  Computation computation;

  for (Operation& op : func.getOps()) {
    TypeSwitch<Operation*>(&op)
        .Case([&](AllocOp alloc) {
          computation.scalarAllocations.emplace_back(alloc);
        })
        .Case([&](qtensor::AllocOp alloc) {
          computation.tensorAllocations.emplace_back(
              TensorAllocation{.allocation = alloc, .operations = {}});
        });
  }

  for (auto alloc : computation.scalarAllocations) {
    computation.wires.emplace_back(alloc.getResult());
  }

  for (auto& tensor : computation.tensorAllocations) {
    bool isInitPhase = true;
    Value current = tensor.allocation.getResult();
    while (true) {
      Operation* operation = *current.getUsers().begin();
      tensor.operations.emplace_back(operation);

      if (auto extract = dyn_cast<ExtractOp>(operation)) {
        if (!isInitPhase) {
          return func.emitError() << "must extract and insert all qubits at "
                                     "once";
        }

        auto qubit = extract.getResult();

        computation.wires.emplace_back(qubit);
        current = extract.getOutTensor();
        continue;
      }

      if (auto insert = dyn_cast<InsertOp>(operation)) {
        isInitPhase = false;
        current = insert.getResult();
        continue;
      }
      if (isa<DeallocOp>(operation)) {
        break;
      }
      return operation->emitError(
          "mapping requires a flat qtensor extract/insert chain ending in "
          "deallocation; lower tensor control flow before mapping");
    }
  }

  return computation;
}

/// Check that the target has one site for every discovered program qubit.
static LogicalResult checkCapacity(func::FuncOp func,
                                   const CompilerTarget& target,
                                   const Computation& computation) {
  if (target.numSites() > std::numeric_limits<QubitIndex>::max()) {
    return func.emitError()
           << "target site count exceeds mapping index capacity ("
           << +std::numeric_limits<QubitIndex>::max() << ")";
  }

  if (computation.wires.size() <= target.numSites()) {
    return success();
  }

  return func.emitError() << "requires " << computation.wires.size()
                          << " program qubits, but the target site count is "
                          << target.numSites();
}

/// Replace dynamic qubit roots with the target sites selected by `layout`.
///
/// Analogously to `discoverComputation`, the i-th extract operation defines
/// the i-th program qubit. The function assumes that discovery and capacity
/// checks succeeded.
static FailureOr<Wires> applyPlacement(Region& body,
                                       const CompilerTarget& target,
                                       const Layout<QubitIndex>& layout,
                                       const Computation& computation,
                                       IRRewriter& rewriter) {
  SmallVector<Value> staticQubits;
  const auto nhardware = layout.nHardwareQubits();
  staticQubits.reserve(nhardware);

  rewriter.setInsertionPointToStart(&body.front());
  for (size_t hw = 0; hw < nhardware; ++hw) {
    auto op =
        StaticOp::create(rewriter, body.getLoc(), target.siteForVertex(hw));
    staticQubits.emplace_back(op.getQubit());
    rewriter.setInsertionPointAfter(op);
  }

  size_t prog = 0;

  LayoutRecorder recorder(cast<func::FuncOp>(body.getParentOp()), target);
  for (auto alloc : computation.scalarAllocations) {
    const auto vertex = layout.getHardwareIndex(prog++);
    recorder.record(alloc, 0, vertex);
    auto qubit = staticQubits[vertex];

    rewriter.replaceAllUsesWith(alloc.getResult(), qubit);
    rewriter.eraseOp(alloc);
  }

  for (const auto& tensor : computation.tensorAllocations) {
    for (Operation* operation : tensor.operations) {
      TypeSwitch<Operation*>(operation)
          .Case([&](ExtractOp op) {
            const auto vertex = layout.getHardwareIndex(prog++);
            recorder.record(tensor.allocation,
                            getConstantIntValue(op.getIndex()), vertex);
            auto qubit = staticQubits[vertex];

            rewriter.replaceAllUsesWith(op.getResult(), qubit);
            rewriter.replaceAllUsesWith(op.getOutTensor(), op.getTensor());
            rewriter.eraseOp(op);
          })
          .Case([&](InsertOp op) {
            rewriter.setInsertionPointAfter(op);
            SinkOp::create(rewriter, op.getLoc(), op.getScalar());
            rewriter.replaceAllUsesWith(op.getResult(), op.getDest());
            rewriter.eraseOp(op);
          })
          .Case([&](DeallocOp op) { rewriter.eraseOp(op); });
    }

    rewriter.eraseOp(tensor.allocation);
  }

  rewriter.setInsertionPoint(body.back().getTerminator());
  for (; prog < nhardware; ++prog) {
    const auto hw = layout.getHardwareIndex(prog);
    auto qubit = staticQubits[hw];

    SinkOp::create(rewriter, body.getLoc(), qubit);
  }

  if (failed(recorder.finish())) {
    return failure();
  }

  return map_to_vector(staticQubits,
                       [](Value qubit) { return WireIterator(qubit); });
}

/// Assign allocation slots to sites without traversing or expanding their uses.
static LogicalResult placeIndexedAllocations(func::FuncOp func,
                                             const CompilerTarget& target,
                                             IRRewriter& rewriter) {
  SmallVector<Operation*> allocations;
  size_t required = 0;
  for (Operation& op : func.getOps()) {
    size_t width = 0;
    if (isa<AllocOp>(op)) {
      width = 1;
    } else if (auto tensor = dyn_cast<qtensor::AllocOp>(op)) {
      auto type = tensor.getResult().getType();
      if (!type.hasStaticShape()) {
        return tensor.emitError(
            "placement requires a statically sized qubit tensor");
      }
      width = static_cast<size_t>(type.getNumElements());
    } else {
      continue;
    }
    if (required > target.numSites() || width > target.numSites() - required) {
      return func.emitError()
             << "requires more program qubits than the target site count of "
             << target.numSites();
    }
    required += width;
    allocations.push_back(&op);
  }

  size_t vertex = 0;
  LayoutRecorder recorder(func, target);
  for (Operation* alloc : allocations) {
    rewriter.setInsertionPoint(alloc);
    int64_t slot = 0;
    const auto nextQubit = [&] {
      recorder.record(alloc, slot++, vertex);
      return StaticOp::create(rewriter, alloc->getLoc(),
                              target.siteForVertex(vertex++));
    };
    if (isa<AllocOp>(alloc)) {
      auto qubit = nextQubit();
      alloc->removeAttr(mqt::kSourceQubitIndicesAttr);
      qubit->setDiscardableAttrs(alloc->getDiscardableAttrDictionary());
      rewriter.replaceOp(alloc, qubit.getQubit());
      continue;
    }
    auto type = cast<RankedTensorType>(alloc->getResult(0).getType());
    SmallVector<Value> qubits;
    qubits.reserve(static_cast<size_t>(type.getNumElements()));
    for (int64_t index = 0; index < type.getNumElements(); ++index) {
      qubits.push_back(nextQubit().getQubit());
    }
    auto tensor = qtensor::FromElementsOp::create(rewriter, alloc->getLoc(),
                                                  type, qubits);
    alloc->removeAttr(mqt::kSourceQubitIndicesAttr);
    tensor->setDiscardableAttrs(alloc->getDiscardableAttrDictionary());
    rewriter.replaceOp(alloc, tensor.getResult());
  }

  return recorder.finish();
}

/// Returns true, if a function has not been placed before.
static bool needsPlacement(func::FuncOp func) {
  if (!func.getOps<StaticOp>().empty()) {
    return false;
  }

  auto moduleOp = func->getParentOfType<ModuleOp>();
  return moduleOp->hasAttr(mqt::kSourceQubitCountAttr) ||
         !func.getOps<AllocOp>().empty() ||
         !func.getOps<qtensor::AllocOp>().empty();
}

namespace {

class Mapping {
private:
  using Window = SmallVector<QubitIndexPair>;
  using Score = std::pair<size_t, size_t>;

  enum class RoutingMode : bool { Cold, Hot };

  /// Invocation data is prepared before trials, then borrowed read-only.
  struct Environment {
    const CompilerTarget& target;
    uint64_t seed;
    QubitIndex numProgramQubits;
    std::unique_ptr<const NativeCostTable> nativeCosts;
    std::optional<size_t> nativeSwapCost;
    DenseSet<Operation*> routingMeasurements;

    void prepareNativeCosts(Operation* root) {
      const auto& basis = target.synthesisBasis();
      if (!basis || !basis->entangler ||
          target.nativeOperationsKind() !=
              CompilerTarget::NativeOperations::Kind::Explicit) {
        return;
      }
      nativeCosts = NativeCostTable::precompute(root, seed);

      // Uniform SWAP costs keep the distance heuristic in native-gate units.
      NativeCostAnalysis analysis(seed, nativeCosts.get());
      for (const auto& [a, b] : target.couplings()) {
        const auto next = analysis.swapCost(target, std::array{a, b});
        if (!next || (nativeSwapCost && nativeSwapCost != next)) {
          nativeSwapCost = std::nullopt;
          break;
        }
        nativeSwapCost = next;
      }
    }
  };

  /// Describes a control-flow operation that acts on qubits.
  struct CompositeUnitary {
    /// The composite op (e.g. SCF).
    Operation* op = nullptr;
    /// Indices into a wire vector, where the order of indices has no meaning.
    SmallVector<size_t> indices;
  };

  /// Statistics collected while routing.
  struct Statistics {
    /// The number of inserted swaps.
    size_t nswaps{0};
    /// Merge another statistics object into this one.
    void merge(const Statistics& other) { nswaps += other.nswaps; }
  };

  /// Borrow the target's cached distances without repeating cache
  /// initialization.
  class DistanceMatrix {
  public:
    explicit DistanceMatrix(const CompilerTarget& target)
        : distances_(target.distanceMatrix()), size_(target.numSites()) {}

    [[nodiscard]] size_t operator()(size_t source, size_t target) const {
      return distances_[source * size_ + target];
    }

  private:
    ArrayRef<size_t> distances_;
    size_t size_;
  };

  /// Parameters influencing the behavior of the A* search algorithm.
  struct Parameters {
    /// The path weight.
    float alpha;
    /// The lookahead decay factor.
    float lambda;
  };

  /// Wire slots are physical sites; layout alone tracks logical qubits.
  struct RoutingState {
    /// Create state from layout, enforcing wire[i] = i-th site.
    static RoutingState fromLayout(ArrayRef<WireIterator> roots,
                                   const Layout<QubitIndex>& layout,
                                   const Environment& env) {
      RoutingState state(Wires(layout.nHardwareQubits()), layout, env);
      for (auto [program, wire] : enumerate(roots)) {
        state.wires[layout.getHardwareIndex(program)] = wire;
      }
      return state;
    }

    /// Construct a routing state from a vector of wires and a layout.
    RoutingState(Wires wires, Layout<QubitIndex> layout, const Environment& env)
        : wires(std::move(wires)), layout(std::move(layout)) {
      if (env.nativeCosts) {
        costs.emplace(env.target, env.seed, env.nativeCosts.get());
      }
    }

    Wires wires;
    Layout<QubitIndex> layout;
    std::optional<NativeCostTracker> costs;
  };

  /// Describes a SWAP and its associated costs.
  struct SwapCandidate {
    /// The hardware indices on which the SWAP acts.
    QubitIndexPair indices;
    /// The local (uniform) costs of a SWAP.
    size_t standalone;
    /// Signed first-step prefix adjustment.
    int64_t prefix;
  };

  /// Describes a node in the A* search graph.
  struct Node {
    /// Positions of all original program qubits, including idle spectators.
    SmallVector<QubitIndex> programToHardware;
    /// Complete token permutation, including unused-site labels.
    SmallVector<QubitIndex> hardwareToProgram;
    QubitIndexPair swap;
    Node* parent = nullptr;
    int64_t cost = 0;
    size_t layoutHash = 0;
    float f = 0;

    /// Reuse layout capacity when starting a new search.
    void initializeRoot(const Layout<QubitIndex>& initialLayout,
                        QubitIndex programQubits) {
      auto mapping = initialLayout.getProgramToHardware();
      programToHardware.assign(mapping.begin(),
                               mapping.begin() + programQubits);
      hardwareToProgram.resize(initialLayout.nHardwareQubits());
      layoutHash = 0;
      for (size_t hardware = 0; hardware < hardwareToProgram.size();
           ++hardware) {
        const auto program = initialLayout.getProgramIndex(hardware);
        hardwareToProgram[hardware] = program;
        if (program < programQubits) {
          layoutHash ^= hashEntry(program, static_cast<QubitIndex>(hardware));
        }
      }
      swap = {};
      parent = nullptr;
      cost = 0;
      f = 0;
    }

    /// Initialize a child from its parent while reusing layout capacity.
    void initializeChild(Node* nextParent, const SwapCandidate& candidate) {
      programToHardware = nextParent->programToHardware;
      hardwareToProgram = nextParent->hardwareToProgram;
      const auto [a, b] = candidate.indices;
      const auto pa = hardwareToProgram[a];
      const auto pb = hardwareToProgram[b];
      layoutHash = nextParent->layoutHash;
      std::swap(hardwareToProgram[a], hardwareToProgram[b]);
      if (pa < programToHardware.size()) {
        layoutHash ^= hashEntry(pa, a) ^ hashEntry(pa, b);
        programToHardware[pa] = b;
      }
      if (pb < programToHardware.size()) {
        layoutHash ^= hashEntry(pb, b) ^ hashEntry(pb, a);
        programToHardware[pb] = a;
      }
      cost = nextParent->cost + static_cast<int64_t>(candidate.standalone) +
             candidate.prefix;
      swap = candidate.indices;
      parent = nextParent;
    }

    /// Evaluate the priority of an accepted search candidate.
    void updatePriority(size_t standalone, ArrayRef<QubitIndexPair> window,
                        const DistanceMatrix& distances,
                        const Parameters& params) {
      f = params.alpha * static_cast<float>(cost) +
          static_cast<float>(standalone) * h(window, distances, params);
    }

    /// Return whether the leading interaction is executable.
    [[nodiscard]] bool isGoal(const QubitIndexPair& front,
                              const CompilerTarget& target) const {
      const auto hw0 = programToHardware[front.first];
      const auto hw1 = programToHardware[front.second];
      return target.areAdjacent(hw0, hw1);
    }

    /// Return true, if the current node is the root node.
    [[nodiscard]] bool isRoot() const { return parent == nullptr; }

    /// Return the sequence of SWAPs from the root to this node.
    [[nodiscard]] SmallVector<QubitIndexPair> swaps() const {
      SmallVector<QubitIndexPair> seq;
      for (const Node* n = this; n->parent != nullptr; n = n->parent) {
        seq.push_back(n->swap);
      }
      std::ranges::reverse(seq);
      return seq;
    }

  private:
    static size_t hashEntry(QubitIndex program, QubitIndex hardware) {
      return llvm::hash_value((uint64_t{program} << 32U) | hardware);
    }

    /// Calculate the heuristic cost for the A* search algorithm.
    ///
    /// Sum the distance-based SWAP estimates for the window's interactions,
    /// weighted by lookahead distance and evaluated at this node's layout.
    [[nodiscard]] float h(ArrayRef<QubitIndexPair> window,
                          const DistanceMatrix& distances,
                          const Parameters& params) const {
      float costs{0};
      float decay{1.};

      for (const auto& progs : window) {
        const auto [prog0, prog1] = progs;
        const auto hw0 = programToHardware[prog0];
        const auto hw1 = programToHardware[prog1];
        const size_t nswaps = distances(hw0, hw1) - 1;
        costs += decay * static_cast<float>(nswaps);
        decay *= params.lambda;
      }

      return costs;
    }
  };

  /// A deduplicated priority queue for A* search nodes.
  class SearchFrontier {
  public:
    /// Check without retaining the candidate or its address.
    [[nodiscard]] bool improves(Node* node) const {
      const auto* incumbent = best.lookup(node);
      return incumbent == nullptr || node->cost < incumbent->cost;
    }

    /// Push a node onto the frontier.
    void push(Node* node) {
      auto*& incumbent = best[node];
      if (incumbent == nullptr || node->cost < incumbent->cost) {
        incumbent = node;
        queue.push(node);
      }
    }

    /// Pop a node from the frontier.
    [[nodiscard]] Node* pop() {
      while (!queue.empty()) {
        Node* node = queue.top();
        queue.pop();

        // If the node matches the entry in the best map, it's valid.
        // Otherwise, the node was superseded by a cheaper state. Thus, drop it.

        if (best.lookup(node) == node) {
          return node;
        }
      }

      return nullptr;
    }

  private:
    struct CompareNodePointer {
      bool operator()(const Node* lhs, const Node* rhs) const {
        return lhs->f > rhs->f;
      }
    };

    /// Priority queue of node pointers managed by the caller.
    llvm::PriorityQueue<Node*, std::vector<Node*>, CompareNodePointer> queue;
    struct LayoutKeyInfo {
      static unsigned getHashValue(const Node* node) {
        return static_cast<unsigned>(node->layoutHash);
      }

      static bool isEqual(const Node* lhs, const Node* rhs) {
        if (lhs == rhs) {
          return true;
        }
        return lhs->layoutHash == rhs->layoutHash &&
               lhs->programToHardware == rhs->programToHardware;
      }
    };

    /// Keys borrow immutable arena nodes until the search ends.
    DenseMap<Node*, Node*, LayoutKeyInfo> best;
  };

  /// Memory arena for A* search nodes, enabling reuse across searches to reduce
  /// allocation overhead.
  ///
  /// Initializing a retained node reuses its layout.
  class Arena {
  public:
    /// Constructs an arena with a limited memory budget.
    ///
    /// The budget of nodes is derived as
    ///
    ///    `searchMemoryLimit / (sizeof(Node) + 2 * nsites *
    ///    sizeof(QubitIndex))`
    ///
    /// The full-layout allowance keeps the search-node limit independent of
    /// compact layout storage, so storage changes do not change routing.
    explicit Arena(size_t nsites, size_t searchMemoryLimit)
        : budget(std::max<size_t>(
              1, searchMemoryLimit /
                     (sizeof(Node) + 2 * nsites * sizeof(QubitIndex)))) {}

    [[nodiscard]] bool full() const { return index == budget; }

    /// Return a node slot to initialize, or nullptr when the arena is full.
    Node* allocate() {
      if (full()) {
        return nullptr;
      }

      if (index == nodes.size()) {
        nodes.emplace_back();
      }
      return &nodes[index++];
    }

    /// Resets the arena for a new search.
    ///
    /// Retains allocated storage. Only the logical size (index) is reset to
    /// zero.
    void reset() { index = 0; }

    /// Reclaim the newest candidate before publishing it to the frontier.
    void discardLast() {
      assert(index > 0);
      --index;
    }

  private:
    /// Storage for nodes.
    ///
    /// Uses deque for stable pointers across insertions.
    std::deque<Node> nodes;
    /// Maximum number of nodes permitted by the memory budget.
    size_t budget;
    /// Next available slot in nodes.
    ///
    /// Acts as the logical size counter.
    size_t index{0};
  };

  /// Describes the graph F of arXiv:1602.05150v3.
  struct TokenSwapGraph {
    explicit TokenSwapGraph(const CompilerTarget& target)
        : f_(llvm::to_vector(llvm::seq(target.numSites()))),
          target_(&target) {};

    /// Build F-graph: Add edges to F for each edge in the coupling graph.
    ///
    /// Note that this assumes that the coupling graph is directed, but
    /// symmetric (essentially: undirected).
    void construct(const Layout<QubitIndex>& from,
                   const Layout<QubitIndex>& to) {
      for (size_t u = 0; u < target_->numSites(); ++u) {
        target_->forEachNeighbour(u, [&](const auto v) {
          if (shouldAddEdge(u, v, from, to)) {
            f_.addEdge(u, v);
          }
        });
      }
    }

    /// Try to find a directed cycle in the F graph.
    ///
    /// If there is one, we can apply a happy swap chain. Note that this happy
    /// swap chain does not include the final back edge closing the cycle
    /// because the first SWAP changes the token (the qubit) on the target,
    /// invalidating the edge in F.
    [[nodiscard]] std::optional<SmallVector<QubitIndexPair>>
    findHappySWAPChain() const {
      const auto optCycle = f_.findCycle();
      if (!optCycle) {
        return std::nullopt;
      }
      const auto& cycle = *optCycle;

      SmallVector<QubitIndexPair> swaps;
      for (size_t i = cycle.size() - 1; i > 0; --i) {
        swaps.emplace_back(cycle[i], cycle[i - 1]);
      }
      return swaps;
    }

    /// Find an unhappy SWAP.
    ///
    /// That is, find an edge (u, v), where exchanging u and v, reduces u's
    /// distance to its target location (by one) and increases v's distance from
    /// 0 (already at the correct location) to one.
    [[nodiscard]] std::optional<QubitIndexPair> findUnhappySWAP() const {
      for (const auto u : f_.getNodes()) {
        for (const auto v : f_.getNeighbours(u)) {
          if (f_.getDegree(v) == 0) {
            return {{u, v}};
          }
        }
      }

      return std::nullopt;
    }

    /// Reset the F graph for rebuilding.
    void reset() { f_.clearEdges(); }

  private:
    /// Return true, if moving the program qubit on hardware qubit u to hardware
    /// qubit v brings it closer to its destination hardware qubit.
    [[nodiscard]] bool shouldAddEdge(const QubitIndex u, const QubitIndex v,
                                     const Layout<QubitIndex>& from,
                                     const Layout<QubitIndex>& to) const {
      const auto dest = to.getHardwareIndex(from.getProgramIndex(u));
      return target_->distanceBetween(v, dest) <
             target_->distanceBetween(u, dest);
    }

    Graph f_;
    const CompilerTarget* target_;
  };

  /// A stateful iterator over routing boundaries in a block.
  ///
  /// A routing boundary is a control flow operation (IfOp, IndexSwitchOp,
  /// scf::ForOp, scf::WhileOp) that produces qubit types. These boundaries
  /// delimit regions where qubit routing must account for control flow.
  template <WireDirection Direction> struct Boundary {
    /// Initialize the routing boundary.
    explicit Boundary(Block& block) {
      if constexpr (Direction == WireDirection::Forward) {
        boundary_ = findNextBoundary(&block.front());
      } else {
        boundary_ = findNextBoundary(&block.back());
      }
    }

    /// Advance before rewriting the current routing boundary.
    void advance() {
      assert(boundary_ != nullptr && "cannot advance an exhausted boundary");
      boundary_ = findNextBoundary(next(boundary_));
    }

    /// Return the current boundary operation, or nullptr if exhausted.
    [[nodiscard]] Operation* operation() const { return boundary_; }

  private:
    /// Starting from op, walk the IR in block-order until a boundary operation
    /// is discovered or the block is exhausted.
    Operation* findNextBoundary(Operation* op) {
      for (; op != nullptr; op = next(op)) {
        if (isa<IfOp, IndexSwitchOp, scf::ForOp, scf::WhileOp>(op) &&
            any_of(op->getResultTypes(),
                   [](Type type) { return isa<QubitType>(type); })) {
          return op;
        }
      }
      return nullptr;
    }

    /// Return the next (or previous) operation in block-order.
    static Operation* next(Operation* op) {
      return Direction == WireDirection::Forward ? op->getNextNode()
                                                 : op->getPrevNode();
    }

    Operation* boundary_;
  };

public:
  Mapping(MLIRContext& context, const MappingPassOptions& options,
          StringRef patterns = "none")
      : context_(context), options_(options), patterns_(patterns) {}

  LogicalResult place(func::FuncOp func, const CompilerTarget& target) {
    Environment env{
        .target = target,
        .seed =
            compilationSeed(func->getParentOfType<ModuleOp>(), options_.seed),
        .numProgramQubits = 0,
        .nativeCosts = nullptr,
        .nativeSwapCost = std::nullopt,
        .routingMeasurements = findRoutingMeasurements(func),
    };
    IRRewriter rewriter(&context_);
    auto placed = preparePlacement(func, env, rewriter);
    if (failed(placed)) {
      return failure();
    }
    // Keep logical tie-breaking stable across separate and serialized passes.
    const auto order =
        llvm::map_to_vector(llvm::seq<size_t>(0, placed->numProgramQubits),
                            [&](size_t program) -> int64_t {
                              return placed->layout.getHardwareIndex(program);
                            });
    func->getParentOfType<ModuleOp>()->setAttr(
        mqt::kPlacementOrderAttr, rewriter.getDenseI64ArrayAttr(order));
    return success();
  }

  FailureOr<size_t> map(func::FuncOp func, const CompilerTarget& target) {
    auto moduleOp = func->getParentOfType<ModuleOp>();
    Environment env{
        .target = target,
        .seed = compilationSeed(moduleOp, options_.seed),
        .numProgramQubits = 0,
        .nativeCosts = nullptr,
        .nativeSwapCost = std::nullopt,
        .routingMeasurements = findRoutingMeasurements(func),
    };
    IRRewriter rewriter(&context_);
    FailureOr<PlacedComputation> placed = failure();
    if (needsPlacement(func)) {
      placed = preparePlacement(func, env, rewriter);
    } else {
      placed = readPlacement(func, target, rewriter);
      if (succeeded(placed)) {
        DenseMap<QubitIndexPair, size_t> weights;
        if (!collectInteractionWeights(placed->wires, weights, 1, 1) ||
            !llvm::all_of(weights, [&](const auto& interaction) {
              return target.areAdjacent(interaction.first.first,
                                        interaction.first.second);
            })) {
          env.prepareNativeCosts(func);
        }
      }
    }
    if (failed(placed)) {
      return failure();
    }

    env.numProgramQubits = placed->numProgramQubits;
    Arena arena(target.numSites(), options_.searchMemoryLimit);
    RoutingState state(std::move(placed->wires), placed->layout, env);
    const auto stats = route<WireDirection::Forward, RoutingMode::Hot>(
        func.getFunctionBody().front(), state, arena, env, &rewriter);

    assert((!placed->expectedScore ||
            (state.costs ? state.costs->score() : std::nullopt)
                    .value_or(std::pair{std::numeric_limits<size_t>::max(),
                                        stats.nswaps}) ==
                *placed->expectedScore) &&
           "cold scoring and hot routing must agree");

    if (auto attr = moduleOp->getAttr(mqt::kLayoutAttr)) {
      auto parsed = mqt::QubitLayout::fromAttr(
          attr, [&] { return moduleOp.emitError(); });
      if (failed(parsed)) {
        return failure();
      }
      const auto permutation = sitePermutation(placed->layout, state.layout);
      if (std::cmp_not_equal(parsed->initial.size(), permutation.size())) {
        moduleOp.emitError("routing layout width does not match the target");
        return failure();
      }
      // Compose this routing after any routing an earlier pass recorded.
      std::vector<int64_t> routing(permutation.size());
      for (auto [site, output] : llvm::enumerate(routing)) {
        output = static_cast<int64_t>(
            permutation[parsed->routing
                            ? static_cast<size_t>((*parsed->routing)[site])
                            : site]);
      }
      parsed->routing = std::move(routing);
      moduleOp->setAttr(mqt::kLayoutAttr, parsed->toAttr(&context_));
    }
    moduleOp->removeAttr(mqt::kPlacementOrderAttr);
    reorderTopologically(func.getFunctionBody().front(), rewriter);
    return stats.nswaps;
  }

private:
  struct PlacedComputation {
    Wires wires;
    Layout<QubitIndex> layout;
    QubitIndex numProgramQubits;
    std::optional<Score> expectedScore;
  };

  FailureOr<PlacedComputation>
  preparePlacement(func::FuncOp func, Environment& env, IRRewriter& rewriter) {
    auto moduleOp = func->getParentOfType<ModuleOp>();
    if (moduleOp->hasAttr(mqt::kPlacementOrderAttr)) {
      return func.emitError("placement order requires already placed qubits");
    }
    auto computation = discoverComputation(func);
    if (failed(computation) ||
        failed(checkCapacity(func, env.target, *computation))) {
      return failure();
    }
    env.numProgramQubits = static_cast<QubitIndex>(computation->wires.size());
    auto [layout, expectedScore] =
        generateLayout(computation->wires, func, env);
    auto wires = applyPlacement(func.getFunctionBody(), env.target, layout,
                                *computation, rewriter);
    if (failed(wires)) {
      return failure();
    }
    return PlacedComputation{
        .wires = std::move(*wires),
        .layout = std::move(layout),
        .numProgramQubits = env.numProgramQubits,
        .expectedScore = expectedScore,
    };
  }

  static FailureOr<PlacedComputation>
  readPlacement(func::FuncOp func, const CompilerTarget& target,
                IRRewriter& rewriter) {
    if (failed(checkCapacity(func, target, Computation{}))) {
      return failure();
    }
    auto moduleOp = func->getParentOfType<ModuleOp>();
    if (auto provenance =
            moduleOp->getAttrOfType<DictionaryAttr>("mqt.layout")) {
      auto initial = provenance.getAs<DenseI64ArrayAttr>("initial");
      auto sites = provenance.getAs<DenseI64ArrayAttr>("sites");
      if (std::cmp_not_equal(initial.size(), target.numSites()) || !sites ||
          !llvm::equal(sites.asArrayRef(), target.siteIds())) {
        return func.emitError(
            "routing layout must cover the target in target site order");
      }
    }
    auto layout = Layout<QubitIndex>::identity(target.numSites());
    auto numProgramQubits = static_cast<QubitIndex>(target.numSites());
    if (auto attribute = moduleOp->getAttr(mqt::kPlacementOrderAttr)) {
      auto order = dyn_cast<DenseI64ArrayAttr>(attribute);
      llvm::SmallBitVector used(target.numSites());
      if (!order || std::cmp_greater(order.size(), target.numSites()) ||
          llvm::any_of(order.asArrayRef(), [&](int64_t vertex) {
            if (vertex < 0 ||
                std::cmp_greater_equal(vertex, target.numSites()) ||
                used[vertex]) {
              return true;
            }
            used[vertex] = true;
            return false;
          })) {
        return func.emitError(
            "placement order must contain distinct target vertices");
      }
      auto mapping = llvm::map_to_vector(order.asArrayRef(), [](int64_t v) {
        return static_cast<QubitIndex>(v);
      });
      numProgramQubits = static_cast<QubitIndex>(mapping.size());
      for (size_t vertex = 0; vertex < target.numSites(); ++vertex) {
        if (!used[vertex]) {
          mapping.push_back(static_cast<QubitIndex>(vertex));
        }
      }
      layout = Layout<QubitIndex>::fromMapping(mapping);
    }

    Wires wires(target.numSites());
    const auto result = func.walk([&](Operation* operation) {
      if (auto qubit = dyn_cast<StaticOp>(operation)) {
        const auto vertex = target.vertexForSite(qubit.getIndexAttr().getInt());
        if (!vertex || qubit->getBlock() != &func.getBody().front() ||
            wires[*vertex] != std::default_sentinel) {
          qubit.emitError(
              "routing requires distinct target sites in the entry block");
          return WalkResult::interrupt();
        }
        if (layout.getProgramIndex(*vertex) >= numProgramQubits &&
            !isa<SinkOp>(*qubit.getQubit().getUsers().begin())) {
          qubit.emitError("placement order omits an active qubit");
          return WalkResult::interrupt();
        }
        wires[*vertex] = WireIterator(qubit.getQubit());
      }
      if (isa<qtensor::QTensorDialect>(operation->getDialect())) {
        operation->emitError("routing placed qubits requires scalar wires; "
                             "lower qtensors first");
        return WalkResult::interrupt();
      }
      return WalkResult::advance();
    });
    if (result.wasInterrupted()) {
      return failure();
    }

    for (size_t vertex = 0; vertex < target.numSites(); ++vertex) {
      if (wires[vertex] != std::default_sentinel) {
        continue;
      }
      rewriter.setInsertionPointToStart(&func.getBody().front());
      auto qubit = StaticOp::create(rewriter, func.getLoc(),
                                    target.siteForVertex(vertex));
      wires[vertex] = WireIterator(qubit.getQubit());
      rewriter.setInsertionPoint(func.getBody().front().getTerminator());
      SinkOp::create(rewriter, func.getLoc(), qubit.getQubit());
    }
    return PlacedComputation{
        .wires = std::move(wires),
        .layout = std::move(layout),
        .numProgramQubits = numProgramQubits,
        .expectedScore = std::nullopt,
    };
  }

  MLIRContext& context_;
  MappingPassOptions options_;
  StringRef patterns_;

  /// Return true, if a precedes b (or b precedes a for backwards iteration).
  template <WireDirection Direction>
  static bool precedes(Operation* a, Operation* b) {
    if constexpr (Direction == WireDirection::Forward) {
      return a->isBeforeInBlock(b);
    }
    return b->isBeforeInBlock(a);
  }

  /// Return the qubit values in `values`, preserving their relative order.
  static SmallVector<Value> getQubitValues(ValueRange values) {
    return llvm::filter_to_vector(
        values, [](Value value) { return isa<QubitType>(value.getType()); });
  }

  /// Extend the init arguments of an `scf::ForOp` by adding a given range of
  /// additional SSA values.
  ///
  /// Replaces the existing operation and returns the newly created one.
  static scf::ForOp extend(scf::ForOp forOp, ValueRange addons,
                           IRRewriter& rewriter) {
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPoint(forOp);

    const auto res =
        forOp.replaceWithAdditionalIterOperands(rewriter, addons, true);
    assert(succeeded(res));
    auto newForOp = cast<scf::ForOp>(*res);

    for (auto [before, after] : llvm::zip_equal(
             addons, newForOp.getResults().take_back(addons.size()))) {
      rewriter.replaceAllUsesExcept(before, after, newForOp);
    }
    return newForOp;
  }

  /// Extend the qubit arguments of an `IfOp` by adding a given range of
  /// additional SSA values.
  ///
  /// Replaces the existing operation and returns the newly created one.
  static IfOp extend(IfOp ifOp, ValueRange addons, IRRewriter& rewriter) {
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPoint(ifOp);

    auto newIfOp = ifOp.replaceWithAdditionalQubits(rewriter, addons);

    for (auto [before, after] : llvm::zip_equal(
             addons, newIfOp->getResults().take_back(addons.size()))) {
      rewriter.replaceAllUsesExcept(before, after, newIfOp);
    }

    return newIfOp;
  }

  /// Extend the target arguments of an `IndexSwitchOp` by adding a given range
  /// of additional SSA values.
  ///
  /// Replaces the existing operation and returns the newly created one.
  static IndexSwitchOp extend(IndexSwitchOp switchOp, ValueRange addons,
                              IRRewriter& rewriter) {
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPoint(switchOp);

    auto newSwitchOp = switchOp.replaceWithAdditionalTargets(rewriter, addons);
    for (auto [before, after] : llvm::zip_equal(
             addons, newSwitchOp.getLinearResults().take_back(addons.size()))) {
      rewriter.replaceAllUsesExcept(before, after, newSwitchOp);
    }
    return newSwitchOp;
  }

  /// Extend the arguments of an `scf::WhileOp` by adding a given range of
  /// additional SSA values.
  ///
  /// Replaces the existing operation and returns the newly created one.
  static scf::WhileOp extend(scf::WhileOp whileOp, ValueRange addons,
                             IRRewriter& rewriter) {
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPoint(whileOp);

    Block* oldBefBlock = whileOp.getBeforeBody();
    Block* oldAftBlock = whileOp.getAfterBody();

    const auto oldBefNumArgs = oldBefBlock->getNumArguments();
    const auto oldAftNumArgs = oldAftBlock->getNumArguments();

    // Create a new while op at the same location as the old one with the
    // additional arguments.

    SmallVector<Value> newInits(whileOp.getInits());
    newInits.append(addons.begin(), addons.end());

    SmallVector<Type> newTypes(whileOp.getResultTypes());
    newTypes.append(addons.getTypes().begin(), addons.getTypes().end());

    auto newWhileOp =
        scf::WhileOp::create(rewriter, whileOp.getLoc(), newTypes, newInits);

    const SmallVector<Location> beforeLocs(newInits.size(), whileOp.getLoc());
    const SmallVector<Location> afterLocs(newTypes.size(), whileOp.getLoc());
    Block* newBefBlock =
        rewriter.createBlock(&newWhileOp.getBefore(), {},
                             ValueRange(newInits).getTypes(), beforeLocs);
    Block* newAftBlock =
        rewriter.createBlock(&newWhileOp.getAfter(), {}, newTypes, afterLocs);

    rewriter.mergeBlocks(oldBefBlock, newBefBlock,
                         newBefBlock->getArguments().take_front(oldBefNumArgs));
    rewriter.mergeBlocks(oldAftBlock, newAftBlock,
                         newAftBlock->getArguments().take_front(oldAftNumArgs));

    auto conditionOp = cast<scf::ConditionOp>(newBefBlock->getTerminator());
    rewriter.setInsertionPoint(conditionOp);

    // Replace the old condition operation with one that includes the new
    // "before" block arguments.

    SmallVector<Value> newConditionArgs(conditionOp.getArgs());
    llvm::append_range(newConditionArgs,
                       newBefBlock->getArguments().drop_front(oldBefNumArgs));

    scf::ConditionOp::create(rewriter, conditionOp.getLoc(),
                             conditionOp.getCondition(), newConditionArgs);
    rewriter.eraseOp(conditionOp);

    // Replace the old yield operation with one that includes the new "after"
    // block arguments.

    auto yieldOp = cast<scf::YieldOp>(newAftBlock->getTerminator());
    rewriter.setInsertionPoint(yieldOp);

    SmallVector<Value> newYieldArgs(yieldOp.getResults());
    llvm::append_range(newYieldArgs,
                       newAftBlock->getArguments().drop_front(oldAftNumArgs));

    scf::YieldOp::create(rewriter, yieldOp.getLoc(), newYieldArgs);
    rewriter.eraseOp(yieldOp);

    // Finally, replace the old while operation with the new one.

    rewriter.replaceOp(
        whileOp, newWhileOp.getResults().take_front(whileOp.getNumResults()));

    for (auto [before, after] : llvm::zip_equal(
             addons, newWhileOp->getResults().take_back(addons.size()))) {
      rewriter.replaceAllUsesExcept(before, after, newWhileOp);
    }

    return newWhileOp;
  }

  /// Collect bounded interaction frequencies through wire-preserving loops.
  static bool
  collectInteractionWeights(Wires wires,
                            DenseMap<QubitIndexPair, size_t>& weights,
                            size_t repetitions, size_t maximumWeight) {
    bool supported = true;
    walkProgramGraph<WireDirection::Forward>(
        MutableArrayRef(wires.data(), wires.size()),
        [&](const Frontier& frontier, SmallVectorImpl<Operation*>& released) {
          for (const auto& [op, indices] : frontier) {
            if (auto loop = dyn_cast<scf::ForOp>(op)) {
              const auto tripCount = loop.getStaticTripCount();
              if (!tripCount || tripCount->isZero()) {
                supported = false;
                return WalkResult::interrupt();
              }
              Wires children(wires.size());
              for (size_t index : indices) {
                const auto position =
                    cast<OpResult>(wires[index].qubit()).getResultNumber();
                auto argument = loop.getRegionIterArgs()[position];
                children[index] = WireIterator(argument);
              }
              const size_t iterations =
                  tripCount->getLimitedValue(maximumWeight);
              const size_t weight = repetitions > maximumWeight / iterations
                                        ? maximumWeight
                                        : repetitions * iterations;
              if (!collectInteractionWeights(std::move(children), weights,
                                             weight, maximumWeight)) {
                supported = false;
                return WalkResult::interrupt();
              }
            } else if (op->getNumRegions() != 0 &&
                       !isa<UnitaryOpInterface>(op)) {
              supported = false;
              return WalkResult::interrupt();
            }
            if (indices.size() == 2 && !isa<BarrierOp>(op) &&
                isa<UnitaryOpInterface>(op)) {
              auto& weight = weights[std::minmax(indices[0], indices[1])];
              weight += std::min(repetitions, maximumWeight - weight);
            }
            released.emplace_back(op);
          }
          return WalkResult::advance();
        });
    return supported;
  }

  /// Return an initial layout and whether it is known to need no routing.
  ///
  /// Counted scalar loops contribute weighted interactions. Other regions use
  /// identity and random starts.
  [[nodiscard]] std::optional<std::pair<Layout<QubitIndex>, bool>>
  generateGreedyLayout(const Wires& wires, const Environment& env,
                       std::optional<Layout<QubitIndex>>& alternative) const {
    DenseMap<QubitIndexPair, size_t> weights;
    // Bound both sums over neighbors and their distance-weighted costs.
    const size_t maximumWeight = std::numeric_limits<size_t>::max() /
                                 std::max(wires.size(), size_t{1}) /
                                 env.target.numSites();
    if (!collectInteractionWeights(wires, weights, 1, maximumWeight)) {
      return std::nullopt;
    }

    if (llvm::all_of(weights, [&](const auto& interaction) {
          const auto [a, b] = interaction.first;
          return env.target.areAdjacent(a, b);
        })) {
      return std::pair{Layout<QubitIndex>::identity(env.target.numSites()),
                       true};
    }

    const size_t nprogram = wires.size();
    const size_t nhardware = env.target.numSites();
    SmallVector<SmallVector<std::pair<size_t, size_t>>> neighbours(nprogram);
    SmallVector<size_t> degree(nprogram, 0);
    SmallVector<size_t> attached(nprogram, 0);
    for (const auto& [pair, weight] : weights) {
      const auto [a, b] = pair;
      neighbours[a].emplace_back(b, weight);
      neighbours[b].emplace_back(a, weight);
      degree[a] += weight;
      degree[b] += weight;
    }

    // Embed disjoint logical paths along one path through the target sites.
    // Use one hardware walk to bound the search; this can miss valid
    // embeddings.
    if (llvm::all_of(neighbours, [](const auto& adjacent) {
          return adjacent.size() <= 2;
        })) {
      SmallVector<size_t> order;
      SmallVector<bool> visited(nprogram, false);
      for (size_t start = 0; start < nprogram; ++start) {
        if (neighbours[start].size() > 1 || visited[start]) {
          continue;
        }
        size_t current = start;
        while (current != nprogram) {
          order.push_back(current);
          visited[current] = true;
          size_t next = nprogram;
          for (const auto& [partner, weight] : neighbours[current]) {
            if (!visited[partner]) {
              next = partner;
            }
          }
          current = next;
        }
      }
      if (order.size() == nprogram) {
        SmallVector<size_t> remaining(nhardware, 0);
        SmallVector<bool> usedHardware(nhardware, false);
        for (size_t hw = 0; hw < nhardware; ++hw) {
          env.target.forEachNeighbour(hw, [&](size_t) { ++remaining[hw]; });
        }
        auto current = static_cast<size_t>(
            std::distance(remaining.begin(), llvm::min_element(remaining)));
        SmallVector<QubitIndex> mapping(nhardware,
                                        static_cast<QubitIndex>(nhardware));
        size_t placed = 0;
        while (current != nhardware && placed < nprogram) {
          mapping[order[placed++]] = static_cast<QubitIndex>(current);
          usedHardware[current] = true;
          env.target.forEachNeighbour(
              current, [&](size_t neighbour) { --remaining[neighbour]; });
          size_t next = nhardware;
          env.target.forEachNeighbour(current, [&](size_t neighbour) {
            if (!usedHardware[neighbour] &&
                (remaining[neighbour] != 0 || placed + 1 == nprogram) &&
                (next == nhardware ||
                 std::tie(remaining[neighbour], neighbour) <
                     std::tie(remaining[next], next))) {
              next = neighbour;
            }
          });
          current = next;
        }
        if (placed == nprogram) {
          for (size_t hw = 0; hw < nhardware; ++hw) {
            if (!usedHardware[hw]) {
              mapping[placed++] = static_cast<QubitIndex>(hw);
            }
          }
          return std::pair{Layout<QubitIndex>::fromMapping(mapping), true};
        }
      }
    }

    Graph interactions(llvm::to_vector(llvm::seq(nprogram)));
    for (const auto& [pair, weight] : weights) {
      interactions.addEdge(pair.first, pair.second);
      interactions.addEdge(pair.second, pair.first);
    }
    // Bound failed embedding searches before falling back to routed placement.
    std::optional<SmallVector<size_t>> embedded;
    if (patterns_ == "none") {
      embedded = findTopologyLayout(interactions, env.target, context_, 100000);
    } else if (patterns_ == "auto") {
      embedded = findTopologyAutomaticLayout(interactions, env.target, context_,
                                             100000);
    } else {
      using Type = CompilerTarget::TopologyPatterns::Type;
      SmallVector<Type> selected{Type::FourCycle, Type::QubitPair, Type::Star};
      if (patterns_ == "extended") {
        selected.append({
            Type::Chain4,
            Type::Chain6,
            Type::SixCycle,
            Type::EightCycle,
            Type::Grid2x3,
            Type::Grid2x4,
            Type::TwelveCycle,
        });
      }
      embedded = findTopologyPatternLayout(interactions, env.target, context_,
                                           100000, selected);
    }
    if (embedded) {
      auto mapping = llvm::map_to_vector(*embedded, [](size_t vertex) {
        return static_cast<QubitIndex>(vertex);
      });
      SmallVector<bool> used(nhardware, false);
      for (const auto vertex : mapping) {
        used[vertex] = true;
      }
      for (size_t vertex = 0; vertex < nhardware; ++vertex) {
        if (!used[vertex]) {
          mapping.push_back(static_cast<QubitIndex>(vertex));
        }
      }
      return std::pair{Layout<QubitIndex>::fromMapping(mapping), true};
    }

    const DistanceMatrix distances(env.target);
    SmallVector<size_t> centrality(nhardware, 0);
    SmallVector<size_t> hardwareDegree(nhardware, 0);
    for (size_t hw = 0; hw < nhardware; ++hw) {
      for (size_t other = 0; other < nhardware; ++other) {
        centrality[hw] += distances(hw, other);
      }
      env.target.forEachNeighbour(hw, [&](size_t) { ++hardwareDegree[hw]; });
    }

    // The out-of-range hardware index marks an unplaced program qubit.
    SmallVector<QubitIndex> mapping(nhardware,
                                    static_cast<QubitIndex>(nhardware));
    SmallVector<bool> used(nhardware, false);
    for (size_t placed = 0; placed < nprogram; ++placed) {
      size_t prog = nprogram;
      for (size_t candidate = 0; candidate < nprogram; ++candidate) {
        if (mapping[candidate] == nhardware &&
            (prog == nprogram ||
             std::tie(attached[candidate], degree[candidate]) >
                 std::tie(attached[prog], degree[prog]))) {
          prog = candidate;
        }
      }

      size_t best = nhardware;
      size_t bestCost = 0;
      for (size_t hw = 0; hw < nhardware; ++hw) {
        if (used[hw]) {
          continue;
        }
        size_t cost = 0;
        for (const auto& [partner, weight] : neighbours[prog]) {
          if (mapping[partner] != nhardware) {
            cost += weight * distances(hw, mapping[partner]);
          }
        }
        if (best == nhardware ||
            std::tuple(cost, centrality[hw], nhardware - hardwareDegree[hw]) <
                std::tuple(bestCost, centrality[best],
                           nhardware - hardwareDegree[best])) {
          best = hw;
          bestCost = cost;
        }
      }
      mapping[prog] = static_cast<QubitIndex>(best);
      used[best] = true;
      for (const auto& [partner, weight] : neighbours[prog]) {
        attached[partner] += weight;
      }
    }

    // Complete the permutation with unused sites for routing workspace.
    size_t prog = nprogram;
    for (size_t hw = 0; hw < nhardware; ++hw) {
      if (!used[hw]) {
        mapping[prog++] = static_cast<QubitIndex>(hw);
      }
    }
    auto greedy = Layout<QubitIndex>::fromMapping(mapping);
    if (options_.ntrials >= 3) {
      // A sweep visits every pair containing a program qubit and scans each
      // endpoint's neighbors once per possible partner, including unused sites.
      const auto pairs = nprogram * (2ULL * nhardware - nprogram - 1) / 2;
      const auto sweepWork = pairs + 2ULL * weights.size() * (nhardware - 1);
      const auto gain = [&](size_t moving, size_t replacing) {
        if (moving >= nprogram) {
          return 0.0;
        }
        double result = 0.0;
        for (const auto& [neighbor, weight] : neighbours[moving]) {
          if (neighbor != replacing) {
            const auto before = distances(mapping[moving], mapping[neighbor]);
            const auto after = distances(mapping[replacing], mapping[neighbor]);
            result +=
                static_cast<double>(weight) *
                (static_cast<double>(before) - static_cast<double>(after));
          }
        }
        return result;
      };
      size_t exchanges = 0;
      for (; exchanges < 4 && (exchanges + 1) * sweepWork <= 1'000'000;
           ++exchanges) {
        std::pair<size_t, size_t> best;
        double bestGain = 0.0;
        for (size_t wire = 0; wire < nprogram; ++wire) {
          for (size_t other = wire + 1; other < nhardware; ++other) {
            const auto improvement = gain(wire, other) + gain(other, wire);
            if (improvement > bestGain) {
              best = {wire, other};
              bestGain = improvement;
            }
          }
        }
        if (bestGain == 0.0) {
          break;
        }
        std::swap(mapping[best.first], mapping[best.second]);
      }
      if (exchanges != 0) {
        alternative = Layout<QubitIndex>::fromMapping(mapping);
      }
    }
    return std::pair{std::move(greedy), false};
  }

  /// Refine greedy, identity, and random starts with forward/backward routing.
  ///
  /// Score each candidate with a forward traversal, preserving its start
  /// layout.
  std::pair<Layout<QubitIndex>, std::optional<Score>>
  generateLayout(ArrayRef<WireIterator> wires, func::FuncOp func,
                 Environment& env) {
    std::optional<Layout<QubitIndex>> alternative;
    auto greedy = generateGreedyLayout(Wires(wires), env, alternative);
    if (greedy && greedy->second) {
      return {std::move(greedy->first), std::nullopt};
    }

    env.prepareNativeCosts(func);

    struct Trial {
      Layout<QubitIndex> layout;
      /// Synthesis available: (native-count, depth).
      ///
      /// Otherwise, (max(), swaps).
      Score score;
    };

    // Avoid embedding a layout in the vector object.
    SmallVector<Trial, 0> trials;
    trials.reserve(options_.ntrials);

    {
      // The reserved trial slots keep these borrowed permutations stable.
      DenseSet<ArrayRef<QubitIndex>> starts;
      const auto addStart = [&](Layout<QubitIndex> layout) {
        auto& trial = trials.emplace_back(std::move(layout));
        if (!starts.insert(trial.layout.getProgramToHardware()).second) {
          trials.pop_back();
        }
      };
      if (greedy) {
        addStart(std::move(greedy->first));
      }
      if (trials.size() < options_.ntrials) {
        const size_t firstRandom = trials.size() + 1;
        addStart(Layout<QubitIndex>::identity(env.target.numSites()));
        const auto randomBegin = trials.size();
        auto rng = makeMt19937(env.seed);
        for (size_t i = firstRandom; i < options_.ntrials; ++i) {
          addStart(Layout<QubitIndex>::random(env.target.numSites(),
                                              env.target.numSites(), rng()));
        }
        if (alternative && trials.size() > randomBegin &&
            !starts.contains(alternative->getProgramToHardware())) {
          // Replace the last distinct random start, preserving the trial budget
          // and the precedence of the other layouts on ties.
          starts.clear();
          trials.back().layout = std::move(*alternative);
        }
      }
    }

    if (trials.size() == 1 && options_.niterations == 0) {
      return {std::move(trials.front().layout), std::nullopt};
    }

    Block& block = func.getFunctionBody().front();
    parallelForEach(&context_, trials, [&, this](Trial& t) {
      Arena arena(env.target.numSites(), options_.searchMemoryLimit);
      std::optional<Trial> best;
      const auto retain = [&](const Layout<QubitIndex>& layout,
                              RoutingState& state, const Statistics& stats) {
        const auto score =
            (state.costs ? state.costs->score() : std::nullopt)
                .value_or(
                    Score{std::numeric_limits<size_t>::max(), stats.nswaps});
        if (!best || score <= best->score) {
          best = Trial{layout, score};
        }
      };

      {
        auto state = RoutingState::fromLayout(wires, t.layout, env);
        for (size_t i = 0; i < options_.niterations; ++i) {
          const auto start = state.layout;
          const bool canRefineAgain = i + 1 < options_.niterations;
          const auto startWires = canRefineAgain ? state.wires : Wires{};
          const auto stats =
              route<WireDirection::Forward>(block, state, arena, env);
          retain(start, state, stats);
          route<WireDirection::Backward>(block, state, arena, env);
          // Another deterministic round from the same state cannot improve it.
          if (canRefineAgain && state.layout == start &&
              state.wires == startWires) {
            break;
          }
        }
        t.layout = std::move(state.layout);
      }

      // Refinement may permute wire cursors. Score from the original roots,
      // preserving only the initial layout selected for final placement.
      auto state = RoutingState::fromLayout(wires, t.layout, env);

      const auto score =
          route<WireDirection::Forward>(block, state, arena, env);
      retain(t.layout, state, score);
      t = std::move(*best);
    });

    Trial* const best = min_element(trials, [](const Trial& a, const Trial& b) {
      return a.score < b.score;
    });

    return {best->layout, best->score};
  }

  /// Route the leading interaction with bounded A* node storage.
  ///
  /// Drain queued states at the limit, then use distance-reducing SWAPs.
  [[nodiscard]] SmallVector<QubitIndexPair>
  search(ArrayRef<QubitIndexPair> window, RoutingState& state, Arena& arena,
         const Environment& env) const {
    const Parameters params{.alpha = options_.alpha, .lambda = options_.lambda};
    arena.reset();
    Node* root = arena.allocate();
    assert(root != nullptr && "expected root allocation to succeed");

    root->initializeRoot(state.layout, env.numProgramQubits);
    if (root->isGoal(window.front(), env.target)) {
      return SmallVector<QubitIndexPair>{};
    }

    const DistanceMatrix distances(env.target);
    SearchFrontier frontier;
    frontier.push(root);

    Node* curr = frontier.pop();
    for (; curr != nullptr; curr = frontier.pop()) {

      // If the currently visited node is a goal node, reconstruct the
      // sequence of SWAPs from this node to the root.

      if (curr->isGoal(window.front(), env.target)) {
        return curr->swaps();
      }
      if (arena.full()) {
        continue;
      }

      // The nonadjacent front sites have disjoint sets of incident edges.
      for (const auto& [q0, q1] = window.front(); const auto prog : {q0, q1}) {
        const auto hw0 = curr->programToHardware[prog];
        env.target.forEachNeighbour(hw0, [&](const QubitIndex hw1) {
          Node* child = arena.allocate();
          if (child == nullptr) {
            return;
          }

          const QubitIndexPair indices(std::minmax(hw0, hw1));
          const auto standalone = env.nativeSwapCost.value_or(1L);
          const auto prefix =
              curr->isRoot() && state.costs && env.nativeSwapCost.has_value()
                  ? state.costs->swapCostAdjustment(indices.first,
                                                    indices.second, standalone)
                  : 0;
          const SwapCandidate candidate{
              .indices = indices,
              .standalone = standalone,
              .prefix = prefix,
          };
          child->initializeChild(curr, candidate);
          if (!frontier.improves(child)) {
            arena.discardLast();
            return;
          }
          child->updatePriority(standalone, window, distances, params);
          frontier.push(child);
        });
      }
    }

    // Fallback to shortest-path swapping, if the budget is exhausted.
    // Greedy completion can cost later gates. Thus, increase the search
    // budget when routing quality matters more than memory use.

    const auto [prog0, prog1] = window.front();
    const auto [hw0, hw1] = state.layout.getHardwareIndices(prog0, prog1);
    const auto path = env.target.shortestPathBetween(hw0, hw1);

    SmallVector<QubitIndexPair> swaps;
    for (size_t i = 0; i < path.size() - 2; ++i) {
      swaps.emplace_back(path[i], path[i + 1]);
    }

    return swaps;
  }

  /// Return the SWAP sequence to move from one layout to another.
  ///
  /// Implements the 4-Approximation algorithm described in arXiv:1602.05150v3.
  [[nodiscard]] SmallVector<QubitIndexPair>
  restore(const Layout<QubitIndex>& from, const Layout<QubitIndex>& to,
          const Environment& env) const {
    if (from == to) {
      return {};
    }
    Layout<QubitIndex> curr(from);
    TokenSwapGraph f(env.target);
    SmallVector<QubitIndexPair> swaps;

    while (true) {
      f.reset();
      f.construct(curr, to);

      if (const auto happy = f.findHappySWAPChain()) {
        for (const auto& swap : *happy) {
          swaps.emplace_back(swap);
          curr.swap(swap.first, swap.second);
        }
        continue;
      }

      // If there are no happy or unhappy swaps anymore,
      // the final placement of every token is reached.

      const auto unhappy = f.findUnhappySWAP();
      if (!unhappy) {
        break;
      }

      swaps.emplace_back(*unhappy);
      curr.swap(unhappy->first, unhappy->second);
    }

    assert(curr == to);

    return swaps;
  }

  /// Return a pair of SWAP sequences to transform two layouts into each other.
  ///
  /// Inspired by the 4-Approximation algorithm described in arXiv:1602.05150v3,
  /// with the key difference that the goal permutation is not static.
  [[nodiscard]] std::tuple<Layout<QubitIndex>, SmallVector<QubitIndexPair>,
                           SmallVector<QubitIndexPair>>
  converge(const Layout<QubitIndex>& lhs, const Layout<QubitIndex>& rhs,
           const Environment& env) {
    if (lhs == rhs) {
      return {lhs, {}, {}};
    }

    std::array layouts{Layout<QubitIndex>(lhs), Layout<QubitIndex>(rhs)};
    std::array graphs{
        TokenSwapGraph(env.target),
        TokenSwapGraph(env.target),
    };
    std::array<SmallVector<QubitIndexPair>, 2> swaps{};

    auto gen = makeMt19937(env.seed);
    std::uniform_int_distribution<int> coin(0, 1);

    while (true) {
      size_t i = 0;
      for (; i < 2; ++i) {
        TokenSwapGraph& f = graphs[i];

        f.reset();
        f.construct(layouts[i], layouts[(i + 1) % 2]);

        if (const auto happy = f.findHappySWAPChain()) {
          for (const auto& swap : *happy) {
            swaps[i].emplace_back(swap);
            layouts[i].swap(swap.first, swap.second);
          }
          break;
        }
      }

      // If we exit early from the loop, we've found a happy SWAP chain.
      if (i != 2) {
        continue;
      }

      // Otherwise, we randomly apply an unhappy SWAP to one of the layouts.
      // If there is no happy or unhappy swaps anymore, the final placement of
      // every token is reached.

      i = coin(gen);

      const auto unhappy = graphs[i].findUnhappySWAP();
      if (!unhappy) {
        break;
      }

      swaps[i].emplace_back(*unhappy);
      layouts[i].swap(unhappy->first, unhappy->second);
    }

    assert(layouts[0] == layouts[1]);

    return {layouts[0], std::move(swaps[0]), std::move(swaps[1])};
  }

  /// Compute a routing-friendly layout compromise between a range of layouts.
  ///
  /// Using the first layout of the range as an anchor, the function repeatedly
  /// nudges the current layout towards the next one using happy SWAP chains.
  /// Inspired by SABRE and to reduce ordering bias, the function performs an
  /// additional backward pass.
  template <typename Range>
  Layout<QubitIndex> driveby(Range layouts, const Environment& env,
                             const size_t niterations = 1) {
    assert(!layouts.empty() && "expected at least one layout");

    TokenSwapGraph f(env.target);
    Layout<QubitIndex> curr(*layouts.begin());

    // Nudge curr towards target by applying a happy SWAP chain.
    const auto merge = [&](const Layout<QubitIndex>& target) {
      f.reset();
      f.construct(curr, target);
      if (const auto happy = f.findHappySWAPChain()) {
        for (const auto& swap : *happy) {
          curr.swap(swap.first, swap.second);
        }
      }
    };

    // Perform multiple rounds of forward and backward drive-by's.
    for (size_t i = 0; i < niterations; ++i) {
      for_each(drop_begin(layouts), merge);
      for_each(drop_begin(reverse(layouts)), merge);
    }

    return curr;
  }

  /// Collect a routing lookahead window of up to `1 + nlookahead` ready
  /// two-qubit gates, while skipping qubit-pair blocks.
  template <WireDirection Direction>
  Window getWindow(Wires wires, const Layout<QubitIndex>& layout,
                   const Boundary<Direction>& boundary) {
    Window window;

    SmallVector<QubitIndexPair> prev;
    SmallVector<QubitIndexPair> next;

    walkProgramGraph<Direction>(
        MutableArrayRef(wires.data(), wires.size()),
        [&](const Frontier& frontier, SmallVectorImpl<Operation*>& released) {
          for (const auto& [op, indices] : frontier) {
            if (indices.size() == 1 &&
                (boundary.operation() == nullptr ||
                 precedes<Direction>(op, boundary.operation()))) {
              released.emplace_back(op);
            }
          }

          if (released.empty()) {
            for (const auto& [op, indices] : frontier) {
              if (boundary.operation() != nullptr &&
                  !precedes<Direction>(op, boundary.operation())) {
                continue;
              }
              if (!isa<BarrierOp>(op) && isa<UnitaryOpInterface>(op)) {
                const auto i0 = indices[0];
                const auto i1 = indices[1];
                const auto prog0 = layout.getProgramIndex(i0);
                const auto prog1 = layout.getProgramIndex(i1);
                const QubitIndexPair gate = std::minmax(prog0, prog1);

                if (!is_contained(prev, gate)) {
                  window.emplace_back(gate);
                  if (window.size() - 1 == options_.nlookahead) {
                    return WalkResult::interrupt();
                  }
                }
                next.emplace_back(gate);
              }

              released.emplace_back(op);
            }

            prev.swap(next);
            next.clear();
          }

          return WalkResult::advance();
        });

    return window;
  }

  /// Both modes leave cursors at the next operation on each physical wire.
  template <RoutingMode Mode>
  static void insertSWAPs(ArrayRef<QubitIndexPair> swaps, RoutingState& state,
                          Statistics& stats, IRRewriter* rewriter) {
    for (const auto& [a, b] : swaps) {
      if (state.costs) {
        state.costs->appendSwap(a, b);
      }

      if constexpr (Mode == RoutingMode::Hot) {
        auto in0 = std::prev(state.wires[a]).qubit();
        auto in1 = std::prev(state.wires[b]).qubit();
        rewriter->setInsertionPointAfterValue(in0);
        auto swap = SWAPOp::create(*rewriter, in0.getLoc(), in0, in1);
        rewriter->replaceAllUsesExcept(in0, swap.getQubit1Out(), swap);
        rewriter->replaceAllUsesExcept(in1, swap.getQubit0Out(), swap);
        state.wires[a] = std::next(WireIterator(swap.getQubit0Out()));
        state.wires[b] = std::next(WireIterator(swap.getQubit1Out()));
      } else {
        std::swap(state.wires[a], state.wires[b]);
      }

      state.layout.swap(a, b);
    }

    stats.nswaps += swaps.size();
  }

  /// Find measurements required by logical quantum work before placement.
  ///
  /// Placement preserves measurement identities and inserts physical routing
  /// before pending operations, so both routing modes use this immutable set.
  static DenseSet<Operation*> findRoutingMeasurements(func::FuncOp func) {
    DenseSet<Operation*> measurements;
    func.walk([&](Block* block) {
      if (block->getOps<MeasureOp>().empty()) {
        return;
      }

      DenseMap<Operation*, SmallVector<Operation*, 2>> predecessors;
      walkOperationDependencies(*block,
                                [&](Operation* before, Operation* after) {
                                  predecessors[after].push_back(before);
                                });

      SetVector<Operation*> required;
      for (Operation& op : *block) {
        if (!isa<MeasureOp, SinkOp, qtensor::InsertOp>(op) &&
            any_of(op.getOperandTypes(),
                   [](Type type) { return isa<QubitType>(type); })) {
          required.insert(&op);
        }
      }
      for (size_t cursor = 0; cursor < required.size(); ++cursor) {
        Operation* op = required[cursor];
        if (isa<MeasureOp>(op)) {
          measurements.insert(op);
        }
        if (auto it = predecessors.find(op); it != predecessors.end()) {
          required.insert(it->second.begin(), it->second.end());
        }
      }
    });
    return measurements;
  }

  /// Advance past executable gates and return the first ready composite.
  ///
  /// Leave wires at non-executable gates, composites, terminal measurements, or
  /// sink-like operations. Backward traversal can exhaust block arguments.
  template <WireDirection Direction>
  std::optional<CompositeUnitary> advance(RoutingState& state,
                                          const Boundary<Direction>& boundary,
                                          const Environment& env) {
    auto& wires = state.wires;
    std::optional<CompositeUnitary> composite;
    // The wire traversal does not follow classical dependencies. Defer a
    // composite until earlier routing work is complete, but let independent
    // composites pass terminal wires. Reverse block order for backward routing.

    const auto defer = [&](Operation* candidate) {
      return any_of(wires, [&](WireIterator& it) {
        if (it == std::default_sentinel) {
          return false;
        }

        Operation* op = it.operation();
        if (op == nullptr || op == candidate) {
          return false;
        }

        // A wire at its traversal boundary has no pending routing work.
        if (std::next(it, WireTraversalTraits<Direction>::stride()) ==
            std::default_sentinel) {
          return false;
        }
        if constexpr (Direction == WireDirection::Forward) {
          if (auto measurement = dyn_cast<MeasureOp>(op);
              measurement && !env.routingMeasurements.contains(measurement)) {
            return false;
          }
          return op->isBeforeInBlock(candidate);
        }

        return candidate->isBeforeInBlock(op);
      });
    };

    // Keep the earliest ready region in block order. Hot placement threads
    // every wire through it, so later regions must wait for its exit layout.

    walkProgramGraph<Direction>(wires, [&](const Frontier& frontier,
                                           SmallVectorImpl<Operation*>&
                                               released) {
      for (const auto& [op, indices] : frontier) {
        if (boundary.operation() != nullptr &&
            precedes<Direction>(boundary.operation(), op)) {
          continue;
        }

        const auto release =
            TypeSwitch<Operation*, bool>(op)
                .Case([](BarrierOp) { return true; })
                .Case([&](UnitaryOpInterface) {
                  if (indices.size() == 1) {
                    return true;
                  }
                  return env.target.areAdjacent(indices[0], indices[1]);
                })
                .template Case<ResetOp, DelayOp>([](auto) { return true; })
                .Case([&](MeasureOp m) {
                  if (Direction == WireDirection::Backward) {
                    return true;
                  }
                  return env.routingMeasurements.contains(m);
                })
                .template Case<AllocOp, StaticOp, qtensor::ExtractOp>(
                    [](auto) { return Direction == WireDirection::Forward; })
                .template Case<SinkOp, qtensor::InsertOp, YieldOp, scf::YieldOp,
                               scf::ConditionOp>(
                    [](auto) { return Direction == WireDirection::Backward; })
                .template Case<IfOp, IndexSwitchOp, scf::ForOp, scf::WhileOp>(
                    [&](auto cf) {
                      if (!defer(cf) &&
                          (!composite ||
                           precedes<Direction>(op, composite->op))) {
                        composite.emplace(op, indices);
                      }
                      return false;
                    })
                .Default([&](auto) { return false; });

        if (release) {
          released.emplace_back(op);

          if (state.costs) {
            SmallVector<size_t, 2> vertices(indices.begin(), indices.end());
            // Frontier indices are in traversal order, not operand order.
            if (auto gate = dyn_cast<UnitaryOpInterface>(op);
                gate && gate.isTwoQubit() &&
                wires[indices[0]].qubit() != gate.getOutputQubit(0)) {
              std::swap(vertices[0], vertices[1]);
            }
            state.costs->append(op, vertices);
          }
        }
      }

      if (released.empty()) {
        return WalkResult::interrupt();
      }

      return WalkResult::advance();
    });

    return composite;
  }

  /// Extends the composite unitary's operation to cover all target qubits by
  /// adding operands for sites outside the composite.
  ///
  /// Keeps the parent cursors at the corresponding physical results.
  void place(CompositeUnitary& composite, RoutingState& parent,
             IRRewriter& rewriter) {
    SmallVector<Value> addons;
    SmallVector<unsigned> resultNumbers(parent.wires.size());

    for (size_t site = 0; site < parent.wires.size(); ++site) {
      WireIterator it(parent.wires[site]);
      if (it.operation() == composite.op) {
        resultNumbers[site] = cast<OpResult>(it.qubit()).getResultNumber();
      } else {
        resultNumbers[site] = composite.op->getNumResults() + addons.size();

        // Thread the value before the next pending operation through the
        // region. Particularly, terminal measurements must remain after the
        // region.

        --it;
        while (it.operation() != nullptr &&
               !it.operation()->isBeforeInBlock(composite.op)) {
          --it;
        }

        addons.push_back(it.qubit());
      }
    }

    composite.op =
        TypeSwitch<Operation*, Operation*>(composite.op)
            .Case<scf::ForOp, scf::WhileOp, IfOp, IndexSwitchOp>(
                [&](auto op) { return extend(op, addons, rewriter); });
    composite.indices = to_vector(llvm::seq(parent.wires.size()));

    for (auto [site, result] : enumerate(resultNumbers)) {
      parent.wires[site] = WireIterator(composite.op->getResult(result));
    }
  }

  /// Return `values` with only the qubit entries realigned according to the
  /// given permutation of hardware indices.
  static SmallVector<Value> realignQubitValues(ValueRange values,
                                               ArrayRef<QubitIndex> perm,
                                               const RoutingState& bundle) {
    SmallVector<Value> realigned(values);
    size_t qubitIndex = 0;
    for (Value& value : realigned) {
      if (isa<QubitType>(value.getType())) {
        value = std::prev(bundle.wires[perm[qubitIndex++]]).qubit();
      }
    }
    assert(qubitIndex == perm.size());
    return realigned;
  }

  /// Destination of each physical slot after a layout change.
  static SmallVector<QubitIndex> sitePermutation(const Layout<QubitIndex>& from,
                                                 const Layout<QubitIndex>& to) {
    SmallVector<QubitIndex> permutation(from.nHardwareQubits());
    for (size_t site = 0; site < permutation.size(); ++site) {
      permutation[site] = to.getHardwareIndex(from.getProgramIndex(site));
    }
    return permutation;
  }

  static void permuteWires(SmallVectorImpl<WireIterator>& wires,
                           ArrayRef<QubitIndex> permutation) {
    Wires reordered(wires.size());
    for (size_t site = 0; site < wires.size(); ++site) {
      reordered[permutation[site]] = wires[site];
    }
    wires = std::move(reordered);
  }

  /// Capture uses before rebinding so permutation cycles are safe.
  static void realignQubitUses(ValueRange values, ArrayRef<QubitIndex> sites,
                               ArrayRef<QubitIndex> permutation,
                               IRRewriter& rewriter) {
    auto qubits = getQubitValues(values);
    SmallVector<Value> atSite(permutation.size());
    for (auto [site, qubit] : llvm::zip_equal(sites, qubits)) {
      atSite[site] = qubit;
    }
    SmallVector<std::pair<OpOperand*, Value>> replacements;
    for (auto [site, qubit] : llvm::zip_equal(sites, qubits)) {
      replacements.emplace_back(&*qubit.getUses().begin(),
                                atSite[permutation[site]]);
    }
    for (auto [use, value] : replacements) {
      rewriter.modifyOpInPlace(use->getOwner(), [&] { use->set(value); });
    }
  }

  /// Construct child states, route their bodies, reconcile layouts, then
  /// publish the physical result order to the parent.
  template <WireDirection Direction, RoutingMode Mode>
  Statistics routeComposite(const CompositeUnitary& composite,
                            RoutingState& parent, Arena& arena,
                            const Environment& env, IRRewriter* rewriter) {
    const auto& [op, indices] = composite;
    if (parent.costs) {
      parent.costs->flush();
    }

    SmallVector<QubitIndex> resultSites(op->getNumResults());
    for (size_t site : indices) {
      resultSites[cast<OpResult>(parent.wires[site].qubit())
                      .getResultNumber()] = site;
    }

    SmallVector<QubitIndex> sites;
    for (auto result : op->getResults()) {
      if (isa<QubitType>(result.getType())) {
        sites.push_back(resultSites[result.getResultNumber()]);
      }
    }
    assert(sites.size() == indices.size());

    Statistics totalStats;

    // RoutingState exceeds LLVM's size limit for default inline capacity.
    SmallVector<RoutingState, 0> children;
    children.reserve(op->getNumRegions());

    for (auto [index, region] : enumerate(op->getRegions())) {
      auto& child = children.emplace_back(Wires(env.target.numSites()),
                                          parent.layout, env);

      auto roots =
          getQubitValues(Direction == WireDirection::Forward
                             ? ValueRange(region.front().getArguments())
                             : getYieldedValues(region.front()));
      for (auto [site, root] : zip_equal(sites, roots)) {
        child.wires[site] = WireIterator(root);
      }

      if (isa<scf::WhileOp>(op) && index == 1) {
        // The before-region exit places the after region and loop results.
        child.layout = children[0].layout;
        const auto permutation = sitePermutation(parent.layout, child.layout);
        if constexpr (Mode == RoutingMode::Hot) {
          realignQubitUses(region.front().getArguments(), sites, permutation,
                           *rewriter);
        } else {
          permuteWires(child.wires, permutation);
        }
      }

      totalStats.merge(
          route<Direction, Mode>(region.front(), child, arena, env, rewriter));
    }

    Layout<QubitIndex> exit =
        TypeSwitch<Operation*, Layout<QubitIndex>>(op)
            .Case([&](scf::ForOp) {
              insertSWAPs<Mode>(restore(children[0].layout, parent.layout, env),
                                children[0], totalStats, rewriter);
              return parent.layout;
            })
            .Case([&](scf::WhileOp) {
              insertSWAPs<Mode>(restore(children[1].layout, parent.layout, env),
                                children[1], totalStats, rewriter);
              return children[0].layout;
            })
            .Case([&](IfOp) {
              const auto [layout, first, second] =
                  converge(children[0].layout, children[1].layout, env);
              insertSWAPs<Mode>(first, children[0], totalStats, rewriter);
              insertSWAPs<Mode>(second, children[1], totalStats, rewriter);
              return layout;
            })
            .Case([&](IndexSwitchOp) {
              auto layout = driveby(map_range(children,
                                              [](const RoutingState& child)
                                                  -> const Layout<QubitIndex>& {
                                                return child.layout;
                                              }),
                                    env);
              for (auto& child : children) {
                insertSWAPs<Mode>(restore(child.layout, layout, env), child,
                                  totalStats, rewriter);
              }
              return layout;
            });

    for (auto [region, child] : zip_equal(op->getRegions(), children)) {
      if (parent.costs) {
        parent.costs->merge(*child.costs);
      }

      if constexpr (Mode == RoutingMode::Hot) {
        auto* terminator = region.front().getTerminator();
        auto values =
            realignQubitValues(getYieldedValues(region.front()), sites, child);

        rewriter->modifyOpInPlace(terminator, [&] {
          if (auto condition = dyn_cast<scf::ConditionOp>(terminator)) {
            condition.getArgsMutable().assign(values);
          } else {
            terminator->setOperands(values);
          }
        });

        reorderTopologically(region.front(), *rewriter);
      }
    }

    const auto permutation = sitePermutation(parent.layout, exit);
    if constexpr (Mode == RoutingMode::Hot) {
      realignQubitUses(op->getResults(), sites, permutation, *rewriter);
    } else {
      permuteWires(parent.wires, permutation);
    }
    parent.layout = std::move(exit);
    return totalStats;
  }

  /// Advance executable operations, route ready regions, or search for SWAPs
  /// that release the next interaction.
  ///
  /// Finish terminal measurements last.
  template <WireDirection Direction, RoutingMode Mode = RoutingMode::Cold>
    requires(Mode != RoutingMode::Hot || Direction == WireDirection::Forward)
  Statistics route(Block& block, RoutingState& state, Arena& arena,
                   const Environment& env, IRRewriter* rewriter = nullptr) {
    if (state.costs) {
      state.costs->reset(Direction);
    }

    Statistics stats;
    Boundary<Direction> boundary(block);

    while (true) {
      auto composite = advance<Direction>(state, boundary, env);
      if (composite) {
        assert(composite->op == boundary.operation());
        boundary.advance();

        if constexpr (Mode == RoutingMode::Hot) {
          place(*composite, state, *rewriter);
        }

        stats.merge(routeComposite<Direction, Mode>(*composite, state, arena,
                                                    env, rewriter));

        for (auto& wire : state.wires) {
          if (wire != std::default_sentinel &&
              wire.operation() == composite->op) {
            std::ranges::advance(wire,
                                 WireTraversalTraits<Direction>::stride());
          }
        }
      } else {
        const auto window =
            getWindow<Direction>(state.wires, state.layout, boundary);
        if (window.empty()) {
          break;
        }

        const auto swaps = search(window, state, arena, env);
        insertSWAPs<Mode>(swaps, state, stats, rewriter);
      }
    }

    if constexpr (Direction == WireDirection::Forward) {
      for (auto [site, wire] : enumerate(state.wires)) {
        while (wire != std::default_sentinel &&
               isa_and_nonnull<MeasureOp>(wire.operation())) {
          if (state.costs) {
            const std::array vertex{site};
            state.costs->append(wire.operation(), vertex);
          }
          ++wire;
        }
      }
    }

    return stats;
  }
};

} // namespace

static FailureOr<func::FuncOp> validatePlacementInput(ModuleOp moduleOp) {
  if (failed(verifyLinearity(moduleOp)) ||
      failed(mqt::verifyEntryBlockQuantumAllocations(moduleOp))) {
    return failure();
  }
  auto func = mqt::getEntryPoint(moduleOp);
  if (!func) {
    return moduleOp.emitError("does not contain an entry point function");
  }
  return func;
}

static LogicalResult validateMappingOptions(ModuleOp moduleOp,
                                            const MappingPassOptions& options) {
  if (!std::isfinite(options.alpha) || options.alpha <= 0 ||
      options.ntrials == 0) {
    return moduleOp.emitError(
        "mapping requires finite alpha > 0, niterations >= 0, and ntrials > 0");
  }
  return success();
}

namespace {

struct PlacementPass final : impl::PlacementPassBase<PlacementPass> {
  using PlacementPassBase::PlacementPassBase;

protected:
  void runOnOperation() override {
    auto moduleOp = getOperation();
    const auto& selectedPatterns = patterns.getValue();
    if (selectedPatterns != "none" && selectedPatterns != "auto" &&
        selectedPatterns != "small" && selectedPatterns != "extended") {
      moduleOp.emitError(
          "placement patterns must be none, auto, small, or extended");
      signalPassFailure();
      return;
    }
    const MappingPassOptions options{
        .nlookahead = nlookahead,
        .alpha = alpha,
        .lambda = lambda,
        .niterations = niterations,
        .ntrials = ntrials,
        .seed = seed,
        .searchMemoryLimit = searchMemoryLimit,
    };
    if (failed(validateMappingOptions(moduleOp, options))) {
      signalPassFailure();
      return;
    }
    auto func = validatePlacementInput(moduleOp);
    if (failed(func)) {
      signalPassFailure();
      return;
    }
    if (!needsPlacement(*func)) {
      return;
    }
    const auto& targetAnalysis = getAnalysis<TargetEnvironmentAnalysis>();
    if (!targetAnalysis) {
      moduleOp.emitError() << "expected a valid mqt.target_env: "
                           << targetAnalysis.error();
      signalPassFailure();
      return;
    }
    const auto& target = targetAnalysis.environment().target();
    if (target.connectivityKind() ==
        CompilerTarget::Connectivity::Kind::Explicit) {
      if (failed(validateRoutingOperations(*func)) ||
          failed(Mapping(getContext(), options, selectedPatterns)
                     .place(*func, target))) {
        signalPassFailure();
      }
      return;
    }

    IRRewriter rewriter(&getContext());
    if (targetAnalysis.environment().supportsIndexedQubits()) {
      if (failed(placeIndexedAllocations(*func, target, rewriter))) {
        signalPassFailure();
      }
      return;
    }
    const auto computation = discoverComputation(*func);
    if (failed(computation) ||
        failed(checkCapacity(*func, target, *computation))) {
      signalPassFailure();
      return;
    }
    const auto layout = Layout<QubitIndex>::identity(computation->wires.size());
    if (failed(applyPlacement(func->getFunctionBody(), target, layout,
                              *computation, rewriter))) {
      signalPassFailure();
    }
  }
};

struct MappingPass final : impl::MappingPassBase<MappingPass> {
  using MappingPassBase::MappingPassBase;

protected:
  void runOnOperation() override {
    auto moduleOp = getOperation();
    const MappingPassOptions options{
        .nlookahead = nlookahead,
        .alpha = alpha,
        .lambda = lambda,
        .niterations = niterations,
        .ntrials = ntrials,
        .seed = seed,
        .searchMemoryLimit = searchMemoryLimit,
    };
    if (failed(validateMappingOptions(moduleOp, options))) {
      signalPassFailure();
      return;
    }
    auto func = validatePlacementInput(moduleOp);
    if (failed(func)) {
      signalPassFailure();
      return;
    }
    const auto& targetAnalysis = getAnalysis<TargetEnvironmentAnalysis>();
    if (!targetAnalysis) {
      moduleOp.emitError() << "expected a valid mqt.target_env: "
                           << targetAnalysis.error();
      signalPassFailure();
      return;
    }
    const auto& target = targetAnalysis.environment().target();
    if (target.connectivityKind() !=
        CompilerTarget::Connectivity::Kind::Explicit) {
      moduleOp.emitError("expected an explicit target topology");
      signalPassFailure();
      return;
    }
    if (!needsPlacement(*func) && func->getOps<StaticOp>().empty() &&
        !moduleOp->hasAttr(mqt::kPlacementOrderAttr)) {
      return;
    }
    if (failed(validateRoutingOperations(*func))) {
      signalPassFailure();
      return;
    }
    auto swaps = Mapping(getContext(), options).map(*func, target);
    if (failed(swaps)) {
      signalPassFailure();
      return;
    }
    numSwaps += *swaps;
  }
};

} // namespace

} // namespace mlir::qco
