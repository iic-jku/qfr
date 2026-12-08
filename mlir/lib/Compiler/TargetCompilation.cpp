/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Compiler/TargetCompilation.h"

#include "mqt/Compiler/Programs.h"
#include "mqt/Compiler/Target.h"
#include "mqt/Compiler/TargetEnvironment.h"
#include "mqt/Dialect/MQT/IR/MQTAttributes.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/MQT/IR/QubitLayout.h"
#include "mqt/Dialect/MQT/Transforms/Passes.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/QCOUtils.h"
#include "mqt/Dialect/QCO/Transforms/Mapping/Mapping.h"
#include "mqt/Dialect/QCO/Transforms/Passes.h"
#include "mqt/Dialect/QTensor/IR/QTensorOps.h"
#include "mqt/Dialect/QTensor/Transforms/Passes.h"
#include "mqt/Support/Passes.h"

#include "ResonatorRouting.h"

#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/WalkResult.h"
#include "mlir/Transforms/Passes.h"

#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/EquivalenceClasses.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/Threading.h"

#include <algorithm>
#include <cinttypes>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <numeric>
#include <optional>
#include <set>
#include <system_error>
#include <utility>
#include <vector>

namespace mlir {

static llvm::Expected<CompilerTarget>
projectPlacementTarget(const CompilerTarget& target,
                       ArrayRef<CompilerTarget::SiteId> computational,
                       ArrayRef<CompilerTarget::SiteId> placeable) {
  DenseSet<CompilerTarget::SiteId> selected(placeable.begin(), placeable.end());
  std::set<CompilerTarget::Coupling> edges;
  for (const auto& edge : target.couplings()) {
    if (selected.contains(edge.first) && selected.contains(edge.second)) {
      edges.insert(edge);
    }
  }
  std::set<CompilerTarget::Coupling> virtualPairs;
  forEachVirtualCZ(target, computational, [&](auto a, auto b, auto, bool) {
    if (!selected.contains(a) || !selected.contains(b)) {
      return;
    }
    virtualPairs.emplace(a, b);
    virtualPairs.emplace(b, a);
    edges.emplace(a, b);
  });
  if (target.connectivityKind() !=
      CompilerTarget::Connectivity::Kind::AllToAll) {
    llvm::EquivalenceClasses<CompilerTarget::SiteId> components;
    for (const auto site : placeable) {
      components.insert(site);
    }
    for (const auto& [a, b] : edges) {
      components.unionSets(a, b);
    }
    llvm::SmallDenseSet<CompilerTarget::SiteId> visited;
    auto largest = placeable.front();
    size_t largestSize = 0;
    for (const auto site : placeable) {
      if (visited.insert(components.getLeaderValue(site)).second) {
        const auto size = llvm::range_size(components.members(site));
        if (size > largestSize) {
          largest = site;
          largestSize = size;
        }
      }
    }
    for (const auto site : placeable) {
      if (!components.isEquivalent(largest, site)) {
        selected.erase(site);
      }
    }
    std::erase_if(edges, [&](const auto& edge) {
      return !selected.contains(edge.first) || !selected.contains(edge.second);
    });
  }
  std::vector<CompilerTarget::Site> sites;
  for (const auto& site : target.sites()) {
    if (selected.contains(site.id())) {
      sites.push_back(site);
    }
  }
  using Capability = CompilerTarget::OperationCapability;
  std::vector<Capability> operations;
  for (const auto& op : target.operations()) {
    if (op.arity().value() > selected.size()) {
      continue;
    }
    std::vector<CompilerTarget::SiteTuple> tuples;
    for (const auto& tuple : op.siteTuples()) {
      if (llvm::all_of(tuple.sites(),
                       [&](auto site) { return selected.contains(site); })) {
        tuples.push_back(tuple);
      }
    }
    if (!op.siteTuples().empty() && tuples.empty()) {
      continue;
    }
    operations.push_back(llvm::cantFail(Capability::create(
        op.name().str(), op.arity(), op.numParameters(), std::move(tuples),
        op.duration(), op.fidelity(),
        {op.fixedParameters().begin(), op.fixedParameters().end()},
        op.canonicalName().str(),
        {op.parameterBounds().begin(), op.parameterBounds().end()})));
  }
  std::vector<CompilerTarget::SiteTuple> virtualCZs;
  for (const auto& [a, b] : virtualPairs) {
    if (selected.contains(a) && selected.contains(b)) {
      virtualCZs.push_back(
          llvm::cantFail(CompilerTarget::SiteTuple::create({a, b})));
    }
  }
  if (!virtualCZs.empty()) {
    const auto* const nativeCZ =
        llvm::find_if(target.operations(), [](const auto& op) {
          return op.canonicalName() == "cz" &&
                 op.arity() == Capability::Arity::fixed(2) &&
                 op.numParameters() == 0;
        });
    const auto spelling =
        nativeCZ == target.operations().end() ? "cz" : nativeCZ->name();
    operations.push_back(llvm::cantFail(
        Capability::create(spelling.str(), 2, 0, std::move(virtualCZs),
                           std::nullopt, std::nullopt, {}, "cz")));
  }
  const std::vector<CompilerTarget::Coupling> couplings(edges.begin(),
                                                        edges.end());
  const auto connectivity =
      target.connectivityKind() == CompilerTarget::Connectivity::Kind::AllToAll
          ? CompilerTarget::Connectivity::allToAll()
          : CompilerTarget::Connectivity::fromCouplings(couplings);
  const auto native =
      CompilerTarget::NativeOperations::fromOperations(operations);
  return target.name() ? CompilerTarget::create(target.name()->str(),
                                                std::move(sites), connectivity,
                                                native, target.durationUnit())
                       : CompilerTarget::create(std::move(sites), connectivity,
                                                native, target.durationUnit());
}

static llvm::Expected<CompilerTarget>
placementTarget(const CompilerTarget& target,
                ArrayRef<CompilerTarget::SiteId> candidates) {
  if (candidates.empty()) {
    return llvm::createStringError(
        std::errc::invalid_argument,
        "no site supports the operations required for qubit placement");
  }
  auto projected = projectPlacementTarget(target, candidates, candidates);
  if (!projected || projected->synthesisBasis()) {
    return projected;
  }
  // Removing an incompletely calibrated site can split the routing graph.
  // Reconsider the original candidates before selecting a connected component.
  const auto calibrated = target.singleQubitSynthesisSites(candidates);
  if (calibrated.empty() || calibrated.size() == candidates.size()) {
    return projected;
  }
  return projectPlacementTarget(target, candidates, calibrated);
}

static llvm::Expected<std::optional<CompilerTarget>>
createRoutingTarget(ModuleOp moduleOp, const CompilerTarget& physical) {
  if (!physical.hasDeviceConstraints()) {
    return std::nullopt;
  }
  auto candidates = physical.placeableSiteSubset();
  if (!candidates) {
    return std::nullopt;
  }
  const QuantumProgramAnalysis program(moduleOp);
  if (program.info().numQubits == 0) {
    return std::nullopt;
  }
  auto routing = placementTarget(physical, *candidates);
  if (!routing) {
    return routing.takeError();
  }
  for (const auto index : program.info().staticQubits) {
    const auto site = static_cast<CompilerTarget::SiteId>(index);
    if (physical.vertexForSite(site) && !routing->vertexForSite(site)) {
      return llvm::createStringError(
          std::errc::invalid_argument,
          "static site %" PRIu64 " is unavailable for qubit placement", index);
    }
  }
  return *routing;
}

// Keep the physical target and payload on the module while passes route.
static llvm::Expected<TargetEnvironment>
attachRoutingTarget(ModuleOp moduleOp, const TargetEnvironment& physical,
                    mqt::TargetEnvAttr original) {
  auto routing = createRoutingTarget(moduleOp, physical.target());
  if (!routing) {
    return routing.takeError();
  }
  if (!*routing) {
    return physical;
  }
  moduleOp->setAttr(mqt::TargetEnvAttr::name,
                    original.withRoutingTarget(
                        (*routing)->materialize(*moduleOp.getContext())));
  return TargetEnvironment(**routing, physical.payloadSpecification());
}

/// Retain source order before cleanup removes idle inputs or shrinks tensors.
static LogicalResult prepareLayout(ModuleOp moduleOp,
                                   const TargetEnvironment& environment) {
  const auto& target = environment.target();
  auto entry = mqt::getEntryPoint(moduleOp);
  if (!entry || !llvm::hasSingleElement(entry.getBody()) ||
      llvm::any_of(entry.getArgumentTypes(), qco::isLinearQubitType)) {
    moduleOp->removeAttr(mqt::kSourceQubitCountAttr);
    return success();
  }
  SmallVector<std::pair<Operation*, size_t>> roots;
  size_t count = 0;
  bool invalid = false;
  const auto result = moduleOp.walk([&](Operation* op) {
    if (op->hasAttr(mqt::kSourceQubitIndicesAttr)) {
      op->emitError("layout preparation requires input without source tags");
      invalid = true;
      return WalkResult::interrupt();
    }
    if (!isa<qco::AllocOp, qtensor::AllocOp>(op)) {
      return WalkResult::advance();
    }
    if (op->getBlock() != &entry.getBody().front()) {
      return WalkResult::interrupt();
    }
    size_t size = 1;
    if (auto tensor = dyn_cast<qtensor::AllocOp>(op)) {
      const auto extent = getConstantIntValue(tensor.getSize());
      if (!extent || *extent <= 0) {
        return WalkResult::interrupt();
      }
      size = static_cast<size_t>(*extent);
    }
    if (size > target.numSites() - count) {
      return WalkResult::interrupt();
    }
    roots.emplace_back(op, size);
    count += size;
    return WalkResult::advance();
  });
  if (invalid) {
    return failure();
  }
  moduleOp->removeAttr(mqt::kSourceQubitCountAttr);
  if (result.wasInterrupted() || count == 0) {
    return success();
  }
  Builder builder(moduleOp.getContext());
  int64_t offset = 0;
  for (auto [op, size] : roots) {
    SmallVector<int64_t> indices(size);
    std::iota(indices.begin(), indices.end(), offset);
    offset += static_cast<int64_t>(size);
    op->setAttr(mqt::kSourceQubitIndicesAttr,
                builder.getDenseI64ArrayAttr(indices));
  }
  moduleOp->setAttr(mqt::kSourceQubitCountAttr,
                    builder.getI64IntegerAttr(static_cast<int64_t>(count)));
  return success();
}

/// Accept only a circuit-wire layout that placement can compose.
static LogicalResult verifyInputLayout(ModuleOp moduleOp) {
  if (!moduleOp->hasAttr(mqt::kLayoutAttr)) {
    return success();
  }
  auto count = moduleOp->getAttrOfType<IntegerAttr>(mqt::kSourceQubitCountAttr);
  if (!count) {
    return moduleOp.emitError("only programs with allocated qubits can compose "
                              "an attached layout; discard it");
  }
  return mqt::getCircuitLayout(moduleOp, count.getInt());
}

static void populateTargetPreparationCleanup(OpPassManager& pm) {
  // The module cleanup owns canonicalization and dead symbols.
  pm.addPass(createInlinerPass({}, [](OpPassManager&) {}));
  // Defer tensor shrinking until decomposition and placement.
  populateQCOCleanupPipeline(pm, /*shrinkQubitTensors=*/false);
}

namespace {

class RoutePlacedQubitsPass
    : public PassWrapper<RoutePlacedQubitsPass, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(RoutePlacedQubitsPass)

  explicit RoutePlacedQubitsPass(qco::MappingPassOptions options)
      : options_(options) {}

  void getDependentDialects(DialectRegistry& registry) const override {
    qco::createMappingPass(options_)->getDependentDialects(registry);
  }

protected:
  void runOnOperation() override {
    // Preplaced input keeps its sites and target-native higher-arity gates.
    if (!getOperation()->hasAttr(mqt::kPlacementOrderAttr)) {
      return;
    }
    OpPassManager pipeline(ModuleOp::getOperationName());
    pipeline.addPass(qco::createMappingPass(options_));
    if (failed(runPipeline(pipeline, getOperation()))) {
      signalPassFailure();
    }
  }

private:
  qco::MappingPassOptions options_;
};
enum class TargetSource : uint8_t { Explicit, Attached };

class PrepareTargetCompilationPass
    : public PassWrapper<PrepareTargetCompilationPass,
                         OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PrepareTargetCompilationPass)

  explicit PrepareTargetCompilationPass(
      TargetEnvironment environment, bool allToAllOnly = false,
      const MappingOptions& mapping = {},
      TargetSource source = TargetSource::Explicit)
      : environment_(std::move(environment)), mapping_(mapping),
        allToAllOnly_(allToAllOnly), source_(source) {}

protected:
  void runOnOperation() override {
    if (getOperation()->hasAttr(mqt::kPlacementOrderAttr)) {
      getOperation().emitError("discard existing placement order before target "
                               "compilation");
      signalPassFailure();
      return;
    }
    if (mapping_.trials == 0) {
      getOperation().emitError("mapping trials must be greater than zero");
      signalPassFailure();
      return;
    }
    if (mapping_.placementRanking != "none" &&
        mapping_.placementRanking != "direct" &&
        mapping_.placementRanking != "patterns") {
      getOperation().emitError(
          "placement ranking must be none, direct, or patterns");
      signalPassFailure();
      return;
    }
    const auto& target = environment_.target();
    if (target.nativeOperationsKind() ==
            CompilerTarget::NativeOperations::Kind::Explicit &&
        !target.synthesisBasis()) {
      getOperation().emitError(
          "target compilation requires a single-qubit synthesis basis");
      signalPassFailure();
      return;
    }
    if (failed(mqt::verifyEntryBlockQuantumAllocations(getOperation()))) {
      signalPassFailure();
      return;
    }
    bool hasStatic = false;
    const auto staticSites = getOperation().walk([&](qco::StaticOp op) {
      hasStatic = true;
      const auto site = static_cast<CompilerTarget::SiteId>(op.getIndex());
      if (environment_.target().vertexForSite(site)) {
        return WalkResult::advance();
      }
      if (!target.hasDeviceConstraints()) {
        op.emitError("gate-set synthesis requires allocated program qubits");
      } else {
        op.emitError() << "target does not contain static site " << site;
      }
      return WalkResult::interrupt();
    });
    if (staticSites.wasInterrupted()) {
      signalPassFailure();
      return;
    }
    if (allToAllOnly_ &&
        environment_.target().connectivityKind() !=
            CompilerTarget::Connectivity::Kind::AllToAll &&
        !hasStatic) {
      getOperation().emitError(
          "target synthesis requires all-to-all connectivity; use target "
          "compilation for routing");
      signalPassFailure();
      return;
    }
    if (source_ == TargetSource::Explicit) {
      getAnalysis<TargetEnvironmentAnalysis>().initialize(environment_);
    }
    auto result = getOperation().walk([](Operation* operation) {
      if (operation->getNumSuccessors() == 0) {
        return WalkResult::advance();
      }
      operation->emitError(
          "target compilation requires structured QCO/SCF input; normalize "
          "CFG branches before compilation");
      return WalkResult::interrupt();
    });
    if (result.wasInterrupted()) {
      signalPassFailure();
      return;
    }
    if (!target.hasDeviceConstraints()) {
      auto entry = mqt::getEntryPoint(getOperation());
      if (!entry || !entry.getBody().hasOneBlock() ||
          llvm::any_of(entry.getArgumentTypes(), qco::isLinearQubitType)) {
        getOperation().emitError(
            "gate-set synthesis requires fixed-width entry-block allocations");
        signalPassFailure();
        return;
      }
      const auto allocations = getOperation().walk([&](Operation* op) {
        if (!isa<qco::AllocOp, qtensor::AllocOp>(op)) {
          return WalkResult::advance();
        }
        if (op->getBlock() != &entry.getBody().front()) {
          op->emitError("gate-set synthesis requires entry-block allocations");
          return WalkResult::interrupt();
        }
        if (auto tensor = dyn_cast<qtensor::AllocOp>(op)) {
          const auto extent = getConstantIntValue(tensor.getSize());
          if (!extent || *extent < 0) {
            tensor.emitError(
                "gate-set synthesis requires fixed-width allocations");
            return WalkResult::interrupt();
          }
        }
        return WalkResult::advance();
      });
      if (allocations.wasInterrupted()) {
        signalPassFailure();
        return;
      }
    } else if (hasStatic) {
      getOperation()->removeAttr(mqt::kSourceQubitCountAttr);
    } else if (failed(prepareLayout(getOperation(), environment_))) {
      signalPassFailure();
      return;
    }
    if (failed(verifyInputLayout(getOperation()))) {
      signalPassFailure();
    }
  }

private:
  TargetEnvironment environment_;
  MappingOptions mapping_;
  bool allToAllOnly_;
  TargetSource source_;
};

class PrepareStagedTargetCompilationPass final
    : public PassWrapper<PrepareStagedTargetCompilationPass,
                         OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(
      PrepareStagedTargetCompilationPass)

  [[nodiscard]] StringRef getArgument() const override {
    return "mqt-target-prepare";
  }
  [[nodiscard]] StringRef getDescription() const override {
    return "Prepare source wire order and the routing target for custom QCO "
           "compilation";
  }

  void getDependentDialects(DialectRegistry& registry) const override {
    registry.insert<mqt::MQTDialect>();
    OpPassManager pm(ModuleOp::getOperationName());
    populateTargetPreparationCleanup(pm);
    pm.getDependentDialects(registry);
  }

protected:
  void runOnOperation() override {
    auto moduleOp = getOperation();
    const auto original =
        moduleOp->getAttrOfType<mqt::TargetEnvAttr>(mqt::TargetEnvAttr::name);
    if (original && original.getRoutingTarget()) {
      moduleOp.emitError("target compilation is already prepared");
      signalPassFailure();
      return;
    }
    const auto& analysis = getAnalysis<TargetEnvironmentAnalysis>();
    if (!analysis) {
      moduleOp.emitError() << "expected a valid mqt.target_env: "
                           << analysis.error();
      signalPassFailure();
      return;
    }
    auto working =
        attachRoutingTarget(moduleOp, analysis.environment(), original);
    if (!working) {
      moduleOp.emitError() << llvm::toString(working.takeError());
      signalPassFailure();
      return;
    }
    OpPassManager pm(ModuleOp::getOperationName());
    pm.addPass(std::make_unique<PrepareTargetCompilationPass>(
        *working, false, MappingOptions{}, TargetSource::Attached));
    populateTargetPreparationCleanup(pm);
    if (failed(runPipeline(pm, moduleOp))) {
      moduleOp->setAttr(mqt::TargetEnvAttr::name, original);
      signalPassFailure();
    }
  }
};

class FinalizeStagedTargetCompilationPass final
    : public PassWrapper<FinalizeStagedTargetCompilationPass,
                         OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(
      FinalizeStagedTargetCompilationPass)

  [[nodiscard]] StringRef getArgument() const override {
    return "mqt-target-finalize";
  }
  [[nodiscard]] StringRef getDescription() const override {
    return "Synthesize native QCO operations, verify conformance, and restore "
           "the execution target";
  }

  void getDependentDialects(DialectRegistry& registry) const override {
    OpPassManager pm(ModuleOp::getOperationName());
    qco::populateTargetNativeSynthesisPipeline(pm);
    pm.getDependentDialects(registry);
  }

protected:
  void runOnOperation() override {
    auto moduleOp = getOperation();
    const auto environment =
        moduleOp->getAttrOfType<mqt::TargetEnvAttr>(mqt::TargetEnvAttr::name);
    OpPassManager pm(ModuleOp::getOperationName());
    qco::populateTargetNativeSynthesisPipeline(pm);
    if (failed(runPipeline(pm, moduleOp))) {
      signalPassFailure();
      return;
    }
    if (environment && environment.getRoutingTarget()) {
      moduleOp->setAttr(mqt::TargetEnvAttr::name,
                        environment.withRoutingTarget({}));
    }
  }
};

} /* namespace */

/// Borrow before placement while allocations still prove clean states.
static void populateDecompositionAndPlacement(OpPassManager& pm,
                                              const CompilerTarget& target) {
  const bool needsSites =
      target.connectivityKind() ==
          CompilerTarget::Connectivity::Kind::AllToAll &&
      llvm::any_of(target.operations(), [](const auto& capability) {
        return !capability.siteTuples().empty() &&
               capability.arity().value() >= 3;
      });
  if (!needsSites) {
    pm.addPass(qco::createDecomposeMultiControlled(target));
  }
  if (!target.hasDeviceConstraints()) {
    return;
  }
  // Drop unused slots before placement checks target capacity.
  pm.addPass(mqt::createRemoveUnusedQubits());
  pm.addPass(qtensor::createShrinkQTensorToFitPass());
  // Source SWAPs before later interactions can already route explicit graphs.
  pm.addPass(qco::createElidePermutations({
      .terminalOnly = target.connectivityKind() ==
                      CompilerTarget::Connectivity::Kind::Explicit,
  }));
  if (target.connectivityKind() ==
      CompilerTarget::Connectivity::Kind::AllToAll) {
    pm.addPass(qco::createPlacementPass());
  }
  if (needsSites) {
    pm.addPass(qco::createDecomposeMultiControlled(target));
  }
}

static void populateTargetCompilationPipeline(
    OpPassManager& pm, const TargetEnvironment& environment,
    const MappingOptions& mapping, TargetSource source) {
  pm.addPass(std::make_unique<PrepareTargetCompilationPass>(environment, false,
                                                            mapping, source));
  const auto& target = environment.target();
  populateTargetPreparationCleanup(pm);
  pm.addPass(qco::createCombineControlledGates(target));
  pm.addPass(mqt::createSimplifyQuantum());
  // Eliminate identity loops before unrolling applies its clone budget.
  pm.addPass(createCanonicalizerPass());
  pm.addPass(createSCCPPass());
  pm.addPass(qco::createUnrollLoopsForPayload());
  pm.addPass(createSCCPPass());
  // Unrolling exposes static register indices and tensor slots.
  populateQCOCleanupPipeline(pm, /*shrinkQubitTensors=*/false);
  pm.addPass(qco::createLegalizeControlFlow());
  populateDecompositionAndPlacement(pm, target);
  pm.addPass(qco::createFuseTwoQubitGates(target));
  // U fusion shrinks runs before routing. Other bases can expand symbolic
  // runs, so emit them once during native synthesis, after cleanup.
  if (const auto basis = target.synthesisBasis();
      basis && basis->singleQubit == CompilerTarget::SingleQubitBasis::U) {
    pm.addPass(qco::createFuseSingleQubitUnitaryRuns(target));
  }
  // Keep native controlled U bodies; distribute other composites for lowering.
  pm.addPass(mqt::createUnrollModifiers());
  switch (target.connectivityKind()) {
  case CompilerTarget::Connectivity::Kind::Explicit: {
    qco::MappingPassOptions mappingOptions;
    if (mapping.trials) {
      mappingOptions.ntrials = *mapping.trials;
    }
    mappingOptions.niterations = mapping.iterations;
    mappingOptions.nlookahead = mapping.lookahead;
    mappingOptions.searchMemoryLimit = mapping.searchMemoryLimit;
    qco::PlacementPassOptions placementOptions;
    placementOptions.ntrials = mappingOptions.ntrials;
    placementOptions.niterations = mappingOptions.niterations;
    placementOptions.nlookahead = mappingOptions.nlookahead;
    placementOptions.searchMemoryLimit = mappingOptions.searchMemoryLimit;
    pm.addPass(qco::createPlacementPass(placementOptions));
    pm.addPass(std::make_unique<RoutePlacedQubitsPass>(mappingOptions));
    break;
  }
  case CompilerTarget::Connectivity::Kind::AllToAll:
    break;
  }
  qco::populateTargetNativeSynthesisPipeline(pm, mapping.placementRanking,
                                             &target);
}

static void populateTargetSynthesisPipeline(
    OpPassManager& pm, const TargetEnvironment& environment,
    const MappingOptions& mapping, TargetSource source) {
  pm.addPass(std::make_unique<PrepareTargetCompilationPass>(environment, true,
                                                            mapping, source));
  const auto& target = environment.target();
  populateTargetPreparationCleanup(pm);
  pm.addPass(qco::createCombineControlledGates(target));
  pm.addPass(mqt::createSimplifyQuantum());
  // Remove identity branches before checking payload control-flow support.
  pm.addPass(createCanonicalizerPass());
  pm.addPass(qco::createLegalizeControlFlow());
  populateDecompositionAndPlacement(pm, target);
  pm.addPass(qco::createFuseTwoQubitGates(target));
  if (const auto basis = target.synthesisBasis();
      basis && basis->singleQubit == CompilerTarget::SingleQubitBasis::U) {
    pm.addPass(qco::createFuseSingleQubitUnitaryRuns(target));
  }
  pm.addPass(mqt::createUnrollModifiers());
  qco::populateTargetNativeSynthesisPipeline(pm, mapping.placementRanking,
                                             &target);
}

void populateTargetCompilationPipeline(OpPassManager& pm,
                                       const TargetEnvironment& environment,
                                       const MappingOptions& mapping) {
  populateTargetCompilationPipeline(pm, environment, mapping,
                                    TargetSource::Explicit);
}

void populateTargetSynthesisPipeline(OpPassManager& pm,
                                     const TargetEnvironment& environment,
                                     const MappingOptions& mapping) {
  populateTargetSynthesisPipeline(pm, environment, mapping,
                                  TargetSource::Explicit);
}

namespace {

/// Compile a QCO module for its attached target environment.
///
/// Device targets select their routing environment from the program and run
/// the target compilation pipeline; other targets run target synthesis. The
/// selected pipeline runs as a dynamic pipeline of this pass. Afterwards, the
/// physical environment remains attached for execution.
class CompileForTargetPass final
    : public PassWrapper<CompileForTargetPass, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(CompileForTargetPass)

  CompileForTargetPass() = default;
  CompileForTargetPass(const CompileForTargetPass& other)
      : PassWrapper(other) {}

  explicit CompileForTargetPass(const MappingOptions& mapping) {
    if (mapping.trials) {
      trials = *mapping.trials;
    }
    iterations = mapping.iterations;
    lookahead = mapping.lookahead;
    searchMemoryLimit = mapping.searchMemoryLimit;
    placementRanking = mapping.placementRanking;
  }

  [[nodiscard]] StringRef getArgument() const override {
    return "mqt-compile-for-target";
  }
  [[nodiscard]] StringRef getDescription() const override {
    return "Compile QCO for the attached mqt.target_env and keep it as the "
           "execution target";
  }

  void getDependentDialects(DialectRegistry& registry) const override {
    // A routed device target schedules every target-dependent pass.
    const TargetEnvironment environment(
        llvm::cantFail(CompilerTarget::create(
            2, CompilerTarget::Connectivity::fromCouplings({{0, 1}}),
            CompilerTarget::NativeOperations::unrestricted())),
        llvm::cantFail(
            PayloadSpecification::forProgramFormat(ProgramFormat::OpenQASM3)));
    OpPassManager pm(ModuleOp::getOperationName());
    populateTargetCompilationPipeline(pm, environment);
    populateTargetSynthesisPipeline(pm, environment);
    pm.getDependentDialects(registry);
  }

protected:
  void runOnOperation() override {
    auto moduleOp = getOperation();
    const auto& analysis = getAnalysis<TargetEnvironmentAnalysis>();
    if (!analysis) {
      moduleOp.emitError() << "expected a valid mqt.target_env: "
                           << analysis.error();
      signalPassFailure();
      return;
    }
    const auto original =
        moduleOp->getAttrOfType<mqt::TargetEnvAttr>(mqt::TargetEnvAttr::name);
    auto working =
        attachRoutingTarget(moduleOp, analysis.environment(), original);
    if (!working) {
      moduleOp.emitError() << llvm::toString(working.takeError());
      signalPassFailure();
      return;
    }
    const MappingOptions mapping{
        .trials = trials,
        .iterations = iterations,
        .lookahead = lookahead,
        .searchMemoryLimit = searchMemoryLimit,
        .placementRanking = placementRanking,
    };
    OpPassManager pm(ModuleOp::getOperationName());
    if (working->target().hasDeviceConstraints()) {
      populateTargetCompilationPipeline(pm, *working, mapping,
                                        TargetSource::Attached);
    } else {
      populateTargetSynthesisPipeline(pm, *working, mapping,
                                      TargetSource::Attached);
    }
    const auto result = runPipeline(pm, moduleOp);
    moduleOp->setAttr(mqt::TargetEnvAttr::name, original);
    if (failed(result)) {
      signalPassFailure();
    }
  }

private:
  Option<size_t> trials{
      *this, "trials",
      llvm::cl::desc("Positive mapping trial count (default: max(8, logical "
                     "CPUs))"),
      llvm::cl::init(std::max<size_t>(
          8, llvm::hardware_concurrency().compute_thread_count()))};
  Option<size_t> iterations{
      *this, "iterations",
      llvm::cl::desc("Forward/backward layout refinement rounds"),
      llvm::cl::init(MappingOptions{}.iterations)};
  Option<size_t> lookahead{
      *this, "lookahead",
      llvm::cl::desc("Additional two-qubit gates considered during routing"),
      llvm::cl::init(MappingOptions{}.lookahead)};
  Option<size_t> searchMemoryLimit{
      *this, "search-memory-limit",
      llvm::cl::desc("Estimated node and layout bytes per routing search"),
      llvm::cl::init(MappingOptions{}.searchMemoryLimit)};
  Option<std::string> placementRanking{
      *this, "placement-ranking",
      llvm::cl::desc("Native CZ placement ranking: none, direct, or patterns"),
      llvm::cl::init(MappingOptions{}.placementRanking)};
};

} // namespace

std::unique_ptr<Pass>
createCompileForTargetPass(const MappingOptions& mapping) {
  return std::make_unique<CompileForTargetPass>(mapping);
}

void registerTargetCompilationPasses() {
  static const auto REGISTERED = [] {
    PassRegistration<PrepareStagedTargetCompilationPass>();
    PassRegistration<FinalizeStagedTargetCompilationPass>();
    PassRegistration<CompileForTargetPass>();
    registerPass(createLowerResonatorCZPass);
    return true;
  }();
  static_cast<void>(REGISTERED);
}

} // namespace mlir
