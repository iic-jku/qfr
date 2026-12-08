/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Compiler/TargetEnvironment.h"
#include "mqt/Dialect/MQT/Transforms/GlobalPhaseNormalization.h"
#include "mqt/Dialect/MQT/Utils/ConstantFolding.h"
#include "mqt/Dialect/QCO/IR/QCOInterfaces.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/Transforms/Decomposition/Euler.h"
#include "mqt/Dialect/QCO/Transforms/NativeSynthesis/SingleQubitFusion.h"
#include "mqt/Dialect/QCO/Transforms/Passes.h"
#include "mqt/Dialect/QCO/Utils/Matrix.h"
#include "mqt/Dialect/QTensor/IR/QTensorDialect.h" // IWYU pragma: keep (Passes.h.inc)

#include "mlir/Dialect/Arith/IR/Arith.h" // IWYU pragma: keep (Passes.h.inc)
#include "mlir/Dialect/Math/IR/Math.h"   // IWYU pragma: keep (Passes.h.inc)
#include "mlir/IR/Iterators.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/WalkResult.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <complex>
#include <cstddef>
#include <memory>
#include <optional>
#include <utility>

namespace mlir::qco {

#define GEN_PASS_DEF_FUSESINGLEQUBITUNITARYRUNS
#include "mqt/Dialect/QCO/Transforms/Passes.h.inc"

namespace {

/// Composed unitary and metadata for a fusable run.
struct FusableRunScan {
  Matrix2x2 composed = Matrix2x2::identity();
  size_t gateCount = 0;
  size_t nonDiagonalGates = 0;
  bool hasNonBasisGate = false;
  UnitaryOpInterface tail;
};

} // namespace

/// Whether `gate` has the structural shape of a fusable run member.
static bool isRunMemberCandidate(UnitaryOpInterface gate) {
  return gate && gate.isSingleQubit() && !isa<BarrierOp>(gate.getOperation());
}

static UnitaryOpInterface nextGate(UnitaryOpInterface gate) {
  return dyn_cast<UnitaryOpInterface>(*gate.getOutputQubit(0).user_begin());
}

static bool getRunMemberMatrix(UnitaryOpInterface gate, Matrix2x2& matrix) {
  return isRunMemberCandidate(gate) && gate.getUnitaryMatrix2x2(matrix);
}

/// Compose the numeric segment starting at @p head.
static FusableRunScan
scanFusableRun(UnitaryOpInterface head, Matrix2x2 matrix,
               const decomposition::SingleQubitBasis basis,
               const CompilerTarget* target) {
  FusableRunScan scan;
  auto member = head;
  do {
    scan.composed.premultiplyBy(matrix);
    scan.hasNonBasisGate =
        scan.hasNonBasisGate ||
        (target != nullptr
             ? !target->supports(member.getOperation())
             : !decomposition::isSingleQubitBasisGate(member, basis));
    scan.tail = member;
    ++scan.gateCount;
    if (std::norm(matrix(1, 0)) > MATRIX_TOLERANCE * MATRIX_TOLERANCE) {
      ++scan.nonDiagonalGates;
    }
    member = nextGate(member);
  } while (getRunMemberMatrix(member, matrix));
  return scan;
}

/// Erases a contiguous run from @p tail back to @p head.
///
/// @param rewriter The pattern rewriter.
/// @param head First gate of the run.
/// @param tail Last gate of the run.
static void eraseFusableRun(RewriterBase& rewriter, UnitaryOpInterface head,
                            UnitaryOpInterface tail) {
  // Tail-first: each erased op is dead once its successor is gone.
  while (tail != head) {
    auto previous =
        cast<UnitaryOpInterface>(tail.getInputQubit(0).getDefiningOp());
    rewriter.eraseOp(tail);
    tail = previous;
  }
  rewriter.eraseOp(head);
}

static LogicalResult
fuseRun(RewriterBase& rewriter, UnitaryOpInterface head, FusableRunScan& run,
        const CompilerTarget::SynthesisBasis& basis,
        decomposition::SynthesisPhases* phases = nullptr,
        std::optional<size_t> maxNonZSteps = std::nullopt) {
  rewriter.setInsertionPoint(head);
  const auto synthesized = decomposition::synthesizeUnitary1QEuler(
      rewriter, head.getLoc(), head.getInputQubit(0), run.composed,
      run.gateCount, run.hasNonBasisGate, basis, maxNonZSteps);
  if (!synthesized) {
    return failure();
  }
  decomposition::emitGPhaseIfNeeded(rewriter, head.getLoc(),
                                    synthesized->globalPhase, phases);
  rewriter.replaceAllUsesWith(run.tail.getOutputQubit(0), synthesized->qubit);
  eraseFusableRun(rewriter, head, run.tail);
  return success();
}

namespace {

/// Fuses maximal single-qubit unitary runs via Euler resynthesis.
struct FuseSingleQubitUnitaryRunsPattern final
    : OpInterfaceRewritePattern<UnitaryOpInterface> {
  FuseSingleQubitUnitaryRunsPattern(MLIRContext* context,
                                    const CompilerTarget::SynthesisBasis& basis,
                                    const CompilerTarget* target,
                                    decomposition::SynthesisPhases* phases)
      : OpInterfaceRewritePattern(context), basis(basis), target(target),
        phases(phases) {}

  CompilerTarget::SynthesisBasis basis;
  const CompilerTarget* target;
  decomposition::SynthesisPhases* phases;

  /// Fuses the run anchored at `op` when beneficial.
  ///
  /// Fuses if the run contains a non-basis gate or Euler resynthesis would
  /// shorten it (@ref synthesizeUnitary1QEuler).
  ///
  /// @param op The matched unitary operation.
  /// @param rewriter The pattern rewriter.
  /// @return `success()` if a run was fused, `failure()` otherwise.
  LogicalResult matchAndRewrite(UnitaryOpInterface op,
                                PatternRewriter& rewriter) const override {
    if (((target != nullptr) && target->synthesisBasis()->singleQubit !=
                                    decomposition::SingleQubitBasis::U) &&
        (op.getOperation()->getParentOfType<CtrlOp>() != nullptr)) {
      return failure();
    }
    if (!isRunMemberCandidate(op)) {
      return failure();
    }
    if (target != nullptr && !isRunMemberCandidate(nextGate(op))) {
      return failure();
    }
    auto predecessor = dyn_cast_or_null<UnitaryOpInterface>(
        op.getInputQubit(0).getDefiningOp());
    Matrix2x2 matrix;
    if (getRunMemberMatrix(predecessor, matrix) ||
        !getRunMemberMatrix(op, matrix)) {
      return failure();
    }
    auto run = scanFusableRun(op, matrix, basis.singleQubit, target);
    if (target != nullptr && run.gateCount == 1) {
      return failure();
    }
    if (succeeded(fuseRun(rewriter, op, run, basis, phases))) {
      return success();
    }
    // Try the incoming frame against the complete run after local fusion.
    if (!predecessor || !decomposition::commutesWithZFrames(predecessor)) {
      return failure();
    }
    auto frame = predecessor.getInputForOutput(op.getInputQubit(0))
                     .getDefiningOp<RZOp>();
    if (!frame || frame->getBlock() != op->getBlock()) {
      return failure();
    }
    const auto angle = mqt::valueToConstantDouble(frame.getTheta());
    if (!angle) {
      return failure();
    }
    run.composed = run.composed * RZOp::unitaryMatrix(*angle);
    if (failed(
            fuseRun(rewriter, op, run, basis, phases, run.nonDiagonalGates))) {
      return failure();
    }
    rewriter.replaceOp(frame, frame.getQubitIn());
    return success();
  }
};

/// Pass that fuses single-qubit unitary runs via Euler resynthesis.
struct FuseSingleQubitUnitaryRunsPass final
    : impl::FuseSingleQubitUnitaryRunsBase<FuseSingleQubitUnitaryRunsPass> {
  using Base::Base;

  explicit FuseSingleQubitUnitaryRunsPass(
      FuseSingleQubitUnitaryRunsOptions options)
      : Base(std::move(options)) {}

  explicit FuseSingleQubitUnitaryRunsPass(const CompilerTarget& target)
      : target_(target) {}

protected:
  void runOnOperation() override {
    auto moduleOp = getOperation();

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
    auto parsed = decomposition::parseSingleQubitBasis(basis);
    if (target != nullptr) {
      const auto nativeBasis = target->synthesisBasis();
      if (!nativeBasis) {
        return;
      }
      parsed = nativeBasis->singleQubit;
    }
    if (!parsed) {
      moduleOp.emitError()
          << "Invalid single-qubit synthesis basis '" << basis
          << "'. Expected one of: zyz, zxz, xzx, xyx, u, zsxx, r, gpi, hz.";
      signalPassFailure();
      return;
    }

    decomposition::SingleQubitRunFusion fusion(
        target != nullptr
            ? *target->synthesisBasis()
            : CompilerTarget::SynthesisBasis{.singleQubit = *parsed},
        target);
    const auto result = moduleOp->walk<WalkOrder::PostOrder, ReverseIterator>(
        [&](Operation* operation) {
          return failed(fusion.apply(operation)) ? WalkResult::interrupt()
                                                 : WalkResult::advance();
        });
    if (result.wasInterrupted() ||
        failed(mlir::mqt::normalizeGlobalPhases(moduleOp))) {
      moduleOp.emitError("fusion pipeline failed"); // LCOV_EXCL_LINE
      signalPassFailure();
    }
  }

private:
  std::optional<CompilerTarget> target_;
};

} // namespace

std::unique_ptr<Pass>
createFuseSingleQubitUnitaryRuns(const CompilerTarget& target) {
  return std::make_unique<FuseSingleQubitUnitaryRunsPass>(target);
}

} // namespace mlir::qco

namespace mlir::qco::decomposition {

SingleQubitRunFusion::SingleQubitRunFusion(
    const CompilerTarget::SynthesisBasis& basis, const CompilerTarget* target,
    GreedyRewriteConfig config)
    : basis_(basis), target_(target), config_(config) {
  // Do not rewrite producers or unrelated runs during the caller's walk.
  config_.setStrictness(GreedyRewriteStrictness::ExistingAndNewOps);
}

LogicalResult SingleQubitRunFusion::apply(Operation* operation) {
  auto head = dyn_cast<UnitaryOpInterface>(operation);
  if (!isRunMemberCandidate(head) ||
      (((target_ != nullptr) &&
        target_->synthesisBasis()->singleQubit != SingleQubitBasis::U) &&
       operation->getParentOfType<CtrlOp>())) {
    return success();
  }
  Value input = head.getInputQubit(0);
  if (isRunMemberCandidate(
          dyn_cast_or_null<UnitaryOpInterface>(input.getDefiningOp())) ||
      (target_ != nullptr && !isRunMemberCandidate(nextGate(head)))) {
    return success();
  }
  bool hasRuntimeParameters = false;
  SmallVector<Operation*> members;
  for (auto op = head; isRunMemberCandidate(op); op = nextGate(op)) {
    members.push_back(op.getOperation());
    hasRuntimeParameters =
        hasRuntimeParameters ||
        (canSynthesizeParameterizedUnitary1Q(op.getOperation()) &&
         llvm::any_of(op.getParameters(), [](Value parameter) {
           return !mqt::valueToConstantDouble(parameter);
         }));
  }
  if (hasRuntimeParameters) {
    if (!runtimePatterns_) {
      RewritePatternSet patterns(operation->getContext());
      populateParameterizedSingleQubitRunCompositionPatterns(patterns, basis_,
                                                             target_);
      runtimePatterns_.emplace(std::move(patterns));
    }
    if (failed(applyOpPatternsGreedily(members, *runtimePatterns_, config_))) {
      return failure();
    }
  }
  IRRewriter rewriter(input.getContext(), config_.getListener());
  auto op = dyn_cast<UnitaryOpInterface>(*input.user_begin());
  while (isRunMemberCandidate(op)) {
    Matrix2x2 matrix;
    if (!getRunMemberMatrix(op, matrix)) {
      op = nextGate(op);
      continue;
    }
    auto run = scanFusableRun(op, matrix, basis_.singleQubit, target_);
    auto next = nextGate(run.tail);
    if (target_ == nullptr || run.gateCount > 1) {
      static_cast<void>(fuseRun(rewriter, op, run, basis_));
    }
    op = next;
  }
  return success();
}

void populateFuseSingleQubitUnitaryRunsPatterns(
    RewritePatternSet& patterns, const CompilerTarget::SynthesisBasis& basis,
    const CompilerTarget* target, SynthesisPhases* phases) {
  patterns.add<FuseSingleQubitUnitaryRunsPattern>(patterns.getContext(), basis,
                                                  target, phases);
}

} // namespace mlir::qco::decomposition
