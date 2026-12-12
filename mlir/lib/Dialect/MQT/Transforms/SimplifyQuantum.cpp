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
#include "mqt/Dialect/MQT/Transforms/Passes.h"
#include "mqt/Dialect/MQT/Transforms/UnrollModifiers.h"
#include "mqt/Dialect/MQT/Utils/ConstantFolding.h"
#include "mqt/Dialect/MQT/Utils/DenseUnitary.h"
#include "mqt/Dialect/QC/IR/QCOps.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/QCOUtils.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"

#include <optional>
#include <utility>

namespace mlir::mqt {
#define GEN_PASS_DEF_SIMPLIFYQUANTUM
#define GEN_PASS_DEF_LOWERQUANTUMMODIFIERS
#include "mqt/Dialect/MQT/Transforms/Passes.h.inc"
// Programs contain QC or QCO, never both.
static StringRef getQuantumDialect(Operation* operation) {
  StringRef dialect;
  operation->walk([&](Operation* op) {
    auto name = op->getName().getDialectNamespace();
    if (name != "qc" && name != "qco") {
      return WalkResult::advance();
    }
    dialect = name;
    return WalkResult::interrupt();
  });
  return dialect;
}

namespace {
struct LowerQuantumModifiers final
    : impl::LowerQuantumModifiersBase<LowerQuantumModifiers> {
  using LowerQuantumModifiersBase::LowerQuantumModifiersBase;

protected:
  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    const auto dialect = getQuantumDialect(getOperation());
    if (dialect == "qc") {
      qc::CtrlOp::getLoweringPatterns(patterns, &getContext());
      qc::InvOp::getLoweringPatterns(patterns, &getContext());
      qc::PowOp::getLoweringPatterns(patterns, &getContext());
    } else if (dialect == "qco") {
      qco::CtrlOp::getLoweringPatterns(patterns, &getContext());
      qco::InvOp::getLoweringPatterns(patterns, &getContext());
      qco::PowOp::getLoweringPatterns(patterns, &getContext());
    }
    // Structural cleanup owns CFG simplification.
    GreedyRewriteConfig config;
    config.setRegionSimplificationLevel(GreedySimplifyRegionLevel::Disabled);
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns),
                                     config))) {
      signalPassFailure();
    }
  }
};

template <typename Gate>
struct MergeNativeRotations final : OpRewritePattern<Gate> {
  MergeNativeRotations(MLIRContext* context, const CompilerTarget& target)
      : OpRewritePattern<Gate>(context), target_(target) {}

  LogicalResult matchAndRewrite(Gate op,
                                PatternRewriter& rewriter) const override {
    const auto accepts = [&](double lhs, double rhs, double sum) {
      SmallVector<std::optional<double>, 2> params{sum};
      if constexpr (requires { op.getBeta(); }) {
        params.push_back(valueToConstantDouble(op.getBeta()));
      }
      const auto name = Gate::getBaseSymbol();
      const auto merged = target_.findOperation(name, 2, params, std::nullopt);
      if (merged.capability != nullptr) {
        return true;
      }
      // Preserve legal inputs even before placement. Non-native rotations
      // can still combine with later terms and cancel.
      const auto native = [&](double angle) {
        params.front() = angle;
        return target_.supportsOperation(name, 2, params.size(), std::nullopt,
                                         params);
      };
      return !native(lhs) || !native(rhs);
    };
    return qco::mergeTwoTargetOneParameter(
        op, rewriter, !isa<qco::RZXOp, qco::XXPlusYYOp>(op.getOperation()),
        accepts);
  }

private:
  const CompilerTarget& target_;
};

struct SimplifyQuantum final : impl::SimplifyQuantumBase<SimplifyQuantum> {
  using SimplifyQuantumBase::SimplifyQuantumBase;

protected:
  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    const auto dialect = getQuantumDialect(getOperation());
    if (dialect == "qc") {
      qc::UnitaryOp::getOptimizationPatterns(patterns, &getContext());
      qc::PowOp::getLoweringPatterns(patterns, &getContext());
      qc::CtrlOp::getLoweringPatterns(patterns, &getContext());
      qc::InvOp::getLoweringPatterns(patterns, &getContext());
    } else if (dialect == "qco") {
      qco::PowOp::getLoweringPatterns(patterns, &getContext());
      // Inlining can expose a phase alongside a rotation. Distribute integer
      // powers over disjoint operations while the resulting powers can fold.
      patterns.add(+[](qco::PowOp op, PatternRewriter& rewriter) {
        return unrollModifier(op, rewriter);
      });
      qco::CtrlOp::getOptimizationPatterns(patterns, &getContext());
      qco::InvOp::getLoweringPatterns(patterns, &getContext());
      qco::DCXOp::getOptimizationPatterns(patterns, &getContext());
      qco::ECROp::getOptimizationPatterns(patterns, &getContext());
      qco::GPhaseOp::getOptimizationPatterns(patterns, &getContext());
      qco::HOp::getOptimizationPatterns(patterns, &getContext());
      qco::POp::getOptimizationPatterns(patterns, &getContext());
      qco::RCCXOp::getOptimizationPatterns(patterns, &getContext());
      qco::ROp::getOptimizationPatterns(patterns, &getContext());
      addRotations<qco::RXXOp, qco::RYYOp, qco::RZXOp, qco::RZZOp,
                   qco::XXPlusYYOp, qco::XXMinusYYOp>(patterns);
      qco::RXOp::getOptimizationPatterns(patterns, &getContext());
      qco::RYOp::getOptimizationPatterns(patterns, &getContext());
      qco::RZOp::getOptimizationPatterns(patterns, &getContext());
      qco::SOp::getOptimizationPatterns(patterns, &getContext());
      qco::SWAPOp::getOptimizationPatterns(patterns, &getContext());
      qco::SXOp::getOptimizationPatterns(patterns, &getContext());
      qco::SXdgOp::getOptimizationPatterns(patterns, &getContext());
      qco::SdgOp::getOptimizationPatterns(patterns, &getContext());
      qco::TOp::getOptimizationPatterns(patterns, &getContext());
      qco::TdgOp::getOptimizationPatterns(patterns, &getContext());
      qco::U2Op::getOptimizationPatterns(patterns, &getContext());
      qco::UOp::getOptimizationPatterns(patterns, &getContext());
      qco::XOp::getOptimizationPatterns(patterns, &getContext());
      qco::YOp::getOptimizationPatterns(patterns, &getContext());
      qco::ZOp::getOptimizationPatterns(patterns, &getContext());

      patterns.add(+[](qco::IdOp op, PatternRewriter& rewriter) {
        rewriter.replaceOp(op, op.getQubitIn());
        return success();
      });
      patterns.add(+[](qco::UnitaryOp op, PatternRewriter& rewriter) {
        if (!isExactIdentityMatrix(op.getMatrix())) {
          return failure();
        }
        rewriter.replaceOp(op, op.getQubitsIn());
        return success();
      });
    }
    // Structural cleanup owns CFG simplification.
    GreedyRewriteConfig config;
    config.setRegionSimplificationLevel(GreedySimplifyRegionLevel::Disabled);
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns),
                                     config))) {
      signalPassFailure();
    }
  }

private:
  template <typename... Gates> void addRotations(RewritePatternSet& patterns) {
    if (isa<ModuleOp>(getOperation())) {
      const auto& env = getAnalysis<TargetEnvironmentAnalysis>();
      if (env && env.environment().target().synthesisEntanglers().empty() &&
          env.environment().target().nativeOperationsKind() ==
              CompilerTarget::NativeOperations::Kind::Explicit) {
        // No common entangler can implement a non-native sum.
        (patterns.add(qco::removeZeroRotation<Gates>), ...);
        patterns.add<MergeNativeRotations<Gates>...>(
            &getContext(), env.environment().target());
        return;
      }
    }
    (Gates::getOptimizationPatterns(patterns, &getContext()), ...);
  }
};
} // namespace
} // namespace mlir::mqt
