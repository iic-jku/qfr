/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Dialect/MQT/Utils/ConstantFolding.h"
#include "mqt/Dialect/MQT/Utils/GatePowering.h"
#include "mqt/Dialect/MQT/Utils/ModifierPatterns.h"
#include "mqt/Dialect/MQT/Utils/Modifiers.h"
#include "mqt/Dialect/MQT/Utils/Parameters.h"
#include "mqt/Dialect/QCO/IR/QCODialect.h"
#include "mqt/Dialect/QCO/IR/QCOInterfaces.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/QCOUtils.h"
#include "mqt/Dialect/QCO/Utils/Matrix.h"

#include "ModifierUtils.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/SmallVectorExtras.h"
#include "llvm/Support/ErrorHandling.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <variant>

using namespace mlir;
using namespace mlir::qco;
using namespace mlir::mqt;

namespace {

/// pow(p) { ctrl(q) { U } } → ctrl(q) { pow(p) { U } }
struct MoveCtrlOutsidePow final : OpRewritePattern<PowOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(PowOp op,
                                PatternRewriter& rewriter) const override {
    auto inner = mqt::getSoleBodyUnitary<UnitaryOpInterface>(*op.getBody());
    if (!inner) {
      return failure();
    }
    auto innerCtrlOp = dyn_cast<CtrlOp>(inner.getOperation());
    if (!innerCtrlOp) {
      return failure();
    }

    // The rewrite hands the qubits of the modifier to the inner operation, so
    // it must act on all of them.
    if (innerCtrlOp.getNumQubits() != op.getNumQubits()) {
      return failure();
    }

    // pow(p) { ctrl(x) } == ctrl(pow(p) { x }). The inner control's controls
    // and targets are block arguments aliasing the power modifier's qubits.
    // Pull the controls out to a new control modifier and wrap the inner body
    // in a power modifier whose block arguments match the inner targets, so the
    // inner body is reused verbatim.
    auto outerQubits = op.getQubitsIn();
    const auto controls =
        llvm::map_to_vector(innerCtrlOp.getControlsIn(), [&](Value c) {
          return mqt::getValueFromBlockArgument(c, outerQubits);
        });
    const auto targets =
        llvm::map_to_vector(innerCtrlOp.getTargetsIn(), [&](Value t) {
          return mqt::getValueFromBlockArgument(t, outerQubits);
        });

    mqt::hoistSupportingOpsBefore(*op.getBody(), innerCtrlOp, op, rewriter);

    auto newCtrl = CtrlOp::create(
        rewriter, op.getLoc(), controls, targets,
        [&](ValueRange targetArgs) -> SmallVector<Value> {
          auto innerPow =
              PowOp::create(rewriter, op.getLoc(), targetArgs, op.getExponent(),
                            [&](ValueRange powArgs) -> SmallVector<Value> {
                              return mqt::inlineBodyReturningYields(
                                  *innerCtrlOp.getBody(), powArgs, rewriter);
                            });
          return innerPow.getResults();
        });

    // Each qubit output of the power modifier follows its input qubit to the
    // corresponding output of the new control modifier.
    qco::detail::replacePermutedModifier(op, newCtrl, rewriter);
    return success();
  }
};

/// Drop the qubits that the body does not use.
struct DropUnusedPowQubits final : OpRewritePattern<PowOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(PowOp op,
                                PatternRewriter& rewriter) const override {
    auto* body = op.getBody();
    auto qubits = op.getQubitsIn();
    return qco::detail::dropUnusedQubits(
        op, *body, qubits,
        [&](ValueRange narrowedQubits, ArrayRef<size_t> used) -> Operation* {
          auto newOp = PowOp::create(
              rewriter, op.getLoc(), narrowedQubits, op.getExponent(),
              [&](ValueRange args) -> SmallVector<Value> {
                return qco::detail::inlineNarrowedBody(*body, qubits, used,
                                                       args, rewriter);
              });
          return newOp;
        },
        rewriter);
  }
};

} // namespace

std::optional<double> PowOp::getExponentValue() {
  return mlir::mqt::valueToDouble(getExponent());
}

size_t PowOp::getNumBodyUnitaries() {
  return mqt::getNumBodyUnitaries<UnitaryOpInterface>(*getBody());
}

UnitaryOpInterface PowOp::getBodyUnitary(const size_t i) {
  return mqt::getBodyUnitary<UnitaryOpInterface>(*getBody(), i);
}

Value PowOp::getInputQubit(const size_t i) {
  if (i >= getNumTargets()) {
    llvm::reportFatalUsageError("Qubit index out of bounds");
  }
  return getQubitsIn()[i];
}

Value PowOp::getOutputQubit(const size_t i) {
  if (i >= getNumTargets()) {
    llvm::reportFatalUsageError("Qubit index out of bounds");
  }
  return getQubitsOut()[i];
}

Value PowOp::getInputForOutput(Value output) {
  if (auto result = dyn_cast<OpResult>(output);
      result && result.getOwner() == getOperation()) {
    return getInputQubit(result.getResultNumber());
  }
  llvm::reportFatalUsageError("Given qubit is not an output of the operation");
}

Value PowOp::getOutputForInput(Value input) {
  for (auto [in, out] : llvm::zip_equal(getInputQubits(), getOutputQubits())) {
    if (in == input) {
      return out;
    }
  }
  llvm::reportFatalUsageError("Given qubit is not an input of the operation");
}

void PowOp::build(OpBuilder& odsBuilder, OperationState& odsState,
                  ValueRange qubits,
                  const std::variant<double, Value>& exponent) {
  auto expValue = variantToValue(odsBuilder, odsState.location, exponent);
  build(odsBuilder, odsState, qubits.getTypes(), expValue, qubits);
}

void PowOp::build(OpBuilder& odsBuilder, OperationState& odsState,
                  ValueRange qubits,
                  const std::variant<double, Value>& exponent,
                  function_ref<SmallVector<Value>(ValueRange)> bodyBuilder) {
  build(odsBuilder, odsState, qubits, exponent);
  auto& block = odsState.regions.front()->emplaceBlock();

  const auto qubitType = QubitType::get(odsBuilder.getContext());
  for (size_t i = 0; i < qubits.size(); ++i) {
    block.addArgument(qubitType, odsState.location);
  }

  const OpBuilder::InsertionGuard guard(odsBuilder);
  odsBuilder.setInsertionPointToStart(&block);
  YieldOp::create(odsBuilder, odsState.location,
                  bodyBuilder(block.getArguments()));
}

void PowOp::build(OpBuilder& odsBuilder, OperationState& odsState, Value qubit,
                  const std::variant<double, Value>& exponent,
                  function_ref<Value(Value)> bodyBuilder) {
  auto expValue = variantToValue(odsBuilder, odsState.location, exponent);
  build(odsBuilder, odsState, qubit.getType(), expValue, qubit);
  auto& block = odsState.regions.front()->emplaceBlock();
  block.addArgument(QubitType::get(odsBuilder.getContext()), odsState.location);

  const OpBuilder::InsertionGuard guard(odsBuilder);
  odsBuilder.setInsertionPointToStart(&block);
  YieldOp::create(odsBuilder, odsState.location,
                  bodyBuilder(block.getArgument(0)));
}

LogicalResult PowOp::verifyRegions() {
  return detail::verifyModifierBody(getOperation(), *getBody());
}

void PowOp::getLoweringPatterns(RewritePatternSet& results,
                                MLIRContext* context) {
  results.add(mqt::foldTrivialPower<UnitaryOpInterface, PowOp>);
  results.add<FoldPowIntoGate<detail::PatternOps>,
              mqt::MergeNestedPow<detail::PatternOps>, MoveCtrlOutsidePow,
              mqt::NegPowToInvPow<detail::PatternOps>>(context);
  getCanonicalizationPatterns(results, context);
}

// This structural query deliberately avoids constructing the body matrix or
// running the eigensolver. A true result means all inputs needed to attempt the
// computation are known; getUnitaryMatrix() can still fail for unsupported
// bodies or numerical reasons.
bool PowOp::hasCompileTimeKnownUnitaryMatrix() {
  return mqt::valueToConstantDouble(getExponent()).has_value() &&
         all_of(getBody()->getOps<UnitaryOpInterface>(),
                [](UnitaryOpInterface op) {
                  return op.hasCompileTimeKnownUnitaryMatrix();
                });
}

std::optional<DynamicMatrix> PowOp::getUnitaryMatrix() {
  // Matrix queries evaluate computed exponents like gate parameters.
  const auto exponent = mqt::valueToConstantDouble(getExponent());
  return exponent ? getUnitaryMatrix(*exponent) : std::nullopt;
}

std::optional<DynamicMatrix> PowOp::getUnitaryMatrix(double p) {
  if (!std::isfinite(p)) {
    return std::nullopt;
  }
  if (getNumTargets() == 1) {
    if (auto gate = mqt::getSoleBodyUnitary<UnitaryOpInterface>(*getBody())) {
      if (const auto period = getFixedGatePowerPeriod(gate.getBaseSymbol())) {
        p = std::remainder(p, static_cast<double>(period));
      }
    }
  }

  // Raise a fully compile-time-known body matrix U to the power p via the
  // eigendecomposition U = V D V^{-1} → U^p = V D^p V^{-1}. PowOp bodies are
  // unitary, so U is normal and its eigenvectors form a unitary V, giving
  // V^{-1} = V†.
  const auto raiseToPow =
      [p](const DynamicMatrix& u) -> std::optional<DynamicMatrix> {
    // U^1 = U (no computation needed)
    if (p == 1.) {
      return u;
    }

    // U^0 = I
    if (p == 0.) {
      return DynamicMatrix::identity(u.cols());
    }

    const auto eigen = u.eigenDecomposition();
    if (!eigen) {
      return std::nullopt;
    }
    const auto& eigenvalues = eigen->eigenvalues;
    const auto& v = eigen->eigenvectors;
    const std::int64_t dim = v.cols();

    // Reject non-orthonormal eigenvectors (e.g. unresolved degenerate
    // subspaces).
    constexpr double eigenSolverTol = 1e-10;
    if (!(v * v.adjoint())
             .isApprox(DynamicMatrix::identity(dim), eigenSolverTol)) {
      return std::nullopt;
    }

    // Build D^p by raising each eigenvalue to the power p (principal branch).
    DynamicMatrix powDiagonal(dim);
    for (std::int64_t i = 0; i < dim; ++i) {
      powDiagonal(i, i) = std::pow(eigenvalues[static_cast<size_t>(i)], p);
    }

    return v * powDiagonal * v.adjoint();
  };

  if (const auto composed = composeBodyMatrix(*getBody(), getNumTargets())) {
    return raiseToPow(*composed);
  }

  return std::nullopt;
}

void PowOp::getCanonicalizationPatterns(RewritePatternSet& results,
                                        MLIRContext* context) {
  results.add(mqt::eraseEmptyModifier<UnitaryOpInterface, PowOp>);
  results.add<DropUnusedPowQubits>(context);
}
