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

#include "mqt/Dialect/MQT/Utils/Angles.h"
#include "mqt/Dialect/MQT/Utils/ConstantFolding.h"
#include "mqt/Dialect/MQT/Utils/Parameters.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/Utils/Matrix.h"

#include "mlir/IR/Block.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Support/TypeID.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/ErrorHandling.h"

#include <cmath>
#include <cstddef>
#include <optional>

namespace mlir::qco {

/// Return the exact named inverse of a fixed QCO gate on the same wires.
[[nodiscard]] std::optional<TypeID> getFixedGateInverseType(Operation* op);

/// Eliminate a rotation within the explicit optimization tolerance.
template <typename Op>
LogicalResult removeZeroRotation(Op op, PatternRewriter& rewriter) {
  const auto theta = mqt::valueToDouble(op.getTheta());
  if (!theta || !(std::abs(*theta) <= mqt::PARAMETER_COMPARISON_TOLERANCE)) {
    return failure();
  }
  rewriter.replaceOp(op, op.getInputQubits());
  return success();
}

/// Fold QCO if operations with literal conditions, without changing signatures.
void populateFoldStaticIfPatterns(RewritePatternSet& patterns);

/// Check if given quantum operation is unused (i.e., only used by sinks
/// or resets and has no memory effects).
///
/// @param op The operation to check.
/// @return bool True if the operation is unused, false otherwise.
inline bool checkDeadGate(Operation* op) {
  if (!isMemoryEffectFree(op)) {
    // This ignores operations and regions that have children with memory
    // effects, which should never be considered dead.
    return false;
  }
  return llvm::all_of(op->getUsers(), [](Operation* user) {
    return isa<SinkOp, ResetOp>(user);
  });
}

/// Check whether @p type carries a linear qubit value.
[[nodiscard]] inline bool isLinearQubitType(Type type) {
  if (isa<QubitType>(type)) {
    return true;
  }
  const auto shapedType = dyn_cast<ShapedType>(type);
  return isa<RankedTensorType, VectorType>(type) && shapedType.getRank() == 1 &&
         isa<QubitType>(shapedType.getElementType());
}

/// Return the corresponding quantum value, ignoring classical positions.
///
/// Requires positional quantum signatures validated by @ref verifyLinearity.
/// Runs in linear time in the input and output signature widths.
[[nodiscard]] inline Value getCorrespondingQuantumValue(ValueRange inputs,
                                                        ValueRange outputs,
                                                        unsigned inputIndex) {
  auto ordinal = llvm::count_if(inputs.take_front(inputIndex), [](Value value) {
    return isLinearQubitType(value.getType());
  });
  for (auto output : outputs) {
    if (isLinearQubitType(output.getType()) && ordinal-- == 0) {
      return output;
    }
  }
  llvm_unreachable("expected corresponding quantum value");
}

/// Maximum dense modifier matrix width.
///
/// Controlled matrices include controls in this bound; @ref composeBodyMatrix
/// applies it to the target body.
inline constexpr size_t kMaxModifierTargetQubits = 10;

/// Composes compile-time unitaries in a modifier body on @p numTargets
/// wires.
///
/// Block arguments map to wire indices `0..numTargets-1` (MSB-first,
/// matching @ref Matrix2x2::embedInNqubit). Returns the composed unitary in
/// program order, including idle targets. Supports one- and two-qubit
/// embeddings and full-width operations whose input order matches the
/// modifier's wires. Returns `std::nullopt` for reordered yields, unsupported
/// embeddings, unknown parameters, or widths above @ref
/// kMaxModifierTargetQubits.
[[nodiscard]] std::optional<DynamicMatrix> composeBodyMatrix(Block& block,
                                                             size_t numTargets);

/// Check whether two parameter values match.
///
/// Identical SSA values always match. Otherwise, if both are constants, they
/// are compared with @ref mqt::PARAMETER_COMPARISON_TOLERANCE.
///
/// @param lhs The first parameter value.
/// @param rhs The second parameter value.
/// @return true if the values match.
static bool valuesMatchWithinTolerance(Value lhs, Value rhs) {
  if (lhs == rhs) {
    return true;
  }
  const auto lhsVal = mlir::mqt::valueToDouble(lhs);
  const auto rhsVal = mlir::mqt::valueToDouble(rhs);
  return lhsVal && rhsVal &&
         std::abs(*lhsVal - *rhsVal) <= mqt::PARAMETER_COMPARISON_TOLERANCE;
}

/// Remove a pair of inverse one-target, zero-parameter operations
///
/// @tparam InverseOpType The type of the inverse operation.
/// @tparam OpType The type of the operation to be checked.
/// @param op The operation instance.
/// @param rewriter The pattern rewriter.
/// @return LogicalResult Success or failure of the removal.
template <typename InverseOpType, typename OpType>
LogicalResult
removeInversePairOneTargetZeroParameter(OpType op, PatternRewriter& rewriter) {
  // Check if the successor is the inverse operation
  auto nextOp = dyn_cast<InverseOpType>(*op.getOutputQubit(0).user_begin());
  if (!nextOp) {
    return failure();
  }

  // Erase both operations
  rewriter.replaceOp(op, op.getInputQubits());
  rewriter.replaceOp(nextOp, nextOp.getInputQubits());
  return success();
}

/// Remove a pair of inverse two-target, zero-parameter operations.
///
/// @tparam InverseOpType The type of the inverse operation.
/// @tparam OpType The type of the operation to be checked.
/// @param op The operation instance.
/// @param rewriter The pattern rewriter.
/// @param symmetric Whether the two-target gate is symmetric (order of the
/// qubits does not matter)
/// @param swappedTargets Whether the successor consumes swapped target wires.
/// @return LogicalResult Success or failure of the removal.
template <typename InverseOpType, typename OpType>
LogicalResult
removeInversePairTwoTargetZeroParameter(OpType op, PatternRewriter& rewriter,
                                        bool symmetric = false,
                                        bool swappedTargets = false) {
  auto output0 = op.getOutputQubit(0);

  // Check if the successor is the inverse operation
  auto nextOp = dyn_cast<InverseOpType>(*output0.user_begin());
  if (!nextOp) {
    return failure();
  }

  // Both qubits have to point to the same successor
  auto nextOp2 = *op.getOutputQubit(1).user_begin();
  if (nextOp2 != nextOp) {
    return failure();
  }

  if (symmetric || (swappedTargets && output0 == nextOp.getInputQubit(1)) ||
      (!swappedTargets && output0 == nextOp.getInputQubit(0))) {
    rewriter.replaceOp(op, op.getInputQubits());
    rewriter.replaceOp(nextOp, nextOp.getInputQubits());
    return success();
  }
  return failure();
}

/// Remove a pair of inverse three-target, zero-parameter operations.
///
/// @tparam InverseOpType The type of the inverse operation.
/// @tparam OpType The type of the operation to be checked.
/// @param op The operation instance.
/// @param rewriter The pattern rewriter.
/// @return LogicalResult Success or failure of the removal.
template <typename InverseOpType, typename OpType>
LogicalResult
removeInversePairThreeTargetZeroParameter(OpType op,
                                          PatternRewriter& rewriter) {
  auto nextOp = dyn_cast<InverseOpType>(*op.getOutputQubit(0).user_begin());
  if (!nextOp || op.getOutputQubits() != nextOp.getInputQubits()) {
    return failure();
  }

  rewriter.replaceOp(op, op.getInputQubits());
  rewriter.replaceOp(nextOp, nextOp.getInputQubits());
  return success();
}

/// Merge two compatible one-target, zero-parameter operations
///
/// The two operations are replaced by a single operation corresponding to their
/// square.
///
/// @tparam SquareOpType The type of the square operation to be created.
/// @tparam OpType The type of the operation to be merged.
/// @param op The operation instance.
/// @param rewriter The pattern rewriter.
/// @return LogicalResult Success or failure of the merge.
template <typename SquareOpType, typename OpType>
LogicalResult mergeOneTargetZeroParameter(OpType op,
                                          PatternRewriter& rewriter) {
  // Check if the successor is the same operation
  auto nextOp = dyn_cast<OpType>(*op.getOutputQubit(0).user_begin());
  if (!nextOp) {
    return failure();
  }

  // Replace the first operation with the square operation
  auto newOp =
      rewriter.replaceOpWithNewOp<SquareOpType>(op, op.getInputQubit(0));

  // Replace the second operation with the result of the square operation
  rewriter.replaceOp(nextOp, newOp.getResult());

  return success();
}

/// Merge two compatible one-target, one-parameter operations.
///
/// Merge constant angles only when their sum satisfies the arithmetic error
/// bound in @ref mqt::addConstantAngles. Dynamic parameters have no known
/// bound.
///
/// @tparam OpType The type of the operation to be merged.
/// @param op The operation instance.
/// @param rewriter The pattern rewriter.
/// @return LogicalResult Success or failure of the merge.
template <typename OpType>
LogicalResult mergeOneTargetOneParameter(OpType op, PatternRewriter& rewriter) {
  // Check if the successor is the same operation
  auto nextOp = dyn_cast<OpType>(*op.getOutputQubit(0).user_begin());
  if (!nextOp || op->getBlock() != nextOp->getBlock()) {
    return failure();
  }

  const auto lhs = mqt::valueToDouble(op.getOperand(1));
  const auto rhs = mqt::valueToDouble(nextOp.getOperand(1));
  const auto sum =
      lhs && rhs ? mqt::addConstantAngles(*lhs, *rhs) : std::nullopt;
  if (!sum) {
    return failure();
  }

  rewriter.setInsertionPoint(op);
  auto newParameter = mqt::constantFromScalar(rewriter, op.getLoc(), *sum);
  rewriter.modifyOpInPlace(op, [&] { op->setOperand(1, newParameter); });

  // Replace the second operation with the result of the first operation
  rewriter.replaceOp(nextOp, op.getResult());
  return success();
}

/// Shared implementation for merging two-target, one-parameter
/// operations.
///
/// @tparam OpType The type of the operation to be merged.
/// @param op The first operation instance.
/// @param nextOp The successor operation instance.
/// @param rewriter The pattern rewriter.
/// @param symmetric Whether the two-target gate is symmetric (order of the
/// qubits does not matter)
/// @return LogicalResult Success or failure of the merge.
template <typename OpType>
static LogicalResult mergeTwoTargetOneParameterImpl(OpType op, OpType nextOp,
                                                    PatternRewriter& rewriter,
                                                    bool symmetric = false) {
  if (op->getBlock() != nextOp->getBlock()) {
    return failure();
  }

  // Both qubits have to point to the same successor
  auto nextOp2 = *op.getOutputQubit(1).user_begin();
  if (nextOp2 != nextOp) {
    return failure();
  }

  auto output0 = op.getOutputQubit(0);
  if (symmetric || output0 == nextOp.getInputQubit(0)) {
    const auto lhs = mqt::valueToDouble(op.getOperand(2));
    const auto rhs = mqt::valueToDouble(nextOp.getOperand(2));
    const auto sum =
        lhs && rhs ? mqt::addConstantAngles(*lhs, *rhs) : std::nullopt;
    if (!sum) {
      return failure();
    }

    rewriter.setInsertionPoint(op);
    auto newParameter = mqt::constantFromScalar(rewriter, op.getLoc(), *sum);
    rewriter.modifyOpInPlace(op, [&] { op->setOperand(2, newParameter); });
    rewriter.replaceOp(nextOp, nextOp.getInputQubits());
    return success();
  }
  return failure();
}

/// Merge two compatible two-target, one-parameter operations.
///
/// @tparam OpType The type of the operation to be merged.
/// @param op The operation instance.
/// @param rewriter The pattern rewriter.
/// @param symmetric Whether the two-target gate is symmetric (order of the
/// qubits does not matter)
/// @return LogicalResult Success or failure of the merge.
template <typename OpType>
LogicalResult mergeTwoTargetOneParameter(OpType op, PatternRewriter& rewriter,
                                         bool symmetric = false) {
  // Check if the successor is the same operation
  auto nextOp = dyn_cast<OpType>(*op.getOutputQubit(0).user_begin());
  if (!nextOp) {
    return failure();
  }
  return mergeTwoTargetOneParameterImpl(op, nextOp, rewriter, symmetric);
}

/// Merge consecutive XXPlusYY or XXMinusYY operations.
///
/// Sums `theta` when `beta` matches within tolerance.
///
/// @tparam OpType The type of the operation to be merged.
/// @param op The operation instance.
/// @param rewriter The pattern rewriter.
/// @return LogicalResult Success or failure of the merge.
template <typename OpType>
LogicalResult mergeXXPlusMinusYY(OpType op, PatternRewriter& rewriter) {
  // Check if the successor is the same operation
  auto nextOp = dyn_cast<OpType>(*op.getOutputQubit(0).user_begin());
  if (!nextOp) {
    return failure();
  }

  // Confirm matching beta before summing theta
  if (!valuesMatchWithinTolerance(op.getBeta(), nextOp.getBeta())) {
    return failure();
  }
  // Reversing XXPlusYY targets negates beta; XXMinusYY is symmetric.
  return mergeTwoTargetOneParameterImpl(op, nextOp, rewriter,
                                        isa<XXMinusYYOp>(op));
}

/// Search for and remove gates when their outputs are no longer used
/// before the next `ResetOp` or `SinkOp`.
///
/// @param qubit The value that was an input to a `ResetOp` or `SinkOp` from
/// which the search is started.
/// @param rewriter The pattern rewriter.
/// @return LogicalResult Success or failure of the elimination.
inline LogicalResult tryEliminateDeadGateValue(Value qubit,
                                               PatternRewriter& rewriter) {
  auto* currentOp = qubit.getDefiningOp();
  auto success = false;
  while (currentOp != nullptr) {
    if (!checkDeadGate(currentOp)) {
      break;
    }

    qubit =
        TypeSwitch<Operation*, Value>(currentOp)
            .Case<MeasureOp>([&](auto measureOp) {
              auto newValue = measureOp.getQubitIn();
              rewriter.replaceAllUsesWith(measureOp.getQubitOut(), newValue);
              rewriter.eraseOp(measureOp);
              return newValue;
            })
            .Case<IfOp>([&](auto ifOp) {
              auto* tiedQubit = ifOp.getTiedQubit(cast<OpResult>(qubit));
              auto newValue = tiedQubit->get();
              rewriter.replaceAllUsesWith(ifOp.getLinearResults(),
                                          ifOp.getQubits());
              rewriter.eraseOp(ifOp);
              return newValue;
            })
            .Case<ResetOp>([&](auto resetOp) {
              auto newValue = resetOp.getQubitIn();
              rewriter.replaceOp(resetOp, resetOp->getOperands());
              return newValue;
            })
            .Case<UnitaryOpInterface>([&](auto unitaryOp) {
              auto newValue = unitaryOp.getInputForOutput(qubit);
              rewriter.replaceOp(unitaryOp, unitaryOp.getInputQubits());
              return newValue;
            })
            .Default([&](auto) { return nullptr; });

    if (qubit == nullptr) {
      break;
    }
    currentOp = qubit.getDefiningOp();
    success = true;
  }
  return mlir::success(success);
}

} // namespace mlir::qco
