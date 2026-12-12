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

#include "mqt/Dialect/MQT/Utils/GatePowering.h"

#include "mlir/IR/Block.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Region.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/ErrorHandling.h"

#include <cmath>
#include <cstddef>
#include <iterator>

namespace mlir::mqt {

/// Populate a modifier region and invoke @p emitBody.
template <typename QubitType>
inline void
buildModifierBody(OpBuilder& builder, OperationState& state,
                  const size_t numBlockArgs,
                  const function_ref<void(OpBuilder&, Block&)>& emitBody) {
  auto& block = state.regions.front()->emplaceBlock();
  auto qubitType = QubitType::get(builder.getContext());
  for (size_t i = 0; i < numBlockArgs; ++i) {
    block.addArgument(qubitType, state.location);
  }

  const OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPointToStart(&block);
  emitBody(builder, block);
}

/// Parse a modifier's block arguments and aliased qubit operands.
template <typename QubitType>
[[nodiscard]] ParseResult
parseTargetAliasing(OpAsmParser& parser, Region& region,
                    SmallVectorImpl<OpAsmParser::UnresolvedOperand>& operands) {
  if (parser.parseLParen()) {
    return failure();
  }

  SmallVector<OpAsmParser::Argument> blockArgs;
  if (failed(parser.parseOptionalRParen())) {
    do {
      OpAsmParser::Argument newArg;
      OpAsmParser::UnresolvedOperand oldOperand;
      if (parser.parseArgument(newArg) || parser.parseEqual() ||
          parser.parseOperand(oldOperand)) {
        return failure();
      }
      operands.push_back(oldOperand);
      newArg.type = QubitType::get(parser.getBuilder().getContext());
      blockArgs.push_back(newArg);
    } while (succeeded(parser.parseOptionalComma()));

    if (parser.parseRParen()) {
      return failure();
    }
  }

  return parser.parseRegion(region, blockArgs);
}

/// Print a modifier's block arguments and aliased qubit operands.
void printTargetAliasing(OpAsmPrinter& printer, Region& region,
                         OperandRange targetsIn);

/// Resolve a modifier block argument to the corresponding outer value.
[[nodiscard]] Value getValueFromBlockArgument(Value qubit, ValueRange qubits);

/// Return the number of operations implementing @p UnitaryInterface.
///
/// This scans the entire block. For existence checks, prefer
/// `block.getOps<UnitaryInterface>().empty()`; for exactly one unitary, use
/// getSoleBodyUnitary().
template <typename UnitaryInterface>
[[nodiscard]] size_t getNumBodyUnitaries(Block& block) {
  return llvm::range_size(block.getOps<UnitaryInterface>());
}

/// Return the indexed body unitary or report an invalid API use.
template <typename UnitaryInterface>
[[nodiscard]] UnitaryInterface getBodyUnitary(Block& block,
                                              const size_t index) {
  auto unitaries = block.getOps<UnitaryInterface>();
  auto it = std::next(unitaries.begin(), static_cast<std::ptrdiff_t>(index));
  if (it == unitaries.end()) {
    llvm::reportFatalUsageError("Unitary index out of bounds");
  }
  return *it;
}

/// Return the sole body unitary, or a null interface if there is not one.
template <typename UnitaryInterface>
[[nodiscard]] UnitaryInterface getSoleBodyUnitary(Block& block) {
  auto unitaries = block.getOps<UnitaryInterface>();
  auto it = unitaries.begin();
  if (it == unitaries.end()) {
    return {};
  }
  auto unitary = *it;
  if (++it != unitaries.end()) {
    return {};
  }
  return unitary;
}

/// Apply a global phase conditioned on a nonempty set of controls.
/// The last control becomes the phase target, preserving QCO result order.
template <typename CtrlOp, typename POp>
Operation* createControlledPhase(OpBuilder& builder, Location loc,
                                 ValueRange controls, Value angle) {
  if (controls.size() == 1) {
    return POp::create(builder, loc, controls.front(), angle);
  }
  return CtrlOp::create(builder, loc, controls.drop_back(), controls.back(),
                        [&](Value target) {
                          auto phase = POp::create(builder, loc, target, angle);
                          if constexpr (requires { phase.getResult(); }) {
                            return phase.getResult();
                          }
                        });
}

/// Move a modifier body's support operations before @p target.
void hoistSupportingOpsBefore(Block& body, Operation* keep, Operation* target,
                              RewriterBase& rewriter);

/// Inline a modifier body and replace the modifier with the yielded values.
void inlineModifierBody(Operation* operation, Block& body,
                        ValueRange blockArgReplacements,
                        RewriterBase& rewriter);

/// Erase an identity power or inline a power equal to the original body.
/// A fixed gate's exact period also applies when some target wires are idle.
template <typename UnitaryInterface, typename PowOp>
LogicalResult foldTrivialPower(PowOp op, PatternRewriter& rewriter) {
  const auto exponent = op.getExponentValue();
  if (!exponent) {
    return failure();
  }
  double reduced = *exponent;
  if (reduced != 0. && reduced != 1.) {
    auto gate = getSoleBodyUnitary<UnitaryInterface>(*op.getBody());
    const auto period =
        gate ? getFixedGatePowerPeriod(gate.getBaseSymbol()) : 0U;
    if (period == 0) {
      return failure();
    }
    reduced = std::remainder(reduced, static_cast<double>(period));
    if (period == 2 && reduced == -1.) {
      reduced = 1.;
    }
  }
  // The exponent precedes the quantum operands in both dialects.
  auto qubits = op->getOperands().drop_front();
  if (reduced == 1.) {
    inlineModifierBody(op, *op.getBody(), qubits, rewriter);
    return success();
  }
  if (reduced != 0.) {
    return failure();
  }
  rewriter.replaceOp(op, qubits.take_front(op->getNumResults()));
  return success();
}

/// Erase a modifier without body unitaries and forward its qubits.
template <typename UnitaryInterface, typename ModifierOp>
LogicalResult eraseEmptyModifier(ModifierOp op, PatternRewriter& rewriter) {
  if (!op.getBody()->template getOps<UnitaryInterface>().empty()) {
    return failure();
  }
  // The qubits are the trailing operands in both dialects.
  rewriter.replaceOp(op, op->getOperands().take_back(op->getNumResults()));
  return success();
}

/// Inline @p source into the current block and return its yielded values.
[[nodiscard]] SmallVector<Value>
inlineBodyReturningYields(Block& source, ValueRange blockArgReplacements,
                          RewriterBase& rewriter);

} // namespace mlir::mqt
