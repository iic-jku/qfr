/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Dialect/MQT/Utils/Modifiers.h"
#include "mqt/Dialect/MQT/Utils/Parameters.h"
#include "mqt/Dialect/QCO/IR/QCOInterfaces.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/Transforms/Decomposition/Euler.h"
#include "mqt/Dialect/QCO/Transforms/NativeSynthesis/SingleQubitFusion.h"
#include "mqt/Dialect/QCO/Utils/Matrix.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Visitors.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/SmallVectorExtras.h"

#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <optional>
#include <utility>
#include <variant>

namespace mlir::qco::decomposition {

using mqt::FloatExpression;

static bool isZero(const RotationParameter& value) {
  const auto constant = mqt::parameterToConstantDouble(value);
  return constant && std::abs(*constant) <= mqt::PARAMETER_COMPARISON_TOLERANCE;
}

namespace {

/// Binary accumulation keeps exported expression depth logarithmic.
struct ZFrame {
  SmallVector<std::optional<RotationParameter>, 4> sums;
  size_t order = 0;

  void append(OpBuilder& builder, Location loc, RotationParameter angle) {
    angle = mqt::foldParameter(angle);
    if (isZero(angle)) {
      return;
    }
    for (auto& partial : sums) {
      if (!partial) {
        partial = angle;
        return;
      }
      angle = addRotationParameters(builder, loc, *partial, angle);
      partial.reset();
    }
    sums.push_back(angle);
  }

  RotationParameter value(OpBuilder& builder, Location loc) const {
    std::optional<RotationParameter> result;
    for (const auto& partial : llvm::reverse(sums)) {
      if (partial) {
        result = result ? addRotationParameters(builder, loc, *result, *partial)
                        : *partial;
      }
    }
    return result.value_or(RotationParameter{0.});
  }
};

} // namespace

bool commutesWithZFrames(UnitaryOpInterface gate) {
  if (auto controlled = dyn_cast<CtrlOp>(gate.getOperation())) {
    auto body =
        mqt::getSoleBodyUnitary<UnitaryOpInterface>(*controlled.getBody());
    return body && isa<ZOp, RZOp, POp>(body.getOperation());
  }
  return isa<RZZOp>(gate.getOperation());
}

/// A controlled unitary leaves the computational basis of each control intact.
static bool commutesWithZFrameOn(UnitaryOpInterface gate, Value input) {
  return llvm::is_contained(gate.getInputControls(), input) ||
         commutesWithZFrames(gate);
}

LogicalResult propagateZFrames(RewriterBase& rewriter, ModuleOp moduleOp,
                               const CompilerTarget& target) {
  const bool equatorial =
      target.synthesisBasis() &&
      target.synthesisBasis()->singleQubit == SingleQubitBasis::R;
  // Reuse cached coverage before checking heterogeneous site capabilities.
  const bool nativeRZ =
      target.findOperation("rz", 1, {std::nullopt}, std::nullopt).capability !=
          nullptr ||
      (target.hasDeviceConstraints()
           ? llvm::all_of(target.siteIds(),
                          [&](auto site) {
                            return target.supports(CompilerTarget::GateKind::RZ,
                                                   ArrayRef(&site, 1));
                          })
           : target.supports(CompilerTarget::GateKind::RZ));
  if (!equatorial && !nativeRZ) {
    return success();
  }
  DominanceInfo dominance;
  const WalkResult result = moduleOp->walk<
      WalkOrder::PreOrder>([&](Operation* parent) {
    // Modifier bodies and their phases belong to the enclosing unitary.
    if (isa<UnitaryOpInterface>(parent)) {
      return WalkResult::skip();
    }
    for (auto& region : parent->getRegions()) {
      for (auto& block : region) {
        DenseMap<Value, ZFrame> frames;
        size_t nextOrder = 0;
        const auto take = [&](Value wire) {
          auto found = frames.find(wire);
          if (found == frames.end()) {
            return ZFrame{.order = nextOrder++};
          }
          auto frame = std::move(found->second);
          frames.erase(found);
          return frame;
        };
        const auto flush = [&](Value wire, Location loc) {
          auto found = frames.find(wire);
          if (found == frames.end()) {
            return;
          }
          OpBuilder::InsertionGuard guard(rewriter);
          ROp last;
          if (!nativeRZ) {
            auto anchor = wire;
            auto gate = anchor.getDefiningOp<UnitaryOpInterface>();
            while (gate && gate->getBlock() == &block &&
                   commutesWithZFrameOn(gate, gate.getInputForOutput(anchor))) {
              anchor = gate.getInputForOutput(anchor);
              gate = anchor.getDefiningOp<UnitaryOpInterface>();
            }
            last = anchor.getDefiningOp<ROp>();
            if (last && last->getBlock() == &block && wire == anchor) {
              // The adjacent R can be replaced at the current boundary.
            } else if (last && last->getBlock() == &block &&
                       llvm::all_of(found->second.sums, [&](const auto& angle) {
                         if (!angle) {
                           return true;
                         }
                         const auto* value = std::get_if<Value>(&*angle);
                         return value == nullptr ||
                                dominance.properlyDominates(*value, last);
                       })) {
              // Numeric bins can be materialized at the preceding gate.
              wire = anchor;
              rewriter.setInsertionPoint(last);
            } else {
              last = {};
            }
          }
          const auto angle = found->second.value(rewriter, loc);
          if (!isZero(angle)) {
            auto& use = *wire.use_begin();
            Value output;
            if (nativeRZ) {
              output = RZOp::create(rewriter, loc, wire,
                                    mqt::variantToValue(rewriter, loc, angle));
            } else {
              const auto zero = FloatExpression::constant(rewriter, loc, 0.);
              const auto pi =
                  FloatExpression::constant(rewriter, loc, std::numbers::pi);
              const FloatExpression axis(
                  rewriter, loc, last ? last.getPhi() : zero.getValue());
              const FloatExpression theta(
                  rewriter, loc,
                  last ? normalizeRotationParameter(rewriter, loc,
                                                    last.getTheta())
                       : mqt::FloatParameter{zero.getValue()});
              // RZ(a) R(t,p) = R(pi,p+a/2) R(t-pi,p), including its phase.
              auto first =
                  ROp::create(rewriter, loc, last ? last.getQubitIn() : wire,
                              (theta - pi).getValue(), axis.getValue());
              const auto half = FloatExpression(rewriter, loc, angle) *
                                FloatExpression::constant(rewriter, loc, 0.5);
              output = ROp::create(rewriter, loc, first, pi.getValue(),
                                   (axis + half).getValue());
            }
            rewriter.modifyOpInPlace(use.getOwner(), [&] { use.set(output); });
            if (last) {
              rewriter.eraseOp(last);
            }
          }
          frames.erase(found);
        };
        for (auto iterator = block.begin(); iterator != block.end();) {
          auto& operation = *iterator++;
          // Outside the equatorial basis only RZ can start a frame.
          if (!equatorial && frames.empty() && !isa<RZOp>(operation)) {
            continue;
          }
          rewriter.setInsertionPoint(&operation);
          auto loc = operation.getLoc();
          if (isa<MeasureOp, ResetOp>(operation)) {
            // A Z frame changes only the phase of each measurement
            // branch; reset discards the previous state altogether.
            frames.erase(operation.getOperand(0));
            continue;
          }
          const auto normalized = [&](Value angle) {
            return normalizeRotationParameter(rewriter, loc, angle);
          };
          auto gate = dyn_cast<UnitaryOpInterface>(operation);
          if (gate && (gate.isControlled() || commutesWithZFrames(gate))) {
            for (auto [input, output] : llvm::zip_equal(
                     gate.getInputQubits(), gate.getOutputQubits())) {
              if (!frames.contains(input)) {
                continue;
              }
              if (commutesWithZFrameOn(gate, input)) {
                frames.try_emplace(output, take(input));
              } else {
                flush(input, loc);
              }
            }
            continue;
          }
          if (gate && gate.isSingleQubit() && !isa<BarrierOp>(operation) &&
              (equatorial || isa<RZOp>(operation))) {
            auto wire = gate.getInputQubit(0);
            if (!equatorial && !frames.contains(wire)) {
              auto next = dyn_cast<UnitaryOpInterface>(
                  *gate.getOutputQubit(0).user_begin());
              // Leave isolated native rotations and their angles intact.
              if (!next ||
                  !commutesWithZFrameOn(next, gate.getOutputQubit(0))) {
                continue;
              }
            }
            auto tail = gate;
            std::optional<std::array<RotationParameter, 4>> fusedAngles;
            if (equatorial) {
              if (auto composed = gate.getUnitaryMatrix<Matrix2x2>()) {
                auto next = dyn_cast<UnitaryOpInterface>(
                    *tail.getOutputQubit(0).user_begin());
                while (next && next->getBlock() == &block &&
                       next.isSingleQubit() && !isa<BarrierOp>(next)) {
                  const auto matrix = next.getUnitaryMatrix<Matrix2x2>();
                  if (!matrix) {
                    break;
                  }
                  composed->premultiplyBy(*matrix);
                  tail = next;
                  next = dyn_cast<UnitaryOpInterface>(
                      *tail.getOutputQubit(0).user_begin());
                }
                if (tail != gate) {
                  const auto angles =
                      anglesFromUnitary(*composed, SingleQubitBasis::ZYZ);
                  // Matrix resynthesis uses the same tolerance as Euler
                  // emission.
                  fusedAngles = {
                      std::abs(angles.theta) <= MATRIX_TOLERANCE ? 0.
                                                                 : angles.theta,
                      angles.phi,
                      angles.lambda,
                      angles.phase,
                  };
                }
              }
            }
            if (!fusedAngles && isa<ROp>(operation) && !frames.contains(wire)) {
              continue;
            }
            auto frame = take(wire);
            if (auto rotation = dyn_cast<RZOp>(operation);
                rotation && !fusedAngles) {
              frame.append(rewriter, loc, normalized(rotation.getTheta()));
            } else if (auto rotation = dyn_cast<ROp>(operation);
                       rotation && !fusedAngles) {
              const auto phi = addRotationParameters(
                  rewriter, loc, normalized(rotation.getPhi()),
                  mqt::scaleParameter(rewriter, loc, frame.value(rewriter, loc),
                                      -1.));
              wire = ROp::create(rewriter, loc, wire, rotation.getTheta(),
                                 mqt::variantToValue(rewriter, loc, phi));
            } else {
              auto angles = fusedAngles
                                ? fusedAngles
                                : zyzAnglesFromOperation(rewriter, loc, gate);
              if (!angles) {
                operation.emitError("equatorial synthesis requires a known "
                                    "single-qubit unitary");
                return WalkResult::interrupt();
              }
              auto [theta, phi, lambda, phase] = *angles;
              if (!isZero(theta)) {
                const auto outer = addRotationParameters(
                    rewriter, loc, lambda, frame.value(rewriter, loc));
                const auto axis = addRotationParameters(
                    rewriter, loc, std::numbers::pi / 2.,
                    mqt::scaleParameter(rewriter, loc, outer, -1.));
                wire = ROp::create(rewriter, loc, wire,
                                   mqt::variantToValue(rewriter, loc, theta),
                                   mqt::variantToValue(rewriter, loc, axis));
              }
              frame.append(rewriter, loc,
                           addRotationParameters(rewriter, loc, phi, lambda));
              if (!isZero(phase)) {
                GPhaseOp::create(rewriter, loc,
                                 mqt::variantToValue(rewriter, loc, phase));
              }
            }
            if (tail != gate) {
              rewriter.replaceAllUsesWith(tail.getOutputQubit(0), wire);
              while (tail != gate) {
                auto previous =
                    tail.getInputQubit(0).getDefiningOp<UnitaryOpInterface>();
                // The next block operation can be a member of this wire's run.
                if (iterator != block.end() &&
                    &*iterator == tail.getOperation()) {
                  ++iterator;
                }
                rewriter.eraseOp(tail);
                tail = previous;
              }
            }
            rewriter.replaceOp(&operation, wire);
            if (!frame.sums.empty()) {
              frames.try_emplace(wire, std::move(frame));
            }
            continue;
          }
          // Frames are local to this block. A successor can use a wire
          // directly without passing it as a branch operand.
          if (operation.getNumRegions() != 0 ||
              operation.getNumSuccessors() != 0) {
            SmallVector<std::pair<size_t, Value>> pending;
            for (const auto& [wire, frame] : frames) {
              pending.emplace_back(frame.order, wire);
            }
            llvm::sort(pending, [](const auto& a, const auto& b) {
              return a.first < b.first;
            });
            for (const auto& [order, wire] : pending) {
              flush(wire, loc);
            }
          } else {
            for (auto operand : llvm::to_vector(operation.getOperands())) {
              flush(operand, loc);
            }
          }
        }
        assert(frames.empty() && "all frames must reach a wire boundary");
      }
    }
    return WalkResult::advance();
  });
  return failure(result.wasInterrupted());
}

} // namespace mlir::qco::decomposition
