/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/QAE.hpp"

#include "mqt/Dialect/QC/Builder/QCProgramBuilder.h"

#include "GroverUtils.h"
#include "Programs.h"
#include "QPEUtils.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <string>
#include <string_view>

namespace mqt::bench {

using namespace mlir;

namespace {

struct PreparationRotation {
  size_t target;
  std::string_view prefix;
  double angle;
};

} // namespace

/// Compute the rotations that prepare the QAE input state.
///
/// Each Y rotation splits a prefix's probability between its children.
/// Prefixes containing only bad states share a uniform rotation at each depth.
static SmallVector<PreparationRotation>
preparationRotations(const QAEProblem& problem) {
  const auto& states = problem.goodStates;
  const auto width = states.front().size();
  const auto space = std::ldexp(1., static_cast<int>(width));
  const auto goodWeight = std::sqrt(problem.amplitude) /
                          std::sqrt(static_cast<double>(states.size()));
  const auto badWeight = std::sqrt(1. - problem.amplitude) /
                         std::sqrt(space - static_cast<double>(states.size()));
  SmallVector<PreparationRotation> rotations;
  for (size_t depth = 0; depth < width; ++depth) {
    const auto target = width - 1 - depth;
    const auto childSize = std::ldexp(1., static_cast<int>(target));
    if (depth != 0) {
      rotations.push_back({target, {}, std::numbers::pi / 2.});
    }
    for (auto first = states.begin(); first != states.end();) {
      const auto prefix = std::string_view(*first).substr(0, depth);
      const auto last =
          std::partition_point(first, states.end(), [&](const auto& state) {
            return state.starts_with(prefix);
          });
      const auto middle = std::partition_point(
          first, last, [&](const auto& state) { return state[depth] == '0'; });
      const auto weight = [&](double good) {
        return std::hypot(std::sqrt(good) * goodWeight,
                          std::sqrt(childSize - good) * badWeight);
      };
      const auto left = weight(static_cast<double>(middle - first));
      const auto right = weight(static_cast<double>(last - middle));
      if (depth == 0) {
        rotations.push_back({target, {}, 2. * std::atan2(right, left)});
      } else if (left != right) {
        const auto correction = 2. * std::atan2(right - left, right + left);
        rotations.push_back({target, prefix, correction});
      }
      first = last;
    }
  }
  return rotations;
}

static void prepareState(qc::QCProgramBuilder& builder, ArrayRef<Value> data,
                         ArrayRef<PreparationRotation> rotations,
                         bool inverse = false) {
  const auto apply = [&](const PreparationRotation& rotation) {
    const auto [target, prefix, angle] = rotation;
    const auto theta = inverse ? -angle : angle;
    if (prefix.empty()) {
      builder.ry(theta, data[target]);
    } else {
      auto controls = data.drop_front(target + 1);
      detail::maskMarkedState(builder, controls, prefix);
      builder.mcry(theta, controls, data[target]);
      detail::maskMarkedState(builder, controls, prefix);
    }
  };
  if (inverse) {
    llvm::for_each(llvm::reverse(rotations), apply);
  } else {
    llvm::for_each(rotations, apply);
  }
}

static void applyGroverStep(qc::QCProgramBuilder& builder, ArrayRef<Value> data,
                            const QAEProblem& problem,
                            ArrayRef<PreparationRotation> rotations,
                            Value control = {}) {
  for (const auto& state : problem.goodStates) {
    detail::markPhase(builder, data, state, control);
  }
  prepareState(builder, data, rotations, true);
  detail::markPhase(builder, data, std::string(data.size(), '0'), control);
  prepareState(builder, data, rotations);
  // The control makes the Grover step's global phase observable.
  if (control) {
    builder.z(control);
  }
}

SmallVector<Value> qae(qc::QCProgramBuilder& builder, const QAE& benchmark) {
  const auto& problem = benchmark.options().problem;
  const auto width = static_cast<int64_t>(problem.goodStates.front().size());
  const auto outputWidth = static_cast<int64_t>(benchmark.output().width);
  auto data = builder.allocQubitRegister(width, "data");
  auto result =
      builder.allocClassicalBitRegister(outputWidth, benchmark.output().name);
  const auto rotations = preparationRotations(problem);
  prepareState(builder, data.qubits, rotations);
  if (const auto iterations = benchmark.groverIterations()) {
    if (*iterations != 0) {
      builder.scfFor(0, static_cast<int64_t>(*iterations), 1, [&](Value) {
        applyGroverStep(builder, data.qubits, problem, rotations);
      });
    }
    builder.measureQubitRegister(data.value, result, width);
    return {result};
  }
  detail::measureEigenphase(
      builder, outputWidth, result, builder.indexConstant(1),
      [&](Value control, Value power) {
        builder.scfFor(0, power, 1, [&](Value) {
          applyGroverStep(builder, data.qubits, problem, rotations, control);
        });
        return arith::AddIOp::create(builder, power, power).getResult();
      });
  return {result};
}

} // namespace mqt::bench
