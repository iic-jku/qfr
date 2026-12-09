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
#include <optional>
#include <string>
#include <string_view>

namespace mqt::bench {

using namespace mlir;

namespace {

/// A Y rotation with contiguous controls, or an X gate when angle is absent.
struct PreparationGate {
  size_t target;
  std::optional<double> angle = std::nullopt;
  std::string_view controls;
  size_t firstControl = 0;
};

/// Keep qubits inverted between operations that use the same open controls.
class ControlMask {
public:
  ControlMask(qc::QCProgramBuilder& builder, ArrayRef<Value> data)
      : builder_(builder), data_(data), inverted_(data.size(), false) {}

  // An X in the circuit can be deferred until a later gate needs this wire.
  void toggle(size_t index) { inverted_[index] = !inverted_[index]; }

  void match(std::string_view bits, size_t first = 0) {
    for (const auto [index, bit] : llvm::enumerate(bits)) {
      set(first + bits.size() - 1 - index, bit == '0');
    }
  }

  void set(size_t index, bool inverted) {
    if (inverted_[index] != inverted) {
      builder_.x(data_[index]);
      inverted_[index] = inverted;
    }
  }

  void setAll(bool inverted) {
    for (size_t index = 0; index < data_.size(); ++index) {
      set(index, inverted);
    }
  }

private:
  qc::QCProgramBuilder& builder_;
  ArrayRef<Value> data_;
  SmallVector<bool> inverted_;
};

} // namespace

/// Prepare the marked bitstring and a uniform superposition over all other
/// bitstrings using two controlled rotations per adjacent pair.
static SmallVector<PreparationGate>
singletonPreparation(const QAEProblem& problem) {
  SmallVector<PreparationGate> gates;
  const auto& mark = problem.goodStates.front();
  const auto first = mark.size() - 1;
  const auto good = std::sqrt(problem.amplitude);
  const auto bad = std::sqrt(1. - problem.amplitude);
  // Seed the two branches with a small rotation even close to an endpoint.
  if (good < bad) {
    gates.push_back({first});
    gates.push_back({first, -2. * std::atan2(good, bad)});
  } else {
    gates.push_back({first, 2. * std::atan2(bad, good)});
  }
  for (size_t i = first; i != 0; --i) {
    // 00 stays all zero. From 10, one suffix stays in 10 and the remaining
    // 2^(i+1)-2 suffixes split equally between 01 and 11. The second wire
    // now selects the nonzero suffixes for the next pair.
    const auto others = std::ldexp(1., static_cast<int>(i + 1)) - 2.;
    gates.push_back({i - 1, 2. * std::atan(std::sqrt(others)), "1", i});
    gates.push_back({i, -std::numbers::pi / 2., "1", i - 1});
  }
  for (const auto [index, bit] : llvm::enumerate(mark)) {
    if (bit == '1') {
      gates.push_back({first - index});
    }
  }
  return gates;
}

/// Compute the rotations that prepare the QAE input state.
///
/// Each Y rotation splits a prefix's probability between its children.
/// Prefixes containing only bad states share a uniform rotation at each depth.
static SmallVector<PreparationGate>
prefixPreparation(const QAEProblem& problem) {
  const auto& states = problem.goodStates;
  const auto width = states.front().size();
  const auto space = std::ldexp(1., static_cast<int>(width));
  const auto goodWeight = std::sqrt(problem.amplitude) /
                          std::sqrt(static_cast<double>(states.size()));
  const auto badWeight = std::sqrt(1. - problem.amplitude) /
                         std::sqrt(space - static_cast<double>(states.size()));
  SmallVector<PreparationGate> gates;
  for (size_t depth = 0; depth < width; ++depth) {
    const auto target = width - 1 - depth;
    const auto childSize = std::ldexp(1., static_cast<int>(target));
    if (depth != 0) {
      gates.push_back({target, std::numbers::pi / 2.});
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
        gates.push_back({target, 2. * std::atan2(right, left)});
      } else if (left != right) {
        const auto correction = 2. * std::atan2(right - left, right + left);
        gates.push_back({target, correction, prefix, target + 1});
      }
      first = last;
    }
  }
  return gates;
}

static void prepareState(qc::QCProgramBuilder& builder, ArrayRef<Value> data,
                         ArrayRef<PreparationGate> gates, ControlMask& mask,
                         bool inverse = false) {
  const auto apply = [&](const PreparationGate& gate) {
    const auto& [target, angle, controls, first] = gate;
    if (!angle) {
      mask.toggle(target);
      return;
    }
    const auto theta = inverse ? -*angle : *angle;
    // An earlier operation may have used this target as an open control.
    mask.set(target, false);
    mask.match(controls, first);
    if (controls.empty()) {
      builder.ry(theta, data[target]);
    } else {
      builder.mcry(theta, data.slice(first, controls.size()), data[target]);
    }
  };
  if (inverse) {
    llvm::for_each(llvm::reverse(gates), apply);
  } else {
    llvm::for_each(gates, apply);
  }
}

static void applyGroverStep(qc::QCProgramBuilder& builder, ArrayRef<Value> data,
                            const QAEProblem& problem,
                            ArrayRef<PreparationGate> gates,
                            Value control = {}) {
  ControlMask mask(builder, data);
  for (const auto& state : problem.goodStates) {
    mask.match(state);
    detail::markAllOnesPhase(builder, data, control);
  }
  prepareState(builder, data, gates, mask, true);
  mask.setAll(true);
  detail::markAllOnesPhase(builder, data, control);
  prepareState(builder, data, gates, mask);
  mask.setAll(false);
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
  const auto gates = problem.goodStates.size() == 1
                         ? singletonPreparation(problem)
                         : prefixPreparation(problem);
  ControlMask mask(builder, data.qubits);
  prepareState(builder, data.qubits, gates, mask);
  mask.setAll(false);
  if (const auto iterations = benchmark.groverIterations()) {
    if (*iterations != 0) {
      builder.scfFor(0, static_cast<int64_t>(*iterations), 1, [&](Value) {
        applyGroverStep(builder, data.qubits, problem, gates);
      });
    }
    builder.measureQubitRegister(data.value, result, width);
    return {result};
  }
  detail::measureEigenphase(
      builder, outputWidth, result, builder.indexConstant(1),
      [&](Value control, Value power) {
        builder.scfFor(0, power, 1, [&](Value) {
          applyGroverStep(builder, data.qubits, problem, gates, control);
        });
        return arith::AddIOp::create(builder, power, power).getResult();
      });
  return {result};
}

} // namespace mqt::bench
