/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/QFT.hpp"

#include "mqt/Dialect/QC/Builder/QCProgramBuilder.h"

#include "Programs.h"
#include "QFTUtils.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"

#include <cstdint>
#include <numbers>

namespace mqt::bench {

using namespace mlir;

[[nodiscard]] static SmallVector<Value>
standardQFT(qc::QCProgramBuilder& builder, const QFT& benchmark) {
  const auto& options = benchmark.options();
  const auto qubits = static_cast<int64_t>(options.qubits);
  const bool ghzInput = options.input == QFTInput::GHZ;
  auto query = builder.allocQubitRegisterStorage(qubits, "query");
  auto result =
      builder.allocClassicalBitRegister(qubits, benchmark.output().name);

  auto last = builder.indexConstant(qubits - 1);
  if (ghzInput) {
    builder.h(builder.loadQubit(query, last));
    auto one = builder.indexConstant(1);
    builder.scfFor(0, qubits - 1, 1, [&](Value step) {
      auto control = arith::SubIOp::create(builder, last, step);
      auto target = arith::SubIOp::create(builder, control, one);
      builder.cx(builder.loadQubit(query, control),
                 builder.loadQubit(query, target));
    });
  } else {
    builder.scfFor(
        static_cast<int64_t>(options.periodExponent), qubits, 1,
        [&](Value index) { builder.h(builder.loadQubit(query, index)); });
  }
  detail::qft(builder, query, qubits);

  if (ghzInput) {
    // MQT Bench applies the full QFT, including its final swaps.
    builder.scfFor(0, qubits / 2, 1, [&](Value index) {
      auto other = arith::SubIOp::create(builder, last, index);
      builder.swap(builder.loadQubit(query, index),
                   builder.loadQubit(query, other));
    });
    builder.measureQubitRegister(query, result, qubits);
  } else {
    builder.scfFor(0, qubits, 1, [&](Value index) {
      auto resultIndex = arith::SubIOp::create(builder, last, index);
      builder.measure(builder.loadQubit(query, index), result, resultIndex);
    });
  }
  return {result};
}

[[nodiscard]] static SmallVector<Value>
semiclassicalQFT(qc::QCProgramBuilder& builder, const QFT& benchmark) {
  const auto& options = benchmark.options();
  const auto qubits = static_cast<int64_t>(options.qubits);
  const auto period = static_cast<int64_t>(options.periodExponent);
  auto query = builder.allocQubit();
  auto result =
      builder.allocClassicalBitRegister(qubits, benchmark.output().name);
  detail::measurePhaseRounds(builder, query, result, qubits - period, qubits,
                             std::numbers::pi / 2., [](Value) {});
  return {result};
}

SmallVector<Value> qft(qc::QCProgramBuilder& builder, const QFT& benchmark) {
  return benchmark.options().method == QFTMethod::Standard
             ? standardQFT(builder, benchmark)
             : semiclassicalQFT(builder, benchmark);
}

} // namespace mqt::bench
