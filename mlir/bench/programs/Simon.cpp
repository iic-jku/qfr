/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/Simon.hpp"

#include "mqt/Dialect/QC/Builder/QCProgramBuilder.h"

#include "Bitstring.h"
#include "Programs.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"

#include <cstdint>
#include <string>

namespace mqt::bench {

using namespace mlir;

SmallVector<Value> simon(qc::QCProgramBuilder& builder,
                         const Simon& benchmark) {
  const auto& hidden = benchmark.options().hiddenBitstring;
  const auto width = static_cast<int64_t>(hidden.size());
  // Keep entangled input and output wires adjacent in the decision diagram.
  auto qubits = builder.allocQubitRegisterStorage(2 * width, "q");
  auto result =
      builder.allocClassicalBitRegister(width, benchmark.output().name);
  const detail::Bitstring bits(builder, hidden);
  auto one = builder.indexConstant(1);
  auto two = builder.indexConstant(2);

  builder.scfFor(0, 2 * width, 2, [&](Value index) {
    auto input = builder.loadQubit(qubits, index);
    auto output = arith::AddIOp::create(builder, index, one);
    builder.h(input);
    builder.cx(input, builder.loadQubit(qubits, output));
  });
  // MQT Bench uses the lowest set logical bit j in f(x) = x XOR (x_j * s).
  const auto pivot =
      static_cast<int64_t>(hidden.size() - 1 - hidden.rfind('1'));
  auto control = builder.loadQubit(qubits, builder.indexConstant(2 * pivot));
  builder.scfFor(0, width, 1, [&](Value index) {
    builder.scfIf(bits[index], [&] {
      auto input = arith::MulIOp::create(builder, index, two);
      auto output = arith::AddIOp::create(builder, input, one);
      builder.cx(control, builder.loadQubit(qubits, output));
    });
  });
  // Apply the final Hadamards from the DD root down for dense periods.
  auto lastInput = builder.indexConstant(2 * (width - 1));
  builder.scfFor(0, 2 * width, 2, [&](Value offset) {
    auto input = arith::SubIOp::create(builder, lastInput, offset);
    builder.h(builder.loadQubit(qubits, input));
  });
  builder.scfFor(0, width, 1, [&](Value index) {
    auto input = arith::MulIOp::create(builder, index, two);
    builder.measure(builder.loadQubit(qubits, input), result, index);
  });
  return {result};
}

} // namespace mqt::bench
