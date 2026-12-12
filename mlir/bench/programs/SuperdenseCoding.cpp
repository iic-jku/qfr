/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/SuperdenseCoding.hpp"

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

SmallVector<Value> superdenseCoding(qc::QCProgramBuilder& builder,
                                    const SuperdenseCoding& benchmark) {
  const auto& message = benchmark.options().message;
  const auto width = static_cast<int64_t>(message.size());
  auto qubits = builder.allocQubitRegisterStorage(width, "q");
  auto result =
      builder.allocClassicalBitRegister(width, benchmark.output().name);
  auto root = builder.loadQubit(qubits, builder.indexConstant(0));
  builder.h(root);
  builder.scfFor(1, width, 1, [&](Value index) {
    builder.cx(root, builder.loadQubit(qubits, index));
  });

  // Alice leaves Bob's last qubit untouched. Flipping the root flips every
  // other bit on decoding, so compensate on Alice's remaining qubits.
  if (message.back() == '1') {
    builder.z(root);
  }
  const bool flip = message.front() == '1';
  if (flip) {
    builder.x(root);
  }
  const detail::Bitstring bits(builder, message);
  auto invert = builder.boolConstant(flip);
  builder.scfFor(1, width - 1, 1, [&](Value index) {
    auto encode =
        arith::XOrIOp::create(builder, bits[index], invert).getResult();
    builder.scfIf(encode, [&] { builder.x(builder.loadQubit(qubits, index)); });
  });

  // Undo the GHZ preparation in reverse gate order.
  auto end = builder.indexConstant(width);
  builder.scfFor(1, width, 1, [&](Value index) {
    auto target = arith::SubIOp::create(builder, end, index);
    builder.cx(root, builder.loadQubit(qubits, target));
  });
  builder.h(root);
  builder.measureQubitRegister(qubits, result, width);
  return {result};
}

} // namespace mqt::bench
