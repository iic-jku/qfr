/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/Bell.hpp"

#include "mqt/Dialect/QC/Builder/QCProgramBuilder.h"

#include "Programs.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"

#include <cstdint>

namespace mqt::bench {

using namespace mlir;

SmallVector<Value> bell(qc::QCProgramBuilder& builder, const Bell& benchmark) {
  const auto width = static_cast<int64_t>(benchmark.output().width);
  auto qubits = builder.allocQubitRegisterStorage(width, "q");
  auto result =
      builder.allocClassicalBitRegister(width, benchmark.output().name);
  auto one = builder.indexConstant(1);
  builder.scfFor(0, width, 2, [&](Value index) {
    auto first = builder.loadQubit(qubits, index);
    auto next = arith::AddIOp::create(builder, index, one);
    builder.h(first);
    builder.cx(first, builder.loadQubit(qubits, next));
  });
  builder.measureQubitRegister(qubits, result, width);
  return {result};
}

} // namespace mqt::bench
