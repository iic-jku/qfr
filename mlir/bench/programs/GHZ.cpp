/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/GHZ.hpp"

#include "mqt/Dialect/QC/Builder/QCProgramBuilder.h"

#include "Programs.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Support/LLVM.h"

#include <cstdint>

namespace mqt::bench {

using namespace mlir;

static void prepareDynamicGHZ(qc::QCProgramBuilder& b, Value q, Value result,
                              int64_t size) {
  auto one = b.indexConstant(1);
  b.scfFor(0, size, 2, [&](Value i) { b.h(b.loadQubit(q, i)); });
  // Each interior odd qubit records the parity of its even neighbors.
  b.scfFor(1, size - 1, 2, [&](Value i) {
    auto odd = b.loadQubit(q, i);
    b.cx(b.loadQubit(q, arith::SubIOp::create(b, i, one)), odd);
    b.cx(b.loadQubit(q, arith::AddIOp::create(b, i, one)), odd);
  });
  b.scfFor(1, size, 2, [&](Value i) {
    auto odd = b.loadQubit(q, i);
    auto bit = b.measure(odd, result, i);
    b.scfIf(bit, [&] { b.x(odd); });
  });
  // The prefix XOR aligns each even qubit with qubit zero. Final readout
  // overwrites the intermediate parity bits in the result register.
  auto two = b.indexConstant(2);
  auto loop = scf::ForOp::create(b, two, b.indexConstant(size), two,
                                 ValueRange{b.boolConstant(false)});
  {
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToStart(loop.getBody());
    auto i = loop.getInductionVar();
    auto bit = b.loadClassicalBit(result,
                                  arith::SubIOp::create(b, i, one).getResult());
    auto parity = arith::XOrIOp::create(b, loop.getRegionIterArg(0), bit);
    b.scfIf(parity, [&] { b.x(b.loadQubit(q, i)); });
    scf::YieldOp::create(b, ValueRange{parity.getResult()});
  }
  b.scfFor(1, size, 2, [&](Value i) {
    b.cx(b.loadQubit(q, arith::SubIOp::create(b, i, one)), b.loadQubit(q, i));
  });
}

SmallVector<Value> ghz(qc::QCProgramBuilder& b, const GHZ& benchmark) {
  const auto& options = benchmark.options();
  const auto size = static_cast<int64_t>(options.qubits);
  auto q = b.allocQubitRegisterStorage(size, "q");
  auto result = b.allocClassicalBitRegister(size, benchmark.output().name);

  if (options.topology == GHZTopology::DynamicLinear && size > 1) {
    prepareDynamicGHZ(b, q, result, size);
  } else {
    auto root = b.loadQubit(q, b.indexConstant(0));
    b.h(root);
    if (options.topology == GHZTopology::Linear) {
      auto one = b.indexConstant(1);
      b.scfFor(1, size, 1, [&](Value iv) {
        auto previous = arith::SubIOp::create(b, iv, one);
        b.cx(b.loadQubit(q, previous), b.loadQubit(q, iv));
      });
    } else {
      b.scfFor(1, size, 1, [&](Value iv) { b.cx(root, b.loadQubit(q, iv)); });
    }
  }

  if (options.basis == GHZBasis::X) {
    b.scfFor(0, size, 1, [&](Value iv) { b.h(b.loadQubit(q, iv)); });
  }
  b.measureQubitRegister(q, result, size);

  return {result};
}
} // namespace mqt::bench
