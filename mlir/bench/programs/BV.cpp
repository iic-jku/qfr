/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/BV.hpp"

#include "mqt/Dialect/QC/Builder/QCProgramBuilder.h"

#include "Bitstring.h"
#include "Programs.h"

#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"

#include <cstdint>

namespace mqt::bench {

using namespace mlir;

SmallVector<Value> bv(qc::QCProgramBuilder& builder, const BV& benchmark) {
  const auto width = static_cast<int64_t>(benchmark.output().width);
  auto flag = builder.allocQubit();
  auto result =
      builder.allocClassicalBitRegister(width, benchmark.output().name);
  const detail::Bitstring hidden(builder, benchmark.options().hiddenBitstring);
  builder.x(flag);

  if (benchmark.options().method == BVMethod::Dynamic) {
    auto query = builder.allocQubit();
    builder.scfFor(0, width, 1, [&](Value index) {
      builder.h(query);
      builder.scfIf(hidden[index], [&] { builder.cz(query, flag); });
      builder.h(query);
      builder.measure(query, result, index);
      builder.reset(query);
    });
    return {result};
  }

  auto query = builder.allocQubitRegisterStorage(width, "query");
  builder.scfFor(0, width, 1, [&](Value index) {
    builder.h(builder.loadQubit(query, index));
  });
  builder.scfFor(0, width, 1, [&](Value index) {
    builder.scfIf(hidden[index],
                  [&] { builder.cz(builder.loadQubit(query, index), flag); });
  });
  builder.scfFor(0, width, 1, [&](Value index) {
    builder.h(builder.loadQubit(query, index));
  });
  builder.measureQubitRegister(query, result, width);
  return {result};
}

} // namespace mqt::bench
