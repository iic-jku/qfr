/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/DJ.hpp"

#include "mqt/Dialect/QC/Builder/QCProgramBuilder.h"

#include "Bitstring.h"
#include "Programs.h"

#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"

#include <cstdint>

namespace mqt::bench {

using namespace mlir;

SmallVector<Value> dj(qc::QCProgramBuilder& builder, const DJ& benchmark) {
  const auto width = static_cast<int64_t>(benchmark.output().width);
  auto query = builder.allocQubitRegisterStorage(width, "query");
  auto flag = builder.allocQubit();
  auto result =
      builder.allocClassicalBitRegister(width, benchmark.output().name);
  const detail::Bitstring mask(builder, benchmark.options().mask);

  builder.x(flag);
  builder.h(flag);
  builder.scfFor(0, width, 1, [&](Value index) {
    builder.h(builder.loadQubit(query, index));
  });
  if (benchmark.options().offset) {
    builder.x(flag);
  }
  builder.scfFor(0, width, 1, [&](Value index) {
    builder.scfIf(mask[index],
                  [&] { builder.cx(builder.loadQubit(query, index), flag); });
  });
  builder.scfFor(0, width, 1, [&](Value index) {
    builder.h(builder.loadQubit(query, index));
  });
  builder.measureQubitRegister(query, result, width);
  return {result};
}

} // namespace mqt::bench
