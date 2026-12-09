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
  auto query = builder.allocQubitRegisterStorage(width, "query");
  auto output = builder.allocQubitRegisterStorage(width, "output");
  auto result =
      builder.allocClassicalBitRegister(width, benchmark.output().name);
  const detail::Bitstring bits(builder, hidden);

  builder.scfFor(0, width, 1, [&](Value index) {
    auto input = builder.loadQubit(query, index);
    builder.h(input);
    builder.cx(input, builder.loadQubit(output, index));
  });
  // For a set bit j of s, f(x) = x XOR (x_j * s) identifies x and x XOR s.
  const auto pivot = static_cast<int64_t>(hidden.size() - 1 - hidden.find('1'));
  auto control = builder.loadQubit(query, builder.indexConstant(pivot));
  builder.scfFor(0, width, 1, [&](Value index) {
    builder.scfIf(bits[index], [&] {
      builder.cx(control, builder.loadQubit(output, index));
    });
  });
  builder.scfFor(0, width, 1, [&](Value index) {
    builder.h(builder.loadQubit(query, index));
  });
  builder.measureQubitRegister(query, result, width);
  return {result};
}

} // namespace mqt::bench
