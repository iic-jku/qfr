/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "QPEUtils.h"

#include "mqt/Dialect/QC/Builder/QCProgramBuilder.h"

#include "QFTUtils.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Support/LLVM.h"

#include <cstdint>

namespace mqt::bench::detail {

using namespace mlir;

void measureEigenphase(qc::QCProgramBuilder& builder, int64_t precision,
                       Value result, Value initialPower,
                       const function_ref<Value(Value, Value)>& applyPower) {
  auto query = builder.allocQubitRegisterStorage(precision, "query");
  builder.scfFor(0, precision, 1, [&](Value index) {
    builder.h(builder.loadQubit(query, index));
  });
  auto zero = builder.indexConstant(0);
  auto one = builder.indexConstant(1);
  auto upper = builder.indexConstant(precision);
  auto last = builder.indexConstant(precision - 1);
  auto loop =
      scf::ForOp::create(builder, zero, upper, one, ValueRange{initialPower});
  {
    OpBuilder::InsertionGuard guard(builder);
    builder.setInsertionPointToStart(loop.getBody());
    auto index = arith::SubIOp::create(builder, last, loop.getInductionVar());
    auto control = builder.loadQubit(query, index);
    auto next = applyPower(control, loop.getRegionIterArg(0));
    scf::YieldOp::create(builder, ValueRange{next});
  }
  qft(builder, query, precision, true);
  builder.measureQubitRegister(query, result, precision);
}

} // namespace mqt::bench::detail
