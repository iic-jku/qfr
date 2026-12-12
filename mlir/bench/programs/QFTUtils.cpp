/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "QFTUtils.h"

#include "mqt/Dialect/QC/Builder/QCProgramBuilder.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"

#include <cstddef>
#include <cstdint>
#include <numbers>
#include <ranges>
#include <string_view>

namespace mqt::bench::detail {

using namespace mlir;

Value binaryInput(qc::QCProgramBuilder& builder, std::string_view input,
                  bool extend) {
  SmallVector<bool> bits;
  bits.reserve(input.size() + 1U);
  for (const char bit : input | std::views::reverse) {
    bits.push_back(bit == '1');
  }
  if (extend) {
    bits.push_back(false);
  }

  const auto type = RankedTensorType::get({static_cast<int64_t>(bits.size())},
                                          builder.getI1Type());
  const auto value = DenseElementsAttr::get(type, ArrayRef<bool>(bits));
  return arith::ConstantOp::create(builder, value).getResult();
}

void prepareRegister(qc::QCProgramBuilder& builder, Value reg,
                     std::string_view bits) {
  for (size_t first = 0; first < bits.size();) {
    auto last = bits.find_first_not_of(bits[first], first);
    if (last == std::string_view::npos) {
      last = bits.size();
    }
    if (bits[first] != '0') {
      builder.scfFor(static_cast<int64_t>(bits.size() - last),
                     static_cast<int64_t>(bits.size() - first), 1,
                     [&](Value index) {
                       auto qubit = builder.loadQubit(reg, index);
                       if (bits[first] == '+') {
                         builder.h(qubit);
                       } else {
                         builder.x(qubit);
                       }
                     });
    }
    first = last;
  }
}

void phaseRotationLoop(
    qc::QCProgramBuilder& builder, Value lower, Value upper, Value step,
    Value initialAngle, Value scale,
    const function_ref<void(Value angle, Value index)>& body) {
  auto loop =
      scf::ForOp::create(builder, lower, upper, step, ValueRange{initialAngle});
  OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPointToStart(loop.getBody());
  auto angle = loop.getRegionIterArg(0);
  body(angle, loop.getInductionVar());
  auto next = arith::MulFOp::create(builder, angle, scale).getResult();
  scf::YieldOp::create(builder, ValueRange{next});
}

void phaseAdditionLoop(
    qc::QCProgramBuilder& builder, int64_t width,
    const function_ref<Value(Value target)>& bit,
    const function_ref<void(Value angle, Value target)>& body, bool inverse) {
  auto zero = builder.floatConstant(0.);
  auto half = builder.floatConstant(0.5);
  auto pi =
      builder.floatConstant(inverse ? -std::numbers::pi : std::numbers::pi);
  auto loop = scf::ForOp::create(builder, builder.indexConstant(0),
                                 builder.indexConstant(width),
                                 builder.indexConstant(1), ValueRange{zero});
  OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPointToStart(loop.getBody());
  auto target = loop.getInductionVar();
  auto angle = advancePhaseCorrection(builder, loop.getRegionIterArg(0),
                                      bit(target), half, pi);
  body(angle, target);
  scf::YieldOp::create(builder, ValueRange{angle});
}

Value advancePhaseCorrection(qc::QCProgramBuilder& builder, Value correction,
                             Value inputBit, Value half, Value firstAngle) {
  auto scaled = arith::MulFOp::create(builder, correction, half);
  auto bit = arith::UIToFPOp::create(builder, builder.getF64Type(), inputBit);
  auto contribution = arith::MulFOp::create(builder, bit, firstAngle);
  return arith::AddFOp::create(builder, scaled, contribution);
}

void measurePhaseRounds(qc::QCProgramBuilder& builder, Value query,
                        Value result, int64_t prefix, int64_t precision,
                        double firstAngle, function_ref<void(Value)> prepare) {
  auto half = builder.floatConstant(0.5);
  auto angle = builder.floatConstant(firstAngle);
  auto correction = builder.floatConstant(0.);
  const auto rounds = [&](int64_t begin, int64_t end,
                          function_ref<void(Value)> init) {
    if (begin == end) {
      return;
    }
    auto loop = scf::ForOp::create(
        builder, builder.indexConstant(begin), builder.indexConstant(end),
        builder.indexConstant(1), ValueRange{correction},
        [&](OpBuilder& b, Location loc, Value round, ValueRange args) {
          init(round);
          builder.p(args.front(), query);
          builder.h(query);
          auto bit = builder.measure(query, result, round);
          builder.reset(query);
          auto next =
              advancePhaseCorrection(builder, args.front(), bit, half, angle);
          scf::YieldOp::create(b, loc, ValueRange{next});
        });
    correction = loop.getResult(0);
  };
  rounds(0, prefix, [&](Value) { builder.h(query); });
  rounds(prefix, precision, prepare);
}

void qft(qc::QCProgramBuilder& builder, Value qubitRegister, int64_t qubits,
         bool inverse) {
  auto zero = builder.indexConstant(0);
  auto one = builder.indexConstant(1);
  auto upper = builder.indexConstant(qubits);
  auto last = builder.indexConstant(qubits - 1);
  auto firstAngle =
      builder.floatConstant((inverse ? -1. : 1.) * std::numbers::pi / 2.);
  auto half = builder.floatConstant(0.5);
  builder.scfFor(zero, upper, 1, [&](Value target) {
    if (!inverse) {
      target = arith::SubIOp::create(builder, last, target);
      builder.h(builder.loadQubit(qubitRegister, target));
    }
    auto previous = arith::SubIOp::create(builder, target, one).getResult();
    phaseRotationLoop(
        builder, zero, target, one, firstAngle, half,
        [&](Value angle, Value distance) {
          auto control =
              arith::SubIOp::create(builder, previous, distance).getResult();
          builder.cp(angle, builder.loadQubit(qubitRegister, control),
                     builder.loadQubit(qubitRegister, target));
        });
    if (inverse) {
      builder.h(builder.loadQubit(qubitRegister, target));
    }
  });
}

} // namespace mqt::bench::detail
