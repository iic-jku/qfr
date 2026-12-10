/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/RippleCarryAdder.hpp"

#include "mqt/Dialect/QC/Builder/QCProgramBuilder.h"

#include "Programs.h"
#include "QFTUtils.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/StringRef.h"

#include <cstddef>
#include <cstdint>
#include <string_view>

namespace mqt::bench {

using namespace mlir;

static void prepareOperand(qc::QCProgramBuilder& builder, Value reg,
                           std::string_view bits) {
  // Keep long zero gaps out of the circuit. Dense inputs use one fixed loop
  // so their serialized JEFF programs can still map wires before execution.
  const auto runs = llvm::StringRef(bits).count("01") +
                    static_cast<size_t>(bits.front() == '1');
  if (runs <= 2 || runs < bits.size() / 64) {
    detail::prepareRegister(builder, reg, bits);
    return;
  }
  auto mask = detail::binaryInput(builder, bits);
  builder.scfFor(0, static_cast<int64_t>(bits.size()), 1, [&](Value index) {
    auto bit =
        tensor::ExtractOp::create(builder, mask, ValueRange{index}).getResult();
    builder.scfIf(bit, [&] { builder.x(builder.loadQubit(reg, index)); });
  });
}

static void cdkm(qc::QCProgramBuilder& builder, int64_t width, Value a, Value b,
                 Value carryIn, Value carryOut) {
  const auto majority = [&](Value x, Value y, Value carry) {
    builder.cx(x, y);
    builder.cx(x, carry);
    builder.mcx({carry, y}, x);
  };
  const auto unmajorityAndAdd = [&](Value x, Value y, Value carry) {
    builder.mcx({carry, y}, x);
    builder.cx(x, carry);
    builder.cx(carry, y);
  };
  auto zero = builder.indexConstant(0);
  auto one = builder.indexConstant(1);
  auto last = builder.indexConstant(width - 1);
  auto firstA = builder.loadQubit(a, zero);
  auto firstB = builder.loadQubit(b, zero);
  majority(firstA, firstB, carryIn);
  builder.scfFor(1, width, 1, [&](Value index) {
    auto previous = arith::SubIOp::create(builder, index, one);
    majority(builder.loadQubit(a, index), builder.loadQubit(b, index),
             builder.loadQubit(a, previous));
  });
  if (carryOut) {
    builder.cx(builder.loadQubit(a, last), carryOut);
  }
  builder.scfFor(0, width - 1, 1, [&](Value offset) {
    auto index = arith::SubIOp::create(builder, last, offset);
    auto previous = arith::SubIOp::create(builder, index, one);
    unmajorityAndAdd(builder.loadQubit(a, index), builder.loadQubit(b, index),
                     builder.loadQubit(a, previous));
  });
  unmajorityAndAdd(firstA, firstB, carryIn);
}

static void vbe(qc::QCProgramBuilder& builder, int64_t width, Value a, Value b,
                Value carryIn, Value carryOut) {
  const auto propagate = [&](Value x, Value y, Value in, Value out) {
    builder.mcx({x, y}, out);
    if (in) {
      builder.cx(x, y);
      builder.mcx({in, y}, out);
    }
  };
  const auto sum = [&](Value x, Value y, Value in) {
    builder.cx(x, y);
    if (in) {
      builder.cx(in, y);
    }
  };
  const auto uncomputeAndAdd = [&](Value x, Value y, Value in, Value out) {
    if (in) {
      builder.mcx({in, y}, out);
      builder.cx(x, y);
    }
    builder.mcx({x, y}, out);
    sum(x, y, in);
  };

  auto zero = builder.indexConstant(0);
  auto one = builder.indexConstant(1);
  auto firstA = builder.loadQubit(a, zero);
  auto firstB = builder.loadQubit(b, zero);
  Value helper, firstCarry;
  auto highCarry = carryIn;
  if (width > 1) {
    helper = builder.allocQubitRegisterStorage(width - 1, "helper");
    firstCarry = builder.loadQubit(helper, zero);
    propagate(firstA, firstB, carryIn, firstCarry);
    builder.scfFor(1, width - 1, 1, [&](Value index) {
      auto previous = arith::SubIOp::create(builder, index, one);
      propagate(builder.loadQubit(a, index), builder.loadQubit(b, index),
                builder.loadQubit(helper, previous),
                builder.loadQubit(helper, index));
    });
    highCarry = builder.loadQubit(helper, builder.indexConstant(width - 2));
  }

  auto last = builder.indexConstant(width - 1);
  auto lastA = builder.loadQubit(a, last);
  auto lastB = builder.loadQubit(b, last);
  if (carryOut) {
    propagate(lastA, lastB, highCarry, carryOut);
    if (highCarry) {
      builder.cx(lastA, lastB);
    }
  }
  // Fixed-width VBE uses the carry entering the highest bit for its final sum.
  sum(lastA, lastB, highCarry);
  if (width > 1) {
    builder.scfFor(1, width - 1, 1, [&](Value offset) {
      auto index = arith::SubIOp::create(builder, last, offset);
      auto previous = arith::SubIOp::create(builder, index, one);
      uncomputeAndAdd(builder.loadQubit(a, index), builder.loadQubit(b, index),
                      builder.loadQubit(helper, previous),
                      builder.loadQubit(helper, index));
    });
    uncomputeAndAdd(firstA, firstB, carryIn, firstCarry);
  }
}

SmallVector<Value> rippleCarryAdder(qc::QCProgramBuilder& builder,
                                    const RippleCarryAdder& benchmark) {
  const auto& options = benchmark.options();
  const auto width = static_cast<int64_t>(options.addend.size());
  Value carryIn, carryOut;
  if (options.kind == RippleCarryAdderKind::Full) {
    carryIn = builder.allocQubitRegister(1, "cin")[0];
  }
  auto a = builder.allocQubitRegisterStorage(width, "a");
  auto b = builder.allocQubitRegisterStorage(width, "b");
  if (options.kind != RippleCarryAdderKind::Fixed) {
    carryOut = builder.allocQubitRegister(1, "cout")[0];
  }
  if (options.carryIn) {
    builder.x(carryIn);
  }
  prepareOperand(builder, a, options.addend);
  prepareOperand(builder, b, options.accumulator);
  if (options.method == RippleCarryAdderMethod::CDKM) {
    if (!carryIn) {
      carryIn = builder.allocQubitRegister(1, "help")[0];
    }
    cdkm(builder, width, a, b, carryIn, carryOut);
  } else {
    vbe(builder, width, a, b, carryIn, carryOut);
  }

  auto result = builder.allocClassicalBitRegister(
      static_cast<int64_t>(benchmark.output().width), benchmark.output().name);
  builder.measureQubitRegister(b, result, width);
  if (carryOut) {
    builder.measure(carryOut, result, builder.indexConstant(width));
  }
  return {result};
}

} // namespace mqt::bench
