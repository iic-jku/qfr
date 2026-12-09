/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "Bitstring.h"

#include "mqt/Dialect/QC/Builder/QCProgramBuilder.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"

#include <cstdint>
#include <ranges>
#include <string_view>

namespace mqt::bench::detail {

using namespace mlir;

Bitstring::Bitstring(qc::QCProgramBuilder& builder, std::string_view bits)
    : builder_(builder) {
  SmallVector<bool> values;
  values.reserve(bits.size());
  for (const char bit : bits | std::views::reverse) {
    values.push_back(bit == '1');
  }
  const auto type = RankedTensorType::get({static_cast<int64_t>(values.size())},
                                          builder.getI1Type());
  auto value = DenseElementsAttr::get(type, ArrayRef<bool>(values));
  bits_ = arith::ConstantOp::create(builder, value).getResult();
}

Value Bitstring::operator[](Value index) const {
  return tensor::ExtractOp::create(builder_, bits_, ValueRange{index})
      .getResult();
}

} // namespace mqt::bench::detail
