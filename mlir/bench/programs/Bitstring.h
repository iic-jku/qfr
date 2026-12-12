/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#pragma once

#include "mlir/IR/Value.h"

#include <string_view>

namespace mlir::qc {
class QCProgramBuilder;
} // namespace mlir::qc

namespace mqt::bench::detail {

/// Store a big-endian bitstring as a constant indexed by qubit number.
class Bitstring {
public:
  Bitstring(mlir::qc::QCProgramBuilder& builder, std::string_view bits);

  [[nodiscard]] mlir::Value operator[](mlir::Value index) const;

private:
  mlir::qc::QCProgramBuilder& builder_;
  mlir::Value bits_;
};

} // namespace mqt::bench::detail
