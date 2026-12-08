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

#include "mqt/Dialect/QCO/Utils/Matrix.h"

#include "mlir/IR/OpDefinition.h"
#include "mlir/Support/LLVM.h"

#include "llvm/Support/ErrorHandling.h"

#include <complex>
#include <cstddef>
#include <optional>
#include <string_view>
#include <type_traits>
#include <utility>

namespace mlir::qco {

LogicalResult verifyUnitaryOpInterface(Operation* op);

}

// clang-format:off
#include "mqt/Dialect/QCO/IR/QCOInterfaces.h.inc" // IWYU pragma: export
// clang-format:on
