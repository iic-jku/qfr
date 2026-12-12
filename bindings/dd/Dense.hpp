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

#include "dd/DDDefinitions.hpp"
#include "dd/Node.hpp"

#include "nanobind/ndarray.h"

#include <complex>
#include <cstddef>

namespace mqt {
using DenseMatrix =
    nanobind::ndarray<nanobind::numpy, std::complex<dd::fp>, nanobind::ndim<2>,
                      nanobind::c_contig, nanobind::device::cpu>;

/// Materialize a DD directly into a NumPy-owned row-major matrix.
DenseMatrix toDenseMatrix(const dd::mEdge& matrix, size_t numQubits,
                          dd::fp threshold = 0.);
} // namespace mqt
