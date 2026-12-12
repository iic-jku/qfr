/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

/// @file Operations.hpp
/// Arithmetic operations on decision diagrams.

#pragma once

#include "dd/DDDefinitions.hpp"
#include "dd/Package_fwd.hpp"

namespace dd {

/// Apply global phase to a given DD.
///
/// @pre The input owns a reference in the package.
/// @param in The input DD, with an owned reference that is replaced in place
/// @param phase The phase to apply
/// @param dd The DD package to use
/// @return The output DD
VectorDD applyGlobalPhase(VectorDD& in, const fp& phase, Package& dd);

} // namespace dd
