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

#include "mlir/Support/LLVM.h"

#include "llvm/Support/raw_ostream.h"

namespace mlir {

/// Print top border of a box
///
/// @param os Output stream to write to
void printBoxTop(raw_ostream& os = llvm::errs());

/// Print middle separator of a box
///
/// @param os Output stream to write to
void printBoxMiddle(raw_ostream& os = llvm::errs());

/// Print bottom border of a box
///
/// @param os Output stream to write to
void printBoxBottom(raw_ostream& os = llvm::errs());

/// Print a box line with text and proper padding
///
/// If the text is too long, it will be wrapped across multiple lines.
///
/// @param text The text to display in the box
/// @param indent Number of spaces to indent the text (0 for left-aligned)
/// @param os Output stream to write to
void printBoxLine(StringRef text, int indent = 0,
                  raw_ostream& os = llvm::errs());

/// Print multiple lines of text within the box, with line wrapping
///
/// Takes a multi-line string and prints each line within the box borders,
/// wrapping long lines as needed.
///
/// @param text The text to display (may contain newlines)
/// @param indent Number of spaces to indent the text
/// @param os Output stream to write to
void printBoxText(StringRef text, int indent = 0,
                  raw_ostream& os = llvm::errs());

} // namespace mlir
