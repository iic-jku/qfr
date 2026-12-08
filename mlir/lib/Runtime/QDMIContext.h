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

#include "mqt/Compiler/QDMIAdapter.h"
#include "mqt/Compiler/TargetEnvironment.h"
#include "qdmi/QDMI.hpp"
#include "qdmi/common/Common.hpp"

#include "llvm/ADT/ArrayRef.h"

#include <cstddef>
#include <optional>

namespace mqt::runtime {

/// Own a provider session and its target snapshot.
class Context {
public:
  Context(qdmi::Device device, mlir::TargetEnvironment environment);
  Context(const Context&) = delete;
  Context& operator=(const Context&) = delete;
  [[nodiscard]] const mlir::TargetEnvironment& environment() const noexcept {
    return environment_;
  }
  /// Validate one format group, taking a fresh snapshot for foreign programs.
  ///
  /// Programs compiled for this context's environment or a copy reuse it.
  [[nodiscard]] llvm::Expected<mlir::TargetEnvironment>
  prepare(llvm::ArrayRef<const mlir::CompiledProgram*> programs) const;
  /// Submit compatible programs, or return nothing if the provider declines.
  [[nodiscard]] llvm::Expected<std::optional<qdmi::Job>>
  trySubmit(llvm::ArrayRef<const mlir::CompiledProgram*> programs,
            const qdmi::JobParameters& parameters,
            const mlir::TargetEnvironment* destination = nullptr) const;
  /// Check whether the device accepts `count` programs of `format` without
  /// submitting them.
  [[nodiscard]] llvm::Expected<bool>
  supports(QDMI_Program_Format format, size_t count,
           const qdmi::JobParameters& parameters) const;

private:
  qdmi::Device device_;
  mlir::TargetEnvironment environment_;
};

} // namespace mqt::runtime
