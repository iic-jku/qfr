/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "QDMIContext.h"

#include "qdmi/common/Common.hpp"

#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/Error.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <utility>
#include <variant>

namespace mqt::runtime {

Context::Context(qdmi::Device device, mlir::TargetEnvironment environment,
                 CustomJobParameters defaults)
    : device_(std::move(device)), environment_(std::move(environment)),
      defaults_(std::move(defaults)) {
  for (auto& value : defaults_) {
    if (!value) {
      continue;
    }
    if (auto* bytes = std::get_if<std::span<const std::byte>>(&*value)) {
      // Moving the inner vectors leaves their storage in place.
      *bytes = parameterBytes_.emplace_back(bytes->begin(), bytes->end());
    }
  }
}

Context::Context(const Context& source, CustomJobParameters parameters)
    : Context(source.device_, source.environment_, std::move(parameters)) {}

qdmi::JobParameters Context::jobParameters(size_t shots,
                                           std::optional<uint32_t> seed) const {
  return {.shots = shots, .seed = seed, .custom = defaults_};
}

llvm::Expected<mlir::TargetEnvironment>
Context::prepare(llvm::ArrayRef<const mlir::CompiledProgram*> programs) const {
  const bool retained =
      llvm::all_of(programs, [&](const mlir::CompiledProgram* program) {
        const auto& environment = program->environment();
        return environment.target().sharesSnapshot(environment_.target()) &&
               environment.payloadSpecification().format() ==
                   environment_.payloadSpecification().format();
      });
  return mlir::prepareProgramSubmission(device_, programs,
                                        retained ? &environment_ : nullptr);
}

llvm::Expected<std::optional<qdmi::Job>>
Context::trySubmit(llvm::ArrayRef<const mlir::CompiledProgram*> programs,
                   const qdmi::JobParameters& parameters,
                   const mlir::TargetEnvironment* destination) const {
  return mlir::trySubmitPrograms(device_, programs, parameters,
                                 destination == nullptr ? &environment_
                                                        : destination);
}

llvm::Expected<bool>
Context::supports(QDMI_Program_Format format, size_t count,
                  const qdmi::JobParameters& parameters) const {
  return device_.supportsJob(format, count, parameters);
}

} // namespace mqt::runtime
