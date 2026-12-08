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

#include "mqt/Compiler/Programs.h"
#include "mqt/Compiler/Target.h"
#include "mqt/Compiler/TargetEnvironment.h"

#include "gtest/gtest.h"

#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"

#include <cstddef>
#include <initializer_list>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace mqt::test::compiler {

class CompilerPipelineTest : public testing::Test {
protected:
  std::shared_ptr<mlir::MLIRContext> context;

  // GoogleTest requires this override name.
  // NOLINTNEXTLINE(readability-identifier-naming)
  void SetUp() override { context = mlir::createCompilerContext(); }
};

[[nodiscard]] inline mlir::CompilerTarget
makeSparseUCZTarget(const bool includeMeasure) {
  using mlir::CompilerTarget;
  using OperationCapability = CompilerTarget::OperationCapability;
  using Site = CompilerTarget::Site;

  std::vector operations{
      llvm::cantFail(OperationCapability::create("u", 1, 3)),
      llvm::cantFail(OperationCapability::create("cz", 2, 0)),
  };
  if (includeMeasure) {
    operations.emplace_back(
        llvm::cantFail(OperationCapability::create("measure", 1, 0)));
  }
  std::vector sites{
      llvm::cantFail(Site::create(5)),
      llvm::cantFail(Site::create(9)),
      llvm::cantFail(Site::create(17)),
  };
  return llvm::cantFail(CompilerTarget::create(
      "sparse-line", std::move(sites),
      CompilerTarget::Connectivity::fromCouplings({{5, 9}, {9, 17}}),
      CompilerTarget::NativeOperations::fromOperations(operations)));
}

using NameAndCount = std::pair<llvm::StringRef, size_t>;

[[nodiscard]] inline mlir::CompilerTarget
makeCZTarget(std::initializer_list<NameAndCount> singleQubitGates) {
  using mlir::CompilerTarget;
  using OperationCapability = CompilerTarget::OperationCapability;
  std::vector<OperationCapability> operations;
  operations.reserve(singleQubitGates.size() + 2);
  operations.emplace_back(
      llvm::cantFail(OperationCapability::create("measure", 1, 0)));
  for (const auto& [name, numParameters] : singleQubitGates) {
    operations.emplace_back(llvm::cantFail(
        OperationCapability::create(name.str(), 1, numParameters)));
  }
  operations.emplace_back(
      llvm::cantFail(OperationCapability::create("cz", 2, 0)));
  return llvm::cantFail(CompilerTarget::create(
      2, CompilerTarget::Connectivity::allToAll(),
      CompilerTarget::NativeOperations::fromOperations(operations)));
}

[[nodiscard]] inline mlir::PayloadSpecification makePayloadSpecification() {
  using mlir::ProgramCapability;
  return llvm::cantFail(mlir::PayloadSpecification::create(
      {
          .id = "qir",
          .version = "2.1.0",
          .profile = "base",
          .encoding = mlir::PayloadEncoding::Binary,
      },
      {
          {
              .id = ProgramCapability::FORWARD_BRANCHING.str(),
              .constraints =
                  {
                      {
                          .id = "max-control-flow-nesting-depth",
                          .value = 8,
                      },
                  },
          },
      },
      true));
}

[[nodiscard]] inline mlir::PayloadSpecification makeControlPayloadSpecification(
    std::vector<mlir::ProgramCapability> capabilities,
    const bool optionalCapabilitiesKnown = true) {
  return llvm::cantFail(mlir::PayloadSpecification::create(
      {
          .id = "test.payload",
          .version = "1.2.3",
          .profile = "dynamic",
          .encoding = mlir::PayloadEncoding::Binary,
      },
      std::move(capabilities), optionalCapabilitiesKnown));
}

[[nodiscard]] inline mlir::CompilerTarget makeUnrestrictedTarget() {
  using mlir::CompilerTarget;
  return llvm::cantFail(
      CompilerTarget::create(1, CompilerTarget::Connectivity::allToAll(),
                             CompilerTarget::NativeOperations::unrestricted()));
}

[[nodiscard]] inline bool
compileForTargetWithDiagnostics(mlir::QCOProgram& program,
                                const mlir::PayloadSpecification& payload,
                                std::string& diagnostics) {
  diagnostics.clear();
  mlir::ScopedDiagnosticHandler handler(program.module()->getContext(),
                                        [&](mlir::Diagnostic& diagnostic) {
                                          if (!diagnostics.empty()) {
                                            diagnostics += '\n';
                                          }
                                          diagnostics += diagnostic.str();
                                          return mlir::success();
                                        });
  return mlir::succeeded(program.compileForTarget(
      mlir::TargetEnvironment(makeUnrestrictedTarget(), payload)));
}

} // namespace mqt::test::compiler
