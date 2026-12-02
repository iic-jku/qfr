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

#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/QCO/IR/QCODialect.h"
#include "mqt/Dialect/QTensor/IR/QTensorDialect.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/LogicalResult.h"

#include <gtest/gtest.h>
#include <memory>
#include <utility>

namespace mqt::test {

class IPOTestBase : public testing::Test {
protected:
  mlir::MLIRContext context;

  void SetUp() override {
    mlir::DialectRegistry registry;
    registry.insert<mlir::mqt::MQTDialect, mlir::qco::QCODialect,
                    mlir::arith::ArithDialect, mlir::func::FuncDialect,
                    mlir::qtensor::QTensorDialect>();
    context.appendDialectRegistry(registry);
    context.loadAllAvailableDialects();
  }

  mlir::OwningOpRef<mlir::ModuleOp> parseModule(const char* source) {
    return mlir::parseSourceString<mlir::ModuleOp>(source, &context);
  }

  static mlir::LogicalResult runStage(mlir::ModuleOp moduleOp,
                                      std::unique_ptr<mlir::Pass> stage) {
    mlir::PassManager pm(moduleOp.getContext());
    pm.addPass(std::move(stage));
    return pm.run(moduleOp);
  }
};

} // namespace mqt::test
