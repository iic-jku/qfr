/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

/// @file test_mqt_ir.cpp
/// Unit tests for the MQT metadata dialect.

#include "mqt/Dialect/CBit/IR/CBitDialect.h"
#include "mqt/Dialect/MQT/IR/MQTAttributes.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/MQT/IR/QubitLayout.h"
#include "mqt/Dialect/QC/IR/QCDialect.h"
#include "mqt/Dialect/QCO/IR/QCODialect.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/QCOUtils.h"
#include "mqt/Dialect/QCO/Utils/LinearityUtils.h"
#include "mqt/Dialect/QTensor/IR/QTensorDialect.h"

#include "gtest/gtest.h"

#include "mlir/AsmParser/AsmParser.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Support/LLVM.h"

#include "llvm/Support/raw_ostream.h"

#include <array>
#include <cstdint>
#include <iterator>
#include <memory>
#include <string>
#include <utility>
#include <vector>

using namespace mlir;

namespace {
class MQTIRTest : public ::testing::Test {
protected:
  std::unique_ptr<MLIRContext> context;

  void SetUp() override {
    DialectRegistry registry;
    registry
        .insert<arith::ArithDialect, cbit::CBitDialect, func::FuncDialect,
                memref::MemRefDialect, mqt::MQTDialect, qc::QCDialect,
                qco::QCODialect, qtensor::QTensorDialect, scf::SCFDialect>();
    context = std::make_unique<MLIRContext>(registry);
    context->loadAllAvailableDialects();
  }

  [[nodiscard]] OwningOpRef<ModuleOp> parse(const StringRef source) const {
    return parseSourceString<ModuleOp>(source, context.get());
  }

  [[nodiscard]] Attribute parseAttr(const StringRef source) const {
    return parseAttribute(source, context.get());
  }

  [[nodiscard]] OwningOpRef<ModuleOp> roundTrip(ModuleOp moduleOp) const {
    std::string printed;
    llvm::raw_string_ostream stream(printed);
    moduleOp.print(stream);
    return parse(printed);
  }

  [[nodiscard]] Attribute roundTrip(const Attribute attribute) const {
    std::string printed;
    llvm::raw_string_ostream stream(printed);
    attribute.print(stream);
    return parseAttr(printed);
  }
};

TEST_F(MQTIRTest, CompilationSeedHasModuleScopeAnd64Bits) {
  auto moduleOp =
      parse("module attributes {mqt.compilation_seed = -1 : i64} {}");
  ASSERT_TRUE(moduleOp);
  EXPECT_TRUE(roundTrip(*moduleOp));
  EXPECT_FALSE(parse("module attributes {mqt.compilation_seed = 7 : i128} {}"));
  EXPECT_FALSE(parse("module attributes {mqt.compilation_seed = 7 : si64} {}"));
  EXPECT_FALSE(parse("module attributes {mqt.compilation_seed = \"7\"} {}"));
  EXPECT_FALSE(parse(R"(module {
    func.func @main() attributes {mqt.compilation_seed = 7 : i64} { return }
  })"));
}

TEST_F(MQTIRTest, SourceQubitCountIsNonnegativeModuleMetadata) {
  EXPECT_TRUE(parse("module attributes {mqt.source_qubit_count = 2 : i64} {}"));
  EXPECT_FALSE(
      parse("module attributes {mqt.source_qubit_count = -1 : i64} {}"));
  EXPECT_FALSE(
      parse("module attributes {mqt.source_qubit_count = 2 : i32} {}"));
  EXPECT_FALSE(parse(R"(module {
    func.func @main() attributes {mqt.source_qubit_count = 2 : i64} { return }
  })"));
}

TEST_F(MQTIRTest, SourceQubitIndicesMatchAllocationSlots) {
  const auto source = [](const char* indices) {
    return std::string(R"mlir(module {
      func.func @main() attributes {mqt.entry_point} {
        %c2 = arith.constant 2 : index
        %q = qtensor.alloc(%c2) {mqt.source_qubit_indices = )mlir") +
           indices + R"mlir(} : tensor<2x!qco.qubit>
        qtensor.dealloc %q : tensor<2x!qco.qubit>
        return
      }
    })mlir";
  };
  EXPECT_TRUE(parse(source("array<i64: 0, 1>")));
  for (const auto* indices : {
           "array<i64: 0>",
           "array<i32: 0, 1>",
           "0 : i64",
           "array<i64: -1, 1>",
           "array<i64: 0, 0>",
       }) {
    SCOPED_TRACE(indices);
    EXPECT_FALSE(parse(source(indices)));
  }

  const auto prepared = [](const char* index) {
    return std::string(R"mlir(module attributes {
        mqt.source_qubit_count = 4 : i64
      } {
      func.func @main() attributes {mqt.entry_point} {
        %c2 = arith.constant 2 : index
        %tensor = qtensor.alloc(%c2) {
          mqt.source_qubit_indices = array<i64: 0, 1>
        } : tensor<2x!qco.qubit>
        %scalar = qco.alloc {mqt.source_qubit_indices = array<i64: )mlir") +
           index + R"mlir(>} : !qco.qubit
        qco.sink %scalar : !qco.qubit
        qtensor.dealloc %tensor : tensor<2x!qco.qubit>
        return
      }
    })mlir";
  };
  EXPECT_TRUE(parse(prepared("3")));
  EXPECT_FALSE(parse(prepared("4")));
}

TEST_F(MQTIRTest, RoundTripsLayoutMetadata) {
  const mqt::QubitLayout layout{
      .initial = {1, 2, 0},
      .routing = std::vector<int64_t>{2, 0, 1},
      .inputCount = 3,
      .sites = std::vector<int64_t>{10, 30, 20},
  };
  auto moduleOp = parse(
      "module { func.func @main() attributes {mqt.entry_point} { return } }");
  ASSERT_TRUE(moduleOp);
  const auto attribute = layout.toAttr(context.get());
  (*moduleOp)->setAttr("mqt.layout", attribute);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  auto restored = roundTrip(*moduleOp);
  ASSERT_TRUE(restored);
  const auto decoded =
      mqt::QubitLayout::fromAttr((*restored)->getAttr("mqt.layout"),
                                 [&] { return restored->emitError(); });
  ASSERT_TRUE(succeeded(decoded));
  EXPECT_EQ(decoded->toAttr(context.get()), attribute);
}

TEST_F(MQTIRTest, RejectsMalformedLayoutMetadata) {
  for (
      const auto* attribute : {
          "[]",
          "{}",
          "{initial = array<i64: 0>, input_count = -1 : i64}",
          "{initial = array<i64: 0>, input_count = 2 : i64}",
          "{initial = array<i64: 0>, input_count = 1 : i32}",
          "{initial = array<i64: 0, 0>, input_count = 2 : i64}",
          "{initial = array<i64: -1>, input_count = 1 : i64}",
          "{initial = array<i64: 1>, input_count = 1 : i64}",
          R"({initial = array<i64: 0>, input_count = 1 : i64, routing = 0 : i64})",
          R"({initial = array<i64: 0>, input_count = 1 : i64, routing = array<i64: 0, 1>})",
          R"({initial = array<i64: 0>, input_count = 1 : i64, sites = 0 : i64})",
          R"({initial = array<i64: 0>, input_count = 1 : i64, sites = array<i64>})",
          R"({initial = array<i64: 0>, input_count = 1 : i64, sites = array<i64: -1>})",
          R"({initial = array<i64: 0, 1>, input_count = 2 : i64, sites = array<i64: 10, 10>})",
          "{initial = array<i64: 0>, input_count = 1 : i64, extra = 0 : i64}",
      }) {
    SCOPED_TRACE(attribute);
    EXPECT_FALSE(parse(std::string("module attributes {mqt.layout = ") +
                       attribute + "} {}"));
  }
}

TEST_F(MQTIRTest, RejectsUnsupportedLayoutOwners) {
  auto moduleOp = parse(R"mlir(module {
    func.func @main() attributes {mqt.entry_point} { return }
    func.func private @helper() { return }
  })mlir");
  ASSERT_TRUE(moduleOp);
  auto helper = moduleOp->lookupSymbol<func::FuncOp>("helper");
  helper->setAttr(
      "mqt.layout",
      mqt::QubitLayout{.initial = {0}, .inputCount = 1}.toAttr(context.get()));
  EXPECT_TRUE(failed(verify(*moduleOp)));
}

TEST_F(MQTIRTest, AcceptsProgramInputAndRegisterNames) {
  EXPECT_TRUE(parse(R"mlir(
    module {
      func.func @qc(%theta: f64 {mqt.input_name = "theta[2]",
          mqt.parameter_group = {identity = "group-id", name = "theta",
                                 index = 2 : i64, size = 4 : i64}},
          %element: f64 {mqt.input_name = "[0]",
          mqt.parameter_group = {identity = "empty-name", name = "",
                                 index = 0 : i64, size = 1 : i64}}) {
        %reg = memref.alloc() {mqt.register_name = "q"}
            : memref<2x!qc.qubit>
        return
      }
      func.func @qco(%enabled: i1 {mqt.input_name = "enabled"}) {
        %c2 = arith.constant 2 : index
        %reg = qtensor.alloc(%c2) {mqt.register_name = "r"}
            : tensor<2x!qco.qubit>
        return
      }
      func.func @cbit() {
        %reg = cbit.alloc(#cbit.init<zero>) {mqt.register_name = "c"}
            : !cbit.reg<2>
        return
      }
      func.func @lowered_cbit() {
        %reg = memref.alloc() {mqt.register_name = "lowered"} : memref<2xi1>
        return
      }
    }
  )mlir"));
}

TEST_F(MQTIRTest, AcceptsSourceFunctionName) {
  EXPECT_TRUE(parse(R"mlir(
    module {
      func.func private @unique() attributes {mqt.source_name = "source"}
    }
  )mlir"));
}

TEST_F(MQTIRTest, RejectsInvalidSourceFunctionNames) {
  EXPECT_FALSE(parse(R"mlir(
    module {
      func.func private @empty() attributes {mqt.source_name = ""}
    }
  )mlir"));
  EXPECT_FALSE(parse(R"mlir(
    module {
      func.func private @null() attributes {mqt.source_name = "a\00b"}
    }
  )mlir"));
  EXPECT_FALSE(parse(R"mlir(
    module {
      func.func @main() {
        %c0 = "arith.constant"() {mqt.source_name = "source", value = 0 : i64}
            : () -> i64
        return
      }
    }
  )mlir"));
}

TEST_F(MQTIRTest, RoundTripsTypedCompilationTarget) {
  const auto compilationTarget =
      dyn_cast_if_present<mqt::CompilationTargetAttr>(
          parseAttr(R"mlir(#mqt.compilation_target<
            name = "device",
            sites = [<id = 4>, <id = 7>],
            connectivity = explicit,
            couplings = [<source = 4, target = 7>],
            native_operations = explicit,
            operations = [
                <name = "cx",
                    arity = #mqt.operation_arity<kind = fixed, value = 2>,
                    num_parameters = 0,
                    site_tuples = [<[4, 7], fidelity = 9.900000e-01 : f64>]>,
                <name = "gphase",
                    arity = #mqt.operation_arity<kind = fixed, value = 0>,
                    num_parameters = 1, site_tuples = []>,
                <name = "h",
                    arity = #mqt.operation_arity<kind = variadic, value = 1>,
                    num_parameters = 0, site_tuples = []>]>)mlir"));
  ASSERT_TRUE(compilationTarget);
  EXPECT_EQ(compilationTarget.getName().getValue(), "device");
  ASSERT_EQ(compilationTarget.getSites().size(), 2U);
  EXPECT_EQ(compilationTarget.getSites()[0].getId(), 4);
  EXPECT_EQ(compilationTarget.getSites()[1].getId(), 7);
  EXPECT_EQ(compilationTarget.getConnectivity(),
            mqt::ConnectivityKind::Explicit);
  EXPECT_EQ(compilationTarget.getNativeOperations(),
            mqt::NativeOperationsKind::Explicit);
  ASSERT_EQ(compilationTarget.getOperations().size(), 3U);
  EXPECT_EQ(compilationTarget.getOperations()[0].getArity().getKind(),
            mqt::OperationArityKind::Fixed);
  EXPECT_EQ(compilationTarget.getOperations()[1].getArity().getValue(), 0U);
  EXPECT_EQ(compilationTarget.getOperations()[2].getArity().getKind(),
            mqt::OperationArityKind::Variadic);
  ASSERT_EQ(compilationTarget.getOperations()[0].getSiteTuples().size(), 1U);
  const auto tuple = compilationTarget.getOperations()[0].getSiteTuples()[0];
  EXPECT_EQ(tuple.getSites(), (ArrayRef<int64_t>{4, 7}));
  EXPECT_EQ(tuple.getFidelity().getValueAsDouble(), 0.99);
  EXPECT_TRUE(compilationTarget.getOperations()[1].getSiteTuples().empty());
  EXPECT_TRUE(compilationTarget.getOperations()[2].getSiteTuples().empty());

  EXPECT_EQ(roundTrip(compilationTarget), compilationTarget);
}

TEST_F(MQTIRTest, RoundTripsMaximumSiteIds) {
  const auto compilationTarget = parseAttr(R"mlir(#mqt.compilation_target<
      sites = [<id = 9223372036854775806>, <id = 9223372036854775807>],
      connectivity = all_to_all, couplings = [],
      native_operations = explicit,
      operations = [<name = "cx",
          arity = #mqt.operation_arity<kind = fixed, value = 2>,
          num_parameters = 0,
          site_tuples = [<[9223372036854775806,
                           9223372036854775807]>]>]>)mlir");
  ASSERT_TRUE(compilationTarget);
  EXPECT_EQ(roundTrip(compilationTarget), compilationTarget);
}

TEST_F(MQTIRTest, RoundTripsSiteTupleCalibration) {
  const auto durationOnly = dyn_cast_if_present<mqt::SiteTupleAttr>(
      parseAttr(R"mlir(#mqt.site_tuple<[4, 7], duration = 0>)mlir"));
  ASSERT_TRUE(durationOnly);
  EXPECT_EQ(durationOnly.getDuration(), 0U);
  EXPECT_FALSE(durationOnly.getFidelity());
  EXPECT_EQ(roundTrip(durationOnly), durationOnly);

  const auto calibrated = dyn_cast_if_present<mqt::SiteTupleAttr>(parseAttr(
      R"mlir(#mqt.site_tuple<[4, 7], fidelity = 9.900000e-01 : f64, duration = 40>)mlir"));
  ASSERT_TRUE(calibrated);
  EXPECT_EQ(calibrated.getDuration(), 40U);
  EXPECT_EQ(calibrated.getFidelity().getValueAsDouble(), 0.99);
  EXPECT_EQ(roundTrip(calibrated), calibrated);
}

TEST_F(MQTIRTest, RepresentsUnrestrictedTargetFacts) {
  const auto unrestricted = dyn_cast_if_present<mqt::CompilationTargetAttr>(
      parseAttr(R"mlir(#mqt.compilation_target<
          sites = [<id = 0>], connectivity = all_to_all,
          couplings = [], native_operations = unrestricted, operations = []>)mlir"));
  ASSERT_TRUE(unrestricted);
  EXPECT_EQ(unrestricted.getConnectivity(), mqt::ConnectivityKind::AllToAll);
  EXPECT_EQ(unrestricted.getNativeOperations(),
            mqt::NativeOperationsKind::Unrestricted);
}

TEST_F(MQTIRTest, RejectsMalformedTargetSyntax) {
  EXPECT_FALSE(parseAttr(R"mlir(#mqt.site<id = 0, t1 =>)mlir"));
  EXPECT_FALSE(parseAttr(R"mlir(#mqt.site<id = 0, t2 =>)mlir"));
  EXPECT_FALSE(parseAttr(R"mlir(#mqt.site_tuple<[0], duration =>)mlir"));
  EXPECT_FALSE(parseAttr(R"mlir(#mqt.native_operation<name = "x",
      arity = #mqt.operation_arity<kind = fixed, value = 1>,
      num_parameters = 0, site_tuples = [], duration =>>)mlir"));
}

TEST_F(MQTIRTest, ManagesAndFindsEntryPoint) {
  auto moduleOp = parse(R"mlir(
    module {
      func.func private @helper() { return }
      func.func @main() attributes {mqt.entry_point} { return }
    }
  )mlir");
  ASSERT_TRUE(moduleOp);
  auto main = mqt::getEntryPoint(*moduleOp);
  ASSERT_TRUE(main);
  EXPECT_EQ(main.getSymName(), "main");
  EXPECT_TRUE(mqt::isEntryPoint(main));

  mqt::removeEntryPoint(main);
  EXPECT_FALSE(mqt::isEntryPoint(main));
  EXPECT_FALSE(mqt::getEntryPoint(*moduleOp));

  auto helper = moduleOp->lookupSymbol<func::FuncOp>("helper");
  ASSERT_TRUE(helper);
  mqt::setEntryPoint(helper);
  EXPECT_TRUE(mqt::isEntryPoint(helper));
  EXPECT_EQ(mqt::getEntryPoint(*moduleOp), helper);
}

TEST_F(MQTIRTest, RejectsInvalidEntryPoints) {
  EXPECT_FALSE(parse(R"mlir(
    module {
      func.func @helper() { return }
      func.func @main() attributes {mqt.entry_point} { return }
    }
  )mlir"));
  EXPECT_FALSE(parse(R"mlir(
    module {
      func.func @main() attributes {mqt.entry_point = "yes"} { return }
    }
  )mlir"));
  EXPECT_FALSE(parse(R"mlir(
    module {
      func.func private @main() attributes {mqt.entry_point}
    }
  )mlir"));
  EXPECT_FALSE(parse(R"mlir(
    module {
      func.func private @main() attributes {mqt.entry_point} { return }
    }
  )mlir"));
  EXPECT_FALSE(parse(R"mlir(
    module {
      func.func @first() attributes {mqt.entry_point} { return }
      func.func @second() attributes {mqt.entry_point} { return }
    }
  )mlir"));
  EXPECT_FALSE(parse(R"mlir(
    module {
      func.func @main() {
        %c0 = "arith.constant"() {mqt.entry_point, value = 0 : i64}
            : () -> i64
        return
      }
    }
  )mlir"));
  for (const auto* type : {
           "!qc.qubit",
           "memref<2x!qc.qubit>",
           "!qco.qubit",
           "tensor<2x!qco.qubit>",
       }) {
    SCOPED_TRACE(type);
    const auto source =
        "module { func.func @helper(%value: " + std::string(type) + ") -> " +
        type + " { return %value : " + type + " } }";
    auto moduleOp = parse(source);
    ASSERT_TRUE(moduleOp);
    mqt::setEntryPoint(moduleOp->lookupSymbol<func::FuncOp>("helper"));
    bool diagnosed = false;
    ScopedDiagnosticHandler handler(context.get(), [&](Diagnostic& diagnostic) {
      diagnosed |=
          StringRef(diagnostic.str())
              .contains("'mqt.entry_point' cannot return quantum values");
      return success();
    });
    EXPECT_TRUE(failed(verify(*moduleOp)));
    EXPECT_TRUE(diagnosed);
  }
}

TEST_F(MQTIRTest, ChecksQuantumAllocationPlacement) {
  struct Placement {
    StringRef prefix;
    StringRef suffix;
    StringRef error;
  };
  const std::array<Placement, 4> placements{
      {
          {
              .prefix = "module { func.func @main() {\n",
              .suffix = "return } }",
              .error = "",
          },
          {
              .prefix = "module { func.func @main(%condition: i1) {\n"
                        "scf.if %condition {\n",
              .suffix = "} return } }",
              .error = "",
          },
          {
              .prefix = "module { func.func private @helper() {\n",
              .suffix = "return } func.func @main() { return } }",
              .error = "",
          },
          {
              .prefix = "module {\n",
              .suffix = "func.func @main() { return } }",
              .error = "dynamic quantum allocations must be inside a function",
          },
      },
  };
  for (StringRef allocation : {
           "%q = qc.alloc : !qc.qubit\nqc.dealloc %q : !qc.qubit\n",
           "%q = qco.alloc : !qco.qubit\nqco.sink %q : !qco.qubit\n",
           "%q = memref.alloc() : memref<1x!qc.qubit>\n"
           "memref.dealloc %q : memref<1x!qc.qubit>\n",
           "%size = arith.constant 1 : index\n"
           "%q = qtensor.alloc(%size) : tensor<1x!qco.qubit>\n"
           "qtensor.dealloc %q : tensor<1x!qco.qubit>\n",
       }) {
    for (const auto& placement : placements) {
      const auto source =
          placement.prefix.str() + allocation.str() + placement.suffix.str();
      SCOPED_TRACE(source);
      auto moduleOp = parse(source);
      ASSERT_TRUE(moduleOp);
      auto main = moduleOp->lookupSymbol<func::FuncOp>("main");
      ASSERT_TRUE(main);
      mqt::setEntryPoint(main);

      std::string diagnostics;
      ScopedDiagnosticHandler handler(context.get(),
                                      [&](Diagnostic& diagnostic) {
                                        diagnostics += diagnostic.str();
                                        return success();
                                      });
      EXPECT_EQ(succeeded(verify(*moduleOp)), placement.error.empty());
      EXPECT_EQ(StringRef(diagnostics).contains(placement.error),
                !placement.error.empty() || diagnostics.empty());
    }
  }
}

TEST_F(MQTIRTest, RequiresReleaseInTheAllocatingBlock) {
  for (StringRef helper : {
           // Returned to the caller.
           R"mlir(
      func.func private @helper() -> !qco.qubit {
        %q = qco.alloc : !qco.qubit
        return %q : !qco.qubit
      })mlir",
           // Releasing the residual tensor does not release extracted qubits.
           R"mlir(
      func.func private @helper() -> !qco.qubit {
        %c0 = arith.constant 0 : index
        %c1 = arith.constant 1 : index
        %tensor = qtensor.alloc(%c1) : tensor<1x!qco.qubit>
        %rest, %q = qtensor.extract %tensor[%c0] : tensor<1x!qco.qubit>
        qtensor.dealloc %rest : tensor<1x!qco.qubit>
        return %q : !qco.qubit
      })mlir",
           // A callee cannot split a scoped register into extra quantum
           // results.
           R"mlir(
      func.func private @extract(%t: tensor<1x!qco.qubit>)
          -> (!qco.qubit, tensor<1x!qco.qubit>) {
        %c0 = arith.constant 0 : index
        %rest, %q = qtensor.extract %t[%c0] : tensor<1x!qco.qubit>
        return %q, %rest : !qco.qubit, tensor<1x!qco.qubit>
      }
      func.func private @helper() -> !qco.qubit {
        %c1 = arith.constant 1 : index
        %tensor = qtensor.alloc(%c1) : tensor<1x!qco.qubit>
        %q, %rest = func.call @extract(%tensor)
            : (tensor<1x!qco.qubit>) -> (!qco.qubit, tensor<1x!qco.qubit>)
        qtensor.dealloc %rest : tensor<1x!qco.qubit>
        return %q : !qco.qubit
      })mlir",
           // Never released.
           R"mlir(
      func.func private @helper() {
        %q = qco.alloc : !qco.qubit
        return
      })mlir",
           // Released in a nested block.
           R"mlir(
      func.func private @helper(%condition: i1) {
        %q = qco.alloc : !qco.qubit
        scf.if %condition {
          qco.sink %q : !qco.qubit
        }
        return
      })mlir",
           // Handed off into a borrowed register.
           R"mlir(
      func.func private @helper(%t: tensor<1x!qco.qubit>)
          -> tensor<1x!qco.qubit> {
        %c0 = arith.constant 0 : index
        %rest, %old = qtensor.extract %t[%c0] : tensor<1x!qco.qubit>
        qco.sink %old : !qco.qubit
        %new = qco.alloc : !qco.qubit
        %back = qtensor.insert %new into %rest[%c0] : tensor<1x!qco.qubit>
        return %back : tensor<1x!qco.qubit>
      })mlir",
           // Exchanged with a borrowed qubit in one branch, so the sink
           // releases the borrowed qubit whenever that branch runs.
           R"mlir(
      func.func private @helper(%condition: i1, %a: !qco.qubit)
          -> !qco.qubit {
        %n = qco.alloc : !qco.qubit
        %x, %y = qco.if %condition args(%u = %a, %v = %n)
            -> (!qco.qubit, !qco.qubit) {
          qco.yield %v, %u : !qco.qubit, !qco.qubit
        } else args(%u = %a, %v = %n) {
          qco.yield %u, %v : !qco.qubit, !qco.qubit
        }
        qco.sink %y : !qco.qubit
        return %x : !qco.qubit
      })mlir",
       }) {
    const auto source = "module {\n" + helper.str() +
                        "\nfunc.func @main() attributes {mqt.entry_point} "
                        "{ return }\n}";
    SCOPED_TRACE(source);
    std::string diagnostics;
    ScopedDiagnosticHandler handler(context.get(), [&](Diagnostic& diagnostic) {
      diagnostics += diagnostic.str();
      return success();
    });
    EXPECT_FALSE(parse(source));
    EXPECT_TRUE(
        StringRef(diagnostics).contains("must be released in the block") ||
        StringRef(diagnostics)
            .contains("positional quantum state correspondence"))
        << diagnostics;
  }
}

TEST_F(MQTIRTest, RejectsMalformedScopedAllocations) {
  for (StringRef body : {
           R"mlir("qc.alloc"() : () -> ())mlir",
           R"mlir("qco.alloc"() : () -> ())mlir",
           R"mlir(
             %q = qco.alloc : !qco.qubit
             %condition = arith.constant true
             %result = qco.if %condition args(%arg = %q) -> (!qco.qubit) {
               qco.yield %result : !qco.qubit
             } else args(%arg = %q) {
               qco.yield %arg : !qco.qubit
             }
             qco.sink %result : !qco.qubit
           )mlir",
       }) {
    SCOPED_TRACE(body.str());
    const auto source =
        "module { func.func @main() attributes {mqt.entry_point} { return } "
        "func.func private @helper() { " +
        body.str() + " return } }";
    EXPECT_FALSE(parse(source));
  }
}

TEST_F(MQTIRTest, FollowsReleasesThroughCallsRegionsAndRegisters) {
  auto moduleOp = parse(R"mlir(
    module {
      func.func private @inner(%q: !qco.qubit) -> !qco.qubit {
        %h = qco.h %q : !qco.qubit
        return %h : !qco.qubit
      }
      func.func private @helper(%condition: i1) -> i1 {
        %c0 = arith.constant 0 : index
        %c1 = arith.constant 1 : index
        %q0 = qco.alloc : !qco.qubit
        %q1 = func.call @inner(%q0) : (!qco.qubit) -> !qco.qubit
        %q2 = scf.for %i = %c0 to %c1 step %c1 iter_args(%a = %q1)
            -> (!qco.qubit) {
          %b = qco.h %a : !qco.qubit
          scf.yield %b : !qco.qubit
        }
        %q3 = qco.if %condition args(%a = %q2) -> (!qco.qubit) {
          %b = qco.x %a : !qco.qubit
          qco.yield %b : !qco.qubit
        } else args(%a = %q2) {
          qco.yield %a : !qco.qubit
        }
        %qwhile = scf.while (%conditionIn = %condition, %qIn = %q3)
            : (i1, !qco.qubit) -> !qco.qubit {
          scf.condition(%conditionIn) %qIn : !qco.qubit
        } do {
        ^bb0(%qBody: !qco.qubit):
          %false = arith.constant false
          scf.yield %false, %qBody : i1, !qco.qubit
        }
        %q4, %bit = qco.measure %qwhile : !qco.qubit
        qco.sink %q4 : !qco.qubit
        %t0 = qtensor.alloc(%c1) : tensor<1x!qco.qubit>
        %t1, %e = qtensor.extract %t0[%c0] : tensor<1x!qco.qubit>
        %f = qco.h %e : !qco.qubit
        %t2 = qtensor.insert %f into %t1[%c0] : tensor<1x!qco.qubit>
        qtensor.dealloc %t2 : tensor<1x!qco.qubit>
        %t3 = qtensor.alloc(%c1) : tensor<1x!qco.qubit>
        %rest, %separate = qtensor.extract %t3[%c0] : tensor<1x!qco.qubit>
        qtensor.dealloc %rest : tensor<1x!qco.qubit>
        qco.sink %separate : !qco.qubit
        return %bit : i1
      }
      func.func @main() attributes {mqt.entry_point} { return }
    }
  )mlir");
  ASSERT_TRUE(moduleOp);
  auto helper = moduleOp->lookupSymbol<func::FuncOp>("helper");
  SmallVector<std::pair<qco::AllocOp, qco::SinkOp>> scopes;
  ASSERT_TRUE(succeeded(qco::collectScopedQubitReleases(helper, scopes)));
  ASSERT_EQ(scopes.size(), 1U);
  EXPECT_EQ(scopes.front().first, *helper.getOps<qco::AllocOp>().begin());
  EXPECT_EQ(scopes.front().second, *helper.getOps<qco::SinkOp>().begin());
}

TEST_F(MQTIRTest, EntryBlockCheckRejectsScopedAllocations) {
  auto moduleOp = parse(R"mlir(
    module {
      func.func private @helper() {
        %q = qco.alloc : !qco.qubit
        qco.sink %q : !qco.qubit
        return
      }
      func.func @main() attributes {mqt.entry_point} {
        %q = qco.alloc : !qco.qubit
        qco.sink %q : !qco.qubit
        return
      }
    }
  )mlir");
  ASSERT_TRUE(moduleOp);
  EXPECT_TRUE(succeeded(mqt::verifyQuantumAllocations(*moduleOp)));

  std::string diagnostics;
  ScopedDiagnosticHandler handler(context.get(), [&](Diagnostic& diagnostic) {
    diagnostics += diagnostic.str();
    return success();
  });
  EXPECT_TRUE(failed(mqt::verifyEntryBlockQuantumAllocations(*moduleOp)));
  EXPECT_TRUE(StringRef(diagnostics)
                  .contains("dynamic quantum allocations must be in the entry "
                            "block of the 'mqt.entry_point' function"));
}

TEST_F(MQTIRTest, KeepsNestedProgramAllocationScopesSeparate) {
  auto moduleOp = parse(R"mlir(
    module {
      func.func @main() attributes {mqt.entry_point} {
        %q = qco.static 0 : !qco.qubit
        qco.sink %q : !qco.qubit
        return
      }
      module @nested {
        func.func @main() attributes {mqt.entry_point} {
          %q = qco.alloc : !qco.qubit
          qco.sink %q : !qco.qubit
          return
        }
      }
      module @mapped {
        func.func @main() attributes {mqt.entry_point} {
          %q = qco.static 0 : !qco.qubit
          qco.sink %q : !qco.qubit
          return
        }
      }
    }
  )mlir");
  ASSERT_TRUE(moduleOp);
  EXPECT_TRUE(succeeded(qco::verifyLinearity(*moduleOp)));
}

TEST_F(MQTIRTest, DoesNotRestrictClassicalAllocationsOrStaticReferences) {
  EXPECT_TRUE(parse(R"mlir(
    module {
      func.func @main() attributes {mqt.entry_point} { return }
      func.func private @helper(%condition: i1) {
        scf.if %condition {
          %bits = memref.alloc() : memref<1xi1>
          memref.dealloc %bits : memref<1xi1>
          %values = memref.alloc() : memref<1xf64>
          memref.dealloc %values : memref<1xf64>
          %qc = qc.static 0 : !qc.qubit
          %qco = qco.static 0 : !qco.qubit
          qco.sink %qco : !qco.qubit
        }
        return
      }
    }
  )mlir"));
}

TEST_F(MQTIRTest, RejectsQCOStaticQubitsWithoutProgramEntryPoint) {
  auto moduleOp = parse(R"mlir(
    func.func @circuit() {
      %q = qco.static 0 : !qco.qubit
      qco.sink %q : !qco.qubit
      return
    }
  )mlir");
  ASSERT_TRUE(moduleOp);
  EXPECT_TRUE(failed(qco::verifyLinearity(*moduleOp)));
}

TEST_F(MQTIRTest, RejectsMutuallyRecursiveUnitaryFunctions) {
  for (StringRef source : {
           R"mlir(
             func.func private @first(%q: !qc.qubit) attributes {mqt.unitary} {
               qc.call @second(%q) : !qc.qubit
               return
             }
             func.func private @second(%q: !qc.qubit) attributes {mqt.unitary} {
               qc.call @first(%q) : !qc.qubit
               return
             }
           )mlir",
           R"mlir(
             func.func private @first(%q: !qco.qubit) -> !qco.qubit
                 attributes {mqt.unitary} {
               %out = qco.call @second(%q) : (!qco.qubit) -> !qco.qubit
               return %out : !qco.qubit
             }
             func.func private @second(%q: !qco.qubit) -> !qco.qubit
                 attributes {mqt.unitary} {
               %out = qco.call @first(%q) : (!qco.qubit) -> !qco.qubit
               return %out : !qco.qubit
             }
           )mlir",
       }) {
    SCOPED_TRACE(source.str());
    bool sawRecursion = false;
    ScopedDiagnosticHandler handler(context.get(), [&](Diagnostic& diagnostic) {
      sawRecursion |= StringRef(diagnostic.str())
                          .contains("unitary function must not be recursive");
      return success();
    });
    EXPECT_FALSE(parse(source));
    EXPECT_TRUE(sawRecursion);
  }
}

TEST_F(MQTIRTest, UnitaryFunctionsAllowNonSpeculatableParameterComputation) {
  for (StringRef source : {
           R"mlir(
             func.func private @rotate(%theta: f64, %q: !qc.qubit)
                 attributes {mqt.unitary} {
               %n = arith.fptosi %theta : f64 to i64
               %one = arith.constant 1 : i64
               %d = arith.divsi %one, %n : i64
               %angle = arith.sitofp %d : i64 to f64
               qc.rx(%angle) %q : !qc.qubit
               return
             }
           )mlir",
           R"mlir(
             func.func private @rotate(%theta: f64, %q: !qco.qubit)
                 -> !qco.qubit attributes {mqt.unitary} {
               %n = arith.fptosi %theta : f64 to i64
               %one = arith.constant 1 : i64
               %d = arith.divsi %one, %n : i64
               %angle = arith.sitofp %d : i64 to f64
               %out = qco.rx(%angle) %q : !qco.qubit
               return %out : !qco.qubit
             }
           )mlir",
       }) {
    SCOPED_TRACE(source.str());
    EXPECT_TRUE(parse(source));
  }
}

TEST_F(MQTIRTest, UnitaryLoopsAllowScalarStateAndSwapGates) {
  constexpr StringRef source = R"mlir(
    func.func private @looped(%theta: f64, %q: !qco.qubit, %r: !qco.qubit)
        -> (!qco.qubit, !qco.qubit) attributes {mqt.unitary} {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      %out:3 = scf.for %i = %c0 to %c2 step %c1
          iter_args(%a = %q, %angle = %theta, %b = %r)
          -> (!qco.qubit, f64, !qco.qubit) {
        %next = arith.addf %angle, %theta : f64
        %rotated = qco.rx(%angle) %a : !qco.qubit
        %x, %y = qco.swap %rotated, %b
            : !qco.qubit, !qco.qubit
        scf.yield %x, %next, %y : !qco.qubit, f64, !qco.qubit
      }
      return %out#0, %out#2 : !qco.qubit, !qco.qubit
    }
  )mlir";
  auto moduleOp = parse(source);
  ASSERT_TRUE(moduleOp);
  EXPECT_TRUE(succeeded(qco::verifyLinearity(*moduleOp)));
}

TEST_F(MQTIRTest, RejectsNonUnitaryLoopBodiesAndQubitPermutations) {
  for (StringRef source : {
           R"mlir(module {
             func.func private @reset(%q: !qc.qubit) attributes {mqt.unitary} {
               %c0 = arith.constant 0 : index
               %c1 = arith.constant 1 : index
               scf.for %i = %c0 to %c1 step %c1 {
                 qc.reset %q : !qc.qubit
               }
               return
             }
           })mlir",
           R"mlir(module {
             func.func private @dynamic(%n: f64, %q: !qc.qubit)
                 attributes {mqt.unitary} {
               %c0 = arith.constant 0 : i64
               %c1 = arith.constant 1 : i64
               %end = arith.fptosi %n : f64 to i64
               scf.for %i = %c0 to %end step %c1 : i64 {
                 qc.x %q : !qc.qubit
               }
               return
             }
           })mlir",
           R"mlir(module {
             func.func private @permuted(%q: !qco.qubit, %r: !qco.qubit)
                 -> (!qco.qubit, !qco.qubit) attributes {mqt.unitary} {
               %c0 = arith.constant 0 : index
               %c1 = arith.constant 1 : index
               %out:2 = scf.for %i = %c0 to %c1 step %c1
                   iter_args(%a = %q, %b = %r)
                   -> (!qco.qubit, !qco.qubit) {
                 scf.yield %b, %a : !qco.qubit, !qco.qubit
               }
               return %out#0, %out#1 : !qco.qubit, !qco.qubit
             }
           })mlir",
           R"mlir(module {
             func.func private @dynamic(%n: f64, %q: !qco.qubit)
                 -> !qco.qubit attributes {mqt.unitary} {
               %c0 = arith.constant 0 : index
               %c1 = arith.constant 1 : index
               %integer = arith.fptosi %n : f64 to i64
               %end = arith.index_cast %integer : i64 to index
               %out = scf.for %i = %c0 to %end step %c1
                   iter_args(%a = %q) -> (!qco.qubit) {
                 %b = qco.x %a : !qco.qubit
                 scf.yield %b : !qco.qubit
               }
               return %out : !qco.qubit
             }
           })mlir",
       }) {
    SCOPED_TRACE(source.str());
    bool rejectedBody = false;
    std::string diagnostics;
    ScopedDiagnosticHandler handler(context.get(), [&](Diagnostic& diagnostic) {
      diagnostics += diagnostic.str();
      rejectedBody |= StringRef(diagnostic.str()).contains("unitary QC") ||
                      StringRef(diagnostic.str())
                          .contains("positional quantum state correspondence");
      return success();
    });
    EXPECT_FALSE(parse(source));
    EXPECT_TRUE(rejectedBody) << diagnostics;
  }
}

TEST_F(MQTIRTest, RejectsEmptyUnitaryBodies) {
  for (StringRef source : {
           R"mlir(
             func.func private @empty(!qc.qubit) attributes {mqt.unitary} {
             ^bb0(%q: !qc.qubit):
             }
           )mlir",
           R"mlir(
             func.func private @empty(!qco.qubit) -> !qco.qubit
                 attributes {mqt.unitary} {
             ^bb0(%q: !qco.qubit):
             }
           )mlir",
       }) {
    SCOPED_TRACE(source.str());
    bool sawEmptyBody = false;
    ScopedDiagnosticHandler handler(context.get(), [&](Diagnostic& diagnostic) {
      sawEmptyBody |= StringRef(diagnostic.str())
                          .contains("unitary function body must not be empty");
      return success();
    });
    EXPECT_FALSE(parse(source));
    EXPECT_TRUE(sawEmptyBody);
  }
}

TEST_F(MQTIRTest, RejectsCyclicUnitaryQubitFlow) {
  bool sawInvalidFlow = false;
  ScopedDiagnosticHandler handler(context.get(), [&](Diagnostic& diagnostic) {
    sawInvalidFlow |=
        StringRef(diagnostic.str())
            .contains("must return its quantum arguments positionally");
    return success();
  });
  EXPECT_FALSE(parse(R"mlir(
    func.func private @cyclic(%q: !qco.qubit) -> !qco.qubit
        attributes {mqt.unitary} {
      %a = qco.h %b : !qco.qubit
      %b = qco.h %a : !qco.qubit
      return %b : !qco.qubit
    }
  )mlir"));
  EXPECT_TRUE(sawInvalidFlow);
}

TEST_F(MQTIRTest, RejectsMalformedUnitaryBodyOperations) {
  for (StringRef source : {
           R"mlir(
             func.func private @malformed(%q: !qco.qubit) -> !qco.qubit
                 attributes {mqt.unitary} {
               %out = "qco.h"() : () -> !qco.qubit
               return %out : !qco.qubit
             }
           )mlir",
           R"mlir(
             func.func private @malformed(%q: !qco.qubit) -> !qco.qubit
                 attributes {mqt.unitary} {
               %out = qco.inv (%arg = %q) {
                 %h = "qco.h"() : () -> !qco.qubit
                 qco.yield %h : !qco.qubit
               } : {!qco.qubit} -> {!qco.qubit}
               return %out : !qco.qubit
             }
           )mlir",
           R"mlir(
             func.func private @malformed(%q: !qc.qubit)
                 attributes {mqt.unitary} {
               %value = "memref.load"() : () -> f64
               return
             }
           )mlir",
           R"mlir(
             func.func private @malformed(%q: !qco.qubit) -> !qco.qubit
                 attributes {mqt.unitary} {
               %value = "memref.load"() : () -> f64
               return %q : !qco.qubit
             }
           )mlir",
       }) {
    SCOPED_TRACE(source.str());
    bool sawOperandError = false;
    ScopedDiagnosticHandler handler(context.get(), [&](Diagnostic& diagnostic) {
      sawOperandError |= StringRef(diagnostic.str()).contains("operand");
      return success();
    });
    EXPECT_FALSE(parse(source));
    EXPECT_TRUE(sawOperandError);
  }
}

TEST_F(MQTIRTest, RejectsMalformedCallsInUnitaryCallees) {
  for (StringRef source : {
           R"mlir(
             func.func private @first(%q: !qc.qubit) attributes {mqt.unitary} {
               qc.call @second(%q) : !qc.qubit
               return
             }
             func.func private @second(%q: !qc.qubit) attributes {mqt.unitary} {
               "qc.call"(%q) : (!qc.qubit) -> ()
               return
             }
           )mlir",
           R"mlir(
             func.func private @first(%q: !qco.qubit) -> !qco.qubit
                 attributes {mqt.unitary} {
               %out = qco.call @second(%q) : (!qco.qubit) -> !qco.qubit
               return %out : !qco.qubit
             }
             func.func private @second(%q: !qco.qubit) -> !qco.qubit
                 attributes {mqt.unitary} {
               %out = "qco.call"(%q) : (!qco.qubit) -> !qco.qubit
               return %out : !qco.qubit
             }
           )mlir",
       }) {
    SCOPED_TRACE(source.str());
    bool sawMissingCallee = false;
    ScopedDiagnosticHandler handler(context.get(), [&](Diagnostic& diagnostic) {
      sawMissingCallee |= StringRef(diagnostic.str()).contains("callee");
      return success();
    });
    EXPECT_FALSE(parse(source));
    EXPECT_TRUE(sawMissingCallee);
  }
}

TEST_F(MQTIRTest, RejectsInvalidInputNames) {
  EXPECT_FALSE(parse(R"mlir(
    module {
      func.func @empty(%arg: f64 {mqt.input_name = ""}) { return }
    }
  )mlir"));
  EXPECT_FALSE(parse(R"mlir(
    module {
      func.func @null(%arg: f64 {mqt.input_name = "a\00b"}) { return }
    }
  )mlir"));
  EXPECT_FALSE(parse(R"mlir(
    module {
      func.func @wrong_type(%arg: f64 {mqt.input_name = 1 : i64}) { return }
    }
  )mlir"));
}

TEST_F(MQTIRTest, RejectsDuplicateInputNames) {
  EXPECT_FALSE(parse(R"mlir(
    module {
      func.func @main(%lhs: f64 {mqt.input_name = "theta"},
                      %rhs: i1 {mqt.input_name = "theta"}) {
        return
      }
    }
  )mlir"));
}

TEST_F(MQTIRTest, AcceptsOpaqueInputIdentities) {
  EXPECT_TRUE(parse(R"mlir(
    module {
      func.func @main(%first: f64 {mqt.input_name = "a", mqt.input_id = 0 : i128},
                      %second: f64 {mqt.input_name = "b", mqt.input_id = -1 : i128}) {
        return
      }
    }
  )mlir"));
}

TEST_F(MQTIRTest, RejectsInvalidInputIdentities) {
  for (const auto* source : {
           R"mlir(module {
         func.func @main(%arg: f64 {mqt.input_id = 1 : i128}) { return }
       })mlir",
           R"mlir(module {
         func.func @main(%arg: f64 {mqt.input_name = "a", mqt.input_id = 1 : i64}) { return }
       })mlir",
           R"mlir(module {
         func.func @main(%arg: f64 {mqt.input_name = "a", mqt.input_id = 1 : ui128}) { return }
       })mlir",
           R"mlir(module {
         func.func @main(%arg: f64 {mqt.input_name = "a", mqt.input_id = "id"}) { return }
       })mlir",
           R"mlir(module {
         func.func @main(%a: f64 {mqt.input_name = "a", mqt.input_id = 1 : i128},
                         %b: f64 {mqt.input_name = "b", mqt.input_id = 1 : i128}) { return }
       })mlir",
           R"mlir(module {
         func.func @main() attributes {mqt.input_id = 1 : i128} { return }
       })mlir",
       }) {
    SCOPED_TRACE(source);
    EXPECT_FALSE(parse(source));
  }
}

TEST_F(MQTIRTest, RechecksSparseInputMetadata) {
  auto moduleOp = parse(R"mlir(
    module {
      func.func private @helper(f64,
          f64 {mqt.input_name = "a", mqt.input_id = 1 : i128}, i1,
          f64 {mqt.input_name = "b", mqt.input_id = 2 : i128})
    }
  )mlir");
  ASSERT_TRUE(moduleOp);
  auto function = moduleOp->lookupSymbol<func::FuncOp>("helper");
  const auto name = mqt::MQTDialect::InputNameAttrHelper::getNameStr();
  const auto identity = mqt::MQTDialect::InputIdAttrHelper::getNameStr();
  for (const auto attribute : {name, identity}) {
    const auto original = function.getArgAttr(3, attribute);
    function.setArgAttr(3, attribute, function.getArgAttr(1, attribute));
    EXPECT_TRUE(failed(verify(*moduleOp)));
    function.setArgAttr(3, attribute, original);
    EXPECT_TRUE(succeeded(verify(*moduleOp)));
  }
}

TEST_F(MQTIRTest, RejectsInvalidInputGroups) {
  EXPECT_FALSE(parse(R"mlir(
    module {
      func.func @incomplete(%arg: f64 {mqt.input_name = "theta[0]",
          mqt.parameter_group = {identity = "group"}}) { return }
    }
  )mlir"));
  EXPECT_FALSE(parse(R"mlir(
    module {
      func.func @empty_identity(%arg: f64 {mqt.input_name = "theta[0]",
          mqt.parameter_group = {identity = "", name = "theta",
                                 index = 0 : i64, size = 1 : i64}}) { return }
    }
  )mlir"));
  EXPECT_FALSE(parse(R"mlir(
    module {
      func.func @null_name(%arg: f64 {mqt.input_name = "theta[0]",
          mqt.parameter_group = {identity = "group", name = "theta\00",
                                 index = 0 : i64, size = 1 : i64}}) { return }
    }
  )mlir"));
  EXPECT_FALSE(parse(R"mlir(
    module {
      func.func @wrong_integer_type(%arg: f64 {mqt.input_name = "theta[0]",
          mqt.parameter_group = {identity = "group", name = "theta",
                                 index = 0 : i32, size = 1 : i64}}) { return }
    }
  )mlir"));
  EXPECT_FALSE(parse(R"mlir(
    module {
      func.func @wrong_name(%arg: f64 {mqt.input_name = "phi[0]",
          mqt.parameter_group = {identity = "group", name = "theta",
                                 index = 0 : i64, size = 1 : i64}}) { return }
    }
  )mlir"));
}

TEST_F(MQTIRTest, RejectsInputMetadataOnOperations) {
  EXPECT_FALSE(parse(R"mlir(
    module {
      func.func @main() {
        %c0 = "arith.constant"() {mqt.input_name = "theta", value = 0.0 : f64}
            : () -> f64
        return
      }
    }
  )mlir"));
  EXPECT_FALSE(parse(R"mlir(
    module {
      func.func @main() {
        %c0 = "arith.constant"() {
          mqt.parameter_group = {identity = "group", name = "theta",
                                 index = 0 : i64, size = 1 : i64},
          value = 0.0 : f64} : () -> f64
        return
      }
    }
  )mlir"));
}

TEST_F(MQTIRTest, RejectsInvalidRegisterNamesAndOwners) {
  EXPECT_FALSE(parse(R"mlir(
    module {
      func.func @empty() {
        %reg = cbit.alloc(#cbit.init<zero>) {mqt.register_name = ""}
            : !cbit.reg<2>
        return
      }
    }
  )mlir"));
  EXPECT_FALSE(parse(R"mlir(
    module {
      func.func @main() {
        %reg = memref.alloc() {mqt.register_name = "values"}
            : memref<2xf64>
        return
      }
    }
  )mlir"));
  EXPECT_FALSE(parse(R"mlir(
    module {
      func.func @main(%arg: f64 {mqt.register_name = "q"}) {
        return
      }
    }
  )mlir"));
}

TEST_F(MQTIRTest, RejectsDuplicateProgramNames) {
  EXPECT_FALSE(parse(R"mlir(
    module {
      func.func @main() {
        %lhs = memref.alloc() {mqt.register_name = "state"}
            : memref<1x!qc.qubit>
        %rhs = cbit.alloc(#cbit.init<zero>) {mqt.register_name = "state"}
            : !cbit.reg<2>
        return
      }
    }
  )mlir"));
  EXPECT_FALSE(parse(R"mlir(
    module {
      func.func @main(%arg: f64 {mqt.input_name = "state"}) {
        %reg = cbit.alloc(#cbit.init<zero>) {mqt.register_name = "state"}
            : !cbit.reg<2>
        return
      }
    }
  )mlir"));
}

TEST_F(MQTIRTest, RejectsUnknownMQTAttributes) {
  EXPECT_FALSE(parse(R"mlir(
    module {
      func.func @main() attributes {mqt.unknown} { return }
    }
  )mlir"));
}
TEST_F(MQTIRTest, RoundTripsTypedTargetEnvironment) {
  auto moduleOp = parse(R"mlir(
    module attributes {
      mqt.target_env = #mqt.target_env<
          compilation_target = #mqt.compilation_target<
              name = "device",
              sites = [<id = 10, name = "q0", t1 = 100, t2 = 80>,
                       <id = 20, name = "q1">],
              duration_unit = #mqt.duration_unit<unit = "ns",
                  scale_factor = 1.000000e-09 : f64>,
              connectivity = explicit,
              couplings = [<source = 10, target = 20>],
              native_operations = explicit,
              operations = [<name = "cx", arity = #mqt.operation_arity<kind = fixed, value = 2>,
                  num_parameters = 0,
                  site_tuples = [<[10, 20], duration = 50,
                      fidelity = 9.900000e-01 : f64>],
                  duration = 60, fidelity = 9.800000e-01 : f64>]>,
          payload_specification = #mqt.payload_spec<
              format = #mqt.payload_format<id = "vendor-ir",
                  version = "4.2.0", profile = "dynamic", encoding = binary>,
              capabilities = [<id = "integer-computation", value = 64,
                  constraints = [<id = "max-control-flow-depth", value = 8>]>],
              optional_capabilities_known = false>>
    } {
      func.func @main() { return }
    }
  )mlir");
  ASSERT_TRUE(moduleOp);

  const auto targetEnv = moduleOp.get()->getAttrOfType<mqt::TargetEnvAttr>(
      mqt::TargetEnvAttr::name);
  ASSERT_TRUE(targetEnv);
  const auto compilationTarget = targetEnv.getCompilationTarget();
  EXPECT_EQ(compilationTarget.getName().getValue(), "device");
  ASSERT_EQ(compilationTarget.getSites().size(), 2U);
  EXPECT_EQ(compilationTarget.getSites()[0].getId(), 10);
  EXPECT_EQ(compilationTarget.getSites()[1].getId(), 20);
  EXPECT_EQ(compilationTarget.getConnectivity(),
            mqt::ConnectivityKind::Explicit);
  EXPECT_EQ(compilationTarget.getNativeOperations(),
            mqt::NativeOperationsKind::Explicit);
  ASSERT_EQ(compilationTarget.getOperations().size(), 1U);
  const auto operationSites = compilationTarget.getOperations()
                                  .front()
                                  .getSiteTuples()
                                  .front()
                                  .getSites();
  ASSERT_EQ(operationSites.size(), 2U);
  EXPECT_EQ(operationSites[0], 10);
  EXPECT_EQ(operationSites[1], 20);

  const auto payloadSpecification = targetEnv.getPayloadSpecification();
  EXPECT_EQ(payloadSpecification.getFormat().getId().getValue(), "vendor-ir");
  EXPECT_EQ(payloadSpecification.getFormat().getVersion().getValue(), "4.2.0");
  EXPECT_EQ(payloadSpecification.getFormat().getProfile().getValue(),
            "dynamic");
  EXPECT_EQ(payloadSpecification.getFormat().getEncoding(),
            mqt::PayloadEncoding::Binary);
  EXPECT_FALSE(payloadSpecification.getOptionalCapabilitiesKnown());
  ASSERT_EQ(payloadSpecification.getCapabilities().size(), 1U);
  ASSERT_EQ(
      payloadSpecification.getCapabilities().front().getConstraints().size(),
      1U);

  const auto reparsed = roundTrip(*moduleOp);
  ASSERT_TRUE(reparsed);
  EXPECT_EQ((*reparsed)->getAttr(mqt::TargetEnvAttr::name), targetEnv);
}

TEST_F(MQTIRTest, RepresentsEmptyPayloadCapabilities) {
  const auto payload = dyn_cast_if_present<mqt::PayloadSpecAttr>(parseAttr(
      R"mlir(#mqt.payload_spec<format = #mqt.payload_format<
          id = "openqasm", version = "3.0.0", profile = "", encoding = text>,
          capabilities = [], optional_capabilities_known = true>)mlir"));
  ASSERT_TRUE(payload);
  EXPECT_TRUE(payload.getCapabilities().empty());
  EXPECT_TRUE(payload.getOptionalCapabilitiesKnown());
}

TEST_F(MQTIRTest, RejectsInvalidPayloadContracts) {
  EXPECT_FALSE(parseAttr(R"mlir(#mqt.payload_format<id = "",
      version = "2.1.0", profile = "base", encoding = text>)mlir"));
  EXPECT_FALSE(parseAttr(R"mlir(#mqt.payload_format<id = "qir",
      version = "2.1.0", profile = "base\00suffix", encoding = text>)mlir"));
  EXPECT_FALSE(parseAttr(R"mlir(#mqt.payload_format<id = "qir",
      version = "2.1.0.1", profile = "base", encoding = text>)mlir"));
  EXPECT_FALSE(parseAttr(R"mlir(#mqt.payload_format<id = "qir",
      version = "02.1.0", profile = "base", encoding = text>)mlir"));
  EXPECT_FALSE(parseAttr(R"mlir(#mqt.payload_format<id = "qir",
      version = "2.1.0-beta", profile = "base", encoding = text>)mlir"));
  EXPECT_FALSE(
      parseAttr(R"mlir(#mqt.program_constraint<id = "", value = 1>)mlir"));
  EXPECT_FALSE(parseAttr(
      R"mlir(#mqt.program_constraint<id = "bad\00id", value = 1>)mlir"));
  EXPECT_FALSE(parseAttr(R"mlir(#mqt.program_capability<id = "", value = 1,
      constraints = []>)mlir"));
  EXPECT_FALSE(parseAttr(R"mlir(#mqt.program_capability<id = "bad\00id",
      value = 1, constraints = []>)mlir"));
  EXPECT_FALSE(parseAttr(R"mlir(#mqt.program_capability<id = "loops", value = 1,
      constraints = [<id = "max-depth", value = 4>,
                     <id = "max-depth", value = 8>]>)mlir"));
  EXPECT_FALSE(parseAttr(R"mlir(#mqt.payload_spec<
      format = #mqt.payload_format<id = "qir", version = "2.1.0",
          profile = "base", encoding = text>,
      capabilities = [<id = "loops", value = 1, constraints = []>,
                      <id = "loops", value = 1, constraints = []>],
      optional_capabilities_known = true>)mlir"));
}

TEST_F(MQTIRTest, TargetEnvironmentsRequireTypedModuleAttributes) {
  auto environment = parseAttr(R"mlir(#mqt.target_env<
      compilation_target = #mqt.compilation_target<
          sites = [<id = 0>], connectivity = all_to_all, couplings = [],
          native_operations = unrestricted, operations = []>,
      payload_specification = #mqt.payload_spec<
          format = #mqt.payload_format<id = "qir",
              version = "2.1.0", profile = "base", encoding = binary>,
          capabilities = [], optional_capabilities_known = false>>
  )mlir");
  ASSERT_TRUE(environment);
  const auto name = mqt::TargetEnvAttr::name;
  auto moduleOp = parse("module { func.func @main() { return } }");
  ASSERT_TRUE(moduleOp);
  (*moduleOp)->setAttr(name, environment);
  auto reparsed = roundTrip(*moduleOp);
  ASSERT_TRUE(reparsed);
  EXPECT_EQ((*reparsed)->getAttr(name), environment);

  (*moduleOp)->setAttr(name, StringAttr::get(context.get(), "invalid"));
  EXPECT_TRUE(failed(verify(*moduleOp)));
  (*moduleOp)->removeAttr(name);
  auto function = *moduleOp->getOps<func::FuncOp>().begin();
  function->setAttr(name, environment);
  EXPECT_TRUE(failed(verify(*moduleOp)));
}

} // namespace
