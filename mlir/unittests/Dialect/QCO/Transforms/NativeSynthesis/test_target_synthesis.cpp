/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Compiler/Target.h"
#include "mqt/Compiler/TargetEnvironment.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/MQT/Transforms/GlobalPhaseNormalization.h"
#include "mqt/Dialect/MQT/Utils/ConstantFolding.h"
#include "mqt/Dialect/MQT/Utils/Modifiers.h"
#include "mqt/Dialect/MQT/Utils/Parameters.h"
#include "mqt/Dialect/QCO/Builder/QCOProgramBuilder.h"
#include "mqt/Dialect/QCO/IR/QCODialect.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/QCOUtils.h"
#include "mqt/Dialect/QCO/Transforms/Decomposition/Euler.h"
#include "mqt/Dialect/QCO/Transforms/Decomposition/Pauli.h"
#include "mqt/Dialect/QCO/Transforms/Decomposition/Weyl.h"
#include "mqt/Dialect/QCO/Transforms/Mapping/Mapping.h"
#include "mqt/Dialect/QCO/Transforms/NativeSynthesis/NativeCost.h"
#include "mqt/Dialect/QCO/Transforms/NativeSynthesis/SingleQubitFusion.h"
#include "mqt/Dialect/QCO/Transforms/Passes.h"
#include "mqt/Dialect/QCO/Utils/LinearityUtils.h"
#include "mqt/Dialect/QCO/Utils/Matrix.h"
#include "mqt/Dialect/QCO/Utils/WireIterator.h"
#include "mqt/Dialect/QTensor/IR/QTensorDialect.h"

#include "ExactUnitaryTest.h"

#include "gtest/gtest.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/Passes.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <numbers>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace mqt::test::qco {

using Target = mlir::CompilerTarget;
using Connectivity = Target::Connectivity;
using NativeOperations = Target::NativeOperations;
using OperationCapability = Target::OperationCapability;
using Site = Target::Site;
using SiteTuple = Target::SiteTuple;
using mlir::ModuleOp;
using mlir::OwningOpRef;
using mlir::Value;
using mlir::ValueRange;
using mlir::qco::CtrlOp;
using mlir::qco::GPhaseOp;
using mlir::qco::HOp;
using mlir::qco::POp;
using mlir::qco::QCOProgramBuilder;
using mlir::qco::RXXOp;
using mlir::qco::RYOp;
using mlir::qco::RZOp;
using mlir::qco::SWAPOp;
using mlir::qco::UnitaryOp;
using mlir::qco::UOp;
using mlir::qco::XOp;
using mlir::qco::ZOp;

template <class T> [[nodiscard]] static T valid(llvm::Expected<T> value) {
  return llvm::cantFail(std::move(value));
}

[[nodiscard]] static mlir::func::FuncOp mainFunction(ModuleOp module) {
  return *module.getBody()->getOps<mlir::func::FuncOp>().begin();
}

[[nodiscard]] static size_t countStaticQubits(mlir::func::FuncOp function) {
  size_t numQubits = 0;
  for (auto staticOp : function.getOps<mlir::qco::StaticOp>()) {
    numQubits =
        std::max(numQubits, static_cast<size_t>(staticOp.getIndex()) + 1);
  }
  return numQubits;
}

static void expectEquivalent(const OwningOpRef<ModuleOp>& expected,
                             const OwningOpRef<ModuleOp>& actual) {
  const auto numQubits = countStaticQubits(mainFunction(*expected));
  ASSERT_EQ(numQubits, countStaticQubits(mainFunction(*actual)));
  ASSERT_GT(numQubits, 0U);
  ::mqt::test::expectFullUnitaryEqual(*expected, *actual, numQubits,
                                      mlir::qco::MATRIX_TOLERANCE);
}

template <class Op> [[nodiscard]] static size_t countOps(ModuleOp module) {
  size_t count = 0;
  module.walk([&](Op) { ++count; });
  return count;
}

[[nodiscard]] static std::string printModule(ModuleOp module) {
  std::string result;
  llvm::raw_string_ostream stream(result);
  module.print(stream);
  return result;
}

[[nodiscard]] static mlir::LogicalResult
runPass(ModuleOp module, std::unique_ptr<mlir::Pass> pass) {
  mlir::PassManager manager(module.getContext());
  manager.addPass(std::move(pass));
  return manager.run(module);
}

[[nodiscard]] static mlir::PayloadSpecification makePayloadSpecification() {
  mlir::PayloadFormat format;
  format.id = "mqt.test.payload";
  format.version = "1.0.0";
  format.encoding = mlir::PayloadEncoding::Binary;
  return valid(mlir::PayloadSpecification::create(std::move(format)));
}

static void attachTestEnvironment(ModuleOp module, const Target& target) {
  mlir::attachTargetEnvironment(
      module, mlir::TargetEnvironment(target, makePayloadSpecification()));
}

[[nodiscard]] static mlir::LogicalResult
runTargetPass(ModuleOp module, const Target& target,
              std::unique_ptr<mlir::Pass> pass) {
  attachTestEnvironment(module, target);
  return runPass(module, std::move(pass));
}

[[nodiscard]] static Target
makeUCxTarget(std::optional<std::vector<Site>> sites = std::nullopt) {
  if (!sites) {
    sites = std::vector{valid(Site::create(0)), valid(Site::create(1))};
  }
  std::vector operations{
      valid(OperationCapability::create("u", 1, 3)),
      valid(OperationCapability::create("cx", 2, 0)),
      valid(OperationCapability::create("gphase", 0, 1)),
  };
  return valid(Target::create(std::move(*sites), Connectivity::allToAll(),
                              NativeOperations::fromOperations(operations)));
}

[[nodiscard]] static Target
makeOneWayUCxTarget(Connectivity connectivity = Connectivity::allToAll()) {
  std::vector operations{
      valid(OperationCapability::create("u", 1, 3)),
      valid(OperationCapability::create("cx", 2, 0,
                                        {valid(SiteTuple::create({1, 0}))})),
      valid(OperationCapability::create("gphase", 0, 1)),
  };
  return valid(Target::create(2, std::move(connectivity),
                              NativeOperations::fromOperations(operations)));
}

[[nodiscard]] static Target makeOneWayRxxTarget() {
  std::vector operations{
      valid(OperationCapability::create("rxx", 2, 1,
                                        {valid(SiteTuple::create({1, 0}))})),
  };
  return valid(Target::create(2, Connectivity::allToAll(),
                              NativeOperations::fromOperations(operations)));
}

[[nodiscard]] static mlir::DenseElementsAttr
denseMatrix(QCOProgramBuilder& builder, const int64_t dimension,
            const llvm::ArrayRef<std::complex<double>> values) {
  const auto type = mlir::RankedTensorType::get(
      {dimension, dimension}, mlir::ComplexType::get(builder.getF64Type()));
  return mlir::DenseElementsAttr::get(type, values);
}

constexpr std::array<std::complex<double>, 4> X_MATRIX{
    {
        {0.0, 0.0},
        {1.0, 0.0},
        {1.0, 0.0},
        {0.0, 0.0},
    },
};

// CX with operand 0 as the most-significant (control) qubit.
constexpr std::array<std::complex<double>, 16> CX_MATRIX{
    {
        {1.0, 0.0},
        {0.0, 0.0},
        {0.0, 0.0},
        {0.0, 0.0},
        {0.0, 0.0},
        {1.0, 0.0},
        {0.0, 0.0},
        {0.0, 0.0},
        {0.0, 0.0},
        {0.0, 0.0},
        {0.0, 0.0},
        {1.0, 0.0},
        {0.0, 0.0},
        {0.0, 0.0},
        {1.0, 0.0},
        {0.0, 0.0},
    },
};

namespace {

class TargetSynthesisTest : public testing::Test {
protected:
  void SetUp() override {
    mlir::DialectRegistry registry;
    registry.insert<mlir::arith::ArithDialect, mlir::func::FuncDialect,
                    mlir::mqt::MQTDialect, mlir::qco::QCODialect,
                    mlir::qtensor::QTensorDialect, mlir::scf::SCFDialect>();
    context = std::make_unique<mlir::MLIRContext>();
    context->appendDialectRegistry(registry);
    context->loadAllAvailableDialects();
  }

  [[nodiscard]] OwningOpRef<ModuleOp>
  build(const mlir::function_ref<llvm::SmallVector<Value>(QCOProgramBuilder&)>&
            builder) const {
    return QCOProgramBuilder::build(context.get(), builder);
  }

  [[nodiscard]] std::string
  expectFailure(ModuleOp module, std::unique_ptr<mlir::Pass> pass) const {
    std::string diagnostics;
    mlir::ScopedDiagnosticHandler handler(context.get(),
                                          [&](mlir::Diagnostic& diagnostic) {
                                            diagnostics += diagnostic.str();
                                            diagnostics += '\n';
                                            return mlir::success();
                                          });
    EXPECT_TRUE(mlir::failed(runPass(module, std::move(pass))));
    return diagnostics;
  }

  [[nodiscard]] std::string
  expectTargetFailure(ModuleOp module, const Target& target,
                      std::unique_ptr<mlir::Pass> pass) const {
    attachTestEnvironment(module, target);
    return expectFailure(module, std::move(pass));
  }

  std::unique_ptr<mlir::MLIRContext> context;
};

} // namespace

TEST_F(TargetSynthesisTest, TargetAwareOptimizationsRequireEnvironment) {
  std::array passes{
      mlir::qco::createCombineControlledGates(
          mlir::qco::CombineControlledGatesOptions{.useTarget = true}),
      mlir::qco::createDecomposeMultiControlled(
          mlir::qco::DecomposeMultiControlledOptions{.useTarget = true}),
      mlir::qco::createFuseSingleQubitUnitaryRuns(
          mlir::qco::FuseSingleQubitUnitaryRunsOptions{.useTarget = true}),
      mlir::qco::createFuseTwoQubitGates(
          mlir::qco::FuseTwoQubitGatesOptions{.useTarget = true}),
  };
  auto moduleOp = build([](QCOProgramBuilder& builder) {
    builder.h(builder.staticQubit(0));
    return llvm::SmallVector<Value>{};
  });
  ASSERT_TRUE(moduleOp);
  const auto before = printModule(*moduleOp);
  for (auto& pass : passes) {
    SCOPED_TRACE(pass->getArgument().str());
    EXPECT_NE(expectFailure(*moduleOp, std::move(pass)).find("mqt.target_env"),
              std::string::npos);
    EXPECT_EQ(printModule(*moduleOp), before);
  }
}

TEST(TargetSynthesisPassContract, FactoriesAreIndependentlyConstructible) {
  const auto target = valid(Target::create(2, Connectivity::allToAll(),
                                           NativeOperations::unrestricted()));
  auto fusion = mlir::qco::createFuseTwoQubitGates();
  auto synthesis = mlir::qco::createTargetNativeSynthesis();
  auto conformance = mlir::qco::createVerifyTargetConformance();

  ASSERT_NE(fusion, nullptr);
  ASSERT_NE(synthesis, nullptr);
  ASSERT_NE(conformance, nullptr);

  mlir::DialectRegistry fusionDialects;
  fusion->getDependentDialects(fusionDialects);
  EXPECT_TRUE(fusionDialects.getDialectAllocator(
      mlir::arith::ArithDialect::getDialectNamespace()));

  mlir::DialectRegistry synthesisDialects;
  synthesis->getDependentDialects(synthesisDialects);
  EXPECT_TRUE(synthesisDialects.getDialectAllocator(
      mlir::arith::ArithDialect::getDialectNamespace()));
}

TEST_F(TargetSynthesisTest, TargetPassesRequireTypedEnvironment) {
  const auto buildClassical = [&] {
    return build([](QCOProgramBuilder&) { return llvm::SmallVector<Value>{}; });
  };

  auto synthesisModule = buildClassical();
  auto diagnostics =
      expectFailure(*synthesisModule, mlir::qco::createTargetNativeSynthesis());
  EXPECT_NE(diagnostics.find("target-native synthesis requires a valid "
                             "mqt.target_env: module does not contain "
                             "mqt.target_env"),
            std::string::npos)
      << diagnostics;

  auto conformanceModule = buildClassical();
  diagnostics = expectFailure(*conformanceModule,
                              mlir::qco::createVerifyTargetConformance());
  EXPECT_NE(diagnostics.find("target conformance requires a valid "
                             "mqt.target_env: module does not contain "
                             "mqt.target_env"),
            std::string::npos)
      << diagnostics;
}

TEST_F(TargetSynthesisTest, DiscreteTargetLowersRoutingGatesExactly) {
  for (const auto& [genericControls, swap, hasHadamards] : {
           std::tuple{false, false, false},
           std::tuple{false, false, true},
           std::tuple{false, true, false},
           std::tuple{false, true, true},
           std::tuple{true, true, false},
       }) {
    SCOPED_TRACE(genericControls);
    SCOPED_TRACE(swap);
    SCOPED_TRACE(hasHadamards);
    std::vector operations{
        genericControls ? valid(OperationCapability::create(
                              "x", OperationCapability::Arity::variadic(2), 0))
                        : valid(OperationCapability::create(
                              "cx", 2, 0, {valid(SiteTuple::create({1, 0}))})),
    };
    if (hasHadamards) {
      operations.push_back(valid(OperationCapability::create("h", 1, 0)));
    }
    const auto target = valid(
        Target::create(2, Target::Connectivity::allToAll(),
                       Target::NativeOperations::fromOperations(operations)));
    ASSERT_FALSE(target.synthesisBasis());
    auto actual = build([&](QCOProgramBuilder& builder) {
      auto q0 = builder.staticQubit(0);
      auto q1 = builder.staticQubit(1);
      if (swap) {
        builder.swap(q0, q1);
      } else {
        builder.cx(q0, q1);
      }
      return llvm::SmallVector<Value>{};
    });
    auto expected = OwningOpRef<ModuleOp>(actual->clone());
    attachTestEnvironment(*actual, target);
    if (hasHadamards || genericControls) {
      ASSERT_TRUE(succeeded(
          runPass(*actual, mlir::qco::createTargetNativeSynthesis())));
      EXPECT_TRUE(succeeded(
          runPass(*actual, mlir::qco::createVerifyTargetConformance())));
      EXPECT_TRUE(succeeded(mlir::qco::verifyLinearity(*actual)));
    } else {
      EXPECT_TRUE(
          llvm::StringRef(
              expectFailure(*actual, mlir::qco::createTargetNativeSynthesis()))
              .contains("no usable synthesis basis"));
    }
    expectFullUnitaryEqual(*expected, *actual, 2);
  }
}

TEST_F(TargetSynthesisTest, ExactCliffordTRotationsPreserveFullUnitary) {
  for (const bool minimal : {false, true}) {
    std::vector operations{
        valid(OperationCapability::create("h", 1, 0)),
        valid(OperationCapability::create("t", 1, 0)),
        valid(OperationCapability::create("cx", 2, 0)),
        valid(OperationCapability::create("gphase", 0, 1)),
    };
    if (!minimal) {
      for (const auto* name : {"tdg", "s", "sdg", "z"}) {
        operations.push_back(valid(OperationCapability::create(name, 1, 0)));
      }
    }
    const auto target =
        valid(Target::create(2, Connectivity::allToAll(),
                             NativeOperations::fromOperations(operations)));
    ASSERT_FALSE(target.synthesisBasis());
    for (const llvm::StringRef kind : {
             "p",
             "rx",
             "ry",
             "rz",
             "rxx",
             "ryy",
             "rzx",
             "rzz",
             "cp",
             "crx",
             "cry",
             "crz",
         }) {
      const bool controlled = kind.starts_with("c");
      for (const int n : {-8, -4, -1, 0, 1, 2, 3, 4, 8}) {
        SCOPED_TRACE(testing::Message()
                     << minimal << " " << kind.str() << " " << n);
        const double angle = n * std::numbers::pi / (controlled ? 2. : 4.);
        auto original = build([&](QCOProgramBuilder& builder) {
          auto q0 = builder.staticQubit(0);
          auto q1 = builder.staticQubit(1);
          const auto base = controlled ? kind.drop_front() : kind;
          const auto rotate = [&](Value q) {
            if (base == "p") {
              return builder.p(angle, q);
            }
            if (base == "rx") {
              return builder.rx(angle, q);
            }
            if (base == "ry") {
              return builder.ry(angle, q);
            }
            return builder.rz(angle, q);
          };
          if (controlled) {
            std::tie(q0, q1) = builder.ctrl(q0, q1, rotate);
          } else if (kind == "rxx") {
            std::tie(q0, q1) = builder.rxx(angle, q0, q1);
          } else if (kind == "ryy") {
            std::tie(q0, q1) = builder.ryy(angle, q0, q1);
          } else if (kind == "rzx") {
            std::tie(q0, q1) = builder.rzx(angle, q0, q1);
          } else if (kind == "rzz") {
            std::tie(q0, q1) = builder.rzz(angle, q0, q1);
          } else {
            q0 = rotate(q0);
          }
          return llvm::SmallVector<Value>{};
        });
        auto actual = OwningOpRef<ModuleOp>(original->clone());
        ASSERT_TRUE(succeeded(runTargetPass(
            *actual, target, mlir::qco::createTargetNativeSynthesis())));
        EXPECT_TRUE(succeeded(
            runPass(*actual, mlir::qco::createVerifyTargetConformance())));
        EXPECT_TRUE(succeeded(mlir::qco::verifyLinearity(*actual)));
        expectFullUnitaryEqual(*original, *actual, 2);
      }
    }
  }
}

TEST_F(TargetSynthesisTest, ExactCliffordTFixedGatesAndDirectedControls) {
  const auto target = valid(
      Target::create(2, Connectivity::allToAll(),
                     NativeOperations::fromOperations({
                         valid(OperationCapability::create("h", 1, 0)),
                         valid(OperationCapability::create("t", 1, 0)),
                         valid(OperationCapability::create(
                             "cx", 2, 0, {valid(SiteTuple::create({1, 0}))})),
                         valid(OperationCapability::create("gphase", 0, 1)),
                     })));
  for (const llvm::StringRef kind : {
           "x",
           "y",
           "z",
           "s",
           "sdg",
           "tdg",
           "sx",
           "sxdg",
           "cs",
           "csdg",
           "csx",
           "csxdg",
       }) {
    auto original = build([&](QCOProgramBuilder& builder) {
      auto q0 = builder.staticQubit(0);
      auto q1 = builder.staticQubit(1);
      const bool controlled = kind.starts_with("c");
      const auto base = controlled ? kind.drop_front() : kind;
      const auto gate = [&](Value q) {
        if (base == "x") {
          return builder.x(q);
        }
        if (base == "y") {
          return builder.y(q);
        }
        if (base == "z") {
          return builder.z(q);
        }
        if (base == "s") {
          return builder.s(q);
        }
        if (base == "sdg") {
          return builder.sdg(q);
        }
        if (base == "tdg") {
          return builder.tdg(q);
        }
        if (base == "sx") {
          return builder.sx(q);
        }
        return builder.sxdg(q);
      };
      if (controlled) {
        std::tie(q0, q1) = builder.ctrl(q0, q1, gate);
      } else {
        q0 = gate(q0);
      }
      return llvm::SmallVector<Value>{};
    });
    auto actual = OwningOpRef<ModuleOp>(original->clone());
    ASSERT_TRUE(succeeded(runTargetPass(
        *actual, target, mlir::qco::createTargetNativeSynthesis())));
    EXPECT_TRUE(succeeded(
        runPass(*actual, mlir::qco::createVerifyTargetConformance())));
    expectFullUnitaryEqual(*original, *actual, 2);
  }
}

TEST_F(TargetSynthesisTest, ExactCliffordTRejectsUnsupportedAnglesAndSites) {
  for (const int scenario : {0, 1, 2, 3, 4}) {
    const auto target = valid(Target::create(
        2, Connectivity::allToAll(),
        NativeOperations::fromOperations({
            valid(OperationCapability::create("h", 1, 0)),
            valid(OperationCapability::create(
                "t", 1, 0,
                scenario == 3 ? std::vector{valid(SiteTuple::create({0}))}
                              : std::vector<SiteTuple>{})),
            valid(OperationCapability::create("cx", 2, 0)),
        })));
    auto actual = build([&](QCOProgramBuilder& builder) {
      builder.cp(scenario == 0   ? std::numbers::pi / 4.
                 : scenario == 2 ? std::numeric_limits<double>::infinity()
                 : scenario == 4 ? std::ldexp(4. * std::numbers::pi, 50)
                                 : std::numbers::pi / 2.,
                 builder.staticQubit(0), builder.staticQubit(1));
      return llvm::SmallVector<Value>{};
    });
    if (scenario == 1) {
      auto function = mainFunction(*actual);
      auto gate = *function.getOps<CtrlOp>().begin();
      auto phase = mlir::cast<POp>(
          mlir::mqt::getSoleBodyUnitary<mlir::qco::UnitaryOpInterface>(
              *gate.getBody())
              .getOperation());
      ASSERT_TRUE(succeeded(function.insertArgument(
          0, mlir::Float64Type::get(context.get()), {}, function.getLoc())));
      phase.getThetaMutable().assign(function.getArgument(0));
    }
    attachTestEnvironment(*actual, target);
    const auto before = printModule(*actual);
    EXPECT_TRUE(
        llvm::StringRef(
            expectFailure(*actual, mlir::qco::createTargetNativeSynthesis()))
            .contains("no usable synthesis basis"));
    EXPECT_EQ(printModule(*actual), before);
  }
}

TEST_F(TargetSynthesisTest, GPIPulsesPreserveFullUnitary) {
  const auto pulse = [](const char* name, double theta) {
    return valid(OperationCapability::create(name, 1, 2, {}, std::nullopt,
                                             std::nullopt,
                                             {theta, std::nullopt}, "r"));
  };
  const std::vector operations{
      pulse("r_pi", std::numbers::pi),
      pulse("r_half_pi", std::numbers::pi / 2.),
      valid(OperationCapability::create(
          "rzz", 2, 1, {}, std::nullopt, std::nullopt, {}, std::nullopt,
          {std::pair{0., std::numbers::pi / 2.}})),
      valid(OperationCapability::create("gphase", 0, 1)),
  };
  const auto target =
      valid(Target::create(2, Connectivity::allToAll(),
                           NativeOperations::fromOperations(operations)));
  ASSERT_TRUE(target.synthesisBasis());
  for (double theta : {0., .37, std::numbers::pi / 2., std::numbers::pi}) {
    const auto circuit = [&](QCOProgramBuilder& builder) {
      auto q0 = builder.u(theta, .42, -.31, builder.staticQubit(0));
      auto q1 = builder.rx(-.73, builder.staticQubit(1));
      auto [control, targetQubit] = builder.cx(q0, q1);
      builder.sink(control);
      builder.sink(builder.ry(theta, targetQubit));
      return llvm::SmallVector<Value>{};
    };
    auto expected = build(circuit);
    auto actual = build(circuit);
    ASSERT_TRUE(mlir::succeeded(runTargetPass(
        *actual, target, mlir::qco::createTargetNativeSynthesis())));
    ASSERT_TRUE(mlir::succeeded(
        runPass(*actual, mlir::qco::createVerifyTargetConformance())));
    expectEquivalent(expected, actual);
  }
}

TEST_F(TargetSynthesisTest, ZSXXSynthesisPreservesFullUnitary) {
  for (const auto* rotation : {"rx", "ry", "r"}) {
    SCOPED_TRACE(rotation);
    const auto capability = [rotation](double angle) {
      std::vector<std::optional<double>> parameters{angle};
      if (std::string_view(rotation) == "r") {
        parameters.emplace_back(std::nullopt);
      }
      return valid(OperationCapability::create(rotation, 1, parameters.size(),
                                               {}, std::nullopt, std::nullopt,
                                               parameters));
    };
    for (const std::optional<double> quarterTurnAngle : {
             std::optional<double>{},
             std::optional{std::numbers::pi / 2.},
             std::optional{-std::numbers::pi / 2.},
         }) {
      for (const std::optional<double> halfTurn : {
               std::optional<double>{},
               std::optional{std::numbers::pi},
               std::optional{-std::numbers::pi},
           }) {
        if (!quarterTurnAngle && (std::string_view(rotation) != "rx" ||
                                  (halfTurn && *halfTurn < 0.))) {
          continue;
        }
        SCOPED_TRACE(testing::Message() << quarterTurnAngle.value_or(0.) << " "
                                        << halfTurn.value_or(0.));
        std::vector operations{
            valid(OperationCapability::create("rz", 1, 1)),
            valid(OperationCapability::create("cz", 2, 0)),
            valid(OperationCapability::create("gphase", 0, 1)),
        };
        operations.push_back(
            quarterTurnAngle ? capability(*quarterTurnAngle)
                             : valid(OperationCapability::create("sx", 1, 0)));
        if (halfTurn) {
          operations.push_back(
              quarterTurnAngle ? capability(*halfTurn)
                               : valid(OperationCapability::create("x", 1, 0)));
        }
        const auto target =
            valid(Target::create(2, Connectivity::allToAll(),
                                 NativeOperations::fromOperations(operations)));
        ASSERT_TRUE(target.synthesisBasis());
        EXPECT_EQ(target.synthesisBasis()->singleQubit,
                  Target::SingleQubitBasis::ZSXX);
        if (halfTurn) {
          auto halfTurnModule = build([](QCOProgramBuilder& builder) {
            builder.sink(
                builder.u(std::numbers::pi, .42, -.31, builder.staticQubit(0)));
            return llvm::SmallVector<Value>{};
          });
          ASSERT_TRUE(mlir::succeeded(
              runTargetPass(*halfTurnModule, target,
                            mlir::qco::createTargetNativeSynthesis())));
          EXPECT_EQ(countOps<mlir::qco::RXOp>(*halfTurnModule) +
                        countOps<mlir::qco::RYOp>(*halfTurnModule) +
                        countOps<mlir::qco::ROp>(*halfTurnModule) +
                        countOps<mlir::qco::XOp>(*halfTurnModule),
                    1U);
        }
        for (double theta :
             {0., .37, std::numbers::pi / 2., std::numbers::pi}) {
          const auto circuit = [&](QCOProgramBuilder& builder) {
            auto q0 = builder.u(theta, .42, -.31, builder.staticQubit(0));
            auto q1 = builder.rx(-.73, builder.staticQubit(1));
            auto [control, targetQubit] = builder.cx(q0, q1);
            builder.sink(control);
            builder.sink(builder.ry(theta, targetQubit));
            return llvm::SmallVector<Value>{};
          };
          for (const std::optional<unsigned> parameterIndex : {
                   std::optional<unsigned>{},
                   std::optional{0U},
                   std::optional{1U},
               }) {
            if (parameterIndex == 0U && theta != .37) {
              continue;
            }
            SCOPED_TRACE(
                testing::Message()
                << "theta=" << theta << " parameter="
                << (parameterIndex ? std::to_string(*parameterIndex) : "none"));
            auto expected = build(circuit);
            auto actual = build(circuit);
            auto function = mainFunction(*actual);
            if (parameterIndex) {
              // Keep theta fixed when phi is symbolic to exercise the
              // zero, quarter-turn, and half-turn shortcuts at runtime.
              ASSERT_TRUE(mlir::succeeded(function.insertArgument(
                  0, mlir::Float64Type::get(context.get()), {},
                  function.getLoc())));
              auto gate = *function.getOps<UOp>().begin();
              auto originalParameter = gate.getParameter(*parameterIndex);
              originalParameter.replaceAllUsesWith(function.getArgument(0));
            }
            ASSERT_TRUE(mlir::succeeded(runTargetPass(
                *actual, target, mlir::qco::createTargetNativeSynthesis())));
            ASSERT_TRUE(mlir::succeeded(
                runPass(*actual, mlir::qco::createVerifyTargetConformance())));
            EXPECT_TRUE(mlir::succeeded(mlir::qco::verifyLinearity(*actual)));
            if (parameterIndex) {
              mlir::OpBuilder builder(context.get());
              builder.setInsertionPointToStart(&function.getBody().front());
              auto constant = mlir::arith::ConstantOp::create(
                  builder, function.getLoc(),
                  builder.getF64FloatAttr(*parameterIndex == 0 ? theta : .42));
              function.getArgument(0).replaceAllUsesWith(constant.getResult());
              ASSERT_TRUE(mlir::succeeded(
                  runPass(*actual, mlir::createCanonicalizerPass())));
            }
            expectEquivalent(expected, actual);
          }
        }
      }
    }
  }
}

TEST_F(TargetSynthesisTest, FixedRXGatesReuseNativeXShortcut) {
  for (double angle : {std::numbers::pi / 2., -std::numbers::pi / 2.}) {
    const auto target = valid(Target::create(
        1, Connectivity::allToAll(),
        NativeOperations::fromOperations({
            valid(OperationCapability::create("rx", 1, 1, {}, std::nullopt,
                                              std::nullopt, {angle})),
            valid(OperationCapability::create("rz", 1, 1)),
            valid(OperationCapability::create("x", 1, 0)),
            valid(OperationCapability::create("gphase", 0, 1)),
        })));
    const auto circuit = [](QCOProgramBuilder& builder) {
      builder.sink(
          builder.u(std::numbers::pi, .37, -.29, builder.staticQubit(0)));
      return llvm::SmallVector<Value>{};
    };
    auto expected = build(circuit);
    auto actual = build(circuit);
    ASSERT_TRUE(mlir::succeeded(runTargetPass(
        *actual, target, mlir::qco::createTargetNativeSynthesis())));
    ASSERT_TRUE(mlir::succeeded(
        runPass(*actual, mlir::qco::createVerifyTargetConformance())));
    expectEquivalent(expected, actual);
    EXPECT_EQ(countOps<mlir::qco::XOp>(*actual), 1);
    EXPECT_EQ(countOps<mlir::qco::RXOp>(*actual), 0);
  }
}

TEST_F(TargetSynthesisTest, NegativeRXGateFusionShortensNativeRuns) {
  const auto target = valid(Target::create(
      1, Connectivity::allToAll(),
      NativeOperations::fromOperations({
          valid(OperationCapability::create("rx", 1, 1, {}, std::nullopt,
                                            std::nullopt,
                                            {-std::numbers::pi / 2.})),
          valid(OperationCapability::create("rx", 1, 1, {}, std::nullopt,
                                            std::nullopt, {-std::numbers::pi})),
          valid(OperationCapability::create("rz", 1, 1)),
          valid(OperationCapability::create("gphase", 0, 1)),
      })));
  for (const bool rzLast : {false, true}) {
    SCOPED_TRACE(rzLast);
    const auto circuit = [&](QCOProgramBuilder& builder) {
      auto qubit = builder.rx(-std::numbers::pi, builder.staticQubit(0));
      if (!rzLast) {
        qubit = builder.rz(std::numbers::pi, qubit);
      }
      qubit = builder.rx(-std::numbers::pi / 2., qubit);
      if (rzLast) {
        qubit = builder.rz(std::numbers::pi, qubit);
      }
      builder.sink(qubit);
      return llvm::SmallVector<Value>{};
    };
    auto expected = build(circuit);
    auto actual = build(circuit);
    ASSERT_TRUE(mlir::succeeded(runTargetPass(
        *actual, target, mlir::qco::createTargetNativeSynthesis())));
    ASSERT_TRUE(mlir::succeeded(
        runPass(*actual, mlir::qco::createVerifyTargetConformance())));
    expectEquivalent(expected, actual);
    EXPECT_EQ(countOps<mlir::qco::RXOp>(*actual), 1);
    EXPECT_EQ(countOps<mlir::qco::RZOp>(*actual), 1);
  }
}

TEST_F(TargetSynthesisTest, FixedRXGateLoweringPreservesNativeSXdg) {
  const auto target = valid(Target::create(
      1, Connectivity::allToAll(),
      NativeOperations::fromOperations({
          valid(OperationCapability::create("rx", 1, 1, {}, std::nullopt,
                                            std::nullopt,
                                            {std::numbers::pi / 2.})),
          valid(OperationCapability::create("rz", 1, 1)),
          valid(OperationCapability::create("sxdg", 1, 0)),
          valid(OperationCapability::create("gphase", 0, 1)),
      })));
  const auto circuit = [](QCOProgramBuilder& builder) {
    builder.sink(builder.sxdg(builder.staticQubit(0)));
    return llvm::SmallVector<Value>{};
  };
  auto expected = build(circuit);
  auto actual = build(circuit);
  ASSERT_TRUE(mlir::succeeded(runTargetPass(
      *actual, target, mlir::qco::createTargetNativeSynthesis())));
  ASSERT_TRUE(mlir::succeeded(
      runPass(*actual, mlir::qco::createVerifyTargetConformance())));
  expectEquivalent(expected, actual);
  EXPECT_EQ(countOps<mlir::qco::SXdgOp>(*actual), 1);
  EXPECT_EQ(countOps<mlir::qco::RXOp>(*actual), 0);
}

TEST_F(TargetSynthesisTest, FixedRXGateFusionPreservesNativeAngles) {
  for (const auto angle : {std::numbers::pi / 2, -std::numbers::pi / 2}) {
    SCOPED_TRACE(angle);
    const auto target = valid(Target::create(
        1, Connectivity::allToAll(),
        NativeOperations::fromOperations({
            valid(OperationCapability::create("rx", 1, 1, {}, std::nullopt,
                                              std::nullopt, {angle})),
            valid(OperationCapability::create("rz", 1, 1)),
            valid(OperationCapability::create("gphase", 0, 1)),
        })));
    for (const bool cancel : {false, true}) {
      SCOPED_TRACE(cancel);
      const auto circuit = [&](QCOProgramBuilder& builder) {
        auto qubit = builder.rx(angle, builder.staticQubit(0));
        if (cancel) {
          qubit = builder.rz(std::numbers::pi, qubit);
        }
        qubit = builder.rx(angle, qubit);
        if (cancel) {
          qubit = builder.rz(-std::numbers::pi, qubit);
        }
        builder.sink(qubit);
        return llvm::SmallVector<Value>{};
      };
      auto expected = build(circuit);
      auto actual = build(circuit);
      ASSERT_TRUE(mlir::succeeded(runTargetPass(
          *actual, target, mlir::qco::createTargetNativeSynthesis())));
      ASSERT_TRUE(mlir::succeeded(
          runPass(*actual, mlir::qco::createVerifyTargetConformance())));
      expectEquivalent(expected, actual);
      EXPECT_EQ(countOps<mlir::qco::RXOp>(*actual), cancel ? 0 : 2);
      EXPECT_EQ(countOps<mlir::qco::RZOp>(*actual), 0);
    }
  }
}

TEST_F(TargetSynthesisTest, FixedRXGateRZMergingPreservesParameterDominance) {
  const auto target =
      valid(Target::create(1, Connectivity::allToAll(),
                           NativeOperations::fromOperations({
                               valid(OperationCapability::create(
                                   "rx", 1, 1, {}, std::nullopt, std::nullopt,
                                   {std::numbers::pi / 2.})),
                               valid(OperationCapability::create("rz", 1, 1)),
                           })));
  auto program = mlir::parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @main(%a: f64, %b: f64) {
        %q = qco.static 0 : !qco.qubit
        %q1 = qco.rz(%a) %q : !qco.qubit
        %late = arith.negf %b : f64
        %q2 = qco.rz(%late) %q1 : !qco.qubit
        qco.sink %q2 : !qco.qubit
        return
      }
    }
  )mlir",
                                                   context.get());
  ASSERT_TRUE(program);
  ASSERT_TRUE(mlir::succeeded(runTargetPass(
      *program, target, mlir::qco::createTargetNativeSynthesis())));
  EXPECT_TRUE(mlir::succeeded(mlir::verify(*program)));
  EXPECT_TRUE(mlir::succeeded(mlir::qco::verifyLinearity(*program)));
  EXPECT_EQ(countOps<RZOp>(*program), 1);
}

TEST_F(TargetSynthesisTest, FixedParametersRejectNonNativeValues) {
  const auto target = valid(Target::create(
      1, Connectivity::allToAll(),
      NativeOperations::fromOperations({
          valid(OperationCapability::create("rz", 1, 1, {}, std::nullopt,
                                            std::nullopt, {0.25})),
      })));
  for (double angle : {0.25, 0.5}) {
    auto program = build([&](QCOProgramBuilder& builder) {
      auto qubit = builder.rz(angle, builder.staticQubit(0));
      builder.sink(qubit);
      return llvm::SmallVector<Value>{};
    });
    if (angle == 0.25) {
      EXPECT_TRUE(mlir::succeeded(runTargetPass(
          *program, target, mlir::qco::createVerifyTargetConformance())));
    } else {
      EXPECT_FALSE(
          expectTargetFailure(*program, target,
                              mlir::qco::createVerifyTargetConformance())
              .empty());
      EXPECT_NE(expectTargetFailure(*program, target,
                                    mlir::qco::createTargetNativeSynthesis())
                    .find("no usable synthesis basis"),
                std::string::npos);
    }
  }
}

TEST_F(TargetSynthesisTest, TwoQubitGateFusionRequiresStrictImprovement) {
  const auto adjacentCx = [](QCOProgramBuilder& builder) {
    const auto q0Input = builder.staticQubit(0);
    const auto q1Input = builder.staticQubit(1);
    auto [q0, q1] = builder.cx(q0Input, q1Input);
    std::tie(q0, q1) = builder.cx(q0, q1);
    return llvm::SmallVector<Value>{};
  };
  auto expected = build(adjacentCx);
  auto optimized = build(adjacentCx);
  ASSERT_TRUE(mlir::succeeded(
      runPass(*optimized, mlir::qco::createFuseTwoQubitGates())));
  EXPECT_EQ(countOps<CtrlOp>(*optimized), 0U);
  expectEquivalent(expected, optimized);

  auto nonImproving = build([](QCOProgramBuilder& builder) {
    const auto q0Input = builder.staticQubit(0);
    const auto q1Input = builder.staticQubit(1);
    auto [q0, q1] = builder.cx(q0Input, q1Input);
    q1 = builder.x(q1);
    q0 = builder.z(q0);
    std::tie(q1, q0) = builder.cx(q1, q0);
    std::tie(q0, q1) = builder.cx(q0, q1);
    return llvm::SmallVector<Value>{};
  });
  const auto before = printModule(*nonImproving);
  auto& block = mainFunction(*nonImproving).getBody().front();
  block.invalidateOpOrder();
  mlir::PassManager manager(context.get());
  // Check fusion's order queries separately from the verifier's queries.
  manager.enableVerifier(false);
  manager.addPass(mlir::qco::createFuseTwoQubitGates());
  ASSERT_TRUE(mlir::succeeded(manager.run(*nonImproving)));
  EXPECT_FALSE(block.isOpOrderValid());
  EXPECT_EQ(printModule(*nonImproving), before);
  EXPECT_TRUE(mlir::succeeded(mlir::verify(*nonImproving)));
  EXPECT_TRUE(mlir::succeeded(mlir::qco::verifyLinearity(*nonImproving)));
  EXPECT_EQ(countOps<CtrlOp>(*nonImproving), 3U);
}

TEST_F(TargetSynthesisTest,
       TwoQubitGateFusionFusesInterleavedSingleQubitGates) {
  const auto interleaved = [](QCOProgramBuilder& builder) {
    const auto q0Input = builder.staticQubit(0);
    const auto q1Input = builder.staticQubit(1);
    auto [q0, q1] = builder.cx(q0Input, q1Input);
    q1 = builder.x(q1);
    q0 = builder.z(q0);
    std::tie(q0, q1) = builder.cx(q0, q1);
    return llvm::SmallVector<Value>{};
  };
  auto expected = build(interleaved);
  auto optimized = build(interleaved);

  ASSERT_TRUE(mlir::succeeded(
      runPass(*optimized, mlir::qco::createFuseTwoQubitGates())));
  EXPECT_EQ(countOps<CtrlOp>(*optimized), 0U);
  expectEquivalent(expected, optimized);
}

TEST_F(TargetSynthesisTest, NativeFusionPreservesPulsesAcrossCz) {
  auto expected = build([](QCOProgramBuilder& builder) {
    auto control = builder.staticQubit(0);
    auto target = builder.sx(builder.staticQubit(1));
    static_cast<void>(builder.cx(control, target));
    return llvm::SmallVector<Value>{};
  });
  const auto target = valid(
      Target::create(2, Connectivity::allToAll(),
                     NativeOperations::fromOperations({
                         valid(OperationCapability::create("rz", 1, 1)),
                         valid(OperationCapability::create("sx", 1, 0)),
                         valid(OperationCapability::create("x", 1, 0)),
                         valid(OperationCapability::create("cz", 2, 0)),
                         valid(OperationCapability::create("gphase", 0, 1)),
                     })));
  const auto check = [&](const OwningOpRef<ModuleOp>& input,
                         size_t maxRotations) {
    OwningOpRef<ModuleOp> compiled = (*input).clone();
    ASSERT_TRUE(mlir::succeeded(runTargetPass(
        *compiled, target, mlir::qco::createTargetNativeSynthesis())));
    expectEquivalent(input, compiled);
    EXPECT_LE(countOps<mlir::qco::SXOp>(*compiled) + countOps<XOp>(*compiled),
              2U);
    EXPECT_LE(countOps<RZOp>(*compiled), maxRotations);
  };
  check(expected, 3);
  auto acrossCz = build([](QCOProgramBuilder& builder) {
    auto input = builder.rz(std::numbers::pi, builder.staticQubit(0));
    auto [qubit, other] = builder.cz(input, builder.staticQubit(1));
    qubit = builder.sx(builder.rz(0.61, builder.sx(qubit)));
    builder.sink(builder.rz(std::numbers::pi, qubit));
    builder.sink(other);
    return llvm::SmallVector<Value>{};
  });
  check(acrossCz, 1);
}

TEST_F(TargetSynthesisTest, NativeSynthesisFusesSwapWithCx) {
  for (const bool reverse : {false, true}) {
    const auto target = reverse ? makeOneWayUCxTarget() : makeUCxTarget();
    for (const bool swapFirst : {false, true}) {
      const auto circuit = [&](QCOProgramBuilder& builder) {
        auto q0 = builder.staticQubit(0);
        auto q1 = builder.staticQubit(1);
        if (swapFirst) {
          std::tie(q0, q1) = builder.swap(q0, q1);
        }
        std::tie(q0, q1) = builder.cx(q0, q1);
        if (!swapFirst) {
          std::tie(q0, q1) = builder.swap(q0, q1);
        }
        return llvm::SmallVector<Value>{};
      };
      auto expected = build(circuit);
      auto optimized = build(circuit);
      ASSERT_TRUE(mlir::succeeded(runTargetPass(
          *optimized, target, mlir::qco::createTargetNativeSynthesis())));
      ASSERT_TRUE(mlir::succeeded(runTargetPass(
          *optimized, target, mlir::qco::createVerifyTargetConformance())));
      EXPECT_EQ(countOps<SWAPOp>(*optimized), 0U);
      // A CX and a SWAP need two CX gates after cancellation, rather than
      // four.
      EXPECT_EQ(countOps<CtrlOp>(*optimized), 2U);
      expectEquivalent(expected, optimized);
    }
  }
}

TEST_F(TargetSynthesisTest, ReadOnlyNativeCostMatchesSynthesis) {
  for (const auto* entangler : {
           "cx",
           "cz",
           "ecr",
           "iswap",
           "sqrt_iswap",
           "rxx",
           "ryy",
           "rzx",
           "rzz",
       }) {
    for (const bool reverse : {false, true}) {
      SCOPED_TRACE(testing::Message() << entangler << ", reverse=" << reverse);
      const auto target = valid(Target::create(
          2, Connectivity::allToAll(),
          NativeOperations::fromOperations({
              valid(OperationCapability::create("u", 1, 3)),
              valid(OperationCapability::create("gphase", 0, 1)),
              valid(OperationCapability::create(
                  entangler, 2,
                  llvm::StringRef(entangler).starts_with("r") ? 1 : 0,
                  {
                      valid(SiteTuple::create(
                          reverse ? std::vector<Target::SiteId>{1, 0}
                                  : std::vector<Target::SiteId>{0, 1})),
                  })),
          })));
      auto moduleOp = build([](QCOProgramBuilder& builder) {
        auto [a, b] =
            builder.cx(builder.staticQubit(0), builder.staticQubit(1));
        std::tie(a, b) = builder.swap(a, b);
        return llvm::SmallVector<Value>{};
      });
      auto expected = OwningOpRef<ModuleOp>(moduleOp->clone());
      const auto before = printModule(*moduleOp);
      const auto shared =
          mlir::qco::NativeCostTable::precompute(*moduleOp, 2023);
      mlir::qco::NativeCostAnalysis analysis(2023, shared.get());
      const std::array<Target::SiteId, 2> sites{0, 1};
      size_t separate = 0;
      auto composed = mlir::qco::Matrix4x4::identity();
      for (auto gate :
           mainFunction(*moduleOp).getOps<mlir::qco::UnitaryOpInterface>()) {
        const auto cost = analysis.operationCost(gate, target, sites);
        ASSERT_TRUE(cost);
        separate += *cost;
        const auto matrix = gate.getUnitaryMatrix<mlir::qco::Matrix4x4>();
        ASSERT_TRUE(matrix);
        composed.premultiplyBy(*matrix);
      }
      const auto estimate = analysis.runCost(composed, separate, target, sites);
      mlir::qco::NativeCostTracker tracker(target, 2023, shared.get());
      auto gates = llvm::to_vector(
          mainFunction(*moduleOp).getOps<mlir::qco::UnitaryOpInterface>());
      for (const auto direction : {
               mlir::qco::WireDirection::Forward,
               mlir::qco::WireDirection::Backward,
           }) {
        tracker.reset(direction);
        for (size_t i = 0; i < gates.size(); ++i) {
          tracker.append(gates[direction == mlir::qco::WireDirection::Forward
                                   ? i
                                   : gates.size() - i - 1],
                         std::array<size_t, 2>{0, 1});
        }
        ASSERT_TRUE(tracker.score());
        EXPECT_EQ(tracker.score()->first, estimate);
      }
      EXPECT_EQ(printModule(*moduleOp), before);
      ASSERT_TRUE(mlir::succeeded(runTargetPass(
          *moduleOp, target, mlir::qco::createTargetNativeSynthesis())));
      size_t count = 0;
      for (auto gate :
           mainFunction(*moduleOp).getOps<mlir::qco::UnitaryOpInterface>()) {
        count += static_cast<size_t>(gate.isTwoQubit());
      }
      EXPECT_EQ(estimate, count);
      ASSERT_TRUE(mlir::succeeded(
          runPass(*moduleOp, mlir::qco::createVerifyTargetConformance())));
      expectEquivalent(expected, moduleOp);
    }
  }
}

TEST_F(TargetSynthesisTest, NativeCostSelectsCheapestAvailableEntangler) {
  using GateKind = Target::GateKind;
  using mlir::qco::Matrix4x4;
  using mlir::qco::NativeCostAnalysis;
  using mlir::qco::decomposition::TwoQubitWeylDecomposition;
  const std::array cases{
      std::tuple{std::array{.3, .2, .05}, GateKind::SQRTISWAP, 2U},
      std::tuple{std::array{std::numbers::pi / 4., 0., 0.}, GateKind::CZ, 1U},
      std::tuple{std::array{.3, .2, 0.}, GateKind::CZ, 2U},
  };
  for (const bool alias : {false, true}) {
    for (const bool reverse : {false, true}) {
      const std::vector placements{
          valid(SiteTuple::create(reverse ? std::vector<Target::SiteId>{1, 0}
                                          : std::vector<Target::SiteId>{0, 1})),
      };
      const auto target = valid(Target::create(
          2, Connectivity::allToAll(),
          NativeOperations::fromOperations({
              valid(OperationCapability::create("u", 1, 3)),
              valid(OperationCapability::create("gphase", 0, 1)),
              valid(OperationCapability::create("cz", 2, 0, placements)),
              valid(OperationCapability::create(
                  alias ? "sqrt_iswap" : "xx_plus_yy", 2, alias ? 0 : 2,
                  placements, std::nullopt, std::nullopt,
                  alias ? std::vector<std::optional<double>>{}
                        : std::vector<std::optional<double>>{-std::numbers::pi /
                                                                 2.,
                                                             0.,})),
          })));
      for (const auto& [coordinates, entangler, count] : cases) {
        SCOPED_TRACE(testing::Message() << "alias=" << alias << ", reverse="
                                        << reverse << ", coordinates="
                                        << testing::PrintToString(coordinates));
        auto matrix = Matrix4x4::kron(RYOp::unitaryMatrix(.37),
                                      RZOp::unitaryMatrix(-.21)) *
                      TwoQubitWeylDecomposition::getCanonicalMatrix(
                          coordinates[0], coordinates[1], coordinates[2]);
        for (auto& entry : matrix.data) {
          entry *= std::polar(1., .43);
        }
        const auto circuit = [&](QCOProgramBuilder& builder) {
          auto outputs = builder.unitary(
              ValueRange{builder.staticQubit(0), builder.staticQubit(1)},
              denseMatrix(builder, 4, matrix.data));
          builder.sink(outputs[0]);
          builder.sink(outputs[1]);
          return llvm::SmallVector<Value>{};
        };
        auto expected = build(circuit);
        auto actual = build(circuit);
        const auto shared =
            mlir::qco::NativeCostTable::precompute(*actual, 2023);
        NativeCostAnalysis analysis(2023, alias ? shared.get() : nullptr);
        const std::array<Target::SiteId, 2> sites{0, 1};
        const auto decomposition =
            analysis.decompose(matrix, target, sites,
                               [count](size_t cost) { return cost <= count; });
        ASSERT_TRUE(decomposition);
        EXPECT_EQ(decomposition->selection.entangler.gate, entangler);
        EXPECT_EQ(decomposition->native->numBasisUses, count);
        EXPECT_FALSE(
            analysis.decompose(matrix, target, sites,
                               [count](size_t cost) { return cost < count; }));
        EXPECT_FALSE(analysis.select(matrix, target, std::nullopt));
        const auto selected = analysis.select(matrix, target, sites);
        ASSERT_TRUE(selected);
        EXPECT_EQ(selected->entangler.gate, entangler);
        EXPECT_EQ(selected->count, count);
        auto gate = *mainFunction(*actual)
                         .getOps<mlir::qco::UnitaryOpInterface>()
                         .begin();
        EXPECT_EQ(analysis.operationCost(gate, target, sites), count);
        mlir::qco::NativeCostTracker tracker(target, 2023, shared.get());
        for (const auto direction : {
                 mlir::qco::WireDirection::Forward,
                 mlir::qco::WireDirection::Backward,
             }) {
          tracker.reset(direction);
          tracker.append(gate, std::array<size_t, 2>{0, 1});
          ASSERT_TRUE(tracker.score());
          EXPECT_EQ(tracker.score()->first, count);
        }
        ASSERT_TRUE(mlir::succeeded(runTargetPass(
            *actual, target, mlir::qco::createTargetNativeSynthesis())));
        EXPECT_EQ(countOps<CtrlOp>(*actual),
                  entangler == GateKind::CZ ? count : 0U);
        EXPECT_EQ(countOps<mlir::qco::XXPlusYYOp>(*actual),
                  entangler == GateKind::SQRTISWAP ? count : 0U);
        ASSERT_TRUE(mlir::succeeded(
            runPass(*actual, mlir::qco::createVerifyTargetConformance())));
        EXPECT_TRUE(mlir::succeeded(mlir::qco::verifyLinearity(*actual)));
        expectEquivalent(expected, actual);
      }
    }
  }
}

TEST_F(TargetSynthesisTest, NativeCostPreservesSingletonNativeGates) {
  const auto target = valid(
      Target::create(2, Connectivity::allToAll(),
                     NativeOperations::fromOperations({
                         valid(OperationCapability::create("u", 1, 3)),
                         valid(OperationCapability::create("gphase", 0, 1)),
                         valid(OperationCapability::create("rxx", 2, 1)),
                         valid(OperationCapability::create("cz", 2, 0)),
                         valid(OperationCapability::create("sqrt_iswap", 2, 0)),
                     })));
  for (const bool followedByOneQubitGate : {false, true}) {
    auto moduleOp = build([&](QCOProgramBuilder& builder) {
      auto [a, b] = builder.rxx(std::numbers::pi, builder.staticQubit(0),
                                builder.staticQubit(1));
      if (followedByOneQubitGate) {
        a = builder.h(a);
      }
      return llvm::SmallVector<Value>{};
    });
    mlir::qco::NativeCostTracker tracker(target, 2023);
    const std::array<size_t, 2> vertices{0, 1};
    for (auto gate :
         mainFunction(*moduleOp).getOps<mlir::qco::UnitaryOpInterface>()) {
      tracker.append(
          gate, llvm::ArrayRef(vertices).take_front(gate.isTwoQubit() ? 2 : 1));
      if (!followedByOneQubitGate) {
        // RXX(pi) is local, but remains native unless another gate joins it.
        mlir::qco::NativeCostAnalysis analysis(2023);
        const auto swapCost =
            analysis.swapCost(target, std::array<Target::SiteId, 2>{0, 1});
        ASSERT_TRUE(swapCost);
        EXPECT_EQ(tracker.swapCostAdjustment(0, 1, *swapCost), -1);
      }
    }
    const auto score = tracker.score();
    ASSERT_TRUE(score);
    EXPECT_EQ(score->first, followedByOneQubitGate ? 0U : 1U);
    ASSERT_TRUE(mlir::succeeded(runTargetPass(
        *moduleOp, target, mlir::qco::createTargetNativeSynthesis())));
    size_t emitted = 0;
    moduleOp->walk([&](mlir::qco::UnitaryOpInterface gate) {
      emitted += static_cast<size_t>(gate.isTwoQubit());
    });
    EXPECT_EQ(score->first, emitted);
  }
}

TEST_F(TargetSynthesisTest, NativeCostPreservesCircuitOrderInBothDirections) {
  using mlir::qco::Matrix4x4;
  using mlir::qco::NativeCostTracker;
  using mlir::qco::UnitaryOpInterface;
  using mlir::qco::WireDirection;
  Matrix4x4 a;
  a.data = CX_MATRIX;
  auto b = SWAPOp::getUnitaryMatrix();
  b(3, 3) = std::polar(1.0, 0.37);
  for (const bool reverseOperands : {false, true}) {
    const auto local =
        HOp::getUnitaryMatrix().embedInTwoQubit(reverseOperands ? 1 : 0);
    const auto c = (b * local * a).adjoint();
    auto moduleOp = build([&](QCOProgramBuilder& builder) {
      auto q0 = builder.staticQubit(0);
      auto q1 = builder.staticQubit(1);
      const std::array matrices{a, b, c};
      for (size_t i = 0; i < matrices.size(); ++i) {
        if (i == 1) {
          q0 = builder.h(q0);
        }
        auto values = builder.unitary(
            reverseOperands ? ValueRange{q1, q0} : ValueRange{q0, q1},
            denseMatrix(builder, 4, matrices[i].data));
        q0 = values[reverseOperands ? 1 : 0];
        q1 = values[reverseOperands ? 0 : 1];
      }
      return llvm::SmallVector<Value>{};
    });
    auto gates =
        llvm::to_vector(mainFunction(*moduleOp).getOps<UnitaryOpInterface>());
    const auto target = makeUCxTarget();
    NativeCostTracker tracker(target, 2023);
    const std::array<size_t, 2> vertices = reverseOperands
                                               ? std::array<size_t, 2>{1, 0}
                                               : std::array<size_t, 2>{0, 1};
    // Reuse the tracker across direction changes, as layout refinement does.
    for (const auto direction : {
             WireDirection::Forward,
             WireDirection::Backward,
             WireDirection::Forward,
         }) {
      tracker.reset(direction);
      for (size_t i = 0; i < gates.size(); ++i) {
        auto gate =
            gates[direction == WireDirection::Forward ? i
                                                      : gates.size() - i - 1];
        tracker.append(gate, gate.isTwoQubit() ? llvm::ArrayRef(vertices)
                                               : llvm::ArrayRef<size_t>{0});
      }
      // The circuit product C B H A is identity; reversing it is not.
      auto completed = tracker;
      EXPECT_EQ(completed.score(), (std::pair<size_t, size_t>{0, 0}));
      EXPECT_EQ(tracker.swapCostAdjustment(0, 1, 3), 0);
      EXPECT_EQ(tracker.swapCostAdjustment(0, 1, 3), 0);
      tracker.appendSwap(0, 1);
      EXPECT_EQ(tracker.score(), (std::pair<size_t, size_t>{3, 3}));
    }
    ASSERT_TRUE(succeeded(runTargetPass(
        *moduleOp, target, mlir::qco::createTargetNativeSynthesis())));
    EXPECT_EQ(countOps<CtrlOp>(*moduleOp), 0U);
  }
}

TEST_F(TargetSynthesisTest,
       BackwardNativeCostKeepsOnlyTrailingSingleQubitGates) {
  const auto target = valid(
      Target::create(2, Connectivity::allToAll(),
                     NativeOperations::fromOperations({
                         valid(OperationCapability::create("u", 1, 3)),
                         valid(OperationCapability::create("gphase", 0, 1)),
                         valid(OperationCapability::create("rxx", 2, 1)),
                     })));
  for (const bool before : {false, true}) {
    auto moduleOp = build([&](QCOProgramBuilder& builder) {
      auto a = builder.staticQubit(0);
      auto b = builder.staticQubit(1);
      if (before) {
        a = builder.ry(0.37, a);
      }
      std::tie(a, b) = builder.rxx(std::numbers::pi, a, b);
      if (!before) {
        a = builder.ry(0.37, a);
      }
      return llvm::SmallVector<Value>{};
    });
    mlir::qco::NativeCostTracker tracker(target, 2023);
    tracker.reset(mlir::qco::WireDirection::Backward);
    auto gates = llvm::to_vector(
        mainFunction(*moduleOp).getOps<mlir::qco::UnitaryOpInterface>());
    const std::array<size_t, 2> vertices{0, 1};
    for (auto gate : llvm::reverse(gates)) {
      tracker.append(
          gate, llvm::ArrayRef(vertices).take_front(gate.isTwoQubit() ? 2 : 1));
    }
    ASSERT_TRUE(tracker.score());
    EXPECT_EQ(tracker.score()->first, before ? 1U : 0U);
    if (!before) {
      // A region boundary must discard the pending single-qubit suffix.
      tracker.reset(mlir::qco::WireDirection::Backward);
      tracker.append(gates.back(), llvm::ArrayRef(vertices).take_front(1));
      tracker.flush();
      tracker.append(gates.front(), vertices);
      EXPECT_EQ(tracker.score(), (std::pair<size_t, size_t>{1, 1}));
    }
    ASSERT_TRUE(succeeded(runTargetPass(
        *moduleOp, target, mlir::qco::createTargetNativeSynthesis())));
    EXPECT_EQ(countOps<RXXOp>(*moduleOp), before ? 1U : 0U);
  }
}

TEST_F(TargetSynthesisTest, SharedNativeCostsPreserveSwapOrientations) {
  using mlir::qco::Matrix4x4;
  using mlir::qco::NativeCostAnalysis;
  using mlir::qco::NativeCostTable;
  using mlir::qco::SWAPOp;
  using mlir::qco::UOp;
  using mlir::qco::decomposition::TwoQubitWeylDecomposition;
  const auto local = Matrix4x4::kron(UOp::unitaryMatrix(0.3, -0.7, 1.1),
                                     UOp::unitaryMatrix(-0.5, 0.2, 0.9));
  const auto swap = SWAPOp::getUnitaryMatrix();
  for (const uint64_t seed : {7U, 2023U}) {
    for (const double angle : {0., 1e-12, 1e-6, 0.19, std::numbers::pi / 4}) {
      SCOPED_TRACE(testing::Message()
                   << "seed=" << seed << ", angle=" << angle);
      const auto matrix = local *
                          TwoQubitWeylDecomposition::getCanonicalMatrix(
                              std::numbers::pi / 4, angle, -angle / 2) *
                          local.adjoint();
      auto moduleOp = build([&](QCOProgramBuilder& builder) {
        auto values = builder.unitary(
            ValueRange{builder.staticQubit(0), builder.staticQubit(1)},
            denseMatrix(builder, 4, matrix.data));
        builder.sink(values[0]);
        builder.sink(values[1]);
        return llvm::SmallVector<Value>{};
      });
      const auto shared = NativeCostTable::precompute(*moduleOp, seed);
      for (const auto& target :
           {makeUCxTarget(), makeOneWayUCxTarget(), makeOneWayRxxTarget()}) {
        NativeCostAnalysis cached(seed, shared.get());
        NativeCostAnalysis uncached(seed);
        for (const bool reverse : {false, true}) {
          const auto ordered = reverse ? matrix.reorderForQubits(1, 0) : matrix;
          for (const auto& orientation :
               {ordered, swap * ordered, ordered * swap}) {
            const std::array<Target::SiteId, 2> sites{0, 1};
            EXPECT_EQ(cached.matrixCost(orientation, target, sites),
                      uncached.matrixCost(orientation, target, sites));
          }
        }
      }
    }
  }
}

TEST_F(TargetSynthesisTest, NativeCachesPreserveDecompositionsAfterEviction) {
  using mlir::qco::Matrix4x4;
  using mlir::qco::NativeCostAnalysis;
  using mlir::qco::NativeCostTable;
  using mlir::qco::decomposition::decomposeUnitary2QWeyl;
  const auto target = makeUCxTarget();
  const std::array<Target::SiteId, 2> sites{0, 1};
  for (const uint64_t seed : {7U, 99U}) {
    auto moduleOp = build([](QCOProgramBuilder& builder) {
      auto [a, b] = builder.cx(builder.staticQubit(0), builder.staticQubit(1));
      std::tie(a, b) = builder.swap(a, b);
      return llvm::SmallVector<Value>{};
    });
    const auto shared = NativeCostTable::precompute(*moduleOp, seed);
    moduleOp = {};
    NativeCostAnalysis analysis(seed, shared.get());
    NativeCostAnalysis otherSeed(seed + 1, shared.get());
    // Revisit recent entries, then exceed both local capacities. Interleave
    // count and full-result queries to check their independent result state.
    for (size_t i = 0; i < 240; ++i) {
      auto matrix = Matrix4x4::identity();
      matrix(3, 3) = std::polar(1.0, static_cast<double>((i / 2) % 73) * 0.031);
      if (i % 31 == 0) {
        matrix(0, 3) = 4e-11;
      } else if (i % 31 == 1) {
        matrix(0, 0) += 4e-11;
      }
      const auto expectedCount =
          decomposeUnitary2QWeyl(matrix, {.gate = Target::GateKind::CX}, seed);
      if (i < 2) {
        EXPECT_FALSE(expectedCount);
      }
      EXPECT_EQ(analysis.matrixCost(matrix, target, sites),
                expectedCount
                    ? std::optional<size_t>(expectedCount->numBasisUses)
                    : std::nullopt);
      for (const auto basis : {
               Target::GateKind::CX,
               Target::GateKind::CZ,
               Target::GateKind::ISWAP,
               Target::GateKind::SQRTISWAP,
           }) {
        const auto expected =
            decomposeUnitary2QWeyl(matrix, {.gate = basis}, seed);
        const auto actual = analysis.decompose(matrix, {.gate = basis});
        ASSERT_EQ(actual.has_value(), expected.has_value());
        if (!expected) {
          continue;
        }
        EXPECT_EQ(actual->numBasisUses, expected->numBasisUses);
        EXPECT_EQ(actual->globalPhase, expected->globalPhase);
        ASSERT_EQ(actual->singleQubitFactors.size(),
                  expected->singleQubitFactors.size());
        for (size_t j = 0; j < actual->singleQubitFactors.size(); ++j) {
          EXPECT_EQ(actual->singleQubitFactors[j].data,
                    expected->singleQubitFactors[j].data);
        }
      }
      const auto expectedOther = decomposeUnitary2QWeyl(
          matrix, {.gate = Target::GateKind::CX}, seed + 1);
      EXPECT_EQ(otherSeed.matrixCost(matrix, target, sites),
                expectedOther
                    ? std::optional<size_t>(expectedOther->numBasisUses)
                    : std::nullopt);
    }
  }
}

TEST_F(TargetSynthesisTest, NativeCacheCopiesAndMovesOwnTheirEntries) {
  using mlir::qco::Matrix4x4;
  using mlir::qco::NativeCostAnalysis;
  using mlir::qco::decomposition::decomposeUnitary2QWeyl;
  auto matrix = Matrix4x4::identity();
  matrix(3, 3) = std::polar(1.0, 0.371);
  const auto basis = Target::GateKind::CX;
  const auto expected = decomposeUnitary2QWeyl(matrix, {.gate = basis}, 7);
  ASSERT_TRUE(expected);
  const auto check = [&](NativeCostAnalysis& analysis) {
    const auto improves = [&](size_t count) {
      return count < expected->numBasisUses;
    };
    EXPECT_FALSE(analysis.decompose(matrix, {.gate = basis}, improves));
    const auto& actual = analysis.decompose(matrix, {.gate = basis});
    ASSERT_TRUE(actual);
    EXPECT_FALSE(analysis.decompose(matrix, {.gate = basis}, improves));
    EXPECT_EQ(actual->numBasisUses, expected->numBasisUses);
    EXPECT_EQ(actual->globalPhase, expected->globalPhase);
    ASSERT_EQ(actual->singleQubitFactors.size(),
              expected->singleQubitFactors.size());
    for (size_t i = 0; i < actual->singleQubitFactors.size(); ++i) {
      EXPECT_EQ(actual->singleQubitFactors[i].data,
                expected->singleQubitFactors[i].data);
    }
  };
  NativeCostAnalysis original(7);
  check(original);
  NativeCostAnalysis copied(original);
  original = NativeCostAnalysis(7);
  check(copied);
  NativeCostAnalysis assigned(99);
  assigned = copied;
  copied = NativeCostAnalysis(7);
  check(assigned);
  NativeCostAnalysis moved(std::move(assigned));
  check(moved);
  NativeCostAnalysis moveAssigned(99);
  moveAssigned = std::move(moved);
  check(moveAssigned);
}

TEST_F(TargetSynthesisTest, NativeCostPreservesSupportedSymbolicOperations) {
  for (const std::string name : {"rxx", "xx_plus_yy", "xx_minus_yy"}) {
    SCOPED_TRACE(name);
    const bool exchange = name != "rxx";
    const std::string source = std::string(R"mlir(
module {
  func.func @main(%angle: f64) {
    %a = qco.static 0 : !qco.qubit
    %b = qco.static 1 : !qco.qubit
    %one = arith.constant 1.0 : f64
    %zero = arith.subf %one, %one : f64
    %c, %d = qco.)mlir") + name +
                               "(%angle" + (exchange ? ", %zero" : "") +
                               R"mlir() %a, %b : !qco.qubit, !qco.qubit
    qco.sink %c : !qco.qubit
    qco.sink %d : !qco.qubit
    return
  }
})mlir";
    auto moduleOp = mlir::parseSourceString<ModuleOp>(source, context.get());
    ASSERT_TRUE(moduleOp);
    auto gate = *mainFunction(*moduleOp)
                     .getOps<mlir::qco::UnitaryOpInterface>()
                     .begin();
    mlir::qco::NativeCostAnalysis analysis(2023);
    const std::array<Target::SiteId, 2> sites{0, 1};
    const auto unrestricted = valid(Target::create(
        2, Connectivity::allToAll(),
        NativeOperations::fromOperations({
            valid(OperationCapability::create("u", 1, 3)),
            valid(OperationCapability::create("gphase", 0, 1)),
            valid(OperationCapability::create(
                "rxx", 2, 1, {valid(SiteTuple::create({1, 0}))})),
        })));
    const auto bounded = valid(
        Target::create(2, Connectivity::allToAll(),
                       NativeOperations::fromOperations({
                           valid(OperationCapability::create("u", 1, 3)),
                           valid(OperationCapability::create("gphase", 0, 1)),
                           valid(OperationCapability::create(
                               "rzz", 2, 1, {valid(SiteTuple::create({1, 0}))},
                               std::nullopt, std::nullopt, {}, std::nullopt,
                               {std::pair{0., std::numbers::pi / 2.}})),
                       })));
    const auto native = valid(Target::create(
        2, Connectivity::allToAll(),
        NativeOperations::fromOperations({
            valid(OperationCapability::create("u", 1, 3)),
            valid(OperationCapability::create("gphase", 0, 1)),
            valid(OperationCapability::create("cx", 2, 0)),
            valid(OperationCapability::create(
                name, 2, exchange ? 2 : 1, {valid(SiteTuple::create({1, 0}))})),
        })));
    EXPECT_FALSE(analysis.matrixCost(SWAPOp::getUnitaryMatrix(),
                                     makeOneWayUCxTarget(),
                                     std::array<Target::SiteId, 2>{0, 2}));
    for (const auto& [target, expectedCost] : {
             std::pair{unrestricted, exchange ? 2U : 1U},
             std::pair{makeUCxTarget(), 2U},
             std::pair{bounded, 2U},
             std::pair{native, 1U},
         }) {
      const auto gateCost = analysis.operationCost(gate, target, sites);
      ASSERT_EQ(gateCost, expectedCost);
      auto synthesized = OwningOpRef<ModuleOp>(moduleOp->clone());
      ASSERT_TRUE(mlir::succeeded(runTargetPass(
          *synthesized, target, mlir::qco::createTargetNativeSynthesis())));
      ASSERT_TRUE(mlir::succeeded(runTargetPass(
          *synthesized, target, mlir::qco::createVerifyTargetConformance())));
      size_t emitted = 0;
      synthesized->walk([&](mlir::qco::UnitaryOpInterface op) {
        emitted += static_cast<size_t>(op.isTwoQubit());
      });
      EXPECT_EQ(emitted, expectedCost);
      mlir::qco::NativeCostTracker tracker(target, 2023);
      for (const auto direction : {
               mlir::qco::WireDirection::Forward,
               mlir::qco::WireDirection::Backward,
           }) {
        tracker.reset(direction);
        tracker.appendSwap(0, 1);
        tracker.append(gate, std::array<size_t, 2>{0, 1});
        EXPECT_EQ(tracker.swapCostAdjustment(0, 1, 3), 0);
        const auto score = tracker.score();
        const auto swapCost = analysis.swapCost(target, sites);
        EXPECT_EQ(score.has_value(), swapCost.has_value());
        if (score && swapCost) {
          EXPECT_EQ(score->first, *gateCost + *swapCost);
        }
      }
    }
    if (exchange) {
      mlir::OpBuilder builder(context.get());
      builder.setInsertionPoint(gate);
      const auto beta =
          mlir::mqt::constantFromScalar(builder, gate.getLoc(), 0.25);
      gate.getParameter(1).replaceAllUsesWith(beta);
      if (name == "xx_minus_yy") {
        EXPECT_EQ(analysis.operationCost(gate, native, sites), 1U);
        auto synthesized = OwningOpRef<ModuleOp>(moduleOp->clone());
        ASSERT_TRUE(mlir::succeeded(runTargetPass(
            *synthesized, native, mlir::qco::createTargetNativeSynthesis())));
        ASSERT_TRUE(mlir::succeeded(runTargetPass(
            *synthesized, native, mlir::qco::createVerifyTargetConformance())));
      }
      EXPECT_FALSE(analysis.operationCost(gate, makeUCxTarget(), sites));
      EXPECT_NE(expectTargetFailure(*moduleOp, makeUCxTarget(),
                                    mlir::qco::createTargetNativeSynthesis())
                    .find("not available at compile time"),
                std::string::npos);
    }
  }
}

TEST_F(TargetSynthesisTest, IndexedSynthesisKeepsKnownNativeSitesAndCosts) {
  for (bool exchange : {false, true}) {
    const std::string name = exchange ? "xx_plus_yy" : "rxx";
    SCOPED_TRACE(name);
    std::string source;
    llvm::raw_string_ostream(source) << R"mlir(module {
      func.func @main(%theta: f64, %beta: f64) {
        %a = qco.static 0 : !qco.qubit
        %b = qco.static 1 : !qco.qubit
        %c, %d = qco.)mlir" << name << "(%theta"
                                     << (exchange ? ", %beta" : "") <<
        R"mlir() %a, %b : !qco.qubit, !qco.qubit
        %e, %f = qco.)mlir" << name << "(%beta"
                                     << (exchange ? ", %theta" : "") <<
        R"mlir() %c, %d : !qco.qubit, !qco.qubit
        qco.sink %e : !qco.qubit
        qco.sink %f : !qco.qubit
        return
      }
    })mlir";
    auto program = mlir::parseSourceString<ModuleOp>(source, context.get());
    ASSERT_TRUE(program);
    const auto target = valid(Target::create(
        3, Connectivity::allToAll(),
        NativeOperations::fromOperations({
            valid(OperationCapability::create("u", 1, 3)),
            valid(OperationCapability::create("cz", 2, 0)),
            valid(OperationCapability::create("gphase", 0, 1)),
            valid(OperationCapability::create(
                name, 2, exchange ? 2 : 1, {valid(SiteTuple::create({0, 1}))})),
        })));
    const mlir::TargetEnvironment environment(
        target, valid(mlir::PayloadSpecification::create(
                    {.id = "qir", .version = "2.1.0", .profile = "adaptive"})));
    ASSERT_TRUE(environment.supportsIndexedQubits());
    mlir::attachTargetEnvironment(*program, environment);
    ASSERT_TRUE(mlir::succeeded(
        runPass(*program, mlir::qco::createTargetNativeSynthesis())));
    EXPECT_EQ(exchange ? countOps<mlir::qco::XXPlusYYOp>(*program)
                       : countOps<RXXOp>(*program),
              2U);
    EXPECT_EQ(countOps<UOp>(*program), 0U);
    EXPECT_EQ(countOps<CtrlOp>(*program), 0U);
    EXPECT_TRUE(mlir::succeeded(mlir::verify(*program)));
    EXPECT_TRUE(mlir::succeeded(mlir::qco::verifyLinearity(*program)));
    EXPECT_TRUE(mlir::succeeded(
        runPass(*program, mlir::qco::createVerifyTargetConformance())));
  }
}

TEST_F(TargetSynthesisTest, NativeCostEstimatesRuntimeControlledPhase) {
  auto moduleOp = mlir::parseSourceString<ModuleOp>(R"mlir(
module {
  func.func @main(%theta: f64) {
    %c = qco.static 0 : !qco.qubit
    %q = qco.static 1 : !qco.qubit
    %c1, %q1 = qco.ctrl(%c) targets(%arg = %q) {
      %p = qco.p(%theta) %arg : !qco.qubit
      qco.yield %p : !qco.qubit
    } : ({!qco.qubit}, {!qco.qubit})
    qco.sink %c1 : !qco.qubit
    qco.sink %q1 : !qco.qubit
    return
  }
})mlir",
                                                    context.get());
  ASSERT_TRUE(moduleOp);
  auto gate = *mainFunction(*moduleOp).getOps<CtrlOp>().begin();
  const auto target =
      makeOneWayUCxTarget(Connectivity::fromCouplings({{0, 1}}));
  mlir::qco::NativeCostAnalysis analysis(2023);
  const std::array<Target::SiteId, 2> sites{0, 1};
  EXPECT_EQ(analysis.operationCost(gate, target, sites), 2U);

  mlir::qco::NativeCostTracker tracker(target, 2023);
  tracker.reset(mlir::qco::WireDirection::Forward);
  tracker.append(gate, std::array<size_t, 2>{0, 1});
  ASSERT_TRUE(tracker.score());
  EXPECT_EQ(tracker.score()->first, 2U);
}

TEST_F(TargetSynthesisTest, ColdCostKeepsRunsAcrossCancelingPairs) {
  const auto target = makeUCxTarget(std::vector{
      valid(Site::create(0)),
      valid(Site::create(1)),
      valid(Site::create(2)),
  });
  auto moduleOp = build([](QCOProgramBuilder& builder) {
    auto a = builder.staticQubit(0);
    auto b = builder.staticQubit(1);
    auto c = builder.staticQubit(2);
    std::tie(a, b) = builder.swap(a, b);
    std::tie(b, c) = builder.cx(b, c);
    std::tie(b, c) = builder.cx(b, c);
    std::tie(a, b) = builder.cx(a, b);
    return llvm::SmallVector<Value>{};
  });
  const auto before = printModule(*moduleOp);
  llvm::SmallVector<
      std::pair<mlir::qco::UnitaryOpInterface, llvm::SmallVector<size_t>>>
      ordered;
  llvm::DenseMap<Value, size_t> sites;
  for (auto allocation :
       mainFunction(*moduleOp).getOps<mlir::qco::StaticOp>()) {
    sites[allocation.getQubit()] = static_cast<size_t>(allocation.getIndex());
  }
  for (auto gate :
       mainFunction(*moduleOp).getOps<mlir::qco::UnitaryOpInterface>()) {
    llvm::SmallVector<size_t> vertices;
    for (Value input : gate.getInputQubits()) {
      vertices.push_back(sites.at(input));
    }
    ordered.emplace_back(gate, vertices);
    for (size_t i = 0; i < vertices.size(); ++i) {
      sites[gate.getOutputQubit(i)] = vertices[i];
    }
  }
  mlir::qco::NativeCostTracker costs(target, 2023);
  for (const auto direction : {
           mlir::qco::WireDirection::Forward,
           mlir::qco::WireDirection::Backward,
       }) {
    costs.reset(direction);
    for (size_t i = 0; i < ordered.size(); ++i) {
      auto& [gate, vertices] =
          ordered[direction == mlir::qco::WireDirection::Forward
                      ? i
                      : ordered.size() - i - 1];
      costs.append(gate, vertices);
    }
    EXPECT_EQ(costs.score(), (std::pair<size_t, size_t>{2, 2}));
  }
  EXPECT_EQ(printModule(*moduleOp), before);
  ASSERT_TRUE(mlir::succeeded(runTargetPass(
      *moduleOp, target, mlir::qco::createTargetNativeSynthesis())));
  EXPECT_EQ(countOps<CtrlOp>(*moduleOp), 2U);
}

TEST_F(TargetSynthesisTest, ColdCostHandlesNegativeSwapMarginalsAndRegions) {
  const auto target = makeUCxTarget();
  mlir::qco::NativeCostTracker costs(target, 2023);
  for (const auto direction : {
           mlir::qco::WireDirection::Forward,
           mlir::qco::WireDirection::Backward,
       }) {
    costs.reset(direction);
    costs.appendSwap(0, 1);
    EXPECT_EQ(costs.swapCostAdjustment(0, 1, 3), -6);
    EXPECT_EQ(costs.swapCostAdjustment(0, 1, 3), -6);
    costs.appendSwap(1, 0);
    EXPECT_EQ(costs.score(), (std::pair<size_t, size_t>{0, 0}));
    mlir::qco::NativeCostTracker child(target, 2023);
    child.reset(direction);
    child.appendSwap(0, 1);
    costs.merge(child);
    costs.appendSwap(0, 1);
    EXPECT_EQ(costs.score(), (std::pair<size_t, size_t>{6, 3}));
  }
}

TEST_F(TargetSynthesisTest, ColdCostIncludesPositiveSwapAdjustment) {
  const auto target = valid(
      Target::create(2, Connectivity::allToAll(),
                     NativeOperations::fromOperations({
                         valid(OperationCapability::create("u", 1, 3)),
                         valid(OperationCapability::create("gphase", 0, 1)),
                         valid(OperationCapability::create("rxx", 2, 1)),
                         valid(OperationCapability::create("swap", 2, 0)),
                     })));
  auto moduleOp = build([](QCOProgramBuilder& builder) {
    auto a = builder.staticQubit(0);
    auto b = builder.staticQubit(1);
    for (size_t i = 0; i < 2; ++i) {
      std::tie(a, b) = builder.rxx(std::numbers::pi / 2, a, b);
    }
    std::tie(a, b) = builder.swap(a, b);
    return llvm::SmallVector<Value>{};
  });
  const auto before = printModule(*moduleOp);
  mlir::qco::NativeCostTracker costs(target, 2023);
  mlir::qco::NativeCostAnalysis analysis(2023);
  const auto standalone =
      analysis.swapCost(target, std::array<Target::SiteId, 2>{0, 1});
  ASSERT_EQ(standalone, 1U);
  for (const auto direction : {
           mlir::qco::WireDirection::Forward,
           mlir::qco::WireDirection::Backward,
       }) {
    costs.reset(direction);
    for (auto gate : mainFunction(*moduleOp).getOps<RXXOp>()) {
      costs.append(gate, std::array<size_t, 2>{0, 1});
    }
    auto prefix = costs;
    ASSERT_TRUE(prefix.score());
    EXPECT_EQ(prefix.score()->first, 0U);
    // The local run costs zero, but extending it retains three gates.
    EXPECT_EQ(costs.swapCostAdjustment(0, 1, *standalone), 2);
    EXPECT_EQ(costs.swapCostAdjustment(0, 1, *standalone), 2);
    costs.appendSwap(0, 1);
    ASSERT_TRUE(costs.score());
    EXPECT_EQ(costs.score()->first, 3U);
  }
  EXPECT_EQ(printModule(*moduleOp), before);
  ASSERT_TRUE(succeeded(runTargetPass(
      *moduleOp, target, mlir::qco::createTargetNativeSynthesis())));
  size_t emitted = 0;
  moduleOp->walk([&](mlir::qco::UnitaryOpInterface gate) {
    emitted += static_cast<size_t>(gate.isTwoQubit());
  });
  EXPECT_EQ(costs.score()->first, emitted);
}

TEST_F(TargetSynthesisTest, ColdCostBarrierJoinsQubitDependencies) {
  const auto target = makeUCxTarget(std::vector{
      valid(Site::create(0)),
      valid(Site::create(1)),
      valid(Site::create(2)),
      valid(Site::create(3)),
  });
  auto moduleOp = build([](QCOProgramBuilder& builder) {
    static_cast<void>(builder.barrier({
        builder.staticQubit(0),
        builder.staticQubit(1),
        builder.staticQubit(2),
        builder.staticQubit(3),
    }));
    return llvm::SmallVector<Value>{};
  });
  mlir::qco::NativeCostTracker costs(target, 2023);
  costs.appendSwap(0, 1);
  auto barrier =
      *mainFunction(*moduleOp).getOps<mlir::qco::BarrierOp>().begin();
  costs.append(barrier.getOperation(), std::array<size_t, 4>{0, 1, 2, 3});
  costs.appendSwap(2, 3);
  EXPECT_EQ(costs.score(), (std::pair<size_t, size_t>{6, 6}));
}

TEST_F(TargetSynthesisTest, NativeSynthesisUsesBlockCostInTargetBasis) {
  for (const auto* basis : {"cz", "sqrt_iswap", "rzz"}) {
    const bool nativeSwap = llvm::StringRef(basis) == "rzz";
    std::vector operations{
        valid(OperationCapability::create("u", 1, 3)),
        valid(OperationCapability::create("gphase", 0, 1)),
        valid(OperationCapability::create(basis, 2, nativeSwap ? 1 : 0)),
    };
    if (nativeSwap) {
      operations.push_back(valid(OperationCapability::create("swap", 2, 0)));
    }
    const auto target =
        valid(Target::create(2, Connectivity::allToAll(),
                             NativeOperations::fromOperations(operations)));
    for (const bool swap : {false, true}) {
      SCOPED_TRACE(testing::Message() << basis << ", swap=" << swap);
      const auto circuit = [&](QCOProgramBuilder& builder) {
        auto a = builder.staticQubit(0);
        auto b = builder.staticQubit(1);
        if (swap) {
          std::tie(a, b) = builder.swap(a, b);
          std::tie(a, b) = builder.rzz(0.3, a, b);
        } else {
          std::tie(a, b) = builder.rzz(0.3, a, b);
          std::tie(a, b) = builder.rxx(0.4, a, b);
        }
        return llvm::SmallVector<Value>{};
      };
      auto expected = build(circuit);
      auto synthesized = build(circuit);
      ASSERT_TRUE(mlir::succeeded(runTargetPass(
          *synthesized, target, mlir::qco::createTargetNativeSynthesis())));
      ASSERT_TRUE(mlir::succeeded(runTargetPass(
          *synthesized, target, mlir::qco::createVerifyTargetConformance())));
      size_t entanglers = 0;
      synthesized->walk([&](mlir::qco::UnitaryOpInterface op) {
        entanglers += op.isTwoQubit();
      });
      EXPECT_EQ(entanglers, swap && !nativeSwap ? 3U : 2U);
      EXPECT_EQ(countOps<SWAPOp>(*synthesized), swap && nativeSwap ? 1U : 0U);
      expectEquivalent(expected, synthesized);
    }
  }
}

TEST_F(TargetSynthesisTest, PrePlacementFusionRequiresSmallerNativeCircuit) {
  for (const bool nativeSwap : {false, true}) {
    const auto target = valid(
        Target::create(2, Connectivity::allToAll(),
                       NativeOperations::fromOperations({
                           valid(OperationCapability::create("u", 1, 3)),
                           valid(OperationCapability::create("cz", 2, 0)),
                           valid(OperationCapability::create("gphase", 0, 1)),
                           valid(OperationCapability::create(
                               nativeSwap ? "swap" : "cx", 2, 0)),
                           valid(OperationCapability::create("rzz", 2, 1)),
                       })));
    auto original = build([&](QCOProgramBuilder& builder) {
      auto [a, b] =
          builder.swap(builder.staticQubit(0), builder.staticQubit(1));
      std::tie(a, b) = nativeSwap ? builder.rzz(0.3, a, b) : builder.cx(a, b);
      return llvm::SmallVector<Value>{};
    });
    ASSERT_TRUE(original);
    for (const bool useEnvironment : {false, true}) {
      SCOPED_TRACE(useEnvironment);
      OwningOpRef<ModuleOp> moduleOp = original->clone();
      if (useEnvironment) {
        attachTestEnvironment(*moduleOp, target);
      }
      const auto before = printModule(*moduleOp);
      ASSERT_TRUE(mlir::succeeded(runPass(
          *moduleOp,
          useEnvironment
              ? mlir::qco::createFuseTwoQubitGates(
                    mlir::qco::FuseTwoQubitGatesOptions{.useTarget = true})
              : mlir::qco::createFuseTwoQubitGates(target))));
      // Two native gates stay native; a SWAP plus CX also stays compact until
      // placement, even though their individual native lowering costs more.
      EXPECT_EQ(printModule(*moduleOp), before);
    }
  }
}

TEST_F(TargetSynthesisTest, TwoQubitGateFusionPreservesUnevenWireRuns) {
  const auto uneven = [](QCOProgramBuilder& builder) {
    auto q0Input = builder.staticQubit(0);
    auto q1Input = builder.staticQubit(1);
    auto [q0, q1] = builder.cx(q0Input, q1Input);
    q0 = builder.rz(0.1, q0);
    q0 = builder.rz(0.2, q0);
    q0 = builder.rz(0.3, q0);
    q1 = builder.inv(q1, [&](Value qubit) {
      qubit = builder.h(qubit);
      qubit = builder.s(qubit);
      return builder.h(qubit);
    });
    std::tie(q0, q1) = builder.cx(q0, q1);
    q0 = builder.h(q0);
    q1 = builder.ry(0.4, q1);
    q1 = builder.rz(0.5, q1);
    std::tie(q0, q1) = builder.cx(q0, q1);
    return llvm::SmallVector<Value>{};
  };
  auto expected = build(uneven);
  auto optimized = build(uneven);
  ASSERT_TRUE(mlir::succeeded(mlir::verify(*optimized)));
  ASSERT_TRUE(mlir::succeeded(mlir::qco::verifyLinearity(*optimized)));

  ASSERT_TRUE(mlir::succeeded(
      runPass(*optimized, mlir::qco::createFuseTwoQubitGates())));
  ASSERT_TRUE(mlir::succeeded(mlir::verify(*optimized)));
  ASSERT_TRUE(mlir::succeeded(mlir::qco::verifyLinearity(*optimized)));
  // The first two CX gates commute with their intervening local gates and
  // cancel. Check that the run was rewritten, not merely left unchanged.
  EXPECT_EQ(countOps<CtrlOp>(*optimized), 1U);
  expectEquivalent(expected, optimized);
}

TEST_F(TargetSynthesisTest,
       TwoQubitSynthesisHandlesNumericalFailureWithoutRewriting) {
  for (const bool required : {false, true}) {
    SCOPED_TRACE(required ? "native synthesis" : "optional fusion");
    auto moduleOp = build([&](QCOProgramBuilder& builder) {
      auto q0 = builder.staticQubit(0);
      auto q1 = builder.staticQubit(1);
      auto matrix = mlir::qco::Matrix4x4::identity();
      matrix(0, 3) = 4e-11;
      auto outputs = builder.unitary(ValueRange{q0, q1},
                                     denseMatrix(builder, 4, matrix.data));
      if (!required) {
        // Optional fusion needs at least two operations in the run.
        static_cast<void>(builder.h(outputs[0]));
      } else {
        // Failed block synthesis must fall back to the individual diagnostic.
        static_cast<void>(builder.cx(outputs[0], outputs[1]));
      }
      return llvm::SmallVector<Value>{};
    });
    ASSERT_TRUE(mlir::succeeded(mlir::verify(*moduleOp)));
    ASSERT_TRUE(mlir::succeeded(mlir::qco::verifyLinearity(*moduleOp)));
    if (required) {
      attachTestEnvironment(*moduleOp, makeUCxTarget());
    }
    const auto before = printModule(*moduleOp);

    const auto shared = mlir::qco::NativeCostTable::precompute(*moduleOp, 2023);
    mlir::qco::NativeCostAnalysis analysis(2023, shared.get());
    auto gate = *mainFunction(*moduleOp)
                     .getOps<mlir::qco::UnitaryOpInterface>()
                     .begin();
    EXPECT_FALSE(analysis.operationCost(gate, makeUCxTarget(),
                                        std::array<Target::SiteId, 2>{0, 1}));

    if (required) {
      const auto diagnostics =
          expectFailure(*moduleOp, mlir::qco::createTargetNativeSynthesis());
      EXPECT_NE(diagnostics.find("unitary matrix could not be numerically "
                                 "decomposed"),
                std::string::npos);
    } else {
      ASSERT_TRUE(mlir::succeeded(
          runPass(*moduleOp, mlir::qco::createFuseTwoQubitGates())));
    }
    EXPECT_EQ(printModule(*moduleOp), before);
    EXPECT_TRUE(mlir::succeeded(mlir::verify(*moduleOp)));
    EXPECT_TRUE(mlir::succeeded(mlir::qco::verifyLinearity(*moduleOp)));
  }
}

TEST_F(TargetSynthesisTest, TwoQubitGateFusionExposesEarlierRunContinuations) {
  const auto target = valid(
      Target::create(3, Connectivity::allToAll(),
                     NativeOperations::fromOperations({
                         valid(OperationCapability::create("u", 1, 3)),
                         valid(OperationCapability::create("cz", 2, 0)),
                         valid(OperationCapability::create("gphase", 0, 1)),
                     })));
  for (const bool native : {false, true}) {
    for (const bool localGate : {false, true}) {
      SCOPED_TRACE(native);
      SCOPED_TRACE(localGate);
      const auto adjacentRuns = [&](QCOProgramBuilder& builder) {
        auto q0 = builder.staticQubit(0);
        auto q1 = builder.staticQubit(1);
        auto q2 = builder.staticQubit(2);
        std::tie(q0, q1) = builder.cx(q0, q1);
        std::tie(q0, q2) = builder.cx(q0, q2);
        if (localGate) {
          q0 = builder.x(q0);
        }
        std::tie(q0, q2) = builder.cx(q0, q2);
        std::tie(q0, q1) = builder.cx(q0, q1);
        return llvm::SmallVector<Value>{};
      };
      auto expected = build(adjacentRuns);
      auto optimized = build(adjacentRuns);

      if (native) {
        ASSERT_TRUE(mlir::succeeded(runTargetPass(
            *optimized, target, mlir::qco::createTargetNativeSynthesis())));
        ASSERT_TRUE(mlir::succeeded(runTargetPass(
            *optimized, target, mlir::qco::createVerifyTargetConformance())));
      } else {
        ASSERT_TRUE(mlir::succeeded(
            runPass(*optimized, mlir::qco::createFuseTwoQubitGates())));
      }
      EXPECT_EQ(countOps<CtrlOp>(*optimized), 0U);
      expectEquivalent(expected, optimized);
    }
  }
}

TEST_F(TargetSynthesisTest, TwoQubitGateFusionEmitsSymmetricEntangler) {
  const auto reducible = [](QCOProgramBuilder& builder) {
    const auto q0Input = builder.staticQubit(0);
    const auto q1Input = builder.staticQubit(1);
    auto [q0, q1] = builder.cx(q0Input, q1Input);
    std::tie(q1, q0) = builder.cx(q1, q0);
    std::tie(q1, q0) = builder.cx(q1, q0);
    return llvm::SmallVector<Value>{};
  };
  auto expected = build(reducible);
  auto optimized = build(reducible);

  ASSERT_TRUE(mlir::succeeded(
      runPass(*optimized, mlir::qco::createFuseTwoQubitGates())));
  EXPECT_EQ(countOps<CtrlOp>(*optimized), 1U);
  EXPECT_EQ(countOps<ZOp>(*optimized), 1U);
  EXPECT_EQ(countOps<XOp>(*optimized), 0U);
  expectEquivalent(expected, optimized);
}

TEST_F(TargetSynthesisTest, TwoQubitGateFusionLeavesIndividualOpsAlone) {
  auto module = build([](QCOProgramBuilder& builder) {
    const auto q0Input = builder.staticQubit(0);
    const auto q1Input = builder.staticQubit(1);
    [[maybe_unused]] auto [q0, q1] = builder.swap(q0Input, q1Input);
    return llvm::SmallVector<Value>{};
  });
  const auto before = printModule(*module);
  ASSERT_TRUE(
      mlir::succeeded(runPass(*module, mlir::qco::createFuseTwoQubitGates())));
  EXPECT_EQ(countOps<SWAPOp>(*module), 1U);
  EXPECT_EQ(countOps<CtrlOp>(*module), 0U);
  EXPECT_EQ(printModule(*module), before);
}

TEST_F(TargetSynthesisTest,
       TwoQubitGateFusionLeavesRuntimeParameterizedRunsAlone) {
  auto module = mlir::parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @main(%theta: f64) -> (!qco.qubit, !qco.qubit) {
        %q0 = qco.static 0 : !qco.qubit
        %q1 = qco.static 1 : !qco.qubit
        %q2, %q3 = qco.rxx(%theta) %q0, %q1 : !qco.qubit, !qco.qubit
        %q4, %q5 = qco.rxx(%theta) %q2, %q3 : !qco.qubit, !qco.qubit
        return %q4, %q5 : !qco.qubit, !qco.qubit
      }
    }
  )mlir",
                                                  context.get());
  ASSERT_TRUE(module);
  const auto before = printModule(*module);
  ASSERT_TRUE(
      mlir::succeeded(runPass(*module, mlir::qco::createFuseTwoQubitGates())));
  EXPECT_EQ(countOps<RXXOp>(*module), 2U);
  EXPECT_EQ(printModule(*module), before);
}

TEST_F(TargetSynthesisTest, SqrtISwapSynthesisIsMinimalAndConforms) {
  const auto target = valid(
      Target::create(2, Connectivity::allToAll(),
                     NativeOperations::fromOperations({
                         valid(OperationCapability::create("u", 1, 3)),
                         valid(OperationCapability::create("gphase", 0, 1)),
                         valid(OperationCapability::create("sqrt_iswap", 2, 0)),
                     })));
  for (int gate = 0; gate < 4; ++gate) {
    const auto circuit = [gate](QCOProgramBuilder& builder) {
      auto q0 = builder.staticQubit(0);
      auto q1 = builder.staticQubit(1);
      if (gate == 0) {
        std::tie(q0, q1) = builder.cx(q0, q1);
      }
      if (gate == 1) {
        std::tie(q0, q1) = builder.swap(q0, q1);
      }
      if (gate == 2) {
        std::tie(q0, q1) = builder.iswap(q0, q1);
      }
      if (gate == 3) {
        std::tie(q0, q1) =
            builder.xx_plus_yy(-std::numbers::pi / 2., 0., q0, q1);
      }
      return llvm::SmallVector<Value>{};
    };
    auto expected = build(circuit);
    auto synthesized = build(circuit);
    ASSERT_TRUE(mlir::succeeded(mlir::verify(*synthesized)));
    ASSERT_TRUE(mlir::succeeded(runTargetPass(
        *synthesized, target, mlir::qco::createTargetNativeSynthesis())));
    EXPECT_EQ(countOps<mlir::qco::XXPlusYYOp>(*synthesized), gate == 3   ? 1U
                                                             : gate == 1 ? 3U
                                                                         : 2U);
    ASSERT_TRUE(mlir::succeeded(runTargetPass(
        *synthesized, target, mlir::qco::createVerifyTargetConformance())));
    ASSERT_TRUE(mlir::succeeded(mlir::verify(*synthesized)));
    expectEquivalent(expected, synthesized);
  }
}

TEST_F(TargetSynthesisTest,
       RepeatedTwoQubitMatricesPreserveWiresDirectionAndPhase) {
  const auto circuit = [](QCOProgramBuilder& builder) {
    std::array qubits{
        builder.staticQubit(0),
        builder.staticQubit(1),
        builder.staticQubit(2),
    };
    mlir::qco::Matrix4x4 cx;
    cx.data = CX_MATRIX;
    auto phasedCx = cx;
    for (auto& value : phasedCx.data) {
      value *= std::polar(1., 0.37);
    }
    auto cz = mlir::qco::Matrix4x4::identity();
    cz(3, 3) = -1.;
    const auto apply = [&](const mlir::qco::Matrix4x4& matrix, size_t first,
                           size_t second) {
      auto outputs = builder.unitary(ValueRange{qubits[first], qubits[second]},
                                     denseMatrix(builder, 4, matrix.data));
      qubits[first] = outputs[0];
      qubits[second] = outputs[1];
    };

    apply(cx, 0, 1);
    qubits[2] = builder.h(qubits[2]);
    apply(cx, 0, 2);
    qubits[0] = builder.ry(0.43, qubits[0]);
    apply(cx, 1, 0);
    apply(cx.reorderForQubits(1, 0), 2, 0);
    apply(phasedCx, 0, 1);
    qubits[2] = builder.h(qubits[2]);
    apply(phasedCx, 0, 2);
    apply(cx, 0, 1);
    apply(cz, 0, 2);
    apply(cx, 0, 1);
    for (auto qubit : qubits) {
      builder.sink(qubit);
    }
    return llvm::SmallVector<Value>{};
  };

  for (const bool useRxx : {false, true}) {
    SCOPED_TRACE(useRxx ? "R/RXX" : "U/sqrtISWAP");
    const auto target = valid(
        Target::create(3, Connectivity::allToAll(),
                       NativeOperations::fromOperations({
                           valid(OperationCapability::create(
                               useRxx ? "r" : "u", 1, useRxx ? 2 : 3)),
                           valid(OperationCapability::create(
                               useRxx ? "rxx" : "sqrt_iswap", 2, useRxx ? 1 : 0,
                               {
                                   valid(SiteTuple::create({0, 1})),
                                   valid(SiteTuple::create({0, 2})),
                                   valid(SiteTuple::create({1, 2})),
                               })),
                           valid(OperationCapability::create("gphase", 0, 1)),
                       })));
    auto expected = build(circuit);
    auto synthesized = build(circuit);
    ASSERT_TRUE(mlir::succeeded(mlir::verify(*synthesized)));
    ASSERT_TRUE(mlir::succeeded(mlir::qco::verifyLinearity(*synthesized)));
    ASSERT_TRUE(mlir::succeeded(runTargetPass(
        *synthesized, target, mlir::qco::createTargetNativeSynthesis())));
    EXPECT_EQ(countOps<UnitaryOp>(*synthesized), 0U);
    EXPECT_EQ(countStaticQubits(mainFunction(*synthesized)), 3U);
    EXPECT_GT(useRxx ? countOps<RXXOp>(*synthesized)
                     : countOps<mlir::qco::XXPlusYYOp>(*synthesized),
              0U);
    ASSERT_TRUE(mlir::succeeded(runTargetPass(
        *synthesized, target, mlir::qco::createVerifyTargetConformance())));
    ASSERT_TRUE(mlir::succeeded(mlir::verify(*synthesized)));
    ASSERT_TRUE(mlir::succeeded(mlir::qco::verifyLinearity(*synthesized)));
    // Compare the full circuit at DD precision; synthesis and DD rounding
    // accumulate across the repeated decompositions. Keep global phase.
    ::mqt::test::expectFullUnitaryEqual(*expected, *synthesized, 3);
  }
}

TEST_F(TargetSynthesisTest, OverlappingControlledPhasesReachNativeBasis) {
  auto moduleOp = build([](QCOProgramBuilder& builder) {
    std::array qubits{
        builder.staticQubit(0),
        builder.staticQubit(1),
        builder.staticQubit(2),
        builder.staticQubit(3),
    };
    std::tie(qubits[0], qubits[2]) =
        builder.cp(std::numbers::pi, qubits[0], qubits[2]);
    std::tie(qubits[2], qubits[3]) =
        builder.cp(-std::numbers::pi / 2., qubits[2], qubits[3]);
    auto [measured, firstBit] = builder.measure(qubits[0]);
    builder.sink(measured);
    std::tie(qubits[2], qubits[3]) = builder.swap(qubits[2], qubits[3]);
    std::tie(qubits[2], qubits[1]) =
        builder.cp(-std::numbers::pi / 2., qubits[2], qubits[1]);
    std::tie(qubits[1], qubits[2]) = builder.swap(qubits[1], qubits[2]);
    std::tie(qubits[3], qubits[2]) =
        builder.cp(-std::numbers::pi / 4., qubits[3], qubits[2]);
    llvm::SmallVector<Value> bits{firstBit};
    for (auto qubit : llvm::ArrayRef(qubits).drop_front()) {
      auto [output, bit] = builder.measure(qubit);
      builder.sink(output);
      bits.push_back(bit);
    }
    return bits;
  });
  const auto target = valid(
      Target::create(4, Connectivity::allToAll(),
                     NativeOperations::fromOperations({
                         valid(OperationCapability::create("r", 1, 2)),
                         valid(OperationCapability::create("cz", 2, 0)),
                         valid(OperationCapability::create("measure", 1, 0)),
                     })));
  attachTestEnvironment(*moduleOp, target);
  mlir::PassManager manager(context.get());
  mlir::qco::populateTargetNativeSynthesisPipeline(manager);
  ASSERT_TRUE(mlir::succeeded(manager.run(*moduleOp)));
  ASSERT_TRUE(mlir::succeeded(mlir::verify(*moduleOp)));
  ASSERT_TRUE(mlir::succeeded(mlir::qco::verifyLinearity(*moduleOp)));
}

TEST_F(TargetSynthesisTest, NativeSynthesisSharesRepeatedParameterConstants) {
  const auto hadamards = [](QCOProgramBuilder& builder) {
    for (int64_t wire = 0; wire < 2; ++wire) {
      auto qubit = builder.staticQubit(wire);
      builder.sink(builder.h(qubit));
    }
    return llvm::SmallVector<Value>{};
  };
  auto expected = build(hadamards);
  auto synthesized = build(hadamards);
  const auto target = makeUCxTarget();
  ASSERT_TRUE(mlir::succeeded(mlir::verify(*synthesized)));
  ASSERT_TRUE(mlir::succeeded(mlir::qco::verifyLinearity(*synthesized)));
  ASSERT_TRUE(mlir::succeeded(runTargetPass(
      *synthesized, target, mlir::qco::createTargetNativeSynthesis())));

  auto gates = llvm::to_vector(mainFunction(*synthesized).getOps<UOp>());
  ASSERT_EQ(gates.size(), 2U);
  // Standalone synthesis must avoid duplicate constants without a CSE pass.
  for (auto [first, second] :
       llvm::zip_equal(gates[0].getParameters(), gates[1].getParameters())) {
    ASSERT_TRUE(first.getDefiningOp<mlir::arith::ConstantOp>());
    EXPECT_EQ(first, second);
  }
  ASSERT_TRUE(mlir::succeeded(runTargetPass(
      *synthesized, target, mlir::qco::createVerifyTargetConformance())));
  ASSERT_TRUE(mlir::succeeded(mlir::verify(*synthesized)));
  ASSERT_TRUE(mlir::succeeded(mlir::qco::verifyLinearity(*synthesized)));
  expectEquivalent(expected, synthesized);
}

TEST_F(TargetSynthesisTest, SqrtISwapCapabilityRequiresFixedParameters) {
  const auto target = valid(Target::create(
      2, Connectivity::allToAll(),
      NativeOperations::fromOperations(
          {valid(OperationCapability::create("sqrt_iswap", 2, 0))})));
  auto program = build([](QCOProgramBuilder& builder) {
    auto [q0, q1] = builder.xx_plus_yy(.2, 0., builder.staticQubit(0),
                                       builder.staticQubit(1));
    std::tie(q0, q1) = builder.xx_plus_yy(-std::numbers::pi / 2., .1, q0, q1);
    return llvm::SmallVector<Value>{};
  });
  program->walk([&](mlir::qco::XXPlusYYOp op) {
    EXPECT_FALSE(target.supports(op.getOperation()));
  });
}

TEST_F(TargetSynthesisTest, SqrtISwapCapabilityHonorsPlacement) {
  const auto target = valid(Target::create(
      2, Connectivity::allToAll(),
      NativeOperations::fromOperations({
          valid(OperationCapability::create(
              "sqrt_iswap", 2, 0, {valid(Target::SiteTuple::create({0, 1}))})),
      })));
  auto program = build([](QCOProgramBuilder& builder) {
    [[maybe_unused]] auto [q0, q1] =
        builder.xx_plus_yy(-std::numbers::pi / 2., 0., builder.staticQubit(0),
                           builder.staticQubit(1));
    return llvm::SmallVector<Value>{};
  });
  ASSERT_TRUE(program);
  program->walk([&](mlir::qco::XXPlusYYOp op) {
    EXPECT_TRUE(target.supports(op.getOperation(), {0, 1}));
    EXPECT_FALSE(target.supports(op.getOperation(), {1, 0}));
  });
}

TEST_F(TargetSynthesisTest,
       ReversesNativePhaseAndExchangeWithoutSynthesisBasis) {
  const auto forward = valid(SiteTuple::create({0, 1}));
  const auto target = valid(Target::create(
      2, Connectivity::allToAll(),
      NativeOperations::fromOperations({
          valid(OperationCapability::create("sqrt_iswap", 2, 0, {forward})),
          valid(OperationCapability::create("cp", 2, 1, {forward}, std::nullopt,
                                            std::nullopt,
                                            {-std::numbers::pi / 2.})),
      })));
  ASSERT_FALSE(target.synthesisBasis());
  const auto circuit = [](QCOProgramBuilder& builder) {
    auto theta = mlir::arith::NegFOp::create(
        builder, builder.getLoc(),
        builder.floatConstant(std::numbers::pi / 2.));
    auto [a, b] = builder.xx_plus_yy(
        theta.getResult(), 0., builder.staticQubit(1), builder.staticQubit(0));
    std::tie(a, b) = builder.cp(theta.getResult(), a, b);
    return llvm::SmallVector<Value>{};
  };
  auto expected = build(circuit);
  auto synthesized = build(circuit);
  ASSERT_TRUE(mlir::succeeded(mlir::verify(*synthesized)));
  ASSERT_TRUE(mlir::succeeded(runTargetPass(
      *synthesized, target, mlir::qco::createTargetNativeSynthesis())));
  EXPECT_EQ(countOps<mlir::qco::XXPlusYYOp>(*synthesized), 1U);
  ASSERT_TRUE(mlir::succeeded(runTargetPass(
      *synthesized, target, mlir::qco::createVerifyTargetConformance())));
  ASSERT_TRUE(mlir::succeeded(mlir::verify(*synthesized)));
  expectEquivalent(expected, synthesized);
}

TEST_F(TargetSynthesisTest, TargetNativeSynthesisRemovesOrdinarySwap) {
  const auto swap = [](QCOProgramBuilder& builder) {
    const auto q0Input = builder.staticQubit(0);
    const auto q1Input = builder.staticQubit(1);
    [[maybe_unused]] auto [q0, q1] = builder.swap(q0Input, q1Input);
    return llvm::SmallVector<Value>{};
  };
  auto expected = build(swap);
  auto synthesized = build(swap);
  const auto target = makeUCxTarget();

  ASSERT_TRUE(mlir::succeeded(runTargetPass(
      *synthesized, target, mlir::qco::createTargetNativeSynthesis())));
  EXPECT_EQ(countOps<SWAPOp>(*synthesized), 0U);
  EXPECT_GT(countOps<CtrlOp>(*synthesized), 0U);
  ASSERT_TRUE(mlir::succeeded(runTargetPass(
      *synthesized, target, mlir::qco::createVerifyTargetConformance())));
  ASSERT_TRUE(mlir::succeeded(mlir::verify(*synthesized)));
  expectEquivalent(expected, synthesized);
}

TEST_F(TargetSynthesisTest,
       TargetNativeSynthesisKeepsSupportedEntanglerDirection) {
  auto module = build([](QCOProgramBuilder& builder) {
    auto q0 = builder.staticQubit(0);
    auto q1 = builder.staticQubit(1);
    std::tie(q1, q0) = builder.cx(q1, q0);
    return llvm::SmallVector<Value>{};
  });
  const auto target = makeOneWayUCxTarget();
  attachTestEnvironment(*module, target);
  const auto before = printModule(*module);

  ASSERT_TRUE(mlir::succeeded(runTargetPass(
      *module, target, mlir::qco::createTargetNativeSynthesis())));
  EXPECT_EQ(printModule(*module), before);
  ASSERT_TRUE(mlir::succeeded(runTargetPass(
      *module, target, mlir::qco::createVerifyTargetConformance())));
}

TEST_F(TargetSynthesisTest,
       TargetNativeSynthesisReversesEntanglerWithoutChangingSemantics) {
  const auto circuit = [](QCOProgramBuilder& builder) {
    auto q0 = builder.staticQubit(0);
    auto q1 = builder.staticQubit(1);
    q0 = builder.h(q0);
    std::tie(q0, q1) = builder.cx(q0, q1);
    q1 = builder.h(q1);
    return llvm::SmallVector<Value>{};
  };
  auto expected = build(circuit);
  auto synthesized = build(circuit);
  const auto before = printModule(*synthesized);
  const auto target = makeOneWayUCxTarget();

  ASSERT_TRUE(mlir::succeeded(runTargetPass(
      *synthesized, target, mlir::qco::createTargetNativeSynthesis())));
  EXPECT_NE(printModule(*synthesized), before);
  ASSERT_TRUE(mlir::succeeded(runTargetPass(
      *synthesized, target, mlir::qco::createVerifyTargetConformance())));
  ASSERT_TRUE(mlir::succeeded(mlir::verify(*synthesized)));
  expectEquivalent(expected, synthesized);
}

TEST_F(TargetSynthesisTest, MappingLeavesDirectionRepairToSynthesis) {
  auto moduleOp = build([](QCOProgramBuilder& builder) {
    const auto q0Input = builder.allocQubit();
    const auto q1Input = builder.allocQubit();
    auto [q0, q1] = builder.cx(q0Input, q1Input);
    std::tie(q1, q0) = builder.cx(q1, q0);
    return llvm::SmallVector<Value>{};
  });
  const auto target =
      makeOneWayUCxTarget(Connectivity::fromCouplings({{0, 1}}));
  ASSERT_TRUE(mlir::succeeded(
      runTargetPass(*moduleOp, target,
                    mlir::qco::createMappingPass(mlir::qco::MappingPassOptions{
                        .niterations = 1, .ntrials = 1, .seed = 42}))));
  EXPECT_EQ(countOps<SWAPOp>(*moduleOp), 0U);
  auto expected = mlir::OwningOpRef<ModuleOp>(moduleOp->clone());
  ASSERT_TRUE(mlir::succeeded(runTargetPass(
      *moduleOp, target, mlir::qco::createTargetNativeSynthesis())));
  EXPECT_EQ(countOps<CtrlOp>(*moduleOp), 2U);
  ASSERT_TRUE(mlir::succeeded(runTargetPass(
      *moduleOp, target, mlir::qco::createVerifyTargetConformance())));
  expectEquivalent(expected, moduleOp);
}

TEST_F(TargetSynthesisTest, RejectsUnknownSitesWithoutWideningNativeSupport) {
  auto moduleOp = mlir::parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @main() {
        %q0 = qco.static 0 : !qco.qubit
        %q1 = qco.static 1 : !qco.qubit
        %r = scf.execute_region -> !qco.qubit {
          scf.yield %q0 : !qco.qubit
        }
        %c, %t = qco.ctrl(%r) targets(%a = %q1) {
          %x = qco.x %a : !qco.qubit
          qco.yield %x : !qco.qubit
        } : ({!qco.qubit}, {!qco.qubit})
        qco.sink %c : !qco.qubit
        qco.sink %t : !qco.qubit
        return
      }
    }
  )mlir",
                                                    context.get());
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(mlir::succeeded(mlir::verify(*moduleOp)));
  ASSERT_TRUE(mlir::succeeded(mlir::qco::verifyLinearity(*moduleOp)));
  const auto target = makeOneWayUCxTarget();
  for (auto pass : {false, true}) {
    const auto diagnostics =
        expectTargetFailure(*moduleOp, target,
                            pass ? mlir::qco::createTargetNativeSynthesis()
                                 : mlir::qco::createVerifyTargetConformance());
    EXPECT_NE(diagnostics.find("static sites"), std::string::npos);
  }
}

TEST_F(TargetSynthesisTest, ConformanceRejectsUnsupportedEntanglerDirection) {
  auto module = build([](QCOProgramBuilder& builder) {
    const auto q0Input = builder.staticQubit(0);
    const auto q1Input = builder.staticQubit(1);
    [[maybe_unused]] const auto [q0, q1] = builder.cx(q0Input, q1Input);
    return llvm::SmallVector<Value>{};
  });
  const auto target = makeOneWayUCxTarget();
  const auto diagnostics = expectTargetFailure(
      *module, target, mlir::qco::createVerifyTargetConformance());
  EXPECT_NE(diagnostics.find("target does not support operation 'qco.ctrl'"),
            std::string::npos)
      << diagnostics;
}

TEST_F(TargetSynthesisTest,
       TargetNativeSynthesisTracksSitesThroughStructuredControlFlow) {
  auto module = build([](QCOProgramBuilder& builder) {
    const auto q0 = builder.staticQubit(0);
    const auto q1 = builder.staticQubit(1);
    const auto outputs =
        builder.qcoIf(true, ValueRange{q0, q1}, [&](ValueRange arguments) {
          const auto [first, second] = builder.cx(arguments[0], arguments[1]);
          return mlir::SmallVector<Value>{first, second};
        });
    for (Value output : outputs) {
      builder.sink(output);
    }
    return llvm::SmallVector<Value>{};
  });
  const auto target = makeOneWayUCxTarget();

  ASSERT_TRUE(mlir::succeeded(runTargetPass(
      *module, target, mlir::qco::createTargetNativeSynthesis())));
  ASSERT_TRUE(mlir::succeeded(runTargetPass(
      *module, target, mlir::qco::createVerifyTargetConformance())));
  ASSERT_TRUE(mlir::succeeded(mlir::verify(*module)));
}

TEST_F(TargetSynthesisTest,
       TargetNativeSynthesisTracksSitesThroughAllStructuredOperations) {
  auto module = mlir::parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @main() {
        %c0 = arith.constant 0 : index
        %c1 = arith.constant 1 : index
        %false = arith.constant false
        %q0 = qco.static 0 : !qco.qubit
        %q1 = qco.static 1 : !qco.qubit
        %f0, %f1 = scf.for %i = %c0 to %c1 step %c1
            iter_args(%a = %q0, %b = %q1)
            -> (!qco.qubit, !qco.qubit) {
          %h0 = qco.h %a : !qco.qubit
          %h1 = qco.h %b : !qco.qubit
          scf.yield %h0, %h1 : !qco.qubit, !qco.qubit
        }
        %w0, %w1 = scf.while (%a = %f0, %b = %f1)
            : (!qco.qubit, !qco.qubit) -> (!qco.qubit, !qco.qubit) {
          %h0 = qco.h %a : !qco.qubit
          %h1 = qco.h %b : !qco.qubit
          scf.condition(%false) %h0, %h1 : !qco.qubit, !qco.qubit
        } do {
        ^bb0(%a: !qco.qubit, %b: !qco.qubit):
          %h0 = qco.h %a : !qco.qubit
          %h1 = qco.h %b : !qco.qubit
          scf.yield %h0, %h1 : !qco.qubit, !qco.qubit
        }
        %i0, %i1 = qco.index_switch %c0 -> (!qco.qubit, !qco.qubit)
        case 0 args(%a = %w0, %b = %w1) {
          %h0 = qco.h %a : !qco.qubit
          %h1 = qco.h %b : !qco.qubit
          qco.yield %h0, %h1 : !qco.qubit, !qco.qubit
        }
        default args(%a = %w0, %b = %w1) {
          qco.yield %a, %b : !qco.qubit, !qco.qubit
        }
        qco.sink %i0 : !qco.qubit
        qco.sink %i1 : !qco.qubit
        return
      }
    }
  )mlir",
                                                  context.get());
  ASSERT_TRUE(module);
  const auto target = makeOneWayUCxTarget();

  ASSERT_TRUE(mlir::succeeded(runTargetPass(
      *module, target, mlir::qco::createTargetNativeSynthesis())));
  EXPECT_EQ(countOps<HOp>(*module), 0U);
  ASSERT_TRUE(mlir::succeeded(runTargetPass(
      *module, target, mlir::qco::createVerifyTargetConformance())));
  ASSERT_TRUE(mlir::succeeded(mlir::verify(*module)));
}

TEST_F(TargetSynthesisTest,
       TargetNativeSynthesisRejectsAmbiguousSingleQubitSite) {
  auto module = build([](QCOProgramBuilder& builder) {
    auto q0 = builder.staticQubit(0);
    auto q1 = builder.staticQubit(1);
    const auto outputs =
        builder.qcoIf(true, ValueRange{q0, q1}, [](ValueRange arguments) {
          return mlir::SmallVector<Value>{arguments[0], arguments[1]};
        });
    auto h = builder.h(outputs[0]);
    builder.sink(h);
    builder.sink(outputs[1]);
    return llvm::SmallVector<Value>{};
  });
  // Exercise synthesis diagnostics for non-positional input outside the
  // program builder's contract.
  auto branch = *mainFunction(*module).getOps<mlir::qco::IfOp>().begin();
  auto& region = branch.getElseRegion();
  auto args = region.getArguments();
  region.front().getTerminator()->setOperands({args[1], args[0]});
  const auto target = makeOneWayUCxTarget();

  const auto diagnostics = expectTargetFailure(
      *module, target, mlir::qco::createTargetNativeSynthesis());
  EXPECT_NE(diagnostics.find("consistent static sites"), std::string::npos);
}

TEST_F(TargetSynthesisTest, TargetNativeSynthesisRejectsAmbiguousBranchSites) {
  auto module = mlir::parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @main() {
        %true = arith.constant true
        %q0 = qco.static 0 : !qco.qubit
        %q1 = qco.static 1 : !qco.qubit
        %r0, %r1 = qco.if %true args(%a = %q0, %b = %q1)
            -> (!qco.qubit, !qco.qubit) {
          qco.yield %a, %b : !qco.qubit, !qco.qubit
        } else args(%a = %q0, %b = %q1) {
          qco.yield %b, %a : !qco.qubit, !qco.qubit
        }
        %c, %t = qco.ctrl(%r0) targets(%arg = %r1) {
          %x = qco.x %arg : !qco.qubit
          qco.yield %x : !qco.qubit
        } : ({!qco.qubit}, {!qco.qubit})
        qco.sink %c : !qco.qubit
        qco.sink %t : !qco.qubit
        return
      }
    }
  )mlir",
                                                  context.get());
  ASSERT_TRUE(module);

  const auto target = makeOneWayUCxTarget();
  const auto diagnostics = expectTargetFailure(
      *module, target, mlir::qco::createTargetNativeSynthesis());
  EXPECT_NE(diagnostics.find("consistent static sites"), std::string::npos)
      << diagnostics;
}

TEST_F(TargetSynthesisTest, RejectsLoopCarriedSitePermutations) {
  constexpr std::array loops{
      R"mlir(
        %r0, %r1 = scf.for %i = %c0 to %n step %c1
            iter_args(%a = %q0, %b = %q1) -> (!qco.qubit, !qco.qubit) {
          scf.yield %b, %a : !qco.qubit, !qco.qubit
        }
      )mlir",
      R"mlir(
        %r0, %r1 = scf.while (%a = %q0, %b = %q1)
            : (!qco.qubit, !qco.qubit) -> (!qco.qubit, !qco.qubit) {
          scf.condition(%continue) %a, %b : !qco.qubit, !qco.qubit
        } do {
        ^bb0(%a: !qco.qubit, %b: !qco.qubit):
          scf.yield %b, %a : !qco.qubit, !qco.qubit
        }
      )mlir",
  };
  for (const auto* loop : loops) {
    const std::string source = std::string{R"mlir(
      module {
        func.func @main(%n: index, %continue: i1) {
          %c0 = arith.constant 0 : index
          %c1 = arith.constant 1 : index
          %q0 = qco.static 0 : !qco.qubit
          %q1 = qco.static 1 : !qco.qubit
    )mlir"} + loop + R"mlir(
          qco.sink %r0 : !qco.qubit
          qco.sink %r1 : !qco.qubit
          return
        }
      }
    )mlir";
    auto moduleOp = mlir::parseSourceString<ModuleOp>(source, context.get());
    ASSERT_TRUE(moduleOp);
    ASSERT_TRUE(mlir::succeeded(mlir::verify(*moduleOp)));
    const auto target = makeOneWayUCxTarget();
    const auto diagnostics = expectTargetFailure(
        *moduleOp, target, mlir::qco::createTargetNativeSynthesis());
    EXPECT_NE(diagnostics.find("consistent static sites"), std::string::npos);
  }
}

TEST_F(TargetSynthesisTest, WhileResultsMayDifferFromLoopEntrySites) {
  auto moduleOp = mlir::parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @main(%continue: i1) {
        %q0 = qco.static 0 : !qco.qubit
        %q1 = qco.static 1 : !qco.qubit
        %r0, %r1 = scf.while (%a = %q0, %b = %q1)
            : (!qco.qubit, !qco.qubit) -> (!qco.qubit, !qco.qubit) {
          scf.condition(%continue) %b, %a : !qco.qubit, !qco.qubit
        } do {
        ^bb0(%a: !qco.qubit, %b: !qco.qubit):
          scf.yield %b, %a : !qco.qubit, !qco.qubit
        }
        %c, %t = qco.ctrl(%r0) targets(%a = %r1) {
          %x = qco.x %a : !qco.qubit
          qco.yield %x : !qco.qubit
        } : ({!qco.qubit}, {!qco.qubit})
        qco.sink %c : !qco.qubit
        qco.sink %t : !qco.qubit
        return
      }
    }
  )mlir",
                                                    context.get());
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(mlir::succeeded(mlir::verify(*moduleOp)));
  const auto target = makeOneWayUCxTarget();
  attachTestEnvironment(*moduleOp, target);
  const auto before = printModule(*moduleOp);
  ASSERT_TRUE(mlir::succeeded(runTargetPass(
      *moduleOp, target, mlir::qco::createTargetNativeSynthesis())));
  EXPECT_EQ(printModule(*moduleOp), before);
  ASSERT_TRUE(mlir::succeeded(runTargetPass(
      *moduleOp, target, mlir::qco::createVerifyTargetConformance())));
}

TEST_F(TargetSynthesisTest, AcceptsMatchingBranchSitePermutations) {
  auto moduleOp = build([](QCOProgramBuilder& builder) {
    auto q0 = builder.staticQubit(0);
    auto q1 = builder.staticQubit(1);
    const auto forward = [](ValueRange args) {
      return mlir::SmallVector<Value>(args);
    };
    auto outputs = builder.qcoIf(true, ValueRange{q0, q1}, forward, forward);
    std::tie(q0, q1) = builder.cx(outputs[0], outputs[1]);
    return llvm::SmallVector<Value>{};
  });
  // Site analysis also accepts matching permutations in externally built IR.
  auto branch = *mainFunction(*moduleOp).getOps<mlir::qco::IfOp>().begin();
  for (auto& region : branch->getRegions()) {
    auto args = region.getArguments();
    region.front().getTerminator()->setOperands({args[1], args[0]});
  }
  const auto target = makeOneWayUCxTarget();
  ASSERT_TRUE(mlir::succeeded(runTargetPass(
      *moduleOp, target, mlir::qco::createTargetNativeSynthesis())));
  ASSERT_TRUE(mlir::succeeded(runTargetPass(
      *moduleOp, target, mlir::qco::createVerifyTargetConformance())));
}

TEST_F(TargetSynthesisTest,
       TargetNativeSynthesisRejectsIncompleteGlobalSingleQubitBasis) {
  auto module = build([](QCOProgramBuilder& builder) {
    auto qubit = builder.staticQubit(1);
    qubit = builder.h(qubit);
    return llvm::SmallVector<Value>{};
  });
  const auto target =
      valid(Target::create(2, Connectivity::allToAll(),
                           NativeOperations::fromOperations({
                               valid(OperationCapability::create(
                                   "u", 1, 3, {valid(SiteTuple::create({0}))})),
                               valid(OperationCapability::create("cx", 2, 0)),
                           })));

  const auto diagnostics = expectTargetFailure(
      *module, target, mlir::qco::createTargetNativeSynthesis());
  EXPECT_NE(diagnostics.find("no usable synthesis basis"), std::string::npos)
      << diagnostics;
}

TEST_F(TargetSynthesisTest,
       TargetNativeSynthesisRejectsNonadjacentSynthesisPlacement) {
  auto module = build([](QCOProgramBuilder& builder) {
    const auto q1Input = builder.staticQubit(0);
    const auto q2Input = builder.staticQubit(2);
    [[maybe_unused]] const auto [q1, q2] = builder.swap(q1Input, q2Input);
    return llvm::SmallVector<Value>{};
  });
  const auto target = valid(
      Target::create(3, Connectivity::fromCouplings({{0, 1}, {1, 2}}),
                     NativeOperations::fromOperations({
                         valid(OperationCapability::create("u", 1, 3)),
                         valid(OperationCapability::create(
                             "cx", 2, 0,
                             {
                                 valid(SiteTuple::create({0, 1})),
                                 valid(SiteTuple::create({1, 2})),
                             })),
                         valid(OperationCapability::create("gphase", 0, 1)),
                     })));

  const auto diagnostics = expectTargetFailure(
      *module, target, mlir::qco::createTargetNativeSynthesis());
  EXPECT_NE(
      diagnostics.find("two-qubit operation does not fit target topology"),
      std::string::npos)
      << diagnostics;
}

TEST_F(TargetSynthesisTest,
       TargetNativeSynthesisLowersConstantSingleQubitGate) {
  const auto hadamard = [](QCOProgramBuilder& builder) {
    auto qubit = builder.staticQubit(0);
    qubit = builder.h(qubit);
    return llvm::SmallVector<Value>{};
  };
  auto expected = build(hadamard);
  auto synthesized = build(hadamard);
  const auto target = makeUCxTarget();

  ASSERT_TRUE(mlir::succeeded(runTargetPass(
      *synthesized, target, mlir::qco::createTargetNativeSynthesis())));
  EXPECT_EQ(countOps<HOp>(*synthesized), 0U);
  ASSERT_TRUE(mlir::succeeded(runTargetPass(
      *synthesized, target, mlir::qco::createVerifyTargetConformance())));
  expectEquivalent(expected, synthesized);
}

TEST_F(TargetSynthesisTest, TargetNativeSingleQubitFusionRequiresImprovement) {
  const auto target = valid(
      Target::create(1, Connectivity::allToAll(),
                     NativeOperations::fromOperations({
                         valid(OperationCapability::create("h", 1, 0)),
                         valid(OperationCapability::create("x", 1, 0)),
                         valid(OperationCapability::create("sx", 1, 0)),
                         valid(OperationCapability::create("rz", 1, 1)),
                         valid(OperationCapability::create("gphase", 0, 1)),
                     })));
  for (const bool longRun : {false, true}) {
    const auto circuit = [longRun](QCOProgramBuilder& builder) {
      auto qubit = builder.staticQubit(0);
      qubit = builder.h(qubit);
      if (longRun) {
        qubit = builder.rz(0.3, qubit);
        qubit = builder.h(qubit);
        qubit = builder.rz(0.4, qubit);
        qubit = builder.h(qubit);
        qubit = builder.rz(0.5, qubit);
      }
      return llvm::SmallVector<Value>{};
    };
    auto expected = build(circuit);
    auto synthesized = build(circuit);
    ASSERT_TRUE(mlir::succeeded(runTargetPass(
        *synthesized, target, mlir::qco::createTargetNativeSynthesis())));
    ASSERT_TRUE(mlir::succeeded(runTargetPass(
        *synthesized, target, mlir::qco::createVerifyTargetConformance())));
    if (longRun) {
      EXPECT_LT(countOps<mlir::qco::UnitaryOpInterface>(*synthesized) -
                    countOps<GPhaseOp>(*synthesized),
                6U);
    } else {
      EXPECT_EQ(countOps<HOp>(*synthesized), 1U);
    }
    expectEquivalent(expected, synthesized);
  }
}

TEST_F(TargetSynthesisTest, SingleQubitFusionTouchesOnlySelectedWire) {
  auto moduleOp = build([](QCOProgramBuilder& builder) {
    for (size_t site = 0; site < 2; ++site) {
      auto qubit = builder.staticQubit(site);
      qubit = builder.h(qubit);
      qubit = builder.t(qubit);
    }
    return llvm::SmallVector<Value>{};
  });
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(mlir::succeeded(mlir::verify(*moduleOp)));
  ASSERT_TRUE(mlir::succeeded(mlir::qco::verifyLinearity(*moduleOp)));
  OwningOpRef<ModuleOp> original = moduleOp->clone();
  const auto target = makeUCxTarget();
  mlir::qco::decomposition::SingleQubitRunFusion fusion(
      *target.synthesisBasis(), &target);
  auto head = *mainFunction(*moduleOp).getOps<HOp>().begin();
  ASSERT_TRUE(mlir::succeeded(fusion.apply(head)));
  ASSERT_TRUE(mlir::succeeded(mlir::verify(*moduleOp)));
  ASSERT_TRUE(mlir::succeeded(mlir::qco::verifyLinearity(*moduleOp)));
  EXPECT_EQ(countOps<UOp>(*moduleOp), 1U);
  EXPECT_EQ(countOps<HOp>(*moduleOp), 1U);
  EXPECT_EQ(countOps<mlir::qco::TOp>(*moduleOp), 1U);
  expectEquivalent(original, moduleOp);
}

TEST_F(TargetSynthesisTest, SingleQubitFusionResumesAfterSymbolicGate) {
  auto moduleOp = mlir::parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @main(%theta: f64) -> !qco.qubit {
        %q0 = qco.static 0 : !qco.qubit
        %q1 = qco.u(%theta, %theta, %theta) %q0 : !qco.qubit
        %q2 = qco.h %q1 : !qco.qubit
        %q3 = qco.t %q2 : !qco.qubit
        return %q3 : !qco.qubit
      }
    }
  )mlir",
                                                    context.get());
  ASSERT_TRUE(moduleOp);
  const auto target = makeUCxTarget();
  ASSERT_TRUE(mlir::succeeded(
      runPass(*moduleOp, mlir::qco::createFuseSingleQubitUnitaryRuns(target))));
  ASSERT_TRUE(mlir::succeeded(mlir::verify(*moduleOp)));
  ASSERT_TRUE(mlir::succeeded(mlir::qco::verifyLinearity(*moduleOp)));
  ASSERT_EQ(countOps<UOp>(*moduleOp), 2U);
  EXPECT_EQ(countOps<HOp>(*moduleOp), 0U);
  EXPECT_EQ(countOps<mlir::qco::TOp>(*moduleOp), 0U);
  auto main = moduleOp->lookupSymbol<mlir::func::FuncOp>("main");
  auto symbolic = *main.getOps<UOp>().begin();
  for (auto parameter : symbolic.getParameters()) {
    EXPECT_EQ(parameter, main.getArgument(0));
  }
}

TEST_F(TargetSynthesisTest, SingleQubitFusionPreservesNativeSymbolicRuns) {
  context->loadDialect<mlir::math::MathDialect>();
  auto original = mlir::parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @main(%theta: f64) -> !qco.qubit {
        %q0 = qco.static 0 : !qco.qubit
        %q1 = qco.u(%theta, %theta, %theta) %q0 : !qco.qubit
        %q2 = qco.u(%theta, %theta, %theta) %q1 : !qco.qubit
        return %q2 : !qco.qubit
      }
    }
  )mlir",
                                                    context.get());
  ASSERT_TRUE(original);
  const auto target = makeUCxTarget();
  for (const llvm::StringRef mode : {"generic", "target", "environment"}) {
    SCOPED_TRACE(mode.str());
    OwningOpRef<ModuleOp> moduleOp = original->clone();
    attachTestEnvironment(*moduleOp, target);
    const auto before = printModule(*moduleOp);
    mlir::qco::FuseSingleQubitUnitaryRunsOptions options;
    options.basis = "u";
    options.useTarget = mode == "environment";
    ASSERT_TRUE(mlir::succeeded(
        runPass(*moduleOp,
                mode == "target"
                    ? mlir::qco::createFuseSingleQubitUnitaryRuns(target)
                    : mlir::qco::createFuseSingleQubitUnitaryRuns(options))));
    ASSERT_TRUE(mlir::succeeded(mlir::verify(*moduleOp)));
    ASSERT_TRUE(mlir::succeeded(mlir::qco::verifyLinearity(*moduleOp)));
    EXPECT_EQ(countOps<UOp>(*moduleOp), mode == "generic" ? 1U : 2U);
    if (mode != "generic") {
      EXPECT_EQ(printModule(*moduleOp), before);
    }
  }
}

TEST_F(TargetSynthesisTest, SingleQubitFusionComposesNativePhaseFactors) {
  for (const bool phaseFirst : {false, true}) {
    for (const double offset : {0., .42}) {
      SCOPED_TRACE(testing::Message() << phaseFirst << " " << offset);
      auto original = build([&](QCOProgramBuilder& builder) {
        auto qubit = builder.staticQubit(0);
        qubit = phaseFirst ? builder.u(0., 0., .41, qubit)
                           : builder.u(.73, offset, .42, qubit);
        qubit = phaseFirst ? builder.u(.73, -.19, offset, qubit)
                           : builder.u(0., .41, 0., qubit);
        builder.sink(qubit);
        return llvm::SmallVector<Value>{};
      });
      auto function = mainFunction(*original);
      ASSERT_TRUE(mlir::succeeded(function.insertArgument(
          0, mlir::Float64Type::get(context.get()), {}, function.getLoc())));
      auto gates = llvm::to_vector(function.getOps<UOp>());
      if (phaseFirst) {
        gates.front().getLambdaMutable().assign(function.getArgument(0));
      } else {
        gates.back().getPhiMutable().assign(function.getArgument(0));
      }
      auto rotation = gates[phaseFirst ? 1 : 0];
      mlir::OpBuilder builder(rotation);
      auto theta = mlir::arith::NegFOp::create(builder, rotation.getLoc(),
                                               function.getArgument(0));
      rotation.getThetaMutable().assign(theta.getResult());
      OwningOpRef<ModuleOp> actual = original->clone();
      ASSERT_TRUE(mlir::succeeded(runPass(
          *actual,
          mlir::qco::createFuseSingleQubitUnitaryRuns(makeUCxTarget()))));
      EXPECT_EQ(countOps<UOp>(*actual), offset == 0. ? 1U : 2U);
      EXPECT_EQ(countOps<mlir::math::TanOp>(*actual), 0U);
      EXPECT_EQ(countOps<mlir::math::AtanOp>(*actual), 0U);
      EXPECT_TRUE(mlir::succeeded(mlir::verify(*actual)));
      EXPECT_TRUE(mlir::succeeded(mlir::qco::verifyLinearity(*actual)));
      for (double angle : {-9.2, 0., .37, 2. * std::numbers::pi, 1e20, 1e308}) {
        SCOPED_TRACE(angle);
        OwningOpRef<ModuleOp> expected = original->clone();
        OwningOpRef<ModuleOp> boundActual = actual->clone();
        for (auto moduleOp : {expected.get(), boundActual.get()}) {
          auto entry = mainFunction(moduleOp);
          mlir::OpBuilder builder(context.get());
          builder.setInsertionPointToStart(&entry.getBody().front());
          auto constant = mlir::arith::ConstantOp::create(
              builder, entry.getLoc(), builder.getF64FloatAttr(angle));
          entry.getArgument(0).replaceAllUsesWith(constant.getResult());
          ASSERT_TRUE(mlir::succeeded(
              runPass(moduleOp, mlir::createCanonicalizerPass())));
        }
        expectEquivalent(expected, boundActual);
      }
    }
  }
}

TEST_F(TargetSynthesisTest, SingleQubitFusionKeepsControlledPhaseFactors) {
  auto moduleOp = mlir::parseSourceString<ModuleOp>(R"mlir(module {
    func.func @main(%phase: f64, %theta: f64) {
      %zero = arith.constant 0. : f64
      %c = qco.static 0 : !qco.qubit
      %t = qco.static 1 : !qco.qubit
      %c1, %t1 = qco.ctrl(%c) targets(%q = %t) {
        %p = qco.u(%zero, %zero, %phase) %q : !qco.qubit
        %r = qco.u(%theta, %zero, %zero) %p : !qco.qubit
        qco.yield %r : !qco.qubit
      } : ({!qco.qubit}, {!qco.qubit})
      qco.sink %c1 : !qco.qubit
      qco.sink %t1 : !qco.qubit
      return
    }
  })mlir",
                                                    context.get());
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(mlir::succeeded(
      runPass(*moduleOp,
              mlir::qco::createFuseSingleQubitUnitaryRuns(makeUCxTarget()))));
  EXPECT_EQ(countOps<UOp>(*moduleOp), 2U);
  EXPECT_TRUE(mlir::succeeded(mlir::verify(*moduleOp)));
  EXPECT_TRUE(mlir::succeeded(mlir::qco::verifyLinearity(*moduleOp)));
}

TEST_F(TargetSynthesisTest,
       RuntimePauliApproximationPreservesFidelityAndPhase) {
  using Capability = mlir::ProgramCapability;
  for (const auto [controlledPhase, explicitTopology] : {
           std::pair{false, false},
           std::pair{true, false},
           std::pair{true, true},
       }) {
    auto original = build([&](QCOProgramBuilder& builder) {
      auto q0 = builder.staticQubit(0);
      auto q1 = builder.staticQubit(1);
      const auto outputs =
          controlledPhase ? builder.cp(.37, q0, q1) : builder.rzz(.37, q0, q1);
      builder.sink(outputs.first);
      builder.sink(outputs.second);
      return llvm::SmallVector<Value>{};
    });
    auto function = mainFunction(*original);
    ASSERT_TRUE(mlir::succeeded(function.insertArgument(
        0, mlir::Float64Type::get(context.get()), {}, function.getLoc())));
    auto gate = *function.getOps<mlir::qco::UnitaryOpInterface>().begin();
    auto sequence = mlir::qco::decomposition::getPauliRotations(gate);
    ASSERT_TRUE(sequence);
    sequence->angle.replaceAllUsesWith(function.getArgument(0));
    for (const int branching : {0, 1, 2}) {
      SCOPED_TRACE(testing::Message() << controlledPhase << " " << branching);
      std::vector<Capability> capabilities;
      if (branching != 0) {
        capabilities.push_back({.id = Capability::FORWARD_BRANCHING.str()});
        if (branching == 1) {
          capabilities.back().constraints.push_back({
              .id = mlir::ProgramConstraint::MAX_NESTING_DEPTH.str(),
              .value = 16,
          });
        }
      }
      const auto target =
          !controlledPhase
              ? valid(Target::create(
                    2, Connectivity::fromCouplings({{0, 1}}),
                    NativeOperations::fromOperations({
                        valid(OperationCapability::create("u", 1, 3)),
                        valid(OperationCapability::create("gphase", 0, 1)),
                        valid(OperationCapability::create(
                            "cz", 2, 0, {valid(SiteTuple::create({0, 1}))})),
                    })))
          : explicitTopology
              ? makeOneWayUCxTarget(Connectivity::fromCouplings({{0, 1}}))
              : makeUCxTarget();
      auto synthesized = OwningOpRef<ModuleOp>(original->clone());
      mlir::attachTargetEnvironment(
          *synthesized,
          mlir::TargetEnvironment(
              target,
              valid(mlir::PayloadSpecification::create(
                  {.id = "qir", .version = "2.1.0", .profile = "adaptive"},
                  capabilities))));
      if (branching == 2) {
        auto compiled = OwningOpRef<ModuleOp>(synthesized->clone());
        mlir::PassManager manager(context.get());
        mlir::qco::populateTargetNativeSynthesisPipeline(manager);
        ASSERT_TRUE(mlir::succeeded(manager.run(*compiled)));
        ASSERT_EQ(countOps<mlir::qco::IfOp>(*compiled), 1U);
        EXPECT_EQ(
            countOps<mlir::arith::ConstantOp>(*compiled),
            llvm::range_size(
                mainFunction(*compiled).getOps<mlir::arith::ConstantOp>()));
      }
      ASSERT_TRUE(mlir::succeeded(
          runPass(*synthesized, mlir::qco::createTargetNativeSynthesis())));
      const auto branches = countOps<mlir::qco::IfOp>(*synthesized);
      if (branching == 2) {
        EXPECT_EQ(branches, 1U);
      } else {
        EXPECT_EQ(branches, 0U);
      }
      EXPECT_TRUE(mlir::succeeded(mlir::verify(*synthesized)));
      EXPECT_TRUE(mlir::succeeded(mlir::qco::verifyLinearity(*synthesized)));
      ASSERT_TRUE(mlir::succeeded(
          runPass(*synthesized, mlir::qco::createVerifyTargetConformance())));
      for (double angle : {
               0.,
               1e-6,
               -1e-6,
               3e-6,
               -3e-6,
               6e-6,
               -.37,
               std::numeric_limits<double>::infinity(),
               -std::numeric_limits<double>::infinity(),
               std::numeric_limits<double>::quiet_NaN(),
           }) {
        SCOPED_TRACE(angle);
        auto actual = OwningOpRef<ModuleOp>(synthesized->clone());
        auto entry = mainFunction(*actual);
        mlir::OpBuilder builder(context.get());
        builder.setInsertionPointToStart(&entry.getBody().front());
        auto constant = mlir::arith::ConstantOp::create(
            builder, entry.getLoc(), builder.getF64FloatAttr(angle));
        entry.getArgument(0).replaceAllUsesWith(constant);
        if (!std::isfinite(angle)) {
          actual->walk([&](mlir::qco::IfOp branch) {
            auto condition = mlir::dyn_cast_if_present<mlir::IntegerAttr>(
                mlir::mqt::valueToConstantAttr(branch.getCondition()));
            ASSERT_TRUE(condition);
            EXPECT_FALSE(condition.getValue().getBoolValue());
          });
          continue;
        }
        const double pauliAngle = controlledPhase ? -angle / 2. : angle;
        const double floor = mlir::qco::decomposition::WEYL_DEFAULT_FIDELITY;
        const auto fidelity = [](double trace) {
          return mlir::qco::decomposition::traceToFidelity(trace);
        };
        const double scale = controlledPhase ? .5 : 1.;
        const double bound =
            std::nextafter(std::sqrt(5. * (1. - floor)) / scale, 0.);
        const bool approximate = branching == 2 && std::abs(angle) <= bound;
        ASSERT_TRUE(
            mlir::succeeded(runPass(*actual, mlir::createCanonicalizerPass())));
        auto expected = build([&](QCOProgramBuilder& reference) {
          auto q0 = reference.staticQubit(0);
          auto q1 = reference.staticQubit(1);
          if (approximate && controlledPhase) {
            q0 = reference.rz(angle / 2., q0);
            q1 = reference.rz(angle / 2., q1);
            reference.gphase(angle / 4.);
          } else if (!approximate) {
            const auto outputs = controlledPhase ? reference.cp(angle, q0, q1)
                                                 : reference.rzz(angle, q0, q1);
            q0 = outputs.first;
            q1 = outputs.second;
          }
          reference.sink(q0);
          reference.sink(q1);
          return llvm::SmallVector<Value>{};
        });
        ::mqt::test::expectFullUnitaryEqual(*expected, *actual, 2, 1e-12);
        if (approximate) {
          EXPECT_GE(fidelity(4. * std::cos(pauliAngle / 2.)), floor);
        }
      }
    }
  }
}

TEST_F(TargetSynthesisTest, RuntimePauliApproximationRequiresSupportedFormat) {
  auto program = mlir::parseSourceString<ModuleOp>(R"mlir(module {
    func.func @main(%theta: f64) {
      %a = qco.static 0 : !qco.qubit
      %b = qco.static 1 : !qco.qubit
      %x, %y = qco.rzz(%theta) %a, %b : !qco.qubit, !qco.qubit
      qco.sink %x : !qco.qubit
      qco.sink %y : !qco.qubit
      return
    }
  })mlir",
                                                   context.get());
  ASSERT_TRUE(program);
  auto payload = valid(mlir::PayloadSpecification::create(
      {.id = "openqasm", .version = "2.0"},
      {{.id = mlir::ProgramCapability::FORWARD_BRANCHING.str()}}));
  mlir::attachTargetEnvironment(
      *program, mlir::TargetEnvironment(makeUCxTarget(), payload));
  ASSERT_TRUE(mlir::succeeded(
      runPass(*program, mlir::qco::createTargetNativeSynthesis())));
  EXPECT_EQ(countOps<mlir::qco::IfOp>(*program), 0U);
  ASSERT_TRUE(mlir::succeeded(
      runPass(*program, mlir::qco::createVerifyTargetConformance())));
}

TEST_F(TargetSynthesisTest,
       TargetNativeSingleQubitFusionPreservesNativeControlBody) {
  auto moduleOp = mlir::parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @main(%theta: f64) -> (!qco.qubit, !qco.qubit) {
        %c = qco.static 0 : !qco.qubit
        %q = qco.static 1 : !qco.qubit
        %c1, %q1 = qco.ctrl(%c) targets(%arg = %q) {
          %rotated = qco.rx(%theta) %arg : !qco.qubit
          qco.yield %rotated : !qco.qubit
        } : ({!qco.qubit}, {!qco.qubit})
        return %c1, %q1 : !qco.qubit, !qco.qubit
      }
    }
  )mlir",
                                                    context.get());
  ASSERT_TRUE(moduleOp);
  const auto target = valid(
      Target::create(2, Connectivity::allToAll(),
                     NativeOperations::fromOperations({
                         valid(OperationCapability::create("x", 1, 0)),
                         valid(OperationCapability::create("sx", 1, 0)),
                         valid(OperationCapability::create("rz", 1, 1)),
                         valid(OperationCapability::create("gphase", 0, 1)),
                         valid(OperationCapability::create(
                             "rx", OperationCapability::Arity::variadic(2), 1)),
                     })));
  ASSERT_TRUE(mlir::succeeded(runTargetPass(
      *moduleOp, target, mlir::qco::createTargetNativeSynthesis())));
  ASSERT_TRUE(mlir::succeeded(runTargetPass(
      *moduleOp, target, mlir::qco::createVerifyTargetConformance())));
  EXPECT_EQ(countOps<CtrlOp>(*moduleOp), 1U);
  EXPECT_EQ(countOps<mlir::qco::RXOp>(*moduleOp), 1U);
}

TEST_F(TargetSynthesisTest,
       TargetNativeSynthesisLowersRuntimeParameterizedSingleQubitGates) {
  auto moduleOp = mlir::parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @main(%theta: f64) -> !qco.qubit {
        %q0 = qco.static 0 : !qco.qubit
        %q1 = qco.rz(%theta) %q0 : !qco.qubit
        %q2 = qco.ry(%theta) %q1 : !qco.qubit
        return %q2 : !qco.qubit
      }
    }
  )mlir",
                                                    context.get());
  ASSERT_TRUE(moduleOp);
  const auto target = makeUCxTarget();

  ASSERT_TRUE(mlir::succeeded(runTargetPass(
      *moduleOp, target, mlir::qco::createTargetNativeSynthesis())));
  EXPECT_EQ(countOps<RZOp>(*moduleOp), 0U);
  EXPECT_EQ(countOps<RYOp>(*moduleOp), 0U);
  EXPECT_EQ(countOps<UOp>(*moduleOp), 1U);
  EXPECT_EQ(countOps<mlir::math::SinOp>(*moduleOp), 0U);
  EXPECT_EQ(countOps<mlir::math::CosOp>(*moduleOp), 0U);
  EXPECT_EQ(countOps<mlir::math::AbsFOp>(*moduleOp), 0U);
  EXPECT_EQ(countOps<mlir::math::FloorOp>(*moduleOp), 0U);
  EXPECT_EQ(countOps<mlir::math::AcosOp>(*moduleOp), 0U);
  EXPECT_EQ(countOps<mlir::math::Atan2Op>(*moduleOp), 0U);
  ASSERT_TRUE(mlir::succeeded(runTargetPass(
      *moduleOp, target, mlir::qco::createVerifyTargetConformance())));
}

TEST_F(TargetSynthesisTest, ZFramesRequireUnrestrictedRZOnEverySite) {
  for (const std::string support :
       {"uniform", "sitewise", "partial", "fixed", "unrestricted"}) {
    SCOPED_TRACE(support);
    std::vector operations{
        valid(OperationCapability::create("r", 1, 2)),
        valid(OperationCapability::create("cz", 2, 0)),
        valid(OperationCapability::create("gphase", 0, 1)),
    };
    if (support == "uniform" || support == "fixed") {
      operations.push_back(valid(OperationCapability::create(
          "rz", 1, 1, {}, std::nullopt, std::nullopt,
          support == "fixed" ? std::vector<std::optional<double>>{0.37}
                             : std::vector<std::optional<double>>{})));
    } else if (support == "sitewise" || support == "partial") {
      for (const Target::SiteId site : {0, 1}) {
        if (support == "partial" && site == 1) {
          continue;
        }
        operations.push_back(valid(OperationCapability::create(
            "native_rz", 1, 1, {valid(SiteTuple::create({site}))}, std::nullopt,
            std::nullopt, {}, "rz")));
      }
    }
    const auto target = valid(
        Target::create(2, Connectivity::allToAll(),
                       support == "unrestricted"
                           ? NativeOperations::unrestricted()
                           : NativeOperations::fromOperations(operations)));
    auto original = build([](QCOProgramBuilder& builder) {
      auto first = builder.rz(0.37, builder.staticQubit(0));
      auto second = builder.rz(0.37, builder.staticQubit(1));
      auto [a, b] = builder.cz(first, second);
      builder.sink(builder.rz(0.23, a));
      builder.sink(builder.rz(0.23, b));
      return llvm::SmallVector<Value>{};
    });
    auto propagated = OwningOpRef<ModuleOp>(original->clone());
    mlir::IRRewriter rewriter(context.get());
    ASSERT_TRUE(mlir::succeeded(mlir::qco::decomposition::propagateZFrames(
        rewriter, *propagated, target)));
    ASSERT_TRUE(mlir::succeeded(mlir::verify(*propagated)));
    ASSERT_TRUE(mlir::succeeded(mlir::qco::verifyLinearity(*propagated)));
    const bool nativeRZ = support != "partial" && support != "fixed";
    EXPECT_EQ(countOps<RZOp>(*propagated), nativeRZ ? 2U : 0U);
    EXPECT_EQ(countOps<mlir::qco::ROp>(*propagated), nativeRZ ? 0U : 4U);
    ASSERT_TRUE(mlir::succeeded(runTargetPass(
        *propagated, target, mlir::qco::createVerifyTargetConformance())));
    expectEquivalent(original, propagated);
  }
}

TEST_F(TargetSynthesisTest, EquatorialFusionPreservesInterleavedRunsAndPhase) {
  const auto target = valid(
      Target::create(2, Connectivity::allToAll(),
                     NativeOperations::fromOperations({
                         valid(OperationCapability::create("r", 1, 2)),
                         valid(OperationCapability::create("cz", 2, 0)),
                         valid(OperationCapability::create("gphase", 0, 1)),
                     })));
  auto original = build([](QCOProgramBuilder& builder) {
    auto a = builder.staticQubit(0);
    auto b = builder.staticQubit(1);
    a = builder.h(a);
    a = builder.rz(0.37, a);
    b = builder.rx(0.23, b);
    a = builder.ry(-0.41, a);
    b = builder.rz(0.59, b);
    auto [c, d] = builder.cz(a, b);
    // A cancelling run with a nontrivial global phase.
    c = builder.rx(2. * std::numbers::pi, c);
    c = builder.h(c);
    c = builder.h(c);
    builder.sink(c);
    builder.sink(builder.ry(-0.17, d));
    return llvm::SmallVector<Value>{};
  });
  auto propagated = OwningOpRef<ModuleOp>(original->clone());
  mlir::IRRewriter rewriter(context.get());
  ASSERT_TRUE(mlir::succeeded(mlir::qco::decomposition::propagateZFrames(
      rewriter, *propagated, target)));
  ASSERT_TRUE(mlir::succeeded(mlir::verify(*propagated)));
  ASSERT_TRUE(mlir::succeeded(mlir::qco::verifyLinearity(*propagated)));
  ASSERT_TRUE(mlir::succeeded(runTargetPass(
      *propagated, target, mlir::qco::createVerifyTargetConformance())));
  expectEquivalent(original, propagated);
}

TEST_F(TargetSynthesisTest, EquatorialFusionDropsOnlyMatrixScaleResidue) {
  const auto target = valid(
      Target::create(1, Connectivity::allToAll(),
                     NativeOperations::fromOperations({
                         valid(OperationCapability::create("r", 1, 2)),
                         valid(OperationCapability::create("gphase", 0, 1)),
                     })));
  for (const double angle :
       {0.5 * mlir::qco::MATRIX_TOLERANCE, 2. * mlir::qco::MATRIX_TOLERANCE}) {
    SCOPED_TRACE(angle);
    auto original = build([&](QCOProgramBuilder& builder) {
      auto q = builder.rx(0.25, builder.staticQubit(0));
      builder.sink(builder.rx(-0.25 + angle, q));
      return llvm::SmallVector<Value>{};
    });
    auto propagated = OwningOpRef<ModuleOp>(original->clone());
    mlir::IRRewriter rewriter(context.get());
    ASSERT_TRUE(mlir::succeeded(mlir::qco::decomposition::propagateZFrames(
        rewriter, *propagated, target)));
    ASSERT_TRUE(mlir::succeeded(mlir::verify(*propagated)));
    ASSERT_TRUE(mlir::succeeded(mlir::qco::verifyLinearity(*propagated)));
    EXPECT_EQ(countOps<mlir::qco::ROp>(*propagated),
              angle < mlir::qco::MATRIX_TOLERANCE ? 0U : 1U);
    expectEquivalent(original, propagated);
  }
}

TEST_F(TargetSynthesisTest, EquatorialFrameAbsorptionPreservesScalarDominance) {
  const auto target = valid(
      Target::create(2, Connectivity::allToAll(),
                     NativeOperations::fromOperations({
                         valid(OperationCapability::create("r", 1, 2)),
                         valid(OperationCapability::create("cz", 2, 0)),
                         valid(OperationCapability::create("gphase", 0, 1)),
                     })));
  for (const std::string timing : {"early", "late", "constant"}) {
    SCOPED_TRACE(timing);
    std::string source = R"mlir(
      module {
        func.func @main(%theta: f64) -> (!qco.qubit, !qco.qubit) {
          %q = qco.static 0 : !qco.qubit
          %c = qco.static 1 : !qco.qubit
          %polar = arith.constant 0.3 : f64
          %axis = arith.constant 0.4 : f64
    )mlir";
    // H creates its residual constant frame after the emitted R.
    source += timing == "constant" ? "%q2 = qco.h %q : !qco.qubit\n"
              : timing == "early"
                  ? "%q1 = qco.rz(%theta) %q : !qco.qubit\n"
                    "%q2 = qco.r(%polar, %axis) %q1 : !qco.qubit\n"
                  : "%q2 = qco.r(%polar, %axis) %q : !qco.qubit\n";
    source += R"mlir(
          %q3, %c1 = qco.ctrl(%q2) targets(%arg = %c) {
            %z = qco.z %arg : !qco.qubit
            qco.yield %z : !qco.qubit
          } : ({!qco.qubit}, {!qco.qubit})
    )mlir";
    if (timing == "late") {
      source += "%angle = math.sin %theta : f64\n"
                "%q4 = qco.rz(%angle) %q3 : !qco.qubit\n";
    }
    source += "return " + std::string(timing == "late" ? "%q4" : "%q3") +
              ", %c1 : !qco.qubit, !qco.qubit\n}}";
    auto original = mlir::parseSourceString<ModuleOp>(source, context.get());
    ASSERT_TRUE(original);
    auto synthesized = OwningOpRef<ModuleOp>(original->clone());
    ASSERT_TRUE(mlir::succeeded(runTargetPass(
        *synthesized, target, mlir::qco::createTargetNativeSynthesis())));
    ASSERT_TRUE(mlir::succeeded(mlir::verify(*synthesized)));
    ASSERT_TRUE(mlir::succeeded(mlir::qco::verifyLinearity(*synthesized)));
    ASSERT_TRUE(mlir::succeeded(runTargetPass(
        *synthesized, target, mlir::qco::createVerifyTargetConformance())));
    EXPECT_EQ(countOps<mlir::qco::ROp>(*synthesized),
              timing == "late" ? 3U : 2U);
    for (const double angle : {0.371, -1.23, 1e300}) {
      SCOPED_TRACE(angle);
      auto expected = OwningOpRef<ModuleOp>(original->clone());
      auto actual = OwningOpRef<ModuleOp>(synthesized->clone());
      for (auto moduleOp : {*expected, *actual}) {
        auto function = mainFunction(moduleOp);
        mlir::OpBuilder builder(context.get());
        builder.setInsertionPointToStart(&function.getBody().front());
        auto constant = mlir::arith::ConstantOp::create(
            builder, function.getLoc(), builder.getF64FloatAttr(angle));
        function.getArgument(0).replaceAllUsesWith(constant);
        ASSERT_TRUE(mlir::succeeded(
            runPass(moduleOp, mlir::createCanonicalizerPass())));
      }
      expectEquivalent(expected, actual);
    }
  }
}

TEST_F(TargetSynthesisTest, MixedZFramesPreservePhaseAndBalancedExpressions) {
  context->loadDialect<mlir::math::MathDialect>();
  const auto target = valid(
      Target::create(2, Connectivity::allToAll(),
                     NativeOperations::fromOperations({
                         valid(OperationCapability::create("r", 1, 2)),
                         valid(OperationCapability::create("cz", 2, 0)),
                         valid(OperationCapability::create("gphase", 0, 1)),
                     })));
  Value parameter;
  auto original = build([&](QCOProgramBuilder& builder) {
    parameter = builder.floatConstant(0.37);
    auto first = builder.h(builder.staticQubit(0));
    auto second = builder.h(builder.staticQubit(1));
    for (size_t i = 0; i < 16; ++i) {
      first = builder.rz(
          i % 2 == 0 ? builder.floatConstant(std::numbers::pi / 4.) : parameter,
          first);
      auto [a, b] = builder.cz(first, second);
      first = a;
      second = b;
    }
    builder.sink(first);
    builder.sink(second);
    return llvm::SmallVector<Value>{};
  });
  auto function = mainFunction(*original);
  ASSERT_TRUE(mlir::succeeded(function.insertArgument(
      0, mlir::Float64Type::get(context.get()), {}, function.getLoc())));
  parameter.replaceAllUsesWith(function.getArgument(0));
  auto propagated = OwningOpRef<ModuleOp>(original->clone());
  mlir::IRRewriter rewriter(context.get());
  ASSERT_TRUE(mlir::succeeded(mlir::qco::decomposition::propagateZFrames(
      rewriter, *propagated, target)));
  ASSERT_TRUE(mlir::succeeded(mlir::verify(*propagated)));
  ASSERT_TRUE(mlir::succeeded(mlir::qco::verifyLinearity(*propagated)));
  ASSERT_TRUE(mlir::succeeded(runTargetPass(
      *propagated, target, mlir::qco::createVerifyTargetConformance())));
  llvm::DenseMap<Value, size_t> depths;
  size_t maxDepth = 0;
  propagated->walk([&](mlir::Operation* op) {
    if (op->getNumResults() != 1 || !op->getResult(0).getType().isF64()) {
      return;
    }
    size_t depth = 0;
    for (auto operand : op->getOperands()) {
      depth = std::max(depth, depths.lookup(operand));
    }
    depth += mlir::isa<mlir::arith::AddFOp>(op) ? 1 : 0;
    depths[op->getResult(0)] = depth;
    maxDepth = std::max(maxDepth, depth);
  });
  EXPECT_LE(maxDepth, 6U);
  // The constants sum to 2*pi and contribute phase at theta=0.
  for (const double angle : {0., 0.371, -std::numbers::pi / 4., 1e300}) {
    SCOPED_TRACE(angle);
    auto expected = OwningOpRef<ModuleOp>(original->clone());
    auto actual = OwningOpRef<ModuleOp>(propagated->clone());
    for (auto moduleOp : {*expected, *actual}) {
      auto main = mainFunction(moduleOp);
      mlir::OpBuilder builder(context.get());
      builder.setInsertionPointToStart(&main.getBody().front());
      auto constant = mlir::arith::ConstantOp::create(
          builder, main.getLoc(), builder.getF64FloatAttr(angle));
      main.getArgument(0).replaceAllUsesWith(constant);
      ASSERT_TRUE(
          mlir::succeeded(runPass(moduleOp, mlir::createCanonicalizerPass())));
    }
    expectEquivalent(expected, actual);
  }
}

TEST_F(TargetSynthesisTest, ParameterizedEntanglersUseCartanAngles) {
  using mlir::qco::Matrix4x4;
  using mlir::qco::decomposition::TwoQubitWeylDecomposition;
  for (const auto* name : {"rxx", "ryy", "rzx", "rzz"}) {
    SCOPED_TRACE(name);
    const double angle = std::numbers::pi / 2.;
    const auto primitive =
        std::string(name) == "rxx"   ? RXXOp::unitaryMatrix(angle)
        : std::string(name) == "ryy" ? mlir::qco::RYYOp::unitaryMatrix(angle)
        : std::string(name) == "rzx" ? mlir::qco::RZXOp::unitaryMatrix(angle)
                                     : mlir::qco::RZZOp::unitaryMatrix(angle);
    std::vector operations{
        valid(OperationCapability::create("u", 1, 3)),
        valid(OperationCapability::create("gphase", 0, 1)),
        valid(OperationCapability::create(name, 2, 1,
                                          {valid(SiteTuple::create({1, 0}))})),
    };
    // A fixed forward tuple must not hide unrestricted reverse support.
    operations.push_back(valid(OperationCapability::create(
        std::string(name) + "_fixed", 2, 1, {valid(SiteTuple::create({0, 1}))},
        std::nullopt, std::nullopt, {std::numbers::pi / 2.}, name)));
    const auto target =
        valid(Target::create(2, Connectivity::fromCouplings({{0, 1}}),
                             NativeOperations::fromOperations(operations)));
    ASSERT_TRUE(target.synthesisBasis());
    ASSERT_TRUE(target.synthesisBasis()->entangler->parameterized());
    for (size_t count = 0; count <= 3; ++count) {
      SCOPED_TRACE(count);
      const auto matrix = Matrix4x4::kron(UOp::unitaryMatrix(0.3, -0.7, 1.1),
                                          UOp::unitaryMatrix(-0.5, 0.2, 0.9)) *
                          TwoQubitWeylDecomposition::getCanonicalMatrix(
                              count >= 1 ? 0.31 : 0., count >= 2 ? 0.19 : 0.,
                              count >= 3 ? -0.09 : 0.) *
                          Matrix4x4::kron(UOp::unitaryMatrix(-0.2, 0.4, 0.3),
                                          UOp::unitaryMatrix(0.8, -0.6, 0.1)) *
                          std::polar(1., 0.73);
      auto original = build([&](QCOProgramBuilder& builder) {
        auto values = builder.unitary(
            ValueRange{builder.staticQubit(0), builder.staticQubit(1)},
            denseMatrix(builder, 4, matrix.data));
        builder.sink(values[0]);
        builder.sink(values[1]);
        return llvm::SmallVector<Value>{};
      });
      const auto shared =
          mlir::qco::NativeCostTable::precompute(*original, 2023);
      mlir::qco::NativeCostAnalysis analysis(2023, shared.get());
      const auto& native =
          analysis.decompose(matrix, *target.synthesisBasis()->entangler);
      ASSERT_TRUE(native);
      EXPECT_EQ(native->numBasisUses, count);
      EXPECT_TRUE(
          mlir::qco::decomposition::unitaryMatrix(*native, primitive)
              .isApprox(matrix, mlir::qco::decomposition::WEYL_TOLERANCE));
      EXPECT_EQ(analysis.matrixCost(matrix, target,
                                    std::array<Target::SiteId, 2>{0, 1}),
                count);
      auto synthesized = OwningOpRef<ModuleOp>(original->clone());
      ASSERT_TRUE(mlir::succeeded(runTargetPass(
          *synthesized, target, mlir::qco::createTargetNativeSynthesis())));
      ASSERT_TRUE(mlir::succeeded(mlir::verify(*synthesized)));
      ASSERT_TRUE(mlir::succeeded(runTargetPass(
          *synthesized, target, mlir::qco::createVerifyTargetConformance())));
      size_t emitted = 0;
      synthesized->walk([&](mlir::qco::UnitaryOpInterface operation) {
        emitted += static_cast<size_t>(operation.isTwoQubit());
      });
      EXPECT_EQ(emitted, count);
      expectEquivalent(original, synthesized);
    }
  }
  // Fixed and unrestricted decompositions of the same matrix cannot alias.
  mlir::qco::NativeCostAnalysis cache(2023);
  const auto matrix = mlir::qco::RZZOp::unitaryMatrix(0.371);
  for (const bool parameterized : {false, true, false, true}) {
    const auto& native = cache.decompose(
        matrix, {
                    .gate = Target::GateKind::RZZ,
                    .angles = parameterized ? Target::AngleSupport::Unrestricted
                                            : Target::AngleSupport::Fixed,
                });
    ASSERT_TRUE(native);
    EXPECT_EQ(native->numBasisUses, parameterized ? 1U : 2U);
  }
}

TEST_F(TargetSynthesisTest, RuntimePauliRotationsShareNativeSynthesisAndCosts) {
  for (const std::string gate :
       {"rxx", "ryy", "rzx", "rzz", "p", "rx", "ry", "rz"}) {
    SCOPED_TRACE(gate);
    const bool controlled = gate.size() < 3;
    std::string source = R"mlir(
      module {
        func.func @main(%theta: f64) -> (!qco.qubit, !qco.qubit) {
          %c = qco.static 0 : !qco.qubit
          %q = qco.static 1 : !qco.qubit
    )mlir";
    if (controlled) {
      source += R"mlir(
          %c1, %q1 = qco.ctrl(%c) targets(%arg = %q) {
            %angle = arith.negf %theta : f64
            %p = qco.)mlir" +
                gate + R"mlir((%angle) %arg : !qco.qubit
            qco.yield %p : !qco.qubit
          } : ({!qco.qubit}, {!qco.qubit})
      )mlir";
    } else {
      source += "%c1, %q1 = qco." + gate +
                R"mlir((%theta) %c, %q : !qco.qubit, !qco.qubit
      )mlir";
    }
    source += R"mlir(
          return %c1, %q1 : !qco.qubit, !qco.qubit
        }
      }
    )mlir";
    auto original = mlir::parseSourceString<ModuleOp>(source, context.get());
    ASSERT_TRUE(original);
    for (const auto& [entangler, parameters, fixed] : {
             std::tuple{"cx", 0U, false},
             std::tuple{"cz", 0U, false},
             std::tuple{"ecr", 0U, false},
             std::tuple{"iswap", 0U, false},
             std::tuple{"sqrt_iswap", 0U, false},
             std::tuple{"rxx", 1U, false},
             std::tuple{"ryy", 1U, false},
             std::tuple{"rzx", 1U, false},
             std::tuple{"rzz", 1U, false},
             std::tuple{"rxx", 1U, true},
             std::tuple{"ryy", 1U, true},
             std::tuple{"rzx", 1U, true},
             std::tuple{"rzz", 1U, true},
         }) {
      // Cover each input with CZ and each native entangler with RZZ.
      // CRX/sqrt-iSWAP retains the numerical reconstruction regression.
      const bool phaseCase = gate == "p" && !fixed &&
                             (std::string_view(entangler) == "cx" ||
                              std::string_view(entangler) == "rxx" ||
                              std::string_view(entangler) == "sqrt_iswap");
      if (gate != "rzz" && std::string_view(entangler) != "cz" &&
          !(gate == "rx" && std::string_view(entangler) == "sqrt_iswap") &&
          !phaseCase) {
        continue;
      }
      SCOPED_TRACE(entangler);
      SCOPED_TRACE(fixed);
      const bool equatorial =
          gate == "p" && std::string_view(entangler) == "cz";
      const auto target = valid(Target::create(
          2, Connectivity::fromCouplings({{0, 1}}),
          NativeOperations::fromOperations({
              valid(OperationCapability::create(equatorial ? "r" : "u", 1,
                                                equatorial ? 2 : 3)),
              valid(OperationCapability::create(
                  entangler, 2, parameters, {valid(SiteTuple::create({1, 0}))},
                  std::nullopt, std::nullopt,
                  fixed ? std::vector<std::optional<double>>{std::numbers::pi /
                                                             2.,}
                        : std::vector<std::optional<double>>{})),
              valid(OperationCapability::create("gphase", 0, 1)),
          })));
      auto synthesized = OwningOpRef<ModuleOp>(original->clone());
      auto operation = *mainFunction(*original)
                            .getOps<mlir::qco::UnitaryOpInterface>()
                            .begin();
      const size_t expectedEntanglers = parameters == 1 && !fixed ? 1 : 2;
      const auto shared =
          mlir::qco::NativeCostTable::precompute(*original, 2023);
      mlir::qco::NativeCostAnalysis costs(2023, shared.get());
      EXPECT_EQ(costs.operationCost(operation, target,
                                    std::array<Target::SiteId, 2>{0, 1}),
                expectedEntanglers);
      ASSERT_TRUE(mlir::succeeded(runTargetPass(
          *synthesized, target, mlir::qco::createTargetNativeSynthesis())));
      ASSERT_TRUE(mlir::succeeded(mlir::verify(*synthesized)));
      ASSERT_TRUE(mlir::succeeded(mlir::qco::verifyLinearity(*synthesized)));
      ASSERT_TRUE(mlir::succeeded(runTargetPass(
          *synthesized, target, mlir::qco::createVerifyTargetConformance())));
      size_t entanglerCount = 0;
      size_t localCount = 0;
      for (auto operation :
           mainFunction(*synthesized).getOps<mlir::qco::UnitaryOpInterface>()) {
        entanglerCount += static_cast<size_t>(operation.isTwoQubit());
        localCount += static_cast<size_t>(operation.isSingleQubit());
      }
      EXPECT_EQ(entanglerCount, expectedEntanglers);
      if (gate == "rzz" && (std::string_view(entangler) == "cx" ||
                            std::string_view(entangler) == "cz")) {
        EXPECT_LE(localCount, std::string_view(entangler) == "cx" ? 1U : 3U);
      }
      for (const double angle : {
               0.0,
               0.371,
               -1.23,
               -std::numbers::pi / 2.,
               std::numbers::pi / 2.,
               std::numbers::pi,
               2.0 * std::numbers::pi,
               7.1,
           }) {
        SCOPED_TRACE(angle);
        auto expected = OwningOpRef<ModuleOp>(original->clone());
        auto actual = OwningOpRef<ModuleOp>(synthesized->clone());
        for (auto moduleOp : {*expected, *actual}) {
          auto function = mainFunction(moduleOp);
          mlir::OpBuilder builder(context.get());
          builder.setInsertionPointToStart(&function.getBody().front());
          auto constant = mlir::arith::ConstantOp::create(
              builder, function.getLoc(), builder.getF64FloatAttr(angle));
          function.getArgument(0).replaceAllUsesWith(constant);
          ASSERT_TRUE(mlir::succeeded(
              runPass(moduleOp, mlir::createCanonicalizerPass())));
        }
        ::mqt::test::expectFullUnitaryEqual(
            *expected, *actual, 2,
            gate == "p" ? mlir::qco::MATRIX_TOLERANCE
                        : mlir::qco::decomposition::WEYL_TOLERANCE);
      }
    }
  }
}

TEST_F(TargetSynthesisTest, CommutingPauliRunsPreservePhaseAndNativeBounds) {
  for (const auto& [body, expectedEntanglers] : {
           std::pair{R"mlir(
             %u0, %u1 = qco.rzx(%offset) %q0, %q1 : !qco.qubit, !qco.qubit
             %v1, %v0 = qco.ryy(%b) %u1, %u0 : !qco.qubit, !qco.qubit
             %out0, %out1 = qco.rzx(%a) %v0, %v1 : !qco.qubit, !qco.qubit
           )mlir",
                     2U},
           std::pair{R"mlir(
             %negative = arith.negf %a : f64
             %u0, %u1 = qco.rzz(%a) %q0, %q1 : !qco.qubit, !qco.qubit
             %v1, %v0 = qco.rzz(%negative) %u1, %u0 : !qco.qubit, !qco.qubit
             %out0, %out1 = qco.rzz(%offset) %v0, %v1 : !qco.qubit, !qco.qubit
           )mlir",
                     2U},
           std::pair{R"mlir(
             %u0, %u1 = qco.ctrl(%q0) targets(%arg = %q1) {
               %p = qco.p(%a) %arg : !qco.qubit
               qco.yield %p : !qco.qubit
             } : ({!qco.qubit}, {!qco.qubit})
             %out1, %out0 = qco.ctrl(%u1) targets(%arg = %u0) {
               %p = qco.p(%b) %arg : !qco.qubit
               qco.yield %p : !qco.qubit
             } : ({!qco.qubit}, {!qco.qubit})
           )mlir",
                     2U},
           std::pair{R"mlir(
             %u0, %u1 = qco.rxx(%a) %q0, %q1 : !qco.qubit, !qco.qubit
             %v1, %v0 = qco.ryy(%b) %u1, %u0 : !qco.qubit, !qco.qubit
             %out0, %out1 = qco.rzz(%offset) %v0, %v1 : !qco.qubit, !qco.qubit
           )mlir",
                     3U},
           std::pair{R"mlir(
             %u0, %u1 = qco.rzx(%a) %q0, %q1 : !qco.qubit, !qco.qubit
             %v0, %v1 = qco.ryy(%b) %u0, %u1 : !qco.qubit, !qco.qubit
             %out1, %out0 = qco.rzx(%offset) %v1, %v0 : !qco.qubit, !qco.qubit
           )mlir",
                     3U},
       }) {
    SCOPED_TRACE(body);
    const std::string source = std::string(R"mlir(
      module {
        func.func @main(%a: f64, %b: f64) -> (!qco.qubit, !qco.qubit) {
          %q0 = qco.static 0 : !qco.qubit
          %q1 = qco.static 1 : !qco.qubit
          %offset = arith.constant -4.2 : f64
    )mlir") + body + R"mlir(
          return %out0, %out1 : !qco.qubit, !qco.qubit
        }
      }
    )mlir";
    auto original = mlir::parseSourceString<ModuleOp>(source, context.get());
    ASSERT_TRUE(original);
    for (const std::string entangler :
         {"cz", "ecr", "iswap", "rzz", "sqrt_iswap", "cz+sqrt_iswap"}) {
      SCOPED_TRACE(entangler);
      const bool bounded = entangler == "rzz";
      std::vector<std::optional<OperationCapability::ParameterBounds>> bounds;
      if (bounded) {
        bounds.emplace_back(std::pair{0., std::numbers::pi / 2.});
      }
      const bool mixed = entangler == "cz+sqrt_iswap";
      std::vector<OperationCapability> capabilities{
          valid(OperationCapability::create("u", 1, 3)),
          valid(OperationCapability::create("gphase", 0, 1)),
          valid(OperationCapability::create(
              mixed ? "cz" : entangler, 2, bounded ? 1 : 0,
              {valid(SiteTuple::create({1, 0}))}, std::nullopt, std::nullopt,
              {}, std::nullopt, std::move(bounds))),
      };
      if (mixed) {
        capabilities.push_back(valid(OperationCapability::create(
            "sqrt_iswap", 2, 0, {valid(SiteTuple::create({1, 0}))})));
      }
      const auto target =
          valid(Target::create(2, Connectivity::fromCouplings({{0, 1}}),
                               NativeOperations::fromOperations(capabilities)));
      auto synthesized = OwningOpRef<ModuleOp>(original->clone());
      ASSERT_TRUE(mlir::succeeded(runTargetPass(
          *synthesized, target, mlir::qco::createTargetNativeSynthesis())));
      ASSERT_TRUE(mlir::succeeded(runTargetPass(
          *synthesized, target, mlir::qco::createVerifyTargetConformance())));
      size_t entanglers = 0;
      synthesized->walk([&](mlir::qco::UnitaryOpInterface op) {
        entanglers += static_cast<size_t>(op.isTwoQubit());
      });
      EXPECT_LE(entanglers, entangler == "sqrt_iswap" && expectedEntanglers == 3
                                ? 4U
                                : expectedEntanglers);
      for (const auto& angles : {
               std::array{0., 0.},
               std::array{std::numbers::pi / 2., std::numbers::pi / 2.},
               std::array{.6, .4},
               std::array{.4, .6},
               std::array{-.6, .4},
               std::array{7.1, -2.3},
           }) {
        auto expected = OwningOpRef<ModuleOp>(original->clone());
        auto actual = OwningOpRef<ModuleOp>(synthesized->clone());
        for (auto moduleOp : {*expected, *actual}) {
          auto function = mainFunction(moduleOp);
          mlir::OpBuilder builder(context.get());
          builder.setInsertionPointToStart(&function.front());
          for (size_t i = 0; i < angles.size(); ++i) {
            auto constant = mlir::arith::ConstantOp::create(
                builder, function.getLoc(), builder.getF64FloatAttr(angles[i]));
            function.getArgument(i).replaceAllUsesWith(constant);
          }
        }
        expectEquivalent(expected, actual);
      }
    }
  }
}

TEST_F(TargetSynthesisTest, MergesDiagonalPairsWithoutCrossingBarriers) {
  for (const auto& [gate, wire, expectedRotations] : {
           std::tuple{"rz", 0U, 1U},
           std::tuple{"h", 3U, 1U},
           std::tuple{"h", 0U, 3U},
           std::tuple{"h", 1U, 3U},
           std::tuple{"barrier", 0U, 3U},
           std::tuple{"barrier", 3U, 3U},
       }) {
    SCOPED_TRACE(gate);
    SCOPED_TRACE(wire);
    auto original = mlir::parseSourceString<ModuleOp>(R"mlir(
      module {
        func.func @main(%a: f64, %b: f64)
            -> (!qco.qubit, !qco.qubit, !qco.qubit, !qco.qubit) {
          %q0 = qco.static 0 : !qco.qubit
          %q1 = qco.static 1 : !qco.qubit
          %q2 = qco.static 2 : !qco.qubit
          %q3 = qco.static 3 : !qco.qubit
          %negative = arith.negf %a : f64
          %u0, %u1 = qco.rzz(%a) %q0, %q1 : !qco.qubit, !qco.qubit
          %v1, %v2 = qco.rzz(%b) %u1, %q2 : !qco.qubit, !qco.qubit
          %out0, %out1 = qco.rzz(%negative) %u0, %v1 : !qco.qubit, !qco.qubit
          return %out0, %out1, %v2, %q3
              : !qco.qubit, !qco.qubit, !qco.qubit, !qco.qubit
        }
      }
    )mlir",
                                                      context.get());
    ASSERT_TRUE(original);
    auto function = mainFunction(*original);
    auto first = *function.getOps<mlir::qco::RZZOp>().begin();
    Value input = wire == 3 ? function.front().getTerminator()->getOperand(3)
                            : first->getResult(wire);
    mlir::OpBuilder builder(first);
    builder.setInsertionPointAfter(first);
    Value output;
    if (llvm::StringRef(gate) == "rz") {
      output =
          RZOp::create(builder, first.getLoc(), input, function.getArgument(1));
    } else if (llvm::StringRef(gate) == "h") {
      output = HOp::create(builder, first.getLoc(), input);
    } else {
      output = mlir::qco::BarrierOp::create(builder, first.getLoc(),
                                            ValueRange{input})
                   ->getResult(0);
    }
    input.replaceAllUsesExcept(output, output.getDefiningOp());
    ASSERT_TRUE(mlir::succeeded(mlir::verify(*original)));
    ASSERT_TRUE(mlir::succeeded(mlir::qco::verifyLinearity(*original)));
    auto fused = OwningOpRef<ModuleOp>(original->clone());
    mlir::PassManager manager(context.get());
    manager.addPass(mlir::qco::createFuseTwoQubitGates());
    ASSERT_TRUE(mlir::succeeded(manager.run(*fused)));
    ASSERT_TRUE(mlir::succeeded(mlir::verify(*fused)));
    ASSERT_TRUE(mlir::succeeded(mlir::qco::verifyLinearity(*fused)));
    EXPECT_EQ(countOps<mlir::qco::RZZOp>(*fused), expectedRotations);
    for (const auto& angles : {std::array{.31, -.43}, std::array{-7.1, 2.4}}) {
      auto expected = OwningOpRef<ModuleOp>(original->clone());
      auto actual = OwningOpRef<ModuleOp>(fused->clone());
      for (auto moduleOp : {*expected, *actual}) {
        auto function = mainFunction(moduleOp);
        mlir::OpBuilder builder(context.get());
        builder.setInsertionPointToStart(&function.front());
        for (size_t index = 0; index < angles.size(); ++index) {
          auto value = mlir::arith::ConstantOp::create(
              builder, function.getLoc(),
              builder.getF64FloatAttr(angles[index]));
          function.getArgument(index).replaceAllUsesWith(value);
        }
      }
      expectEquivalent(expected, actual);
    }
  }
}

TEST_F(TargetSynthesisTest, NativeRuntimeControlledPhaseStaysUntouched) {
  auto moduleOp = mlir::parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @main(%theta: f64) -> (!qco.qubit, !qco.qubit) {
        %c = qco.static 0 : !qco.qubit
        %q = qco.static 1 : !qco.qubit
        %c1, %q1 = qco.ctrl(%c) targets(%arg = %q) {
          %p = qco.p(%theta) %arg : !qco.qubit
          qco.yield %p : !qco.qubit
        } : ({!qco.qubit}, {!qco.qubit})
        return %c1, %q1 : !qco.qubit, !qco.qubit
      }
    }
  )mlir",
                                                    context.get());
  ASSERT_TRUE(moduleOp);
  const auto target = valid(
      Target::create(2, Connectivity::allToAll(),
                     NativeOperations::fromOperations({
                         valid(OperationCapability::create(
                             "p", OperationCapability::Arity::variadic(2), 1)),
                     })));
  auto controlled = *mainFunction(*moduleOp).getOps<CtrlOp>().begin();
  mlir::qco::NativeCostAnalysis costs(2023);
  EXPECT_EQ(costs.operationCost(controlled, target,
                                std::array<Target::SiteId, 2>{0, 1}),
            1U);
  attachTestEnvironment(*moduleOp, target);
  const auto before = printModule(*moduleOp);
  ASSERT_TRUE(mlir::succeeded(runTargetPass(
      *moduleOp, target, mlir::qco::createTargetNativeSynthesis())));
  EXPECT_EQ(printModule(*moduleOp), before);
  ASSERT_TRUE(mlir::succeeded(runTargetPass(
      *moduleOp, target, mlir::qco::createVerifyTargetConformance())));
}

TEST_F(TargetSynthesisTest,
       UnsupportedRuntimeControlledBodyPreservesNormalizedIR) {
  auto moduleOp = mlir::parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @main(%theta: f64) -> (!qco.qubit, !qco.qubit) {
        %c = qco.static 0 : !qco.qubit
        %q = qco.static 1 : !qco.qubit
        %c1, %q1 = qco.ctrl(%c) targets(%arg = %q) {
          %angle = arith.negf %theta : f64
          %r = qco.r(%angle, %angle) %arg : !qco.qubit
          qco.yield %r : !qco.qubit
        } : ({!qco.qubit}, {!qco.qubit})
        return %c1, %q1 : !qco.qubit, !qco.qubit
      }
    }
  )mlir",
                                                    context.get());
  ASSERT_TRUE(moduleOp);
  const auto target = makeUCxTarget();
  attachTestEnvironment(*moduleOp, target);
  // Phase preparation may move eager scalar producers before synthesis fails.
  auto normalized = OwningOpRef<ModuleOp>(moduleOp->clone());
  ASSERT_TRUE(mlir::succeeded(mlir::mqt::normalizeGlobalPhases(*normalized)));
  const auto diagnostics =
      expectFailure(*moduleOp, mlir::qco::createTargetNativeSynthesis());
  EXPECT_NE(diagnostics.find("unitary matrix is not available"),
            std::string::npos);
  EXPECT_EQ(printModule(*moduleOp), printModule(*normalized));
  EXPECT_TRUE(mlir::succeeded(mlir::verify(*moduleOp)));
  EXPECT_TRUE(mlir::succeeded(mlir::qco::verifyLinearity(*moduleOp)));
}

TEST_F(TargetSynthesisTest, SingleQubitSynthesisNeedsNoEntangler) {
  const auto rotation = [](QCOProgramBuilder& builder) {
    auto qubit = builder.staticQubit(0);
    qubit = builder.ry(0.123, qubit);
    builder.gphase(0.25);
    return llvm::SmallVector<Value>{};
  };
  auto expected = build(rotation);
  auto synthesized = build(rotation);
  const auto target = valid(
      Target::create(1, Connectivity::allToAll(),
                     NativeOperations::fromOperations({
                         valid(OperationCapability::create("sx", 1, 0)),
                         valid(OperationCapability::create("x", 1, 0)),
                         valid(OperationCapability::create("rz", 1, 1)),
                         valid(OperationCapability::create("gphase", 0, 1)),
                     })));

  ASSERT_TRUE(mlir::succeeded(mlir::verify(*synthesized)));
  ASSERT_TRUE(mlir::succeeded(runTargetPass(
      *synthesized, target, mlir::qco::createTargetNativeSynthesis())));
  ASSERT_TRUE(mlir::succeeded(mlir::verify(*synthesized)));
  ASSERT_TRUE(mlir::succeeded(runTargetPass(
      *synthesized, target, mlir::qco::createVerifyTargetConformance())));
  expectEquivalent(expected, synthesized);
}

TEST_F(TargetSynthesisTest, FusionPhasePreservesFollowingControlSite) {
  auto moduleOp = mlir::parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @main() -> (!qco.qubit, !qco.qubit) {
        %c = qco.static 0 : !qco.qubit
        %q = qco.static 1 : !qco.qubit
        %c1, %q1 = qco.ctrl(%c) targets(%arg = %q) {
          %x = qco.x %arg : !qco.qubit
          %y = qco.y %x : !qco.qubit
          qco.yield %y : !qco.qubit
        } : ({!qco.qubit}, {!qco.qubit})
        %c2 = qco.h %c1 : !qco.qubit
        return %c2, %q1 : !qco.qubit, !qco.qubit
      }
    }
  )mlir",
                                                    context.get());
  ASSERT_TRUE(moduleOp);
  OwningOpRef<ModuleOp> original = moduleOp->clone();
  const auto target = valid(
      Target::create(2, Connectivity::allToAll(),
                     NativeOperations::fromOperations({
                         valid(OperationCapability::create(
                             "u", OperationCapability::Arity::variadic(1), 3)),
                         valid(OperationCapability::create("gphase", 0, 1)),
                     })));
  ASSERT_TRUE(mlir::succeeded(runTargetPass(
      *moduleOp, target, mlir::qco::createTargetNativeSynthesis())));
  ASSERT_TRUE(mlir::succeeded(mlir::verify(*moduleOp)));
  ASSERT_TRUE(mlir::succeeded(mlir::qco::verifyLinearity(*moduleOp)));
  ASSERT_TRUE(mlir::succeeded(runTargetPass(
      *moduleOp, target, mlir::qco::createVerifyTargetConformance())));
  expectEquivalent(original, moduleOp);
}

TEST_F(TargetSynthesisTest, TargetNativeSynthesisRestoresControlledU2) {
  auto moduleOp = mlir::parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @main(%theta: f64) -> (!qco.qubit, !qco.qubit) {
        %c = qco.static 0 : !qco.qubit
        %q = qco.static 1 : !qco.qubit
        %c1, %q1 = qco.ctrl(%c) targets(%arg = %q) {
          %phi = arith.constant 3.750000e-01 : f64
          %rotated = qco.u2(%phi, %theta) %arg : !qco.qubit
          qco.yield %rotated : !qco.qubit
        } : ({!qco.qubit}, {!qco.qubit})
        return %c1, %q1 : !qco.qubit, !qco.qubit
      }
    }
  )mlir",
                                                    context.get());
  ASSERT_TRUE(moduleOp);
  const auto target = valid(Target::create(
      2, Connectivity::allToAll(),
      NativeOperations::fromOperations({
          valid(OperationCapability::create(
              "cu3", 2, 3, {valid(SiteTuple::create({0, 1}))}, std::nullopt,
              std::nullopt, {std::numbers::pi / 2., 0.375, std::nullopt})),
      })));
  auto controlled = *mainFunction(*moduleOp).getOps<CtrlOp>().begin();
  mlir::qco::NativeCostAnalysis costs(2023);
  EXPECT_EQ(costs.operationCost(controlled, target,
                                std::array<Target::SiteId, 2>{0, 1}),
            1U);
  EXPECT_FALSE(costs.operationCost(controlled, target,
                                   std::array<Target::SiteId, 2>{1, 0}));
  ASSERT_TRUE(mlir::succeeded(runTargetPass(
      *moduleOp, target, mlir::qco::createTargetNativeSynthesis())));
  EXPECT_EQ(countOps<CtrlOp>(*moduleOp), 1U);
  EXPECT_EQ(countOps<UOp>(*moduleOp), 1U);
  EXPECT_EQ(countOps<mlir::qco::U2Op>(*moduleOp), 0U);
  EXPECT_EQ(countOps<mlir::math::Atan2Op>(*moduleOp), 0U);
  EXPECT_TRUE(mlir::succeeded(runTargetPass(
      *moduleOp, target, mlir::qco::createVerifyTargetConformance())));
}

TEST_F(TargetSynthesisTest, RuntimeSingleQubitSynthesisNeedsNoEntangler) {
  auto moduleOp = mlir::parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @main(%theta: f64) -> !qco.qubit {
        %q0 = qco.static 0 : !qco.qubit
        %q1 = qco.ry(%theta) %q0 : !qco.qubit
        return %q1 : !qco.qubit
      }
    }
  )mlir",
                                                    context.get());
  ASSERT_TRUE(moduleOp);
  const auto target = valid(
      Target::create(1, Connectivity::allToAll(),
                     NativeOperations::fromOperations(
                         {valid(OperationCapability::create("u", 1, 3))})));

  ASSERT_TRUE(mlir::succeeded(runTargetPass(
      *moduleOp, target, mlir::qco::createTargetNativeSynthesis())));
  ASSERT_TRUE(mlir::succeeded(mlir::verify(*moduleOp)));
  EXPECT_EQ(countOps<RYOp>(*moduleOp), 0U);
  ASSERT_TRUE(mlir::succeeded(runTargetPass(
      *moduleOp, target, mlir::qco::createVerifyTargetConformance())));
}

TEST_F(TargetSynthesisTest, TwoQubitSynthesisRequiresEntangler) {
  auto moduleOp = build([](QCOProgramBuilder& builder) {
    auto input0 = builder.staticQubit(0);
    auto input1 = builder.staticQubit(1);
    [[maybe_unused]] auto [q0, q1] = builder.cx(input0, input1);
    return llvm::SmallVector<Value>{};
  });
  const auto target = valid(
      Target::create(2, Connectivity::allToAll(),
                     NativeOperations::fromOperations(
                         {valid(OperationCapability::create("u", 1, 3))})));
  attachTestEnvironment(*moduleOp, target);
  ASSERT_TRUE(mlir::succeeded(mlir::verify(*moduleOp)));
  const auto before = printModule(*moduleOp);

  const auto diagnostics =
      expectFailure(*moduleOp, mlir::qco::createTargetNativeSynthesis());

  EXPECT_NE(diagnostics.find("no usable two-qubit entangler"),
            std::string::npos)
      << diagnostics;
  EXPECT_EQ(printModule(*moduleOp), before);
  EXPECT_TRUE(mlir::succeeded(mlir::verify(*moduleOp)));
}

TEST(TargetSynthesisPassContract, LoadsMathDialectForRuntimeSynthesis) {
  mlir::DialectRegistry registry;
  registry.insert<mlir::qco::QCODialect, mlir::mqt::MQTDialect,
                  mlir::func::FuncDialect>();
  mlir::MLIRContext context(registry);
  context.getOrLoadDialect<mlir::mqt::MQTDialect>();
  auto moduleOp = mlir::parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @main(%theta: f64) -> !qco.qubit {
        %q0 = qco.static 0 : !qco.qubit
        %q1 = qco.rz(%theta) %q0 : !qco.qubit
        return %q1 : !qco.qubit
      }
    }
  )mlir",
                                                    &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(mlir::succeeded(mlir::verify(*moduleOp)));
  const auto target = valid(
      Target::create(2, Connectivity::allToAll(),
                     NativeOperations::fromOperations({
                         valid(OperationCapability::create("r", 1, 2)),
                         valid(OperationCapability::create("cx", 2, 0)),
                         valid(OperationCapability::create("gphase", 0, 1)),
                     })));

  EXPECT_EQ(context.getLoadedDialect<mlir::math::MathDialect>(), nullptr);
  ASSERT_TRUE(mlir::succeeded(runTargetPass(
      *moduleOp, target, mlir::qco::createTargetNativeSynthesis())));
  EXPECT_EQ(countOps<RZOp>(*moduleOp), 0U);
  EXPECT_GT(countOps<mlir::qco::ROp>(*moduleOp), 0U);
  EXPECT_TRUE(mlir::succeeded(mlir::verify(*moduleOp)));
  EXPECT_TRUE(mlir::succeeded(runTargetPass(
      *moduleOp, target, mlir::qco::createVerifyTargetConformance())));
}

TEST_F(TargetSynthesisTest, DenseUnitaryHasAsymmetricTwoQubitDDSemantics) {
  const auto denseCx = [](QCOProgramBuilder& builder) {
    auto q0 = builder.staticQubit(0);
    auto q1 = builder.staticQubit(1);
    builder.unitary(ValueRange{q0, q1}, denseMatrix(builder, 4, CX_MATRIX));
    return llvm::SmallVector<Value>{};
  };
  const auto cxReference = [](QCOProgramBuilder& builder) {
    const auto q0Input = builder.staticQubit(0);
    const auto q1Input = builder.staticQubit(1);
    [[maybe_unused]] auto [q0, q1] = builder.cx(q0Input, q1Input);
    return llvm::SmallVector<Value>{};
  };
  auto expected = build(cxReference);
  auto actual = build(denseCx);

  ASSERT_TRUE(mlir::succeeded(mlir::verify(*actual)));
  expectEquivalent(expected, actual);
}

TEST_F(TargetSynthesisTest,
       TargetNativeSynthesisLowersDenseOneAndTwoQubitMatrices) {
  const auto denseX = [](QCOProgramBuilder& builder) {
    const auto qubit = builder.staticQubit(0);
    builder.unitary(ValueRange{qubit}, denseMatrix(builder, 2, X_MATRIX));
    return llvm::SmallVector<Value>{};
  };
  const auto xReference = [](QCOProgramBuilder& builder) {
    auto qubit = builder.staticQubit(0);
    qubit = builder.x(qubit);
    return llvm::SmallVector<Value>{};
  };
  auto expectedX = build(xReference);
  auto synthesizedX = build(denseX);
  const auto target = makeUCxTarget();

  ASSERT_TRUE(mlir::succeeded(runTargetPass(
      *synthesizedX, target, mlir::qco::createTargetNativeSynthesis())));
  EXPECT_EQ(countOps<UnitaryOp>(*synthesizedX), 0U);
  ASSERT_TRUE(mlir::succeeded(runTargetPass(
      *synthesizedX, target, mlir::qco::createVerifyTargetConformance())));
  expectEquivalent(expectedX, synthesizedX);

  const auto denseCx = [](QCOProgramBuilder& builder) {
    auto q0 = builder.staticQubit(0);
    auto q1 = builder.staticQubit(1);
    builder.unitary(ValueRange{q0, q1}, denseMatrix(builder, 4, CX_MATRIX));
    return llvm::SmallVector<Value>{};
  };
  const auto cxReference = [](QCOProgramBuilder& builder) {
    const auto q0Input = builder.staticQubit(0);
    const auto q1Input = builder.staticQubit(1);
    [[maybe_unused]] auto [q0, q1] = builder.cx(q0Input, q1Input);
    return llvm::SmallVector<Value>{};
  };
  auto expectedCx = build(cxReference);
  auto synthesizedCx = build(denseCx);

  ASSERT_TRUE(mlir::succeeded(runTargetPass(
      *synthesizedCx, target, mlir::qco::createTargetNativeSynthesis())));
  EXPECT_EQ(countOps<UnitaryOp>(*synthesizedCx), 0U);
  ASSERT_TRUE(mlir::succeeded(runTargetPass(
      *synthesizedCx, target, mlir::qco::createVerifyTargetConformance())));
  expectEquivalent(expectedCx, synthesizedCx);
}

TEST_F(TargetSynthesisTest, TargetNativeSynthesisPreservesNativeSwap) {
  auto module = build([](QCOProgramBuilder& builder) {
    const auto q0Input = builder.staticQubit(0);
    const auto q1Input = builder.staticQubit(1);
    [[maybe_unused]] auto [q0, q1] = builder.swap(q0Input, q1Input);
    return llvm::SmallVector<Value>{};
  });
  const auto swapTarget = valid(
      Target::create(2, Connectivity::allToAll(),
                     NativeOperations::fromOperations(
                         {valid(OperationCapability::create("swap", 2, 0))})));
  ASSERT_FALSE(swapTarget.synthesisBasis());
  attachTestEnvironment(*module, swapTarget);
  const auto before = printModule(*module);

  ASSERT_TRUE(mlir::succeeded(runTargetPass(
      *module, swapTarget, mlir::qco::createTargetNativeSynthesis())));
  ASSERT_TRUE(mlir::succeeded(runTargetPass(
      *module, swapTarget, mlir::qco::createVerifyTargetConformance())));
  EXPECT_EQ(countOps<SWAPOp>(*module), 1U);
  EXPECT_EQ(printModule(*module), before);
}

TEST_F(TargetSynthesisTest, TargetNativeSynthesisPreservesNativeGlobalPhase) {
  const auto phasedX = [](QCOProgramBuilder& builder) {
    auto qubit = builder.staticQubit(0);
    qubit = builder.x(qubit);
    builder.gphase(0.25);
    return llvm::SmallVector<Value>{};
  };
  auto expected = build(phasedX);
  auto synthesized = build(phasedX);
  const auto target = valid(
      Target::create(1, Connectivity::allToAll(),
                     NativeOperations::fromOperations({
                         valid(OperationCapability::create("x", 1, 0)),
                         valid(OperationCapability::create("gphase", 0, 1)),
                     })));

  ASSERT_TRUE(mlir::succeeded(runTargetPass(
      *synthesized, target, mlir::qco::createTargetNativeSynthesis())));
  EXPECT_EQ(countOps<GPhaseOp>(*synthesized), 1U);
  ASSERT_TRUE(mlir::succeeded(runTargetPass(
      *synthesized, target, mlir::qco::createVerifyTargetConformance())));
  expectEquivalent(expected, synthesized);
}

TEST_F(TargetSynthesisTest,
       TargetNativeSynthesisDropsOnlyEntryPointGlobalPhase) {
  auto module = mlir::parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func private @helper() {
        %helper_phase = arith.constant 0.5 : f64
        qco.gphase(%helper_phase)
        %q = qco.static 0 : !qco.qubit
        %p = qco.p(%helper_phase) %q : !qco.qubit
        qco.sink %p : !qco.qubit
        return
      }
      func.func @main() {
        %entry_phase = arith.constant 0.25 : f64
        qco.gphase(%entry_phase)
        %q = qco.static 0 : !qco.qubit
        %p = qco.p(%entry_phase) %q : !qco.qubit
        qco.sink %p : !qco.qubit
        return
      }
    }
  )mlir",
                                                  context.get());
  ASSERT_TRUE(module);
  auto functions = llvm::to_vector(module->getOps<mlir::func::FuncOp>());
  ASSERT_EQ(functions.size(), 2U);
  mlir::mqt::setEntryPoint(functions[1]);
  const auto target =
      valid(Target::create(1, Connectivity::allToAll(),
                           NativeOperations::fromOperations({
                               valid(OperationCapability::create("rz", 1, 1)),
                               valid(OperationCapability::create("sx", 1, 0)),
                           })));

  ASSERT_TRUE(mlir::succeeded(runTargetPass(
      *module, target, mlir::qco::createTargetNativeSynthesis())));
  EXPECT_EQ(countOps<GPhaseOp>(*module), 1U);
  auto helperPhases = llvm::to_vector(functions[0].getOps<GPhaseOp>());
  ASSERT_EQ(helperPhases.size(), 1U);
  // P(theta) contributes theta/2 when lowered to RZ(theta).
  EXPECT_EQ(mlir::mqt::valueToDouble(helperPhases.front().getTheta()), 0.75);
  EXPECT_EQ(llvm::range_size(functions[1].getOps<GPhaseOp>()), 0U);
}

TEST_F(TargetSynthesisTest,
       TargetNativeSynthesisHandlesClassicalScopeGlobalPhases) {
  auto original = mlir::parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @main(%condition: i1, %theta: f64, %bound: index) attributes {mqt.entry_point} {
        %c0 = arith.constant 0 : index
        %c1 = arith.constant 1 : index
        %q = qco.static 0 : !qco.qubit
        %f = scf.for %i = %c0 to %bound step %c1 iter_args(%a = %q) -> (!qco.qubit) {
          qco.gphase(%theta)
          %p = qco.p(%theta) %a : !qco.qubit
          scf.yield %p : !qco.qubit
        }
        %w = scf.while (%a = %f) : (!qco.qubit) -> (!qco.qubit) {
          qco.gphase(%theta)
          scf.condition(%condition) %a : !qco.qubit
        } do {
        ^bb0(%a: !qco.qubit):
          %p = qco.p(%theta) %a : !qco.qubit
          scf.yield %p : !qco.qubit
        }
        %b = qco.if %condition args(%a = %w) -> (!qco.qubit) {
          qco.gphase(%theta)
          %p = qco.p(%theta) %a : !qco.qubit
          qco.yield %p : !qco.qubit
        } else args(%a = %w) {
          qco.yield %a : !qco.qubit
        }
        %s = qco.index_switch %bound -> (!qco.qubit)
        case 0 args(%a = %b) {
          qco.gphase(%theta)
          %p = qco.p(%theta) %a : !qco.qubit
          qco.yield %p : !qco.qubit
        }
        default args(%a = %b) {
          qco.yield %a : !qco.qubit
        }
        qco.sink %s : !qco.qubit
        return
      }
    }
  )mlir",
                                                    context.get());
  ASSERT_TRUE(original);
  ASSERT_TRUE(mlir::succeeded(mlir::qco::verifyLinearity(*original)));
  for (const bool nativePhase : {false, true}) {
    SCOPED_TRACE(nativePhase);
    std::vector operations{valid(OperationCapability::create("r", 1, 2))};
    if (nativePhase) {
      operations.push_back(valid(OperationCapability::create("gphase", 0, 1)));
    }
    const auto target =
        valid(Target::create(1, Connectivity::allToAll(),
                             NativeOperations::fromOperations(operations)));
    auto moduleOp = OwningOpRef<ModuleOp>(original->clone());
    ASSERT_TRUE(mlir::succeeded(runTargetPass(
        *moduleOp, target, mlir::qco::createTargetNativeSynthesis())));
    EXPECT_EQ(countOps<GPhaseOp>(*moduleOp) != 0, nativePhase);
    EXPECT_EQ(countOps<POp>(*moduleOp), 0U);
    EXPECT_EQ(countOps<mlir::scf::ForOp>(*moduleOp), 1U);
    EXPECT_EQ(countOps<mlir::scf::WhileOp>(*moduleOp), 1U);
    EXPECT_EQ(countOps<mlir::qco::IfOp>(*moduleOp), 1U);
    EXPECT_EQ(countOps<mlir::qco::IndexSwitchOp>(*moduleOp), 1U);
    ASSERT_TRUE(mlir::succeeded(mlir::verify(*moduleOp)));
    ASSERT_TRUE(mlir::succeeded(mlir::qco::verifyLinearity(*moduleOp)));
    ASSERT_TRUE(mlir::succeeded(runTargetPass(
        *moduleOp, target, mlir::qco::createVerifyTargetConformance())));
  }
}

TEST_F(TargetSynthesisTest,
       TargetNativeSynthesisPreservesUnextractedModifierPhase) {
  auto moduleOp = mlir::parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @main(%exponent: f64) attributes {mqt.entry_point} {
        %theta = arith.constant 0.371 : f64
        %q = qco.static 0 : !qco.qubit
        %p = qco.pow(%exponent) (%a = %q) {
          %x = qco.x %a : !qco.qubit
          qco.gphase(%theta)
          qco.yield %x : !qco.qubit
        } : {!qco.qubit} -> {!qco.qubit}
        qco.sink %p : !qco.qubit
        return
      }
    }
  )mlir",
                                                    context.get());
  ASSERT_TRUE(moduleOp);
  const auto target = valid(
      Target::create(1, Connectivity::allToAll(),
                     NativeOperations::fromOperations(
                         {valid(OperationCapability::create("u", 1, 3))})));
  attachTestEnvironment(*moduleOp, target);
  const auto before = printModule(*moduleOp);
  const auto diagnostics =
      expectFailure(*moduleOp, mlir::qco::createTargetNativeSynthesis());
  EXPECT_NE(diagnostics.find("unitary matrix is not available"),
            std::string::npos);
  EXPECT_EQ(printModule(*moduleOp), before);
  EXPECT_EQ(countOps<GPhaseOp>(*moduleOp), 1U);
  EXPECT_TRUE(mlir::succeeded(mlir::verify(*moduleOp)));
  EXPECT_TRUE(mlir::succeeded(mlir::qco::verifyLinearity(*moduleOp)));
}

TEST_F(TargetSynthesisTest,
       SingleQubitFusionPreservesControlledGlobalPhaseSemantics) {
  const auto controlledPhase = [](QCOProgramBuilder& builder) {
    auto control = builder.staticQubit(0);
    static_cast<void>(builder.cgphase(0.25, control));
    return llvm::SmallVector<Value>{};
  };
  auto expected = build(controlledPhase);
  auto optimized = build(controlledPhase);
  ASSERT_TRUE(mlir::succeeded(mlir::verify(*optimized)));
  ASSERT_TRUE(mlir::succeeded(mlir::qco::verifyLinearity(*optimized)));
  mlir::qco::FuseSingleQubitUnitaryRunsOptions options;
  options.basis = "u";

  ASSERT_TRUE(mlir::succeeded(runPass(
      *optimized, mlir::qco::createFuseSingleQubitUnitaryRuns(options))));
  ASSERT_TRUE(mlir::succeeded(mlir::verify(*optimized)));
  ASSERT_TRUE(mlir::succeeded(mlir::qco::verifyLinearity(*optimized)));
  EXPECT_EQ(countOps<CtrlOp>(*optimized), 0U);
  expectEquivalent(expected, optimized);
}

TEST_F(TargetSynthesisTest,
       TargetNativeSynthesisPreservesControlledGlobalPhaseSemantics) {
  const auto controlledPhase = [](QCOProgramBuilder& builder) {
    auto control = builder.staticQubit(0);
    control = builder.cgphase(0.25, control);
    static_cast<void>(control);
    return llvm::SmallVector<Value>{};
  };
  auto expected = build(controlledPhase);
  auto synthesized = build(controlledPhase);
  const auto target = valid(
      Target::create(1, Connectivity::allToAll(),
                     NativeOperations::fromOperations(
                         {valid(OperationCapability::create("p", 1, 1))})));

  ASSERT_TRUE(mlir::succeeded(runTargetPass(
      *synthesized, target, mlir::qco::createTargetNativeSynthesis())));
  EXPECT_EQ(countOps<GPhaseOp>(*synthesized), 0U);
  EXPECT_EQ(countOps<CtrlOp>(*synthesized), 0U);
  EXPECT_EQ(countOps<POp>(*synthesized), 1U);
  ASSERT_TRUE(mlir::succeeded(runTargetPass(
      *synthesized, target, mlir::qco::createVerifyTargetConformance())));
  expectEquivalent(expected, synthesized);
}

TEST_F(TargetSynthesisTest, SymmetricLociPreserveLocalFrames) {
  for (const bool pauli : {false, true}) {
    SCOPED_TRACE(pauli);
    auto expected = build([&](QCOProgramBuilder& builder) {
      auto q0 = builder.staticQubit(0);
      auto q1 = builder.staticQubit(1);
      if (pauli) {
        std::tie(q0, q1) = builder.rzz(.371, q0, q1);
      } else {
        std::tie(q0, q1) = builder.swap(q0, q1);
      }
      builder.sink(builder.h(q0));
      builder.sink(q1);
      return llvm::SmallVector<Value>{};
    });
    std::optional<size_t> rotations;
    for (const bool reverse : {false, true}) {
      SCOPED_TRACE(reverse);
      auto synthesized = OwningOpRef<ModuleOp>(expected->clone());
      const auto target = valid(Target::create(
          2, Connectivity::fromCouplings({{0, 1}}),
          NativeOperations::fromOperations({
              valid(OperationCapability::create("r", 1, 2)),
              valid(OperationCapability::create(
                  "cz", 2, 0,
                  {
                      valid(SiteTuple::create(
                          reverse ? std::vector<Target::SiteId>{1, 0}
                                  : std::vector<Target::SiteId>{0, 1})),
                  })),
              valid(OperationCapability::create("gphase", 0, 1)),
          })));
      ASSERT_TRUE(mlir::succeeded(runTargetPass(
          *synthesized, target, mlir::qco::createTargetNativeSynthesis())));
      ASSERT_TRUE(mlir::succeeded(
          runPass(*synthesized, mlir::qco::createVerifyTargetConformance())));
      const auto count = countOps<mlir::qco::ROp>(*synthesized);
      if (rotations) {
        EXPECT_EQ(count, *rotations);
      }
      rotations = count;
      expectEquivalent(expected, synthesized);
    }
  }
}

TEST_F(TargetSynthesisTest, TargetNativeSynthesisUsesHomogeneousCapability) {
  const auto swap = [](QCOProgramBuilder& builder) {
    const auto q0Input = builder.staticQubit(0);
    const auto q1Input = builder.staticQubit(1);
    [[maybe_unused]] auto [q0, q1] = builder.swap(q0Input, q1Input);
    return llvm::SmallVector<Value>{};
  };
  auto expected = build(swap);
  auto synthesized = build(swap);
  const auto target = valid(
      Target::create(2, Connectivity::allToAll(),
                     NativeOperations::fromOperations({
                         valid(OperationCapability::create("u", 1, 3)),
                         valid(OperationCapability::create("cz", 2, 0)),
                         valid(OperationCapability::create("gphase", 0, 1)),
                     })));
  ASSERT_TRUE(target.synthesisBasis());
  ASSERT_EQ(target.synthesisBasis()->entangler->gate, Target::GateKind::CZ);

  ASSERT_TRUE(mlir::succeeded(runTargetPass(
      *synthesized, target, mlir::qco::createTargetNativeSynthesis())));
  EXPECT_EQ(countOps<SWAPOp>(*synthesized), 0U);
  EXPECT_GT(countOps<CtrlOp>(*synthesized), 0U);
  ASSERT_TRUE(mlir::succeeded(runTargetPass(
      *synthesized, target, mlir::qco::createVerifyTargetConformance())));
  ASSERT_TRUE(mlir::succeeded(mlir::verify(*synthesized)));
  expectEquivalent(expected, synthesized);
}

TEST_F(TargetSynthesisTest, UnrestrictedTargetOptimizesNativeBlocks) {
  const auto circuit = [](QCOProgramBuilder& builder) {
    auto q0Input = builder.staticQubit(0);
    auto q1Input = builder.staticQubit(1);
    auto [q0, q1] = builder.cx(q0Input, q1Input);
    std::tie(q0, q1) = builder.cx(q0, q1);
    std::tie(q0, q1) = builder.cx(q0, q1);
    q0 = builder.h(q0);
    builder.gphase(0.25);
    return llvm::SmallVector<Value>{};
  };
  auto expected = build(circuit);
  auto synthesized = build(circuit);
  const auto permissive = valid(Target::create(
      2, Connectivity::allToAll(), NativeOperations::unrestricted()));

  ASSERT_TRUE(mlir::succeeded(runTargetPass(
      *synthesized, permissive, mlir::qco::createTargetNativeSynthesis())));
  ASSERT_TRUE(mlir::succeeded(runTargetPass(
      *synthesized, permissive, mlir::qco::createVerifyTargetConformance())));
  size_t entanglers = 0;
  synthesized->walk(
      [&](mlir::qco::UnitaryOpInterface op) { entanglers += op.isTwoQubit(); });
  EXPECT_EQ(entanglers, 1U);
  expectEquivalent(expected, synthesized);
}

TEST_F(TargetSynthesisTest, NativePowShellHidesItsImplementationBody) {
  auto module = build([](QCOProgramBuilder& builder) {
    auto qubit = builder.staticQubit(0);
    qubit = builder.pow(2.0, qubit,
                        [&](Value argument) { return builder.h(argument); });
    return llvm::SmallVector<Value>{};
  });
  const auto powOnly = valid(
      Target::create(1, Connectivity::allToAll(),
                     NativeOperations::fromOperations(
                         {valid(OperationCapability::create("pow", 1, 1))})));
  ASSERT_FALSE(powOnly.synthesisBasis());
  attachTestEnvironment(*module, powOnly);
  const auto before = printModule(*module);

  ASSERT_TRUE(mlir::succeeded(runTargetPass(
      *module, powOnly, mlir::qco::createTargetNativeSynthesis())));
  ASSERT_TRUE(mlir::succeeded(runTargetPass(
      *module, powOnly, mlir::qco::createVerifyTargetConformance())));
  EXPECT_EQ(printModule(*module), before);
}

TEST_F(TargetSynthesisTest, RejectsUnsupportedMultiTargetControlShell) {
  auto moduleOp = mlir::parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @main() {
        %q0 = qco.static 0 : !qco.qubit
        %q1 = qco.static 1 : !qco.qubit
        %r0, %r1 = "qco.ctrl"(%q0, %q1) <{
          operandSegmentSizes = array<i32: 0, 2>,
          resultSegmentSizes = array<i32: 0, 2>
        }> ({
        ^bb0(%a: !qco.qubit, %b: !qco.qubit):
          %c, %t = qco.ctrl(%b) targets(%x = %a) {
            %flipped = qco.x %x : !qco.qubit
            qco.yield %flipped : !qco.qubit
          } : ({!qco.qubit}, {!qco.qubit})
          qco.yield %t, %c : !qco.qubit, !qco.qubit
        }) : (!qco.qubit, !qco.qubit) -> (!qco.qubit, !qco.qubit)
        qco.sink %r0 : !qco.qubit
        qco.sink %r1 : !qco.qubit
        return
      }
    }
  )mlir",
                                                    context.get());
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(mlir::succeeded(mlir::verify(*moduleOp)));
  ASSERT_TRUE(mlir::succeeded(mlir::qco::verifyLinearity(*moduleOp)));
  const auto target = makeUCxTarget();
  const auto diagnostics = expectTargetFailure(
      *moduleOp, target, mlir::qco::createTargetNativeSynthesis());
  EXPECT_NE(diagnostics.find("unitary matrix is not available"),
            std::string::npos);
}

TEST_F(TargetSynthesisTest, MissingBasisIsDiagnosedOnlyWhenLoweringIsNeeded) {
  const auto hOnly = valid(
      Target::create(1, Connectivity::allToAll(),
                     NativeOperations::fromOperations(
                         {valid(OperationCapability::create("h", 1, 0))})));
  ASSERT_FALSE(hOnly.synthesisBasis());

  auto supported = build([](QCOProgramBuilder& builder) {
    auto qubit = builder.staticQubit(0);
    qubit = builder.h(qubit);
    return llvm::SmallVector<Value>{};
  });
  attachTestEnvironment(*supported, hOnly);
  const auto before = printModule(*supported);
  ASSERT_TRUE(mlir::succeeded(runTargetPass(
      *supported, hOnly, mlir::qco::createTargetNativeSynthesis())));
  ASSERT_TRUE(mlir::succeeded(runTargetPass(
      *supported, hOnly, mlir::qco::createVerifyTargetConformance())));
  EXPECT_EQ(printModule(*supported), before);

  auto unsupported = build([](QCOProgramBuilder& builder) {
    auto qubit = builder.staticQubit(0);
    qubit = builder.x(qubit);
    return llvm::SmallVector<Value>{};
  });
  const auto diagnostics = expectTargetFailure(
      *unsupported, hOnly, mlir::qco::createTargetNativeSynthesis());
  EXPECT_NE(diagnostics.find("target-native synthesis cannot lower operation "
                             "'qco.x'"),
            std::string::npos)
      << diagnostics;
  EXPECT_NE(diagnostics.find("no usable synthesis basis"), std::string::npos)
      << diagnostics;
}

TEST_F(TargetSynthesisTest, SupportedRuntimeParameterizedGateStaysUntouched) {
  auto module = mlir::parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @main(%theta: f64) -> (!qco.qubit, !qco.qubit) {
        %q0 = qco.static 0 : !qco.qubit
        %q1 = qco.static 1 : !qco.qubit
        %q2, %q3 = qco.rxx(%theta) %q0, %q1 : !qco.qubit, !qco.qubit
        %q4 = qco.rx(%theta) %q2 : !qco.qubit
        %q5 = qco.h %q3 : !qco.qubit
        return %q4, %q5 : !qco.qubit, !qco.qubit
      }
    }
  )mlir",
                                                  context.get());
  ASSERT_TRUE(module);
  const auto target =
      valid(Target::create(2, Connectivity::allToAll(),
                           NativeOperations::fromOperations({
                               valid(OperationCapability::create("u", 1, 3)),
                               valid(OperationCapability::create("rxx", 2, 1)),
                               valid(OperationCapability::create("rx", 1, 1)),
                               valid(OperationCapability::create("h", 1, 0)),
                           })));
  attachTestEnvironment(*module, target);
  const auto before = printModule(*module);

  ASSERT_TRUE(mlir::succeeded(runTargetPass(
      *module, target, mlir::qco::createTargetNativeSynthesis())));
  ASSERT_TRUE(mlir::succeeded(runTargetPass(
      *module, target, mlir::qco::createVerifyTargetConformance())));
  EXPECT_EQ(printModule(*module), before);
}

TEST_F(TargetSynthesisTest,
       RuntimeRxxUsesReverseNativeTupleWithoutSynthesisBasis) {
  auto module = mlir::parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @main(%theta: f64) -> (!qco.qubit, !qco.qubit) {
        %q0 = qco.static 0 : !qco.qubit
        %q1 = qco.static 1 : !qco.qubit
        %q2, %q3 = qco.rxx(%theta) %q0, %q1 : !qco.qubit, !qco.qubit
        return %q2, %q3 : !qco.qubit, !qco.qubit
      }
    }
  )mlir",
                                                  context.get());
  ASSERT_TRUE(module);
  const auto target = makeOneWayRxxTarget();
  ASSERT_FALSE(target.synthesisBasis());

  ASSERT_TRUE(mlir::succeeded(runTargetPass(
      *module, target, mlir::qco::createTargetNativeSynthesis())));
  ASSERT_TRUE(mlir::succeeded(runTargetPass(
      *module, target, mlir::qco::createVerifyTargetConformance())));
  ASSERT_TRUE(mlir::succeeded(mlir::verify(*module)));

  RXXOp rxx;
  module->walk([&](RXXOp candidate) { rxx = candidate; });
  ASSERT_TRUE(rxx);
  auto unitary = mlir::cast<mlir::qco::UnitaryOpInterface>(rxx.getOperation());
  auto input0 = unitary.getInputQubit(0).getDefiningOp<mlir::qco::StaticOp>();
  auto input1 = unitary.getInputQubit(1).getDefiningOp<mlir::qco::StaticOp>();
  ASSERT_TRUE(input0);
  ASSERT_TRUE(input1);
  EXPECT_EQ(input0.getIndex(), 1U);
  EXPECT_EQ(input1.getIndex(), 0U);

  auto returnOp = mlir::cast<mlir::func::ReturnOp>(
      mainFunction(*module).getBody().front().getTerminator());
  EXPECT_EQ(returnOp.getOperand(0), unitary.getOutputQubit(1));
  EXPECT_EQ(returnOp.getOperand(1), unitary.getOutputQubit(0));
}

TEST_F(TargetSynthesisTest, FoldedCliffordAngleUsesNumericalSynthesis) {
  auto expected = build([](QCOProgramBuilder& builder) {
    auto quarter = builder.floatConstant(std::numbers::pi / 4.);
    auto angle = mlir::arith::AddFOp::create(builder, builder.getLoc(), quarter,
                                             quarter);
    auto [a, b] = builder.rxx(angle.getResult(), builder.staticQubit(0),
                              builder.staticQubit(1));
    builder.sink(a);
    builder.sink(b);
    return llvm::SmallVector<Value>{};
  });
  auto actual = OwningOpRef<ModuleOp>(expected->clone());
  const auto target = makeUCxTarget();
  auto gate = *mainFunction(*actual).getOps<RXXOp>().begin();
  mlir::qco::NativeCostAnalysis analysis(2023);
  EXPECT_EQ(
      analysis.operationCost(gate, target, std::array<Target::SiteId, 2>{0, 1}),
      1U);
  ASSERT_TRUE(mlir::succeeded(runTargetPass(
      *actual, target, mlir::qco::createTargetNativeSynthesis())));
  EXPECT_EQ(countOps<CtrlOp>(*actual), 1U);
  expectEquivalent(expected, actual);
}

TEST_F(TargetSynthesisTest,
       UnsupportedRuntimeParameterizedGateHasLocalDiagnostic) {
  auto module = mlir::parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @main(%theta: f64) -> (!qco.qubit, !qco.qubit) {
        %q0 = qco.static 0 : !qco.qubit
        %q1 = qco.static 1 : !qco.qubit
        %q2, %q3 = qco.xx_plus_yy(%theta, %theta) %q0, %q1 : !qco.qubit, !qco.qubit
        return %q2, %q3 : !qco.qubit, !qco.qubit
      }
    }
  )mlir",
                                                  context.get());
  ASSERT_TRUE(module);
  const auto target = makeUCxTarget();
  const auto diagnostics = expectTargetFailure(
      *module, target, mlir::qco::createTargetNativeSynthesis());
  EXPECT_NE(diagnostics.find("target-native synthesis cannot lower operation "
                             "'qco.xx_plus_yy'"),
            std::string::npos)
      << diagnostics;
  EXPECT_NE(diagnostics.find("unitary matrix is not available at compile time"),
            std::string::npos)
      << diagnostics;
}

TEST_F(TargetSynthesisTest,
       UnsupportedRuntimeParameterizedGateWithGlobalPhaseIsDiagnosed) {
  auto module = mlir::parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @main(%theta: f64) -> (!qco.qubit, !qco.qubit) {
        %q0 = qco.static 0 : !qco.qubit
        %q1 = qco.static 1 : !qco.qubit
        %phase = arith.constant 0.25 : f64
        qco.gphase(%phase)
        %q2 = qco.rz(%theta) %q0 : !qco.qubit
        %q3, %q4 = qco.xx_plus_yy(%theta, %theta) %q2, %q1 : !qco.qubit, !qco.qubit
        return %q3, %q4 : !qco.qubit, !qco.qubit
      }
    }
  )mlir",
                                                  context.get());
  ASSERT_TRUE(module);
  const auto target = makeUCxTarget();
  const auto diagnostics = expectTargetFailure(
      *module, target, mlir::qco::createTargetNativeSynthesis());
  EXPECT_NE(diagnostics.find("unitary matrix is not available"),
            std::string::npos);
}

TEST_F(TargetSynthesisTest,
       ConformanceUsesHomogeneousCapabilitiesAndValidatesSites) {
  const auto target = valid(Target::create(
      std::vector{valid(Site::create(10)), valid(Site::create(20))},
      Connectivity::allToAll(),
      NativeOperations::fromOperations(
          {valid(OperationCapability::create("cx", 2, 0))})));
  ASSERT_FALSE(target.synthesisBasis());

  auto reversed = build([](QCOProgramBuilder& builder) {
    auto q10 = builder.staticQubit(10);
    auto q20 = builder.staticQubit(20);
    std::tie(q20, q10) = builder.cx(q20, q10);
    return llvm::SmallVector<Value>{};
  });
  ASSERT_TRUE(mlir::succeeded(runTargetPass(
      *reversed, target, mlir::qco::createTargetNativeSynthesis())));
  ASSERT_TRUE(mlir::succeeded(runTargetPass(
      *reversed, target, mlir::qco::createVerifyTargetConformance())));

  auto unknownSite = build([](QCOProgramBuilder& builder) {
    const auto q30Input = builder.staticQubit(30);
    const auto q20Input = builder.staticQubit(20);
    [[maybe_unused]] auto [q30, q20] = builder.cx(q30Input, q20Input);
    return llvm::SmallVector<Value>{};
  });
  const auto diagnostics = expectTargetFailure(
      *unknownSite, target, mlir::qco::createVerifyTargetConformance());
  EXPECT_NE(diagnostics.find("target does not contain static site 30"),
            std::string::npos)
      << diagnostics;
}

TEST_F(TargetSynthesisTest, ConformanceRejectsDynamicAllocations) {
  const auto target = valid(
      Target::create(1, Connectivity::allToAll(),
                     NativeOperations::fromOperations(
                         {valid(OperationCapability::create("x", 1, 0))})));
  const auto expectDynamicAllocationFailure =
      [&](OwningOpRef<ModuleOp> module) {
        const auto diagnostics = expectTargetFailure(
            *module, target, mlir::qco::createVerifyTargetConformance());
        EXPECT_NE(
            diagnostics.find("requires qubits to be assigned to qco.static"),
            std::string::npos)
            << diagnostics;
      };

  expectDynamicAllocationFailure(build([](QCOProgramBuilder& builder) {
    auto qubit = builder.allocQubit();
    qubit = builder.x(qubit);
    return llvm::SmallVector<Value>{};
  }));
  expectDynamicAllocationFailure(build([](QCOProgramBuilder& builder) {
    auto qubits = builder.allocQubitRegister(1);
    qubits[0] = builder.x(qubits[0]);
    return llvm::SmallVector<Value>{};
  }));
}

TEST_F(TargetSynthesisTest, ConformanceRejectsQuantumFunctionInputs) {
  auto module = mlir::parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @main(%qubit: !qco.qubit) -> !qco.qubit {
        %result = qco.x %qubit : !qco.qubit
        return %result : !qco.qubit
      }
    }
  )mlir",
                                                  context.get());
  ASSERT_TRUE(module);
  const auto target = valid(
      Target::create(1, Connectivity::allToAll(),
                     NativeOperations::fromOperations(
                         {valid(OperationCapability::create("x", 1, 0))})));

  const auto diagnostics = expectTargetFailure(
      *module, target, mlir::qco::createVerifyTargetConformance());
  EXPECT_NE(diagnostics.find("requires quantum function inputs to be assigned "
                             "to qco.static target sites"),
            std::string::npos)
      << diagnostics;
}

TEST_F(TargetSynthesisTest, ConformanceChecksTypeArityAndParameters) {
  const auto expectUnsupported = [&](const Target& target,
                                     OwningOpRef<ModuleOp> module,
                                     const std::string& operation,
                                     const std::string& details) {
    const auto diagnostics = expectTargetFailure(
        *module, target, mlir::qco::createVerifyTargetConformance());
    EXPECT_NE(diagnostics.find(operation), std::string::npos) << diagnostics;
    EXPECT_NE(diagnostics.find(details), std::string::npos) << diagnostics;
  };

  expectUnsupported(
      valid(Target::create(
          std::vector{valid(Site::create(10))}, Connectivity::allToAll(),
          NativeOperations::fromOperations(
              {valid(OperationCapability::create("x", 1, 0))}))),
      build([](QCOProgramBuilder& builder) {
        auto qubit = builder.staticQubit(10);
        qubit = builder.h(qubit);
        return llvm::SmallVector<Value>{};
      }),
      "'qco.h'", "arity 1 and 0 parameter(s)");

  expectUnsupported(
      valid(Target::create(
          std::vector{valid(Site::create(10)), valid(Site::create(20))},
          Connectivity::allToAll(),
          NativeOperations::fromOperations(
              {valid(OperationCapability::create("x", 2, 0))}))),
      build([](QCOProgramBuilder& builder) {
        auto qubit = builder.staticQubit(10);
        qubit = builder.x(qubit);
        return llvm::SmallVector<Value>{};
      }),
      "'qco.x'", "arity 1 and 0 parameter(s)");

  expectUnsupported(
      valid(Target::create(
          std::vector{valid(Site::create(10))}, Connectivity::allToAll(),
          NativeOperations::fromOperations(
              {valid(OperationCapability::create("rz", 1, 0))}))),
      build([](QCOProgramBuilder& builder) {
        auto qubit = builder.staticQubit(10);
        qubit = builder.rz(0.25, qubit);
        return llvm::SmallVector<Value>{};
      }),
      "'qco.rz'", "arity 1 and 1 parameter(s)");
}

TEST_F(TargetSynthesisTest, ConformanceChecksNonUnitaryCapabilities) {
  auto module = build([](QCOProgramBuilder& builder) {
    auto qubit = builder.staticQubit(0);
    auto [measured, result] = builder.measure(qubit);
    static_cast<void>(result);
    measured = builder.reset(measured);
    return llvm::SmallVector<Value>{};
  });
  const auto xOnly = valid(
      Target::create(1, Connectivity::allToAll(),
                     NativeOperations::fromOperations(
                         {valid(OperationCapability::create("x", 1, 0))})));
  const auto diagnostics = expectTargetFailure(
      *module, xOnly, mlir::qco::createVerifyTargetConformance());
  EXPECT_NE(diagnostics.find("'qco.measure' with arity 1 and 0 parameter(s)"),
            std::string::npos)
      << diagnostics;
}

} // namespace mqt::test::qco
