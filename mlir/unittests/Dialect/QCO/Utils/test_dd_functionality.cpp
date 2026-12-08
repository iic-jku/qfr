/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "dd/DDDefinitions.hpp"
#include "dd/Edge.hpp"
#include "dd/Node.hpp"
#include "dd/Package.hpp"
#include "dd/Pauli.hpp"
#include "dd/StateGeneration.hpp"
#include "mqt/Dialect/CBit/IR/CBitAttributes.h"
#include "mqt/Dialect/CBit/IR/CBitDialect.h"
#include "mqt/Dialect/CBit/IR/CBitOps.h"
#include "mqt/Dialect/MQT/Transforms/Passes.h"
#include "mqt/Dialect/QCO/Builder/QCOProgramBuilder.h"
#include "mqt/Dialect/QCO/IR/QCODialect.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/Utils/DDAdapter.h"
#include "mqt/Dialect/QCO/Utils/DDFunctionality.h"
#include "mqt/Dialect/QTensor/IR/QTensorDialect.h"

#include "gtest/gtest.h"

#include "mlir/AsmParser/AsmParser.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/Passes.h"

#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/Threading.h"
#include "llvm/Support/raw_ostream.h"

#include <array>
#include <charconv>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <future>
#include <initializer_list>
#include <limits>
#include <map>
#include <memory>
#include <numbers>
#include <random>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

using namespace mlir;
using namespace qco;

template <size_t Dimension>
using LiteralMatrix =
    std::array<std::array<std::complex<double>, Dimension>, Dimension>;

template <size_t Dimension>
[[nodiscard]] static constexpr auto
makePermutationMatrix(const std::array<size_t, Dimension>& rowForColumn)
    -> LiteralMatrix<Dimension> {
  LiteralMatrix<Dimension> matrix{};
  for (size_t column = 0; column < Dimension; ++column) {
    matrix[rowForColumn[column]][column] = 1.;
  }
  return matrix;
}

template <size_t Dimension>
[[nodiscard]] static auto
toDynamicMatrix(const LiteralMatrix<Dimension>& source) -> DynamicMatrix {
  DynamicMatrix matrix(static_cast<int64_t>(Dimension));
  for (size_t row = 0; row < Dimension; ++row) {
    for (size_t column = 0; column < Dimension; ++column) {
      matrix(static_cast<int64_t>(row), static_cast<int64_t>(column)) =
          source[row][column];
    }
  }
  return matrix;
}

[[nodiscard]] static auto embedPermutation(size_t numQubits,
                                           llvm::ArrayRef<dd::Qubit> targets,
                                           llvm::ArrayRef<size_t> rowForColumn)
    -> dd::CMat {
  const auto dimension = size_t{1} << numQubits;
  dd::CMat matrix(dimension, dd::CVec(dimension));
  for (size_t column = 0; column < dimension; ++column) {
    size_t localColumn = 0;
    for (const auto target : targets) {
      localColumn = (localColumn << 1U) | ((column >> target) & 1U);
    }

    auto row = column;
    const auto localRow = rowForColumn[localColumn];
    for (size_t operand = 0; operand < targets.size(); ++operand) {
      const auto targetMask = size_t{1} << targets[operand];
      const auto operandMask = size_t{1} << (targets.size() - 1U - operand);
      if ((localRow & operandMask) != 0U) {
        row |= targetMask;
      } else {
        row &= ~targetMask;
      }
    }
    matrix[row][column] = 1.;
  }
  return matrix;
}

namespace {

struct ReferenceGate {
  DynamicMatrix matrix;
  dd::Targets targets;
  dd::Controls controls;
};

} // namespace

template <typename GateOp, size_t NumParams = 0>
[[nodiscard]] static ReferenceGate
referenceGate(dd::Targets targets,
              const std::array<double, NumParams>& params = {},
              dd::Controls controls = {}) {
  return {
      .matrix = DynamicMatrix{getStandardGateMatrix<GateOp>(params)},
      .targets = std::move(targets),
      .controls = std::move(controls),
  };
}

template <typename GateOp>
[[nodiscard]] static dd::MatrixDD
referenceGateDD(dd::Package& package, llvm::ArrayRef<dd::Qubit> targets) {
  return llvm::cantFail(
      makeGateDD(package, GateOp::getUnitaryMatrix(), targets));
}

namespace {

class QCODDFunctionalityTest : public testing::Test {
protected:
  std::unique_ptr<MLIRContext> context;
  std::mt19937_64 rng{0};

  void SetUp() override {
    DialectRegistry registry;
    registry.insert<cbit::CBitDialect, QCODialect, qtensor::QTensorDialect,
                    arith::ArithDialect, cf::ControlFlowDialect,
                    func::FuncDialect, math::MathDialect, memref::MemRefDialect,
                    scf::SCFDialect, tensor::TensorDialect>();
    context = std::make_unique<MLIRContext>();
    context->appendDialectRegistry(registry);
    context->loadAllAvailableDialects();
  }

  [[nodiscard]] static func::FuncOp mainFunc(ModuleOp mod) {
    if (auto main = mod.lookupSymbol<func::FuncOp>("main")) {
      return main;
    }
    return *mod.getBody()->getOps<func::FuncOp>().begin();
  }

  template <typename BuildFn>
  [[nodiscard]] OwningOpRef<ModuleOp> buildModule(BuildFn&& buildFn) {
    return QCOProgramBuilder::build(context.get(),
                                    std::forward<BuildFn>(buildFn));
  }

  static void
  expectEqualToReference(func::FuncOp func, const size_t numQubits,
                         const std::initializer_list<ReferenceGate> gates) {
    auto dd = llvm::cantFail(dd::Package::create(numQubits));

    auto referenceFn = dd::MatrixDD::one();
    auto referenceSim = llvm::cantFail(dd::makeZeroState(numQubits, *dd));
    for (const auto& gate : gates) {
      const auto operation = llvm::cantFail(
          makeGateDD(*dd, gate.matrix, gate.targets, gate.controls));
      referenceFn = dd->applyOperation(operation, referenceFn);
      referenceSim = dd->applyOperation(operation, referenceSim);
    }

    const auto fromQcoFn = buildFunctionality(func, *dd);
    ASSERT_TRUE(succeeded(fromQcoFn));
    EXPECT_TRUE(*fromQcoFn == referenceFn);
    dd->decRef(*fromQcoFn);
    dd->decRef(referenceFn);

    std::mt19937_64 rng(0);
    const auto fromQcoSim = simulate(
        func, llvm::cantFail(dd::makeZeroState(numQubits, *dd)), *dd, rng);
    ASSERT_TRUE(succeeded(fromQcoSim));
    EXPECT_EQ(llvm::cantFail(dd::getVector(*fromQcoSim)),
              llvm::cantFail(dd::getVector(referenceSim)));
    dd->decRef(*fromQcoSim);
    dd->decRef(referenceSim);
  }

  void expectMlirFails(size_t numQubits, StringRef mlirCode) const {
    auto mod = parseSourceString<ModuleOp>(mlirCode, context.get());
    ASSERT_TRUE(mod);
    auto dd = llvm::cantFail(dd::Package::create(numQubits));
    EXPECT_TRUE(failed(buildFunctionality(mainFunc(*mod), *dd)));
  }

  void expectSimulatesFromZero(func::FuncOp func, bool expectedOne) {
    auto dd = llvm::cantFail(dd::Package::create(1));
    auto expected = llvm::cantFail(dd::makeZeroState(1, *dd));
    if (expectedOne) {
      expected = dd->applyOperation(referenceGateDD<XOp>(*dd, {0}), expected);
    }
    const auto out =
        simulate(func, llvm::cantFail(dd::makeZeroState(1, *dd)), *dd, rng);
    ASSERT_TRUE(succeeded(out));
    EXPECT_EQ(llvm::cantFail(dd::getVector(*out)),
              llvm::cantFail(dd::getVector(expected)));
    dd->decRef(*out);
    dd->decRef(expected);
  }

  void expectSimulationFails(func::FuncOp func, size_t numQubits) {
    auto dd = llvm::cantFail(dd::Package::create(numQubits));
    EXPECT_TRUE(failed(simulate(
        func, llvm::cantFail(dd::makeZeroState(numQubits, *dd)), *dd, rng)));
    EXPECT_TRUE(failed(sample(func, 1, 1)));
  }

  void expectMlirSimulationFails(size_t numQubits, StringRef mlirCode) {
    auto mod = parseSourceString<ModuleOp>(mlirCode, context.get());
    ASSERT_TRUE(mod);
    expectSimulationFails(mainFunc(*mod), numQubits);
  }
};

TEST(DDAdapterTest, MatchesRawSingleQubitConstructor) {
  constexpr LiteralMatrix<2> literal{{{{0., 1.}}, {{-1., 0.}}}};
  constexpr dd::GateMatrix raw{0., 1., -1., 0.};
  constexpr size_t numQubits = 4;
  const dd::Controls controls{{0, dd::Control::Type::Neg}, {3}};
  auto packageOwner = llvm::cantFail(dd::Package::create(numQubits));
  auto& package = *packageOwner;

  EXPECT_EQ(llvm::cantFail(
                makeGateDD(package, toDynamicMatrix(literal), {2}, controls)),
            llvm::cantFail(package.makeGateDD(raw, controls, 2)));
}

TEST(DDAdapterTest, PreservesTwoQubitOperandOrder) {
  constexpr std::array<size_t, 4> rowForColumn{2, 0, 3, 1};
  constexpr auto literal = makePermutationMatrix(rowForColumn);
  constexpr size_t numQubits = 5;
  const dd::Controls controls{{4, dd::Control::Type::Neg}};
  auto packageOwner = llvm::cantFail(dd::Package::create(numQubits));
  auto& package = *packageOwner;

  for (const std::array<dd::Qubit, 2> targets :
       {std::array<dd::Qubit, 2>{3, 1}, {1, 3}}) {
    EXPECT_EQ(llvm::cantFail(makeGateDD(package, toDynamicMatrix(literal),
                                        targets, controls)),
              llvm::cantFail(package.makeTwoQubitGateDD(
                  literal, controls, targets[0], targets[1])));
  }
}

TEST(DDAdapterTest, PreservesThreeQubitOperandOrder) {
  constexpr std::array<size_t, 8> rowForColumn{3, 6, 1, 4, 7, 0, 5, 2};
  constexpr auto literal = makePermutationMatrix(rowForColumn);
  constexpr size_t numQubits = 6;
  const dd::Controls controls{{5}};
  auto packageOwner = llvm::cantFail(dd::Package::create(numQubits));
  auto& package = *packageOwner;

  for (const std::array<dd::Qubit, 3> targets :
       {std::array<dd::Qubit, 3>{4, 1, 3}, {1, 3, 4}}) {
    EXPECT_EQ(llvm::cantFail(makeGateDD(package, toDynamicMatrix(literal),
                                        targets, controls)),
              llvm::cantFail(package.makeThreeQubitGateDD(
                  literal, controls, targets[0], targets[1], targets[2])));
  }
}

TEST(DDAdapterTest, EmbedsFourQubitMatrixOnNoncontiguousTargets) {
  constexpr std::array<size_t, 16> rowForColumn{
      0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15,
  };
  constexpr auto literal = makePermutationMatrix(rowForColumn);
  constexpr size_t numQubits = 6;
  constexpr std::array<dd::Qubit, 4> targets{4, 1, 5, 2};
  auto packageOwner = llvm::cantFail(dd::Package::create(numQubits));
  auto& package = *packageOwner;

  EXPECT_EQ(
      llvm::cantFail(makeGateDD(package, toDynamicMatrix(literal), targets)),
      llvm::cantFail(package.makeDDFromMatrix(
          embedPermutation(numQubits, targets, rowForColumn))));
}

TEST(DDAdapterTest, PreservesComplexMatricesAcrossIdleWires) {
  constexpr size_t numQubits = 6;
  auto packageOwner = llvm::cantFail(dd::Package::create(numQubits));
  auto& package = *packageOwner;
  LiteralMatrix<16> local{};
  for (size_t row = 0; row < 16; ++row) {
    for (size_t col = 0; col < 16; ++col) {
      local[row][col] = std::polar(
          0.25, 2 * std::numbers::pi * static_cast<double>(row * col) / 16);
    }
  }
  for (const auto& targets : {
           std::array<dd::Qubit, 4>{0, 1, 2, 3},
           std::array<dd::Qubit, 4>{4, 1, 5, 2},
       }) {
    const auto matrix = llvm::cantFail(dd::getMatrix(
        llvm::cantFail(makeGateDD(package, toDynamicMatrix(local), targets)),
        numQubits));
    size_t targetMask = 0;
    for (const auto wire : targets) {
      targetMask |= size_t{1} << wire;
    }
    const auto localIndex = [&targets](size_t index) {
      size_t result = 0;
      for (const auto wire : targets) {
        result = (result << 1U) | ((index >> wire) & 1U);
      }
      return result;
    };
    for (size_t row = 0; row < matrix.size(); ++row) {
      for (size_t col = 0; col < matrix.size(); ++col) {
        const auto expected = ((row ^ col) & ~targetMask) == 0
                                  ? local[localIndex(row)][localIndex(col)]
                                  : std::complex<double>{};
        EXPECT_NEAR(std::abs(matrix[row][col] - expected), 0., 1e-12);
      }
    }
  }
}

TEST(DDAdapterTest, PreservesScalarMatricesWithAndWithoutIdleWires) {
  for (const size_t numQubits : {0U, 4U}) {
    auto packageOwner = llvm::cantFail(dd::Package::create(numQubits));
    auto& package = *packageOwner;
    for (const auto scalar : {
             std::complex<double>{},
             std::polar(1., 0.37),
             std::complex<double>{1e-15, 0.},
         }) {
      const std::array matrix{scalar};
      EXPECT_EQ(llvm::cantFail(makeGateDD(package, std::span{matrix}, {})),
                dd::mEdge::terminal(package.cn.lookup(scalar)));
    }
  }
}

TEST_F(QCODDFunctionalityTest, ExercisesStandardGatePaths) {
  // Every `decodeStandardGate` branch once (distinct angles catch param-order
  // bugs), plus barrier / sparse ctrl / inv / sink.
  constexpr double theta = 0.31;
  constexpr double phi = 0.42;
  constexpr double lambda = 0.53;
  constexpr double beta = 0.64;

  auto mod = buildModule([&](QCOProgramBuilder& b) {
    auto q0 = b.staticQubit(0);
    auto q1 = b.staticQubit(1);
    auto q2 = b.staticQubit(2);
    q0 = b.id(q0);
    q0 = b.x(q0);
    q0 = b.y(q0);
    q0 = b.z(q0);
    q0 = b.h(q0);
    q0 = b.s(q0);
    q0 = b.sdg(q0);
    q0 = b.t(q0);
    q0 = b.tdg(q0);
    q0 = b.sx(q0);
    q0 = b.sxdg(q0);
    q0 = b.rx(theta, q0);
    q0 = b.ry(theta, q0);
    q0 = b.rz(theta, q0);
    q0 = b.p(theta, q0);
    q0 = b.r(theta, phi, q0);
    q0 = b.u2(phi, lambda, q0);
    q0 = b.u(theta, phi, lambda, q0);
    std::tie(q0, q1) = b.swap(q0, q1);
    std::tie(q0, q1) = b.iswap(q0, q1);
    std::tie(q0, q1) = b.dcx(q0, q1);
    std::tie(q0, q1) = b.ecr(q0, q1);
    std::tie(q0, q1) = b.rxx(theta, q0, q1);
    std::tie(q0, q1) = b.ryy(theta, q0, q1);
    std::tie(q0, q1) = b.rzz(theta, q0, q1);
    std::tie(q0, q1) = b.rzx(theta, q0, q1);
    std::tie(q0, q1) = b.xx_plus_yy(theta, beta, q0, q1);
    std::tie(q0, q1) = b.xx_minus_yy(theta, beta, q0, q1);
    q0 = b.barrier({q0})[0];
    std::tie(q0, q1) = b.cx(q0, q1);
    std::tie(q1, q2) = b.cp(std::numbers::pi / 5.0, q1, q2);
    auto [controls, target] = b.mcx({q0, q1}, q2);
    q0 = controls[0];
    q1 = controls[1];
    q2 = target;
    q2 = b.inv(q2, [&](Value q) { return b.s(q); });
    b.sink(q0);
    b.sink(q1);
    b.sink(q2);
    return SmallVector<Value>{};
  });
  ASSERT_TRUE(mod);

  expectEqualToReference(
      mainFunc(*mod), 3,
      {
          referenceGate<IdOp>({0}),
          referenceGate<XOp>({0}),
          referenceGate<YOp>({0}),
          referenceGate<ZOp>({0}),
          referenceGate<HOp>({0}),
          referenceGate<SOp>({0}),
          referenceGate<SdgOp>({0}),
          referenceGate<TOp>({0}),
          referenceGate<TdgOp>({0}),
          referenceGate<SXOp>({0}),
          referenceGate<SXdgOp>({0}),
          referenceGate<RXOp>({0}, std::array{theta}),
          referenceGate<RYOp>({0}, std::array{theta}),
          referenceGate<RZOp>({0}, std::array{theta}),
          referenceGate<POp>({0}, std::array{theta}),
          referenceGate<ROp>({0}, std::array{theta, phi}),
          referenceGate<U2Op>({0}, std::array{phi, lambda}),
          referenceGate<UOp>({0}, std::array{theta, phi, lambda}),
          referenceGate<SWAPOp>({0, 1}),
          referenceGate<iSWAPOp>({0, 1}),
          referenceGate<DCXOp>({0, 1}),
          referenceGate<ECROp>({0, 1}),
          referenceGate<RXXOp>({0, 1}, std::array{theta}),
          referenceGate<RYYOp>({0, 1}, std::array{theta}),
          referenceGate<RZZOp>({0, 1}, std::array{theta}),
          referenceGate<RZXOp>({0, 1}, std::array{theta}),
          referenceGate<XXPlusYYOp>({0, 1}, std::array{theta, beta}),
          referenceGate<XXMinusYYOp>({0, 1}, std::array{theta, beta}),
          referenceGate<XOp>({1}, {}, {{0}}),
          referenceGate<POp>({2}, std::array{std::numbers::pi / 5.0}, {{1}}),
          referenceGate<XOp>({2}, {}, {{0}, {1}}),
          referenceGate<SdgOp>({2}),
      });
}

TEST_F(QCODDFunctionalityTest, Rccx) {
  auto mod = buildModule([](QCOProgramBuilder& b) {
    auto q0 = b.staticQubit(0);
    auto q1 = b.staticQubit(1);
    auto q2 = b.staticQubit(2);
    auto q3 = b.staticQubit(3);
    std::tie(q2, q0, q3) = b.rccx(q2, q0, q3);
    auto [control, targets] = b.crccx(q1, q2, q0, q3);
    auto [q2Out, q0Out, q3Out] = targets;
    q1 = control;
    q2 = q2Out;
    q0 = q0Out;
    q3 = q3Out;
    b.sink(q0);
    b.sink(q1);
    b.sink(q2);
    b.sink(q3);
    return SmallVector<Value>{};
  });
  ASSERT_TRUE(mod);

  expectEqualToReference(mainFunc(*mod), 4,
                         {
                             referenceGate<RCCXOp>({2, 0, 3}),
                             referenceGate<RCCXOp>({2, 0, 3}, {}, {{1}}),
                         });
}

TEST_F(QCODDFunctionalityTest, DensePaths) {
  // Compound `ctrl` (dense) with sparse gates, 2-qubit `inv`, full-width `inv`,
  // and partial-width 3-qubit `inv`.
  {
    auto mod = buildModule([](QCOProgramBuilder& b) {
      auto q0 = b.staticQubit(0);
      auto q1 = b.staticQubit(1);
      auto q2 = b.staticQubit(2);
      q1 = b.x(q1);
      std::tie(q2, q0) = b.ctrl(q2, q0, [&](Value t) { return b.h(b.t(t)); });
      b.sink(q0);
      b.sink(q1);
      b.sink(q2);
      return SmallVector<Value>{};
    });
    ASSERT_TRUE(mod);
    expectEqualToReference(mainFunc(*mod), 3,
                           {
                               referenceGate<XOp>({1}),
                               referenceGate<TOp>({0}, {}, {{2}}),
                               referenceGate<HOp>({0}, {}, {{2}}),
                           });
  }
  {
    auto mod = buildModule([](QCOProgramBuilder& b) {
      auto q0 = b.staticQubit(0);
      auto q1 = b.staticQubit(1);
      auto outs = b.inv({q0, q1}, [&](ValueRange qs) -> SmallVector<Value> {
        auto [a, c] = b.swap(qs[0], qs[1]);
        return {a, c};
      });
      b.sink(outs[0]);
      b.sink(outs[1]);
      return SmallVector<Value>{};
    });
    ASSERT_TRUE(mod);
    expectEqualToReference(mainFunc(*mod), 2, {referenceGate<SWAPOp>({0, 1})});
  }
  {
    auto mod = buildModule([](QCOProgramBuilder& b) {
      auto q0 = b.staticQubit(0);
      auto q1 = b.staticQubit(1);
      auto q2 = b.staticQubit(2);
      auto outs = b.inv({q0, q1, q2}, [&](ValueRange t) -> SmallVector<Value> {
        return {b.rx(0.2, t[0]), b.ry(0.3, t[1]), b.rz(0.4, t[2])};
      });
      b.sink(outs[0]);
      b.sink(outs[1]);
      b.sink(outs[2]);
      return SmallVector<Value>{};
    });
    ASSERT_TRUE(mod);
    expectEqualToReference(mainFunc(*mod), 3,
                           {
                               referenceGate<RXOp>({0}, std::array{-0.2}),
                               referenceGate<RYOp>({1}, std::array{-0.3}),
                               referenceGate<RZOp>({2}, std::array{-0.4}),
                           });
  }
  {
    auto mod = buildModule([](QCOProgramBuilder& b) {
      auto q0 = b.staticQubit(0);
      auto q1 = b.staticQubit(1);
      auto q2 = b.staticQubit(2);
      auto q3 = b.staticQubit(3);
      auto outs = b.inv({q0, q1, q2}, [&](ValueRange t) -> SmallVector<Value> {
        return {b.rx(0.2, t[0]), b.ry(0.3, t[1]), b.rz(0.4, t[2])};
      });
      b.sink(outs[0]);
      b.sink(outs[1]);
      b.sink(outs[2]);
      b.sink(q3);
      return SmallVector<Value>{};
    });
    ASSERT_TRUE(mod);
    expectEqualToReference(mainFunc(*mod), 4,
                           {
                               referenceGate<RXOp>({0}, std::array{-0.2}),
                               referenceGate<RYOp>({1}, std::array{-0.3}),
                               referenceGate<RZOp>({2}, std::array{-0.4}),
                           });
  }
  {
    // Four-qubit dense `inv` on a non-contiguous wire subset (idle q3).
    auto mod = buildModule([](QCOProgramBuilder& b) {
      auto q0 = b.staticQubit(0);
      auto q1 = b.staticQubit(1);
      auto q2 = b.staticQubit(2);
      auto q3 = b.staticQubit(3);
      auto q4 = b.staticQubit(4);
      auto outs =
          b.inv({q0, q1, q2, q4}, [&](ValueRange t) -> SmallVector<Value> {
            return {
                b.rx(0.2, t[0]),
                b.ry(0.3, t[1]),
                b.rz(0.4, t[2]),
                b.h(t[3]),
            };
          });
      b.sink(outs[0]);
      b.sink(outs[1]);
      b.sink(outs[2]);
      b.sink(q3);
      b.sink(outs[3]);
      return SmallVector<Value>{};
    });
    ASSERT_TRUE(mod);
    expectEqualToReference(mainFunc(*mod), 5,
                           {
                               referenceGate<RXOp>({0}, std::array{-0.2}),
                               referenceGate<RYOp>({1}, std::array{-0.3}),
                               referenceGate<RZOp>({2}, std::array{-0.4}),
                               referenceGate<HOp>({4}),
                           });
  }
}

TEST_F(QCODDFunctionalityTest, TwoQubitDensePathBeyondFallbackLimit) {
  auto mod = buildModule([](QCOProgramBuilder& b) {
    SmallVector<Value, 13> qs;
    for (int i = 0; i < 13; ++i) {
      qs.push_back(b.staticQubit(static_cast<int64_t>(i)));
    }
    std::tie(qs[12], qs[0]) =
        b.ctrl(qs[12], qs[0], [&](Value t) { return b.h(b.t(t)); });
    for (Value q : qs) {
      b.sink(q);
    }
    return SmallVector<Value>{};
  });
  ASSERT_TRUE(mod);

  auto dd = llvm::cantFail(dd::Package::create(13));
  const auto functionality = buildFunctionality(mainFunc(*mod), *dd);
  ASSERT_TRUE(succeeded(functionality));
  dd->decRef(*functionality);
}

TEST_F(QCODDFunctionalityTest, Gphase) {
  auto without = buildModule([](QCOProgramBuilder& b) {
    auto q0 = b.staticQubit(0);
    q0 = b.h(q0);
    b.sink(q0);
    return SmallVector<Value>{};
  });
  auto with = buildModule([](QCOProgramBuilder& b) {
    auto q0 = b.staticQubit(0);
    q0 = b.h(q0);
    b.gphase(0.25);
    b.sink(q0);
    return SmallVector<Value>{};
  });
  auto zeroQubit = buildModule([](QCOProgramBuilder& b) {
    b.gphase(0.5);
    return SmallVector<Value>{};
  });
  ASSERT_TRUE(without);
  ASSERT_TRUE(with);
  ASSERT_TRUE(zeroQubit);

  auto dd = llvm::cantFail(dd::Package::create(1));
  const auto u0 = buildFunctionality(mainFunc(*without), *dd);
  const auto u1 = buildFunctionality(mainFunc(*with), *dd);
  ASSERT_TRUE(succeeded(u0));
  ASSERT_TRUE(succeeded(u1));
  const auto phase = std::polar(1.0, 0.25);
  const auto m0 = llvm::cantFail(dd::getMatrix(*u0, 1));
  const auto m1 = llvm::cantFail(dd::getMatrix(*u1, 1));
  for (size_t r = 0; r < 2; ++r) {
    for (size_t c = 0; c < 2; ++c) {
      EXPECT_TRUE(std::abs(m1[r][c] - (m0[r][c] * phase)) < 1e-10);
    }
  }
  dd->decRef(*u0);
  dd->decRef(*u1);

  auto dd0 = llvm::cantFail(dd::Package::create(0));
  const auto uZ = buildFunctionality(mainFunc(*zeroQubit), *dd0);
  ASSERT_TRUE(succeeded(uZ));
  EXPECT_TRUE(uZ->isTerminal());
  dd0->decRef(*uZ);
}

TEST_F(QCODDFunctionalityTest, FuncArgs) {
  // Qubit block args (no `qco.static`); non-qubit args are skipped.
  auto mod = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @main(%c: i32, %q: !qco.qubit) -> !qco.qubit {
        %q1 = qco.h %q : !qco.qubit
        return %q1 : !qco.qubit
      }
    }
  )mlir",
                                         context.get());
  ASSERT_TRUE(mod);

  expectEqualToReference(mainFunc(*mod), 1, {referenceGate<HOp>({0})});
}

TEST_F(QCODDFunctionalityTest, ReturnedQubitsMustPreserveWireOrder) {
  auto canonical = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @main(%q0: !qco.qubit, %q1: !qco.qubit)
          -> (!qco.qubit, !qco.qubit) {
        %q0_out = qco.h %q0 : !qco.qubit
        %q1_out = qco.x %q1 : !qco.qubit
        return %q0_out, %q1_out : !qco.qubit, !qco.qubit
      }
    }
  )mlir",
                                               context.get());
  auto swapped = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @main(%q0: !qco.qubit, %q1: !qco.qubit)
          -> (!qco.qubit, !qco.qubit) {
        %q0_out = qco.h %q0 : !qco.qubit
        %q1_out = qco.x %q1 : !qco.qubit
        return %q1_out, %q0_out : !qco.qubit, !qco.qubit
      }
    }
  )mlir",
                                             context.get());
  ASSERT_TRUE(canonical);
  ASSERT_TRUE(swapped);

  auto dd = llvm::cantFail(dd::Package::create(2));
  const auto canonicalFunctionality =
      buildFunctionality(mainFunc(*canonical), *dd);
  ASSERT_TRUE(succeeded(canonicalFunctionality));
  dd->decRef(*canonicalFunctionality);
  const auto canonicalSimulation =
      simulate(mainFunc(*canonical), llvm::cantFail(dd::makeZeroState(2, *dd)),
               *dd, rng);
  ASSERT_TRUE(succeeded(canonicalSimulation));
  dd->decRef(*canonicalSimulation);

  EXPECT_TRUE(failed(buildFunctionality(mainFunc(*swapped), *dd)));
  EXPECT_TRUE(
      failed(simulate(mainFunc(*swapped),
                      llvm::cantFail(dd::makeZeroState(2, *dd)), *dd, rng)));
}

TEST_F(QCODDFunctionalityTest, FailedScalarConstructionReleasesPhase) {
  auto mod = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @main() {
        %phase = arith.constant 0.5 : f64
        qco.gphase(%phase)
        %false = arith.constant false
        cf.assert %false, "unsupported"
        return
      }
    }
  )mlir",
                                         context.get());
  ASSERT_TRUE(mod);
  auto dd = llvm::cantFail(dd::Package::create(0));
  EXPECT_TRUE(failed(buildFunctionality(mainFunc(*mod), *dd)));
  EXPECT_TRUE(dd->getRootSet<dd::mNode>().empty());
}

TEST_F(QCODDFunctionalityTest, RejectsUnmappedReturnedQubit) {
  auto mod = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @main(%unmapped: !qco.qubit) -> !qco.qubit {
        %q = qco.static 0 : !qco.qubit
        qco.sink %q : !qco.qubit
        return %unmapped : !qco.qubit
      }
    }
  )mlir",
                                         context.get());
  ASSERT_TRUE(mod);
  auto dd = llvm::cantFail(dd::Package::create(1));
  EXPECT_TRUE(failed(buildFunctionality(mainFunc(*mod), *dd)));
  EXPECT_TRUE(failed(simulate(
      mainFunc(*mod), llvm::cantFail(dd::makeZeroState(1, *dd)), *dd, rng)));
}

TEST_F(QCODDFunctionalityTest, RejectsOverlappingPhysicalGateQubits) {
  auto mod = buildModule([](QCOProgramBuilder& b) {
    auto [control, target] = b.cx(b.staticQubit(0), b.staticQubit(0));
    b.sink(control);
    b.sink(target);
    return SmallVector<Value>{};
  });
  bool diagnosed = false;
  ScopedDiagnosticHandler handler(context.get(), [&](Diagnostic& diagnostic) {
    diagnosed |= diagnostic.str().find("overlapping control/target qubits") !=
                 std::string::npos;
    return success();
  });
  auto dd = llvm::cantFail(dd::Package::create(1));
  EXPECT_TRUE(failed(buildFunctionality(mainFunc(*mod), *dd)));
  EXPECT_TRUE(diagnosed);
}

TEST_F(QCODDFunctionalityTest, RejectsStaticQubitBeyondDDRange) {
  auto mod = buildModule([](QCOProgramBuilder& b) {
    b.sink(b.staticQubit(dd::Package::MAX_POSSIBLE_QUBITS));
    return SmallVector<Value>{};
  });

  auto dd = llvm::cantFail(dd::Package::create(1));
  EXPECT_TRUE(failed(buildFunctionality(mainFunc(*mod), *dd)));
  EXPECT_TRUE(failed(simulate(
      mainFunc(*mod), llvm::cantFail(dd::makeZeroState(1, *dd)), *dd, rng)));
}

TEST_F(QCODDFunctionalityTest, SimulationConsumesInputReference) {
  auto valid = buildModule([](QCOProgramBuilder& b) {
    auto q = b.x(b.staticQubit(0));
    b.sink(q);
    return SmallVector<Value>{};
  });
  auto tooWide = buildModule([](QCOProgramBuilder& b) {
    auto q0 = b.staticQubit(0);
    auto q1 = b.staticQubit(1);
    b.sink(q0);
    b.sink(q1);
    return SmallVector<Value>{};
  });
  ASSERT_TRUE(valid);
  ASSERT_TRUE(tooWide);

  auto dd = llvm::cantFail(dd::Package::create(1));
  auto& roots = dd->getRootSet<dd::vNode>();
  for (size_t i = 0; i < 3; ++i) {
    const auto output = simulate(
        mainFunc(*valid), llvm::cantFail(dd::makeZeroState(1, *dd)), *dd, rng);
    ASSERT_TRUE(succeeded(output));
    EXPECT_EQ(roots.size(), 1U);
    EXPECT_EQ(roots.at(*output), 1U);
    dd->decRef(*output);
    EXPECT_TRUE(roots.empty());
  }
  for (size_t i = 0; i < 3; ++i) {
    EXPECT_TRUE(
        failed(simulate(mainFunc(*tooWide),
                        llvm::cantFail(dd::makeZeroState(1, *dd)), *dd, rng)));
    EXPECT_TRUE(roots.empty());
  }

  auto twoQubitDd = llvm::cantFail(dd::Package::create(2));
  EXPECT_TRUE(failed(simulate(mainFunc(*tooWide),
                              llvm::cantFail(dd::makeZeroState(1, *twoQubitDd)),
                              *twoQubitDd, rng)));
  EXPECT_TRUE(twoQubitDd->getRootSet<dd::vNode>().empty());
  const auto widerOutput = simulate(
      mainFunc(*valid), llvm::cantFail(dd::makeZeroState(2, *twoQubitDd)),
      *twoQubitDd, rng);
  ASSERT_TRUE(succeeded(widerOutput));
  EXPECT_EQ(llvm::cantFail(dd::getVector(*widerOutput)).size(), 4U);
  twoQubitDd->decRef(*widerOutput);
  EXPECT_TRUE(twoQubitDd->getRootSet<dd::vNode>().empty());

  auto zeroQubitDd = llvm::cantFail(dd::Package::create(0));
  EXPECT_TRUE(failed(
      simulate(mainFunc(*valid), dd::VectorDD::one(), *zeroQubitDd, rng)));
  EXPECT_TRUE(zeroQubitDd->getRootSet<dd::vNode>().empty());
}

TEST_F(QCODDFunctionalityTest,
       SimulationPreservesWiderInputAcrossRuntimeAllocation) {
  auto mod = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @main(%q0: !qco.qubit) {
        %q1 = qco.alloc : !qco.qubit
        %q2 = qco.x %q1 : !qco.qubit
        qco.sink %q0 : !qco.qubit
        qco.sink %q2 : !qco.qubit
        return
      }
    }
  )mlir",
                                         context.get());
  ASSERT_TRUE(mod);

  auto dd = llvm::cantFail(dd::Package::create(3));
  auto input = dd->applyOperation(referenceGateDD<XOp>(*dd, {1}),
                                  llvm::cantFail(dd::makeZeroState(2, *dd)));
  const auto output = simulate(mainFunc(*mod), input, *dd, rng);
  ASSERT_TRUE(succeeded(output));

  auto expected = dd->applyOperation(referenceGateDD<XOp>(*dd, {1}),
                                     llvm::cantFail(dd::makeZeroState(3, *dd)));
  expected = dd->applyOperation(referenceGateDD<XOp>(*dd, {2}), expected);
  EXPECT_EQ(llvm::cantFail(dd::getVector(*output)),
            llvm::cantFail(dd::getVector(expected)));
  dd->decRef(*output);
  dd->decRef(expected);
}

TEST_F(QCODDFunctionalityTest, SimulateMeasureCollapsesLikePackage) {
  auto mod = buildModule([](QCOProgramBuilder& b) {
    auto q = b.h(b.staticQubit(0));
    std::tie(q, std::ignore) = b.measure(q);
    b.sink(q);
    return SmallVector<Value>{};
  });
  ASSERT_TRUE(mod);

  constexpr uint64_t seed = 42;
  auto dd = llvm::cantFail(dd::Package::create(1));

  std::mt19937_64 refRng(seed);
  auto ref = llvm::cantFail(dd::makeZeroState(1, *dd));
  ref = dd->applyOperation(referenceGateDD<HOp>(*dd, {0}), ref);
  static_cast<void>(llvm::cantFail(dd->measureOneCollapsing(ref, 0, refRng)));
  const auto expected = llvm::cantFail(dd::getVector(ref));

  std::mt19937_64 rng(seed);
  const auto out = simulate(
      mainFunc(*mod), llvm::cantFail(dd::makeZeroState(1, *dd)), *dd, rng);
  ASSERT_TRUE(succeeded(out));
  EXPECT_EQ(llvm::cantFail(dd::getVector(*out)), expected);
  dd->decRef(*out);
  dd->decRef(ref);
}

TEST_F(QCODDFunctionalityTest, SimulateResetForcesZero) {
  auto mod = buildModule([](QCOProgramBuilder& b) {
    auto q = b.x(b.staticQubit(0));
    q = b.reset(q);
    b.sink(q);
    return SmallVector<Value>{};
  });
  ASSERT_TRUE(mod);

  auto dd = llvm::cantFail(dd::Package::create(1));
  std::mt19937_64 rng(7);
  auto expected = llvm::cantFail(dd::makeZeroState(1, *dd));
  const auto out = simulate(
      mainFunc(*mod), llvm::cantFail(dd::makeZeroState(1, *dd)), *dd, rng);
  ASSERT_TRUE(succeeded(out));
  EXPECT_EQ(llvm::cantFail(dd::getVector(*out)),
            llvm::cantFail(dd::getVector(expected)));
  dd->decRef(*out);
  dd->decRef(expected);
}

TEST_F(QCODDFunctionalityTest, SimulateIfConstantBranches) {
  auto thenMod = buildModule([](QCOProgramBuilder& b) {
    auto q = b.staticQubit(0);
    q = b.qcoIf(
        true, q, [&](Value arg) { return b.x(arg); },
        [&](Value arg) { return arg; });
    b.sink(q);
    return SmallVector<Value>{};
  });
  auto elseMod = buildModule([](QCOProgramBuilder& b) {
    auto q = b.staticQubit(0);
    q = b.qcoIf(
        false, q, [&](Value arg) { return b.x(arg); },
        [&](Value arg) { return arg; });
    b.sink(q);
    return SmallVector<Value>{};
  });
  ASSERT_TRUE(thenMod);
  ASSERT_TRUE(elseMod);

  expectEqualToReference(mainFunc(*thenMod), 1, {referenceGate<XOp>({0})});
  expectEqualToReference(mainFunc(*elseMod), 1, {});
}

TEST_F(QCODDFunctionalityTest, SimulateIndexSwitchBranches) {
  auto caseMod = buildModule([](QCOProgramBuilder& b) {
    auto q = b.staticQubit(0);
    q = b.qcoIndexSwitch(0, q, ArrayRef<int64_t>{0, 1},
                         SmallVector<function_ref<Value(Value)>>{
                             [&](Value arg) { return b.x(arg); },
                             [&](Value arg) { return arg; },
                         },
                         [&](Value arg) { return arg; });
    b.sink(q);
    return SmallVector<Value>{};
  });
  auto defaultMod = buildModule([](QCOProgramBuilder& b) {
    auto q = b.staticQubit(0);
    q = b.qcoIndexSwitch(5, q, ArrayRef<int64_t>{0, 1},
                         SmallVector<function_ref<Value(Value)>>{
                             [&](Value arg) { return b.x(arg); },
                             [&](Value arg) { return b.x(arg); },
                         },
                         [&](Value arg) { return arg; });
    b.sink(q);
    return SmallVector<Value>{};
  });
  ASSERT_TRUE(caseMod);
  ASSERT_TRUE(defaultMod);

  expectEqualToReference(mainFunc(*caseMod), 1, {referenceGate<XOp>({0})});
  expectEqualToReference(mainFunc(*defaultMod), 1, {});
}

TEST_F(QCODDFunctionalityTest, SimulateMeasureFeedsIf) {
  // |1⟩ measure is deterministic; then-branch identity keeps |1⟩.
  auto mod = buildModule([](QCOProgramBuilder& b) {
    const auto inputQ = b.x(b.staticQubit(0));
    auto [q, bit] = b.measure(inputQ);
    q = b.qcoIf(
        bit, q, [&](Value arg) { return arg; },
        [&](Value arg) { return b.x(arg); });
    b.sink(q);
    return SmallVector<Value>{};
  });
  ASSERT_TRUE(mod);

  auto dd = llvm::cantFail(dd::Package::create(1));
  std::mt19937_64 rng(99);
  auto one = dd->applyOperation(referenceGateDD<XOp>(*dd, {0}),
                                llvm::cantFail(dd::makeZeroState(1, *dd)));
  const auto out = simulate(
      mainFunc(*mod), llvm::cantFail(dd::makeZeroState(1, *dd)), *dd, rng);
  ASSERT_TRUE(succeeded(out));
  EXPECT_EQ(llvm::cantFail(dd::getVector(*out)),
            llvm::cantFail(dd::getVector(one)));
  dd->decRef(*out);
  dd->decRef(one);
}

TEST_F(QCODDFunctionalityTest, SimulateCBitConditionAndMeasurementUpdate) {
  auto zeroCondition = buildModule([](QCOProgramBuilder& b) {
    auto reg = b.allocClassicalBitRegister(1, "c");
    auto q = b.staticQubit(0);
    q = b.qcoIf(
        b.loadClassicalBit(reg, 0), q, [&](Value arg) { return b.x(arg); },
        [&](Value arg) { return arg; });
    b.sink(q);
    return SmallVector<Value>{};
  });
  auto measurementCondition = buildModule([](QCOProgramBuilder& b) {
    auto reg =
        b.allocClassicalBitRegister(1, "c", cbit::Initialization::Undefined);
    const auto inputQ = b.x(b.staticQubit(0));
    auto [q, bit] = b.measure(inputQ);
    b.storeClassicalBit(bit, reg, 0);
    q = b.qcoIf(
        b.loadClassicalBit(reg, 0), q, [&](Value arg) { return arg; },
        [&](Value arg) { return b.x(arg); });
    b.sink(q);
    return SmallVector<Value>{};
  });
  ASSERT_TRUE(zeroCondition);
  ASSERT_TRUE(measurementCondition);

  auto dd = llvm::cantFail(dd::Package::create(1));
  std::mt19937_64 rng(99);
  auto zero = llvm::cantFail(dd::makeZeroState(1, *dd));
  auto one = dd->applyOperation(referenceGateDD<XOp>(*dd, {0}),
                                llvm::cantFail(dd::makeZeroState(1, *dd)));

  const auto zeroOut =
      simulate(mainFunc(*zeroCondition),
               llvm::cantFail(dd::makeZeroState(1, *dd)), *dd, rng);
  ASSERT_TRUE(succeeded(zeroOut));
  EXPECT_EQ(llvm::cantFail(dd::getVector(*zeroOut)),
            llvm::cantFail(dd::getVector(zero)));

  const auto measurementOut =
      simulate(mainFunc(*measurementCondition),
               llvm::cantFail(dd::makeZeroState(1, *dd)), *dd, rng);
  ASSERT_TRUE(succeeded(measurementOut));
  EXPECT_EQ(llvm::cantFail(dd::getVector(*measurementOut)),
            llvm::cantFail(dd::getVector(one)));

  dd->decRef(*zeroOut);
  dd->decRef(*measurementOut);
  dd->decRef(zero);
  dd->decRef(one);
}

TEST_F(QCODDFunctionalityTest, SimulateCBitRegisterComparisons) {
  constexpr std::array comparisons{
      std::pair{arith::CmpIPredicate::eq, false},
      std::pair{arith::CmpIPredicate::ne, true},
      std::pair{arith::CmpIPredicate::ult, true},
      std::pair{arith::CmpIPredicate::ule, true},
      std::pair{arith::CmpIPredicate::ugt, false},
      std::pair{arith::CmpIPredicate::uge, false},
      std::pair{arith::CmpIPredicate::slt, false},
      std::pair{arith::CmpIPredicate::sle, false},
      std::pair{arith::CmpIPredicate::sgt, true},
      std::pair{arith::CmpIPredicate::sge, true},
  };
  for (const auto [predicate, expected] : comparisons) {
    auto mod = buildModule([&](QCOProgramBuilder& b) {
      auto reg = b.allocClassicalBitRegister(2, "c");
      auto rhs = b.getIntegerAttr(b.getIntegerType(2), 3);
      auto condition = arith::CmpIOp::create(
          b, predicate, cbit::ReadOp::create(b, rhs.getType(), reg),
          arith::ConstantOp::create(b, rhs));
      auto q = b.staticQubit(0);
      q = b.qcoIf(
          condition, q, [&](Value arg) { return b.x(arg); },
          [&](Value arg) { return arg; });
      b.sink(q);
      return SmallVector<Value>{};
    });
    ASSERT_TRUE(mod);
    expectSimulatesFromZero(mainFunc(*mod), expected);
  }
}

TEST_F(QCODDFunctionalityTest, RejectsUndefinedCBitLoad) {
  auto mod = buildModule([](QCOProgramBuilder& b) {
    auto reg =
        b.allocClassicalBitRegister(1, "c", cbit::Initialization::Undefined);
    auto q = b.staticQubit(0);
    q = b.qcoIf(
        b.loadClassicalBit(reg, 0), q, [&](Value arg) { return arg; },
        [&](Value arg) { return arg; });
    b.sink(q);
    return SmallVector<Value>{};
  });
  ASSERT_TRUE(mod);

  auto dd = llvm::cantFail(dd::Package::create(1));
  std::mt19937_64 rng(1);
  EXPECT_TRUE(failed(simulate(
      mainFunc(*mod), llvm::cantFail(dd::makeZeroState(1, *dd)), *dd, rng)));
}

TEST_F(QCODDFunctionalityTest, RejectsUndefinedCBitRegisterComparison) {
  auto mod = buildModule([](QCOProgramBuilder& b) {
    auto reg =
        b.allocClassicalBitRegister(1, "c", cbit::Initialization::Undefined);
    auto rhs = b.getIntegerAttr(b.getIntegerType(1), 0);
    auto condition =
        arith::CmpIOp::create(b, arith::CmpIPredicate::eq,
                              cbit::ReadOp::create(b, rhs.getType(), reg),
                              arith::ConstantOp::create(b, rhs));
    auto q = b.staticQubit(0);
    q = b.qcoIf(
        condition, q, [&](Value arg) { return arg; },
        [&](Value arg) { return arg; });
    b.sink(q);
    return SmallVector<Value>{};
  });
  ASSERT_TRUE(mod);

  auto dd = llvm::cantFail(dd::Package::create(1));
  std::mt19937_64 rng(1);
  EXPECT_TRUE(failed(simulate(
      mainFunc(*mod), llvm::cantFail(dd::makeZeroState(1, *dd)), *dd, rng)));
}

TEST_F(QCODDFunctionalityTest, SimulateWholeCBitRegisterReadAndWrite) {
  auto mod = buildModule([](QCOProgramBuilder& b) {
    auto reg = b.allocClassicalBitRegister(3, "c");
    auto five = arith::ConstantIntOp::create(b, 5, 3).getResult();
    cbit::WriteOp::create(b, five, reg);
    auto value = cbit::ReadOp::create(b, b.getIntegerType(3), reg).getResult();
    auto condition =
        arith::CmpIOp::create(b, arith::CmpIPredicate::eq, value, five)
            .getResult();
    auto q = b.staticQubit(0);
    q = b.qcoIf(
        condition, q, [&](Value arg) { return b.x(arg); },
        [&](Value arg) { return arg; });
    b.sink(q);
    return SmallVector<Value>{};
  });
  ASSERT_TRUE(mod);

  expectSimulatesFromZero(mainFunc(*mod), true);
}

TEST_F(QCODDFunctionalityTest, SimulateMeasureFeedsIndexSwitch) {
  // |1⟩ → measure → index_castui → index_switch case 1 applies X → |0⟩.
  auto mod = buildModule([](QCOProgramBuilder& b) {
    const auto inputQ = b.x(b.staticQubit(0));
    auto [q, bit] = b.measure(inputQ);
    auto idx =
        arith::IndexCastUIOp::create(b, b.getIndexType(), bit).getResult();
    q = b.qcoIndexSwitch(idx, q, ArrayRef<int64_t>{0, 1},
                         SmallVector<function_ref<Value(Value)>>{
                             [&](Value arg) { return arg; },
                             [&](Value arg) { return b.x(arg); },
                         },
                         [&](Value arg) { return arg; });
    b.sink(q);
    return SmallVector<Value>{};
  });
  ASSERT_TRUE(mod);

  auto dd = llvm::cantFail(dd::Package::create(1));
  std::mt19937_64 rng(3);
  auto zero = llvm::cantFail(dd::makeZeroState(1, *dd));
  const auto out = simulate(
      mainFunc(*mod), llvm::cantFail(dd::makeZeroState(1, *dd)), *dd, rng);
  ASSERT_TRUE(succeeded(out));
  EXPECT_EQ(llvm::cantFail(dd::getVector(*out)),
            llvm::cantFail(dd::getVector(zero)));
  dd->decRef(*out);
  dd->decRef(zero);
}

TEST_F(QCODDFunctionalityTest, SimulateExtUI) {
  auto mod = buildModule([](QCOProgramBuilder& b) {
    const auto inputQ = b.x(b.staticQubit(0));
    auto [q, bit] = b.measure(inputQ);
    auto extended = arith::ExtUIOp::create(b, b.getI8Type(), bit).getResult();
    auto one = arith::ConstantIntOp::create(b, 1, 8).getResult();
    auto condition =
        arith::CmpIOp::create(b, arith::CmpIPredicate::eq, extended, one)
            .getResult();
    q = b.qcoIf(
        condition, q, [&](Value arg) { return b.x(arg); },
        [&](Value arg) { return arg; });
    b.sink(q);
    return SmallVector<Value>{};
  });
  ASSERT_TRUE(mod);

  expectSimulatesFromZero(mainFunc(*mod), false);
}

TEST_F(QCODDFunctionalityTest, SimulateAndiOriShliClassical) {
  // Pack two measure bits (from |1⟩,|0⟩) as index = bit0 | (bit1 << 1) = 1,
  // then switch case 1 applies X on an idle |0⟩ target → |1⟩.
  auto mod = buildModule([](QCOProgramBuilder& b) {
    auto q0 = b.x(b.staticQubit(0));
    auto q1 = b.staticQubit(1);
    auto q2 = b.staticQubit(2);
    Value bit0;
    Value bit1;
    std::tie(q0, bit0) = b.measure(q0);
    std::tie(q1, bit1) = b.measure(q1);
    auto i0 =
        arith::IndexCastUIOp::create(b, b.getIndexType(), bit0).getResult();
    auto i1 =
        arith::IndexCastUIOp::create(b, b.getIndexType(), bit1).getResult();
    auto one = arith::ConstantIndexOp::create(b, 1).getResult();
    auto shifted = arith::ShLIOp::create(b, i1, one).getResult();
    auto packed = arith::OrIOp::create(b, i0, shifted).getResult();
    // Exercise every supported boolean and index bitwise variant. Their
    // results need not feed the quantum path: the interpreter visits all SSA
    // operations in program order.
    auto t = b.boolConstant(true);
    static_cast<void>(arith::AndIOp::create(b, bit0, t));
    static_cast<void>(arith::OrIOp::create(b, bit1, t));
    static_cast<void>(arith::XOrIOp::create(b, bit0, bit1));
    static_cast<void>(arith::AndIOp::create(b, i0, one));
    static_cast<void>(arith::XOrIOp::create(b, i0, one));
    q2 = b.qcoIndexSwitch(packed, q2, ArrayRef<int64_t>{0, 1, 2},
                          SmallVector<function_ref<Value(Value)>>{
                              [&](Value arg) { return arg; },
                              [&](Value arg) { return b.x(arg); },
                              [&](Value arg) { return arg; },
                          },
                          [&](Value arg) { return arg; });
    b.sink(q0);
    b.sink(q1);
    b.sink(q2);
    return SmallVector<Value>{};
  });
  ASSERT_TRUE(mod);

  auto dd = llvm::cantFail(dd::Package::create(3));
  std::mt19937_64 rng(11);
  // Final computational basis: |1⟩|0⟩|1⟩ after measures and case-1 X on q2.
  auto expected = llvm::cantFail(dd::makeZeroState(3, *dd));
  expected = dd->applyOperation(referenceGateDD<XOp>(*dd, {0}), expected);
  expected = dd->applyOperation(referenceGateDD<XOp>(*dd, {2}), expected);

  const auto out = simulate(
      mainFunc(*mod), llvm::cantFail(dd::makeZeroState(3, *dd)), *dd, rng);
  ASSERT_TRUE(succeeded(out));
  EXPECT_EQ(llvm::cantFail(dd::getVector(*out)),
            llvm::cantFail(dd::getVector(expected)));
  dd->decRef(*out);
  dd->decRef(expected);
}

TEST_F(QCODDFunctionalityTest, AcceptsLargestValidShift) {
  auto mod = buildModule([](QCOProgramBuilder& b) {
    auto q = b.staticQubit(0);
    auto one = arith::ConstantIndexOp::create(b, 1).getResult();
    auto amount = arith::ConstantIndexOp::create(b, 63).getResult();
    auto shifted = arith::ShLIOp::create(b, one, amount).getResult();
    auto negative = arith::CmpIOp::create(b, arith::CmpIPredicate::slt, shifted,
                                          arith::ConstantIndexOp::create(b, 0))
                        .getResult();
    q = b.qcoIf(
        negative, q, [&](Value arg) { return b.x(arg); },
        [&](Value arg) { return arg; });
    b.sink(q);
    return SmallVector<Value>{};
  });
  ASSERT_TRUE(mod);

  auto dd = llvm::cantFail(dd::Package::create(1));
  std::mt19937_64 rng(1);
  const auto out = simulate(
      mainFunc(*mod), llvm::cantFail(dd::makeZeroState(1, *dd)), *dd, rng);
  ASSERT_TRUE(succeeded(out));
  auto expected = dd->applyOperation(referenceGateDD<XOp>(*dd, {0}),
                                     llvm::cantFail(dd::makeZeroState(1, *dd)));
  EXPECT_EQ(llvm::cantFail(dd::getVector(*out)),
            llvm::cantFail(dd::getVector(expected)));
  dd->decRef(*out);
  dd->decRef(expected);
}

TEST_F(QCODDFunctionalityTest, RejectsOutOfRangeShift) {
  for (const auto [lhs, amount] :
       {std::pair<int64_t, int64_t>{1, -1}, {1, 64}, {0, 64}, {64, 64}}) {
    auto mod = buildModule([lhs, amount](QCOProgramBuilder& b) {
      auto q = b.staticQubit(0);
      auto value = arith::ConstantIndexOp::create(b, lhs).getResult();
      auto bad = lhs == amount
                     ? value
                     : arith::ConstantIndexOp::create(b, amount).getResult();
      auto shifted = arith::ShLIOp::create(b, value, bad).getResult();
      q = b.qcoIndexSwitch(shifted, q, ArrayRef<int64_t>{0},
                           SmallVector<function_ref<Value(Value)>>{
                               [&](Value arg) { return arg; },
                           },
                           [&](Value arg) { return arg; });
      b.sink(q);
      return SmallVector<Value>{};
    });
    ASSERT_TRUE(mod);

    auto dd = llvm::cantFail(dd::Package::create(1));
    std::mt19937_64 rng(1);
    EXPECT_TRUE(failed(simulate(
        mainFunc(*mod), llvm::cantFail(dd::makeZeroState(1, *dd)), *dd, rng)));
  }
}

TEST_F(QCODDFunctionalityTest, SampleUnitaryXIsDeterministic) {
  auto mod = buildModule([](QCOProgramBuilder& b) {
    auto q = b.x(b.staticQubit(0));
    b.sink(q);
    return SmallVector<Value>{};
  });
  ASSERT_TRUE(mod);

  constexpr size_t shots = 64;
  const auto hist = sample(mainFunc(*mod), shots);
  ASSERT_TRUE(succeeded(hist));
  ASSERT_EQ(hist->size(), 1U);
  EXPECT_EQ(hist->begin()->first, "1");
  EXPECT_EQ(hist->begin()->second, shots);
}

TEST_F(QCODDFunctionalityTest, SamplePreservesDeclaredStaticWidth) {
  constexpr auto index = static_cast<int64_t>(dd::Package::DEFAULT_QUBITS);
  for (const bool dynamic : {false, true}) {
    SCOPED_TRACE(dynamic);
    auto mod = buildModule([index, dynamic](QCOProgramBuilder& b) {
      auto q = b.staticQubit(index);
      if (dynamic) {
        q = b.reset(q);
      }
      b.sink(b.x(q));
      b.sink(b.x(b.staticQubit(0)));
      return SmallVector<Value>{};
    });
    ASSERT_TRUE(mod);

    std::vector<std::string> orderedShots;
    const auto histogram =
        sample(mainFunc(*mod), 8, 1, DDArgumentBindings{}, &orderedShots);
    ASSERT_TRUE(succeeded(histogram));
    auto outcome = std::string(static_cast<size_t>(index + 1), '0');
    outcome.front() = outcome.back() = '1';
    EXPECT_EQ(*histogram, (std::map<std::string, size_t>{{outcome, 8}}));
    EXPECT_EQ(orderedShots, std::vector<std::string>(8, outcome));
    DDSamplingState retained;
    ASSERT_TRUE(succeeded(sampleShots(
        mainFunc(*mod), 8, 1, orderedShots, DDArgumentBindings{}, &retained, {},
        4, [&](size_t) {
          ADD_FAILURE() << "Terminal and structured-branch sampling are serial";
          return size_t{1};
        })));
    EXPECT_EQ(orderedShots, std::vector<std::string>(8, outcome));
    EXPECT_EQ(retained.dd != nullptr, !dynamic);
  }
}

TEST_F(QCODDFunctionalityTest, SampleHadamardApproximatelyBalanced) {
  auto mod = buildModule([](QCOProgramBuilder& b) {
    auto q = b.h(b.staticQubit(0));
    b.sink(q);
    return SmallVector<Value>{};
  });
  ASSERT_TRUE(mod);

  constexpr size_t shots = 2000;
  const auto hist = sample(mainFunc(*mod), shots, 42);
  ASSERT_TRUE(succeeded(hist));
  ASSERT_EQ(hist->size(), 2U);
  EXPECT_EQ(hist->at("0") + hist->at("1"), shots);
  EXPECT_NEAR(static_cast<double>(hist->at("0")), shots / 2.0, 150.0);
}

TEST_F(QCODDFunctionalityTest, SampleResetUsesDynamicSampling) {
  auto mod = buildModule([](QCOProgramBuilder& b) {
    auto q = b.reset(b.x(b.staticQubit(0)));
    b.sink(q);
    return SmallVector<Value>{};
  });
  ASSERT_TRUE(mod);

  const auto histogram = sample(mainFunc(*mod), 16, 7);
  ASSERT_TRUE(succeeded(histogram));
  EXPECT_EQ(*histogram, (std::map<std::string, size_t>{{"0", 16}}));
}

TEST_F(QCODDFunctionalityTest, SampleDynamicMeasureIf) {
  // |1⟩ measure then identity branch; final measureAll is always "1".
  auto mod = buildModule([](QCOProgramBuilder& b) {
    const auto inputQ = b.x(b.staticQubit(0));
    auto [q, bit] = b.measure(inputQ);
    q = b.qcoIf(
        bit, q, [&](Value arg) { return arg; },
        [&](Value arg) { return b.x(arg); });
    b.sink(q);
    return SmallVector<Value>{};
  });
  ASSERT_TRUE(mod);

  constexpr size_t shots = 32;
  const auto hist = sample(mainFunc(*mod), shots, 7);
  ASSERT_TRUE(succeeded(hist));
  ASSERT_EQ(hist->size(), 1U);
  EXPECT_EQ(hist->begin()->first, "1");
  EXPECT_EQ(hist->begin()->second, shots);
}

TEST_F(QCODDFunctionalityTest, AdaptiveWorkersAndTopLevelBranches) {
  auto mod = buildModule([](QCOProgramBuilder& b) {
    auto [q, bit] = b.measure(b.h(b.staticQubit(0)));
    q = b.qcoIf(
        bit, q, [&](Value arg) { return b.h(arg); },
        [&](Value arg) { return arg; });
    b.sink(q);
    return SmallVector<Value>{};
  });
  ASSERT_TRUE(mod);

  for (const size_t workers : {1U, 2U, 4U, 0U}) {
    std::vector<std::string> first;
    std::vector<std::string> second;
    const auto a = sample(mainFunc(*mod), 512, 19, DDArgumentBindings{}, &first,
                          nullptr, {}, workers);
    const auto b = sampleShots(mainFunc(*mod), 512, 19, second,
                               DDArgumentBindings{}, nullptr, {}, workers);
    const auto countsOnly =
        sample(mainFunc(*mod), 512, 19, DDArgumentBindings{}, nullptr, nullptr,
               {}, workers);
    ASSERT_TRUE(succeeded(a));
    ASSERT_TRUE(succeeded(b));
    ASSERT_TRUE(succeeded(countsOnly));
    EXPECT_EQ(countsOnly->at("0") + countsOnly->at("1"), 512U);
    EXPECT_NEAR(static_cast<double>(countsOnly->at("1")), 128., 60.);
    std::map<std::string, size_t> firstCounts;
    for (const auto& shot : first) {
      ++firstCounts[shot];
    }
    EXPECT_EQ(*a, firstCounts);
    std::map<std::string, size_t> counts;
    for (const auto& shot : second) {
      ++counts[shot];
    }
    EXPECT_EQ(*a, counts);
    EXPECT_EQ(first.size(), 512U);
    EXPECT_EQ(second.size(), 512U);
    EXPECT_NEAR(static_cast<double>(a->at("1")), 128., 50.);
  }
}

TEST_F(QCODDFunctionalityTest, TopLevelResetBranchesPreserveCorrelations) {
  for (const bool entangled : {false, true}) {
    auto mod = buildModule([entangled](QCOProgramBuilder& b) {
      auto q0 = b.h(b.staticQubit(0));
      auto q1 = b.staticQubit(1);
      if (entangled) {
        std::tie(q0, q1) = b.cx(q0, q1);
      } else {
        q1 = b.x(q1);
      }
      b.sink(b.reset(q0));
      b.sink(q1);
      return SmallVector<Value>{};
    });
    ASSERT_TRUE(mod);
    const auto hist = sample(mainFunc(*mod), 2000, 31, DDArgumentBindings{},
                             nullptr, nullptr, {}, 2);
    ASSERT_TRUE(succeeded(hist));
    if (entangled) {
      EXPECT_NEAR(static_cast<double>(hist->at("10")), 1000., 120.);
      EXPECT_EQ(hist->at("00") + hist->at("10"), 2000U);
    } else {
      EXPECT_EQ(*hist, (std::map<std::string, size_t>{{"10", 2000}}));
    }
  }
}

TEST_F(QCODDFunctionalityTest, BranchesCopyClassicalRegisterStorage) {
  auto mod = buildModule([](QCOProgramBuilder& b) {
    auto reg =
        b.allocClassicalBitRegister(1, {}, cbit::Initialization::Undefined);
    auto [q, bit] = b.measure(b.h(b.staticQubit(0)), reg, 0);
    q = b.qcoIf(
        bit, q, [&](Value arg) { return arg; }, [&](Value arg) { return arg; });
    b.sink(q);
    return reg;
  });
  ASSERT_TRUE(mod);
  const auto hist = sample(mainFunc(*mod), 1024, 23, DDArgumentBindings{},
                           nullptr, nullptr, {}, 2);
  ASSERT_TRUE(succeeded(hist));
  EXPECT_NEAR(static_cast<double>(hist->at("0")), 512., 90.);
  EXPECT_NEAR(static_cast<double>(hist->at("1")), 512., 90.);
}

TEST_F(QCODDFunctionalityTest, MeasurementsInsideConditionalRegions) {
  for (const bool useSwitch : {false, true}) {
    auto mod = buildModule([useSwitch](QCOProgramBuilder& b) {
      auto reg = b.allocClassicalBitRegister(2, {}, cbit::Initialization::Zero);
      auto [q0, bit] = b.measure(b.h(b.staticQubit(0)), reg, 0);
      auto q1 = b.staticQubit(1);
      const auto measure = [&](Value arg) {
        return b.measure(b.h(arg), reg, 1).first;
      };
      const auto identity = [](Value arg) { return arg; };
      if (useSwitch) {
        auto index = arith::IndexCastUIOp::create(b, b.getIndexType(), bit);
        q1 = b.qcoIndexSwitch(index, q1, {1},
                              SmallVector<function_ref<Value(Value)>>{measure},
                              identity);
      } else {
        q1 = b.qcoIf(bit, q1, measure, identity);
      }
      b.sink(q0);
      b.sink(q1);
      return reg;
    });
    ASSERT_TRUE(mod);
    const auto counts = sample(mainFunc(*mod), 32768, 17);
    ASSERT_TRUE(succeeded(counts));
    ASSERT_EQ(counts->size(), 3);
    EXPECT_EQ(counts->at("00") + counts->at("01") + counts->at("11"), 32768);
    EXPECT_NEAR(static_cast<double>(counts->at("00")), 16384., 550.);
    EXPECT_NEAR(static_cast<double>(counts->at("01")), 8192., 475.);
    EXPECT_NEAR(static_cast<double>(counts->at("11")), 8192., 475.);
  }
}

TEST_F(QCODDFunctionalityTest, BranchesIsolateMemRefWritesAndPreserveAliases) {
  context->loadDialect<bufferization::BufferizationDialect>();
  auto mod = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @alias(%memory: memref<32xi1, strided<[2], offset: ?>>)
          -> memref<32xi1, strided<[2], offset: ?>> {
        return %memory : memref<32xi1, strided<[2], offset: ?>>
      }
      func.func @set(%memory: memref<32xi1, strided<[2], offset: ?>>, %value: i1) {
        %zero = arith.constant 0 : index
        %one = arith.constant 1 : index
        %size = arith.constant 32 : index
        scf.for %i = %zero to %size step %one {
          memref.store %value, %memory[%i] : memref<32xi1, strided<[2], offset: ?>>
        }
        return
      }
      func.func @main() {
        %zero = arith.constant 0 : index
        %false = arith.constant false
        %true = arith.constant true
        %one = arith.constant 1 : index
        %memory = memref.alloca() : memref<32x2xi1>
        %zeros = arith.constant dense<false> : tensor<32x2xi1>
        %ones = arith.constant dense<true> : tensor<32x2xi1>
        bufferization.materialize_in_destination %ones in writable %memory
          : (tensor<32x2xi1>, memref<32x2xi1>) -> ()
        %row = memref.subview %memory[0, %one][32, 1][1, 1]
          : memref<32x2xi1> to memref<32xi1, strided<[2], offset: ?>>
        %source = memref.alloca() : memref<32xi1>
        memref.store %false, %source[%zero] : memref<32xi1>
        memref.copy %source, %row : memref<32xi1> to memref<32xi1, strided<[2], offset: ?>>
        %alias = func.call @alias(%row) : (memref<32xi1, strided<[2], offset: ?>>)
          -> memref<32xi1, strided<[2], offset: ?>>
        %q0 = qco.static 0 : !qco.qubit
        %h = qco.h %q0 : !qco.qubit
        %measured, %bit = qco.measure %h : !qco.qubit
        qco.sink %measured : !qco.qubit
        %expected = arith.xori %bit, %true : i1
        scf.if %expected {
          bufferization.materialize_in_destination %zeros in writable %memory
            : (tensor<32x2xi1>, memref<32x2xi1>) -> ()
          func.call @set(%alias, %true) : (memref<32xi1, strided<[2], offset: ?>>, i1) -> ()
        } else {
          memref.copy %source, %alias : memref<32xi1> to memref<32xi1, strided<[2], offset: ?>>
        }
        %actual = memref.load %memory[%zero, %one] : memref<32x2xi1>
        %same = arith.cmpi eq, %actual, %expected : i1
        %initialized = memref.load %memory[%zero, %zero] : memref<32x2xi1>
        %isolated = arith.cmpi eq, %initialized, %bit : i1
        %original = memref.load %source[%zero] : memref<32xi1>
        %unchanged = arith.cmpi eq, %original, %false : i1
        %preserved = arith.andi %same, %unchanged : i1
        %matches = arith.andi %preserved, %isolated : i1
        %q1 = qco.static 1 : !qco.qubit
        %out = qco.if %matches args(%q = %q1) -> (!qco.qubit) {
          %x = qco.x %q : !qco.qubit
          qco.yield %x : !qco.qubit
        } else args(%q = %q1) {
          qco.yield %q : !qco.qubit
        }
        qco.sink %out : !qco.qubit
        return
      }
    }
  )mlir",
                                         context.get());
  ASSERT_TRUE(mod);
  const auto hist = sample(mainFunc(*mod), 1024, 23);
  ASSERT_TRUE(succeeded(hist));
  ASSERT_EQ(hist->size(), 2U);
  EXPECT_EQ(hist->count("10") + hist->count("11"), 2U);
  EXPECT_EQ(hist->begin()->second + hist->rbegin()->second, 1024U);
}

TEST_F(QCODDFunctionalityTest, BranchesThroughCountedMeasurementsAndResets) {
  auto mod = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @main() -> !cbit.reg<3> {
        %reg = cbit.alloc(#cbit.init<undefined>) : !cbit.reg<3>
        %q = qco.static 0 : !qco.qubit
        %zero = arith.constant 0 : index
        %one = arith.constant 1 : index
        %three = arith.constant 3 : index
        %out = scf.for %i = %zero to %three step %one
            iter_args(%current = %q) -> !qco.qubit {
          %h = qco.h %current : !qco.qubit
          %measured, %bit = qco.measure %h : !qco.qubit
          cbit.store %bit, %reg[%i] : !cbit.reg<3>
          %reset = qco.reset %measured : !qco.qubit
          scf.yield %reset : !qco.qubit
        }
        qco.sink %out : !qco.qubit
        return %reg : !cbit.reg<3>
      }
    }
  )mlir",
                                         context.get());
  ASSERT_TRUE(mod);

  for (const size_t workers : {1U, 4U}) {
    std::vector<std::string> first;
    std::vector<std::string> second;
    const auto a = sample(mainFunc(*mod), 2048, 41, DDArgumentBindings{},
                          &first, nullptr, {}, workers);
    const auto b = sample(mainFunc(*mod), 2048, 41, DDArgumentBindings{},
                          &second, nullptr, {}, workers);
    const auto countsOnly =
        sample(mainFunc(*mod), 2048, 41, DDArgumentBindings{}, nullptr, nullptr,
               {}, workers);
    ASSERT_TRUE(succeeded(a));
    ASSERT_TRUE(succeeded(b));
    ASSERT_TRUE(succeeded(countsOnly));
    EXPECT_EQ(first, second);
    EXPECT_EQ(*a, *b);
    EXPECT_EQ(*a, *countsOnly);
    std::map<std::string, size_t> fromShots;
    for (const auto& shot : first) {
      ++fromShots[shot];
    }
    EXPECT_EQ(*a, fromShots);
    EXPECT_EQ(a->size(), 8U);
    for (const auto& [outcome, count] : *a) {
      EXPECT_EQ(outcome.size(), 3U);
      EXPECT_NEAR(static_cast<double>(count), 256., 70.);
    }
  }
}

TEST_F(QCODDFunctionalityTest,
       BranchesThroughNestedLoopsShareBudgetAndAliases) {
  auto mod = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func private @tick() {
        %true = arith.constant true
        %false = arith.constant false
        %done = scf.while (%flag = %true) : (i1) -> i1 {
          scf.condition(%flag) %flag : i1
        } do {
        ^bb0(%flag: i1):
          scf.yield %false : i1
        }
        return
      }
      func.func @main() -> !cbit.reg<4> {
        %reg = cbit.alloc(#cbit.init<undefined>) : !cbit.reg<4>
        %q = qco.static 0 : !qco.qubit
        %zero = arith.constant 0 : index
        %one = arith.constant 1 : index
        %two = arith.constant 2 : index
        %angle = arith.constant 1.0471975511965976 : f64
        func.call @tick() : () -> ()
        %out = scf.for %i = %zero to %two step %one
            iter_args(%outerq = %q) -> !qco.qubit {
          %inner:3 = scf.while (%j = %zero, %innerq = %outerq, %alias = %reg)
              : (index, !qco.qubit, !cbit.reg<4>) -> (index, !qco.qubit, !cbit.reg<4>) {
            %condition = arith.cmpi slt, %j, %two : index
            scf.condition(%condition) %j, %innerq, %alias
              : index, !qco.qubit, !cbit.reg<4>
          } do {
          ^bb0(%j: index, %innerq: !qco.qubit, %alias: !cbit.reg<4>):
            %measured = scf.for %k = %zero to %one step %one
                iter_args(%current = %innerq) -> !qco.qubit {
              %offset = arith.muli %i, %two : index
              %index = arith.addi %offset, %j : index
              %h = qco.ry(%angle) %current : !qco.qubit
              %measured, %bit = qco.measure %h : !qco.qubit
              cbit.store %bit, %alias[%index] : !cbit.reg<4>
              %reset = qco.reset %measured : !qco.qubit
              scf.yield %reset : !qco.qubit
            }
            %next = arith.addi %j, %one : index
            scf.yield %next, %measured, %alias : index, !qco.qubit, !cbit.reg<4>
          }
          scf.yield %inner#1 : !qco.qubit
        }
        %first = cbit.load %reg[%zero] : !cbit.reg<4>
        scf.if %first {
          func.call @tick() : () -> ()
        }
        qco.sink %out : !qco.qubit
        return %reg : !cbit.reg<4>
      }
    }
  )mlir",
                                         context.get());
  ASSERT_TRUE(mod);

  const auto counts = sample(mainFunc(*mod), 8192, 43, DDArgumentBindings{},
                             nullptr, nullptr, {.maxWhileIterations = 6}, 4);
  ASSERT_TRUE(succeeded(counts));
  EXPECT_EQ(counts->size(), 16U);
  for (const auto& [outcome, count] : *counts) {
    EXPECT_EQ(outcome.size(), 4U);
    double expected = 8192.;
    for (const char bit : outcome) {
      expected *= bit == '1' ? 0.25 : 0.75;
    }
    EXPECT_NEAR(static_cast<double>(count), expected, 6 * std::sqrt(expected));
  }
  bool diagnosed = false;
  ScopedDiagnosticHandler handler(context.get(), [&](Diagnostic& diagnostic) {
    diagnosed |= diagnostic.str().find("configured while-iteration limit") !=
                 std::string::npos;
    return success();
  });
  EXPECT_TRUE(failed(sample(mainFunc(*mod), 8192, 43, DDArgumentBindings{},
                            nullptr, nullptr, {.maxWhileIterations = 5}, 4)));
  EXPECT_TRUE(diagnosed);
}

TEST_F(QCODDFunctionalityTest, WhileConditionProducesZeroTripResults) {
  auto mod = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @main() -> i1 {
        %q = qco.static 0 : !qco.qubit
        %false = arith.constant false
        %out:2 = scf.while (%current = %q)
            : (!qco.qubit) -> (!qco.qubit, i1) {
          %h = qco.h %current : !qco.qubit
          %measured, %bit = qco.measure %h : !qco.qubit
          %corrected = qco.if %bit args(%arm = %measured) -> (!qco.qubit) {
            %x = qco.x %arm : !qco.qubit
            qco.yield %x : !qco.qubit
          } else args(%arm = %measured) {
            qco.yield %arm : !qco.qubit
          }
          scf.condition(%false) %corrected, %bit : !qco.qubit, i1
        } do {
        ^bb0(%current: !qco.qubit, %bit: i1):
          scf.yield %current : !qco.qubit
        }
        qco.sink %out#0 : !qco.qubit
        return %out#1 : i1
      }
    }
  )mlir",
                                         context.get());
  ASSERT_TRUE(mod);
  const auto counts = sample(mainFunc(*mod), 1024, 17, DDArgumentBindings{},
                             nullptr, nullptr, {.maxWhileIterations = 0});
  ASSERT_TRUE(succeeded(counts));
  EXPECT_EQ(counts->at("0") + counts->at("1"), 1024U);
  EXPECT_NEAR(static_cast<double>(counts->at("1")), 512., 90.);
}

TEST_F(QCODDFunctionalityTest, WhileMeasurementControlsRepeatUntilSuccess) {
  auto mod = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @main(%angle: f64) -> i1 {
        %q = qco.static 0 : !qco.qubit
        %false = arith.constant false
        %true = arith.constant true
        %out:2 = scf.while (%current = %q, %parity = %false)
            : (!qco.qubit, i1) -> (!qco.qubit, i1) {
          %h = qco.ry(%angle) %current : !qco.qubit
          %measured, %bit = qco.measure %h : !qco.qubit
          %retry = arith.xori %bit, %true : i1
          scf.condition(%retry) %measured, %parity : !qco.qubit, i1
        } do {
        ^bb0(%current: !qco.qubit, %parity: i1):
          %reset = qco.reset %current : !qco.qubit
          %next = arith.xori %parity, %true : i1
          scf.yield %reset, %next : !qco.qubit, i1
        }
        qco.sink %out#0 : !qco.qubit
        return %out#1 : i1
      }
    }
  )mlir",
                                         context.get());
  ASSERT_TRUE(mod);
  auto func = mainFunc(*mod);
  constexpr size_t shots = 32768;
  for (const double successProbability : {0.5, 1. / 1024.}) {
    SCOPED_TRACE(successProbability);
    DDArgumentBindings bindings;
    bindings[func.getArgument(0)] =
        FloatAttr::get(Float64Type::get(context.get()),
                       2 * std::asin(std::sqrt(successProbability)));
    const auto counts = sample(func, shots, 17, bindings);
    ASSERT_TRUE(succeeded(counts));
    EXPECT_EQ(counts->at("0") + counts->at("1"), shots);
    // Odd failure counts have probability p(1-p) + p(1-p)^3 + ... .
    const double oddProbability =
        (1 - successProbability) / (2 - successProbability);
    EXPECT_NEAR(static_cast<double>(counts->at("1")), shots * oddProbability,
                600.);
  }
}

TEST_F(QCODDFunctionalityTest, ConcurrentSamplingSharesReadOnlyContext) {
  auto mod = buildModule([](QCOProgramBuilder& b) {
    auto [q, bit] = b.measure(b.h(b.staticQubit(0)));
    q = b.qcoIf(
        bit, q, [&](Value arg) { return b.h(arg); },
        [&](Value arg) { return arg; });
    b.sink(q);
    return SmallVector<Value>{};
  });
  ASSERT_TRUE(mod);
  const auto run = [&] {
    return sample(mainFunc(*mod), 128, 29, DDArgumentBindings{}, nullptr,
                  nullptr, {}, 4);
  };
  auto first = std::async(std::launch::async, run);
  auto second = std::async(std::launch::async, run);
  auto a = first.get();
  auto b = second.get();
  ASSERT_TRUE(succeeded(a));
  ASSERT_TRUE(succeeded(b));
  EXPECT_EQ(*a, *b);
}

TEST_F(QCODDFunctionalityTest, SeededSamplingDoesNotDependOnWorkerGrant) {
  // An untaken external call keeps this on the conservative per-shot path.
  auto mod = parseSourceString<ModuleOp>(R"mlir(
module {
  func.func private @external()
func.func @coin(%q: !qco.qubit) -> (i1, !qco.qubit) {
 %h = qco.h %q : !qco.qubit
 %m, %b = qco.measure %h : !qco.qubit
 return %b, %m : i1, !qco.qubit
}
func.func @main() -> i1 attributes {mqt.entry_point} {
 %false = arith.constant false
 scf.if %false { func.call @external() : () -> () }
 %q = qco.static 0 : !qco.qubit
 %a:2 = func.call @coin(%q) : (!qco.qubit) -> (i1, !qco.qubit)
 %r = qco.reset %a#1 : !qco.qubit
 %b:2 = func.call @coin(%r) : (!qco.qubit) -> (i1, !qco.qubit)
 qco.sink %b#1 : !qco.qubit
 return %b#0 : i1
}
}
  )mlir",
                                         context.get());
  ASSERT_TRUE(mod);
  std::map<std::string, size_t> expected;
  std::vector<std::string> expectedSamples;
  for (const size_t grant : {1U, 2U, 4U}) {
    SCOPED_TRACE(grant);
    std::vector<std::string> samples;
    auto counts = sample(
        mainFunc(*mod), 1024, 17, DDArgumentBindings{}, &samples, nullptr, {},
        4, [grant](size_t requested) { return std::min(grant, requested); });
    ASSERT_TRUE(succeeded(counts));
    ASSERT_EQ(samples.size(), 1024);
    ASSERT_EQ(counts->size(), 2);
    if (grant == 1) {
      expected = *counts;
      expectedSamples = samples;
    } else {
      EXPECT_EQ(*counts, expected);
      EXPECT_EQ(samples, expectedSamples);
    }
  }
}

TEST_F(QCODDFunctionalityTest, CalledMeasurementsPreserveBindingsAndInput) {
  auto mod = parseSourceString<ModuleOp>(R"mlir(
module {
  func.func private @coin(%q: !qco.qubit) -> (i1, !qco.qubit) {
    %h = qco.h %q : !qco.qubit
    %m, %b = qco.measure %h : !qco.qubit
    return %b, %m : i1, !qco.qubit
  }
  func.func private @nested(%q: !qco.qubit) -> (i1, !qco.qubit) {
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %two = arith.constant 2 : index
    %false = arith.constant false
    %b, %m = scf.for %i = %zero to %two step %one
        iter_args(%bit = %false, %arg = %q) -> (i1, !qco.qubit) {
      %next, %out = func.call @coin(%arg) : (!qco.qubit) -> (i1, !qco.qubit)
      scf.yield %next, %out : i1, !qco.qubit
    }
    return %b, %m : i1, !qco.qubit
  }
  func.func private @main(%flag: i1, %qs: tensor<?x!qco.qubit>)
      -> (i1, i1, tensor<?x!qco.qubit>) {
    %zero = arith.constant 0 : index
    %rest, %q = qtensor.extract %qs[%zero] : tensor<?x!qco.qubit>
    %bit, %m = func.call @nested(%q) : (!qco.qubit) -> (i1, !qco.qubit)
    %flip = arith.xori %bit, %flag : i1
    %out = qco.if %flip args(%arg = %m) -> (!qco.qubit) {
      %x = qco.x %arg : !qco.qubit
      qco.yield %x : !qco.qubit
    } else args(%arg = %m) {
      qco.yield %arg : !qco.qubit
    }
    %measured, %result = qco.measure %out : !qco.qubit
    %qs1 = qtensor.insert %measured into %rest[%zero] : tensor<?x!qco.qubit>
    return %bit, %result, %qs1 : i1, i1, tensor<?x!qco.qubit>
  }
})mlir",
                                         context.get());
  ASSERT_TRUE(mod);
  const auto print = [&] {
    std::string result;
    llvm::raw_string_ostream stream(result);
    mod->print(stream);
    return result;
  };
  const auto original = print();
  auto func = mainFunc(*mod);
  DDArgumentBindings bindings;
  bindings[func.getArgument(0)] =
      IntegerAttr::get(IntegerType::get(context.get(), 1), 1);
  bindings[func.getArgument(1)] =
      IntegerAttr::get(IndexType::get(context.get()), 2);
  const auto run = [&] {
    return sample(func, 64, 42, bindings, nullptr, nullptr, {}, 4, [](size_t) {
      ADD_FAILURE() << "Called measurements should share shots";
      return size_t{1};
    });
  };
  auto first = std::async(std::launch::async, run);
  auto second = std::async(std::launch::async, run);
  const auto counts = first.get();
  const auto repeated = second.get();
  ASSERT_TRUE(succeeded(counts));
  ASSERT_TRUE(succeeded(repeated));
  EXPECT_EQ(*counts, *repeated);
  ASSERT_EQ(counts->size(), 2U);
  EXPECT_GT(counts->at("10"), 0U);
  EXPECT_GT(counts->at("11"), 0U);
  EXPECT_EQ(counts->at("10") + counts->at("11"), 64U);
  EXPECT_EQ(print(), original);
  bindings[mod->lookupSymbol<func::FuncOp>("coin").getArgument(0)] =
      IntegerAttr::get(IntegerType::get(context.get(), 1), 1);
  EXPECT_TRUE(failed(sample(func, 64, 42, bindings)));
}

TEST_F(QCODDFunctionalityTest, DisabledContextUsesOneSamplingWorker) {
  auto mod = buildModule([](QCOProgramBuilder& b) {
    auto [q, bit] = b.measure(b.h(b.staticQubit(0)));
    q = b.qcoIf(
        bit, q, [&](Value arg) { return b.x(arg); },
        [&](Value arg) { return arg; });
    b.sink(q);
    return bit;
  });
  ASSERT_TRUE(mod);
  context->disableMultithreading();
  std::vector<std::string> serial;
  std::vector<std::string> capped;
  ASSERT_TRUE(succeeded(sample(mainFunc(*mod), 512, 29, DDArgumentBindings{},
                               &serial, nullptr, {}, 1)));
  ASSERT_TRUE(succeeded(sample(mainFunc(*mod), 512, 29, DDArgumentBindings{},
                               &capped, nullptr, {}, 4)));
  EXPECT_EQ(capped, serial);
}

TEST_F(QCODDFunctionalityTest, SampleHandlesZeroShotsAndSimulationFailure) {
  auto unitary = buildModule([](QCOProgramBuilder& b) {
    auto q = b.x(b.staticQubit(0));
    b.sink(q);
    return SmallVector<Value>{};
  });
  ASSERT_TRUE(unitary);

  const auto empty = sample(mainFunc(*unitary), 0, 1);
  ASSERT_TRUE(succeeded(empty));
  EXPECT_TRUE(empty->empty());
  const auto emptyParallel = sample(
      mainFunc(*unitary), 0, 1, DDArgumentBindings{}, nullptr, nullptr, {}, 8);
  ASSERT_TRUE(succeeded(emptyParallel));
  EXPECT_TRUE(emptyParallel->empty());

  auto dynamic = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @main(%theta: f64) {
        %q = qco.static 0 : !qco.qubit
        %out = qco.rz(%theta) %q : !qco.qubit
        qco.sink %out : !qco.qubit
        return
      }
    }
  )mlir",
                                             context.get());
  ASSERT_TRUE(dynamic);
  EXPECT_TRUE(failed(sample(mainFunc(*dynamic), 1, 1)));

  auto measuredDynamic = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @main(%theta: f64) {
        %q = qco.static 0 : !qco.qubit
        %measured, %bit = qco.measure %q : !qco.qubit
        %out = qco.rz(%theta) %measured : !qco.qubit
        qco.sink %out : !qco.qubit
        return
      }
    }
  )mlir",
                                                     context.get());
  ASSERT_TRUE(measuredDynamic);
  EXPECT_TRUE(failed(sample(mainFunc(*measuredDynamic), 1, 1)));
}

TEST_F(QCODDFunctionalityTest, EmbedsWideLocalMatrixWithoutRegisterLimit) {
  auto mod = buildModule([](QCOProgramBuilder& b) {
    SmallVector<Value, 13> qs;
    for (int64_t i = 0; i < 13; ++i) {
      qs.push_back(b.staticQubit(i));
    }
    auto outs = b.inv(
        {qs[0], qs[4], qs[8], qs[12]}, [&](ValueRange t) -> SmallVector<Value> {
          return {b.rx(0.2, t[0]), b.ry(0.3, t[1]), b.rz(0.4, t[2]), b.h(t[3])};
        });
    for (size_t i = 0; i < qs.size(); ++i) {
      if (i == 0) {
        qs[i] = outs[0];
      } else if (i == 4) {
        qs[i] = outs[1];
      } else if (i == 8) {
        qs[i] = outs[2];
      } else if (i == 12) {
        qs[i] = outs[3];
      }
    }
    for (Value q : qs) {
      b.sink(q);
    }
    return SmallVector<Value>{};
  });
  ASSERT_TRUE(mod);

  expectEqualToReference(mainFunc(*mod), 13,
                         {
                             referenceGate<RXOp>({0}, std::array{-0.2}),
                             referenceGate<RYOp>({4}, std::array{-0.3}),
                             referenceGate<RZOp>({8}, std::array{-0.4}),
                             referenceGate<HOp>({12}),
                         });
}

TEST_F(QCODDFunctionalityTest, RejectsUnsupportedOrUnboundClassicalOperations) {
  for (const StringRef source : {
           R"mlir(module {
             func.func @main(%c: i1) {
               %q = qco.static 0 : !qco.qubit
               %bad = arith.index_castui %c : i1 to index
               qco.sink %q : !qco.qubit
               return
             }
           })mlir",
           R"mlir(module {
             func.func @main(%unmapped: i1) {
               %q = qco.static 0 : !qco.qubit
               %true = arith.constant true
               %bad = arith.andi %unmapped, %true : i1
               qco.sink %q : !qco.qubit
               return
             }
           })mlir",
           R"mlir(module {
             func.func @main(%unmapped: index) {
               %q = qco.static 0 : !qco.qubit
               %one = arith.constant 1 : index
               %bad = arith.ori %unmapped, %one : index
               qco.sink %q : !qco.qubit
               return
             }
           })mlir",
           R"mlir(module {
             func.func @main() {
               %bad = arith.constant 1.0 : f32
               return
             }
           })mlir",
           R"mlir(module {
             func.func @main() {
               %one = arith.constant 1 : i32
               %bad = arith.sitofp %one : i32 to f32
               return
             }
           })mlir",
           R"mlir(module {
             func.func @main() {
               %q = qco.static 0 : !qco.qubit
               %one = arith.constant 1.0 : f64
               %bad = math.erf %one : f64
               qco.sink %q : !qco.qubit
               return
             }
           })mlir",
       }) {
    expectMlirSimulationFails(1, source);
  }
}
TEST_F(QCODDFunctionalityTest, RejectsUnmappedClassicalControl) {
  for (const StringRef source : {
           R"mlir(
    module {
      func.func @main(%condition: i1) {
        %q = qco.static 0 : !qco.qubit
        %out = qco.if %condition args(%arg = %q) -> (!qco.qubit) {
          qco.yield %arg : !qco.qubit
        } else args(%arg = %q) {
          qco.yield %arg : !qco.qubit
        }
        qco.sink %out : !qco.qubit
        return
      }
    }
  )mlir",
           R"mlir(
    module {
      func.func @main(%index: index) {
        %q = qco.static 0 : !qco.qubit
        %out = qco.index_switch %index -> !qco.qubit
        default args(%arg = %q) {
          qco.yield %arg : !qco.qubit
        }
        qco.sink %out : !qco.qubit
        return
      }
    }
  )mlir",
       }) {
    auto mod = parseSourceString<ModuleOp>(source, context.get());
    ASSERT_TRUE(mod);
    auto dd = llvm::cantFail(dd::Package::create(1));
    std::mt19937_64 rng(1);
    EXPECT_TRUE(failed(simulate(
        mainFunc(*mod), llvm::cantFail(dd::makeZeroState(1, *dd)), *dd, rng)));
  }
}

TEST_F(QCODDFunctionalityTest, BindsClassicalIfResults) {
  auto mod = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @main() {
        %q = qco.static 0 : !qco.qubit
        %true = arith.constant true
        %false = arith.constant false
        %flag, %q1 = qco.if %true args(%arg = %q) -> (i1, !qco.qubit) {
          qco.yield %false, %arg : i1, !qco.qubit
        } else args(%arg = %q) {
          qco.yield %true, %arg : i1, !qco.qubit
        }
        %q2 = qco.if %flag args(%arg = %q1) -> (!qco.qubit) {
          qco.yield %arg : !qco.qubit
        } else args(%arg = %q1) {
          %x = qco.x %arg : !qco.qubit
          qco.yield %x : !qco.qubit
        }
        qco.sink %q2 : !qco.qubit
        return
      }
    }
  )mlir",
                                         context.get());
  ASSERT_TRUE(mod);
  auto dd = llvm::cantFail(dd::Package::create(1));
  std::mt19937_64 rng(1);
  const auto out = simulate(
      mainFunc(*mod), llvm::cantFail(dd::makeZeroState(1, *dd)), *dd, rng);
  ASSERT_TRUE(succeeded(out));
  auto expected = dd->applyOperation(referenceGateDD<XOp>(*dd, {0}),
                                     llvm::cantFail(dd::makeZeroState(1, *dd)));
  EXPECT_EQ(llvm::cantFail(dd::getVector(*out)),
            llvm::cantFail(dd::getVector(expected)));
  dd->decRef(*out);
  dd->decRef(expected);
}

TEST_F(QCODDFunctionalityTest, BindsClassicalIndexResults) {
  auto mod = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @main() {
        %q = qco.static 0 : !qco.qubit
        %true = arith.constant true
        %zero = arith.constant 0 : index
        %one = arith.constant 1 : index
        %index, %q1 = qco.if %true args(%arg = %q)
            -> (index, !qco.qubit) {
          qco.yield %one, %arg : index, !qco.qubit
        } else args(%arg = %q) {
          qco.yield %zero, %arg : index, !qco.qubit
        }
        %q2 = qco.index_switch %index -> !qco.qubit
        case 1 args(%arg = %q1) {
          %x = qco.x %arg : !qco.qubit
          qco.yield %x : !qco.qubit
        }
        default args(%arg = %q1) {
          qco.yield %arg : !qco.qubit
        }
        qco.sink %q2 : !qco.qubit
        return
      }
    }
  )mlir",
                                         context.get());
  ASSERT_TRUE(mod);
  auto dd = llvm::cantFail(dd::Package::create(1));
  std::mt19937_64 rng(1);
  const auto out = simulate(
      mainFunc(*mod), llvm::cantFail(dd::makeZeroState(1, *dd)), *dd, rng);
  ASSERT_TRUE(succeeded(out));
  auto expected = dd->applyOperation(referenceGateDD<XOp>(*dd, {0}),
                                     llvm::cantFail(dd::makeZeroState(1, *dd)));
  EXPECT_EQ(llvm::cantFail(dd::getVector(*out)),
            llvm::cantFail(dd::getVector(expected)));
  dd->decRef(*out);
  dd->decRef(expected);
}

TEST_F(QCODDFunctionalityTest, RejectsUnboundClassicalRegionResults) {
  for (const StringRef source : {
           R"mlir(module {
             func.func @main(%unmapped: i1) {
               %q = qco.static 0 : !qco.qubit
               %true = arith.constant true
               %result, %out = qco.if %true args(%arg = %q)
                   -> (i1, !qco.qubit) {
                 qco.yield %unmapped, %arg : i1, !qco.qubit
               } else args(%arg = %q) {
                 qco.yield %true, %arg : i1, !qco.qubit
               }
               qco.sink %out : !qco.qubit
               return
             }
           })mlir",
           R"mlir(module {
             func.func @main(%unmapped: index) {
               %q = qco.static 0 : !qco.qubit
               %true = arith.constant true
               %zero = arith.constant 0 : index
               %result, %out = qco.if %true args(%arg = %q)
                   -> (index, !qco.qubit) {
                 qco.yield %unmapped, %arg : index, !qco.qubit
               } else args(%arg = %q) {
                 qco.yield %zero, %arg : index, !qco.qubit
               }
               qco.sink %out : !qco.qubit
               return
             }
           })mlir",
       }) {
    expectMlirSimulationFails(1, source);
  }
}
TEST_F(QCODDFunctionalityTest, Rejects) {
  {
    auto mod = buildModule([](QCOProgramBuilder& b) {
      auto q0 = b.staticQubit(0);
      std::tie(q0, std::ignore) = b.measure(q0);
      b.sink(q0);
      return SmallVector<Value>{};
    });
    ASSERT_TRUE(mod);
    auto dd = llvm::cantFail(dd::Package::create(1));
    EXPECT_TRUE(failed(buildFunctionality(mainFunc(*mod), *dd)));
  }

  {
    auto mod = buildModule([](QCOProgramBuilder& b) {
      auto q = b.reset(b.staticQubit(0));
      b.sink(q);
      return SmallVector<Value>{};
    });
    ASSERT_TRUE(mod);
    auto dd = llvm::cantFail(dd::Package::create(1));
    EXPECT_TRUE(failed(buildFunctionality(mainFunc(*mod), *dd)));
  }

  {
    auto mod = buildModule([](QCOProgramBuilder& b) {
      auto q0 = b.staticQubit(0);
      auto q1 = b.staticQubit(1);
      q0 = b.h(q0);
      b.sink(q0);
      b.sink(q1);
      return SmallVector<Value>{};
    });
    ASSERT_TRUE(mod);
    auto dd = llvm::cantFail(dd::Package::create(1));
    const auto functionality = buildFunctionality(mainFunc(*mod), *dd);
    ASSERT_TRUE(succeeded(functionality));
    EXPECT_EQ(dd->qubits(), 2U);
    dd->decRef(*functionality);
    EXPECT_TRUE(failed(simulate(
        mainFunc(*mod), llvm::cantFail(dd::makeZeroState(1, *dd)), *dd, rng)));
  }

  expectMlirFails(1, R"mlir(
    module {
      func.func @main(%qarg: !qco.qubit) {
        %q = qco.static 0 : !qco.qubit
        %q1 = qco.h %qarg : !qco.qubit
        qco.sink %q : !qco.qubit
        qco.sink %q1 : !qco.qubit
        return
      }
    }
  )mlir");
  expectMlirFails(1, R"mlir(
    module {
      func.func @main(%qarg: !qco.qubit) {
        %q = qco.static 0 : !qco.qubit
        %q1 = qco.barrier %qarg : !qco.qubit
        qco.sink %q : !qco.qubit
        qco.sink %q1 : !qco.qubit
        return
      }
    }
  )mlir");
  expectMlirFails(1, R"mlir(
    module {
      func.func @main(%qarg: !qco.qubit) {
        %q = qco.static 0 : !qco.qubit
        %q_out = qco.inv (%q_in = %qarg) {
          %q1 = qco.x %q_in : !qco.qubit
          qco.yield %q1 : !qco.qubit
        } : {!qco.qubit} -> {!qco.qubit}
        qco.sink %q : !qco.qubit
        qco.sink %q_out : !qco.qubit
        return
      }
    }
  )mlir");
  expectMlirFails(1, R"mlir(
    module {
      func.func @main(%qarg: !qco.qubit) {
        %q = qco.static 0 : !qco.qubit
        %c_out, %t_out = qco.ctrl(%qarg) targets(%t = %q) {
          %t1 = qco.x %t : !qco.qubit
          qco.yield %t1 : !qco.qubit
        } : ({!qco.qubit}, {!qco.qubit})
        qco.sink %c_out : !qco.qubit
        qco.sink %t_out : !qco.qubit
        return
      }
    }
  )mlir");
  expectMlirFails(1, R"mlir(
    module {
      func.func @main(%theta: f64) {
        %q = qco.static 0 : !qco.qubit
        %q1 = qco.rz(%theta) %q : !qco.qubit
        qco.sink %q1 : !qco.qubit
        return
      }
    }
  )mlir");
  expectMlirFails(0, R"mlir(
    module {
      func.func @main(%theta: f64) {
        qco.gphase(%theta)
        return
      }
    }
  )mlir");
  expectMlirFails(1, R"mlir(
    module {
      func.func @main(%theta: f64) {
        %q = qco.static 0 : !qco.qubit
        %q_out = qco.inv (%q_in = %q) {
          %q1 = qco.rz(%theta) %q_in : !qco.qubit
          qco.yield %q1 : !qco.qubit
        } : {!qco.qubit} -> {!qco.qubit}
        qco.sink %q_out : !qco.qubit
        return
      }
    }
  )mlir");
  expectMlirFails(2, R"mlir(
    module {
      func.func @main(%theta: f64) {
        %q0 = qco.static 0 : !qco.qubit
        %q1 = qco.static 1 : !qco.qubit
        %c_out, %t_out = qco.ctrl(%q0) targets(%t = %q1) {
          %t1 = qco.rz(%theta) %t : !qco.qubit
          qco.yield %t1 : !qco.qubit
        } : ({!qco.qubit}, {!qco.qubit})
        qco.sink %c_out : !qco.qubit
        qco.sink %t_out : !qco.qubit
        return
      }
    }
  )mlir");

  for (const bool composed : {false, true}) {
    auto wideModifier = buildModule([composed](QCOProgramBuilder& b) {
      SmallVector<Value, 11> qubits;
      for (int64_t i = 0; i < 11; ++i) {
        qubits.push_back(b.staticQubit(i));
      }
      auto outputs = b.inv(qubits, [&](ValueRange args) -> SmallVector<Value> {
        SmallVector<Value> results(args.begin(), args.end());
        results[0] = b.x(results[0]);
        if (composed) {
          results[1] = b.x(results[1]);
        }
        return results;
      });
      for (Value output : outputs) {
        b.sink(output);
      }
      return SmallVector<Value>{};
    });
    ASSERT_TRUE(wideModifier);
    auto wideDD = llvm::cantFail(dd::Package::create(11));
    EXPECT_TRUE(failed(buildFunctionality(mainFunc(*wideModifier), *wideDD)));
  }
}

TEST_F(QCODDFunctionalityTest, ExecuteParameterizedGateCallsWithGlobalPhase) {
  auto mod = parseSourceString<ModuleOp>(R"mlir(module {
    func.func private @gate(%angle: f64, %q: !qco.qubit) -> !qco.qubit
        attributes {mqt.unitary} {
      %scale = arith.constant -0.5 : f64
      %phase = arith.mulf %angle, %scale : f64
      qco.gphase(%phase)
      %out = qco.rx(%angle) %q : !qco.qubit
      return %out : !qco.qubit
    }
    func.func @main(%angle: f64) {
      %q = qco.static 0 : !qco.qubit
      %a = qco.call @gate(%angle, %q) : (f64, !qco.qubit) -> !qco.qubit
      %b = qco.call @gate(%angle, %a) : (f64, !qco.qubit) -> !qco.qubit
      qco.sink %b : !qco.qubit
      return
    }
  })mlir",
                                         context.get());
  ASSERT_TRUE(mod);
  auto function = mainFunc(*mod);
  DDArgumentBindings bindings;
  bindings[function.getArgument(0)] =
      FloatAttr::get(Float64Type::get(context.get()), std::numbers::pi / 2);
  auto packageOwner = llvm::cantFail(dd::Package::create(1));
  auto& package = *packageOwner;
  auto result = buildFunctionality(function, package, bindings);
  ASSERT_TRUE(succeeded(result));
  const auto matrix = llvm::cantFail(dd::getMatrix(*result, 1));
  for (size_t row = 0; row < 2; ++row) {
    for (size_t column = 0; column < 2; ++column) {
      EXPECT_NEAR(std::abs(matrix[row][column] - (row == column ? 0. : -1.)),
                  0., 1e-12);
    }
  }
}

TEST_F(QCODDFunctionalityTest, SimulateScfForAndFuncCallWithClassicalValues) {
  auto mod = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @flip_if(%q: !qco.qubit, %bit: i1, %i: index)
          -> (!qco.qubit, i1, index) {
        %c0 = arith.constant 0 : index
        %at_zero = arith.cmpi eq, %i, %c0 : index
        %cond = arith.andi %bit, %at_zero : i1
        %q1 = qco.if %cond args(%qin = %q) -> (!qco.qubit) {
          %qx = qco.x %qin : !qco.qubit
          qco.yield %qx : !qco.qubit
        } else args(%qin = %q) {
          qco.yield %qin : !qco.qubit
        }
        return %q1, %bit, %i : !qco.qubit, i1, index
      }
      func.func @main() {
        %q = qco.static 0 : !qco.qubit
        %true = arith.constant true
        %c0 = arith.constant 0 : index
        %c1 = arith.constant 1 : index
        %c3 = arith.constant 3 : index
        %q1, %bit1, %i1 = scf.for %iv = %c0 to %c3 step %c1
            iter_args(%qarg = %q, %barg = %true, %iarg = %c0)
            -> (!qco.qubit, i1, index) {
          %q2, %bout, %iout = func.call @flip_if(%qarg, %barg, %iv)
              : (!qco.qubit, i1, index) -> (!qco.qubit, i1, index)
          scf.yield %q2, %bout, %iout : !qco.qubit, i1, index
        }
        qco.sink %q1 : !qco.qubit
        return
      }
    }
  )mlir",
                                         context.get());
  ASSERT_TRUE(mod);
  expectSimulatesFromZero(mainFunc(*mod), true);
}

TEST_F(QCODDFunctionalityTest, ScfForCarriesQubitsSimultaneously) {
  auto mod = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @main() {
        %q0 = qco.static 0 : !qco.qubit
        %q1 = qco.static 1 : !qco.qubit
        %c0 = arith.constant 0 : index
        %c1 = arith.constant 1 : index
        %c2 = arith.constant 2 : index
        %a, %b = scf.for %iv = %c0 to %c2 step %c1
            iter_args(%x = %q0, %y = %q1)
            -> (!qco.qubit, !qco.qubit) {
          scf.yield %y, %x : !qco.qubit, !qco.qubit
        }
        %flipped = qco.x %a : !qco.qubit
        qco.sink %flipped : !qco.qubit
        qco.sink %b : !qco.qubit
        return
      }
    }
  )mlir",
                                         context.get());
  ASSERT_TRUE(mod);

  const auto histogram = sample(mainFunc(*mod), 1, 1);
  ASSERT_TRUE(succeeded(histogram));
  EXPECT_EQ(*histogram, (std::map<std::string, size_t>{{"01", 1}}));
}

TEST_F(QCODDFunctionalityTest, ScfForCarriesScalarsSimultaneously) {
  auto mod = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @main() {
        %q = qco.static 0 : !qco.qubit
        %c0 = arith.constant 0 : index
        %c1 = arith.constant 1 : index
        %c2 = arith.constant 2 : index
        %zero = arith.constant 0 : i8
        %one = arith.constant 1 : i8
        %a, %b = scf.for %iv = %c0 to %c2 step %c1
            iter_args(%x = %zero, %y = %one) -> (i8, i8) {
          scf.yield %y, %x : i8, i8
        }
        %is_zero = arith.cmpi eq, %a, %zero : i8
        %out = qco.if %is_zero args(%arg = %q) -> (!qco.qubit) {
          %flipped = qco.x %arg : !qco.qubit
          qco.yield %flipped : !qco.qubit
        } else args(%arg = %q) {
          qco.yield %arg : !qco.qubit
        }
        qco.sink %out : !qco.qubit
        return
      }
    }
  )mlir",
                                         context.get());
  ASSERT_TRUE(mod);
  expectSimulatesFromZero(mainFunc(*mod), true);
}

TEST_F(QCODDFunctionalityTest, ScfForCarriesRegistersSimultaneously) {
  auto mod = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @main() {
        %q = qco.static 0 : !qco.qubit
        %r0 = cbit.alloc(#cbit.init<zero>) : !cbit.reg<1>
        %r1 = cbit.alloc(#cbit.init<zero>) : !cbit.reg<1>
        %true = arith.constant true
        %c0 = arith.constant 0 : index
        %c1 = arith.constant 1 : index
        %c2 = arith.constant 2 : index
        cbit.store %true, %r1[%c0] : !cbit.reg<1>
        %a, %b = scf.for %iv = %c0 to %c2 step %c1
            iter_args(%x = %r0, %y = %r1) -> (!cbit.reg<1>, !cbit.reg<1>) {
          scf.yield %y, %x : !cbit.reg<1>, !cbit.reg<1>
        }
        %bit = cbit.load %a[%c0] : !cbit.reg<1>
        %out = qco.if %bit args(%arg = %q) -> (!qco.qubit) {
          qco.yield %arg : !qco.qubit
        } else args(%arg = %q) {
          %flipped = qco.x %arg : !qco.qubit
          qco.yield %flipped : !qco.qubit
        }
        qco.sink %out : !qco.qubit
        return
      }
    }
  )mlir",
                                         context.get());
  ASSERT_TRUE(mod);
  expectSimulatesFromZero(mainFunc(*mod), true);
}

TEST_F(QCODDFunctionalityTest, ScfForSnapshotsYieldedInductionValue) {
  auto mod = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @main() {
        %q = qco.static 0 : !qco.qubit
        %cm1 = arith.constant -1 : index
        %c0 = arith.constant 0 : index
        %c1 = arith.constant 1 : index
        %c2 = arith.constant 2 : index
        %out, %last = scf.for %iv = %c0 to %c2 step %c1
            iter_args(%qarg = %q, %prev = %cm1) -> (!qco.qubit, index) {
          %same = arith.cmpi eq, %prev, %iv : index
          %next = qco.if %same args(%arg = %qarg) -> (!qco.qubit) {
            %flipped = qco.x %arg : !qco.qubit
            qco.yield %flipped : !qco.qubit
          } else args(%arg = %qarg) {
            qco.yield %arg : !qco.qubit
          }
          scf.yield %next, %iv : !qco.qubit, index
        }
        qco.sink %out : !qco.qubit
        return
      }
    }
  )mlir",
                                         context.get());
  ASSERT_TRUE(mod);
  expectSimulatesFromZero(mainFunc(*mod), false);
}

TEST_F(QCODDFunctionalityTest, RepeatedCallsRespectNearestSymbolTable) {
  auto mod = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @gate(%q: !qco.qubit) -> !qco.qubit {
        %out = qco.x %q : !qco.qubit
        return %out : !qco.qubit
      }
      module @nested {
        func.func @gate(%q: !qco.qubit) -> !qco.qubit {
          %out = qco.h %q : !qco.qubit
          return %out : !qco.qubit
        }
        func.func @main(%q: !qco.qubit) -> !qco.qubit {
          %a = func.call @gate(%q) : (!qco.qubit) -> !qco.qubit
          %b = func.call @gate(%a) : (!qco.qubit) -> !qco.qubit
          %c = func.call @gate(%b) : (!qco.qubit) -> !qco.qubit
          return %c : !qco.qubit
        }
      }
    }
  )mlir",
                                         context.get());
  ASSERT_TRUE(mod);
  ASSERT_TRUE(succeeded(verify(*mod)));
  auto nested = mod->lookupSymbol<ModuleOp>("nested");
  ASSERT_TRUE(nested);
  expectEqualToReference(mainFunc(nested), 1, {referenceGate<HOp>({0})});
}

TEST_F(QCODDFunctionalityTest, ParameterizedUnitaryCallsUseClassicalBindings) {
  auto mod = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func private @rotate(%theta: f64, %q: !qco.qubit) -> !qco.qubit
          attributes {mqt.unitary} {
        qco.gphase(%theta)
        %out = qco.rx(%theta) %q : !qco.qubit
        return %out : !qco.qubit
      }
      func.func private @twice(%theta: f64, %q: !qco.qubit) -> !qco.qubit
          attributes {mqt.unitary} {
        %a = qco.call @rotate(%theta, %q) : (f64, !qco.qubit) -> !qco.qubit
        %b = qco.call @rotate(%theta, %a) : (f64, !qco.qubit) -> !qco.qubit
        return %b : !qco.qubit
      }
      func.func @main(%theta: f64) {
        %q = qco.static 0 : !qco.qubit
        %out = qco.call @twice(%theta, %q) : (f64, !qco.qubit) -> !qco.qubit
        qco.sink %out : !qco.qubit
        return
      }
    }
  )mlir",
                                         context.get());
  ASSERT_TRUE(mod);
  ASSERT_TRUE(succeeded(verify(*mod)));
  auto func = mainFunc(*mod);
  DDArgumentBindings bindings;
  bindings[func.getArgument(0)] =
      FloatAttr::get(Float64Type::get(context.get()), std::numbers::pi / 2.);
  auto packageOwner = llvm::cantFail(dd::Package::create(1));
  auto& package = *packageOwner;
  auto matrix = buildFunctionality(func, package, bindings);
  ASSERT_TRUE(succeeded(matrix));
  const auto dense = llvm::cantFail(dd::getMatrix(*matrix, 1));
  // Two rotations and their global phases give iX, checking the phase too.
  EXPECT_NEAR(std::abs(dense[0][0]), 0., 1e-12);
  EXPECT_NEAR(std::abs(dense[1][1]), 0., 1e-12);
  EXPECT_NEAR(std::abs(dense[0][1] - std::complex<double>(0., 1.)), 0., 1e-12);
  EXPECT_NEAR(std::abs(dense[1][0] - std::complex<double>(0., 1.)), 0., 1e-12);
  package.decRef(*matrix);
  auto state = simulateStatevector(func, package, bindings);
  ASSERT_TRUE(succeeded(state));
  EXPECT_NEAR(std::abs(llvm::cantFail(dd::getVector(*state))[1] -
                       std::complex<double>(0., 1.)),
              0., 1e-12);
  package.decRef(*state);
  const std::vector<dd::PauliObservable> observables{{{.paulis = "Z"}}};
  const auto expectations = expectationValues(func, observables, bindings);
  ASSERT_TRUE(succeeded(expectations));
  ASSERT_EQ(expectations->size(), 1U);
  EXPECT_NEAR(expectations->front(), -1., 1e-12);
  auto counts = sample(func, 8, 17, bindings);
  ASSERT_TRUE(succeeded(counts));
  EXPECT_EQ(*counts, (std::map<std::string, size_t>{{"1", 8}}));
}

TEST_F(QCODDFunctionalityTest, RejectsUnsupportedFuncCalls) {
  auto selfRecursive = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @main(%recurse: i1) {
        scf.if %recurse {
          %false = arith.constant false
          func.call @main(%false) : (i1) -> ()
        }
        return
      }
    }
  )mlir",
                                                   context.get());
  ASSERT_TRUE(selfRecursive);
  auto selfRecursiveFunc = mainFunc(*selfRecursive);
  DDArgumentBindings bindings;
  bindings[selfRecursiveFunc.getArgument(0)] =
      BoolAttr::get(context.get(), true);
  auto zeroQubitDd = llvm::cantFail(dd::Package::create(0));
  EXPECT_TRUE(failed(simulate(selfRecursiveFunc, dd::VectorDD::one(),
                              *zeroQubitDd, rng, bindings)));

  auto recursive = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @rec(%q: !qco.qubit) -> !qco.qubit {
        %q1 = func.call @rec(%q) : (!qco.qubit) -> !qco.qubit
        return %q1 : !qco.qubit
      }
      func.func @main() {
        %q = qco.static 0 : !qco.qubit
        %q1 = func.call @rec(%q) : (!qco.qubit) -> !qco.qubit
        qco.sink %q1 : !qco.qubit
        return
      }
    }
  )mlir",
                                               context.get());
  ASSERT_TRUE(recursive);
  expectSimulationFails(mainFunc(*recursive), 1);

  auto declaration = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func private @decl(%q: !qco.qubit) -> !qco.qubit
      func.func @main() {
        %q = qco.static 0 : !qco.qubit
        %q1 = func.call @decl(%q) : (!qco.qubit) -> !qco.qubit
        qco.sink %q1 : !qco.qubit
        return
      }
    }
  )mlir",
                                                 context.get());
  ASSERT_TRUE(declaration);
  expectSimulationFails(mainFunc(*declaration), 1);
}

TEST_F(QCODDFunctionalityTest, HandlesScfForBounds) {
  for (const auto [lower, upper, step, succeeds] : {
           std::tuple<int64_t, int64_t, int64_t, bool>{3, 3, 1, true},
           {0, 100000, 1, true},
           {0, 100001, 1, true},
           {0, 3, 0, false},
           {0, 3, -1, false},
       }) {
    auto mod = buildModule([=](QCOProgramBuilder& b) {
      auto q = b.staticQubit(0);
      auto results =
          b.scfFor(lower, upper, step, ValueRange{q},
                   [&](Value /*iv*/, ValueRange args) -> SmallVector<Value> {
                     return {args[0]};
                   });
      b.sink(results[0]);
      return SmallVector<Value>{};
    });
    ASSERT_TRUE(mod);
    if (succeeds) {
      expectSimulatesFromZero(mainFunc(*mod), false);
    } else {
      auto dd = llvm::cantFail(dd::Package::create(1));
      EXPECT_TRUE(failed(simulate(mainFunc(*mod),
                                  llvm::cantFail(dd::makeZeroState(1, *dd)),
                                  *dd, rng)));
    }
  }

  expectMlirSimulationFails(0, R"mlir(
    module {
      func.func @main(%lower: index) {
        %upper = arith.constant 1 : index
        %step = arith.constant 1 : index
        scf.for %iv = %lower to %upper step %step {
        }
        return
      }
    }
  )mlir");

  auto unsignedLoop = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @main() {
        %q = qco.static 0 : !qco.qubit
        %lower = arith.constant -1 : index
        %upper = arith.constant 2 : index
        %step = arith.constant 1 : index
        %result = scf.for unsigned %iv = %lower to %upper step %step
            iter_args(%qarg = %q) -> !qco.qubit {
          %next = qco.x %qarg : !qco.qubit
          scf.yield %next : !qco.qubit
        }
        qco.sink %result : !qco.qubit
        return
      }
    }
  )mlir",
                                                  context.get());
  ASSERT_TRUE(unsignedLoop);
  expectSimulatesFromZero(mainFunc(*unsignedLoop), false);

  auto signedExtreme = buildModule([](QCOProgramBuilder& b) {
    auto q = b.staticQubit(0);
    auto results =
        b.scfFor(std::numeric_limits<int64_t>::min(),
                 std::numeric_limits<int64_t>::max(),
                 std::numeric_limits<int64_t>::max(), ValueRange{q},
                 [&](Value /*iv*/, ValueRange args) -> SmallVector<Value> {
                   return {b.x(args[0])};
                 });
    b.sink(results[0]);
    return SmallVector<Value>{};
  });
  ASSERT_TRUE(signedExtreme);
  expectSimulatesFromZero(mainFunc(*signedExtreme), true);

  auto unsignedExtreme = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @main() {
        %q = qco.static 0 : !qco.qubit
        %lower = arith.constant 9223372036854775807 : index
        %upper = arith.constant -1 : index
        %step = arith.constant 9223372036854775807 : index
        %result = scf.for unsigned %iv = %lower to %upper step %step
            iter_args(%qarg = %q) -> !qco.qubit {
          %next = qco.x %qarg : !qco.qubit
          scf.yield %next : !qco.qubit
        }
        qco.sink %result : !qco.qubit
        return
      }
    }
  )mlir",
                                                     context.get());
  ASSERT_TRUE(unsignedExtreme);
  expectSimulatesFromZero(mainFunc(*unsignedExtreme), false);
}

TEST_F(QCODDFunctionalityTest, ExecutesNestedCountedLoops) {
  auto mod = buildModule([](QCOProgramBuilder& b) {
    auto q = b.staticQubit(0);
    auto outer = b.scfFor(
        0, 1000, 1, ValueRange{q},
        [&](Value /*iv*/, ValueRange outerArgs) -> SmallVector<Value> {
          return b.scfFor(0, 100, 1, outerArgs,
                          [&](Value /*innerIv*/, ValueRange innerArgs)
                              -> SmallVector<Value> { return {innerArgs[0]}; });
        });
    b.sink(outer[0]);
    return SmallVector<Value>{};
  });
  ASSERT_TRUE(mod);

  expectSimulatesFromZero(mainFunc(*mod), false);
}

TEST_F(QCODDFunctionalityTest, ExecutesBranchesAndCallsInCountedLoops) {
  for (const StringRef source : {
           R"mlir(module {
             func.func @main() {
               %true = arith.constant true
               %zero = arith.constant 0 : index
               %limit = arith.constant 3 : index
               %one = arith.constant 1 : index
               scf.for %i = %zero to %limit step %one {
                 scf.if %true {
                 }
               }
               return
             }
           })mlir",
           R"mlir(module {
             func.func @noop() {
               return
             }
             func.func @main() {
               %zero = arith.constant 0 : index
               %limit = arith.constant 3 : index
               %one = arith.constant 1 : index
               scf.for %i = %zero to %limit step %one {
                 func.call @noop() : () -> ()
               }
               return
             }
           })mlir",
       }) {
    auto mod = parseSourceString<ModuleOp>(source, context.get());
    ASSERT_TRUE(mod);
    auto package = llvm::cantFail(dd::Package::create(0));
    const auto result =
        simulate(mainFunc(*mod), dd::VectorDD::one(), *package, rng,
                 DDArgumentBindings(), {.maxWhileIterations = 0});
    ASSERT_TRUE(succeeded(result));
    EXPECT_EQ(*result, dd::VectorDD::one());
    package->decRef(*result);
  }
}

TEST_F(QCODDFunctionalityTest, RejectsUnboundedWhileLoop) {
  auto moduleOp = parseSourceString<ModuleOp>(R"mlir(module {
    func.func @main() {
      %true = arith.constant true
      scf.while : () -> () {
        scf.condition(%true)
      } do {
        scf.yield
      }
      return
    }
  })mlir",
                                              context.get());
  ASSERT_TRUE(moduleOp);
  auto packageOwner = llvm::cantFail(dd::Package::create(0));
  auto& package = *packageOwner;
  EXPECT_TRUE(failed(simulate(
      mainFunc(*moduleOp), llvm::cantFail(dd::makeZeroState(0, package)),
      package, rng, DDArgumentBindings(), {.maxWhileIterations = 10})));
}

TEST_F(QCODDFunctionalityTest, SharesExactWhileBudgetAcrossCalls) {
  for (const auto& [first, second, accepted, limit] : {
           std::tuple{100, 0, true, size_t{100}},
           {101, 0, false, 100},
           {50, 50, true, 100},
           {50, 51, false, 100},
           {100001, 0, true, DDExecutionOptions{}.maxWhileIterations},
       }) {
    SCOPED_TRACE(first);
    SCOPED_TRACE(second);
    const auto source = llvm::formatv(R"mlir(
      module {{
        func.func private @consume(%limit: index) {{
          %zero = arith.constant 0 : index
          %one = arith.constant 1 : index
          %result = scf.while (%i = %zero) : (index) -> index {{
            %condition = arith.cmpi slt, %i, %limit : index
            scf.condition(%condition) %i : index
          } do {{
          ^bb0(%i: index):
            %next = arith.addi %i, %one : index
            scf.yield %next : index
          }
          return
        }
        func.func @main() {{
          %first = arith.constant {0} : index
          %second = arith.constant {1} : index
          func.call @consume(%first) : (index) -> ()
          func.call @consume(%second) : (index) -> ()
          return
        }
      }
    )mlir",
                                      first, second)
                            .str();
    auto moduleOp = parseSourceString<ModuleOp>(source, context.get());
    ASSERT_TRUE(moduleOp);
    ASSERT_TRUE(succeeded(verify(*moduleOp)));
    bool diagnosed = false;
    ScopedDiagnosticHandler handler(context.get(), [&](Diagnostic& diagnostic) {
      diagnosed |= diagnostic.str().find("configured while-iteration limit") !=
                   std::string::npos;
      return success();
    });
    auto packageOwner = llvm::cantFail(dd::Package::create(0));
    auto& package = *packageOwner;
    auto output = simulate(
        mainFunc(*moduleOp), llvm::cantFail(dd::makeZeroState(0, package)),
        package, rng, DDArgumentBindings(), {.maxWhileIterations = limit});
    EXPECT_EQ(succeeded(output), accepted);
    EXPECT_EQ(diagnosed, !accepted);
    if (succeeded(output)) {
      EXPECT_TRUE(output->isOneTerminal());
      package.decRef(*output);
    }
  }
}

TEST_F(QCODDFunctionalityTest, SimulateRicherClassicalArithmetic) {
  auto mod = buildModule([](QCOProgramBuilder& b) {
    auto q = b.staticQubit(0);
    const auto constant = [&](const int64_t value) {
      return arith::ConstantIntOp::create(b, value, 8).getResult();
    };
    auto zero = constant(0);
    auto one = constant(1);
    auto two = constant(2);
    auto three = constant(3);
    auto four = constant(4);
    auto sum = arith::AddIOp::create(b, one, two).getResult();
    auto product = arith::MulIOp::create(b, sum, three).getResult();
    auto difference = arith::SubIOp::create(b, product, one).getResult();
    auto shifted = arith::ShRUIOp::create(b, difference, one).getResult();
    auto selected =
        arith::SelectOp::create(b, b.boolConstant(true), shifted, zero)
            .getResult();
    auto isFour =
        arith::CmpIOp::create(b, arith::CmpIPredicate::eq, selected, four)
            .getResult();
    auto condition = arith::SelectOp::create(
                         b,
                         arith::CmpIOp::create(b, arith::CmpIPredicate::ne,
                                               isFour, b.boolConstant(false)),
                         isFour, b.boolConstant(false))
                         .getResult();
    q = b.qcoIf(
        condition, q, [&](Value arg) { return b.x(arg); },
        [&](Value arg) { return arg; });
    b.sink(q);
    return SmallVector<Value>{};
  });
  ASSERT_TRUE(mod);
  expectSimulatesFromZero(mainFunc(*mod), true);
}

TEST_F(QCODDFunctionalityTest,
       SampleReturnsClassicalResultsInCountStringOrder) {
  auto mod = parseSourceString<ModuleOp>(R"mlir(module {
    func.func @main(%q: !qco.qubit) -> (!cbit.reg<2>, i1, !cbit.reg<1>, i1, i1, !qco.qubit) {
      %false = arith.constant false
      %true = arith.constant true
      %zero = arith.constant 0 : index
      %one = arith.constant 1 : index
      %wide = cbit.alloc(#cbit.init<zero>) : !cbit.reg<2>
      %narrow = cbit.alloc(#cbit.init<zero>) : !cbit.reg<1>
      %flipped = qco.x %q : !qco.qubit
      %measured, %bit = qco.measure %flipped : !qco.qubit
      cbit.store %bit, %wide[%zero] : !cbit.reg<2>
      cbit.store %true, %wide[%one] : !cbit.reg<2>
      cbit.store %true, %narrow[%zero] : !cbit.reg<1>
      return %wide, %false, %narrow, %bit, %bit, %measured : !cbit.reg<2>, i1, !cbit.reg<1>, i1, i1, !qco.qubit
    }
  })mlir",
                                         context.get());
  ASSERT_TRUE(mod);

  const auto histogram = sample(mainFunc(*mod), 8, 3);
  ASSERT_TRUE(succeeded(histogram));
  EXPECT_EQ(*histogram, (std::map<std::string, size_t>{{"111011", 8}}));
}

TEST_F(QCODDFunctionalityTest, SampleRejectsUndefinedAndMixedResults) {
  auto undefined = buildModule([](QCOProgramBuilder& b) {
    return b.allocClassicalBitRegister(1, {}, cbit::Initialization::Undefined);
  });
  auto mixed = buildModule([](QCOProgramBuilder& b) -> SmallVector<Value> {
    return {b.allocClassicalBitRegister(1), b.intConstant(0)};
  });
  ASSERT_TRUE(undefined);
  ASSERT_TRUE(mixed);

  EXPECT_TRUE(failed(sample(mainFunc(*undefined), 1, 3)));
  EXPECT_TRUE(failed(sample(mainFunc(*mixed), 1, 3)));
  for (const int64_t value : {0, 7}) {
    auto scalar = buildModule([&](QCOProgramBuilder& b) {
      b.sink(b.x(b.staticQubit(0)));
      return b.intConstant(value);
    });
    ASSERT_TRUE(scalar);
    EXPECT_TRUE(failed(sample(mainFunc(*scalar), 1, 3)));
  }
}

TEST_F(QCODDFunctionalityTest,
       SampleDefersReturnedMeasurementDespiteLaterUnrelatedOp) {
  auto mod = buildModule([](QCOProgramBuilder& b) {
    auto q0 = b.x(b.staticQubit(0));
    auto q1 = b.staticQubit(1);
    Value bit;
    std::tie(q0, bit) = b.measure(q0);
    q1 = b.x(q1);
    b.sink(q0);
    b.sink(q1);
    return bit;
  });
  ASSERT_TRUE(mod);

  const auto histogram = sample(mainFunc(*mod), 64, 11);
  ASSERT_TRUE(succeeded(histogram));
  EXPECT_EQ(*histogram, (std::map<std::string, size_t>{{"1", 64}}));

  std::vector<std::string> shots{"stale output"};
  const auto withShots =
      sample(mainFunc(*mod), 64, 11, DDArgumentBindings{}, &shots);
  ASSERT_TRUE(succeeded(withShots));
  EXPECT_EQ(*withShots, *histogram);
  EXPECT_EQ(shots, std::vector<std::string>(64, "1"));
  EXPECT_TRUE(
      succeeded(sample(mainFunc(*mod), 0, 11, DDArgumentBindings{}, &shots)));
  EXPECT_TRUE(shots.empty());
}

TEST_F(QCODDFunctionalityTest, SampleDefersAllocatedQubitMeasurement) {
  auto mod = buildModule([](QCOProgramBuilder& b) {
    auto reg =
        b.allocClassicalBitRegister(1, {}, cbit::Initialization::Undefined);
    auto q = b.x(b.allocQubit());
    std::tie(q, std::ignore) = b.measure(q, reg, 0);
    b.sink(q);
    return reg;
  });
  ASSERT_TRUE(mod);

  const auto histogram = sample(mainFunc(*mod), 8, 1);
  ASSERT_TRUE(succeeded(histogram));
  EXPECT_EQ(*histogram, (std::map<std::string, size_t>{{"1", 8}}));
}

TEST_F(QCODDFunctionalityTest, SampleExecutesControlMeasurementPerShot) {
  auto mod = buildModule([](QCOProgramBuilder& b) {
    auto reg =
        b.allocClassicalBitRegister(1, {}, cbit::Initialization::Undefined);
    const auto inputQ = b.x(b.staticQubit(0));
    auto [q, bit] = b.measure(inputQ, reg, 0);
    q = b.qcoIf(
        bit, q, [&](Value arg) { return arg; }, [&](Value arg) { return arg; });
    q = b.x(q);
    b.sink(q);
    return reg;
  });
  ASSERT_TRUE(mod);

  constexpr size_t shots = 32;
  const auto histogram = sample(mainFunc(*mod), shots, 11);
  ASSERT_TRUE(succeeded(histogram));
  EXPECT_EQ(*histogram, (std::map<std::string, size_t>{{"1", shots}}));
}

TEST_F(QCODDFunctionalityTest,
       SampleFallsBackWhenDeferredMeasurementIsStoredInMemRef) {
  auto mod = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @main() -> !cbit.reg<1> {
        %out = cbit.alloc(#cbit.init<undefined>) : !cbit.reg<1>
        %memory = memref.alloc() : memref<1xi1>
        %zero = arith.constant 0 : index
        %q = qco.static 0 : !qco.qubit
        %q1 = qco.h %q : !qco.qubit
        %q2, %bit = qco.measure %q1 : !qco.qubit
        memref.store %bit, %memory[%zero] : memref<1xi1>
        %loaded = memref.load %memory[%zero] : memref<1xi1>
        cbit.store %loaded, %out[%zero] : !cbit.reg<1>
        memref.dealloc %memory : memref<1xi1>
        qco.sink %q2 : !qco.qubit
        return %out : !cbit.reg<1>
      }
    }
  )mlir",
                                         context.get());
  ASSERT_TRUE(mod);

  constexpr size_t shots = 128;
  const auto histogram = sample(mainFunc(*mod), shots, 1);
  ASSERT_TRUE(succeeded(histogram));
  ASSERT_EQ(histogram->size(), 2U);
  EXPECT_EQ(histogram->at("0") + histogram->at("1"), shots);
}

TEST_F(QCODDFunctionalityTest, FuncCallSharesClassicalCBitStorage) {
  auto mod = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @set(%reg: !cbit.reg<1>) {
        %true = arith.constant true
        %i0 = arith.constant 0 : index
        cbit.store %true, %reg[%i0] : !cbit.reg<1>
        return
      }
      func.func @main() {
        %reg = cbit.alloc(#cbit.init<zero>) : !cbit.reg<1>
        func.call @set(%reg) : (!cbit.reg<1>) -> ()
        %i0 = arith.constant 0 : index
        %value = cbit.load %reg[%i0] : !cbit.reg<1>
        %q = qco.static 0 : !qco.qubit
        %q1 = qco.if %value args(%qin = %q) -> (!qco.qubit) {
          %qx = qco.x %qin : !qco.qubit
          qco.yield %qx : !qco.qubit
        } else args(%qin = %q) {
          qco.yield %qin : !qco.qubit
        }
        qco.sink %q1 : !qco.qubit
        return
      }
    }
  )mlir",
                                         context.get());
  ASSERT_TRUE(mod);
  expectSimulatesFromZero(mainFunc(*mod), true);
}

TEST_F(QCODDFunctionalityTest, ReadsDenseFloatTablesInStructuredLoops) {
  for (const auto angles : {
           std::array{0., std::numbers::pi},
           std::array{std::numbers::pi / 2., std::numbers::pi / 2.},
       }) {
    auto moduleOp = buildModule([&](QCOProgramBuilder& b) {
      auto type = RankedTensorType::get({2}, b.getF64Type());
      auto table = arith::ConstantOp::create(
          b, DenseFPElementsAttr::get(type, ArrayRef<double>(angles)));
      auto q = b.h(b.staticQubit(0));
      auto result =
          b.scfFor(0, 2, 1, ValueRange{q},
                   [&](Value index, ValueRange args) -> SmallVector<Value> {
                     auto angle =
                         tensor::ExtractOp::create(b, table, ValueRange{index});
                     return {b.p(angle, args[0])};
                   });
      b.sink(b.h(result[0]));
      return SmallVector<Value>{};
    });
    ASSERT_TRUE(moduleOp);
    expectEqualToReference(mainFunc(*moduleOp), 1, {referenceGate<XOp>({0})});
    const auto counts = sample(mainFunc(*moduleOp), 8, 1);
    ASSERT_TRUE(succeeded(counts));
    EXPECT_EQ(*counts, (std::map<std::string, size_t>{{"1", 8}}));
  }
}

TEST_F(QCODDFunctionalityTest, ReadsDenseIntegerInputsInStructuredLoops) {
  for (const unsigned width : {1U, 64U}) {
    auto moduleOp = buildModule([&](QCOProgramBuilder& b) {
      auto type = RankedTensorType::get({2}, b.getIntegerType(width));
      const std::array values{
          llvm::APInt(width, 0),
          llvm::APInt::getAllOnes(width),
      };
      auto table = arith::ConstantOp::create(
          b, DenseElementsAttr::get(type, ArrayRef<llvm::APInt>(values)));
      auto q = b.h(b.staticQubit(0));
      auto result = b.scfFor(
          0, 2, 1, ValueRange{q},
          [&](Value index, ValueRange args) -> SmallVector<Value> {
            auto value = tensor::ExtractOp::create(b, table, ValueRange{index});
            auto bit = arith::AndIOp::create(
                b, value,
                arith::ConstantOp::create(
                    b, b.getIntegerAttr(type.getElementType(), 1)));
            auto angle = arith::UIToFPOp::create(b, b.getF64Type(), bit);
            auto phase = arith::MulFOp::create(
                b, angle, b.floatConstant(std::numbers::pi));
            return {b.p(phase, args[0])};
          });
      b.sink(b.h(result[0]));
      return SmallVector<Value>{};
    });
    ASSERT_TRUE(moduleOp);
    expectEqualToReference(mainFunc(*moduleOp), 1, {referenceGate<XOp>({0})});
  }
}

TEST_F(QCODDFunctionalityTest, RejectsOutOfBoundsFloatTableIndices) {
  auto moduleOp = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @main(%index: index) {
        %table = arith.constant dense<[0.0, 1.0]> : tensor<2xf64>
        %angle = tensor.extract %table[%index] : tensor<2xf64>
        qco.gphase(%angle)
        return
      }
    }
  )mlir",
                                              context.get());
  ASSERT_TRUE(moduleOp);
  auto func = mainFunc(*moduleOp);
  auto dd = llvm::cantFail(dd::Package::create(0));
  for (const auto index : {-1, 2}) {
    DDArgumentBindings bindings;
    bindings[func.getArgument(0)] =
        IntegerAttr::get(IndexType::get(context.get()), index);
    EXPECT_TRUE(failed(buildFunctionality(func, *dd, bindings)));
    EXPECT_TRUE(failed(sample(func, 1, 1, bindings)));
  }
}

TEST_F(QCODDFunctionalityTest, RejectsUnsupportedTensorConstants) {
  for (const auto* type : {"tensor<2xf32>", "vector<2xf64>"}) {
    const auto code = std::string("module { func.func @main() { "
                                  "%table = arith.constant dense<0.0> : ") +
                      type + " return } }";
    expectMlirSimulationFails(0, code);
  }
}

TEST_F(QCODDFunctionalityTest, RejectsUnsupportedClassicalMemRefs) {
  for (const StringRef source : {
           R"mlir(module {
             func.func @main() {
               %reg = memref.alloca() : memref<1xi1>
               %view = memref.reinterpret_cast %reg to
                 offset: [0], sizes: [1], strides: [1]
                 : memref<1xi1> to memref<1xi1>
               return
             }
           })mlir",
           R"mlir(module {
             func.func @main(%reg: memref<i1>) {
               %value = memref.load %reg[] : memref<i1>
               return
             }
           })mlir",
           R"mlir(module {
             func.func @main(%reg: memref<i1>) {
               %value = arith.constant true
               memref.store %value, %reg[] : memref<i1>
               return
             }
           })mlir",
           R"mlir(module {
             func.func @main(%n: index) {
               %reg = memref.alloc(%n) : memref<?xi1>
               memref.dealloc %reg : memref<?xi1>
               return
             }
           })mlir",
           R"mlir(module {
             func.func @main() {
               %reg = memref.alloc() : memref<1xf32>
               memref.dealloc %reg : memref<1xf32>
               return
             }
           })mlir",
           R"mlir(module {
             func.func @main() {
               %reg = memref.alloc() : memref<1xi1>
               %value = arith.constant true
               %i2 = arith.constant 2 : index
               memref.store %value, %reg[%i2] : memref<1xi1>
               return
             }
           })mlir",
           R"mlir(module {
             func.func @main() {
               %size = arith.constant 2 : index
               %reg = memref.alloc(%size) : memref<?xi1>
               %cast = memref.cast %reg : memref<?xi1> to memref<3xi1>
               return
             }
           })mlir",
           R"mlir(module {
             func.func @main() {
               %reg = memref.alloc() : memref<1xi1>
               %cast = memref.cast %reg : memref<1xi1> to memref<*xi1>
               return
             }
           })mlir",
       }) {
    expectMlirSimulationFails(0, source);
  }
}
TEST_F(QCODDFunctionalityTest, SamplingAnalysisHandlesSharedCallees) {
  for (StringRef leafBody : {
           "",
           "func.call @decl() : () -> ()",
           "func.call @f0() : () -> ()",
           R"mlir(%q = qco.static 0 : !qco.qubit
             %r = qco.reset %q : !qco.qubit
             qco.sink %r : !qco.qubit)mlir",
       }) {
    SCOPED_TRACE(leafBody.str());
    std::string source;
    llvm::raw_string_ostream os(source);
    os << "module { func.func private @decl() func.func private @f0() {"
       << leafBody << " return }\n";
    for (size_t level = 1; level <= 20; ++level) {
      os << "func.func private @f" << level << "() { func.call @f" << level - 1
         << "() : () -> () func.call @f" << level - 1
         << "() : () -> () return }\n";
    }
    // The unreachable branch isolates analysis from the expanded call count.
    os << R"mlir(func.func @main() {
      %false = arith.constant false
      scf.if %false { func.call @f20() : () -> () }
      return
    } })mlir";
    auto mod = parseSourceString<ModuleOp>(os.str(), context.get());
    ASSERT_TRUE(mod);
    ASSERT_TRUE(succeeded(verify(*mod)));
    auto func = mainFunc(*mod);
    auto histogram = sample(func, 1, 1);
    ASSERT_TRUE(succeeded(histogram));
    ASSERT_EQ(histogram->size(), 1U);
    EXPECT_EQ(histogram->at(""), 1U);

    auto dd = llvm::cantFail(dd::Package::create(0));
    auto state = simulateStatevector(func, *dd);
    EXPECT_EQ(failed(state), !leafBody.empty());
    if (succeeded(state)) {
      EXPECT_TRUE(state->isOneTerminal());
      dd->decRef(*state);
    }
  }
}

TEST_F(QCODDFunctionalityTest, SampleFallbackHonorsExternalWorkerGrant) {
  // An untaken external call keeps this on the conservative per-shot path.
  auto mod = parseSourceString<ModuleOp>(R"mlir(
    module {
  func.func private @external()
      func.func @measure(%q: !qco.qubit) -> !qco.qubit {
        %q1, %bit = qco.measure %q : !qco.qubit
        return %q1 : !qco.qubit
      }
      func.func @main() {
        %false = arith.constant false
        scf.if %false { func.call @external() : () -> () }
        %q = qco.static 0 : !qco.qubit
        %q1 = qco.h %q : !qco.qubit
        %q2 = func.call @measure(%q1) : (!qco.qubit) -> !qco.qubit
        %q3 = qco.h %q2 : !qco.qubit
        qco.sink %q3 : !qco.qubit
        return
      }
    }
  )mlir",
                                         context.get());
  ASSERT_TRUE(mod);

  for (const size_t workers : {1U, 4U}) {
    const auto histogram = sample(mainFunc(*mod), 128, 9, DDArgumentBindings{},
                                  nullptr, nullptr, {}, workers);
    ASSERT_TRUE(succeeded(histogram));
    ASSERT_EQ(histogram->size(), 2U);
    EXPECT_EQ(histogram->at("0") + histogram->at("1"), 128U);

    std::vector<std::string> shots;
    const auto withShots = sample(mainFunc(*mod), 128, 9, DDArgumentBindings{},
                                  &shots, nullptr, {}, workers);
    ASSERT_TRUE(succeeded(withShots));
    EXPECT_EQ(*withShots, *histogram);
    std::map<std::string, size_t> counts;
    for (const auto& shot : shots) {
      ++counts[shot];
    }
    EXPECT_EQ(counts, *histogram);
    std::vector<std::string> samples;
    ASSERT_TRUE(succeeded(sampleShots(
        mainFunc(*mod), 128, 9, samples, DDArgumentBindings{}, nullptr, {},
        workers, [](size_t desired) { return desired; })));
    std::map<std::string, size_t> sampleCounts;
    for (const auto& shot : samples) {
      ++sampleCounts[shot];
    }
    EXPECT_EQ(sampleCounts, *histogram);
  }
  std::vector<std::string> fullGrant;
  std::vector<std::string> capped;
  if (llvm::heavyweight_hardware_concurrency().compute_thread_count() < 2) {
    GTEST_SKIP() << "External worker grants require two worker slots";
  }
  if (const char* raw = std::getenv("MQT_CORE_DD_WORKER_BUDGET")) {
    const std::string_view value(raw);
    size_t budget = 0;
    const auto [end, error] =
        std::from_chars(value.data(), value.data() + value.size(), budget);
    if (error == std::errc{} && end == value.data() + value.size() &&
        budget == 1) {
      GTEST_SKIP() << "External worker grants require two worker slots";
    }
  }
  size_t requestedWorkers = 0;
  ASSERT_TRUE(succeeded(sampleShots(mainFunc(*mod), 1024, 9, fullGrant,
                                    DDArgumentBindings{}, nullptr, {}, 0)));
  ASSERT_TRUE(succeeded(sampleShots(mainFunc(*mod), 1024, 9, capped,
                                    DDArgumentBindings{}, nullptr, {}, 0,
                                    [&](size_t requested) {
                                      requestedWorkers = requested;
                                      return size_t{1};
                                    })));
  EXPECT_GT(requestedWorkers, 1U);
  EXPECT_EQ(capped, fullGrant);
}

TEST_F(QCODDFunctionalityTest, SampleDefersNestedTerminalMeasurement) {
  auto mod = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @main() -> !cbit.reg<1> {
        %reg = cbit.alloc(#cbit.init<undefined>) : !cbit.reg<1>
        %true = arith.constant true
        %q = qco.static 0 : !qco.qubit
        %q1 = qco.h %q : !qco.qubit
        %q2 = qco.if %true args(%qin = %q1) -> (!qco.qubit) {
          %measured, %bit = qco.measure %qin : !qco.qubit
          %i0 = arith.constant 0 : index
          cbit.store %bit, %reg[%i0] : !cbit.reg<1>
          qco.yield %measured : !qco.qubit
        } else args(%qin = %q1) {
          qco.yield %qin : !qco.qubit
        }
        qco.sink %q2 : !qco.qubit
        return %reg : !cbit.reg<1>
      }
    }
  )mlir",
                                         context.get());
  ASSERT_TRUE(mod);

  constexpr size_t shots = 128;
  const auto histogram = sample(mainFunc(*mod), shots, 9);
  ASSERT_TRUE(succeeded(histogram));
  ASSERT_EQ(histogram->size(), 2U);
  EXPECT_EQ(histogram->at("0") + histogram->at("1"), shots);
}

TEST_F(QCODDFunctionalityTest, FixedGatePowersPreserveFullMatrix) {
  for (const auto* gate :
       {"x", "y", "z", "h", "s", "sdg", "t", "tdg", "sx", "sxdg"}) {
    const std::string source = std::string(R"mlir(module {
      func.func @main(%exponent: f64) {
        %q = qco.static 0 : !qco.qubit
        %out = qco.pow(%exponent) (%a = %q) {
          %b = qco.)mlir") + gate +
                               R"mlir( %a : !qco.qubit
          qco.yield %b : !qco.qubit
        } : {!qco.qubit} -> {!qco.qubit}
        qco.sink %out : !qco.qubit
        return
      }
    })mlir";
    auto original = parseSourceString<ModuleOp>(source, context.get());
    auto rewritten = parseSourceString<ModuleOp>(source, context.get());
    ASSERT_TRUE(original);
    ASSERT_TRUE(rewritten);
    PassManager manager(context.get());
    manager.addPass(mlir::mqt::createLowerQuantumModifiers());
    manager.addPass(createCanonicalizerPass());
    ASSERT_TRUE(succeeded(manager.run(*rewritten)));
    auto before = mainFunc(*original);
    auto after = mainFunc(*rewritten);
    EXPECT_TRUE(after.getBody().getOps<PowOp>().empty());
    for (const auto exponent :
         {-3.5, -0.5, 0., 0.5, 1.25, 3., 9007199254740991.}) {
      SCOPED_TRACE(std::string(gate) + "^" + std::to_string(exponent));
      const auto value =
          FloatAttr::get(Float64Type::get(context.get()), exponent);
      OwningOpRef<ModuleOp> constant = original->clone();
      auto constantFunction = mainFunc(*constant);
      OpBuilder builder(context.get());
      builder.setInsertionPointToStart(&constantFunction.front());
      auto constantExponent =
          arith::ConstantOp::create(builder, constantFunction.getLoc(), value);
      constantFunction.getArgument(0).replaceAllUsesWith(constantExponent);
      ASSERT_TRUE(succeeded(manager.run(*constant)));
      EXPECT_TRUE(constantFunction.getBody().getOps<PowOp>().empty());
      auto packageOwner = llvm::cantFail(dd::Package::create(1));
      auto& package = *packageOwner;
      auto expected =
          buildFunctionality(before, package, {{before.getArgument(0), value}});
      ASSERT_TRUE(succeeded(expected));
      const auto left = llvm::cantFail(dd::getMatrix(*expected, 1));
      for (auto function : {after, constantFunction}) {
        auto actual = buildFunctionality(function, package,
                                         {{function.getArgument(0), value}});
        ASSERT_TRUE(succeeded(actual));
        const auto right = llvm::cantFail(dd::getMatrix(*actual, 1));
        for (size_t row = 0; row < 2; ++row) {
          for (size_t column = 0; column < 2; ++column) {
            EXPECT_NEAR(std::abs(left[row][column] - right[row][column]), 0.,
                        5e-13);
          }
        }
        package.decRef(*actual);
      }
      package.decRef(*expected);
    }
  }
}

TEST_F(QCODDFunctionalityTest, SymbolicParametersUseBindings) {
  auto mod = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @main(%theta: f64) {
        %q = qco.static 0 : !qco.qubit
        %twice = arith.addf %theta, %theta : f64
        %q1 = qco.rx(%twice) %q : !qco.qubit
        qco.gphase(%theta)
        qco.sink %q1 : !qco.qubit
        return
      }
    }
  )mlir",
                                         context.get());
  auto concrete = buildModule([](QCOProgramBuilder& b) {
    auto q = b.rx(std::numbers::pi, b.staticQubit(0));
    b.gphase(std::numbers::pi / 2.0);
    b.sink(q);
    return SmallVector<Value>{};
  });
  ASSERT_TRUE(mod);
  ASSERT_TRUE(concrete);

  auto func = mainFunc(*mod);
  DDArgumentBindings bindings;
  bindings[func.getArgument(0)] = FloatAttr::get(
      cast<FloatType>(func.getArgument(0).getType()), std::numbers::pi / 2.0);

  auto dd = llvm::cantFail(dd::Package::create(1));
  auto actual = buildFunctionality(func, *dd, bindings);
  auto expected = buildFunctionality(mainFunc(*concrete), *dd);
  ASSERT_TRUE(succeeded(actual));
  ASSERT_TRUE(succeeded(expected));
  EXPECT_EQ(llvm::cantFail(dd::getMatrix(*actual, 1)),
            llvm::cantFail(dd::getMatrix(*expected, 1)));
  dd->decRef(*actual);
  dd->decRef(*expected);

  const auto histogram = sample(func, 8, 1, bindings);
  ASSERT_TRUE(succeeded(histogram));
  EXPECT_EQ(*histogram, (std::map<std::string, size_t>{{"1", 8}}));

  const auto state = simulateStatevector(func, *dd, bindings);
  ASSERT_TRUE(succeeded(state));
  const auto vector = llvm::cantFail(dd::getVector(*state));
  ASSERT_EQ(vector.size(), 2U);
  EXPECT_NEAR(std::norm(vector[0]), 0.0, 1e-12);
  EXPECT_NEAR(std::norm(vector[1]), 1.0, 1e-12);
  dd->decRef(*state);

  EXPECT_TRUE(failed(buildFunctionality(func, *dd)));
  bindings[func.getArgument(0)] =
      IntegerAttr::get(IntegerType::get(context.get(), 64), 1);
  EXPECT_TRUE(failed(buildFunctionality(func, *dd, bindings)));
  bindings[func.getArgument(0)] =
      FloatAttr::get(Float32Type::get(context.get()), 1.0);
  EXPECT_TRUE(failed(buildFunctionality(func, *dd, bindings)));
}

TEST_F(QCODDFunctionalityTest, RejectsNonFiniteParameters) {
  auto gate = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @main(%theta: f64) {
        %q = qco.static 0 : !qco.qubit
        %out = qco.rx(%theta) %q : !qco.qubit
        qco.sink %out : !qco.qubit
        return
      }
    }
  )mlir",
                                          context.get());
  auto phase = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @main(%theta: f64) {
        qco.gphase(%theta)
        return
      }
    }
  )mlir",
                                           context.get());
  ASSERT_TRUE(gate);
  ASSERT_TRUE(phase);

  for (auto [func, value] : {
           std::pair{mainFunc(*gate), std::numeric_limits<double>::infinity()},
           std::pair{mainFunc(*phase),
                     std::numeric_limits<double>::quiet_NaN()},
       }) {
    DDArgumentBindings bindings;
    bindings[func.getArgument(0)] =
        FloatAttr::get(Float64Type::get(context.get()), value);
    EXPECT_TRUE(failed(sample(func, 1, 1, bindings)));
  }
}

TEST_F(QCODDFunctionalityTest, BuildsThroughConcreteControlFlow) {
  auto mod = buildModule([](QCOProgramBuilder& b) {
    auto q = b.staticQubit(0);
    q = b.qcoIf(
        true, q, [&](Value arg) { return b.x(arg); },
        [&](Value arg) { return arg; });
    q = b.qcoIndexSwitch(1, q, ArrayRef<int64_t>{0, 1},
                         SmallVector<function_ref<Value(Value)>>{
                             [&](Value arg) { return b.h(arg); },
                             [&](Value arg) { return b.z(arg); },
                         },
                         [&](Value arg) { return arg; });
    q = b.scfFor(0, 2, 1, ValueRange{q.value},
                 [&](Value /*index*/, ValueRange args) -> SmallVector<Value> {
                   return {b.h(args[0])};
                 })[0];
    b.sink(q);
    return SmallVector<Value>{};
  });
  ASSERT_TRUE(mod);

  expectEqualToReference(mainFunc(*mod), 1,
                         {
                             referenceGate<XOp>({0}),
                             referenceGate<ZOp>({0}),
                             referenceGate<HOp>({0}),
                             referenceGate<HOp>({0}),
                         });
}

TEST_F(QCODDFunctionalityTest, StructuredScfAndWhileCarryValues) {
  auto mod = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @main() {
        %q = qco.static 0 : !qco.qubit
        %q1 = qco.x %q : !qco.qubit
        %true = arith.constant true
        %selector = scf.if %true -> index {
          %one = arith.constant 1 : index
          scf.yield %one : index
        } else {
          %zero = arith.constant 0 : index
          scf.yield %zero : index
        }
        %apply_z = scf.index_switch %selector -> i1
        case 1 {
          %yes = arith.constant true
          scf.yield %yes : i1
        }
        default {
          %no = arith.constant false
          scf.yield %no : i1
        }
        %q2 = qco.if %apply_z args(%qarg = %q1) -> (!qco.qubit) {
          %out = qco.z %qarg : !qco.qubit
          qco.yield %out : !qco.qubit
        } else args(%qarg = %q1) {
          qco.yield %qarg : !qco.qubit
        }
        %zero = arith.constant 0 : index
        %result:2 = scf.while (%qarg = %q2, %i = %zero)
            : (!qco.qubit, index) -> (!qco.qubit, index) {
          %one = arith.constant 1 : index
          %condition = arith.cmpi slt, %i, %one : index
          scf.condition(%condition) %qarg, %i : !qco.qubit, index
        } do {
        ^bb0(%qarg: !qco.qubit, %i: index):
          %out = qco.x %qarg : !qco.qubit
          %one = arith.constant 1 : index
          %next = arith.addi %i, %one : index
          scf.yield %out, %next : !qco.qubit, index
        }
        %false = arith.constant false
        %final = scf.while (%qarg = %result#0)
            : (!qco.qubit) -> !qco.qubit {
          scf.condition(%false) %qarg : !qco.qubit
        } do {
        ^bb0(%qarg: !qco.qubit):
          %unreachable = qco.h %qarg : !qco.qubit
          scf.yield %unreachable : !qco.qubit
        }
        qco.sink %final : !qco.qubit
        return
      }
    }
  )mlir",
                                         context.get());
  ASSERT_TRUE(mod);

  expectEqualToReference(mainFunc(*mod), 1,
                         {
                             referenceGate<XOp>({0}),
                             referenceGate<ZOp>({0}),
                             referenceGate<XOp>({0}),
                         });
}

TEST_F(QCODDFunctionalityTest, AllocationPreservesComplexInputAmplitudes) {
  auto mod = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @scalar(%q: !qco.qubit) {
        %new = qco.alloc : !qco.qubit
        qco.sink %new : !qco.qubit
        qco.sink %q : !qco.qubit
        return
      }
      func.func @tensor(%q: !qco.qubit) {
        %one = arith.constant 1 : index
        %new = qtensor.alloc(%one) : tensor<?x!qco.qubit>
        qtensor.dealloc %new : tensor<?x!qco.qubit>
        qco.sink %q : !qco.qubit
        return
      }
    }
  )mlir",
                                         context.get());
  ASSERT_TRUE(mod);
  ASSERT_TRUE(succeeded(verify(*mod)));
  for (StringRef name : {"scalar", "tensor"}) {
    SCOPED_TRACE(name.str());
    auto packageOwner = llvm::cantFail(dd::Package::create(1));
    auto& package = *packageOwner;
    const double amplitude = std::sqrt(0.5);
    const dd::CVec input{{0., amplitude}, amplitude};
    auto state = simulate(
        mod->lookupSymbol<func::FuncOp>(name),
        llvm::cantFail(dd::makeStateFromVector(input, package)), package, rng);
    ASSERT_TRUE(succeeded(state));
    const dd::CVec expected{input[0], input[1], 0., 0.};
    const auto actual = llvm::cantFail(dd::getVector(*state));
    ASSERT_EQ(actual.size(), expected.size());
    for (size_t i = 0; i < actual.size(); ++i) {
      EXPECT_NEAR(std::abs(actual[i] - expected[i]), 0., 1e-12);
    }
    package.garbageCollect(true);
    EXPECT_EQ(llvm::cantFail(dd::getVector(*state)), actual);
    package.decRef(*state);
    package.garbageCollect(true);
    EXPECT_EQ(package.vUniqueTable.getNumEntries(), 0);
  }
}

TEST_F(QCODDFunctionalityTest, DynamicAllocationsAndQTensorBookkeeping) {
  auto mod = buildModule([](QCOProgramBuilder& b) {
    auto q0 = b.x(b.allocQubit());
    auto one = arith::ConstantIndexOp::create(b, 1).getResult();
    auto tensor = b.qtensorAlloc(one);
    auto [remaining, q1] = b.qtensorExtract(tensor, 0);
    auto output = b.qtensorFromElements({q0, b.x(q1)});
    b.qtensorDealloc(remaining);
    b.qtensorDealloc(output);
    return SmallVector<Value>{};
  });
  ASSERT_TRUE(mod);

  const auto histogram = sample(mainFunc(*mod), 8, 1);
  ASSERT_TRUE(succeeded(histogram));
  EXPECT_EQ(*histogram, (std::map<std::string, size_t>{{"11", 8}}));

  auto invalidIndex = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @main() {
        %one = arith.constant 1 : index
        %tensor = qtensor.alloc(%one) : tensor<?x!qco.qubit>
        %remaining, %q = qtensor.extract %tensor[%one]
            : tensor<?x!qco.qubit>
        qco.sink %q : !qco.qubit
        qtensor.dealloc %remaining : tensor<?x!qco.qubit>
        return
      }
    }
  )mlir",
                                                  context.get());
  ASSERT_TRUE(invalidIndex);
  EXPECT_TRUE(failed(sample(mainFunc(*invalidIndex), 1, 1)));
}

TEST_F(QCODDFunctionalityTest, DynamicQTensorArgumentUsesBoundExtent) {
  auto mod = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @main(%arg0: tensor<?x!qco.qubit>)
          -> tensor<?x!qco.qubit> {
        %one = arith.constant 1 : index
        %remaining, %q = qtensor.extract %arg0[%one]
            : tensor<?x!qco.qubit>
        %q1 = qco.x %q : !qco.qubit
        %result = qtensor.insert %q1 into %remaining[%one]
            : tensor<?x!qco.qubit>
        return %result : tensor<?x!qco.qubit>
      }
    }
  )mlir",
                                         context.get());
  ASSERT_TRUE(mod);
  auto func = mainFunc(*mod);
  DDArgumentBindings bindings;
  bindings[func.getArgument(0)] =
      IntegerAttr::get(IndexType::get(context.get()), 2);

  auto dd = llvm::cantFail(dd::Package::create(2));
  const auto histogram = sample(func, 4, 1, bindings);
  ASSERT_TRUE(succeeded(histogram));
  EXPECT_EQ(*histogram, (std::map<std::string, size_t>{{"10", 4}}));

  EXPECT_TRUE(failed(buildFunctionality(func, *dd)));
  bindings[func.getArgument(0)] =
      IntegerAttr::get(IndexType::get(context.get()), -1);
  EXPECT_TRUE(failed(buildFunctionality(func, *dd, bindings)));
  bindings[func.getArgument(0)] =
      IntegerAttr::get(IntegerType::get(context.get(), 64), 2);
  EXPECT_TRUE(failed(buildFunctionality(func, *dd, bindings)));
}

TEST_F(QCODDFunctionalityTest, RejectsQTensorBeyondQubitRange) {
  expectMlirFails(1, R"mlir(
    module {
      func.func @main(%qubits: tensor<65537x!qco.qubit>) {
        return
      }
    }
  )mlir");
}

TEST_F(QCODDFunctionalityTest, QTensorFlowsThroughLoopAndCall) {
  auto mod = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @flip(%arg: tensor<1x!qco.qubit>)
          -> tensor<1x!qco.qubit> {
        %zero = arith.constant 0 : index
        %remaining, %q = qtensor.extract %arg[%zero]
            : tensor<1x!qco.qubit>
        %q1 = qco.x %q : !qco.qubit
        %result = qtensor.insert %q1 into %remaining[%zero]
            : tensor<1x!qco.qubit>
        return %result : tensor<1x!qco.qubit>
      }
      func.func @main() {
        %zero = arith.constant 0 : index
        %one = arith.constant 1 : index
        %tensor = qtensor.alloc(%one) : tensor<1x!qco.qubit>
        %result = scf.for %i = %zero to %one step %one
            iter_args(%arg = %tensor) -> tensor<1x!qco.qubit> {
          %next = func.call @flip(%arg)
              : (tensor<1x!qco.qubit>) -> tensor<1x!qco.qubit>
          scf.yield %next : tensor<1x!qco.qubit>
        }
        qtensor.dealloc %result : tensor<1x!qco.qubit>
        return
      }
    }
  )mlir",
                                         context.get());
  ASSERT_TRUE(mod);

  const auto histogram = sample(mainFunc(*mod), 4, 1);
  ASSERT_TRUE(succeeded(histogram));
  EXPECT_EQ(*histogram, (std::map<std::string, size_t>{{"1", 4}}));
}

TEST_F(QCODDFunctionalityTest, MultidimensionalMemRefCallsShareStorage) {
  auto mod = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @set(%reg: memref<?x3xi16>, %target: memref<?x3xi16>, %value: i16) {
        %row = arith.constant 1 : index
        %column = arith.constant 2 : index
        memref.store %value, %reg[%row, %column] : memref<?x3xi16>
        memref.copy %reg, %target : memref<?x3xi16> to memref<?x3xi16>
        memref.copy %target, %target : memref<?x3xi16> to memref<?x3xi16>
        %zero = arith.constant 0 : i16
        memref.store %zero, %reg[%row, %column] : memref<?x3xi16>
        return
      }
      func.func @main() {
        %row = arith.constant 1 : index
        %column = arith.constant 2 : index
        %reg = memref.alloc(%column) : memref<?x3xi16>
        %zero = arith.constant 0 : index
        %rows = memref.dim %reg, %zero : memref<?x3xi16>
        %target = memref.alloc(%rows) : memref<?x3xi16>
        %three = arith.constant 3 : i16
        %four = arith.constant 4 : i16
        %seven = arith.addi %three, %four : i16
        %two = arith.constant 2 : i16
        %fourteen = arith.muli %seven, %two : i16
        %quotient = arith.divsi %fourteen, %two : i16
        %unsigned_quotient = arith.divui %fourteen, %two : i16
        %remainder = arith.remui %quotient, %two : i16
        %signed_remainder = arith.remsi %unsigned_quotient, %two : i16
        %shifted = arith.shli %remainder, %two : i16
        %restored = arith.shrui %shifted, %two : i16
        %signed_restored = arith.shrsi %shifted, %two : i16
        %wide = arith.extui %restored : i16 to i32
        %narrow = arith.trunci %wide : i32 to i16
        %as_float = arith.sitofp %narrow : i16 to f64
        %back = arith.fptosi %as_float : f64 to i16
        func.call @set(%reg, %target, %quotient)
            : (memref<?x3xi16>, memref<?x3xi16>, i16) -> ()
        %stored = memref.load %target[%row, %column] : memref<?x3xi16>
        %expected = arith.constant 7 : i16
        %integer_ok = arith.cmpi eq, %stored, %expected : i16
        %casts_ok = arith.cmpi eq, %back, %remainder : i16
        %signed_remainder_ok = arith.cmpi eq, %signed_remainder, %remainder : i16
        %one_float = arith.constant 1.0 : f64
        %unsigned_float = arith.uitofp %narrow : i16 to f64
        %unsigned_float_ok = arith.cmpf oeq, %unsigned_float, %one_float : f64
        %negative_one_float = arith.negf %one_float : f64
        %two_float = arith.addf %one_float, %one_float : f64
        %three_float = arith.subf %two_float, %negative_one_float : f64
        %six_float = arith.mulf %three_float, %two_float : f64
        %four_float = arith.addf %two_float, %two_float : f64
        %half = arith.divf %four_float, %two_float : f64
        %float_remainder = arith.remf %half, %one_float : f64
        %zero_float = arith.constant 0.0 : f64
        %six = arith.constant 6.0 : f64
        %remainder_ok = arith.cmpf oeq, %float_remainder, %zero_float : f64
        %product_ok = arith.cmpf oeq, %six_float, %six : f64
        %integer_and_casts = arith.andi %integer_ok, %casts_ok : i1
        %all_integers_ok = arith.andi %integer_and_casts, %signed_remainder_ok : i1
        %float_results_ok = arith.andi %remainder_ok, %product_ok : i1
        %floats_ok = arith.andi %float_results_ok, %unsigned_float_ok : i1
        %condition = arith.andi %all_integers_ok, %floats_ok : i1
        %q = qco.static 0 : !qco.qubit
        %q1 = qco.if %condition args(%qin = %q) -> (!qco.qubit) {
          %out = qco.x %qin : !qco.qubit
          qco.yield %out : !qco.qubit
        } else args(%qin = %q) {
          qco.yield %qin : !qco.qubit
        }
        memref.dealloc %reg : memref<?x3xi16>
        memref.dealloc %target : memref<?x3xi16>
        qco.sink %q1 : !qco.qubit
        return
      }
    }
  )mlir",
                                         context.get());
  ASSERT_TRUE(mod);
  expectSimulatesFromZero(mainFunc(*mod), true);
}

TEST_F(QCODDFunctionalityTest,
       EmptyMultidimensionalMemRefsDoNotOverflowElementCount) {
  auto moduleOp = parseSourceString<ModuleOp>(R"mlir(module {
    func.func @main() {
      %zero = arith.constant 0 : index
      %huge = arith.constant 4294967296 : index
      %heap = memref.alloc(%huge, %huge, %zero) : memref<?x?x?xi1>
      %stack = memref.alloca() : memref<4294967296x4294967296x0xi1>
      memref.copy %heap, %stack : memref<?x?x?xi1> to memref<4294967296x4294967296x0xi1>
      memref.dealloc %heap : memref<?x?x?xi1>
      return
    }
  })mlir",
                                              context.get());
  ASSERT_TRUE(moduleOp);
  EXPECT_TRUE(succeeded(sample(mainFunc(*moduleOp), 1, 1)));
}

TEST_F(QCODDFunctionalityTest,
       MultidimensionalMemRefsRejectInvalidShapesAndIndices) {
  for (const auto* body : {
           "%reg = memref.alloc(%zero, %negative) : memref<?x?xi1>",
           "%reg = memref.alloc(%huge, %huge) : memref<?x?xi1>",
           "%reg = memref.alloc() : memref<2x3xi1, strided<[4, 1]>>",
           "%reg = memref.alloc() : memref<2x3xi1> "
           "memref.store %true, %reg[%zero, %three] : memref<2x3xi1>",
           "%reg = memref.alloc() : memref<2x3xi1> "
           "memref.store %true, %reg[%one, %negative] : memref<2x3xi1>",
           "%reg = memref.alloc(%two, %three) : memref<?x?xi1> "
           "%target = memref.alloc(%three, %two) : memref<?x?xi1> "
           "memref.copy %reg, %target : memref<?x?xi1> to memref<?x?xi1>",
           "%reg = memref.alloc() : memref<2x3xi1> "
           "%view = memref.subview %reg[%three, 0][1, 3][1, 1] "
           ": memref<2x3xi1> to memref<3xi1, strided<[1], offset: ?>>",
           "%reg = memref.alloc() : memref<2x3xi1> "
           "%view = memref.subview %reg[0, %negative][1, 3][1, 1] "
           ": memref<2x3xi1> to memref<3xi1, strided<[1], offset: ?>>",
           "%reg = memref.alloc() : memref<2x3xi1> "
           "%view = memref.subview %reg[0, 0][2, 1][%huge, 1] "
           ": memref<2x3xi1> to memref<2xi1, strided<[?]>>",
           "%reg = memref.alloc() : memref<2x3xi1> "
           "%dim = arith.addi %negative, %zero : index "
           "%size = memref.dim %reg, %dim : memref<2x3xi1>",
           "%reg = memref.alloc() : memref<2x3xi1> "
           "%dim = arith.addi %two, %zero : index "
           "%size = memref.dim %reg, %dim : memref<2x3xi1>",
       }) {
    SCOPED_TRACE(body);
    expectMlirSimulationFails(0, std::string(R"mlir(module { func.func @main() {
      %zero = arith.constant 0 : index
      %one = arith.constant 1 : index
      %two = arith.constant 2 : index
      %three = arith.constant 3 : index
      %negative = arith.constant -1 : index
      %huge = arith.constant 4294967296 : index
      %true = arith.constant true
    )mlir") + body + " return } }");
  }
}

TEST_F(QCODDFunctionalityTest, StridedCopiesPreserveAliasesWithoutLoopBudget) {
  auto mod = parseSourceString<ModuleOp>(R"mlir(module {
    func.func @main() {
      %zero = arith.constant 0 : index
      %one = arith.constant 1 : index
      %last = arith.constant 10000 : index
      %true = arith.constant true
      %false = arith.constant false
      %reg = memref.alloc() : memref<2x1x10001xi1>
      %plane = memref.subview %reg[%one, 0, 0][1, 1, 10001][1, 1, 1]
        : memref<2x1x10001xi1> to memref<1x10001xi1, strided<[10001, 1], offset: ?>>
      %source = memref.subview %plane[%zero, 0][1, 10001][1, 1]
        : memref<1x10001xi1, strided<[10001, 1], offset: ?>>
          to memref<10001xi1, strided<[1], offset: ?>>
      %target = memref.subview %reg[%zero, %zero, 0][1, 1, 10001][1, 1, 1]
        : memref<2x1x10001xi1> to memref<10001xi1, strided<[1], offset: ?>>
      memref.store %true, %source[%last] : memref<10001xi1, strided<[1], offset: ?>>
      memref.store %false, %source[%zero] : memref<10001xi1, strided<[1], offset: ?>>
      %reverse = memref.subview %source[10000][10001][-1]
        : memref<10001xi1, strided<[1], offset: ?>>
          to memref<10001xi1, strided<[-1], offset: ?>>
      memref.copy %reverse, %target : memref<10001xi1, strided<[-1], offset: ?>>
                                   to memref<10001xi1, strided<[1], offset: ?>>
      memref.store %true, %source[%zero] : memref<10001xi1, strided<[1], offset: ?>>
      %first = memref.load %reg[%zero, %zero, %zero] : memref<2x1x10001xi1>
      %end = memref.load %reg[%zero, %zero, %last] : memref<2x1x10001xi1>
      %notEnd = arith.xori %end, %true : i1
      %condition = arith.andi %first, %notEnd : i1
      %q = qco.static 0 : !qco.qubit
      %result = qco.if %condition args(%qin = %q) -> (!qco.qubit) {
        %out = qco.x %qin : !qco.qubit
        qco.yield %out : !qco.qubit
      } else args(%qin = %q) {
        qco.yield %qin : !qco.qubit
      }
      memref.dealloc %reg : memref<2x1x10001xi1>
      qco.sink %result : !qco.qubit
      return
    }
  })mlir",
                                         context.get());
  ASSERT_TRUE(mod);
  expectSimulatesFromZero(mainFunc(*mod), true);
}

TEST_F(QCODDFunctionalityTest, BindingsDriveObservableClassicalPath) {
  auto mod = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @main(%idx: index, %word: i16, %flag: i1, %unbound: i1) {
        %one = arith.constant 1 : i16
        %expected = arith.constant 4 : i16
        %sum = arith.addi %word, %one : i16
        %integer_ok = arith.cmpi eq, %sum, %expected : i16
        %as_index = arith.index_cast %word : i16 to index
        %index_ok = arith.cmpi eq, %as_index, %idx : index
        %both = arith.andi %integer_ok, %index_ok : i1
        %condition = arith.select %flag, %both, %unbound : i1
        %q = qco.static 0 : !qco.qubit
        %out = qco.if %condition args(%arg = %q) -> (!qco.qubit) {
          %flipped = qco.x %arg : !qco.qubit
          qco.yield %flipped : !qco.qubit
        } else args(%arg = %q) {
          qco.yield %arg : !qco.qubit
        }
        qco.sink %out : !qco.qubit
        return
      }
    }
  )mlir",
                                         context.get());
  ASSERT_TRUE(mod);

  auto func = mainFunc(*mod);
  DDArgumentBindings bindings;
  bindings[func.getArgument(0)] =
      IntegerAttr::get(IndexType::get(context.get()), 3);
  bindings[func.getArgument(1)] =
      IntegerAttr::get(IntegerType::get(context.get(), 16), 3);
  bindings[func.getArgument(2)] =
      IntegerAttr::get(IntegerType::get(context.get(), 1), 1);
  const auto histogram = sample(func, 4, 1, bindings);
  ASSERT_TRUE(succeeded(histogram));
  EXPECT_EQ(*histogram, (std::map<std::string, size_t>{{"1", 4}}));

  bindings[func.getArgument(1)] =
      IntegerAttr::get(IntegerType::get(context.get(), 8), 3);
  EXPECT_TRUE(failed(sample(func, 1, 1, bindings)));
}

TEST_F(QCODDFunctionalityTest, RepeatedSimulationPreservesFoldableIR) {
  auto mod = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @main() {
        %zero = arith.constant 0 : i8
        %wide = arith.extui %zero : i8 to i16
        %narrow = arith.trunci %wide : i16 to i8
        %wide_again = arith.extsi %narrow : i8 to i16
        %equal = arith.cmpi eq, %wide, %wide_again : i16
        %q = qco.static 0 : !qco.qubit
        %out = qco.if %equal args(%arg = %q) -> (!qco.qubit) {
          %flipped = qco.x %arg : !qco.qubit
          qco.yield %flipped : !qco.qubit
        } else args(%arg = %q) {
          qco.yield %arg : !qco.qubit
        }
        qco.sink %out : !qco.qubit
        return
      }
    }
  )mlir",
                                         context.get());
  ASSERT_TRUE(mod);

  const auto print = [](ModuleOp module) {
    std::string result;
    llvm::raw_string_ostream stream(result);
    module.print(stream);
    stream.flush();
    return result;
  };
  const auto original = print(*mod);
  expectSimulatesFromZero(mainFunc(*mod), true);
  EXPECT_EQ(print(*mod), original);
  expectSimulatesFromZero(mainFunc(*mod), true);
  EXPECT_EQ(print(*mod), original);
}

TEST_F(QCODDFunctionalityTest, RejectsRepresentativeClassicalRuntimeErrors) {
  for (const StringRef source : {
           R"mlir(module {
             func.func @main(%unbound: i16) {
               %true = arith.constant true
               %zero = arith.constant 0 : i16
               %selected = arith.select %true, %unbound, %zero : i16
               return
             }
           })mlir",
           R"mlir(module {
             func.func @main(%reg: memref<1xi16>) {
               %zero = arith.constant 0 : index
               %value = memref.load %reg[%zero] : memref<1xi16>
               return
             }
           })mlir",
           R"mlir(module {
             func.func @main() {
               %index = arith.constant 0 : index
               %reg = memref.alloc() : memref<1xi16>
               %value = memref.load %reg[%index] : memref<1xi16>
               return
             }
           })mlir",
           R"mlir(module {
             func.func @main() {
               %negative = arith.constant -1 : index
               %reg = memref.alloc(%negative) : memref<?xi16>
               return
             }
           })mlir",
           R"mlir(module {
             func.func @main() {
               %zero = arith.constant 0 : i8
               %invalid = arith.divui %zero, %zero : i8
               return
             }
           })mlir",
           R"mlir(module {
             func.func @main() {
               %zero = arith.constant 0 : i8
               %invalid = arith.divsi %zero, %zero : i8
               return
             }
           })mlir",
           R"mlir(module {
             func.func @main() {
               %zero = arith.constant 0 : i8
               %invalid = arith.remui %zero, %zero : i8
               return
             }
           })mlir",
           R"mlir(module {
             func.func @main() {
               %zero = arith.constant 0 : i8
               %invalid = arith.remsi %zero, %zero : i8
               return
             }
           })mlir",
           R"mlir(module {
             func.func @main() {
               %huge = arith.constant 1.0e+300 : f64
               %invalid = arith.fptosi %huge : f64 to i8
               return
             }
           })mlir",
           R"mlir(module {
             func.func @main(%size: index) {
               %tensor = qtensor.alloc(%size) : tensor<?x!qco.qubit>
               qtensor.dealloc %tensor : tensor<?x!qco.qubit>
               return
             }
           })mlir",
       }) {
    expectMlirSimulationFails(0, source);
  }

  auto mod = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @main() {
        %zero = arith.constant 0 : index
        return
      }
    }
  )mlir",
                                         context.get());
  ASSERT_TRUE(mod);
  auto func = mainFunc(*mod);
  auto constant = *func.getBody().front().getOps<arith::ConstantOp>().begin();
  DDArgumentBindings bindings;
  bindings[constant.getResult()] =
      IntegerAttr::get(IndexType::get(context.get()), 0);
  auto dd = llvm::cantFail(dd::Package::create(0));
  EXPECT_TRUE(failed(simulate(func, dd::VectorDD::one(), *dd, rng, bindings)));
  EXPECT_TRUE(dd->getRootSet<dd::vNode>().empty());
}

TEST_F(QCODDFunctionalityTest,
       EntryAllocationsPreserveScalarAndTensorWireOrder) {
  auto mod = buildModule([](QCOProgramBuilder& builder) {
    auto first = builder.allocQubit();
    auto size = arith::ConstantIndexOp::create(builder, 2).getResult();
    auto tensor = builder.qtensorAlloc(size);
    auto last = builder.allocQubit();
    auto [remaining, secondElement] = builder.qtensorExtract(tensor, 1);
    auto output = builder.qtensorInsert(builder.x(secondElement), remaining, 1);
    builder.sink(first);
    builder.sink(builder.x(last));
    builder.qtensorDealloc(output);
    return SmallVector<Value>{};
  });
  ASSERT_TRUE(mod);
  auto package = llvm::cantFail(dd::Package::create(0));
  const auto actual = buildFunctionality(mainFunc(*mod), *package);
  ASSERT_TRUE(succeeded(actual));
  EXPECT_EQ(package->qubits(), 4);
  auto expected = package->applyOperation(referenceGateDD<XOp>(*package, {2}),
                                          dd::MatrixDD::one());
  expected =
      package->applyOperation(referenceGateDD<XOp>(*package, {3}), expected);
  EXPECT_EQ(*actual, expected);
  package->decRef(*actual);
  package->decRef(expected);
}

TEST_F(QCODDFunctionalityTest, BuildFunctionalityRestrictsRuntimeAllocations) {
  auto topLevel = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @main() {
        %q = qco.alloc : !qco.qubit
        %out = qco.x %q : !qco.qubit
        qco.sink %out : !qco.qubit
        return
      }
    }
  )mlir",
                                              context.get());
  expectMlirFails(1, R"mlir(
    module {
      func.func @main() {
        %true = arith.constant true
        scf.if %true {
          %q = qco.alloc : !qco.qubit
          qco.sink %q : !qco.qubit
        }
        return
      }
    }
  )mlir");
  expectMlirFails(1, R"mlir(
    module {
      func.func @main() {
        %one = arith.constant 1 : index
        %tensor = qtensor.alloc(%one) : tensor<?x!qco.qubit>
        qtensor.dealloc %tensor : tensor<?x!qco.qubit>
        return
      }
    }
  )mlir");
  expectMlirFails(1, R"mlir(
    module {
      func.func @main() {
        %true = arith.constant true
        %one = arith.constant 1 : index
        scf.if %true {
          %tensor = qtensor.alloc(%one) : tensor<1x!qco.qubit>
          qtensor.dealloc %tensor : tensor<1x!qco.qubit>
        }
        return
      }
    }
  )mlir");
  expectMlirFails(1, R"mlir(
    module {
      func.func @main() {
        %size = arith.constant 65537 : index
        %tensor = qtensor.alloc(%size) : tensor<65537x!qco.qubit>
        qtensor.dealloc %tensor : tensor<65537x!qco.qubit>
        return
      }
    }
  )mlir");
  ASSERT_TRUE(topLevel);

  auto dd = llvm::cantFail(dd::Package::create(1));
  const auto functionality = buildFunctionality(mainFunc(*topLevel), *dd);
  ASSERT_TRUE(succeeded(functionality));
  dd->decRef(*functionality);
}

TEST_F(QCODDFunctionalityTest, RejectsMultiBlockAndExecuteRegion) {
  for (const StringRef source : {
           R"mlir(module {
             func.func @main() {
               %q = qco.static 0 : !qco.qubit
               cf.br ^next(%q : !qco.qubit)
             ^next(%arg: !qco.qubit):
               qco.sink %arg : !qco.qubit
               return
             }
           })mlir",
           R"mlir(module {
             func.func @main() {
               %q = qco.static 0 : !qco.qubit
               %out = scf.execute_region -> !qco.qubit {
                 scf.yield %q : !qco.qubit
               }
               qco.sink %out : !qco.qubit
               return
             }
           })mlir",
       }) {
    auto mod = parseSourceString<ModuleOp>(source, context.get());
    ASSERT_TRUE(mod);
    auto dd = llvm::cantFail(dd::Package::create(1));
    EXPECT_TRUE(failed(buildFunctionality(mainFunc(*mod), *dd)));
  }
}

TEST_F(QCODDFunctionalityTest, InterpretsMinMaxAndCommonMathOperations) {
  auto mod = buildModule([](QCOProgramBuilder& b) {
    auto q = b.staticQubit(0);
    Value minusOne = arith::ConstantIntOp::create(b, -1, 8);
    Value three = arith::ConstantIntOp::create(b, 3, 8);
    Value maxMatches = arith::CmpIOp::create(
        b, arith::CmpIPredicate::eq, arith::MaxSIOp::create(b, minusOne, three),
        three);
    Value zero =
        arith::ConstantFloatOp::create(b, b.getF64Type(), llvm::APFloat(0.0));
    Value sinMatches = arith::CmpFOp::create(
        b, arith::CmpFPredicate::OEQ, math::SinOp::create(b, zero), zero);
    Value all = arith::AndIOp::create(b, maxMatches, sinMatches);
    q = b.qcoIf(
        all, q, [&](Value arg) { return b.x(arg); },
        [&](Value arg) { return arg; });
    b.sink(q);
    return SmallVector<Value>{};
  });
  ASSERT_TRUE(mod);

  expectEqualToReference(mainFunc(*mod), 1, {referenceGate<XOp>({0})});
}

TEST_F(QCODDFunctionalityTest, StatevectorSupportsTerminalMeasurements) {
  auto empty =
      buildModule([](QCOProgramBuilder&) { return SmallVector<Value>{}; });
  auto mod = buildModule([](QCOProgramBuilder& b) {
    auto reg =
        b.allocClassicalBitRegister(1, {}, cbit::Initialization::Undefined);
    auto q = b.h(b.staticQubit(0));
    std::tie(q, std::ignore) = b.measure(q, reg, 0);
    b.sink(q);
    return reg;
  });
  ASSERT_TRUE(empty);
  ASSERT_TRUE(mod);

  auto dd = llvm::cantFail(dd::Package::create(0));
  const auto emptyState = simulateStatevector(mainFunc(*empty), *dd);
  ASSERT_TRUE(succeeded(emptyState));
  EXPECT_TRUE(emptyState->isTerminal());

  const auto state = simulateStatevector(mainFunc(*mod), *dd);
  ASSERT_TRUE(succeeded(state));
  EXPECT_EQ(dd->qubits(), 1U);
  const auto vector = llvm::cantFail(dd::getVector(*state));
  ASSERT_EQ(vector.size(), 2U);
  EXPECT_NEAR(std::norm(vector[0]), 0.5, 1e-12);
  EXPECT_NEAR(std::norm(vector[1]), 0.5, 1e-12);
  dd->decRef(*state);
}

TEST_F(QCODDFunctionalityTest, StatevectorRejectsNonTerminalMeasurement) {
  auto reuse = buildModule([](QCOProgramBuilder& b) {
    auto q = b.h(b.staticQubit(0));
    std::tie(q, std::ignore) = b.measure(q);
    b.sink(b.h(q));
    return SmallVector<Value>{};
  });
  auto reset = buildModule([](QCOProgramBuilder& b) {
    b.sink(b.reset(b.staticQubit(0)));
    return SmallVector<Value>{};
  });
  auto call = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @measure(%q: !qco.qubit) -> !qco.qubit {
        %out, %bit = qco.measure %q : !qco.qubit
        return %out : !qco.qubit
      }
      func.func @main() {
        %q = qco.static 0 : !qco.qubit
        %out = func.call @measure(%q) : (!qco.qubit) -> !qco.qubit
        qco.sink %out : !qco.qubit
        return
      }
    }
  )mlir",
                                          context.get());
  ASSERT_TRUE(reuse);
  ASSERT_TRUE(reset);
  ASSERT_TRUE(call);

  auto dd = llvm::cantFail(dd::Package::create(1));
  EXPECT_TRUE(failed(simulateStatevector(mainFunc(*reuse), *dd)));
  EXPECT_TRUE(failed(simulateStatevector(mainFunc(*reset), *dd)));
  EXPECT_TRUE(failed(simulateStatevector(mainFunc(*call), *dd)));
  const std::vector<dd::PauliObservable> observables{{{.paulis = "Z"}}};
  EXPECT_TRUE(failed(expectationValues(mainFunc(*reuse), observables)));
  EXPECT_TRUE(failed(expectationValues(mainFunc(*reset), observables)));
  EXPECT_TRUE(failed(expectationValues(mainFunc(*call), observables)));
}

TEST_F(QCODDFunctionalityTest, LifetimeMarkersPreserveEntangledState) {
  auto mod = buildModule([](QCOProgramBuilder& b) {
    const auto inputQ0 = b.h(b.staticQubit(0));
    const auto inputQ1 = b.staticQubit(1);
    const auto [q0, q1] = b.cx(inputQ0, inputQ1);
    b.qtensorDealloc(b.qtensorFromElements({q0, q1}));
    b.sink(b.x(b.staticQubit(2)));
    return SmallVector<Value>{};
  });
  ASSERT_TRUE(mod);

  auto dd = llvm::cantFail(dd::Package::create(0));
  const auto state = simulateStatevector(mainFunc(*mod), *dd);
  ASSERT_TRUE(succeeded(state));
  const auto vector = llvm::cantFail(dd::getVector(*state));
  ASSERT_EQ(vector.size(), 8U);
  EXPECT_NEAR(std::norm(vector[4]), 0.5, 1e-12);
  EXPECT_NEAR(std::norm(vector[7]), 0.5, 1e-12);
  dd->decRef(*state);

  const auto histogram = sample(mainFunc(*mod), 64, 1);
  ASSERT_TRUE(succeeded(histogram));
  EXPECT_EQ(histogram->at("100") + histogram->at("111"), 64U);
}

TEST_F(QCODDFunctionalityTest, StatevectorSkipsUnreachedAllocations) {
  auto mod = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @main() {
        %false = arith.constant false
        scf.if %false {
          %q0 = qco.alloc : !qco.qubit
          %q1 = qco.alloc : !qco.qubit
          %q2 = qco.alloc : !qco.qubit
          qco.sink %q0 : !qco.qubit
          qco.sink %q1 : !qco.qubit
          qco.sink %q2 : !qco.qubit
        }
        return
      }
    }
  )mlir",
                                         context.get());
  ASSERT_TRUE(mod);

  auto dd = llvm::cantFail(dd::Package::create(0));
  const auto state = simulateStatevector(mainFunc(*mod), *dd);
  ASSERT_TRUE(succeeded(state));
  EXPECT_EQ(dd->qubits(), 0U);
  const auto vector = llvm::cantFail(dd::getVector(*state));
  ASSERT_EQ(vector.size(), 1U);
  EXPECT_NEAR(std::norm(vector[0]), 1.0, 1e-12);
  dd->decRef(*state);
}

TEST_F(QCODDFunctionalityTest,
       IntegerEvaluationPreservesWidthsFlagsAndInputIR) {
  for (const auto& [opcode, type, lhs, rhs, expected, flags] : {
           std::array{"arith.addi", "i8", "127", "1", "-128", ""},
           std::array{
               "arith.addi",
               "i64",
               "9223372036854775807",
               "1",
               "-9223372036854775808",
               "",
           },
           std::array{
               "arith.addi",
               "i129",
               "170141183460469231731687303715884105728",
               "170141183460469231731687303715884105728",
               "340282366920938463463374607431768211456",
               "",
           },
           std::array{"arith.addi", "index", "-1", "1", "0", ""},
           std::array{"arith.addi", "i8", "-3", "1", "-2", ""},
           std::array{"arith.addi", "i64", "-3", "1", "-2", "overflow<nsw>"},
           std::array{
               "arith.addi",
               "i129",
               "1",
               "2",
               "3",
               "overflow<nuw, nsw>",
           },
           std::array{"arith.subi", "i8", "-128", "1", "127", ""},
           std::array{"arith.subi", "i8", "-3", "1", "-4", "overflow<nsw>"},
           std::array{"arith.muli", "i8", "64", "4", "0", ""},
           std::array{"arith.muli", "i8", "3", "4", "12", "overflow<nuw, nsw>"},
           std::array{"arith.andi", "i8", "-86", "15", "10", ""},
           std::array{"arith.ori", "i8", "-86", "15", "-81", ""},
           std::array{"arith.xori", "i8", "-86", "15", "-91", ""},
           std::array{"arith.shli", "i8", "1", "7", "-128", ""},
           std::array{"arith.shli", "i8", "1", "3", "8", "overflow<nuw, nsw>"},
           std::array{"arith.shrui", "i8", "-128", "7", "1", ""},
           std::array{"arith.shrsi", "i8", "-128", "7", "-1", ""},
           std::array{"arith.shrui", "i8", "-128", "7", "1", "exact"},
           std::array{"arith.shrsi", "i8", "-128", "7", "-1", "exact"},
           std::array{
               "arith.shli",
               "i129",
               "1",
               "128",
               "340282366920938463463374607431768211456",
               "",
           },
           std::array{"arith.maxsi", "i8", "-1", "1", "1", ""},
           std::array{"arith.minsi", "i8", "-1", "1", "-1", ""},
           std::array{"arith.maxui", "i8", "-1", "1", "-1", ""},
           std::array{"arith.minui", "i8", "-1", "1", "1", ""},
           std::array{"math.ctpop", "i129", "-1", "0", "129", ""},
           std::array{"arith.cmpi eq,", "i8", "-1", "1", "0", ""},
           std::array{"arith.cmpi ne,", "i8", "-1", "1", "1", ""},
           std::array{"arith.cmpi slt,", "i8", "-1", "1", "1", ""},
           std::array{"arith.cmpi sle,", "i8", "-1", "1", "1", ""},
           std::array{"arith.cmpi sgt,", "i8", "-1", "1", "0", ""},
           std::array{"arith.cmpi sge,", "i8", "-1", "1", "0", ""},
           std::array{"arith.cmpi ult,", "i8", "-1", "1", "0", ""},
           std::array{"arith.cmpi ule,", "i8", "-1", "1", "0", ""},
           std::array{"arith.cmpi ugt,", "i8", "-1", "1", "1", ""},
           std::array{"arith.cmpi uge,", "i8", "-1", "1", "1", ""},
       }) {
    SCOPED_TRACE(::testing::Message() << opcode << " " << type << " " << flags);
    const auto* const resultType =
        StringRef(opcode).starts_with("arith.cmpi") ? "i1" : type;
    const auto* const operands =
        StringRef(opcode) == "math.ctpop" ? "%lhs" : "%lhs, %rhs";
    auto mod = parseSourceString<ModuleOp>(
        llvm::formatv(R"mlir(
      module {{
        func.func @main(%lhs: {0}, %rhs: {0}) {{
          %expected = arith.constant {1} : {2}
          %result = {3} {4} {5} : {0}
          %ok = arith.cmpi eq, %result, %expected : {2}
          %q = qco.static 0 : !qco.qubit
          %out = qco.if %ok args(%arg = %q) -> (!qco.qubit) {{
            %x = qco.x %arg : !qco.qubit
            qco.yield %x : !qco.qubit
          } else args(%arg = %q) {{
            qco.yield %arg : !qco.qubit
          }
          qco.sink %out : !qco.qubit
          return
        }
      }
    )mlir",
                      type, expected, resultType, opcode, operands, flags)
            .str(),
        context.get());
    ASSERT_TRUE(mod);
    ASSERT_TRUE(succeeded(verify(*mod)));
    auto func = mainFunc(*mod);
    const DDArgumentBindings bindings{
        {
            func.getArgument(0),
            parseAttribute(llvm::formatv("{0} : {1}", lhs, type).str(),
                           context.get()),
        },
        {
            func.getArgument(1),
            parseAttribute(llvm::formatv("{0} : {1}", rhs, type).str(),
                           context.get()),
        },
    };
    std::string before;
    llvm::raw_string_ostream beforeStream(before);
    mod->print(beforeStream);
    for (unsigned repeat = 0; repeat < 2; ++repeat) {
      const auto counts = sample(func, 2, 1, bindings);
      ASSERT_TRUE(succeeded(counts));
      EXPECT_EQ(*counts, (std::map<std::string, size_t>{{"1", 2}}));
    }
    ASSERT_TRUE(succeeded(verify(*mod)));
    std::string after;
    llvm::raw_string_ostream afterStream(after);
    mod->print(afterStream);
    EXPECT_EQ(before, after);
  }
}

TEST_F(QCODDFunctionalityTest,
       FloatingEvaluationPreservesValuesFlagsAndInputIR) {
  for (const auto& [opcode, type, lhs, rhs, expected, flags] : {
           std::array{"arith.addf", "f64", "1.5", "2.5", "4.0", ""},
           std::array{"arith.subf", "f64", "1.5", "2.5", "-1.0", ""},
           std::array{"arith.mulf", "f64", "-1.5", "2.0", "-3.0", ""},
           std::array{"arith.divf", "f64", "-3.0", "2.0", "-1.5", ""},
           std::array{"arith.remf", "f64", "-5.0", "2.0", "-1.0", ""},
           std::array{"arith.negf", "f64", "0.0", "0.0", "-0.0", ""},
           std::array{"arith.addf", "f64", "-0.0", "-0.0", "-0.0", ""},
           std::array{"arith.subf", "f64", "-0.0", "0.0", "-0.0", ""},
           std::array{"arith.maximumf", "f64", "-0.0", "0.0", "0.0", ""},
           std::array{"arith.minimumf", "f64", "0.0", "-0.0", "-0.0", ""},
           std::array{"arith.maxnumf", "f64", "2.0", "-3.0", "2.0", ""},
           std::array{"arith.minnumf", "f64", "2.0", "-3.0", "-3.0", ""},
           std::array{"math.absf", "f64", "-0.0", "0.0", "0.0", ""},
           std::array{"math.ceil", "f64", "-0.25", "0.0", "-0.0", ""},
           std::array{"math.floor", "f64", "-0.25", "0.0", "-1.0", ""},
           std::array{"math.cos", "f64", "0.0", "0.0", "1.0", ""},
           std::array{"math.sin", "f64", "-0.0", "0.0", "-0.0", ""},
           std::array{"math.tan", "f64", "-0.0", "0.0", "-0.0", ""},
           std::array{"math.acos", "f64", "1.0", "0.0", "0.0", ""},
           std::array{"math.asin", "f64", "-0.0", "0.0", "-0.0", ""},
           std::array{"math.atan", "f64", "-0.0", "0.0", "-0.0", ""},
           std::array{"math.atan2", "f64", "-0.0", "1.0", "-0.0", ""},
           std::array{
               "math.atan2",
               "f64",
               "0.0",
               "-1.0",
               "3.141592653589793",
               "",
           },
           std::array{"math.exp", "f64", "0.0", "0.0", "1.0", ""},
           std::array{"math.log", "f64", "1.0", "0.0", "0.0", ""},
           std::array{"math.sqrt", "f64", "4.0", "0.0", "2.0", ""},
           std::array{"math.powf", "f64", "2.0", "3.0", "8.0", ""},
           std::array{
               "arith.addf",
               "f64",
               "0x7FF0000000000000",
               "-0.0",
               "0x7FF0000000000000",
               "",
           },
           std::array{
               "arith.maximumf",
               "f64",
               "0x7FF8000000000001",
               "1.0",
               "0x7FF8000000000001",
               "",
           },
           std::array{
               "arith.maxnumf",
               "f64",
               "0x7FF8000000000001",
               "1.0",
               "1.0",
               "",
           },
           std::array{
               "arith.minimumf",
               "f64",
               "1.0",
               "0x7FF8000000000001",
               "0x7FF8000000000001",
               "",
           },
           std::array{
               "arith.minnumf",
               "f64",
               "1.0",
               "0x7FF8000000000001",
               "1.0",
               "",
           },
           std::array{
               "math.log",
               "f64",
               "0.0",
               "0.0",
               "0xFFF0000000000000",
               "",
           },
           std::array{
               "arith.addf",
               "f64",
               "1.0",
               "1.1102230246251565e-16",
               "1.0000000000000002",
               "upward",
           },
           std::array{
               "arith.mulf",
               "f64",
               "1.5",
               "2.0",
               "3.0",
               "fastmath<fast>",
           },
           std::array{"arith.sitofp", "i8", "-1", "0", "-1.0", ""},
           std::array{"arith.uitofp", "i8", "-1", "0", "255.0", ""},
           std::array{"arith.uitofp", "i8", "42", "0", "42.0", "nneg"},
           std::array{
               "arith.sitofp",
               "i64",
               "9007199254740993",
               "0",
               "9007199254740992.0",
               "",
           },
           std::array{
               "arith.uitofp",
               "i129",
               "170141183460469231731687303715884105728",
               "0",
               "1.7014118346046923e38",
               "",
           },
           std::array{"arith.cmpf oeq,", "f64", "-1.0", "1.0", "0", ""},
           std::array{"arith.cmpf ogt,", "f64", "-1.0", "1.0", "0", ""},
           std::array{"arith.cmpf oge,", "f64", "-1.0", "1.0", "0", ""},
           std::array{"arith.cmpf olt,", "f64", "-1.0", "1.0", "1", ""},
           std::array{"arith.cmpf ole,", "f64", "-1.0", "1.0", "1", ""},
           std::array{"arith.cmpf one,", "f64", "-1.0", "1.0", "1", ""},
           std::array{"arith.cmpf ord,", "f64", "-1.0", "1.0", "1", ""},
           std::array{"arith.cmpf ueq,", "f64", "-1.0", "1.0", "0", ""},
           std::array{"arith.cmpf ugt,", "f64", "-1.0", "1.0", "0", ""},
           std::array{"arith.cmpf uge,", "f64", "-1.0", "1.0", "0", ""},
           std::array{"arith.cmpf ult,", "f64", "-1.0", "1.0", "1", ""},
           std::array{"arith.cmpf ule,", "f64", "-1.0", "1.0", "1", ""},
           std::array{"arith.cmpf une,", "f64", "-1.0", "1.0", "1", ""},
           std::array{"arith.cmpf uno,", "f64", "-1.0", "1.0", "0", ""},
           std::array{"arith.cmpf false,", "f64", "-1.0", "1.0", "0", ""},
           std::array{"arith.cmpf true,", "f64", "-1.0", "1.0", "1", ""},
           std::array{
               "arith.cmpf uno,",
               "f64",
               "0x7FF8000000000001",
               "1.0",
               "1",
               "",
           },
       }) {
    SCOPED_TRACE(::testing::Message()
                 << opcode << " " << lhs << " " << rhs << " " << flags);
    const StringRef name(opcode);
    const bool comparison = name.starts_with("arith.cmpf");
    const bool cast = name == "arith.sitofp" || name == "arith.uitofp";
    const bool unary = cast || name == "arith.negf" ||
                       (name.starts_with("math.") && name != "math.powf" &&
                        name != "math.atan2");
    const auto* const operands = unary ? "%lhs" : "%lhs, %rhs";
    const auto signature =
        cast ? llvm::formatv("{0} to f64", type).str() : std::string(type);
    const auto* const resultType = comparison ? "i1" : "f64";
    std::string check = comparison
                            ? "%ok = arith.cmpi eq, %result, %expected : i1"
                        : StringRef(expected).starts_with("0x7FF8")
                            ? "%ok = arith.cmpf uno, %result, %result : f64"
                            : "%ok = arith.cmpf oeq, %result, %expected : f64";
    if (StringRef(expected) == "0.0" || StringRef(expected) == "-0.0") {
      check = R"mlir(
        %one = arith.constant 1.0 : f64
        %actual_inverse = arith.divf %one, %result : f64
        %expected_inverse = arith.divf %one, %expected : f64
        %ok = arith.cmpf oeq, %actual_inverse, %expected_inverse : f64
      )mlir";
    }
    auto mod = parseSourceString<ModuleOp>(
        llvm::formatv(R"mlir(
      module {{
        func.func @main(%lhs: {0}, %rhs: {0}) {{
          %expected = arith.constant {1} : {2}
          %result = {3} {4} {5} : {6}
          {7}
          %q = qco.static 0 : !qco.qubit
          %out = qco.if %ok args(%arg = %q) -> (!qco.qubit) {{
            %x = qco.x %arg : !qco.qubit
            qco.yield %x : !qco.qubit
          } else args(%arg = %q) {{
            qco.yield %arg : !qco.qubit
          }
          qco.sink %out : !qco.qubit
          return
        }
      }
    )mlir",
                      type, expected, resultType, opcode, operands, flags,
                      signature, check)
            .str(),
        context.get());
    ASSERT_TRUE(mod);
    ASSERT_TRUE(succeeded(verify(*mod)));
    auto func = mainFunc(*mod);
    const DDArgumentBindings bindings{
        {
            func.getArgument(0),
            parseAttribute(llvm::formatv("{0} : {1}", lhs, type).str(),
                           context.get()),
        },
        {
            func.getArgument(1),
            parseAttribute(llvm::formatv("{0} : {1}", rhs, type).str(),
                           context.get()),
        },
    };
    std::string before;
    llvm::raw_string_ostream beforeStream(before);
    mod->print(beforeStream);
    for (unsigned repeat = 0; repeat < 2; ++repeat) {
      const auto counts = sample(func, 2, 1, bindings);
      ASSERT_TRUE(succeeded(counts));
      EXPECT_EQ(*counts, (std::map<std::string, size_t>{{"1", 2}}));
    }
    ASSERT_TRUE(succeeded(verify(*mod)));
    std::string after;
    llvm::raw_string_ostream afterStream(after);
    mod->print(afterStream);
    EXPECT_EQ(before, after);
  }
}

TEST_F(QCODDFunctionalityTest, RejectsShiftAndMathDomainErrors) {
  for (const auto* const opcode :
       {"arith.shli", "arith.shrui", "arith.shrsi"}) {
    for (const auto* const flags :
         {"", StringRef(opcode) == "arith.shli" ? "overflow<nsw>" : "exact"}) {
      for (const auto* const amount : {"-1", "8", "255"}) {
        SCOPED_TRACE(::testing::Message()
                     << opcode << " " << amount << " " << flags);
        expectMlirSimulationFails(0, llvm::formatv(R"mlir(
        module {{
          func.func @main() {{
            %zero = arith.constant 0 : i8
            %amount = arith.constant {0} : i8
            %result = {1} %zero, %amount {2} : i8
            return
          }
        }
      )mlir",
                                                   amount, opcode, flags)
                                         .str());
      }
    }
  }
  for (const auto* const opcode : {"math.log", "math.sqrt"}) {
    for (const auto* const value : {"-1.0", "-0.0"}) {
      SCOPED_TRACE(::testing::Message() << opcode << " " << value);
      expectMlirSimulationFails(0, llvm::formatv(R"mlir(
        module {{
          func.func @main() {{
            %value = arith.constant {0} : f64
            %result = {1} %value : f64
            return
          }
        }
      )mlir",
                                                 value, opcode)
                                       .str());
    }
  }
}

} // namespace
