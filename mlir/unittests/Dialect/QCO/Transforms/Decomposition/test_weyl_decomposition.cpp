/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "dd/Edge.hpp"
#include "dd/Package.hpp"
#include "mqt/Compiler/Target.h"
#include "mqt/Dialect/MQT/Utils/DenseUnitary.h"
#include "mqt/Dialect/QCO/IR/QCODialect.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/Transforms/Decomposition/Euler.h"
#include "mqt/Dialect/QCO/Transforms/Decomposition/Weyl.h"
#include "mqt/Dialect/QCO/Utils/DDFunctionality.h"
#include "mqt/Dialect/QCO/Utils/Matrix.h"

#include "gtest/gtest.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/Support/Error.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <numbers>
#include <optional>
#include <random>
#include <tuple>
#include <utility>
#include <vector>

using namespace mlir;
using namespace mlir::qco;
using namespace mlir::qco::decomposition;

static constexpr Matrix4x4 TWO_QUBIT_CONTROLLED_X01 =
    Matrix4x4::fromElements(1.0, 0.0, 0.0, 0.0, //
                            0.0, 1.0, 0.0, 0.0, //
                            0.0, 0.0, 0.0, 1.0, //
                            0.0, 0.0, 1.0, 0.0);

static constexpr Matrix4x4 TWO_QUBIT_CONTROLLED_X10 =
    Matrix4x4::fromElements(1.0, 0.0, 0.0, 0.0, //
                            0.0, 0.0, 0.0, 1.0, //
                            0.0, 0.0, 1.0, 0.0, //
                            0.0, 1.0, 0.0, 0.0);

static const Matrix4x4 TWO_QUBIT_CONTROLLED_Z =
    Matrix4x4::fromDiagonal({1, 1, 1, -1});

[[nodiscard]] static bool
isUnitaryMatrix(const auto& matrix, const double tolerance = MATRIX_TOLERANCE) {
  const auto product = matrix.adjoint() * matrix;
  return product.isIdentity(tolerance);
}

static Matrix4x4 randomUnitary4x4(std::mt19937& rng) {
  std::normal_distribution normalDist(0.0, 1.0);
  std::vector columns(4, std::vector(4, std::complex{0.0, 0.0}));
  for (auto& column : columns) {
    for (auto& entry : column) {
      entry = std::complex<double>(normalDist(rng), normalDist(rng));
    }
  }
  for (std::size_t j = 0; j < 4; ++j) {
    for (std::size_t k = 0; k < j; ++k) {
      std::complex<double> projection{0.0, 0.0};
      for (std::size_t i = 0; i < 4; ++i) {
        projection += std::conj(columns[k][i]) * columns[j][i];
      }
      for (std::size_t i = 0; i < 4; ++i) {
        columns[j][i] -= projection * columns[k][i];
      }
    }
    double norm = 0.0;
    for (std::size_t i = 0; i < 4; ++i) {
      norm += std::norm(columns[j][i]);
    }
    norm = std::sqrt(norm);
    for (std::size_t i = 0; i < 4; ++i) {
      columns[j][i] /= norm;
    }
  }
  const auto unitary = Matrix4x4::fromElements(
      columns[0][0], columns[1][0], columns[2][0], columns[3][0], columns[0][1],
      columns[1][1], columns[2][1], columns[3][1], columns[0][2], columns[1][2],
      columns[2][2], columns[3][2], columns[0][3], columns[1][3], columns[2][3],
      columns[3][3]);
  assert(isUnitaryMatrix(unitary, WEYL_TOLERANCE));
  return unitary;
}

static auto productMatrixCases() {
  return ::testing::Values([] { return Matrix4x4::identity(); },
                           [] {
                             return Matrix4x4::kron(RZOp::unitaryMatrix(1.0),
                                                    RYOp::unitaryMatrix(3.1));
                           },
                           [] {
                             return Matrix4x4::kron(Matrix2x2::identity(),
                                                    RXOp::unitaryMatrix(0.1));
                           });
}

static auto entangledMatrixCases() {
  return ::testing::Values(
      [] { return RZZOp::unitaryMatrix(2.0); },
      [] {
        return RYYOp::unitaryMatrix(1.0) * RZZOp::unitaryMatrix(3.0) *
               RXXOp::unitaryMatrix(2.0);
      },
      [] {
        return TwoQubitWeylDecomposition::getCanonicalMatrix(1.5, -0.2, 0.0) *
               Matrix4x4::kron(RXOp::unitaryMatrix(1.0), Matrix2x2::identity());
      },
      [] {
        return Matrix4x4::kron(RXOp::unitaryMatrix(1.0),
                               RYOp::unitaryMatrix(1.0)) *
               TwoQubitWeylDecomposition::getCanonicalMatrix(1.1, 0.2, 3.0) *
               Matrix4x4::kron(RXOp::unitaryMatrix(1.0), Matrix2x2::identity());
      },
      [] {
        return Matrix4x4::kron(HOp::getUnitaryMatrix(),
                               qco::Complex{0.0, 1.0} *
                                   ZOp::getUnitaryMatrix()) *
               TWO_QUBIT_CONTROLLED_X01 *
               Matrix4x4::kron(qco::Complex{0.0, 1.0} * XOp::getUnitaryMatrix(),
                               qco::Complex{0.0, 1.0} *
                                   YOp::getUnitaryMatrix());
      });
}

static auto cxBasisCases() {
  return ::testing::Values([] { return TWO_QUBIT_CONTROLLED_X01; },
                           [] { return TWO_QUBIT_CONTROLLED_X10; });
}

static auto specializedMatrixCases() {
  return ::testing::Values(
      [] {
        return TWO_QUBIT_CONTROLLED_X01 * TWO_QUBIT_CONTROLLED_X10 *
               TWO_QUBIT_CONTROLLED_X01;
      },
      [] {
        return TwoQubitWeylDecomposition::getCanonicalMatrix(0.5, 0.5, 0.5);
      },
      [] {
        return TwoQubitWeylDecomposition::getCanonicalMatrix(0.5, 0.5, -0.5);
      },
      [] { return TWO_QUBIT_CONTROLLED_X01 * TWO_QUBIT_CONTROLLED_X10; },
      [] {
        return TwoQubitWeylDecomposition::getCanonicalMatrix(0.5, 0.5, 0.1);
      },
      [] {
        return TwoQubitWeylDecomposition::getCanonicalMatrix(0.5, 0.1, 0.1);
      },
      [] {
        return TwoQubitWeylDecomposition::getCanonicalMatrix(0.5, 0.1, -0.1);
      });
}

TEST(DecompositionHelpersTest, MatrixUtilitySanity) {
  EXPECT_NEAR(std::abs(std::polar(1.0, 1.25)), 1.0, 1e-14);
  EXPECT_FALSE(isUnitaryMatrix(Matrix2x2::fromElements(2.0, 0.0, 0.0, 2.0)));
  EXPECT_TRUE(isUnitaryMatrix(Matrix2x2::identity()));
}

TEST(DecompositionHelpersTest, GateMatrixFactoriesMatchCanonicalForm) {
  for (const double theta : {0.0, 0.25, 1.0, 2.5, -1.3}) {
    EXPECT_TRUE(RXXOp::unitaryMatrix(theta).isApprox(
        TwoQubitWeylDecomposition::getCanonicalMatrix(-theta / 2.0, 0.0, 0.0),
        WEYL_TOLERANCE));
    EXPECT_TRUE(RYYOp::unitaryMatrix(theta).isApprox(
        TwoQubitWeylDecomposition::getCanonicalMatrix(0.0, -theta / 2.0, 0.0),
        WEYL_TOLERANCE));
    EXPECT_TRUE(RZZOp::unitaryMatrix(theta).isApprox(
        TwoQubitWeylDecomposition::getCanonicalMatrix(0.0, 0.0, -theta / 2.0),
        WEYL_TOLERANCE));
  }
}

TEST(DecompositionHelpersTest, CanonicalMatrixMatchesGateProduct) {
  for (const auto& [a, b, c] : {
           std::tuple{0.3, 0.2, 0.1},
           {0.5, 0.5, 0.5},
           {0.5, 0.1, -0.1},
           {1.1, 0.2, 3.0},
           {-0.2, 0.3, 0.4},
       }) {
    const auto fromGates = RZZOp::unitaryMatrix(-2.0 * c) *
                           RYYOp::unitaryMatrix(-2.0 * b) *
                           RXXOp::unitaryMatrix(-2.0 * a);
    EXPECT_TRUE(TwoQubitWeylDecomposition::getCanonicalMatrix(a, b, c).isApprox(
        fromGates, WEYL_TOLERANCE));
  }
}

namespace {

class WeylDecompositionTest : public testing::TestWithParam<Matrix4x4 (*)()> {};

class BasisDecomposerTest : public testing::TestWithParam<
                                std::tuple<Matrix4x4 (*)(), Matrix4x4 (*)()>> {
protected:
  void SetUp() override {
    basisMatrix = std::get<0>(GetParam())();
    target = std::get<1>(GetParam())();
    targetDecomposition = TwoQubitWeylDecomposition::create(target, 1.0);
    ASSERT_TRUE(targetDecomposition.has_value());
  }

  Matrix4x4 target;
  Matrix4x4 basisMatrix;
  std::optional<TwoQubitWeylDecomposition> targetDecomposition;
};

} // namespace

TEST_P(WeylDecompositionTest, ReconstructsWithinRequestedFidelity) {
  const Matrix4x4 originalMatrix = GetParam()();
  for (const double fidelity : {1.0, WEYL_DEFAULT_FIDELITY}) {
    const auto decomposition =
        TwoQubitWeylDecomposition::create(originalMatrix, fidelity);
    ASSERT_TRUE(decomposition.has_value());
    EXPECT_TRUE(decomposition->unitaryMatrix().isApprox(originalMatrix,
                                                        WEYL_TOLERANCE));
  }
}

TEST(WeylDecompositionStandalone,
     CnotProducesValidWeylParametersAndUnitaryLocals) {
  const auto decomp =
      TwoQubitWeylDecomposition::create(TWO_QUBIT_CONTROLLED_X01, std::nullopt);
  ASSERT_TRUE(decomp.has_value());
  constexpr double piOver4 = 0.7853981633974483;
  for (const double angle : {decomp->a(), decomp->b(), decomp->c()}) {
    EXPECT_GE(angle, -1e-10);
    EXPECT_LE(angle, piOver4 + 1e-10);
  }
  EXPECT_TRUE(isUnitaryMatrix(decomp->k1l()));
  EXPECT_TRUE(isUnitaryMatrix(decomp->k2l()));
  EXPECT_TRUE(isUnitaryMatrix(decomp->k1r()));
  EXPECT_TRUE(isUnitaryMatrix(decomp->k2r()));
}

TEST(WeylDecompositionStandalone, SeededNumericalRetriesReconstructUnitary) {
  // These phases collide for the fixed first diagonalization coefficients.
  const auto theta = std::atan2(0.22317849046722027, 1.2602066112249388);
  const auto basis = Matrix4x4::fromElements(
                         1., std::complex(0., 1.), 0., 0., 0., 0.,
                         std::complex(0., 1.), 1., 0., 0., std::complex(0., 1.),
                         -1., 1., std::complex(0., -1.), 0., 0.) *
                     std::sqrt(0.5);
  const auto c = std::cos(0.37);
  const auto s = std::sin(0.37);
  const auto rotation = Matrix4x4::fromElements(c, s, 0., 0., -s, c, 0., 0., 0.,
                                                0., 1., 0., 0., 0., 0., 1.);
  const auto phases = Matrix4x4::fromDiagonal({
      std::polar(1., (theta + 0.4) / 2.),
      std::polar(1., (theta - 0.4) / 2.),
      std::polar(1., 0.8 / 2.),
      std::polar(1., (-2. * theta - 0.8) / 2.),
  });
  const auto unitary =
      basis * rotation * phases * rotation.transpose() * basis.adjoint();
  for (uint64_t seed : {uint64_t{0}, uint64_t{7}, (uint64_t{1} << 63U) + 7}) {
    const auto result =
        TwoQubitWeylDecomposition::create(unitary, std::nullopt, seed);
    ASSERT_TRUE(result);
    EXPECT_TRUE(result->unitaryMatrix().isApprox(unitary, 1e-10));
    const auto repeated =
        TwoQubitWeylDecomposition::create(unitary, std::nullopt, seed);
    ASSERT_TRUE(repeated);
    EXPECT_EQ(result->k1l().data, repeated->k1l().data);
    const auto canonical =
        TwoQubitWeylDecomposition::create(unitary, WEYL_DEFAULT_FIDELITY, seed);
    ASSERT_TRUE(canonical);
    for (auto gate :
         {CompilerTarget::GateKind::CZ, CompilerTarget::GateKind::SQRTISWAP}) {
      const auto native = decomposeUnitary2QWeyl(unitary, {.gate = gate}, seed);
      ASSERT_TRUE(native);
      EXPECT_EQ(countUnitary2QWeyl(canonical->coordinates(), {.gate = gate}),
                native->numBasisUses);
      const auto entangler =
          gate == CompilerTarget::GateKind::CZ
              ? TWO_QUBIT_CONTROLLED_Z
              : XXPlusYYOp::unitaryMatrix(-std::numbers::pi / 2., 0.);
      EXPECT_TRUE(decomposition::unitaryMatrix(*native, entangler)
                      .isApprox(unitary, 1e-10));
    }
  }
}

TEST(WeylDecompositionStandalone, Random) {
  std::mt19937 rng{1234567UL};
  for (int i = 0; i < 5000; ++i) {
    const Matrix4x4 originalMatrix = randomUnitary4x4(rng);
    const auto decomposition = TwoQubitWeylDecomposition::create(
        originalMatrix, std::optional<double>{WEYL_DEFAULT_FIDELITY});
    ASSERT_TRUE(decomposition.has_value());
    EXPECT_TRUE(decomposition->unitaryMatrix().isApprox(originalMatrix,
                                                        WEYL_TOLERANCE));
  }
}

TEST(WeylDecompositionStandalone, NearUnitaryNonconvergenceReturnsFailure) {
  auto target = Matrix4x4::identity();
  target(0, 3) = 4e-11;
  ASSERT_TRUE(isUnitaryMatrix(target, mlir::mqt::DENSE_UNITARY_TOLERANCE));

  EXPECT_FALSE(TwoQubitWeylDecomposition::create(target, std::nullopt));
  EXPECT_FALSE(
      TwoQubitWeylDecomposition::create(target, WEYL_DEFAULT_FIDELITY));
  EXPECT_FALSE(decomposeTwoQubitWithBasis(target, TWO_QUBIT_CONTROLLED_X01));
  for (const auto entangler : {
           CompilerTarget::Entangler{.gate = CompilerTarget::GateKind::CX},
           CompilerTarget::Entangler{
               .gate = CompilerTarget::GateKind::SQRTISWAP,
           },
           CompilerTarget::Entangler{
               .gate = CompilerTarget::GateKind::RZZ,
               .angles = CompilerTarget::AngleSupport::Unrestricted,
           },
       }) {
    EXPECT_FALSE(decomposeUnitary2QWeyl(target, entangler));
  }
}

TEST(WeylDecompositionStandalone,
     NearUnitaryReconstructionFailureReturnsFailure) {
  auto target = Matrix4x4::identity();
  target(0, 0) += 4e-11;
  ASSERT_TRUE(isUnitaryMatrix(target, mlir::mqt::DENSE_UNITARY_TOLERANCE));

  // Its real symmetric M2 can be diagonalized, but the normalized local
  // factors cannot reconstruct the input within the Weyl tolerance.
  EXPECT_FALSE(TwoQubitWeylDecomposition::create(target, std::nullopt));
  for (const auto entangler : {
           CompilerTarget::Entangler{.gate = CompilerTarget::GateKind::CX},
           CompilerTarget::Entangler{
               .gate = CompilerTarget::GateKind::SQRTISWAP,
           },
           CompilerTarget::Entangler{
               .gate = CompilerTarget::GateKind::RZZ,
               .angles = CompilerTarget::AngleSupport::Unrestricted,
           },
       }) {
    EXPECT_FALSE(decomposeUnitary2QWeyl(target, entangler));
  }
}

INSTANTIATE_TEST_SUITE_P(ProductTwoQubitMatrices, WeylDecompositionTest,
                         productMatrixCases());
INSTANTIATE_TEST_SUITE_P(TwoQubitMatrices, WeylDecompositionTest,
                         entangledMatrixCases());
INSTANTIATE_TEST_SUITE_P(SpecializedMatrices, WeylDecompositionTest,
                         specializedMatrixCases());

TEST_P(BasisDecomposerTest, ReconstructsWithinRequestedFidelity) {
  for (const double fidelity : {1.0, WEYL_DEFAULT_FIDELITY}) {
    const auto decomposer =
        TwoQubitBasisDecomposer::create(basisMatrix, fidelity);
    const auto decomposed =
        decomposer.twoQubitDecompose(*targetDecomposition, std::nullopt);
    ASSERT_TRUE(decomposed.has_value());
    EXPECT_TRUE(unitaryMatrix(*decomposed, basisMatrix)
                    .isApprox(target, WEYL_TOLERANCE));
  }
}

TEST(BasisDecomposerTest, Random) {
  std::mt19937 rng{123456UL};
  const mlir::SmallVector<Matrix4x4, 2> basisMatrices{
      TWO_QUBIT_CONTROLLED_X01,
      TWO_QUBIT_CONTROLLED_X10,
  };
  const std::array decomposers{
      TwoQubitBasisDecomposer::create(basisMatrices[0], 1.0),
      TwoQubitBasisDecomposer::create(basisMatrices[1], 1.0),
  };
  std::uniform_int_distribution<std::size_t> distBasisGate{0, 1};

  for (int i = 0; i < 2000; ++i) {
    const Matrix4x4 originalMatrix = randomUnitary4x4(rng);
    const auto targetDecomposition = TwoQubitWeylDecomposition::create(
        originalMatrix, std::optional<double>{1.0});
    ASSERT_TRUE(targetDecomposition.has_value());
    const auto basis = distBasisGate(rng);
    const auto decomposed = decomposers[basis].twoQubitDecompose(
        *targetDecomposition, std::nullopt);
    ASSERT_TRUE(decomposed.has_value());
    EXPECT_TRUE(unitaryMatrix(*decomposed, basisMatrices[basis])
                    .isApprox(originalMatrix, WEYL_TOLERANCE));
  }
}

TEST(BasisDecomposerNumBasisTest, PrefersZeroBasisUsesForIdentityTarget) {
  const Matrix4x4 basis = TWO_QUBIT_CONTROLLED_X01;
  const Matrix4x4 target = Matrix4x4::identity();
  for (double fidelity : {0.0, 1.0}) {
    const auto decomposer = TwoQubitBasisDecomposer::create(basis, fidelity);
    const auto decomposed = decomposer.decomposeTarget(target);
    ASSERT_TRUE(decomposed.has_value());
    EXPECT_EQ(decomposed->numBasisUses, 0);
    EXPECT_TRUE(
        unitaryMatrix(*decomposed, basis).isApprox(target, WEYL_TOLERANCE));
  }
}

TEST(BasisDecomposerTest, PreservesResolvableAnglesAtUnitFidelity) {
  constexpr double delta = 1e-8;
  const auto& basis = TWO_QUBIT_CONTROLLED_X01;
  const auto decomposer = TwoQubitBasisDecomposer::create(basis, 1.);
  for (const auto& [target, count] : {
           std::pair{RZZOp::unitaryMatrix(delta), 2U},
           std::pair{RZZOp::unitaryMatrix(std::numbers::pi / 2. - delta), 2U},
           std::pair{
               TwoQubitWeylDecomposition::getCanonicalMatrix(.4, .2, -delta),
               3U},
       }) {
    const auto exact = decomposer.decomposeTarget(target);
    ASSERT_TRUE(exact);
    EXPECT_EQ(exact->numBasisUses, count);
    EXPECT_TRUE(unitaryMatrix(*exact, basis).isApprox(target, WEYL_TOLERANCE));
  }
  const auto approximate = TwoQubitBasisDecomposer::create(basis, .99)
                               .decomposeTarget(RZZOp::unitaryMatrix(delta));
  ASSERT_TRUE(approximate);
  EXPECT_EQ(approximate->numBasisUses, 0U);
}

TEST(BasisDecomposerTest, CachedDecomposerMatchesOneShotAcrossTargets) {
  const Matrix4x4 basis = TWO_QUBIT_CONTROLLED_X01;
  const auto cachedDecomposer = TwoQubitBasisDecomposer::create(basis, 1.0);
  const mlir::SmallVector<Matrix4x4, 3> targets{
      Matrix4x4::identity(),
      TWO_QUBIT_CONTROLLED_X01,
      Matrix4x4::kron(RXOp::unitaryMatrix(0.2), RYOp::unitaryMatrix(0.3)) *
          TwoQubitWeylDecomposition::getCanonicalMatrix(0.1, 0.2, 0.3) *
          Matrix4x4::kron(RZOp::unitaryMatrix(0.1), Matrix2x2::identity()),
  };
  for (const Matrix4x4& target : targets) {
    const auto oneShot = decomposeTwoQubitWithBasis(target, basis);
    const auto cached = cachedDecomposer.decomposeTarget(target);
    ASSERT_TRUE(oneShot.has_value());
    ASSERT_TRUE(cached.has_value());
    EXPECT_TRUE(
        unitaryMatrix(*oneShot, basis).isApprox(target, WEYL_TOLERANCE));
    EXPECT_TRUE(unitaryMatrix(*cached, basis).isApprox(target, WEYL_TOLERANCE));
    EXPECT_EQ(cached->numBasisUses, oneShot->numBasisUses);
    EXPECT_EQ(cached->singleQubitFactors.size(),
              oneShot->singleQubitFactors.size());
  }
}

TEST(BasisDecomposerTest, SelectsSupportedCountsForNonSuperControlledBases) {
  for (const auto& [basis, fidelity] : {
           std::pair{RZZOp::unitaryMatrix(0.5), 0.97},
           std::pair{RZZOp::unitaryMatrix(std::numbers::pi / 2. - 1e-9), .99},
           std::pair{
               TwoQubitWeylDecomposition::getCanonicalMatrix(0.25, 0.24, 0.23),
               0.9},
       }) {
    for (const double basisFidelity : {0., fidelity, 1.}) {
      SCOPED_TRACE(basisFidelity);
      const auto decomposer =
          TwoQubitBasisDecomposer::create(basis, basisFidelity);
      const auto automatic = decomposer.decomposeTarget(basis);
      ASSERT_TRUE(automatic);
      const uint8_t expectedCount = basisFidelity == 0. ? 0 : 1;
      EXPECT_EQ(automatic->numBasisUses, expectedCount);
      const auto forced = decomposer.decomposeTarget(basis, expectedCount);
      ASSERT_TRUE(forced);
      const auto reconstructed = unitaryMatrix(*automatic, basis);
      EXPECT_TRUE(reconstructed.isApprox(unitaryMatrix(*forced, basis),
                                         WEYL_TOLERANCE));
      if (expectedCount == 1) {
        EXPECT_TRUE(reconstructed.isApprox(basis, WEYL_TOLERANCE));
      }
      for (const uint8_t count : {2, 3, 4}) {
        EXPECT_FALSE(decomposer.decomposeTarget(basis, count));
      }
    }
  }
}

TEST(BasisDecomposerForcedCountTest, ReconstructsWithEverySupportedCount) {
  const Matrix4x4 basis = TWO_QUBIT_CONTROLLED_X01;
  const auto decomposer = TwoQubitBasisDecomposer::create(basis, 1.0);
  for (const uint8_t count : {0, 1, 2, 3, 4}) {
    SCOPED_TRACE(count);
    const auto target = count == 0 ? Matrix4x4::identity() : basis;
    const auto weyl = TwoQubitWeylDecomposition::create(target, 1.0);
    ASSERT_TRUE(weyl);
    const auto decomposed = decomposer.twoQubitDecompose(*weyl, count);
    if (count == 4) {
      EXPECT_FALSE(decomposed);
      continue;
    }
    ASSERT_TRUE(decomposed);
    EXPECT_EQ(decomposed->numBasisUses, count);
    EXPECT_EQ(decomposed->singleQubitFactors.size(),
              singleQubitFactorCount(count));
    EXPECT_TRUE(
        unitaryMatrix(*decomposed, basis).isApprox(target, WEYL_TOLERANCE));
  }
}

TEST(WeylDecompositionStandalone, SwapNegativeCSpecializationReconstructs) {
  constexpr double piOver4 = std::numbers::pi / 4.0;
  const Matrix4x4 swapNegativeC =
      TwoQubitWeylDecomposition::getCanonicalMatrix(piOver4, piOver4, -piOver4);
  const auto decomposition =
      TwoQubitWeylDecomposition::create(swapNegativeC, 1.0);
  ASSERT_TRUE(decomposition.has_value());
  EXPECT_TRUE(
      decomposition->unitaryMatrix().isApprox(swapNegativeC, WEYL_TOLERANCE));
}

TEST(WeylDecompositionStandalone, ControlledSpecializationReconstructs) {
  const Matrix4x4 controlledLike =
      Matrix4x4::kron(RXOp::unitaryMatrix(0.3), RYOp::unitaryMatrix(0.4)) *
      TwoQubitWeylDecomposition::getCanonicalMatrix(0.6, 0.0, 0.0) *
      Matrix4x4::kron(Matrix2x2::identity(), RZOp::unitaryMatrix(0.2));
  const auto decomposition =
      TwoQubitWeylDecomposition::create(controlledLike, 1.0);
  ASSERT_TRUE(decomposition.has_value());
  EXPECT_TRUE(
      decomposition->unitaryMatrix().isApprox(controlledLike, WEYL_TOLERANCE));
}

INSTANTIATE_TEST_SUITE_P(ProductTwoQubitMatrices, BasisDecomposerTest,
                         testing::Combine(cxBasisCases(),
                                          productMatrixCases()));
INSTANTIATE_TEST_SUITE_P(TwoQubitMatrices, BasisDecomposerTest,
                         testing::Combine(cxBasisCases(),
                                          entangledMatrixCases()));

namespace {

struct Synthesized2QCircuit {
  OwningOpRef<ModuleOp> mlirModule;
  func::FuncOp func;
};

} // namespace

[[nodiscard]] static FailureOr<Matrix4x4>
computeTwoQubitUnitaryFromFunc(func::FuncOp funcOp) {
  auto dd = llvm::cantFail(dd::Package::create(2));
  auto u = buildFunctionality(funcOp, *dd);
  if (failed(u)) {
    return failure();
  }
  // `getMatrix` is DD/LSB-first; QCO is MSB-first — index `1 ↔ 2` swaps the
  // middle basis states (`|01⟩` ↔ `|10⟩`).
  const auto& m = llvm::cantFail(dd::getMatrix(*u, 2));
  const Matrix4x4 matrix = Matrix4x4::fromElements(
      m[0][0], m[0][2], m[0][1], m[0][3], m[2][0], m[2][2], m[2][1], m[2][3],
      m[1][0], m[1][2], m[1][1], m[1][3], m[3][0], m[3][2], m[3][1], m[3][3]);
  dd->decRef(*u);
  return matrix;
}

[[nodiscard]] static FailureOr<Synthesized2QCircuit>
synthesize2QMatrix(MLIRContext* ctx, const Matrix4x4& target,
                   const CompilerTarget::SynthesisBasis basis) {
  const auto decomposition = decomposeUnitary2QWeyl(target, *basis.entangler);
  if (!decomposition) {
    return failure();
  }
  OwningOpRef mlirModule = ModuleOp::create(UnknownLoc::get(ctx));
  OpBuilder builder(ctx);
  builder.setInsertionPointToStart(mlirModule->getBody());

  const auto qubitTy = QubitType::get(ctx);
  const auto funcTy =
      builder.getFunctionType({qubitTy, qubitTy}, {qubitTy, qubitTy});
  const Location loc = mlirModule->getLoc();
  auto func = func::FuncOp::create(builder, loc, "main", funcTy);
  auto* entry = func.addEntryBlock();

  builder.setInsertionPointToStart(entry);
  const auto synthesized =
      emitUnitary2QWeyl(builder, loc, entry->getArgument(0),
                        entry->getArgument(1), *decomposition, basis);
  emitGPhaseIfNeeded(builder, loc, synthesized.globalPhase);
  func::ReturnOp::create(builder, loc,
                         ValueRange{synthesized.qubit0, synthesized.qubit1});
  return Synthesized2QCircuit{
      .mlirModule = std::move(mlirModule),
      .func = func,
  };
}

static void
expectSynthesized2QMatrix(MLIRContext* ctx, const Matrix4x4& target,
                          const CompilerTarget::SynthesisBasis basis) {
  const auto circuit = synthesize2QMatrix(ctx, target, basis);
  ASSERT_TRUE(succeeded(circuit));
  ASSERT_TRUE(succeeded(verify(*circuit->mlirModule)));
  const auto actual = computeTwoQubitUnitaryFromFunc(circuit->func);
  ASSERT_TRUE(succeeded(actual));
  EXPECT_TRUE(actual->isApprox(target, WEYL_TOLERANCE));
}

namespace {

struct MlirTestContext {
  std::unique_ptr<MLIRContext> context;

  void setUp() {
    DialectRegistry registry;
    registry.insert<QCODialect, arith::ArithDialect, func::FuncDialect>();
    context = std::make_unique<MLIRContext>();
    context->appendDialectRegistry(registry);
    context->loadAllAvailableDialects();
  }

  [[nodiscard]] MLIRContext* ctx() const { return context.get(); }
};

struct WeylSynthesisCase {
  const char* name;
  CompilerTarget::SynthesisBasis basis;
  Matrix4x4 (*target)();
};

class WeylSynthesisTest : public testing::TestWithParam<WeylSynthesisCase> {
protected:
  MlirTestContext mlir;

  void SetUp() override { mlir.setUp(); }
};

class WeylSynthesisMlirTest : public testing::Test {
protected:
  MlirTestContext mlir;

  void SetUp() override { mlir.setUp(); }
};

} // namespace

TEST_P(WeylSynthesisTest, PreservesTargetUnitary) {
  expectSynthesized2QMatrix(mlir.ctx(), GetParam().target(), GetParam().basis);
}

INSTANTIATE_TEST_SUITE_P(
    TargetBases, WeylSynthesisTest,
    testing::Values(
        WeylSynthesisCase{
            "CxGeneric",
            {CompilerTarget::SingleQubitBasis::U,
             CompilerTarget::Entangler{.gate = CompilerTarget::GateKind::CX}},
            [] { return TWO_QUBIT_CONTROLLED_X01; }},
        WeylSynthesisCase{
            "ProductGeneric",
            {CompilerTarget::SingleQubitBasis::U,
             CompilerTarget::Entangler{.gate = CompilerTarget::GateKind::CX}},
            [] {
              return Matrix4x4::kron(RZOp::unitaryMatrix(1.0),
                                     RYOp::unitaryMatrix(0.3));
            }},
        WeylSynthesisCase{
            "IbmBasic",
            {CompilerTarget::SingleQubitBasis::ZSXX,
             CompilerTarget::Entangler{.gate = CompilerTarget::GateKind::CX}},
            [] {
              return Matrix4x4::kron(HOp::getUnitaryMatrix(),
                                     Matrix2x2::identity()) *
                     TWO_QUBIT_CONTROLLED_X01 *
                     Matrix4x4::kron(RZOp::unitaryMatrix(0.2),
                                     RYOp::unitaryMatrix(0.1));
            }},
        WeylSynthesisCase{
            "RxxGeneric",
            {CompilerTarget::SingleQubitBasis::U,
             CompilerTarget::Entangler{.gate = CompilerTarget::GateKind::RXX}},
            [] { return RXXOp::unitaryMatrix(std::numbers::pi / 2.0); }},
        WeylSynthesisCase{
            "RyyGeneric",
            {CompilerTarget::SingleQubitBasis::U,
             CompilerTarget::Entangler{.gate = CompilerTarget::GateKind::RYY}},
            [] { return RYYOp::unitaryMatrix(std::numbers::pi / 2.0); }},
        WeylSynthesisCase{
            "RzxGeneric",
            {CompilerTarget::SingleQubitBasis::U,
             CompilerTarget::Entangler{.gate = CompilerTarget::GateKind::RZX}},
            [] { return RZXOp::unitaryMatrix(std::numbers::pi / 2.0); }},
        WeylSynthesisCase{
            "RzzGeneric",
            {CompilerTarget::SingleQubitBasis::U,
             CompilerTarget::Entangler{.gate = CompilerTarget::GateKind::RZZ}},
            [] { return RZZOp::unitaryMatrix(std::numbers::pi / 2.0); }},
        WeylSynthesisCase{"IswapGeneric",
                          {CompilerTarget::SingleQubitBasis::U,
                           CompilerTarget::Entangler{
                               .gate = CompilerTarget::GateKind::ISWAP}},
                          [] { return iSWAPOp::getUnitaryMatrix(); }},
        WeylSynthesisCase{
            "CzGeneric",
            {CompilerTarget::SingleQubitBasis::U,
             CompilerTarget::Entangler{.gate = CompilerTarget::GateKind::CZ}},
            [] { return TWO_QUBIT_CONTROLLED_Z; }},
        WeylSynthesisCase{
            "EcrGeneric",
            {CompilerTarget::SingleQubitBasis::U,
             CompilerTarget::Entangler{.gate = CompilerTarget::GateKind::ECR}},
            [] { return ECROp::getUnitaryMatrix(); }}),
    [](const testing::TestParamInfo<WeylSynthesisCase>& info) {
      return info.param.name;
    });

TEST(WeylSynthesisTest, CountsMatchNativeDecomposition) {
  for (const auto entangler : {
           CompilerTarget::GateKind::RXX,
           CompilerTarget::GateKind::RYY,
           CompilerTarget::GateKind::RZX,
           CompilerTarget::GateKind::RZZ,
           CompilerTarget::GateKind::ISWAP,
           CompilerTarget::GateKind::CZ,
           CompilerTarget::GateKind::CX,
           CompilerTarget::GateKind::ECR,
           CompilerTarget::GateKind::SQRTISWAP,
       }) {
    for (uint8_t coordinates = 0; coordinates <= 3; ++coordinates) {
      const auto target = TwoQubitWeylDecomposition::getCanonicalMatrix(
          coordinates >= 1 ? .6 : 0., coordinates >= 2 ? .4 : 0.,
          coordinates >= 3 ? .3 : 0.);
      const auto kak =
          TwoQubitWeylDecomposition::create(target, WEYL_DEFAULT_FIDELITY);
      ASSERT_TRUE(kak);
      const auto native = decomposeUnitary2QWeyl(target, {.gate = entangler});
      ASSERT_TRUE(native);
      EXPECT_EQ(countUnitary2QWeyl(kak->coordinates(), {.gate = entangler}),
                native->numBasisUses);
      if (coordinates == 0) {
        EXPECT_EQ(native->numBasisUses, 0U);
      }
      if (entangler == CompilerTarget::GateKind::RZZ) {
        for (const auto angles : {
                 CompilerTarget::AngleSupport::Unrestricted,
                 CompilerTarget::AngleSupport::ZeroToHalfPi,
             }) {
          const CompilerTarget::Entangler basis{
              .gate = entangler,
              .angles = angles,
          };
          const auto rotations = decomposeUnitary2QWeyl(target, basis);
          ASSERT_TRUE(rotations);
          EXPECT_EQ(rotations->numBasisUses, coordinates);
          EXPECT_EQ(countUnitary2QWeyl(kak->coordinates(), basis),
                    rotations->numBasisUses);
        }
      }
    }
  }
}

TEST_F(WeylSynthesisMlirTest, ReconstructionRejectsUnhandledOps) {
  OpBuilder builder(mlir.ctx());
  const Location loc = UnknownLoc::get(mlir.ctx());
  const auto qubitTy = QubitType::get(mlir.ctx());
  const auto funcTy =
      builder.getFunctionType({qubitTy, qubitTy}, {qubitTy, qubitTy});
  auto func = func::FuncOp::create(builder, loc, "main", funcTy);
  auto* entry = func.addEntryBlock();
  builder.setInsertionPointToStart(entry);
  Value q0 = entry->getArgument(0);
  Value q1 = entry->getArgument(1);
  auto meas = MeasureOp::create(builder, loc, q0);
  func::ReturnOp::create(builder, loc, ValueRange{meas.getQubitOut(), q1});
  EXPECT_TRUE(failed(computeTwoQubitUnitaryFromFunc(func)));
}

static Matrix4x4
reconstructSqrtISwap(const TwoQubitNativeDecomposition& result) {
  const double s = std::numbers::sqrt2 / 2.;
  const auto gate =
      Matrix4x4::fromElements(1., 0., 0., 0.,                 // row 0
                              0., s, qco::Complex(0., s), 0., // row 1
                              0., qco::Complex(0., s), s, 0., // row 2
                              0., 0., 0., 1.);                // row 3
  return unitaryMatrix(result, gate);
}

TEST(SqrtISwap, ChamberGridWithLocalFactorsAndPhase) {
  constexpr int steps = 12;
  const auto left =
      Matrix4x4::kron(RXOp::unitaryMatrix(.71), RYOp::unitaryMatrix(-1.3));
  const auto right =
      Matrix4x4::kron(RZOp::unitaryMatrix(2.11), RXOp::unitaryMatrix(.37));
  for (int a = 0; a <= steps; ++a) {
    for (int b = 0; b <= a; ++b) {
      for (int c = -b; c <= b; ++c) {
        const auto step = std::numbers::pi / (4. * steps);
        const auto target = std::polar(1., .42) * left *
                            TwoQubitWeylDecomposition::getCanonicalMatrix(
                                a * step, b * step, c * step) *
                            right;
        const auto result = decomposeUnitary2QWeyl(
            target, {.gate = CompilerTarget::GateKind::SQRTISWAP},
            static_cast<uint64_t>(a));
        SCOPED_TRACE(::testing::Message() << a << "," << b << "," << c);
        ASSERT_TRUE(result.has_value());
        const auto canonical = TwoQubitWeylDecomposition::create(
            target, WEYL_DEFAULT_FIDELITY, static_cast<uint64_t>(a));
        ASSERT_TRUE(canonical);
        const int expected = a == 0                                         ? 0
                             : (a == steps / 2 && b == steps / 2 && c == 0) ? 1
                             : a >= b + std::abs(c)                         ? 2
                                                                            : 3;
        EXPECT_EQ(result->numBasisUses, expected);
        EXPECT_EQ(
            countUnitary2QWeyl(canonical->coordinates(),
                               {.gate = CompilerTarget::GateKind::SQRTISWAP}),
            expected);
        EXPECT_TRUE(reconstructSqrtISwap(*result).isApprox(target, 1e-8));
      }
    }
  }
}

TEST(SqrtISwap, NearChamberBoundaries) {
  for (double epsilon : {1e-4, 1e-6, 1e-8, 1e-10}) {
    const auto p = std::numbers::pi / 4.;
    for (const auto& coordinates : {
             std::array{epsilon, 0., 0.},
             std::array{epsilon, epsilon / 3., epsilon / 5.},
             std::array{epsilon, epsilon, epsilon},
             std::array{p - epsilon, 0., 0.},
             std::array{p, epsilon, epsilon},
             std::array{p - epsilon, .2, -.1},
             std::array{.3, .2, .1 - epsilon},
             std::array{.3, .2, .1 + epsilon},
             std::array{p, p, p - epsilon},
         }) {
      const auto target = TwoQubitWeylDecomposition::getCanonicalMatrix(
          coordinates[0], coordinates[1], coordinates[2]);
      const auto result = decomposeUnitary2QWeyl(
          target, {.gate = CompilerTarget::GateKind::SQRTISWAP});
      SCOPED_TRACE(::testing::Message()
                   << coordinates[0] << "," << coordinates[1] << ","
                   << coordinates[2] << " eps=" << epsilon);
      ASSERT_TRUE(result.has_value());
      const auto canonical =
          TwoQubitWeylDecomposition::create(target, WEYL_DEFAULT_FIDELITY);
      ASSERT_TRUE(canonical);
      EXPECT_EQ(
          countUnitary2QWeyl(canonical->coordinates(),
                             {.gate = CompilerTarget::GateKind::SQRTISWAP}),
          result->numBasisUses);
      const auto overlap =
          (target.adjoint() * reconstructSqrtISwap(*result)).trace();
      EXPECT_GE(traceToFidelity(overlap), WEYL_DEFAULT_FIDELITY - 2e-15);
      EXPECT_NEAR(std::arg(overlap), 0., 1e-12);
      if (traceToFidelity(target.trace()) >= WEYL_DEFAULT_FIDELITY) {
        EXPECT_EQ(result->numBasisUses, 0U);
      }
    }
  }
}

TEST(SqrtISwap, RandomInteractionsAndLocalFactors) {
  std::mt19937 generator(42);
  std::uniform_real_distribution<double> sample(0., 1.);
  for (int i = 0; i < 1000; ++i) {
    std::array coordinates{
        sample(generator),
        sample(generator),
        sample(generator),
    };
    std::ranges::sort(coordinates, std::greater<>());
    for (auto& coefficient : coordinates) {
      coefficient *= std::numbers::pi / 4.;
    }
    if (i % 2 == 0) {
      coordinates[2] = -coordinates[2];
    }
    const auto left =
        Matrix4x4::kron(RXOp::unitaryMatrix(6. * sample(generator)),
                        RYOp::unitaryMatrix(6. * sample(generator)));
    const auto right =
        Matrix4x4::kron(RZOp::unitaryMatrix(6. * sample(generator)),
                        RXOp::unitaryMatrix(6. * sample(generator)));
    const auto target = std::polar(1., 6. * sample(generator)) * left *
                        TwoQubitWeylDecomposition::getCanonicalMatrix(
                            coordinates[0], coordinates[1], coordinates[2]) *
                        right;
    const auto result = decomposeUnitary2QWeyl(
        target, {.gate = CompilerTarget::GateKind::SQRTISWAP});
    SCOPED_TRACE(i);
    ASSERT_TRUE(result.has_value());
    const auto canonical =
        TwoQubitWeylDecomposition::create(target, WEYL_DEFAULT_FIDELITY);
    ASSERT_TRUE(canonical);
    EXPECT_EQ(result->numBasisUses,
              coordinates[0] >= coordinates[1] + std::abs(coordinates[2]) ? 2
                                                                          : 3);
    EXPECT_EQ(countUnitary2QWeyl(canonical->coordinates(),
                                 {.gate = CompilerTarget::GateKind::SQRTISWAP}),
              result->numBasisUses);
    EXPECT_TRUE(reconstructSqrtISwap(*result).isApprox(target, 1e-9));
  }
}
