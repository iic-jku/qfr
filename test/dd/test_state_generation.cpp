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
#include "dd/StateGeneration.hpp"

#include "support/TestSupport.hpp"

#include "gtest/gtest.h"

#include <complex>
#include <cstddef>
#include <limits>
#include <memory>
#include <numbers>
#include <system_error>
#include <vector>

using mqt::test::errorCode;
using mqt::test::value;

using namespace dd;

namespace {
/// Compare the elements of @p a and @p b with precision @p delta.
void expectStateVectorNear(const CVec& a, const CVec& b, double delta = 1e-6) {
  ASSERT_EQ(a.size(), b.size());
  for (std::size_t i = 0; i < b.size(); ++i) {
    EXPECT_NEAR(a[i].real(), b[i].real(), delta);
    EXPECT_NEAR(a[i].imag(), b[i].imag(), delta);
  }
}
}; // namespace

//-----------------------------------------------------------------------------
//                      \n make VectorDDs \n
//-----------------------------------------------------------------------------

TEST(StateGenerationTest, MakeZero) {

  // Test: Produce valid zero state.
  // Expect: Properly increase and decrease the ref counts.

  constexpr std::size_t nq = 6;
  constexpr std::size_t len = 1ULL << nq;

  CVec vec(len);
  vec[0] = {1., 0};

  auto dd = value(Package::create(nq));
  auto const zero = value(makeZeroState(nq, *dd));

  EXPECT_EQ(value(dd::getVector(zero)), vec);

  dd->decRef(zero);
  dd->garbageCollect(true);

  EXPECT_EQ(dd->vUniqueTable.getNumEntries(), 0);
}

TEST(StateGenerationTest, MakeBasis) {

  // Test: Produce valid basis state.
  // Expect: |1011⟩ = [0 0 0 0 0 0 0 0 0 0 0 0 0 1 0 0]^T
  // Expect: Properly increase and decrease the ref counts.

  constexpr std::size_t nq = 4;
  constexpr std::size_t len = 1ULL << nq;

  const std::vector<bool> state{true, false, true, true};

  CVec vec(len);
  vec[13] = {1., 0};

  auto dd = value(Package::create(nq));
  auto const basis = value(makeBasisState(nq, state, *dd));

  EXPECT_EQ(value(dd::getVector(basis)), vec);

  dd->decRef(basis);
  dd->garbageCollect(true);

  EXPECT_EQ(dd->vUniqueTable.getNumEntries(), 0);
}

TEST(StateGenerationTest, MakeBasisDifficult) {

  // Test: Produce valid basis state.
  // Expect: |+⟩|-⟩|R⟩|L⟩ = (1/4)[1 1 -1 -1 i i -i -i -i -i i i 1 1 -1 -1]^T
  // Expect: Properly increase and decrease the ref counts.

  constexpr std::size_t nq = 4;

  const std::vector<BasisStates> state{
      BasisStates::plus,
      BasisStates::minus,
      BasisStates::right,
      BasisStates::left,
  };

  const CVec vec{
      {.25, 0},  {.25, 0},  {-.25, 0}, {-.25, 0}, {0, .25}, {0, .25},
      {0, -.25}, {0, -.25}, {0, -.25}, {0, -.25}, {0, .25}, {0, .25},
      {.25, 0},  {.25, 0},  {-.25, 0}, {-.25, 0},
  };

  auto dd = value(Package::create(nq));
  auto const basis = value(makeBasisState(nq, state, *dd));

  expectStateVectorNear(value(dd::getVector(basis)), vec);

  dd->decRef(basis);
  dd->garbageCollect(true);

  EXPECT_EQ(dd->vUniqueTable.getNumEntries(), 0);
}

TEST(StateGenerationTest, MakeGHZ) {

  // Test: Produce valid GHZ state.
  // Expect: 1/sqrt(2)(|0000⟩ + |1111⟩)
  // Expect: Properly increase and decrease the ref counts.

  constexpr std::size_t nq = 4;
  constexpr std::size_t len = 1ULL << nq;

  CVec vec(len);
  vec[0] = {SQRT2_2, 0};
  vec[len - 1] = {SQRT2_2, 0};

  auto dd = value(Package::create(nq));
  auto const ghz = value(makeGHZState(nq, *dd));

  expectStateVectorNear(value(dd::getVector(ghz)), vec);

  dd->decRef(ghz);
  dd->garbageCollect(true);

  EXPECT_EQ(dd->vUniqueTable.getNumEntries(), 0);
}

TEST(StateGenerationTest, MakeGHZZeroQubits) {

  // Test: Produce valid GHZ state for zero qubits.
  // Expect: vEdge::one()

  constexpr std::size_t nq = 1;

  auto dd = value(Package::create(nq));
  auto const ghz = value(makeGHZState(0, *dd));

  EXPECT_EQ(ghz, vEdge::one());
}

TEST(StateGenerationTest, MakeW) {

  // Test: Produce valid W state.
  // Expect: 1/sqrt(3)(|001⟩ + |010⟩ + |100⟩)
  // Expect: Properly increase and decrease the ref counts.

  constexpr std::size_t nq = 3;

  const CVec vec{
      0,
      std::numbers::inv_sqrt3,
      std::numbers::inv_sqrt3,
      0,
      std::numbers::inv_sqrt3,
      0,
      0,
      0,
  };

  auto dd = value(Package::create(nq));
  auto const w = value(makeWState(nq, *dd));

  expectStateVectorNear(value(dd::getVector(w)), vec);

  dd->decRef(w);
  dd->garbageCollect(true);

  EXPECT_EQ(dd->vUniqueTable.getNumEntries(), 0);
}

TEST(StateGenerationTest, MakeWZeroQubits) {

  // Test: Produce valid W state for zero qubits.
  // Expect: vEdge::one()

  constexpr std::size_t nq = 1;

  auto dd = value(Package::create(nq));
  auto const w = value(makeWState(0, *dd));

  EXPECT_EQ(w, vEdge::one());
}

TEST(StateGenerationTest, FromVectorScalar) {
  constexpr std::size_t nq = 1;
  constexpr std::complex<double> alpha{92., 2.};

  auto dd = value(Package::create(nq));
  EXPECT_TRUE(value(makeStateFromVector({}, *dd)).isOneTerminal());
  auto const psi = value(makeStateFromVector({alpha}, *dd));

  EXPECT_TRUE(psi.isTerminal());
  ASSERT_TRUE(dd->getRootSet<vNode>().contains(psi));
  dd->garbageCollect(true);
  EXPECT_TRUE(psi.w.approximatelyEquals(dd->cn.lookup(alpha)));
  EXPECT_NO_THROW(dd->decRef(psi));
  EXPECT_TRUE(dd->getRootSet<vNode>().empty());
}

TEST(StateGenerationTest, FromVector) {
  constexpr std::size_t nq = 4;

  const CVec vec{
      {.25, 0},  {.25, 0},  {-.25, 0}, {-.25, 0}, {0, .25}, {0, .25},
      {0, -.25}, {0, -.25}, {0, -.25}, {0, -.25}, {0, .25}, {0, .25},
      {.25, 0},  {.25, 0},  {-.25, 0}, {-.25, 0},
  };

  auto dd = value(Package::create(nq));
  const auto psi = value(makeStateFromVector(vec, *dd));
  dd->garbageCollect(true);
  expectStateVectorNear(value(getVector(psi)), vec, 1e-12);

  dd->decRef(psi);
  dd->garbageCollect(true);

  EXPECT_EQ(dd->vUniqueTable.getNumEntries(), 0);
}

TEST(StateGenerationTest, MakeZeroInvalidArguments) {

  // Test: Misconfigured package (# of qubits).

  constexpr std::size_t nq = 2;

  auto dd = value(Package::create(nq));
  EXPECT_EQ(errorCode([&] { return makeZeroState(nq + 1, *dd); }),
            std::errc::invalid_argument);
}

TEST(StateGenerationTest, MakeBasisInvalidArguments) {

  // Test: Misconfigured package (# of qubits).
  // Test: Invalid size for `state` vector.

  constexpr std::size_t nq = 2;

  auto dd = value(Package::create(nq));
  const std::vector<BasisStates> state{BasisStates::one};

  EXPECT_EQ(errorCode([&] { return makeBasisState(nq + 1, state, *dd); }),
            std::errc::invalid_argument);
  EXPECT_EQ(errorCode([&] { return makeBasisState(nq, state, *dd); }),
            std::errc::invalid_argument);
}

TEST(StateGenerationTest, MakeGHZInvalidArguments) {

  // Test: Misconfigured package (# of qubits).

  constexpr std::size_t nq = 2;

  auto dd = value(Package::create(nq));
  EXPECT_EQ(errorCode([&] { return makeGHZState(nq + 1, *dd); }),
            std::errc::invalid_argument);
}

TEST(StateGenerationTest, MakeWInvalidArguments) {

  // Test: Misconfigured package (# of qubits).

  constexpr std::size_t nq = 2;

  auto dd = value(Package::create(nq));
  EXPECT_EQ(errorCode([&] { return makeWState(nq + 1, *dd); }),
            std::errc::invalid_argument);
}

TEST(StateGenerationTest, FromVectorInvalidArguments) {

  // Test: Misconfigured package (# of qubits).
  // Test: Invalid length of state vector.

  constexpr std::size_t nq = 2;

  auto dd = value(Package::create(nq));
  EXPECT_EQ(errorCode([&] { return makeStateFromVector(CVec(5), *dd); }),
            std::errc::invalid_argument);
  EXPECT_EQ(errorCode([&] { return makeStateFromVector(CVec(3), *dd); }),
            std::errc::invalid_argument);
}

TEST(StateGenerationTest, VectorConstructionChecksCapacity) {
  auto emptyOwner = value(Package::create(0));
  auto& empty = *emptyOwner;
  EXPECT_EQ(errorCode([&] { return makeStateFromVector(CVec(2), empty); }),
            std::errc::invalid_argument);
  auto oneQubitOwner = value(Package::create(1));
  auto& oneQubit = *oneQubitOwner;
  EXPECT_EQ(errorCode([&] { return makeStateFromVector(CVec(4), oneQubit); }),
            std::errc::invalid_argument);
  EXPECT_EQ(errorCode([&] { return makeStateFromVector(CVec(8), oneQubit); }),
            std::errc::invalid_argument);
  bool read = false;
  const auto entry = [&read](size_t) {
    read = true;
    return std::complex<fp>{};
  };
  EXPECT_EQ(errorCode([&] { return makeStateFromVector(4, entry, oneQubit); }),
            std::errc::invalid_argument);
  EXPECT_FALSE(read);
  const auto state =
      value(makeStateFromVector(CVec{{0.5, 0.25}, {-0.5, 0.75}}, oneQubit));
  expectStateVectorNear(value(dd::getVector(state)),
                        {{0.5, 0.25}, {-0.5, 0.75}});
  EXPECT_NO_THROW(oneQubit.decRef(state));
}

TEST(StateGenerationTest, StateIntervalsRejectOverflow) {
  auto packageOwner = value(Package::create(2));
  auto& package = *packageOwner;
  const auto maximum = std::numeric_limits<size_t>::max();
  EXPECT_EQ(errorCode([&] { return makeZeroState(maximum, package); }),
            std::errc::invalid_argument);
  EXPECT_EQ(errorCode([&] { return makeZeroState(1, package, maximum); }),
            std::errc::invalid_argument);
  EXPECT_EQ(errorCode([&] {
              return makeBasisState(1, std::vector<bool>{false}, package,
                                    maximum);
            }),
            std::errc::invalid_argument);
  EXPECT_EQ(errorCode([&] {
              return makeBasisState(2, std::vector<BasisStates>(2), package,
                                    maximum);
            }),
            std::errc::invalid_argument);
  EXPECT_EQ(errorCode([&] {
              return makeBasisState(2, std::vector<BasisStates>(2), package, 1);
            }),
            std::errc::invalid_argument);
  const auto state =
      value(makeBasisState(1, std::vector<bool>{true}, package, 1));
  ASSERT_FALSE(state.isTerminal());
  EXPECT_EQ(state.p->v, 1);
  EXPECT_TRUE(state.p->e[0].isZeroTerminal());
  EXPECT_TRUE(state.p->e[1].isOneTerminal());
  EXPECT_NO_THROW(package.decRef(state));
}

TEST(StateGenerationTest, BasisConstructionUsesRequestedPrefix) {
  auto packageOwner = value(Package::create(4));
  auto& package = *packageOwner;
  const std::vector<bool> bits{true, false, true, true, false};
  const std::vector<BasisStates> basis{
      BasisStates::one, BasisStates::zero, BasisStates::one,
      BasisStates::one, BasisStates::zero,
  };
  for (const size_t width : {0U, 1U, 4U}) {
    const auto binary = value(makeBasisState(width, bits, package));
    const auto product = value(makeBasisState(width, basis, package));
    const auto zero = value(makeZeroState(width, package));
    EXPECT_EQ(binary, product);
    EXPECT_EQ(value(dd::getValueByIndex(binary, 13U & ((1U << width) - 1U))),
              1.);
    EXPECT_EQ(value(dd::getValueByIndex(zero, 0)), 1.);
    package.decRef(binary);
    package.decRef(product);
    package.decRef(zero);
  }
  EXPECT_EQ(errorCode([&] {
              return makeBasisState(2, std::vector<bool>{true}, package);
            }),
            std::errc::invalid_argument);
}
