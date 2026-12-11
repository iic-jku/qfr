/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "dd/CachedEdge.hpp"
#include "dd/Complex.hpp"
#include "dd/ComplexValue.hpp"
#include "dd/ComputeTable.hpp"
#include "dd/DDDefinitions.hpp"
#include "dd/DDpackageConfig.hpp"
#include "dd/Edge.hpp"
#include "dd/Export.hpp"
#include "dd/MemoryManager.hpp"
#include "dd/Node.hpp"
#include "dd/Package.hpp"
#include "dd/RealNumber.hpp"
#include "dd/StateGeneration.hpp"
#include "dd/UnaryComputeTable.hpp"
#include "dd/UniqueTable.hpp"
#include "dd/statistics/MemoryManagerStatistics.hpp"
#include "dd/statistics/PackageStatistics.hpp"

#include "support/TestSupport.hpp"

#include "gmock/gmock-matchers.h"
#include "gtest/gtest.h"

#include "llvm/Support/Error.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Process.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <limits>
#include <memory>
#include <numbers>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <system_error>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

using mqt::test::errorCode;
using mqt::test::errorMessage;
using mqt::test::ScopedEnvironmentVariable;
using mqt::test::TemporaryDirectory;
using mqt::test::value;

namespace dd {
namespace {
template <class Node>
void checkDotFile(const Edge<Node>& edge, const std::string& filename) {
  MQT_ASSERT_SUCCESS(
      exportToDot(edge, filename, true, true, false, false, false));
  auto input = llvm::MemoryBuffer::getFile(filename);
  ASSERT_TRUE(input);
  EXPECT_FALSE((*input)->getBuffer().empty());
  input->reset();
  std::filesystem::remove(filename);
}

template <class Node> void checkDotIds() {
  // Node IDs must distinguish addresses that differ by a multiple of 2 MiB.
  constexpr size_t distance = std::lcm(size_t{1} << 21U, sizeof(Node));
  std::vector<Node> spaced((distance / sizeof(Node)) + 1);
  std::array<Node, 2> adjacent{};
  const auto makeRoot = [](Node& low, Node& high) {
    low.v = 0;
    high.v = 1;
    low.e.fill(Edge<Node>::zero());
    high.e.fill(Edge<Node>::zero());
    low.e[0] = Edge<Node>::one();
    high.e[0] = {&low, Complex::one()};
    if constexpr (IsMatrix<Node>) {
      low.e[3] = Edge<Node>::one();
      high.e[3] = high.e[0];
    }
    return Edge<Node>{&high, Complex::one()};
  };
  const auto far = makeRoot(spaced.front(), spaced.back());
  const auto near = makeRoot(adjacent[0], adjacent[1]);
  for (const bool colored : {false, true}) {
    for (const bool classic : {false, true}) {
      for (const bool memory : {false, true}) {
        SCOPED_TRACE(::testing::Message() << colored << classic << memory);
        std::string firstStorage;
        llvm::raw_string_ostream first(firstStorage);
        toDot(far, first, colored, true, classic, memory);
        const auto dot = first.str();
        EXPECT_NE(dot.find("root->0["), std::string::npos);
        EXPECT_NE(dot.find("\n0["), std::string::npos);
        const auto child = dot.find("\n1[");
        ASSERT_NE(child, std::string::npos);
        EXPECT_EQ(dot.find("\n1[", child + 1), std::string::npos);
        EXPECT_NE(dot.find(memory ? "0:0:s->1[" : "0:0:sw->1["),
                  std::string::npos);
        if (!memory) {
          std::string secondStorage;
          llvm::raw_string_ostream second(secondStorage);

          toDot(near, second, colored, true, classic, memory);
          EXPECT_EQ(dot, second.str());
        }
      }
    }
  }
}

TEST(DDPackageTest, VectorDotIdsAreUniqueAndIndependentOfAddresses) {
  checkDotIds<vNode>();
}

TEST(DDPackageTest, MatrixDotIdsAreUniqueAndIndependentOfAddresses) {
  checkDotIds<mNode>();
}

#ifndef _WIN32
TEST(DDPackageTest, SvgExportUsesLiteralPathsAndReportsDotFailures) {
  const TemporaryDirectory temp;
  const ScopedEnvironmentVariable path("PATH", temp.path().string());
  const auto executable =
      temp.write("dot", "#!/bin/sh\nprintf 'native dot\\n' > \"$4\"\n");
  std::filesystem::permissions(executable, std::filesystem::perms::owner_exec,
                               std::filesystem::perm_options::add);
  const auto dotDirectory = temp.path() / "folder.with.dot";
  std::filesystem::create_directory(dotDirectory);
  const auto dotFile = dotDirectory / u8"測定 with spaces;literal.dot";
  auto svgFile = dotFile;
  svgFile.replace_extension(".svg");

  auto packageOwner = value(dd::Package::create(1));
  auto& package = *packageOwner;
  MQT_ASSERT_SUCCESS(
      exportToDot(value(makeZeroState(1, package)), dotFile.string()));
  auto svg = llvm::MemoryBuffer::getFile(svgFile.string());
  ASSERT_TRUE(svg);
  EXPECT_EQ((*svg)->getBuffer().trim(), "native dot");
  EXPECT_TRUE(std::filesystem::exists(dotFile));

  temp.write("dot", "#!/bin/sh\nexit 7\n");
  EXPECT_EQ(errorMessage([&] { return renderDotToSvg(dotFile.string()); }),
            "Graphviz dot exited with code 7");

  std::filesystem::remove(executable);
  EXPECT_EQ(errorCode([&] { return renderDotToSvg(dotFile.string()); }),
            std::errc::no_such_file_or_directory);
}
#endif

enum class Fixture : uint8_t { H, X, Z, S, T, Tdg, SWAP };

constexpr GateMatrix H_MAT{SQRT2_2, SQRT2_2, SQRT2_2, -SQRT2_2};
constexpr GateMatrix X_MAT{0, 1, 1, 0};
constexpr GateMatrix Z_MAT{1, 0, 0, -1};
constexpr GateMatrix S_MAT{1, 0, 0, {0, 1}};
constexpr GateMatrix T_MAT{1, 0, 0, {SQRT2_2, SQRT2_2}};
constexpr GateMatrix TDG_MAT{1, 0, 0, {SQRT2_2, -SQRT2_2}};
constexpr TwoQubitGateMatrix SWAP_MAT{
    {{1, 0, 0, 0}, {0, 0, 1, 0}, {0, 1, 0, 0}, {0, 0, 0, 1}},
};
constexpr ThreeQubitGateMatrix THREE_QUBIT_MAT = [] {
  ThreeQubitGateMatrix matrix{};
  for (size_t i = 0; i < THREE_QUBIT_GATE_DIM; ++i) {
    matrix[i][i] = 1;
  }
  return matrix;
}();
constexpr ThreeQubitGateMatrix CCX_MAT = [] {
  auto matrix = THREE_QUBIT_MAT;
  matrix[6][6] = 0;
  matrix[7][7] = 0;
  matrix[6][7] = 1;
  matrix[7][6] = 1;
  return matrix;
}();
constexpr GateMatrix ZERO_PROJECTOR{1, 0, 0, 0};
constexpr GateMatrix ONE_PROJECTOR{0, 0, 0, 1};

[[nodiscard]] constexpr GateMatrix singleQubitMatrix(const Fixture type) {
  switch (type) {
  case Fixture::H:
    return H_MAT;
  case Fixture::X:
    return X_MAT;
  case Fixture::Z:
    return Z_MAT;
  case Fixture::S:
    return S_MAT;
  case Fixture::T:
    return T_MAT;
  case Fixture::Tdg:
    return TDG_MAT;
  case Fixture::SWAP:
    break;
  }
  throw std::invalid_argument("Expected a single-qubit test matrix");
}

struct TestGate {
  Controls controls;
  Targets targets;
  Fixture type;

  TestGate(const Qubit target, const Fixture gate)
      : targets{target}, type(gate) {}
  TestGate(Targets gateTargets, const Fixture gate)
      : targets(std::move(gateTargets)), type(gate) {}
  TestGate(const Control control, const Qubit target, const Fixture gate)
      : controls{control}, targets{target}, type(gate) {}
  TestGate(Controls gateControls, const Qubit target, const Fixture gate)
      : controls(std::move(gateControls)), targets{target}, type(gate) {}
  TestGate(const Control control, Targets gateTargets, const Fixture gate)
      : controls{control}, targets(std::move(gateTargets)), type(gate) {}
  TestGate(Controls gateControls, Targets gateTargets, const Fixture gate)
      : controls(std::move(gateControls)), targets(std::move(gateTargets)),
        type(gate) {}
  TestGate(Controls gateControls, const Qubit target0, const Qubit target1,
           const Fixture gate)
      : controls(std::move(gateControls)), targets{target0, target1},
        type(gate) {}
};

MatrixDD getDD(const TestGate& gate, Package& package) {
  if (gate.type == Fixture::SWAP) {
    return value(package.makeTwoQubitGateDD(
        SWAP_MAT, gate.controls, gate.targets.at(0), gate.targets.at(1)));
  }
  return value(package.makeGateDD(singleQubitMatrix(gate.type), gate.controls,
                                  gate.targets.at(0)));
}
} // namespace
TEST(DDPackageTest, TrivialTest) {
  auto dd = value(Package::create(2));
  EXPECT_EQ(dd->qubits(), 2);

  auto const xGate = getDD(TestGate(0, Fixture::X), *dd);
  auto const hGate = getDD(TestGate(0, Fixture::H), *dd);

  ASSERT_EQ(value(hGate.getValueByPath(1, "0")), SQRT2_2);

  auto const zeroState = value(makeZeroState(1, *dd));
  auto const hState = dd->multiply(hGate, zeroState);
  auto const oneState = dd->multiply(xGate, zeroState);

  ASSERT_EQ(dd->fidelity(zeroState, oneState), 0.0);
  // repeat the same calculation — triggering compute table hit
  ASSERT_EQ(dd->fidelity(zeroState, oneState), 0.0);
  ASSERT_NEAR(dd->fidelity(zeroState, hState), 0.5, RealNumber::eps);
  ASSERT_NEAR(dd->fidelity(oneState, hState), 0.5, RealNumber::eps);
}

TEST(DDPackageTest, ComputeTableConfigurationAndClear) {
  using BinaryTable = ComputeTable<size_t, size_t, size_t>;
  using UnaryTable = UnaryComputeTable<size_t, size_t>;
  for (const size_t buckets : {0U, 3U}) {
    EXPECT_EQ(errorCode([&] { return BinaryTable::create(buckets); }),
              std::errc::invalid_argument);
    EXPECT_EQ(errorCode([&] { return UnaryTable::create(buckets); }),
              std::errc::invalid_argument);
  }
  for (const size_t buckets : {1U, 2U, 4U}) {
    auto binary = value(BinaryTable::create(buckets));
    auto unary = value(UnaryTable::create(buckets));
    EXPECT_EQ(binary.lookup(1, 2), nullptr);
    EXPECT_EQ(unary.lookup(1), nullptr);
    binary.clear();
    unary.clear();
    for (size_t value = 0; value < 2; ++value) {
      binary.insert(1, 2, value);
      unary.insert(1, value);
      ASSERT_NE(binary.lookup(1, 2), nullptr);
      EXPECT_EQ(*binary.lookup(1, 2), value);
      ASSERT_NE(unary.lookup(1), nullptr);
      EXPECT_EQ(*unary.lookup(1), value);
      binary.clear();
      unary.clear();
      EXPECT_EQ(binary.lookup(1, 2), nullptr);
      EXPECT_EQ(unary.lookup(1), nullptr);
      EXPECT_EQ(binary.getStats().numEntries, 0);
      EXPECT_EQ(unary.getStats().numEntries, 0);
    }
    binary.insert(1, 2, 7);
    EXPECT_EQ(errorCode([&] { return binary.resize(3); }),
              std::errc::invalid_argument);
    ASSERT_NE(binary.lookup(1, 2), nullptr);
    EXPECT_EQ(*binary.lookup(1, 2), 7);
    value(binary.resize(8));
    EXPECT_EQ(binary.getStats().numBuckets, 8);
    EXPECT_EQ(binary.getStats().numEntries, 0);
    EXPECT_EQ(binary.lookup(1, 2), nullptr);
    binary.insert(1, 2, 9);
    ASSERT_NE(binary.lookup(1, 2), nullptr);
    EXPECT_EQ(*binary.lookup(1, 2), 9);
  }
  EXPECT_TRUE(value(BinaryTable::create(4)).getTable().empty());
  EXPECT_TRUE(value(UnaryTable::create(4)).getTable().empty());
}

TEST(DDPackageTest, BellState) {
  auto dd = value(Package::create(2));

  auto const hGate = getDD(TestGate(1, Fixture::H), *dd);
  auto const cxGate = getDD(TestGate(Control{1}, 0, Fixture::X), *dd);
  auto const zeroState = value(makeZeroState(2, *dd));

  auto const bellState = dd->multiply(dd->multiply(cxGate, hGate), zeroState);
  MQT_ASSERT_SUCCESS(dd::printVector(bellState));

  // repeated calculation is practically for free
  auto const bellState2 = dd->multiply(dd->multiply(cxGate, hGate), zeroState);
  EXPECT_EQ(bellState, bellState2);

  ASSERT_EQ(value(bellState.getValueByPath(dd->qubits(), "00")), SQRT2_2);
  ASSERT_EQ(value(bellState.getValueByPath(dd->qubits(), "01")), 0.);
  ASSERT_EQ(value(bellState.getValueByPath(dd->qubits(), "10")), 0.);
  ASSERT_EQ(value(bellState.getValueByPath(dd->qubits(), "11")), SQRT2_2);

  ASSERT_EQ(value(dd::getValueByIndex(bellState, 0)), SQRT2_2);
  ASSERT_EQ(value(dd::getValueByIndex(bellState, 1)), 0.);
  ASSERT_EQ(value(dd::getValueByIndex(bellState, 2)), 0.);
  ASSERT_EQ(value(dd::getValueByIndex(bellState, 3)), SQRT2_2);

  auto const goalState = CVec{{SQRT2_2, 0.}, {0., 0.}, {0., 0.}, {SQRT2_2, 0.}};
  ASSERT_EQ(value(dd::getVector(bellState)), goalState);

  ASSERT_DOUBLE_EQ(dd->fidelity(zeroState, bellState), 0.5);

  checkDotFile(bellState, "bell_state.dot");
  exportEdgeWeights(bellState, llvm::outs());

  printStatistics(*dd);
}

TEST(DDPackageTest, QFTState) {
  // Create a package with 3 qubits
  auto dd = value(Package::create(3));

  // Simulate a QFT on 3 qubits
  auto const h0Gate = getDD(TestGate(0, Fixture::H), *dd);
  auto const s0Gate = getDD(TestGate(Control{1}, 0, Fixture::S), *dd);
  auto const t0Gate = getDD(TestGate(Control{2}, 0, Fixture::T), *dd);
  auto const h1Gate = getDD(TestGate(1, Fixture::H), *dd);
  auto const s1Gate = getDD(TestGate(Control{2}, 1, Fixture::S), *dd);
  auto const h2Gate = getDD(TestGate(2, Fixture::H), *dd);
  auto const swapGate = getDD(TestGate(Targets{0, 2}, Fixture::SWAP), *dd);

  auto qftOp = dd->multiply(s0Gate, h0Gate);
  qftOp = dd->multiply(t0Gate, qftOp);
  qftOp = dd->multiply(h1Gate, qftOp);
  qftOp = dd->multiply(s1Gate, qftOp);
  qftOp = dd->multiply(h2Gate, qftOp);

  qftOp = dd->multiply(swapGate, qftOp);
  auto const qftState = dd->multiply(qftOp, value(makeZeroState(3, *dd)));

  MQT_ASSERT_SUCCESS(dd::printVector(qftState));

  for (size_t qubit = 0; qubit < 7; ++qubit) {
    ASSERT_NEAR(value(dd::getValueByIndex(qftState, qubit)).real(),
                0.5 * SQRT2_2, RealNumber::eps);
    ASSERT_EQ(value(dd::getValueByIndex(qftState, qubit)).imag(), 0);
  }

  exportEdgeWeights(qftState, llvm::outs());

  printStatistics(*dd);
}

TEST(DDPackageTest, CorruptedBellState) {
  auto dd = value(Package::create(2));

  auto const hGate = getDD(TestGate(1, Fixture::H), *dd);
  auto const cxGate = getDD(TestGate(Control{1}, 0, Fixture::X), *dd);
  auto const zeroState = value(makeZeroState(2, *dd));

  auto bellState = dd->multiply(dd->multiply(cxGate, hGate), zeroState);

  bellState.w = dd->cn.lookup(0.5, 0);
  std::mt19937_64 mt; // NOLINT(cert-msc51-cpp)
  testing::internal::CaptureStderr();
  EXPECT_EQ(value(dd->measureAll(bellState, false, mt)).size(), 2);
  EXPECT_THAT(testing::internal::GetCapturedStderr(),
              testing::HasSubstr("numerical instability"));

  bellState.w = Complex::zero();

  EXPECT_EQ(errorCode([&] { return dd->measureAll(bellState, false, mt); }),
            std::errc::argument_out_of_domain);

  EXPECT_EQ(
      errorCode([&] { return dd->measureOneCollapsing(bellState, 0, mt); }),
      std::errc::argument_out_of_domain);
}

TEST(DDPackageTest, NegativeControl) {
  auto dd = value(Package::create(2));

  auto const xGate =
      getDD(TestGate(Control{1, Control::Type::Neg}, 0, Fixture::X), *dd);
  auto const zeroState = value(makeZeroState(2, *dd));
  auto const state01 = dd->multiply(xGate, zeroState);
  EXPECT_EQ(value(dd::getValueByIndex(state01, 0b01)).real(), 1.);
}

TEST(DDPackageTest, IdentityTrace) {
  auto dd = value(Package::create(4));
  auto const fullTrace = value(dd->trace(Package::makeIdent(), 4));

  ASSERT_EQ(fullTrace.r, 1.);
}

TEST(DDPackageTest, CNotKronTrace) {
  auto dd = value(Package::create(4));
  auto const cxGate = getDD(TestGate(Control{1}, 0, Fixture::X), *dd);
  auto const cxGateKron = value(dd->kronecker(cxGate, cxGate, 2));
  auto const fullTrace = value(dd->trace(cxGateKron, 4));
  ASSERT_EQ(fullTrace, 0.25);
}

TEST(DDPackageTest, PartialIdentityTrace) {
  auto dd = value(Package::create(2));
  auto const tr = value(dd->partialTrace(Package::makeIdent(), {false, true}));
  auto const mul = dd->multiply(tr, tr);
  EXPECT_EQ(RealNumber::val(mul.w.r), 1.);
}

TEST(DDPackageTest, PartialSWapMatTrace) {
  auto dd = value(Package::create(2));
  auto const swapGate = getDD(TestGate(Targets{0, 1}, Fixture::SWAP), *dd);
  auto const ptr = value(dd->partialTrace(swapGate, {true, false}));
  auto const fullTrace = value(dd->trace(ptr, 1));
  auto const fullTraceOriginal = value(dd->trace(swapGate, 2));
  EXPECT_EQ(RealNumber::val(ptr.w.r), 0.5);
  // Check that successively tracing out subsystems is the same as computing the
  // full trace from the beginning
  EXPECT_EQ(fullTrace, fullTraceOriginal);
}

TEST(DDPackageTest, PartialTraceMatchesDenseOracleAcrossIdentityLevels) {
  auto packageOwner = value(Package::create(3));
  auto& package = *packageOwner;
  CMat input(8, CVec(8));
  for (size_t row = 0; row < 8; ++row) {
    for (size_t col = 0; col < 8; ++col) {
      input[row][col] = {std::sin(static_cast<fp>(row + (2 * col))),
                         std::cos(static_cast<fp>((2 * row) + col))};
    }
  }
  const auto x = value(package.makeGateDD(X_MAT, 0));
  const auto zx = package.multiply(value(package.makeGateDD(Z_MAT, 2)), x);
  for (const auto& matrix : {
           Package::makeIdent(),
           x,
           zx,
           value(package.makeDDFromMatrix(input)),
       }) {
    const auto dense = value(dd::getMatrix(matrix, 3));
    const auto fullTrace = value(package.trace(matrix, 3));
    for (size_t mask = 0; mask < 8; ++mask) {
      SCOPED_TRACE(mask);
      const size_t removed = std::popcount(mask);
      const size_t dimension = size_t{1} << (3 - removed);
      const auto compress = [mask](size_t index) {
        size_t result = 0;
        size_t next = 0;
        for (size_t bit = 0; bit < 3; ++bit) {
          if ((mask & (size_t{1} << bit)) == 0) {
            result |= ((index >> bit) & 1U) << next++;
          }
        }
        return result;
      };
      CMat expected(dimension, CVec(dimension));
      for (size_t row = 0; row < 8; ++row) {
        for (size_t col = 0; col < 8; ++col) {
          if (((row ^ col) & mask) == 0) {
            expected[compress(row)][compress(col)] +=
                dense[row][col] / static_cast<fp>(size_t{1} << removed);
          }
        }
      }
      const auto result = value(package.partialTrace(
          matrix, {(mask & 1U) != 0, (mask & 2U) != 0, (mask & 4U) != 0}));
      const auto actual = value(dd::getMatrix(result, 3 - removed));
      for (size_t row = 0; row < dimension; ++row) {
        for (size_t col = 0; col < dimension; ++col) {
          EXPECT_NEAR(std::abs(actual[row][col] - expected[row][col]), 0.,
                      1e-12);
        }
      }
      if (removed == 3) {
        EXPECT_NEAR(fullTrace.r, expected[0][0].real(), 1e-12);
        EXPECT_NEAR(fullTrace.i, expected[0][0].imag(), 1e-12);
      }
    }
  }
}

TEST(DDPackageTest, PartialTraceKeepInnerQubits) {
  // Check that the partial trace computation is correct when tracing out the
  // outer qubits only. This test shows that we should avoid storing
  // non-eliminated nodes in the compute table, as this would prevent their
  // proper elimination in subsequent trace calls.

  constexpr std::size_t numQubits = 8;
  auto dd = value(Package::create(numQubits));
  const auto swapGate = getDD(TestGate(Targets{0, 1}, Fixture::SWAP), *dd);
  auto swapKron = swapGate;
  for (std::size_t i = 0; i < 3; ++i) {
    swapKron = value(dd->kronecker(swapKron, swapGate, 2));
  }
  auto const fullTraceOriginal = value(dd->trace(swapKron, numQubits));
  auto const ptr = value(dd->partialTrace(
      swapKron, {true, true, false, false, false, false, true, true}));
  auto const fullTrace = value(dd->trace(ptr, 4));
  EXPECT_EQ(RealNumber::val(ptr.w.r), 0.25);
  EXPECT_EQ(fullTrace.r, 0.0625);
  // Check that successively tracing out subsystems is the same as computing the
  // full trace from the beginning
  EXPECT_EQ(fullTrace, fullTraceOriginal);
}

TEST(DDPackageTest, TraceComplexity) {
  // Check that the full trace computation scales with the number of nodes
  // instead of paths in the DD due to the usage of a compute table
  for (std::size_t numQubits = 1; numQubits <= 10; ++numQubits) {
    auto dd = value(Package::create(numQubits));
    auto const& computeTable = dd->getTraceComputeTable();
    const auto hGate = getDD(TestGate(0, Fixture::H), *dd);
    auto hKron = hGate;
    for (std::size_t i = 0; i < numQubits - 1; ++i) {
      hKron = value(dd->kronecker(hKron, hGate, 1));
    }
    value(dd->trace(hKron, numQubits));
    const auto& stats = computeTable.getStats();
    ASSERT_EQ(stats.lookups, (2 * numQubits) - 1);
    ASSERT_EQ(stats.hits, numQubits - 1);
  }
}

TEST(DDPackageTest, KeepBottomQubitsPartialTraceComplexity) {
  // Check that during the trace computation, once a level is reached
  // where the remaining qubits should not be eliminated, the function does not
  // recurse further but immediately returns the current CachedEdge<Node>.
  constexpr std::size_t numQubits = 8;
  auto dd = value(Package::create(numQubits));
  auto const& uniqueTable = dd->getUniqueTable<mNode>();
  const auto hGate = getDD(TestGate(0, Fixture::H), *dd);
  auto hKron = hGate;
  for (std::size_t i = 0; i < numQubits - 1; ++i) {
    hKron = value(dd->kronecker(hKron, hGate, 1));
  }

  constexpr std::size_t maxNodeVal = 6;
  std::array<std::size_t, maxNodeVal> lookupValues{};

  for (std::size_t i = 0; i < maxNodeVal; ++i) {
    // Store the number of lookups performed so far for the six bottom qubits
    lookupValues[i] = value(uniqueTable.getStats(i)).lookups;
  }
  value(dd->partialTrace(
      hKron, {false, false, false, false, false, false, true, true}));
  for (std::size_t i = 0; i < maxNodeVal; ++i) {
    // Check that the partial trace computation performs no additional lookups
    // on the bottom qubits that are not eliminated
    ASSERT_EQ(value(uniqueTable.getStats(i)).lookups, lookupValues[i]);
  }
}

TEST(DDPackageTest, PartialTraceComplexity) {
  // In the worst case, the partial trace computation scales with the number of
  // paths in the DD. This situation arises particularly when tracing out the
  // bottom qubits.
  constexpr std::size_t numQubits = 9;
  auto dd = value(Package::create(numQubits));
  auto const& uniqueTable = dd->getUniqueTable<mNode>();
  const auto hGate = getDD(TestGate(0, Fixture::H), *dd);
  auto hKron = hGate;
  for (std::size_t i = 0; i < numQubits - 2; ++i) {
    hKron = value(dd->kronecker(hKron, hGate, 1));
  }
  hKron = value(dd->kronecker(hKron, Package::makeIdent(), 1));

  constexpr std::size_t maxNodeVal = 6;
  std::array<std::size_t, maxNodeVal + 1> lookupValues{};
  for (std::size_t i = 1; i <= maxNodeVal; ++i) {
    // Store the number of lookups performed so far for levels 1 through 6
    lookupValues[i] = value(uniqueTable.getStats(i)).lookups;
  }

  value(dd->partialTrace(
      hKron, {true, false, false, false, false, false, false, true, true}));
  for (std::size_t i = 1; i < maxNodeVal; ++i) {
    // Check that the number of lookups scales with the number of paths in the
    // DD
    ASSERT_EQ(value(uniqueTable.getStats(i)).lookups,
              lookupValues[i] +
                  static_cast<std::size_t>(std::pow(4, (maxNodeVal - i))));
  }
}

TEST(DDPackageTest, VectorSerializationTest) {
  auto dd = value(Package::create(2));

  for (const auto state : {
           vEdge::one(),
           value(
               makeBasisState(2, {BasisStates::right, BasisStates::left}, *dd)),
       }) {
    for (const bool binary : {false, true}) {
      std::string serializedStorage;
      llvm::raw_string_ostream serialized(serializedStorage);
      serialize(state, serialized, binary);
      EXPECT_EQ(value(dd->deserialize<vNode>(serialized.str(), binary)), state);
    }
  }

  auto const hGate = getDD(TestGate(1, Fixture::H), *dd);
  auto const cxGate = getDD(TestGate(Control{1}, 0, Fixture::X), *dd);
  auto const zeroState = value(makeZeroState(2, *dd));

  auto const bellState = dd->multiply(dd->multiply(cxGate, hGate), zeroState);

  MQT_ASSERT_SUCCESS(serialize(bellState, "bell_state.dd", false));
  auto deserializedBellState =
      value(dd->deserializeFile<vNode>("bell_state.dd", false));
  EXPECT_EQ(bellState, deserializedBellState);
  std::filesystem::remove("bell_state.dd");

  MQT_ASSERT_SUCCESS(serialize(bellState, "bell_state_binary.dd", true));
  deserializedBellState =
      value(dd->deserializeFile<vNode>("bell_state_binary.dd", true));
  EXPECT_EQ(bellState, deserializedBellState);
  std::filesystem::remove("bell_state_binary.dd");
}

TEST(DDPackageTest, BellMatrix) {
  auto dd = value(Package::create(2));

  auto const hGate = getDD(TestGate(1, Fixture::H), *dd);
  auto const cxGate = getDD(TestGate(Control{1}, 0, Fixture::X), *dd);

  auto const bellMatrix = dd->multiply(cxGate, hGate);

  MQT_ASSERT_SUCCESS(dd::printMatrix(bellMatrix, dd->qubits()));

  ASSERT_EQ(value(bellMatrix.getValueByPath(dd->qubits(), "00")), SQRT2_2);
  ASSERT_EQ(value(bellMatrix.getValueByPath(dd->qubits(), "02")), 0.);
  ASSERT_EQ(value(bellMatrix.getValueByPath(dd->qubits(), "20")), 0.);
  ASSERT_EQ(value(bellMatrix.getValueByPath(dd->qubits(), "22")), SQRT2_2);

  auto const goalRow0 = CVec{{SQRT2_2, 0.}, {0., 0.}, {SQRT2_2, 0.}, {0., 0.}};
  auto const goalRow1 = CVec{{0., 0.}, {SQRT2_2, 0.}, {0., 0.}, {SQRT2_2, 0.}};
  auto const goalRow2 = CVec{{0., 0.}, {SQRT2_2, 0.}, {0., 0.}, {-SQRT2_2, 0.}};
  auto const goalRow3 = CVec{{SQRT2_2, 0.}, {0., 0.}, {-SQRT2_2, 0.}, {0., 0.}};
  auto const goalMatrix = CMat{goalRow0, goalRow1, goalRow2, goalRow3};
  ASSERT_EQ(value(dd::getMatrix(bellMatrix, dd->qubits())), goalMatrix);

  checkDotFile(bellMatrix, "bell_matrix.dot");

  printStatistics(*dd);
}

TEST(DDPackageTest, MatrixSerializationTest) {
  auto dd = value(Package::create(2));

  for (const bool binary : {false, true}) {
    std::string serializedStorage;
    llvm::raw_string_ostream serialized(serializedStorage);
    serialize(mEdge::one(), serialized, binary);
    EXPECT_EQ(value(dd->deserialize<mNode>(serialized.str(), binary)),
              mEdge::one());
  }

  auto const hGate = getDD(TestGate(1, Fixture::H), *dd);
  auto const cxGate = getDD(TestGate(Control{1}, 0, Fixture::X), *dd);

  auto const bellMatrix = dd->multiply(cxGate, hGate);

  MQT_ASSERT_SUCCESS(serialize(bellMatrix, "bell_matrix.dd", false));
  auto deserializedBellMatrix =
      value(dd->deserializeFile<mNode>("bell_matrix.dd", false));
  EXPECT_EQ(bellMatrix, deserializedBellMatrix);
  std::filesystem::remove("bell_matrix.dd");

  MQT_ASSERT_SUCCESS(serialize(bellMatrix, "bell_matrix_binary.dd", true));
  deserializedBellMatrix =
      value(dd->deserializeFile<mNode>("bell_matrix_binary.dd", true));
  EXPECT_EQ(bellMatrix, deserializedBellMatrix);
  std::filesystem::remove("bell_matrix_binary.dd");
}

TEST(DDPackageTest, SerializationErrors) {
  auto package = value(Package::create(1));
  const TemporaryDirectory temp;
  const auto missing = (temp.path() / "missing" / "state.dd").string();
  EXPECT_EQ(errorCode([&] { return serialize(vEdge::one(), missing); }),
            std::errc::io_error);
  EXPECT_EQ(
      errorCode([&] { return package->deserializeFile<vNode>(missing, true); }),
      std::errc::io_error);

  for (const auto* input :
       {"2\n1\n", "1\nnot_complex\n", "1\n1\nno_node_here\n"}) {
    SCOPED_TRACE(input);
    EXPECT_EQ(errorCode([&] { return package->deserialize<vNode>(input); }),
              std::errc::state_not_recoverable);
    EXPECT_EQ(errorCode([&] { return package->deserialize<mNode>(input); }),
              std::errc::state_not_recoverable);
  }

  std::string binary;
  llvm::raw_string_ostream stream(binary);
  const uint64_t version = SERIALIZATION_VERSION + 1;
  stream.write(reinterpret_cast<const char*>(&version), sizeof(version));
  ComplexValue{1., 0.}.writeBinary(stream);
  EXPECT_EQ(
      errorCode([&] { return package->deserialize<vNode>(binary, true); }),
      std::errc::state_not_recoverable);
  EXPECT_EQ(
      errorCode([&] { return package->deserialize<mNode>(binary, true); }),
      std::errc::state_not_recoverable);
}

TEST(DDPackageTest, DeserializationRejectsTruncatedInput) {
  auto package = value(Package::create(2));
  const auto state = value(makeZeroState(2, *package));
  std::string binaryStorage;
  llvm::raw_string_ostream binary(binaryStorage);
  serialize(state, binary, true);
  const auto bytes = binary.str();
  constexpr auto rootOffset = sizeof(SERIALIZATION_VERSION);
  constexpr auto nodeOffset = rootOffset + (2 * sizeof(fp));
  for (const auto length : {
           size_t{0},
           size_t{1},
           rootOffset + 1,
           nodeOffset + 1,
           nodeOffset + sizeof(int64_t) + 1,
           bytes.size() - 1,
       }) {
    SCOPED_TRACE(length);
    const std::string input(bytes.substr(0, length));
    EXPECT_EQ(
        errorCode([&] { return package->deserialize<vNode>(input, true); }),
        std::errc::state_not_recoverable);
  }
  for (const auto* text : {"", "1\n"}) {
    const std::string input(text);
    EXPECT_EQ(errorCode([&] { return package->deserialize<vNode>(input); }),
              std::errc::state_not_recoverable);
  }
  EXPECT_EQ(errorCode([&] { return package->deserialize<vNode>("\n"); }),
            std::errc::invalid_argument);
}

TEST(DDPackageTest, SerializationReportsWriteFailures) {
  if (!std::filesystem::exists("/dev/full")) {
    GTEST_SKIP() << "Requires /dev/full to reject writes after opening";
  }
  for (const bool binary : {false, true}) {
    EXPECT_EQ(
        errorCode([&] { return serialize(vEdge::one(), "/dev/full", binary); }),
        std::errc::io_error);
    EXPECT_EQ(
        errorCode([&] { return serialize(mEdge::one(), "/dev/full", binary); }),
        std::errc::io_error);
  }
}

TEST(DDPackageTest, OutputFilesCanReuseClosedStandardDescriptors) {
  const TemporaryDirectory temp;
  const auto filename = (temp.path() / "output.dd").string();
  EXPECT_EXIT(
      {
        if (llvm::sys::Process::SafelyCloseFileDescriptor(0)) {
          std::exit(2);
        }
        if (auto error = serialize(vEdge::one(), filename, true)) {
          llvm::logAllUnhandledErrors(std::move(error), llvm::errs());
          std::exit(3);
        }
        if (auto error = exportToDot(vEdge::one(), filename, true, false, false,
                                     false, false)) {
          llvm::logAllUnhandledErrors(std::move(error), llvm::errs());
          std::exit(4);
        }
        std::exit(0);
      },
      testing::ExitedWithCode(0), "");
}

TEST(DDPackageTest, DeserializationPreservesImaginaryUnits) {
  auto package = value(Package::create(1));
  for (const auto* unit : {"i", "I", "+i", "+I", "-i", "-I"}) {
    SCOPED_TRACE(unit);
    const std::complex<fp> phase{0., *unit == '-' ? -1. : 1.};
    const std::string root(std::string("1\n") + unit + "\n");
    EXPECT_EQ(
        value(dd::getValueByIndex(value(package->deserialize<vNode>(root)), 0)),
        phase);
    const std::string edge(std::string("1\n1\n0 0 (-1 ") + unit + ") ()\n");
    EXPECT_EQ(
        value(dd::getValueByIndex(value(package->deserialize<vNode>(edge)), 0)),
        phase);
  }
}

TEST(DDPackageTest, DeserializationPreservesImaginaryExponents) {
  auto package = value(Package::create(1));
  for (const auto& [weight, expected] :
       std::array<std::pair<const char*, std::complex<fp>>, 4>{
           {
               {"11e2i", {0., 1100.}},
               {"-3.1e2I", {0., -310.}},
               {".25e+2i", {0., 25.}},
               {"1 - 11e-2i", {1., -0.11}},
           },
       }) {
    SCOPED_TRACE(weight);
    for (const auto& input : {
             std::string("1\n") + weight + "\n",
             std::string("1\n1\n0 0 (-1 ") + weight + ") ()\n",
         }) {
      EXPECT_EQ(
          value(getValueByIndex(value(package->deserialize<vNode>(input)), 0)),
          expected);
    }
  }
}

TEST(DDPackageTest, TextDeserializationPreservesSpacingAndVersionGrammar) {
  auto package = value(Package::create(1));
  for (const auto* weight :
       {"1+2 3i", "1  + 2i", "1+  2i", "1+2i ", "1+2\ti", "1 2e3i"}) {
    SCOPED_TRACE(weight);
    const auto input = std::string("1\n") + weight + "\n";
    EXPECT_EQ(errorCode([&] { return package->deserialize<vNode>(input); }),
              std::errc::state_not_recoverable);
  }
  for (const auto* version : {"1", "+1", " 1", "\t1"}) {
    for (const auto* weight : {"1+2i", "1 + 2i", "1 +2i", "1+ 2i"}) {
      SCOPED_TRACE(::testing::Message() << version << ": " << weight);
      auto state = package->deserialize<vNode>(std::string(version) + "\n" +
                                               weight + "\n");
      ASSERT_TRUE(static_cast<bool>(state))
          << llvm::toString(state.takeError());
      EXPECT_EQ(value(getValueByIndex(*state, 0)), (std::complex<fp>{1., 2.}));
    }
  }
}

TEST(DDPackageTest, DeserializationRespectsTextSliceBounds) {
  auto package = value(Package::create(1));
  const std::string storage = "1\n1\n0 0 (-1 1) ()suffix";
  const llvm::StringRef input(storage.data(), storage.size() - 6);
  EXPECT_EQ(value(package->deserialize<vNode>(input)),
            value(makeZeroState(1, *package)));
  std::string embeddedNull(input);
  embeddedNull += '\0';
  embeddedNull += "ignored";
  EXPECT_EQ(
      errorCode([&] { return package->deserialize<vNode>(embeddedNull); }),
      std::errc::state_not_recoverable);
}

TEST(DDPackageTest, DeserializationRejectsMalformedTextAndRecovers) {
  auto package = value(Package::create(2));
  for (const auto* text : {
           "1x\n1\n",
           "1\n\n",
           "1\n1\nx\n",
           "1\n1\n0 0\n",
           "1\n1\n0 0 (\n",
           "1\n1\n0 0 (x 1) ()\n",
           "1\n1\n0 0 (-1 ) ()\n",
           "1\n1\n0 0 (-1 nan) ()\n",
           "1\n1\n0 0 (-1 1) () trailing\n",
           "1\n1\n0 0 (-1 1) ()\n0 0 (-1 1) ()\n",
           "1\n1\n0 0 (99 1) ()\n",
           "1\n1\n0 0 (0 1) ()\n",
           "1\n1\n0 0 (-3 1) ()\n",
           "1\n1\n0 0 (-1 1) ()\n1 0 (0 1) ()\n",
           "1\n1\n0 2 (-1 1) ()\n",
           "1\n1\n0 65536 (-1 1) ()\n",
           "1\nnan\n",
           "1\ninf\n",
           "1\n0x1p2\n",
           "1\n1e+\n",
           "1\n1+2\n",
           "1\n1,5\n",
           "1\n1+infi\n",
       }) {
    SCOPED_TRACE(text);
    const std::string input(text);
    EXPECT_EQ(errorCode([&] { return package->deserialize<vNode>(input); }),
              std::errc::state_not_recoverable);
  }
  for (const auto* text : {
           "2147483648\n1\n",
           "1\n1e9999\n",
           "1\n1+1e400i\n",
           "1\n1\n999999999999999999999999999 0 (-1 1) ()\n",
           "1\n1\n0 999999999999999999999999999 (-1 1) ()\n",
           "1\n1\n0 0 (999999999999999999999999999 1) ()\n",
       }) {
    SCOPED_TRACE(text);
    EXPECT_EQ(errorCode([&] { return package->deserialize<vNode>(text); }),
              std::errc::result_out_of_range);
  }
  const std::string valid("1\n1\n2147483648 0 (-1 1) ()\n9223372036854775807 "
                          "1 (2147483648 1) ()\n");
  EXPECT_EQ(value(package->deserialize<vNode>(valid)),
            value(makeZeroState(2, *package)));
}

TEST(DDPackageTest, DeserializationRejectsInvalidBinaryFieldsAndRecovers) {
  auto package = value(Package::create(2));
  const auto state = value(makeZeroState(2, *package));
  std::string binaryStorage;
  llvm::raw_string_ostream binary(binaryStorage);
  serialize(state, binary, true);
  const auto bytes = binary.str();
  constexpr auto rootOffset = sizeof(SERIALIZATION_VERSION);
  constexpr auto nodeOffset = rootOffset + (2 * sizeof(fp));
  constexpr auto qubitOffset = nodeOffset + sizeof(int64_t);
  constexpr auto edgeOffset = qubitOffset + sizeof(Qubit);
  constexpr auto weightOffset = edgeOffset + sizeof(int64_t);
  constexpr auto nodeSize = sizeof(int64_t) + sizeof(Qubit) +
                            (RADIX * (sizeof(int64_t) + (2 * sizeof(fp))));
  const auto reject = [&](const size_t offset, const auto value) {
    SCOPED_TRACE(::testing::Message() << offset << ": " << value);
    auto invalid = bytes;
    std::memcpy(&invalid.at(offset), &value, sizeof(value));
    const std::string input(invalid);
    EXPECT_EQ(
        errorCode([&] { return package->deserialize<vNode>(input, true); }),
        std::errc::state_not_recoverable);
  };
  reject(nodeOffset, int64_t{-1});
  reject(nodeOffset, int64_t{-2});
  reject(nodeOffset + nodeSize, int64_t{0});
  reject(qubitOffset, Qubit{2});
  reject(qubitOffset + nodeSize, Qubit{0});
  for (const int64_t target : {-3, 0, 99}) {
    reject(edgeOffset, target);
  }
  for (const auto offset : {
           rootOffset,
           rootOffset + sizeof(fp),
           weightOffset,
           weightOffset + sizeof(fp),
       }) {
    for (const auto weight : {
             std::numeric_limits<fp>::infinity(),
             std::numeric_limits<fp>::quiet_NaN(),
         }) {
      reject(offset, weight);
    }
  }
  for (const bool isBinary : {false, true}) {
    std::string streamStorage;
    llvm::raw_string_ostream stream(streamStorage);
    serialize(state, stream, isBinary);
    EXPECT_EQ(value(package->deserialize<vNode>(stream.str(), isBinary)),
              state);
  }
}

TEST(DDPackageTest, DeserializationRejectsSkippedVectorLevels) {
  auto package = value(Package::create(3));
  const auto oneQubit = value(makeZeroState(1, *package));
  for (const bool binary : {false, true}) {
    for (const auto& child : {vEdge::one(), oneQubit}) {
      SCOPED_TRACE(::testing::Message() << "binary=" << binary
                                        << ", terminal=" << child.isTerminal());
      vNode node{};
      node.v = 2;
      node.e = {child, vEdge::zero()};
      std::string streamStorage;
      llvm::raw_string_ostream stream(streamStorage);

      serialize(vEdge{.p = &node, .w = Complex::one()}, stream, binary);
      EXPECT_EQ(errorCode([&] {
                  return package->deserialize<vNode>(stream.str(), binary);
                }),
                std::errc::state_not_recoverable);
    }
  }
}

TEST(DDPackageTest, DeserializationPreservesSkippedMatrixLevels) {
  auto package = value(Package::create(3));
  const auto high = value(package->makeGateDD(X_MAT, 2));
  const auto low = value(package->makeGateDD(X_MAT, 0));
  for (const auto& matrix : {high, package->multiply(high, low)}) {
    for (const bool binary : {false, true}) {
      std::string streamStorage;
      llvm::raw_string_ostream stream(streamStorage);
      serialize(matrix, stream, binary);
      EXPECT_EQ(value(package->deserialize<mNode>(stream.str(), binary)),
                matrix);
    }
  }
}

TEST(DDPackageTest, Ancillaries) {
  auto dd = value(Package::create(4));
  auto const hGate = getDD(TestGate(0, Fixture::H), *dd);
  auto const cxGate = getDD(TestGate(Control{0}, 1, Fixture::X), *dd);
  auto const bellMatrix = dd->multiply(cxGate, hGate);

  dd->incRef(bellMatrix);
  auto reducedBellMatrix =
      dd->reduceAncillae(bellMatrix, {false, false, false, false});
  EXPECT_EQ(bellMatrix, reducedBellMatrix);

  dd->incRef(bellMatrix);
  reducedBellMatrix =
      dd->reduceAncillae(bellMatrix, {false, false, true, true});
  EXPECT_TRUE(reducedBellMatrix.p->e[1].isZeroTerminal());
  EXPECT_TRUE(reducedBellMatrix.p->e[2].isZeroTerminal());
  EXPECT_TRUE(reducedBellMatrix.p->e[3].isZeroTerminal());

  EXPECT_EQ(reducedBellMatrix.p->e[0].p->e[0].p, bellMatrix.p);
  EXPECT_TRUE(reducedBellMatrix.p->e[0].p->e[1].isZeroTerminal());
  EXPECT_TRUE(reducedBellMatrix.p->e[0].p->e[2].isZeroTerminal());
  EXPECT_TRUE(reducedBellMatrix.p->e[0].p->e[3].isZeroTerminal());

  dd->incRef(bellMatrix);
  reducedBellMatrix =
      dd->reduceAncillae(bellMatrix, {false, false, true, true}, false);
  EXPECT_TRUE(reducedBellMatrix.p->e[1].isZeroTerminal());
  EXPECT_TRUE(reducedBellMatrix.p->e[2].isZeroTerminal());
  EXPECT_TRUE(reducedBellMatrix.p->e[3].isZeroTerminal());

  EXPECT_EQ(reducedBellMatrix.p->e[0].p->e[0].p, bellMatrix.p);
  EXPECT_TRUE(reducedBellMatrix.p->e[0].p->e[1].isZeroTerminal());
  EXPECT_TRUE(reducedBellMatrix.p->e[0].p->e[2].isZeroTerminal());
  EXPECT_TRUE(reducedBellMatrix.p->e[0].p->e[3].isZeroTerminal());
}

TEST(DDPackageTest, GarbageVector) {
  auto dd = value(Package::create(4));
  auto const hGate = getDD(TestGate(0, Fixture::H), *dd);
  auto const cxGate = getDD(TestGate(Control{0}, 1, Fixture::X), *dd);
  auto const zeroState = value(makeZeroState(2, *dd));
  auto bellState = dd->multiply(dd->multiply(cxGate, hGate), zeroState);
  llvm::outs() << "Bell State:\n";
  MQT_ASSERT_SUCCESS(dd::printVector(bellState));

  dd->incRef(bellState);
  auto reducedBellState =
      dd->reduceGarbage(bellState, {false, false, false, false});
  EXPECT_EQ(bellState, reducedBellState);
  dd->incRef(bellState);
  reducedBellState = dd->reduceGarbage(bellState, {false, false, true, false});
  EXPECT_EQ(bellState, reducedBellState);

  dd->incRef(bellState);
  reducedBellState = dd->reduceGarbage(bellState, {false, true, false, false});
  auto vec = value(dd::getVector(reducedBellState));
  llvm::outs() << "Reduced Bell State (q1 garbage):\n";
  MQT_ASSERT_SUCCESS(dd::printVector(reducedBellState));
  EXPECT_EQ(vec[2], 0.);
  EXPECT_EQ(vec[3], 0.);

  dd->incRef(bellState);
  reducedBellState = dd->reduceGarbage(bellState, {true, false, false, false});
  llvm::outs() << "Reduced Bell State (q0 garbage):\n";
  MQT_ASSERT_SUCCESS(dd::printVector(reducedBellState));
  vec = value(dd::getVector(reducedBellState));
  EXPECT_EQ(vec[1], 0.);
  EXPECT_EQ(vec[3], 0.);
}

TEST(DDPackageTest, GarbageMatrix) {
  auto dd = value(Package::create(4));
  auto const hGate = getDD(TestGate(0, Fixture::H), *dd);
  auto const cxGate = getDD(TestGate(Control{0}, 1, Fixture::X), *dd);
  auto const bellMatrix = dd->multiply(cxGate, hGate);

  dd->incRef(bellMatrix);
  auto reducedBellMatrix =
      dd->reduceGarbage(bellMatrix, {false, false, false, false});
  EXPECT_EQ(bellMatrix, reducedBellMatrix);
  dd->incRef(bellMatrix);
  reducedBellMatrix =
      dd->reduceGarbage(bellMatrix, {false, false, true, false});
  EXPECT_NE(bellMatrix, reducedBellMatrix);

  dd->incRef(bellMatrix);
  reducedBellMatrix =
      dd->reduceGarbage(bellMatrix, {false, true, false, false});
  auto mat = value(dd::getMatrix(reducedBellMatrix, 2));
  auto const zero = CVec{{0., 0.}, {0., 0.}, {0., 0.}, {0., 0.}};
  EXPECT_EQ(mat[2], zero);
  EXPECT_EQ(mat[3], zero);

  dd->incRef(bellMatrix);
  reducedBellMatrix =
      dd->reduceGarbage(bellMatrix, {true, false, false, false});
  mat = value(dd::getMatrix(reducedBellMatrix, 2));
  EXPECT_EQ(mat[1], zero);
  EXPECT_EQ(mat[3], zero);

  dd->incRef(bellMatrix);
  reducedBellMatrix =
      dd->reduceGarbage(bellMatrix, {false, true, false, false}, false);
  EXPECT_TRUE(reducedBellMatrix.p->e[1].isZeroTerminal());
  EXPECT_TRUE(reducedBellMatrix.p->e[3].isZeroTerminal());
}

TEST(DDPackageTest, ReduceGarbageVector) {
  auto dd = value(Package::create(3));
  auto const xGate = getDD(TestGate(2, Fixture::X), *dd);
  auto const hGate = getDD(TestGate(2, Fixture::H), *dd);
  auto const zeroState = value(makeZeroState(3, *dd));
  auto initialState = dd->multiply(dd->multiply(hGate, xGate), zeroState);
  llvm::outs() << "Initial State:\n";
  MQT_ASSERT_SUCCESS(dd::printVector(initialState));

  dd->incRef(initialState);
  auto const reducedState =
      dd->reduceGarbage(initialState, {false, true, true});
  llvm::outs() << "After reduceGarbage():\n";
  MQT_ASSERT_SUCCESS(dd::printVector(reducedState));
  EXPECT_EQ(reducedState, value(makeZeroState(3, *dd)));

  dd->incRef(initialState);
  auto const reducedState2 =
      dd->reduceGarbage(initialState, {false, true, true}, true);

  EXPECT_EQ(reducedState2, value(makeZeroState(3, *dd)));
}

TEST(DDPackageTest, ReduceGarbageVectorTGate) {
  constexpr auto nqubits = 2U;
  const auto dd = value(Package::create(nqubits));
  const auto xGate0 = getDD(TestGate(0, Fixture::X), *dd);
  const auto xGate1 = getDD(TestGate(1, Fixture::X), *dd);
  const auto tdgGate0 = getDD(TestGate(0, Fixture::Tdg), *dd);

  auto const zeroState = value(makeZeroState(nqubits, *dd));
  auto initialState = dd->multiply(
      dd->multiply(tdgGate0, dd->multiply(xGate0, xGate1)), zeroState);
  llvm::outs() << "Initial State:\n";
  MQT_ASSERT_SUCCESS(dd::printVector(initialState));

  dd->incRef(initialState);
  auto const reducedState =
      dd->reduceGarbage(initialState, {false, false}, true);
  llvm::outs() << "After reduceGarbage():\n";
  MQT_ASSERT_SUCCESS(dd::printVector(reducedState));
  EXPECT_EQ(reducedState,
            dd->multiply(dd->multiply(xGate0, xGate1), zeroState));
}

TEST(DDPackageTest, ReduceGarbageMatrix) {
  auto dd = value(Package::create(3));
  auto const hGate = getDD(TestGate(0, Fixture::H), *dd);
  auto const cNotGate = getDD(TestGate(Controls{0}, 1, Fixture::X), *dd);

  auto const initialState = dd->multiply(hGate, cNotGate);

  llvm::outs() << "Initial State:\n";
  MQT_ASSERT_SUCCESS(dd::printMatrix(initialState, dd->qubits()));

  dd->incRef(initialState);
  auto const reducedState1 =
      dd->reduceGarbage(initialState, {false, true, true}, true, true);
  llvm::outs() << "After reduceGarbage(q1 and q2 are garbage):\n";
  MQT_ASSERT_SUCCESS(dd::printMatrix(reducedState1, dd->qubits()));

  auto const expectedMatrix1 = CMat{
      {SQRT2_2, SQRT2_2, SQRT2_2, SQRT2_2, SQRT2_2, SQRT2_2, SQRT2_2, SQRT2_2},
      {SQRT2_2, SQRT2_2, SQRT2_2, SQRT2_2, SQRT2_2, SQRT2_2, SQRT2_2, SQRT2_2},
      {0, 0, 0, 0, 0, 0, 0, 0},
      {0, 0, 0, 0, 0, 0, 0, 0},
      {0, 0, 0, 0, 0, 0, 0, 0},
      {0, 0, 0, 0, 0, 0, 0, 0},
      {0, 0, 0, 0, 0, 0, 0, 0},
      {0, 0, 0, 0, 0, 0, 0, 0},
  };
  EXPECT_EQ(value(dd::getMatrix(reducedState1, dd->qubits())), expectedMatrix1);

  dd->incRef(initialState);
  auto const reducedState2 =
      dd->reduceGarbage(initialState, {true, false, false}, true, true);
  llvm::outs() << "After reduceGarbage(q0 is garbage):\n";
  MQT_ASSERT_SUCCESS(dd::printMatrix(reducedState2, dd->qubits()));

  auto const expectedMatrix2 = CMat{
      {1, 0, 0, 1, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0, 0, 0},
      {0, 1, 1, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0, 0, 0},
      {0, 0, 0, 0, 1, 0, 0, 1}, {0, 0, 0, 0, 0, 0, 0, 0},
      {0, 0, 0, 0, 0, 1, 1, 0}, {0, 0, 0, 0, 0, 0, 0, 0},
  };
  EXPECT_EQ(value(dd::getMatrix(reducedState2, dd->qubits())), expectedMatrix2);
}

TEST(DDPackageTest, ReduceGarbageMatrix2) {
  constexpr auto nqubits = 3U;
  const auto dd = value(Package::create(nqubits));
  const auto controlledSwapGate =
      getDD(TestGate(Controls{1}, Targets{0, 2}, Fixture::SWAP), *dd);
  const auto hGate = getDD(TestGate(0, Fixture::H), *dd);
  const auto zGate = getDD(TestGate(2, Fixture::Z), *dd);
  const auto xGate = getDD(TestGate(1, Fixture::X), *dd);
  const auto controlledHGate = getDD(TestGate(Controls{1}, 0, Fixture::H), *dd);

  auto const c1 = dd->multiply(
      controlledSwapGate,
      dd->multiply(hGate, dd->multiply(zGate, controlledSwapGate)));
  auto const c2 = dd->multiply(controlledHGate, xGate);

  llvm::outs() << "c1:\n";
  MQT_ASSERT_SUCCESS(dd::printMatrix(c1, dd->qubits()));
  llvm::outs() << "reduceGarbage:\n";
  dd->incRef(c1);
  auto const c1Reduced = dd->reduceGarbage(c1, {false, true, true}, true, true);
  MQT_ASSERT_SUCCESS(dd::printMatrix(c1Reduced, dd->qubits()));

  llvm::outs() << "c2:\n";
  MQT_ASSERT_SUCCESS(dd::printMatrix(c2, dd->qubits()));
  llvm::outs() << "reduceGarbage:\n";
  dd->incRef(c2);
  auto const c2Reduced = dd->reduceGarbage(c2, {false, true, true}, true, true);
  MQT_ASSERT_SUCCESS(dd::printMatrix(c2Reduced, dd->qubits()));

  EXPECT_EQ(c1Reduced, c2Reduced);
}

TEST(DDPackageTest, ReduceGarbageMatrixNoGarbage) {
  constexpr auto nqubits = 2U;
  const auto dd = value(Package::create(nqubits));
  const auto tdgGate0 = getDD(TestGate(0, Fixture::Tdg), *dd);
  const auto tdgGate1 = getDD(TestGate(1, Fixture::Tdg), *dd);

  auto const c1 = Package::makeIdent();
  auto const c2 = dd->multiply(tdgGate0, tdgGate1);

  llvm::outs() << "c2:\n";
  MQT_ASSERT_SUCCESS(dd::printMatrix(c2, dd->qubits()));
  llvm::outs() << "reduceGarbage:\n";
  dd->incRef(c2);
  auto const c2Reduced = dd->reduceGarbage(c2, {false, false}, true, true);
  MQT_ASSERT_SUCCESS(dd::printMatrix(c2Reduced, dd->qubits()));

  EXPECT_EQ(c1, c2Reduced);
}

TEST(DDPackageTest, ReduceGarbageMatrixTGate) {
  constexpr auto nqubits = 2U;
  const auto dd = value(Package::create(nqubits));
  const auto tdgGate0 = getDD(TestGate(0, Fixture::Tdg), *dd);
  const auto tdgGate1 = getDD(TestGate(1, Fixture::Tdg), *dd);

  auto const c1 = Package::makeIdent();
  auto const c2 = dd->multiply(tdgGate0, tdgGate1);

  llvm::outs() << "c1:\n";
  MQT_ASSERT_SUCCESS(dd::printMatrix(c1, dd->qubits()));
  llvm::outs() << "reduceGarbage:\n";
  dd->incRef(c1);
  auto const c1Reduced = dd->reduceGarbage(c1, {false, true}, true, true);
  MQT_ASSERT_SUCCESS(dd::printMatrix(c1Reduced, dd->qubits()));

  llvm::outs() << "c2:\n";
  MQT_ASSERT_SUCCESS(dd::printMatrix(c2, dd->qubits()));
  llvm::outs() << "reduceGarbage:\n";
  dd->incRef(c2);
  auto const c2Reduced = dd->reduceGarbage(c2, {false, true}, true, true);
  MQT_ASSERT_SUCCESS(dd::printMatrix(c2Reduced, dd->qubits()));

  EXPECT_EQ(c1Reduced, c2Reduced);
}

TEST(DDPackageTest, InvalidMakeBasisStateAndGate) {
  auto const nqubits = 2U;
  auto dd = value(Package::create(nqubits));
  EXPECT_EQ(errorCode([&] { return dd->makeGateDD(X_MAT, 3); }),
            std::errc::state_not_recoverable);
}

TEST(DDPackageTest, RejectsGateConstructionInEmptyPackage) {
  auto dd = value(Package::create(0U));
  EXPECT_EQ(errorCode([&] { return dd->makeGateDD(X_MAT, 0U); }),
            std::errc::state_not_recoverable);
  EXPECT_EQ(errorCode([&] { return dd->makeTwoQubitGateDD(SWAP_MAT, 0U, 0U); }),
            std::errc::state_not_recoverable);
  EXPECT_EQ(errorCode([&] {
              return dd->makeThreeQubitGateDD(THREE_QUBIT_MAT, 0U, 0U, 0U);
            }),
            std::errc::state_not_recoverable);
}

TEST(DDPackageTest, RejectsOverlappingGateQubits) {
  auto dd = value(Package::create(5U));

  // Duplicate two-qubit targets
  EXPECT_EQ(errorCode([&] { return dd->makeTwoQubitGateDD(SWAP_MAT, 1U, 1U); }),
            std::errc::state_not_recoverable);

  // Control coincides with single-qubit target
  EXPECT_EQ(errorCode([&] { return dd->makeGateDD(X_MAT, Controls{{1}}, 1U); }),
            std::errc::state_not_recoverable);

  // Duplicate three-qubit targets
  EXPECT_EQ(errorCode([&] {
              return dd->makeThreeQubitGateDD(THREE_QUBIT_MAT, 0U, 0U, 1U);
            }),
            std::errc::state_not_recoverable);
  EXPECT_EQ(errorCode([&] {
              return dd->makeThreeQubitGateDD(THREE_QUBIT_MAT, 0U, 1U, 0U);
            }),
            std::errc::state_not_recoverable);
  EXPECT_EQ(errorCode([&] {
              return dd->makeThreeQubitGateDD(THREE_QUBIT_MAT, 2U, 1U, 2U);
            }),
            std::errc::state_not_recoverable);
  EXPECT_EQ(errorCode([&] {
              return dd->makeThreeQubitGateDD(THREE_QUBIT_MAT, 1U, 1U, 1U);
            }),
            std::errc::state_not_recoverable);

  // Extra control coincides with a target
  EXPECT_EQ(errorCode([&] {
              return dd->makeThreeQubitGateDD(THREE_QUBIT_MAT, Controls{{1}},
                                              0U, 1U, 2U);
            }),
            std::errc::state_not_recoverable);
  EXPECT_EQ(errorCode([&] {
              return dd->makeThreeQubitGateDD(THREE_QUBIT_MAT, Control{0}, 0U,
                                              1U, 2U);
            }),
            std::errc::state_not_recoverable);
}

TEST(DDPackageTest, RejectsConflictingControlPolarities) {
  auto packageOwner = value(Package::create(5));
  auto& package = *packageOwner;
  const Controls controls{{0, Control::Type::Neg}, {0, Control::Type::Pos}};
  EXPECT_EQ(errorCode([&] { return package.makeGateDD(X_MAT, controls, 1); }),
            std::errc::state_not_recoverable);
  EXPECT_EQ(errorCode([&] {
              return package.makeTwoQubitGateDD(SWAP_MAT, controls, 1, 2);
            }),
            std::errc::state_not_recoverable);
  EXPECT_EQ(errorCode([&] {
              return package.makeThreeQubitGateDD(THREE_QUBIT_MAT, controls, 1,
                                                  2, 3);
            }),
            std::errc::state_not_recoverable);
}

TEST(DDPackageTest, PackageReset) {
  auto dd = value(Package::create(1));

  // one node in unique table of variable 0
  auto xGate = getDD(TestGate(0, Fixture::X), *dd);

  const auto& unique = dd->mUniqueTable.getTables();
  const auto& table = unique[0];
  auto const ihash = dd->mUniqueTable.hash(*xGate.p);
  const auto* node = table[ihash];
  llvm::outs() << ihash << ": " << reinterpret_cast<uintptr_t>(xGate.p) << "\n";
  // node should be the first in this unique table bucket
  EXPECT_EQ(node, xGate.p);
  (*dd).reset();
  // after clearing the tables, they should be empty
  EXPECT_EQ(table[ihash], nullptr);
  xGate = getDD(TestGate(0, Fixture::X), *dd);
  const auto* node2 = table[ihash];
  // after recreating the DD, it should receive the same node
  EXPECT_EQ(node2, node);
}

TEST(DDPackageTest, ResetClearsRoots) {
  auto dd = value(Package::create(2));

  const auto& vRoots = dd->getRootSet<vNode>();
  const auto& mRoots = dd->getRootSet<mNode>();

  const auto vec = value(dd::makeZeroState(2, *dd));
  const auto mat = getDD(TestGate(0, Fixture::X), *dd);

  dd->incRef(vec);
  dd->incRef(mat);

  EXPECT_EQ(vRoots.size(), 1U);
  EXPECT_EQ(mRoots.size(), 1U);

  (*dd).reset();

  EXPECT_TRUE(vRoots.empty());
  EXPECT_TRUE(mRoots.empty());
}

TEST(DDPackageTest, DuplicatetrackDoesNotLeaveStaleRoot) {
  auto dd = value(Package::create(1));

  auto& vRoots = dd->getRootSet<vNode>();
  auto& mRoots = dd->getRootSet<mNode>();

  // vector root
  auto const vec = value(dd::makeZeroState(1, *dd));
  EXPECT_EQ(vRoots.size(), 1U);
  dd->incRef(vec);
  EXPECT_EQ(vRoots.at(vec), 2U);
  dd->decRef(vec);
  EXPECT_EQ(vRoots.at(vec), 1U);
  dd->decRef(vec);
  EXPECT_TRUE(vRoots.empty());

  // matrix root
  auto const mat = getDD(TestGate(0, Fixture::X), *dd);
  dd->incRef(mat);
  dd->incRef(mat);
  EXPECT_EQ(mRoots.size(), 1U);
  EXPECT_EQ(mRoots.at(mat), 2U);
  dd->decRef(mat);
  EXPECT_EQ(mRoots.at(mat), 1U);
  dd->decRef(mat);
  EXPECT_TRUE(mRoots.empty());
}

TEST(DDPackageTest, Inverse) {
  auto dd = value(Package::create(1));
  auto const x = getDD(TestGate(0, Fixture::X), *dd);
  auto const xdag = dd->conjugateTranspose(x);
  EXPECT_EQ(x, xdag);
  dd->garbageCollect();
  // Mark-and-sweep does not run if no unique table exceeded its threshold
  EXPECT_EQ(dd->mUniqueTable.getNumEntries(), 1);
  dd->incRef(x);
  dd->garbageCollect(true);
  // For mark-and-sweep the node is still part of the root set and therefore
  // remains reachable
  EXPECT_EQ(dd->mUniqueTable.getNumEntries(), 1);
  dd->decRef(x);
  dd->garbageCollect(true);
  // After removing the node from the root set it is reclaimed
  EXPECT_EQ(dd->mUniqueTable.getNumEntries(), 0);
}

TEST(DDPackageTest, trackTwiceThenuntrackTwice) {
  auto dd = value(Package::create(1));

  auto& mRoots = dd->getRootSet<mNode>();

  auto const x = getDD(TestGate(0, Fixture::X), *dd);

  // add the same edge twice
  dd->incRef(x);
  dd->incRef(x);
  EXPECT_EQ(mRoots.size(), 1U);
  EXPECT_EQ(mRoots.at(x), 2U);

  dd->garbageCollect(true);

  // node should survive collection since it is still in the root set
  EXPECT_EQ(dd->mUniqueTable.getNumEntries(), 1);

  // remove the edge twice
  dd->decRef(x);
  EXPECT_EQ(mRoots.at(x), 1U);
  dd->decRef(x);

  dd->garbageCollect(true);

  // node should now be reclaimed
  EXPECT_EQ(dd->mUniqueTable.getNumEntries(), 0);
}

TEST(DDPackageTest, UniqueTableGrowthPreservesLookupsStatisticsAndRoots) {
  auto packageOwner = value(Package::create(0));
  auto& package = *packageOwner;
  value(package.resize(1));
  const auto state = value(makeZeroState(1, package));
  const GateMatrix x{0., 1., 1., 0.};
  const auto gate = value(package.makeGateDD(x, 0));
  package.incRef(gate);
  const auto vectorStats = value(package.vUniqueTable.getStats(0)).toString();
  const auto matrixStats = value(package.mUniqueTable.getStats(0)).toString();
  for (const size_t width : {1, 4, 4}) {
    value(package.resize(width));
    EXPECT_EQ(value(package.vUniqueTable.getStats(0)).toString(), vectorStats);
    EXPECT_EQ(value(package.mUniqueTable.getStats(0)).toString(), matrixStats);
    for (const auto* table : {&package.vUniqueTable, &package.mUniqueTable}) {
      for (size_t q = 1; q < width; ++q) {
        const auto& stats = value(table->getStats(q));
        EXPECT_EQ(stats.numEntries, 0);
        EXPECT_EQ(stats.lookups, 0);
        EXPECT_EQ(stats.entrySize, value(table->getStats(0)).entrySize);
        EXPECT_EQ(stats.numBuckets, value(table->getStats(0)).numBuckets);
        EXPECT_EQ(table->getTables()[q].size(), stats.numBuckets);
      }
    }
  }
  EXPECT_EQ(errorCode([&] { return package.resize(0); }),
            std::errc::invalid_argument);
  EXPECT_EQ(package.qubits(), 4);
  EXPECT_EQ(package.makeDDNode(0, std::array{vEdge::one(), vEdge::zero()}),
            state);
  EXPECT_EQ(value(package.makeGateDD(x, 0)), gate);
  const auto largerState = value(makeZeroState(4, package));
  const auto largerGate = value(package.makeGateDD(x, 3));
  package.incRef(largerGate);
  package.decRef(largerState);
  package.decRef(largerGate);
  package.garbageCollect(true);
  EXPECT_EQ(package.vUniqueTable.getNumEntries(), 1);
  EXPECT_EQ(package.mUniqueTable.getNumEntries(), 1);
  EXPECT_EQ(package.makeDDNode(0, std::array{vEdge::one(), vEdge::zero()}),
            state);
  EXPECT_EQ(value(package.makeGateDD(x, 0)), gate);
  package.decRef(state);
  package.decRef(gate);
  package.garbageCollect(true);
  EXPECT_EQ(package.vUniqueTable.getNumEntries(), 0);
  EXPECT_EQ(package.mUniqueTable.getNumEntries(), 0);
  const auto fresh = value(makeZeroState(1, package));
  EXPECT_EQ(value(dd::getVector(fresh)), (CVec{1., 0.}));
  package.decRef(fresh);
}

TEST(DDPackageTest, UniqueTableEntryCountControlsCollection) {
  auto manager = MemoryManager::create<vNode>(4);
  auto table =
      value(UniqueTable::create(manager, {.nBuckets = 4, .initialGCLimit = 2}));
  value(table.resize(2));
  auto* low = manager.get<vNode>();
  low->v = 0;
  low->e = {vEdge::one(), vEdge::zero()};
  ASSERT_EQ(table.lookup(low), low);
  EXPECT_EQ(table.getNumEntries(), 1);
  EXPECT_EQ(table.lookup(low), low);
  EXPECT_EQ(table.getNumEntries(), 1);
  EXPECT_FALSE(table.possiblyNeedsCollection());

  auto* high = manager.get<vNode>();
  high->v = 1;
  high->e = {vEdge{.p = low, .w = Complex::one()}, vEdge::zero()};
  ASSERT_EQ(table.lookup(high), high);
  EXPECT_EQ(table.getNumEntries(), 2);
  EXPECT_TRUE(table.possiblyNeedsCollection());
  EXPECT_EQ(errorCode([&] { return table.resize(1); }),
            std::errc::invalid_argument);
  EXPECT_EQ(table.getNumEntries(), 2);
  EXPECT_EQ(value(table.getStats(1)).numEntries, 1);
  EXPECT_EQ(errorCode([&] { return table.getStats(2); }),
            std::errc::result_out_of_range);
  low->mark();
  EXPECT_EQ(table.garbageCollect(), 1);
  EXPECT_EQ(table.getNumEntries(), 1);
  EXPECT_FALSE(table.possiblyNeedsCollection());
  value(table.resize(4));
  EXPECT_EQ(table.getNumEntries(), 1);
  low->unmark();
  EXPECT_EQ(table.garbageCollect(true), 1);
  EXPECT_EQ(table.getNumEntries(), 0);

  auto* fresh = manager.get<vNode>();
  fresh->v = 0;
  fresh->e = {vEdge::one(), vEdge::zero()};
  ASSERT_EQ(table.lookup(fresh), fresh);
  EXPECT_EQ(table.getNumEntries(), 1);
  table.clear();
  EXPECT_EQ(table.getNumEntries(), 0);
  EXPECT_FALSE(table.possiblyNeedsCollection());
}

TEST(DDPackageTest, UniqueTableAllocation) {
  auto dd = value(Package::create(1));

  auto const allocs = dd->vMemoryManager.getStats().numAllocated;
  llvm::outs() << allocs << "\n";
  std::vector<vNode*> nodes{allocs};
  // get all the nodes that are pre-allocated
  for (auto i = 0U; i < allocs; ++i) {
    nodes[i] = dd->vMemoryManager.get<vNode>();
  }

  // trigger new allocation
  const auto* node = dd->vMemoryManager.get<vNode>();
  ASSERT_NE(node, nullptr);
  EXPECT_EQ(dd->vMemoryManager.getStats().numAllocated,
            (1. + MemoryManager::GROWTH_FACTOR) * static_cast<double>(allocs));

  // clearing the unique table should reduce the allocated size to the original
  // size
  dd->vMemoryManager.reset();
  EXPECT_EQ(dd->vMemoryManager.getStats().numAllocated, allocs);
}

TEST(DDPackageTest, SpecialCaseTerminal) {
  auto dd = value(Package::create(2));
  auto const one = vEdge::one();
  for (const auto& options : {
           std::array{true, false, false, false},
           std::array{false, false, false, false},
           std::array{true, true, false, true},
       }) {
    std::string osStorage;
    llvm::raw_string_ostream os(osStorage);

    toDot(one, os, options[0], options[1], options[2], options[3]);
    EXPECT_FALSE(os.str().empty());
  }

  EXPECT_EQ(dd->vUniqueTable.lookup(one.p), one.p);

  auto const zero = vEdge::zero();
  EXPECT_TRUE(value(dd->kronecker(zero, one, 0)).isZeroTerminal());
  EXPECT_TRUE(value(dd->kronecker(one, one, 0)).isOneTerminal());

  EXPECT_EQ(value(one.getValueByPath(0, "")), 1.);
  EXPECT_EQ(value(dd::getValueByIndex(one, 0)), 1.);
  EXPECT_EQ(value(dd::getValueByIndex(mEdge::one(), 0, 0, 0)), 1.);

  EXPECT_EQ(dd->innerProduct(zero, zero), ComplexValue(0.));
  const auto phase = vEdge::terminal(dd->cn.lookup(0., 1.));
  EXPECT_EQ(dd->innerProduct(phase, one), (ComplexValue{0., -1.}));
  EXPECT_EQ(dd->fidelity(phase, one), 1.);
  EXPECT_EQ(value(dd->expectationValue(mEdge::one(), phase)), 1.);
  EXPECT_EQ(value(dd->expectationValue(mEdge::zero(), phase)), 0.);
  const auto x = value(dd->makeGateDD(X_MAT, 0));
  EXPECT_EQ(errorCode([&] { return dd->expectationValue(x, phase); }),
            std::errc::invalid_argument);
}

TEST(DDPackageTest, KroneckerProduct) {
  auto dd = value(Package::create(2));
  auto const x = getDD(TestGate(0, Fixture::X), *dd);
  auto const kronecker = value(dd->kronecker(x, x, 1));
  EXPECT_EQ(kronecker.p->v, 1);
  EXPECT_TRUE(kronecker.p->e[0].isZeroTerminal());
  EXPECT_EQ(kronecker.p->e[0], kronecker.p->e[3]);
  EXPECT_EQ(kronecker.p->e[1], kronecker.p->e[2]);
  EXPECT_EQ(kronecker.p->e[1].p->v, 0);
  EXPECT_TRUE(kronecker.p->e[1].p->e[0].isZeroTerminal());
  EXPECT_EQ(kronecker.p->e[1].p->e[0], kronecker.p->e[1].p->e[3]);
  EXPECT_TRUE(kronecker.p->e[1].p->e[1].isOneTerminal());
  EXPECT_EQ(kronecker.p->e[1].p->e[1], kronecker.p->e[1].p->e[2]);

  auto const kronecker2 = value(dd->kronecker(x, x, 1));
  EXPECT_EQ(kronecker, kronecker2);
}

TEST(DDPackageTest, KroneckerProductVectors) {
  auto dd = value(Package::create(2));
  auto const zeroState = value(makeZeroState(1, *dd));
  auto const kronecker = value(dd->kronecker(zeroState, zeroState, 1));

  auto const expected = value(makeZeroState(2, *dd));
  EXPECT_EQ(kronecker, expected);
}

TEST(DDPackageTest, KroneckerIdentityHandling) {
  auto dd = value(Package::create(3U));
  // create a Hadamard gate on the middle qubit
  auto const h = getDD(TestGate(1U, Fixture::H), *dd);
  // create a single qubit identity
  auto const id = Package::makeIdent();
  // kronecker both DDs
  const auto combined = value(dd->kronecker(h, id, 1));
  const auto matrix = value(dd::getMatrix(combined, dd->qubits()));
  const auto expectedMatrix = CMat{
      {SQRT2_2, 0, 0, 0, SQRT2_2, 0, 0, 0},
      {0, SQRT2_2, 0, 0, 0, SQRT2_2, 0, 0},
      {0, 0, SQRT2_2, 0, 0, 0, SQRT2_2, 0},
      {0, 0, 0, SQRT2_2, 0, 0, 0, SQRT2_2},
      {SQRT2_2, 0, 0, 0, -SQRT2_2, 0, 0, 0},
      {0, SQRT2_2, 0, 0, 0, -SQRT2_2, 0, 0},
      {0, 0, SQRT2_2, 0, 0, 0, -SQRT2_2, 0},
      {0, 0, 0, SQRT2_2, 0, 0, 0, -SQRT2_2},
  };
  EXPECT_EQ(matrix, expectedMatrix);
}

TEST(DDPackageTest, KroneckerRespectsBottomWidthAcrossCalls) {
  auto packageOwner = value(Package::create(4));
  auto& package = *packageOwner;
  const auto top = value(package.makeGateDD(H_MAT, 0));
  const auto topDense = value(dd::getMatrix(top, 1));
  for (const auto& bottom : {
           Package::makeIdent(),
           value(package.makeGateDD(X_MAT, 0)),
       }) {
    for (const size_t width : {1U, 2U, 3U, 2U, 1U}) {
      SCOPED_TRACE(width);
      const auto bottomDense = value(dd::getMatrix(bottom, width));
      const auto result = value(package.kronecker(top, bottom, width));
      const auto actual = value(dd::getMatrix(result, width + 1));
      const auto dim = bottomDense.size();
      for (size_t row = 0; row < actual.size(); ++row) {
        for (size_t col = 0; col < actual.size(); ++col) {
          EXPECT_EQ(actual[row][col], topDense[row / dim][col / dim] *
                                          bottomDense[row % dim][col % dim]);
        }
      }
    }
  }
}

TEST(DDPackageTest, KroneckerRespectsIndexModeAcrossCalls) {
  auto packageOwner = value(Package::create(4));
  auto& package = *packageOwner;
  const auto top = value(package.makeGateDD(H_MAT, 2));
  const auto bottom = value(package.makeGateDD(X_MAT, 0));
  for (const bool shift : {true, false, false, true}) {
    const auto result = value(package.kronecker(top, bottom, 1, shift));
    const auto expected = package.multiply(
        value(package.makeGateDD(H_MAT, shift ? 3 : 2)), bottom);
    EXPECT_EQ(value(dd::getMatrix(result, 4)),
              value(dd::getMatrix(expected, 4)));
  }
}

TEST(DDPackageTest, EmbedsDenseMatricesInOperandOrder) {
  auto packageOwner = value(Package::create(6));
  auto& package = *packageOwner;
  for (const size_t count : {1U, 2U, 3U, 4U}) {
    const std::array<Qubit, 4> wires{4, 1, 5, 2};
    const auto targets = std::span{wires}.first(count);
    const auto dimension = size_t{1} << count;
    std::vector<std::complex<fp>> entries(dimension * dimension);
    for (size_t i = 0; i < entries.size(); ++i) {
      entries[i] = {std::sin(static_cast<fp>(i)),
                    std::cos(static_cast<fp>(2 * i))};
    }
    for (const auto& controls :
         {Controls{}, Controls{{0, Control::Type::Neg}, {3}}}) {
      if (count > 3 && !controls.empty()) {
        continue;
      }
      const auto actual = value(dd::getMatrix(
          value(package.makeGateDD(entries, targets, controls)), 6));
      const auto localIndex = [targets](const size_t index) {
        size_t result = 0;
        for (const auto target : targets) {
          result = (result << 1U) | ((index >> target) & 1U);
        }
        return result;
      };
      size_t targetMask = 0;
      for (const auto target : targets) {
        targetMask |= size_t{1} << target;
      }
      for (size_t row = 0; row < actual.size(); ++row) {
        for (size_t col = 0; col < actual.size(); ++col) {
          const auto active =
              std::ranges::all_of(controls, [col](const auto& control) {
                return ((col >> control.qubit) & 1U) ==
                       static_cast<size_t>(control.type == Control::Type::Pos);
              });
          std::complex<fp> expected{};
          if (!active) {
            expected = row == col ? 1. : 0.;
          } else if (((row ^ col) & ~targetMask) == 0) {
            expected = entries[(localIndex(row) * dimension) + localIndex(col)];
          }
          EXPECT_NEAR(std::abs(actual[row][col] - expected), 0., 1e-12);
        }
      }
    }
  }
}

TEST(DDPackageTest, MatrixViewsValidateDimensionsAndQubits) {
  auto packageOwner = value(Package::create(4));
  auto& package = *packageOwner;
  const std::array scalar{std::complex<fp>{0.25, 0.5}};
  EXPECT_EQ(value(package.makeGateDD(scalar, {})),
            mEdge::terminal(package.cn.lookup(scalar[0])));
  const auto entry = [&scalar](size_t, size_t) { return scalar[0]; };
  EXPECT_TRUE(value(package.makeDDFromMatrix(0, entry)).isOneTerminal());
  EXPECT_EQ(value(package.makeDDFromMatrix(1, entry)),
            value(package.makeGateDD(scalar, {})));
  EXPECT_EQ(errorCode([&] { return package.makeDDFromMatrix(3, entry); }),
            std::errc::invalid_argument);
  EXPECT_EQ(errorCode([&] { return package.makeDDFromMatrix(32, entry); }),
            std::errc::invalid_argument);
  EXPECT_EQ(
      errorCode([&] { return package.makeDDFromMatrix(CMat(32, CVec(32))); }),
      std::errc::invalid_argument);
  const std::array<Qubit, 4> targets{3, 0, 2, 1};
  const std::vector<std::complex<fp>> matrix(256);
  EXPECT_EQ(errorCode([&] { return package.makeGateDD(scalar, targets); }),
            std::errc::invalid_argument);
  EXPECT_EQ(errorCode([&] {
              return package.makeGateDD(matrix, targets, Controls{{0}});
            }),
            std::errc::invalid_argument);
  EXPECT_EQ(
      errorCode([&] { return package.makeGateDD(scalar, {}, Controls{{0}}); }),
      std::errc::invalid_argument);
  const std::array<Qubit, 4> duplicates{3, 0, 2, 2};
  EXPECT_EQ(errorCode([&] { return package.makeGateDD(matrix, duplicates); }),
            std::errc::state_not_recoverable);
  const std::array<Qubit, 4> outside{4, 0, 2, 1};
  EXPECT_EQ(errorCode([&] { return package.makeGateDD(matrix, outside); }),
            std::errc::state_not_recoverable);
  const std::array<Qubit, std::numeric_limits<size_t>::digits> tooMany{};
  EXPECT_EQ(errorCode([&] { return package.makeGateDD(scalar, tooMany); }),
            std::errc::invalid_argument);
  auto emptyOwner = value(Package::create(0));
  auto& empty = *emptyOwner;
  EXPECT_EQ(value(empty.makeGateDD(scalar, {})),
            mEdge::terminal(empty.cn.lookup(scalar[0])));
}

TEST(DDPackageTest, MatrixConstructionRejectsRaggedRows) {
  auto packageOwner = value(Package::create(1));
  auto& package = *packageOwner;
  for (const CMat& matrix : {
           CMat{{1., 0.}, {}},
           CMat{{1., 0.}, {0.}},
           CMat{{1., 0.}, {0., 1., 0.}},
       }) {
    EXPECT_EQ(errorCode([&] { return package.makeDDFromMatrix(matrix); }),
              std::errc::invalid_argument);
  }
}

TEST(DDPackageTest, NormalizationDominantPhaseIsIndependentOfScale) {
  const auto check = []<class Node, template <class> class EdgeType> {
    auto packageOwner = value(Package::create(1));
    auto& package = *packageOwner;
    const auto make = [&package](const ComplexValue second,
                                 const ComplexValue factor) {
      constexpr size_t count = IsVector<Node> ? RADIX : NEDGE;
      std::array<EdgeType<Node>, count> edges{};
      edges.fill(EdgeType<Node>::zero());
      const auto weights = std::array{factor, second * factor};
      for (size_t i = 0; i < weights.size(); ++i) {
        if constexpr (std::is_same_v<EdgeType<Node>, Edge<Node>>) {
          edges[i] = Edge<Node>::terminal(package.cn.lookup(weights[i]));
        } else {
          edges[i] = CachedEdge<Node>::terminal(weights[i]);
        }
      }
      return package.makeDDNode<Node, EdgeType>(0, edges);
    };
    for (const auto second : {
             ComplexValue{-2., 0.},
             ComplexValue{0., 2.},
             ComplexValue{-1.5, 1.5},
         }) {
      const auto reference = make(second, 1.);
      for (const auto factor : {
               ComplexValue{0x1p-24, 0.},
               ComplexValue{0., 0x1p-24},
               ComplexValue{0.5, 0.5},
           }) {
        SCOPED_TRACE(::testing::Message()
                     << ComplexValue::toString(second.r, second.i) << " * "
                     << ComplexValue::toString(factor.r, factor.i));
        const auto scaled = make(second, factor);
        EXPECT_EQ(scaled.p, reference.p);
        const auto expected = static_cast<ComplexValue>(reference.w) * factor;
        const auto actual = static_cast<ComplexValue>(scaled.w);
        EXPECT_NEAR(actual.r, expected.r, RealNumber::eps);
        EXPECT_NEAR(actual.i, expected.i, RealNumber::eps);
      }
    }
    // Tied magnitudes retain the leftmost phase at every input scale.
    for (const auto delta : {0., RealNumber::eps / 4.}) {
      for (const auto scale : {0x1p-24, 1., 64.}) {
        const auto result = make({0., 1. + delta}, scale);
        ASSERT_NE(result.p, nullptr);
        const auto dominant = static_cast<ComplexValue>(result.p->e[0].w);
        EXPECT_GT(dominant.r, 0.);
        EXPECT_DOUBLE_EQ(dominant.i, 0.);
      }
    }
  };
  check.template operator()<vNode, Edge>();
  check.template operator()<vNode, CachedEdge>();
  check.template operator()<mNode, Edge>();
  check.template operator()<mNode, CachedEdge>();
}

TEST(DDPackageTest, BalancedNormalizationBoundsErrorAndSharesWeights) {
  for (const fp scale : {1e-8, 1., 1e8}) {
    for (const fp sign : {1., -1.}) {
      SCOPED_TRACE(::testing::Message() << scale << " * " << sign);
      auto packageOwner = value(Package::create(1));
      auto& package = *packageOwner;
      const ComplexValue first{scale, 0.25 * scale};
      const auto second =
          ComplexValue{scale + (0.75 * RealNumber::eps),
                       (0.25 * scale) - (0.75 * RealNumber::eps)} *
          sign;
      const auto edge = package.makeDDNode<vNode, CachedEdge>(
          0, {vCachedEdge::terminal(first), vCachedEdge::terminal(second)});
      ASSERT_NE(edge.p, nullptr);
      EXPECT_EQ(edge.p->e[0].w.r, package.cn.lookup(SQRT2_2).r);
      EXPECT_EQ(edge.p->e[1].w.r, package.cn.lookup(sign * SQRT2_2).r);
      const auto a = edge.w * static_cast<ComplexValue>(edge.p->e[0].w);
      const auto b = edge.w * static_cast<ComplexValue>(edge.p->e[1].w);
      const auto error = std::hypot(std::hypot(a.r - first.r, a.i - first.i),
                                    std::hypot(b.r - second.r, b.i - second.i));
      EXPECT_LE(error, RealNumber::eps +
                           (16. * std::numeric_limits<fp>::epsilon() * scale));
    }
  }
}

TEST(DDPackageTest, VectorNormalizationCompensatesStoredDominantWeight) {
  const auto check = []<template <class> class EdgeType> {
    for (const auto second : {ComplexValue{4., 0.}, ComplexValue{0., 4.}}) {
      auto packageOwner = value(Package::create(1));
      auto& package = *packageOwner;
      const auto stored = package.cn.lookup(0.8 + (0.75 * RealNumber::eps));
      const auto input = std::array{ComplexValue{3., 0.}, second};
      std::array<EdgeType<vNode>, RADIX> edges{};
      for (size_t i = 0; i < edges.size(); ++i) {
        if constexpr (std::is_same_v<EdgeType<vNode>, vEdge>) {
          edges[i] = vEdge::terminal(package.cn.lookup(input[i]));
        } else {
          edges[i] = vCachedEdge::terminal(input[i]);
        }
      }
      const auto result = package.makeDDNode<vNode, EdgeType>(0, edges);
      ASSERT_NE(result.p, nullptr);
      EXPECT_EQ(result.p->e[1].w.r, stored.r);
      for (size_t i = 0; i < edges.size(); ++i) {
        const auto actual = static_cast<ComplexValue>(result.w) *
                            static_cast<ComplexValue>(result.p->e[i].w);
        EXPECT_NEAR(actual.r, input[i].r,
                    8. * std::numeric_limits<fp>::epsilon());
        EXPECT_NEAR(actual.i, input[i].i,
                    8. * std::numeric_limits<fp>::epsilon());
      }
    }
  };
  check.template operator()<Edge>();
  check.template operator()<CachedEdge>();
}

TEST(DDPackageTest, GroverRetainsCompactAccurateState) {
  constexpr size_t qubits = 20;
  auto packageOwner = value(Package::create(qubits));
  auto& package = *packageOwner;
  auto state = value(makeZeroState(qubits, package));
  const GateMatrix h{SQRT2_2, SQRT2_2, SQRT2_2, -SQRT2_2};
  const GateMatrix x{0., 1., 1., 0.};
  const GateMatrix z{1., 0., 0., -1.};
  Controls controls;
  for (size_t q = 0; q + 1 < qubits; ++q) {
    controls.emplace(static_cast<Qubit>(q));
  }
  const auto apply = [&](const GateMatrix& gate, size_t q,
                         const Controls& gateControls = Controls{}) {
    const auto next = package.multiply(
        value(package.makeGateDD(gate, gateControls, static_cast<Qubit>(q))),
        state);
    package.incRef(next);
    package.decRef(state);
    state = next;
    package.garbageCollect();
  };
  for (size_t q = 0; q < qubits; ++q) {
    apply(h, q);
  }

  // Contract the entire DD against Grover's analytic two-amplitude state.
  // Memoization keeps this check proportional to the reachable DD size.
  using Number = std::complex<fp>;
  using Moments = std::pair<fp, Number>;
  std::unordered_map<const vNode*, Moments> memo;
  const auto moments = [&memo](const auto& visit,
                               const vNode* node) -> Moments {
    if (node == nullptr) {
      return {1., 1.};
    }
    if (const auto it = memo.find(node); it != memo.end()) {
      return it->second;
    }
    Moments result{};
    for (const auto& edge : node->e) {
      if (!edge.w.exactlyZero()) {
        const Number weight{static_cast<std::complex<fp>>(edge.w)};
        const auto [norm, sum] = visit(visit, edge.p);
        result.first += std::norm(weight) * norm;
        result.second += weight * sum;
      }
    }
    memo.emplace(node, result);
    return result;
  };
  const auto dimension = std::ldexp(1., static_cast<int>(qubits));
  const auto theta = std::asin(1. / std::sqrt(dimension));
  const auto iterations =
      static_cast<size_t>(std::numbers::pi_v<fp> / (4 * theta));
  fp maxNormError = 0.;
  fp maxInfidelity = 0.;
  size_t peakNodes = 0;
  for (size_t k = 1; k <= iterations; ++k) {
    apply(z, qubits - 1, controls);
    for (size_t q = 0; q < qubits; ++q) {
      apply(h, q);
    }
    for (size_t q = 0; q < qubits; ++q) {
      apply(x, q);
    }
    apply(z, qubits - 1, controls);
    for (size_t q = 0; q < qubits; ++q) {
      apply(x, q);
    }
    for (size_t q = 0; q < qubits; ++q) {
      apply(h, q);
    }
    memo.clear();
    const auto [nodeNorm, nodeSum] = moments(moments, state.p);
    const Number root{static_cast<std::complex<fp>>(state.w)};
    const auto norm = std::norm(root) * nodeNorm;
    const Number marked{
        value(state.getValueByPath(qubits, std::string(qubits, '1'))),
    };
    const auto angle = static_cast<fp>((2 * k) + 1) * theta;
    const auto overlap =
        std::sin(angle) * marked +
        std::cos(angle) / std::sqrt(dimension - 1) * (root * nodeSum - marked);
    maxNormError = std::max(maxNormError, std::abs(norm - 1));
    maxInfidelity =
        std::max(maxInfidelity, std::abs((std::norm(overlap) / norm) - 1));
    peakNodes = std::max(peakNodes, memo.size());
  }
  EXPECT_LT(maxNormError, 1e-10);
  EXPECT_LT(maxInfidelity, 1e-12);
  EXPECT_LE(peakNodes, 4 * qubits * qubits);
  package.decRef(state);
}

TEST(DDPackageTest, NearZeroNormalize) {
  auto dd = value(Package::create(2));
  const fp nearZero = RealNumber::eps / 10;
  vEdge ve{};
  ve.p = dd->vMemoryManager.get<vNode>();
  ve.p->v = 1;
  ve.w = Complex::one();
  std::array<vCachedEdge, RADIX> edges{};
  for (auto& edge : edges) {
    edge.p = dd->vMemoryManager.get<vNode>();
    edge.p->v = 0;
    edge.w = nearZero;
    edge.p->e = {vEdge::one(), vEdge::one()};
  }
  auto const veNormalizedCached =
      dd::normalize(ve.p, edges, dd->vMemoryManager, dd->cn);
  EXPECT_EQ(veNormalizedCached, vCachedEdge::zero());

  std::array<vEdge, RADIX> edges2{};
  for (auto& edge : edges2) {
    edge.p = dd->vMemoryManager.get<vNode>();
    edge.p->v = 0;
    edge.w = dd->cn.lookup(nearZero);
    edge.p->e = {vEdge::one(), vEdge::one()};
  }
  auto const veNormalized =
      dd::normalize(ve.p, edges2, dd->vMemoryManager, dd->cn);
  EXPECT_TRUE(veNormalized.isZeroTerminal());

  mEdge me{};
  me.p = dd->mMemoryManager.get<mNode>();
  me.p->v = 1;
  me.w = Complex::one();
  std::array<mCachedEdge, NEDGE> edges3{};
  for (auto& edge : edges3) {
    edge.p = dd->mMemoryManager.get<mNode>();
    edge.p->v = 0;
    edge.w = nearZero;
    edge.p->e = {mEdge::one(), mEdge::one(), mEdge::one(), mEdge::one()};
  }
  auto const meNormalizedCached =
      dd::normalize(me.p, edges3, dd->mMemoryManager, dd->cn);
  EXPECT_EQ(meNormalizedCached, mCachedEdge::zero());

  me.p = dd->mMemoryManager.get<mNode>();
  std::array<mEdge, 4> edges4{};
  for (auto& edge : edges4) {
    edge.p = dd->mMemoryManager.get<mNode>();
    edge.p->v = 0;
    edge.w = dd->cn.lookup(nearZero, 0.);
    edge.p->e = {mEdge::one(), mEdge::one(), mEdge::one(), mEdge::one()};
  }
  auto const meNormalized =
      dd::normalize(me.p, edges4, dd->mMemoryManager, dd->cn);
  EXPECT_TRUE(meNormalized.isZeroTerminal());
}

TEST(DDPackageTest, DestructiveMeasurementAll) {
  auto dd = value(Package::create(4));
  auto const hGate0 = getDD(TestGate(0, Fixture::H), *dd);
  auto const hGate1 = getDD(TestGate(1, Fixture::H), *dd);
  auto const plusMatrix = dd->multiply(hGate0, hGate1);
  auto const zeroState = value(makeZeroState(2, *dd));
  auto plusState = dd->multiply(plusMatrix, zeroState);
  dd->incRef(plusState);

  std::mt19937_64 mt{0}; // NOLINT(ms

  const CVec vBefore = value(dd::getVector(plusState));

  ASSERT_EQ(vBefore[0], vBefore[1]);
  ASSERT_EQ(vBefore[0], vBefore[2]);
  ASSERT_EQ(vBefore[0], vBefore[3]);

  const std::string m = value(dd->measureAll(plusState, true, mt));

  const CVec vAfter = value(dd::getVector(plusState));
  const int i = std::stoi(m, nullptr, 2);

  ASSERT_EQ(vAfter[static_cast<std::size_t>(i)], 1.);
}

TEST(DDPackageTest, MeasurementProbabilitiesMatchDenseState) {
  auto dd = value(Package::create(2));
  for (const CVec& amplitudes : {
           CVec{0.5, 0.5, 0.5, 0.5},
           CVec{{0., 0.5}, 0.5, 0., SQRT2_2},
           CVec{1., 0., 0., 1.},
       }) {
    const auto state = value(makeStateFromVector(amplitudes, *dd));
    for (Qubit qubit = 0; qubit < 2; ++qubit) {
      std::array<fp, 2> expected{};
      for (size_t i = 0; i < amplitudes.size(); ++i) {
        expected[(i >> qubit) & 1U] += std::norm(amplitudes[i]);
      }
      const auto [zero, one] =
          Package::determineMeasurementProbabilities(state, qubit);
      EXPECT_NEAR(zero, expected[0], 1e-12);
      EXPECT_NEAR(one, expected[1], 1e-12);
    }
    dd->decRef(state);
  }
}

TEST(DDPackageTest, DestructiveMeasurementOne) {
  auto dd = value(Package::create(4));
  auto const hGate0 = getDD(TestGate(0, Fixture::H), *dd);
  auto const hGate1 = getDD(TestGate(1, Fixture::H), *dd);
  auto const plusMatrix = dd->multiply(hGate0, hGate1);
  auto const zeroState = value(makeZeroState(2, *dd));
  auto plusState = dd->multiply(plusMatrix, zeroState);
  dd->incRef(plusState);

  std::mt19937_64 mt{0}; // NOLINT(cert-msc51-cpp)

  const char m = value(dd->measureOneCollapsing(plusState, 0, mt));
  const CVec vAfter = value(dd::getVector(plusState));

  ASSERT_EQ(m, '0');
  ASSERT_EQ(vAfter[0], SQRT2_2);
  ASSERT_EQ(vAfter[2], SQRT2_2);
  ASSERT_EQ(vAfter[1], 0.);
  ASSERT_EQ(vAfter[3], 0.);
}

TEST(DDPackageTest, CollapsingMeasurementPreservesComplexAmplitudes) {
  auto packageOwner = value(Package::create(3));
  auto& package = *packageOwner;
  for (const std::complex<fp> phase :
       {std::complex<fp>{1., 0.}, {0., 1.}, {-1., 0.}}) {
    CVec amplitudes{
        0., {0.25, 0.25}, {-0.5, 0.5}, 0., {0.25, -0.25}, 0., 0.5, 0.,
    };
    for (auto& amplitude : amplitudes) {
      amplitude *= phase;
    }
    const auto original = value(makeStateFromVector(amplitudes, package));
    for (Qubit qubit = 0; qubit < 3; ++qubit) {
      for (const bool measureZero : {true, false}) {
        fp probability = 0.;
        for (size_t i = 0; i < amplitudes.size(); ++i) {
          if (((i >> qubit) & 1U) == (measureZero ? 0U : 1U)) {
            probability += std::norm(amplitudes[i]);
          }
        }
        auto state = original;
        package.incRef(state);
        package.performCollapsingMeasurement(state, qubit, probability,
                                             measureZero);
        const auto actual = value(dd::getVector(state));
        for (size_t i = 0; i < amplitudes.size(); ++i) {
          const auto expected = ((i >> qubit) & 1U) == (measureZero ? 0U : 1U)
                                    ? amplitudes[i] / std::sqrt(probability)
                                    : std::complex<fp>{};
          EXPECT_NEAR(std::abs(actual[i] - expected), 0., 1e-12);
        }
        package.decRef(state);
      }
    }
    package.decRef(original);
    package.garbageCollect(true);
    EXPECT_EQ(package.vUniqueTable.getNumEntries(), 0);
  }
}

TEST(DDPackageTest, FullMeasurementPreservesBitOrder) {
  auto packageOwner = value(Package::create(17));
  auto& package = *packageOwner;
  std::vector<bool> bits(17);
  bits[0] = bits[5] = bits[16] = true;
  auto state = value(makeBasisState(17, bits, package));
  std::string expected(17, '0');
  expected[0] = expected[11] = expected[16] = '1';
  std::mt19937_64 actualRng(17);
  for (const bool collapse : {false, true}) {
    EXPECT_EQ(value(package.measureAll(state, collapse, actualRng)), expected);
    EXPECT_EQ(value(dd::getValueByIndex(state, (1U << 16U) | (1U << 5U) | 1U)),
              1.);
  }
  package.decRef(state);
}

TEST(DDPackageTest, ExportPolarPhaseFormatted) {
  std::string phaseStringStorage;
  llvm::raw_string_ostream phaseString(phaseStringStorage);

  // zero case
  printPhaseFormatted(phaseString, 0);
  EXPECT_STREQ(phaseString.str().c_str(), "ℯ(iπ 0)");
  phaseString.str().clear();

  // one cases
  printPhaseFormatted(phaseString, 0.5 * PI);
  EXPECT_STREQ(phaseString.str().c_str(), "ℯ(iπ/2)");
  phaseString.str().clear();

  printPhaseFormatted(phaseString, -0.5 * PI);
  EXPECT_STREQ(phaseString.str().c_str(), "ℯ(-iπ/2)");
  phaseString.str().clear();

  printPhaseFormatted(phaseString, PI);
  EXPECT_STREQ(phaseString.str().c_str(), "ℯ(iπ)");
  phaseString.str().clear();

  printPhaseFormatted(phaseString, -PI);
  EXPECT_STREQ(phaseString.str().c_str(), "ℯ(-iπ)");
  phaseString.str().clear();

  // 1/sqrt(2) cases
  printPhaseFormatted(phaseString, SQRT2_2 * PI);
  EXPECT_STREQ(phaseString.str().c_str(), "ℯ(iπ/√2)");
  phaseString.str().clear();

  printPhaseFormatted(phaseString, 2 * SQRT2_2 * PI);
  EXPECT_STREQ(phaseString.str().c_str(), "ℯ(iπ 2/√2)");
  phaseString.str().clear();

  printPhaseFormatted(phaseString, 0.5 * SQRT2_2 * PI);
  EXPECT_STREQ(phaseString.str().c_str(), "ℯ(iπ/(2√2))");
  phaseString.str().clear();

  printPhaseFormatted(phaseString, 0.75 * SQRT2_2 * PI);
  EXPECT_STREQ(phaseString.str().c_str(), "ℯ(iπ 3/(4√2))");
  phaseString.str().clear();

  // pi cases mhhh pie
  printPhaseFormatted(phaseString, PI);
  EXPECT_STREQ(phaseString.str().c_str(), "ℯ(iπ)");
  phaseString.str().clear();

  printPhaseFormatted(phaseString, 2 * PI);
  EXPECT_STREQ(phaseString.str().c_str(), "ℯ(iπ 2)");
  phaseString.str().clear();

  printPhaseFormatted(phaseString, 0.5 * PI);
  EXPECT_STREQ(phaseString.str().c_str(), "ℯ(iπ/2)");
  phaseString.str().clear();

  printPhaseFormatted(phaseString, 0.75 * PI);
  EXPECT_STREQ(phaseString.str().c_str(), "ℯ(iπ 3/4)");
  phaseString.str().clear();

  printPhaseFormatted(phaseString, 0.25 * PI);
  EXPECT_STREQ(phaseString.str().c_str(), "ℯ(iπ/4)");
  phaseString.str().clear();

  // general case
  printPhaseFormatted(phaseString, 0.12345 * PI);
  EXPECT_STREQ(phaseString.str().c_str(), "ℯ(iπ 0.12345)");
  phaseString.str().clear();
}

TEST(DDPackageTest, BasicNumericStabilityTest) {
  using limits = std::numeric_limits<fp>;
  EXPECT_EQ(SQRT2_2, std::sqrt(0.5));

  auto dd = value(Package::create(1));
  auto const state = value(makeZeroState(1, *dd));
  auto const h = getDD(TestGate(0, Fixture::H), *dd);
  auto const state1 = dd->multiply(h, state);
  auto const z = getDD(TestGate(0, Fixture::Z), *dd);
  auto const result = dd->multiply(z, state1);

  const auto topWeight = result.w.toString(false, limits::max_digits10);
  const auto leftWeight =
      result.p->e[0].w.toString(false, limits::max_digits10);
  const auto rightWeight =
      result.p->e[1].w.toString(false, limits::max_digits10);
  llvm::outs() << topWeight << " | " << leftWeight << " | " << rightWeight
               << "\n";
  EXPECT_EQ(topWeight, "1");
  EXPECT_EQ(leftWeight, std::format("{:.{}g}", SQRT2_2, limits::max_digits10));
  EXPECT_EQ(rightWeight,
            std::format("{:.{}g}", -SQRT2_2, limits::max_digits10));
}

TEST(DDPackageTest, NormalizationNumericStabilityTest) {
  auto dd = value(Package::create(1));
  const auto phaseMatrix = [](const fp angle) {
    return GateMatrix{1, 0, 0, std::polar(1., angle)};
  };
  for (std::size_t x = 23; x <= 50; ++x) {
    const auto lambda = PI / static_cast<fp>(1ULL << x);
    auto const p = value(dd->makeGateDD(phaseMatrix(lambda), 0));
    auto const pdag = value(dd->makeGateDD(phaseMatrix(-lambda), 0));
    auto const result = dd->multiply(p, pdag);
    EXPECT_TRUE(dd::isIdentity(result));
    dd->cUniqueTable.clear();
    dd->cMemoryManager.reset();
  }
}

TEST(DDPackageTest, FidelityOfMeasurementOutcomes) {
  const auto dd = value(Package::create(3));

  const auto hGate = getDD(TestGate(2, Fixture::H), *dd);
  const auto cxGate1 = getDD(TestGate(Control{2}, 1, Fixture::X), *dd);
  const auto cxGate2 = getDD(TestGate(Control{1}, 0, Fixture::X), *dd);
  const auto zeroState = value(makeZeroState(3, *dd));

  const auto ghzState = dd->multiply(
      cxGate2, dd->multiply(cxGate1, dd->multiply(hGate, zeroState)));

  SparsePVec probs{};
  probs[0] = 0.5;
  probs[7] = 0.5;
  const auto fidelity =
      value(Package::fidelityOfMeasurementOutcomes(ghzState, probs));
  EXPECT_NEAR(fidelity, 1.0, RealNumber::eps);
}

TEST(DDPackageTest, MeasurementFidelityValidatesWidthAndPermutation) {
  const auto fidelity = [](const vEdge& state, const SparsePVec& probs,
                           const Permutation& permutation = {}) {
    return value(
        Package::fidelityOfMeasurementOutcomes(state, probs, permutation));
  };
  EXPECT_EQ(fidelity(vEdge::one(), {{0, 1.}}), 1.);
  EXPECT_EQ(fidelity(vEdge::zero(), {{0, 1.}}), 0.);
  constexpr size_t width = std::numeric_limits<size_t>::digits;
  auto package = value(Package::create(width + 1));
  EXPECT_EQ(fidelity(value(makeZeroState(width, *package)), {{0, 1.}}), 1.);
  const auto wide = value(makeZeroState(width + 1, *package));
  EXPECT_EQ(errorCode([&] {
              return Package::fidelityOfMeasurementOutcomes(wide, {{0, 1.}});
            }),
            std::errc::result_out_of_range);
  const auto state =
      value(makeBasisState(2, std::vector<bool>{true, false}, *package));
  EXPECT_EQ(fidelity(state, {{2, 1.}}, {{0, 1}, {1, 0}}), 1.);
  for (const auto& permutation : {Permutation{{2, 0}}, Permutation{{0, 1}}}) {
    EXPECT_EQ(errorCode([&] {
                return Package::fidelityOfMeasurementOutcomes(state, {{0, 1.}},
                                                              permutation);
              }),
              std::errc::result_out_of_range);
  }
}

TEST(DDPackageTest, CloseToIdentity) {
  auto dd = value(Package::create(3));
  auto const id = Package::makeIdent();
  EXPECT_TRUE(Package::isCloseToIdentity(id));
  mEdge close{};
  close.p = id.p;
  close.w = dd->cn.lookup(1e-11, 0);
  auto const id2 =
      dd->makeDDNode(1, std::array{id, mEdge::zero(), mEdge::zero(), close});
  EXPECT_TRUE(Package::isCloseToIdentity(id2));

  auto const noId =
      dd->makeDDNode(1, std::array{mEdge::zero(), id, mEdge::zero(), close});
  EXPECT_FALSE(Package::isCloseToIdentity(noId));

  mEdge notClose{};
  notClose.p = id.p;
  notClose.w = dd->cn.lookup(1e-9, 0);
  auto const noId2 = dd->makeDDNode(
      1, std::array{notClose, mEdge::zero(), mEdge::zero(), close});
  EXPECT_FALSE(Package::isCloseToIdentity(noId2));

  auto const noId3 = dd->makeDDNode(
      1, std::array{close, mEdge::zero(), mEdge::zero(), notClose});
  EXPECT_FALSE(Package::isCloseToIdentity(noId3));

  auto const notClose2 = dd->makeDDNode(
      0, std::array{mEdge::zero(), mEdge::one(), mEdge::one(), mEdge::zero()});
  auto const notClose3 = dd->makeDDNode(
      1, std::array{notClose2, mEdge::zero(), mEdge::zero(), notClose2});
  EXPECT_FALSE(Package::isCloseToIdentity(notClose3));
}

TEST(DDPackageTest, CloseToIdentityUsesAmplitudeTolerance) {
  auto dd = value(Package::create(1));
  for (const auto tol : {1e-6, 1e-8, 1e-10}) {
    SCOPED_TRACE(tol);
    for (const auto successor : {1U, 2U, 3U}) {
      SCOPED_TRACE(successor);
      for (const auto factor : {0.5, 2.0}) {
        SCOPED_TRACE(factor);
        for (const auto imaginary : {false, true}) {
          SCOPED_TRACE(imaginary);
          auto edges = std::array{
              mEdge::one(),
              mEdge::zero(),
              mEdge::zero(),
              mEdge::one(),
          };
          const auto amplitude = factor * tol;
          edges[successor].w = dd->cn.lookup(imaginary ? 0.0 : amplitude,
                                             imaginary ? amplitude : 0.0);
          const auto matrix = dd->makeDDNode(0, edges);
          EXPECT_EQ(Package::isCloseToIdentity(matrix, tol), factor < 1.0);
          EXPECT_EQ(Package::isCloseToIdentity(matrix, tol, {}, false),
                    successor == 3U || factor < 1.0);
          EXPECT_TRUE(Package::isCloseToIdentity(matrix, tol, {true}, false));
        }
      }
    }
  }
}

TEST(DDPackageTest, CloseToIdentityUsesComplexDistance) {
  auto dd = value(Package::create(1));
  for (const auto tol : {1e-6, 1e-8, 1e-10}) {
    SCOPED_TRACE(tol);
    for (const auto successor : {0U, 3U}) {
      SCOPED_TRACE(successor);
      for (const auto& [offset, accepted] : {
               std::pair{ComplexValue{-0.6, 0.6}, true},
               std::pair{ComplexValue{-0.4, 0.95}, false},
           }) {
        SCOPED_TRACE(accepted);
        for (const auto sign : {-1.0, 1.0}) {
          SCOPED_TRACE(sign);
          auto edges = std::array{
              mEdge::one(),
              mEdge::zero(),
              mEdge::zero(),
              mEdge::one(),
          };
          edges[successor].w =
              dd->cn.lookup(1.0 + (offset.r * tol), sign * offset.i * tol);
          const auto matrix = dd->makeDDNode(0, edges);
          EXPECT_EQ(Package::isCloseToIdentity(matrix, tol), accepted);
          EXPECT_TRUE(Package::isCloseToIdentity(matrix, tol, {}, false));
          EXPECT_TRUE(Package::isCloseToIdentity(matrix, tol, {true}));
        }
      }
    }
  }
}

TEST(DDPackageTest, CloseToIdentityWithGarbageAtTheBeginning) {
  constexpr fp tol = 1.0E-10;
  constexpr auto nqubits = 3U;
  auto dd = value(Package::create(nqubits));
  auto const controlledSwapGate =
      getDD(TestGate(Controls{1}, Targets{0, 2}, Fixture::SWAP), *dd);
  auto const hGate = getDD(TestGate(0, Fixture::H), *dd);
  auto const zGate = getDD(TestGate(2, Fixture::Z), *dd);
  auto const xGate = getDD(TestGate(1, Fixture::X), *dd);
  auto const controlledHGate = getDD(TestGate(Controls{1}, 0, Fixture::H), *dd);

  auto const c1 = dd->multiply(
      controlledSwapGate,
      dd->multiply(hGate, dd->multiply(zGate, controlledSwapGate)));
  auto const c2 = dd->multiply(controlledHGate, xGate);

  auto const c1MultipliedWithC2 = dd->multiply(c1, dd->conjugateTranspose(c2));

  EXPECT_TRUE(Package::isCloseToIdentity(c1MultipliedWithC2, tol,
                                         {false, true, true}, false));
  EXPECT_FALSE(Package::isCloseToIdentity(c1MultipliedWithC2, tol,
                                          {false, false, true}, false));
}

TEST(DDPackageTest, CloseToIdentityWithGarbageAtTheEnd) {
  constexpr fp tol = 1.0E-10;
  constexpr auto nqubits = 3U;
  const auto dd = value(Package::create(nqubits));

  const auto controlledSwapGate =
      getDD(TestGate(Controls{1}, Targets{0, 2}, Fixture::SWAP), *dd);
  const auto xGate = getDD(TestGate(1, Fixture::X), *dd);

  const auto hGate2 = getDD(TestGate(2, Fixture::H), *dd);
  const auto zGate2 = getDD(TestGate(0, Fixture::Z), *dd);
  const auto controlledHGate2 =
      getDD(TestGate(Controls{1}, 2, Fixture::H), *dd);

  const auto c3 = dd->multiply(
      controlledSwapGate,
      dd->multiply(hGate2, dd->multiply(zGate2, controlledSwapGate)));
  const auto c4 = dd->multiply(controlledHGate2, xGate);

  const auto c3MultipliedWithC4 = dd->multiply(c3, dd->conjugateTranspose(c4));

  EXPECT_FALSE(Package::isCloseToIdentity(c3MultipliedWithC4, tol,
                                          {false, true, true}, false));
  EXPECT_FALSE(Package::isCloseToIdentity(c3MultipliedWithC4, tol,
                                          {true, false, true}, false));
  EXPECT_TRUE(Package::isCloseToIdentity(c3MultipliedWithC4, tol,
                                         {true, true, false}, false));
}

TEST(DDPackageTest, CloseToIdentityWithGarbageInTheMiddle) {
  constexpr fp tol = 1.0E-10;
  constexpr auto nqubits = 3U;
  const auto dd = value(Package::create(nqubits));

  const auto zGate = getDD(TestGate(2, Fixture::Z), *dd);

  const auto controlledSwapGate3 =
      getDD(TestGate(Controls{0}, Targets{1, 2}, Fixture::SWAP), *dd);
  const auto hGate3 = getDD(TestGate(1, Fixture::H), *dd);
  const auto xGate3 = getDD(TestGate(0, Fixture::X), *dd);
  const auto controlledHGate3 =
      getDD(TestGate(Controls{0}, 1, Fixture::H), *dd);

  const auto c5 = dd->multiply(
      controlledSwapGate3,
      dd->multiply(hGate3, dd->multiply(zGate, controlledSwapGate3)));
  const auto c6 = dd->multiply(controlledHGate3, xGate3);

  const auto c5MultipliedWithC6 = dd->multiply(c5, dd->conjugateTranspose(c6));

  EXPECT_FALSE(Package::isCloseToIdentity(c5MultipliedWithC6, tol,
                                          {false, true, true}, false));
  EXPECT_FALSE(Package::isCloseToIdentity(c5MultipliedWithC6, tol,
                                          {true, true, false}, false));
  EXPECT_TRUE(Package::isCloseToIdentity(c5MultipliedWithC6, tol,
                                         {true, false, true}, false));
}

TEST(DDPackageTest, stateFromVectorBell) {
  const auto dd = value(Package::create(2));
  const auto v = std::vector<std::complex<fp>>{SQRT2_2, 0, 0, SQRT2_2};
  const auto s = value(makeStateFromVector(v, *dd));
  ASSERT_NE(s.p, nullptr);
  EXPECT_EQ(s.p->v, 1);
  EXPECT_EQ(s.p->e[0].w.r->value, SQRT2_2);
  EXPECT_EQ(s.p->e[0].w.i->value, 0);
  EXPECT_EQ(s.p->e[1].w.r->value, SQRT2_2);
  EXPECT_EQ(s.p->e[1].w.i->value, 0);
  ASSERT_NE(s.p->e[0].p, nullptr);
  EXPECT_EQ(s.p->e[0].p->e[0].w.r->value, 1);
  EXPECT_EQ(s.p->e[0].p->e[0].w.i->value, 0);
  EXPECT_EQ(s.p->e[0].p->e[1].w.r->value, 0);
  EXPECT_EQ(s.p->e[0].p->e[1].w.i->value, 0);
  ASSERT_NE(s.p->e[1].p, nullptr);
  EXPECT_EQ(s.p->e[1].p->e[0].w.r->value, 0);
  EXPECT_EQ(s.p->e[1].p->e[0].w.i->value, 0);
  EXPECT_EQ(s.p->e[1].p->e[1].w.r->value, 1);
  EXPECT_EQ(s.p->e[1].p->e[1].w.i->value, 0);
}

TEST(DDPackageTest, stateFromVectorEmpty) {
  auto dd = value(Package::create(1));
  auto const v = std::vector<std::complex<fp>>{};
  EXPECT_TRUE(value(makeStateFromVector(v, *dd)).isOneTerminal());
}

TEST(DDPackageTest, stateFromVectorNoPowerOfTwo) {
  auto dd = value(Package::create(3));
  auto const v = std::vector<std::complex<fp>>{1, 2, 3, 4, 5};
  EXPECT_EQ(errorCode([&] { return makeStateFromVector(v, *dd); }),
            std::errc::invalid_argument);
}

TEST(DDPackageTest, stateFromScalar) {
  const auto dd = value(Package::create(1));
  const auto s = value(makeStateFromVector({1}, *dd));
  EXPECT_TRUE(s.isTerminal());
  EXPECT_EQ(s.w.r->value, 1);
  EXPECT_EQ(s.w.i->value, 0);
}

TEST(DDPackageTest, expectationValueGlobalOperators) {
  constexpr Qubit maxQubits = 3;
  const auto dd = value(Package::create(maxQubits));
  for (Qubit nrQubits = 1; nrQubits < maxQubits + 1; ++nrQubits) {
    const auto zeroState = value(makeZeroState(nrQubits, *dd));

    // Definition global operators
    const auto singleSiteX = getDD(TestGate(0, Fixture::X), *dd);
    auto globalX = singleSiteX;

    const auto singleSiteZ = getDD(TestGate(0, Fixture::Z), *dd);
    auto globalZ = singleSiteZ;

    const auto singleSiteHadamard = getDD(TestGate(0, Fixture::H), *dd);
    auto globalHadamard = singleSiteHadamard;

    for (Qubit i = 1; i < nrQubits; ++i) {
      globalX = value(dd->kronecker(globalX, singleSiteX, 1));
      globalZ = value(dd->kronecker(globalZ, singleSiteZ, 1));
      globalHadamard =
          value(dd->kronecker(globalHadamard, singleSiteHadamard, 1));
    }

    // Global Expectation values
    EXPECT_EQ(value(dd->expectationValue(globalX, zeroState)), 0);
    EXPECT_EQ(value(dd->expectationValue(globalZ, zeroState)), 1);
    EXPECT_EQ(value(dd->expectationValue(globalHadamard, zeroState)),
              std::pow(SQRT2_2, nrQubits));
  }
}

TEST(DDPackageTest, expectationValueLocalOperators) {
  constexpr Qubit maxQubits = 3;
  const auto dd = value(Package::create(maxQubits));
  for (Qubit nrQubits = 1; nrQubits < maxQubits + 1; ++nrQubits) {
    const auto zeroState = value(makeZeroState(nrQubits, *dd));

    // Local expectation values at each site
    for (Qubit site = 0; site < nrQubits - 1; ++site) {
      // Definition local operators
      auto const xGate = getDD(TestGate(site, Fixture::X), *dd);
      auto const zGate = getDD(TestGate(site, Fixture::Z), *dd);
      auto const hadamard = getDD(TestGate(site, Fixture::H), *dd);

      EXPECT_EQ(value(dd->expectationValue(xGate, zeroState)), 0);
      EXPECT_EQ(value(dd->expectationValue(zGate, zeroState)), 1);
      EXPECT_EQ(value(dd->expectationValue(hadamard, zeroState)), SQRT2_2);
    }
  }
}

TEST(DDPackageTest, ExpectationValueRejectsLargerObservable) {
  constexpr auto nrQubits = 2U;

  const auto dd = value(Package::create(nrQubits));
  const auto zeroState = value(makeZeroState(nrQubits - 1, *dd));
  const auto xGate = getDD(TestGate(1, Fixture::X), *dd);

  EXPECT_EQ(errorCode([&] { return dd->expectationValue(xGate, zeroState); }),
            std::errc::invalid_argument);
}

TEST(DDPackageTest, DDFromSingleQubitMatrix) {
  const auto inputMatrix = CMat{{SQRT2_2, SQRT2_2}, {SQRT2_2, -SQRT2_2}};

  constexpr auto nrQubits = 1U;
  const auto dd = value(Package::create(nrQubits));
  const auto matDD = value(dd->makeDDFromMatrix(inputMatrix));
  const auto outputMatrix = value(dd::getMatrix(matDD, dd->qubits()));

  EXPECT_EQ(inputMatrix, outputMatrix);
}

TEST(DDPackageTest, DDFromTwoQubitMatrix) {
  const auto inputMatrix =
      CMat{{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 0, 1}, {0, 0, 1, 0}};

  constexpr auto nrQubits = 2U;
  const auto dd = value(Package::create(nrQubits));
  const auto matDD = value(dd->makeDDFromMatrix(inputMatrix));
  const auto outputMatrix = value(dd::getMatrix(matDD, dd->qubits()));

  EXPECT_EQ(inputMatrix, outputMatrix);
}

TEST(DDPackageTest, DDFromTwoQubitAsymmetricalMatrix) {
  const auto inputMatrix = CMat{
      {SQRT2_2, SQRT2_2, 0, 0},
      {-SQRT2_2, SQRT2_2, 0, 0},
      {0, 0, SQRT2_2, -SQRT2_2},
      {0, 0, SQRT2_2, SQRT2_2},
  };

  constexpr auto nrQubits = 2U;
  const auto dd = value(Package::create(nrQubits));
  const auto matDD = value(dd->makeDDFromMatrix(inputMatrix));
  const auto outputMatrix = value(dd::getMatrix(matDD, dd->qubits()));

  EXPECT_EQ(inputMatrix, outputMatrix);
}

TEST(DDPackageTest, DDFromThreeQubitMatrix) {
  const auto inputMatrix = CMat{
      {1, 0, 0, 0, 0, 0, 0, 0}, {0, 1, 0, 0, 0, 0, 0, 0},
      {0, 0, 1, 0, 0, 0, 0, 0}, {0, 0, 0, 1, 0, 0, 0, 0},
      {0, 0, 0, 0, 1, 0, 0, 0}, {0, 0, 0, 0, 0, 1, 0, 0},
      {0, 0, 0, 0, 0, 0, 0, 1}, {0, 0, 0, 0, 0, 0, 1, 0},
  };

  constexpr auto nrQubits = 3U;
  const auto dd = value(Package::create(nrQubits));
  const auto matDD = value(dd->makeDDFromMatrix(inputMatrix));

  const auto outputMatrix = value(dd::getMatrix(matDD, dd->qubits()));

  EXPECT_EQ(inputMatrix, outputMatrix);
}

TEST(DDPackageTest, DDFromEmptyMatrix) {
  const auto inputMatrix = CMat{};

  constexpr auto nrQubits = 3U;
  const auto dd = value(Package::create(nrQubits));
  EXPECT_TRUE(value(dd->makeDDFromMatrix(inputMatrix)).isOneTerminal());
}

TEST(DDPackageTest, DDFromNonPowerOfTwoMatrix) {
  auto const inputMatrix = CMat{{0, 1, 2}, {3, 4, 5}, {6, 7, 8}};

  constexpr auto nrQubits = 3U;
  const auto dd = value(Package::create(nrQubits));
  EXPECT_EQ(errorCode([&] { return dd->makeDDFromMatrix(inputMatrix); }),
            std::errc::invalid_argument);
}

TEST(DDPackageTest, DDFromNonSquareMatrix) {
  const auto inputMatrix = CMat{{0, 1, 2, 3}, {4, 5, 6, 7}};

  constexpr auto nrQubits = 3U;
  const auto dd = value(Package::create(nrQubits));
  EXPECT_EQ(errorCode([&] { return dd->makeDDFromMatrix(inputMatrix); }),
            std::errc::invalid_argument);
}

TEST(DDPackageTest, DDFromSingleElementMatrix) {
  const auto inputMatrix = CMat{{1}};

  constexpr auto nrQubits = 1U;
  const auto dd = value(Package::create(nrQubits));

  EXPECT_TRUE(value(dd->makeDDFromMatrix(inputMatrix)).isOneTerminal());
}

constexpr TwoQubitGateMatrix CX_MAT{
    {{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 0, 1}, {0, 0, 1, 0}},
};
constexpr TwoQubitGateMatrix CZ_MAT{
    {{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, -1}},
};

TEST(DDPackageTest, TwoQubitControlledGateDDConstruction) {
  constexpr auto nrQubits = 5U;
  const auto dd = value(Package::create(nrQubits));

  const auto gateMatrices =
      std::vector{std::pair{X_MAT, CX_MAT}, std::pair{Z_MAT, CZ_MAT}};

  // For every combination of control and target, test that the DD created by
  // makeTwoQubitGateDD is equal to the DD created by makeGateDD. This should
  // cover every scenario of the makeTwoQubitGateDD function.
  for (const auto& [gateMatrix, controlledGateMatrix] : gateMatrices) {
    for (Qubit control = 0; control < nrQubits; ++control) {
      for (Qubit target = 0; target < nrQubits; ++target) {
        if (control == target) {
          continue;
        }
        const auto controlledGateDD = value(
            dd->makeTwoQubitGateDD(controlledGateMatrix, control, target));
        const auto gateDD =
            value(dd->makeGateDD(gateMatrix, Control{control}, target));
        EXPECT_EQ(controlledGateDD, gateDD);
      }
    }
  }
}

TEST(DDPackageTest, TwoQubitControlledGateDDConstructionNegativeControls) {
  constexpr auto nrQubits = 5U;
  const auto dd = value(Package::create(nrQubits));

  const auto gateMatrices =
      std::vector{std::pair{X_MAT, CX_MAT}, std::pair{Z_MAT, CZ_MAT}};

  // For every combination of controls, control type, and target, test that the
  // DD created by makeTwoQubitGateDD is equal to the DD created by makeGateDD.
  for (const auto& [gateMatrix, controlledGateMatrix] : gateMatrices) {
    for (Qubit control0 = 0; control0 < nrQubits; ++control0) {
      for (Qubit control1 = 0; control1 < nrQubits; ++control1) {
        if (control0 == control1) {
          continue;
        }
        for (Qubit target = 0; target < nrQubits; ++target) {
          if (control0 == target || control1 == target) {
            continue;
          }
          for (const auto controlType :
               {Control::Type::Pos, Control::Type::Neg}) {
            const auto controlledGateDD = value(dd->makeTwoQubitGateDD(
                controlledGateMatrix, Controls{{control0, controlType}},
                control1, target));
            const auto gateDD = value(dd->makeGateDD(
                gateMatrix, Controls{{control0, controlType}, control1},
                target));
            EXPECT_EQ(controlledGateDD, gateDD);
          }
        }
      }
    }
  }
}

TEST(DDPackageTest, TwoQubitGateDDConstruction) {
  constexpr auto nrQubits = 4U;
  const auto dd = value(Package::create(nrQubits));

  const auto decomposition = [&](const Controls& extra, const Qubit target0,
                                 const Qubit target1) {
    const auto controlledX = [&](const Qubit control, const Qubit target) {
      auto controls = extra;
      controls.emplace(control);
      return value(dd->makeGateDD(X_MAT, controls, target));
    };
    const auto first = controlledX(target0, target1);
    const auto middle = controlledX(target1, target0);
    return dd->multiply(first, dd->multiply(middle, first));
  };

  for (Qubit target0 = 0; target0 < nrQubits; ++target0) {
    for (Qubit target1 = 0; target1 < nrQubits; ++target1) {
      if (target0 == target1) {
        continue;
      }

      EXPECT_EQ(value(dd->makeTwoQubitGateDD(SWAP_MAT, target0, target1)),
                decomposition({}, target0, target1));

      for (Qubit extra = 0; extra < nrQubits; ++extra) {
        if (extra == target0 || extra == target1) {
          continue;
        }
        for (const auto type : {Control::Type::Pos, Control::Type::Neg}) {
          const Control control{extra, type};
          const Controls controls{control};
          const auto controlled = value(
              dd->makeTwoQubitGateDD(SWAP_MAT, controls, target0, target1));
          EXPECT_EQ(controlled, value(dd->makeTwoQubitGateDD(
                                    SWAP_MAT, control, target0, target1)));
          EXPECT_EQ(controlled, decomposition(controls, target0, target1));
        }
      }
    }
  }
}

TEST(DDPackageTest, ThreeQubitGateDDConstruction) {
  constexpr auto nrQubits = 4U;
  const auto dd = value(Package::create(nrQubits));

  const auto decomposition = [&](Controls controls, const Qubit control0,
                                 const Qubit control1, const Qubit target) {
    controls.emplace(control0);
    controls.emplace(control1);
    return value(dd->makeGateDD(X_MAT, controls, target));
  };

  for (Qubit control0 = 0; control0 < nrQubits; ++control0) {
    for (Qubit control1 = 0; control1 < nrQubits; ++control1) {
      if (control0 == control1) {
        continue;
      }
      for (Qubit target = 0; target < nrQubits; ++target) {
        if (target == control0 || target == control1) {
          continue;
        }

        EXPECT_EQ(value(dd->makeThreeQubitGateDD(CCX_MAT, control0, control1,
                                                 target)),
                  decomposition({}, control0, control1, target));

        for (Qubit extra = 0; extra < nrQubits; ++extra) {
          if (extra == control0 || extra == control1 || extra == target) {
            continue;
          }
          for (const auto type : {Control::Type::Pos, Control::Type::Neg}) {
            const Control control{extra, type};
            const Controls controls{control};
            const auto controlled = value(dd->makeThreeQubitGateDD(
                CCX_MAT, controls, control0, control1, target));
            EXPECT_EQ(controlled,
                      value(dd->makeThreeQubitGateDD(CCX_MAT, control, control0,
                                                     control1, target)));
            EXPECT_EQ(controlled,
                      decomposition(controls, control0, control1, target));
          }
        }
      }
    }
  }
}

TEST(DDPackageTest, ArithmeticAcrossSkippedMatrixLevels) {
  constexpr auto qubits = 6U;
  constexpr auto dimension = 1U << qubits;
  auto packageOwner = value(Package::create(qubits));
  auto& package = *packageOwner;
  auto x = package.multiply(value(package.makeGateDD(H_MAT, qubits - 1)),
                            value(package.makeGateDD(X_MAT, 0)));
  x.w = package.cn.lookup(ComplexValue{x.w} * ComplexValue{0.3, -0.7});
  const auto y = package.multiply(
      value(package.makeGateDD(GateMatrix{0, {0, -1}, {0, 1}, 0}, qubits - 1)),
      value(package.makeGateDD(S_MAT, 0)));
  const auto low = value(package.makeGateDD(H_MAT, 0));
  const std::array operands{x, y, low};
  for (const auto& operand : operands) {
    package.incRef(operand);
  }
  for (const auto& left : operands) {
    for (const auto& right : operands) {
      const auto a = value(dd::getMatrix(left, qubits));
      const auto b = value(dd::getMatrix(right, qubits));
      for (const bool collect : {false, true}) {
        if (collect) {
          package.garbageCollect(true);
        }
        const auto sum = value(dd::getMatrix(package.add(left, right), qubits));
        const auto product =
            value(dd::getMatrix(package.multiply(left, right), qubits));
        for (size_t row = 0; row < dimension; ++row) {
          for (size_t col = 0; col < dimension; ++col) {
            std::complex<fp> expected{};
            for (size_t inner = 0; inner < dimension; ++inner) {
              expected += a[row][inner] * b[inner][col];
            }
            EXPECT_NEAR(std::abs(product[row][col] - expected), 0., 1e-12);
            EXPECT_NEAR(std::abs(sum[row][col] - a[row][col] - b[row][col]), 0.,
                        1e-12);
          }
        }
      }
    }
  }
  // A scalar vector still needs zero extension through skipped matrix levels.
  const auto vector = value(dd::getVector(package.multiply(x, vEdge::one())));
  const auto matrix = value(dd::getMatrix(x, qubits));
  ASSERT_EQ(vector.size(), dimension);
  for (size_t row = 0; row < dimension; ++row) {
    EXPECT_NEAR(std::abs(vector[row] - matrix[row][0]), 0., 1e-12);
  }
  for (const auto& operand : operands) {
    package.decRef(operand);
  }
}

TEST(DDPackageTest, InnerProductTopNodeConjugation) {
  // 2 qubit state is rotated Rxx(-2) equivalent to
  // Ising model evolution up to a time T=1
  constexpr auto nrQubits = 2U;
  const auto dd = value(Package::create(nrQubits));
  const auto zeroState = value(makeZeroState(nrQubits, *dd));
  const auto cosTheta = std::cos(1.);
  const auto sinTheta = std::sin(1.);
  const TwoQubitGateMatrix evolutionMatrix{
      {
          {cosTheta, 0, 0, {0., sinTheta}},
          {0, cosTheta, {0., sinTheta}, 0},
          {0, {0., sinTheta}, cosTheta, 0},
          {std::complex<fp>{0., sinTheta}, 0, 0, cosTheta},
      },
  };
  const auto rxx = value(dd->makeTwoQubitGateDD(evolutionMatrix, 0, 1));
  const auto op = getDD(TestGate(0, Fixture::Z), *dd);

  const auto evolvedState = dd->multiply(rxx, zeroState);

  // Actual evolution results in approximately -0.416
  // If the top node in the inner product is not conjugated properly,
  // it will result in +0.416.
  EXPECT_NEAR(value(dd->expectationValue(op, evolvedState)), -0.416, 0.001);
}

// A cached terminal result has a null node pointer and must still count as a
// cache hit. Repeated zero products must not allocate or leak nodes.
TEST(DDPackageTest, CTPerformanceRegressionTest) {
  constexpr auto nqubits = 1U;
  auto dd = value(Package::create(nqubits));

  const auto dd1 = value(dd->makeGateDD(ZERO_PROJECTOR, 0U));
  const auto dd2 = value(dd->makeGateDD(ONE_PROJECTOR, 0U));
  constexpr auto repetitions = 10U;
  for (auto i = 0U; i < repetitions; ++i) {
    dd->multiply(dd1, dd2);
  }
  const auto& ct = dd->matrixMatrixMultiplication;
  EXPECT_EQ(ct.getStats().lookups, repetitions);
  EXPECT_EQ(ct.getStats().hits, repetitions - 1U);

  dd->garbageCollect(true);
  EXPECT_EQ(dd->mMemoryManager.getStats().numUsed, 0U);
}

TEST(DDPackageTest, DataStructureStatistics) {
  constexpr auto nqubits = 1U;
  const auto dd = value(Package::create(nqubits));
  auto stats =
      llvm::cantFail(llvm::json::parse(getDataStructureStatisticsString()));

  EXPECT_EQ((*stats.getAsObject()->getObject("vNode"))["size_B"], 64U);
  EXPECT_EQ((*stats.getAsObject()->getObject("vNode"))["alignment_B"], 8U);
  EXPECT_EQ((*stats.getAsObject()->getObject("mNode"))["size_B"], 112U);
  EXPECT_EQ((*stats.getAsObject()->getObject("mNode"))["alignment_B"], 8U);
  EXPECT_EQ((*stats.getAsObject()->getObject("vEdge"))["size_B"], 24U);
  EXPECT_EQ((*stats.getAsObject()->getObject("vEdge"))["alignment_B"], 8U);
  EXPECT_EQ((*stats.getAsObject()->getObject("mEdge"))["size_B"], 24U);
  EXPECT_EQ((*stats.getAsObject()->getObject("mEdge"))["alignment_B"], 8U);
  EXPECT_EQ((*stats.getAsObject()->getObject("RealNumber"))["size_B"], 16U);
  EXPECT_EQ((*stats.getAsObject()->getObject("RealNumber"))["alignment_B"], 8U);
}

TEST(DDPackageTest, DDStatistics) {
  constexpr auto nqubits = 2U;
  const auto dd = value(Package::create(nqubits));
  const auto dummyGate = getDD(TestGate(0U, Fixture::X), *dd);
  EXPECT_NE(dummyGate.p, nullptr);
  dd->incRef(dummyGate);
  const auto statsString = getStatisticsString(*dd, true);
  auto stats = llvm::cantFail(llvm::json::parse(statsString));

  llvm::outs() << statsString << "\n";
  EXPECT_TRUE(stats.getAsObject()->get("vector"));
  ASSERT_TRUE(stats.getAsObject()->get("matrix"));
  EXPECT_TRUE(stats.getAsObject()->get("real_numbers"));
  EXPECT_TRUE(stats.getAsObject()->get("compute_tables"));
  EXPECT_EQ(stats.getAsObject()->getNumber("active_memory_mib"),
            static_cast<double>(sizeof(mNode)) / (1ULL << 20U));
  auto& matrixStats = (*stats.getAsObject())["matrix"];
  ASSERT_TRUE(matrixStats.getAsObject()->get("unique_table"));
  auto& uniqueTableStats = (*matrixStats.getAsObject())["unique_table"];
  EXPECT_TRUE(uniqueTableStats.getAsObject()->get("0"));
  EXPECT_TRUE(uniqueTableStats.getAsObject()->get("1"));
  EXPECT_TRUE(uniqueTableStats.getAsObject()->get("total"));
  ASSERT_TRUE(
      uniqueTableStats.getAsObject()->getObject("0")->get("num_buckets"));
  EXPECT_GT((*uniqueTableStats.getAsObject()->getObject("0"))["num_buckets"]
                .getAsInteger()
                .value(),
            0);
  ASSERT_TRUE(
      uniqueTableStats.getAsObject()->getObject("total")->get("num_buckets"));
  EXPECT_GT((*uniqueTableStats.getAsObject()->getObject("total"))["num_buckets"]
                .getAsInteger()
                .value(),
            0);
}

TEST(DDPackageTest, ReduceAncillaRegression) {
  const auto dd = value(Package::create(2));
  const auto inputMatrix =
      CMat{{1, 1, 1, 1}, {1, -1, 1, -1}, {1, 1, -1, -1}, {1, -1, -1, 1}};
  auto const inputDD = value(dd->makeDDFromMatrix(inputMatrix));
  dd->incRef(inputDD);
  const auto outputDD = dd->reduceAncillae(inputDD, {true, false});

  const auto outputMatrix = value(dd::getMatrix(outputDD, dd->qubits()));
  const auto expected =
      CMat{{1, 0, 1, 0}, {1, 0, 1, 0}, {1, 0, -1, 0}, {1, 0, -1, 0}};

  EXPECT_EQ(outputMatrix, expected);
}

TEST(DDPackageTest, AddCacheKeyRetainsCommonScale) {
  auto packageOwner = value(Package::create(1));
  auto& package = *packageOwner;
  const auto zero = package.makeDDNode<vNode, CachedEdge>(
      0, {vCachedEdge::one(), vCachedEdge::zero()});
  const auto one = package.makeDDNode<vNode, CachedEdge>(
      0, {vCachedEdge::zero(), vCachedEdge::one()});
  ASSERT_NE(zero.p, one.p);

  const auto first =
      package.add2(vCachedEdge{zero.p, ComplexValue{0., -0.375}},
                   vCachedEdge{one.p, ComplexValue{0.75, 0.}}, 0);
  const auto lookups = package.vectorAdd.getStats().lookups;
  const auto hits = package.vectorAdd.getStats().hits;

  const auto second =
      package.add2(vCachedEdge{zero.p, ComplexValue{0., -0.75}},
                   vCachedEdge{one.p, ComplexValue{1.5, 0.}}, 0);
  EXPECT_EQ(first.p, second.p);
  EXPECT_EQ(package.vectorAdd.getStats().lookups, lookups + 1);
  EXPECT_EQ(package.vectorAdd.getStats().hits, hits + 1);
}

TEST(DDPackageTest, WideCoherentAdditionRetainsNormalizationAndPhase) {
  for (const size_t width : {8U, 120U, 150U}) {
    for (const ComplexValue phase : {ComplexValue{1., 0.}, {0., 1.}}) {
      SCOPED_TRACE(::testing::Message()
                   << width << " / "
                   << ComplexValue::toString(phase.r, phase.i));
      auto package = value(Package::create(width));
      const auto plus = value(makeBasisState(
          width, std::vector(width, BasisStates::plus), *package));
      const auto minus = value(makeBasisState(
          width, std::vector(width, BasisStates::minus), *package));
      for (const fp scale : {1e-200, 0.5, 0.7, 1., 2., 1e200}) {
        SCOPED_TRACE(scale);
        auto sum =
            package->add2(vCachedEdge{plus.p, SQRT2_2 * scale},
                          vCachedEdge{minus.p, phase * (SQRT2_2 * scale)},
                          static_cast<Qubit>(width - 1));
        // Compare the normalized result without losing a tiny vector root.
        sum.w = sum.w / scale;
        auto state = package->cn.lookup(sum);
        package->incRef(state);
        ASSERT_FALSE(state.isZeroTerminal());
        EXPECT_NEAR(package->innerProduct(state, state).r, 1., 1e-11);
        for (size_t qubit = 0; qubit < width; ++qubit) {
          state = package->applyOperation(
              value(package->makeGateDD(H_MAT, static_cast<Qubit>(qubit))),
              state);
        }
        // H on every wire maps the two product states to distinct basis
        // states.
        const auto zero =
            value(state.getValueByPath(width, std::string(width, '0')));
        const auto one =
            value(state.getValueByPath(width, std::string(width, '1')));
        EXPECT_NEAR(std::abs(zero - std::complex<fp>{SQRT2_2, 0.}), 0., 1e-11);
        EXPECT_NEAR(
            std::abs(one - std::complex<fp>{phase.r, phase.i} * SQRT2_2), 0.,
            1e-11);
        package->decRef(state);
      }
      package->decRef(plus);
      package->decRef(minus);
    }
  }
}

TEST(DDPackageTest, WideMagnitudeAdditionRetainsNormalization) {
  constexpr size_t width = 150;
  auto package = value(Package::create(width));
  const auto plus = value(
      makeBasisState(width, std::vector(width, BasisStates::plus), *package));
  const auto minus = value(
      makeBasisState(width, std::vector(width, BasisStates::minus), *package));
  for (const fp scale : {1e-200, 0.5, 0.7, 1., 2., 1e200}) {
    SCOPED_TRACE(scale);
    auto sum = package->addMagnitudes(vCachedEdge{plus.p, SQRT2_2 * scale},
                                      vCachedEdge{minus.p, SQRT2_2 * scale},
                                      static_cast<Qubit>(width - 1));
    sum.w = sum.w / scale;
    const auto state = package->cn.lookup(sum);
    package->incRef(state);
    ASSERT_FALSE(state.isZeroTerminal());
    EXPECT_NEAR(package->innerProduct(state, state).r, 1., 1e-11);
    EXPECT_NEAR(package->fidelity(plus, state), 1., 1e-11);
    package->decRef(state);
  }
  package->decRef(plus);
  package->decRef(minus);
}

TEST(DDPackageTest, ConjugationAfterGarbageCollection) {
  auto dd = value(Package::create(1));
  const auto input = value(makeStateFromVector({SQRT2_2, {0., SQRT2_2}}, *dd));
  const auto expected = value(dd::getVector(dd->conjugate(input)));

  // Cached results are unreferenced and may be collected and reused.
  ASSERT_TRUE(dd->garbageCollect(true));
  const auto replacement = value(makeZeroState(1, *dd));
  EXPECT_EQ(value(dd::getVector(dd->conjugate(input))), expected);
  dd->decRef(input);
  dd->decRef(replacement);
}

TEST(DDPackageTest, VectorMagnitudeAdditionAfterGarbageCollection) {
  auto dd = value(Package::create(1));
  const auto a = value(makeStateFromVector({1., 0.}, *dd));
  const auto b = value(makeStateFromVector({0.6, 0.8}, *dd));
  const vCachedEdge x{a.p, a.w};
  const vCachedEdge y{b.p, b.w};
  const auto result = dd->addMagnitudes(x, y, 0);
  const auto expected =
      value(dd::getVector(vEdge{.p = result.p, .w = dd->cn.lookup(result.w)}));

  ASSERT_TRUE(dd->garbageCollect(true));
  const auto replacement = value(makeStateFromVector({0., 1.}, *dd));
  const auto again = dd->addMagnitudes(x, y, 0);
  EXPECT_EQ(
      (value(dd::getVector(vEdge{.p = again.p, .w = dd->cn.lookup(again.w)}))),
      expected);
  dd->decRef(a);
  dd->decRef(b);
  dd->decRef(replacement);
}

TEST(DDPackageTest, MatrixMagnitudeAdditionAfterGarbageCollection) {
  auto dd = value(Package::create(1));
  const auto a = getDD(TestGate(0, Fixture::Z), *dd);
  const auto b = getDD(TestGate(0, Fixture::H), *dd);
  dd->incRef(a);
  dd->incRef(b);
  const mCachedEdge x{a.p, a.w};
  const mCachedEdge y{b.p, b.w};
  const auto result = dd->addMagnitudes(x, y, 0);
  const auto expected = value(
      dd::getMatrix(mEdge{.p = result.p, .w = dd->cn.lookup(result.w)}, 1));

  ASSERT_TRUE(dd->garbageCollect(true));
  const auto replacement = getDD(TestGate(0, Fixture::X), *dd);
  dd->incRef(replacement);
  const auto again = dd->addMagnitudes(x, y, 0);
  EXPECT_EQ((value(dd::getMatrix(
                mEdge{.p = again.p, .w = dd->cn.lookup(again.w)}, 1))),
            expected);
  dd->decRef(a);
  dd->decRef(b);
  dd->decRef(replacement);
}

TEST(DDPackageTest, VectorConjugate) {
  const auto dd = value(Package::create(2));

  EXPECT_EQ(dd->conjugate(vEdge::zero()), vEdge::zero());

  EXPECT_EQ(dd->conjugate(vEdge::one()), vEdge::one());
  EXPECT_EQ(dd->conjugate(vEdge::terminal(dd->cn.lookup(0., 1.))),
            vEdge::terminal(dd->cn.lookup(0., -1.)));

  CVec vec{
      {0., 0.5},
      {0.5 * SQRT2_2, 0.5 * SQRT2_2},
      {0., -0.5},
      {-0.5 * SQRT2_2, -0.5 * SQRT2_2},
  };

  const auto vecDD = value(makeStateFromVector(vec, *dd));
  llvm::outs() << "Vector:\n";
  MQT_ASSERT_SUCCESS(dd::printVector(vecDD));
  const auto conjVecDD = dd->conjugate(vecDD);
  llvm::outs() << "Conjugated vector:\n";
  MQT_ASSERT_SUCCESS(dd::printVector(conjVecDD));

  const auto conjVec = value(dd::getVector(conjVecDD));
  for (auto i = 0U; i < vec.size(); ++i) {
    constexpr auto tolerance = 1e-10;
    EXPECT_NEAR(conjVec[i].real(), vec[i].real(), tolerance);
    EXPECT_NEAR(conjVec[i].imag(), -vec[i].imag(), tolerance);
  }
}

TEST(DDPackageTest, ReduceAncillaIdentity) {
  const auto dd = value(Package::create(2));
  auto const inputDD = Package::makeIdent();
  const auto outputDD = dd->reduceAncillae(inputDD, {true, true});

  const auto outputMatrix = value(dd::getMatrix(outputDD, dd->qubits()));
  const auto expected =
      CMat{{1, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};

  EXPECT_EQ(outputMatrix, expected);
}

TEST(DDPackageTest, ReduceAncillaIdentityBeforeFirstNode) {
  const auto dd = value(Package::create(2));

  auto const xGate = getDD(TestGate(0, Fixture::X), *dd);
  dd->incRef(xGate);
  const auto outputDD = dd->reduceAncillae(xGate, {false, true});

  const auto outputMatrix = value(dd::getMatrix(outputDD, dd->qubits()));
  const auto expected =
      CMat{{0, 1, 0, 0}, {1, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};

  EXPECT_EQ(outputMatrix, expected);
}

TEST(DDPackageTest, ReduceAncillaIdentityAfterLastNode) {
  const auto dd = value(Package::create(2));
  auto const xGate = getDD(TestGate(1, Fixture::X), *dd);
  dd->incRef(xGate);
  const auto outputDD = dd->reduceAncillae(xGate, {true, false});

  const auto outputMatrix = value(dd::getMatrix(outputDD, dd->qubits()));
  const auto expected =
      CMat{{0, 0, 1, 0}, {0, 0, 0, 0}, {1, 0, 0, 0}, {0, 0, 0, 0}};

  EXPECT_EQ(outputMatrix, expected);
}

TEST(DDPackageTest, ReduceAncillaIdentityBetweenTwoNodes) {
  const auto dd = value(Package::create(3));
  const auto xGate0 = getDD(TestGate(0, Fixture::X), *dd);
  const auto xGate2 = getDD(TestGate(2, Fixture::X), *dd);
  auto const state = dd->multiply(xGate0, xGate2);

  dd->incRef(state);
  const auto outputDD = dd->reduceAncillae(state, {false, true, false});
  const auto outputMatrix = value(dd::getMatrix(outputDD, dd->qubits()));
  const auto expected = CMat{
      {0, 0, 0, 0, 0, 1, 0, 0}, {0, 0, 0, 0, 1, 0, 0, 0},
      {0, 0, 0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0, 0, 0},
      {0, 1, 0, 0, 0, 0, 0, 0}, {1, 0, 0, 0, 0, 0, 0, 0},
      {0, 0, 0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0, 0, 0},
  };
  EXPECT_EQ(outputMatrix, expected);
}

TEST(DDPackageTest, ReduceGarbageIdentity) {
  const auto dd = value(Package::create(2));
  auto const inputDD = Package::makeIdent();
  auto outputDD = dd->reduceGarbage(inputDD, {true, true});

  auto outputMatrix = value(dd::getMatrix(outputDD, dd->qubits()));
  auto expected = CMat{{1, 1, 1, 1}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
  EXPECT_EQ(outputMatrix, expected);

  // test also for non-regular garbage reduction as well
  outputDD = dd->reduceGarbage(inputDD, {true, true}, false);

  outputMatrix = value(dd::getMatrix(outputDD, dd->qubits()));
  expected = CMat{{1, 0, 0, 0}, {1, 0, 0, 0}, {1, 0, 0, 0}, {1, 0, 0, 0}};
  EXPECT_EQ(outputMatrix, expected);
}

TEST(DDPackageTest, ReduceGarbageIdentityBeforeFirstNode) {
  const auto dd = value(Package::create(2));
  auto const xGate = getDD(TestGate(0, Fixture::X), *dd);
  dd->incRef(xGate);

  auto outputDD = dd->reduceGarbage(xGate, {false, true});

  auto outputMatrix = value(dd::getMatrix(outputDD, dd->qubits()));
  auto expected = CMat{{0, 1, 0, 1}, {1, 0, 1, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
  EXPECT_EQ(outputMatrix, expected);

  // test also for non-regular garbage reduction as well
  dd->incRef(xGate);
  outputDD = dd->reduceGarbage(xGate, {false, true}, false);

  outputMatrix = value(dd::getMatrix(outputDD, dd->qubits()));
  expected = CMat{{0, 1, 0, 0}, {1, 0, 0, 0}, {0, 1, 0, 0}, {1, 0, 0, 0}};
  EXPECT_EQ(outputMatrix, expected);
}

TEST(DDPackageTest, ReduceGarbageIdentityAfterLastNode) {
  const auto dd = value(Package::create(2));
  auto const xGate = getDD(TestGate(1, Fixture::X), *dd);
  dd->incRef(xGate);

  auto outputDD = dd->reduceGarbage(xGate, {true, false});

  auto outputMatrix = value(dd::getMatrix(outputDD, dd->qubits()));
  auto expected = CMat{{0, 0, 1, 1}, {0, 0, 0, 0}, {1, 1, 0, 0}, {0, 0, 0, 0}};
  EXPECT_EQ(outputMatrix, expected);

  // test also for non-regular garbage reduction as well
  dd->incRef(xGate);
  outputDD = dd->reduceGarbage(xGate, {true, false}, false);

  outputMatrix = value(dd::getMatrix(outputDD, dd->qubits()));
  expected = CMat{{0, 0, 1, 0}, {0, 0, 1, 0}, {1, 0, 0, 0}, {1, 0, 0, 0}};
  EXPECT_EQ(outputMatrix, expected);
}

TEST(DDPackageTest, ReduceGarbageIdentityBetweenTwoNodes) {
  const auto dd = value(Package::create(3));
  const auto xGate0 = getDD(TestGate(0, Fixture::X), *dd);
  const auto xGate2 = getDD(TestGate(2, Fixture::X), *dd);
  auto const state = dd->multiply(xGate0, xGate2);

  dd->incRef(state);
  auto outputDD = dd->reduceGarbage(state, {false, true, false});
  auto outputMatrix = value(dd::getMatrix(outputDD, dd->qubits()));
  auto expected = CMat{
      {0, 0, 0, 0, 0, 1, 0, 1}, {0, 0, 0, 0, 1, 0, 1, 0},
      {0, 0, 0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0, 0, 0},
      {0, 1, 0, 1, 0, 0, 0, 0}, {1, 0, 1, 0, 0, 0, 0, 0},
      {0, 0, 0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0, 0, 0},
  };
  EXPECT_EQ(outputMatrix, expected);

  // test also for non-regular garbage reduction as well
  dd->incRef(state);
  outputDD = dd->reduceGarbage(state, {false, true, false}, false);

  outputMatrix = value(dd::getMatrix(outputDD, dd->qubits()));
  expected = CMat{
      {0, 0, 0, 0, 0, 1, 0, 0}, {0, 0, 0, 0, 1, 0, 0, 0},
      {0, 0, 0, 0, 0, 1, 0, 0}, {0, 0, 0, 0, 1, 0, 0, 0},
      {0, 1, 0, 0, 0, 0, 0, 0}, {1, 0, 0, 0, 0, 0, 0, 0},
      {0, 1, 0, 0, 0, 0, 0, 0}, {1, 0, 0, 0, 0, 0, 0, 0},
  };
  EXPECT_EQ(outputMatrix, expected);
}
TEST(DDPackageTest, MagnitudeAdditionAvoidsSquaredWeightOverflow) {
  auto package = value(Package::create(1));
  for (const fp weight : {1e-200, 1e200}) {
    const auto edge = vCachedEdge::terminal(ComplexValue{weight});
    const auto sum = package->addMagnitudes(edge, edge, 0);
    ASSERT_TRUE(std::isfinite(sum.w.r));
    EXPECT_NEAR(sum.w.r / weight, std::sqrt(2.), 1e-15);
    EXPECT_EQ(sum.w.i, 0.);
  }
}
TEST(DDPackageTest, WideHadamardMatricesPreserveRootScale) {
  constexpr size_t width = 128;
  auto package = value(Package::create(width + 1));
  auto matrix = mEdge::one();
  package->incRef(matrix);
  for (size_t q = 0; q < width; ++q) {
    matrix = package->applyOperation(
        value(package->makeGateDD(H_MAT, static_cast<Qubit>(q))), matrix);
  }
  const auto expected = std::ldexp(1., -static_cast<int>(width / 2));
  const auto check = [&](const mEdge& value, size_t n, fp amplitude) {
    ASSERT_FALSE(value.isZeroTerminal());
    const auto actual =
        mqt::test::value(value.getValueByPath(n, std::string(n, '0')));
    EXPECT_NEAR(actual.real() / amplitude, 1., 1e-12);
    EXPECT_EQ(actual.imag(), 0.);
  };
  check(matrix, width, expected);
  check(package->conjugateTranspose(matrix), width, expected);
  check(value(package->partialTrace(matrix, std::vector<bool>(width, false))),
        width, expected);
  auto other = value(Package::create(width));
  check(other->transfer(matrix), width, expected);
  for (const bool binary : {false, true}) {
    std::string streamStorage;
    llvm::raw_string_ostream stream(streamStorage);
    serialize(matrix, stream, binary);
    check(value(other->deserialize<mNode>(stream.str(), binary)), width,
          expected);
  }
  const auto h = value(package->makeGateDD(H_MAT, 0));
  for (size_t repetition = 0; repetition < 2; ++repetition) {
    check(value(package->kronecker(matrix, h, 1)), width + 1,
          expected * SQRT2_2);
    check(value(package->kronecker(h, matrix, width)), width + 1,
          expected * SQRT2_2);
    EXPECT_TRUE(dd::isIdentity(package->multiply(matrix, matrix), false));
  }
  package->garbageCollect(true);
  check(matrix, width, expected);
  for (size_t q = width; q-- > 0;) {
    matrix = package->applyOperation(
        value(package->makeGateDD(H_MAT, static_cast<Qubit>(q))), matrix);
  }
  EXPECT_TRUE(dd::isIdentity(matrix, false));
  package->decRef(matrix);
}

TEST(DDPackageTest, MatrixRootsRemainDistinctAndSurviveCollection) {
  auto package = value(Package::create(1));
  const auto first = mEdge::terminal(package->cn.lookupRoot(1e-100));
  const auto secondValue = std::nextafter(1e-100, 1.);
  const auto second = mEdge::terminal(package->cn.lookupRoot(secondValue));
  package->incRef(first);
  package->incRef(second);
  EXPECT_EQ(package->getRootSet<mNode>().size(), 2U);
  EXPECT_EQ(package->computeActiveCounts().reals, 2U);
  package->garbageCollect(true);
  EXPECT_EQ(RealNumber::val(first.w.r), 1e-100);
  EXPECT_EQ(RealNumber::val(second.w.r), secondValue);
  package->decRef(first);
  package->garbageCollect(true);
  EXPECT_EQ(RealNumber::val(second.w.r), secondValue);
  package->decRef(second);
  package->garbageCollect(true);
  EXPECT_EQ(package->cUniqueTable.getStats().numEntries, 1U);
  package->reset();
  EXPECT_EQ(RealNumber::val(package->cn.lookupRoot(1e-100).r), 1e-100);

  const auto root = package->cn.lookupRoot(RealNumber::eps / 2.);
  EXPECT_EQ(RealNumber::val(root.r), RealNumber::eps / 2.);
  const auto ordinary = package->cn.lookup(1.25 * RealNumber::eps);
  EXPECT_EQ(RealNumber::val(ordinary.r), 1.25 * RealNumber::eps);
  EXPECT_EQ(package->cn.lookup(ordinary).r, ordinary.r);
}

TEST(DDPackageTest, MatrixRootSerializationPreservesSubnormals) {
  auto package = value(Package::create(1));
  for (const fp value :
       {1e-100, 1e-310, std::numeric_limits<fp>::denorm_min()}) {
    SCOPED_TRACE(value);
    const auto root = mEdge::terminal(package->cn.lookupRoot({value, -value}));
    for (const bool binary : {false, true}) {
      std::string streamStorage;
      llvm::raw_string_ostream stream(streamStorage);
      serialize(root, stream, binary);
      const auto restored =
          mqt::test::value(package->deserialize<mNode>(stream.str(), binary));
      EXPECT_EQ(RealNumber::val(restored.w.r), value);
      EXPECT_EQ(RealNumber::val(restored.w.i), -value);
    }
  }
}

TEST(DDPackageTest, LargeMatrixNormalizationPreservesEntries) {
  auto package = value(Package::create(1));
  const auto scale = std::scalbn(1., 600);
  const GateMatrix matrix{
      std::complex<fp>{scale, scale},
      {scale, -scale},
      {-scale, scale},
      {-scale, -scale},
  };
  std::array<mEdge, NEDGE> edges{};
  for (size_t i = 0; i < NEDGE; ++i) {
    edges[i] = mEdge::terminal(package->cn.lookupRoot(ComplexValue{matrix[i]}));
  }
  for (const auto& result : {
           value(package->makeGateDD(matrix, 0)),
           package->makeDDNode(0, edges),
       }) {
    for (size_t i = 0; i < NEDGE; ++i) {
      EXPECT_EQ(value(result.getValueByPath(1, std::to_string(i))), matrix[i]);
    }
  }
}

TEST(DDPackageTest, KroneckerRestoresNormalizationAfterInterningChanges) {
  auto package = value(Package::create(2));
  const auto dominant = 1. / std::sqrt(1.25);
  const auto initial = package->cn.lookup(dominant + (.8 * RealNumber::eps));
  ASSERT_GT(RealNumber::val(initial.r), dominant);
  const auto raw =
      package->makeDDNode(0, std::array{
                                 vCachedEdge::one(),
                                 vCachedEdge::terminal(ComplexValue{.3, .4}),
                             });
  const auto zero = package->makeDDNode(
      0, std::array{vCachedEdge::one(), vCachedEdge::zero()});
  const vEdge x{.p = raw.p, .w = package->cn.lookup(10.)};
  const vEdge y{.p = zero.p, .w = package->cn.lookup(10.)};
  const auto expected =
      value(dd::getValueByIndex(x, 0)) * value(dd::getValueByIndex(y, 0));
  const auto nearer = package->cn.lookup(dominant - (.5 * RealNumber::eps));
  ASSERT_NE(nearer.r, initial.r);
  for (size_t repetition = 0; repetition < 2; ++repetition) {
    const auto result = value(package->kronecker(x, y, 1));
    EXPECT_NEAR(std::abs(value(dd::getValueByIndex(result, 0)) - expected), 0.,
                1e-13);
  }
}

} // namespace dd

TEST(DDStatistics, ResetMemoryUsageIsFinite) {
  dd::MemoryManagerStatistics statistics(sizeof(dd::vNode));
  statistics.numAllocated = 4;
  statistics.trackUsedEntries();
  statistics.reset();
  const auto value = llvm::cantFail(llvm::json::parse(statistics.toString()));
  EXPECT_EQ(value.getAsObject()->getNumber("usage_ratio"), 0.);
  EXPECT_EQ(value.getAsObject()->getInteger("num_used_peak"), 1);
}
namespace dd {
TEST(DDPackageTest, ErrorsOwnTheirDiagnostics) {
  auto first = Package::create(Package::MAX_POSSIBLE_QUBITS + 1);
  ASSERT_FALSE(first);
  auto error = first.takeError();
  EXPECT_EQ(errorCode([] { return dd::getValueByIndex(vEdge::one(), 1); }),
            std::errc::result_out_of_range);
  std::error_code code;
  llvm::visitErrors(error, [&](const llvm::ErrorInfoBase& info) {
    code = info.convertToErrorCode();
  });
  EXPECT_EQ(code, std::errc::invalid_argument);
  EXPECT_THAT(llvm::toString(std::move(error)),
              testing::HasSubstr("Requested too many qubits"));
}

TEST(DDPackageTest, RejectsInvalidConfigurationBeforeAllocation) {
  EXPECT_EQ(errorCode([&] {
              return Package::create(Package::MAX_POSSIBLE_QUBITS + 1);
            }),
            std::errc::invalid_argument);
  DDPackageConfig config;
  config.ctVecAddNumBucket = 3;
  EXPECT_EQ(errorCode([&] { return Package::create(1, config); }),
            std::errc::invalid_argument);
  config.ctVecAddNumBucket = 1;
  config.utMatNumBucket = 0;
  EXPECT_EQ(errorCode([&] { return Package::create(1, config); }),
            std::errc::invalid_argument);
  config.utMatNumBucket = 1;
  for (const auto member : {
           &DDPackageConfig::utVecInitialAllocationSize,
           &DDPackageConfig::utMatInitialAllocationSize,
       }) {
    config.*member = 0;
    EXPECT_EQ(errorCode([&] { return Package::create(1, config); }),
              std::errc::invalid_argument);
    config.*member = 1;
  }
  auto package = value(Package::create(1));
  EXPECT_EQ(errorCode([&] {
              return package->resize(Package::MAX_POSSIBLE_QUBITS + 1);
            }),
            std::errc::invalid_argument);
  EXPECT_EQ(package->qubits(), 1);
  EXPECT_EQ(value(dd::getVector(value(makeZeroState(1, *package)))),
            (CVec{1., 0.}));
}

TEST(DDPackageTest, BinarySerializationPreservesNulsAndRejectsTrailingBytes) {
  auto package = value(Package::create(0));
  std::string bytes;
  llvm::raw_string_ostream output(bytes);
  serialize(vEdge::one(), output, true);
  ASSERT_EQ(bytes.size(), sizeof(SERIALIZATION_VERSION) + (2 * sizeof(fp)));
  ASSERT_NE(bytes.find('\0'), std::string::npos);
  ASSERT_EQ(bytes.back(), '\0');
  std::string expected(bytes.size(), '\0');
  std::memcpy(expected.data(), &SERIALIZATION_VERSION,
              sizeof(SERIALIZATION_VERSION));
  const fp real = 1.;
  std::memcpy(std::addressof(expected.at(sizeof(SERIALIZATION_VERSION))), &real,
              sizeof(real));
  EXPECT_EQ(bytes, expected);
  EXPECT_EQ(value(package->deserialize<vNode>(bytes, true)), vEdge::one());
  bytes.push_back('\0');
  EXPECT_EQ(errorCode([&] { return package->deserialize<vNode>(bytes, true); }),
            std::errc::state_not_recoverable);
}

} // namespace dd
