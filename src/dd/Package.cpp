/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "dd/Package.hpp"

#include "dd/CachedEdge.hpp"
#include "dd/Complex.hpp"
#include "dd/ComplexNumbers.hpp"
#include "dd/ComplexValue.hpp"
#include "dd/ComputeTable.hpp"
#include "dd/DDDefinitions.hpp"
#include "dd/DDpackageConfig.hpp"
#include "dd/Edge.hpp"
#include "dd/MemoryManager.hpp"
#include "dd/Node.hpp"
#include "dd/Pauli.hpp"
#include "dd/RealNumber.hpp"
#include "dd/RealNumberUniqueTable.hpp"
#include "dd/UnaryComputeTable.hpp"
#include "dd/UniqueTable.hpp"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <array>
#include <bit>
#include <bitset>
#include <cassert>
#include <charconv>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <map>
#include <memory>
#include <memory_resource>
#include <numeric>
#include <queue>
#include <random>
#include <span>
#include <string>
#include <system_error>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

using llvm::createStringError;
using llvm::Error;
using llvm::Expected;

namespace dd {
namespace {
Error checkCapacity(const size_t nq) {
  if (nq > Package::MAX_POSSIBLE_QUBITS) {
    return createStringError(
        std::make_error_code(std::errc::invalid_argument),
        "Requested too many qubits from package. Qubit datatype only "
        "allows up to " +
            std::to_string(Package::MAX_POSSIBLE_QUBITS) + " qubits, while " +
            std::to_string(nq) +
            " were requested. Please recompile the package with a wider "
            "Qubit type!");
  }
  return Error::success();
}

Error checkMeasurementNormalization(const vEdge& state, const fp epsilon) {
  const auto probability = ComplexNumbers::mag2(state.w);
  if (!std::isfinite(probability) || state.w.approximatelyZero()) {
    return createStringError(
        std::make_error_code(std::errc::argument_out_of_domain),
        "Numerical instability in measurement state");
  }
  if (std::abs(probability - 1) > epsilon) {
    llvm::errs() << "WARNING in MAll: numerical instability occurred during "
                    "simulation: |alpha|^2 + |beta|^2 = "
                 << probability << ", but should be 1!\n";
  }
  return Error::success();
}

Expected<fp> measurementProbabilityZero(const vNode& node, const fp epsilon) {
  const auto p0 = ComplexNumbers::mag2(node.e[0].w);
  const auto sum = p0 + ComplexNumbers::mag2(node.e[1].w);
  if (!std::isfinite(sum) || std::abs(sum - 1) > epsilon) {
    return createStringError(
        std::make_error_code(std::errc::argument_out_of_domain),
        "Added probabilities differ from 1 by " +
            std::to_string(std::abs(sum - 1)));
  }
  return p0 / sum;
}
} // namespace

Expected<std::unique_ptr<Package>>
Package::create(const size_t nq, const DDPackageConfig& config) {
  if (auto error = checkCapacity(nq)) {
    return error;
  }
  for (const auto initial : {config.utVecNumBucket, config.utMatNumBucket}) {
    if (auto error =
            UniqueTable::checkCapacity(initial, config.utMaxNumBucket)) {
      return error;
    }
  }
  const std::array buckets{
      config.ctVecAddNumBucket,     config.ctMatAddNumBucket,
      config.ctVecAddMagNumBucket,  config.ctMatAddMagNumBucket,
      config.ctVecConjNumBucket,    config.ctMatConjTransNumBucket,
      config.ctMatVecMultNumBucket, config.ctMatMatMultNumBucket,
      config.ctVecKronNumBucket,    config.ctMatKronNumBucket,
      config.ctMatTraceNumBucket,   config.ctVecInnerProdNumBucket,
  };
  if (std::ranges::any_of(
          buckets, [](size_t count) { return !std::has_single_bit(count); })) {
    return createStringError(std::make_error_code(std::errc::invalid_argument),
                             "Number of buckets must be a power of two.");
  }
  if (config.utVecInitialAllocationSize == 0 ||
      config.utMatInitialAllocationSize == 0) {
    return createStringError(std::make_error_code(std::errc::invalid_argument),
                             "Initial DD allocation sizes must be positive.");
  }
  return std::unique_ptr<Package>(new Package(nq, config));
}

Package::Package(const size_t nq, const DDPackageConfig& config)
    : nqubits(nq), config_(config) {
  llvm::cantFail(vUniqueTable.resize(nqubits));
  llvm::cantFail(mUniqueTable.resize(nqubits));
}

Error Package::resize(const size_t nq) {
  if (nq < nqubits) {
    return createStringError(std::make_error_code(std::errc::invalid_argument),
                             "A DD package cannot be shrunk.");
  }
  if (auto error = checkCapacity(nq)) {
    return error;
  }
  llvm::cantFail(vUniqueTable.resize(nq));
  llvm::cantFail(mUniqueTable.resize(nq));
  nqubits = nq;
  return Error::success();
}

void Package::reset() {
  vUniqueTable.clear();
  mUniqueTable.clear();
  cUniqueTable.clear();
  vMemoryManager.reset();
  mMemoryManager.reset();
  cMemoryManager.reset();
  vUniqueTable.resetIds();
  mUniqueTable.resetIds();
  clearComputeTables();
  roots.reset();
}

bool Package::garbageCollect(bool force) {
  using flags = std::tuple<bool, bool, bool>;

  // return immediately if no table needs collection
  if (!force && !vUniqueTable.possiblyNeedsCollection() &&
      !mUniqueTable.possiblyNeedsCollection() &&
      !cUniqueTable.possiblyNeedsCollection()) {
    return false;
  }

  const auto sweep = [this, &force]() -> flags {
    const bool invC = cUniqueTable.garbageCollect(force) > 0;
    force |= invC;
    const bool invV = vUniqueTable.garbageCollect(force) > 0;
    const bool invM = mUniqueTable.garbageCollect(force) > 0;
    return {invC, invV, invM};
  };

  const auto [invC, invV, invM] = roots.execute<flags>(sweep);

  // invalidate all compute tables involving vectors if any vector node has
  // been collected
  if (invV) {
    conjugateVector.clear();
    vectorAddMagnitudes.clear();
    vectorAdd.clear();
    vectorInnerProduct.clear();
    vectorKronecker.clear();
  }
  // invalidate all compute tables involving matrices if any matrix node has
  // been collected
  if (invM) {
    matrixAddMagnitudes.clear();
    matrixAdd.clear();
    conjugateMatrixTranspose.clear();
    matrixKronecker.clear();
    matrixTrace.clear();
    matrixMatrixMultiplication.clear();
  }
  if (invV || invM) {
    matrixVectorMultiplication.clear();
  }

  // Invalidate every affected cache before growth can allocate and fail.
  const auto& stats = matrixVectorMultiplication.getStats();
  constexpr size_t limit = 1U << 20U;
  if (invV && stats.numBuckets < limit && stats.hits >= stats.numBuckets) {
    // Use live nodes to estimate the working-set size for bounded cache growth.
    const auto live = vUniqueTable.getNumEntries();
    const auto buckets = live > limit / 4U ? limit : std::bit_ceil(4U * live);
    if (buckets > stats.numBuckets) {
      llvm::cantFail(matrixVectorMultiplication.resize(buckets));
    }
  }
  return invC || invV || invM;
}

Package::ActiveCounts Package::computeActiveCounts() {
  const auto count = [this]() -> ActiveCounts {
    return {
        .vector = vUniqueTable.countMarkedEntries(),
        .matrix = mUniqueTable.countMarkedEntries(),
        .reals = cUniqueTable.countMarkedEntries(),
    };
  };
  return roots.execute<ActiveCounts>(count);
}

namespace {

[[nodiscard]] Error gateQubitOutOfRange(const std::size_t nqubits) {
  if (nqubits == 0U) {
    return createStringError(
        std::make_error_code(std::errc::state_not_recoverable),
        "Cannot construct a gate in a package with zero qubits.");
  }
  return createStringError(
      std::make_error_code(std::errc::state_not_recoverable),
      "Requested gate acting on qubit(s) with index larger than " +
          std::to_string(nqubits - 1U) +
          " while the package configuration only supports up to " +
          std::to_string(nqubits) +
          " qubits. Please allocate a larger package instance.");
}

[[nodiscard]] Error gateQubitsNotDistinct() {
  return createStringError(
      std::make_error_code(std::errc::state_not_recoverable),
      "Requested gate has duplicate or overlapping control/target qubits.");
}

Error ensureGateQubitsInRange(const std::size_t nqubits,
                              const Controls& controls,
                              const std::span<const Qubit> targets) {
  if (nqubits == 0U ||
      std::ranges::any_of(controls,
                          [nqubits](const auto& c) {
                            return static_cast<std::size_t>(c.qubit) >= nqubits;
                          }) ||
      std::ranges::any_of(targets, [nqubits](const Qubit target) {
        return static_cast<std::size_t>(target) >= nqubits;
      })) {
    return gateQubitOutOfRange(nqubits);
  }

  if (std::ranges::adjacent_find(controls, {}, &Control::qubit) !=
      controls.end()) {
    return gateQubitsNotDistinct();
  }

  for (size_t i = 0; i < targets.size(); ++i) {
    if (std::ranges::find(targets.first(i), targets[i]) !=
        targets.first(i).end()) {
      return gateQubitsNotDistinct();
    }
  }

  if (std::ranges::any_of(controls, [&targets](const auto& control) {
        return std::ranges::find(targets, control.qubit) != targets.end();
      })) {
    return gateQubitsNotDistinct();
  }
  return Error::success();
}

template <std::size_t Dim>
void fillTerminalMatrix(
    std::array<std::array<mCachedEdge, Dim>, Dim>& em,
    const std::array<std::array<std::complex<fp>, Dim>, Dim>& mat) {
  for (std::size_t row = 0; row < Dim; ++row) {
    for (std::size_t col = 0; col < Dim; ++col) {
      em[row][col] = mCachedEdge::terminal(mat[row][col]);
    }
  }
}

template <std::size_t Dim>
void fillTerminalMatrix(
    std::array<std::array<mCachedEdge, Dim>, Dim>& em,
    const std::span<const std::complex<fp>, Dim * Dim> mat) {
  for (std::size_t row = 0; row < Dim; ++row) {
    for (std::size_t col = 0; col < Dim; ++col) {
      em[row][col] = mCachedEdge::terminal(mat[(row * Dim) + col]);
    }
  }
}

void fillTerminalVector(std::array<mCachedEdge, NEDGE>& em,
                        const GateMatrix& mat) {
  for (std::size_t i = 0; i < NEDGE; ++i) {
    em[i] = mCachedEdge::terminal(mat[i]);
  }
}

void fillTerminalVector(std::array<mCachedEdge, NEDGE>& em,
                        const std::span<const std::complex<fp>, NEDGE> mat) {
  for (std::size_t i = 0; i < NEDGE; ++i) {
    em[i] = mCachedEdge::terminal(mat[i]);
  }
}

[[nodiscard]] mCachedEdge makeControlledNode(Package& dd,
                                             const Qubit controlQubit,
                                             const Control::Type type,
                                             const mCachedEdge& gate,
                                             const bool identity) {
  std::array<mCachedEdge, NEDGE> edges{
      mCachedEdge::zero(),
      mCachedEdge::zero(),
      mCachedEdge::zero(),
      mCachedEdge::zero(),
  };
  const auto idEdge = identity ? mCachedEdge::one() : mCachedEdge::zero();
  if (type == Control::Type::Neg) {
    edges[0] = gate;
    edges[3] = idEdge;
  } else {
    edges[0] = idEdge;
    edges[3] = gate;
  }
  return dd.makeDDNode(controlQubit, edges);
}

/// Diagonal entries of a flattened 2×2 edge block (indices 0 and 3).
[[nodiscard]] constexpr bool isTwoByTwoDiagonal(const std::size_t i) {
  return i == 0U || i == 3U;
}

template <std::size_t Dim>
void wrapControlsUntil(Package& dd, Controls::const_iterator& it,
                       const Controls::const_iterator end, const Qubit bound,
                       std::array<std::array<mCachedEdge, Dim>, Dim>& em) {
  for (; it != end && it->qubit < bound; ++it) {
    for (std::size_t row = 0; row < Dim; ++row) {
      for (std::size_t col = 0; col < Dim; ++col) {
        em[row][col] = makeControlledNode(dd, it->qubit, it->type, em[row][col],
                                          row == col);
      }
    }
  }
}

void wrapControlsUntil(Package& dd, Controls::const_iterator& it,
                       const Controls::const_iterator end, const Qubit bound,
                       std::array<mCachedEdge, NEDGE>& em) {
  for (; it != end && it->qubit < bound; ++it) {
    for (std::size_t i = 0; i < NEDGE; ++i) {
      em[i] = makeControlledNode(dd, it->qubit, it->type, em[i],
                                 isTwoByTwoDiagonal(i));
    }
  }
}

void wrapControlsAbove(Package& dd, Controls::const_iterator& it,
                       const Controls::const_iterator end, mCachedEdge& e) {
  for (; it != end; ++it) {
    e = makeControlledNode(dd, it->qubit, it->type, e, true);
  }
}

[[nodiscard]] mEdge toMatrixDD(Package& dd, const mCachedEdge& e) {
  return dd.cn.lookup(e);
}

template <typename Matrix>
[[nodiscard]] Expected<mEdge>
buildSingleQubitGateDD(Package& dd, const Matrix& mat, const Controls& controls,
                       const Qubit target) {
  const std::array targets{target};
  if (auto error = ensureGateQubitsInRange(dd.qubits(), controls, targets)) {
    return error;
  }

  std::array<mCachedEdge, NEDGE> em{};
  fillTerminalVector(em, mat);

  if (controls.empty()) {
    return toMatrixDD(dd, dd.makeDDNode(target, em));
  }

  auto it = controls.begin();
  const auto endIt = controls.end();
  wrapControlsUntil(dd, it, endIt, target, em);

  auto e = dd.makeDDNode(target, em);
  wrapControlsAbove(dd, it, endIt, e);
  return toMatrixDD(dd, e);
}

template <typename Matrix>
[[nodiscard]] Expected<mEdge>
buildTwoQubitGateDD(Package& dd, const Matrix& mat, const Controls& controls,
                    const Qubit target0, const Qubit target1) {
  const std::array targets{target0, target1};
  if (auto error = ensureGateQubitsInRange(dd.qubits(), controls, targets)) {
    return error;
  }

  std::array<std::array<mCachedEdge, NEDGE>, NEDGE> em{};
  fillTerminalMatrix(em, mat);

  auto it = controls.begin();
  const auto endIt = controls.end();
  const auto smallerTarget = std::min(target0, target1);
  wrapControlsUntil(dd, it, endIt, smallerTarget, em);

  std::array<mCachedEdge, NEDGE> em0{};
  for (std::size_t row = 0; row < RADIX; ++row) {
    for (std::size_t col = 0; col < RADIX; ++col) {
      std::array<mCachedEdge, NEDGE> local{};
      if (target0 > target1) {
        for (std::size_t i = 0; i < RADIX; ++i) {
          for (std::size_t j = 0; j < RADIX; ++j) {
            local.at((i * RADIX) + j) =
                em.at((row * RADIX) + i).at((col * RADIX) + j);
          }
        }
      } else {
        for (std::size_t i = 0; i < RADIX; ++i) {
          for (std::size_t j = 0; j < RADIX; ++j) {
            local.at((i * RADIX) + j) =
                em.at((i * RADIX) + row).at((j * RADIX) + col);
          }
        }
      }
      em0.at((row * RADIX) + col) = dd.makeDDNode(smallerTarget, local);
    }
  }

  const auto largerTarget = std::max(target0, target1);
  wrapControlsUntil(dd, it, endIt, largerTarget, em0);

  auto e = dd.makeDDNode(largerTarget, em0);
  wrapControlsAbove(dd, it, endIt, e);
  return toMatrixDD(dd, e);
}

template <typename Matrix>
[[nodiscard]] Expected<mEdge>
buildThreeQubitGateDD(Package& dd, const Matrix& mat, const Controls& controls,
                      const Qubit target0, const Qubit target1,
                      const Qubit target2) {
  // Reduce 8x8 terminals to 4x4, then four edges, then the root, inserting
  // controls between target levels. Matrix bits are MSB-first; DD levels
  // follow ascending qubit indices.
  const std::array targets{target0, target1, target2};
  if (auto error = ensureGateQubitsInRange(dd.qubits(), controls, targets)) {
    return error;
  }

  std::array<std::array<mCachedEdge, THREE_QUBIT_GATE_DIM>,
             THREE_QUBIT_GATE_DIM>
      em{};
  fillTerminalMatrix(em, mat);

  std::array<std::pair<Qubit, uint32_t>, 3> ordered{
      {{target0, 2U}, {target1, 1U}, {target2, 0U}},
  };
  std::ranges::sort(ordered, {}, &std::pair<Qubit, uint32_t>::first);
  const auto qLow = ordered[0].first;
  const auto qMid = ordered[1].first;
  const auto qHigh = ordered[2].first;
  const auto bLow = ordered[0].second;
  const auto bMid = ordered[1].second;
  const auto bHigh = ordered[2].second;

  auto it = controls.begin();
  const auto endIt = controls.end();
  wrapControlsUntil(dd, it, endIt, qLow, em);

  // Remaining-bit index: bit(mid) + 2 * bit(high).
  std::array<std::array<mCachedEdge, NEDGE>, NEDGE> emMid{};
  for (std::size_t rMH = 0; rMH < NEDGE; ++rMH) {
    for (std::size_t cMH = 0; cMH < NEDGE; ++cMH) {
      const auto rMidBit = rMH & 1U;
      const auto rHighBit = rMH >> 1U;
      const auto cMidBit = cMH & 1U;
      const auto cHighBit = cMH >> 1U;
      std::array<mCachedEdge, NEDGE> local{};
      for (std::size_t i = 0; i < RADIX; ++i) {
        for (std::size_t j = 0; j < RADIX; ++j) {
          const auto rowIdx =
              (i << bLow) | (rMidBit << bMid) | (rHighBit << bHigh);
          const auto colIdx =
              (j << bLow) | (cMidBit << bMid) | (cHighBit << bHigh);
          local.at((i * RADIX) + j) = em.at(rowIdx).at(colIdx);
        }
      }
      emMid.at(rMH).at(cMH) = dd.makeDDNode(qLow, local);
    }
  }

  wrapControlsUntil(dd, it, endIt, qMid, emMid);

  std::array<mCachedEdge, NEDGE> emHigh{};
  for (std::size_t row = 0; row < RADIX; ++row) {
    for (std::size_t col = 0; col < RADIX; ++col) {
      std::array<mCachedEdge, NEDGE> local{};
      for (std::size_t i = 0; i < RADIX; ++i) {
        for (std::size_t j = 0; j < RADIX; ++j) {
          local.at((i * RADIX) + j) =
              emMid.at(i + (row * RADIX)).at(j + (col * RADIX));
        }
      }
      emHigh.at((row * RADIX) + col) = dd.makeDDNode(qMid, local);
    }
  }

  wrapControlsUntil(dd, it, endIt, qHigh, emHigh);

  auto e = dd.makeDDNode(qHigh, emHigh);
  wrapControlsAbove(dd, it, endIt, e);
  return toMatrixDD(dd, e);
}

} // namespace

Expected<mEdge> Package::makeGateDD(const GateMatrix& mat, const Qubit target) {
  return makeGateDD(mat, Controls{}, target);
}
Expected<mEdge> Package::makeGateDD(const GateMatrix& mat,
                                    const Control& control,
                                    const Qubit target) {
  return makeGateDD(mat, Controls{control}, target);
}
Expected<mEdge> Package::makeGateDD(const GateMatrix& mat,
                                    const Controls& controls,
                                    const Qubit target) {
  return buildSingleQubitGateDD(*this, mat, controls, target);
}
Expected<mEdge>
Package::makeGateDD(const std::span<const std::complex<fp>, NEDGE> mat,
                    const Controls& controls, const Qubit target) {
  return buildSingleQubitGateDD(*this, mat, controls, target);
}
Expected<mEdge> Package::makeTwoQubitGateDD(const TwoQubitGateMatrix& mat,
                                            const Qubit target0,
                                            const Qubit target1) {
  return makeTwoQubitGateDD(mat, Controls{}, target0, target1);
}
Expected<mEdge> Package::makeTwoQubitGateDD(const TwoQubitGateMatrix& mat,
                                            const Control& control,
                                            const Qubit target0,
                                            const Qubit target1) {
  return makeTwoQubitGateDD(mat, Controls{control}, target0, target1);
}
Expected<mEdge> Package::makeTwoQubitGateDD(const TwoQubitGateMatrix& mat,
                                            const Controls& controls,
                                            const Qubit target0,
                                            const Qubit target1) {
  return buildTwoQubitGateDD(*this, mat, controls, target0, target1);
}
Expected<mEdge> Package::makeTwoQubitGateDD(
    const std::span<const std::complex<fp>,
                    static_cast<std::size_t>(NEDGE) * NEDGE>
        mat,
    const Controls& controls, const Qubit target0, const Qubit target1) {
  return buildTwoQubitGateDD(*this, mat, controls, target0, target1);
}
Expected<mEdge> Package::makeThreeQubitGateDD(const ThreeQubitGateMatrix& mat,
                                              const Qubit target0,
                                              const Qubit target1,
                                              const Qubit target2) {
  return makeThreeQubitGateDD(mat, Controls{}, target0, target1, target2);
}
Expected<mEdge> Package::makeThreeQubitGateDD(const ThreeQubitGateMatrix& mat,
                                              const Control& control,
                                              const Qubit target0,
                                              const Qubit target1,
                                              const Qubit target2) {
  return makeThreeQubitGateDD(mat, Controls{control}, target0, target1,
                              target2);
}
Expected<mEdge> Package::makeThreeQubitGateDD(const ThreeQubitGateMatrix& mat,
                                              const Controls& controls,
                                              const Qubit target0,
                                              const Qubit target1,
                                              const Qubit target2) {
  return buildThreeQubitGateDD(*this, mat, controls, target0, target1, target2);
}
Expected<mEdge> Package::makeThreeQubitGateDD(
    const std::span<const std::complex<fp>,
                    static_cast<std::size_t>(THREE_QUBIT_GATE_DIM) *
                        THREE_QUBIT_GATE_DIM>
        mat,
    const Controls& controls, const Qubit target0, const Qubit target1,
    const Qubit target2) {
  return buildThreeQubitGateDD(*this, mat, controls, target0, target1, target2);
}

Expected<mEdge>
Package::makeGateDD(const std::span<const std::complex<fp>> matrix,
                    const std::span<const Qubit> targets,
                    const Controls& controls) {
  if (targets.size() >= std::numeric_limits<size_t>::digits / 2 ||
      matrix.size() != (size_t{1} << (2 * targets.size()))) {
    return createStringError(std::make_error_code(std::errc::invalid_argument),
                             "Matrix size does not match its target count.");
  }
  switch (targets.size()) {
  case 1:
    return makeGateDD(matrix.first<NEDGE>(), controls, targets[0]);
  case 2:
    return makeTwoQubitGateDD(matrix.first<NEDGE * NEDGE>(), controls,
                              targets[0], targets[1]);
  case 3:
    return makeThreeQubitGateDD(
        matrix.first<THREE_QUBIT_GATE_DIM * THREE_QUBIT_GATE_DIM>(), controls,
        targets[0], targets[1], targets[2]);
  default:
    break;
  }
  if (!controls.empty()) {
    return createStringError(
        std::make_error_code(std::errc::invalid_argument),
        "Sparse controls require one to three target qubits.");
  }
  if (targets.empty()) {
    return cn.lookup(mCachedEdge::terminal(matrix[0]));
  }
  // The matrix-size check bounds the number of operands by the size_t width.
  std::array<std::pair<Qubit, size_t>, std::numeric_limits<size_t>::digits / 2>
      storage{};
  const auto operands = std::span{storage}.first(targets.size());
  for (size_t i = 0; i < targets.size(); ++i) {
    if (targets[i] >= qubits()) {
      return gateQubitOutOfRange(qubits());
    }
    operands[i] = {targets[i], size_t{1} << (targets.size() - 1 - i)};
  }
  std::ranges::sort(operands, {}, &std::pair<Qubit, size_t>::first);
  if (std::ranges::adjacent_find(
          operands, {}, &std::pair<Qubit, size_t>::first) != operands.end()) {
    return gateQubitsNotDistinct();
  }
  const auto dimension = size_t{1} << targets.size();
  const auto root = buildMatrixDD(
      [matrix, dimension](const size_t row, const size_t col) {
        return matrix[(row * dimension) + col];
      },
      [&operands](const size_t level) { return operands[level]; },
      targets.size() - 1, 0, 0);
  return toMatrixDD(*this, root);
}

Expected<mEdge> Package::makeDDFromMatrix(const CMat& matrix) {
  if (std::ranges::any_of(matrix, [&matrix](const auto& row) {
        return row.size() != matrix.size();
      })) {
    return createStringError(std::make_error_code(std::errc::invalid_argument),
                             "Matrix must be square.");
  }
  return makeDDFromMatrix(matrix.size(),
                          [&matrix](const size_t row, const size_t col) {
                            return matrix[row][col];
                          });
}
void Package::clearComputeTables() {
  vectorAdd.clear();
  matrixAdd.clear();
  vectorAddMagnitudes.clear();
  matrixAddMagnitudes.clear();
  conjugateVector.clear();
  conjugateMatrixTranspose.clear();
  matrixMatrixMultiplication.clear();
  matrixVectorMultiplication.clear();
  vectorInnerProduct.clear();
  vectorKronecker.clear();
  matrixKronecker.clear();
  matrixTrace.clear();
}
Expected<std::string> Package::measureAll(vEdge& rootEdge, const bool collapse,
                                          std::mt19937_64& mt,
                                          const fp epsilon) {
  if (auto error = checkMeasurementNormalization(rootEdge, epsilon)) {
    return error;
  }

  if (rootEdge.isTerminal()) {
    return std::string{};
  }

  vEdge cur = rootEdge;
  const auto numberOfQubits = static_cast<std::size_t>(rootEdge.p->v) + 1U;

  std::string result(numberOfQubits, '0');

  std::uniform_real_distribution<fp> dist(0.0, 1.0);

  for (auto i = numberOfQubits; i > 0; --i) {
    auto p0 = measurementProbabilityZero(*cur.p, epsilon);
    if (!p0) {
      return p0.takeError();
    }

    const fp threshold = dist(mt);
    if (threshold < *p0) {
      cur = cur.p->e.at(0);
    } else {
      result[numberOfQubits - 1U - cur.p->v] = '1';
      cur = cur.p->e.at(1);
    }
  }

  if (collapse) {
    vEdge e = vEdge::one();
    std::array<vEdge, 2> edges{};
    for (std::size_t p = 0U; p < numberOfQubits; ++p) {
      if (result[numberOfQubits - 1U - p] == '0') {
        edges[0] = e;
        edges[1] = vEdge::zero();
      } else {
        edges[0] = vEdge::zero();
        edges[1] = e;
      }
      e = makeDDNode(static_cast<Qubit>(p), edges);
    }
    incRef(e);
    decRef(rootEdge);
    rootEdge = e;
  }

  return result;
}

Expected<std::map<std::string, size_t>> Package::sampleCounts(
    const vEdge& state, const std::span<const SamplingOutput> outputs,
    const size_t shots, std::mt19937_64& mt, const fp epsilon) {
  const size_t width = state.isTerminal() ? 0 : size_t{state.p->v} + 1;
  std::vector<std::vector<size_t>> positions(width);
  std::string outcome(outputs.size(), '0');
  size_t lowest = width;
  for (size_t i = 0; i < outputs.size(); ++i) {
    if (const auto* qubit = std::get_if<Qubit>(&outputs[i])) {
      if (*qubit >= width) {
        return createStringError(
            std::make_error_code(std::errc::invalid_argument),
            "Measurement qubit is outside the state.");
      }
      positions[*qubit].push_back(i);
      lowest = std::min(lowest, size_t{*qubit});
    } else {
      outcome[i] = std::get<bool>(outputs[i]) ? '1' : '0';
    }
  }
  std::map<std::string, size_t> counts;
  if (shots == 0) {
    return counts;
  }
  if (auto error = checkMeasurementNormalization(state, epsilon)) {
    return error;
  }
  if (lowest == width) {
    counts.emplace(std::move(outcome), shots);
    return counts;
  }
  const auto write = [&](const vNode& node, const bool one) {
    for (const auto offset : positions[node.v]) {
      outcome[offset] = one ? '1' : '0';
    }
  };
  std::uniform_real_distribution<fp> uniform(0., 1.);
  const auto visit = [&](auto&& self, const vNode* node,
                         size_t count) -> Error {
    while (node != nullptr && node->v >= lowest) {
      auto p0 = measurementProbabilityZero(*node, epsilon);
      if (!p0) {
        return p0.takeError();
      }
      // Unobserved branches with the same normalized suffix have the same
      // output distribution, regardless of their incoming weights or phases.
      if (positions[node->v].empty() && node->e[0].p == node->e[1].p) {
        node = node->e[0].p;
        continue;
      }
      if (count < 64) {
        for (size_t i = 0; i < count; ++i) {
          for (const auto* current = node;
               current != nullptr && current->v >= lowest;) {
            auto probability = measurementProbabilityZero(*current, epsilon);
            if (!probability) {
              return probability.takeError();
            }
            const bool one = uniform(mt) >= *probability;
            write(*current, one);
            current = current->e[one ? 1 : 0].p;
          }
          ++counts[outcome];
        }
        return Error::success();
      }
      auto zeros = count;
      if (*p0 != 1) {
        zeros =
            *p0 == 0 ? 0 : std::binomial_distribution<size_t>(count, *p0)(mt);
      }
      const auto ones = count - zeros;
      if (zeros != 0 && ones != 0) {
        const bool smallerOne = ones < zeros;
        write(*node, smallerOne);
        if (auto error = self(self, node->e[smallerOne ? 1 : 0].p,
                              smallerOne ? ones : zeros)) {
          return error;
        }
        write(*node, !smallerOne);
        count = smallerOne ? zeros : ones;
        node = node->e[smallerOne ? 0 : 1].p;
      } else {
        const bool one = zeros == 0;
        write(*node, one);
        node = node->e[one ? 1 : 0].p;
      }
    }
    counts[outcome] += count;
    return Error::success();
  };
  if (auto error = visit(visit, state.p, shots)) {
    return error;
  }
  return counts;
}
fp Package::assignProbabilities(const vEdge& edge,
                                std::unordered_map<const vNode*, fp>& probs) {
  auto const it = probs.find(edge.p);
  if (it != probs.end()) {
    return ComplexNumbers::mag2(edge.w) * it->second;
  }
  double sum{1};
  if (!edge.isTerminal()) {
    sum = assignProbabilities(edge.p->e[0], probs) +
          assignProbabilities(edge.p->e[1], probs);
  }

  probs.insert({edge.p, sum});

  return ComplexNumbers::mag2(edge.w) * sum;
}
std::pair<fp, fp>
Package::determineMeasurementProbabilities(const vEdge& rootEdge,
                                           const Qubit index) {
  assert(!rootEdge.isTerminal() && index <= rootEdge.p->v);
  if (rootEdge.p->v == index) {
    const auto probability = ComplexNumbers::mag2(rootEdge.w);
    const auto zero = static_cast<ComplexValue>(rootEdge.p->e[0].w);
    const auto one = static_cast<ComplexValue>(rootEdge.p->e[1].w);
    return std::pair{zero.approximatelyZero() ? 0. : probability * zero.mag2(),
                     one.approximatelyZero() ? 0. : probability * one.mag2()};
  }

#ifdef __cpp_lib_memory_resource
  std::pmr::monotonic_buffer_resource memory;
  std::pmr::unordered_map<const vNode*, fp> measurementProbabilities{&memory};
#else
  // macOS deployment targets before 14 do not provide memory resources.
  std::unordered_map<const vNode*, fp> measurementProbabilities;
#endif
  std::queue<const vNode*> q;

  measurementProbabilities.try_emplace(rootEdge.p,
                                       ComplexNumbers::mag2(rootEdge.w));
  q.push(rootEdge.p);

  while (q.front()->v != index) {
    const auto* ptr = q.front();
    q.pop();
    const fp prob = measurementProbabilities.at(ptr);

    for (const auto& edge : ptr->e) {
      const auto weight = static_cast<ComplexValue>(edge.w);
      if (weight.approximatelyZero()) {
        continue;
      }
      assert(!edge.isTerminal() && "Measurement qubit must be in the state.");
      const fp contribution = prob * weight.mag2();
      auto [it, inserted] =
          measurementProbabilities.try_emplace(edge.p, contribution);
      if (inserted) {
        q.push(edge.p);
      } else {
        it->second += contribution;
      }
    }
  }

  fp pzero{0};
  fp pone{0};
  while (!q.empty()) {
    const auto* ptr = q.front();
    q.pop();
    const fp prob = measurementProbabilities.at(ptr);
    const auto& s0 = ptr->e[0];
    if (const auto s0w = static_cast<ComplexValue>(s0.w);
        !s0w.approximatelyZero()) {
      pzero += prob * s0w.mag2();
    }
    const auto& s1 = ptr->e[1];
    if (const auto s1w = static_cast<ComplexValue>(s1.w);
        !s1w.approximatelyZero()) {
      pone += prob * s1w.mag2();
    }
  }

  return std::pair{pzero, pone};
}
Expected<char> Package::measureOneCollapsing(vEdge& rootEdge, const Qubit index,
                                             std::mt19937_64& mt,
                                             const fp epsilon) {
  if (rootEdge.isTerminal() || index > rootEdge.p->v) {
    return createStringError(std::make_error_code(std::errc::invalid_argument),
                             "Measurement qubit is outside the state.");
  }
  const auto [pzero, pone] = determineMeasurementProbabilities(rootEdge, index);
  const fp sum = pzero + pone;
  if (std::abs(sum - 1) > epsilon) {
    return createStringError(
        std::make_error_code(std::errc::argument_out_of_domain),
        "Numerical instability occurred during measurement: |alpha|^2 + "
        "|beta|^2 = " +
            std::to_string(pzero) + " + " + std::to_string(pone) + " = " +
            std::to_string(pzero + pone) + ", but should be 1!");
  }
  std::uniform_real_distribution<fp> dist(0., 1.);
  if (const auto threshold = dist(mt); threshold < pzero / sum) {
    performCollapsingMeasurement(rootEdge, index, pzero, true);
    return '0';
  }
  performCollapsingMeasurement(rootEdge, index, pone, false);
  return '1';
}
void Package::performCollapsingMeasurement(vEdge& rootEdge, const Qubit index,
                                           const fp probability,
                                           const bool measureZero) {
  assert(!rootEdge.isTerminal() && index <= rootEdge.p->v);
  vCachedEdge projected{};
  if (rootEdge.p->v == index) {
    std::array<vCachedEdge, RADIX> edges{};
    const auto& successor = rootEdge.p->e[measureZero ? 0 : 1];
    edges[measureZero ? 0 : 1] = {successor.p, successor.w};
    projected = makeDDNode(index, edges);
    projected.w = projected.w * static_cast<ComplexValue>(rootEdge.w);
  } else {
    std::array<mCachedEdge, NEDGE> edges{};
    edges[measureZero ? 0 : 3] = mCachedEdge::one();
    const auto projector = makeDDNode(index, edges);
    projected = project(rootEdge, projector.p, measureZero);
  }
  auto e = cn.lookup(projected);

  assert(probability > 0.);
  e.w = cn.lookup(e.w / std::sqrt(probability));
  incRef(e);
  decRef(rootEdge);
  rootEdge = e;
}
vCachedEdge Package::project(const vEdge& state, mNode* projector,
                             const bool measureZero) {
  if (state.w.exactlyZero()) {
    return vCachedEdge::zero();
  }
  assert(!state.isTerminal());
  const auto key = matrixVectorMultiplication.hash(projector, state.p);
  if (const auto* cached =
          matrixVectorMultiplication.lookupAt(key, projector, state.p);
      cached != nullptr) {
    return {cached->p, cached->w * static_cast<ComplexValue>(state.w)};
  }

  std::array<vCachedEdge, RADIX> edges{};
  if (state.p->v == projector->v) {
    const auto& successor = state.p->e[measureZero ? 0 : 1];
    edges[measureZero ? 0 : 1] = {successor.p, successor.w};
  } else {
    edges = {
        project(state.p->e[0], projector, measureZero),
        project(state.p->e[1], projector, measureZero),
    };
  }
  auto result = makeDDNode(state.p->v, edges);
  matrixVectorMultiplication.insertAt(key, projector, state.p, result);
  result.w = result.w * static_cast<ComplexValue>(state.w);
  return result;
}

vEdge Package::conjugate(const vEdge& a) {
  const auto r = conjugateRec(a);
  return {.p = r.p, .w = cn.lookup(r.w)};
}
vCachedEdge Package::conjugateRec(const vEdge& a) {
  if (a.isZeroTerminal()) {
    return vCachedEdge::zero();
  }

  if (a.isTerminal()) {
    return {a.p, ComplexNumbers::conj(a.w)};
  }

  if (const auto* r = conjugateVector.lookup(a.p); r != nullptr) {
    return {r->p, r->w * ComplexNumbers::conj(a.w)};
  }

  std::array<vCachedEdge, 2> e{};
  e[0] = conjugateRec(a.p->e[0]);
  e[1] = conjugateRec(a.p->e[1]);
  auto res = makeDDNode(a.p->v, e);
  conjugateVector.insert(a.p, res);
  res.w = res.w * ComplexNumbers::conj(a.w);
  return res;
}
mEdge Package::conjugateTranspose(const mEdge& a) {
  const auto r = conjugateTransposeRec(a);
  return cn.lookup(r);
}
mCachedEdge Package::conjugateTransposeRec(const mEdge& a) {
  if (a.isTerminal()) { // terminal case
    return {a.p, ComplexNumbers::conj(a.w)};
  }

  if (const auto* r = conjugateMatrixTranspose.lookup(a.p); r != nullptr) {
    return {r->p, r->w * ComplexNumbers::conj(a.w)};
  }

  std::array<mCachedEdge, NEDGE> e{};
  // conjugate transpose submatrices and rearrange as required
  for (auto i = 0U; i < RADIX; ++i) {
    for (auto j = 0U; j < RADIX; ++j) {
      e[(RADIX * i) + j] = conjugateTransposeRec(a.p->e[(RADIX * j) + i]);
    }
  }
  auto const res = makeDDNode(a.p->v, e);

  conjugateMatrixTranspose.insert(a.p, res);

  // adjust top weight including conjugate
  return {res.p, res.w * ComplexNumbers::conj(a.w)};
}
template <class Node>
CachedEdge<Node> Package::multiply2(const mEdge& x, const Edge<Node>& y,
                                    Qubit var) {
  using ResultEdge = CachedEdge<Node>;

  if (x.w.exactlyZero() || y.w.exactlyZero()) {
    return ResultEdge::zero();
  }

  const auto xWeight = static_cast<ComplexValue>(x.w);
  const auto yWeight = static_cast<ComplexValue>(y.w);
  const auto rWeight = xWeight * yWeight;
  if (dd::isIdentity(x)) {
    return {y.p, rWeight};
  }

  if constexpr (IsMatrix<Node>) {
    if (dd::isIdentity(y)) {
      return {x.p, rWeight};
    }
  }

  auto& computeTable = getMultiplicationComputeTable<Node>();
  const auto key = computeTable.hash(x.p, y.p);
  if (const auto* r = computeTable.lookupAt(key, x.p, y.p); r != nullptr) {
    return {r->p, r->w * rWeight};
  }

  if constexpr (IsMatrix<Node>) {
    var = std::max(x.p->v, y.p->v);
  }

  const auto successor = [var]<class T>(const Edge<T>& edge, size_t index) {
    if (!edge.isTerminal() && edge.p->v == var) {
      return edge.p->e[index];
    }
    return index == 0 || index == 3 ? Edge<T>{edge.p, Complex::one()}
                                    : Edge<T>::zero();
  };
  constexpr std::size_t n = std::tuple_size_v<decltype(y.p->e)>;

  constexpr std::size_t rows = RADIX;
  constexpr std::size_t cols = n == NEDGE ? RADIX : 1U;

  std::array<ResultEdge, n> edge{};
  if (x.p->v < var && !y.isTerminal() && y.p->v == var) {
    // The left operand acts as identity at this level.
    for (std::size_t i = 0; i < n; ++i) {
      edge[i] =
          multiply2(mEdge{.p = x.p, .w = Complex::one()}, y.p->e[i], var - 1);
    }
  } else {
    for (auto i = 0U; i < rows; i++) {
      for (auto j = 0U; j < cols; j++) {
        const auto idx = (cols * i) + j;
        edge[idx] = ResultEdge::zero();
        for (auto k = 0U; k < rows; k++) {
          const auto e1 = successor(x, (rows * i) + k);
          const auto e2 = successor(y, j + (cols * k));
          const auto v = static_cast<Qubit>(var - 1);
          const auto m = multiply2(e1, e2, v);

          if (k == 0 || edge[idx].w.exactlyZero()) {
            edge[idx] = m;
          } else if (!m.w.exactlyZero()) {
            edge[idx] = add2(edge[idx], m, v);
          }
        }
      }
    }
  }

  auto e = makeDDNode(var, edge);
  computeTable.insertAt(key, x.p, y.p, e);

  e.w = e.w * rWeight;
  return e;
}

template vCachedEdge Package::multiply2(const mEdge&, const vEdge&, Qubit);
template mCachedEdge Package::multiply2(const mEdge&, const mEdge&, Qubit);

VectorDD Package::applyOperation(const MatrixDD& operation, const VectorDD& e) {
  const auto tmp = multiply(operation, e);
  incRef(tmp);
  decRef(e);
  garbageCollect();
  return tmp;
}
MatrixDD Package::applyOperation(const MatrixDD& operation, const MatrixDD& e,
                                 const bool applyFromLeft) {
  const MatrixDD tmp =
      applyFromLeft ? multiply(operation, e) : multiply(e, operation);
  incRef(tmp);
  decRef(e);
  garbageCollect();
  return tmp;
}
ComplexValue Package::innerProduct(const vEdge& x, const vEdge& y) {
  if (x.isTerminal() != y.isTerminal()) {
    return 0.;
  }
  return innerProduct({.p = x.p, .w = ComplexNumbers::conj(x.w)}, y,
                      std::max(x.minWidth(), y.minWidth()));
}
fp Package::fidelity(const vEdge& x, const vEdge& y) {
  return innerProduct(x, y).mag2();
}
Expected<fp>
Package::fidelityOfMeasurementOutcomes(const vEdge& e, const SparsePVec& probs,
                                       const Permutation& permutation) {
  const auto numQubits =
      e.isTerminal() ? size_t{0} : static_cast<size_t>(e.p->v) + 1U;
  if (numQubits > std::numeric_limits<size_t>::digits ||
      permutation.size() > std::numeric_limits<size_t>::digits) {
    return createStringError(
        std::make_error_code(std::errc::result_out_of_range),
        "Measurement outcomes must fit size_t.");
  }
  for (const auto& [physical, logical] : permutation) {
    if (physical >= numQubits || logical >= permutation.size()) {
      return createStringError(
          std::make_error_code(std::errc::result_out_of_range),
          "Measurement permutation index is out of range.");
    }
  }
  if (e.w.approximatelyZero()) {
    return 0.;
  }
  return fidelityOfMeasurementOutcomesRecursive(e, probs, 0, permutation,
                                                numQubits);
}

ComplexValue Package::innerProduct(const vEdge& x, const vEdge& y,
                                   const size_t var) {
  const auto xWeight = static_cast<ComplexValue>(x.w);
  if (xWeight.approximatelyZero()) {
    return 0;
  }
  const auto yWeight = static_cast<ComplexValue>(y.w);
  if (yWeight.approximatelyZero()) {
    return 0;
  }

  const auto rWeight = xWeight * yWeight;
  if (var == 0) { // Multiplies terminal weights
    return rWeight;
  }

  const auto key = vectorInnerProduct.hash(x.p, y.p);
  if (const auto* r = vectorInnerProduct.lookupAt(key, x.p, y.p);
      r != nullptr) {
    return r->w * rWeight;
  }

  const auto w = static_cast<Qubit>(var - 1U);
  ComplexValue sum = 0;
  // Iterates through edge weights recursively until terminal
  for (auto i = 0U; i < RADIX; i++) {
    vEdge e1{};
    if (!x.isTerminal() && x.p->v == w) {
      e1 = x.p->e[i];
      e1.w = ComplexNumbers::conj(e1.w);
    } else {
      e1 = {.p = x.p, .w = Complex::one()};
    }
    vEdge e2{};
    if (!y.isTerminal() && y.p->v == w) {
      e2 = y.p->e[i];
    } else {
      e2 = {.p = y.p, .w = Complex::one()};
    }
    sum += innerProduct(e1, e2, w);
  }
  vectorInnerProduct.insertAt(key, x.p, y.p, vCachedEdge::terminal(sum));
  return sum * rWeight;
}
fp Package::fidelityOfMeasurementOutcomesRecursive(
    const vEdge& e, const SparsePVec& probs, const std::size_t i,
    const Permutation& permutation, const std::size_t nQubits) {
  const auto top = ComplexNumbers::mag(e.w);
  if (e.isTerminal()) {
    auto idx = i;
    if (!permutation.empty()) {
      const auto binaryString = intToBinaryString(i, nQubits);
      std::string filteredString(permutation.size(), '0');
      for (const auto& [physical, logical] : permutation) {
        filteredString[logical] = binaryString[physical];
      }
      [[maybe_unused]] const auto parsed = std::from_chars(
          filteredString.data(), std::to_address(filteredString.end()), idx, 2);
      assert(parsed.ec == std::errc{});
    }
    if (auto const it = probs.find(idx); it != probs.end()) {
      return top * std::sqrt(it->second);
    }
    return 0.;
  }

  const std::size_t leftIdx = i;
  fp leftContribution = 0.;
  if (!e.p->e[0].w.approximatelyZero()) {
    leftContribution = fidelityOfMeasurementOutcomesRecursive(
        e.p->e[0], probs, leftIdx, permutation, nQubits);
  }

  const std::size_t rightIdx = i | (1ULL << e.p->v);
  auto rightContribution = 0.;
  if (!e.p->e[1].w.approximatelyZero()) {
    rightContribution = fidelityOfMeasurementOutcomesRecursive(
        e.p->e[1], probs, rightIdx, permutation, nQubits);
  }

  return top * (leftContribution + rightContribution);
}
Expected<fp> Package::expectationValue(const mEdge& x, const vEdge& y) {
  if (x.minWidth() > y.minWidth()) {
    return createStringError(
        std::make_error_code(std::errc::invalid_argument),
        "Observable must not act on more qubits than the state to "
        "compute the expectation value.");
  }

  const auto yPrime = multiply(x, y);
  const ComplexValue expValue = innerProduct(y, yPrime);

  assert(RealNumber::approximatelyZero(expValue.i));
  return expValue.r;
}

Expected<std::vector<fp>>
Package::expectationValues(const vEdge& state,
                           const std::span<const PauliObservable> observables) {
  if (vEdge::trackingRequired(state) && !getRootSet<vNode>().contains(state)) {
    return createStringError(
        std::make_error_code(std::errc::invalid_argument),
        "State must have a live reference in this package.");
  }
  const auto numQubits =
      state.isTerminal() ? size_t{0} : static_cast<size_t>(state.p->v) + 1U;
  for (const auto& observable : observables) {
    for (const auto& term : observable) {
      if (term.paulis.size() != numQubits ||
          term.paulis.find_first_not_of("IXYZ") != std::string::npos ||
          !std::isfinite(term.coefficient)) {
        return createStringError(
            std::make_error_code(std::errc::invalid_argument),
            "Pauli terms need matching IXYZ labels and "
            "finite real coefficients.");
      }
    }
  }
  llvm::DenseMap<llvm::StringRef, fp> expectations;
  std::vector<fp> values;
  values.reserve(observables.size());
  for (const auto& observable : observables) {
    fp value = 0.;
    for (const auto& term : observable) {
      if (term.coefficient == 0.) {
        continue;
      }
      auto [entry, inserted] = expectations.try_emplace(term.paulis, 1.);
      if (inserted && term.paulis.find_first_not_of('I') != std::string::npos) {
        const auto lowest = static_cast<Qubit>(
            numQubits - term.paulis.find_last_not_of('I') - 1);
        llvm::DenseMap<std::tuple<vNode*, vNode*, size_t>, ComplexValue> memo;
        const auto contract = [&](const auto& self, const vEdge& left,
                                  const vEdge& right,
                                  const size_t levels) -> ComplexValue {
          if (levels <= lowest) {
            return innerProduct(
                {.p = left.p, .w = ComplexNumbers::conj(left.w)}, right,
                static_cast<Qubit>(levels));
          }
          const auto weight =
              ComplexNumbers::conj(left.w) * static_cast<ComplexValue>(right.w);
          if (left.w.approximatelyZero() || right.w.approximatelyZero()) {
            return 0.;
          }
          const auto key = std::tuple{left.p, right.p, levels};
          if (const auto found = memo.find(key); found != memo.end()) {
            return found->second * weight;
          }
          const auto qubit = static_cast<Qubit>(levels - 1);
          const auto pauli = term.paulis[numQubits - levels];
          ComplexValue sum = 0.;
          for (size_t row = 0; row < RADIX; ++row) {
            const auto column = (pauli == 'X' || pauli == 'Y') ? 1 - row : row;
            const auto bra = !left.isTerminal() && left.p->v == qubit
                                 ? left.p->e[row]
                                 : vEdge{.p = left.p, .w = Complex::one()};
            const auto ket = !right.isTerminal() && right.p->v == qubit
                                 ? right.p->e[column]
                                 : vEdge{.p = right.p, .w = Complex::one()};
            auto contribution = self(self, bra, ket, qubit);
            if (pauli == 'Y') {
              contribution =
                  contribution * ComplexValue{0., row == 0 ? -1. : 1.};
            } else if (pauli == 'Z' && row == 1) {
              contribution = contribution * ComplexValue{-1.};
            }
            sum += contribution;
          }
          if (memo.size() < config_.ctVecInnerProdNumBucket) {
            memo.try_emplace(key, sum);
          }
          return sum * weight;
        };
        entry->second = contract(contract, state, state, numQubits).r;
      }
      value += term.coefficient * entry->second;
    }
    if (!std::isfinite(value)) {
      return createStringError(
          std::make_error_code(std::errc::result_out_of_range),
          "Pauli expectation is not finite.");
    }
    values.push_back(value);
  }
  return values;
}
Expected<mEdge> Package::partialTrace(const mEdge& a,
                                      const std::vector<bool>& eliminate) {
  if (auto error = a.checkWidth(eliminate.size())) {
    return error;
  }
  const auto width = a.minWidth();
  std::vector<size_t> eliminatedBelow(width + 1);
  for (size_t q = 0; q < width; ++q) {
    eliminatedBelow[q + 1] =
        eliminatedBelow[q] + static_cast<size_t>(eliminate[q]);
  }
  auto const r = trace(a, eliminatedBelow);
  return cn.lookup(r);
}
Expected<ComplexValue> Package::trace(const mEdge& a,
                                      const std::size_t numQubits) {
  if (a.isTerminal()) {
    return static_cast<ComplexValue>(a.w);
  }
  if (auto error = a.checkWidth(numQubits)) {
    return error;
  }
  const auto width = a.minWidth();
  std::vector<size_t> eliminatedBelow(width + 1);
  std::iota(eliminatedBelow.begin(), eliminatedBelow.end(), size_t{0});
  return trace(a, eliminatedBelow).w;
}
bool Package::isCloseToIdentity(const mEdge& m, const fp tol,
                                const std::vector<bool>& garbage,
                                const bool checkCloseToOne) {
  llvm::SmallPtrSet<const mNode*, 32> visited;
  llvm::SmallVector<const mNode*> pending{m.p};
  while (!pending.empty()) {
    const auto* node = pending.pop_back_val();
    if (node == nullptr || !visited.insert(node).second) {
      continue;
    }
    if (node->v < garbage.size() && garbage[node->v]) {
      for (const auto& edge : node->e) {
        pending.push_back(edge.p);
      }
      continue;
    }
    const auto mag1 = dd::ComplexNumbers::mag(node->e[1U].w);
    const auto mag2 = dd::ComplexNumbers::mag(node->e[2U].w);
    if (mag1 > tol || mag2 > tol) {
      return false;
    }

    if (checkCloseToOne) {
      const auto weight0 = static_cast<ComplexValue>(node->e[0U].w);
      if (std::hypot(weight0.r - 1.0, weight0.i) > tol) {
        return false;
      }

      // Ancillary qubits also permit a zero lower diagonal weight.
      const auto weight3 = static_cast<ComplexValue>(node->e[3U].w);
      if (weight3.mag() > tol && std::hypot(weight3.r - 1.0, weight3.i) > tol) {
        return false;
      }
    }
    pending.push_back(node->e[3].p);
    pending.push_back(node->e[0].p);
  }
  return true;
}

mCachedEdge Package::trace(const mEdge& a,
                           const std::span<const size_t> eliminatedBelow) {
  const auto aWeight = static_cast<ComplexValue>(a.w);
  if (aWeight.exactlyZero()) {
    return mCachedEdge::zero();
  }
  if (dd::isIdentity(a)) {
    return {a.p, aWeight};
  }

  const auto v = a.p->v;
  const auto below = eliminatedBelow[v];
  const auto through = eliminatedBelow[static_cast<size_t>(v) + 1];
  if (through == 0) {
    return {a.p, aWeight};
  }

  if (through != below) {
    // Only complete traces are independent of the elimination mask.
    const bool eliminateAll = through == static_cast<size_t>(v) + 1;
    if (eliminateAll) {
      if (const auto* r = getTraceComputeTable().lookup(a.p); r != nullptr) {
        return {r->p, r->w * aWeight};
      }
    }

    const auto nextLevel = static_cast<Qubit>(v == below ? 0 : v - below - 1);
    auto r = add2(trace(a.p->e[0], eliminatedBelow),
                  trace(a.p->e[3], eliminatedBelow), nextLevel);
    r.w = r.w / 2.0;
    if (eliminateAll) {
      getTraceComputeTable().insert(a.p, r);
    }
    r.w = r.w * aWeight;
    return r;
  }

  std::array<mCachedEdge, NEDGE> edge{};
  std::ranges::transform(a.p->e, edge.begin(),
                         [this, eliminatedBelow](const mEdge& e) {
                           return trace(e, eliminatedBelow);
                         });
  auto r = makeDDNode(static_cast<Qubit>(v - below), edge);
  r.w = r.w * aWeight;
  return r;
}
mEdge Package::makeIdent() { return mEdge::one(); }
mEdge Package::createInitialMatrix(const std::vector<bool>& ancillary) {
  return reduceAncillae(makeIdent(), ancillary);
}
mEdge Package::reduceAncillae(mEdge e, const std::vector<bool>& ancillary,
                              const bool regular) {
  if (std::ranges::none_of(ancillary, [](const bool v) { return v; }) ||
      e.isZeroTerminal()) {
    return e;
  }

  if (dd::isIdentity(e)) {
    auto g = e;
    for (auto i = 0U; i < ancillary.size(); ++i) {
      if (ancillary[i]) {
        g = makeDDNode(
            static_cast<Qubit>(i),
            std::array{g, mEdge::zero(), mEdge::zero(), mEdge::zero()});
      }
    }
    incRef(g);
    return g;
  }

  Qubit lowerbound = 0;
  for (auto i = 0U; i < ancillary.size(); ++i) {
    if (ancillary[i]) {
      lowerbound = static_cast<Qubit>(i);
      break;
    }
  }

  auto g = CachedEdge<mNode>{e.p, 1.};
  if (e.p->v >= lowerbound) {
    g = reduceAncillaeRecursion(e.p, ancillary, lowerbound, regular);
  }

  for (std::size_t i = e.p->v + 1; i < ancillary.size(); ++i) {
    if (ancillary[i]) {
      g = makeDDNode(static_cast<Qubit>(i), std::array{
                                                g,
                                                mCachedEdge::zero(),
                                                mCachedEdge::zero(),
                                                mCachedEdge::zero(),
                                            });
    }
  }
  const auto res = cn.lookup(mCachedEdge{g.p, g.w * e.w});
  incRef(res);
  decRef(e);
  return res;
}
vEdge Package::reduceGarbage(vEdge& e, const std::vector<bool>& garbage,
                             const bool normalizeWeights) {
  if (!normalizeWeights &&
      (std::ranges::none_of(garbage, [](bool v) { return v; }) ||
       e.isTerminal())) {
    return e;
  }
  Qubit lowerbound = 0;
  for (std::size_t i = 0U; i < garbage.size(); ++i) {
    if (garbage[i]) {
      lowerbound = static_cast<Qubit>(i);
      break;
    }
  }
  if (!normalizeWeights && e.p->v < lowerbound) {
    return e;
  }
  const auto f =
      reduceGarbageRecursion(e.p, garbage, lowerbound, normalizeWeights);
  auto weight = e.w * f.w;
  if (normalizeWeights) {
    weight = weight.mag();
  }
  const auto res = vEdge{.p = f.p, .w = cn.lookup(weight)};
  incRef(res);
  decRef(e);
  return res;
}
mEdge Package::reduceGarbage(const mEdge& e, const std::vector<bool>& garbage,
                             const bool regular, const bool normalizeWeights) {
  if (!normalizeWeights &&
      (std::ranges::none_of(garbage, [](bool v) { return v; }) ||
       e.isZeroTerminal())) {
    return e;
  }

  if (dd::isIdentity(e)) {
    auto g = e;
    for (auto i = 0U; i < garbage.size(); ++i) {
      if (garbage[i]) {
        if (regular) {
          g = makeDDNode(static_cast<Qubit>(i),
                         std::array{g, g, mEdge::zero(), mEdge::zero()});
        } else {
          g = makeDDNode(static_cast<Qubit>(i),
                         std::array{g, mEdge::zero(), g, mEdge::zero()});
        }
      }
    }
    incRef(g);
    return g;
  }

  Qubit lowerbound = 0;
  for (auto i = 0U; i < garbage.size(); ++i) {
    if (garbage[i]) {
      lowerbound = static_cast<Qubit>(i);
      break;
    }
  }

  auto g = CachedEdge<mNode>{e.p, 1.};
  if (e.p->v >= lowerbound || normalizeWeights) {
    g = reduceGarbageRecursion(e.p, garbage, lowerbound, regular,
                               normalizeWeights);
  }

  for (std::size_t i = e.p->v + 1; i < garbage.size(); ++i) {
    if (garbage[i]) {
      if (regular) {
        g = makeDDNode(
            static_cast<Qubit>(i),
            std::array{g, g, mCachedEdge::zero(), mCachedEdge::zero()});
      } else {
        g = makeDDNode(
            static_cast<Qubit>(i),
            std::array{g, mCachedEdge::zero(), g, mCachedEdge::zero()});
      }
    }
  }

  auto weight = g.w * e.w;
  if (normalizeWeights) {
    weight = weight.mag();
  }
  const auto res = cn.lookup(mCachedEdge{g.p, weight});

  incRef(res);
  decRef(e);
  return res;
}
mCachedEdge Package::reduceAncillaeRecursion(mNode* p,
                                             const std::vector<bool>& ancillary,
                                             const Qubit lowerbound,
                                             const bool regular) {
  if (p->v < lowerbound) {
    return {p, 1.};
  }

  std::array<mCachedEdge, NEDGE> edges{};
  std::bitset<NEDGE> handled{};
  for (auto i = 0U; i < NEDGE; ++i) {
    // no need to reduce ancillaries for entries that will be zeroed anyway
    if (ancillary[p->v] &&
        ((i == 3) || (i == 1 && regular) || (i == 2 && !regular))) {
      continue;
    }
    if (handled.test(i)) {
      continue;
    }

    if (p->e[i].isZeroTerminal()) {
      edges[i] = {p->e[i].p, p->e[i].w};
      handled.set(i);
      continue;
    }

    if (dd::isIdentity(p->e[i])) {
      auto g = mCachedEdge::one();
      for (auto j = lowerbound; j < p->v; ++j) {
        if (ancillary[j]) {
          g = makeDDNode(j, std::array{
                                g,
                                mCachedEdge::zero(),
                                mCachedEdge::zero(),
                                mCachedEdge::zero(),
                            });
        }
      }
      edges[i] = {g.p, p->e[i].w};
      handled.set(i);
      continue;
    }

    edges[i] =
        reduceAncillaeRecursion(p->e[i].p, ancillary, lowerbound, regular);
    for (Qubit j = p->e[i].p->v + 1U; j < p->v; ++j) {
      if (ancillary[j]) {
        edges[i] = makeDDNode(j, std::array{
                                     edges[i],
                                     mCachedEdge::zero(),
                                     mCachedEdge::zero(),
                                     mCachedEdge::zero(),
                                 });
      }
    }

    for (auto j = i + 1U; j < NEDGE; ++j) {
      if (p->e[i].p == p->e[j].p) {
        edges[j] = edges[i];
        edges[j].w = edges[j].w * p->e[j].w;
        handled.set(j);
      }
    }
    edges[i].w = edges[i].w * p->e[i].w;
    handled.set(i);
  }
  if (!ancillary[p->v]) {
    return makeDDNode(p->v, edges);
  }

  // something to reduce for this qubit
  if (regular) {
    return makeDDNode(p->v, std::array{
                                edges[0],
                                mCachedEdge::zero(),
                                edges[2],
                                mCachedEdge::zero(),
                            });
  }
  return makeDDNode(p->v, std::array{
                              edges[0],
                              edges[1],
                              mCachedEdge::zero(),
                              mCachedEdge::zero(),
                          });
}
vCachedEdge Package::reduceGarbageRecursion(vNode* p,
                                            const std::vector<bool>& garbage,
                                            const Qubit lowerbound,
                                            const bool normalizeWeights) {
  if (!normalizeWeights && p->v < lowerbound) {
    return {p, 1.};
  }

  std::array<vCachedEdge, RADIX> edges{};
  std::bitset<RADIX> handled{};
  for (auto i = 0U; i < RADIX; ++i) {
    if (!handled.test(i)) {
      if (p->e[i].isTerminal()) {
        const auto weight = normalizeWeights
                                ? ComplexNumbers::mag(p->e[i].w)
                                : static_cast<ComplexValue>(p->e[i].w);
        edges[i] = {p->e[i].p, weight};
      } else {
        edges[i] = reduceGarbageRecursion(p->e[i].p, garbage, lowerbound,
                                          normalizeWeights);
        for (auto j = i + 1; j < RADIX; ++j) {
          if (p->e[i].p == p->e[j].p) {
            edges[j] = edges[i];
            edges[j].w = edges[j].w * p->e[j].w;
            if (normalizeWeights) {
              edges[j].w = edges[j].w.mag();
            }
            handled.set(j);
          }
        }
        edges[i].w = edges[i].w * p->e[i].w;
        if (normalizeWeights) {
          edges[i].w = edges[i].w.mag();
        }
      }
      handled.set(i);
    }
  }
  if (!garbage[p->v]) {
    return makeDDNode(p->v, edges);
  }
  // something to reduce for this qubit
  return makeDDNode(p->v, std::array{
                              addMagnitudes(edges[0], edges[1], p->v - 1),
                              vCachedEdge::zero(),
                          });
}
mCachedEdge Package::reduceGarbageRecursion(mNode* p,
                                            const std::vector<bool>& garbage,
                                            const Qubit lowerbound,
                                            const bool regular,
                                            const bool normalizeWeights) {
  if (!normalizeWeights && p->v < lowerbound) {
    return {p, 1.};
  }

  std::array<mCachedEdge, NEDGE> edges{};
  std::bitset<NEDGE> handled{};
  for (auto i = 0U; i < NEDGE; ++i) {
    if (handled.test(i)) {
      continue;
    }

    if (p->e[i].isZeroTerminal()) {
      edges[i] = mCachedEdge::zero();
      handled.set(i);
      continue;
    }

    if (dd::isIdentity(p->e[i])) {
      edges[i] = mCachedEdge::one();
      for (auto j = lowerbound; j < p->v; ++j) {
        if (garbage[j]) {
          if (regular) {
            edges[i] = makeDDNode(j, std::array{
                                         edges[i],
                                         edges[i],
                                         mCachedEdge::zero(),
                                         mCachedEdge::zero(),
                                     });
          } else {
            edges[i] = makeDDNode(j, std::array{
                                         edges[i],
                                         mCachedEdge::zero(),
                                         edges[i],
                                         mCachedEdge::zero(),
                                     });
          }
        }
      }
      if (normalizeWeights) {
        edges[i].w = edges[i].w * ComplexNumbers::mag(p->e[i].w);
      } else {
        edges[i].w = edges[i].w * p->e[i].w;
      }
      handled.set(i);
      continue;
    }

    edges[i] = reduceGarbageRecursion(p->e[i].p, garbage, lowerbound, regular,
                                      normalizeWeights);
    for (Qubit j = p->e[i].p->v + 1U; j < p->v; ++j) {
      if (garbage[j]) {
        if (regular) {
          edges[i] = makeDDNode(j, std::array{
                                       edges[i],
                                       edges[i],
                                       mCachedEdge::zero(),
                                       mCachedEdge::zero(),
                                   });
        } else {
          edges[i] = makeDDNode(j, std::array{
                                       edges[i],
                                       mCachedEdge::zero(),
                                       edges[i],
                                       mCachedEdge::zero(),
                                   });
        }
      }
    }

    for (auto j = i + 1; j < NEDGE; ++j) {
      if (p->e[i].p == p->e[j].p) {
        edges[j] = edges[i];
        edges[j].w = edges[j].w * p->e[j].w;
        if (normalizeWeights) {
          edges[j].w = edges[j].w.mag();
        }
        handled.set(j);
      }
    }
    edges[i].w = edges[i].w * p->e[i].w;
    if (normalizeWeights) {
      edges[i].w = edges[i].w.mag();
    }
    handled.set(i);
  }
  if (!garbage[p->v]) {
    return makeDDNode(p->v, edges);
  }

  if (regular) {
    return makeDDNode(p->v, std::array{
                                addMagnitudes(edges[0], edges[2], p->v - 1),
                                addMagnitudes(edges[1], edges[3], p->v - 1),
                                mCachedEdge::zero(),
                                mCachedEdge::zero(),
                            });
  }
  return makeDDNode(p->v, std::array{
                              addMagnitudes(edges[0], edges[1], p->v - 1),
                              mCachedEdge::zero(),
                              addMagnitudes(edges[2], edges[3], p->v - 1),
                              mCachedEdge::zero(),
                          });
}
} // namespace dd
