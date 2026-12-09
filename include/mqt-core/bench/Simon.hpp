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

#include "bench/Evaluation.hpp"
#include "bench/mqt_core_bench_export.h"

#include "llvm/Support/Error.h"

#include <cstddef>
#include <string>
#include <string_view>

namespace mqt::bench {

/// Parameters for Simon's algorithm.
struct SimonOptions {
  static constexpr size_t MAX_BITS = 1'075;

  /// Nonzero big-endian bitstring that gives the oracle's XOR period.
  std::string hiddenBitstring;
};

/// Benchmark for Simon's algorithm.
///
/// The result is uniform over bitstrings whose binary dot product with the
/// hidden bitstring is zero.
class MQT_CORE_BENCH_EXPORT Simon final {
public:
  [[nodiscard]] static llvm::Expected<Simon> create(SimonOptions options);

  [[nodiscard]] const SimonOptions& options() const noexcept;
  [[nodiscard]] const Output& output() const noexcept;
  /// Return the ideal probability of a big-endian logical outcome.
  ///
  /// Requires a binary outcome of output().width bits.
  [[nodiscard]] double probability(std::string_view outcome) const;
  /// Compare sampled logical outcomes with the ideal distribution.
  [[nodiscard]] llvm::Expected<Evaluation> evaluate(const Counts& counts) const;

private:
  explicit Simon(SimonOptions options);

  SimonOptions options_;
  Output output_;
};

} // namespace mqt::bench
