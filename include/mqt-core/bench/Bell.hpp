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
#include <string_view>

namespace mqt::bench {

/// Parameters for independent Bell pairs.
struct BellOptions {
  static constexpr size_t MAX_PAIRS = 1'074;

  /// Number of adjacent pairs, from 1 through MAX_PAIRS.
  size_t pairs;
};

/// Benchmark for independent Bell pairs.
///
/// Each adjacent pair yields 00 or 11 with equal probability.
class MQT_CORE_BENCH_EXPORT Bell final {
public:
  [[nodiscard]] static llvm::Expected<Bell> create(BellOptions options);

  [[nodiscard]] const BellOptions& options() const noexcept;
  [[nodiscard]] const Output& output() const noexcept;
  /// Return the ideal probability of a big-endian logical outcome.
  ///
  /// Requires a binary outcome of output().width bits.
  [[nodiscard]] double probability(std::string_view outcome) const;
  /// Compare sampled logical outcomes with the ideal distribution.
  [[nodiscard]] llvm::Expected<Evaluation> evaluate(const Counts& counts) const;

private:
  explicit Bell(BellOptions options);

  BellOptions options_;
  Output output_;
};

} // namespace mqt::bench
