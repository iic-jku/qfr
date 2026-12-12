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

/// Parameters for superdense coding.
struct SuperdenseCodingOptions {
  static constexpr size_t MAX_BITS = 1'000'000;

  /// Big-endian binary message of at least two bits.
  std::string message;
};

/// Benchmark for superdense coding.
///
/// The receiver decodes the complete message from a shared GHZ state.
class MQT_CORE_BENCH_EXPORT SuperdenseCoding final {
public:
  [[nodiscard]] static llvm::Expected<SuperdenseCoding>
  create(SuperdenseCodingOptions options);

  [[nodiscard]] const SuperdenseCodingOptions& options() const noexcept;
  [[nodiscard]] const Output& output() const noexcept;
  /// Return the ideal probability of a big-endian logical outcome.
  ///
  /// Requires a binary outcome of output().width bits.
  [[nodiscard]] double probability(std::string_view outcome) const;
  /// Compare sampled logical outcomes with the ideal distribution.
  [[nodiscard]] llvm::Expected<Evaluation> evaluate(const Counts& counts) const;

private:
  explicit SuperdenseCoding(SuperdenseCodingOptions options);

  SuperdenseCodingOptions options_;
  Output output_;
};

} // namespace mqt::bench
