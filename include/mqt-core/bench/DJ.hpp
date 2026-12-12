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

/// Parameters for the Deutsch–Jozsa algorithm.
struct DJOptions {
  static constexpr size_t MAX_BITS = 1'000'000;

  /// Big-endian mask for the binary dot product with the input.
  std::string mask;
  /// Constant term of the affine oracle.
  bool offset = false;
};

/// Benchmark for the Deutsch–Jozsa algorithm.
///
/// The oracle is constant for an all-zero mask and balanced otherwise.
/// The ideal result is the mask for either value of the offset.
class MQT_CORE_BENCH_EXPORT DJ final {
public:
  [[nodiscard]] static llvm::Expected<DJ> create(DJOptions options);

  [[nodiscard]] const DJOptions& options() const noexcept;
  [[nodiscard]] const Output& output() const noexcept;
  /// Return the ideal probability of a big-endian logical outcome.
  ///
  /// Requires a binary outcome of output().width bits.
  [[nodiscard]] double probability(std::string_view outcome) const;
  /// Compare sampled logical outcomes with the ideal distribution.
  [[nodiscard]] llvm::Expected<Evaluation> evaluate(const Counts& counts) const;

private:
  explicit DJ(DJOptions options);

  DJOptions options_;
  Output output_;
};

} // namespace mqt::bench
