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
#include <cstdint>
#include <string_view>

namespace mqt::bench {

/// Circuit method used for the QFT.
enum class QFTMethod : uint8_t {
  /// Transform one qubit for each input bit before measurement.
  Standard,
  /// Measure and reset one reused qubit, with feed-forward from prior results.
  Semiclassical,
};

/// State prepared before the quantum Fourier transform.
enum class QFTInput : uint8_t {
  /// Equal superposition of multiples of a power of two.
  Periodic,
  /// Equal superposition of the all-zero and all-one strings.
  GHZ,
};

/// Parameters for one QFT benchmark instance.
struct QFTOptions {
  static constexpr size_t MAX_QUBITS = 1'000'000;
  static constexpr size_t MAX_PERIOD_EXPONENT = 1'074;
  /// Largest GHZ input width with representable nonzero bin probabilities.
  static constexpr size_t MAX_GHZ_QUBITS = 359;

  /// Transform width and number of output bits; may exceed allocated qubits.
  size_t qubits;
  /// Exponent \f$k\f$ of the input period \f$2^k\f$. Zero for a GHZ input.
  size_t periodExponent = 0;
  /// Full-register or semiclassical circuit method.
  QFTMethod method = QFTMethod::Standard;
  /// Input preparation. The GHZ input uses the standard full-register QFT.
  QFTInput input = QFTInput::Periodic;

  /// Configure a standard QFT with a GHZ input of the given width.
  [[nodiscard]] static QFTOptions ghz(size_t qubits) noexcept {
    return {.qubits = qubits, .input = QFTInput::GHZ};
  }
};

/// A validated QFT benchmark.
///
/// The semiclassical method replaces controlled gates before measurement with
/// classical feedback. For periodic inputs it also prepares each
/// input bit as needed and reuses one measured and reset qubit. The standard
/// method uses a full register. Both methods return the same number of bits.
class MQT_CORE_BENCH_EXPORT QFT final {
public:
  [[nodiscard]] static llvm::Expected<QFT> create(QFTOptions options);

  [[nodiscard]] const QFTOptions& options() const noexcept;
  [[nodiscard]] const Output& output() const noexcept;
  /// Return the ideal probability of a big-endian logical outcome.
  ///
  /// Requires a binary outcome of output().width bits.
  [[nodiscard]] double probability(std::string_view outcome) const;
  /// Compare sampled logical outcomes with the ideal distribution.
  [[nodiscard]] llvm::Expected<Evaluation> evaluate(const Counts& counts) const;

private:
  explicit QFT(QFTOptions options);

  QFTOptions options_;
  Output output_;
};

} // namespace mqt::bench
