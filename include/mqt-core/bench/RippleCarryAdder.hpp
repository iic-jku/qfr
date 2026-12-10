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
#include <string>
#include <string_view>

namespace mqt::bench {

/// Carry propagation circuit for in-place addition.
enum class RippleCarryAdderMethod : uint8_t { CDKM, VBE };

/// Full addition allows a carry-in, half addition retains only carry-out,
/// and fixed-width addition wraps at the operand width.
enum class RippleCarryAdderKind : uint8_t { Full, Half, Fixed };

/// Basis-state inputs and circuit selection for a ripple-carry adder.
struct RippleCarryAdderOptions {
  static constexpr size_t MAX_BITS = 1'000'000;
  /// Equal-width big-endian operands, including leading zeros.
  std::string addend;
  std::string accumulator;
  RippleCarryAdderMethod method = RippleCarryAdderMethod::CDKM;
  RippleCarryAdderKind kind = RippleCarryAdderKind::Full;
  /// Initial carry bit, available for full addition.
  bool carryIn = false;
};

/// In-place binary addition with a deterministic sum-only result.
class MQT_CORE_BENCH_EXPORT RippleCarryAdder final {
public:
  [[nodiscard]] static llvm::Expected<RippleCarryAdder>
  create(RippleCarryAdderOptions options);
  [[nodiscard]] const RippleCarryAdderOptions& options() const noexcept;
  [[nodiscard]] const Output& output() const noexcept;
  /// Big-endian sum, including the high carry bit for full and half addition.
  [[nodiscard]] const std::string& expectedResult() const noexcept;
  /// Return the ideal probability of a binary outcome of the logical width.
  [[nodiscard]] double probability(std::string_view outcome) const;
  /// Compare sampled counts with the analytical sum.
  [[nodiscard]] llvm::Expected<Evaluation> evaluate(const Counts& counts) const;

private:
  explicit RippleCarryAdder(RippleCarryAdderOptions options);
  RippleCarryAdderOptions options_;
  std::string expectedResult_;
  Output output_;
};

} // namespace mqt::bench
