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

#include <cstddef>
#include <string>
#include <string_view>

namespace mqt::bench::detail {

/// Add equal-width binary operands, optionally taking and retaining a carry.
[[nodiscard]] inline std::string sumBits(const std::string_view addend,
                                         const std::string_view accumulator,
                                         const bool keepCarry,
                                         const bool carryIn = false) {
  const auto offset = static_cast<size_t>(keepCarry);
  auto result = std::string(addend.size() + offset, '0');
  auto carry = static_cast<int>(carryIn);
  for (size_t i = addend.size(); i > 0; --i) {
    const auto sum = (addend[i - 1] - '0') + (accumulator[i - 1] - '0') + carry;
    result[i - 1 + offset] = static_cast<char>('0' + (sum % 2));
    carry = sum / 2;
  }
  if (offset != 0) {
    result[0] = static_cast<char>('0' + carry);
  }
  return result;
}

} // namespace mqt::bench::detail
