/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

/// @file SessionConfig.hpp
/// Merges QDMI device session configuration overrides.

#pragma once

#include "Driver.hpp"

#include <array>
#include <optional>
#include <string>
#include <string_view>

namespace qdmi::detail {
struct SessionStringField {
  std::string_view key;
  std::optional<std::string> DeviceSessionConfig::* member;
};

inline constexpr auto SESSION_STRING_FIELDS =
    std::to_array<SessionStringField>({
        {"base-url", &DeviceSessionConfig::baseUrl},
        {"token", &DeviceSessionConfig::token},
        {"auth-url", &DeviceSessionConfig::authUrl},
        {"username", &DeviceSessionConfig::username},
        {"password", &DeviceSessionConfig::password},
        {"project-id", &DeviceSessionConfig::projectId},
        {"backend", &DeviceSessionConfig::backend},
        {"custom1", &DeviceSessionConfig::custom1},
        {"custom2", &DeviceSessionConfig::custom2},
        {"custom3", &DeviceSessionConfig::custom3},
        {"custom4", &DeviceSessionConfig::custom4},
        {"custom5", &DeviceSessionConfig::custom5},
    });

template <class T>
inline void applyOverride(std::optional<T>& value,
                          const std::optional<T>& overrideValue) {
  if (overrideValue) {
    value = overrideValue;
  }
}

/// Apply present overrides, including explicitly empty values.
[[nodiscard]] inline auto
mergeSessionConfig(DeviceSessionConfig merged,
                   const DeviceSessionConfig& overrides)
    -> DeviceSessionConfig {
  applyOverride(merged.requestTimeoutMs, overrides.requestTimeoutMs);
  applyOverride(merged.authFile, overrides.authFile);
  applyOverride(merged.deviceConfiguration, overrides.deviceConfiguration);
  for (const auto& field : SESSION_STRING_FIELDS) {
    applyOverride(merged.*field.member, overrides.*field.member);
  }
  return merged;
}
} // namespace qdmi::detail
