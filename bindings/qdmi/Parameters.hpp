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

#include "qdmi/common/Common.hpp"

#include "nanobind/nanobind.h"

#include "llvm/Support/Compiler.h"

#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <type_traits>
#include <variant>

namespace mqt::bindings {
enum class CustomSessionParameter : uint8_t {
  Custom1 = 1,
  Custom2,
  Custom3,
  Custom4,
  Custom5,
};
enum class CustomJobParameter : uint8_t {
  Custom1 = 1,
  Custom2,
  Custom3,
  Custom4,
  Custom5,
};

using PythonCustomJobParameter =
    std::variant<std::string, bool, int, double, nanobind::bytes>;
using SessionParameterMap =
    std::map<CustomSessionParameter, std::optional<std::string>>;
using JobParameterMap =
    std::map<CustomJobParameter, std::optional<PythonCustomJobParameter>>;

/// Read a custom slot specified by either a typed key or a legacy keyword.
template <typename Slot, typename Value>
[[nodiscard]] const std::optional<Value>& customParameter(
    const std::optional<std::map<Slot, std::optional<Value>>>& parameters
        LLVM_LIFETIME_BOUND,
    Slot slot, const std::optional<Value>& legacyValue LLVM_LIFETIME_BOUND) {
  if (parameters) {
    if (const auto it = parameters->find(slot); it != parameters->end()) {
      if (legacyValue) {
        const auto message =
            "custom" + std::to_string(static_cast<unsigned>(slot)) +
            " was provided both as a keyword and in custom_parameters";
        throw nanobind::value_error(message.c_str());
      }
      return it->second;
    }
  }
  return legacyValue;
}

[[nodiscard]] inline std::optional<qdmi::CustomJobParameter>
toCustomJobParameter(const std::optional<PythonCustomJobParameter>& parameter) {
  if (!parameter) {
    return std::nullopt;
  }
  return std::visit(
      [](const auto& value) -> qdmi::CustomJobParameter {
        if constexpr (std::is_same_v<std::decay_t<decltype(value)>,
                                     nanobind::bytes>) {
          return std::as_bytes(std::span(value.c_str(), value.size()));
        } else {
          return value;
        }
      },
      *parameter);
}

/// Collect Python job keywords; byte values borrow the Python objects.
[[nodiscard]] inline qdmi::JobParameters
toJobParameters(const std::optional<size_t> shots, std::optional<uint32_t> seed,
                const std::optional<PythonCustomJobParameter>& custom1,
                const std::optional<PythonCustomJobParameter>& custom2,
                const std::optional<PythonCustomJobParameter>& custom3,
                const std::optional<PythonCustomJobParameter>& custom4,
                const std::optional<PythonCustomJobParameter>& custom5,
                const std::optional<JobParameterMap>& customParameters) {
  return {
      .shots = shots,
      .seed = seed,
      .custom =
          {
              toCustomJobParameter(customParameter(
                  customParameters, CustomJobParameter::Custom1, custom1)),
              toCustomJobParameter(customParameter(
                  customParameters, CustomJobParameter::Custom2, custom2)),
              toCustomJobParameter(customParameter(
                  customParameters, CustomJobParameter::Custom3, custom3)),
              toCustomJobParameter(customParameter(
                  customParameters, CustomJobParameter::Custom4, custom4)),
              toCustomJobParameter(customParameter(
                  customParameters, CustomJobParameter::Custom5, custom5)),
          },
  };
}

} // namespace mqt::bindings
