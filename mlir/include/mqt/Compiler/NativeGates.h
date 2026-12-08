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

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/StringSwitch.h"

#include <array>
#include <cstddef>
#include <numbers>
#include <optional>
#include <string>

// Target gate names without MLIR dependencies, shared with the QIR runtime JIT.
namespace mlir {

/// A native gate that applies a standard gate with some parameters fixed.
///
/// The native gate takes the parameters left open in `parameters`, in order,
/// and equals the standard gate followed by a global phase of `globalPhase`.
struct NativeGateAlias {
  /// Canonical name of the standard gate.
  llvm::StringLiteral canonicalName;
  /// Number of qubits.
  size_t numQubits;
  /// Standard-gate parameters; empty entries are native parameters.
  llvm::ArrayRef<std::optional<double>> parameters;
  /// Global phase of the native gate relative to the standard gate.
  double globalPhase;

  /// Return the number of parameters the native gate takes.
  [[nodiscard]] size_t numNativeParameters() const {
    return static_cast<size_t>(llvm::count(parameters, std::nullopt));
  }

  /// Return the standard-gate parameters for the native parameters.
  ///
  /// `fixed` converts each fixed parameter value.
  template <typename T>
  [[nodiscard]] llvm::SmallVector<T>
  expandParameters(llvm::ArrayRef<T> native,
                   llvm::function_ref<T(double)> fixed) const {
    llvm::SmallVector<T> expanded;
    expanded.reserve(parameters.size());
    const auto* next = native.begin();
    for (const auto value : parameters) {
      expanded.push_back(value ? fixed(*value) : *next++);
    }
    return expanded;
  }
};

namespace detail {
inline constexpr std::array<std::optional<double>, 2> GPI_PARAMETERS{
    std::numbers::pi, std::nullopt};
inline constexpr std::array<std::optional<double>, 2> GPI2_PARAMETERS{
    std::numbers::pi / 2., std::nullopt};
inline constexpr std::array<std::optional<double>, 2> SQRT_ISWAP_PARAMETERS{
    -std::numbers::pi / 2., 0.};
} // namespace detail

/// Return the standard-gate definition of a recognized native gate name.
///
/// GPI and GPI2 are fixed-angle R gates, and `sqrt_iswap` is XX+YY(-π/2, 0).
[[nodiscard]] inline std::optional<NativeGateAlias>
nativeGateAlias(llvm::StringRef name) {
  return llvm::StringSwitch<std::optional<NativeGateAlias>>(name)
      .Case("gpi",
            NativeGateAlias{
                .canonicalName = "r",
                .numQubits = 1,
                .parameters = detail::GPI_PARAMETERS,
                .globalPhase = std::numbers::pi / 2.,
            })
      .Case("gpi2",
            NativeGateAlias{
                .canonicalName = "r",
                .numQubits = 1,
                .parameters = detail::GPI2_PARAMETERS,
                .globalPhase = 0.,
            })
      .Case("sqrt_iswap",
            NativeGateAlias{
                .canonicalName = "xx_plus_yy",
                .numQubits = 2,
                .parameters = detail::SQRT_ISWAP_PARAMETERS,
                .globalPhase = 0.,
            })
      .Default(std::nullopt);
}

/// Return the compiler operation name of a reported target operation name.
///
/// Names are trimmed and lowercased; native aliases keep their own name.
[[nodiscard]] inline std::string canonicalOperationName(llvm::StringRef name) {
  const auto canonical = name.trim().lower();
  return llvm::StringSwitch<std::string>(canonical)
      .Case("prx", "r")
      .Case("i", "id")
      .Cases({"u1", "phase", "phaseshift"}, "p")
      .Case("u3", "u")
      .Case("cnot", "cx")
      .Cases({"cphase", "cphaseshift", "cu1"}, "cp")
      .Case("cv", "csx")
      .Case("global_phase", "gphase")
      .Case("mcphase", "mcp")
      .Cases({"mcx_gray", "mcx_vchain", "mcx_recursive"}, "mcx")
      .Case("si", "sdg")
      .Case("ti", "tdg")
      .Case("v", "sx")
      .Case("vi", "sxdg")
      .Case("xx", "rxx")
      .Case("yy", "ryy")
      .Case("zz", "rzz")
      .Case("ccnot", "ccx")
      .Default(canonical);
}

} // namespace mlir
