/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/JSON.hpp"
#include "bench/SuperdenseCoding.hpp"

#include "register_benchmark.hpp"

#include "nanobind/nanobind.h"
#include "nanobind/stl/string.h" // NOLINT(misc-include-cleaner)

#include <string>

namespace mqt {

namespace nb = nanobind;
using namespace nb::literals;

// NOLINTNEXTLINE(misc-use-internal-linkage)
void registerSuperdenseCoding(const nb::module_& m) {
  nb::class_<bench::SuperdenseCodingOptions>(
      m, "Options", "Parameters for superdense coding.")
      .def(nb::init<std::string>(), nb::kw_only(), "message"_a)
      .def_ro("message", &bench::SuperdenseCodingOptions::message,
              "The big-endian binary message of at least two bits.");

  auto superdenseCoding = nb::class_<bench::SuperdenseCoding>(
      m, "SuperdenseCoding",
      "Encode and recover a classical message using a shared GHZ state.");
  registerReferenceBenchmark(superdenseCoding);
  registerBenchmarkIO(superdenseCoding,
                      &bench::superdenseCodingFromInstanceSpecificationJSON,
                      &bench::superdenseCodingFromManifestJSON);
}

} // namespace mqt
