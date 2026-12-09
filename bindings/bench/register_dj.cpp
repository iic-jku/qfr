/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/DJ.hpp"
#include "bench/JSON.hpp"

#include "register_benchmark.hpp"

#include "nanobind/nanobind.h"
#include "nanobind/stl/string.h" // NOLINT(misc-include-cleaner)

#include <string>

namespace mqt {

namespace nb = nanobind;
using namespace nb::literals;

// NOLINTNEXTLINE(misc-use-internal-linkage)
void registerDJ(const nb::module_& m) {
  nb::class_<bench::DJOptions>(m, "Options",
                               "Parameters for the Deutsch--Jozsa algorithm.")
      .def(nb::init<std::string, bool>(), nb::kw_only(), "mask"_a,
           "offset"_a = false)
      .def_ro("mask", &bench::DJOptions::mask,
              "The big-endian bit mask selecting which input bits contribute "
              "to parity.")
      .def_ro("offset", &bench::DJOptions::offset,
              "Whether the oracle inverts the parity bit.");

  auto dj = nb::class_<bench::DJ>(
      m, "DJ", R"pb(Run the Deutsch--Jozsa algorithm with an affine oracle.

An all-zero mask gives a constant oracle. Every other mask gives a
balanced oracle. The ideal output is the mask for either offset.)pb");
  registerReferenceBenchmark(dj);
  registerBenchmarkIO(dj, &bench::djFromInstanceSpecificationJSON,
                      &bench::djFromManifestJSON);
}

} // namespace mqt
