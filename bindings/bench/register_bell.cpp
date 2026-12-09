/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/Bell.hpp"
#include "bench/JSON.hpp"

#include "register_benchmark.hpp"

#include "nanobind/nanobind.h"

#include <cstddef>

namespace mqt {

namespace nb = nanobind;
using namespace nb::literals;

// NOLINTNEXTLINE(misc-use-internal-linkage)
void registerBell(const nb::module_& m) {
  nb::class_<bench::BellOptions>(m, "Options",
                                 "Parameters for Bell-pair preparation.")
      .def(nb::init<size_t>(), nb::kw_only(), "pairs"_a)
      .def_ro("pairs", &bench::BellOptions::pairs,
              "The number of independent Bell pairs, from 1 through 1074.");

  auto bell = nb::class_<bench::Bell>(
      m, "Bell",
      "Prepare independent Bell pairs and measure both qubits of each pair.");
  registerReferenceBenchmark(bell);
  registerBenchmarkIO(bell, &bench::bellFromInstanceSpecificationJSON,
                      &bench::bellFromManifestJSON);
}

} // namespace mqt
