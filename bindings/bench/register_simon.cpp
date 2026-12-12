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
#include "bench/Simon.hpp"

#include "register_benchmark.hpp"

#include "nanobind/nanobind.h"
#include "nanobind/stl/string.h" // NOLINT(misc-include-cleaner)

#include <string>

namespace mqt {

namespace nb = nanobind;
using namespace nb::literals;

// NOLINTNEXTLINE(misc-use-internal-linkage)
void registerSimon(const nb::module_& m) {
  nb::class_<bench::SimonOptions>(m, "Options",
                                  "Parameters for Simon's algorithm.")
      .def(nb::init<std::string>(), nb::kw_only(), "hidden_bitstring"_a)
      .def_ro("hidden_bitstring", &bench::SimonOptions::hiddenBitstring,
              "The nonzero big-endian hidden bitstring.");

  auto simon = nb::class_<bench::Simon>(
      m, "Simon", R"pb(Run Simon's algorithm for a hidden bitstring.

Ideal outcomes are uniform over bitstrings whose dot product with the
hidden bitstring is zero modulo two.)pb");
  registerReferenceBenchmark(simon);
  registerBenchmarkIO(simon, &bench::simonFromInstanceSpecificationJSON,
                      &bench::simonFromManifestJSON);
}

} // namespace mqt
