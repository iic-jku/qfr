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
#include "bench/RippleCarryAdder.hpp"

#include "register_benchmark.hpp"

#include "nanobind/nanobind.h"
#include "nanobind/stl/map.h"         // NOLINT(misc-include-cleaner)
#include "nanobind/stl/string.h"      // NOLINT(misc-include-cleaner)
#include "nanobind/stl/string_view.h" // NOLINT(misc-include-cleaner)

#include <string>

namespace mqt {

namespace nb = nanobind;
using namespace nb::literals;

// NOLINTNEXTLINE(misc-use-internal-linkage)
void registerRippleCarryAdder(const nb::module_& m) {
  nb::enum_<bench::RippleCarryAdderMethod>(m, "Method",
                                           "Ripple-carry circuit construction.")
      .value("CDKM", bench::RippleCarryAdderMethod::CDKM)
      .value("VBE", bench::RippleCarryAdderMethod::VBE);
  nb::enum_<bench::RippleCarryAdderKind>(m, "Kind",
                                         "Carry behavior of the adder.")
      .value("FULL", bench::RippleCarryAdderKind::Full)
      .value("HALF", bench::RippleCarryAdderKind::Half)
      .value("FIXED", bench::RippleCarryAdderKind::Fixed);
  nb::class_<bench::RippleCarryAdderOptions>(
      m, "Options", "Parameters for a ripple-carry adder.")
      .def(nb::init<std::string, std::string, bench::RippleCarryAdderMethod,
                    bench::RippleCarryAdderKind, bool>(),
           nb::kw_only(), "addend"_a, "accumulator"_a,
           "method"_a = bench::RippleCarryAdderMethod::CDKM,
           "kind"_a = bench::RippleCarryAdderKind::Full, "carry_in"_a = false)
      .def_ro("addend", &bench::RippleCarryAdderOptions::addend,
              "Big-endian binary addend.")
      .def_ro("accumulator", &bench::RippleCarryAdderOptions::accumulator,
              "Big-endian binary accumulator of the same width.")
      .def_ro("method", &bench::RippleCarryAdderOptions::method,
              "CDKM or VBE carry propagation.")
      .def_ro("kind", &bench::RippleCarryAdderOptions::kind,
              "Full, half, or fixed-width addition.")
      .def_ro("carry_in", &bench::RippleCarryAdderOptions::carryIn,
              "Initial carry bit for full addition.");
  auto adder =
      nb::class_<bench::RippleCarryAdder>(
          m, "RippleCarryAdder",
          "Add two basis-state operands and measure their sum.")
          .def("__init__", benchmarkInit(&bench::RippleCarryAdder::create),
               "options"_a)
          .def_prop_ro("options", &bench::RippleCarryAdder::options,
                       nb::rv_policy::reference_internal,
                       "The resolved benchmark parameters.")
          .def_prop_ro("output", &bench::RippleCarryAdder::output,
                       nb::rv_policy::reference_internal,
                       "The logical sum register.")
          .def_prop_ro("expected_result",
                       &bench::RippleCarryAdder::expectedResult,
                       "The ideal sum bitstring.")
          .def("probability",
               benchmarkOutcome(&bench::RippleCarryAdder::probability),
               "outcome"_a, "Return the ideal probability of an outcome.")
          .def("evaluate", benchmarkMethod(&bench::RippleCarryAdder::evaluate),
               "counts"_a, "Compare sampled counts with the expected sum.");
  registerBenchmarkIO(adder,
                      &bench::rippleCarryAdderFromInstanceSpecificationJSON,
                      &bench::rippleCarryAdderFromManifestJSON);
}

} // namespace mqt
