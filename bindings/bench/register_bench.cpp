/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/Evaluation.hpp"

#include "nanobind/nanobind.h"
#include "nanobind/stl/optional.h" // NOLINT(misc-include-cleaner)
#include "nanobind/stl/string.h"   // NOLINT(misc-include-cleaner)

namespace mqt {

namespace nb = nanobind;

// forward declarations
void registerBell(const nb::module_& m);
void registerBV(const nb::module_& m);
void registerDJ(const nb::module_& m);
void registerFanOut(const nb::module_& m);
void registerGHZ(const nb::module_& m);
void registerGrover(const nb::module_& m);
void registerGroverWeakMeasurement(const nb::module_& m);
void registerMagicStateDistillation(const nb::module_& m);
void registerModularMultiplier(const nb::module_& m);
void registerMultiplexer(const nb::module_& m);
void registerQAE(const nb::module_& m);
void registerQAOA(const nb::module_& m);
void registerQFT(const nb::module_& m);
void registerQFTAdder(const nb::module_& m);
void registerQPE(const nb::module_& m);
void registerRepeatUntilSuccess(const nb::module_& m);
void registerShor(nb::module_& m);
void registerSimon(const nb::module_& m);
void registerSuperdenseCoding(const nb::module_& m);
void registerTeleportation(const nb::module_& m);
void registerWState(const nb::module_& m);

// NOLINTNEXTLINE(misc-use-internal-linkage): module entry point.
void registerBench(nb::module_& m) {
  m.doc() = "Typed benchmark instances and references.";

  nb::class_<bench::Output>(m, "Output",
                            "One logical classical output register.")
      .def_ro("name", &bench::Output::name, "The register name.")
      .def_ro("width", &bench::Output::width,
              "The number of big-endian outcome bits.");

  nb::class_<bench::Evaluation>(
      m, "Evaluation", "The result of comparing counts with a reference.")
      .def_ro("shots", &bench::Evaluation::shots,
              "The number of evaluated shots.")
      .def_ro("total_variation_distance",
              &bench::Evaluation::totalVariationDistance,
              "The total variation distance from the ideal distribution.")
      .def_ro("squared_hellinger_fidelity",
              &bench::Evaluation::squaredHellingerFidelity,
              "The squared Hellinger fidelity with the ideal distribution.")
      .def_ro("success_probability", &bench::Evaluation::successProbability,
              "The observed success probability, when defined.");

  registerBell(
      m.def_submodule("bell", "Bell-pair benchmark instances and options."));

  const nb::module_ bv = m.def_submodule(
      "bv", "Bernstein--Vazirani benchmark instances and options.");
  registerBV(bv);

  registerDJ(
      m.def_submodule("dj", "Deutsch--Jozsa benchmark instances and options."));

  const nb::module_ fanOut = m.def_submodule(
      "fan_out", "Quantum fan-out benchmark instances and options.");
  registerFanOut(fanOut);

  const nb::module_ ghz =
      m.def_submodule("ghz", "GHZ benchmark instances and options.");
  registerGHZ(ghz);

  const nb::module_ grover =
      m.def_submodule("grover", "Grover benchmark instances and options.");
  registerGrover(grover);

  const nb::module_ groverWeakMeasurement = m.def_submodule(
      "grover_weak_measurement",
      "Weak-measurement Grover benchmark instances and options.");
  registerGroverWeakMeasurement(groverWeakMeasurement);

  const nb::module_ magicStateDistillation = m.def_submodule(
      "magic_state_distillation",
      "Magic-state distillation benchmark instances and options.");
  registerMagicStateDistillation(magicStateDistillation);

  const nb::module_ modularMultiplier = m.def_submodule(
      "modular_multiplier",
      R"pb(Modular multiplier benchmark instances and options.)pb");
  registerModularMultiplier(modularMultiplier);

  const nb::module_ multiplexer = m.def_submodule(
      "multiplexer", "Quantum multiplexer benchmark instances and options.");
  registerMultiplexer(multiplexer);

  const nb::module_ qae =
      m.def_submodule("qae", "QAE benchmark instances and options.");
  registerQAE(qae);

  const nb::module_ qaoa =
      m.def_submodule("qaoa", "QAOA benchmark instances and options.");
  registerQAOA(qaoa);

  const nb::module_ qft =
      m.def_submodule("qft", "QFT benchmark instances and options.");
  registerQFT(qft);

  const nb::module_ qftAdder = m.def_submodule(
      "qft_adder", "QFT adder benchmark instances and options.");
  registerQFTAdder(qftAdder);

  const nb::module_ qpe =
      m.def_submodule("qpe", "QPE benchmark instances and options.");
  registerQPE(qpe);

  const nb::module_ repeatUntilSuccess = m.def_submodule(
      "repeat_until_success", "Repeat-until-success benchmark instance.");
  registerRepeatUntilSuccess(repeatUntilSuccess);

  nb::module_ shor =
      m.def_submodule("shor", "Shor benchmark instances and options.");
  registerShor(shor);

  registerSimon(
      m.def_submodule("simon", "Simon benchmark instances and options."));

  registerSuperdenseCoding(
      m.def_submodule("superdense_coding",
                      "Superdense coding benchmark instances and options."));

  const nb::module_ teleportation = m.def_submodule(
      "teleportation", "Quantum teleportation benchmark instance.");
  registerTeleportation(teleportation);

  registerWState(
      m.def_submodule("w_state", "W-state benchmark instances and options."));
}

} // namespace mqt
