/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "QDMIRuntime.h"

#include "qdmi/Parameters.hpp"

#include "Array.hpp"
#include "QDMIContext.h"
#include "QDMIReadout.h"
#include "Result.hpp"

#include "nanobind/stl/map.h"
#include "nanobind/stl/optional.h"
#include "nanobind/stl/shared_ptr.h"
#include "nanobind/stl/string.h"
#include "nanobind/stl/string_view.h"
#include "nanobind/stl/variant.h"
#include "nanobind/stl/vector.h"

#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SmallVector.h"

#include <cstdint>
#include <map>
#include <memory>
#include <string_view>
#include <utility>
#include <vector>

namespace mqt::bindings {
namespace nb = nanobind;

void registerQDMIRuntime(nb::module_& module) {
  using namespace nb::literals;
  auto runtimeModule =
      module.def_submodule("_qdmi", "Shared native QDMI execution support.");
  nb::class_<runtime::Readout>(
      runtimeModule, "Readout",
      "Logical outcomes of a completed QDMI job, with bit zero on the left.")
      .def(nb::new_([](const qdmi::Job& job, size_t width, size_t shots,
                       size_t programIndex,
                       const std::optional<mlir::ResultLayout>& layout) {
             const nb::gil_scoped_release release;
             return runtime::readout(job, width, shots, programIndex, layout,
                                     false);
           }),
           "job"_a, "result_width"_a, "shots"_a, "program_index"_a = 0,
           "result_layout"_a = nb::none())
      .def(
          "counts",
          [](const runtime::Readout& result) {
            return std::map<std::string_view, size_t>(result.outcomes.begin(),
                                                      result.outcomes.end());
          },
          nb::call_guard<nb::gil_scoped_release>(),
          "Return counts for all output bits.")
      .def(
          "counts",
          [](const runtime::Readout& result, const std::vector<size_t>& bits) {
            const nb::gil_scoped_release release;
            return runtime::marginalCounts(result, bits);
          },
          "bits"_a, "Return counts in the requested bit order.")
      .def(
          "probabilities",
          [](const runtime::Readout& result, const std::vector<size_t>& bits) {
            return ownedArray([&] {
              const nb::gil_scoped_release release;
              return runtime::marginalProbabilities(result, bits);
            }());
          },
          "bits"_a, "Return probabilities in the requested bit order.");
  nb::class_<runtime::Context>(runtimeModule, "Context",
                               "Retain a QDMI device and target snapshot.")
      .def(nb::new_([](qdmi::Device device,
                       std::optional<QDMI_Program_Format> programFormat) {
             const nb::gil_scoped_release release;
             auto environment = unwrap(
                 mlir::targetEnvironmentFromDevice(device, programFormat));
             return std::make_shared<runtime::Context>(std::move(device),
                                                       std::move(environment));
           }),
           "device"_a, nb::kw_only(), "program_format"_a = nb::none(),
           "Create an execution context from an open device.")
      .def_prop_ro(
          "environment", &runtime::Context::environment,
          "Target environment used to compile programs for this context.")
      .def(
          "prepare",
          [](const runtime::Context& context, const nb::tuple& programs) {
            llvm::SmallMapVector<
                QDMI_Program_Format,
                llvm::SmallVector<const mlir::CompiledProgram*>, 4>
                groups;
            for (const auto program : programs) {
              const auto& compiled =
                  nb::cast<const mlir::CompiledProgram&>(program);
              groups[compiled.programFormat()].push_back(&compiled);
            }
            nb::dict destinations;
            for (const auto& [format, group] : groups) {
              auto destination = [&] {
                const nb::gil_scoped_release release;
                return unwrap(context.prepare(group));
              }();
              destinations[nb::cast(format)] = nb::cast(std::move(destination));
            }
            return destinations;
          },
          "programs"_a,
          nb::sig("def prepare(self, programs: "
                  "tuple[mqt.core.mlir.CompiledProgram, ...]) -> "
                  "dict[mqt.core.qdmi.ProgramFormat, "
                  "mqt.core.mlir.TargetEnvironment]"),
          R"doc(Validate all format groups before submitting any program.

Programs compiled for this context's environment, or a copy of it, reuse its
target snapshot. Other groups obtain a fresh destination snapshot. Returns
destinations indexed by format.
)doc")
      .def(
          "try_submit",
          [](const runtime::Context& context,
             const std::vector<const mlir::CompiledProgram*>& programs,
             size_t shots, std::optional<uint32_t> seed,
             const std::optional<PythonCustomJobParameter>& custom1,
             const std::optional<PythonCustomJobParameter>& custom2,
             const std::optional<PythonCustomJobParameter>& custom3,
             const std::optional<PythonCustomJobParameter>& custom4,
             const std::optional<PythonCustomJobParameter>& custom5,
             const std::optional<JobParameterMap>& customParameters,
             const mlir::TargetEnvironment* destination) {
            const auto parameters =
                toJobParameters(shots, seed, custom1, custom2, custom3, custom4,
                                custom5, customParameters);
            const nb::gil_scoped_release release;
            return unwrap(context.trySubmit(programs, parameters, destination));
          },
          "programs"_a, "num_shots"_a, nb::kw_only(), "seed"_a = nb::none(),
          "custom1"_a.noconvert() = nb::none(),
          "custom2"_a.noconvert() = nb::none(),
          "custom3"_a.noconvert() = nb::none(),
          "custom4"_a.noconvert() = nb::none(),
          "custom5"_a.noconvert() = nb::none(),
          "custom_parameters"_a.noconvert() = nb::none(),
          "destination"_a = nb::none(),
          R"doc(Submit a compatible group, returning None if the provider declines it.

Args:
    programs: Programs with one payload format.
    num_shots: Nonnegative shot count applied to every program.
    seed: Optional base seed for the program group.
    custom1: First provider-specific job parameter.
    custom2: Second provider-specific job parameter.
    custom3: Third provider-specific job parameter.
    custom4: Fourth provider-specific job parameter.
    custom5: Fifth provider-specific job parameter.
    custom_parameters: Provider-specific parameters keyed by slot.
    destination: Validated destination from prepare, or this context's snapshot.
)doc")
      .def(
          "supports",
          [](const runtime::Context& context, const QDMI_Program_Format format,
             const size_t count, size_t shots, std::optional<uint32_t> seed,
             const std::optional<PythonCustomJobParameter>& custom1,
             const std::optional<PythonCustomJobParameter>& custom2,
             const std::optional<PythonCustomJobParameter>& custom3,
             const std::optional<PythonCustomJobParameter>& custom4,
             const std::optional<PythonCustomJobParameter>& custom5,
             const std::optional<JobParameterMap>& customParameters) {
            const auto parameters =
                toJobParameters(shots, seed, custom1, custom2, custom3, custom4,
                                custom5, customParameters);
            const nb::gil_scoped_release release;
            return unwrap(context.supports(format, count, parameters));
          },
          "program_format"_a, "count"_a, "num_shots"_a, nb::kw_only(),
          "seed"_a = nb::none(), "custom1"_a.noconvert() = nb::none(),
          "custom2"_a.noconvert() = nb::none(),
          "custom3"_a.noconvert() = nb::none(),
          "custom4"_a.noconvert() = nb::none(),
          "custom5"_a.noconvert() = nb::none(),
          "custom_parameters"_a.noconvert() = nb::none(),
          R"doc(Check whether the device accepts a job of this size without submitting it.

Args:
    program_format: Payload format of every program.
    count: Positive number of programs in the job.
    num_shots: Nonnegative shot count applied to every program.
    seed: Optional base seed for the program group.
    custom1: First provider-specific job parameter.
    custom2: Second provider-specific job parameter.
    custom3: Third provider-specific job parameter.
    custom4: Fourth provider-specific job parameter.
    custom5: Fifth provider-specific job parameter.
    custom_parameters: Provider-specific parameters keyed by slot.

Returns:
    False if the device declines this format and count with these parameters.
    A supported size can still be declined for its actual programs.
)doc");
}

} // namespace mqt::bindings
