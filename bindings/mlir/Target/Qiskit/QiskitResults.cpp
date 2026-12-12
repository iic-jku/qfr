/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Compiler/ResultLayout.h"
#include "qdmi/QDMI.hpp"

#include "Qiskit.h"
#include "Readout.h"
#include "Result.hpp"

#include "nanobind/nanobind.h"
#include "nanobind/stl/optional.h"

#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"

#include <cstddef>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace mqt::bindings::qiskit {
namespace {

struct ResultDecodingError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

} // namespace

// Qiskit accepts hexadecimal outcomes wider than a machine word.
static std::string hexadecimal(llvm::StringRef bits) {
  std::string result = "0x";
  const auto first = bits.find('1');
  if (first == llvm::StringRef::npos) {
    return "0x0";
  }
  bits = bits.drop_front(first);
  size_t digits = (bits.size() - 1) % 4 + 1;
  while (!bits.empty()) {
    unsigned value = 0;
    for (const char bit : bits.take_front(digits)) {
      value = (value << 1U) | static_cast<unsigned>(bit - '0');
    }
    result.push_back("0123456789abcdef"[value]);
    bits = bits.drop_front(digits);
    digits = 4;
  }
  return result;
}

template <typename T> static T decoded(llvm::Expected<T> result) {
  if (!result) {
    throw ResultDecodingError(llvm::toString(result.takeError()));
  }
  return std::move(*result);
}

static runtime::Readout readout(const qdmi::Job& job, size_t width,
                                size_t shots, size_t programIndex,
                                const std::optional<mlir::ResultLayout>& layout,
                                bool memory) {
  runtime::Readout result;
  if (width == 0) {
    return result;
  }
  if (memory) {
    const auto packed = unwrap(qdmi::detail::getPackedShots(job, programIndex));
    result = decoded(runtime::decodePackedReadout(packed.rows(), packed.count,
                                                  width, shots, layout));
    for (auto& [bits, count] : result.outcomes) {
      bits = hexadecimal(bits);
    }
  } else {
    const auto counts = decoded(mlir::decodeCounts(
        unwrap(job.getCounts(programIndex)), width, shots, layout));
    result.outcomes.reserve(counts.size());
    for (const auto& [bits, count] : counts) {
      result.outcomes.emplace_back(hexadecimal(bits), count);
    }
  }
  return result;
}

void registerResultBindings(nb::module_& qiskit) {
  using namespace nb::literals;
  const nb::exception<ResultDecodingError> error(qiskit, "ResultDecodingError",
                                                 PyExc_ValueError);
  error.attr("__doc__") =
      "The provider result violates its declared shot count or output layout.";
  qiskit.def(
      "readout",
      [](const qdmi::Job& job, size_t width, size_t shots, size_t programIndex,
         const std::optional<mlir::ResultLayout>& layout, bool memory) {
        auto values = [&] {
          const nb::gil_scoped_release release;
          return readout(job, width, shots, programIndex, layout, memory);
        }();
        llvm::SmallVector<nb::str> keys;
        if (memory) {
          keys.reserve(values.outcomes.size());
        }
        nb::typed<nb::dict, nb::str, size_t> counts;
        for (const auto& [bits, count] : values.outcomes) {
          nb::str key(bits.data(), bits.size());
          counts[key] = nb::int_(count);
          if (memory) {
            keys.push_back(std::move(key));
          }
        }
        nb::typed<nb::dict, nb::str, nb::object> result;
        result["counts"] = counts;
        if (memory) {
          nb::typed<nb::list, nb::str> samples;
          for (const auto index : values.order) {
            samples.append(keys[index]);
          }
          result["memory"] = samples;
        }
        return result;
      },
      "job"_a, "width"_a, "shots"_a, "program_index"_a, "layout"_a,
      nb::kw_only(), "memory"_a,
      R"doc(Return Qiskit hexadecimal counts and optional ordered memory.

Args:
    job: Completed provider job whose results are read.
    width: Number of classical output bits. Zero yields empty counts and memory.
    shots: Expected number of shots.
    program_index: Program within a multi-program job.
    layout: Projection from provider output to logical classical bits.
    memory: Read ordered SHOTS and derive counts from those same samples.
        When false, read the provider histogram instead.

Returns:
    A dictionary with ``counts`` and, when requested, ``memory``. Keys use
    lowercase hexadecimal strings without a machine-word width limit.

Raises:
    ResultDecodingError: Results violate the declared shot count or layout.
    RuntimeError: The device cannot return the requested counts or shots.
)doc");
}

} // namespace mqt::bindings::qiskit
