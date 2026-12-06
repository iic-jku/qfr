/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "QDMIReadout.h"

#include "llvm/ADT/Twine.h"
#include "llvm/Support/Error.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <system_error>
#include <utility>

namespace mqt::runtime {

static void require(bool valid, const llvm::Twine& message) {
  if (!valid) {
    throw std::runtime_error(message.str());
  }
}

template <class T> static T unwrap(llvm::Expected<T> value) {
  if (!value) {
    throw std::runtime_error(llvm::toString(value.takeError()));
  }
  return std::move(*value);
}

static void validateShots(size_t shots) {
  require(shots > 0 && shots <= static_cast<size_t>(INT64_MAX),
          "QDMI requires a positive shot count that fits int64_t.");
}

static size_t product(size_t lhs, size_t rhs) {
  require(rhs == 0 || lhs <= SIZE_MAX / rhs,
          "Result dimensions overflow size_t.");
  return lhs * rhs;
}

static size_t dimension(size_t width) {
  require(width < std::numeric_limits<size_t>::digits,
          "Dense result dimension does not fit size_t.");
  return size_t{1} << width;
}

Readout readout(const qdmi::Job& job, size_t width, size_t shots,
                size_t programIndex,
                const std::optional<mlir::ResultLayout>& layout, bool samples) {
  validateShots(shots);
  const auto load = [&](bool loadSamples) -> llvm::Expected<Readout> {
    Readout result;
    if (loadSamples) {
      auto values = qdmi::detail::getPackedShots(job, programIndex);
      if (!values) {
        return values.takeError();
      }
      if (values->count == 0) {
        return result;
      }
      return unwrap(decodePackedReadout(values->rows(), values->count, width,
                                        shots, layout, mlir::Endianness::LSB,
                                        samples));
    }
    auto counts = job.getCounts(programIndex);
    if (!counts) {
      return counts.takeError();
    }
    if (counts->empty()) {
      return result;
    }
    *counts =
        unwrap(mlir::decodeCounts(std::move(*counts), width, shots, layout));
    result.outcomes.reserve(counts->size());
    while (!counts->empty()) {
      auto entry = counts->extract(counts->begin());
      // Convert the sorted histogram's keys as we take ownership of them.
      std::ranges::reverse(entry.key());
      result.outcomes.emplace_back(std::move(entry.key()), entry.mapped());
    }
    return result;
  };
  auto loaded = load(samples);
  if (!loaded) {
    auto error = loaded.takeError();
    const auto message = llvm::toStringWithoutConsuming(error);
    // Consume the QDMI status inside LLVM so readout can keep C++ RTTI.
    if (llvm::errorToErrorCode(std::move(error)) != std::errc::not_supported) {
      throw std::runtime_error(message);
    }
  } else if (!loaded->outcomes.empty()) {
    return std::move(*loaded);
  }
  auto result = unwrap(load(!samples));
  require(!result.outcomes.empty(),
          "QDMI returned no samples for a nonempty job.");
  return result;
}

size_t basisIndex(llvm::StringRef bits, llvm::ArrayRef<size_t> wires) {
  size_t index = 0;
  for (const auto wire : wires) {
    index = (index << 1U) | static_cast<size_t>(bits[wire] - '0');
  }
  return index;
}

std::vector<int8_t>
decodeSamples(const qdmi::Job& job, size_t width, size_t shots,
              size_t programIndex,
              const std::optional<mlir::ResultLayout>& layout) {
  const auto result = readout(job, width, shots, programIndex, layout, true);
  std::vector<int8_t> values(product(shots, width));
  auto output = values.begin();
  const auto append = [&](const std::string& bits) {
    output = std::ranges::transform(bits, output, [](char bit) {
               return static_cast<int8_t>(bit - '0');
             }).out;
  };
  if (!result.order.empty()) {
    for (const auto index : result.order) {
      append(result.outcomes[index].first);
    }
  } else {
    for (const auto& [bits, count] : result.outcomes) {
      for (size_t i = 0; i < count; ++i) {
        append(bits);
      }
    }
  }
  return values;
}

static void validateWires(const Readout& result, llvm::ArrayRef<size_t> wires) {
  require(!result.outcomes.empty(), "Cannot project empty readout.");
  for (const auto wire : wires) {
    require(wire < result.outcomes.front().first.size(),
            "Invalid logical readout wire.");
  }
}

std::vector<double> marginalProbabilities(const Readout& result,
                                          llvm::ArrayRef<size_t> wires) {
  validateWires(result, wires);
  std::vector<size_t> frequencies(dimension(wires.size()), 0);
  size_t shots = 0;
  for (const auto& [bits, count] : result.outcomes) {
    shots += count;
    frequencies[basisIndex(bits, wires)] += count;
  }
  std::vector<double> probabilities;
  probabilities.reserve(frequencies.size());
  for (const auto count : frequencies) {
    probabilities.push_back(static_cast<double>(count) /
                            static_cast<double>(shots));
  }
  return probabilities;
}

std::map<std::string, size_t> marginalCounts(const Readout& result,
                                             llvm::ArrayRef<size_t> wires) {
  validateWires(result, wires);
  std::map<std::string, size_t> counts;
  for (const auto& [bits, count] : result.outcomes) {
    std::string key;
    key.reserve(wires.size());
    for (const auto wire : wires) {
      key.push_back(bits[wire]);
    }
    counts[std::move(key)] += count;
  }
  return counts;
}

} // namespace mqt::runtime
