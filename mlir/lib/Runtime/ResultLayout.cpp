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

#include "Readout.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/iterator_range.h"
#include "llvm/Support/Error.h"

#include <algorithm>
#include <cstddef>
#include <map>
#include <optional>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace mlir {

bool ResultLayout::isIdentity() const noexcept {
  return bits.size() == rawWidth &&
         llvm::all_of(llvm::enumerate(bits), [](auto entry) {
           return entry.value() == entry.index();
         });
}

llvm::Expected<std::string>
ResultLayout::decodeBits(llvm::StringRef raw, Endianness endianness) const {
  if (raw.size() != rawWidth ||
      raw.find_first_not_of("01") != llvm::StringRef::npos) {
    return llvm::createStringError(std::errc::invalid_argument,
                                   "raw sample has an invalid width or digit");
  }
  std::string result(bits.size(), '0');
  for (auto [index, slot] : llvm::enumerate(bits)) {
    if (slot) {
      if (*slot >= rawWidth) {
        return llvm::createStringError(
            std::errc::invalid_argument,
            "result layout selects an invalid raw bit");
      }
      const auto position =
          endianness == Endianness::LSB ? index : bits.size() - index - 1;
      result[position] = raw[rawWidth - *slot - 1];
    }
  }
  return result;
}

static llvm::Error validateSample(llvm::StringRef bits,
                                  std::optional<size_t>& width) {
  if (!width) {
    width = bits.size();
  }
  if (bits.size() != *width ||
      bits.find_first_not_of("01") != llvm::StringRef::npos) {
    return llvm::createStringError("Invalid QDMI sample width or binary digit");
  }
  return llvm::Error::success();
}

static llvm::Expected<std::string>
decodeSample(std::string raw, std::optional<size_t>& width,
             const std::optional<ResultLayout>& layout, Endianness endianness) {
  std::erase(raw, ' ');
  if (layout) {
    if (width && *width != layout->bits.size()) {
      return llvm::createStringError(
          "Invalid QDMI sample width or binary digit");
    }
    return layout->decodeBits(raw, endianness);
  }
  if (auto error = validateSample(raw, width)) {
    return error;
  }
  if (endianness == Endianness::LSB) {
    std::ranges::reverse(raw);
  }
  return raw;
}

llvm::Expected<std::map<std::string, size_t>>
decodeCounts(std::map<std::string, size_t> counts, std::optional<size_t> width,
             size_t shots, const std::optional<ResultLayout>& layout) {
  // Keep the provider's ordered nodes when every key is already logical.
  const bool rekey = layout || llvm::any_of(counts, [](const auto& entry) {
                       return entry.first.find(' ') != std::string::npos;
                     });
  std::map<std::string, size_t> result;
  size_t total = 0;
  for (auto it = counts.begin(); it != counts.end();) {
    const auto current = it++;
    const auto count = current->second;
    if (count > shots - total) {
      return llvm::createStringError("Invalid QDMI histogram: too many shots");
    }
    total += count;
    if (!rekey) {
      if (auto error = validateSample(current->first, width)) {
        return error;
      }
      if (count == 0) {
        counts.erase(current);
      }
      continue;
    }
    auto entry = counts.extract(current);
    auto decoded =
        decodeSample(std::move(entry.key()), width, layout, Endianness::MSB);
    if (!decoded) {
      return decoded.takeError();
    }
    if (count != 0) {
      entry.key() = std::move(*decoded);
      auto inserted = result.insert(result.end(), std::move(entry));
      // NOLINTNEXTLINE(bugprone-use-after-move): Duplicates retain the node.
      if (!entry.empty()) {
        inserted->second += count;
      }
    }
  }
  if (total != shots) {
    return llvm::createStringError(
        "Invalid QDMI histogram: incorrect shot total");
  }
  return rekey ? std::move(result) : std::move(counts);
}

llvm::Expected<std::vector<std::string>>
decodeShots(std::vector<std::string> samples, std::optional<size_t> width,
            size_t shots, const std::optional<ResultLayout>& layout) {
  if (samples.size() != shots) {
    return llvm::createStringError(
        "Invalid QDMI SHOTS result: incorrect shot total");
  }
  std::map<std::string, std::string> cache;
  for (auto& bits : samples) {
    auto found = cache.find(bits);
    if (found == cache.end()) {
      auto decoded = decodeSample(bits, width, layout, Endianness::MSB);
      if (!decoded) {
        return decoded.takeError();
      }
      found = cache.emplace(bits, std::move(*decoded)).first;
    }
    bits = found->second;
  }
  return samples;
}

} // namespace mlir

namespace mqt::runtime {

llvm::Expected<Readout>
decodePackedReadout(const llvm::iterator_range<llvm::SplittingIterator>& rows,
                    size_t rowCount, std::optional<size_t> width, size_t shots,
                    const std::optional<mlir::ResultLayout>& layout,
                    mlir::Endianness endianness, bool retainOrder) {
  if (rowCount != shots) {
    return llvm::createStringError(
        "Invalid QDMI SHOTS result: incorrect shot total");
  }
  Readout result;
  if (retainOrder) {
    result.order.reserve(shots);
  }
  llvm::DenseMap<llvm::StringRef, size_t> rawIndices;
  llvm::StringMap<size_t> logicalIndices;
  for (const auto bits : rows) {
    auto [raw, inserted] = rawIndices.try_emplace(bits, 0);
    if (inserted) {
      auto decoded = mlir::decodeSample(bits.str(), width, layout, endianness);
      if (!decoded) {
        return decoded.takeError();
      }
      const auto [logical, unique] =
          logicalIndices.try_emplace(*decoded, result.outcomes.size());
      raw->second = logical->second;
      if (unique) {
        result.outcomes.emplace_back(std::move(*decoded), 0);
      }
    }
    ++result.outcomes[raw->second].second;
    if (retainOrder) {
      result.order.push_back(raw->second);
    }
  }
  return result;
}

} // namespace mqt::runtime
