/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "WorkerProtocol.hpp"

#include "WorkerTransport.hpp"

#include "llvm/ADT/StringRef.h"
#include "llvm/ExecutionEngine/Orc/Shared/SimplePackedSerialization.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <string>

namespace qdmi::dd {
namespace {
using namespace llvm::orc::shared;
constexpr uint32_t MAGIC = 0x4d515444;
constexpr uint32_t VERSION = 5;
// Distinct from the response success byte (0 or 1).
constexpr uint8_t SLOTS = 2;
using Header = SPSArgList<uint32_t, uint32_t, uint64_t>;
using Request = SPSArgList<int32_t, SPSString, uint64_t, SPSOptional<uint32_t>,
                           uint8_t, uint64_t, uint8_t, uint16_t>;
using Response = SPSArgList<uint8_t, SPSOptional<SPSString>, uint32_t,
                            SPSOptional<SPSString>>;

/// Validate the presence byte before SPS can deserialize it as a C++ bool.
template <class Tag, class T>
bool readOptional(SPSInputBuffer& buffer, std::optional<T>& value) {
  uint8_t present = 0;
  if (!SPSArgList<uint8_t>::deserialize(buffer, present) || present > 1) {
    return false;
  }
  if (present == 0) {
    value.reset();
    return true;
  }
  return SPSArgList<Tag>::deserialize(buffer, value.emplace());
}

bool readAll(const WorkerStream& stream, char* data, size_t size) {
  auto remaining = std::span(data, size);
  while (!remaining.empty()) {
    const auto count = readWorker(stream, remaining.data(), remaining.size());
    if (count == 0) {
      return false;
    }
    remaining = remaining.subspan(count);
  }
  return true;
}
} // namespace

bool writeFrame(const WorkerStream& stream, llvm::StringRef bytes) {
  std::array<char, 16> header{};
  SPSOutputBuffer buffer(header.data(), header.size());
  Header::serialize(buffer, MAGIC, VERSION,
                    static_cast<uint64_t>(bytes.size()));
  return writeWorker(stream, llvm::StringRef(header.data(), header.size())) &&
         writeWorker(stream, bytes);
}

bool readFrame(const WorkerStream& stream, std::string& bytes) {
  std::array<char, 16> header{};
  if (!readAll(stream, header.data(), header.size())) {
    return false;
  }
  SPSInputBuffer buffer(header.data(), header.size());
  uint32_t magic = 0;
  uint32_t version = 0;
  uint64_t size = 0;
  if (!Header::deserialize(buffer, magic, version, size) || magic != MAGIC ||
      version != VERSION || size > bytes.max_size()) {
    return false;
  }
  bytes.clear();
  // Allocate only for bytes actually received, not an untrusted length.
  // read() fills each byte that is appended below.
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init)
  std::array<char, 65536> chunk;
  while (size != 0) {
    const auto count = readWorker(stream, chunk.data(),
                                  std::min<uint64_t>(size, chunk.size()));
    if (count == 0) {
      return false;
    }
    bytes.append(chunk.data(), count);
    size -= count;
  }
  return true;
}

std::string encode(const WorkerRequest& request) {
  std::string bytes(
      Request::size(
          request.format, request.program, request.shots, request.seed,
          static_cast<uint8_t>(request.captureOutput), request.maxWorkers,
          static_cast<uint8_t>(request.automaticWorkers), request.maxQubits),
      '\0');
  SPSOutputBuffer buffer(bytes.data(), bytes.size());
  Request::serialize(
      buffer, request.format, request.program, request.shots, request.seed,
      static_cast<uint8_t>(request.captureOutput), request.maxWorkers,
      static_cast<uint8_t>(request.automaticWorkers), request.maxQubits);
  return bytes;
}

bool decode(llvm::StringRef bytes, WorkerRequest& request) {
  SPSInputBuffer buffer(bytes.data(), bytes.size());
  uint8_t capture = 0;
  uint8_t automatic = 0;
  if (!SPSArgList<int32_t, SPSString, uint64_t>::deserialize(
          buffer, request.format, request.program, request.shots) ||
      !readOptional<uint32_t>(buffer, request.seed) ||
      !SPSArgList<uint8_t, uint64_t, uint8_t, uint16_t>::deserialize(
          buffer, capture, request.maxWorkers, automatic, request.maxQubits) ||
      capture > 1 || automatic > 1 || request.maxWorkers == 0 ||
      buffer.data() != bytes.end()) {
    return false;
  }
  request.captureOutput = capture != 0;
  request.automaticWorkers = automatic != 0;
  return true;
}

std::string encode(WorkerSlots slots) {
  using Slots = SPSArgList<uint8_t, uint64_t>;
  std::string bytes(Slots::size(SLOTS, slots.count), '\0');
  SPSOutputBuffer buffer(bytes.data(), bytes.size());
  Slots::serialize(buffer, SLOTS, slots.count);
  return bytes;
}

bool decode(llvm::StringRef bytes, WorkerSlots& slots) {
  SPSInputBuffer buffer(bytes.data(), bytes.size());
  uint8_t kind = 0;
  return SPSArgList<uint8_t, uint64_t>::deserialize(buffer, kind,
                                                    slots.count) &&
         kind == SLOTS && slots.count != 0 && buffer.data() == bytes.end();
}

std::string encode(const WorkerResponse& response) {
  // SPS writes StringRef in bulk but serializes std::string byte by byte.
  const auto output = response.output
                          ? std::optional<llvm::StringRef>(*response.output)
                          : std::nullopt;
  const auto state = response.state
                         ? std::optional<llvm::StringRef>(*response.state)
                         : std::nullopt;
  const llvm::StringRef shots(response.shots);
  auto size = Response::size(static_cast<uint8_t>(response.succeeded), output,
                             response.qubits, state) +
              sizeof(uint8_t) + (2 * sizeof(uint64_t)) +
              SPSArgList<SPSString>::size(shots);
  if (response.outputTemplate) {
    const auto& record = *response.outputTemplate;
    size += SPSArgList<SPSString, SPSSequence<uint64_t>>::size(
        llvm::StringRef(record.text), record.resultOffsets);
  }
  for (const auto& [outcome, count] : response.counts) {
    size += SPSArgList<SPSString, uint64_t>::size(llvm::StringRef(outcome),
                                                  static_cast<uint64_t>(count));
  }
  std::string bytes(size, '\0');
  SPSOutputBuffer buffer(bytes.data(), bytes.size());
  Response::serialize(buffer, static_cast<uint8_t>(response.succeeded), output,
                      response.qubits, state);
  SPSArgList<uint8_t>::serialize(
      buffer, static_cast<uint8_t>(response.outputTemplate.has_value()));
  if (response.outputTemplate) {
    const auto& record = *response.outputTemplate;
    SPSArgList<SPSString, SPSSequence<uint64_t>>::serialize(
        buffer, llvm::StringRef(record.text), record.resultOffsets);
  }
  SPSArgList<uint64_t, SPSString>::serialize(buffer, response.shotCount, shots);
  SPSArgList<uint64_t>::serialize(
      buffer, static_cast<uint64_t>(response.counts.size()));
  for (const auto& [outcome, count] : response.counts) {
    SPSArgList<SPSString, uint64_t>::serialize(buffer, llvm::StringRef(outcome),
                                               static_cast<uint64_t>(count));
  }
  return bytes;
}

bool decode(llvm::StringRef bytes, const WorkerRequest& request,
            WorkerResponse& response) {
  response = {};
  SPSInputBuffer buffer(bytes.data(), bytes.size());
  std::optional<llvm::StringRef> output;
  std::optional<llvm::StringRef> state;
  uint8_t succeeded = 0;
  if (!SPSArgList<uint8_t>::deserialize(buffer, succeeded) ||
      !readOptional<SPSString>(buffer, output) ||
      !SPSArgList<uint32_t>::deserialize(buffer, response.qubits) ||
      !readOptional<SPSString>(buffer, state) || succeeded > 1) {
    return false;
  }
  response.succeeded = succeeded != 0;
  const bool capture = response.succeeded && request.captureOutput;
  if (output.has_value() != capture) {
    return false;
  }
  if (output) {
    response.output = output->str();
  }
  if (state) {
    response.state = state->str();
  }
  uint8_t hasTemplate = 0;
  if (!SPSArgList<uint8_t>::deserialize(buffer, hasTemplate) ||
      hasTemplate > 1) {
    return false;
  }
  if (hasTemplate != 0) {
    auto& record = response.outputTemplate.emplace();
    llvm::StringRef text;
    uint64_t count = 0;
    if (!SPSArgList<SPSString, uint64_t>::deserialize(buffer, text, count) ||
        !output || count > bytes.size() / sizeof(uint64_t)) {
      return false;
    }
    record.text = text.str();
    record.resultOffsets.reserve(count);
    for (uint64_t i = 0; i < count; ++i) {
      uint64_t offset = 0;
      if (!SPSArgList<uint64_t>::deserialize(buffer, offset) ||
          offset >= text.size() ||
          (text[offset] != '0' && text[offset] != '1') ||
          (!record.resultOffsets.empty() &&
           offset <= record.resultOffsets.back())) {
        return false;
      }
      record.resultOffsets.push_back(offset);
    }
  }
  llvm::StringRef shots;
  if (!SPSArgList<uint64_t, SPSString>::deserialize(buffer, response.shotCount,
                                                    shots) ||
      response.shotCount != (capture ? request.shots : 0)) {
    return false;
  }
  uint64_t decodedShots = 0;
  size_t width = 0;
  for (const char bit : shots) {
    if (bit == ',') {
      if (response.outputTemplate &&
          width != response.outputTemplate->resultOffsets.size()) {
        return false;
      }
      width = 0;
      ++decodedShots;
    } else if (bit != '0' && bit != '1') {
      return false;
    } else {
      ++width;
    }
  }
  if (decodedShots != response.shotCount ||
      (!shots.empty() && shots.back() != ',')) {
    return false;
  }
  response.shots = shots.str();
  uint64_t distinct = 0;
  if (!SPSArgList<uint64_t>::deserialize(buffer, distinct) ||
      distinct > bytes.size() / (2 * sizeof(uint64_t)) ||
      (distinct != 0 && capture)) {
    return false;
  }
  uint64_t remaining = response.succeeded && !capture ? request.shots : 0;
  for (uint64_t i = 0; i < distinct; ++i) {
    llvm::StringRef outcome;
    uint64_t frequency = 0;
    if (!SPSArgList<SPSString, uint64_t>::deserialize(buffer, outcome,
                                                      frequency) ||
        outcome.find_first_not_of("01") != llvm::StringRef::npos ||
        frequency == 0 || frequency > remaining ||
        frequency > std::numeric_limits<size_t>::max()) {
      return false;
    }
    remaining -= frequency;
    const auto before = response.counts.size();
    // Encoded map keys are sorted, making the end hint constant time.
    response.counts.emplace_hint(response.counts.end(), outcome.str(),
                                 static_cast<size_t>(frequency));
    if (response.counts.size() == before) {
      return false;
    }
  }
  return remaining == 0 && buffer.data() == bytes.end();
}
} // namespace qdmi::dd
