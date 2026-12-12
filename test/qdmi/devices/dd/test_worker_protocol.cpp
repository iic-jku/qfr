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
#include "support/TestSupport.hpp"

#include "gtest/gtest.h"

#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/Process.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>
#include <tuple>
#include <utility>

namespace qdmi::dd {
TEST(WorkerProtocol, TransportRoundTripAndDisconnect) {
  WorkerListener listener;
  MQT_ASSERT_SUCCESS(listener.open());
  const auto workerPid =
      static_cast<uint32_t>(llvm::sys::Process::getProcessId());
  auto pending = listener.accept(std::chrono::milliseconds(1), workerPid);
  MQT_ASSERT_SUCCESS(pending);
  EXPECT_FALSE(*pending);

  auto connection = connectWorker(listener.endpoint());
  MQT_ASSERT_SUCCESS(connection);
  auto client = std::move(*connection);
  auto accepted = listener.accept(std::chrono::seconds(5), workerPid);
  MQT_ASSERT_SUCCESS(accepted);
  auto server = std::move(*accepted);
  ASSERT_TRUE(server);

  std::string payload;
  for (int byte = 0; byte < 256; ++byte) {
    payload += static_cast<char>(byte);
  }
  ASSERT_TRUE(writeFrame(client, payload));
  std::string received;
  ASSERT_TRUE(readFrame(server, received));
  EXPECT_EQ(received, payload);
  ASSERT_TRUE(writeFrame(client, {}));
  ASSERT_TRUE(readFrame(server, received));
  EXPECT_TRUE(received.empty());
#ifndef _WIN32
  char byte = 0;
  EXPECT_EQ(client->read(&byte, 1, std::chrono::milliseconds(1)), -1);
  EXPECT_TRUE(client->has_error());
#endif
  client.reset();
  EXPECT_FALSE(readFrame(server, received));
  // Writes may succeed locally after a peer disconnects, notably on Windows.
  // They must not signal or terminate the host.
  std::ignore = writeFrame(server, "closed");
  server.reset();
}

TEST(WorkerProtocol, PreservesExactPayloadAndResultMetadata) {
  const WorkerRequest request{
      .format = 7,
      .program = llvm::StringRef("QIR\0bytes", 9),
      .shots = 19,
      .seed = 42,
      .captureOutput = true,
      .maxWorkers = 3,
      .automaticWorkers = false,
      .maxQubits = 13,
  };
  const auto frame = encode(request);
  WorkerRequest decoded;
  ASSERT_TRUE(decode(frame, decoded));
  EXPECT_EQ(decoded.format, request.format);
  EXPECT_EQ(decoded.program, request.program);
  EXPECT_EQ(decoded.shots, request.shots);
  EXPECT_EQ(decoded.seed, request.seed);
  EXPECT_EQ(decoded.captureOutput, request.captureOutput);
  EXPECT_EQ(decoded.maxWorkers, request.maxWorkers);
  EXPECT_EQ(decoded.automaticWorkers, request.automaticWorkers);
  EXPECT_EQ(decoded.maxQubits, request.maxQubits);

  WorkerResponse response;
  response.succeeded = true;
  response.shotCount = 5;
  response.shots = "10,01,10,,,";
  response.output = "OUTPUT\tBOOL\ttrue\n";
  response.qubits = 2;
  response.state = std::string("DD\0bytes", 8);
  WorkerResponse result;
  EXPECT_FALSE(decode(encode(response), request, result));
  decoded.shots = response.shotCount;
  ASSERT_TRUE(decode(encode(response), decoded, result));
  EXPECT_TRUE(result.succeeded);
  EXPECT_EQ(result.shotCount, response.shotCount);
  EXPECT_EQ(result.shots, response.shots);
  EXPECT_EQ(result.output, response.output);
  EXPECT_FALSE(result.outputTemplate);
  EXPECT_EQ(result.qubits, response.qubits);
  EXPECT_EQ(result.state, response.state);

  response.shotCount = 3;
  response.shots = "10,01,10,";
  response.outputTemplate =
      OutputTemplate{.text = "0\n1\n", .resultOffsets = {0, 2}};
  decoded.shots = response.shotCount;
  ASSERT_TRUE(decode(encode(response), decoded, result));
  EXPECT_EQ(result.shots, response.shots);
  ASSERT_TRUE(result.outputTemplate);
  EXPECT_EQ(result.outputTemplate->text, response.outputTemplate->text);
  EXPECT_EQ(result.outputTemplate->resultOffsets,
            response.outputTemplate->resultOffsets);

  response.shotCount = 2;
  response.shots = ",,";
  response.outputTemplate = OutputTemplate{.text = "42\n", .resultOffsets = {}};
  decoded.shots = response.shotCount;
  ASSERT_TRUE(decode(encode(response), decoded, result));
  EXPECT_EQ(result.shots, response.shots);
  ASSERT_TRUE(result.outputTemplate);
  EXPECT_EQ(result.outputTemplate->text, "42\n");
  EXPECT_TRUE(result.outputTemplate->resultOffsets.empty());

  WorkerResponse compressed;
  compressed.succeeded = true;
  compressed.counts = {{"0", 2}, {"1", 1}};
  WorkerResponse decodedCounts;
  const WorkerRequest sampling{.shots = 3};
  EXPECT_FALSE(decode(encode(compressed), {.shots = 2}, decodedCounts));
  EXPECT_FALSE(decode(encode(compressed), {.shots = 4}, decodedCounts));
  EXPECT_FALSE(decode(encode(compressed), {.shots = 3, .captureOutput = true},
                      decodedCounts));
  ASSERT_TRUE(decode(encode(compressed), sampling, decodedCounts));
  EXPECT_TRUE(decodedCounts.shots.empty());
  EXPECT_EQ(decodedCounts.counts, compressed.counts);

  EXPECT_TRUE(decode(encode(WorkerResponse{}), request, result));
  WorkerResponse stateOnly;
  stateOnly.succeeded = true;
  stateOnly.state = response.state;
  EXPECT_TRUE(decode(encode(stateOnly), {}, result));
  EXPECT_FALSE(decode(encode(stateOnly), sampling, result));

  WorkerSlots slots;
  ASSERT_TRUE(decode(encode(WorkerSlots{3}), slots));
  EXPECT_EQ(slots.count, 3U);
  EXPECT_FALSE(decode(encode(WorkerSlots{3}), sampling, result));
  EXPECT_FALSE(decode(encode(response), slots));
}

TEST(WorkerProtocol, RejectsTruncationTrailingBytesAndInvalidResults) {
  WorkerRequest expected{.shots = 1, .captureOutput = true};
  WorkerResponse response;
  response.succeeded = true;
  response.shotCount = 1;
  response.shots = "01,";
  response.output = "prefix";
  response.outputTemplate =
      OutputTemplate{.text = "0\n1\n", .resultOffsets = {0, 2}};
  const auto bytes = encode(response);
  for (size_t size = 0; size < bytes.size(); ++size) {
    WorkerResponse result;
    EXPECT_FALSE(decode(llvm::StringRef(bytes.data(), size), expected, result));
  }
  WorkerResponse result;
  auto invalidFlag = bytes;
  invalidFlag[0] = 2;
  EXPECT_FALSE(decode(invalidFlag, expected, result));
  EXPECT_FALSE(decode(bytes + "x", expected, result));
  expected.shots = 2;
  response.shotCount = 2;
  response.shots = "0,111,";
  EXPECT_FALSE(decode(encode(response), expected, result));
  expected.shots = 1;
  response.shotCount = 1;
  response.shots = "01,";
  for (const auto& record : {
           OutputTemplate{.text = "0\n1\n", .resultOffsets = {0, 4}},
           OutputTemplate{.text = "0\n1\n", .resultOffsets = {0, 0}},
           OutputTemplate{.text = "0\n1\n", .resultOffsets = {0, 1}},
           OutputTemplate{.text = "0\n1\n", .resultOffsets = {0}},
       }) {
    response.outputTemplate = record;
    EXPECT_FALSE(decode(encode(response), expected, result));
  }
  response.outputTemplate.reset();
  response.shots = "02,";
  EXPECT_FALSE(decode(encode(response), expected, result));
  expected.captureOutput = false;
  response.output.reset();
  response.shots.clear();
  response.shotCount = 0;
  response.counts = {{"02", 1}};
  EXPECT_FALSE(decode(encode(response), expected, result));
  response.counts = {{"01", 0}};
  EXPECT_FALSE(decode(encode(response), expected, result));
  response.counts = {{"0", 1}, {"1", 1}};
  expected.shots = 2;
  auto duplicate = encode(response);
  duplicate[duplicate.size() - sizeof(uint64_t) - 1] = '0';
  WorkerResponse duplicateResult;
  EXPECT_FALSE(decode(duplicate, expected, duplicateResult));
  expected.shots = 1;
  expected.captureOutput = true;
  response.output = "prefix";
  response.shotCount = 1;
  response.shots = "01,";
  response.counts = {{"01", 1}};
  EXPECT_FALSE(decode(encode(response), expected, result));
  response.counts.clear();
  response.shots = "01";
  EXPECT_FALSE(decode(encode(response), expected, result));
  response.shots = "01,,";
  EXPECT_FALSE(decode(encode(response), expected, result));
  const auto request = encode(WorkerRequest{
      .format = 7,
      .program = "payload",
      .shots = 1,
      .seed = {},
      .captureOutput = false,
  });
  for (size_t size = 0; size < request.size(); ++size) {
    WorkerRequest parsed;
    EXPECT_FALSE(decode(llvm::StringRef(request.data(), size), parsed));
  }
  WorkerRequest parsed;
  EXPECT_FALSE(decode(request + "x", parsed));
  WorkerSlots slots;
  const auto grant = encode(WorkerSlots{3});
  for (size_t size = 0; size < grant.size(); ++size) {
    EXPECT_FALSE(decode(llvm::StringRef(grant.data(), size), slots));
  }
  EXPECT_FALSE(decode(grant + "x", slots));
  EXPECT_FALSE(decode(encode(WorkerSlots{0}), slots));
  auto invalidWorkers = request;
  invalidWorkers[invalidWorkers.size() - sizeof(uint16_t) - 1] = 2;
  EXPECT_FALSE(decode(invalidWorkers, parsed));
}
} // namespace qdmi::dd
