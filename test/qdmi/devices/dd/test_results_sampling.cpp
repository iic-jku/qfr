/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

/*
 * DDSIM QDMI Device - Results: sampling (histogram keys/values)
 */
#include "mqt_ddsim_qdmi/constants.h"
#include "mqt_ddsim_qdmi/device.h"

#include "helpers/circuits.hpp"
#include "helpers/test_utils.hpp"

#include "gtest/gtest.h"

#include "llvm/AsmParser/Parser.h"
#ifdef _MSC_VER
// shortcut: LLVM narrows ScaledNumber scales; remove when fixed upstream.
#pragma warning(push)
#pragma warning(disable : 4242)
#endif
#include "llvm/Bitcode/BitcodeWriter.h"
#ifdef _MSC_VER
#pragma warning(pop)
#endif
#include "llvm/ADT/StringExtras.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <ranges>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

std::vector<std::string> getShots(MQT_DDSIM_QDMI_Device_Job job,
                                  size_t programIndex = 0) {
  size_t size = 0;
  EXPECT_EQ(MQT_DDSIM_QDMI_device_job_get_results(
                job, programIndex, QDMI_JOB_RESULT_SHOTS, 0, nullptr, &size),
            QDMI_SUCCESS);
  std::string result(size, '\0');
  EXPECT_EQ(MQT_DDSIM_QDMI_device_job_get_results(job, programIndex,
                                                  QDMI_JOB_RESULT_SHOTS, size,
                                                  result.data(), nullptr),
            QDMI_SUCCESS);
  EXPECT_FALSE(result.empty());
  if (!result.empty()) {
    EXPECT_EQ(result.back(), '\0');
    result.pop_back();
  }
  return qdmi_test::splitCSV(result);
}

class HistogramTest : public ::testing::Test {
protected:
  using Histogram = std::pair<std::vector<std::string>, std::vector<size_t>>;
  static constexpr size_t NUM_SHOTS = 1024;

  static Histogram
  runProgram(const QDMI_Program_Format format, const std::string_view program,
             const std::optional<uint32_t> seed = std::nullopt,
             std::vector<std::string>* samples = nullptr,
             const std::optional<size_t> workers = std::nullopt) {
    const qdmi_test::SessionGuard s{};
    const qdmi_test::JobGuard j{s.session};
    EXPECT_EQ(qdmi_test::setProgram(j.job, format, program), QDMI_SUCCESS);
    EXPECT_EQ(qdmi_test::setShots(j.job, NUM_SHOTS), QDMI_SUCCESS);
    if (seed.has_value()) {
      EXPECT_EQ(qdmi_test::setSeed(j.job, *seed), QDMI_SUCCESS);
    }
    if (workers) {
      EXPECT_EQ(MQT_DDSIM_QDMI_device_job_set_parameter(
                    j.job, QDMI_DEVICE_JOB_PARAMETER_CUSTOM3, sizeof(*workers),
                    &*workers),
                QDMI_SUCCESS);
    }
    EXPECT_EQ(qdmi_test::submitAndWait(j.job, 0), QDMI_SUCCESS);
    const auto histogram = qdmi_test::getHistogram(j.job);
    auto shots = getShots(j.job);
    EXPECT_EQ(shots.size(), NUM_SHOTS);
    EXPECT_EQ(shots, getShots(j.job));
    std::map<std::string, size_t> counts;
    for (const auto& shot : shots) {
      ++counts[shot];
    }
    const auto& [keys, values] = histogram;
    EXPECT_EQ(keys.size(), counts.size());
    EXPECT_EQ(keys.size(), values.size());
    for (size_t i = 0; i < keys.size(); ++i) {
      EXPECT_EQ(counts.at(keys[i]), values.at(i));
    }
    if (samples != nullptr) {
      *samples = std::move(shots);
    }
    return histogram;
  }

  static void checkHistogram(const Histogram& hist) {
    const auto& [keys, vals] = hist;
    // Keys and values come from two independent device queries.
    // Check both vectors have the same size.
    ASSERT_EQ(keys.size(), vals.size());
    // Values should sum up to NUM_SHOTS.
    const auto sum = std::accumulate(vals.cbegin(), vals.cend(), size_t{0});
    EXPECT_EQ(sum, NUM_SHOTS);
    // Both keys '00' and '11' should be expected.
    ASSERT_EQ(keys.size(), 2U);
    // And no other keys should be expected.
    EXPECT_TRUE(std::ranges::all_of(
        keys, [](const auto& k) { return k == "00" || k == "11"; }));
  }

  static void checkTypedOutput(const QDMI_Program_Format format,
                               const std::string_view program) {
    for (const auto [capture, workers] :
         {std::pair{false, size_t{1}}, {true, 1}, {true, 4}}) {
      SCOPED_TRACE(capture);
      SCOPED_TRACE(workers);
      const qdmi_test::SessionGuard session{};
      const qdmi_test::JobGuard job{session.session};
      ASSERT_EQ(qdmi_test::setProgram(job.job, format, program), QDMI_SUCCESS);
      ASSERT_EQ(qdmi_test::setShots(job.job, 4), QDMI_SUCCESS);
      ASSERT_EQ(MQT_DDSIM_QDMI_device_job_set_parameter(
                    job.job, QDMI_DEVICE_JOB_PARAMETER_CUSTOM3, sizeof(workers),
                    &workers),
                QDMI_SUCCESS);
      if (capture) {
        ASSERT_EQ(MQT_DDSIM_QDMI_device_job_set_parameter(
                      job.job, QDMI_DEVICE_JOB_PARAMETER_CUSTOM2,
                      sizeof(capture), &capture),
                  QDMI_SUCCESS);
      }
      ASSERT_EQ(qdmi_test::submitAndWait(job.job, 0), QDMI_SUCCESS);
      const auto samples = getShots(job.job);
      ASSERT_EQ(samples.size(), 4U);
      const auto [keys, counts] = qdmi_test::getHistogram(job.job);
      EXPECT_EQ(std::accumulate(counts.begin(), counts.end(), size_t{0}), 4U);
      if (!capture) {
        EXPECT_EQ(MQT_DDSIM_QDMI_device_job_get_results(
                      job.job, 0, QDMI_JOB_RESULT_CUSTOM1, 0, nullptr, nullptr),
                  QDMI_ERROR_NOTSUPPORTED);
        continue;
      }
      const auto size = qdmi_test::querySize(job.job, QDMI_JOB_RESULT_CUSTOM1);
      ASSERT_GT(size, 1U);
      std::string output(size, '\0');
      ASSERT_EQ(MQT_DDSIM_QDMI_device_job_get_results(
                    job.job, 0, QDMI_JOB_RESULT_CUSTOM1, size, output.data(),
                    nullptr),
                QDMI_SUCCESS);
      for (const auto* type : {"INT", "DOUBLE", "TUPLE", "ARRAY"}) {
        EXPECT_NE(output.find(std::string("OUTPUT\t") + type + "\t"),
                  std::string::npos);
      }
      std::string bits;
      size_t shot = 0;
      size_t weight = 0;
      for (auto line : llvm::split(output, '\n')) {
        const auto record = line.split('\t').first;
        line = line.split('\t').second;
        const auto type = line.split('\t').first;
        line = line.split('\t').second;
        const auto value = line.split('\t').first;
        if (record == "OUTPUT") {
          if (type == "RESULT") {
            bits += value.str();
            weight += static_cast<size_t>(value == "1");
          } else if (type == "BOOL") {
            bits += value == "true" ? '1' : '0';
          } else if (type == "INT") {
            EXPECT_EQ(std::stoull(value.str()), weight);
          } else if (type == "DOUBLE") {
            EXPECT_DOUBLE_EQ(std::stod(value.str()),
                             static_cast<double>(weight) / 3.);
          }
        } else if (record == "END") {
          ASSERT_LT(shot, samples.size());
          ASSERT_EQ(bits.size(), 6U);
          std::ranges::reverse(bits);
          EXPECT_EQ(bits, samples[shot++]);
          bits.clear();
          weight = 0;
        }
      }
      EXPECT_EQ(shot, samples.size());
    }
  }
};

class QIRHistogramTestModule : public HistogramTest {
protected:
  static std::string getProgram(const std::string_view file) {
    const std::string text = qdmi_test::getQIRProgram(file);
    llvm::LLVMContext context;
    llvm::SMDiagnostic err;
    auto const llvmModule = llvm::parseAssemblyString(text, err, context);
    EXPECT_NE(llvmModule, nullptr)
        << "parseAssemblyString failed: " << err.getMessage().str();
    if (llvmModule == nullptr) {
      return {};
    }
    std::string bitcodeBuffer;
    llvm::raw_string_ostream os(bitcodeBuffer);
    llvm::WriteBitcodeToFile(*llvmModule, os);
    os.flush();
    return bitcodeBuffer;
  }
};

class QIRHistogramTestString : public HistogramTest {};

} // namespace

TEST_F(HistogramTest, QASM3Program) {
  constexpr QDMI_Program_Format format = QDMI_PROGRAM_FORMAT_QASM3;
  constexpr std::string_view program = qdmi_test::QASM3_BELL_SAMPLING;
  checkHistogram(runProgram(format, program));
}

TEST_F(HistogramTest, QASM3ProgramWithoutMeasurements) {
  constexpr QDMI_Program_Format format = QDMI_PROGRAM_FORMAT_QASM3;
  constexpr std::string_view program = R"qasm(OPENQASM 3.0;
include "stdgates.inc";
qubit[2] q;
h q[0];
cx q[0], q[1];
)qasm";
  checkHistogram(runProgram(format, program));
}

TEST_F(HistogramTest, ReadsUnwrittenQASM3BitsAsZero) {
  constexpr std::string_view program =
      "OPENQASM 3.0; output bit[3] flags; flags[1] = true;";
  const auto [keys, counts] = runProgram(QDMI_PROGRAM_FORMAT_QASM3, program);
  EXPECT_EQ(keys, std::vector<std::string>{"010"});
  EXPECT_EQ(counts, std::vector<size_t>{NUM_SHOTS});
}

TEST_F(HistogramTest, QASM2Program) {
  constexpr QDMI_Program_Format format = QDMI_PROGRAM_FORMAT_QASM2;
  constexpr std::string_view program = qdmi_test::QASM2_BELL_SAMPLING;
  checkHistogram(runProgram(format, program));
}

TEST_F(HistogramTest, QASM3MultipleRegistersFollowQiskitOrder) {
  constexpr std::string_view program = R"qasm(OPENQASM 3.0;
include "stdgates.inc";
bit[2] c0;
bit c1;
qubit[3] q;
x q[0];
x q[2];
c0[0] = measure q[0];
c0[1] = measure q[1];
c1 = measure q[2];
)qasm";
  const auto [keys, values] = runProgram(QDMI_PROGRAM_FORMAT_QASM3, program);
  EXPECT_EQ(keys, std::vector<std::string>{"101"});
  EXPECT_EQ(values, std::vector<size_t>{NUM_SHOTS});
}

TEST_F(QIRHistogramTestModule, BaseStatic) {
  constexpr auto format = QDMI_PROGRAM_FORMAT_QIRBASEMODULE;
  checkHistogram(runProgram(format, getProgram("BellPairStatic.ll")));
}

TEST_F(QIRHistogramTestString, BaseStatic) {
  constexpr auto format = QDMI_PROGRAM_FORMAT_QIRBASESTRING;
  checkHistogram(
      runProgram(format, qdmi_test::getQIRProgram("BellPairStatic.ll")));
}

TEST_F(QIRHistogramTestString, DynamicAllocation) {
  constexpr auto format = QDMI_PROGRAM_FORMAT_QIRADAPTIVESTRING;
  checkHistogram(
      runProgram(format, qdmi_test::getQIRProgram("BellPairDynamic.ll")));
}

TEST_F(QIRHistogramTestModule, Adaptive) {
  constexpr auto format = QDMI_PROGRAM_FORMAT_QIRADAPTIVEMODULE;
  checkHistogram(runProgram(format, getProgram("BellPairAdaptive.ll")));
}

TEST_F(QIRHistogramTestString, AdaptiveRecordOutputs) {
  constexpr auto format = QDMI_PROGRAM_FORMAT_QIRADAPTIVESTRING;
  checkTypedOutput(format,
                   qdmi_test::getQIRProgram("AdaptiveRecordOutputs.ll"));
}

TEST_F(HistogramTest, SeedReproducesQASMSampling) {
  constexpr auto format = QDMI_PROGRAM_FORMAT_QASM3;
  constexpr std::string_view program = qdmi_test::QASM3_BELL_SAMPLING;
  std::vector<std::string> first;
  std::vector<std::string> second;
  EXPECT_EQ(runProgram(format, program, 7, &first),
            runProgram(format, program, 7, &second));
  EXPECT_EQ(first, second);
}

TEST_F(HistogramTest, BatchProgramSeedsAreDistinctAndRepeatable) {
  constexpr uint32_t seed = UINT32_MAX;
  constexpr size_t parallelWorkers = 4;
  constexpr size_t count = parallelWorkers + 1;
  constexpr auto format = QDMI_PROGRAM_FORMAT_QASM3;
  constexpr std::string_view program = qdmi_test::QASM3_BELL_SAMPLING;
  const auto runBatch = [&](size_t workers) {
    const qdmi_test::SessionGuard session{};
    const qdmi_test::JobGuard job{session.session};
    const std::vector<const void*> programs(count, program.data());
    const std::vector<size_t> sizes(count, program.size() + 1);
    EXPECT_EQ(MQT_DDSIM_QDMI_device_job_set_programs(
                  job.job, format, count, sizes.data(), programs.data()),
              QDMI_SUCCESS);
    EXPECT_EQ(qdmi_test::setShots(job.job, NUM_SHOTS), QDMI_SUCCESS);
    EXPECT_EQ(qdmi_test::setSeed(job.job, seed), QDMI_SUCCESS);
    EXPECT_EQ(MQT_DDSIM_QDMI_device_job_set_parameter(
                  job.job, QDMI_DEVICE_JOB_PARAMETER_CUSTOM3, sizeof(workers),
                  &workers),
              QDMI_SUCCESS);
    EXPECT_EQ(qdmi_test::submitAndWait(job.job, 0), QDMI_SUCCESS);
    std::vector<std::vector<std::string>> samples;
    samples.reserve(count);
    for (size_t i = 0; i < count; ++i) {
      samples.push_back(getShots(job.job, i));
    }
    return samples;
  };
  const auto first = runBatch(1);
  EXPECT_EQ(first, runBatch(1));
  EXPECT_EQ(first, runBatch(parallelWorkers));
  EXPECT_TRUE(std::ranges::any_of(
      first, [&](const auto& samples) { return samples != first.front(); }));
  for (size_t i = 0; i < count; ++i) {
    std::vector<std::string> separate;
    runProgram(format, program, seed + static_cast<uint32_t>(i), &separate, 1);
    EXPECT_EQ(first[i], separate);
  }
}

TEST_F(QIRHistogramTestString, SeedReproducesQIRSampling) {
  constexpr auto format = QDMI_PROGRAM_FORMAT_QIRBASESTRING;
  const auto program = qdmi_test::getQIRProgram("BellPairStatic.ll");
  std::vector<std::string> first;
  std::vector<std::string> second;
  EXPECT_EQ(runProgram(format, program, uint32_t{1} << 31U, &first),
            runProgram(format, program, uint32_t{1} << 31U, &second));
  EXPECT_EQ(first, second);
  runProgram(format, program, 0, &second);
  EXPECT_NE(first, second);
}

TEST_F(HistogramTest, QASM3DynamicShotsPreserveClassicalMapping) {
  constexpr std::string_view program = R"qasm(OPENQASM 3.0;
include "stdgates.inc";
qubit[2] q;
bit[2] a;
bit[2] b;
a[0] = false;
a[1] = false;
b[0] = false;
b[1] = false;
h q[0];
a[1] = measure q[0];
if (a[1]) { x q[1]; }
b[0] = measure q[1];
)qasm";
  constexpr auto format = QDMI_PROGRAM_FORMAT_QASM3;
  std::vector<std::string> first;
  std::vector<std::string> second;
  const auto hist = runProgram(format, program, 7, &first);
  EXPECT_EQ(hist.first, (std::vector<std::string>{"0000", "0110"}));
  EXPECT_EQ(std::accumulate(hist.second.begin(), hist.second.end(), size_t{0}),
            NUM_SHOTS);
  EXPECT_EQ(hist, runProgram(format, program, 7, &second, 0));
  EXPECT_EQ(first, second);
  for (const size_t workers : {1U, 4U}) {
    EXPECT_EQ(runProgram(format, program, 7, &first, workers),
              runProgram(format, program, 7, &second, workers));
    EXPECT_EQ(first, second);
  }
}

TEST_F(QIRHistogramTestString, AdaptiveWorkersRepeatSeededShots) {
  constexpr auto format = QDMI_PROGRAM_FORMAT_QIRADAPTIVESTRING;
  const auto program = qdmi_test::getQIRProgram("AdaptiveRecordOutputs.ll");
  std::vector<std::string> first;
  std::vector<std::string> second;
  EXPECT_EQ(runProgram(format, program, 7, &first),
            runProgram(format, program, 7, &second, 0));
  EXPECT_EQ(first, second);
  EXPECT_EQ(runProgram(format, program, 7, &first, 4),
            runProgram(format, program, 7, &second, 4));
  EXPECT_EQ(first, second);
}

TEST(ResultsSampling, EmptyQASM3YieldsEmptyHistogram) {
  const qdmi_test::SessionGuard s{};
  const qdmi_test::JobGuard j{s.session};
  ASSERT_EQ(
      qdmi_test::setProgram(j.job, QDMI_PROGRAM_FORMAT_QASM3, "OPENQASM 3.0;"),
      QDMI_SUCCESS);
  ASSERT_EQ(qdmi_test::setShots(j.job, 4), QDMI_SUCCESS);
  ASSERT_EQ(qdmi_test::submitAndWait(j.job, 0), QDMI_SUCCESS);

  constexpr std::array results{
      QDMI_JOB_RESULT_HIST_KEYS,
      QDMI_JOB_RESULT_HIST_VALUES,
  };
  char dummy{};
  for (const auto result : results) {
    size_t size = 1;
    EXPECT_EQ(MQT_DDSIM_QDMI_device_job_get_results(j.job, 0, result, 0,
                                                    nullptr, &size),
              QDMI_SUCCESS);
    EXPECT_EQ(size, 0U);
    EXPECT_EQ(MQT_DDSIM_QDMI_device_job_get_results(j.job, 0, result, 0, &dummy,
                                                    nullptr),
              QDMI_SUCCESS);
  }
}

TEST(ResultsSampling, AdaptiveHistogramUsesActualKeyLengths) {
  constexpr std::string_view program = R"(
define i64 @main() #0 {
entry:
  call void @__quantum__rt__initialize(ptr null)
  call void @__quantum__qis__mz__body(ptr inttoptr (i64 1 to ptr), ptr inttoptr (i64 1 to ptr))
  call void @__quantum__rt__result_record_output(ptr inttoptr (i64 1 to ptr), ptr null)
  call void @__quantum__qis__h__body(ptr null)
  call void @__quantum__qis__mz__body(ptr null, ptr null)
  call void @__quantum__rt__result_record_output(ptr null, ptr null)
  %bit = call i1 @__quantum__rt__read_result(ptr null)
  br i1 %bit, label %extra, label %done
extra:
  call void @__quantum__rt__result_record_output(ptr null, ptr null)
  br label %done
done:
  ret i64 0
}
declare void @__quantum__rt__initialize(ptr)
declare void @__quantum__qis__h__body(ptr)
declare void @__quantum__qis__mz__body(ptr, ptr) #1
declare void @__quantum__rt__result_record_output(ptr, ptr)
declare i1 @__quantum__rt__read_result(ptr)
attributes #0 = { "entry_point" "qir_profiles"="adaptive_profile" "required_num_qubits"="2" "required_num_results"="2" }
attributes #1 = { "irreversible" }
)";
  const qdmi_test::SessionGuard session{};
  const qdmi_test::JobGuard job{session.session};
  ASSERT_EQ(qdmi_test::setProgram(
                job.job, QDMI_PROGRAM_FORMAT_QIRADAPTIVESTRING, program),
            QDMI_SUCCESS);
  ASSERT_EQ(qdmi_test::setShots(job.job, 64), QDMI_SUCCESS);
  ASSERT_EQ(qdmi_test::setSeed(job.job, 42), QDMI_SUCCESS);
  ASSERT_EQ(qdmi_test::submitAndWait(job.job, 0), QDMI_SUCCESS);

  const auto size = qdmi_test::querySize(job.job, QDMI_JOB_RESULT_HIST_KEYS);
  ASSERT_EQ(size, 7U);
  std::array<char, 8> buffer{};
  buffer.fill('?');
  EXPECT_EQ(MQT_DDSIM_QDMI_device_job_get_results(
                job.job, 0, QDMI_JOB_RESULT_HIST_KEYS, size - 1, buffer.data(),
                nullptr),
            QDMI_ERROR_INVALIDARGUMENT);
  EXPECT_EQ(std::string_view(buffer.data(), buffer.size()), "????????");
  ASSERT_EQ(MQT_DDSIM_QDMI_device_job_get_results(job.job, 0,
                                                  QDMI_JOB_RESULT_HIST_KEYS,
                                                  size, buffer.data(), nullptr),
            QDMI_SUCCESS);
  EXPECT_STREQ(buffer.data(), "00,110");
  EXPECT_EQ(buffer.back(), '?');

  std::map<std::string, size_t> counts;
  for (const auto& shot : getShots(job.job)) {
    ++counts[shot];
  }
  const auto [keys, values] = qdmi_test::getHistogram(job.job);
  EXPECT_EQ(keys, (std::vector<std::string>{"00", "110"}));
  EXPECT_EQ(values, (std::vector<size_t>{counts["00"], counts["110"]}));
}

TEST(ResultsSampling, BufferTooSmallErrors) {
  const qdmi_test::SessionGuard s{};
  const qdmi_test::JobGuard j{s.session};
  ASSERT_EQ(qdmi_test::setProgram(j.job, QDMI_PROGRAM_FORMAT_QASM3,
                                  qdmi_test::QASM3_BELL_SAMPLING),
            QDMI_SUCCESS);
  ASSERT_EQ(qdmi_test::setShots(j.job, 512), QDMI_SUCCESS);
  ASSERT_EQ(qdmi_test::submitAndWait(j.job, 0), QDMI_SUCCESS);

  const size_t shotsSize = qdmi_test::querySize(j.job, QDMI_JOB_RESULT_SHOTS);
  ASSERT_EQ(shotsSize, 512U * 3U);
  std::vector<char> shotsTooSmall(shotsSize - 1);
  size_t required = 0;
  EXPECT_EQ(MQT_DDSIM_QDMI_device_job_get_results(
                j.job, 0, QDMI_JOB_RESULT_SHOTS, shotsTooSmall.size(),
                shotsTooSmall.data(), &required),
            QDMI_ERROR_INVALIDARGUMENT);
  // The required size is reported even when the buffer is too small.
  EXPECT_EQ(required, shotsSize);

  if (const size_t ks = qdmi_test::querySize(j.job, QDMI_JOB_RESULT_HIST_KEYS);
      ks > 0) {
    std::vector<char> tooSmall(ks - 1);
    EXPECT_EQ(MQT_DDSIM_QDMI_device_job_get_results(
                  j.job, 0, QDMI_JOB_RESULT_HIST_KEYS, tooSmall.size(),
                  tooSmall.data(), nullptr),
              QDMI_ERROR_INVALIDARGUMENT);
  }

  if (const size_t vs =
          qdmi_test::querySize(j.job, QDMI_JOB_RESULT_HIST_VALUES);
      vs > 0) {
    std::vector<char> tooSmall(vs - 1);
    EXPECT_EQ(MQT_DDSIM_QDMI_device_job_get_results(
                  j.job, 0, QDMI_JOB_RESULT_HIST_VALUES, tooSmall.size(),
                  tooSmall.data(), nullptr),
              QDMI_ERROR_INVALIDARGUMENT);
  }
}

TEST(ResultsSampling, RepeatedShotProgramsDoNotExposeATrajectory) {
  const qdmi_test::SessionGuard s{};
  const qdmi_test::JobGuard j{s.session};
  ASSERT_EQ(qdmi_test::setProgram(
                j.job, QDMI_PROGRAM_FORMAT_QASM3,
                "OPENQASM 3; qubit q; bit c; reset q; c = measure q;"),
            QDMI_SUCCESS);
  ASSERT_EQ(qdmi_test::setShots(j.job, 32), QDMI_SUCCESS);
  ASSERT_EQ(qdmi_test::submitAndWait(j.job, 0), QDMI_SUCCESS);

  EXPECT_EQ(
      MQT_DDSIM_QDMI_device_job_get_results(
          j.job, 0, QDMI_JOB_RESULT_STATEVECTOR_DENSE, 0, nullptr, nullptr),
      QDMI_ERROR_NOTSUPPORTED);
  EXPECT_EQ(MQT_DDSIM_QDMI_device_job_get_results(
                j.job, 0, QDMI_JOB_RESULT_STATEVECTOR_SPARSE_KEYS, 0, nullptr,
                nullptr),
            QDMI_ERROR_NOTSUPPORTED);
  EXPECT_EQ(MQT_DDSIM_QDMI_device_job_get_results(
                j.job, 0, QDMI_JOB_RESULT_STATEVECTOR_SPARSE_VALUES, 0, nullptr,
                nullptr),
            QDMI_ERROR_NOTSUPPORTED);
  EXPECT_EQ(
      MQT_DDSIM_QDMI_device_job_get_results(
          j.job, 0, QDMI_JOB_RESULT_PROBABILITIES_DENSE, 0, nullptr, nullptr),
      QDMI_ERROR_NOTSUPPORTED);
  EXPECT_EQ(MQT_DDSIM_QDMI_device_job_get_results(
                j.job, 0, QDMI_JOB_RESULT_PROBABILITIES_SPARSE_KEYS, 0, nullptr,
                nullptr),
            QDMI_ERROR_NOTSUPPORTED);
  EXPECT_EQ(MQT_DDSIM_QDMI_device_job_get_results(
                j.job, 0, QDMI_JOB_RESULT_PROBABILITIES_SPARSE_VALUES, 0,
                nullptr, nullptr),
            QDMI_ERROR_NOTSUPPORTED);
}

TEST_F(QIRHistogramTestString, StaticSamplingPreservesRepeatedOutputOrder) {
  constexpr std::string_view program = R"(
@llvm.global_ctors = appending global [1 x { i32, ptr, ptr }]
    [{ i32, ptr, ptr } { i32 65535, ptr @setup, ptr null }]
define void @setup() {
  call void @__quantum__rt__int_record_output(i64 98, ptr null)
  ret void
}
declare void @__quantum__rt__int_record_output(i64, ptr)
define internal void @flip() alwaysinline {
  call void @__quantum__qis__x__body(ptr null)
  ret void
}
define i64 @main() #0 {
  call void @flip()
  call void @__quantum__qis__swap__body(ptr null, ptr inttoptr (i64 2 to ptr))
  call void @__quantum__qis__mz__body(ptr null, ptr null)
  call void @__quantum__qis__mz__body(ptr inttoptr (i64 2 to ptr), ptr inttoptr (i64 1 to ptr))
  call void @__quantum__rt__result_record_output(ptr inttoptr (i64 1 to ptr), ptr null)
  call void @__quantum__rt__result_record_output(ptr null, ptr null)
  call void @__quantum__rt__result_record_output(ptr inttoptr (i64 1 to ptr), ptr null)
  call void @__quantum__rt__result_record_output(ptr null, ptr null)
  call void @__quantum__rt__int_record_output(i64 7, ptr null)
  ret i64 0
}
declare void @__quantum__qis__x__body(ptr)
declare void @__quantum__qis__swap__body(ptr, ptr)
declare void @__quantum__qis__mz__body(ptr, ptr)
declare void @__quantum__rt__result_record_output(ptr, ptr)
attributes #0 = { "entry_point" "qir_profiles"="adaptive_profile" "required_num_qubits"="3" "required_num_results"="2" }
)";
  for (const bool destructor : {false, true}) {
    SCOPED_TRACE(destructor);
    std::string executable(program);
    if (destructor) {
      executable += R"(
@llvm.global_dtors = appending global [1 x { i32, ptr, ptr }]
    [{ i32, ptr, ptr } { i32 65535, ptr @teardown, ptr null }]
define void @teardown() {
  %last = call i1 @__quantum__rt__read_result(ptr inttoptr (i64 1 to ptr))
  call void @__quantum__rt__bool_record_output(i1 %last, ptr null)
  ret void
}
declare i1 @__quantum__rt__read_result(ptr)
declare void @__quantum__rt__bool_record_output(i1, ptr)
)";
    }
    const qdmi_test::SessionGuard session{};
    const qdmi_test::JobGuard job{session.session};
    ASSERT_EQ(qdmi_test::setProgram(
                  job.job, QDMI_PROGRAM_FORMAT_QIRADAPTIVESTRING, executable),
              QDMI_SUCCESS);
    ASSERT_EQ(qdmi_test::setShots(job.job, 2), QDMI_SUCCESS);
    const bool capture = true;
    ASSERT_EQ(MQT_DDSIM_QDMI_device_job_set_parameter(
                  job.job, QDMI_DEVICE_JOB_PARAMETER_CUSTOM2, sizeof(capture),
                  &capture),
              QDMI_SUCCESS);
    ASSERT_EQ(qdmi_test::submitAndWait(job.job, 0), QDMI_SUCCESS);
    EXPECT_EQ(getShots(job.job), std::vector<std::string>(2, "0101"));
    const auto [keys, values] = qdmi_test::getHistogram(job.job);
    EXPECT_EQ(keys, std::vector<std::string>{"0101"});
    EXPECT_EQ(values, std::vector<size_t>{2});
    const auto size = qdmi_test::querySize(job.job, QDMI_JOB_RESULT_CUSTOM1);
    ASSERT_GT(size, 1U);
    std::string output(size, '\0');
    EXPECT_EQ(MQT_DDSIM_QDMI_device_job_get_results(
                  job.job, 0, QDMI_JOB_RESULT_CUSTOM1, size - 1, output.data(),
                  nullptr),
              QDMI_ERROR_INVALIDARGUMENT);
    ASSERT_EQ(
        MQT_DDSIM_QDMI_device_job_get_results(
            job.job, 0, QDMI_JOB_RESULT_CUSTOM1, size, output.data(), nullptr),
        QDMI_SUCCESS);
    EXPECT_TRUE(output.starts_with("HEADER\tschema_id\t"));
    EXPECT_EQ(output.find("HEADER\tschema_id\t", 1), std::string::npos);
    EXPECT_LT(output.find("OUTPUT\tINT\t98\n"), output.find("START\n"));
    EXPECT_EQ(
        MQT_DDSIM_QDMI_device_job_get_results(
            job.job, 0, QDMI_JOB_RESULT_STATEVECTOR_DENSE, 0, nullptr, nullptr),
        destructor ? QDMI_ERROR_NOTSUPPORTED : QDMI_SUCCESS);
    if (destructor) {
      EXPECT_TRUE(output.ends_with(std::string("OUTPUT\tBOOL\ttrue\n") + '\0'));
    }
    std::vector<std::string> recorded;
    std::string bits;
    size_t starts = 0;
    for (const auto line : llvm::split(output, '\n')) {
      if (line == "START") {
        ++starts;
      } else if (line.starts_with("OUTPUT\tRESULT\t")) {
        bits += line.back();
      } else if (line == "END\t0") {
        recorded.push_back(std::move(bits));
        bits.clear();
      }
    }
    EXPECT_EQ(starts, 2U);
    EXPECT_EQ(recorded, std::vector<std::string>(2, "1010"));
    std::string again(size, '\0');
    ASSERT_EQ(
        MQT_DDSIM_QDMI_device_job_get_results(
            job.job, 0, QDMI_JOB_RESULT_CUSTOM1, size, again.data(), nullptr),
        QDMI_SUCCESS);
    EXPECT_EQ(again, output);
  }
}

TEST(QIROutput, PreservesWorkerLifecycleOutput) {
  const qdmi_test::SessionGuard session{};
  const qdmi_test::JobGuard job{session.session};
  const size_t workers = 4;
  constexpr size_t shots = 4;
  ASSERT_EQ(MQT_DDSIM_QDMI_device_job_set_parameter(
                job.job, QDMI_DEVICE_JOB_PARAMETER_CUSTOM3, sizeof(workers),
                &workers),
            QDMI_SUCCESS);
  EXPECT_EQ(MQT_DDSIM_QDMI_device_job_get_results(
                job.job, 0, QDMI_JOB_RESULT_CUSTOM1, 0, nullptr, nullptr),
            QDMI_ERROR_BADSTATE);
  auto program = qdmi_test::getQIRProgram("AdaptiveRecordOutputs.ll");
  program += R"(
@llvm.global_ctors = appending global [1 x { i32, ptr, ptr }]
    [{ i32, ptr, ptr } { i32 65535, ptr @record_setup, ptr null }]
define void @record_setup() {
  call void @__quantum__rt__int_record_output(i64 98, ptr null)
  ret void
}
@llvm.global_dtors = appending global [1 x { i32, ptr, ptr }]
    [{ i32, ptr, ptr } { i32 65535, ptr @record_teardown, ptr null }]
define void @record_teardown() {
  call void @__quantum__rt__int_record_output(i64 99, ptr null)
  ret void
}
)";
  ASSERT_EQ(qdmi_test::setProgram(
                job.job, QDMI_PROGRAM_FORMAT_QIRADAPTIVESTRING, program),
            QDMI_SUCCESS);
  ASSERT_EQ(qdmi_test::setShots(job.job, shots), QDMI_SUCCESS);
  const bool capture = true;
  ASSERT_EQ(MQT_DDSIM_QDMI_device_job_set_parameter(
                job.job, QDMI_DEVICE_JOB_PARAMETER_CUSTOM2, sizeof(capture),
                &capture),
            QDMI_SUCCESS);
  ASSERT_EQ(qdmi_test::submitAndWait(job.job, 0), QDMI_SUCCESS);
  const auto size = qdmi_test::querySize(job.job, QDMI_JOB_RESULT_CUSTOM1);
  ASSERT_GT(size, 1U);
  std::string output(size, '\0');
  EXPECT_EQ(
      MQT_DDSIM_QDMI_device_job_get_results(job.job, 0, QDMI_JOB_RESULT_CUSTOM1,
                                            size - 1, output.data(), nullptr),
      QDMI_ERROR_INVALIDARGUMENT);
  ASSERT_EQ(MQT_DDSIM_QDMI_device_job_get_results(job.job, 0,
                                                  QDMI_JOB_RESULT_CUSTOM1, size,
                                                  output.data(), nullptr),
            QDMI_SUCCESS);
  EXPECT_EQ(output.back(), '\0');
  EXPECT_TRUE(output.starts_with("HEADER\tschema_id\t"));
  EXPECT_LT(output.find("OUTPUT\tINT\t98\n"), output.find("START\n"));
  constexpr std::string_view destructorRecord = "OUTPUT\tINT\t99\n";
  EXPECT_TRUE(output.ends_with(std::string(destructorRecord) + '\0'));
  const auto countRecord = [&](std::string_view record) {
    size_t count = 0;
    for (size_t pos = 0; (pos = output.find(record, pos)) != std::string::npos;
         pos += record.size()) {
      ++count;
    }
    return count;
  };
  EXPECT_EQ(countRecord("START\n"), shots);
  EXPECT_EQ(countRecord("END\t0\n"), shots);
  const auto constructors = countRecord("OUTPUT\tINT\t98\n");
  EXPECT_GT(constructors, 0U);
  EXPECT_EQ(countRecord(destructorRecord), constructors);
  EXPECT_EQ(output.find("HEADER\tschema_id\t", 1), std::string::npos);
}
