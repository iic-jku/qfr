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
 * DDSIM QDMI Device - Error handling and invalid arguments
 */
#include "mqt_ddsim_qdmi/constants.h"
#include "mqt_ddsim_qdmi/device.h"

#include "helpers/circuits.hpp"
#include "helpers/controlled_job.hpp"
#include "helpers/test_utils.hpp"

#include "gtest/gtest.h"

#include "llvm/Support/Threading.h"

#include <cstddef>
#include <string>
#include <string_view>
#include <utility>

namespace {

class ErrorHandling : public ::testing::Test {
protected:
  static auto SetUpTestSuite() -> void { MQT_DDSIM_QDMI_device_initialize(); }
  static auto TearDownTestSuite() -> void { MQT_DDSIM_QDMI_device_finalize(); }
};

TEST_F(ErrorHandling, NullptrArguments) {
  EXPECT_EQ(MQT_DDSIM_QDMI_device_session_alloc(nullptr),
            QDMI_ERROR_INVALIDARGUMENT);
  EXPECT_EQ(MQT_DDSIM_QDMI_device_session_query_device_property(
                nullptr, QDMI_DEVICE_PROPERTY_NAME, 0, nullptr, nullptr),
            QDMI_ERROR_INVALIDARGUMENT);
  EXPECT_EQ(
      MQT_DDSIM_QDMI_device_session_query_site_property(
          nullptr, nullptr, QDMI_SITE_PROPERTY_INDEX, 0, nullptr, nullptr),
      QDMI_ERROR_INVALIDARGUMENT);
  EXPECT_EQ(MQT_DDSIM_QDMI_device_session_query_operation_property(
                nullptr, nullptr, 0, nullptr, 0, nullptr,
                QDMI_OPERATION_PROPERTY_NAME, 0, nullptr, nullptr),
            QDMI_ERROR_INVALIDARGUMENT);
  EXPECT_EQ(MQT_DDSIM_QDMI_device_job_query_property(
                nullptr, QDMI_DEVICE_JOB_PROPERTY_ID, 0, nullptr, nullptr),
            QDMI_ERROR_INVALIDARGUMENT);
  EXPECT_EQ(MQT_DDSIM_QDMI_device_job_set_parameter(
                nullptr, QDMI_DEVICE_JOB_PARAMETER_SHOTSNUM, 0, nullptr),
            QDMI_ERROR_INVALIDARGUMENT);
  EXPECT_EQ(MQT_DDSIM_QDMI_device_session_create_device_job(nullptr, nullptr),
            QDMI_ERROR_INVALIDARGUMENT);
  EXPECT_EQ(MQT_DDSIM_QDMI_device_job_submit(nullptr),
            QDMI_ERROR_INVALIDARGUMENT);
  EXPECT_EQ(MQT_DDSIM_QDMI_device_job_cancel(nullptr),
            QDMI_ERROR_INVALIDARGUMENT);
  EXPECT_EQ(MQT_DDSIM_QDMI_device_job_check(nullptr, nullptr),
            QDMI_ERROR_INVALIDARGUMENT);
  EXPECT_EQ(MQT_DDSIM_QDMI_device_job_wait(nullptr, 0),
            QDMI_ERROR_INVALIDARGUMENT);
  EXPECT_EQ(MQT_DDSIM_QDMI_device_job_get_results(
                nullptr, 0U, QDMI_JOB_RESULT_MAX, 0, nullptr, nullptr),
            QDMI_ERROR_INVALIDARGUMENT);

  const qdmi_test::SessionGuard s{};
  EXPECT_EQ(MQT_DDSIM_QDMI_device_session_create_device_job(s.session, nullptr),
            QDMI_ERROR_INVALIDARGUMENT);

  const qdmi_test::JobGuard j{s.session};
  EXPECT_EQ(MQT_DDSIM_QDMI_device_job_check(j.job, nullptr),
            QDMI_ERROR_INVALIDARGUMENT);
}

} // namespace

TEST_F(ErrorHandling, GetResultsBeforeDone) {
  const qdmi_test::SessionGuard s{};
  const qdmi_test::JobGuard j{s.session};
  EXPECT_EQ(MQT_DDSIM_QDMI_device_job_get_results(
                j.job, 0U, QDMI_JOB_RESULT_HIST_KEYS, 0, nullptr, nullptr),
            QDMI_ERROR_BADSTATE);
  qdmi_test::ControlledJob running{j.job};
  EXPECT_EQ(MQT_DDSIM_QDMI_device_job_get_results(
                j.job, 0U, QDMI_JOB_RESULT_HIST_KEYS, 0, nullptr, nullptr),
            QDMI_ERROR_BADSTATE);
  running.release();
  ASSERT_EQ(MQT_DDSIM_QDMI_device_job_wait(j.job, 0), QDMI_SUCCESS);
}

TEST_F(ErrorHandling, MaxEnums) {
  const qdmi_test::SessionGuard s{};
  const qdmi_test::JobGuard j{s.session};

  MQT_DDSIM_QDMI_Device_Session session = nullptr;
  EXPECT_EQ(MQT_DDSIM_QDMI_device_session_alloc(&session), QDMI_SUCCESS);
  EXPECT_EQ(MQT_DDSIM_QDMI_device_session_set_parameter(
                session, QDMI_DEVICE_SESSION_PARAMETER_MAX, 0, nullptr),
            QDMI_ERROR_INVALIDARGUMENT);
  MQT_DDSIM_QDMI_device_session_free(session);

  EXPECT_EQ(MQT_DDSIM_QDMI_device_session_query_device_property(
                s.session, QDMI_DEVICE_PROPERTY_MAX, 0, nullptr, nullptr),
            QDMI_ERROR_INVALIDARGUMENT);
  EXPECT_EQ(
      MQT_DDSIM_QDMI_device_session_query_site_property(
          s.session, nullptr, QDMI_SITE_PROPERTY_MAX, 0, nullptr, nullptr),
      QDMI_ERROR_INVALIDARGUMENT);
  EXPECT_EQ(MQT_DDSIM_QDMI_device_session_query_operation_property(
                s.session, nullptr, 0, nullptr, 0, nullptr,
                QDMI_OPERATION_PROPERTY_MAX, 0, nullptr, nullptr),
            QDMI_ERROR_INVALIDARGUMENT);

  EXPECT_EQ(MQT_DDSIM_QDMI_device_job_set_parameter(
                j.job, QDMI_DEVICE_JOB_PARAMETER_MAX, 0, nullptr),
            QDMI_ERROR_INVALIDARGUMENT);
  EXPECT_EQ(MQT_DDSIM_QDMI_device_job_query_property(
                j.job, QDMI_DEVICE_JOB_PROPERTY_MAX, 0, nullptr, nullptr),
            QDMI_ERROR_INVALIDARGUMENT);
  EXPECT_EQ(MQT_DDSIM_QDMI_device_job_set_programs(
                j.job, QDMI_PROGRAM_FORMAT_MAX, 1U, nullptr, nullptr),
            QDMI_ERROR_INVALIDARGUMENT);

  ASSERT_EQ(qdmi_test::setProgram(j.job, QDMI_PROGRAM_FORMAT_QASM3,
                                  qdmi_test::QASM3_BELL_SAMPLING),
            QDMI_SUCCESS);
  ASSERT_EQ(qdmi_test::setShots(j.job, 16), QDMI_SUCCESS);
  ASSERT_EQ(qdmi_test::submitAndWait(j.job, 0), QDMI_SUCCESS);
  EXPECT_EQ(MQT_DDSIM_QDMI_device_job_get_results(
                j.job, 0U, QDMI_JOB_RESULT_MAX, 0, nullptr, nullptr),
            QDMI_ERROR_INVALIDARGUMENT);
}

TEST_F(ErrorHandling, CustomEnums) {
  const qdmi_test::SessionGuard s{};
  const qdmi_test::JobGuard j{s.session};

  MQT_DDSIM_QDMI_Device_Session session = nullptr;
  ASSERT_EQ(MQT_DDSIM_QDMI_device_session_alloc(&session), QDMI_SUCCESS);
  for (const auto param : {
           QDMI_DEVICE_SESSION_PARAMETER_CUSTOM1,
           QDMI_DEVICE_SESSION_PARAMETER_CUSTOM2,
           QDMI_DEVICE_SESSION_PARAMETER_CUSTOM3,
           QDMI_DEVICE_SESSION_PARAMETER_CUSTOM4,
           QDMI_DEVICE_SESSION_PARAMETER_CUSTOM5,
       }) {
    EXPECT_EQ(
        MQT_DDSIM_QDMI_device_session_set_parameter(session, param, 0, nullptr),
        param == QDMI_DEVICE_SESSION_PARAMETER_CUSTOM1
            ? QDMI_SUCCESS
            : QDMI_ERROR_NOTSUPPORTED)
        << param;
  }
  MQT_DDSIM_QDMI_device_session_free(session);

  for (const auto prop : {
           QDMI_DEVICE_PROPERTY_CUSTOM1,
           QDMI_DEVICE_PROPERTY_CUSTOM2,
           QDMI_DEVICE_PROPERTY_CUSTOM3,
           QDMI_DEVICE_PROPERTY_CUSTOM4,
           QDMI_DEVICE_PROPERTY_CUSTOM5,
       }) {
    EXPECT_EQ(MQT_DDSIM_QDMI_device_session_query_device_property(
                  s.session, prop, 0, nullptr, nullptr),
              prop == QDMI_DEVICE_PROPERTY_CUSTOM2 ||
                      prop == QDMI_DEVICE_PROPERTY_CUSTOM3
                  ? QDMI_SUCCESS
                  : QDMI_ERROR_NOTSUPPORTED)
        << prop;
  }

  const auto sites = qdmi_test::querySites(s.session);
  ASSERT_FALSE(sites.empty());
  for (const auto prop : {
           QDMI_SITE_PROPERTY_CUSTOM1,
           QDMI_SITE_PROPERTY_CUSTOM2,
           QDMI_SITE_PROPERTY_CUSTOM3,
           QDMI_SITE_PROPERTY_CUSTOM4,
           QDMI_SITE_PROPERTY_CUSTOM5,
       }) {
    EXPECT_EQ(MQT_DDSIM_QDMI_device_session_query_site_property(
                  s.session, sites.front(), prop, 0, nullptr, nullptr),
              QDMI_ERROR_NOTSUPPORTED)
        << prop;
  }

  const auto ops = qdmi_test::queryOperations(s.session);
  ASSERT_FALSE(ops.empty());
  for (const auto prop : {
           QDMI_OPERATION_PROPERTY_CUSTOM1,
           QDMI_OPERATION_PROPERTY_CUSTOM2,
           QDMI_OPERATION_PROPERTY_CUSTOM3,
           QDMI_OPERATION_PROPERTY_CUSTOM4,
           QDMI_OPERATION_PROPERTY_CUSTOM5,
       }) {
    EXPECT_EQ(MQT_DDSIM_QDMI_device_session_query_operation_property(
                  s.session, ops.front(), 0, nullptr, 0, nullptr, prop, 0,
                  nullptr, nullptr),
              QDMI_ERROR_NOTSUPPORTED)
        << prop;
  }

  for (const auto param : {
           QDMI_DEVICE_JOB_PARAMETER_SEED,
           QDMI_DEVICE_JOB_PARAMETER_CUSTOM1,
           QDMI_DEVICE_JOB_PARAMETER_CUSTOM2,
           QDMI_DEVICE_JOB_PARAMETER_CUSTOM3,
           QDMI_DEVICE_JOB_PARAMETER_CUSTOM4,
           QDMI_DEVICE_JOB_PARAMETER_CUSTOM5,
       }) {
    EXPECT_EQ(MQT_DDSIM_QDMI_device_job_set_parameter(j.job, param, 0, nullptr),
              param == QDMI_DEVICE_JOB_PARAMETER_CUSTOM1 ||
                      param == QDMI_DEVICE_JOB_PARAMETER_CUSTOM4 ||
                      param == QDMI_DEVICE_JOB_PARAMETER_CUSTOM5
                  ? QDMI_ERROR_NOTSUPPORTED
                  : QDMI_SUCCESS)
        << param;
  }

  ASSERT_EQ(qdmi_test::setProgram(j.job, QDMI_PROGRAM_FORMAT_QASM3,
                                  qdmi_test::QASM3_BELL_SAMPLING),
            QDMI_SUCCESS);
  ASSERT_EQ(qdmi_test::setShots(j.job, 16), QDMI_SUCCESS);
  ASSERT_EQ(qdmi_test::submitAndWait(j.job, 0), QDMI_SUCCESS);
  for (const auto result : {
           QDMI_JOB_RESULT_CUSTOM1,
           QDMI_JOB_RESULT_CUSTOM2,
           QDMI_JOB_RESULT_CUSTOM3,
           QDMI_JOB_RESULT_CUSTOM4,
           QDMI_JOB_RESULT_CUSTOM5,
       }) {
    EXPECT_EQ(MQT_DDSIM_QDMI_device_job_get_results(j.job, 0U, result, 0,
                                                    nullptr, nullptr),
              QDMI_ERROR_NOTSUPPORTED)
        << result;
  }
}

TEST_F(ErrorHandling, BadState) {
  MQT_DDSIM_QDMI_Device_Session session = nullptr;
  EXPECT_EQ(MQT_DDSIM_QDMI_device_session_alloc(&session), QDMI_SUCCESS);
  EXPECT_EQ(MQT_DDSIM_QDMI_device_session_query_device_property(
                session, QDMI_DEVICE_PROPERTY_NAME, 0, nullptr, nullptr),
            QDMI_ERROR_BADSTATE);
  EXPECT_EQ(
      MQT_DDSIM_QDMI_device_session_query_site_property(
          session, nullptr, QDMI_SITE_PROPERTY_INDEX, 0, nullptr, nullptr),
      QDMI_ERROR_BADSTATE);
  EXPECT_EQ(MQT_DDSIM_QDMI_device_session_query_operation_property(
                session, nullptr, 0, nullptr, 0, nullptr,
                QDMI_OPERATION_PROPERTY_NAME, 0, nullptr, nullptr),
            QDMI_ERROR_BADSTATE);

  MQT_DDSIM_QDMI_Device_Job job = nullptr;
  EXPECT_EQ(MQT_DDSIM_QDMI_device_session_create_device_job(session, &job),
            QDMI_ERROR_BADSTATE);
  MQT_DDSIM_QDMI_device_session_free(session);

  const qdmi_test::SessionGuard s{};
  const qdmi_test::JobGuard j{s.session};
  MQT_DDSIM_QDMI_device_job_cancel(j.job);
  EXPECT_EQ(MQT_DDSIM_QDMI_device_job_set_parameter(
                j.job, QDMI_DEVICE_JOB_PARAMETER_SHOTSNUM, 0, nullptr),
            QDMI_ERROR_BADSTATE);
  EXPECT_EQ(MQT_DDSIM_QDMI_device_job_submit(j.job), QDMI_ERROR_BADSTATE);
}

TEST_F(ErrorHandling, MalformedProgramFailsForBothModes) {
  const qdmi_test::SessionGuard s{};
  const auto adaptive = qdmi_test::getQIRProgram("BellPairAdaptive.ll");
  for (const auto& [format, program] : {
           std::pair<QDMI_Program_Format, std::string_view>{
               QDMI_PROGRAM_FORMAT_QASM3, qdmi_test::QASM3_MALFORMED},
           {QDMI_PROGRAM_FORMAT_QIRBASESTRING, adaptive},
           {QDMI_PROGRAM_FORMAT_QIRADAPTIVEMODULE, adaptive},
       }) {
    SCOPED_TRACE(format);
    for (const size_t shots : {128U, 0U}) {
      const qdmi_test::JobGuard j{s.session};
      ASSERT_EQ(qdmi_test::setProgram(j.job, format, program), QDMI_SUCCESS);
      ASSERT_EQ(qdmi_test::setShots(j.job, shots), QDMI_SUCCESS);
      ASSERT_EQ(qdmi_test::submitAndWait(j.job, 0), QDMI_SUCCESS);
      QDMI_Job_Status status{};
      ASSERT_EQ(MQT_DDSIM_QDMI_device_job_check(j.job, &status), QDMI_SUCCESS);
      EXPECT_EQ(status, QDMI_JOB_STATUS_FAILED) << shots;
    }
  }
}

TEST_F(ErrorHandling, ParallelQIRExitCodeFailsJob) {
  if (llvm::heavyweight_hardware_concurrency().compute_thread_count() < 2) {
    GTEST_SKIP() << "Parallel execution requires two worker slots";
  }
  constexpr std::string_view program = R"qir(
define i64 @main() #0 { ret i64 7 }
attributes #0 = { "entry_point" "qir_profiles"="adaptive_profile" }
)qir";
  const qdmi_test::SessionGuard session{};
  const qdmi_test::JobGuard job{session.session};
  ASSERT_EQ(qdmi_test::setProgram(
                job.job, QDMI_PROGRAM_FORMAT_QIRADAPTIVESTRING, program),
            QDMI_SUCCESS);
  ASSERT_EQ(qdmi_test::setShots(job.job, 4), QDMI_SUCCESS);
  const size_t workers = 2;
  ASSERT_EQ(MQT_DDSIM_QDMI_device_job_set_parameter(
                job.job, QDMI_DEVICE_JOB_PARAMETER_CUSTOM3, sizeof(workers),
                &workers),
            QDMI_SUCCESS);
  const bool capture = true;
  ASSERT_EQ(MQT_DDSIM_QDMI_device_job_set_parameter(
                job.job, QDMI_DEVICE_JOB_PARAMETER_CUSTOM2, sizeof(capture),
                &capture),
            QDMI_SUCCESS);
  ::testing::internal::CaptureStderr();
  const auto result = qdmi_test::submitAndWait(job.job, 0);
  const auto diagnostic = ::testing::internal::GetCapturedStderr();
  ASSERT_EQ(result, QDMI_SUCCESS);
  QDMI_Job_Status status{};
  ASSERT_EQ(MQT_DDSIM_QDMI_device_job_check(job.job, &status), QDMI_SUCCESS);
  EXPECT_EQ(status, QDMI_JOB_STATUS_FAILED);
  EXPECT_NE(diagnostic.find("QIR program returned exit code 7"),
            std::string::npos);
}

TEST_F(ErrorHandling, QASM3PartiallyInitializedOutputFails) {
  constexpr std::string_view program = R"qasm(OPENQASM 3.0;
bit[2] c;
qubit[2] q;
c[0] = measure q[0];
)qasm";
  const qdmi_test::SessionGuard s{};
  const qdmi_test::JobGuard j{s.session};
  ASSERT_EQ(qdmi_test::setProgram(j.job, QDMI_PROGRAM_FORMAT_QASM3, program),
            QDMI_SUCCESS);
  ASSERT_EQ(qdmi_test::setShots(j.job, 1), QDMI_SUCCESS);
  ASSERT_EQ(qdmi_test::submitAndWait(j.job, 0), QDMI_SUCCESS);
  QDMI_Job_Status status{};
  ASSERT_EQ(MQT_DDSIM_QDMI_device_job_check(j.job, &status), QDMI_SUCCESS);
  EXPECT_EQ(status, QDMI_JOB_STATUS_FAILED);
}

TEST_F(ErrorHandling, WorkerCrashesDoNotAffectConcurrentOrLaterJobs) {
  if (llvm::heavyweight_hardware_concurrency().compute_thread_count() < 2) {
    GTEST_SKIP() << "Concurrent crash isolation requires two worker slots";
  }
  const qdmi_test::SessionGuard session{};
  for (const auto& [declaration, call] : {
           std::pair{"declare void @abort()", "call void @abort()"},
           std::pair{"declare void @llvm.trap()", "call void @llvm.trap()"},
           std::pair{"declare void @__quantum__rt__qubit_release(ptr)",
                     "call void @__quantum__rt__qubit_release(ptr null)"},
       }) {
    const qdmi_test::JobGuard valid{session.session};
    qdmi_test::ControlledJob running{valid.job};
    const qdmi_test::JobGuard crash{session.session};
    const auto program = std::string(declaration) +
                         "\ndefine i64 @main() #0 { " + call +
                         " ret i64 0 }\n"
                         "attributes #0 = { \"entry_point\" "
                         "\"qir_profiles\"=\"adaptive_profile\" }\n";
    ASSERT_EQ(qdmi_test::setProgram(
                  crash.job, QDMI_PROGRAM_FORMAT_QIRADAPTIVESTRING, program),
              QDMI_SUCCESS);
    ASSERT_EQ(qdmi_test::submitAndWait(crash.job, 0), QDMI_SUCCESS);
    QDMI_Job_Status status{};
    ASSERT_EQ(MQT_DDSIM_QDMI_device_job_check(crash.job, &status),
              QDMI_SUCCESS);
    EXPECT_EQ(status, QDMI_JOB_STATUS_FAILED);
    for (const auto result : {
             QDMI_JOB_RESULT_SHOTS,
             QDMI_JOB_RESULT_STATEVECTOR_DENSE,
             QDMI_JOB_RESULT_CUSTOM1,
         }) {
      EXPECT_EQ(MQT_DDSIM_QDMI_device_job_get_results(crash.job, 0, result, 0,
                                                      nullptr, nullptr),
                QDMI_ERROR_BADSTATE);
    }
    running.release();
    ASSERT_EQ(MQT_DDSIM_QDMI_device_job_wait(valid.job, 0), QDMI_SUCCESS);
    ASSERT_EQ(MQT_DDSIM_QDMI_device_job_check(valid.job, &status),
              QDMI_SUCCESS);
    EXPECT_EQ(status, QDMI_JOB_STATUS_DONE);
    const qdmi_test::JobGuard later{session.session};
    ASSERT_EQ(qdmi_test::setProgram(later.job, QDMI_PROGRAM_FORMAT_QASM3,
                                    qdmi_test::QASM3_BELL_SAMPLING),
              QDMI_SUCCESS);
    ASSERT_EQ(qdmi_test::submitAndWait(later.job, 0), QDMI_SUCCESS);
    ASSERT_EQ(MQT_DDSIM_QDMI_device_job_check(later.job, &status),
              QDMI_SUCCESS);
    EXPECT_EQ(status, QDMI_JOB_STATUS_DONE);
  }
}

TEST_F(ErrorHandling, ShutdownTerminatesActiveWorkers) {
  const qdmi_test::SessionGuard session{};
  const qdmi_test::JobGuard job{session.session};
  qdmi_test::ControlledJob running{job.job};
  ASSERT_EQ(MQT_DDSIM_QDMI_device_finalize(), QDMI_SUCCESS);
  running.canceled();
  ASSERT_EQ(MQT_DDSIM_QDMI_device_job_wait(job.job, 10), QDMI_SUCCESS);
  QDMI_Job_Status status{};
  ASSERT_EQ(MQT_DDSIM_QDMI_device_job_check(job.job, &status), QDMI_SUCCESS);
  EXPECT_EQ(status, QDMI_JOB_STATUS_FAILED);
  ASSERT_EQ(MQT_DDSIM_QDMI_device_initialize(), QDMI_SUCCESS);
}
