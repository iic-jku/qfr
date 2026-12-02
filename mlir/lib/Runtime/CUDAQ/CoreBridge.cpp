/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "CoreBridge.h"

#include "mqt/Compiler/Programs.h"
#include "mqt/Compiler/QDMIAdapter.h"
#include "qdmi/QDMI.hpp"
#include "qdmi/common/Common.hpp"

#include "CoreBridgeExport.h"
#include "QDMIContext.h"
#include "QDMIReadout.h"

#include "qdmi/constants.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/Support/Error.h"

#include <exception>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

template <class T> static T unwrap(llvm::Expected<T> value) {
  if (!value) {
    throw std::runtime_error(llvm::toString(value.takeError()));
  }
  return std::move(*value);
}

static std::optional<QDMI_Program_Format> selectFormat(llvm::StringRef format) {
  if (format.empty() || format == "auto") {
    return std::nullopt;
  }
  auto selected =
      llvm::StringSwitch<std::optional<QDMI_Program_Format>>(format)
          .Case("qasm2", QDMI_PROGRAM_FORMAT_QASM2)
          .Case("qasm3", QDMI_PROGRAM_FORMAT_QASM3)
          .Case("iqm-json", QDMI_PROGRAM_FORMAT_IQMJSON)
          .Case("qir-base-string", QDMI_PROGRAM_FORMAT_QIRBASESTRING)
          .Case("qir-base-module", QDMI_PROGRAM_FORMAT_QIRBASEMODULE)
          .Case("qir-adaptive-string", QDMI_PROGRAM_FORMAT_QIRADAPTIVESTRING)
          .Case("qir-adaptive-module", QDMI_PROGRAM_FORMAT_QIRADAPTIVEMODULE)
          .Default(std::nullopt);
  if (!selected) {
    throw std::runtime_error("Unsupported QDMI program format: " +
                             format.str());
  }
  return selected;
}

static void collect(const qdmi::Job& job, size_t jobProgram,
                    const mlir::CompiledProgram& program, size_t width,
                    size_t output, size_t shots, void* context,
                    MqtCudaqQdmiReceiver receive) {
  auto result = mqt::runtime::readout(job, width, shots, jobProgram,
                                      program.resultLayout(), true);
  if (result.order.empty() || result.outcomes.size() == 1) {
    const auto kind =
        result.order.empty() ? MqtCudaqQdmiHistogram : MqtCudaqQdmiShot;
    for (const auto& [bits, count] : result.outcomes) {
      receive(context, kind, output, {.data = bits.data(), .size = bits.size()},
              count);
    }
  } else {
    for (size_t first = 0; first < result.order.size();) {
      const auto index = result.order[first];
      size_t end = first + 1;
      while (end < result.order.size() && result.order[end] == index) {
        ++end;
      }
      const auto& bits = result.outcomes[index].first;
      receive(context, MqtCudaqQdmiShot, output,
              {.data = bits.data(), .size = bits.size()}, end - first);
      first = end;
    }
  }
}

static void execute(const MqtCudaqQdmiRequest& request, void* context,
                    MqtCudaqQdmiReceiver receive) {
  const auto selected = selectFormat(request.format);
  auto device = unwrap(qdmi::builtin_driver::openDevice(request.device));
  auto target = unwrap(mlir::targetEnvironmentFromDevice(device, selected));
  const mqt::runtime::Context session(std::move(device), std::move(target));
  llvm::SmallVector<mlir::CompiledProgram, 1> compiled;
  llvm::SmallVector<const mlir::CompiledProgram*, 1> programs;
  const auto count = request.programCount;
  compiled.reserve(count);
  programs.reserve(count);
  // Amortize dialect initialization while bounding the IR retained by MLIR.
  constexpr size_t programsPerContext = 16;
  for (std::shared_ptr<mlir::MLIRContext> compiler;
       const auto& source : std::span(request.programs, count)) {
    if (compiled.size() % programsPerContext == 0) {
      compiler = mlir::createCompilerContext();
    }
    auto quake = unwrap(
        mlir::QCProgram::fromQuakeString({source.data, source.size}, compiler));
    const auto& program =
        compiled.emplace_back(unwrap(mlir::CompiledProgram::compile(
            std::move(quake), session.environment())));
    if (!program.resultWidth()) {
      throw std::runtime_error("CUDA-Q kernels require binary QDMI results.");
    }
    programs.push_back(&program);
  }

  qdmi::JobParameters parameters{.shots = request.shots};
  const std::span settings(request.custom);
  for (size_t i = 0; i < settings.size(); ++i) {
    if (settings[i] != nullptr) {
      parameters.custom[i] = std::string(settings[i]);
    }
  }

  llvm::SmallVector<qdmi::Job, 1> jobs;
  size_t finishedJobs = 0;
  llvm::scope_exit cancelUnfinished([&] {
    for (const auto& job : llvm::ArrayRef(jobs).drop_front(finishedJobs)) {
      try {
        llvm::consumeError(job.cancel());
      } catch (...) { // NOLINT(bugprone-empty-catch)
        // Keep the original execution failure during best-effort rollback.
      }
    }
  });
  if (auto batch = unwrap(session.trySubmit(programs, parameters))) {
    jobs.push_back(std::move(*batch));
  } else {
    constexpr auto declined =
        "Device declined the compiled program before submission";
    if (count == 1) {
      throw std::runtime_error(declined);
    }
    jobs.reserve(count);
    for (const auto* program : programs) {
      auto job = unwrap(session.trySubmit({program}, parameters));
      if (!job) {
        throw std::runtime_error(declined);
      }
      jobs.push_back(std::move(*job));
    }
  }

  const auto programsPerJob = jobs.size() == 1 ? count : 1;
  size_t output = 0;
  for (const auto& job : jobs) {
    if (!unwrap(job.wait())) {
      throw std::runtime_error("QDMI job did not finish.");
    }
    ++finishedJobs;
    if (unwrap(job.check()) != QDMI_JOB_STATUS_DONE) {
      throw std::runtime_error("QDMI job did not complete successfully.");
    }
    for (size_t j = 0; j < programsPerJob; ++j, ++output) {
      const auto& program = compiled[output];
      collect(job, j, program, *program.resultWidth(), output, request.shots,
              context, receive);
    }
  }
}

MQT_CUDAQ_QDMI_EXPORT void
mqtCudaqQdmiExecute(const MqtCudaqQdmiRequest* request, void* context,
                    MqtCudaqQdmiReceiver receive) {
  const auto report = [&](std::string_view message) {
    receive(context, MqtCudaqQdmiError, 0,
            {.data = message.data(), .size = message.size()}, 0);
  };
  try {
    execute(*request, context, receive);
  } catch (const std::exception& error) {
    report(error.what());
  } catch (...) {
    report("Unknown MQT Core execution error.");
  }
}
