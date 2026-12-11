/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "dd/DDDefinitions.hpp"
#include "dd/Export.hpp"
#include "dd/Package.hpp"
#include "dd/ShotStreams.hpp"
#include "mqt/Compiler/Programs.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/QCO/Utils/DDFunctionality.h"
#include "mqt/Dialect/QIR/Execution/JIT/Session.h"
#include "mqt/Dialect/QIR/Execution/Runtime/Runtime.h"
#include "mqt/Dialect/QIR/QIRDefinitions.h"
#include "mqt/Target/OpenQASM/TranslateOpenQASMToQC.h"
#include "qdmi/common/Diagnostics.hpp"

#include "NativeCommands.h"
#include "Operations.hpp"
#include "WorkerProtocol.hpp"
#include "WorkerTransport.hpp"

#include "qdmi/constants.h"

#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/BinaryFormat/Magic.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/LogicalResult.h"
#include "llvm/Support/Signals.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Support/thread.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <utility>

using llvm::raw_string_ostream;
using qdmi::dd::WorkerStream;

namespace {
void appendShot(std::string& packed, std::string_view shot) {
  const auto offset = packed.size();
  packed.append(shot);
  // QDMI spells the highest-index output bit first.
  std::ranges::reverse(packed.begin() + static_cast<ptrdiff_t>(offset),
                       packed.end());
  packed.push_back(',');
}

struct Execution {
  const WorkerStream* stream_;
  std::string_view program_;
  size_t numShots_;
  std::optional<uint32_t> seed_;
  bool captureQIROutput_;
  size_t maxWorkers_;
  bool automaticWorkers_;
  uint16_t maxQubits_;
  std::optional<std::string> qirOutput_;
  std::optional<qdmi::dd::OutputTemplate> outputTemplate_;
  std::string shots_;
  size_t shotCount_ = 0;
  std::map<std::string, size_t> counts_;
  std::unique_ptr<dd::Package> dd_;
  dd::VectorDD stateVecDD_{};
  [[nodiscard]] size_t requestWorkers(size_t desired) const {
    std::string bytes;
    qdmi::dd::WorkerSlots slots;
    if (!qdmi::dd::writeFrame(
            *stream_, qdmi::dd::encode(qdmi::dd::WorkerSlots{desired})) ||
        !qdmi::dd::readFrame(*stream_, bytes) ||
        !qdmi::dd::decode(bytes, slots) || slots.count > desired) {
      qdmi::diagnostics::error("DDSIM worker slot exchange failed");
      return 0;
    }
    return slots.count;
  }
  bool qasmProgram(bool nativeOpenQASM2) {
    auto qcProgram = mlir::QCProgram::fromOpenQASMString(program_);
    if (!qcProgram) {
      qdmi::diagnostics::error("{0}", llvm::toString(qcProgram.takeError()));
      return false;
    }
    if (nativeOpenQASM2 &&
        llvm::failed(mlir::qc::detail::defineNativeOpenQASM2OpaqueGates(
            qcProgram->module(), qdmi::dd::supportsFixedOperation))) {
      return false;
    }
    auto qcoProgram = std::move(*qcProgram).intoQCO();
    if (llvm::failed(qcoProgram)) {
      return false;
    }
    // NOLINTNEXTLINE(misc-const-correctness): MLIR handles remain mutable.
    auto entryPoint = mlir::mqt::getEntryPoint(qcoProgram->module());
    if (entryPoint == nullptr) {
      qdmi::diagnostics::error("QCO program has no entry point");
      return false;
    }
    if (numShots_ != 0) {
      mlir::qco::DDSamplingState retainedState;
      const size_t workers = automaticWorkers_ ? 0 : maxWorkers_;
      auto counts = mlir::qco::sample(
          entryPoint, numShots_, seed_, mlir::qco::DDArgumentBindings{},
          nullptr, &retainedState, {.maxQubits = maxQubits_}, workers,
          [&](size_t desired) {
            const auto limit = std::min(desired, maxWorkers_);
            return limit == 1 ? limit : requestWorkers(limit);
          });
      if (llvm::failed(counts)) {
        return false;
      }
      counts_ = std::move(*counts);
      dd_ = std::move(retainedState.dd);
      stateVecDD_ = retainedState.state;
      return true;
    }
    dd_ = llvm::cantFail(dd::Package::create(0));
    auto state = mlir::qco::simulateStatevector(entryPoint, *dd_,
                                                mlir::qco::DDArgumentBindings{},
                                                {.maxQubits = maxQubits_});
    if (llvm::failed(state)) {
      return false;
    }
    stateVecDD_ = *state;
    return true;
  }
  bool qirProgram(QDMI_Program_Format format) {
    const llvm::StringRef irBytes(program_.data(), program_.size());
    const bool binary = format == QDMI_PROGRAM_FORMAT_QIRBASEMODULE ||
                        format == QDMI_PROGRAM_FORMAT_QIRADAPTIVEMODULE;
    if (binary !=
        (llvm::identify_magic(irBytes) == llvm::file_magic::bitcode)) {
      qdmi::diagnostics::error(
          "QIR encoding does not match the submitted program format");
      return false;
    }
    const auto profile = format == QDMI_PROGRAM_FORMAT_QIRBASEMODULE ||
                                 format == QDMI_PROGRAM_FORMAT_QIRBASESTRING
                             ? ::qir::BASE_PROFILE
                             : ::qir::ADAPTIVE_PROFILE;
    const bool sampling = numShots_ != 0;
    const bool capture = sampling && captureQIROutput_;
    const auto seed = seed_ ? *seed_ : std::random_device{}();
    std::optional<raw_string_ostream> output;
    auto created = ::qir::JitSession::create(
        irBytes, "QDMI job",
        sampling ? ::qir::Execution::Sampling
                 : ::qir::Execution::StateExtraction,
        seed, capture ? &output.emplace(qirOutput_.emplace()) : nullptr,
        maxQubits_, profile);
    if (!created) {
      llvm::errs() << llvm::toString(created.takeError()) << "\n";
      return false;
    }
    auto& jitSession = **created;
    auto& runtime = jitSession.runtime();
    if (capture) {
      // Constructors run before sampling; the schema header still comes first.
      const auto constructorRecords = std::exchange(*qirOutput_, {});
      runtime.outputProgramHeader();
      *output << constructorRecords;
    }
    bool stateAvailable = !sampling;
    const bool large = jitSession.canShareCompiledCode() &&
                       jitSession.quantumCallSites() >= 32;
    const size_t automatic =
        std::clamp(numShots_ / (large ? 32 : 256), size_t{1},
                   large ? size_t{32} : size_t{8});
    size_t workers = 1;
    size_t streamCount = 1;
    const bool groupWorkers = !capture && jitSession.canGroupWorkerCounts();
    if (sampling && !jitSession.canSampleTerminal() &&
        (groupWorkers || capture || !jitSession.canSampleBranches())) {
      workers =
          automaticWorkers_ ? std::min(maxWorkers_, automatic) : maxWorkers_;
      workers = std::min(workers, numShots_);
      streamCount = workers;
      if (workers > 1) {
        workers = requestWorkers(workers);
        if (workers == 0) {
          return false;
        }
      }
    }
    if (!seed_) {
      streamCount = workers;
    }
    if (streamCount == 1) {
      std::optional<::qir::SampledOutput> terminalOutput;
      std::map<std::string, size_t> outcomes;
      const auto emit = [&](std::string_view shot) {
        if (shots_.empty() && jitSession.canSampleTerminal() &&
            numShots_ <= shots_.max_size() / (shot.size() + 1)) {
          shots_.reserve(numShots_ * (shot.size() + 1));
        }
        appendShot(shots_, shot);
      };
      auto rc = [&]() -> llvm::Expected<int64_t> {
        if (!sampling) {
          return jitSession.run();
        }
        if (capture) {
          return jitSession.sample(numShots_, emit, &stateAvailable, false,
                                   &terminalOutput);
        }
        return jitSession.sampleCounts(numShots_, outcomes, &stateAvailable);
      }();
      if (!rc) {
        llvm::errs() << llvm::toString(rc.takeError()) << "\n";
        return false;
      }
      if (*rc != 0) {
        qdmi::diagnostics::error("QIR program returned exit code {0}", *rc);
        return false;
      }
      if (terminalOutput) {
        outputTemplate_.emplace(std::move(terminalOutput->text),
                                std::move(terminalOutput->resultOffsets));
      }
      while (!outcomes.empty()) {
        auto entry = outcomes.extract(outcomes.begin());
        std::ranges::reverse(entry.key());
        counts_.insert(std::move(entry));
      }
    } else {
      const auto streams = ::dd::makeShotStreams(numShots_, streamCount, seed);
      struct StreamResult {
        std::string shots;
        std::string records;
        llvm::StringMap<size_t> counts;
        int64_t code = 0;
      };
      llvm::SmallVector<StreamResult, 8> results(streamCount);
      const bool shareCode = jitSession.canShareCompiledCode();
      const auto run = [&](const size_t i) -> int64_t {
        raw_string_ostream localOutput(results[i].records);
        std::unique_ptr<::qir::JitSession> peer;
        std::unique_ptr<::qir::Runtime> workerRuntime;
        if (i != 0 && shareCode) {
          auto createdRuntime = jitSession.makeWorkerRuntime(streams[i].seed);
          if (!createdRuntime) {
            qdmi::diagnostics::error(
                "DDSIM program failed: {0}",
                llvm::toString(createdRuntime.takeError()));
            return int64_t{1};
          }
          workerRuntime = std::move(*createdRuntime);
        } else if (i != 0) {
          auto createdPeer = ::qir::JitSession::create(
              irBytes, "QDMI job", ::qir::Execution::Sampling, streams[i].seed,
              capture ? &localOutput : nullptr, maxQubits_, profile);
          if (!createdPeer) {
            qdmi::diagnostics::error("DDSIM program failed: {0}",
                                     llvm::toString(createdPeer.takeError()));
            return int64_t{1};
          }
          peer = std::move(*createdPeer);
        }
        ::qir::Runtime* worker = &runtime;
        if (workerRuntime) {
          worker = workerRuntime.get();
        } else if (peer) {
          worker = &peer->runtime();
        }
        if (i != 0) {
          if (capture) {
            worker->setOstream(localOutput);
          } else {
            worker->disableOutput();
          }
        }
        const size_t count = streams[i].shots;
        const auto emit = [&](std::string_view shot, size_t population = 1) {
          if (capture) {
            appendShot(results[i].shots, shot);
          } else {
            results[i].counts[shot] += population;
          }
        };
        auto code = [&] {
          if (groupWorkers) {
            return jitSession.sampleBranchesWithRuntime(*worker, count, emit);
          }
          if (workerRuntime) {
            return jitSession.sampleWithRuntime(*worker, count, emit, false);
          }
          return (i == 0 ? jitSession : *peer)
              .sample(count, emit, nullptr, false);
        }();
        if (!code) {
          qdmi::diagnostics::error("DDSIM program failed: {0}",
                                   llvm::toString(code.takeError()));
          return int64_t{1};
        }
        return *code;
      };
      const auto runWorker = [&](size_t index) {
        for (size_t stream = index; stream < streamCount; stream += workers) {
          results[stream].code = run(stream);
        }
      };
      llvm::SmallVector<llvm::thread, 8> tasks;
      for (size_t i = 1; i < workers; ++i) {
        tasks.emplace_back(runWorker, i);
      }
      runWorker(0);
      for (auto& task : tasks) {
        task.join();
      }
      int64_t firstError = 0;
      for (const auto& result : results) {
        if (firstError == 0 && result.code != 0) {
          firstError = result.code;
        }
      }
      if (firstError != 0) {
        qdmi::diagnostics::error("QIR program returned exit code {0}",
                                 firstError);
        return false;
      }
      size_t packedSize = 0;
      for (const auto& result : results) {
        packedSize += result.shots.size();
      }
      shots_.reserve(packedSize);
      for (const auto& result : results) {
        shots_ += result.shots;
      }
      if (output) {
        for (size_t i = 1; i < streamCount; ++i) {
          *output << results[i].records;
        }
      }
      for (const auto& result : results) {
        for (const auto& outcome : result.counts) {
          const auto shot = outcome.getKey();
          counts_[std::string(shot.rbegin(), shot.rend())] +=
              outcome.getValue();
        }
      }
    }
    shotCount_ = capture ? numShots_ : 0;
    if (stateAvailable) {
      auto state = runtime.takeState();
      if (!state) {
        llvm::errs() << llvm::toString(state.takeError()) << "\n";
        return false;
      }
      dd_ = std::move(state->dd);
      stateVecDD_ = state->edge;
    }
    return true;
  }
};

qdmi::dd::WorkerResponse execute(const qdmi::dd::WorkerRequest& request,
                                 const WorkerStream& stream) {
  qdmi::dd::WorkerResponse response;
  Execution execution{
      .stream_ = &stream,
      .program_ = request.program,
      .numShots_ = static_cast<size_t>(request.shots),
      .seed_ = request.seed,
      .captureQIROutput_ = request.captureOutput,
      .maxWorkers_ = static_cast<size_t>(request.maxWorkers),
      .automaticWorkers_ = request.automaticWorkers,
      .maxQubits_ = request.maxQubits,
  };
  const bool qasm = request.format == QDMI_PROGRAM_FORMAT_QASM2 ||
                    request.format == QDMI_PROGRAM_FORMAT_QASM3;
  response.succeeded =
      qasm ? execution.qasmProgram(request.format == QDMI_PROGRAM_FORMAT_QASM2)
           : execution.qirProgram(
                 static_cast<QDMI_Program_Format>(request.format));
  if (response.succeeded) {
    response.shotCount = execution.shotCount_;
    response.shots = std::move(execution.shots_);
    response.counts = std::move(execution.counts_);
    response.output = std::move(execution.qirOutput_);
    response.outputTemplate = std::move(execution.outputTemplate_);
    if (execution.dd_) {
      const auto root = execution.stateVecDD_;
      response.qubits =
          root.isTerminal() ? 0 : static_cast<uint32_t>(root.p->v) + 1;
      raw_string_ostream bytes(response.state.emplace());
      dd::serialize(root, bytes, true);
    }
  }
  return response;
}
} // namespace

int mqtCoreRunWorker(const char* endpoint) {
  llvm::sys::DisableSystemDialogsOnCrash();
  auto connection = qdmi::dd::connectWorker(endpoint);
  if (!connection) {
    llvm::consumeError(connection.takeError());
    return 1;
  }
  const auto& stream = *connection;
  while (true) {
    std::string bytes;
    if (!qdmi::dd::readFrame(stream, bytes) || bytes.empty()) {
      break;
    }
    qdmi::dd::WorkerRequest request;
    if (!qdmi::dd::decode(bytes, request)) {
      return 1;
    }
    // execute destroys the program's JIT, runtime, and DDs before reuse.
    auto const response = execute(request, stream);
    if (!qdmi::dd::writeFrame(stream, qdmi::dd::encode(response))) {
      return 1;
    }
  }
  return 0;
}
