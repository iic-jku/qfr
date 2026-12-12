/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "Worker.hpp"

#include "qdmi/common/DeviceConfiguration.hpp"
#include "qdmi/common/Diagnostics.hpp"

#include "WorkerProtocol.hpp"
#include "WorkerTransport.hpp"

#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/Program.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <system_error>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>
#ifdef _WIN32
#include <windows.h>
#else
#include <signal.h> // NOLINT(modernize-deprecated-headers): POSIX kill and SIGKILL.
#include <sys/wait.h>
#endif

namespace qdmi::dd {
namespace {
const char MODULE_ANCHOR = 0;

bool hasExited(const llvm::sys::ProcessInfo& process) {
#ifdef _WIN32
  return llvm::sys::Wait(process, 0, nullptr, nullptr, true).Pid != 0;
#else
  // LLVM 23's timed Wait changes the host's SIGALRM handler, even for polling.
  int status = 0;
  // sys/wait.h owns WNOHANG; the suggested glibc bits header is private.
  // NOLINTNEXTLINE(misc-include-cleaner)
  const auto exited = waitpid(process.Pid, &status, WNOHANG);
  return exited == process.Pid || (exited == -1 && errno == ECHILD);
#endif
}
} // namespace
Worker::~Worker() { terminate(); }
void Worker::shutdown() {
  requestShutdown();
  awaitShutdown(std::chrono::steady_clock::now() + std::chrono::seconds(1));
}
void Worker::requestShutdown() {
  const std::scoped_lock lock(mutex_);
  terminated_ = true;
  if (process_.Pid != 0 && stream_) {
    std::ignore = writeFrame(stream_, {});
    stream_.reset();
  }
}
void Worker::awaitShutdown(
    const std::chrono::steady_clock::time_point deadline) {
  {
    const std::scoped_lock lock(mutex_);
    if (process_.Pid == 0) {
      return;
    }
    do {
      if (hasExited(process_)) {
        process_ = {};
        return;
      }
      if (std::chrono::steady_clock::now() >= deadline) {
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    } while (true);
  }
  terminate();
}
void Worker::terminate() {
  const std::scoped_lock lock(mutex_);
  terminated_ = true;
  if (process_.Pid == 0) {
    return;
  }
#ifdef _WIN32
  TerminateProcess(process_.Process, 1);
#else
  kill(process_.Pid, SIGKILL);
#endif
  llvm::sys::Wait(process_, std::nullopt);
  process_ = {};
}
bool Worker::start() {
  WorkerListener listener;
  if (auto error = listener.open()) {
    qdmi::diagnostics::error("{0}", llvm::toString(std::move(error)));
    return false;
  }
  auto modulePath = qdmi::detail::moduleDirectory(&MODULE_ANCHOR);
  if (!modulePath) {
    qdmi::diagnostics::error("{0}", llvm::toString(modulePath.takeError()));
    return false;
  }
  auto executableFile = *modulePath / MQT_DDSIM_EXECUTABLE;
  std::error_code errorCode;
  if (!std::filesystem::exists(executableFile, errorCode)) {
    executableFile = *modulePath / MQT_DDSIM_EXECUTABLE_RELATIVE;
  }
  const auto executablePath = executableFile.u8string();
  const std::string executable(executablePath.begin(), executablePath.end());
  uint32_t workerPid = 0;
  {
    const std::scoped_lock lock(mutex_);
    if (terminated_) {
      return false;
    }
    std::string error;
    process_ = llvm::sys::ExecuteNoWait(
        executable,
        {executable, "simulate", "--worker-socket", listener.endpoint()},
        std::nullopt, {}, 0, &error);
    if (process_.Pid == 0) {
      qdmi::diagnostics::error("Cannot start DDSIM worker: {0}", error);
      return false;
    }
    workerPid = static_cast<uint32_t>(process_.Pid);
  }
  // Bound startup, while making cancellation responsive before connection.
#ifdef _WIN32
  constexpr auto pollInterval = std::chrono::milliseconds(5);
#else
  constexpr auto pollInterval = std::chrono::milliseconds(50);
#endif
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(30);
  while (std::chrono::steady_clock::now() < deadline) {
    auto connection = listener.accept(pollInterval, workerPid);
    if (!connection) {
      qdmi::diagnostics::error("{0}", llvm::toString(connection.takeError()));
      return false;
    }
    const std::scoped_lock lock(mutex_);
    if (terminated_) {
      return false;
    }
    if (*connection) {
      stream_ = std::move(*connection);
      return true;
    }
    if (hasExited(process_)) {
      process_ = {};
      return false;
    }
  }
  qdmi::diagnostics::error(
      "DDSIM worker did not connect before the startup deadline.");
  return false;
}
bool Worker::execute(const WorkerRequest& request, WorkerResponse& response,
                     llvm::function_ref<size_t(size_t)> reserveWorkers) {
  if (!stream_ && !start()) {
    return false;
  }
  std::string bytes;
  if (writeFrame(stream_, encode(request)) && readFrame(stream_, bytes)) {
    WorkerSlots slots;
    if (decode(bytes, slots)) {
      if (slots.count > request.maxWorkers) {
        return false;
      }
      const auto grant = reserveWorkers(slots.count);
      if (grant == 0 || grant > slots.count ||
          !writeFrame(stream_, encode(WorkerSlots{grant})) ||
          !readFrame(stream_, bytes)) {
        return false;
      }
    }
    if (decode(bytes, request, response)) {
      return true;
    }
  }

  qdmi::diagnostics::error(
      "DDSIM worker exited or returned an invalid response.");
  return false;
}
WorkerPool::~WorkerPool() { shutdown(); }
std::shared_ptr<Worker> WorkerPool::acquire() {
  std::shared_ptr<Worker> worker;
  const std::scoped_lock lock(mutex_);
  if (!accepting_) {
    return {};
  }
  worker = idle_.empty() ? std::make_shared<Worker>() : std::move(idle_.back());
  if (!idle_.empty()) {
    idle_.pop_back();
  }
  active_.push_back(worker);
  return worker;
}
void WorkerPool::release(const std::shared_ptr<Worker>& worker, bool reusable) {
  {
    const std::scoped_lock lock(mutex_);
    const auto it = std::ranges::find(active_, worker);
    if (it == active_.end()) {
      return;
    }
    active_.erase(it);
    if (reusable && accepting_) {
      idle_.push_back(worker);
      return;
    }
  }
  worker->shutdown();
}
void WorkerPool::initialize() {
  const std::scoped_lock lock(mutex_);
  accepting_ = true;
}
void WorkerPool::shutdown() {
  std::vector<std::shared_ptr<Worker>> active;
  std::vector<std::shared_ptr<Worker>> idle;
  {
    const std::scoped_lock lock(mutex_);
    accepting_ = false;
    active.swap(active_);
    idle.swap(idle_);
  }
  for (const auto& worker : active) {
    worker->terminate();
  }
  for (const auto& worker : idle) {
    worker->requestShutdown();
  }
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(1);
  for (const auto& worker : idle) {
    worker->awaitShutdown(deadline);
  }
}
} // namespace qdmi::dd
