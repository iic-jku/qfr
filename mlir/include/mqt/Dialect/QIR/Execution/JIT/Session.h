/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

/// @file Session.hpp
/// QIR JIT session interface.

#pragma once

#include "mqt/Dialect/QIR/Execution/JIT/IRRewriter.h"

#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ExecutionEngine/Orc/LLJIT.h"
#include "llvm/ExecutionEngine/Orc/ThreadSafeModule.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/raw_ostream.h"

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace qir {

class Runtime;

/// One terminal shot's output, with Result digit offsets in recording order.
struct SampledOutput {
  std::string text;
  std::vector<uint64_t> resultOffsets;
};

/// Whether the JIT'd program runs to produce measurement samples or
/// to leave the final quantum state in @ref qir::Runtime for external
/// extraction.
///
/// In @c StateExtraction mode the session stops a Base Profile entry
/// point at its first irreversible operation before JIT-compiling, so the
/// runtime's quantum state remains intact without executing measurements or
/// output recording. Adaptive Profile execution starts fresh, defers
/// measurements, preserves released wires, and rejects measurement-dependent
/// computation, resets and operations on measured wires. Classical control flow
/// and direct helpers are supported; recorded outputs are suppressed.
enum class Execution : uint8_t { Sampling, StateExtraction };

/// In-process JIT executor for QIR programs.
///
/// The session does the following, in order:
/// - Loads an LLVM module from an in-memory buffer,
/// - JIT-compiles it via LLVM's OrcJIT,
/// - wires up the QIR runtime symbols, and
/// - runs the module function marked as its QIR entry point.
/// A session owns a single LLJIT instance and is not meant to be reused across
/// modules; create a new @ref JitSession for each program.
class JitSession {
public:
  /// QIR 2.1 Base and Adaptive Profile entry-point signature.
  using EntryPointFn = int64_t();

  /// Build a session by loading IR from a memory buffer.
  ///
  /// Accepts either textual IR or bitcode. The buffer does not have
  /// to be null-terminated.
  /// @param irBytes Byte view of the IR.
  /// @param bufferName Identifier used in diagnostics.
  /// @param execution Execution mode.
  /// @param randomSeed Optional deterministic runtime seed.
  /// @param output Borrowed stream for constructor, entry-point, and destructor
  /// records. It must outlive the session; null disables output.
  /// @param maxQubits Optional runtime qubit capacity, also enforced for
  /// dynamic allocation. Returns an owned error if parsing, validation, or
  /// initialization fails.
  [[nodiscard]] static llvm::Expected<std::unique_ptr<JitSession>>
  create(llvm::StringRef irBytes, llvm::StringRef bufferName,
         Execution execution = Execution::Sampling,
         std::optional<uint64_t> randomSeed = std::nullopt,
         llvm::raw_ostream* output = &llvm::outs(),
         std::optional<size_t> maxQubits = std::nullopt);

  /// Build a session whose entry point must declare the supplied QIR profile.
  [[nodiscard]] static llvm::Expected<std::unique_ptr<JitSession>>
  create(llvm::StringRef irBytes, llvm::StringRef bufferName,
         Execution execution, std::optional<uint64_t> randomSeed,
         llvm::raw_ostream* output, std::optional<size_t> maxQubits,
         llvm::StringRef expectedProfile);

  /// Tears down the LLJIT and any JIT'd resources owned by the session.
  ~JitSession();

  /// Execute the selected QIR entry point.
  ///
  /// @return The 64-bit QIR exit code.
  llvm::Expected<int64_t> run();

  /// Execute a batch, preserving recorded-result order and returning the first
  /// nonzero exit code.
  ///
  /// Eligible static Base or Adaptive programs execute once with deferred
  /// measurements, then sample that state. Other programs execute per shot.
  /// State-extraction sessions cannot be sampled. The supplied vector is
  /// replaced, including for zero shots. If supplied, stateAvailable is set
  /// only when successful terminal sampling leaves an uncollapsed state. The
  /// caller may then use runtime().takeState() before executing the session
  /// again. Results contain recorded Result and Boolean values; numeric records
  /// appear only in the textual output.
  llvm::Expected<int64_t> sample(size_t shots,
                                 std::vector<std::string>& results,
                                 bool* stateAvailable = nullptr,
                                 bool emitHeader = true);

  /// Execute a batch and emit each shot before the next is generated.
  ///
  /// The view is valid only during the callback. If supplied with output
  /// enabled, terminalOutput receives the template instead of writing per-shot
  /// records. Other output goes to the stream; terminalOutput is reset when no
  /// template is produced.
  llvm::Expected<int64_t>
  sample(size_t shots, llvm::function_ref<void(std::string_view)> emit,
         bool* stateAvailable = nullptr, bool emitHeader = true,
         std::optional<SampledOutput>* terminalOutput = nullptr);

  /// Sample a histogram without textual recording or retained shot strings.
  ///
  /// Terminal programs sample one retained DD, including replayable programs
  /// with dynamic resources and no measurement-dependent computation. Runtime
  /// checks reject deferral across gates on measured wires or reused qubits.
  /// Other eligible deterministic programs split shot populations at
  /// measurements and replay their prefixes for sibling paths. Other programs
  /// execute per shot. Counts use QIR recording order; seeded results are
  /// repeatable within this sampling strategy, not across strategies.
  llvm::Expected<int64_t> sampleCounts(size_t shots,
                                       std::map<std::string, size_t>& counts,
                                       bool* stateAvailable = nullptr);

  /// Whether histogram sampling can group measurement paths.
  [[nodiscard]] bool canSampleBranches() const {
    return branchSampling_ != BranchSampling::PerShot;
  }

  /// Whether DDSIM can group adaptive counts with its existing worker plan.
  [[nodiscard]] bool canGroupWorkerCounts() const {
    return branchSampling_ == BranchSampling::GroupedWithControls;
  }

  /// Emit histograms grouped by measurement path. The reference is valid only
  /// during the callback. Concurrent calls require separate runtimes from
  /// makeWorkerRuntime().
  llvm::Expected<int64_t> sampleBranchesWithRuntime(
      Runtime& runtime, size_t shots,
      llvm::function_ref<void(const std::string&, size_t)> emit);

  /// Whether sampling may share the compiled entry point.
  ///
  /// Eligible modules have no global constructors or destructors, use only
  /// constant globals, and call only the QIR runtime or LLVM intrinsics
  /// outside the module.
  [[nodiscard]] bool canShareCompiledCode() const;

  /// Number of direct quantum instruction calls in the loaded module.
  [[nodiscard]] size_t quantumCallSites() const { return quantumCallSites_; }

  /// Create a seeded runtime for one worker.
  ///
  /// Keep this session alive until all workers finish; each runtime and its
  /// output stream belong to one worker. Returns an error when the module is
  /// not eligible.
  [[nodiscard]] llvm::Expected<std::unique_ptr<Runtime>>
  makeWorkerRuntime(uint64_t seed) const;

  /// Sample with a worker runtime without changing this session's runtime.
  ///
  /// Concurrent calls require separate runtimes from makeWorkerRuntime().
  /// Returns an error when a separate runtime is not eligible.
  llvm::Expected<int64_t> sampleWithRuntime(Runtime& runtime, size_t shots,
                                            std::vector<std::string>& results,
                                            bool emitHeader = true,
                                            bool* stateAvailable = nullptr);

  /// Emit each shot with a separate worker runtime.
  /// The view is valid only during the callback.
  llvm::Expected<int64_t>
  sampleWithRuntime(Runtime& runtime, size_t shots,
                    llvm::function_ref<void(std::string_view)> emit,
                    bool emitHeader = true, bool* stateAvailable = nullptr);

  /// Whether sampling can use one retained terminal state.
  [[nodiscard]] bool canSampleTerminal() const;

  [[nodiscard]] Runtime& runtime();

private:
  JitSession(Execution execution, std::optional<uint64_t> randomSeed,
             llvm::raw_ostream* output);
  std::unique_ptr<Runtime> runtime_;
  std::unique_ptr<llvm::orc::LLJIT> jit_;
  EntryPointFn* entryPointFn_ = nullptr;
  std::optional<std::vector<uintptr_t>> samplingOutputs_;
  bool initializesRuntime_ = false;
  bool shareCompiledCode_ = false;
  BranchSampling branchSampling_ = BranchSampling::PerShot;
  size_t quantumCallSites_ = 0;
  Execution execution_;

  llvm::Expected<int64_t> runWithRuntime(Runtime& runtime);
  llvm::Expected<int64_t>
  sampleWithRuntimeImpl(Runtime& runtime, size_t shots,
                        llvm::function_ref<void(std::string&&)> emitOwned,
                        llvm::function_ref<void(std::string_view)> emitBorrowed,
                        bool emitHeader, bool* stateAvailable,
                        std::optional<SampledOutput>* terminalOutput);

  /// Initializes the native target, asm printer and asm parser.
  ///
  /// Safe to call multiple times; the work runs only on the first call.
  static void initNativeTargets();

  /// Parses LLVM IR (textual or bitcode) from @p irBytes.
  ///
  /// Uses the session's own thread-safe context. @p bufferName is used in
  /// diagnostics.
  static llvm::Expected<llvm::orc::ThreadSafeModule>
  loadModuleFromMemory(llvm::StringRef irBytes, llvm::StringRef bufferName);

  /// Prepares the session to run the program.
  ///
  /// - Validates the loaded module.
  /// - Optionally truncates the entry point at its first irreversible operation
  ///   (for @c Execution::StateExtraction).
  /// - Builds the @c LLJIT instance
  /// - Registers QIR runtime symbols
  /// - Resolves the selected QIR entry point.
  ///
  /// Returns an owned error if validation or JIT initialization fails.
  llvm::Error initialize(llvm::orc::ThreadSafeModule loadedModule,
                         Execution execution, llvm::StringRef expectedProfile);

  /// Tears down the @c LLJIT.
  void deinitialize() const;
};

} // namespace qir
