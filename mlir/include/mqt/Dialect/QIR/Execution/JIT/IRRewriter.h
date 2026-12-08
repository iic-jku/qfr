/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

/// @file IRRewriter.hpp
/// QIR JIT IR-rewriting utilities.

#pragma once

#include "llvm/Support/Error.h"

#include <cstdint>
#include <optional>
#include <vector>

namespace llvm {
class Function;
}

namespace qir {

/// Prepares a QIR entry point for state extraction.
///
/// Truncates @p entryPoint immediately before its first call to a
/// function carrying the QIR @c irreversible attribute, then removes the
/// unreachable measurement and output region. This uses the semantic boundary
/// defined by the QIR Base Profile instead of relying on a fixed list of
/// measurement and output function names.
///
/// Base Profile entry points use this terminal-region transform. Adaptive
/// Profile entry points are validated for runtime measurement deferral instead:
/// direct helpers and classical control flow are supported, but resets,
/// measurement-dependent computation and unknown external effects are rejected.
/// Reads used only by boolean output records are allowed. The runtime must
/// reject operations on measured wires when executing a validated Adaptive
/// entry.
///
/// @param entryPoint QIR entry point to rewrite in place.
/// @return Whether an irreversible boundary was found and truncated.
/// Returns an owned error for an unsupported profile, signature or effects.
/// Base Profile extraction additionally rejects non-terminal irreversible
/// regions, return values computed in that region, and defined helpers.
/// It preserves the entry point's exit code. Neither profile supports indirect
/// calls.
llvm::Expected<bool> prepareForStateExtraction(llvm::Function& entryPoint);

/// Return program qubit IDs in output order for deferred sampling.
///
/// Only an acyclic unconditional Base or Adaptive path with constant gate
/// arguments and scalar result records is supported. Boolean records, unknown
/// calls, result-dependent computation, resets and memory accesses return
/// std::nullopt, leaving ordinary per-shot execution available.
std::optional<std::vector<uintptr_t>>
getStaticSamplingOutputs(const llvm::Function& entryPoint);

/// How an optimized entry point can replay measurement paths.
enum class BranchSampling : uint8_t {
  PerShot,
  Grouped,
  GroupedWithControls,
  TerminalTrial,
};

/// Classify replay after runtime declarations pass the JIT's ABI validation.
///
/// Replay supports classical loops, stack-local memory, constant globals,
/// QIR qubit/result resources and local storage consumed by a controlled gate.
/// Managed controls can use terminal sampling when no control-flow path
/// applies gates or allocates qubits after a measurement or release.
/// Other heap objects, helper calls, pointer-address observations, native
/// effects and module constructors/destructors require per-shot execution.
/// Runtime checks protect deferred measurements and qubit reuse.
BranchSampling classifyBranchSampling(const llvm::Function& entryPoint);

} // namespace qir
