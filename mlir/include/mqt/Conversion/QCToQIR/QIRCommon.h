/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#pragma once

#include "mqt/Compiler/Target.h"
#include "mqt/Compiler/TargetEnvironment.h"
#include "mqt/Dialect/CBit/IR/CBitOps.h"
#include "mqt/Dialect/QC/IR/QCOps.h"
#include "mqt/Dialect/QIR/Utils/QIRProfile.h"
#include "mqt/Dialect/QIR/Utils/QIRUtils.h"

#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Transforms/DialectConversion.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <variant>

namespace mlir {

class OpPassManager;

/// Register dialects and bufferization interfaces for constant tensor reads.
void registerQIRClassicalTensorDialects(DialectRegistry& registry);

/// Visit CBit register handles forwarded to a select result or control-flow
/// successor.
void visitForwardedCBitRegisters(Operation* op,
                                 function_ref<void(Value, Value)> visit);

/// State object for tracking lowering information during QIR conversion
struct LoweringState {
  std::optional<CompilerTarget> nativeTarget;

  /// Whether the target confirms support for classical result writes.
  ///
  /// Selects register storage before calls and metadata exist.
  bool useWritableResults = false;

  /// Select the advertised name using converted physical qubits and parameters.
  [[nodiscard]] CompilerTarget::OperationMatch
  nativeOperation(StringRef name, ValueRange qubits, ValueRange parameters,
                  size_t numControls = 0) const;

  /// Retain a native QIS name until profile cleanup has finished.
  [[nodiscard]] LogicalResult nameNativeCall(LLVM::CallOp call, StringRef name,
                                             ValueRange qubits) const;

  /// Returned result-register arrays that reject non-measurement stores.
  llvm::SmallSetVector<Value, 4> resultArrays;

  /// CBit accesses whose register is backed by a result array.
  DenseSet<Operation*> returnedCBitAccesses;

  /// Cache static qubit pointers for reuse
  DenseMap<int64_t, Value> staticQubits;

  /// Canonical Base-profile pointers for constant qubit-register elements.
  DenseMap<std::pair<Value, int64_t>, Value> staticRegisterQubits;

  /// Cache qubit register sizes for reuse
  DenseMap<Value, Value> qregSizes;

  /// Classical registers in allocation order for deterministic result IDs.
  llvm::SmallMapVector<Operation*, qir::ClassicalRegister, 2> cregs;

  /// Look up a direct allocation collected before conversion.
  qir::ClassicalRegister& lookupRegister(Operation* allocation) {
    auto* const it = cregs.find(allocation);
    assert(it != cregs.end() && "expected a registered CBit allocation");
    return it->second;
  }

  /// Resource definitions or scalar return indices in output order.
  SmallVector<std::variant<Operation*, int64_t>> returnedOutputs;

  /// Result pointers for returned measurements, resolved during conversion.
  DenseMap<Operation*, qir::OutputRecord> measuredResults;

  /// Number of static results assigned after the reserved register IDs.
  size_t numScalarResults = 0;

  /// Number of static IDs reserved for returned result registers.
  int64_t staticRegisterResults = 0;

  /// Reusable Adaptive measurement result.
  Value scratchResult;

  /// Converted controls associated with their specific body unitary.
  DenseMap<Operation*, SmallVector<Value>> controlledGates;

  /// Block information
  Block* entryBlock{};
  Block* measurementsBlock{};
  Block* outputBlock{};
};

/// Check a target payload matching the requested QIR profile before lowering.
///
/// Return no payload when the module has no matching QIR target. Otherwise,
/// return a copy with proved counted-loop constraints discharged. Run child
/// passes through the caller to preserve instrumentation and reproducers.
[[nodiscard]] FailureOr<std::optional<PayloadSpecification>>
prepareQIRTarget(ModuleOp moduleOp, QIRProfile profile, LoweringState& state,
                 function_ref<LogicalResult(OpPassManager&)> runPipeline,
                 const TargetEnvironment* environment);

/// Attach QIR metadata and validate emitted requirements for a matching target.
[[nodiscard]] LogicalResult
finalizeQIRMetadata(ModuleOp moduleOp, QIRProfile profile,
                    const std::optional<PayloadSpecification>& payload,
                    function_ref<LogicalResult(OpPassManager&)> runPipeline);

/// Lower remaining classical dialects and reconcile casts for either profile.
[[nodiscard]] LogicalResult
finalizeQIRConversion(ModuleOp moduleOp, ConversionTarget& target,
                      LLVMTypeConverter& typeConverter);

struct QCToQIRTypeConverter final : LLVMTypeConverter {
  explicit QCToQIRTypeConverter(MLIRContext* ctx);
};

/// Base class for conversion patterns that need access to lowering state
///
/// Extends OpConversionPattern to provide access to a shared LoweringState
/// object, which tracks qubit/result counts and caches values across multiple
/// pattern applications.
///
/// @tparam OpType The operation type to convert
template <typename OpType>
class StatefulOpConversionPattern : public OpConversionPattern<OpType> {
public:
  StatefulOpConversionPattern(TypeConverter& tc, MLIRContext* ctx,
                              LoweringState* state)
      : OpConversionPattern<OpType>(tc, ctx), state_(state) {}

  [[nodiscard]] LoweringState& getState() const { return *state_; }

private:
  LoweringState* state_;
};

//===----------------------------------------------------------------------===//
// Pattern population
//===----------------------------------------------------------------------===//

/// Adds QIR initialization call to the entry block
///
/// This QIR runtime function initializes the quantum execution environment.
///
/// @param main The main LLVM function
/// @param ctx The MLIR context
/// @param state The lowering state
void addInitialize(LLVM::LLVMFuncOp& main, MLIRContext* ctx,
                   LoweringState& state);

/// Populates common conversion patterns for QC-to-QIR lowering.
///
/// Centralizes pattern registration so adding a new QC gate typically only
/// requires adding a new `ConvertQCUnitaryOpQIR<...>` specialization.
void populateQCToQIRPatterns(RewritePatternSet& patterns,
                             QCToQIRTypeConverter& typeConverter,
                             MLIRContext* ctx, LoweringState& state);

/// Record entry-function outputs in return order, independently of ownership.
///
/// Measurement registers use result-array recording; computed registers use
/// an array record followed by Boolean records. Scalar results and repeated
/// references retain their positions in the output stream.
void addOutputRecording(LLVM::LLVMFuncOp& main, MLIRContext* ctx,
                        LoweringState& state);

/// Marks a `cbit.store` that the measurement of its value writes directly.
///
/// The store remains in the IR until the measurement is lowered, so structural
/// conversions keep its register and index operands up to date.
inline constexpr auto QIR_FUSED_STORE_ATTR = "qir.fused_store";

/// Return the stores fused into a measurement; all share one destination.
[[nodiscard]] SmallVector<cbit::StoreOp> getFusedStores(qc::MeasureOp measure);

/// Prepares classical result registers before func-to-LLVM conversion.
///
/// Requires a single entry-function return. On failure, discard \p state.
///
/// For measurement-only returned registers, the store and measurement must
/// share a block. The index must be available at measurement or become
/// available by moving pure, speculatable operations without regions from that
/// block before it. Marks fused stores with `QIR_FUSED_STORE_ATTR` so QIR
/// measurements write directly to their destinations. Intervening operations
/// must be effect-free, affect only quantum resources, or store to a provably
/// distinct constant index of the same register.
///
/// With \p allowComputedOutputs, returned registers use Boolean storage when
/// they contain computed bits or fusion cannot preserve their stores and
/// returned measurement snapshots. Otherwise these cases fail.
/// With writable results enabled in \p state, these stores retain Result
/// arrays and write Boolean values into their slots instead.
/// Boolean scalar outputs remain function results until output recording.
/// Local CBit stores retain ordinary semantics.
///
/// Call while `func::ReturnOp`, `qc::MeasureOp`, and `cbit::StoreOp` remain in
/// the IR.
[[nodiscard]] LogicalResult
prepareClassicalResults(Operation* moduleOp, LoweringState& state,
                        bool allowComputedOutputs = false);

/// Returns a result pointer for a measurement that does not write into a
/// returned classical bit register
Value getResultPtr(LoweringState& state, Operation* op,
                   ConversionPatternRewriter& rewriter);

} // namespace mlir
