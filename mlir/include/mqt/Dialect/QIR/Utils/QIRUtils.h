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

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <variant>

namespace llvm {
class Module;
} // namespace llvm

namespace mlir {
class ModuleOp;
class OpBuilder;
class Operation;
namespace LLVM {
class AddressOfOp;
class CallOp;
class LLVMFuncOp;
} // namespace LLVM
} // namespace mlir

namespace mlir::qir {

/// Records the selected native QIS name until executable serialization.
inline constexpr auto QIR_NATIVE_NAME_ATTR = "qir.native_name";

/// Marks qubit arguments of opaque QIS declarations for resource counting.
inline constexpr auto QIR_QUBIT_ARG_ATTR = "qir.qubit";

/// Marks stores of qubit pointers into compiler-emitted control arrays/tuples.
inline constexpr auto QIR_QUBIT_STORE_ATTR = "qir.qubit_store";

/// Marks stores of static result pointers into compiler-emitted arrays.
inline constexpr auto QIR_RESULT_STORE_ATTR = "qir.result_store";

/// Remove unreferenced external functions whose name starts with the prefix.
void removeUnusedDeclarations(ModuleOp moduleOp, StringRef prefix = {});

/// Move terminal measurements after checking qubit use in source order.
LogicalResult moveTerminalMeasurements(Block& body, Block& measurements);

/// Verify Base Profile instructions and initialization of recorded results.
LogicalResult verifyBaseInstructions(LLVM::LLVMFuncOp function);

/// Normalize QIR profile module flags after MLIR-to-LLVM translation.
///
/// MLIR translates integer-valued `llvm.module_flags` attributes to i32
/// metadata. QIR requires i1/i2 capability flags, so translation callers
/// must repair those scalar widths.
void normalizeQIRModuleFlags(llvm::Module& moduleOp);

// QIR function names

inline constexpr auto QIR_QUBIT_ARRAY_ALLOC =
    "__quantum__rt__qubit_array_allocate";
inline constexpr auto QIR_QUBIT_ARRAY_RELEASE =
    "__quantum__rt__qubit_array_release";

inline constexpr auto QIR_QUBIT_ALLOC = "__quantum__rt__qubit_allocate";
inline constexpr auto QIR_QUBIT_RELEASE = "__quantum__rt__qubit_release";

inline constexpr auto QIR_RESULT_ARRAY_ALLOC =
    "__quantum__rt__result_array_allocate";
inline constexpr auto QIR_RESULT_ARRAY_RECORD_OUTPUT =
    "__quantum__rt__result_array_record_output";
inline constexpr auto QIR_RESULT_ARRAY_RELEASE =
    "__quantum__rt__result_array_release";

inline constexpr auto QIR_RESULT_ALLOC = "__quantum__rt__result_allocate";
inline constexpr auto QIR_RESULT_RELEASE = "__quantum__rt__result_release";

inline constexpr auto QIR_INITIALIZE = "__quantum__rt__initialize";
inline constexpr auto QIR_MEASURE = "__quantum__qis__mz__body";
inline constexpr auto QIR_READ_RESULT = "__quantum__rt__read_result";
inline constexpr auto QIR_WRITE_RESULT = "__quantum__rt__write_result";
inline constexpr auto QIR_RECORD_OUTPUT = "__quantum__rt__result_record_output";
inline constexpr auto QIR_BOOL_RECORD_OUTPUT =
    "__quantum__rt__bool_record_output";
inline constexpr auto QIR_INT_RECORD_OUTPUT =
    "__quantum__rt__int_record_output";
inline constexpr auto QIR_ARRAY_RECORD_OUTPUT =
    "__quantum__rt__array_record_output";
inline constexpr auto QIR_DOUBLE_RECORD_OUTPUT =
    "__quantum__rt__double_record_output";
inline constexpr auto QIR_RESET = "__quantum__qis__reset__body";

inline constexpr auto QIR_GPHASE = "__quantum__qis__gphase__body";

inline constexpr auto QIR_ARRAY_CREATE = "__quantum__rt__array_create_1d";
inline constexpr auto QIR_ARRAY_ELEMENT =
    "__quantum__rt__array_get_element_ptr_1d";
inline constexpr auto QIR_ARRAY_RELEASE =
    "__quantum__rt__array_update_reference_count";
inline constexpr auto QIR_TUPLE_CREATE = "__quantum__rt__tuple_create";
inline constexpr auto QIR_TUPLE_RELEASE =
    "__quantum__rt__tuple_update_reference_count";

#define MQT_GATE(KEY, NAME, GETTER, TARGETS, PARAMS, SUFFIX, CTL_SUFFIX)       \
  inline constexpr auto QIR_##GETTER = "__quantum__qis__" #NAME "__" #SUFFIX;  \
  inline constexpr auto QIR_C##GETTER =                                        \
      "__quantum__qis__c" #NAME "__" #SUFFIX;                                  \
  inline constexpr auto QIR_CC##GETTER =                                       \
      "__quantum__qis__cc" #NAME "__" #SUFFIX;                                 \
  inline constexpr auto QIR_##GETTER##_CTL =                                   \
      "__quantum__qis__" #NAME "__" #CTL_SUFFIX;
#include "mqt/Conversion/GateTable.def"

inline StringRef selectQISFunctionName(const StringRef body,
                                       const StringRef singleControlled,
                                       const StringRef doubleControlled,
                                       const StringRef genericControlled,
                                       const size_t numControls) {
  switch (numControls) {
  case 0:
    return body;
  case 1:
    return singleControlled;
  case 2:
    return doubleControlled;
  default:
    return genericControlled;
  }
}

#define MQT_GATE(KEY, NAME, GETTER, TARGETS, PARAMS, SUFFIX, CTL_SUFFIX)       \
  inline StringRef getFnName##GETTER(const size_t numControls) {               \
    return selectQISFunctionName(QIR_##GETTER, QIR_C##GETTER, QIR_CC##GETTER,  \
                                 QIR_##GETTER##_CTL, numControls);             \
  }
#include "mqt/Conversion/GateTable.def"

/// Emit a QIS call, materializing generic controlled arguments when
/// required.
///
/// Body, adjoint, and one- or two-control calls pass their arguments directly.
/// Calls with three or more controls use the generic controlled specialization:
/// the first argument is an array of controls and the second is either the
/// single target or a tuple containing parameters followed by targets.
/// Qubit stores carry a role attribute for resource counting after lowering.
LLVM::CallOp emitQISCall(OpBuilder& builder, Operation* anchor, Location loc,
                         ValueRange parameters, ValueRange controls,
                         ValueRange targets, StringRef fnName);

/// Find the main LLVM function
///
/// Searches for the QIR `entry_point` passthrough attribute.
///
/// @param op The module operation to search in
/// @return The main LLVM function, or nullptr unless exactly one exists
LLVM::LLVMFuncOp getMainFunction(Operation* op);

/// Get or create a QIR function declaration
///
/// Searches for an existing function declaration in the symbol table. If not
/// found, creates a new function declaration at the end of the module.
///
/// For QIR functions that are irreversible (measurement and reset), the
/// "irreversible" attribute is added automatically. Result parameters of
/// measurement and write_result are write-only; read_result parameters are
/// read-only.
///
/// @param builder The builder to use for creating operations
/// @param op The operation requesting the function (for context)
/// @param fnName The name of the QIR function
/// @param fnType The LLVM function type signature
/// @return The LLVM function declaration
LLVM::LLVMFuncOp getOrCreateFunctionDeclaration(OpBuilder& builder,
                                                Operation* op, StringRef fnName,
                                                Type fnType);

/// Create a global string constant for result labeling
///
/// Creates a global string constant at the module level and inserts an
/// AddressOfOp at the start of the main function's entry block.
///
/// @param builder The builder to use for creating operations
/// @param op The operation requesting the label (for context/location)
/// @param label The label string (e.g., "r0")
/// @param symbolPrefix The prefix for the symbol name (default:
/// "qir.result_label")
/// @return AddressOf operation for the global constant
LLVM::AddressOfOp
createResultLabel(OpBuilder& builder, Operation* op, StringRef label,
                  StringRef symbolPrefix = "qir.result_label");

/// Create a pointer value from an integer index
///
/// Creates a constant operation with the given index and converts it to a
/// pointer using inttoptr. This is used for static qubit/result references in
/// QIR.
///
/// @param builder The builder to use for creating operations
/// @param loc The location for the operations
/// @param index The integer index
/// @return The pointer value
Value createPointerFromIndex(OpBuilder& builder, Location loc, int64_t index);

/// A classical bit register.
struct ClassicalRegister {
  /// Label of the register (e.g., "c0").
  std::string label;
  /// Whether the register should be recorded in the output.
  bool record = true;
  /// Adaptive Profile: a fixed-size computed register uses i1 storage.
  bool booleanStorage = false;
  /// Number of bits in the register.
  std::variant<int64_t, Value> size = int64_t{0};
  /// Adaptive Profile: first static result ID for a returned register.
  int64_t resultOffset = 0;
  /// Base Profile: Pre-allocated result pointer for each bit.
  SmallVector<Value> results;
  /// Adaptive Profile: The backing array of Result pointers or i1 values.
  Value array;
};

/// An indexed scalar result for output recording; its pointer may be dynamic.
struct StaticResult {
  /// The result pointer.
  Value pointer;
  /// Whether the result should be recorded in the output.
  bool record = false;
};

/// Elements captured in row-major order before QIR output recording.
struct ArrayOutput {
  ArrayRef<int64_t> shape;
  SmallVector<Value, 0> elements;
};

/// One output occurrence, independent of resource ownership.
///
/// Register and array descriptors must outlive emission. Scalars are Result
/// pointers or Boolean values.
struct OutputRecord {
  std::string label;
  std::variant<const ClassicalRegister*, Value, const ArrayOutput*> value;
};

/// Emit outputs in order, preserving repetitions and assigning unique labels.
///
/// Call once with all outputs when finalizing the entry function.
void emitOutputRecording(OpBuilder& builder, Operation* anchor,
                         ArrayRef<OutputRecord> outputs);

/// Helper to resolve a variant of either `int64_t` type or `Value` type
/// to a `Value`
///
/// Helper function to resolve a given variant to a `Value`. Creates an
/// `LLVM::ConstantOp` from the `int64_t` value. If the variant holds a `Value`,
/// return it directly.
[[nodiscard]] inline Value
resolveIntVariant(OpBuilder& builder, Location loc,
                  const std::variant<int64_t, Value>& variant) {
  if (const auto* value = std::get_if<Value>(&variant)) {
    return *value;
  }
  return LLVM::ConstantOp::create(
             builder, loc, builder.getI64Type(),
             builder.getIndexAttr(std::get<int64_t>(variant)))
      .getResult();
}

} // namespace mlir::qir
