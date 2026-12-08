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

#include "mqt/Dialect/MQT/Utils/Parameters.h"
#include "mqt/Dialect/QIR/Utils/QIRProfile.h"
#include "mqt/Dialect/QIR/Utils/QIRUtils.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Types.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SmallVector.h"

#include <cstddef>
#include <cstdint>
#include <variant>

namespace mlir {
// Forward declarations
class Block;
class MLIRContext;
class ModuleOp;
class Operation;
class ValueRange;

namespace qir {

/// Build QIR programs using LLVM calls and pointer-valued qubits.
///
/// @par Block layout:
/// The builder creates entry, body, and output blocks. Base Profile programs
/// also have a measurements block between body and output. Adaptive programs
/// keep measurements at the current insertion point.
///
/// @par Qubit addressing:
/// In the Adaptive Profile, `allocQubit` and `allocQubitRegister` allocate
/// dynamically and cannot be mixed with `staticQubit`. In the Base Profile,
/// all three methods use static qubit IDs. Mixing static and dynamic
/// addressing terminates with a usage error. Dynamic qubits must be allocated
/// in the initial entry or body block, before building control flow; allocation
/// elsewhere terminates with a usage error.
///
/// @par Ownership:
/// The builder owns its unfinished module. Destruction discards it, moving
/// transfers it to the destination builder, and `finalize` transfers it to the
/// caller. A moved-from or finalized builder must not be used again.
///
/// @par Example Usage:
/// ```c++
/// QIRProgramBuilder builder(context);
/// builder.initialize();
///
/// auto q0 = builder.staticQubit(0);
/// auto q1 = builder.staticQubit(1);
///
/// // Operations use QIR function calls
/// builder.h(q0).cx(q0, q1);
///
/// // Measure with register info for proper output recording
/// auto c = builder.allocClassicalBitRegister(2);
/// builder.measure(q0, c, 0);
/// builder.measure(q1, c, 1);
///
/// auto module = builder.finalize();
/// ```
class QIRProgramBuilder final : public ImplicitLocOpBuilder {
public:
  using Profile = QIRProfile;

  /// Construct a new QIRProgramBuilder
  ///
  /// Loads the LLVM dialect in the supplied context.
  ///
  /// @param context The MLIR context to use for building operations
  explicit QIRProgramBuilder(MLIRContext* context);
  QIRProgramBuilder(const QIRProgramBuilder&) = delete;
  QIRProgramBuilder& operator=(const QIRProgramBuilder&) = delete;
  QIRProgramBuilder(QIRProgramBuilder&&) = default;

  //===--------------------------------------------------------------------===//
  // Initialization
  //===--------------------------------------------------------------------===//

  /// Initialize the builder and prepare for program construction
  ///
  /// Creates an i64-returning entry point and calls
  /// `__quantum__rt__initialize`. Must be called before adding operations.
  void initialize();

  /// Initialize the entry point with an explicit return type.
  /// Finalizing an executable QIR program requires i64.
  void initialize(Type returnType);

  //===--------------------------------------------------------------------===//
  // Constants
  //===--------------------------------------------------------------------===//

  /// Create an LLVM i64 constant.
  Value intConstant(int64_t value);

  /// Create an LLVM f64 constant.
  Value doubleConstant(double value);

  //===--------------------------------------------------------------------===//
  // Memory Management
  //===--------------------------------------------------------------------===//

  /// Allocate a dynamic qubit in Adaptive or the next static qubit in Base.
  ///
  /// @return An LLVM pointer representing the qubit
  Value allocQubit();

  /// Get a static qubit by index
  ///
  /// @param index The qubit index (must be non-negative)
  /// @return An LLVM pointer representing the qubit
  ///
  /// @par Example:
  /// ```c++
  /// auto q0 = builder.staticQubit(0);
  /// ```
  /// ```mlir
  /// %c0 = llvm.mlir.constant(0 : i64) : i64
  /// %q0 = llvm.inttoptr %c0 : i64 to !llvm.ptr
  /// ```
  Value staticQubit(int64_t index);

  /// Get a static result by index
  ///
  /// @param index The result index (must be non-negative)
  /// @param record Whether the result should be recorded in the output
  /// @return An LLVM pointer representing the result
  ///
  /// @par Example:
  /// ```c++
  /// auto r0 = builder.staticResult(0);
  /// ```
  /// ```mlir
  /// %c0 = llvm.mlir.constant(0 : i64) : i64
  /// %r0 = llvm.inttoptr %c0 : i64 to !llvm.ptr
  /// ```
  Value staticResult(int64_t index, bool record = true);

  /// Represents a qubit register with its qubits.
  struct QubitRegister {
    /// Backing LLVM array pointer in Adaptive; empty in Base.
    Value value;
    /// The allocated qubit values
    SmallVector<Value> qubits;

    /// Access a specific qubit in the register
    ///
    /// @param index The index of the qubit to access
    /// @return The specified qubit value
    Value operator[](size_t index) const;

    /// Return the backing LLVM array pointer, or an empty value in Base.
    explicit operator Value() const { return value; }
  };

  /// Allocate a qubit register using the selected profile's addressing mode.
  ///
  /// Adaptive allocates a runtime array; Base creates consecutive static IDs.
  ///
  /// @param size Number of qubits (must be positive)
  /// @return The qubit values and, in Adaptive, their backing array pointer
  QubitRegister allocQubitRegister(int64_t size);

  /// Load a qubit from a register in the Adaptive Profile.
  ///
  /// @param reg The qubit register
  /// @param index The index within the register
  /// @return An LLVM pointer to the loaded qubit
  ///
  /// @par Example:
  /// ```c++
  /// auto q = builder.loadQubit(reg, index);
  /// ```
  /// ```mlir
  /// %elementptr = llvm.getelementptr %reg[%index] : (!llvm.ptr, i64) ->
  /// !llvm.ptr, !llvm.ptr
  /// %q = llvm.load %elementptr : !llvm.ptr -> !llvm.ptr
  /// ```
  Value loadQubit(Value reg, Value index);

  /// Allocate a classical bit register
  ///
  /// Adaptive registers contain dynamic result pointers unless `build` enables
  /// static results. Base registers always use static result IDs.
  ///
  /// In Adaptive, the register reserves consecutive slots above all previously
  /// allocated slots. Measure into them with the register overload. An indexed
  /// scalar measurement targeting one of these slots is a usage error.
  ///
  /// @param size Number of bits (must be positive)
  /// @param record Whether the register should be recorded in the output
  /// @return A `ClassicalRegister` structure
  ///
  /// @par Example:
  /// ```c++
  /// auto c = builder.allocClassicalBitRegister(3);
  /// ```
  ClassicalRegister allocClassicalBitRegister(int64_t size, bool record = true);

  /// Load a result pointer from a register in the Adaptive Profile.
  ///
  /// @param reg The classical bit register
  /// @param index The index within the register
  /// @return An LLVM pointer to the loaded classical bit
  ///
  /// @par Example:
  /// ```c++
  /// auto b = builder.loadClassicalBit(reg, index);
  /// ```
  /// ```mlir
  /// %elementptr = llvm.getelementptr %reg[%index] : (!llvm.ptr, i64) ->
  /// !llvm.ptr, !llvm.ptr
  /// %b = llvm.load %elementptr : !llvm.ptr -> !llvm.ptr
  /// ```
  Value loadClassicalBit(const ClassicalRegister& reg,
                         const std::variant<int64_t, Value>& index);

  //===--------------------------------------------------------------------===//
  // Measurement and Reset
  //===--------------------------------------------------------------------===//

  /// Measure a qubit in the Z basis using `__quantum__qis__mz__body`.
  ///
  /// Base uses static result IDs and inserts the call in the measurements
  /// block. Adaptive allocates result slots once in the entry block and
  /// measures at the current insertion point. Finalization releases unrecorded
  /// slots before output and recorded slots after their final use. With
  /// `build`'s `staticResults` option, output calls can directly precede the
  /// return, and explicit `staticResult()` calls are permitted.
  /// Mixing static and dynamic result allocation is a usage error.
  ///
  /// @param qubit The qubit to measure
  /// @param index Non-negative result slot index
  /// @param record Whether to record the result during `finalize()`
  /// @return An LLVM pointer to the measurement result
  Value measure(Value qubit, int64_t index, bool record = true);

  /// Measure a qubit into a classical register
  ///
  /// Performs a Z-basis measurement using `__quantum__qis__mz__body`. The
  /// result is stored in the specified classical register at the given bit
  /// index. The index may be a constant or, in the Adaptive Profile, computed
  /// at runtime. Finalization records registers created with `record=true`.
  ///
  /// @param qubit The qubit to measure
  /// @param reg The classical register descriptor
  /// @param index The index within the classical register
  /// @return An LLVM pointer to the measurement result
  ///
  /// @par Example:
  /// ```c++
  /// auto c = builder.allocClassicalBitRegister(2);
  /// builder.measure(q, c, 0);
  /// ```
  /// ```mlir
  /// %gep = llvm.getelementptr %c[%zero] : (!llvm.ptr, i64) -> !llvm.ptr
  /// %b = llvm.load %gep : !llvm.ptr -> !llvm.ptr
  /// llvm.call @__quantum__qis__mz__body(%q, %b) : (!llvm.ptr, !llvm.ptr) -> ()
  /// ```
  Value measure(Value qubit, const ClassicalRegister& reg,
                const std::variant<int64_t, Value>& index);

  /// Reset a qubit to |0⟩ state
  ///
  /// Uses `__quantum__qis__reset__body`; requires the Adaptive Profile.
  ///
  /// @param qubit The qubit to reset
  /// @return Reference to this builder for method chaining
  ///
  /// @par Example:
  /// ```c++
  /// builder.reset(q);
  /// ```
  /// ```mlir
  /// llvm.call @__quantum__qis__reset__body(%q) : !llvm.ptr -> ()
  /// ```
  QIRProgramBuilder& reset(Value qubit);

  //===--------------------------------------------------------------------===//
  // Unitary Operations
  //===--------------------------------------------------------------------===//

  // Calls with one or two controls use dedicated c*/cc* functions. Calls with
  // three or more controls use the generic __ctl/__ctladj specialization.

  // GPhaseOp

  /// Apply a QIR gphase operation
  ///
  /// @param theta Rotation angle in radians
  /// @return Reference to this builder for method chaining
  ///
  /// @par Example:
  /// ```c++
  /// builder.gphase(theta);
  /// ```
  /// ```mlir
  /// llvm.call @__quantum__qis__gphase__body(%theta) : (f64) -> ()
  /// ```
  QIRProgramBuilder& gphase(const mqt::FloatParameter& theta);

  // OneTargetZeroParameter

#define DECLARE_ONE_TARGET_ZERO_PARAMETER(OP_NAME, QIR_NAME)                   \
  /**                                                                          \
   * @brief Apply a QIR_NAME operation                                         \
   *                                                                           \
   * @param qubit Target qubit                                                 \
   * @return Reference to this builder for method chaining                     \
   *                                                                           \
   * @par Example:                                                             \
   * ```c++                                                                    \
   * builder.OP_NAME(q);                                                       \
   * ```                                                                       \
   * ```mlir                                                                   \
   * llvm.call @__quantum__qis__##QIR_NAME##__body(%q) : !llvm.ptr -> ()       \
   * ```                                                                       \
   */                                                                          \
  QIRProgramBuilder& OP_NAME(Value qubit);                                     \
  /**                                                                          \
   * @brief Apply a controlled QIR_NAME operation                              \
   *                                                                           \
   * @param control Control qubit                                              \
   * @param target Target qubit                                                \
   * @return Reference to this builder for method chaining                     \
   *                                                                           \
   * @par Example:                                                             \
   * ```c++                                                                    \
   * builder.c##OP_NAME(q0, q1);                                               \
   * ```                                                                       \
   * ```mlir                                                                   \
   * llvm.call @__quantum__qis__c##QIR_NAME##__body(%q0, %q1) : (!llvm.ptr,    \
   * !llvm.ptr) -> ()                                                          \
   * ```                                                                       \
   */                                                                          \
  QIRProgramBuilder& c##OP_NAME(Value control, Value target);                  \
  /**                                                                          \
   * @brief Apply a multi-controlled QIR_NAME operation                        \
   *                                                                           \
   * @param controls Control qubits                                            \
   * @param target Target qubit                                                \
   * @return Reference to this builder for method chaining                     \
   *                                                                           \
   * @par Example:                                                             \
   * ```c++                                                                    \
   * builder.mc##OP_NAME({q0, q1}, q2);                                        \
   * ```                                                                       \
   * ```mlir                                                                   \
   * llvm.call @__quantum__qis__cc##QIR_NAME##__body(%q0, %q1, %q2) :          \
   * (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()                                   \
   * ```                                                                       \
   */                                                                          \
  QIRProgramBuilder& mc##OP_NAME(ValueRange controls, Value target);

  DECLARE_ONE_TARGET_ZERO_PARAMETER(id, i)
  DECLARE_ONE_TARGET_ZERO_PARAMETER(x, x)
  DECLARE_ONE_TARGET_ZERO_PARAMETER(y, y)
  DECLARE_ONE_TARGET_ZERO_PARAMETER(z, z)
  DECLARE_ONE_TARGET_ZERO_PARAMETER(h, h)
  DECLARE_ONE_TARGET_ZERO_PARAMETER(s, s)
  DECLARE_ONE_TARGET_ZERO_PARAMETER(t, t)
  DECLARE_ONE_TARGET_ZERO_PARAMETER(sx, sx)

#undef DECLARE_ONE_TARGET_ZERO_PARAMETER

#define DECLARE_ONE_TARGET_ZERO_PARAMETER_ADJOINT(OP_NAME, QIR_NAME)           \
  /**                                                                          \
   * @brief Apply an adjoint QIR_NAME operation                                \
   *                                                                           \
   * @param qubit Target qubit                                                 \
   * @return Reference to this builder for method chaining                     \
   *                                                                           \
   * @par Example:                                                             \
   * ```c++                                                                    \
   * builder.OP_NAME(q);                                                       \
   * ```                                                                       \
   * ```mlir                                                                   \
   * llvm.call @__quantum__qis__##QIR_NAME##__adj(%q) : !llvm.ptr -> ()        \
   * ```                                                                       \
   */                                                                          \
  QIRProgramBuilder& OP_NAME(Value qubit);                                     \
  /**                                                                          \
   * @brief Apply an adjoint controlled QIR_NAME operation                     \
   *                                                                           \
   * @param control Control qubit                                              \
   * @param target Target qubit                                                \
   * @return Reference to this builder for method chaining                     \
   *                                                                           \
   * @par Example:                                                             \
   * ```c++                                                                    \
   * builder.c##OP_NAME(q0, q1);                                               \
   * ```                                                                       \
   * ```mlir                                                                   \
   * llvm.call @__quantum__qis__c##QIR_NAME##__adj(%q0, %q1) : (!llvm.ptr,     \
   * !llvm.ptr) -> ()                                                          \
   * ```                                                                       \
   */                                                                          \
  QIRProgramBuilder& c##OP_NAME(Value control, Value target);                  \
  /**                                                                          \
   * @brief Apply an adjoint multi-controlled QIR_NAME operation               \
   *                                                                           \
   * @param controls Control qubits                                            \
   * @param target Target qubit                                                \
   * @return Reference to this builder for method chaining                     \
   *                                                                           \
   * @par Example:                                                             \
   * ```c++                                                                    \
   * builder.mc##OP_NAME({q0, q1}, q2);                                        \
   * ```                                                                       \
   * ```mlir                                                                   \
   * llvm.call @__quantum__qis__cc##QIR_NAME##__adj(%q0, %q1, %q2) :           \
   * (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()                                   \
   * ```                                                                       \
   */                                                                          \
  QIRProgramBuilder& mc##OP_NAME(ValueRange controls, Value target);

  DECLARE_ONE_TARGET_ZERO_PARAMETER_ADJOINT(sdg, s)
  DECLARE_ONE_TARGET_ZERO_PARAMETER_ADJOINT(tdg, t)
  DECLARE_ONE_TARGET_ZERO_PARAMETER_ADJOINT(sxdg, sx)

#undef DECLARE_ONE_TARGET_ZERO_PARAMETER_ADJOINT

  // OneTargetOneParameter

#define DECLARE_ONE_TARGET_ONE_PARAMETER(OP_NAME, QIR_NAME, PARAM)             \
  /**                                                                          \
   * @brief Apply a QIR_NAME operation                                         \
   *                                                                           \
   * @param PARAM Rotation angle in radians                                    \
   * @param qubit Target qubit                                                 \
   * @return Reference to this builder for method chaining                     \
   *                                                                           \
   * @par Example:                                                             \
   * ```c++                                                                    \
   * builder.OP_NAME(PARAM, q);                                                \
   * ```                                                                       \
   * ```mlir                                                                   \
   * llvm.call @__quantum__qis__##QIR_NAME##__body(%PARAM, %q) : (f64,         \
   * !llvm.ptr) -> ()                                                          \
   * ```                                                                       \
   */                                                                          \
  QIRProgramBuilder& OP_NAME(const mqt::FloatParameter&(PARAM), Value qubit);  \
  /**                                                                          \
   * @brief Apply a controlled QIR_NAME operation                              \
   *                                                                           \
   * @param PARAM Rotation angle in radians                                    \
   * @param control Control qubit                                              \
   * @param target Target qubit                                                \
   * @return Reference to this builder for method chaining                     \
   *                                                                           \
   * @par Example:                                                             \
   * ```c++                                                                    \
   * builder.c##OP_NAME(PARAM, q0, q1);                                        \
   * ```                                                                       \
   * ```mlir                                                                   \
   * llvm.call @__quantum__qis__c##QIR_NAME##__body(%PARAM, %q0, %q1) :        \
   * (f64, !llvm.ptr, !llvm.ptr) -> ()                                         \
   * ```                                                                       \
   */                                                                          \
  QIRProgramBuilder& c##OP_NAME(const mqt::FloatParameter&(PARAM),             \
                                Value control, Value target);                  \
  /**                                                                          \
   * @brief Apply a multi-controlled QIR_NAME operation                        \
   *                                                                           \
   * @param PARAM Rotation angle in radians                                    \
   * @param controls Control qubits                                            \
   * @param target Target qubit                                                \
   * @return Reference to this builder for method chaining                     \
   *                                                                           \
   * @par Example:                                                             \
   * ```c++                                                                    \
   * builder.mc##OP_NAME(PARAM, {q0, q1}, q2);                                 \
   * ```                                                                       \
   * ```mlir                                                                   \
   * llvm.call @__quantum__qis__cc##QIR_NAME##__body(%PARAM, %q0, %q1, %q2) :  \
   * (f64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()                              \
   * ```                                                                       \
   */                                                                          \
  QIRProgramBuilder& mc##OP_NAME(const mqt::FloatParameter&(PARAM),            \
                                 ValueRange controls, Value target);

  DECLARE_ONE_TARGET_ONE_PARAMETER(rx, rx, theta)
  DECLARE_ONE_TARGET_ONE_PARAMETER(ry, ry, theta)
  DECLARE_ONE_TARGET_ONE_PARAMETER(rz, rz, theta)
  DECLARE_ONE_TARGET_ONE_PARAMETER(p, p, theta)

#undef DECLARE_ONE_TARGET_ONE_PARAMETER

  // OneTargetTwoParameter

#define DECLARE_ONE_TARGET_TWO_PARAMETER(OP_NAME, QIR_NAME, PARAM1, PARAM2)    \
  /**                                                                          \
   * @brief Apply a QIR_NAME operation                                         \
   *                                                                           \
   * @param PARAM1 Rotation angle in radians                                   \
   * @param PARAM2 Rotation angle in radians                                   \
   * @param qubit Target qubit                                                 \
   * @return Reference to this builder for method chaining                     \
   *                                                                           \
   * @par Example:                                                             \
   * ```c++                                                                    \
   * builder.OP_NAME(PARAM1, PARAM2, q);                                       \
   * ```                                                                       \
   * ```mlir                                                                   \
   * llvm.call @__quantum__qis__##QIR_NAME##__body(%PARAM1, %PARAM2, %q) :     \
   * (f64, f64, !llvm.ptr) -> ()                                               \
   * ```                                                                       \
   */                                                                          \
  QIRProgramBuilder& OP_NAME(const mqt::FloatParameter&(PARAM1),               \
                             const mqt::FloatParameter&(PARAM2), Value qubit); \
  /**                                                                          \
   * @brief Apply a controlled QIR_NAME operation                              \
   *                                                                           \
   * @param PARAM1 Rotation angle in radians                                   \
   * @param PARAM2 Rotation angle in radians                                   \
   * @param control Control qubit                                              \
   * @param target Target qubit                                                \
   * @return Reference to this builder for method chaining                     \
   *                                                                           \
   * @par Example:                                                             \
   * ```c++                                                                    \
   * builder.c##OP_NAME(PARAM1, PARAM2, q0, q1);                               \
   * ```                                                                       \
   * ```mlir                                                                   \
   * llvm.call @__quantum__qis__c##QIR_NAME##__body(%PARAM1, %PARAM2, %q0,     \
   * %q1) : (f64, f64, !llvm.ptr, !llvm.ptr) -> ()                             \
   * ```                                                                       \
   */                                                                          \
  QIRProgramBuilder& c##OP_NAME(const mqt::FloatParameter&(PARAM1),            \
                                const mqt::FloatParameter&(PARAM2),            \
                                Value control, Value target);                  \
  /**                                                                          \
   * @brief Apply a multi-controlled QIR_NAME operation                        \
   *                                                                           \
   * @param PARAM1 Rotation angle in radians                                   \
   * @param PARAM2 Rotation angle in radians                                   \
   * @param controls Control qubits                                            \
   * @param target Target qubit                                                \
   * @return Reference to this builder for method chaining                     \
   *                                                                           \
   * @par Example:                                                             \
   * ```c++                                                                    \
   * builder.mc##OP_NAME(PARAM1, PARAM2, {q0, q1}, q2);                        \
   * ```                                                                       \
   * ```mlir                                                                   \
   * llvm.call @__quantum__qis__cc##QIR_NAME##__body(%PARAM1, %PARAM2, %q0,    \
   * %q1, %q2) : (f64, f64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()             \
   * ```                                                                       \
   */                                                                          \
  QIRProgramBuilder& mc##OP_NAME(const mqt::FloatParameter&(PARAM1),           \
                                 const mqt::FloatParameter&(PARAM2),           \
                                 ValueRange controls, Value target);

  DECLARE_ONE_TARGET_TWO_PARAMETER(r, prx, theta, phi)
  DECLARE_ONE_TARGET_TWO_PARAMETER(u2, u2, phi, lambda)

#undef DECLARE_ONE_TARGET_TWO_PARAMETER

  // OneTargetThreeParameter

#define DECLARE_ONE_TARGET_THREE_PARAMETER(OP_NAME, QIR_NAME, PARAM1, PARAM2,  \
                                           PARAM3)                             \
  /**                                                                          \
   * @brief Apply a QIR_NAME operation                                         \
   *                                                                           \
   * @param PARAM1 Rotation angle in radians                                   \
   * @param PARAM2 Rotation angle in radians                                   \
   * @param PARAM3 Rotation angle in radians                                   \
   * @param qubit Target qubit                                                 \
   * @return Reference to this builder for method chaining                     \
   *                                                                           \
   * @par Example:                                                             \
   * ```c++                                                                    \
   * builder.OP_NAME(PARAM1, PARAM2, PARAM3, q);                               \
   * ```                                                                       \
   * ```mlir                                                                   \
   * llvm.call @__quantum__qis__##QIR_NAME##__body(%PARAM1, %PARAM2, %PARAM3,  \
   * %q) : (f64, f64, f64, !llvm.ptr) -> ()                                    \
   * ```                                                                       \
   */                                                                          \
  QIRProgramBuilder& OP_NAME(const mqt::FloatParameter&(PARAM1),               \
                             const mqt::FloatParameter&(PARAM2),               \
                             const mqt::FloatParameter&(PARAM3), Value qubit); \
  /**                                                                          \
   * @brief Apply a controlled QIR_NAME operation                              \
   *                                                                           \
   * @param PARAM1 Rotation angle in radians                                   \
   * @param PARAM2 Rotation angle in radians                                   \
   * @param PARAM3 Rotation angle in radians                                   \
   * @param control Control qubit                                              \
   * @param target Target qubit                                                \
   * @return Reference to this builder for method chaining                     \
   *                                                                           \
   * @par Example:                                                             \
   * ```c++                                                                    \
   * builder.c##OP_NAME(PARAM1, PARAM2, PARAM3, q0, q1);                       \
   * ```                                                                       \
   * ```mlir                                                                   \
   * llvm.call @__quantum__qis__c##QIR_NAME##__body(%PARAM1, %PARAM2, %PARAM3, \
   * %q0, %q1) : (f64, f64, f64, !llvm.ptr, !llvm.ptr) -> ()                   \
   * ```                                                                       \
   */                                                                          \
  QIRProgramBuilder& c##OP_NAME(                                               \
      const mqt::FloatParameter&(PARAM1), const mqt::FloatParameter&(PARAM2),  \
      const mqt::FloatParameter&(PARAM3), Value control, Value target);        \
  /**                                                                          \
   * @brief Apply a multi-controlled QIR_NAME operation                        \
   *                                                                           \
   * @param PARAM1 Rotation angle in radians                                   \
   * @param PARAM2 Rotation angle in radians                                   \
   * @param PARAM3 Rotation angle in radians                                   \
   * @param controls Control qubits                                            \
   * @param target Target qubit                                                \
   * @return Reference to this builder for method chaining                     \
   *                                                                           \
   * @par Example:                                                             \
   * ```c++                                                                    \
   * builder.mc##OP_NAME(PARAM1, PARAM2, PARAM3, {q0, q1}, q2);                \
   * ```                                                                       \
   * ```mlir                                                                   \
   * llvm.call @__quantum__qis__cc##QIR_NAME##__body(                          \
   * %PARAM1, %PARAM2, %PARAM3, %q0, %q1, %q2) :                               \
   * (f64, f64, f64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()                    \
   * ```                                                                       \
   */                                                                          \
  QIRProgramBuilder& mc##OP_NAME(                                              \
      const mqt::FloatParameter&(PARAM1), const mqt::FloatParameter&(PARAM2),  \
      const mqt::FloatParameter&(PARAM3), ValueRange controls, Value target);

  DECLARE_ONE_TARGET_THREE_PARAMETER(u, u3, theta, phi, lambda)

#undef DECLARE_ONE_TARGET_THREE_PARAMETER

  // TwoTargetZeroParameter

#define DECLARE_TWO_TARGET_ZERO_PARAMETER(OP_NAME, QIR_NAME)                   \
  /**                                                                          \
   * @brief Apply a QIR_NAME operation                                         \
   *                                                                           \
   * @param qubit0 Target qubit                                                \
   * @param qubit1 Target qubit                                                \
   * @return Reference to this builder for method chaining                     \
   *                                                                           \
   * @par Example:                                                             \
   * ```c++                                                                    \
   * builder.OP_NAME(q0, q1);                                                  \
   * ```                                                                       \
   * ```mlir                                                                   \
   * llvm.call @__quantum__qis__##QIR_NAME##__body(%q0, %q1) : (!llvm.ptr,     \
   * !llvm.ptr) -> ()                                                          \
   * ```                                                                       \
   */                                                                          \
  QIRProgramBuilder& OP_NAME(Value qubit0, Value qubit1);                      \
  /**                                                                          \
   * @brief Apply a controlled QIR_NAME operation                              \
   *                                                                           \
   * @param control Control qubit                                              \
   * @param target0 Target qubit                                               \
   * @param target1 Target qubit                                               \
   * @return Reference to this builder for method chaining                     \
   *                                                                           \
   * @par Example:                                                             \
   * ```c++                                                                    \
   * builder.c##OP_NAME(q0, q1);                                               \
   * ```                                                                       \
   * ```mlir                                                                   \
   * llvm.call @__quantum__qis__c##QIR_NAME##__body(%q0, %q1) : (!llvm.ptr,    \
   * !llvm.ptr) -> ()                                                          \
   * ```                                                                       \
   */                                                                          \
  QIRProgramBuilder& c##OP_NAME(Value control, Value target0, Value target1);  \
  /**                                                                          \
   * @brief Apply a multi-controlled QIR_NAME operation                        \
   *                                                                           \
   * @param controls Control qubits                                            \
   * @param target0 Target qubit                                               \
   * @param target1 Target qubit                                               \
   * @return Reference to this builder for method chaining                     \
   *                                                                           \
   * @par Example:                                                             \
   * ```c++                                                                    \
   * builder.mc##OP_NAME({q0, q1}, q2);                                        \
   * ```                                                                       \
   * ```mlir                                                                   \
   * llvm.call @__quantum__qis__cc##QIR_NAME##__body(%q0, %q1, %q2) :          \
   * (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()                                   \
   * ```                                                                       \
   */                                                                          \
  QIRProgramBuilder& mc##OP_NAME(ValueRange controls, Value target0,           \
                                 Value target1);

  DECLARE_TWO_TARGET_ZERO_PARAMETER(swap, swap)
  DECLARE_TWO_TARGET_ZERO_PARAMETER(iswap, iswap)
  DECLARE_TWO_TARGET_ZERO_PARAMETER(dcx, dcx)
  DECLARE_TWO_TARGET_ZERO_PARAMETER(ecr, ecr)

#undef DECLARE_TWO_TARGET_ZERO_PARAMETER

  // TwoTargetOneParameter

#define DECLARE_TWO_TARGET_ONE_PARAMETER(OP_NAME, QIR_NAME, PARAM)             \
  /**                                                                          \
   * @brief Apply a QIR_NAME operation                                         \
   *                                                                           \
   * @param PARAM Rotation angle in radians                                    \
   * @param qubit0 Target qubit                                                \
   * @param qubit1 Target qubit                                                \
   * @return Reference to this builder for method chaining                     \
   *                                                                           \
   * @par Example:                                                             \
   * ```c++                                                                    \
   * builder.OP_NAME(PARAM, q0, q1);                                           \
   * ```                                                                       \
   * ```mlir                                                                   \
   * llvm.call @__quantum__qis__##QIR_NAME##__body(%PARAM, %q0, %q1) :         \
   * (f64, !llvm.ptr, !llvm.ptr) -> ()                                         \
   * ```                                                                       \
   */                                                                          \
  QIRProgramBuilder& OP_NAME(const mqt::FloatParameter&(PARAM), Value qubit0,  \
                             Value qubit1);                                    \
  /**                                                                          \
   * @brief Apply a controlled QIR_NAME operation                              \
   *                                                                           \
   * @param PARAM Rotation angle in radians                                    \
   * @param control Control qubit                                              \
   * @param target0 Target qubit                                               \
   * @param target1 Target qubit                                               \
   * @return Reference to this builder for method chaining                     \
   *                                                                           \
   * @par Example:                                                             \
   * ```c++                                                                    \
   * builder.c##OP_NAME(PARAM, q0, q1, q2);                                    \
   * ```                                                                       \
   * ```mlir                                                                   \
   * llvm.call @__quantum__qis__c##QIR_NAME##__body(%PARAM, %q0, %q1, %q2) :   \
   * (f64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()                              \
   * ```                                                                       \
   */                                                                          \
  QIRProgramBuilder& c##OP_NAME(const mqt::FloatParameter&(PARAM),             \
                                Value control, Value target0, Value target1);  \
  /**                                                                          \
   * @brief Apply a multi-controlled QIR_NAME operation                        \
   *                                                                           \
   * @param PARAM Rotation angle in radians                                    \
   * @param controls Control qubits                                            \
   * @param target0 Target qubit                                               \
   * @param target1 Target qubit                                               \
   * @return Reference to this builder for method chaining                     \
   *                                                                           \
   * @par Example:                                                             \
   * ```c++                                                                    \
   * builder.mc##OP_NAME(PARAM, {q0, q1}, q2, q3);                             \
   * ```                                                                       \
   * ```mlir                                                                   \
   * llvm.call @__quantum__qis__cc##QIR_NAME##__body(%PARAM, %q0, %q1, %q2,    \
   * %q3) : (f64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()            \
   * ```                                                                       \
   */                                                                          \
  QIRProgramBuilder& mc##OP_NAME(const mqt::FloatParameter&(PARAM),            \
                                 ValueRange controls, Value target0,           \
                                 Value target1);

  DECLARE_TWO_TARGET_ONE_PARAMETER(rxx, rxx, theta)
  DECLARE_TWO_TARGET_ONE_PARAMETER(ryy, ryy, theta)
  DECLARE_TWO_TARGET_ONE_PARAMETER(rzx, rzx, theta)
  DECLARE_TWO_TARGET_ONE_PARAMETER(rzz, rzz, theta)

#undef DECLARE_TWO_TARGET_ONE_PARAMETER

  // TwoTargetTwoParameter

#define DECLARE_TWO_TARGET_TWO_PARAMETER(OP_NAME, QIR_NAME, PARAM1, PARAM2)    \
  /**                                                                          \
   * @brief Apply a QIR_NAME operation                                         \
   *                                                                           \
   * @param PARAM1 Rotation angle in radians                                   \
   * @param PARAM2 Rotation angle in radians                                   \
   * @param qubit0 Target qubit                                                \
   * @param qubit1 Target qubit                                                \
   * @return Reference to this builder for method chaining                     \
   *                                                                           \
   * @par Example:                                                             \
   * ```c++                                                                    \
   * builder.OP_NAME(PARAM1, PARAM2, q0, q1);                                  \
   * ```                                                                       \
   * ```mlir                                                                   \
   * llvm.call @__quantum__qis__##QIR_NAME##__body(%PARAM1, %PARAM2, %q0, %q1) \
   * : (f64, f64, !llvm.ptr, !llvm.ptr) -> ()                                  \
   * ```                                                                       \
   */                                                                          \
  QIRProgramBuilder& OP_NAME(const mqt::FloatParameter&(PARAM1),               \
                             const mqt::FloatParameter&(PARAM2), Value qubit0, \
                             Value qubit1);                                    \
  /**                                                                          \
   * @brief Apply a controlled QIR_NAME operation                              \
   *                                                                           \
   * @param PARAM1 Rotation angle in radians                                   \
   * @param PARAM2 Rotation angle in radians                                   \
   * @param control Control qubit                                              \
   * @param target0 Target qubit                                               \
   * @param target1 Target qubit                                               \
   * @return Reference to this builder for method chaining                     \
   *                                                                           \
   * @par Example:                                                             \
   * ```c++                                                                    \
   * builder.c##OP_NAME(PARAM1, PARAM2, q0, q1, q2);                           \
   * ```                                                                       \
   * ```mlir                                                                   \
   * llvm.call @__quantum__qis__c##QIR_NAME##__body(%PARAM1, %PARAM2, %q0,     \
   * %q1, %q2) : (f64, f64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()             \
   * ```                                                                       \
   */                                                                          \
  QIRProgramBuilder& c##OP_NAME(const mqt::FloatParameter&(PARAM1),            \
                                const mqt::FloatParameter&(PARAM2),            \
                                Value control, Value target0, Value target1);  \
  /**                                                                          \
   * @brief Apply a multi-controlled QIR_NAME operation                        \
   *                                                                           \
   * @param PARAM1 Rotation angle in radians                                   \
   * @param PARAM2 Rotation angle in radians                                   \
   * @param controls Control qubits                                            \
   * @param target0 Target qubit                                               \
   * @param target1 Target qubit                                               \
   * @return Reference to this builder for method chaining                     \
   *                                                                           \
   * @par Example:                                                             \
   * ```c++                                                                    \
   * builder.mc##OP_NAME(PARAM1, PARAM2, {q0, q1}, q2, q3);                    \
   * ```                                                                       \
   * ```mlir                                                                   \
   * llvm.call @__quantum__qis__cc##QIR_NAME##__body(%PARAM1, %PARAM2, %q0,    \
   * %q1, %q2, %q3) : (f64, f64, !llvm.ptr, !llvm.ptr, !llvm.ptr,              \
   * !llvm.ptr) -> ()                                                          \
   * ```                                                                       \
   */                                                                          \
  QIRProgramBuilder& mc##OP_NAME(                                              \
      const mqt::FloatParameter&(PARAM1), const mqt::FloatParameter&(PARAM2),  \
      ValueRange controls, Value target0, Value target1);

  DECLARE_TWO_TARGET_TWO_PARAMETER(xx_plus_yy, xx_plus_yy, theta, beta)
  DECLARE_TWO_TARGET_TWO_PARAMETER(xx_minus_yy, xx_minus_yy, theta, beta)

#undef DECLARE_TWO_TARGET_TWO_PARAMETER

  // ThreeTargetZeroParameter

#define DECLARE_THREE_TARGET_ZERO_PARAMETER(OP_NAME, QIR_NAME)                 \
  /**                                                                          \
   * @brief Apply a QIR_NAME operation                                         \
   *                                                                           \
   * @param qubit0 Target qubit                                                \
   * @param qubit1 Target qubit                                                \
   * @param qubit2 Target qubit                                                \
   * @return Reference to this builder for method chaining                     \
   *                                                                           \
   * @par Example:                                                             \
   * ```c++                                                                    \
   * builder.OP_NAME(q0, q1, q2);                                              \
   * ```                                                                       \
   * ```mlir                                                                   \
   * llvm.call @__quantum__qis__##QIR_NAME##__body(%q0, %q1, %q2) :            \
   * (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()                                   \
   * ```                                                                       \
   */                                                                          \
  QIRProgramBuilder& OP_NAME(Value qubit0, Value qubit1, Value qubit2);        \
  /**                                                                          \
   * @brief Apply a controlled QIR_NAME operation                              \
   *                                                                           \
   * @param control Control qubit                                              \
   * @param qubit0 Target qubit                                                \
   * @param qubit1 Target qubit                                                \
   * @param qubit2 Target qubit                                                \
   * @return Reference to this builder for method chaining                     \
   *                                                                           \
   * @par Example:                                                             \
   * ```c++                                                                    \
   * builder.c##OP_NAME(q0, q1, q2, q3);                                       \
   * ```                                                                       \
   * ```mlir                                                                   \
   * llvm.call @__quantum__qis__c##QIR_NAME##__body(%q0, %q1, %q2, %q3) :      \
   * (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()                        \
   * ```                                                                       \
   */                                                                          \
  QIRProgramBuilder& c##OP_NAME(Value control, Value qubit0, Value qubit1,     \
                                Value qubit2);                                 \
  /**                                                                          \
   * @brief Apply a multi-controlled QIR_NAME operation                        \
   *                                                                           \
   * @param controls Control qubits                                            \
   * @param qubit0 Target qubit                                                \
   * @param qubit1 Target qubit                                                \
   * @param qubit2 Target qubit                                                \
   * @return Reference to this builder for method chaining                     \
   *                                                                           \
   * @par Example:                                                             \
   * ```c++                                                                    \
   * builder.mc##OP_NAME({q0, q1}, q2, q3, q4);                                \
   * ```                                                                       \
   * ```mlir                                                                   \
   * llvm.call @__quantum__qis__cc##QIR_NAME##__body(%q0, %q1, %q2, %q3, %q4)  \
   * :                                                                         \
   * (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()             \
   * ```                                                                       \
   */                                                                          \
  QIRProgramBuilder& mc##OP_NAME(ValueRange controls, Value qubit0,            \
                                 Value qubit1, Value qubit2);

  DECLARE_THREE_TARGET_ZERO_PARAMETER(rccx, rccx)

#undef DECLARE_THREE_TARGET_ZERO_PARAMETER

  //===--------------------------------------------------------------------===//
  // SCF Operations
  //===--------------------------------------------------------------------===//

  /// Construct a for construct in LLVM dialect
  ///
  /// @param lowerbound Lower bound of the loop
  /// @param upperbound Upper bound of the loop
  /// @param step Step size of the loop
  /// @param body Function that builds the body of the for operation
  /// @return Reference to this builder for method chaining
  ///
  /// @par Example:
  /// ```c++
  /// auto reg = builder.allocQubitRegister(3);
  /// builder.scfFor(0, 3, 1, [&](Value iv) {
  ///   builder.h(builder.loadQubit(reg.value, iv));
  /// });
  /// ```
  /// ```mlir
  ///   llvm.br ^condition(%lowerbound : i64)
  /// ^condition(%iv: i64):
  ///   %condition = llvm.icmp "slt" %iv, %upperbound : i64
  ///   llvm.cond_br %condition, ^loop, ^next
  /// ^loop:
  ///   %gep = llvm.getelementptr %alloc[%iv] : (!llvm.ptr, i64) -> !llvm.ptr,
  ///   !llvm.ptr
  ///   %q0 = llvm.load %gep : !llvm.ptr -> !llvm.ptr
  ///   llvm.call @__quantum__qis__h__body(%q0) : (!llvm.ptr) -> ()
  ///   %nextIv = llvm.add %iv, %step : i64
  ///   llvm.br ^condition(%nextIv : i64)
  /// ^next:
  /// ```
  QIRProgramBuilder& scfFor(const std::variant<int64_t, Value>& lowerbound,
                            const std::variant<int64_t, Value>& upperbound,
                            const std::variant<int64_t, Value>& step,
                            const function_ref<void(Value)>& body);

  /// Construct an if construct in LLVM dialect
  ///
  /// @param condition Condition for the if operation
  /// @param thenBody Function that builds the then body of the if construct
  /// @param elseBody Function that builds the else body of the if construct
  /// @return Reference to this builder for method chaining
  ///
  /// @par Example:
  /// ```c++
  /// builder.scfIf(condition, [&] {
  ///   builder.x(q0);
  /// }, [&] {
  ///   builder.z(q0);
  /// });
  /// ```
  /// ```mlir
  ///   %condition = llvm.call @__quantum__rt__read_result(%result) :
  ///   (!llvm.ptr)
  ///   -> i1
  ///   llvm.cond_br %condition, ^then, ^else
  /// ^then:
  ///   llvm.call @__quantum__qis__x__body(%q0) : (!llvm.ptr) -> ()
  ///   llvm.br ^next
  /// ^else:
  ///   llvm.call @__quantum__qis__z__body(%q0) : (!llvm.ptr) -> ()
  ///   llvm.br ^next
  /// ^next:
  /// ```
  QIRProgramBuilder& scfIf(const std::variant<bool, Value>& condition,
                           const function_ref<void()>& thenBody,
                           const function_ref<void()>& elseBody = nullptr);

  /// Construct a while construct in LLVM dialect
  ///
  /// @param beforeBody Function that builds the before body of the while
  /// construct
  /// @param afterBody Function that builds the after body of the while
  /// construct
  /// @return Reference to this builder for method chaining
  ///
  /// @par Example:
  /// ```c++
  /// builder.scfWhile([&] {
  ///   auto res = builder.measure(q0);
  ///   return res;
  /// }, [&] {
  ///   builder.h(q0);
  /// });
  /// ```
  /// ```mlir
  ///   llvm.br ^before
  /// ^before:
  ///   llvm.call @__quantum__qis__mz__body(%q0, %result) : (!llvm.ptr,
  /// !llvm.ptr)
  ///   -> ()
  ///   %condition = llvm.call @__quantum__rt__read_result(%result) :
  ///   (!llvm.ptr)
  ///   -> i1
  ///   llvm.cond_br %condition, ^after, ^next
  /// ^after:
  ///   llvm.call @__quantum__qis__h__body(%q0) : (!llvm.ptr) -> ()
  ///   llvm.br ^bb2
  /// ^next:
  /// ```
  QIRProgramBuilder& scfWhile(const function_ref<Value()>& beforeBody,
                              const function_ref<void()>& afterBody = nullptr);

  //===--------------------------------------------------------------------===//
  // Finalization
  //===--------------------------------------------------------------------===//

  /// Finalize the program and return the constructed module
  ///
  /// Automatically deallocates all remaining allocated qubits and result
  /// pointers, generates output recording in the output block, ensures proper
  /// QIR metadata attributes are set, and transfers ownership of the module to
  /// the caller. The builder should not be used after calling this method.
  ///
  /// @return The constructed module, or empty if verification or QIR metadata
  /// generation fails.
  OwningOpRef<ModuleOp> finalize();

  /// Finalize the program with the given return value and return the
  /// constructed module
  ///
  /// @param returnValue The return value of the main function
  ///
  /// Automatically deallocates all remaining valid qubits and tensors of
  /// qubits, adds a return statement with the given return value, and transfers
  /// ownership of the module to the caller. The builder should not be used
  /// after calling this method.
  ///
  /// QIR entry points must return an i64 exit code.
  ///
  /// @return The constructed module, or empty if verification or QIR metadata
  /// generation fails.
  OwningOpRef<ModuleOp> finalize(Value returnValue);

  /// Convenience method for building quantum programs
  ///
  /// @param context The MLIR context to use for building the program
  /// @param buildFunc A function that takes a reference to a QIRProgramBuilder
  /// and uses it to build the desired quantum program. The builder will be
  /// properly initialized before calling this function, and the resulting
  /// module will be finalized and returned after this function completes.
  /// @param profile The profile to use for the program. Defaults to Adaptive.
  /// @param staticResults Use statically assigned result IDs in Adaptive QIR.
  /// @return The module containing the quantum program built by buildFunc.
  static OwningOpRef<ModuleOp>
  build(MLIRContext* context,
        const function_ref<Value(QIRProgramBuilder&)>& buildFunc,
        Profile profile = Profile::Adaptive, bool staticResults = false);

private:
  enum class AllocationMode : uint8_t { Unset, Static, Dynamic };

  /// Own the unfinished program until finalization transfers it to the caller.
  OwningOpRef<ModuleOp> moduleOp_;

  /// The main function
  Operation* mainFunc{};

  /// Entry block: constants and initialization
  Block* entryBlock{};
  /// Body block: reversible operations (gates)
  Block* bodyBlock{};
  /// Measurements block: measurements, resets, deallocations
  Block* measurementsBlock{};
  /// Output block: output recording calls
  Block* outputBlock{};

  /// Qubit pointers to be deallocated at the end of the program
  SmallVector<Value> qubitPtrs;

  /// Qubit-array pointers to be deallocated at the end of the program
  SmallVector<Value> qubitArrays;

  /// Dynamic scalar result slots in allocation order.
  SmallVector<int64_t> dynamicResultIndices;

  /// Cache static qubit pointers for reuse
  DenseMap<int64_t, Value> staticQubits;

  /// Register storage identities in output order.
  llvm::MapVector<Value, ClassicalRegister> cregs;

  const ClassicalRegister&
  resolveRegister(const ClassicalRegister& reg,
                  const std::variant<int64_t, Value>& index) const;

  /// Indexed scalar results for output recording.
  DenseMap<int64_t, StaticResult> scalarResults;

  /// Helper variable for storing the LLVM pointer type
  Type ptrType;

  /// Helper variable for storing the LLVM void type
  Type voidType;

  /// The number of used qubits.
  size_t numQubits{0};

  /// First result slot above all allocated registers and indexed scalars.
  uint64_t numResults{0};

  /// Helper to create a LLVM CallOp
  ///
  /// @param parameters Operation parameters
  /// @param controls Control qubits
  /// @param targets Target qubits
  /// @param fnName Name of the QIR function to call
  void createCallOp(ArrayRef<mqt::FloatParameter> parameters,
                    ValueRange controls, ValueRange targets, StringRef fnName);

  /// Generate array-based output recording in the output block
  ///
  /// Called by `finalize()` to generate output recording calls for all tracked
  /// measurements.
  void generateOutputRecording();

  /// Track whether static or dynamic qubit allocation is used.
  AllocationMode allocationMode = AllocationMode::Unset;
  AllocationMode resultAllocationMode = AllocationMode::Unset;

  Value getResult(int64_t index, bool record, AllocationMode mode);
  void ensureResultAllocationMode(AllocationMode requestedMode);

  /// Track whether Base or Adaptive Profile is used.
  Profile profile = Profile::Adaptive;
  bool staticResults = false;

  /// Reject use after finalization or moving the program to another builder.
  void checkFinalized() const;

  /// Ensure static and dynamic qubit allocation modes are not mixed.
  void ensureAllocationMode(AllocationMode requestedMode);
};

} // namespace qir
} // namespace mlir
