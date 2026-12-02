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

#include "mqt/Dialect/CBit/IR/CBitAttributes.h"
#include "mqt/Dialect/MQT/Utils/Parameters.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SetVector.h"

#include <cstdint>
#include <string>
#include <variant>

namespace mlir {

// Forward declarations
class MLIRContext;
class ValueRange;

namespace qc {

/// Emit a QC gate body with optional controls and adjoint at `loc`.
/// Open controls are a distinct subset of controls and activate on zero.
/// The body receives the targets from the innermost modifier region.
void emitGateWithModifiers(OpBuilder& builder, Location loc,
                           ValueRange controls, ValueRange targets,
                           ValueRange openControls, bool adjoint,
                           function_ref<void(ValueRange)> body);

/// Builder API for constructing quantum programs in the QC dialect
///
/// The QCProgramBuilder provides a type-safe interface for constructing
/// quantum circuits using reference semantics. Operations modify qubits in
/// place without producing new SSA values, providing a natural mapping to
/// hardware execution models. The builder destroys unfinished IR on
/// destruction; `finalize()` transfers ownership to its caller. Builders are
/// move-only. The borrowed MLIR context must outlive the builder and its IR.
///
/// @par Qubit addressing:
/// A program must use either static device-site references (`staticQubit`) or
/// dynamic allocation
/// (`allocQubit` / `allocQubitRegister`), never both. The builder terminates
/// with a usage error if the modes are mixed.
/// Allocate dynamic qubits in a function's entry block.
/// The builder releases a helper's local qubits when the helper returns.
///
/// @par Example Usage:
/// ```c++
/// QCProgramBuilder builder(context);
/// builder.initialize();
///
/// auto q0 = builder.staticQubit(0);
/// auto q1 = builder.staticQubit(1);
///
/// // Operations modify qubits in place
/// builder.h(q0).cx(q0, q1);
///
/// auto moduleOp = builder.finalize();
/// ```
class QCProgramBuilder final : public ImplicitLocOpBuilder {
public:
  /// Build a reference-semantic loop with early exits, then lift its CFG to
  /// SCF.
  ///
  /// All exit and continuation edges carry the current values of the same
  /// slots.
  class LoopBuilder {
  public:
    LoopBuilder(QCProgramBuilder& builder, ValueRange initialState,
                Value step = {});
    ValueRange arguments();
    void enterBody(Value condition, ValueRange state);
    void branch(bool continuing, ValueRange state);
    FailureOr<SmallVector<Value>> finish();

  private:
    OpBuilder& builder_;
    Location location_;
    scf::ExecuteRegionOp regionOp_;
    Block* header_;
    Block* decision_;
    Block* exit_;
    Value step_;
  };

  /// Construct a new QCProgramBuilder
  ///
  /// @param context The MLIR context to use for building operations
  explicit QCProgramBuilder(MLIRContext* context);

  //===--------------------------------------------------------------------===//
  // Initialization
  //===--------------------------------------------------------------------===//

  /// Initialize the builder with an entry function that returns no values.
  ///
  /// Creates a main function with an `mqt.entry_point` attribute. Finalization
  /// derives its result types from the returned program data. Must be called
  /// before adding operations.
  void initialize();

  //===--------------------------------------------------------------------===//
  // Functions
  //===--------------------------------------------------------------------===//

  /// Create a complete private function and infer its result types.
  ///
  /// Borrowed qubit arguments are updated in place and must not be returned.
  /// Qubits the body allocates and leaves live are released at its end.
  func::FuncOp
  createFunction(StringRef name, TypeRange argumentTypes,
                 function_ref<SmallVector<Value>(ValueRange)> body);

  /// Create a complete private unitary function.
  ///
  /// Its body must satisfy the `mqt.unitary` verifier.
  func::FuncOp createUnitaryFunction(StringRef name, TypeRange argumentTypes,
                                     function_ref<void(ValueRange)> body);

  /// Call a function, using `qc.call` for a unitary function.
  SmallVector<Value> call(func::FuncOp callee, ValueRange operands);

  //===--------------------------------------------------------------------===//
  // Constants
  //===--------------------------------------------------------------------===//

  /// Creates an `i1` constant with the given Boolean value.
  Value boolConstant(bool value);

  /// Creates an `i64` constant with the given integer value.
  Value intConstant(int64_t value);

  /// Creates an `f64` constant with the given floating-point value.
  Value floatConstant(double value);

  /// Creates an `index` constant with the given integer value.
  Value indexConstant(int64_t value);

  //===--------------------------------------------------------------------===//
  // Memory Management
  //===--------------------------------------------------------------------===//

  /// Represents a qubit register with its qubits.
  struct QubitRegister {
    /// The memref value representing the qubit register
    Value value;
    /// The allocated qubit values
    SmallVector<Value> qubits;

    /// Access a specific qubit in the register
    ///
    /// @param index The index of the qubit to access
    /// @return The specified qubit value
    Value operator[](size_t index) const;

    /// Conversion to the backing memref value
    ///
    /// @return The memref value representing the qubit register
    explicit operator Value() const { return value; }
  };

  /// Allocate a single qubit initialized to |0⟩.
  ///
  /// Requires the entry block of a function.
  ///
  /// @return A qubit reference
  ///
  /// @par Example:
  /// ```c++
  /// auto q = builder.allocQubit();
  /// ```
  /// ```mlir
  /// %q = qc.alloc : !qc.qubit
  /// ```
  Value allocQubit();

  /// Get a static qubit by index
  ///
  /// @param index The qubit index
  /// @return A qubit reference
  ///
  /// @par Example:
  /// ```c++
  /// auto q0 = builder.staticQubit(0);
  /// ```
  /// ```mlir
  /// %q0 = qc.static 0 : !qc.qubit
  /// ```
  Value staticQubit(uint64_t index);

  /// Allocate a qubit register and eagerly load every element.
  ///
  /// Every allocated qubit is initialized to |0⟩.
  /// Requires the entry block of a function.
  ///
  /// \param size Number of qubits; must be positive.
  /// \param name Optional source-level register name.
  /// \returns A register with its backing memref and loaded qubit references.
  ///
  /// ```c++
  /// auto q = builder.allocQubitRegister(3);
  /// ```
  /// ```mlir
  /// %memref = memref.alloc() : memref<3x!qc.qubit>
  /// %q0 = memref.load %memref[%c0] : memref<3x!qc.qubit>
  /// %q1 = memref.load %memref[%c1] : memref<3x!qc.qubit>
  /// %q2 = memref.load %memref[%c2] : memref<3x!qc.qubit>
  /// ```
  QubitRegister allocQubitRegister(int64_t size, StringRef name = {});

  /// Allocate storage for a qubit register without loading its elements.
  ///
  /// Every allocated qubit is initialized to |0⟩. The builder tracks the
  /// register for automatic deallocation. Use `loadQubit` to obtain references
  /// at their points of use.
  /// Requires the entry block of a function.
  ///
  /// \param size Number of qubits; must be positive.
  /// \param name Optional source-level register name.
  /// \returns The memref value that represents the qubit register.
  Value allocQubitRegisterStorage(int64_t size, StringRef name = {});

  /// Explicitly loads a qubit from a memref
  ///
  /// @param memref Source memref
  /// @param index The index from where the qubit is loaded
  /// @return The loaded qubit
  ///
  /// @par Example:
  /// ```c++
  /// auto q0 = builder.loadQubit(memref, index);
  /// ```
  /// ```mlir
  /// %q0 = memref.load %memref[%index] : memref<3x!qc.qubit>
  /// ```
  Value loadQubit(Value memref, Value index);

  /// Allocate a classical bit register
  ///
  /// The register uses `!cbit.reg<N>`. Its initialization is explicit
  /// and independent of every other register built by this builder.
  ///
  /// @param size Number of bits (must be positive)
  /// @param name Optional source-level register name; defaults to no name
  /// @param initialization Initial value of the register elements; defaults to
  /// zero
  /// @return The CBit register value
  ///
  /// @par Example:
  /// ```c++
  /// auto c = builder.allocClassicalBitRegister(3, "c");
  /// ```
  /// ```mlir
  /// %c = cbit.alloc(#cbit.init<zero>) {mqt.register_name = "c"}
  ///     : !cbit.reg<3>
  /// ```
  Value allocClassicalBitRegister(
      int64_t size, StringRef name = {},
      cbit::Initialization initialization = cbit::Initialization::Zero);

  /// Load one value from a classical-bit register.
  Value loadClassicalBit(Value reg, const std::variant<int64_t, Value>& index);

  /// Store one value in a classical-bit register.
  void storeClassicalBit(Value value, Value reg,
                         const std::variant<int64_t, Value>& index);

  //===--------------------------------------------------------------------===//
  // Measurement and Reset
  //===--------------------------------------------------------------------===//

  /// Measure a qubit in the computational basis
  ///
  /// Measures a qubit in place and returns the classical measurement
  /// result.
  ///
  /// @param qubit The qubit to measure
  /// @return Classical measurement result (`i1`)
  ///
  /// @par Example:
  /// ```c++
  /// auto result = builder.measure(q);
  /// ```
  /// ```mlir
  /// %result = qc.measure %q : !qc.qubit -> i1
  /// ```
  Value measure(Value qubit);

  /// Measure a qubit and store the result in a classical bit register
  ///
  /// Measures the qubit and stores the classical result in the given
  /// classical register at the given index, in addition to returning it.
  ///
  /// @param qubit The qubit to measure
  /// @param reg The CBit register
  /// @param index The index within the classical register
  /// @return Classical measurement result (`i1`)
  ///
  /// @par Example:
  /// ```c++
  /// builder.measure(q0, c, 0);
  /// ```
  /// ```mlir
  /// %r0 = qc.measure %q0 : !qc.qubit -> i1
  /// cbit.store %r0, %c[%c0] : !cbit.reg<3>
  /// ```
  Value measure(Value qubit, Value reg,
                const std::variant<int64_t, Value>& index);

  /// Measure a qubit register into an equally sized classical register.
  ///
  /// Emits a structured loop that loads, measures, and stores each qubit at the
  /// same index.
  ///
  /// @param qubits Qubit-register storage
  /// @param bits Classical output register
  /// @param size Number of qubits and bits
  /// @return Reference to this builder for method chaining
  QCProgramBuilder& measureQubitRegister(Value qubits, Value bits,
                                         int64_t size);

  /// Reset a qubit to |0⟩ state
  ///
  /// Resets a qubit to the |0⟩ state in place.
  ///
  /// @param qubit The qubit to reset
  /// @return Reference to this builder for method chaining
  ///
  /// @par Example:
  /// ```c++
  /// builder.reset(q);
  /// ```
  /// ```mlir
  /// qc.reset %q : !qc.qubit
  /// ```
  QCProgramBuilder& reset(Value qubit);

  //===--------------------------------------------------------------------===//
  // Unitary Operations
  //===--------------------------------------------------------------------===//

  // ZeroTargetOneParameter

#define DECLARE_ZERO_TARGET_ONE_PARAMETER(OP_CLASS, OP_NAME, PARAM)            \
  /**                                                                          \
   * @brief Apply a OP_CLASS                                                   \
   *                                                                           \
   * @param PARAM Rotation angle in radians                                    \
   * @return Reference to this builder for method chaining                     \
   *                                                                           \
   * @par Example:                                                             \
   * ```c++                                                                    \
   * builder.OP_NAME(PARAM);                                                   \
   * ```                                                                       \
   * ```mlir                                                                   \
   * qc.OP_NAME(%PARAM)                                                        \
   * ```                                                                       \
   */                                                                          \
  QCProgramBuilder& OP_NAME(const mqt::FloatParameter&(PARAM));                \
  /**                                                                          \
   * Apply a controlled OP_CLASS                                               \
   *                                                                           \
   * @param PARAM Rotation angle in radians                                    \
   * @param control Control qubit                                              \
   * @return Reference to this builder for method chaining                     \
   *                                                                           \
   * @par Example:                                                             \
   * ```c++                                                                    \
   * builder.c##OP_NAME(PARAM, q);                                             \
   * ```                                                                       \
   * ```mlir                                                                   \
   * qc.ctrl(%q) {                                                             \
   *   qc.OP_NAME(%PARAM)                                                      \
   * } : !qc.qubit                                                             \
   * ```                                                                       \
   */                                                                          \
  QCProgramBuilder& c##OP_NAME(const mqt::FloatParameter&(PARAM),              \
                               Value control);                                 \
  /**                                                                          \
   * @brief Apply a multi-controlled OP_CLASS                                  \
   *                                                                           \
   * @param PARAM Rotation angle in radians                                    \
   * @param controls Control qubits                                            \
   * @return Reference to this builder for method chaining                     \
   *                                                                           \
   * @par Example:                                                             \
   * ```c++                                                                    \
   * builder.mc##OP_NAME(PARAM, {q0, q1});                                     \
   * ```                                                                       \
   * ```mlir                                                                   \
   * qc.ctrl(%q0, %q1) {                                                       \
   *   qc.OP_NAME(%PARAM)                                                      \
   * } : !qc.qubit, !qc.qubit                                                  \
   * ```                                                                       \
   */                                                                          \
  QCProgramBuilder& mc##OP_NAME(const mqt::FloatParameter&(PARAM),             \
                                ValueRange controls);

  DECLARE_ZERO_TARGET_ONE_PARAMETER(GPhaseOp, gphase, theta)

#undef DECLARE_ZERO_TARGET_ONE_PARAMETER

  // OneTargetZeroParameter

#define DECLARE_ONE_TARGET_ZERO_PARAMETER(OP_CLASS, OP_NAME)                   \
  /**                                                                          \
   * @brief Apply a OP_CLASS                                                   \
   *                                                                           \
   * @param qubit Target qubit                                                 \
   * @return Reference to this builder for method chaining                     \
   *                                                                           \
   * @par Example:                                                             \
   * ```c++                                                                    \
   * builder.OP_NAME(q);                                                       \
   * ```                                                                       \
   * ```mlir                                                                   \
   * qc.OP_NAME %q : !qc.qubit                                                 \
   * ```                                                                       \
   */                                                                          \
  QCProgramBuilder& OP_NAME(Value qubit);                                      \
  /**                                                                          \
   * @brief Apply a controlled OP_CLASS                                        \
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
   * qc.ctrl(%q0) targets(%a0 = %q1) {                                         \
   *   qc.OP_NAME %a0 : !qc.qubit                                              \
   * } : !qc.qubit                                                             \
   * ```                                                                       \
   */                                                                          \
  QCProgramBuilder& c##OP_NAME(Value control, Value target);                   \
  /**                                                                          \
   * @brief Apply a multi-controlled OP_CLASS                                  \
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
   * qc.ctrl(%q0, %q1) targets(%a0 = %q2) {                                    \
   *   qc.OP_NAME %a0 : !qc.qubit                                              \
   * } : !qc.qubit, !qc.qubit                                                  \
   * ```                                                                       \
   */                                                                          \
  QCProgramBuilder& mc##OP_NAME(ValueRange controls, Value target);

  DECLARE_ONE_TARGET_ZERO_PARAMETER(IdOp, id)
  DECLARE_ONE_TARGET_ZERO_PARAMETER(XOp, x)
  DECLARE_ONE_TARGET_ZERO_PARAMETER(YOp, y)
  DECLARE_ONE_TARGET_ZERO_PARAMETER(ZOp, z)
  DECLARE_ONE_TARGET_ZERO_PARAMETER(HOp, h)
  DECLARE_ONE_TARGET_ZERO_PARAMETER(SOp, s)
  DECLARE_ONE_TARGET_ZERO_PARAMETER(SdgOp, sdg)
  DECLARE_ONE_TARGET_ZERO_PARAMETER(TOp, t)
  DECLARE_ONE_TARGET_ZERO_PARAMETER(TdgOp, tdg)
  DECLARE_ONE_TARGET_ZERO_PARAMETER(SXOp, sx)
  DECLARE_ONE_TARGET_ZERO_PARAMETER(SXdgOp, sxdg)

#undef DECLARE_ONE_TARGET_ZERO_PARAMETER

  // OneTargetOneParameter

#define DECLARE_ONE_TARGET_ONE_PARAMETER(OP_CLASS, OP_NAME, PARAM)             \
  /**                                                                          \
   * @brief Apply a OP_CLASS                                                   \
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
   * qc.OP_NAME(%PARAM) %q : !qc.qubit                                         \
   * ```                                                                       \
   */                                                                          \
  QCProgramBuilder& OP_NAME(const mqt::FloatParameter&(PARAM), Value qubit);   \
  /**                                                                          \
   * @brief Apply a controlled OP_CLASS                                        \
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
   * qc.ctrl(%q0) targets(%a0 = %q1) {                                         \
   *   qc.OP_NAME(%PARAM) %a0 : !qc.qubit                                      \
   * } : !qc.qubit                                                             \
   * ```                                                                       \
   */                                                                          \
  QCProgramBuilder& c##OP_NAME(const mqt::FloatParameter&(PARAM),              \
                               Value control, Value target);                   \
  /**                                                                          \
   * @brief Apply a multi-controlled OP_CLASS                                  \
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
   * qc.ctrl(%q0, %q1) targets(%a0 = %q2) {                                    \
   *   qc.OP_NAME(%PARAM) %a0 : !qc.qubit                                      \
   * } : !qc.qubit, !qc.qubit                                                  \
   * ```                                                                       \
   */                                                                          \
  QCProgramBuilder& mc##OP_NAME(const mqt::FloatParameter&(PARAM),             \
                                ValueRange controls, Value target);

  DECLARE_ONE_TARGET_ONE_PARAMETER(RXOp, rx, theta)
  DECLARE_ONE_TARGET_ONE_PARAMETER(RYOp, ry, theta)
  DECLARE_ONE_TARGET_ONE_PARAMETER(RZOp, rz, theta)
  DECLARE_ONE_TARGET_ONE_PARAMETER(POp, p, theta)

#undef DECLARE_ONE_TARGET_ONE_PARAMETER

  // OneTargetTwoParameter

#define DECLARE_ONE_TARGET_TWO_PARAMETER(OP_CLASS, OP_NAME, PARAM1, PARAM2)    \
  /**                                                                          \
   * @brief Apply a OP_CLASS                                                   \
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
   * qc.OP_NAME(%PARAM1, %PARAM2) %q : !qc.qubit                               \
   * ```                                                                       \
   */                                                                          \
  QCProgramBuilder& OP_NAME(const mqt::FloatParameter&(PARAM1),                \
                            const mqt::FloatParameter&(PARAM2), Value qubit);  \
  /**                                                                          \
   * @brief Apply a controlled OP_CLASS                                        \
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
   * qc.ctrl(%q0) targets(%a0 = %q1) {                                         \
   *   qc.OP_NAME(%PARAM1, %PARAM2) %a0 : !qc.qubit                            \
   * } : !qc.qubit                                                             \
   * ```                                                                       \
   */                                                                          \
  QCProgramBuilder& c##OP_NAME(const mqt::FloatParameter&(PARAM1),             \
                               const mqt::FloatParameter&(PARAM2),             \
                               Value control, Value target);                   \
  /**                                                                          \
   * @brief Apply a multi-controlled OP_CLASS                                  \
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
   * qc.ctrl(%q0, %q1) targets(%a0 = %q2) {                                    \
   *   qc.OP_NAME(%PARAM1, %PARAM2) %a0 : !qc.qubit                            \
   * } : !qc.qubit, !qc.qubit                                                  \
   * ```                                                                       \
   */                                                                          \
  QCProgramBuilder& mc##OP_NAME(const mqt::FloatParameter&(PARAM1),            \
                                const mqt::FloatParameter&(PARAM2),            \
                                ValueRange controls, Value target);

  DECLARE_ONE_TARGET_TWO_PARAMETER(ROp, r, theta, phi)
  DECLARE_ONE_TARGET_TWO_PARAMETER(U2Op, u2, phi, lambda)

#undef DECLARE_ONE_TARGET_TWO_PARAMETER

  // OneTargetThreeParameter

#define DECLARE_ONE_TARGET_THREE_PARAMETER(OP_CLASS, OP_NAME, PARAM1, PARAM2,  \
                                           PARAM3)                             \
  /**                                                                          \
   * @brief Apply a OP_CLASS                                                   \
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
   * qc.OP_NAME(%PARAM1, %PARAM2, %PARAM3) %q : !qc.qubit                      \
   * ```                                                                       \
   */                                                                          \
  QCProgramBuilder& OP_NAME(const mqt::FloatParameter&(PARAM1),                \
                            const mqt::FloatParameter&(PARAM2),                \
                            const mqt::FloatParameter&(PARAM3), Value qubit);  \
  /**                                                                          \
   * @brief Apply a controlled OP_CLASS                                        \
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
   * qc.ctrl(%q0) targets(%a0 = %q1) {                                         \
   *   qc.OP_NAME(%PARAM1, %PARAM2, %PARAM3) %a0 : !qc.qubit                   \
   * } : !qc.qubit                                                             \
   * ```                                                                       \
   */                                                                          \
  QCProgramBuilder& c##OP_NAME(                                                \
      const mqt::FloatParameter&(PARAM1), const mqt::FloatParameter&(PARAM2),  \
      const mqt::FloatParameter&(PARAM3), Value control, Value target);        \
  /**                                                                          \
   * @brief Apply a multi-controlled OP_CLASS                                  \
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
   * qc.ctrl(%q0, %q1) targets(%a0 = %q2) {                                    \
   *   qc.OP_NAME(%PARAM1, %PARAM2, %PARAM3) %a0 : !qc.qubit                   \
   * } : !qc.qubit, !qc.qubit                                                  \
   * ```                                                                       \
   */                                                                          \
  QCProgramBuilder& mc##OP_NAME(                                               \
      const mqt::FloatParameter&(PARAM1), const mqt::FloatParameter&(PARAM2),  \
      const mqt::FloatParameter&(PARAM3), ValueRange controls, Value target);

  DECLARE_ONE_TARGET_THREE_PARAMETER(UOp, u, theta, phi, lambda)

#undef DECLARE_ONE_TARGET_THREE_PARAMETER

  // TwoTargetZeroParameter

#define DECLARE_TWO_TARGET_ZERO_PARAMETER(OP_CLASS, OP_NAME)                   \
  /**                                                                          \
   * @brief Apply a OP_CLASS                                                   \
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
   * qc.OP_NAME %q0, %q1 : !qc.qubit, !qc.qubit                                \
   * ```                                                                       \
   */                                                                          \
  QCProgramBuilder& OP_NAME(Value qubit0, Value qubit1);                       \
  /**                                                                          \
   * @brief Apply a controlled OP_CLASS                                        \
   *                                                                           \
   * @param control Control qubit                                              \
   * @param qubit0 Target qubit                                                \
   * @param qubit1 Target qubit                                                \
   * @return Reference to this builder for method chaining                     \
   *                                                                           \
   * @par Example:                                                             \
   * ```c++                                                                    \
   * builder.c##OP_NAME(q0, q1, q2);                                           \
   * ```                                                                       \
   * ```mlir                                                                   \
   * qc.ctrl(%q0) targets(%a0 = %q1, %a1 = %q2) {                              \
   *   qc.OP_NAME %a0, %a1 : !qc.qubit, !qc.qubit                              \
   * } : !qc.qubit                                                             \
   * ```                                                                       \
   */                                                                          \
  QCProgramBuilder& c##OP_NAME(Value control, Value qubit0, Value qubit1);     \
  /**                                                                          \
   * @brief Apply a multi-controlled OP_CLASS                                  \
   *                                                                           \
   * @param controls Control qubits                                            \
   * @param qubit0 Target qubit                                                \
   * @param qubit1 Target qubit                                                \
   * @return Reference to this builder for method chaining                     \
   *                                                                           \
   * @par Example:                                                             \
   * ```c++                                                                    \
   * builder.mc##OP_NAME({q0, q1}, q2, q3);                                    \
   * ```                                                                       \
   * ```mlir                                                                   \
   * qc.ctrl(%q0, %q1) targets(%a0 = %q2, %a1 = %q3) {                         \
   *   qc.OP_NAME %a0, %a1 : !qc.qubit, !qc.qubit                              \
   * } : !qc.qubit, !qc.qubit                                                  \
   * ```                                                                       \
   */                                                                          \
  QCProgramBuilder& mc##OP_NAME(ValueRange controls, Value qubit0,             \
                                Value qubit1);

  DECLARE_TWO_TARGET_ZERO_PARAMETER(SWAPOp, swap)
  DECLARE_TWO_TARGET_ZERO_PARAMETER(iSWAPOp, iswap)
  DECLARE_TWO_TARGET_ZERO_PARAMETER(DCXOp, dcx)
  DECLARE_TWO_TARGET_ZERO_PARAMETER(ECROp, ecr)

#undef DECLARE_TWO_TARGET_ZERO_PARAMETER

  // TwoTargetOneParameter

#define DECLARE_TWO_TARGET_ONE_PARAMETER(OP_CLASS, OP_NAME, PARAM)             \
  /**                                                                          \
   * @brief Apply a OP_CLASS                                                   \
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
   * qc.OP_NAME(%PARAM) %q0, %q1 : !qc.qubit, !qc.qubit                        \
   * ```                                                                       \
   */                                                                          \
  QCProgramBuilder& OP_NAME(const mqt::FloatParameter&(PARAM), Value qubit0,   \
                            Value qubit1);                                     \
  /**                                                                          \
   * @brief Apply a controlled OP_CLASS                                        \
   *                                                                           \
   * @param PARAM Rotation angle in radians                                    \
   * @param control Control qubit                                              \
   * @param qubit0 Target qubit                                                \
   * @param qubit1 Target qubit                                                \
   * @return Reference to this builder for method chaining                     \
   *                                                                           \
   * @par Example:                                                             \
   * ```c++                                                                    \
   * builder.c##OP_NAME(PARAM, q0, q1, q2);                                    \
   * ```                                                                       \
   * ```mlir                                                                   \
   * qc.ctrl(%q0) targets(%a0 = %q1, %a1 = %q2) {                              \
   *   qc.OP_NAME(%PARAM) %a0, %a1 : !qc.qubit, !qc.qubit                      \
   * } : !qc.qubit                                                             \
   * ```                                                                       \
   */                                                                          \
  QCProgramBuilder& c##OP_NAME(const mqt::FloatParameter&(PARAM),              \
                               Value control, Value qubit0, Value qubit1);     \
  /**                                                                          \
   * @brief Apply a multi-controlled OP_CLASS                                  \
   *                                                                           \
   * @param PARAM Rotation angle in radians                                    \
   * @param controls Control qubits                                            \
   * @param qubit0 Target qubit                                                \
   * @param qubit1 Target qubit                                                \
   * @return Reference to this builder for method chaining                     \
   *                                                                           \
   * @par Example:                                                             \
   * ```c++                                                                    \
   * builder.mc##OP_NAME(PARAM, {q0, q1}, q2, q3);                             \
   * ```                                                                       \
   * ```mlir                                                                   \
   * qc.ctrl(%q0, %q1) targets(%a0 = %q2, %a1 = %q3) {                         \
   *   qc.OP_NAME(%PARAM) %a0, %a1 : !qc.qubit, !qc.qubit                      \
   * } : !qc.qubit, !qc.qubit                                                  \
   * ```                                                                       \
   */                                                                          \
  QCProgramBuilder& mc##OP_NAME(const mqt::FloatParameter&(PARAM),             \
                                ValueRange controls, Value qubit0,             \
                                Value qubit1);

  DECLARE_TWO_TARGET_ONE_PARAMETER(RXXOp, rxx, theta)
  DECLARE_TWO_TARGET_ONE_PARAMETER(RYYOp, ryy, theta)
  DECLARE_TWO_TARGET_ONE_PARAMETER(RZXOp, rzx, theta)
  DECLARE_TWO_TARGET_ONE_PARAMETER(RZZOp, rzz, theta)

#undef DECLARE_TWO_TARGET_ONE_PARAMETER

  // TwoTargetTwoParameter

#define DECLARE_TWO_TARGET_TWO_PARAMETER(OP_CLASS, OP_NAME, PARAM1, PARAM2)    \
  /**                                                                          \
   * @brief Apply a OP_CLASS                                                   \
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
   * qc.OP_NAME(%PARAM1, %PARAM2) %q0, %q1 : !qc.qubit, !qc.qubit              \
   * ```                                                                       \
   */                                                                          \
  QCProgramBuilder& OP_NAME(const mqt::FloatParameter&(PARAM1),                \
                            const mqt::FloatParameter&(PARAM2), Value qubit0,  \
                            Value qubit1);                                     \
  /**                                                                          \
   * @brief Apply a controlled OP_CLASS                                        \
   *                                                                           \
   * @param PARAM1 Rotation angle in radians                                   \
   * @param PARAM2 Rotation angle in radians                                   \
   * @param control Control qubit                                              \
   * @param qubit0 Target qubit                                                \
   * @param qubit1 Target qubit                                                \
   * @return Reference to this builder for method chaining                     \
   *                                                                           \
   * @par Example:                                                             \
   * ```c++                                                                    \
   * builder.c##OP_NAME(PARAM1, PARAM2, q0, q1, q2);                           \
   * ```                                                                       \
   * ```mlir                                                                   \
   * qc.ctrl(%q0) targets(%a0 = %q1, %a1 = %q2) {                              \
   *   qc.OP_NAME(%PARAM1, %PARAM2) %a0, %a1 : !qc.qubit,                      \
   * !qc.qubit                                                                 \
   * } : !qc.qubit                                                             \
   * ```                                                                       \
   */                                                                          \
  QCProgramBuilder& c##OP_NAME(const mqt::FloatParameter&(PARAM1),             \
                               const mqt::FloatParameter&(PARAM2),             \
                               Value control, Value qubit0, Value qubit1);     \
  /**                                                                          \
   * @brief Apply a multi-controlled OP_CLASS                                  \
   *                                                                           \
   * @param PARAM1 Rotation angle in radians                                   \
   * @param PARAM2 Rotation angle in radians                                   \
   * @param controls Control qubits                                            \
   * @param qubit0 Target qubit                                                \
   * @param qubit1 Target qubit                                                \
   * @return Reference to this builder for method chaining                     \
   *                                                                           \
   * @par Example:                                                             \
   * ```c++                                                                    \
   * builder.mc##OP_NAME(PARAM1, PARAM2, {q0, q1}, q2, q3);                    \
   * ```                                                                       \
   * ```mlir                                                                   \
   * qc.ctrl(%q0, %q1) targets(%a0 = %q2, %a1 = %q3) {                         \
   *  qc.OP_NAME(%PARAM1, %PARAM2) %a0, %a1 : !qc.qubit, !qc.qubit             \
   * } : !qc.qubit, !qc.qubit                                                  \
   * ```                                                                       \
   */                                                                          \
  QCProgramBuilder& mc##OP_NAME(                                               \
      const mqt::FloatParameter&(PARAM1), const mqt::FloatParameter&(PARAM2),  \
      ValueRange controls, Value qubit0, Value qubit1);

  DECLARE_TWO_TARGET_TWO_PARAMETER(XXPlusYYOp, xx_plus_yy, theta, beta)
  DECLARE_TWO_TARGET_TWO_PARAMETER(XXMinusYYOp, xx_minus_yy, theta, beta)

#undef DECLARE_TWO_TARGET_TWO_PARAMETER

  // ThreeTargetZeroParameter

#define DECLARE_THREE_TARGET_ZERO_PARAMETER(OP_CLASS, OP_NAME)                 \
  /**                                                                          \
   * @brief Apply a OP_CLASS                                                   \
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
   * qc.OP_NAME %q0, %q1, %q2 : !qc.qubit, !qc.qubit, !qc.qubit                \
   * ```                                                                       \
   */                                                                          \
  QCProgramBuilder& OP_NAME(Value qubit0, Value qubit1, Value qubit2);         \
  /**                                                                          \
   * @brief Apply a controlled OP_CLASS                                        \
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
   * qc.ctrl(%q0) targets(%a0 = %q1, %a1 = %q2, %a2 = %q3) {                   \
   *   qc.OP_NAME %a0, %a1, %a2 : !qc.qubit, !qc.qubit, !qc.qubit              \
   * } : !qc.qubit                                                             \
   * ```                                                                       \
   */                                                                          \
  QCProgramBuilder& c##OP_NAME(Value control, Value qubit0, Value qubit1,      \
                               Value qubit2);                                  \
  /**                                                                          \
   * @brief Apply a multi-controlled OP_CLASS                                  \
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
   * qc.ctrl(%q0, %q1) targets(%a0 = %q2, %a1 = %q3, %a2 = %q4) {              \
   *   qc.OP_NAME %a0, %a1, %a2 : !qc.qubit, !qc.qubit, !qc.qubit              \
   * } : !qc.qubit, !qc.qubit                                                  \
   * ```                                                                       \
   */                                                                          \
  QCProgramBuilder& mc##OP_NAME(ValueRange controls, Value qubit0,             \
                                Value qubit1, Value qubit2);

  DECLARE_THREE_TARGET_ZERO_PARAMETER(RCCXOp, rccx)

#undef DECLARE_THREE_TARGET_ZERO_PARAMETER

  // BarrierOp

  /// Apply a BarrierOp
  ///
  /// @param qubits Target qubits
  /// @return Reference to this builder for method chaining
  ///
  /// @par Example:
  /// ```c++
  /// builder.barrier({q0, q1});
  /// ```
  /// ```mlir
  /// qc.barrier %q0, %q1 : !qc.qubit, !qc.qubit
  /// ```
  QCProgramBuilder& barrier(ValueRange qubits);

  /// Apply an explicitly represented dense unitary matrix
  ///
  /// @param qubits Target qubits, ordered from the most-significant basis bit
  /// to the least-significant basis bit
  /// @param matrix Square row-major `complex<f64>` matrix
  /// @return Reference to this builder for method chaining
  QCProgramBuilder& unitary(ValueRange qubits, DenseElementsAttr matrix);

  //===--------------------------------------------------------------------===//
  // Modifiers
  //===--------------------------------------------------------------------===//

  /// Emit a gate with its control and adjoint modifiers.
  /// The open controls are a distinct subset of the controls and activate on
  /// zero. The body receives the targets from the innermost modifier region.
  void withGateModifiers(ValueRange controls, ValueRange targets,
                         ValueRange openControls, bool adjoint,
                         function_ref<void(ValueRange)> body);

  /// Apply a control modifier to a collection of gates
  ///
  /// @param controls Control qubits
  /// @param targets Target qubits the body operates on
  /// @param body Function that builds the body containing the target gates
  /// @return Reference to this builder for method chaining
  ///
  /// @par Example:
  /// ```c++
  /// builder.ctrl(q0, q1, [&](ValueRange targets) {
  ///   builder.x(targets[0]);
  /// });
  /// ```
  /// ```mlir
  /// qc.ctrl(%q0) targets(%a0 = %q1) {
  ///   qc.x %a0 : !qc.qubit
  /// } : !qc.qubit
  /// ```
  QCProgramBuilder& ctrl(ValueRange controls, ValueRange targets,
                         const function_ref<void(ValueRange)>& body);

  /// Apply a control modifier with a single target and one-qubit body.
  ///
  /// @param controls Control qubits
  /// @param target Target qubit
  /// @param body Function that builds the body containing the target operation
  /// @return Reference to this builder for method chaining
  ///
  /// @par Example:
  /// ```c++
  /// builder.ctrl({q0_in, q1_in}, q2_in, [&](Value target) {
  ///   builder.x(target);
  /// });
  /// ```
  QCProgramBuilder& ctrl(ValueRange controls, Value target,
                         const function_ref<void(Value)>& body);

  /// Apply a control modifier with one control and one target.
  ///
  /// @param control Control qubit
  /// @param target Target qubit
  /// @param body Function that builds the body containing the target operation
  /// @return Reference to this builder for method chaining
  ///
  /// @par Example:
  /// ```c++
  /// builder.ctrl(q0_in, q1_in, [&](Value target) {
  ///   builder.x(target);
  /// });
  /// ```
  QCProgramBuilder& ctrl(Value control, Value target,
                         const function_ref<void(Value)>& body);

  /// Apply an inverse (i.e., adjoint) modifier to a collection of gates
  ///
  /// @param qubits The qubits the body operates on
  /// @param body Function that builds the body containing the gates to invert
  /// @return Reference to this builder for method chaining
  ///
  /// @par Example:
  /// ```c++
  /// builder.inv(q0, [&](ValueRange qubits) {
  ///   builder.h(qubits[0]);
  /// });
  /// ```
  /// ```mlir
  /// qc.inv (%a0 = %q0) {
  ///   qc.s %a0 : !qc.qubit
  /// }
  /// ```
  QCProgramBuilder& inv(ValueRange qubits,
                        const function_ref<void(ValueRange)>& body);

  /// Apply an inverse modifier on a single qubit.
  ///
  /// @param qubit Qubit involved in the operation
  /// @param body Function that builds the body containing the operation to
  /// invert
  /// @return Reference to this builder for method chaining
  ///
  /// @par Example:
  /// ```c++
  /// builder.inv(q0_in, [&](Value qubit) {
  ///   builder.h(qubit);
  /// });
  /// ```
  QCProgramBuilder& inv(Value qubit, const function_ref<void(Value)>& body);

  /// Apply a power modifier to a collection of gates
  ///
  /// @param exponent The exponent to raise the operation to
  /// @param qubits The qubits the body operates on
  /// @param body Function that builds the body containing the gates to
  /// exponentiate
  /// @return Reference to this builder for method chaining
  ///
  /// @par Example:
  /// ```c++
  /// builder.pow(2.0, {q0, q1}, [&](ValueRange qubits) {
  ///   builder.swap(qubits[0], qubits[1]);
  /// });
  /// ```
  /// ```mlir
  /// qc.pow(%exponent) (%a0 = %q0) {
  ///   qc.s %a0 : !qc.qubit
  /// } : !qc.qubit
  /// ```
  QCProgramBuilder& pow(const mqt::FloatParameter& exponent, ValueRange qubits,
                        const function_ref<void(ValueRange)>& body);

  /// Apply a power modifier on a single qubit.
  ///
  /// @param exponent The exponent to raise the operation to
  /// @param qubit Qubit involved in the operation
  /// @param body Function that builds the body containing the operation to
  /// exponentiate
  /// @return Reference to this builder for method chaining
  ///
  /// @par Example:
  /// ```c++
  /// builder.pow(2.0, q0, [&](Value qubit) { builder.s(qubit); });
  /// ```
  QCProgramBuilder& pow(const mqt::FloatParameter& exponent, Value qubit,
                        const function_ref<void(Value)>& body);

  //===--------------------------------------------------------------------===//
  // Deallocation
  //===--------------------------------------------------------------------===//

  /// Explicitly deallocate a qubit
  ///
  /// Deallocates a qubit and removes it from tracking. Optional, finalize()
  /// automatically deallocates all remaining allocated qubits.
  ///
  /// @param qubit The qubit to deallocate
  /// @return Reference to this builder for method chaining
  ///
  /// @par Example:
  /// ```c++
  /// builder.dealloc(q);
  /// ```
  /// ```mlir
  /// qc.dealloc %q : !qc.qubit
  /// ```
  QCProgramBuilder& dealloc(Value qubit);

  //===--------------------------------------------------------------------===//
  // SCF operations
  //===--------------------------------------------------------------------===//

  /// Construct an scf.for operation
  ///
  /// @param lowerbound Lower bound of the loop
  /// @param upperbound Upper bound of the loop
  /// @param step Step size of the loop
  /// @param body Function that builds the body of the for operation
  /// @return Reference to this builder for method chaining
  ///
  /// @par Example:
  /// ```c++
  /// builder.scfFor(lb, ub, step, [&](Value iv) {
  ///   auto q0 = builder.loadQubit(memref, iv);
  ///   builder.h(q0);
  /// });
  /// ```
  /// ```mlir
  /// scf.for %iv = %lb to %ub step %step {
  ///   %q0 = memref.load %memref[%iv] : memref<3x!qc.qubit>
  ///   qc.h %q0 : !qc.qubit
  /// }
  /// ```
  QCProgramBuilder& scfFor(const std::variant<int64_t, Value>& lowerbound,
                           const std::variant<int64_t, Value>& upperbound,
                           const std::variant<int64_t, Value>& step,
                           const function_ref<void(Value)>& body);

  /// Construct an scf.while operation
  ///
  /// @param beforeBody Function that builds the before body of the while
  /// operation
  /// @param afterBody Function that builds the after body of the while
  /// operation
  /// @return Reference to this builder for method chaining
  ///
  /// @par Example:
  /// ```c++
  /// builder.scfWhile([&] {
  ///   auto res = builder.measure(q0);
  ///   builder.scfCondition(res);
  /// }, [&] {
  ///   builder.h(q0);
  /// });
  /// ```
  /// ```mlir
  /// scf.while : () -> () {
  ///   %res = qc.measure %q0 : !qc.qubit -> i1
  ///   scf.condition(%res)
  /// } do {
  ///   qc.h %q0 : !qc.qubit
  ///   scf.yield
  /// }
  /// ```
  QCProgramBuilder& scfWhile(const function_ref<void()>& beforeBody,
                             const function_ref<void()>& afterBody);

  /// Construct an scf.if operation
  ///
  /// @param condition Condition for the if operation
  /// @param thenBody Function that builds the then body of the if operation
  /// @param elseBody Function that builds the else body of the if operation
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
  /// scf.if %condition {
  ///   qc.x %q0 : !qc.qubit
  /// } else {
  ///   qc.z %q0 : !qc.qubit
  /// }
  /// ```
  QCProgramBuilder& scfIf(const std::variant<bool, Value>& condition,
                          const function_ref<void()>& thenBody,
                          const function_ref<void()>& elseBody = nullptr);

  /// Construct an scf.if operation conditioned on a classical bit
  ///
  /// Loads the classical bit from the given classical register at the
  /// given index and uses it as the condition of the if operation.
  ///
  /// @param reg The memref representing the classical register
  /// @param index The index within the register to load the condition from
  /// @param thenBody Function that builds the then body of the if operation
  /// @param elseBody Function that builds the else body of the if operation
  /// @return Reference to this builder for method chaining
  QCProgramBuilder& scfIf(Value reg, const std::variant<int64_t, Value>& index,
                          const function_ref<void()>& thenBody,
                          const function_ref<void()>& elseBody = nullptr);

  /// Construct an scf.index_switch operation
  ///
  /// @param arg Index argument.
  /// @param cases The individual switch cases.
  /// @param caseBodies An array of functions that build the case bodies.
  /// @param defaultBody Function that builds the default body.
  /// @return Reference to this builder for method chaining
  ///
  /// @par Example:
  /// ```c++
  /// builder.scfIndexSwitch(index,
  ///   SmallVector<int64_t>{0},
  ///   SmallVector<function_ref<void()>>{[&] { b.x(q0); }},
  ///   [&] { b.z(q0); });
  /// ```
  /// ```mlir
  /// scf.index_switch %condition
  /// case 0 {
  ///   qc.x %q0 : !qc.qubit
  /// }
  /// default {
  ///   qc.z %q0 : !qc.qubit
  /// }
  /// ```
  QCProgramBuilder& scfIndexSwitch(const std::variant<int64_t, Value>& arg,
                                   ArrayRef<int64_t> cases,
                                   ArrayRef<function_ref<void()>> caseBodies,
                                   const function_ref<void()>& defaultBody);

  /// Construct an scf.condition operation
  ///
  /// @param condition Condition for the condition operation
  /// @return Reference to this builder for method chaining
  ///
  /// @par Example:
  /// ```c++
  /// builder.scfCondition(condition);
  /// ```
  /// ```mlir
  /// scf.condition(%condition)
  /// ```
  QCProgramBuilder& scfCondition(Value condition);

  /// Construct an scf.condition operation conditioned on a classical bit
  ///
  /// Loads the classical bit from the given classical register at the
  /// given index and uses it as the condition of the condition operation.
  ///
  /// @param reg The memref representing the classical register
  /// @param index The index within the register to load the condition from
  /// @return Reference to this builder for method chaining
  QCProgramBuilder& scfCondition(Value reg,
                                 const std::variant<int64_t, Value>& index);

  //===--------------------------------------------------------------------===//
  // Finalization
  //===--------------------------------------------------------------------===//

  /// Finalize the program and transfer the constructed module to the caller.
  ///
  /// Deallocates owned qubits and registers and adds the entry return.
  /// The return values determine the entry function result types; an empty
  /// range produces a void entry. Quantum values cannot be returned by an
  /// entry function. QIR conversion generates its own execution status.
  /// The builder must not be used after finalization.
  ///
  /// @param returnValues Classical program outputs, if any.
  /// @return The constructed quantum program module.
  OwningOpRef<ModuleOp> finalize(ValueRange returnValues = {});

  /// Convenience method for building quantum programs.
  ///
  /// @param context The MLIR context to use for building the program
  /// @param buildFunc A function that takes a reference to a QCProgramBuilder
  /// and uses it to build the desired quantum program. The builder will be
  /// properly initialized before calling this function, and the resulting
  /// module will be finalized using the returned Values after this function
  /// completes.
  /// @return The module containing the quantum program built by buildFunc.
  static OwningOpRef<ModuleOp>
  build(MLIRContext* context,
        const function_ref<SmallVector<Value>(QCProgramBuilder&)>& buildFunc);

  /// Convenience method for building quantum programs with one return value.
  ///
  /// @param context The MLIR context to use for building the program
  /// @param buildFunc A function that takes a reference to a QCProgramBuilder
  /// and returns the single result value of the desired quantum program.
  /// @return The module containing the quantum program built by buildFunc.
  static OwningOpRef<ModuleOp>
  build(MLIRContext* context,
        const function_ref<Value(QCProgramBuilder&)>& buildFunc);

private:
  enum class AllocationMode : uint8_t { Unset, Static, Dynamic };

  OwningOpRef<ModuleOp> moduleOp_;

  // Keep the original order when deallocating the remaining qubits.
  struct {
    SmallVector<Value> order;
    DenseSet<Value> live;
  } allocatedQubits;

  void deallocateRemainingQubits();

  /// Track allocated memrefs for automatic deallocation
  SetVector<Value> allocatedQregs;

  /// Reuse each statically addressed qubit.
  DenseMap<uint64_t, Value> staticQubits;

  /// Check if the builder has been finalized
  void checkFinalized() const;

  /// Track whether static or dynamic qubit allocation is used.
  AllocationMode allocationMode = AllocationMode::Unset;

  /// Check allocation mode and placement.
  void ensureAllocationMode(AllocationMode requestedMode);
};
} // namespace qc
} // namespace mlir
