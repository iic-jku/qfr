// Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
// Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
// All rights reserved.
//
// SPDX-License-Identifier: MIT
//
// Licensed under the MIT License

#ifndef MLIR_DIALECT_QCO_IR_QCOOPS_TD
#define MLIR_DIALECT_QCO_IR_QCOOPS_TD

include "mqt/Dialect/MQT/Utils/DelayUnit.td"
include "mqt/Dialect/QCO/IR/QCODialect.td"
include "mqt/Dialect/QCO/IR/QCOInterfaces.td"
include "mqt/Dialect/QCO/IR/QCOTypes.td"

include "mlir/IR/EnumAttr.td"
include "mlir/IR/OpBase.td"
include "mlir/IR/SymbolInterfaces.td"
include "mlir/Interfaces/CallInterfaces.td"
include "mlir/Interfaces/ControlFlowInterfaces.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/Interfaces/MemorySlotInterfaces.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

//===----------------------------------------------------------------------===//
// Base Operation Classes
//===----------------------------------------------------------------------===//

class QCOOp<string mnemonic, list<Trait> traits = []>
    : Op<QCODialect, mnemonic, traits>;

//===----------------------------------------------------------------------===//
// Resource Operations
//===----------------------------------------------------------------------===//

def AllocOp : QCOOp<"alloc", [MemoryEffects<[MemAlloc]>]> {
  let summary = "Allocate a qubit dynamically";
  let description = [{
    Allocates a new qubit dynamically and returns an SSA value representing it.
    The qubit is initialized to the |0⟩ state.

    Example:
    ```mlir
    %q = qco.alloc : !qco.qubit
    ```
  }];

  let results = (outs QubitType:$result);
  let assemblyFormat = [{
    attr-dict `:` type($result)
  }];

  let builders = [OpBuilder<(ins), [{
            build($_builder, $_state, QubitType::get($_builder.getContext()));
        }]>];
}

def SinkOp : QCOOp<"sink", [MemoryEffects<[MemFree]>]> {
  let summary = "Consume a qubit value (end of lifetime)";
  let description = [{
        Consumes a qubit SSA value and marks the end of its lifetime.

        This operation is the canonical "sink" for QCO's linear ownership:
        every qubit value must be consumed exactly once on all paths.

        When converting back to QC (reference semantics), sinks corresponding to
        static qubits may be erased.

        Example:
        ```mlir
        qco.sink %q : !qco.qubit
        ```
    }];

  let arguments = (ins QubitType:$qubit);
  let assemblyFormat = "$qubit attr-dict `:` type($qubit)";
  let hasCanonicalizer = 1;
}

def StaticOp : QCOOp<"static", [Pure]> {
  let summary = "Retrieve a static qubit by index";
  let description = [{
        The `qco.static` operation produces an SSA value representing a qubit
        identified by a static index. This is useful for referring to fixed
        qubits in a quantum program or to hardware-mapped qubits. Give each
        index one definition in the entry block of the `mqt.entry_point`
        function. Pass its resulting qubit to any helper that needs it.

        Example:
        ```mlir
        %q = qco.static 0 : !qco.qubit
        ```
    }];

  let arguments = (ins ConfinedAttr<I64Attr, [IntNonNegative]>:$index);
  let results = (outs QubitType:$qubit);
  let assemblyFormat = "$index attr-dict `:` type($qubit)";
}

//===----------------------------------------------------------------------===//
// Measurement, Delay, and Reset Operations
//===----------------------------------------------------------------------===//

class SingleQubitWireOp<string mnemonic, list<Trait> traits = []>
    : QCOOp<mnemonic, !listconcat([WireOpInterface], traits)> {
  let extraClassDeclaration = [{
    Value getInputQubit(size_t i) { return getInputQubits()[i]; }
    OperandRange getInputQubits() { return getOperation()->getOperands(); }
    Value getOutputQubit(size_t i) { return getOutputQubits()[i]; }
    ResultRange getOutputQubits() { return getOperation()->getResults().take_front(1); }
    Value getInputForOutput(Value output) {
      return output == getQubitOut() ? getQubitIn() : Value{};
    }
    Value getOutputForInput(Value input) {
      return input == getQubitIn() ? getQubitOut() : Value{};
    }
  }];
}

def MeasureOp
    : SingleQubitWireOp<
          "measure", [Pure, DeclareOpInterfaceMethods<
                                OpAsmOpInterface, ["getAsmResultNames"]>]> {
  let summary = "Measure a qubit in the computational basis";
  let description = [{
        Measures a qubit in the computational (Z) basis, collapsing the state
        and returning both the output qubit and a classical bit result.

        Example:
        ```mlir
        %q_out, %result = qco.measure %q_in : !qco.qubit
        ```
    }];

  let arguments = (ins Arg<QubitType, "the qubit to measure">:$qubit_in);
  let results = (outs QubitType:$qubit_out, I1:$result);
  let assemblyFormat = [{
        $qubit_in `:` type($qubit_in) attr-dict
    }];
}

def DelayOp : SingleQubitWireOp<"delay", [SameOperandsAndResultType]> {
  let summary = "Idle a qubit for a constant duration";
  let description = [{
    The result continues the input wire after the specified idle interval.
    Gates on this wire must respect that interval. Independent wires can
    progress concurrently. Clock ticks (`dt`) use an unsigned 64-bit integer.
    SI durations use a finite, nonnegative floating-point value.
  }];
  let arguments = (ins Arg<QubitType, "the idle qubit", [MemWrite]>:$qubit_in,
      AnyAttrOf<[UI64Attr, F64Attr]>:$duration, MQT_DelayUnit:$unit);
  let results = (outs QubitType:$qubit_out);
  let assemblyFormat =
      "$qubit_in $duration $unit attr-dict `:` type($qubit_in)";
  let hasVerifier = 1;
}

def ResetOp : SingleQubitWireOp<"reset", [Idempotent, SameOperandsAndResultType,
                                          Pure]> {
  let summary = "Reset a qubit to |0⟩ state";
  let description = [{
        Resets a qubit to the |0⟩ state, regardless of its current state,
        and returns the reset qubit.

        Example:
        ```mlir
        %q_out = qco.reset %q_in : !qco.qubit
        ```
    }];

  let arguments = (ins Arg<QubitType, "the qubit to reset">:$qubit_in);
  let results = (outs QubitType:$qubit_out);
  let assemblyFormat = "$qubit_in attr-dict `:` type($qubit_in)";
  let hasFolder = 1;
}

//===----------------------------------------------------------------------===//
// Traits
//===----------------------------------------------------------------------===//

def QubitScope : NativeOpTrait<"QubitScope"> {
  let cppNamespace = "::mlir::qco";
}

class TargetAndParameterArityTrait<int T, int P>
    : ParamNativeOpTrait<"TargetAndParameterArityTrait",
                         !cast<string>(T)#", "#!cast<string>(P)> {
  let cppNamespace = "::mlir::qco";
}

def ZeroTargetOneParameter : TargetAndParameterArityTrait<0, 1>;
def OneTargetZeroParameter : TargetAndParameterArityTrait<1, 0>;
def OneTargetOneParameter : TargetAndParameterArityTrait<1, 1>;
def OneTargetTwoParameter : TargetAndParameterArityTrait<1, 2>;
def OneTargetThreeParameter : TargetAndParameterArityTrait<1, 3>;
def TwoTargetZeroParameter : TargetAndParameterArityTrait<2, 0>;
def TwoTargetOneParameter : TargetAndParameterArityTrait<2, 1>;
def TwoTargetTwoParameter : TargetAndParameterArityTrait<2, 2>;
def ThreeTargetZeroParameter : TargetAndParameterArityTrait<3, 0>;

//===----------------------------------------------------------------------===//
// Unitary Operations
//===----------------------------------------------------------------------===//

def GPhaseOp
    : QCOOp<"gphase", traits = [UnitaryOpInterface, ZeroTargetOneParameter,
                                MemoryEffects<[MemWrite]>]> {
  let summary = "Apply a global phase to the state";
  let description = [{
        Applies a global phase to the state.

        Constant angles must be finite and have magnitude at most 10000
        radians. Dynamic angles have the same runtime precondition.

        Example:
        ```mlir
        qco.gphase(%theta)
        ```
    }];

  let arguments = (ins Arg<F64, "the rotation angle theta in radians">:$theta);
  let assemblyFormat = "`(` $theta `)` attr-dict";

  let extraClassDeclaration = [{
    /// Populate explicit quantum simplification patterns.
    static void getOptimizationPatterns(::mlir::RewritePatternSet &patterns, ::mlir::MLIRContext *context);

        [[nodiscard]] static Matrix1x1 unitaryMatrix(double theta);
    }];

  let builders = [OpBuilder<(ins "const std::variant<double, Value>&":$theta)>];

  let hasVerifier = 1;
}

def IdOp
    : QCOOp<"id", traits = [UnitaryOpInterface, OneTargetZeroParameter, Pure]> {
  let summary = "Apply an Id gate to a qubit";
  let description = [{
        Applies an Id gate to a qubit and returns the transformed qubit.

        Example:
        ```mlir
        %q_out = qco.id %q_in : !qco.qubit
        ```
    }];

  let arguments = (ins Arg<QubitType, "the target qubit">:$qubit_in);
  let results = (outs QubitType:$qubit_out);
  let assemblyFormat = "$qubit_in attr-dict `:` type($qubit_in)";

  let extraClassDeclaration = [{
        [[nodiscard]] static Matrix2x2 getUnitaryMatrix();
    }];
}

def XOp
    : QCOOp<"x", traits = [UnitaryOpInterface, OneTargetZeroParameter, Pure]> {
  let summary = "Apply an X gate to a qubit";
  let description = [{
        Applies an X gate to a qubit and returns the transformed qubit.

        Example:
        ```mlir
        %q_out = qco.x %q_in : !qco.qubit
        ```
    }];

  let arguments = (ins Arg<QubitType, "the target qubit">:$qubit_in);
  let results = (outs QubitType:$qubit_out);
  let assemblyFormat = "$qubit_in attr-dict `:` type($qubit_in)";

  let extraClassDeclaration = [{
    /// Populate explicit quantum simplification patterns.
    static void getOptimizationPatterns(::mlir::RewritePatternSet &patterns, ::mlir::MLIRContext *context);

        [[nodiscard]] static Matrix2x2 getUnitaryMatrix();
    }];
}

def YOp
    : QCOOp<"y", traits = [UnitaryOpInterface, OneTargetZeroParameter, Pure]> {
  let summary = "Apply a Y gate to a qubit";
  let description = [{
        Applies a Y gate to a qubit and returns the transformed qubit.

        Example:
        ```mlir
        %q_out = qco.y %q_in : !qco.qubit
        ```
    }];

  let arguments = (ins Arg<QubitType, "the target qubit">:$qubit_in);
  let results = (outs QubitType:$qubit_out);
  let assemblyFormat = "$qubit_in attr-dict `:` type($qubit_in)";

  let extraClassDeclaration = [{
    /// Populate explicit quantum simplification patterns.
    static void getOptimizationPatterns(::mlir::RewritePatternSet &patterns, ::mlir::MLIRContext *context);

        [[nodiscard]] static Matrix2x2 getUnitaryMatrix();
    }];
}

def ZOp
    : QCOOp<"z", traits = [UnitaryOpInterface, OneTargetZeroParameter, Pure]> {
  let summary = "Apply a Z gate to a qubit";
  let description = [{
        Applies a Z gate to a qubit and returns the transformed qubit.

        Example:
        ```mlir
        %q_out = qco.z %q_in : !qco.qubit
        ```
    }];

  let arguments = (ins Arg<QubitType, "the target qubit">:$qubit_in);
  let results = (outs QubitType:$qubit_out);
  let assemblyFormat = "$qubit_in attr-dict `:` type($qubit_in)";

  let extraClassDeclaration = [{
    /// Populate explicit quantum simplification patterns.
    static void getOptimizationPatterns(::mlir::RewritePatternSet &patterns, ::mlir::MLIRContext *context);

        [[nodiscard]] static Matrix2x2 getUnitaryMatrix();
    }];
}

def HOp
    : QCOOp<"h", traits = [UnitaryOpInterface, OneTargetZeroParameter, Pure]> {
  let summary = "Apply a H gate to a qubit";
  let description = [{
        Applies a H gate to a qubit and returns the transformed qubit.

        Example:
        ```mlir
        %q_out = qco.h %q_in : !qco.qubit
        ```
    }];

  let arguments = (ins Arg<QubitType, "the target qubit">:$qubit_in);
  let results = (outs QubitType:$qubit_out);
  let assemblyFormat = "$qubit_in attr-dict `:` type($qubit_in)";

  let extraClassDeclaration = [{
    /// Populate explicit quantum simplification patterns.
    static void getOptimizationPatterns(::mlir::RewritePatternSet &patterns, ::mlir::MLIRContext *context);

        [[nodiscard]] static Matrix2x2 getUnitaryMatrix();
    }];
}

def SOp
    : QCOOp<"s", traits = [UnitaryOpInterface, OneTargetZeroParameter, Pure]> {
  let summary = "Apply an S gate to a qubit";
  let description = [{
        Applies an S gate to a qubit and returns the transformed qubit.

        Example:
        ```mlir
        %q_out = qco.s %q_in : !qco.qubit
        ```
    }];

  let arguments = (ins Arg<QubitType, "the target qubit">:$qubit_in);
  let results = (outs QubitType:$qubit_out);
  let assemblyFormat = "$qubit_in attr-dict `:` type($qubit_in)";

  let extraClassDeclaration = [{
    /// Populate explicit quantum simplification patterns.
    static void getOptimizationPatterns(::mlir::RewritePatternSet &patterns, ::mlir::MLIRContext *context);

        [[nodiscard]] static Matrix2x2 getUnitaryMatrix();
    }];
}

def SdgOp : QCOOp<"sdg",
                  traits = [UnitaryOpInterface, OneTargetZeroParameter, Pure]> {
  let summary = "Apply an Sdg gate to a qubit";
  let description = [{
        Applies an Sdg gate to a qubit and returns the transformed qubit.

        Example:
        ```mlir
        %q_out = qco.sdg %q_in : !qco.qubit
        ```
    }];

  let arguments = (ins Arg<QubitType, "the target qubit">:$qubit_in);
  let results = (outs QubitType:$qubit_out);
  let assemblyFormat = "$qubit_in attr-dict `:` type($qubit_in)";

  let extraClassDeclaration = [{
    /// Populate explicit quantum simplification patterns.
    static void getOptimizationPatterns(::mlir::RewritePatternSet &patterns, ::mlir::MLIRContext *context);

        [[nodiscard]] static Matrix2x2 getUnitaryMatrix();
    }];
}

def TOp
    : QCOOp<"t", traits = [UnitaryOpInterface, OneTargetZeroParameter, Pure]> {
  let summary = "Apply a T gate to a qubit";
  let description = [{
        Applies a T gate to a qubit and returns the transformed qubit.

        Example:
        ```mlir
        %q_out = qco.t %q_in : !qco.qubit
        ```
    }];

  let arguments = (ins Arg<QubitType, "the target qubit">:$qubit_in);
  let results = (outs QubitType:$qubit_out);
  let assemblyFormat = "$qubit_in attr-dict `:` type($qubit_in)";

  let extraClassDeclaration = [{
    /// Populate explicit quantum simplification patterns.
    static void getOptimizationPatterns(::mlir::RewritePatternSet &patterns, ::mlir::MLIRContext *context);

        [[nodiscard]] static Matrix2x2 getUnitaryMatrix();
    }];
}

def TdgOp : QCOOp<"tdg",
                  traits = [UnitaryOpInterface, OneTargetZeroParameter, Pure]> {
  let summary = "Apply a Tdg gate to a qubit";
  let description = [{
        Applies a Tdg gate to a qubit and returns the transformed qubit.

        Example:
        ```mlir
        %q_out = qco.tdg %q_in : !qco.qubit
        ```
    }];

  let arguments = (ins Arg<QubitType, "the target qubit">:$qubit_in);
  let results = (outs QubitType:$qubit_out);
  let assemblyFormat = "$qubit_in attr-dict `:` type($qubit_in)";

  let extraClassDeclaration = [{
    /// Populate explicit quantum simplification patterns.
    static void getOptimizationPatterns(::mlir::RewritePatternSet &patterns, ::mlir::MLIRContext *context);

        [[nodiscard]] static Matrix2x2 getUnitaryMatrix();
    }];
}

def SXOp
    : QCOOp<"sx", traits = [UnitaryOpInterface, OneTargetZeroParameter, Pure]> {
  let summary = "Apply an SX gate to a qubit";
  let description = [{
        Applies an SX gate to a qubit and returns the transformed qubit.

        Example:
        ```mlir
        %q_out = qco.sx %q_in : !qco.qubit
        ```
    }];

  let arguments = (ins Arg<QubitType, "the target qubit">:$qubit_in);
  let results = (outs QubitType:$qubit_out);
  let assemblyFormat = "$qubit_in attr-dict `:` type($qubit_in)";

  let extraClassDeclaration = [{
    /// Populate explicit quantum simplification patterns.
    static void getOptimizationPatterns(::mlir::RewritePatternSet &patterns, ::mlir::MLIRContext *context);

        [[nodiscard]] static Matrix2x2 getUnitaryMatrix();
    }];
}

def SXdgOp : QCOOp<"sxdg", traits = [UnitaryOpInterface, OneTargetZeroParameter,
                                     Pure]> {
  let summary = "Apply an SXdg gate to a qubit";
  let description = [{
        Applies an SXdg gate to a qubit and returns the transformed qubit.

        Example:
        ```mlir
        %q_out = qco.sxdg %q_in : !qco.qubit
        ```
    }];

  let arguments = (ins Arg<QubitType, "the target qubit">:$qubit_in);
  let results = (outs QubitType:$qubit_out);
  let assemblyFormat = "$qubit_in attr-dict `:` type($qubit_in)";

  let extraClassDeclaration = [{
    /// Populate explicit quantum simplification patterns.
    static void getOptimizationPatterns(::mlir::RewritePatternSet &patterns, ::mlir::MLIRContext *context);

        [[nodiscard]] static Matrix2x2 getUnitaryMatrix();
    }];
}

def RXOp
    : QCOOp<"rx", traits = [UnitaryOpInterface, OneTargetOneParameter, Pure]> {
  let summary = "Apply an RX gate to a qubit";
  let description = [{
        Applies an RX gate to a qubit and returns the transformed qubit.

        Example:
        ```mlir
        %q_out = qco.rx(%theta) %q_in : !qco.qubit
        ```
    }];

  let arguments = (ins Arg<QubitType, "the target qubit">:$qubit_in,
      Arg<F64, "the rotation angle theta in radians">:$theta);
  let results = (outs QubitType:$qubit_out);
  let assemblyFormat = "`(` $theta `)` $qubit_in attr-dict `:` type($qubit_in)";

  let extraClassDeclaration = [{
    /// Populate explicit quantum simplification patterns.
    static void getOptimizationPatterns(::mlir::RewritePatternSet &patterns, ::mlir::MLIRContext *context);

        [[nodiscard]] static Matrix2x2 unitaryMatrix(double theta);
    }];

  let builders = [OpBuilder<(ins "Value":$qubit_in,
      "const std::variant<double, Value>&":$theta)>];
}

def RYOp
    : QCOOp<"ry", traits = [UnitaryOpInterface, OneTargetOneParameter, Pure]> {
  let summary = "Apply an RY gate to a qubit";
  let description = [{
        Applies an RY gate to a qubit and returns the transformed qubit.

        Example:
        ```mlir
        %q_out = qco.ry(%theta) %q_in : !qco.qubit
        ```
    }];

  let arguments = (ins Arg<QubitType, "the target qubit">:$qubit_in,
      Arg<F64, "the rotation angle theta in radians">:$theta);
  let results = (outs QubitType:$qubit_out);
  let assemblyFormat = "`(` $theta `)` $qubit_in attr-dict `:` type($qubit_in)";

  let extraClassDeclaration = [{
    /// Populate explicit quantum simplification patterns.
    static void getOptimizationPatterns(::mlir::RewritePatternSet &patterns, ::mlir::MLIRContext *context);

        [[nodiscard]] static Matrix2x2 unitaryMatrix(double theta);
    }];

  let builders = [OpBuilder<(ins "Value":$qubit_in,
      "const std::variant<double, Value>&":$theta)>];
}

def RZOp
    : QCOOp<"rz", traits = [UnitaryOpInterface, OneTargetOneParameter, Pure]> {
  let summary = "Apply an RZ gate to a qubit";
  let description = [{
        Applies an RZ gate to a qubit and returns the transformed qubit.

        Example:
        ```mlir
        %q_out = qco.rz(%theta) %q_in : !qco.qubit
        ```
    }];

  let arguments = (ins Arg<QubitType, "the target qubit">:$qubit_in,
      Arg<F64, "the rotation angle theta in radians">:$theta);
  let results = (outs QubitType:$qubit_out);
  let assemblyFormat = "`(` $theta `)` $qubit_in attr-dict `:` type($qubit_in)";

  let extraClassDeclaration = [{
    /// Populate explicit quantum simplification patterns.
    static void getOptimizationPatterns(::mlir::RewritePatternSet &patterns, ::mlir::MLIRContext *context);

        [[nodiscard]] static Matrix2x2 unitaryMatrix(double theta);
    }];

  let builders = [OpBuilder<(ins "Value":$qubit_in,
      "const std::variant<double, Value>&":$theta)>];
}

def POp
    : QCOOp<"p", traits = [UnitaryOpInterface, OneTargetOneParameter, Pure]> {
  let summary = "Apply a P gate to a qubit";
  let description = [{
        Applies a P gate to a qubit and returns the transformed qubit.

        Example:
        ```mlir
        %q_out = qco.p(%theta) %q_in : !qco.qubit
        ```
    }];

  let arguments = (ins Arg<QubitType, "the target qubit">:$qubit_in,
      Arg<F64, "the rotation angle theta in radians">:$theta);
  let results = (outs QubitType:$qubit_out);
  let assemblyFormat = "`(` $theta `)` $qubit_in attr-dict `:` type($qubit_in)";

  let extraClassDeclaration = [{
    /// Populate explicit quantum simplification patterns.
    static void getOptimizationPatterns(::mlir::RewritePatternSet &patterns, ::mlir::MLIRContext *context);

        [[nodiscard]] static Matrix2x2 unitaryMatrix(double theta);
    }];

  let builders = [OpBuilder<(ins "Value":$qubit_in,
      "const std::variant<double, Value>&":$theta)>];
}

def ROp
    : QCOOp<"r", traits = [UnitaryOpInterface, OneTargetTwoParameter, Pure]> {
  let summary = "Apply an R gate to a qubit";
  let description = [{
        Applies an R gate to a qubit and returns the transformed qubit.

        Example:
        ```mlir
        %q_out = qco.r(%theta, %phi) %q_in : !qco.qubit
        ```
    }];

  let arguments = (ins Arg<QubitType, "the target qubit">:$qubit_in,
      Arg<F64, "the rotation angle theta in radians">:$theta,
      Arg<F64, "the rotation angle phi in radians">:$phi);
  let results = (outs QubitType:$qubit_out);
  let assemblyFormat = "`(` $theta `,` $phi `)` $qubit_in attr-dict `:` "
                       "type($qubit_in)";

  let extraClassDeclaration = [{
    /// Populate explicit quantum simplification patterns.
    static void getOptimizationPatterns(::mlir::RewritePatternSet &patterns, ::mlir::MLIRContext *context);

        [[nodiscard]] static Matrix2x2 unitaryMatrix(double theta, double phi);
    }];

  let builders = [OpBuilder<(ins "Value":$qubit_in,
      "const std::variant<double, Value>&":$theta,
      "const std::variant<double, Value>&":$phi)>];
}

def U2Op
    : QCOOp<"u2", traits = [UnitaryOpInterface, OneTargetTwoParameter, Pure]> {
  let summary = "Apply a U2 gate to a qubit";
  let description = [{
        Applies a U2 gate to a qubit and returns the transformed qubit.

        Example:
        ```mlir
        %q_out = qco.u2(%phi, %lambda) %q_in : !qco.qubit
        ```
    }];

  let arguments = (ins Arg<QubitType, "the target qubit">:$qubit_in,
      Arg<F64, "the rotation angle phi in radians">:$phi,
      Arg<F64, "the rotation angle lambda in radians">:$lambda);
  let results = (outs QubitType:$qubit_out);
  let assemblyFormat = "`(` $phi `,` $lambda `)` $qubit_in attr-dict `:` "
                       "type($qubit_in)";

  let extraClassDeclaration = [{
    /// Populate explicit quantum simplification patterns.
    static void getOptimizationPatterns(::mlir::RewritePatternSet &patterns, ::mlir::MLIRContext *context);

        [[nodiscard]] static Matrix2x2 unitaryMatrix(double phi, double lambda);
    }];

  let builders = [OpBuilder<(ins "Value":$qubit_in,
      "const std::variant<double, Value>&":$phi,
      "const std::variant<double, Value>&":$lambda)>];
}

def UOp
    : QCOOp<"u", traits = [UnitaryOpInterface, OneTargetThreeParameter, Pure]> {
  let summary = "Apply a U gate to a qubit";
  let description = [{
        Applies a U gate to a qubit and returns the transformed qubit.

        Example:
        ```mlir
        %q_out = qco.u(%theta, %phi, %lambda) %q_in : !qco.qubit
        ```
    }];

  let arguments = (ins Arg<QubitType, "the target qubit">:$qubit_in,
      Arg<F64, "the rotation angle theta in radians">:$theta,
      Arg<F64, "the rotation angle phi in radians">:$phi,
      Arg<F64, "the rotation angle lambda in radians">:$lambda);
  let results = (outs QubitType:$qubit_out);
  let assemblyFormat = "`(` $theta `,` $phi `,` $lambda `)` $qubit_in "
                       "attr-dict `:` type($qubit_in)";

  let extraClassDeclaration = [{
    /// Populate explicit quantum simplification patterns.
    static void getOptimizationPatterns(::mlir::RewritePatternSet &patterns, ::mlir::MLIRContext *context);

        [[nodiscard]] static Matrix2x2 unitaryMatrix(double theta, double phi,
                                                     double lambda);
    }];

  let builders = [OpBuilder<(ins "Value":$qubit_in,
      "const std::variant<double, Value>&":$theta,
      "const std::variant<double, Value>&":$phi,
      "const std::variant<double, Value>&":$lambda)>];
}

def SWAPOp : QCOOp<"swap", traits = [UnitaryOpInterface, TwoTargetZeroParameter,
                                     Pure]> {
  let summary = "Apply a SWAP gate to two qubits";
  let description = [{
        Applies a SWAP gate to two qubits and returns the transformed qubits.

        Example:
        ```mlir
        %q0_out, %q1_out = qco.swap %q0_in, %q1_in : !qco.qubit, !qco.qubit
        ```
    }];

  let arguments = (ins Arg<QubitType, "the first target qubit">:$qubit0_in,
      Arg<QubitType, "the second target qubit">:$qubit1_in);
  let results = (outs QubitType:$qubit0_out, QubitType:$qubit1_out);
  let assemblyFormat =
      "$qubit0_in `,` $qubit1_in attr-dict `:` type($qubit0_in) `,` "
      "type($qubit1_in)";

  let extraClassDeclaration = [{
    /// Populate explicit quantum simplification patterns.
    static void getOptimizationPatterns(::mlir::RewritePatternSet &patterns, ::mlir::MLIRContext *context);

        [[nodiscard]] static Matrix4x4 getUnitaryMatrix();
    }];
}

def iSWAPOp : QCOOp<"iswap", traits = [UnitaryOpInterface,
                                       TwoTargetZeroParameter, Pure]> {
  let summary = "Apply a iSWAP gate to two qubits";
  let description = [{
        Applies a iSWAP gate to two qubits and returns the transformed qubits.

        Example:
        ```mlir
        %q0_out, %q1_out = qco.iswap %q0_in, %q1_in : !qco.qubit, !qco.qubit
        ```
    }];

  let arguments = (ins Arg<QubitType, "the first target qubit">:$qubit0_in,
      Arg<QubitType, "the second target qubit">:$qubit1_in);
  let results = (outs QubitType:$qubit0_out, QubitType:$qubit1_out);
  let assemblyFormat =
      "$qubit0_in `,` $qubit1_in attr-dict `:` type($qubit0_in) `,` "
      "type($qubit1_in)";

  let extraClassDeclaration = [{
        [[nodiscard]] static Matrix4x4 getUnitaryMatrix();
    }];
}

def DCXOp : QCOOp<"dcx",
                  traits = [UnitaryOpInterface, TwoTargetZeroParameter, Pure]> {
  let summary = "Apply a DCX gate to two qubits";
  let description = [{
        Applies a DCX gate to two qubits and returns the transformed qubits.

        Example:
        ```mlir
        %q0_out, %q1_out = qco.dcx %q0_in, %q1_in : !qco.qubit, !qco.qubit
        ```
    }];

  let arguments = (ins Arg<QubitType, "the first target qubit">:$qubit0_in,
      Arg<QubitType, "the second target qubit">:$qubit1_in);
  let results = (outs QubitType:$qubit0_out, QubitType:$qubit1_out);
  let assemblyFormat =
      "$qubit0_in `,` $qubit1_in attr-dict `:` type($qubit0_in) `,` "
      "type($qubit1_in)";

  let extraClassDeclaration = [{
    /// Populate explicit quantum simplification patterns.
    static void getOptimizationPatterns(::mlir::RewritePatternSet &patterns, ::mlir::MLIRContext *context);

        [[nodiscard]] static Matrix4x4 getUnitaryMatrix();
    }];
}

def ECROp : QCOOp<"ecr",
                  traits = [UnitaryOpInterface, TwoTargetZeroParameter, Pure]> {
  let summary = "Apply an ECR gate to two qubits";
  let description = [{
        Applies an ECR gate to two qubits and returns the transformed qubits.

        Example:
        ```mlir
        %q0_out, %q1_out = qco.ecr %q0_in, %q1_in : !qco.qubit, !qco.qubit
        ```
    }];

  let arguments = (ins Arg<QubitType, "the first target qubit">:$qubit0_in,
      Arg<QubitType, "the second target qubit">:$qubit1_in);
  let results = (outs QubitType:$qubit0_out, QubitType:$qubit1_out);
  let assemblyFormat =
      "$qubit0_in `,` $qubit1_in attr-dict `:` type($qubit0_in) `,` "
      "type($qubit1_in)";

  let extraClassDeclaration = [{
    /// Populate explicit quantum simplification patterns.
    static void getOptimizationPatterns(::mlir::RewritePatternSet &patterns, ::mlir::MLIRContext *context);

        [[nodiscard]] static Matrix4x4 getUnitaryMatrix();
    }];
}

def RXXOp
    : QCOOp<"rxx", traits = [UnitaryOpInterface, TwoTargetOneParameter, Pure]> {
  let summary = "Apply an RXX gate to two qubits";
  let description = [{
        Applies an RXX gate to two qubits and returns the transformed qubits.

        Example:
        ```mlir
        %q0_out, %q1_out = qco.rxx(%theta) %q0_in, %q1_in : !qco.qubit, !qco.qubit
        ```
    }];

  let arguments = (ins Arg<QubitType, "the first target qubit">:$qubit0_in,
      Arg<QubitType, "the second target qubit">:$qubit1_in,
      Arg<F64, "the rotation angle theta in radians">:$theta);
  let results = (outs QubitType:$qubit0_out, QubitType:$qubit1_out);
  let assemblyFormat =
      "`(` $theta `)` $qubit0_in `,` $qubit1_in attr-dict `:` type($qubit0_in) "
      "`,` type($qubit1_in)";

  let extraClassDeclaration = [{
    /// Populate explicit quantum simplification patterns.
    static void getOptimizationPatterns(::mlir::RewritePatternSet &patterns, ::mlir::MLIRContext *context);

        [[nodiscard]] static Matrix4x4 unitaryMatrix(double theta);
    }];

  let builders = [OpBuilder<(ins "Value":$qubit0_in, "Value":$qubit1_in,
      "const std::variant<double, Value>&":$theta)>];
}

def RYYOp
    : QCOOp<"ryy", traits = [UnitaryOpInterface, TwoTargetOneParameter, Pure]> {
  let summary = "Apply an RYY gate to two qubits";
  let description = [{
        Applies an RYY gate to two qubits and returns the transformed qubits.

        Example:
        ```mlir
        %q0_out, %q1_out = qco.ryy(%theta) %q0_in, %q1_in : !qco.qubit, !qco.qubit
        ```
    }];

  let arguments = (ins Arg<QubitType, "the first target qubit">:$qubit0_in,
      Arg<QubitType, "the second target qubit">:$qubit1_in,
      Arg<F64, "the rotation angle theta in radians">:$theta);
  let results = (outs QubitType:$qubit0_out, QubitType:$qubit1_out);
  let assemblyFormat =
      "`(` $theta `)` $qubit0_in `,` $qubit1_in attr-dict `:` type($qubit0_in) "
      "`,` type($qubit1_in)";

  let extraClassDeclaration = [{
    /// Populate explicit quantum simplification patterns.
    static void getOptimizationPatterns(::mlir::RewritePatternSet &patterns, ::mlir::MLIRContext *context);

        [[nodiscard]] static Matrix4x4 unitaryMatrix(double theta);
    }];

  let builders = [OpBuilder<(ins "Value":$qubit0_in, "Value":$qubit1_in,
      "const std::variant<double, Value>&":$theta)>];
}

def RZXOp
    : QCOOp<"rzx", traits = [UnitaryOpInterface, TwoTargetOneParameter, Pure]> {
  let summary = "Apply an RZX gate to two qubits";
  let description = [{
        Applies an RZX gate to two qubits and returns the transformed qubits.

        Example:
        ```mlir
        %q0_out, %q1_out = qco.rzx(%theta) %q0_in, %q1_in : !qco.qubit, !qco.qubit
        ```
    }];

  let arguments = (ins Arg<QubitType, "the first target qubit">:$qubit0_in,
      Arg<QubitType, "the second target qubit">:$qubit1_in,
      Arg<F64, "the rotation angle theta in radians">:$theta);
  let results = (outs QubitType:$qubit0_out, QubitType:$qubit1_out);
  let assemblyFormat =
      "`(` $theta `)` $qubit0_in `,` $qubit1_in attr-dict `:` type($qubit0_in) "
      "`,` type($qubit1_in)";

  let extraClassDeclaration = [{
    /// Populate explicit quantum simplification patterns.
    static void getOptimizationPatterns(::mlir::RewritePatternSet &patterns, ::mlir::MLIRContext *context);

        [[nodiscard]] static Matrix4x4 unitaryMatrix(double theta);
    }];

  let builders = [OpBuilder<(ins "Value":$qubit0_in, "Value":$qubit1_in,
      "const std::variant<double, Value>&":$theta)>];
}

def RZZOp
    : QCOOp<"rzz", traits = [UnitaryOpInterface, TwoTargetOneParameter, Pure]> {
  let summary = "Apply an RZZ gate to two qubits";
  let description = [{
        Applies an RZZ gate to two qubits and returns the transformed qubits.

        Example:
        ```mlir
        %q0_out, %q1_out = qco.rzz(%theta) %q0_in, %q1_in : !qco.qubit, !qco.qubit
        ```
    }];

  let arguments = (ins Arg<QubitType, "the first target qubit">:$qubit0_in,
      Arg<QubitType, "the second target qubit">:$qubit1_in,
      Arg<F64, "the rotation angle theta in radians">:$theta);
  let results = (outs QubitType:$qubit0_out, QubitType:$qubit1_out);
  let assemblyFormat =
      "`(` $theta `)` $qubit0_in `,` $qubit1_in attr-dict `:` type($qubit0_in) "
      "`,` type($qubit1_in)";

  let extraClassDeclaration = [{
    /// Populate explicit quantum simplification patterns.
    static void getOptimizationPatterns(::mlir::RewritePatternSet &patterns, ::mlir::MLIRContext *context);

        [[nodiscard]] static Matrix4x4 unitaryMatrix(double theta);
    }];

  let builders = [OpBuilder<(ins "Value":$qubit0_in, "Value":$qubit1_in,
      "const std::variant<double, Value>&":$theta)>];
}

def XXPlusYYOp : QCOOp<"xx_plus_yy", traits = [UnitaryOpInterface,
                                               TwoTargetTwoParameter, Pure]> {
  let summary = "Apply an XX+YY gate to two qubits";
  let description = [{
        Applies an XX+YY gate to two qubits and returns the transformed qubits.

        Example:
        ```mlir
        %q0_out, %q1_out = qco.xx_plus_yy(%theta, %beta) %q0_in, %q1_in : !qco.qubit, !qco.qubit
        ```
    }];

  let arguments = (ins Arg<QubitType, "the first target qubit">:$qubit0_in,
      Arg<QubitType, "the second target qubit">:$qubit1_in,
      Arg<F64, "the rotation angle theta in radians">:$theta,
      Arg<F64, "the rotation angle beta in radians">:$beta);
  let results = (outs QubitType:$qubit0_out, QubitType:$qubit1_out);
  let assemblyFormat = "`(` $theta `,` $beta `)` $qubit0_in `,` $qubit1_in "
                       "attr-dict `:` type($qubit0_in) `,` type($qubit1_in)";

  let extraClassDeclaration = [{
    /// Populate explicit quantum simplification patterns.
    static void getOptimizationPatterns(::mlir::RewritePatternSet &patterns, ::mlir::MLIRContext *context);

        [[nodiscard]] static Matrix4x4 unitaryMatrix(double theta, double beta);
    }];

  let builders = [OpBuilder<(ins "Value":$qubit0_in, "Value":$qubit1_in,
      "const std::variant<double, Value>&":$theta,
      "const std::variant<double, Value>&":$beta)>];
}

def XXMinusYYOp : QCOOp<"xx_minus_yy", traits = [UnitaryOpInterface,
                                                 TwoTargetTwoParameter, Pure]> {
  let summary = "Apply an XX-YY gate to two qubits";
  let description = [{
        Applies an XX-YY gate to two qubits and returns the transformed qubits.

        Example:
        ```mlir
        %q0_out, %q1_out = qco.xx_minus_yy(%theta, %beta) %q0_in, %q1_in : !qco.qubit, !qco.qubit
        ```
    }];

  let arguments = (ins Arg<QubitType, "the first target qubit">:$qubit0_in,
      Arg<QubitType, "the second target qubit">:$qubit1_in,
      Arg<F64, "the rotation angle theta in radians">:$theta,
      Arg<F64, "the rotation angle beta in radians">:$beta);
  let results = (outs QubitType:$qubit0_out, QubitType:$qubit1_out);
  let assemblyFormat = "`(` $theta `,` $beta `)` $qubit0_in `,` $qubit1_in "
                       "attr-dict `:` type($qubit0_in) `,` type($qubit1_in)";

  let extraClassDeclaration = [{
    /// Populate explicit quantum simplification patterns.
    static void getOptimizationPatterns(::mlir::RewritePatternSet &patterns, ::mlir::MLIRContext *context);

        [[nodiscard]] static Matrix4x4 unitaryMatrix(double theta, double beta);
    }];

  let builders = [OpBuilder<(ins "Value":$qubit0_in, "Value":$qubit1_in,
      "const std::variant<double, Value>&":$theta,
      "const std::variant<double, Value>&":$beta)>];
}

def RCCXOp : QCOOp<"rccx", traits = [UnitaryOpInterface,
                                     ThreeTargetZeroParameter, Pure]> {
  let summary = "Apply a relative-phase CCX gate to three qubits";
  let description = [{
        Applies a relative-phase CCX (`RCCX`) gate to three qubits and returns the
        transformed qubits.

        Example:
        ```mlir
        %q0_out, %q1_out, %q2_out = qco.rccx %q0_in, %q1_in, %q2_in : !qco.qubit, !qco.qubit, !qco.qubit
        ```
    }];

  let arguments = (ins Arg<QubitType, "the first target qubit">:$qubit0_in,
      Arg<QubitType, "the second target qubit">:$qubit1_in,
      Arg<QubitType, "the third target qubit">:$qubit2_in);
  let results = (outs QubitType:$qubit0_out, QubitType:$qubit1_out,
      QubitType:$qubit2_out);
  let assemblyFormat =
      "$qubit0_in `,` $qubit1_in `,` $qubit2_in attr-dict `:` type($qubit0_in) "
      "`,` type($qubit1_in) `,` type($qubit2_in)";

  let extraClassDeclaration = [{
    /// Populate explicit quantum simplification patterns.
    static void getOptimizationPatterns(::mlir::RewritePatternSet &patterns, ::mlir::MLIRContext *context);

        [[nodiscard]] static Matrix8x8 getUnitaryMatrix();
    }];
}

def UnitaryOp
    : QCOOp<"unitary", traits = [UnitaryOpInterface, Pure,
                                 RangedTypesMatchWith<
                                     "input and output qubit types match",
                                     "qubits_in", "qubits_out", "$_self">]> {
  let summary = "Apply an explicitly represented unitary matrix";
  let description = [{
        Applies a dense unitary matrix and returns the transformed qubits. The
        matrix is stored in row-major order as a square rank-two tensor of
        `complex<f64>` values. Its side length must be `2^n`, where `n` is the
        number of input qubits. Operand 0 labels the most-significant basis bit;
        the last operand labels the least-significant bit. The deterministic
        matrix verifier supports one to eight qubits and checks `U^dagger U`
        entry-wise with absolute tolerance `1e-10`.

        Example:
        ```mlir
        %q_out = qco.unitary dense<[[(0.0,0.0), (1.0,0.0)],
                                    [(1.0,0.0), (0.0,0.0)]]>
            : tensor<2x2xcomplex<f64>> %q_in
            : !qco.qubit
        ```
    }];

  let arguments = (ins ElementsAttr:$matrix,
      Arg<Variadic<QubitType>, "the input qubits">:$qubits_in);
  let results = (outs Variadic<QubitType>:$qubits_out);
  let assemblyFormat = "$matrix $qubits_in attr-dict `:` type($qubits_in)";

  let extraClassDeclaration = [{
        size_t getNumQubits() { return getNumTargets(); }
        size_t getNumTargets() { return getQubitsIn().size(); }
        static size_t getNumControls() { return 0; }
        Value getInputQubit(size_t i) { return getInputTarget(i); }
        OperandRange getInputQubits() { return getQubitsIn(); }
        OperandRange getInputTargets() { return getInputQubits(); }
        Value getOutputQubit(size_t i) { return getOutputTarget(i); }
        ResultRange getOutputQubits() { return getQubitsOut(); }
        Value getInputTarget(size_t i) { return getQubitsIn()[i]; }
        Value getOutputTarget(size_t i) { return getQubitsOut()[i]; }
        static Value getInputControl(size_t i) { llvm::reportFatalUsageError("UnitaryOp cannot be controlled directly"); }
        static OperandRange getInputControls() { return {nullptr, 0}; }
        static Value getOutputControl(size_t i) { llvm::reportFatalUsageError("UnitaryOp cannot be controlled directly"); }
        static ResultRange getOutputControls() { return {nullptr, 0}; }
        ResultRange getOutputTargets() { return getOutputQubits(); }
        Value getInputForOutput(Value output);
        Value getOutputForInput(Value input);
        static size_t getNumParams() { return 0; }
        static Value getParameter(size_t i) { llvm::reportFatalUsageError("UnitaryOp has no parameters"); }
        static OperandRange getParameters() { return {nullptr, 0}; }
        [[nodiscard]] static bool hasCompileTimeKnownUnitaryMatrix() { return true; }
        [[nodiscard]] DynamicMatrix getUnitaryMatrix();
    }];

  let builders = [OpBuilder<(ins "ValueRange":$qubits,
      "ElementsAttr":$matrix)>];

  let hasVerifier = 1;
}

def BarrierOp
    : QCOOp<"barrier", traits = [UnitaryOpInterface, Pure,
                                 RangedTypesMatchWith<
                                     "input and output qubit types match",
                                     "qubits_in", "qubits_out", "$_self">]> {
  let summary = "Apply a barrier operation to a set of qubits";
  let description = [{
        Marks a barrier and transfers ownership of the input qubits to the results
        without changing their quantum state.

        Example:
        ```mlir
        %q_out = qco.barrier %q_in : !qco.qubit
        ```
    }];

  let arguments = (ins Arg<Variadic<QubitType>, "the target qubits">:$qubits_in,
      OptionalAttr<StrAttr>:$label);
  let results = (outs Variadic<QubitType>:$qubits_out);
  let assemblyFormat = "$qubits_in attr-dict `:` type($qubits_in)";

  let extraClassDeclaration = [{
        size_t getNumQubits() { return getNumTargets(); }
        size_t getNumTargets() { return getQubitsIn().size(); }
        static size_t getNumControls() { return 0; }
        Value getInputQubit(size_t i) { return getInputTarget(i); }
        OperandRange getInputQubits() { return getQubitsIn(); }
        OperandRange getInputTargets() { return getInputQubits(); }
        Value getOutputQubit(size_t i) { return getOutputTarget(i); }
        ResultRange getOutputQubits() { return getQubitsOut(); }
        Value getInputTarget(size_t i) { return getQubitsIn()[i]; }
        Value getOutputTarget(size_t i) { return getQubitsOut()[i]; }
        static Value getInputControl(size_t i) { llvm::reportFatalUsageError("BarrierOp cannot be controlled"); }
        static OperandRange getInputControls() { return {nullptr, 0}; }
        static Value getOutputControl(size_t i) { llvm::reportFatalUsageError("BarrierOp cannot be controlled"); }
        static ResultRange getOutputControls() { return {nullptr, 0}; }
        ResultRange getOutputTargets() { return getOutputQubits(); }
        Value getInputForOutput(Value output);
        Value getOutputForInput(Value input);
        static size_t getNumParams() { return 0; }
        static Value getParameter(size_t i) { llvm::reportFatalUsageError("BarrierOp has no parameters"); }
        static OperandRange getParameters() { return {nullptr, 0}; }
        [[nodiscard]] bool hasCompileTimeKnownUnitaryMatrix() const { return true; }
        [[nodiscard]] DynamicMatrix getUnitaryMatrix();
    }];

  let builders = [OpBuilder<(ins "ValueRange":$qubits,
      CArg<"StringAttr", "{}">:$label)>];

  let hasCanonicalizer = 1;
  let hasVerifier = 1;
}

def CallOp
    : QCOOp<"call", traits = [CallOpInterface, UnitaryOpInterface,
                              DeclareOpInterfaceMethods<SymbolUserOpInterface>,
                              MemoryEffects<[MemWrite]>]> {
  let summary = "Call a unitary QCO function";
  let description = [{
    Calls a private `func.func` marked with `mqt.unitary`. Parameters precede
    qubit operands. Each qubit result continues the corresponding qubit input.
    Calls conservatively carry a write effect and are not speculatable.
    Module-level analyses may prove more precise effects for individual
    optimizations. Generic effect queries do not inspect other function bodies.

    Example:
    ```mlir
    %q1 = qco.call @rotate(%theta, %q0)
        : (f64, !qco.qubit) -> !qco.qubit
    ```
  }];

  let arguments = (ins FlatSymbolRefAttr:$callee, Variadic<AnyType>:$operands,
      OptionalAttr<DictArrayAttr>:$arg_attrs,
      OptionalAttr<DictArrayAttr>:$res_attrs);
  let results = (outs Variadic<QubitType>:$qubits_out);
  let assemblyFormat = [{
    $callee `(` $operands `)` attr-dict `:`
    functional-type($operands, $qubits_out)
  }];

  let builders = [OpBuilder<(ins "FlatSymbolRefAttr":$callee,
      "ValueRange":$operands)>];

  let hasVerifier = 1;

  let extraClassDeclaration = [{
    size_t getNumQubits() { return getQubitsOut().size(); }
    size_t getNumTargets() { return getNumQubits(); }
    static size_t getNumControls() { return 0; }
    Value getInputQubit(size_t i) { return getInputTarget(i); }
    OperandRange getInputQubits();
    Value getOutputQubit(size_t i) { return getOutputTarget(i); }
    ResultRange getOutputQubits() { return getQubitsOut(); }
    Value getInputTarget(size_t i) { return getInputQubits()[i]; }
    OperandRange getInputTargets() { return getInputQubits(); }
    Value getOutputTarget(size_t i) { return getQubitsOut()[i]; }
    ResultRange getOutputTargets() { return getQubitsOut(); }
    static Value getInputControl(size_t i) {
      llvm::reportFatalUsageError("CallOp does not have controls");
    }
    static OperandRange getInputControls() { return {nullptr, 0}; }
    static Value getOutputControl(size_t i) {
      llvm::reportFatalUsageError("CallOp does not have controls");
    }
    static ResultRange getOutputControls() { return {nullptr, 0}; }
    Value getInputForOutput(Value output);
    Value getOutputForInput(Value input);
    size_t getNumParams();
    Value getParameter(size_t i) { return getParameters()[i]; }
    OperandRange getParameters();
    StringRef getBaseSymbol() { return getCallee(); }
    static bool hasCompileTimeKnownUnitaryMatrix() { return false; }
    static std::optional<DynamicMatrix> getUnitaryMatrix() {
      return std::nullopt;
    }

    ::mlir::Operation::operand_range getArgOperands() { return getOperands(); }
    MutableOperandRange getArgOperandsMutable() { return getOperandsMutable(); }
    ::mlir::CallInterfaceCallable getCallableForCallee() {
      return getCalleeAttr();
    }
    void setCalleeFromCallable(::mlir::CallInterfaceCallable callee) {
      setCalleeAttr(cast<FlatSymbolRefAttr>(cast<SymbolRefAttr>(callee)));
    }
  }];
}

//===----------------------------------------------------------------------===//
// Modifiers
//===----------------------------------------------------------------------===//

def YieldOp
    : QCOOp<"yield", traits = [Terminator, ReturnLike, Pure,
                               ParentOneOf<["CtrlOp", "IfOp", "IndexSwitchOp",
                                            "InvOp", "PowOp"]>]> {
  let summary = "Yield values from a QCO region";
  let description = [{
        Terminates a QCO region. Modifier regions yield their transformed qubits
        in body-argument order: following each yielded qubit through unitary
        input/output ties must reach the argument at the same position. Wire
        permutations must be expressed with gates, not by reordering yields.
        `qco.if` and `qco.index_switch` regions may additionally yield
        ordinary classical SSA values before their transformed linear values.
        The operands must match the expected output signature of the parent
        operation.

        Example:
        ```mlir
        %res_ctrl, %res_tgt:2 = qco.ctrl(%ctrl) targets(%a0 = %q0, %a1 = %q1) {
            %a0_1, %a1_1 = qco.swap %a0, %a1 : !qco.qubit, !qco.qubit
            qco.yield %a0_1, %a1_1 : !qco.qubit, !qco.qubit
        } : ({!qco.qubit}, {!qco.qubit, !qco.qubit})
        ```
    }];

  let arguments = (ins Variadic<AnyType>:$targets);
  let assemblyFormat = "attr-dict ($targets^ `:` type($targets))?";
  let hasVerifier = 1;
}

def CtrlOp
    : QCOOp<"ctrl",
            traits =
                [UnitaryOpInterface, QubitScope, AttrSizedOperandSegments,
                 AttrSizedResultSegments,
                 RangedTypesMatchWith<"control qubit types match",
                                      "controls_in", "controls_out", "$_self">,
                 RangedTypesMatchWith<"target qubit types match", "targets_in",
                                      "targets_out", "$_self">,
                 SameOperandsAndResultShape,
                 SingleBlockImplicitTerminator<"YieldOp">,
                 RecursivelySpeculatable, RecursiveMemoryEffects]> {
  let summary = "Apply a control modifier to a collection of gates";
  let description = [{
        A modifier operation that adds control qubits to the gates defined in its body region.
        The controlled operation applies the controlled gates only when all control qubits are in the $|1\rangle$ state.

        The operation takes a variadic number of control and target qubits as inputs and produces corresponding output qubits.
        Control qubits are not modified by the operation and simply pass through to the outputs.

        The body region may contain unitary operations and memory-effect-free classical operations without regions.
        Parameter computation is eager, as specified by the `mqt.unitary` contract; it need not be speculatable.
        Classical SSA values may be captured from above, but every qubit used
        in the body must be passed through a modifier operand and accessed via
        its aliased block argument.
        Classical memory access and non-unitary region operations are not allowed.
        Unitary operations retain their required effects, including global phase.

        Example:
        ```mlir
        %res_ctrl, %res_tgt:2 = qco.ctrl(%ctrl) targets(%a0 = %q0, %a1 = %q1) {
            %a0_1, %a1_1 = qco.swap %a0, %a1 : !qco.qubit, !qco.qubit
            qco.yield %a0_1, %a1_1 : !qco.qubit, !qco.qubit
        } : ({!qco.qubit}, {!qco.qubit, !qco.qubit})
        ```
    }];

  let arguments =
      (ins Arg<Variadic<QubitType>, "the control qubits">:$controls_in,
          Arg<Variadic<QubitType>, "the target qubits">:$targets_in);
  let results = (outs Variadic<QubitType>:$controls_out,
      Variadic<QubitType>:$targets_out);
  let regions = (region SizedRegion<1>:$region);
  let assemblyFormat = [{
        `(` $controls_in `)`
        `targets`
        custom<TargetAliasing>($region, $targets_in)
        attr-dict `:`
        `(` `{` type($controls_out) `}` ( `,` `{` type($targets_out)^ `}` )? `)`
    }];

  let extraClassDeclaration = [{
    /// Populate modifier lowering without combining adjacent gates.
    static void getLoweringPatterns(::mlir::RewritePatternSet &patterns, ::mlir::MLIRContext *context);

    /// Populate explicit quantum simplification patterns.
    /// Adjacent control merging requires gate optimization patterns in the same driver.
    static void getOptimizationPatterns(::mlir::RewritePatternSet &patterns, ::mlir::MLIRContext *context);

        size_t getNumBodyUnitaries();
        [[nodiscard]] UnitaryOpInterface getBodyUnitary(size_t i);
        size_t getNumQubits() { return getNumControls() + getNumTargets(); }
        size_t getNumTargets() { return getTargetsIn().size(); }
        size_t getNumControls() { return getControlsIn().size(); }
        OperandRange getInputQubits() { return getOperands(); }
        Value getInputQubit(size_t i) { return getInputQubits()[i]; }
        OperandRange getInputTargets() { return getTargetsIn(); }
        ResultRange getOutputQubits() { return getResults(); }
        Value getOutputQubit(size_t i) { return getOutputQubits()[i]; }
        Value getInputTarget(size_t i) { return getInputTargets()[i]; }
        Value getOutputTarget(size_t i) { return getOutputTargets()[i]; }
        Value getInputControl(size_t i) { return getInputControls()[i]; }
        OperandRange getInputControls() { return getControlsIn(); }
        Value getOutputControl(size_t i) { return getOutputControls()[i]; }
        ResultRange getOutputTargets() { return getTargetsOut(); }
        ResultRange getOutputControls() { return getControlsOut(); }
        Value getInputForOutput(Value output);
        Value getOutputForInput(Value input);
        size_t getNumParams() { return 0; }
        Value getParameter(size_t i) { llvm::reportFatalUsageError("CtrlOp does not have parameters"); }
        OperandRange getParameters() { return {nullptr, 0}; }
        [[nodiscard]] bool hasCompileTimeKnownUnitaryMatrix();
        [[nodiscard]] std::optional<DynamicMatrix> getUnitaryMatrix();
    }];

  let builders =
      [OpBuilder<(ins "ValueRange":$controls, "ValueRange":$targets), [{
            build($_builder, $_state, controls.getTypes(), targets.getTypes(),
                  controls, targets);
          }]>,
       OpBuilder<(ins "ValueRange":$controls, "ValueRange":$targets,
           "function_ref<SmallVector<Value>(ValueRange)>":$bodyBuilder)>,
       OpBuilder<(ins "ValueRange":$controls, "Value":$target,
           "function_ref<Value(Value)>":$bodyBuilder)>,
       OpBuilder<(ins "Value":$control, "Value":$target,
           "function_ref<Value(Value)>":$bodyBuilder)>];

  let hasCanonicalizer = 1;
  let hasRegionVerifier = 1;
}

def InvOp
    : QCOOp<"inv", traits = [UnitaryOpInterface, QubitScope,
                             SingleBlockImplicitTerminator<"YieldOp">,
                             RecursivelySpeculatable, RecursiveMemoryEffects]> {
  let summary =
      "Apply an inverse (i.e., adjoint) modifier to a collection of gates";
  let description = [{
        A modifier operation that inverts the gates defined in its body region.

        The operation takes a variadic number of qubits as inputs and produces corresponding output qubits.

        The body region may contain unitary operations and memory-effect-free classical operations without regions.
        Parameter computation is eager, as specified by the `mqt.unitary` contract; it need not be speculatable.
        Classical SSA values may be captured from above, but every qubit used
        in the body must be passed through a modifier operand and accessed via
        its aliased block argument.
        Classical memory access and non-unitary region operations are not allowed.
        Unitary operations retain their required effects, including global phase.

        Example:
        ```mlir
        %q_out = qco.inv (%q = %q_in) {
            %q_1 = qco.s %q : !qco.qubit
            qco.yield %q_1 : !qco.qubit
        } : {!qco.qubit} -> {!qco.qubit}
        ```
    }];

  let arguments = (ins Arg<Variadic<QubitType>,
                           "the qubits involved in the operation">:$qubits_in);
  let results = (outs Variadic<QubitType>:$qubits_out);
  let regions = (region SizedRegion<1>:$region);
  let assemblyFormat = [{
        custom<TargetAliasing>($region, $qubits_in)
        attr-dict
        ( `:` `{` type($qubits_in)^ `}` `->` `{` type($qubits_out) `}` )?
    }];

  let extraClassDeclaration = [{
    /// Populate modifier lowering without combining adjacent gates.
    static void getLoweringPatterns(::mlir::RewritePatternSet &patterns, ::mlir::MLIRContext *context);


        size_t getNumBodyUnitaries();
        [[nodiscard]] UnitaryOpInterface getBodyUnitary(size_t i);
        size_t getNumQubits() { return getNumTargets(); }
        size_t getNumTargets() { return getQubitsIn().size(); }
        static size_t getNumControls() { return 0; }
        OperandRange getInputQubits() { return getQubitsIn(); }
        Value getInputQubit(size_t i) { return getQubitsIn()[i]; }
        OperandRange getInputTargets() { return getInputQubits(); }
        ResultRange getOutputQubits() { return getQubitsOut(); }
        Value getOutputQubit(size_t i) { return getQubitsOut()[i]; }
        Value getInputTarget(size_t i) { return getInputQubit(i); }
        Value getOutputTarget(size_t i) { return getOutputQubit(i); }
        static Value getInputControl(size_t i) { llvm::reportFatalUsageError("InvOp does not have controls"); }
        static OperandRange getInputControls() { return {nullptr, 0}; }
        static Value getOutputControl(size_t i) { llvm::reportFatalUsageError("InvOp does not have controls"); }
        static ResultRange getOutputControls() { return {nullptr, 0}; }
        ResultRange getOutputTargets() { return getOutputQubits(); }
        Value getInputForOutput(Value output);
        Value getOutputForInput(Value input);
        size_t getNumParams() { return 0; }
        Value getParameter(size_t i) { llvm::reportFatalUsageError("InvOp does not have parameters"); }
        OperandRange getParameters() { return {nullptr, 0}; }
        [[nodiscard]] bool hasCompileTimeKnownUnitaryMatrix();
        [[nodiscard]] std::optional<DynamicMatrix> getUnitaryMatrix();
    }];

  let builders =
      [OpBuilder<(ins "ValueRange":$qubits), [{
        build($_builder, $_state, qubits.getTypes(), qubits);
      }]>,
       OpBuilder<(ins "ValueRange":$qubits,
           "function_ref<SmallVector<Value>(ValueRange)>":$bodyBuilder)>,
       OpBuilder<(ins "Value":$qubit,
           "function_ref<Value(Value)>":$bodyBuilder)>];

  let hasCanonicalizer = 1;
  let hasRegionVerifier = 1;
}

def PowOp
    : QCOOp<"pow",
            traits = [UnitaryOpInterface, QubitScope,
                      SingleBlockImplicitTerminator<"::mlir::qco::YieldOp">,
                      RecursivelySpeculatable, RecursiveMemoryEffects]> {
  let summary = "Raise a unitary operation to a power";
  let description = [{
        A modifier operation that raises the gates defined in its body region to a given power.

        The operation takes a variadic number of qubits as inputs and produces corresponding output qubits.

        The exponent can be an integer or a floating-point number.

        - r > 0: apply the gate raised to the r-th power.
        - r = 0: identity (no-op).
        - r < 0: equivalent to inv @ pow(-r) @ g.

        The body region may contain unitary operations and memory-effect-free classical operations without regions.
        Parameter computation is eager, as specified by the `mqt.unitary` contract; it need not be speculatable.
        Classical SSA values may be captured from above, but every qubit used
        in the body must be passed through a modifier operand and accessed via
        its aliased block argument.
        Classical memory access and non-unitary region operations are not allowed.
        Unitary operations retain their required effects, including global phase.

        Example:
        ```mlir
        %q_out = qco.pow(%exponent) (%q = %q_in) {
            %q_1 = qco.s %q : !qco.qubit
            qco.yield %q_1
        } : {!qco.qubit} -> {!qco.qubit}
        ```
    }];

  let arguments = (ins F64:$exponent,
      Arg<Variadic<QubitType>,
          "the qubits involved in the operation", [MemRead]>:$qubits_in);
  let results = (outs Variadic<QubitType>:$qubits_out);
  let regions = (region SizedRegion<1>:$region);
  let assemblyFormat = [{
        `(` $exponent `)` custom<TargetAliasing>($region, $qubits_in)
        attr-dict
        ( `:` `{` type($qubits_in)^ `}` `->` `{` type($qubits_out) `}` )?
    }];

  let extraClassDeclaration = [{
    /// Populate modifier lowering without combining adjacent gates.
    static void getLoweringPatterns(::mlir::RewritePatternSet &patterns, ::mlir::MLIRContext *context);


        size_t getNumBodyUnitaries();
        [[nodiscard]] UnitaryOpInterface getBodyUnitary(size_t i);
        size_t getNumQubits() { return getNumTargets(); }
        size_t getNumTargets() { return getQubitsIn().size(); }
        static size_t getNumControls() { return 0; }
        Value getInputQubit(size_t i);
        OperandRange getInputQubits() { return getQubitsIn(); }
        Value getOutputQubit(size_t i);
        ResultRange getOutputQubits() { return getResults(); }
        Value getInputTarget(size_t i) { return getInputQubit(i); }
        OperandRange getInputTargets() { return getInputQubits(); }
        Value getOutputTarget(size_t i) { return getOutputQubit(i); }
        ResultRange getOutputTargets() { return getOutputQubits(); }
        static Value getInputControl(size_t i) { llvm::reportFatalUsageError("Operation does not have controls"); }
        static OperandRange getInputControls() { return {nullptr, 0}; }
        static Value getOutputControl(size_t i) { llvm::reportFatalUsageError("Operation does not have controls"); }
        static ResultRange getOutputControls() { return {nullptr, 0}; }
        Value getInputForOutput(Value output);
        Value getOutputForInput(Value input);
        static size_t getNumParams() { return 1; }
        Value getParameter(size_t i) {
          if (i != 0) {
            llvm::reportFatalUsageError("Parameter index out of bounds");
          }
          return getExponent();
        }
        OperandRange getParameters() { return getOperation()->getOperands().slice(0, 1); }
        std::optional<double> getExponentValue();
        [[nodiscard]] bool hasCompileTimeKnownUnitaryMatrix();
        /// Computes the unitary matrix of `pow(p) { U }`, i.e. `U^p`.
        ///
        /// Computes identity, first power, adjoint and square directly.
        /// Other exponents use `U^p = V D^p V†` with the principal power of
        /// each eigenvalue. The eigenvectors must be orthonormal, including
        /// within degenerate eigenspaces.
        ///
        /// The body matrix `U` comes from @ref composeBodyMatrix over all
        /// targets.
        ///
        /// @return `U^p`, or `std::nullopt` if the exponent is non-constant, the body
        /// is not fully compile-time known, or `V` is not unitary.
        [[nodiscard]] std::optional<DynamicMatrix> getUnitaryMatrix();
        /// Evaluate the constant body with a concrete runtime exponent.
        [[nodiscard]] std::optional<DynamicMatrix> getUnitaryMatrix(double exponent);
    }];

  let builders = [OpBuilder<(ins "ValueRange":$qubits,
                      "const std::variant<double, Value>&":$exponent)>,
                  OpBuilder<(ins "ValueRange":$qubits,
                      "const std::variant<double, Value>&":$exponent,
                      "llvm::function_ref<llvm::SmallVector<Value>(ValueRange)"
                      ">":$bodyBuilder)>,
                  OpBuilder<(ins "Value":$qubit,
                      "const std::variant<double, Value>&":$exponent,
                      "llvm::function_ref<Value(Value)>":$bodyBuilder)>];

  let hasCanonicalizer = 1;
  let hasRegionVerifier = 1;
}

//===----------------------------------------------------------------------===//
// SCF operations
//===----------------------------------------------------------------------===//

def IfOp
    : QCOOp<
          "if",
          traits = [DeclareOpInterfaceMethods<
                        RegionBranchOpInterface, ["getNumRegionInvocations",
                                                  "getRegionInvocationBounds",
                                                  "getEntrySuccessorRegions",
                                                  "getEntrySuccessorOperands"]>,
                    DeclareOpInterfaceMethods<PromotableRegionOpInterface>,
                    QubitScope, SingleBlock,
                    SingleBlockImplicitTerminator<"YieldOp">,
                    RecursivelySpeculatable, RecursiveMemoryEffects,
                    AttrSizedResultSegments, WireOpInterface]> {

  let summary = "If-then-else operation with classical and linear results";
  let description = [{
        The `qco.if` operation is an if-then-else construct similar to the standard scf.if operation.
        In addition to the condition, the operation takes a variadic number of qubits and qtensors as inputs that are
        required in the bodies of both branches. These values are passed down to the individual regions
        as block arguments. The operation may additionally return ordinary
        classical SSA values. Classical results precede the linear results.
        The number and types of the linear results must match the input qubit
        and qtensor values.
        Classical values may be captured from above; quantum values must enter
        each branch through its block arguments or be defined within it.

        Example:
        ```mlir
        %flag, %result = qco.if %condition args(%arg0 = %q0)
            -> (i1, !qco.qubit) {
            %q1 = qco.h %arg0 : !qco.qubit
            qco.yield %true, %q1 : i1, !qco.qubit
         } else args(%arg0 = %q0) {
            qco.yield %false, %arg0 : i1, !qco.qubit
        }
        ```
    }];

  let arguments = (ins I1:$condition, Variadic<LinearType>:$qubits);
  let results = (outs Variadic<AnyType>:$classicalResults,
      Variadic<LinearType>:$linearResults);
  let regions = (region SizedRegion<1>:$thenRegion, SizedRegion<1>:$elseRegion);
  let hasCustomAssemblyFormat = 1;
  let skipDefaultBuilders = 1;

  let builders =
      [OpBuilder<(ins "TypeRange":$classicalResultTypes,
                     "TypeRange":$linearResultTypes, "Value":$condition,
                     "ValueRange":$qubits),
                 [{
           $_state.addOperands(condition);
           $_state.addOperands(qubits);
           (void)$_state.addRegion();
           (void)$_state.addRegion();
           $_state.addTypes(classicalResultTypes);
           $_state.addTypes(linearResultTypes);
           ::llvm::copy(
               ::llvm::ArrayRef<int32_t>({
                   static_cast<int32_t>(classicalResultTypes.size()),
                   static_cast<int32_t>(linearResultTypes.size())}),
               $_state.getOrAddProperties<Properties>()
                   .resultSegmentSizes.begin());
        }]>,
       OpBuilder<(ins "Value":$condition, "ValueRange":$qubits), [{
           build($_builder, $_state, TypeRange{}, qubits.getTypes(), condition,
                 qubits);
        }]>,
       OpBuilder<(ins "Value":$condition, "ValueRange":$qubits,
           "function_ref<SmallVector<Value>(ValueRange)"
           ">":$thenBuilder,
           CArg<"function_ref<SmallVector<Value>(ValueRange)>",
                "nullptr">:$elseBuilder)>,
       OpBuilder<(ins "Value":$condition, "Value":$input,
           "function_ref<Value(Value)>":$thenBuilder,
           CArg<"function_ref<Value(Value)>", "nullptr">:$elseBuilder)>];

  let extraClassDeclaration = [{
        Value getInputQubit(size_t i) { return getQubits()[i]; }
        OperandRange getInputQubits() { return getQubits(); }
        Value getOutputQubit(size_t i) { return getLinearResults()[i]; }
        ResultRange getOutputQubits() { return getLinearResults(); }
        Value getInputForOutput(Value output);
        Value getOutputForInput(Value input);

        /// Return the then-block.
        Block *thenBlock() {
          return &getThenRegion().back();
        }

        /// Return the yield of the else-block.
        YieldOp thenYield();

        /// Return the else-block.
        Block* elseBlock() {
          return &getElseRegion().back();
        }

        /// Return the yield of the else-block.
        YieldOp elseYield();

        /// Return the result that corresponds to the given qubit operand,
        /// or "empty" OpResult on failure.
        OpResult getTiedResult(OpOperand* qubit);

        /// Return the qubit operand that corresponds to the given result,
        /// or `nullptr` on failure.
        OpOperand* getTiedQubit(OpResult result);

        /// Return the argument that corresponds to the given qubit operand
        /// for the then-block, or "empty" BlockArgument on failure.
        BlockArgument getTiedThenBlockArgument(OpOperand* qubit);

        /// Return the argument that corresponds to the given qubit operand
        /// for the else-block, or "empty" BlockArgument on failure.
        BlockArgument getTiedElseBlockArgument(OpOperand* qubit);

        /// Return the yielded value that corresponds to the given argument
        /// for the then-block, or `nullptr` on failure.
        OpOperand* getTiedThenYieldedValue(BlockArgument bbArg);

        /// Return the yielded value that corresponds to the given argument
        /// for the else-block, or `nullptr` on failure.
        OpOperand* getTiedElseYieldedValue(BlockArgument bbArg);

        /// Return the values populated when branching to the successor.
        ValueRange getSuccessorInputs(RegionSuccessor successor);

        /// Append the specified additional "qubit" operands: replace this if-op
        /// with a new if-op that has the additional qubit operands.
        ///
        /// The operands can be of qubit or qtensor type. The branch bodies of
        /// this if-op are moved over to the new if-op. The newly added qubits
        /// are yielded from each branch.
        IfOp replaceWithAdditionalQubits(RewriterBase& rewriter, ValueRange addons);
    }];

  let extraClassDefinition = [{
        YieldOp $cppClass::thenYield() {
           return cast<YieldOp>(&thenBlock()->back());
        }
        YieldOp $cppClass::elseYield() {
           return cast<YieldOp>(&elseBlock()->back());
        }
    }];

  let hasCanonicalizer = 1;
  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// Index Switch Operation
//===----------------------------------------------------------------------===//

def IndexSwitchOp
    : QCOOp<
          "index_switch",
          traits = [DeclareOpInterfaceMethods<
                        RegionBranchOpInterface, ["getRegionInvocationBounds",
                                                  "getEntrySuccessorRegions",
                                                  "getEntrySuccessorOperands"]>,
                    DeclareOpInterfaceMethods<PromotableRegionOpInterface>,
                    QubitScope, SingleBlockImplicitTerminator<"YieldOp">,
                    RecursivelySpeculatable, RecursiveMemoryEffects,
                    AttrSizedResultSegments, WireOpInterface]> {

  let summary =
      "Index-based switch operation with classical and linear results";
  let description = [{
        The `qco.index_switch` operation provides multi-way branching based on an index
        value, analogous to `scf.index_switch`. In addition to the index, the operation
        takes a variadic number of qubits and qtensors as inputs that are required in all
        case branches. These values are passed down to each case region as block arguments.
        The operation may additionally return ordinary classical SSA values.
        Classical results precede the linear results. The number and types of
        the linear results must match the input qubit and qtensor values.
        Classical values may be captured from above; quantum values must enter
        each branch through its block arguments or be defined within it.

        The operation has one region for each case value plus a default region. Each region
        must terminate with a `qco.yield` operation that yields values matching the operation's
        result types.

        Example:
        ```mlir
        %flag, %result = qco.index_switch %index -> (i1, !qco.qubit)
        case 0 args(%arg0 = %q0) {
          %q1 = qco.h %arg0 : !qco.qubit
          qco.yield %true, %q1 : i1, !qco.qubit
        }
        case 1 args(%arg0 = %q0) {
          %q1 = qco.x %arg0 : !qco.qubit
          qco.yield %false, %q1 : i1, !qco.qubit
        }
        default args(%arg0 = %q0) {
          qco.yield %false, %arg0 : i1, !qco.qubit
        }
        ```
    }];

  let arguments = (ins Index:$arg, DenseI64ArrayAttr:$cases,
      Variadic<LinearType>:$targets);
  let results = (outs Variadic<AnyType>:$classicalResults,
      Variadic<LinearType>:$linearResults);
  let regions = (region SizedRegion<1>:$defaultRegion,
      VariadicRegion<SizedRegion<1>>:$caseRegions);
  let hasCustomAssemblyFormat = 1;
  let skipDefaultBuilders = 1;

  let builders =
      [OpBuilder<(ins "TypeRange":$classicalResultTypes,
                     "TypeRange":$linearResultTypes, "Value":$arg,
                     "ArrayRef<int64_t>":$cases, "ValueRange":$targets,
                     "unsigned":$numCaseRegions),
                 [{
          $_state.addOperands(arg);
          $_state.addOperands(targets);
          $_state.addAttribute(
              "cases", $_builder.getDenseI64ArrayAttr(cases));
          (void)$_state.addRegion();
          for (unsigned i = 0; i < numCaseRegions; ++i) {
            (void)$_state.addRegion();
          }
          $_state.addTypes(classicalResultTypes);
          $_state.addTypes(linearResultTypes);
          ::llvm::copy(
              ::llvm::ArrayRef<int32_t>({
                  static_cast<int32_t>(classicalResultTypes.size()),
                  static_cast<int32_t>(linearResultTypes.size())}),
              $_state.getOrAddProperties<Properties>()
                  .resultSegmentSizes.begin());
        }]>,
       OpBuilder<(ins "TypeRange":$linearResultTypes, "Value":$arg,
                     "ArrayRef<int64_t>":$cases, "ValueRange":$targets,
                     "unsigned":$numCaseRegions),
                 [{
          build($_builder, $_state, TypeRange{}, linearResultTypes, arg, cases,
                targets, numCaseRegions);
        }]>,
       OpBuilder<(ins "Value":$arg, "Value":$target, "ArrayRef<int64_t>":$cases,
           "ArrayRef<function_ref<Value(Value)>>":$caseBuilders,
           "function_ref<Value(Value)>":$defaultBuilder)>];

  let extraClassDeclaration = [{
        Value getInputQubit(size_t i) { return getTargets()[i]; }
        OperandRange getInputQubits() { return getTargets(); }
        Value getOutputQubit(size_t i) { return getLinearResults()[i]; }
        ResultRange getOutputQubits() { return getLinearResults(); }
        Value getInputForOutput(Value output);
        Value getOutputForInput(Value input);

        /// Return the number of case regions
        size_t getNumCases();

        /// Return the block for a specific case
        Block* getCaseBlock(size_t index);

        /// Return the yield operation for a specific case
        YieldOp getCaseYield(size_t index);

        /// Return the default block
        Block* getDefaultBlock();

        /// Return the default yield operation
        YieldOp getDefaultYield();

        /// Return the result that corresponds to the given target operand,
        /// or "empty" OpResult on failure.
        OpResult getTiedResult(OpOperand* target);

        /// Return the target operand that corresponds to the given result,
        /// or `nullptr` on failure.
        OpOperand* getTiedTarget(OpResult result);

        /// Return the argument that corresponds to the given target operand
        /// for the i-th case, or "empty" BlockArgument on failure.
        BlockArgument getTiedCaseBlockArgument(OpOperand* target, size_t i);

        /// Return the yielded value that corresponds to the given argument
        /// for the i-th case, or `nullptr` on failure.
        OpOperand* getTiedCaseYieldedValue(BlockArgument bbArg, size_t i);

        /// Return the argument that corresponds to the given target operand
        /// for the default case, or "empty" BlockArgument on failure.
        BlockArgument getTiedDefaultBlockArgument(OpOperand* target);

        /// Return the yielded value that corresponds to the given argument
        /// for the default case, or `nullptr` on failure.
        OpOperand* getTiedDefaultYieldedValue(BlockArgument bbArg);

        /// Return the values populated when branching to the successor.
        ValueRange getSuccessorInputs(RegionSuccessor successor);

        /// Append the specified additional linear operands: replace this
        /// index_switch with a new index_switch that has the additional linear
        /// operands.
        ///
        /// The operands can be of qubit or qtensor type. The branch bodies of
        /// this index_switch are moved over to the new index_switch. The newly
        /// added qubits are yielded from each branch.
        IndexSwitchOp replaceWithAdditionalTargets(RewriterBase& rewriter, ValueRange addons);
    }];

  let extraClassDefinition = [{
        size_t $cppClass::getNumCases() {
          return getCaseRegions().size();
        }

        Block* $cppClass::getCaseBlock(size_t index) {
          return &getCaseRegions()[index].front();
        }

        YieldOp $cppClass::getCaseYield(size_t index) {
          return cast<YieldOp>(getCaseBlock(index)->getTerminator());
        }

        Block* $cppClass::getDefaultBlock() {
          return &getDefaultRegion().front();
        }

        YieldOp $cppClass::getDefaultYield() {
          return cast<YieldOp>(getDefaultBlock()->getTerminator());
        }
    }];

  let hasCanonicalizer = 1;
  let hasVerifier = 1;
}

#endif // MLIR_DIALECT_QCO_IR_QCOOPS_TD
