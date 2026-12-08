// Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
// Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
// All rights reserved.
//
// SPDX-License-Identifier: MIT
//
// Licensed under the MIT License

#ifndef MLIR_DIALECT_MQT_IR_MQTDIALECT_TD
#define MLIR_DIALECT_MQT_IR_MQTDIALECT_TD

include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/EnumAttr.td"
include "mlir/IR/OpBase.td"

def MQTDialect : Dialect {
  let name = "mqt";
  let cppNamespace = "::mlir::mqt";
  let useDefaultAttributePrinterParser = 1;

  let summary = "Shared metadata for MQT quantum programs.";
  let description = [{
    The MQT dialect owns frontend-neutral metadata that must remain meaningful
    across quantum dialect conversions. It defines no operations or types.

    `mqt.layout` is a dictionary on the program module.
    The dictionary records layout metadata:
    - `initial`: a complete dense i64 permutation from program qubits to device
      positions, including workspace qubits.
    - `routing` (optional): a complete dense i64 permutation from placed device
      positions to final positions. Without it, positions do not change.
    - `input_count`: number of program qubits before workspace qubits.
    - `sites` (optional): distinct nonnegative target site IDs in device-position
      order, one per position. Target compilation sets this field. Without it,
      positions refer to circuit wires, as for imported Qiskit layouts.

    The final position of program qubit `i` is `routing[initial[i]]` when
    routing is present. Qiskit input register names and partial layouts are not
    retained.
    The metadata does not affect gates or store SDK objects. Copies and plain
    QC/QCO conversions retain it. Compiler pipeline runners clear it before
    transformations that may change qubit identity. Raw IR editors must preserve,
    update, or discard the layout when changing qubit identity or order.

    `mqt.placement_order` is an internal dense i64 array on the module.
    Placement records each program qubit's dense target vertex in logical router
    order, including idle program qubits. Its length excludes unused target sites.
    Separate and serialized passes retain the program width and search ordering.
    Routing checks distinct in-range vertices and requires every active root in
    the array. It completes unused sites in ascending order and consumes the
    attribute. It does not replace source provenance in `mqt.layout`.

    `mqt.source_qubit_count` records the input count during target preparation.
    Placement consumes it when publishing the completed layout. A layout
    without `sites` on a prepared module uses source indices as its circuit
    wires; placement composes it into the published layout.
    `mqt.source_qubit_indices` tracks native input slots: a dense i64 array of
    distinct nonnegative indices, one per `qco.alloc` or fixed-size
    `qtensor.alloc` slot. With a source count, indices are smaller than the
    count. Tensor shrinking retains surviving entries; placement consumes them
    and rejects indices repeated across allocations. Removed slots remain in
    the attached layout.

    `mqt.input_name` records the source-level name of a function input,
    including the name used by parameter binding.
    `mqt.input_id` optionally records an opaque 128-bit source identity on a
    named function input. It is an `i128` attribute, unique within the function;
    every bit pattern is valid. Transformations carry it with the input and
    remove it when removing the input. It does not identify an SSA value or
    change execution semantics.
    `mqt.source_name` records a source-level function name when the IR symbol
    must be uniquified, preserving the original gate name on Qiskit export.
    `mqt.parameter_group` optionally preserves the source-level vector
    identity, name, element index, and size of a function input or a lexically
    bound `scf.for` parameter.
    `mqt.register_name` records the source-level name of a quantum or classical
    register declaration, including local reference buffers created during
    conversion. Exporters use it for register names and QIR result labels.
    Input and register names share one function-wide namespace.

    Cosmetic names for scalar qubits and scoped classical storage use MLIR
    `NameLoc` locations. Exporters may reuse these hints when they do not
    conflict with declared names; otherwise they generate names. Locations
    may be discarded, including by plain IR printing, without changing
    execution, parameter binding, or result labels. Keep names and identities
    needed for those behaviors in the explicit attributes above.

    `mqt.entry_point` marks the single public, defined `func.func` program entry
    in a module. Every other function in the module is private. QC/QCO entries
    return classical program data or no values. QIR conversion records
    supported bit outputs and generates
    an `i64` zero execution status. It rejects other scalar program outputs.
    A dynamic quantum allocation (`qc.alloc`, `qco.alloc`,
    qubit `memref.alloc`, or `qtensor.alloc`) directly in its entry block may
    live until the program ends. Any other dynamic quantum allocation must be
    released in the block that allocates it: by `qc.dealloc` or
    `memref.dealloc`, or by following the QCO value to `qco.sink` or
    `qtensor.dealloc`. Mapping and QIR conversion accept only entry-block
    allocations. Classical allocations and static device-site references are
    not subject to these restrictions. A program cannot mix static device-site
    references with quantum allocations. A fixed register size does not make
    an allocation a static device-site reference.

    `mqt.unitary` marks a private function that defines a unitary operation.
    Its body admits unitary operations and memory-effect-free, region-free
    classical computation. A marked function cannot allocate or release scratch
    qubits. Statically bounded `scf.for` loops may contain these
    operations and nested bounded loops. QCO loop results must continue their
    loop-carried qubits positionally. Other control flow is unsupported;
    quantum modifier bodies exclude loops. Parameter computation is
    evaluated eagerly when the invocation is reached; it need not be speculatable.
    The quantum action is unitary on the computation's defined input domain.
    Modifiers transform that action, not the parameter computation:
    inverse does not reverse it, control does not conditionally evaluate it, and
    power does not repeat it, including at exponent zero. Undefined inputs do not
    guarantee traps. Unitary operations may retain effects such as a scoped
    global-phase contribution.
    `#mqt.compilation_target` records compiler-target facts as typed IR.
    `mqt.target_env` records compiler-target facts, the selected execution format, and the
    program features that the destination supports.
  }];

  let discardableAttrs = (ins "::mlir::StringAttr":$input_name,
      "::mlir::IntegerAttr":$input_id, "::mlir::DictionaryAttr":$layout,
      "::mlir::StringAttr":$source_name,
      "::mlir::DenseI64ArrayAttr":$source_qubit_indices,
      "::mlir::DenseI64ArrayAttr":$placement_order,
      "::mlir::DictionaryAttr":$parameter_group,
      "::mlir::StringAttr":$register_name, "::mlir::UnitAttr":$entry_point,
      "::mlir::UnitAttr":$unitary);

  let hasOperationAttrVerify = 1;
  let hasRegionArgAttrVerify = 1;
  let hasRegionResultAttrVerify = 1;
}

class MQTAttr<string name, string attrMnemonic, list<Trait> traits = []>
    : AttrDef<MQTDialect, name, traits> {
  let mnemonic = attrMnemonic;
}

class MQTArrayRefParameter<string element, string desc = "">
    : ArrayRefParameter<element, desc> {
  let parser = "::mlir::mqt::detail::parseArray<"#element#">($_parser)";
  let printer = "::mlir::mqt::detail::printArray($_printer, $_self)";
}

class MQTOptionalUInt64Parameter
    : OptionalParameter<"std::optional<uint64_t>"> {
  let parser = "::mlir::FieldParser<uint64_t>::parse($_parser)";
}

def ConnectivityKind
    : I32EnumAttr<"ConnectivityKind", "Target connectivity",
                  [I32EnumAttrCase<"AllToAll", 0, "all_to_all">,
                   I32EnumAttrCase<"Explicit", 1, "explicit">]> {
  let cppNamespace = "::mlir::mqt";
  let genSpecializedAttr = 0;
}

def NativeOperationsKind
    : I32EnumAttr<"NativeOperationsKind", "Native-operation support",
                  [I32EnumAttrCase<"Unrestricted", 0, "unrestricted">,
                   I32EnumAttrCase<"Explicit", 1, "explicit">]> {
  let cppNamespace = "::mlir::mqt";
  let genSpecializedAttr = 0;
}

def OperationArityKind
    : I32EnumAttr<"OperationArityKind", "Operation arity kind",
                  [I32EnumAttrCase<"Fixed", 0, "fixed">,
                   I32EnumAttrCase<"Variadic", 1, "variadic">]> {
  let cppNamespace = "::mlir::mqt";
  let genSpecializedAttr = 0;
}

def DurationUnitAttr : MQTAttr<"DurationUnit", "duration_unit"> {
  let summary = "Unit for raw compiler-target durations";
  let description = [{
    The scale factor converts each raw duration to the named unit. For example,
    `#mqt.duration_unit<unit = "ns", scale_factor = 1.000000e+00 : f64>`
    records durations in nanoseconds.
  }];
  let parameters = (ins "StringAttr":$unit, "FloatAttr":$scale_factor);
  let assemblyFormat = "`<` struct(params) `>`";
}

def SiteAttr : MQTAttr<"Site", "site"> {
  let summary = "One ordered compiler-target site";
  let description = [{
    Site identifiers come from the target. The array order defines dense
    compiler vertices. For example, `#mqt.site<id = 4, name = "q4">` records
    one named site.
  }];
  let parameters = (ins "int64_t":$id, OptionalParameter<"StringAttr">:$name,
      MQTOptionalUInt64Parameter<>:$t1, MQTOptionalUInt64Parameter<>:$t2);
  let assemblyFormat = "`<` struct(params) `>`";
}

def CouplingAttr : MQTAttr<"Coupling", "coupling"> {
  let summary = "One undirected compiler-target coupling";
  let description = [{
    A coupling joins two target site identifiers. For example,
    `#mqt.coupling<source = 4, target = 7>` permits interactions between sites
    4 and 7.
  }];
  let parameters = (ins "int64_t":$source, "int64_t":$target);
  let assemblyFormat = "`<` struct(params) `>`";
}

def SiteTupleAttr : MQTAttr<"SiteTuple", "site_tuple"> {
  let summary = "One supported ordered placement with optional calibration";
  let description = [{
    The tuple records one supported ordered placement and optional calibration
    overrides. Missing calibration values inherit the operation defaults.
    For example,
    `#mqt.site_tuple<[4, 7], duration = 40>` records an ordered
    two-site placement with a raw duration of 40.
  }];
  let parameters = (ins MQTArrayRefParameter<"int64_t">:$sites,
      MQTOptionalUInt64Parameter<>:$duration,
      OptionalParameter<"FloatAttr">:$fidelity);
  let assemblyFormat = "`<` $sites (`,` struct($duration, $fidelity)^)? `>`";
}

def OperationArityAttr : MQTAttr<"OperationArity", "operation_arity"> {
  let summary = "Accepted width of a compiler-target operation";
  let description = [{
    A fixed arity accepts exactly its value. A variadic arity accepts its value
    or any larger width. For example,
    `#mqt.operation_arity<kind = variadic, value = 1>` accepts a gate with one
    target and any number of controls.
  }];
  let parameters = (ins EnumParameter<OperationArityKind>:$kind,
      "uint64_t":$value);
  let assemblyFormat = "`<` struct(params) `>`";
}

def NativeOperationAttr : MQTAttr<"NativeOperation", "native_operation"> {
  let summary = "One native compiler-target operation";
  let description = [{
    The operation records its spelling, arity, parameter count, and optional
    global or site-specific calibration data. An empty site-tuple list means
    general applicability; a nonempty list gives all supported ordered
    placements. Optional `fixed_parameters` contains one entry per parameter:
    a finite f64 value for a fixed parameter, or `unit` for an unrestricted one.
    Optional `canonical_name` identifies the compiler operation when the
    reported name is a device-specific instruction name.
    Optional `parameter_bounds` contains one inclusive two-element f64 array
    per parameter, or `unit` for an unbounded parameter.
    The following example records a directional controlled-X operation:

    ```mlir
    #mqt.native_operation<name = "cx",
        arity = #mqt.operation_arity<kind = fixed, value = 2>,
        num_parameters = 0, site_tuples = [<[4, 7]>]>
    ```
  }];
  let parameters = (ins "StringAttr":$name, "OperationArityAttr":$arity,
      "uint64_t":$num_parameters,
      MQTArrayRefParameter<"SiteTupleAttr">:$site_tuples,
      MQTOptionalUInt64Parameter<>:$duration,
      OptionalParameter<"FloatAttr">:$fidelity,
      OptionalParameter<"ArrayAttr">:$fixed_parameters,
      OptionalParameter<"StringAttr">:$canonical_name,
      OptionalParameter<"ArrayAttr">:$parameter_bounds);
  let assemblyFormat = "`<` struct(params) `>`";
}

def CompilationTargetAttr : MQTAttr<"CompilationTarget", "compilation_target"> {
  let summary = "Typed compiler-target facts";
  let description = [{
    Records source target facts without derived routing or synthesis caches.
    Ordered sites define dense compiler vertices. Connectivity and native
    operation support is unrestricted or explicit. The optional `gate_set`
    marker denotes a target without device sites or placement constraints.
    Gate-set synthesis preserves the program qubit interface, including idle
    inputs and terminal permutations.
    The target attributes record facts without checking them; `CompilerTarget`
    checks every target rule when it is built from this attribute.

    The following target has two explicitly connected sites and one native
    operation:

    ```mlir
    #mqt.compilation_target<
        name = "device", sites = [<id = 4>, <id = 7>],
        connectivity = explicit, couplings = [<source = 4, target = 7>],
        native_operations = explicit,
        operations = [<name = "cx",
            arity = #mqt.operation_arity<kind = fixed, value = 2>,
            num_parameters = 0, site_tuples = [<[4, 7]>]>]>
    ```
  }];
  let parameters = (ins OptionalParameter<"StringAttr">:$name,
      MQTArrayRefParameter<"SiteAttr">:$sites,
      OptionalParameter<"DurationUnitAttr">:$duration_unit,
      EnumParameter<ConnectivityKind>:$connectivity,
      MQTArrayRefParameter<"CouplingAttr">:$couplings,
      EnumParameter<NativeOperationsKind>:$native_operations,
      MQTArrayRefParameter<"NativeOperationAttr">:$operations,
      OptionalParameter<"UnitAttr">:$gate_set);
  let assemblyFormat = "`<` struct(params) `>`";
}

def PayloadEncoding : I32EnumAttr<"PayloadEncoding", "Payload encoding",
                                  [I32EnumAttrCase<"Text", 0, "text">,
                                   I32EnumAttrCase<"Binary", 1, "binary">]> {
  let cppNamespace = "::mlir::mqt";
  let genSpecializedAttr = 0;
}

def PayloadFormatAttr : MQTAttr<"PayloadFormat", "payload_format"> {
  let summary = "Selected execution format and accepted versions";
  let description = [{
    Identifies a program representation by format ID, accepted receiver versions, optional profile ID, and
    encoding. Every field takes part in identity. An empty profile denotes a
    format without a named profile.
    An empty version identifies an unversioned format. Nonempty versions use
    `major[.minor[.patch]]` for a same-major ceiling, or comma-conjoined
    `>=`, `<`, and `<=` bounds. For example, `2.1` accepts versions from 2.0
    through 2.1, while `>=2.1,<3` requires at least 2.1.

    The following identity selects binary QIR 2.1 with the base profile:

    ```mlir
    #mqt.payload_format<id = "qir", version = "2.1",
        profile = "base", encoding = binary>
    ```
  }];
  let parameters = (ins "StringAttr":$id, "StringAttr":$version,
      "StringAttr":$profile, EnumParameter<PayloadEncoding>:$encoding);
  let assemblyFormat = "`<` struct(params) `>`";
  let genVerifyDecl = 1;
}

def ProgramConstraintAttr : MQTAttr<"ProgramConstraint", "program_constraint"> {
  let summary = "One limit on a supported program feature";
  let description = [{
    Records one extensible constraint ID and its constraint-specific value.
  }];
  let parameters = (ins "StringAttr":$id, "uint64_t":$value);
  let assemblyFormat = "`<` struct(params) `>`";
  let genVerifyDecl = 1;
}

def ProgramCapabilityAttr : MQTAttr<"ProgramCapability", "program_capability"> {
  let summary = "One program feature supported for execution";
  let description = [{
    Records one extensible capability ID, its feature-specific value, and all
    constraints on that capability. Unknown IDs remain valid so newer
    producers can round-trip through older consumers.
  }];
  let parameters = (ins "StringAttr":$id, "uint64_t":$value,
      MQTArrayRefParameter<"ProgramConstraintAttr">:$constraints);
  let assemblyFormat = "`<` struct(params) `>`";
  let genVerifyDecl = 1;
}

def PayloadSpecAttr : MQTAttr<"PayloadSpec", "payload_spec"> {
  let summary = "Selected execution format and supported program features";
  let description = [{
    Records the selected execution format and its supported program features. Producers expand
    format baselines before creating this attribute. The capability list
    remains available when optional capability metadata is unknown;
    `optional_capabilities_known` records whether that optional metadata is
    complete.

    The following producer-defined format reports bounded forward branching.
    Its optional capability metadata is incomplete:

    ```mlir
    #mqt.payload_spec<
        format = <id = "vendor-ir", version = "1.0.0", profile = "",
            encoding = binary>,
        capabilities = [<id = "forward-branching", value = 0,
            constraints = [<id = "max-control-flow-nesting-depth", value = 4>]>],
        optional_capabilities_known = false>
    ```
  }];
  let parameters = (ins "PayloadFormatAttr":$format,
      MQTArrayRefParameter<"ProgramCapabilityAttr">:$capabilities,
      "bool":$optional_capabilities_known);
  let assemblyFormat = "`<` struct(params) `>`";
  let genVerifyDecl = 1;
}

def TargetEnvAttr : MQTAttr<"TargetEnv", "target_env"> {
  let summary = "Selected hardware target and execution format";
  let description = [{
    Combines typed compiler-target facts with the selected execution format and
    supported program features. During staged compilation, an optional routing
    target limits placement to the usable sites.

    The following environment pairs a one-site target with a producer-defined
    execution format:

    ```mlir
    #mqt.target_env<
        compilation_target = #mqt.compilation_target<
            sites = [<id = 0>], connectivity = all_to_all, couplings = [],
            native_operations = unrestricted, operations = []>,
        payload_specification = #mqt.payload_spec<
            format = <id = "vendor-ir", version = "1.0.0", profile = "",
                encoding = binary>,
            capabilities = [], optional_capabilities_known = false>>
    ```
  }];
  let parameters = (ins "CompilationTargetAttr":$compilation_target,
      "PayloadSpecAttr":$payload_specification,
      OptionalParameter<"CompilationTargetAttr">:$routing_target);
  let builders = [AttrBuilder<
      (ins "CompilationTargetAttr":$target, "PayloadSpecAttr":$payload), [{
    return $_get($_ctxt, target, payload, CompilationTargetAttr{});
  }]>];
  let extraClassDeclaration = [{
    TargetEnvAttr withRoutingTarget(CompilationTargetAttr target) const {
      return get(getContext(), getCompilationTarget(), getPayloadSpecification(), target);
    }
  }];
  let assemblyFormat = "`<` struct(params) `>`";
}

#endif // MLIR_DIALECT_MQT_IR_MQTDIALECT_TD
