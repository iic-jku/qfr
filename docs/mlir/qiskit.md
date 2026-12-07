# Qiskit compatibility

Install `mqt-core[qiskit]` for Qiskit `>=2.5,<3`. Use the
{doc}`MQT Compiler Collection <mqt_compiler_collection>` to import, optimize,
and export Qiskit circuits. To execute them on a QDMI device, use the
{doc}`QDMI backend <../qdmi/qdmi_backend>`, which handles submission and returns
results in the circuit's classical-bit order.

## QPY files

Use {py:mod}`qiskit.qpy` with the compiler's Qiskit conversion methods to
exchange {term}`QPY` files:

```python
from qiskit import qpy
from mqt.core.mlir import QCProgram

with open("input.qpy", "rb") as stream:
    (circuit,) = qpy.load(stream)

program = QCProgram.from_qiskit(circuit)
circuit = program.to_qiskit()

with open("output.qpy", "wb") as stream:
    qpy.dump(circuit, stream, version=17)
```

The tuple unpacking requires exactly one circuit. QC and QCO programs both
provide `to_qiskit()`, which consumes the source by default. Pass `copy=True` to
preserve it. The attached target environment supplies payload limits and maps
statically placed qubits to physical wires. Pass `target=` to use a specific
target's physical sites and gate names for native programs. The
[supported circuit translation](#supported-circuit-translation) defines which
circuit features survive conversion.

QPY version 17 works with Qiskit 2.5 and 2.6 and enables their native writer.
Load only trusted files. To preserve an existing destination on serialization
failure, serialize to `io.BytesIO` before opening the destination.

## Compiler targets

Pass a Qiskit `BackendV2` or `Target` to
{py:func}`~mqt.core.mlir.compile_program` to compile for its gates, topology,
and advertised standard control flow. The default result is a `QuantumCircuit`
with device qubits; its layout records placement and routing of program input
qubits. An explicit `output` selects another compiler representation. Omit
`target` for target-independent optimization, which preserves the input's
program family and may remove idle qubits. See the
[Qiskit example](mqt_compiler_collection.md#use-qiskit-circuits-directly).

For explicit compiler pipelines or repeated compilation,
{py:meth}`~mqt.core.mlir.CompilerTarget.from_qiskit` creates an independent
snapshot of gates and topology:

```python
from qiskit.providers.fake_provider import GenericBackendV2
from mqt.core.mlir import CompilerTarget

backend = GenericBackendV2(3, basis_gates=["sx", "x", "rz", "cx"])
target = CompilerTarget.from_qiskit(backend)
```

A backend supplies the default target name; pass `name` to override it. Qiskit
standard gates, measurement, reset, delay, and their ordered qubit placements
become native capabilities. Each parameter slot can be unrestricted or fixed to
one finite value. Multiple instructions of the same gate, such as
`RXGate(pi / 2)` and `RXGate(pi)`, retain their distinct target names and
placements. The compiler uses canonical gate names; `to_qiskit(target=target)`
selects the target name by gate, parameters, and ordered sites. This also
preserves legacy spellings such as `u1` and `u3`. The custom `gpi` and `gpi2`
aliases are supported when their definitions match the corresponding fixed-angle
R gates, including global phase.

The device snapshot retains available instruction error rates as fidelities and
stores durations and T1/T2 coherence times in picoseconds. Each reported value
is imported independently so partial calibration remains usable.

Routing connectivity is undirected and comes from the retained two-qubit gates.
Gate applicability keeps its original qubit order. The target needs a known,
positive qubit count and a connected routing graph. Global phase is always
allowed as circuit metadata.

Device snapshots retain CX, CY, and CZ for routing. To select additional
controlled gates, pass their names in `operation_names` or import a gate set.
For example, `cu3(theta, phi, lam)` applies U3 under one closed control.
`cu(theta, phi, lam, gamma)` also applies a relative phase of `gamma` when the
control is one. The two gates agree at `gamma = 0`. Native submission can
preserve an advertised `cu` instruction. During synthesis, the compiler lowers
it to a controlled U and a phase on the control.

By default, the importer warns when it omits an unsupported instruction. These
include other custom gates, open controls, unsupported angle bounds,
fixed-duration delays, and renamed measurement, reset, or delay instructions.
Bounded RXX, RYY, RZX, and RZZ gates are retained with the conservative interval
`[0, pi/2]` when the target accepts that entire interval; see
{doc}`target compilation <target_compilation>`. Barrier, classical control flow,
and operations with no applicable qubits are omitted without a warning. Every
explicitly selected name must be representable. Pulse schedules and scheduling
constraints stay with the backend. A `CompilerTarget` omits backend control-flow
support. For Qiskit output, this snapshot permits all control-flow forms
supported by the exporter.

Target-native synthesis requires a common single-qubit basis across sites and a
common entangler across routing edges. In a custom pass pipeline, attach a
target environment so `program.to_qiskit()` can map site IDs to device wires.

(circuit-translation-contract)=

## Supported circuit translation

The compiler imports circuit operations without changing the source circuit. By
default, import allocates program qubits and translates gate definitions. For a
circuit already compiled for a device, use
`QCProgram.from_qiskit(circuit, native=True)`. Circuit indices then denote
physical sites. The importer translates standard gates and matrix unitaries to
QC operations. Receiver-defined gates and the compound `cu` keep their names,
scalar parameters, and ordered operands as external calls. Import skips gate
definitions and preserves circuit indices independently of layout metadata. To
check a placed Qiskit circuit against a device and prepare its executable
payload, use `serialize_program(circuit, target=device)`. The selected payload
must support the operations the circuit uses.

Export creates a new circuit and preserves parameter identities across nested
control flow. Both `QCProgram.to_qiskit()` and `QCOProgram.to_qiskit()` consume
the source, including when export fails. Pass `copy=True` to preserve it.

| Circuit feature                                                         | Import               | Export                             |
| ----------------------------------------------------------------------- | -------------------- | ---------------------------------- |
| Standard gates, constructible numeric modifiers, and global phase       | Supported            | Supported                          |
| Other finite numeric modifiers                                          | Supported            | Rejected                           |
| Measurement, reset, delays, and barriers with labels                    | Supported            | Supported                          |
| Canonical named registers and leading loose bits                        | Supported            | Explicit registers                 |
| Custom Gates with finite, acyclic definitions                           | Reusable functions   | Custom Gates                       |
| Generic instructions with finite, acyclic definitions                   | Recursively expanded | Expanded operations                |
| Nested `if`/`else`, `for`, `while`, and `switch`                        | Supported            | Supported                          |
| Classical-bit and register conditions                                   | Supported            | Supported                          |
| Constant Boolean, `Uint`, and `Float` expressions                       | Supported            | Supported                          |
| Clbit and ClassicalRegister expression variables                        | Supported            | Supported                          |
| Fixed-width bitwise operations, comparisons, and bounded shifts         | Supported            | Supported                          |
| Clbit, indexed-register, and whole-register `Store` assignments         | Supported            | Supported                          |
| Initialized local classical variables and enclosing captures            | Supported            | Native `expr.Var` and `Store`      |
| External runtime input variables                                        | Rejected             | Rejected                           |
| `break` in `for` and `while`, including nested conditionals/switches    | Supported            | Native `BreakLoopOp`               |
| `continue` in `for` and `while`, including nested conditionals/switches | Supported            | Preserved through SCF control flow |
| Free symbols and supported real parameter expressions                   | Supported            | Supported                          |
| Parameter-vector elements                                               | Supported            | Supported                          |
| Dense numeric unitaries up to eight qubits                              | Supported            | Supported                          |
| Empty registers, root aliases, or interleaved root membership           | Rejected             | Rejected                           |
| Complete transpiler layout metadata                                     | Preserved            | Reconstructed when still valid     |

MQT Core accepts Qiskit delays with literal durations in device ticks or SI
units. For example, `circuit.delay(32, [0, 1], unit="dt")` inserts an
independent 32-tick wait on each qubit. Each wait stays ordered with the gates
on its wire through placement. QPY retains exact integer tick counts and the
units of SI durations. Schedule with Qiskit when execution requires explicit
start times or idle padding.

Classical-expression variables may refer to Clbits or ClassicalRegisters in the
containing circuit. This includes values used only by the condition or switch
target and not by a control-flow block. External runtime inputs remain
unsupported.

Private gate parameters bind by position and receive generated local names
during Qiskit export; their original names and grouping are not preserved.
Public program inputs still require explicit names. OpenQASM custom gates can
therefore use `QCProgram.from_openqasm_str(source).to_qiskit()` directly within
the supported subset below.

Export folds scalar expressions in the consumed QC program. Constant arithmetic,
casts, and idempotent expressions can therefore disappear; expression-tree shape
is not preserved. Qubit-resource cleanup and classical-snapshot canonicalization
are not applied, because they can change circuit width or introduce scratch
bits. Call `cleanup()` explicitly when those broader transformations are wanted.

### Parameters

Imported free parameters and vectors retain their identities through QC/QCO
conversion, optimization, and MLIR serialization, so exported circuits can be
bound with the original Qiskit objects. OpenQASM 3 export preserves names for
free parameters that are valid OpenQASM identifiers, but does not preserve
Qiskit identities or vector grouping. QIR does not preserve those identities.
Unused entry parameters are omitted from Qiskit output. When binding a
dictionary that includes removed parameters, use
`assign_parameters(values, strict=False)`. Custom gate definitions must use
every formal parameter.

Free symbols become named {code}`f64` program inputs. Parameter-vector elements
retain their grouping and index, preserving vector order and positional binding
across a round trip; similarly named standalone parameters remain standalone.
Elements used in different structured-control blocks are restored into one
shared vector for the complete circuit tree. Free parameter vectors and their
combined declared size in one translated circuit are each limited to 65,536
elements. Parameter-expression trees support at most 64 levels and 32,768 nodes.
Import balances addition and subtraction chains before applying the depth limit.
Fusing runtime rotations can expand these expressions. For repeated numerical
runs, bind parameters in MQT Core before export to avoid Qiskit's symbolic
binding cost and stack limits on long addition chains. The limits above bound
conversion work; they do not bound Qiskit's internal expression depth.

Import and export support real addition, subtraction, multiplication, division,
power, negation, trigonometric and inverse trigonometric functions, exponential,
logarithm, absolute value, and real conjugation. Export also folds signed and
unsigned integer-to-float casts of constants. Other parameter-expression
functions are rejected. Lexically bound {code}`for`-loop induction parameters
are supported and remain distinct from free symbols. Parameterized
custom-instruction definitions are expanded after their symbols and expressions
are resolved. Definition expansion rejects missing definitions, cycles, operand
arity mismatches, nesting beyond 64 levels, and more than 10 million expanded
operations. Permutation patterns lower directly to SWAPs in MQT Core, including
inside nested definitions and gate modifiers. Other array-valued custom
parameters are represented by the circuit definition rather than scalar program
inputs. Operations without a supported definition are rejected with a Python
exception; arbitrary Python parameter objects are not preserved on export.

The expansion limit counts each separately supplied gate definition once per
gate name. Same-named gates with identical translated bodies share one helper in
the resulting program.

Controlled-gate import supports multiple targets and open controls. Open
controls use X conjugation from the gate's circuit definition;
`AnnotatedOperation` control modifiers must be closed.

### Control flow and classical values

Structured-control export supports scalar results from {code}`scf.if` and
{code}`scf.index_switch`, carried scalar state in constant-range
{code}`scf.for`, and general two-region {code}`scf.while`. Ordinary conditions
retain native while-loop conditions. More general loops use a constant-true
`WhileLoopOp`, before-region instructions, a conditional `BreakLoopOp`, and
after-region instructions. The condition's values become the loop results on
exit and the after-region arguments on continuation. Edge updates preserve
parallel-assignment semantics, including swaps and unequal before/after tuples.

`break` and `continue` target the innermost loop. `continue` skips the remaining
body, advances a for-loop iterator, and then reevaluates the loop condition.
Both imports use SCF control flow, so export preserves behavior without
requiring the original jump statement to survive normalization.

Local scalar state covers Boolean values, fixed-width integers, and `f64` using
supported backend operations. It uses native `expr.Var` declarations, `Store`
assignments, and captures in nested circuits. For a target that supports
classical assignments, register the `qiskit.circuit.Store` class with
`target.add_instruction(Store, name="store")`. Measuring directly into a
classical bit needs only measurement support. Compiler variables do not increase
the classical-bit or register counts. Import accepts initialized local variables
and captures from enclosing supported circuits. External runtime inputs remain
unsupported. Runtime classical values cannot be used as symbolic gate
parameters.

Canonical short-circuit Boolean expressions retain their native expression form.
A live {code}`scf.for` induction value must reduce to an affine {code}`f64` gate
parameter. The exporter preserves one Qiskit parameter identity for that value
throughout its lexical body. An {code}`scf.index_switch` selector must be a
constant index or a supported Boolean/Uint expression converted with
{code}`arith.index_castui`. Switch selectors have at most 64 bits. Labels must
be nonnegative constants that fit the target width.

Nested blocks may capture existing qubits, classical bits, and local variables
but may not allocate or release qubits. Scoped CBit allocations become circuit
registers; zero-initialized storage is reset on each block entry. Control flow
and classical expressions may nest up to 64 levels, and classical expression
trees may contain at most 16,384 nodes. Integer expressions retain their exact
width, including values wider than 64 bits. Expression conditions and tuple
conditions such as `if_test((register, value))` support wide registers. Tuple
equalities with a value outside the register range become false. Standard
`arith.cmpi` handles every comparison: signed ordering is encoded by XOR-biasing
both operands' sign bits, including computed operands. Casts preserve truncation
and sign/zero extension. Bitwise operations, modular arithmetic, integer
selection, and shifts share these typed rules. Import guards runtime shifts so
overshifts produce zero; export preserves the guards. Rotations and population
count are expanded through the same bounded integer lowering used by jeff.
Unsupported operations, invalid widths, non-finite constants, unsupported index
uses, and dynamic for-loop bounds fail during validation. Programs without
classical outputs use a void entry function on import and export. Boolean entry
results become one-bit output registers in function-result order. Numeric scalar
results, including a constant-zero `i64`, cannot be represented as Qiskit output
bits. Each returned CBit register must be distinct. Whole-register reads map to
Qiskit `ClassicalRegister` expressions, and writes map to atomic Qiskit `Store`
operations. Indexed reads and writes accept constant indices or unsigned integer
expressions converted with {code}`arith.index_castui`; runtime indices must be
in bounds. Internal CBit storage becomes additional Qiskit registers, ordered
before returned registers; Qiskit exposes all circuit storage. Other formats and
execution backends may support a narrower set of integer widths.

### Registers and measurements

Every public CBit output is exported as a Qiskit `ClassicalRegister`; an unnamed
allocation receives a collision-free `_mqt_cN` name. This preserves the CBit
register boundary and gives whole-register writes a valid Qiskit lvalue. Loose
input Clbits therefore round trip semantically, but not as loose output bits.

Qiskit circuit storage starts at zero. Reading an undefined CBit before its
first write is undefined behavior. The exporter preserves scalar snapshots,
including wide register reads, across later writes and control-flow boundaries.

Measurements keep their program order and write to static Qiskit Clbits. The
exporter reuses a CBit destination when its store can move next to the
measurement without crossing conflicting classical accesses. Otherwise, it
allocates a one-bit scratch register, exposed as additional circuit storage.
Other uses of the result read a snapshot, including classical expressions,
copies to dynamic indices, and stores in branches. Later measurements may reuse
a destination; saved snapshots retain the earlier result.

### Matrix operations

Dense numeric unitaries remain explicit matrix operations during import and
export. Target compilation synthesizes supported one- and two-qubit matrices to
the target gate set. Dense unitary operations support at most eight qubits.
Qiskit import preserves inverse, numeric power, and closed-control modifiers on
dense-unitary operations. Export preserves inverse and closed-control modifiers.
Other powers require explicit modifier lowering or synthesis.

### Transpiler layouts

A complete Qiskit `TranspileLayout` maps program qubits to device qubits and
records routing. Import stores those numeric maps as `mqt.layout` on the program
module; export constructs a Qiskit layout from them. Copies, MLIR serialization,
and QC/QCO conversions preserve the metadata. Pass pipelines clear it by
default. Use `preserve_layout=True` for
[custom pass sequences](target_compilation.md#custom-pass-sequences) only when
the passes keep wire and site identities or update the layout.

```python
program = QCProgram.from_qiskit(transpiled_circuit)
restored = program.to_qco().to_qc().to_qiskit()
```

Compiling a mapped circuit to Qiskit or QPY requires a device target or an
explicit `ignore_input_layout=True`. Use `to_qiskit()` for a direct conversion
that preserves the layout.

Device compilation composes an imported layout with MQT Core's placement and
routing. The compiled circuit keeps the program qubits and final layout of the
input, including the output permutation of SWAPs that Qiskit elided. To treat
the current wires of a mapped circuit as fresh program qubits instead, pass
`ignore_input_layout=True` to `compile_program`. Pass
`include_output_layout=False` to omit the layout from a Qiskit circuit or
explicit `OutputFormat.QPY` result while keeping the physical wires and
measurement destinations. MQT Core raises `ValueError` if the input or output
format does not support the requested option.

In MQT Core's `mqt.layout`, `initial[i]` maps program qubit `i` to its device
position before routing. If `routing` is present, `routing[initial[i]]` is its
final position. The optional `sites` array maps positions to target site IDs;
imported Qiskit layouts without this array use circuit-wire positions. These
maps concern quantum placement. They do not describe classical result order,
which is handled separately by {py:class}`~mqt.core.mlir.ResultLayout`.

The numeric mapping requires complete layouts and omits Qiskit input register
names and ancilla labels. See {doc}`MQT dialect <MQT>` for the metadata schema
and {doc}`target compilation <target_compilation>` for placement.

Names passed between Qiskit and the compiler must not contain NUL characters.
Loop lists with jumps and switch cases with variables are supported within the
64-level nesting and definition-expansion limits. Unsupported programs fail
without exposing a partial result.

## Version compatibility

The binding imports Qiskit only when circuit translation is requested. It
accepts Qiskit {code}`>=2.5,<3` and selects the newest bundled C API adapter
whose minimum version is satisfied by the installed native API. Qiskit 2.5 uses
its own adapter; later minors use the 2.6 adapter until another is needed. The
upstream test runs the shipping adapters against Qiskit main.

Qiskit's
[C API is experimental](https://quantum.cloud.ibm.com/docs/en/api/qiskit-c/index)
and may change between minor releases. Forward minor compatibility is
optimistic: an incompatible native ABI can crash the process. Use a tested
Qiskit minor in environments that require a fixed compatibility baseline.
