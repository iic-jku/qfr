---
file_format: mystnb
kernelspec:
  name: python3
mystnb:
  number_source_lines: true
---

# MQT Compiler Collection

The MQT Compiler Collection translates and optimizes quantum programs for
simulators, hardware, and other compilers. It handles quantum operations
together with classical calculations, branches, and loops, including feedback
from measurements.

The compiler uses MLIR and LLVM internally. You can work with it through any of
three interfaces; all use the same program representations and transformations:

| Interface    | Entry point                                                         |
| ------------ | ------------------------------------------------------------------- |
| Command line | `mqt-core compile`, with examples below                             |
| Python       | {py:mod}`mqt.core.mlir`                                             |
| C++          | [Source-tree compiler API](target_compilation.md#c-source-tree-api) |

For a guided explanation of the representations and transformations, start with
the {doc}`getting-started tutorial <../tutorials/index>`. This guide documents
the interfaces and options for applying those concepts.

The Python examples below accept source strings, {code}`.qasm`, {code}`.mlir`,
{code}`.jeff`, and {code}`.qke` files, Qiskit
{py:class}`~qiskit.circuit.QuantumCircuit` objects, and typed compiler programs.
Select an output format to choose where compilation stops and which program type
is returned, or use the [default selection rules](#select-an-output-format).
When compilation takes a typed MLIR program, it transfers ownership of that
program to the compiler: the original object becomes invalid, even if
compilation fails. Set `copy=True` to keep it available for another use. The
same rule applies to conversions between typed MLIR programs. Strings, paths,
Qiskit circuits, and OpenQASM text programs remain reusable.

When writing QC or QCO MLIR, mark one public, top-level function definition with
`mqt.entry_point`. This identifies where execution starts. Every other function
in the module must be private. The same requirements apply to text and bytecode.
Circuit and OpenQASM importers set the attribute and visibility for you.

Install {doc}`MQT Core <../installation>` and import the compiler interface:

```{code-cell} ipython3
from mqt.core.mlir import OutputFormat, QCProgram, QIRProfile, compile_program
```

To compile for a configured QDMI device, see
{doc}`target compilation <target_compilation>`.

## Compile an OpenQASM program

The following OpenQASM program prepares a Bell state and records the outcome of
measuring both qubits.

```{code-cell} ipython3
bell_qasm = """OPENQASM 3.0;
include "stdgates.inc";

qubit[2] q;
bit[2] result;

h q[0];
cx q[0], q[1];
result = measure q;
"""

compiled = compile_program(bell_qasm, output=OutputFormat.QC)
print(compiled.ir)
```

`OutputFormat.QC` runs the standard optimization pipeline and returns a
{py:class}`~mqt.core.mlir.QCProgram`. Its {py:attr}`~mqt.core.mlir.Program.ir`
property exposes the textual MLIR representation for inspection and debugging.
Programs do not need to be written in MLIR to use the compiler.

For versionless OpenQASM text, use
`compile_program(QCProgram.from_openqasm_str(source))`. Automatic source-string
detection uses the `OPENQASM` header; see {doc}`OpenQASM` for supported input
syntax.

## Compile a CUDA-Q kernel

To compile a CUDA-Q kernel without running it, pass its specialized Quake MLIR
to {py:meth}`~mqt.core.mlir.QCProgram.from_quake` and call `compile_program` on
the result. Import requires one unmapped, straight-line entry point with static
qubit allocations, no return values and no live arguments. Measure at least one
qubit. Each qubit can be measured once, after its last gate or reset. The result
register contains the measured qubits in allocation order. MQT Core's `sample`
returns counts with bit zero on the right.
[CUDA-Q sampling](../qdmi/index.md#sample-a-cuda-q-kernel) puts it on the left.

In CUDA-Q 0.17, get the specialized module with
`module = cudaq.synthesize(kernel, *args).qkeModule`. Use
`module.operation.get_asm(print_generic_op_form=True)` for generic assembly or
`module.operation.write_bytecode(buffer, desired_version=4)` for bytecode in a
binary stream. Version 4 preserves the gate attributes that MQT Core reads
without loading CUDA-Q.

Save either representation in a `.qke` file to use it with `compile_program`,
`mqt-core compile` or `mqt-core run` on a machine without CUDA-Q. For other file
extensions, specify `mqt-core compile --input-format=quake`.

## Inspect a quantum program

Use `inspect()` on a {py:class}`~mqt.core.mlir.QCProgram` or
{py:class}`~mqt.core.mlir.QCOProgram` to obtain a snapshot of resource
information and static operation counts:

```{code-cell} ipython3
info = compiled.inspect()
print("Qubits:", info.num_qubits)
print("Control flow:", info.has_control_flow)
print("Static device sites:", info.static_qubits)
print("Gates:", info.num_gates)
print("Single-qubit gates:", info.num_single_qubit_gates)
print("Two-qubit gates:", info.num_two_qubit_gates)
print("Gates by operation:", info.gate_counts)
print("Entry-point control flow:", info.control_flow_counts)
print("All MLIR operations:", info.operation_counts)

qco = compiled.to_qco()
print("QCO two-qubit gates:", qco.inspect().num_two_qubit_gates)
```

For an individual count, use `num_gates()`, `num_single_qubit_gates()`,
`num_two_qubit_gates()`, `gate_counts()`, `control_flow_counts()`, or
`operation_counts()` directly on the program. These methods compute only the
requested count. `operation_counts()` is available on every MLIR program type.

MQT Core's static gate count describes the entry-point IR. Each gate in a
structured control-flow region counts once, regardless of runtime paths or loop
iterations. This metric counts unitary operations, measurements, and resets.
Measurements and resets count as single-qubit gates. Barriers are excluded from
gate counts and appear in `operation_counts`. Each modifier or unitary call
counts as one gate. Controls on a single primitive gate add a `c` per control:
`cx`, `cz`, `crx`, `cswap`, or `ccx`. Other single-gate modifiers retain their
structure: `inv(h)`, `pow(rx)`, `ctrl(inv(x))`, or `ctrl(2,inv(x))` for two
controls. Parameters, including power exponents, do not split histogram buckets.
Modifiers with multiple body gates or unused target operands use `ctrl`, `inv`,
or `pow`. Calls use the callee name. Explicit global-phase operations count
under `gphase`.

`control_flow_counts` counts entry-point branch and region-control operations by
their full MLIR names, such as `scf.for`, `scf.while`, `scf.if`, or `qco.if`.
Every region counts once; callees are not expanded and region terminators such
as `scf.yield` are excluded.

`operation_counts` gives a full structural overview by MLIR operation name. It
includes the root module, helper functions, modifier bodies, terminators, and
nested modules. A controlled X therefore contributes both `qc.ctrl` and `qc.x`
to this histogram, while contributing one `cx` to `gate_counts`. Its scope
matches MLIR's
[`print-op-stats` pass](https://mlir.llvm.org/docs/Passes/#-print-op-stats).

`num_qubits` counts allocated qubits, or distinct static device site IDs. It is
`None` when the width is unknown or a size calculation overflows. Runtime-sized
allocations and quantum entry-point inputs have unknown width. Site IDs need not
be contiguous: a program using only site 5 has one qubit and
`static_qubits == [5]`. Resource inspection and `has_control_flow` include
helper functions and exclude nested modules. These resource counts describe
declared capacity rather than peak live width or the original layout width.

### C++ API

In C++ module passes, use `getAnalysis<mlir::QuantumProgramAnalysis>().info()`
from `mqt/Compiler/Programs.h` to share inspection results. MLIR manages the
cache between passes. Read-only passes can preserve this cache; passes that
change the reported information must not preserve it. Direct IR edits require
explicit invalidation. Calling `inspect()` always computes fresh results.

For gate dependencies, MLIR provides `getForwardSlice` and `getBackwardSlice` in
`mlir/Analysis/SliceAnalysis.h`.

## Bind program parameters

QC and QCO programs expose named f64 scalar and fixed-length, one-dimensional
array inputs through `parameters`. Use `bind_parameters` to bind all or some
inputs in place, or use `copy=True` to return an independent bound program:

```{code-cell} ipython3
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter

circuit = QuantumCircuit(1)
circuit.ry(Parameter("theta"), 0)
parameterized = QCProgram.from_qiskit(circuit)
assert parameterized.parameters == ["theta"]
bound = parameterized.bind_parameters({"theta": 0.5}, copy=True)
assert bound.parameters == []
assert parameterized.parameters == ["theta"]
```

OpenQASM 3 `input float` and `input float[64]` declarations use the same named
input API. Both frontends can retain symbolic `f64` parameters through QC and
QCO transformations. Partial binding preserves unbound inputs and their source
identities. For an array input, pass a sequence or NumPy array, for example
`program.bind_parameters({"angles": [0.1, 0.2]})`. Each array must have the
expected length and contain only finite values.

Input validation leaves the program unchanged on failure. Binding folds
expressions using the supplied values and preserves remaining inputs, including
unused ones. Folding failures may leave the program modified; bind a copy to
preserve the original. Bind array inputs before OpenQASM export; QIR requires
all parameters to be bound.

## Select an output format

With no target or an explicit `CompilerTarget`, omitting `output` preserves the
input's program family:

| Input                                             | Default result         |
| ------------------------------------------------- | ---------------------- |
| Qiskit `QuantumCircuit`                           | `QuantumCircuit`       |
| `QCProgram`, QC MLIR text, or QC `.mlir` file     | `QCProgram`            |
| `QCOProgram` or QCO `.mlir` file                  | Optimized `QCOProgram` |
| `JeffProgram` or `.jeff` file                     | `JeffProgram`          |
| `OpenQASMProgram`, OpenQASM text, or `.qasm` file | `OpenQASMProgram`      |

A QDMI backend, device, registered device ID or `TargetEnvironment` defaults to
a `CompiledProgram` containing the serialized program and its execution format.
Other Qiskit backends and targets default to a `QuantumCircuit`.

An explicit `output` selects the representation independently of the input
family and target:

| Purpose                                      | Output format                                          | Result type       |
| -------------------------------------------- | ------------------------------------------------------ | ----------------- |
| Inspect frontend translation                 | `OutputFormat.QC_IMPORT`                               | `QCProgram`       |
| Inspect QCO immediately after conversion     | `OutputFormat.QCO`                                     | `QCOProgram`      |
| Inspect QCO after optimization               | `OutputFormat.QCO_OPTIMIZED`                           | `QCOProgram`      |
| Obtain the optimized circuit                 | `OutputFormat.QC`                                      | `QCProgram`       |
| Obtain a Qiskit circuit                      | `OutputFormat.QISKIT`                                  | `QuantumCircuit`  |
| Serialize a Qiskit-compatible binary circuit | `OutputFormat.QPY`                                     | `bytes`           |
| Emit an optimized OpenQASM program           | `OutputFormat.OPENQASM3`                               | `OpenQASMProgram` |
| Emit IQM JSON for a target                   | `OutputFormat.IQM_JSON`                                | `IQMJSONProgram`  |
| Convert to the jeff dialect                  | `OutputFormat.JEFF`                                    | `JeffProgram`     |
| Generate QIR                                 | `OutputFormat.QIR_BASE` or `OutputFormat.QIR_ADAPTIVE` | `QIRProgram`      |

The raw `QC_IMPORT` and `QCO` checkpoints stop before target compilation and
cannot be combined with `target`. A QDMI target with no explicit `output`
returns a `CompiledProgram` in an automatically selected native format. To
select an exact execution format, use `TargetEnvironment.from_device`. See
{doc}`target_compilation` for execution-format selection and submission.

For example, select optimized QCO to inspect the representation after the
default QCO pass pipeline:

```{code-cell} ipython3
optimized = compile_program(bell_qasm, output=OutputFormat.QCO_OPTIMIZED)
print(optimized.ir)
```

## Emit OpenQASM

Request {py:attr}`~mqt.core.mlir.OutputFormat.OPENQASM3` to emit the program
after the normal QCO optimization and conversion back to QC:

```{code-cell} ipython3
openqasm = compile_program(bell_qasm, output=OutputFormat.OPENQASM3)
print(openqasm.source)
```

The returned {py:class}`~mqt.core.mlir.OpenQASMProgram` owns its source and can
write it directly:

```{code-cell} ipython3
from pathlib import Path
from tempfile import TemporaryDirectory

with TemporaryDirectory() as directory:
    path = Path(directory) / "bell.qasm"
    openqasm.write(path)
    reparsed = QCProgram.from_openqasm_file(path)

assert reparsed.is_valid
```

For direct export, {py:meth}`~mqt.core.mlir.QCProgram.to_openqasm3` preserves
the qubit layout and output registers of the QC program. It consumes the program
even on failure. Set `copy=True` to keep the original. The resulting
{py:class}`~mqt.core.mlir.OpenQASMProgram` can be passed directly to
{py:func}`~mqt.core.mlir.compile_program`:

```{code-cell} ipython3
recompiled = compile_program(openqasm, output=OutputFormat.QC_IMPORT)
assert isinstance(recompiled, QCProgram)
```

The exporter supports structured control flow and runtime indices for program
qubits and classical bits. Mapped physical qubits must have fixed indices.
Export fails if the program still contains runtime safety assertions or
undefined values that are still used. See {doc}`OpenQASM` for the complete
support table.

## Use Qiskit circuits directly

Install {code}`mqt-core[qiskit]` with a supported version listed in
{doc}`qiskit`. Compiling a {py:class}`~qiskit.circuit.QuantumCircuit` for a
Qiskit backend returns a circuit by default:

```{code-cell} ipython3
from qiskit import QuantumCircuit
from qiskit.providers.fake_provider import GenericBackendV2

qiskit_bell = QuantumCircuit(2, 2)
qiskit_bell.h(0)
qiskit_bell.cx(0, 1)
qiskit_bell.measure(range(2), range(2))

backend = GenericBackendV2(3, basis_gates=["sx", "x", "rz", "cx"])
compiled_qiskit = compile_program(qiskit_bell, target=backend)
assert isinstance(compiled_qiskit, QuantumCircuit)
assert compiled_qiskit.num_qubits == backend.num_qubits
assert compiled_qiskit.layout is not None
```

Omit `target` for target-independent optimization. Use
{py:meth}`~mqt.core.mlir.QCProgram.from_qiskit` to work with the typed compiler
programs directly. {py:meth}`~mqt.core.mlir.QCProgram.to_qiskit` and
{py:meth}`~mqt.core.mlir.QCOProgram.to_qiskit` export the current program and
consume it by default, including when export fails. Pass `copy=True` to preserve
it, and `target=target` to map compiler site IDs to physical qubits:

```{code-cell} ipython3
direct = QCProgram.from_qiskit(qiskit_bell)
restored = direct.to_qiskit(copy=True)
assert direct.is_valid
assert restored.count_ops() == qiskit_bell.count_ops()
```

See {doc}`qiskit` for supported circuit features and translation limitations.

## Run passes explicitly

{code}`QCProgram`, {code}`QCOProgram`, {code}`JeffProgram`, and
{code}`QIRProgram` own their MLIR modules. Conversions between these MLIR-backed
program objects consume their source by default, avoiding an implicit copy of a
potentially large module. Pass {code}`copy=True` when the source must remain
available. {code}`OpenQASMProgram` instead owns immutable source text and
remains reusable when passed to {code}`compile_program`.

`cleanup()` folds classical expressions, removes structural scaffolding and
normalizes global phases. To cancel, combine or specialize quantum gates, use
`simplify-quantum` or an optimization method such as
`merge_single_qubit_rotation_gates()`.

The following example keeps the imported QC program, applies transformations to
QCO, and converts the result back to QC:

```{code-cell} ipython3
qc = QCProgram.from_openqasm_str(bell_qasm)
qco = qc.to_qco(copy=True)
qco.cleanup()
qco.merge_single_qubit_rotation_gates()
qco.lift_hadamards()
final_qc = qco.to_qc()

assert qc.is_valid
assert not qco.is_valid
print(final_qc.ir)
```

Architecture-independent QCO transformations can also be composed with MLIR's
textual pass-pipeline syntax. The same pass names and options are accepted by
{code}`mqt-core compile`:

```{code-cell} ipython3
custom = compile_program(
    bell_qasm,
    output=OutputFormat.QCO_OPTIMIZED,
    qco_pipeline="hadamard-lifting,merge-single-qubit-rotation-gates",
)
assert custom.is_valid
print(custom.ir)
```

After rotation merging, the default pipeline groups controlled gates with the
same ordered controls and targets. Canonicalization cancels named inverses and
combines constant rotations inside each group, retaining controlled phase.
Runtime bodies remain grouped for later binding or explicit fusion. Grouping
follows the same linear wires within one block, across independent operations
and scalar parameter computations. It preserves loop structure and does not
combine across iterations. The standalone pass is `combine-controlled-gates`.

Pauli twirling is available as an opt-in textual pass. It supports CX, CZ, ECR,
and iSWAP gates, keeps every inserted Pauli operation (including identities)
explicit, and preserves the exact global phase. The seed defaults to {code}`42`:

```{code-cell} ipython3
twirled = compile_program(bell_qasm, output=OutputFormat.QCO)
twirled.run_pass_pipeline("pauli-twirl-2q-gates{seed=42}")
print(twirled.ir)
```

Each invocation produces one deterministic realization; omitting the seed
reproduces the realization selected by {code}`seed=42`. To construct an ensemble
for noise tailoring, transform copies with different seeds, execute them, and
aggregate their measurement results. Different seeds are not guaranteed to
produce distinct realizations.

This is a raw-QCO transformation. It does not place twirling relative to target
mapping or synthesis and does not guarantee that the result uses a target's
native gate set. Target-aware twirling is not currently available through the
target compilation pipeline.

Qubit reuse reduces the number of physical qubits needed by scheduling
independent parts of a circuit in sequence. Two independent measured qubits can
share a physical qubit if it is reset between uses. Use `reuse_qubits()` to
apply this transformation directly, or `run_qubit_reuse_pipeline()` to prepare
the program first.

The example below uses individual QCO qubit values. Register operations and
intervening classical stores can prevent `reuse_qubits()` from establishing that
reuse is safe:

```{code-cell} ipython3
from mqt.core.mlir import QCOProgram

independent_qubits = """module {
  func.func @main() -> (i1, i1) attributes {mqt.entry_point} {
    %q0 = qco.alloc : !qco.qubit
    %q1 = qco.alloc : !qco.qubit
    %h0 = qco.h %q0 : !qco.qubit
    %h1 = qco.h %q1 : !qco.qubit
    %m0, %c0 = qco.measure %h0 : !qco.qubit
    %m1, %c1 = qco.measure %h1 : !qco.qubit
    qco.sink %m0 : !qco.qubit
    qco.sink %m1 : !qco.qubit
    return %c0, %c1 : i1, i1
  }
}
"""
raw_reuse = QCOProgram.from_mlir_str(independent_qubits)
before = raw_reuse.ir.count("qco.alloc")
raw_reuse.reuse_qubits()

composite_reuse = QCOProgram.from_mlir_str(independent_qubits)
composite_reuse.run_qubit_reuse_pipeline()
assert raw_reuse.is_valid and composite_reuse.is_valid
after = raw_reuse.ir.count("qco.alloc")
assert before == 2 and after == 1
print(f"Qubit allocations: {before} → {after}")
print(raw_reuse.ir)
```

The same flows can be composed with the default optimization pipeline in the
compiler driver:

```console
mqt-core compile input.qasm --emit=qco-optimized \
  --pass-pipeline='builtin.module(reuse-qubits,mqt-qco-default)'
mqt-core compile input.qasm --emit=qco-optimized \
  --pass-pipeline='builtin.module(mqt-qubit-reuse,mqt-qco-default)'
```

The {code}`mqt-qubit-reuse` pipeline moves measurements and replaces classical
controls with quantum controls before applying {code}`reuse-qubits`. It also
runs {code}`remove-dead-gates`, which can remove gates whose results are unused,
including operations on unmeasured qubits. Use these passes only when those
results may be discarded.

The {code}`qco_pipeline` argument replaces the default QCO optimization
pipeline. It is applied when compilation proceeds beyond the raw
{code}`OutputFormat.QCO` checkpoint.

To optimize a QCO program while retaining helper calls, use
`qco_program.run_pass_pipeline("quantum-ipo")` or run the registered pipeline on
QCO input:

```console
mqt-core compile helpers.mlir --run-pipeline --pass-pipeline='builtin.module(quantum-ipo)'
```

MLIR propagates shared classical constants and removes unused private helpers.
At ordinary calls ({code}`func.call`), the pipeline can pass individual register
slots as qubits and move overlapping scratch allocations into the caller when
doing so preserves peak qubit use. To also inline helpers that retain local
scratch, use {code}`quantum-ipo,inline,symbol-dce`. Mapping and QIR lowering
require allocations in the entry block. Scratch inside a loop must reach that
block, for example through loop unrolling, before those stages.

For ordinary calls and named gate calls ({code}`qco.call`), the pipeline
specializes helpers for exact constant angles and, at forward calls, known qubit
states. It cancels inverse gates at either end of a private helper. If only some
callers cancel a leading fixed single-qubit gate, the pass moves it to the
callers that still need it when the total gate count stays the same or falls.

## Serialize programs and generate QIR

{py:class}`~mqt.core.mlir.JeffProgram` holds MLIR in the {code}`jeff` dialect.
Use {py:meth}`~mqt.core.mlir.JeffProgram.to_bytes` or
{py:meth}`~mqt.core.mlir.JeffProgram.write` to serialize it. The bytes or file
can be loaded and compiled again in a later process.

The {doc}`jeff guide <../jeff>` describes buffer and file interfaces and the
supported conversion. The {doc}`exchange tutorial <../tutorials/jeff_exchange>`
checks phase and structured control flow across a serialization handoff.

```{code-cell} ipython3
from pathlib import Path
from tempfile import TemporaryDirectory

with TemporaryDirectory() as directory:
    path = Path(directory) / "bell.jeff"
    jeff = compile_program(bell_qasm, output=OutputFormat.JEFF)
    jeff.write(path)
    restored = compile_program(path, output=OutputFormat.QC)

assert restored.is_valid
```

For an already compiled QC program, use
{py:meth}`~mqt.core.mlir.QCProgram.to_iqm_json` with its target to serialize
PRX/CZ gates and terminal readout without routing or synthesis. The exporter
normalizes and discards entry-point global phase, uses target site names, and
requires one terminal measurement for each output bit.

To generate QIR, select a target profile. {py:class}`~mqt.core.mlir.QIRProgram`
provides the QIR MLIR through {py:attr}`~mqt.core.mlir.Program.ir` and the
translated LLVM IR through {py:meth}`~mqt.core.mlir.QIRProgram.to_llvm_ir`.
Compilation to Base unrolls counted loops whose bounds and steps fold to
constants and folds their classical expressions, with a limit of one billion
cloned loop-body operations. Use Adaptive QIR for runtime-dependent loops or to
retain structured iteration.

```{code-cell} ipython3
qir = compile_program(bell_qasm, output=OutputFormat.QIR_BASE)
assert qir.profile is QIRProfile.BASE
print(qir.to_llvm_ir())
```

Use {py:meth}`~mqt.core.mlir.QIRProgram.to_bitcode` to obtain LLVM bitcode as
{code}`bytes`, or {py:meth}`~mqt.core.mlir.QIRProgram.write_bitcode` to write a
{code}`.bc` file directly. These exports consume the program; set `copy=True`
when another export or inspection must follow. The
[QIR guide](../qir/index.md#execute-llvm-text-or-bitcode) compiles both
profiles, inspects capability flags, and executes the generated bytes with DDSIM
through QDMI.

MQT Core selects the QIR serialization from the output filename. Use {code}`.ll`
for textual LLVM IR and {code}`.bc` for LLVM bitcode:

```console
mqt-core compile input.qasm --emit=qir-base -o output.ll
mqt-core compile input.qasm --emit=qir-adaptive -o output.bc
```

Writing QIR to standard output also produces textual LLVM IR. All other output
filenames, including filenames without an extension, produce bitcode.

The {doc}`QC <QC>`, {doc}`QCO <QCO>`, and {doc}`QTensor <QTensor>` references
describe the underlying operations. See {doc}`Conversions` for conversions
between dialects.
