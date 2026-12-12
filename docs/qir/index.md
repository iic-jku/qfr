---
file_format: mystnb
kernelspec:
  name: python3
mystnb:
  number_source_lines: true
---

# QIR in the MQT

The [Quantum Intermediate Representation (QIR)](https://www.qir-alliance.org)
expresses quantum programs in [LLVM IR](https://llvm.org/). The MQT Compiler
Collection compiles OpenQASM, Qiskit circuits, and its own program objects to
QIR. Quantum operations become calls to quantum instruction set (QIS) functions,
while LLVM instructions express classical computation and control flow. A QIR
profile specifies which features an execution environment must support.

The bundled DDSIM device executes QIR through QDMI, with the same job and result
API used for OpenQASM.

This notebook follows that complete path: compile a program, inspect its profile
and capability flags, choose LLVM text or bitcode, and retrieve counts or QIR
output records. See {cite:p}`stadeTowardsSupportingQIR2025` for background on
QIR support in MQT.

Download {download}`this notebook <../_build/jupyter_execute/qir/index.ipynb>`
and the shared {download}`requirements.txt <../tutorials/requirements.txt>`.
Follow the {doc}`notebook setup <../tutorials/index>` to run it locally. All
examples use the bundled simulator and need no hardware account.

For experiments that compare static circuits with measurement feedback, continue
with the {doc}`QIR tutorial <../tutorials/qir_execution>`.

## Compile a Base Profile program

Use the Base Profile for a circuit whose measurements do not control subsequent
quantum operations and whose QIR calls use constant arguments without runtime
storage. Native gates that pack controls into runtime arrays require the
Adaptive Profile. This Bell circuit produces the outcomes `00` and `11`.

```{code-cell} ipython3
from mqt.core.mlir import OutputFormat, QIRProfile, compile_program

bell_qasm = """OPENQASM 3.0;
include "stdgates.inc";
qubit[2] q;
h q[0];
cx q[0], q[1];
bit[2] result = measure q;
"""

base = compile_program(bell_qasm, output=OutputFormat.QIR_BASE)
assert base.profile is QIRProfile.BASE
base_llvm = base.to_llvm_ir(copy=True)
print(base_llvm)
```

For synchronous simulation, the program provides `sample(shots=1024, seed=None)`
and `simulate()` without consuming it. These use the bundled DDSIM worker;
`simulate()` returns an uncollapsed NumPy statevector in QIR runtime qubit
order, which can differ from source-circuit order after compilation. It rejects
reset or measurement-dependent feedback. The top-level `mqt.core.mlir.sample`
and `simulate` functions also accept compiled QIR programs.

```{code-cell} ipython3
print(base.sample(shots=32, seed=71))
print(base.simulate())
```

The returned {py:class}`~mqt.core.mlir.QIRProgram` owns the compiled program.
Its {py:meth}`~mqt.core.mlir.QIRProgram.to_llvm_ir` method consumes it and
returns LLVM assembly. Here, `copy=True` keeps the program for bitcode export
below. The entry-point attributes identify `base_profile`, the output schema,
and the required static qubit and result capacities. The module flags identify
the selected QIR version and whether the program allocates resources
dynamically. The compiler selects the lowest supported version that meets both
the program's requirements and the target's version range. Static programs can
use QIR 2.0. Dynamic qubit or result allocation and runtime arrays require 2.1.
Output labels and `array_record_output` work with either version. Recording an
entire Result array with `result_array_record_output` requires 2.1.

A target range of `>=2.1,<3` selects 2.1 even for a static program. A bare
version such as `2.1` sets an upper bound within the same major version.

For a custom pipeline, a {py:class}`~mqt.core.mlir.QCProgram` also provides
`to_qir(QIRProfile.BASE)` and `to_qir(QIRProfile.ADAPTIVE)`. These conversions
consume the program unless `copy=True` is set. Both profiles lower supported
controls, inverses, and powers on individual operations, simplify the emitted
LLVM IR, and attach its QIR metadata. Base conversion requires straight-line
quantum operations. Adaptive conversion retains loops and promotes eligible
classical memory to SSA values. Use `compile_program` to inline calls with
quantum-register arguments, unroll eligible multi-operation modifiers and
bounded Base loops, and apply circuit optimizations. It also consumes typed MLIR
programs unless `copy=True` is set.

## Execute LLVM text or bitcode

For a synchronous result, pass LLVM text as `str` or bitcode as `bytes` to
`sample` or `simulate`. MQT Core reads the entry point's Base or Adaptive
profile and the QIR version from module metadata. Omit `seed` for fresh
randomness or pass an unsigned 32-bit integer for reproducible sampling.
Reproducibility requires the same program, build, execution path, and worker
configuration. A profile declaration is not LLVM conformance validation. Use the
QDMI job API below for asynchronous execution and additional result types.

```{code-cell} ipython3
from mqt.core.mlir import sample, simulate

print(sample(base_llvm, shots=32, seed=71))
print(simulate(base_llvm))
```

When submitting a QDMI job, choose the format for both the serialized data and
the profile declared on its entry point. The DDSIM worker rejects a mismatch
before running the program.

| Profile  | LLVM text (`str`)                   | LLVM bitcode (`bytes`)              |
| -------- | ----------------------------------- | ----------------------------------- |
| Base     | `ProgramFormat.QIR_BASE_STRING`     | `ProgramFormat.QIR_BASE_MODULE`     |
| Adaptive | `ProgramFormat.QIR_ADAPTIVE_STRING` | `ProgramFormat.QIR_ADAPTIVE_MODULE` |

Open DDSIM by its stable device ID and submit the Base program as text:

```{code-cell} ipython3
from mqt.core.qdmi import ProgramFormat
from mqt.core.qdmi import open_device

device = open_device("mqt.ddsim.default")
job = device.submit_job(base_llvm, ProgramFormat.QIR_BASE_STRING, num_shots=256, seed=7)
assert job.wait()
counts = job.get_counts()
assert set(counts) <= {"00", "11"} and sum(counts.values()) == 256
counts
```

Use {py:meth}`~mqt.core.mlir.QIRProgram.to_bitcode` to serialize the same
program to LLVM bitcode, then submit those bytes without an intermediate file:

```{code-cell} ipython3
bitcode = base.to_bitcode()
assert isinstance(bitcode, bytes)
binary_job = device.submit_job(bitcode, ProgramFormat.QIR_BASE_MODULE, num_shots=256, seed=7)
assert binary_job.wait()
assert binary_job.get_program(bytes) == bitcode
assert binary_job.get_counts() == counts
print(f"Bitcode: {len(bitcode)} bytes")
print(binary_job.get_counts())
```

To save these programs, use `Path("bell.bc").write_bytes(bitcode)` or
`Path("bell.ll").write_text(base_llvm)` after importing `Path` from `pathlib`.
For a program that has not yet been exported, `write_bitcode(path)` consumes it
and writes bitcode directly. The command-line equivalents are:

```console
mqt-core compile bell.qasm --emit=qir-base -o bell.ll
mqt-core compile bell.qasm --emit=qir-adaptive -o bell.bc
```

## Adaptive Profile and capability flags

The Adaptive Profile permits measurement-dependent control flow. This program
measures a superposition, then flips and measures the qubit again if the result
was `1`. It always returns `0`; the loop exits after at most one iteration.

```{code-cell} ipython3
feedback_qasm = """OPENQASM 3.0;
include "stdgates.inc";
qubit q;
h q;
bit result = measure q;
while (result) {
    x q;
    result = measure q;
}
"""

adaptive = compile_program(feedback_qasm, output=OutputFormat.QIR_ADAPTIVE)
assert adaptive.profile is QIRProfile.ADAPTIVE
```

The compiler derives capability flags from the lowered program. There is no need
to write LLVM metadata yourself. Inspect the entry-point attributes and flags:

```{code-cell} ipython3
:tags: [hide-input]

adaptive_llvm = adaptive.to_llvm_ir(copy=True)
for line in adaptive_llvm.splitlines():
    if line.startswith(("attributes #0", "!")):
        print(line)
assert '"qir_profiles"="adaptive_profile"' in adaptive_llvm
assert '"backwards_branching"' in adaptive_llvm
```

For this program, `backwards_branching` records the conditional loop, `arrays`
records the result array, and `dynamic_qubit_management` and
`dynamic_result_management` describe resource allocation. LLVM prints the
conditional-loop bit pattern as `i2 -2` (binary `10`). Other programs can also
carry `int_computations`, `float_computations`, `ir_functions`,
`multiple_target_branching`, `multiple_return_points`, and `writable_results`
flags when their lowered instructions require those capabilities.

A profile name alone does not describe every device's capabilities. When
compiling for a device, use the
{doc}`target-compilation API <../mlir/target_compilation>` to select its
supported operations, program format, and control-flow capabilities. DDSIM
supports this Adaptive program in both encodings:

```{code-cell} ipython3
adaptive_bitcode = adaptive.to_bitcode()
for payload, program_format in (
    (adaptive_llvm, ProgramFormat.QIR_ADAPTIVE_STRING),
    (adaptive_bitcode, ProgramFormat.QIR_ADAPTIVE_MODULE),
):
    adaptive_job = device.submit_job(payload, program_format, num_shots=32, seed=7)
    assert adaptive_job.wait()
    assert adaptive_job.get_counts() == {"0": 32}
    print(program_format.name, adaptive_job.get_counts())
```

## From a Qiskit circuit to QIR

Pass a Qiskit `QuantumCircuit` directly to `compile_program`, then export the
result as LLVM text or bitcode:

```{code-cell} ipython3
:tags: [hide-input]

from qiskit import QuantumCircuit

circuit = QuantumCircuit(2, 2)
circuit.h(0)
circuit.cx(0, 1)
circuit.measure([0, 1], [0, 1])
circuit.draw("mpl")
```

```{code-cell} ipython3
qir = compile_program(circuit, output=OutputFormat.QIR_BASE)
bitcode = qir.to_bitcode()
```

Select `OutputFormat.QIR_ADAPTIVE` for supported Qiskit control flow. The
{doc}`Qiskit interface guide <../mlir/qiskit>` describes the accepted operations
and circuits. Compilation preserves the input circuit.

When execution is the goal, let the compiler select a device-compatible format:

```{code-cell} ipython3
from mqt.core.mlir import submit_program

compiled = compile_program(circuit, target=device)
qiskit_job = submit_program(compiled, target=device, num_shots=256, seed=7)
assert qiskit_job.wait()
assert set(qiskit_job.get_counts()) <= {"00", "11"}
print(compiled.program_format.name)
print(qiskit_job.get_counts())
```

## Retrieve the QIR output stream through QDMI

Counts summarize the measurement results and Boolean values returned by the
program. To inspect more of the QIR output, capture its textual output stream.
The stream includes labels, array and tuple structure, other recorded scalar
values, and boundaries between shots.

Adaptive compilation records computed Boolean results directly. For classical
registers, it preserves both result order and the values at the time they were
read. Registers containing only measurements can use QIR result arrays when
stores can be combined safely; computed values and runtime-indexed stores use
Boolean storage by default. If the target supports QIR 2.1 arrays and writable
Results, the compiler can also use a Result array for a register that contains
computed bits.

Enable capture with `capture_qir_output=True` and retrieve the stream with
`ddsim.QIR_OUTPUT`.

```{code-cell} ipython3
from mqt.core import ddsim

recorded_job = device.submit_job(
    adaptive_bitcode,
    ProgramFormat.QIR_ADAPTIVE_MODULE,
    num_shots=2,
    seed=7,
    custom_parameters=ddsim.job_parameters(capture_qir_output=True),
)
assert recorded_job.wait()
output = recorded_job.get_custom_result(ddsim.QIR_OUTPUT, str)
assert isinstance(output, str)
assert output.count("START\n") == 2 and output.count("END\t0\n") == 2
print(output, end="")
print("Counts:", recorded_job.get_counts())
assert recorded_job.get_counts() == {"0": 2}
```

**Job result CUSTOM1** contains the captured text. The same capture API works
for Base and Adaptive profiles, with text or bitcode input.

Capture is off by default. The stream uses QIR record order; QDMI shots and
counts place the highest-index bit first. Capture jobs provide both results, and
terminal sampling can also retain an uncollapsed statevector. See
{doc}`DDSIM <../qdmi/ddsim_device>` for capture limits and the C API.

## Execution requirements

The following details matter when exchanging QIR with another compiler or
building on the C++ runtime. For ordinary compilation and execution, the Python
examples above handle serialization, runtime setup, and result retrieval.

### Runtime failures

The
[QIR allocation contract](https://github.com/qir-alliance/qir-spec/blob/main/specification/Memory_Management.md)
provides an optional error-output pointer. This runtime uses it to report
invalid requests and qubit or result limits, releasing partial allocations.
Without that pointer, these failures emit a diagnostic and terminate execution.
Host-memory exhaustion and other unhandled runtime failures also terminate, even
with an error-output pointer; C++ and Python exceptions cannot catch them. Setup
and compilation errors remain recoverable.

Use [DDSIM through QDMI](../qdmi/ddsim_device.md#multi-program-execution) to
contain execution failures in a worker process and keep the host usable.

### Runtime and QIS compatibility

QIR entry points take no arguments and return an `i64` exit code. Bind named
program parameters before lowering to either supported profile. Runtime and QIS
declarations are checked before JIT compilation; a mismatched or unsupported
declaration is reported with its actual and accepted LLVM function types.

QC-to-QIR conversion records direct measurement and CBit-register returns in
source order, including repetitions, and emits exit code 0 for successful
execution. Adaptive Profile also records computed Boolean (`i1`) results
directly, without output-register storage. Other scalar results, including a
constant-zero `i64`, are unsupported. Explicit QC and QCO returns are program
data. Programs without results use a void QC or QCO entry function. These
requirements apply with and without a target. Keep other classical temporaries
local, or use OpenQASM or jeff interchange for wider scalar program outputs.

Adaptive Profile can record owned array snapshots with one to seven static
dimensions, 1 to 100,000 elements, and element type `i1`, `i64`, or `f64`. Each
dimension produces an array record, with Boolean, integer, or double values in
row-major order. Integer records use signed decimal notation for the same 64
bits, including for OpenQASM `uint[64]`. Angles are doubles in radians. An empty
array record cannot convey its element type or trailing dimensions, so
conversion rejects empty arrays. Base Profile rejects all array snapshots.

[Capture the QIR output stream](#retrieve-the-qir-output-stream-through-qdmi)
to read the shape and numeric values. Binary counts include only measurement and
Boolean results. The `mqt-core simulate` and `mqt-core run` commands print
counts and require at least one output bit. For QIR with only numeric outputs,
use the captured stream instead.

Base Profile requires every recorded bit to come from a measurement. Static QIR
Results have no specified initial value. When a read or output can observe an
initial zero, Adaptive compilation initializes the register in Boolean storage
or writes zero to the Result slots. The compiler uses the optional
[writable results extension](https://github.com/qir-alliance/qir-spec/blob/main/specification/profiles/Adaptive_Profile.md#user-content-bullet-12-writable-measurement-results)
only when the target accepts QIR 2.1 and explicitly supports both
`qir.writable-results` and `qir.arrays`. The latter capability allows the
compiler to record the returned register as a Result array.

Measurements and CBit allocations must be in the entry function. A returned
scalar measurement can share Result storage with a register only when constant
store indices exclude overwriting its slot.

When using the C++ QIR builder directly, allocate dynamic qubits before control
flow. Finalization requires an `i64` exit code and rejects Base operations that
need runtime storage, such as a gate that packs its controls into an array.
Choose Adaptive for those gates.

Authored QIR can return explicit exit codes and use scalar output-recording
APIs. These runtime features do not extend the supported QC-to-QIR entry
results.

MQT Core implements the QIR Base and Adaptive Profile runtime APIs. The JIT
accepts one exact LLVM type for each runtime declaration, so unsupported or
outdated overloads fail before execution. Present version flags must be
nonnegative integers with major version 2. Future minor versions are accepted
assuming existing constructs and runtime ABIs remain compatible; unsupported
runtime calls still fail. Authored programs without version flags are accepted;
their runtime declarations still undergo the same type checks.

Classical array copies require ranked memrefs. Fixed contiguous copies use
[LLVM array loads and stores](https://github.com/qir-alliance/qir-spec/blob/2.1/specification/Memory_Management.md#user-content-supported-llvm-array-operations);
other layouts use loops and require the corresponding backwards-branching
capability. Math operations such as `sqrt` lower to LLVM intrinsics. DDSIM
executes these intrinsics, but they are outside the
[floating-point instructions required by QIR](https://github.com/qir-alliance/qir-spec/blob/2.1/specification/profiles/Adaptive_Profile.md#user-content-classical-instructions).
Check the backend's extensions when using these operations.

MQT Core provides dedicated QIS functions for variants with one or two control
qubits, using the `c<gate>` and `cc<gate>` names. Operations with three or more
controls use generic `__ctl` and `__ctladj` specializations. A target that
advertises only a variadic gate uses the generic form even with one or two
controls. The control qubits are passed in an Array; parameterized and
multi-target gates pass their original arguments in a Tuple, following the
QIR-Runner calling convention. MQT accepts these functions as runtime extensions
in authored QIR with either profile attribute. Compiler-generated Base QIR
follows the
[Base Profile instruction restrictions](https://github.com/qir-alliance/qir-spec/blob/2.1/specification/profiles/Base_Profile.md#user-content-entry-point-definition),
which exclude the allocation and stores used by generic controlled calls. Use
Adaptive QIR to retain these native calls, or compile for a target with
dedicated controlled instructions or a gate set that requires decomposition.

MQT's two-angle phased-X rotation gate uses the `prx` QIS stem. The incompatible
QIR-Runner Pauli-axis operation named `r` is not part of MQT's QIS.

### Program data and result access

The {doc}`DDSIM device <../qdmi/ddsim_device>` accepts OpenQASM 2 and 3 and both
QIR profiles as LLVM assembly or bitcode. For other QDMI devices, use
`Device::supportsJob` to check the format, program count, and job parameters
without submitting a job.

Pass LLVM assembly as a `std::string` to `Device::submitJob` or a Python `str`
to `Device.submit_job`. For bitcode, use `std::span<const std::byte>` or Python
`bytes`. Both APIs accept sequences of programs. The Python `num_shots` argument
is optional for device-defined formats that encode the repetition count in the
program.

Use `Job::getProgramBytes()` or `Job.get_program(bytes)` to read the exact
bytes, including embedded or trailing nulls. Text includes its terminator.
`Job::getProgram()` and `Job.get_program()` read null-terminated text and reject
known binary formats even if the data ends in a null byte.

Direct host functions called by the JIT must obey their declared ABI and must
not throw. Host function pointers cannot be sent to a DDSIM worker because they
belong to the host process. `JitSession::create` returns an owned session or an
`llvm::Error`. `run` and the sampling methods return `llvm::Expected<int64_t>`:
a completed program returns its exit code, including nonzero codes. DDSIM
reports a nonzero exit as a failed program. Recoverable validation failures
return owned errors from the JIT. Unhandled QIR runtime failures still
terminate; see [runtime failures](#runtime-failures). Textual output uses a
borrowed `llvm::raw_ostream` that must outlive the session; passing null
disables it.

Each QIR program in a DDSIM job runs independently. Parallel workers can share
compiled code. Each worker has its own runtime, simulator state, and
random-number generator. With capture enabled, each worker records its own
textual output.

### Sampling and state extraction

Sampling supports Base and Adaptive formats. For either profile with an acyclic,
unconditional entry path, constant gate arguments, terminal Z measurements and
scalar result records, DDSIM prepares the DD once and samples it for all shots.
The runtime preserves repeated or reordered results, constant numeric records,
and tuple or array headers. The JIT can recognize a terminal circuit after
inlining a helper. Classical memory accesses, helper calls, or conditional
branches that remain after simplification exclude this optimization. So do
resets, dynamic resources, global destructors, Boolean output records, and
generic controlled argument arrays.

With capture disabled, `JitSession::sampleCounts` can group shots by measurement
outcome and replay their common execution path. Eligible programs can use stack
memory, defined constant globals, deterministic scalar LLVM intrinsics, and
direct QIR calls. A controlled gate can consume temporary arrays or tuples
created and released in its basic block. General heap use, remaining helper
calls, lifecycle hooks, native effects and pointer-address observations require
per-shot execution.

For counts alone, the JIT can also try to defer measurements and sample a
histogram from one retained state. This works with dynamic result arrays. A
classical write replaces the corresponding measurement in the output. Reads and
resets rule out this shortcut. For temporary controlled-gate arguments, the JIT
checks that gates and qubit allocations finish before the first measurement or
release on every path. If a gate uses a measured wire or an allocation reuses a
released wire, the runtime discards the trial and falls back to grouped or
per-shot execution.

A fixed seed reproduces outcomes on the same execution path. Sequences can
differ across sampling algorithms and software versions.

When provided for static resources, `required_num_qubits` and
`required_num_results` specify capacities, and out-of-range IDs are rejected.
Extracted states include unused qubits within the declared capacity, initialized
to zero. Programs without those attributes retain the runtime's inference of
static IDs or dynamic allocations. During sampling, dynamic qubit release resets
and recycles the simulator wire; the qubit limit applies to peak simultaneous
allocations rather than their cumulative number in a shot. Released handles
remain invalid.

Statevector extraction supports Base and Adaptive formats. Base extraction stops
before the first `irreversible` call. The remaining path must reach a return
through unconditional control flow. Its exit code must already be available
before that call. Defined or indirect helpers remain unsupported for Base
extraction.

Adaptive extraction executes classical loops, branches, dynamically computed
gate arguments, dynamic allocations and direct helper calls while deferring Z
measurements. A measured wire cannot participate in later gates, controls or
SWAPs; independent wires may still evolve. Resets and measurement-dependent
computation are unsupported. Result reads must be unused or feed only direct
boolean output records. Indirect calls and unknown external functions are
rejected before execution. Calls cannot re-enter the entry point.
Initialization, when present, must be the first instruction of the entry point.
These restrictions also apply inside helpers.

During Adaptive extraction, each executed allocation adds a zero-initialized
wire. Release calls mark lifetimes without resetting or recycling simulator
wires, so the exported state retains all allocated wires in allocation order,
including unused and released wires. The qubit limit therefore applies to all
allocations in one extraction run. Each run resets the quantum runtime. Output
records are suppressed, and unsupported operations produce a failed QDMI job.
Both profiles preserve global phase and program wire order, including SWAPs.
LLVM target triples must match the host architecture and operating system
because the JIT executes in process.
