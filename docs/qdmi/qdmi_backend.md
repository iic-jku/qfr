---
file_format: mystnb
kernelspec:
  name: python3
mystnb:
  number_source_lines: true
  output_stderr: remove
---

# Qiskit Backend Integration

{py:class}`~mqt.core.plugins.qiskit.backend.QDMIBackend` exposes a QDMI device
as a Qiskit {py:class}`~qiskit.providers.BackendV2`. Compile circuits for that
backend before calling
{py:meth}`~mqt.core.plugins.qiskit.backend.QDMIBackend.run`.

## Installation

```console
uv pip install "mqt-core[qiskit]"
```

## Quickstart

```{code-cell} ipython3
from qiskit import QuantumCircuit
from mqt.core.plugins.qiskit import DDSIMBackend

backend = DDSIMBackend(num_qubits=2, max_workers=1)
qc = QuantumCircuit(2)
qc.h(0)
qc.cx(0, 1)
qc.measure_all()
native = backend.compile(qc)
job = backend.run(native, shots=1024, memory=True, seed_simulator=71)
result = job.result()
print(f"Bell counts: {result.get_counts()}")
```

`DDSIMBackend` opens the built-in DD simulator. `seed_simulator` accepts `None`
for fresh randomness or an unsigned 32-bit integer. `max_workers=0` selects
automatic concurrency and `1` runs serially. Set it on the backend or override
it for a single `run`. Circuit `i` uses `(seed_simulator + i) % 2**32`,
including on retry. Each run starts again at `seed_simulator`. Fixed seeds
reproduce samples with the same program, build, execution path, shot count, and
worker configuration. Use `backend.sampler()` and `backend.estimator()` for
Qiskit V2 primitives.

Choose `num_qubits` to cover the circuit width. It limits target construction
and the idle qubits added by Qiskit for an explicit layout. Omitting it selects
all 65,535 sites. See {doc}`ddsim_device` for session configuration.

`run` expects gates and qubit placements that the device can execute. It checks
the circuit and submits it, so compile first with Qiskit's `transpile` or
`backend.compile`. Bind parameters before compilation when the device restricts
their values. Some services require a provider-specific backend.

## Provider and Device Discovery

```{code-cell} ipython3
from mqt.core.plugins.qiskit import QDMIProvider

provider = QDMIProvider()
print([backend.name for backend in provider.backends()])
```

`provider.backends(name="DDSIM")` filters names. Open a known device directly
with `QDMIBackend.from_device_id`. For registry setup, see {doc}`configuration`.

## Authentication

`QDMIBackend.from_device_id` and `QDMIProvider.get_backend_by_device_id` accept
{py:class}`~mqt.core.typing.QDMISessionParameters`, including `base_url`,
`token`, and `auth_file`. The driver defines their meaning and precedence;
provider libraries may also use environment variables or credential stores.
Discovery opens fresh sessions without explicit authentication parameters.

## Device Capabilities and Target

Use `backend.target` to inspect the gates and placements available to Qiskit's
transpiler. Qubit indices are physical site IDs and can have gaps. Placement
requires a native single-qubit gate on the site. If the device supports
measurement, that site must also support readout. Qiskit reports durations and
coherence times in seconds when the device supplies a physical time unit.

The target gives distinct names to fixed-parameter variants. It represents
unrecognized fixed-arity operations as opaque gates. Control flow and classical
assignment follow the capabilities of the selected payload format. Query an
instruction with `backend.target.instruction_supported(...)`.

To check an already-placed circuit and prepare its payload and readout layout,
use {py:func}`~mqt.core.mlir.serialize_program` with `target=backend.device`.
Pass the resulting program to `backend.run` to submit it. Native circuits can
use device operations that Qiskit's transpiler cannot represent, including
device-specific gates with a variable number of operands.

Devices with computational resonators expose single-qubit gates and measurement
in the Qiskit target. Use `backend.run(backend.compile(qc))` for circuits with
two-qubit gates; MQT Core inserts the required MOVE operations. Qiskit
`transpile` and primitives with two-qubit gates are unsupported on these
devices. See
[resonator routing](../mlir/target_compilation.md).

## Circuit Execution

All parameters must be bound before submission. `parameter_values` can bind
already-native parameterized circuits; it cannot make a non-native angle legal.
`shots` and `max_retries` must be nonnegative integers; `memory` is boolean. The
backend exposes `seed_simulator` in `backend.options` when the device supports
the QDMI seed parameter. Passing `None` clears a seed configured with
`set_options` for that run.

Pass a list of circuits to submit a batch. Equal-format, equal-shot circuits use
a native program list when the device supports it. The backend validates the
whole batch before submission and returns results in input order. For devices
that limit the size of a list, see
[multi-program jobs](driver.md#multi-program-jobs).

### Optional retries

Retries are disabled by default. `max_retries=3` retries confirmed failed jobs
up to three times and can incur additional charges. Successful results are
reused. Use `backend.set_options(...)` to change defaults for subsequent runs
and primitives.

## Job Handling

`job.status()` returns Qiskit's job status. `job.result()` waits and returns
counts, optional shot memory, and the original circuit/register metadata. The
adapter checks widths, binary digits, and shot totals. When shot memory is
requested for a circuit with classical bits, the adapter derives counts from the
individual samples. A circuit with no classical bits returns empty counts and,
when requested, an empty memory list.

Results use Qiskit's classical-bit order (`clbits[0]` on the right), preserving
leading zeros and correlations across registers. Classical registers must
partition `circuit.clbits` in register order; loose, aliased, and reordered bits
are rejected. Compiled programs retain a result layout that maps measured site
results to the input circuit's classical bits; see
[terminal readout](../mlir/target_compilation.md#terminal-readout-and-results).

### Recovering a failed batch

```python
from mqt.core.plugins.qiskit import JobExecutionError, JobSubmissionError

try:
    job = backend.run([native, native], shots=64)
    result = job.result()
except (JobSubmissionError, JobExecutionError) as error:
    job = error.job
    entries = job.collect()
```

After an interruption, `backend.last_job` retains the most recently prepared
batch. `collect()` reads accepted work without starting executions. A repeated
`result()` reuses successful results; `submit()` submits untouched inputs and
`resubmit([index])` replaces failed or cancelled attempts. Recovery currently
requires the same Python process. See
{py:class}`~mqt.core.plugins.qiskit.job.QDMIJob` for uncertain submissions and
cancellation.

## Qiskit Primitives

The factories return Qiskit's `BackendSamplerV2` and `BackendEstimatorV2` with
Qiskit's own options and PUB broadcasting. The Bell circuit above already uses
DDSIM's native gates:

```{code-cell} ipython3
from qiskit.quantum_info import SparsePauliOp

sampler = backend.sampler(default_shots=128)
samples = sampler.run([qc]).result()[0]
print(f"Sample counts: {samples.data.meas.get_counts()}")

circuit = qc.remove_final_measurements(inplace=False)
estimator = backend.estimator(default_precision=0.1)
estimate = estimator.run([(circuit, SparsePauliOp("ZZ"))]).result()[0]
print(f"Sampled ZZ expectation: {estimate.data.evs}")
```

Estimator also needs the basis rotations and measurements generated for its
observables. Apply the circuit's layout to logical observables after routing.
Sampler requires QDMI `SHOTS`; counts-only execution and sampled Estimator
require `HIST_KEYS` / `HIST_VALUES`. DDSIM supports both.

### Exact local expectations

{py:class}`~mqt.core.plugins.qiskit.estimator.DDEstimator` evaluates real sparse
Pauli sums with MQT Core's local DD engine. It imports each PUB once, then
prepares one state per parameter binding for all its broadcast observables
without materializing a dense state or observable matrix. This entry point does
not use a QDMI device; `backend.estimator()` remains the sampled estimator
above.

```{code-cell} ipython3
from mqt.core.plugins.qiskit import DDEstimator

exact = DDEstimator().run([(circuit, ["XX", "ZZ"])]).result()[0]
print(f"Exact XX and ZZ expectations: {exact.data.evs}")
```

Qiskit's PUB parameter ordering and observable/binding broadcasting apply. PUB
precision overrides run precision, which overrides `default_precision=0`. Every
finite nonnegative precision uses the same exact numerical calculation. Zero
`stds` means zero sampling uncertainty, not zero quantum variance or
floating-point error. Metadata records the requested precision and circuit
metadata without a shot count.

Eligible terminal measurements are deferred, so expectations describe the
uncollapsed state before readout. Resets, feedback and other nonterminal
measurements are rejected. For bound OpenQASM or existing compiler programs,
{py:func}`~mqt.core.mlir.expectation_values` exposes the same native calculation
with a sequence of mappings from Pauli strings to real coefficients. Labels span
all program wires; the rightmost character acts on wire zero.

## Compiled programs

The backend keeps one device environment and uses MQT Core's format selection.
`backend.compile(circuit)` returns a {py:class}`~mqt.core.mlir.CompiledProgram`;
`backend.run(backend.compile(circuit))` compiles and submits it. A sequence
returns an ordered list of programs. The lower-level
{py:func}`~mqt.core.mlir.compile_program` also accepts `target=backend`.

`run()` also accepts native `QuantumCircuit` inputs. It serializes them with
{py:func}`~mqt.core.mlir.serialize_program` without synthesis or routing.
Serialization checks operations, parameter values, and placements against the
device snapshot, including operations on resonators that Qiskit cannot place. An
unsupported operation raises `UnsupportedOperationError`. For devices that
advertise `delay`, native Qiskit circuits can be serialized to QPY or OpenQASM 3
with constant delays in device clock ticks or SI time units. Bind the duration
before submission. Use `run()` directly to preserve an existing physical
schedule. `compile()` can also map a circuit that contains explicit delays.
Compiled programs retain their exact serialized program and result layout.
Programs from another environment are checked for compatibility before any job
in the batch is submitted.

Serialized programs, result layouts, and copied circuit headers survive retries
without reserialization. Persist all three for cross-process recovery; a remote
job ID alone cannot recover frontend outputs.

### Device-specific execution options

For a generic `QDMIBackend`, including one returned by discovery, pass a slot
mapping with `backend.run(circuit, custom_parameters=parameters)`. The job keeps
a copy for retries. Provider backends expose named options instead, for example
`DDSIMBackend(max_workers=1)` or `backend.run(circuit, max_workers=1)`.

Backend subclasses declare named defaults in `_job_options`. The backend passes
their effective values as keyword arguments to `_job_parameters` once per run. A
provider can use its direct submission helper here, as DDSIM does with
`_job_parameters = staticmethod(ddsim.job_parameters)`. The helper returns a
mapping keyed by `CustomJobParameter`. Invalid options raise
`CircuitValidationError` before submission. The backend handles `shots`,
`memory`, `seed_simulator`, and `max_retries` itself.

`backend.set_options(...)` also sets defaults for primitives. Sampler accepts
`run_options={...}`; Estimator uses backend defaults.

## API Reference

- {py:class}`~mqt.core.plugins.qiskit.provider.QDMIProvider`
- {py:class}`~mqt.core.plugins.qiskit.backend.QDMIBackend`
- {py:class}`~mqt.core.plugins.qiskit.job.QDMIJob`
- {py:mod}`~mqt.core.plugins.qiskit.exceptions`
