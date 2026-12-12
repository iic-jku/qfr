# QDMI in the MQT

The
[Quantum Device Management Interface (QDMI)](https://munich-quantum-software-stack.github.io/QDMI/)
provides a standardized interface for describing and interacting with quantum
devices. MQT Core supplies a driver, C++ and Python APIs, device
implementations, and SDK integrations.

## What QDMI standardizes

QDMI defines a C interface between software clients and device implementations.
Its [specification](https://munich-quantum-software-stack.github.io/QDMI/)
covers three parts of an interaction:

- **Sessions:** configure and initialize access to a device.
- **Queries:** inspect device properties, sites, supported operations, and
  available calibration data.
- **Jobs:** set a program and its parameters, submit it, check its status,
  cancel it when supported, and retrieve results.

A QDMI device can represent a simulator, a physical QPU, or a cloud service. The
interface exposes each device's capabilities and accepted program formats;
clients must use those queries to prepare compatible jobs.

## How MQT Core uses QDMI

| Layer                                        | Responsibility                                                                           |
| -------------------------------------------- | ---------------------------------------------------------------------------------------- |
| {doc}`Compiler <../mlir/target_compilation>` | Query a target's capabilities and compile a compatible program.                          |
| Native runtime                               | Keep device sessions open, submit compiled programs, and restore result order.           |
| {doc}`Driver and application APIs <driver>`  | Load device libraries and provide C++ and Python access to sessions, queries, and jobs.  |
| Device implementation                        | Translate QDMI calls into simulator operations or a provider's API.                      |
| {doc}`SDK adapters <qdmi_backend>`           | Translate SDK programs and results through the shared runtime.                           |

Compilation and submission remain separate: `compile_program` prepares a
`CompiledProgram`; `submit_program` submits it to a matching execution device.
The {doc}`compilation and execution guide <../compilation/index>` introduces
this workflow. The
{doc}`hardware compilation tutorial <../tutorials/hardware_compilation>` shows
both steps with bundled DDSIM; the {doc}`QIR guide <../qir/index>` also
retrieves QIR output records through the same job API.

Work through the {doc}`QDMI tutorial <../tutorials/qdmi_execution>` to discover
capabilities, reuse a compiled program, and relate shots, counts, and simulator
states.

## Sample a CUDA-Q kernel

Install `mqt-core[cudaq]` on a platform supported by CUDA-Q. Select a registered
QDMI device before calling `cudaq.sample`.

```python
import cudaq
from mqt.core.plugins.cudaq import set_target


@cudaq.kernel
def prepare():
    q = cudaq.qvector(2)
    x(q[0])
    mz(q)


set_target("mqt.ddsim.default")
counts = cudaq.sample(prepare, shots_count=16)
assert counts.count("10") == 16
```

CUDA-Q places the first measured qubit in allocation order on the left. In this
example, only `q[0]` is set, so every shot gives `10`. If you measure a subset
of the qubits, the order of the `mz` calls does not change the order of the
bits.

With a stock CUDA-Q wheel, `set_target` installs a Python endpoint for
synchronous `cudaq.sample` calls. CUDA-Q specializes the kernel and MQT Core
compiles it for the device. The endpoint returns aggregate counts. Use a kernel
that returns `None` and measures each qubit at most once, after its last gate or
reset. Omit measurements to sample all qubits.

If your CUDA-Q installation includes the native QDMI target, `set_target`
selects it automatically. You can also select it directly with
`cudaq.set_target("qdmi", device="mqt.ddsim.default")` in Python or
`nvq++ --target qdmi --qdmi-device mqt.ddsim.default` in C++.

### Sample on IQM or Amazon Braket

Install the provider package in the same Python environment as CUDA-Q and MQT
Core. The packages register their device manifests automatically. Use
`mqt.core.qdmi.builtin_driver.registered_device_ids()` to list the available IDs
before opening a device.

- **IQM Resonance.** Install `iqm-qdmi` and set `IQM_TOKEN` or
  `IQM_TOKENS_FILE`. Call `set_target("iqm.emerald")` for Emerald or
  `set_target("iqm.emerald.mock")` for its Resonance mock. The mock also
  requires authentication.
- **Amazon Braket.** Install `amazon-braket-qdmi` and select credentials through
  the AWS SDK credential chain. For a profile, set `AWS_PROFILE`. Call
  `set_target("amazon.braket.sv1")` for SV1 or select a registered QPU ID. Jobs
  also need access to an S3 result bucket. See the
  [Braket device configuration guide](https://amazon-braket-qdmi-device.readthedocs.io/stable/configuration.html)
  for credential and result destination settings.

## Choose a guide

- **Run a program:** start with {doc}`../getting_started` and the
  {doc}`DDSIM device <ddsim_device>`, which executes supported OpenQASM and QIR.
- **Discover or configure devices:** use the {doc}`driver` and
  {doc}`configuration` guides.
- **Compile for hardware:** the {doc}`superconducting models <sc_device>` supply
  topology, native operations, and calibration. They do not execute programs.
- **Use an SDK:** connect through {doc}`Qiskit <qdmi_backend>` or
  {doc}`PennyLane <pennylane_device>`.
- **Run on a cluster:** use the
  [MQSC Orchestrator](https://github.com/munich-quantum-software/orchestrator)
  for Slurm deployment and hybrid workflows.
- **Implement a device:** follow the
  [QDMI device interface](https://munich-quantum-software-stack.github.io/QDMI/)
  and use MQT Core's bundled devices as implementation examples.

## Further reading and device implementations

The
[QDMI specification and examples](https://munich-quantum-software-stack.github.io/QDMI/)
are the reference for implementing the interface. These case studies explain how
that interface maps to real services and hardware:

- **Amazon Braket:**
  [Standardizing Access to Heterogeneous Quantum Backends](https://arxiv.org/abs/2603.05138)
  treats the cloud service as one QDMI device, with backend selection and a job
  lifecycle covering authentication, submission, and result retrieval. It also
  discusses constraints imposed by the underlying service.
- **IQM systems:**
  [Practical HPCQC Integration with QDMI](https://arxiv.org/abs/2604.19869)
  describes capability and calibration queries, job handling, Qiskit workflows,
  and Slurm integration for cloud and on-premise deployment. The
  [QDMI-on-IQM implementation](https://github.com/iqm-finland/QDMI-on-IQM)
  provides the corresponding device library.

These integrations share the QDMI boundary while retaining provider-specific
program formats, authentication, and scheduling constraints. See
{doc}`configuration` to register an external device library with MQT Core.

```{toctree}
:maxdepth: 1
:caption: Table of Contents

QDMI driver <driver>
QDMI device configuration <configuration>
DDSIM QDMI Device <ddsim_device>
SC QDMI Device <sc_device>
Slurm integration with MQSC Orchestrator <slurm>
QDMI-Qiskit Backend <qdmi_backend>
PennyLane interface for QDMI devices <pennylane_device>
```
