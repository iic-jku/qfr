---
file_format: mystnb
kernelspec:
  name: python3
mystnb:
  number_source_lines: true
---

# Using QDMI drivers

A QDMI driver connects an application to device implementations. MQT Core's C++
library (`MQT::CoreQDMI`, available from a source installation) and Python API
use the standard QDMI Client Interface, so an application can select a different
driver without rebuilding. The selected driver determines which devices are
available and how they are configured and authenticated.

The builtin MQT Core QDMI driver (`MQT::CoreQDMIDriver`, exposed in Python as
`builtin_driver`) loads devices such as [the SC device](sc_device.md) and
[the DDSIM device](ddsim_device.md).

## Driver selection

Each session selects a driver in this order:

1. `qdmi::SessionConfig::driverPath` or Python `driver_path`;
2. the `MQT_CORE_QDMI_DRIVER` environment variable;
3. the builtin MQT Core QDMI driver.

MQT Core validates the required functions and ABI major/minor versions before
allocating a session. Patch differences are compatible. Applications may use
different drivers in the same process. Devices and jobs keep their originating
session alive, so opening another driver does not invalidate them. Validated
driver libraries remain loaded for the process lifetime, including calls from
global destructors.

The builtin MQT Core QDMI driver shares device libraries across path aliases
with the same symbol prefix. Independent sessions keep their own parameters.
Initializing one device does not block initialization of unrelated devices. A
regular session keeps a fixed catalog of devices, while opening a single
configured device creates a session for that device. Jobs are released before
their device session closes.

The builtin driver returns `QDMI_ERROR_OUTOFMEM` when allocating a session or
job handle fails. Internal registry and configuration allocations are not
recoverable; applications must not rely on a status return for general memory
exhaustion. The driver does not install a process-wide allocation handler.

Any compatible driver can be selected through the standard opening API:

```python
from mqt.core.qdmi import open_device

device = open_device("example.device", driver_path="/path/to/libdriver.so", token="...")
```

The driver defines how it uses the token and which devices it exposes. Only the
builtin driver accepts per-device session overrides from manifests.

Use {py:class}`~mqt.core.qdmi.Session` to reuse a driver session across device
lookups:

```{code-cell} ipython3
from mqt.core.qdmi import Session

session = Session()
device = session.get_device("mqt.ddsim.default")
print(device.id)
```

## Opening configured devices

The following discovery and configuration conveniences are specific to the MQT
Core driver. Use {py:func}`mqt.core.qdmi.builtin_driver.open_device` or
{cpp-api:func}`qdmi::builtin_driver::openDevice` to open one configured device
with the builtin MQT Core QDMI driver. These calls create independent device
sessions and accept per-call overrides of the session settings in its manifest.
They do not initialize unrelated devices.

```python
from mqt.core.qdmi import builtin_driver

device = builtin_driver.open_device("mqt.ddsim.default")
```

The read-only {py:attr}`~mqt.core.qdmi.Device.id` property returns the stable ID
of an opened device. Save the ID to open the same configured device later. The
C++ equivalent is {cpp-api:func}`qdmi::Device::getId`.

Use {py:func}`mqt.core.qdmi.builtin_driver.registered_device_ids` to list
enabled configured IDs without loading device libraries or contacting devices.
Register manifests before the first enumeration or device opening.

The Python `mqt-core` command forwards installed providers' advertised manifests
to the native executable without importing provider modules. Its
`compile --qdmi-list-devices` command enumerates these IDs without contacting
the devices. `run source.qasm --qdmi-device=<id>` opens only the selected device
and shares its session between compilation and submission. See the
[CLI guide](../installation.md#run-on-a-qdmi-device).

The Qiskit `QDMIBackend.from_device_id` factory and PennyLane's
`qp.device("mqt.ddsim.default", wires=4)` use this opening API. Python
{py:class}`mqt.core.typing.QDMISessionParameters` describes the supported
overrides for device session parameters. To use another driver with these SDKs,
pass an already-open `Device` to the backend constructor.

Use `custom_parameters` with {py:class}`mqt.core.qdmi.CustomSessionParameter`
keys to select provider-defined session parameters. For example, open a
two-qubit DDSIM session:

```python
from mqt.core.qdmi import CustomSessionParameter, builtin_driver

device = builtin_driver.open_device(
    "mqt.ddsim.default",
    custom_parameters={CustomSessionParameter.CUSTOM1: "2"},
)
```

Providers can publish descriptive names as aliases of these enum members. Pass
the aliases directly as mapping keys. Omit a key to use the provider default.

Manifest registration, listing configured IDs without opening devices, and
opening a single configured device use MQT Core driver extensions. Use the
generic `Session` and `open_device` APIs with other drivers; these APIs require
only the standard QDMI Client Interface. The builtin driver's shared library
exports that interface and the three C extensions, while keeping its C++
implementation internal.

## Multi-program jobs

`Device.submit_job` accepts one program or an ordered program list with one
format and common job parameters. `num_shots` applies to each program. Text
programs carry one terminating null byte; binary programs retain their exact
bytes. Text strings can include one final null byte. Embedded null bytes are
invalid. `try_submit_job` returns `None` only when the device reports that it
cannot accept the format or program count before submission. The device judges
the count with the requested shot count and custom parameters, which are set
before the programs. Device unavailability and submission errors propagate,
since retrying an uncertain submission could duplicate execution.

The Qiskit and PennyLane adapters split a declined list into consecutive groups.
They probe program counts to find an upper limit and divide the list into nearly
equal groups within that limit. If the limit is unknown or the device still
declines a group, they halve it. If the device declines a single program, the
adapter raises a submission error. A refusal consumes no attempt or retry. Use
`job.submit()` to resume entries that have never been submitted.

Use `job.num_programs` and the optional `program_index` argument on result
methods to retrieve results in input order. Use `job.get_program(index)` for
text or `job.get_program(bytes, index)` for exact bytes; a retrieved historical
job may not expose it. `job.get_program_status(index)` reports one outcome when
supported, or `None` otherwise. If a shared job fails or is cancelled, the
Qiskit and PennyLane adapters collect programs reported as successful. Only a
confirmed program failure is eligible for automatic retry. Replacing an entry
with an unknown outcome requires `resubmit([index], allow_unknown=True)` and can
repeat an execution. Cancellation applies to the shared native job.

```{code-cell} ipython3
from mqt.core.qdmi import ProgramFormat

program = "OPENQASM 3; qubit q; bit c; c = measure q;"
job = device.submit_job([program, program], ProgramFormat.QASM3, num_shots=32)
assert job.wait()
for index in range(job.num_programs):
    print(job.get_program_status(index), job.get_counts(index))
```

## Building the Bundled Devices

All builds include the DDSIM QDMI device and require LLVM/MLIR. DDSIM uses
`mqt-core simulate --worker-socket <endpoint>` in a separate process for
OpenQASM and QIR programs. The device communicates with the worker over a named
pipe on Windows and a Unix-domain socket on Linux and macOS.

The superconducting device is controlled by
{code}`BUILD_MQT_CORE_QDMI_SC_DEVICE`. It is enabled by default in standalone
builds and disabled by default when MQT Core is embedded through
{code}`FetchContent` or {code}`add_subdirectory`. C++ test builds require it to
be enabled.

The driver is a shared library. The C++ QDMI library follows the project’s
static/shared build setting and is shared in Python wheels. Applications can use
another QDMI driver through `driver_path` or `MQT_CORE_QDMI_DRIVER`. The builtin
MQT Core QDMI driver can load external device libraries through
[QDMI device configuration](configuration.md).

## Python Bindings

The C++ QDMI library provides classes for driver sessions, devices, sites,
operations, and jobs. Each object keeps its driver session alive for as long as
the object's handle is needed. The library uses the QDMI Client interface and
does not depend on MQT Core's builtin driver implementation. The Python module
exposes the same entities through {py:mod}`mqt.core.qdmi`.

Native device opening, property queries, job calls, and compiler-target
snapshots release Python's GIL. Other Python threads can run while a device
waits for a remote response. Python argument and result conversion still holds
the GIL. Concurrent calls into a shared device or job must satisfy the device
implementation's thread safety requirements; releasing the GIL does not
serialize device access.

### Simulator seed

On devices that support seeded execution, pass `seed` to set an unsigned 32-bit
seed and read it back with `job.seed`. For a program list, the property returns
the supplied base seed. Reading it on an unseeded job reports
`QDMI_ERROR_BADSTATE`. Devices without seed support report
`QDMI_ERROR_NOTSUPPORTED`. A driver or device built against QDMI 1.4.0 may
report `QDMI_ERROR_INVALIDARGUMENT` for the seed parameter or property.

### Custom job parameter types

Pass `custom_parameters` with {py:class}`mqt.core.qdmi.CustomJobParameter` keys
to {py:meth}`mqt.core.qdmi.Device.submit_job` or
{py:func}`mqt.core.mlir.submit_program`. Use the device's documented types.
Strings include a null terminator; `bool`, `int`, and `float` use C++ `bool`,
`int`, and `double`. Integers outside the C++ `int` range raise `TypeError`. For
a custom parameter containing device-defined binary data, pass nonempty `bytes`:

```python
from mqt.core.qdmi import CustomJobParameter

job = device.submit_job(
    program,
    program_format,
    custom_parameters={CustomJobParameter.CUSTOM1: b"\x01\x00\xff"},
)
```

QDMI copies raw bytes without a terminator; empty byte strings raise
`ValueError`. The device defines their meaning and size. In C++, pass a
`std::span<const std::byte>` whose buffer stays valid until submission returns.
The bytes describe a local QDMI ABI value, not a network encoding.

## Usage

Use `device_ids()` to list the stable IDs visible with default session
parameters. `open_device` starts a fresh session and finds the requested ID in
its device list. Use `Session` when authentication or other session parameters
are needed.

```{code-cell} ipython3
from mqt.core.qdmi import device_ids, open_device

for device_id in device_ids():
    device = open_device(device_id)
    print(device.name())
```

All session keywords map to standard QDMI parameters. They are `token`,
`auth_file`, `auth_url`, `username`, `password`, `project_id`, and
`custom_parameters` keyed by `CustomSessionParameter`. The selected driver
defines validation, precedence, and the meaning of these values. Unsupported
custom slots raise an error. To configure an individual device on the built-in
driver, use `builtin_driver.open_device` or a provider helper such as
`ddsim.open_device(num_qubits=2)` instead of setting driver session slots.

Use `Device.is_fully_connected()` to check whether every ordered pair of
distinct sites is coupled. Use `Operation.is_applicable_everywhere()` to check
whether a local operation applies to every ordered tuple of distinct sites at
each arity it accepts. Global phase has one valid tuple, the empty tuple. A
variadic operation can report applicability everywhere even when it has no fixed
qubit count.

A `True` result lets you skip the corresponding site list. For `False` or
`None`, query the coupling map or the operation's site list when you need the
supported tuples. Duration and fidelity can still vary by tuple.

Use `Operation.supports_arbitrary_controls()` to check whether a gate accepts
any number of additional positive controls that fit on the device. DDSIM
supports this for gates such as X, SWAP, and the zero-qubit global phase. A
fixed CX alone makes no guarantee about additional controls.

## Temporary compiler metadata

The device property `CUSTOM3` carries the `mqt.payload-capabilities.v1` JSON
object. Device execution capabilities are opt-in: a program format alone does
not enable control flow or classical assignment. DDSIM advertises its supported
capabilities; hardware-only SC models do not accept programs for execution.
