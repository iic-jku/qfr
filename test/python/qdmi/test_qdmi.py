# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Test the QDMI Python bindings."""

from __future__ import annotations

import os
import struct
import subprocess
import sys
from collections import Counter
from types import MappingProxyType
from typing import TYPE_CHECKING

import numpy as np
import pytest

from mqt.core.mlir import (
    OutputFormat,
    compile_program,
    submit_program,
)
from mqt.core.mlir._pennylane import Context as PennyLaneContext  # ruff: ignore[import-private-name]
from mqt.core.mlir._qdmi import Context as QDMIContext  # ruff: ignore[import-private-name]
from mqt.core.qdmi import (
    CustomJobParameter,
    CustomProperty,
    CustomSessionParameter,
    Device,
    Job,
    ProgramFormat,
    Session,
    builtin_driver,
    device_ids,
    is_binary_program_format,
    open_ddsim_device,
    open_device,
)

if TYPE_CHECKING:
    from pathlib import Path


def test_device_ids() -> None:
    """List the default session's client-visible stable IDs."""
    assert device_ids() == Session().device_ids


def test_custom_session_parameters(capfd: pytest.CaptureFixture[str]) -> None:
    """Apply typed session slots through each session entry point."""
    device_id = "mqt.ddsim.default"
    parameters = MappingProxyType({CustomSessionParameter.CUSTOM1: "2"})
    assert device_id in Session(custom1="2").device_ids
    legacy_diagnostic = next(line for line in capfd.readouterr().err.splitlines() if "Session parameter" in line)
    assert device_id in Session(custom_parameters=parameters).device_ids
    assert legacy_diagnostic in capfd.readouterr().err
    assert open_device(device_id, custom_parameters=parameters).id == device_id
    assert builtin_driver.open_device(device_id, custom_parameters=parameters).qubits_num() == 2
    with pytest.raises(ValueError, match="custom1"):
        Session(custom1="2", custom_parameters=parameters)
    for open_session_device in (open_device, builtin_driver.open_device):
        with pytest.raises(ValueError, match="custom1"):
            open_session_device(device_id, custom1="2", custom_parameters=parameters)


def test_custom_job_parameters(ddsim_device: Device) -> None:
    """Pass typed job slots to each submission API and reject duplicate slots."""
    source = "OPENQASM 3.0; qubit q; bit c = measure q;"
    parameters = MappingProxyType({CustomJobParameter.CUSTOM3: struct.pack("@i", 1)})
    for submit in (ddsim_device.submit_job, ddsim_device.try_submit_job):
        assert submit(source, ProgramFormat.QASM3, 1, custom_parameters=parameters) is not None
        with pytest.raises(ValueError, match="bytes must not be empty"):
            submit(source, ProgramFormat.QASM3, 1, custom_parameters={CustomJobParameter.CUSTOM3: b""})
        with pytest.raises(ValueError, match="custom3"):
            submit(source, ProgramFormat.QASM3, 1, custom3=1, custom_parameters=parameters)
    assert submit_program(source, target=ddsim_device, num_shots=1, custom_parameters=parameters).wait()
    with pytest.raises(ValueError, match="bytes must not be empty"):
        submit_program(source, target=ddsim_device, num_shots=1, custom_parameters={CustomJobParameter.CUSTOM3: b""})
    with pytest.raises(ValueError, match="custom3"):
        submit_program(source, target=ddsim_device, num_shots=1, custom3=1, custom_parameters=parameters)


def test_runtime_contexts_validate_typed_job_slots(ddsim_device: Device) -> None:
    """Apply the same duplicate check to the compiler and Catalyst job contexts."""
    parameters = {CustomJobParameter.CUSTOM3: 1}
    context = QDMIContext(ddsim_device)
    with pytest.raises(ValueError, match="custom3"):
        context.supports(ProgramFormat.QASM3, 1, 1, custom3=1, custom_parameters=parameters)
    with pytest.raises(ValueError, match="custom3"):
        context.try_submit([], 1, custom3=1, custom_parameters=parameters)
    with pytest.raises(ValueError, match="custom3"):
        PennyLaneContext(ddsim_device, custom3=1, custom_parameters=parameters)


@pytest.mark.parametrize("parameter", [2**31, -(2**31) - 1])
def test_custom_integer_overflow_preserves_type(ddsim_device: Device, parameter: int) -> None:
    """Reject oversized integers instead of reinterpreting them as double bytes."""
    source = "OPENQASM 3.0; qubit q;"
    for submit in (ddsim_device.submit_job, ddsim_device.try_submit_job):
        with pytest.raises(TypeError, match="incompatible"):
            submit(source, ProgramFormat.QASM3, 1, custom3=parameter)
        with pytest.raises(TypeError, match="incompatible"):
            submit(source, ProgramFormat.QASM3, 1, custom_parameters={CustomJobParameter.CUSTOM3: parameter})
    with pytest.raises(TypeError, match="incompatible"):
        submit_program(source, target=ddsim_device, custom3=parameter)


@pytest.fixture
def ddsim_device() -> Device:
    """Return a local simulator session sized for these binding tests."""
    return open_ddsim_device(2)


@pytest.mark.parametrize("device_id", ["mqt.ddsim.default", "mqt.sc.default"])
def test_device_catalog(device_id: str) -> None:
    """Read local device metadata and retain its site and operation handles."""
    if device_id == "mqt.ddsim.default":
        device = open_ddsim_device(2)
        assert device.qubits_num() == 2
    else:
        device = open_device(device_id)
    assert device.is_fully_connected() is (device_id == "mqt.ddsim.default")
    assert device.id == device_id
    assert device.name()
    assert device.version()
    assert device.library_version()
    assert isinstance(device.status(), Device.Status)
    sites = device.sites()
    assert len(sites) == device.qubits_num()
    assert sites[0].index() == 0
    assert not device.child_devices()
    operations = device.operations()
    assert operations
    placement = {operation.name(): operation.is_applicable_everywhere() for operation in operations}
    assert all(placement)
    if device_id == "mqt.ddsim.default":
        gphase = next(op for op in operations if op.name() == "gphase")
        assert gphase.supports_arbitrary_controls() is True
        assert placement["gphase"] is True
        assert placement["mcx"] is True
        assert all(placement.values())
    else:
        assert operations[0].supports_arbitrary_controls() is None
        assert placement["cz"] is False
    for operation in operations:
        operation_sites = operation.sites()
        if operation_sites is not None:
            assert all(site in sites for site in operation_sites)
    assert sites[0].query_custom_property(CustomProperty.CUSTOM1, bytes) is None
    assert operations[0].query_custom_property(CustomProperty.CUSTOM1, bytes) is None


def test_custom_property_types(ddsim_device: Device) -> None:
    """Map absent optional values to None and reject unsupported Python types."""
    for value_type in (str, bool, int, float, bytes):
        assert ddsim_device.query_custom_property(CustomProperty.CUSTOM5, value_type) is None
    assert ddsim_device.query_custom_operations(CustomProperty.CUSTOM5) is None
    with pytest.raises(TypeError, match="value_type must be exactly"):
        ddsim_device.query_custom_property(CustomProperty.CUSTOM1, list)  # ty: ignore[no-matching-overload] Exercise an unsupported type.


def test_job_lifecycle(ddsim_device: Device) -> None:
    """Submit a text payload, retain metadata, and decode stable shots and counts."""
    source = 'OPENQASM 3; include "stdgates.inc"; qubit[2] q; x q[1]; bit[2] c = measure q;'
    job = ddsim_device.submit_job(source, ProgramFormat.QASM3, num_shots=4)
    assert job.id
    assert job.program_format == ProgramFormat.QASM3
    assert job.get_program() == source
    assert job.get_program(bytes) == source.encode() + b"\0"
    assert job.num_shots == 4
    assert job.queue_position is None
    assert isinstance(job.check(), Job.Status)
    assert job.query_custom_property(CustomProperty.CUSTOM1, bytes) is None
    assert job.wait()
    assert job.check() == Job.Status.DONE
    assert job.queue_position is None
    shots = job.get_shots()
    assert shots == ["10"] * 4
    assert Counter(shots) == job.get_counts()
    assert job.get_shots() == shots
    assert job.get_custom_result(CustomProperty.CUSTOM1, bytes) is None


def test_is_binary_program_format() -> None:
    """Classify the program formats that require exact-byte submission."""
    binary = {ProgramFormat.QIR_BASE_MODULE, ProgramFormat.QIR_ADAPTIVE_MODULE, ProgramFormat.QPY}
    for fmt in ProgramFormat:
        assert is_binary_program_format(fmt) == (fmt in binary), fmt.name


@pytest.mark.parametrize("program", [b"OPENQASM 3.0;", b"OPENQASM 3.0;\0garbage\0", "OPENQASM 3.0;\0garbage"])
def test_device_rejects_invalid_text_payloads(ddsim_device: Device, program: str | bytes) -> None:
    """Reject payloads that do not satisfy QDMI's text contract."""
    with pytest.raises(ValueError, match=r"(?:Setting programs: Invalid argument|embedded null bytes)"):
        ddsim_device.submit_job(program, ProgramFormat.QASM3, num_shots=1)


def test_device_rejects_text_for_binary_format(ddsim_device: Device) -> None:
    """Require exact byte submission for known binary formats."""
    with pytest.raises(ValueError, match="require exact-byte submission"):
        ddsim_device.submit_job("not bitcode", ProgramFormat.QIR_BASE_MODULE, num_shots=1)


def test_device_executes_qir_program(ddsim_device: Device) -> None:
    """Compile for and execute a QIR program with the DDSIM device."""
    qasm3_program = """
OPENQASM 3.0;
include "stdgates.inc";
qubit[2] q;
bit[2] c;
h q[0];
cx q[0], q[1];
c = measure q;
"""
    job = submit_program(
        qasm3_program, target=ddsim_device, program_format=ProgramFormat.QIR_BASE_STRING, num_shots=32, seed=17
    )
    assert job.program_format == ProgramFormat.QIR_BASE_STRING
    job.wait()

    assert job.check() == Job.Status.DONE
    counts = job.get_counts()
    assert set(counts) == {"00", "11"}
    assert sum(counts.values()) == 32


def test_device_executes_binary_qir_program(ddsim_device: Device) -> None:
    """Submit and retrieve an exact QIR module byte payload."""
    qasm3_program = """
OPENQASM 3.0;
include "stdgates.inc";
qubit[2] q;
bit[2] c;
h q[0];
cx q[0], q[1];
c = measure q;
"""
    program = compile_program(qasm3_program, output=OutputFormat.QIR_BASE)
    program_bytes = program.to_bitcode()
    assert ProgramFormat.QIR_BASE_MODULE in ddsim_device.supported_program_formats()

    job = ddsim_device.submit_job(program_bytes, ProgramFormat.QIR_BASE_MODULE, num_shots=10)
    assert job.get_program(bytes) == program_bytes
    with pytest.raises(ValueError, match="binary program"):
        _ = job.get_program()
    job.wait()

    assert job.check() == Job.Status.DONE
    assert sum(job.get_counts().values()) == 10


def test_device_submit_job_handles_custom_parameters(ddsim_device: Device) -> None:
    """Test that submit_job forwards custom job parameters to DDSIM."""
    job = ddsim_device.submit_job(
        "OPENQASM 3.0; qubit q; bit c = measure q;", ProgramFormat.QASM3, 1, seed=7, custom3=2
    )
    job.wait()
    assert job.check() == Job.Status.DONE

    with pytest.raises(RuntimeError, match=r"Setting custom parameter: Not supported\."):
        ddsim_device.submit_job("OPENQASM 3.0;", ProgramFormat.QASM3, 1, custom1="value")
    with pytest.raises(ValueError, match=r"Setting custom parameter: Invalid argument\."):
        ddsim_device.submit_job("OPENQASM 3.0;", ProgramFormat.QASM3, 1, custom2="value")
    with pytest.raises(ValueError, match=r"Setting custom parameter: Invalid argument\."):
        ddsim_device.submit_job("OPENQASM 3.0;", ProgramFormat.QASM3, 1, custom3="value")
    with pytest.raises(RuntimeError, match=r"Setting custom parameter: Not supported\."):
        ddsim_device.submit_job("OPENQASM 3.0;", ProgramFormat.QASM3, 1, custom4="value")
    with pytest.raises(RuntimeError, match=r"Setting custom parameter: Not supported\."):
        ddsim_device.submit_job("OPENQASM 3.0;", ProgramFormat.QASM3, 1, custom5="value")


@pytest.mark.parametrize("submission", ["text", "binary", "compiled", "source"])
def test_custom_parameter_bytes_preserve_seed(ddsim_device: Device, submission: str) -> None:
    """Packed native values reach direct and compiler submission unchanged."""
    source = 'OPENQASM 3.0; include "stdgates.inc"; qubit q; bit c; h q; c = measure q;'
    packed_workers = struct.pack("@i", 1)
    if submission == "text":
        expected = ddsim_device.submit_job(source, ProgramFormat.QASM3, 64, seed=0, custom3=1)
        actual = ddsim_device.submit_job(source, ProgramFormat.QASM3, 64, seed=0, custom3=packed_workers)
    elif submission == "binary":
        compiled = compile_program(source, output=OutputFormat.QIR_BASE)
        payload = compiled.to_bitcode()
        expected = ddsim_device.submit_job(payload, ProgramFormat.QIR_BASE_MODULE, 64, seed=0, custom3=1)
        actual = ddsim_device.submit_job(payload, ProgramFormat.QIR_BASE_MODULE, 64, seed=0, custom3=packed_workers)
    elif submission == "compiled":
        compiled = compile_program(source, target=ddsim_device)
        expected = submit_program(compiled, target=ddsim_device, num_shots=64, seed=0, custom3=1)
        actual = submit_program(compiled, target=ddsim_device, num_shots=64, seed=0, custom3=packed_workers)
    else:
        expected = submit_program(source, target=ddsim_device, num_shots=64, seed=0, custom3=1)
        actual = submit_program(source, target=ddsim_device, num_shots=64, seed=0, custom3=packed_workers)
    expected.wait()
    actual.wait()
    assert actual.get_shots() == expected.get_shots()


def test_device_submit_job_without_shots(ddsim_device: Device) -> None:
    """Allow devices or custom programs to define their own repetitions."""
    qasm3_program = """
OPENQASM 3.0;
qubit[1] q;
bit[1] c;
c[0] = measure q[0];
"""

    job = ddsim_device.submit_job(qasm3_program, ProgramFormat.QASM3)

    assert job.num_shots == 1024


def test_device_retrieve_job_by_id_reports_unsupported_provider(
    ddsim_device: Device,
) -> None:
    """Expose job retrieval through Python without requiring DDSIM support."""
    with pytest.raises(RuntimeError, match=r"Retrieving job: Not supported\."):
        ddsim_device.retrieve_job_by_id("unknown")


def test_empty_qasm_program_retains_zero_qubit_state(ddsim_device: Device) -> None:
    """Keep the zero-qubit amplitude distinct from an unavailable state."""
    program = "OPENQASM 3.0;"

    sample_job = ddsim_device.submit_job(program, ProgramFormat.QASM3, num_shots=4)
    sample_job.wait()
    assert sample_job.get_shots() == [""] * 4
    assert sample_job.get_counts() == {}
    # QDMI_JOB_RESULT_HIST_KEYS reports an empty result for zero-width outcomes.
    assert sample_job.get_results(1) == b""
    assert sample_job.get_dense_statevector() == [1 + 0j]
    assert sample_job.get_sparse_statevector() == {"": 1 + 0j}

    state_job = ddsim_device.submit_job(program, ProgramFormat.QASM3, num_shots=0)
    state_job.wait()
    assert state_job.get_dense_statevector() == [1 + 0j]
    assert state_job.get_dense_probabilities() == [1.0]
    assert state_job.get_sparse_statevector() == {"": 1 + 0j}
    assert state_job.get_sparse_probabilities() == {"": 1.0}


def test_simulator_job_result_bindings(ddsim_device: Device) -> None:
    """Expose dense and sparse Bell-state results with Python container types."""
    job = ddsim_device.submit_job("OPENQASM 3.0; qubit[2] q; h q[0]; cx q[0], q[1];", ProgramFormat.QASM3, num_shots=0)
    assert job.wait()
    inv_sqrt2 = 1.0 / (2**0.5)

    state_vector = job.get_dense_statevector()
    assert state_vector.dtype == np.complex128
    assert state_vector.shape == (4,)
    assert state_vector.flags.c_contiguous
    assert state_vector == pytest.approx([inv_sqrt2, 0, 0, inv_sqrt2])
    # QDMI_JOB_RESULT_STATEVECTOR_DENSE as raw bytes.
    assert np.array_equal(np.frombuffer(job.get_results(3), np.complex128), state_vector)

    probabilities = job.get_dense_probabilities()
    assert probabilities.dtype == np.float64
    assert probabilities.shape == (4,)
    assert probabilities == pytest.approx([0.5, 0, 0, 0.5])

    sparse_state_vector = job.get_sparse_statevector()
    assert isinstance(sparse_state_vector, dict)
    assert all(isinstance(value, complex) for value in sparse_state_vector.values())
    assert sparse_state_vector == pytest.approx({"00": inv_sqrt2, "11": inv_sqrt2})

    sparse_probabilities = job.get_sparse_probabilities()
    assert isinstance(sparse_probabilities, dict)
    assert all(isinstance(value, float) for value in sparse_probabilities.values())
    assert sparse_probabilities == pytest.approx({"00": 0.5, "11": 0.5})

    del job
    state_vector[0] = 0
    assert probabilities == pytest.approx([0.5, 0, 0, 0.5])
    assert state_vector == pytest.approx([0, 0, 0, inv_sqrt2])


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="Requires POSIX named pipes")
@pytest.mark.parametrize("entrypoint", ["driver", "builtin_driver", "compiler"])
def test_device_open_releases_gil(tmp_path: Path, entrypoint: str) -> None:
    """A Python thread can supply configuration while native opening waits."""
    script = """
import json
import os
import sys
from pathlib import Path
from threading import Thread

from mqt.core.mlir import CompilerTarget
from mqt.core.qdmi import builtin_driver
from mqt.core.qdmi import open_device

fifo = Path(sys.argv[1]) / "device.json"
os.mkfifo(fifo)
configuration = Path("json/sc/mqt-core-qdmi-sc-device.json").read_bytes()
os.environ["MQT_CORE_QDMI_CONFIG_JSON"] = json.dumps({
    "schema-version": 1,
    "qdmi": {"devices": [{
        "id": "mqt.sc.default",
        "session": {"device-config": {"file": str(fifo)}},
    }]},
})

def supply_configuration():
    # Opening the write end blocks until the native reader opens the FIFO.
    with fifo.open("wb") as stream:
        stream.write(configuration)

writer = Thread(target=supply_configuration, daemon=True)
writer.start()
entrypoint = sys.argv[2]
if entrypoint == "driver":
    assert open_device("mqt.sc.default").qubits_num() > 0
elif entrypoint == "builtin_driver":
    assert builtin_driver.open_device("mqt.sc.default").qubits_num() > 0
else:
    assert CompilerTarget.from_device_id("mqt.sc.default").num_sites > 0
writer.join()
"""
    subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]
        [sys.executable, "-c", script, str(tmp_path), entrypoint],
        check=True,
        timeout=15,
    )


def test_site_keeps_fresh_session_alive() -> None:
    """A site should remain usable after its device wrapper is destroyed."""
    site = open_device("mqt.sc.default").sites()[0]
    assert site.index() == 0


def test_operation_keeps_fresh_session_alive() -> None:
    """An operation should remain usable after its device wrapper is destroyed."""
    operation = open_device("mqt.sc.default").operations()[0]
    assert operation.name()
