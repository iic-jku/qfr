# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Native Qiskit integration with deterministic recording QDMI jobs."""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING, cast
from unittest.mock import MagicMock, PropertyMock

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import ClassicalRegister, Clbit, Parameter
from qiskit.primitives.containers import BitArray
from qiskit.primitives.containers.estimator_pub import EstimatorPub
from qiskit.primitives.containers.sampler_pub import SamplerPub
from qiskit.providers import JobError
from qiskit.quantum_info import SparsePauliOp
from test_mock_backend import MockQDMIDevice

from mqt.core.mlir import (
    CompilationOptions,
    CompiledProgram,
    TargetEnvironment,
    compile_program,
    serialize_program,
    submit_program,
)
from mqt.core.plugins.qiskit import (
    CircuitValidationError,
    JobExecutionError,
    JobSubmissionError,
    QDMIBackend,
    QDMIJob,
    TranslationError,
)
from mqt.core.qdmi import CustomJobParameter, CustomSessionParameter, Job, ProgramFormat

pytestmark = pytest.mark.usefixtures("mock_device_snapshot")

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mqt.core.qdmi import Device

    RecordingBackend = tuple[QDMIBackend, list[MagicMock], list[str]]


@pytest.fixture
def recording_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> RecordingBackend:
    """Record dispatch, collection, cancellation, and delayed ID queries.

    Returns:
        The backend, submitted jobs, and ordered events.
    """
    device = MockQDMIDevice(operations=["h", "s", "sdg", "x", "cx", "rx", "ry", "rz", "measure"])
    jobs = []
    events = []
    submit = device.submit_job

    def submit_one(program: str, program_format: ProgramFormat, num_shots: int, **_kwargs: object) -> MagicMock:
        original = submit(program, program_format, num_shots)
        width = original.num_clbits
        events.append("submit")
        job = MagicMock()
        job.get_program_status.return_value = None
        job.num_shots = num_shots
        job.check.side_effect = lambda: (events.append("check"), Job.Status.DONE)[1]
        job.get_shots.side_effect = lambda _program_index=0: (events.append("shots"), ["0" * width] * num_shots)[1]
        job.get_counts.side_effect = lambda _program_index=0: (events.append("counts"), {"0" * width: num_shots})[1]
        type(job).id = PropertyMock(side_effect=lambda: (events.append("id"), "remote-id")[1])
        jobs.append(job)
        return job

    formats = device.supported_program_formats
    monkeypatch.setattr(device, "supported_program_formats", lambda: (events.append("formats"), formats())[1])
    monkeypatch.setattr(device, "submit_job", submit_one)
    return QDMIBackend(cast("Device", device)), jobs, events


@pytest.mark.parametrize("memory", [False, True])
def test_batch_order_and_repeated_reads(recording_backend: RecordingBackend, *, memory: bool) -> None:
    """Submission precedes collection and repeated reads do not contact the provider."""
    backend, jobs, events = recording_backend
    circuits = [QuantumCircuit(2, 2, name=f"circuit-{index}") for index in range(3)]
    for circuit in circuits:
        circuit.measure(range(2), range(2))
    job = backend.run(circuits, shots=4, memory=memory)
    job.submit()
    assert events == ["formats", "submit", "submit", "submit"]
    for index, handle in enumerate(jobs):
        handle.get_shots.side_effect = None
        handle.get_shots.return_value = [f"{index:02b}"] * 4
        handle.get_counts.side_effect = None
        handle.get_counts.return_value = {f"{index:02b}": 4}
        handle.check.side_effect = [Job.Status.DONE]
        handle.wait.side_effect = lambda: (events.append("wait"), True)[1]
    result = job.result()
    assert events.count("wait") == 3
    assert events.count("id") == 1
    assert [result.get_counts(circuit.name) for circuit in circuits] == [{"00": 4}, {"01": 4}, {"10": 4}]
    before = events.copy()
    assert job.result() is result
    assert job.job_id() == "remote-id"
    assert events == before
    for handle in jobs:
        assert handle.get_shots.call_count == int(memory)
        assert handle.get_counts.call_count == int(not memory)


def test_memory_order_registers_and_correlations(
    recording_backend: RecordingBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Preserve provider order and correlations through Qiskit's register containers."""
    backend, jobs, _ = recording_backend
    qc = QuantumCircuit(3)
    qc.add_register(ClassicalRegister(1, "a"), ClassicalRegister(2, "b"))
    qc.metadata = {"experiment": "joint"}
    qc.measure(range(3), range(3))
    samples = ["101", "000", "011", "100"]
    job = backend.run(qc, shots=4, memory=True)
    jobs[0].get_shots.side_effect = lambda _program_index=0: samples
    result = job.result()
    assert result.get_memory() == ["10 1", "00 0", "01 1", "10 0"]
    assert result.get_counts() == Counter(result.get_memory())
    assert result.results is not None
    assert result.results[0].to_dict()["header"]["metadata"] == qc.metadata

    original_run = backend.run

    def run(circuits: Sequence[QuantumCircuit], **options: object) -> QDMIJob:
        handle = original_run(circuits, parameter_values=None, **options)
        jobs[-1].get_shots.side_effect = lambda _program_index=0: samples
        return handle

    monkeypatch.setattr(backend, "run", run)
    pub = backend.sampler().run([qc], shots=4).result()[0]
    assert pub.metadata == {"shots": 4, "circuit_metadata": qc.metadata}
    assert pub.data["a"].get_bitstrings() == ["1", "0", "1", "0"]
    assert pub.data["b"].get_bitstrings() == ["10", "00", "01", "10"]
    joint = pub.join_data()
    assert isinstance(joint, BitArray)
    assert joint.get_bitstrings() == samples
    assert joint.postselect([0], [1]).get_bitstrings() == ["101", "011"]


def test_result_header_snapshot(recording_backend: RecordingBackend) -> None:
    """Changes to a circuit after submission cannot change an existing job's result layout."""
    backend, _, _ = recording_backend
    qc = QuantumCircuit(1, 1, name="original", metadata={"experiment": 1})
    job = backend.run(qc, shots=4, memory=True)
    qc.name = "changed"
    qc.metadata["experiment"] = 2
    qc.add_register(ClassicalRegister(1, "later"))
    result = job.result()
    assert result.get_memory("original") == ["0"] * 4
    assert result.results is not None
    assert result.results[0].header == {
        "name": "original",
        "memory_slots": 1,
        "creg_sizes": [["c", 1]],
        "metadata": {"experiment": 1},
    }


@pytest.mark.parametrize("memory", [False, True])
def test_native_result_layouts(recording_backend: RecordingBackend, *, memory: bool) -> None:
    """Restore permutations, zero holes, and subsets without losing shot correlations."""
    backend, jobs, _ = recording_backend
    circuit = QuantumCircuit(2, name="permuted")
    circuit.add_register(ClassicalRegister(2, "zebra"), ClassicalRegister(2, "alpha"))
    circuit.measure(0, 3)
    circuit.measure(1, 0)
    subset = QuantumCircuit(2, 2, name="subset")
    subset.measure(1, 0)
    prepared = [
        serialize_program(
            native,
            target=backend._environment,  # ruff:ignore[private-member-access] Native serialization contract.
        )
        for native in (circuit, subset)
    ]
    job = backend.run(prepared, shots=4, memory=memory)
    raw = ["00", "01", "10", "11"]
    for handle, samples in zip(jobs, (raw, ["0", "0", "1", "1"]), strict=True):
        handle.get_shots.side_effect = lambda _program_index=0, samples=samples: samples
        handle.get_counts.side_effect = lambda _program_index=0, samples=samples: dict(Counter(samples))
    result = job.result()
    assert result.get_counts("permuted") == {"00 00": 1, "10 00": 1, "00 01": 1, "10 01": 1}
    assert result.get_counts("subset") == {"00": 2, "01": 2}
    if memory:
        assert result.get_memory("permuted") == ["00 00", "10 00", "00 01", "10 01"]
        assert result.get_memory("subset") == ["00", "00", "01", "01"]


def test_result_layout_rejects_mismatched_circuit_width(recording_backend: RecordingBackend) -> None:
    """Reject a serializer whose result layout belongs to a different circuit."""
    backend, jobs, _ = recording_backend
    native = QuantumCircuit(2, 2)
    native.measure(1, 0)
    program = serialize_program(
        native,
        target=backend._environment,  # ruff:ignore[private-member-access] Native serialization contract.
    )
    assert program.result_layout is not None
    vars(program)["_qiskit_header"]["memory_slots"] = 1
    with pytest.raises(JobError, match="classical width"):
        backend.run(program, shots=1)
    assert not jobs


def test_result_layout_rejects_malformed_raw_samples(recording_backend: RecordingBackend) -> None:
    """Raw-width validation happens before projection can hide malformed data."""
    backend, jobs, _ = recording_backend
    circuit = QuantumCircuit(2, 1)
    circuit.measure(1, 0)
    program = serialize_program(
        circuit,
        target=backend._environment,  # ruff:ignore[private-member-access] Native serialization contract.
    )
    job = backend.run(program, shots=1, memory=True)
    jobs[0].get_shots.side_effect = lambda _program_index=0: ["00"]
    with pytest.raises(JobExecutionError, match=r"(?i)(width|binary|bitstring)"):
        job.result()


@pytest.mark.parametrize("stage", ["wait", "check", "get_shots", "get_counts", "id"])
@pytest.mark.parametrize("error", [RuntimeError("original failure"), KeyboardInterrupt()])
def test_collection_failure_preserves_every_job(
    recording_backend: RecordingBackend, stage: str, error: BaseException
) -> None:
    """Preserve handles and collect later results unless the user interrupts."""
    backend, jobs, _ = recording_backend
    job = backend.run([QuantumCircuit(1, 1)] * 3, shots=4, memory=stage == "get_shots")
    if stage == "wait":
        jobs[0].check.side_effect = lambda: Job.Status.RUNNING
    if stage == "id":
        type(jobs[0]).id = PropertyMock(side_effect=error)
    else:
        getattr(jobs[0], stage).side_effect = error
    with pytest.raises(JobExecutionError if isinstance(error, Exception) else type(error)) as caught:
        job.result()
    assert caught.value is error or caught.value.__cause__ is error
    assert backend.last_job is job
    if isinstance(error, Exception):
        assert isinstance(caught.value, JobExecutionError)
        assert caught.value.job is job
        assert all(entry.result is not None for entry in job.entries[1:])
    for handle in jobs:
        handle.cancel.assert_not_called()


@pytest.mark.parametrize("status", [Job.Status.FAILED, Job.Status.CANCELED, Job.Status.RUNNING])
def test_unsuccessful_jobs_raise(recording_backend: RecordingBackend, status: Job.Status) -> None:
    """An unsuccessful job must not become an empty successful primitive result."""
    backend, jobs, _ = recording_backend
    job = backend.run([QuantumCircuit(1, 1)] * 2, shots=4, memory=True, max_retries=0)
    jobs[0].check.side_effect = lambda: status
    with pytest.raises(JobError, match="did not complete successfully"):
        job.result()
    for handle in jobs:
        handle.cancel.assert_not_called()
    jobs[0].get_shots.assert_not_called()
    jobs[1].get_shots.assert_called_once()


@pytest.mark.parametrize("samples", [[], ["0"], ["2"] * 4, ["00"] * 4, [""] * 4])
def test_malformed_memory_raises(recording_backend: RecordingBackend, samples: list[str]) -> None:
    """Reject missing shots, invalid characters, and incorrect classical widths."""
    backend, jobs, _ = recording_backend
    job = backend.run(QuantumCircuit(1, 1), shots=4, memory=True)
    jobs[0].get_shots.side_effect = lambda _program_index=0: samples
    with pytest.raises(JobError, match=r"Invalid QDMI|raw sample has an invalid width or digit"):
        job.result()
    jobs[0].cancel.assert_not_called()


@pytest.mark.parametrize("counts", [{}, {"0": 3}, {"0": -1, "1": 5}, {"0": 4.0}, {"2": 4}, {"00": 4}])
def test_malformed_histogram_raises(recording_backend: RecordingBackend, counts: dict[str, int | float]) -> None:
    """Reject histogram data that cannot describe the requested classical samples."""
    backend, jobs, _ = recording_backend
    job = backend.run(QuantumCircuit(1, 1), shots=4)
    jobs[0].get_counts.side_effect = lambda _program_index=0: counts
    with pytest.raises(JobError, match=r"Invalid QDMI|raw sample has an invalid width or digit"):
        job.result()


@pytest.mark.parametrize("error", [RuntimeError("submission failed"), KeyboardInterrupt()])
@pytest.mark.parametrize("failed_index", [0, 1])
def test_submission_failure_recovery(
    recording_backend: RecordingBackend, monkeypatch: pytest.MonkeyPatch, error: BaseException, failed_index: int
) -> None:
    """Keep accepted jobs and expose the uncertain submission after admission fails."""
    backend, jobs, _ = recording_backend
    submit = backend.device.submit_job

    def failing_submit(program: str, program_format: ProgramFormat, num_shots: int, **_kwargs: object) -> Job:
        if len(jobs) == failed_index:
            raise error
        return submit(program, program_format, num_shots)

    monkeypatch.setattr(backend.device, "submit_job", failing_submit)
    with pytest.raises((JobSubmissionError, KeyboardInterrupt)) as caught:
        backend.run([QuantumCircuit(1, 1)] * 3)
    assert caught.value is error or caught.value.__cause__ is error
    job = backend.last_job
    assert job is not None
    if isinstance(caught.value, JobSubmissionError):
        assert caught.value.job is job
    job.collect()
    monkeypatch.setattr(backend.device, "submit_job", submit)
    job.submit()
    job.resubmit([failed_index], allow_unknown=True)
    assert job.result().get_counts() == [{"0": 1024}] * 3
    jobs[0].get_counts.assert_called_once()
    for handle in jobs:
        handle.cancel.assert_not_called()


def test_validation_before_submission(recording_backend: RecordingBackend) -> None:
    """A bad circuit cannot leave earlier circuits running."""
    backend, jobs, _ = recording_backend
    invalid = QuantumCircuit(1)
    invalid.rx(Parameter("theta"), 0)
    with pytest.raises(CircuitValidationError, match="unbound parameters"):
        backend.run([QuantumCircuit(1, 1), invalid])
    assert not jobs


def test_preparation_interruption_clears_last_job(
    recording_backend: RecordingBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An interrupted new run cannot expose a preceding batch as its recovery handle."""
    backend, jobs, _ = recording_backend
    previous = backend.run(QuantumCircuit(1, 1), shots=1)
    monkeypatch.setattr("mqt.core.plugins.qiskit.backend.serialize_program", MagicMock(side_effect=KeyboardInterrupt))
    with pytest.raises(KeyboardInterrupt):
        backend.run(QuantumCircuit(1, 1), shots=2)
    assert backend.last_job is None
    assert previous.result().get_counts() == {"0": 1}
    assert len(jobs) == 1


@pytest.mark.parametrize(
    "options",
    [{"shots": 1.5}, {"shots": True}, {"memory": 1}, {"max_retries": True}, {"unknown": None}, {"seed_simulator": 0}],
)
def test_invalid_options(recording_backend: RecordingBackend, options: dict[str, object]) -> None:
    """Reject ineffective or lossy options before submission."""
    backend, jobs, _ = recording_backend
    with pytest.raises(CircuitValidationError):
        backend.run(QuantumCircuit(1, 1), parameter_values=None, **options)
    assert not jobs


def test_backend_option_defaults_and_cancel(recording_backend: RecordingBackend) -> None:
    """Honor native backend options and attempt every explicit cancellation."""
    backend, jobs, _ = recording_backend
    assert "seed_simulator" not in backend.options
    with pytest.raises(AttributeError, match="seed_simulator"):
        backend.set_options(seed_simulator=0)
    backend.set_options(shots=7, memory=True)
    result = backend.run(QuantumCircuit(1, 1), seed_simulator=None).result()
    assert len(result.get_memory()) == 7
    job = backend.run([QuantumCircuit(1, 1)] * 2, shots=np.int64(4), memory=False)
    jobs[-2].cancel.side_effect = RuntimeError("failed")
    assert job.cancel() is False
    jobs[-1].cancel.assert_called_once()


@pytest.mark.parametrize("primitive", ["sampler", "estimator"])
def test_primitive_seed_is_not_silently_ignored(recording_backend: RecordingBackend, primitive: str) -> None:
    """Reject an unsupported primitive seed before submission."""
    backend, jobs, _ = recording_backend
    qc = QuantumCircuit(1, 1)
    qc.measure(0, 0)
    if primitive == "sampler":
        job = backend.sampler(seed_simulator=7).run([qc], shots=4)
    else:
        job = backend.estimator(seed_simulator=7).run([(qc, "Z")], precision=0.5)
    with pytest.raises(CircuitValidationError, match="seed_simulator"):
        job.result()
    assert not jobs


def test_counts_only_device() -> None:
    """A counts-only device supports Estimator but must not fake Sampler shots."""
    backend = QDMIBackend(cast("Device", MockQDMIDevice(operations=["measure", "x"])))
    qc = QuantumCircuit(1, 1)
    qc.measure(0, 0)
    assert sum(backend.run(qc, shots=4).result().get_counts().values()) == 4
    result = backend.estimator().run([(QuantumCircuit(1), "Z")], precision=0.5).result()[0]
    assert result.metadata["shots"] == 4
    assert -1 <= result.data["evs"] <= 1
    with pytest.raises(JobExecutionError) as caught:
        backend.sampler().run([qc], shots=4).result()
    assert isinstance(caught.value.__cause__, NotImplementedError)
    assert "SHOTS" in caught.value.__cause__.__notes__[0]


def test_sampler_batching_and_mixed_shots(recording_backend: RecordingBackend) -> None:
    """Native Sampler batches all broadcasts with equal shots and preserves PUB order."""
    backend, jobs, events = recording_backend
    qc = QuantumCircuit(1, 1)
    theta = Parameter("theta")
    qc.ry(theta, 0)
    pubs = [
        SamplerPub.coerce((qc, {theta: values}), shots=shots) for values, shots in [([[0], [1]], 4), ([2], 8), ([3], 4)]
    ]
    result = backend.sampler().run(pubs).result()
    assert [result[i].data["c"].num_shots for i in range(len(result))] == [4, 8, 4]
    assert [result[i].data["c"].shape for i in range(len(result))] == [(2,), (), ()]
    assert [job.num_shots for job in jobs] == [4, 4, 4, 8]
    assert events[:4] == ["formats", "submit", "submit", "submit"]
    assert result.metadata == {"version": 2}


@pytest.mark.parametrize(("grouping", "expected_jobs"), [(True, 2), (False, 4)])
def test_estimator_grouping_and_uncertainty(
    recording_backend: RecordingBackend, expected_jobs: int, *, grouping: bool
) -> None:
    """Qiskit owns commuting groups, duplicate terms, identity, precision, and standard errors."""
    backend, jobs, events = recording_backend
    qc = QuantumCircuit(2)
    qc.metadata = {"experiment": "observable"}
    observables = [
        SparsePauliOp(["ZI", "IZ", "XI", "II"], np.array([1, 2, 3, 4])),  # spellchecker:disable-line
        SparsePauliOp("ZI"),
    ]
    result = backend.estimator(abelian_grouping=grouping).run([(qc, observables)], precision=0.5).result()
    assert len(jobs) == expected_jobs
    assert events[: expected_jobs + 1] == ["formats"] + ["submit"] * expected_jobs
    np.testing.assert_equal(result[0].data["evs"], [10, 1])
    np.testing.assert_equal(result[0].data["stds"], [0, 0])
    assert result[0].metadata == {"target_precision": 0.5, "shots": 4, "circuit_metadata": qc.metadata}


def test_reject_nonpartitioned_classical_bits(recording_backend: RecordingBackend) -> None:
    """Reject register layouts that native result headers cannot represent faithfully."""
    backend, jobs, _ = recording_backend
    qc = QuantumCircuit(1)
    qc.add_bits([Clbit(), Clbit()])
    qc.add_register(ClassicalRegister(bits=qc.clbits[::-1], name="reversed"))
    with pytest.raises(TranslationError, match="loose classical bits before contiguous registers"):
        backend.run(qc, memory=True)
    loose = QuantumCircuit(1)
    loose.add_bits([Clbit()])
    compiled = backend.compile(loose)
    with pytest.raises(JobError, match="partition"):
        backend.run(compiled, memory=True)
    assert not jobs


def test_estimator_mixed_precision(recording_backend: RecordingBackend) -> None:
    """Native precision groups retain input order and PUB-specific metadata."""
    backend, jobs, _ = recording_backend
    qc = QuantumCircuit(1)
    pubs = [EstimatorPub.coerce((qc, "Z"), precision=precision) for precision in [0.5, 0.25, 0.5]]
    result = backend.estimator().run(pubs).result()
    assert [result[i].metadata["shots"] for i in range(len(result))] == [4, 16, 4]
    assert [job.num_shots for job in jobs] == [4, 4, 16]


def test_estimator_nonzero_uncertainty(recording_backend: RecordingBackend, monkeypatch: pytest.MonkeyPatch) -> None:
    """Native coefficient-weighted standard errors are not replaced by custom statistics."""
    backend, jobs, _ = recording_backend
    original_run = backend.run

    def run(circuits: Sequence[QuantumCircuit], **options: object) -> QDMIJob:
        job = original_run(circuits, parameter_values=None, **options)
        jobs[-1].get_counts.side_effect = lambda _program_index=0: {"00": 1, "01": 1, "10": 1, "11": 1}
        return job

    monkeypatch.setattr(backend, "run", run)
    op = SparsePauliOp(["ZI", "IZ", "II"], np.array([2, 3, 4]))  # spellchecker:disable-line
    result = backend.estimator().run([(QuantumCircuit(2), [op, "ZI", "ZI"])], precision=0.5).result()[0]
    assert len(jobs) == 1
    np.testing.assert_equal(result.data["evs"], [4, 0, 0])
    np.testing.assert_equal(result.data["stds"], [2.5, 0.5, 0.5])


@pytest.mark.parametrize("read_id_before_retry", [False, True])
def test_automatic_replacement_keeps_successful_results(
    recording_backend: RecordingBackend, *, read_id_before_retry: bool
) -> None:
    """Replacing a failed task preserves the batch ID and cached successful experiments."""
    backend, jobs, events = recording_backend
    circuits = [QuantumCircuit(1, 1, metadata={"input": i}) for i in range(3)]
    job = backend.run(circuits, shots=4, memory=True, max_retries=3)
    jobs[0].check.side_effect = lambda: Job.Status.FAILED
    type(jobs[0]).id = PropertyMock(side_effect=lambda: (events.append("id"), "original-id")[1])
    if read_id_before_retry:
        assert job.job_id() == "original-id"
    job.collect()
    result = job.result()
    assert len(jobs) == 4
    assert result.job_id == job.job_id() == "original-id"
    assert events.count("id") == 1
    assert result.results is not None
    assert [experiment.header["metadata"] for experiment in result.results] == [{"input": i} for i in range(3)]
    assert job.result() is result
    for handle in jobs[1:]:
        handle.get_shots.assert_called_once()
        handle.cancel.assert_not_called()


@pytest.mark.parametrize(("configured", "override", "expected"), [(None, None, 0), (3, None, 3), (2, 1, 1), (3, 0, 0)])
def test_configured_retry_limit(
    recording_backend: RecordingBackend,
    monkeypatch: pytest.MonkeyPatch,
    configured: int | None,
    override: int | None,
    expected: int,
) -> None:
    """Backend defaults and per-run overrides bound automatic replacements."""
    backend, jobs, _ = recording_backend
    original = backend.device.submit_job

    def submit(program: str, program_format: ProgramFormat, num_shots: int, **_kwargs: object) -> Job:
        handle = original(program, program_format, num_shots)
        jobs[-1].check.side_effect = lambda: Job.Status.FAILED
        return handle

    monkeypatch.setattr(backend.device, "submit_job", submit)
    if configured is not None:
        backend.set_options(max_retries=configured)
    options = {} if override is None else {"max_retries": override}
    job = backend.run(QuantumCircuit(1, 1), parameter_values=None, **options)
    with pytest.raises(JobExecutionError):
        job.result()
    assert len(jobs) == 1 + expected


def test_prepared_job_submits_once(recording_backend: RecordingBackend) -> None:
    """Construction prepares circuits; submission creates remote work once."""
    backend, jobs, events = recording_backend
    circuits = [QuantumCircuit(1, 1)] * 2
    programs = [serialize_program(circuit, target=backend._environment) for circuit in circuits]  # ruff:ignore[private-member-access] Constructor contract.
    job = QDMIJob(backend, programs, shots=4, memory=False)
    assert not jobs
    job.submit()
    assert job.result().get_counts() == [{"0": 4}, {"0": 4}]
    assert events.count("submit") == 2


@pytest.mark.parametrize("memory", [False, True])
def test_native_program_group_preserves_circuit_results(
    recording_backend: RecordingBackend, monkeypatch: pytest.MonkeyPatch, *, memory: bool
) -> None:
    """Native lists retain Qiskit experiment order and avoid single submissions."""
    backend, singles, _ = recording_backend
    shared = MagicMock()
    shared.id = "native-id"
    shared.get_program_status.return_value = Job.Status.DONE
    shared.check.return_value = Job.Status.DONE
    shared.wait.return_value = True
    shared.get_shots.side_effect = lambda program_index: [f"{program_index:02b}"] * 4
    shared.get_counts.side_effect = lambda program_index: {f"{program_index:02b}": 4}
    native = MagicMock(return_value=shared)
    monkeypatch.setattr(backend.device, "try_submit_job", native)
    monkeypatch.setattr(backend, "_job_parameters", lambda _options: {CustomJobParameter.CUSTOM1: "native-options"})
    circuits = [QuantumCircuit(2, 2, name=f"native-{index}") for index in range(3)]
    for circuit in circuits:
        circuit.measure(range(2), range(2))
    job = backend.run(circuits, shots=4, memory=memory)
    result = job.result()
    assert result.get_counts() == [{"00": 4}, {"01": 4}, {"10": 4}]
    if memory:
        assert result.get_memory(2) == ["10"] * 4
    assert not singles
    native.assert_called_once()
    programs, program_format, shots = native.call_args.args
    assert len(programs) == 3
    assert all(isinstance(program, str) for program in programs)
    assert program_format == ProgramFormat.QASM3
    assert shots == 4
    assert native.call_args.kwargs == {"custom_parameters": {CustomJobParameter.CUSTOM1: "native-options"}}
    assert [entry.attempts[0].program_index for entry in job.entries] == [0, 1, 2]
    shared.wait.assert_called_once()
    shared.check.assert_called_once()
    assert job.status().name == "DONE"
    shared.check.assert_called_once()


@pytest.mark.parametrize(("aggregate", "expected"), [(Job.Status.FAILED, "ERROR"), (Job.Status.CANCELED, "CANCELLED")])
def test_unreported_programs_require_explicit_replacement(
    recording_backend: RecordingBackend, monkeypatch: pytest.MonkeyPatch, aggregate: Job.Status, expected: str
) -> None:
    """A terminal shared job gives no individual outcome when indexed status is unavailable."""
    backend, singles, _ = recording_backend
    shared = MagicMock()
    shared.check.return_value = aggregate
    shared.get_program_status.return_value = None
    submit = MagicMock(return_value=shared)
    monkeypatch.setattr(backend.device, "try_submit_job", submit)
    job = backend.run([QuantumCircuit(1), QuantumCircuit(1, 1)], shots=2, max_retries=1)

    with pytest.raises(ValueError, match="allow_unknown"):
        job.resubmit([0])
    assert job.status().name == expected
    with pytest.raises(JobExecutionError, match="2 batch entries have no result"):
        job.result()
    assert all(e.attempts[-1].status is None and e.result is None for e in job.entries)
    shared.get_counts.assert_not_called()
    shared.get_shots.assert_not_called()
    submit.assert_called_once()
    assert not singles

    job.resubmit([1], allow_unknown=True)
    unknown, replaced = job.collect()
    assert unknown.result is None
    assert replaced.result is not None
    assert len(singles) == 1


@pytest.mark.parametrize("sequence", [False, True])
def test_compile_retains_source_header(recording_backend: RecordingBackend, *, sequence: bool) -> None:
    """Compiled artifacts keep source metadata even when source objects change."""
    backend, _, _ = recording_backend
    circuit = QuantumCircuit(1, 1, name="original", metadata={"nested": {"value": 1}})
    circuit.measure(0, 0)
    prepared = backend.compile([circuit] if sequence else circuit)
    assert isinstance(prepared, list if sequence else CompiledProgram)
    circuit.name = "mutated"
    circuit.metadata["nested"]["value"] = 2
    result = backend.run(prepared, shots=0).result()
    assert result.results is not None
    assert result.results[0].header == {
        "name": "original",
        "memory_slots": 1,
        "creg_sizes": [["c", 1]],
        "metadata": {"nested": {"value": 1}},
    }


def test_compiled_environment_preflight(recording_backend: RecordingBackend) -> None:
    """Accept equivalent snapshots and reject incompatible batches before dispatch."""
    backend, jobs, _ = recording_backend
    circuit = QuantumCircuit(1, 1)
    circuit.measure(0, 0)
    equivalent = serialize_program(circuit, target=TargetEnvironment.from_device(backend.device))
    backend.run(equivalent, shots=1)
    assert len(jobs) == 1
    other = QDMIBackend(cast("Device", MockQDMIDevice(num_qubits=1, operations=["measure", "x"])))
    incompatible = serialize_program(circuit, target=TargetEnvironment.from_device(other.device))
    with pytest.raises(ValueError, match=r"incompatible.*ordered site"):
        backend.run([equivalent, incompatible], shots=1)
    assert len(jobs) == 1


@pytest.mark.parametrize("width", [0, 3])
def test_generic_compiled_header(recording_backend: RecordingBackend, width: int) -> None:
    """Text inputs retain their logical result width even with zero shots."""
    backend, _, _ = recording_backend
    source = "OPENQASM 3; qubit q;" + (f"bit[{width}] c = 0; c[0] = measure q;" if width else "")
    program = compile_program(source, target=TargetEnvironment.from_device(backend.device))
    assert isinstance(program, CompiledProgram)
    result = backend.run(program, shots=0).result()
    assert result.results is not None
    assert result.results[0].header["memory_slots"] == width
    assert result.results[0].header["creg_sizes"] == ([["c", width]] if width else [])


def test_compiled_alternative_format_runs_on_ddsim(monkeypatch: pytest.MonkeyPatch) -> None:
    """Foreign artifacts use supported transports without calibrated snapshots."""
    backend = QDMIBackend.from_device_id("mqt.ddsim.default", custom_parameters={CustomSessionParameter.CUSTOM1: "1"})
    circuit = QuantumCircuit(1, 1)
    circuit.x(0)
    circuit.measure(0, 0)
    artifact = serialize_program(
        circuit,
        target=TargetEnvironment.from_device(backend.device, program_format=ProgramFormat.QIR_ADAPTIVE_MODULE),
    )
    default = backend.compile(circuit, options=CompilationOptions(seed=42))
    assert isinstance(default, CompiledProgram)
    assert default.program_format != artifact.program_format
    monkeypatch.setattr(
        TargetEnvironment, "from_device", MagicMock(side_effect=AssertionError("submission requested calibration"))
    )
    assert backend.run([default, artifact], shots=4).result().get_counts() == [{"1": 4}, {"1": 4}]


def test_compiled_unsupported_format_preflight(
    recording_backend: RecordingBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An unsupported later artifact cannot dispatch an earlier valid one."""
    backend, jobs, _ = recording_backend
    circuit = QuantumCircuit(1, 1)
    circuit.measure(0, 0)
    valid = backend.compile(circuit)
    assert isinstance(valid, CompiledProgram)
    alternative = serialize_program(
        circuit,
        target=TargetEnvironment.from_device(backend.device, program_format=ProgramFormat.QASM2),
    )
    monkeypatch.setattr(backend.device, "supported_program_formats", lambda: [ProgramFormat.QASM3])
    with pytest.raises(ValueError, match="does not support"):
        backend.run([valid, alternative], shots=4)
    assert not jobs


def test_mixed_batch_parameter_bindings(recording_backend: RecordingBackend) -> None:
    """Validate all entries before dispatching a mixed batch."""
    backend, jobs, _ = recording_backend
    circuit = QuantumCircuit(1, 1)
    circuit.measure(0, 0)
    program = backend.compile(circuit)
    assert isinstance(program, CompiledProgram)
    with pytest.raises(CircuitValidationError, match="Parameter bindings do not apply"):
        backend.run([circuit, program], parameter_values=[{}, {}])
    with pytest.raises(CircuitValidationError, match="Failed to bind parameters for circuit 0"):
        backend.run([circuit, program], parameter_values=[None, None])
    with pytest.raises(CircuitValidationError, match="QuantumCircuit or CompiledProgram"):
        backend.run([program, "invalid"])  # ty: ignore[invalid-argument-type] Exercise invalid user input.
    assert not jobs

    result = backend.run([circuit, program], parameter_values=[{}, None], shots=4).result()
    assert result.get_counts() == [{"0": 4}, {"0": 4}]


def test_job_requires_bit_results(recording_backend: RecordingBackend) -> None:
    """Native numeric outputs cannot be silently treated as Qiskit bitstrings."""
    backend, jobs, _ = recording_backend
    with pytest.raises(ValueError, match="at least one compiled program"):
        QDMIJob(backend, [], shots=1, memory=False)
    program = compile_program(
        "OPENQASM 3; output int[32] result; result = 7;",
        target=TargetEnvironment.from_device(backend.device),
    )
    assert isinstance(program, CompiledProgram)
    assert program.result_width is None
    with pytest.raises(JobError, match="Boolean or classical-bit outputs"):
        backend.run(program)
    assert not jobs


@pytest.mark.parametrize("sequence", [False, True])
def test_compile_applies_provider_preprocessing(
    recording_backend: RecordingBackend, monkeypatch: pytest.MonkeyPatch, *, sequence: bool
) -> None:
    """Provider input requirements apply before either compilation or submission."""
    backend, jobs, _ = recording_backend

    def require_measurement(circuit: QuantumCircuit) -> QuantumCircuit:
        if "measure" not in circuit.count_ops():
            msg = "At least one measurement is required"
            raise CircuitValidationError(msg)
        return circuit

    monkeypatch.setattr(backend, "_preprocess_circuit", require_measurement)
    circuit = QuantumCircuit(1, 1)
    with pytest.raises(CircuitValidationError, match="measurement"):
        backend.compile([circuit] if sequence else circuit)
    circuit.measure(0, 0)
    prepared = backend.compile([circuit] if sequence else circuit)
    assert isinstance(prepared, list if sequence else CompiledProgram)
    assert not jobs


@pytest.mark.parametrize("memory", [False, True])
def test_register_separator_spaces(recording_backend: RecordingBackend, *, memory: bool) -> None:
    """Provider register separators have the same meaning in counts and memory."""
    backend, jobs, _ = recording_backend
    job = backend.run(QuantumCircuit(3, 3), shots=4, memory=memory)
    jobs[0].get_counts.side_effect = lambda _program_index=0: {"10 0": 4}
    jobs[0].get_shots.side_effect = lambda _program_index=0: ["10 0"] * 4
    assert job.result().get_counts() == {"100": 4}
    if memory:
        assert job.result().get_memory() == ["100"] * 4


@pytest.mark.parametrize("decline_single", [False, True])
def test_native_admission_decline_preserves_fallback(monkeypatch: pytest.MonkeyPatch, *, decline_single: bool) -> None:
    """A declined list consumes no attempt; a declined single remains a failure."""
    backend = QDMIBackend.from_device_id("mqt.ddsim.default", custom_parameters={CustomSessionParameter.CUSTOM1: "1"})
    calls = []

    def submit(_context: object, programs: Sequence[CompiledProgram], shots: int, **_kwargs: object) -> Job | None:
        calls.append(len(programs))
        if len(programs) > 1 or decline_single:
            return None
        return submit_program(programs[0], target=backend.device, num_shots=shots)

    monkeypatch.setattr("mqt.core.mlir._qdmi.Context.try_submit", submit)
    circuit = QuantumCircuit(1, 1)
    circuit.measure(0, 0)
    if decline_single:
        with pytest.raises(JobSubmissionError, match="declined") as failure:
            backend.run([circuit, circuit], shots=2)
        assert calls == [2, 1]
        assert failure.value.job is not None
        assert [len(entry.attempts) for entry in failure.value.job.entries] == [1, 0]
    else:
        job = backend.run([circuit, circuit], shots=2)
        assert job.result().get_counts() == [{"0": 2}, {"0": 2}]
        assert calls == [2, 1, 1]
        assert [len(entry.attempts) for entry in job.entries] == [1, 1]


@pytest.mark.parametrize("native_first", [False, True])
def test_mixed_artifacts_check_a_fresh_destination(monkeypatch: pytest.MonkeyPatch, *, native_first: bool) -> None:
    """A backend-native artifact cannot hide a foreign artifact's fresh preflight."""
    backend = QDMIBackend.from_device_id("mqt.ddsim.default", custom_parameters={CustomSessionParameter.CUSTOM1: "4"})
    other = QDMIBackend.from_device_id("mqt.ddsim.default", custom_parameters={CustomSessionParameter.CUSTOM1: "8"})
    stale = TargetEnvironment.from_device(other.device)
    monkeypatch.setattr(backend, "_environment", stale)
    circuit = QuantumCircuit(1, 1)
    circuit.measure(0, 0)
    native = backend.compile(circuit)
    assert isinstance(native, CompiledProgram)
    foreign = serialize_program(circuit, target=TargetEnvironment.from_device(other.device))

    def unexpected_submission(*_args: object, **_kwargs: object) -> None:
        pytest.fail("submitted before checking the complete batch")

    monkeypatch.setattr("mqt.core.mlir._qdmi.Context.try_submit", unexpected_submission)
    programs = [native, foreign] if native_first else [foreign, native]
    with pytest.raises(ValueError, match="ordered site mapping differs"):
        backend.run(programs, shots=4)
