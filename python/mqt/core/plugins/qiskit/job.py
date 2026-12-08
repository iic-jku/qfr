# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""QDMI Qiskit Job implementation.

Provides a Qiskit JobV1-compatible wrapper for QDMI job execution and results.
"""

from __future__ import annotations

__lazy_modules__ = {
    "datetime",
    "mqt.core.mlir._qiskit",
    "mqt.core.plugins.qdmi_batch",
    "mqt.core.plugins.qiskit.exceptions",
    "mqt.core.qdmi",
    "qiskit.result",
    "qiskit.result.models",
}

import datetime as dt
from typing import TYPE_CHECKING, Any

from qiskit.providers import JobError, JobStatus, JobV1
from qiskit.result import Result
from qiskit.result.models import ExperimentResult, ExperimentResultData
from typing_extensions import override

from mqt.core.mlir._qiskit import ResultDecodingError, readout
from mqt.core.plugins.qdmi_batch import Batch, BatchEntry, FailureStage
from mqt.core.plugins.qiskit.exceptions import JobExecutionError, JobSubmissionError
from mqt.core.qdmi import Job as QDMIJobHandle

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mqt.core.mlir import CompiledProgram
    from mqt.core.plugins.qiskit.backend import QDMIBackend
    from mqt.core.typing import QDMIJobParameters

__all__ = ["QDMIJob"]


def __dir__() -> list[str]:
    return __all__


class QDMIJob(JobV1):
    """Qiskit job wrapping one or more QDMI jobs.

    This class handles both single-circuit and multi-circuit execution,
    using native program lists where supported and independent jobs otherwise.
    Construction prepares an unsubmitted batch.

    Args:
        backend: The backend this job runs on.
        programs: Compiled programs and their output-bit mappings.
        shots: Requested shots per circuit.
        memory: Whether to collect individual shots.
        max_retries: Lifetime replacement limit per confirmed failed entry;
            disabled by default. Cancelled or uncertain jobs are never retried.
        job_parameters: Custom submission parameters retained for replacements.
        seed: Base seed for the ordered programs in this job.
    """

    def __init__(
        self,
        backend: QDMIBackend,
        programs: Sequence[CompiledProgram],
        *,
        shots: int,
        memory: bool,
        max_retries: int = 0,
        job_parameters: QDMIJobParameters | None = None,
        seed: int | None = None,
    ) -> None:
        """Prepare compiled programs without submitting or querying remote jobs.

        Raises:
            ValueError: If programs are empty or incompatible with the backend.
            JobError: If outputs cannot form Qiskit results or have inconsistent widths.
        """
        if not programs:
            msg = "QDMIJob requires at least one compiled program."
            raise ValueError(msg)
        super().__init__(backend=backend, job_id="")
        self._backend: QDMIBackend = backend
        self._programs = tuple(programs)
        self._context = backend._context  # ruff:ignore[private-member-access] Shared native execution context.
        for program in self._programs:
            if getattr(program, "_qiskit_header", {}) is None:
                msg = "Classical registers must partition circuit.clbits in register order for Qiskit results."
                raise JobError(msg)
            if program.result_width is None:
                msg = "Qiskit results require Boolean or classical-bit outputs."
                raise JobError(msg)
        self._headers: list[dict[str, Any]] = [
            getattr(
                program,
                "_qiskit_header",
                {
                    "name": f"circuit-{index}",
                    "memory_slots": program.result_width,
                    "creg_sizes": [["c", program.result_width]] if bool(program.result_width) else [],
                    "metadata": {},
                },
            )
            for index, program in enumerate(self._programs)
        ]
        self._shots = shots
        self._memory = memory
        self._job_parameters: QDMIJobParameters = job_parameters.copy() if job_parameters is not None else {}
        if (custom_parameters := self._job_parameters.get("custom_parameters")) is not None:
            self._job_parameters["custom_parameters"] = dict(custom_parameters)
        self._result: Result | None = None
        self._result_layouts = tuple(program.result_layout for program in self._programs)
        for header, layout in zip(self._headers, self._result_layouts, strict=True):
            if layout is not None and len(layout.bits) != header["memory_slots"]:
                msg = "Serialized result layout does not match the circuit's classical width."
                raise JobError(msg)
        self._destinations = self._context.prepare(self._programs)
        self._batch: Batch[QDMIJob, ExperimentResult] = Batch(
            self,
            [BatchEntry(i) for i in range(len(programs))],
            submit=QDMIJob._submit_programs,
            decode=QDMIJob._collect_result,
            supports_programs=QDMIJob._supports_programs,
            seed=seed,
            group_by=[program.program_format for program in self._programs],
            submission_error=lambda job, msg: JobSubmissionError(msg, job=job),
            execution_error=lambda job, msg: JobExecutionError(msg, job=job),
            max_retries=max_retries,
        )

    @property
    def entries(self) -> tuple[BatchEntry[ExperimentResult], ...]:
        """Ordered snapshots of inputs, submission attempts, results, and failures."""
        return self._batch.entries

    def _submit_programs(self, indices: Sequence[int]) -> QDMIJobHandle | None:
        programs = [self._programs[index] for index in indices]
        return self._context.try_submit(
            programs,
            self._shots,
            destination=self._destinations[programs[0].program_format],
            seed=self._batch.seed_for(indices[0]),
            **self._job_parameters,
        )

    def _supports_programs(self, indices: Sequence[int]) -> bool:
        program_format = self._programs[indices[0]].program_format
        return self._context.supports(
            program_format, len(indices), self._shots, seed=self._batch.seed_for(indices[0]), **self._job_parameters
        )

    def collect(self) -> tuple[BatchEntry[ExperimentResult], ...]:
        """Read existing jobs without replacement executions or aggregate errors.

        Returns:
            Entry snapshots; successful results are cached.
        """
        return self._batch.collect()

    def resubmit(self, indices: Sequence[int], *, allow_unknown: bool = False) -> QDMIJob:
        """Explicitly replace selected entries of a batch created by ``backend.run``.

        Unknown outcomes require ``allow_unknown=True`` and may duplicate work.
        Running or completed jobs cannot be replaced. Use :meth:`submit` for
        entries that have never been submitted.

        Returns:
            This batch handle, with earlier attempts retained.
        """
        self._batch.resubmit(indices, allow_unknown=allow_unknown)
        return self

    @override
    def job_id(self) -> str:
        """Return the first entry's earliest accepted remote job ID.

        The ID is queried on demand and stays unchanged across replacements.

        Raises:
            JobExecutionError: If the first entry has no job handle.
        """
        if not self._job_id:
            handle = next((attempt.handle for attempt in self.entries[0].attempts if attempt.handle is not None), None)
            if handle is None:
                msg = "The first batch entry has no job handle."
                raise JobExecutionError(msg, job=self)
            self._job_id = handle.id
        return self._job_id

    @override
    def cancel(self) -> bool:
        """Disable automatic retries and attempt to cancel every job.

        Returns:
            Whether all cancellation requests succeeded.
        """
        return self._batch.cancel()

    @override
    def result(self) -> Result:
        """Get the result of the job.

        For multi-circuit jobs, this aggregates results from all submitted circuits.
        An automatic replacement can propagate :class:`~mqt.core.plugins.qiskit.exceptions.JobSubmissionError` with
        this batch handle if submission fails.

        Returns:
            The result of the job with one ExperimentResult per circuit.

        Raises:
            JobExecutionError: If collection or result assembly fails.
        """
        if self._result is not None:
            return self._result
        self._batch.complete()
        try:
            self._result = Result(
                backend_name=self._backend.name,
                backend_version=self._backend.backend_version,
                job_id=self.job_id(),
                success=True,
                date=dt.datetime.now(dt.UTC).isoformat(),
                results=[entry.result for entry in self.entries],
            )
        except BaseException as exc:
            self._batch.record_failure(0, FailureStage.ASSEMBLY, exc)
            if not isinstance(exc, Exception):
                raise
            msg = f"Failed to assemble Qiskit results: {exc}"
            raise JobExecutionError(msg, job=self) from exc
        return self._result

    def _collect_result(self, index: int, job: QDMIJobHandle, program_index: int) -> ExperimentResult:
        """Collect and validate one circuit's result.

        Returns:
            A Qiskit experiment with counts and, if requested, per-shot memory.

        Raises:
            JobError: If execution failed or the result cannot be decoded as the circuit's output.
        """
        header = self._headers[index]
        try:
            data = readout(
                job,
                header["memory_slots"],
                self._shots,
                program_index,
                self._result_layouts[index],
                memory=self._memory,
            )
        except ResultDecodingError as exc:
            raise JobError(str(exc)) from exc
        except Exception as exc:
            if self._memory:
                exc.add_note("memory=True and BackendSamplerV2 require valid QDMI SHOTS results.")
            raise
        return ExperimentResult(shots=self._shots, success=True, data=ExperimentResultData(**data), header=header)

    @override
    def status(self) -> JobStatus:
        """Get the status of the job.

        For multi-circuit jobs, returns the most relevant status:
        - ERROR if any job failed
        - CANCELLED if any job was canceled (and none failed)
        - RUNNING if any job is running (and none failed/canceled)
        - QUEUED if any job is queued (and none failed/canceled/running)
        - DONE if all jobs are done

        Returns:
            The aggregated status of the job(s).

        Raises:
            ValueError: If the job status is unknown.
        """
        status_map = {
            QDMIJobHandle.Status.DONE: JobStatus.DONE,
            QDMIJobHandle.Status.RUNNING: JobStatus.RUNNING,
            QDMIJobHandle.Status.CANCELED: JobStatus.CANCELLED,
            QDMIJobHandle.Status.SUBMITTED: JobStatus.QUEUED,
            QDMIJobHandle.Status.QUEUED: JobStatus.QUEUED,
            QDMIJobHandle.Status.CREATED: JobStatus.INITIALIZING,
            QDMIJobHandle.Status.FAILED: JobStatus.ERROR,
        }

        statuses = []
        for program_status, entry in zip(self._batch.statuses(), self.entries, strict=True):
            if not entry.attempts:
                statuses.append(JobStatus.INITIALIZING)
                continue
            qdmi_status = program_status if program_status is not None else entry.attempts[-1].job_status
            if qdmi_status is None:
                statuses.append(JobStatus.ERROR)
                continue
            if qdmi_status not in status_map:
                msg = f"Unknown job status: {qdmi_status}"
                raise ValueError(msg)
            statuses.append(status_map[qdmi_status])

        if JobStatus.ERROR in statuses:
            return JobStatus.ERROR
        if JobStatus.CANCELLED in statuses:
            return JobStatus.CANCELLED
        if JobStatus.RUNNING in statuses:
            return JobStatus.RUNNING
        if JobStatus.QUEUED in statuses:
            return JobStatus.QUEUED
        if JobStatus.INITIALIZING in statuses:
            return JobStatus.INITIALIZING
        return JobStatus.DONE

    @override
    def submit(self, indices: Sequence[int] | None = None) -> None:
        """Submit selected untouched entries, or all remaining untouched entries.

        Previously attempted entries require :meth:`resubmit`.
        """
        self._batch.submit(indices)
