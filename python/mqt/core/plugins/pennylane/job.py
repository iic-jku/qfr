# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""In-process recovery of a preprocessed PennyLane execution batch."""

from __future__ import annotations

__lazy_modules__ = {
    "mqt.core.mlir._pennylane",
    "mqt.core.mlir._qdmi",
    "mqt.core.plugins.pennylane.exceptions",
    "mqt.core.plugins.qdmi_batch",
    "mqt.core.qdmi",
    "numpy",
    "pennylane",
    "pennylane.measurements",
}

from contextlib import contextmanager
from time import monotonic
from typing import TYPE_CHECKING, cast

import numpy as np
from pennylane import math
from pennylane.measurements import CountsMP, ExpectationMP, ProbabilityMP, VarianceMP

from mqt.core.mlir._pennylane import samples
from mqt.core.mlir._qdmi import Readout
from mqt.core.plugins.pennylane.exceptions import PennyLaneExecutionError
from mqt.core.plugins.qdmi_batch import Batch, BatchEntry, JobAttempt
from mqt.core.qdmi import Job

if TYPE_CHECKING:
    from collections.abc import Generator, Iterable, Sequence

    from pennylane.measurements import SampleMeasurement
    from pennylane.tape import QuantumScript
    from pennylane.typing import Result, ResultBatch
    from pennylane.wires import Wires

    from mqt.core.mlir import CompiledProgram
    from mqt.core.plugins.pennylane.device import QDMIDevice

__all__ = ["PennyLaneJob"]


class PennyLaneJob:
    """Retain results and attempts for one preprocessed device batch.

    Obtain this handle through ``device.last_job`` or an execution error's
    ``job`` attribute. Results have the device's preprocessed tape shape; they
    do not reconstruct an interrupted QNode or gradient calculation. Automatic
    retries use the device's setting at creation, applied over each entry's
    lifetime. Cancelled or uncertain jobs are never retried automatically.
    """

    def __init__(
        self,
        device: QDMIDevice,
        prepared: Sequence[tuple[CompiledProgram | None, Iterable[int]]],
        tapes: Sequence[QuantumScript],
        *,
        single: bool,
        max_retries: int,
    ) -> None:
        """Snapshot prepared programs and shot partitions before the first submission."""
        self._device = device
        self._context = device._context  # ruff:ignore[private-member-access] Use the device context that prepared the programs.
        self._job_parameters = device._job_parameters  # ruff:ignore[private-member-access] The device snapshots provider options at construction.
        self._tapes = tuple(tapes)
        self._wires: list[Wires] = []
        self._single = single
        self._prepared: list[tuple[CompiledProgram | None, int, int]] = []
        entries: list[BatchEntry[object]] = []
        groups = []
        for index, (tape, (program, copies)) in enumerate(zip(tapes, prepared, strict=True)):
            self._wires.append(device._tape_wires(tape))  # ruff:ignore[private-member-access] Match the compiled tape wire order.
            program_format = program.program_format if program is not None else None
            for copy, shots in enumerate(copies):
                attempts = ()
                if program is None:
                    attempts = (JobAttempt(status=Job.Status.DONE, result=self._local_result(index, shots)),)
                self._prepared.append((program, shots, index))
                entries.append(BatchEntry(index, copy, attempts))
                groups.append((program_format, shots))
        self._batch: Batch[PennyLaneJob, object] = Batch(
            self,
            entries,
            submit=PennyLaneJob._submit_programs,
            decode=PennyLaneJob._readout,
            supports_programs=PennyLaneJob._supports_programs,
            seed=self._context.reserve_seeds(len(self._prepared)),
            group_by=groups,
            submission_error=lambda job, msg: PennyLaneExecutionError(msg, job=job),
            execution_error=lambda job, msg: PennyLaneExecutionError(msg, job=job),
            max_retries=max_retries,
            on_submit=PennyLaneJob._record_submission,
        )

    @property
    def entries(self) -> tuple[BatchEntry[object], ...]:
        """Ordered attempts with completed per-tape measurement results."""
        return self._batch.entries

    def _program(self, index: int) -> CompiledProgram:
        program = self._prepared[index][0]
        assert program is not None
        return program

    def _submit_programs(self, indices: Sequence[int]) -> Job | None:
        _, shots, _ = self._prepared[indices[0]]
        return self._context.try_submit(
            [self._program(index) for index in indices],
            shots,
            seed=self._batch.seed_for(indices[0]),
            custom_parameters=self._job_parameters,
        )

    def _supports_programs(self, indices: Sequence[int]) -> bool:
        _, shots, _ = self._prepared[indices[0]]
        return self._context.supports(
            self._program(indices[0]).program_format,
            len(indices),
            shots,
            seed=self._batch.seed_for(indices[0]),
            custom_parameters=self._job_parameters,
        )

    def _local_result(self, tape_index: int, shots: int) -> object:
        wires = self._wires[tape_index]
        measured = []
        samples = None
        for measurement in self._tapes[tape_index].measurements:
            if type(measurement) is CountsMP:
                selected = measurement.wires or wires
                measured.append(self._counts(measurement, selected, {"0" * len(selected): shots}))
            elif type(measurement) in {ProbabilityMP, ExpectationMP, VarianceMP}:
                # Repeating one outcome leaves its probabilities and moments unchanged.
                measured.append(
                    cast("SampleMeasurement", measurement).process_samples(
                        np.zeros((1, len(wires)), dtype=np.int8), wires
                    )
                )
            else:
                if samples is None:
                    samples = np.zeros((shots, len(wires)), dtype=np.int8)
                measured.append(cast("SampleMeasurement", measurement).process_samples(samples, wires))
        return measured[0] if len(measured) == 1 else tuple(measured)

    @staticmethod
    def _counts(measurement: CountsMP, wires: Wires, counts: dict[str, int]) -> object:
        if not measurement.all_outcomes and measurement.obs is None and measurement.eigvals() is None:
            return counts
        # PennyLane needs explicit wires to include unobserved outcomes.
        processor = measurement if measurement.wires else CountsMP(wires=wires, all_outcomes=measurement.all_outcomes)
        return processor.process_counts(counts, wires)

    def _process_samples(self, tape_index: int, values: np.ndarray) -> object:
        measured = tuple(
            cast("SampleMeasurement", measurement).process_samples(values, self._wires[tape_index])
            for measurement in self._tapes[tape_index].measurements
        )
        return measured[0] if len(measured) == 1 else measured

    def _readout(self, index: int, job: Job, program_index: int) -> object:
        _, shots, tape_index = self._prepared[index]
        tape = self._tapes[tape_index]
        wires = self._wires[tape_index]
        width = len(wires)
        layout = self._program(index).result_layout
        if not all(
            type(m) in {CountsMP, ProbabilityMP} or (type(m) in {ExpectationMP, VarianceMP} and bool(m.wires))
            for m in tape.measurements
        ):
            return self._process_samples(tape_index, samples(job, width, shots, program_index, layout))
        readout = Readout(job, width, shots, program_index, layout)
        measured = []
        for measurement in tape.measurements:
            selection = measurement.wires or wires
            if type(measurement) is CountsMP:
                counts = readout.counts() if selection == wires else readout.counts(wires.indices(selection))
                measured.append(self._counts(measurement, selection, counts))
                continue
            value = readout.probabilities(wires.indices(selection))
            if type(measurement) is ProbabilityMP:
                measured.append(value)
            else:
                eigvals = measurement.eigvals()
                if type(measurement) is VarianceMP:
                    eigvals = math.asarray(eigvals, dtype="float64")
                mean = math.dot(value, eigvals)
                measured.append(mean if type(measurement) is ExpectationMP else math.dot(value, eigvals**2) - mean**2)
        return measured[0] if len(measured) == 1 else tuple(measured)

    def _record_submission(self, indices: Sequence[int]) -> None:
        self._device._submitted_jobs += 1  # ruff:ignore[private-member-access] Update the device's read-only total.
        if self._device.tracker.active:
            self._device.tracker.update(
                executions=len(indices), shots=sum(self._prepared[index][1] for index in indices)
            )
            self._device.tracker.record()

    @contextmanager
    def _record_time(self) -> Generator[None, None, None]:
        started = monotonic()
        try:
            yield
        finally:
            self._device._execution_time += monotonic() - started  # ruff:ignore[private-member-access] Include recovery in the device's read-only total.

    def submit(self, indices: Sequence[int] | None = None) -> None:
        """Submit selected untouched entries, or all remaining untouched entries.

        Previously attempted entries require :meth:`resubmit`.
        """
        with self._record_time():
            self._batch.submit(indices)

    def collect(self) -> tuple[BatchEntry[object], ...]:
        """Read existing jobs without replacement executions or aggregate errors.

        Returns:
            Entry snapshots; successful results are cached.
        """
        with self._record_time():
            return self._batch.collect()

    def result(self) -> Result | ResultBatch:
        """Collect, retry confirmed failures, and assemble the device's usual output.

        Submission or collection failures propagate
        :class:`~mqt.core.plugins.pennylane.exceptions.PennyLaneExecutionError`
        with this batch handle.

        Returns:
            Measurement results for the preprocessed input tapes.
        """
        with self._record_time():
            self._batch.complete()
            tape_results: list[list[object]] = [[] for _ in self._tapes]
            for entry in self.entries:
                assert entry.result is not None
                tape_results[entry.input_index].append(entry.result)
            results = tuple(
                tuple(samples) if tape.shots.has_partitioned_shots else samples[0]
                for tape, samples in zip(self._tapes, tape_results, strict=True)
            )
            if self._single:
                return cast("Result", results[0])
            return results

    def resubmit(self, indices: Sequence[int], *, allow_unknown: bool = False) -> PennyLaneJob:
        """Replace selected failed or cancelled entries, retaining earlier attempts.

        Unknown outcomes require ``allow_unknown=True`` and may duplicate work.
        Running or completed jobs cannot be replaced. Use :meth:`submit` for
        entries that have never been submitted.

        Returns:
            This batch handle, with previous attempts retained.
        """
        with self._record_time():
            self._batch.resubmit(indices, allow_unknown=allow_unknown)
        return self

    def cancel(self) -> bool:
        """Disable automatic retries and explicitly cancel known attempts.

        Returns:
            Whether all cancellation requests succeeded without uncertain admissions.
        """
        return self._batch.cancel()
