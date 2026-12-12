# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Retained attempts and recovery of QDMI submissions."""

from __future__ import annotations

__lazy_modules__ = {"operator", "weakref"}

import operator
import weakref
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import TYPE_CHECKING, Generic, SupportsIndex, TypeVar

from mqt.core.qdmi import Job

if TYPE_CHECKING:
    from collections.abc import Callable, Hashable, Iterator, Sequence

__all__ = ["Batch", "BatchEntry", "FailureStage", "JobAttempt", "JobFailure"]

_Owner = TypeVar("_Owner")
_Result = TypeVar("_Result")
_TERMINAL = {Job.Status.DONE, Job.Status.FAILED, Job.Status.CANCELED}


class FailureStage(StrEnum):
    """The operation that raised a retained failure."""

    SUBMISSION = "submission"
    TRACKING = "tracking"
    WAIT = "wait"
    STATUS = "status"
    EXECUTION = "execution"
    RESULT = "result"
    ASSEMBLY = "assembly"
    CANCELLATION = "cancellation"


@dataclass(frozen=True, slots=True)
class JobFailure:
    """An original exception and the operation that raised it."""

    stage: FailureStage
    cause: BaseException


@dataclass(frozen=True, slots=True)
class JobAttempt(Generic[_Result]):
    """One program attempt. Its status can be unknown even after its shared job finishes."""

    handle: Job | None = None
    program_index: int = 0
    status: Job.Status | None = None
    result: _Result | None = None
    failures: tuple[JobFailure, ...] = ()
    program_count: int = 1
    job_status: Job.Status | None = None


@dataclass(frozen=True, slots=True)
class BatchEntry(Generic[_Result]):
    """An input's ordered attempts; indices refer to the adapter's input batch."""

    input_index: int
    shot_index: int = 0
    attempts: tuple[JobAttempt[_Result], ...] = ()
    automatic_retries: int = 0

    @property
    def result(self) -> _Result | None:
        """Cached result of the latest attempt, or None when unavailable."""
        return self.attempts[-1].result if self.attempts else None


class Batch(Generic[_Owner, _Result]):
    """Shared recovery engine for the QDMI adapters.

    A batch retains submission attempts and completed results so that an adapter
    can recover after a failure without repeating successful work. The adapter
    prepares all inputs before constructing the batch and converts device results
    to its own result type. A decoded result must not be None, which marks an
    unavailable result.

    Submit and recover work through the adapter's job handle. Operations on one
    batch are synchronous, and concurrent calls on the same batch are unsupported.

    Entries with the same group key share one multi-program job when the device
    accepts it. For a declined group, the batch probes for an upper count limit
    and splits the group into near-equal contiguous parts. It halves groups
    when the limit is unknown and halves any part the device still declines.

    The batch holds only a weak reference to its owner, the adapter job that
    holds the batch, and passes the owner to every callback as the first
    argument. Callbacks must not capture the owner. Reference counting then
    releases the adapter job and its native QDMI jobs when the application drops
    its last reference, without the cyclic garbage collector.
    """

    def __init__(
        self,
        owner: _Owner,
        entries: Sequence[BatchEntry[_Result]],
        *,
        submit: Callable[[_Owner, Sequence[int]], Job | None],
        decode: Callable[[_Owner, int, Job, int], _Result],
        submission_error: Callable[[_Owner, str], Exception],
        execution_error: Callable[[_Owner, str], Exception],
        max_retries: int,
        on_submit: Callable[[_Owner, Sequence[int]], None] | None = None,
        group_by: Sequence[Hashable] | None = None,
        seed: int | None = None,
        supports_programs: Callable[[_Owner, Sequence[int]], bool] | None = None,
    ) -> None:
        """Capture prepared entries, adapter callbacks, and a lifetime retry limit.

        ``submit`` admits the given entries as one job and returns ``None`` when
        the device declines them before submission.

        Raises:
            ValueError: If the base seed is outside the unsigned 32-bit integer domain.
        """
        self._owner_ref = weakref.ref(owner)
        self._entries = list(entries)
        self._submit = submit
        self._decode = decode
        self._submission_error = submission_error
        self._execution_error = execution_error
        self._max_retries = max_retries
        self._cancelled = False
        self._on_submit = on_submit
        self._group_by = tuple(group_by) if group_by is not None else None
        if seed is not None:
            if isinstance(seed, SupportsIndex):
                seed = operator.index(seed)
            if not isinstance(seed, int) or seed not in range(2**32):
                msg = "The base seed must be None or an unsigned 32-bit integer."
                raise ValueError(msg)
        self._base_seed = seed
        self._supports_programs = supports_programs
        self._group_limits: dict[Hashable, int] = {}
        # Selective recovery can observe job completion before all programs are queried.
        # Attempts retain each handle, so its identity is stable for the batch lifetime.
        self._finished_jobs: dict[int, Job.Status] = {}

    @property
    def _owner(self) -> _Owner:
        owner = self._owner_ref()
        # The owner holds the batch, so it outlives every call on the batch.
        assert owner is not None
        return owner

    @property
    def entries(self) -> tuple[BatchEntry[_Result], ...]:
        """Immutable snapshots without querying the provider."""
        return tuple(self._entries)

    def seed_for(self, index: int) -> int | None:
        """Return the seed for a group starting at the original program index."""
        return None if self._base_seed is None else (self._base_seed + index) % 2**32

    def _set_attempt(self, index: int, attempt: JobAttempt[_Result], position: int = -1) -> None:
        entry = self._entries[index]
        attempts = list(entry.attempts)
        attempts[position] = attempt
        self._entries[index] = replace(entry, attempts=tuple(attempts))

    def record_failure(self, index: int, stage: FailureStage, cause: BaseException, position: int = -1) -> None:
        """Retain a failure without discarding the handle or a decoded result."""
        attempt = self._entries[index].attempts[position]
        self._set_attempt(index, replace(attempt, failures=(*attempt.failures, JobFailure(stage, cause))), position)

    def _validate_indices(self, indices: Sequence[int]) -> tuple[int, ...]:
        selected = tuple(indices)
        if any(not 0 <= index < len(self._entries) for index in selected) or len(set(selected)) != len(selected):
            msg = "Indices must be distinct valid batch entry indices."
            raise ValueError(msg)
        return selected

    def submit(self, indices: Sequence[int] | None = None) -> None:
        """Submit untouched entries, or all remaining untouched entries by default.

        Raises:
            ValueError: If a selected entry has already been attempted.
        """
        selected = (
            tuple(i for i, entry in enumerate(self._entries) if not entry.attempts)
            if indices is None
            else self._validate_indices(indices)
        )
        if any(self._entries[index].attempts for index in selected):
            msg = "Selected entries have already been attempted; use resubmit() to replace them."
            raise ValueError(msg)
        self._submit_entries(selected)

    def _submit_entries(self, indices: Sequence[int], *, automatic: bool = False) -> None:
        """Submit selected entries, retaining earlier work if admission fails.

        The adapter's submission error preserves the original cause.
        """
        if not indices:
            return
        groups: dict[Hashable, list[int]] = {}
        for index in indices:
            key = self._group_by[index] if self._group_by is not None else index
            groups.setdefault(key, []).append(index)
        for key, group in groups.items():
            start = 0
            if self._base_seed is not None:
                # A single job seed can encode only consecutive original indices.
                for pos in range(1, len(group)):
                    if group[pos] != group[pos - 1] + 1:
                        self._submit_group(key, group[start:pos], automatic=automatic)
                        start = pos
            self._submit_group(key, group[start:] if start else group, automatic=automatic)

    def _submit_group(self, key: Hashable, group: Sequence[int], *, automatic: bool) -> None:
        limit = self._group_limits.get(key)
        if limit is None or len(group) <= limit:
            if self._admit(group, automatic=automatic):
                return
            limit = self._supported_count(group)
            if not 0 < limit < len(group):
                # The device declined the group for another reason or cannot check support.
                self._admit_parts(group, 2, automatic=automatic)
                return
            self._group_limits[key] = limit
        self._admit_parts(group, (len(group) + limit - 1) // limit, automatic=automatic)

    def _supported_count(self, group: Sequence[int]) -> int:
        """Return the largest accepted leading program count, or 0 without a support check.

        A failed check raises the adapter's submission error before any part is admitted.
        """
        # shortcut: bisection assumes one upper count limit; a lower count limit above half of
        # it (for example, a minimum total shot count) can hide that limit, and halving takes over.
        if self._supports_programs is None:
            return 0
        low, high = 0, len(group) + 1
        while high - low > 1:
            middle = (low + high) // 2
            try:
                supported = self._supports_programs(self._owner, group[:middle])
            except Exception as exc:
                msg = f"Failed to check device support for batch entries {list(group)}: {exc}"
                raise self._submission_error(self._owner, msg) from exc
            if supported:
                low = middle
            else:
                high = middle
        return low

    def _admit_parts(self, group: Sequence[int], parts: int, *, automatic: bool) -> None:
        """Admit near-equal contiguous parts in order, halving each declined part."""
        size, larger = divmod(len(group), parts)
        start = 0
        for part in range(parts):
            end = start + size + (part < larger)
            chunk = group[start:end]
            start = end
            if not self._admit(chunk, automatic=automatic):
                self._admit_parts(chunk, 2, automatic=automatic)

    def _admit(self, indices: Sequence[int], *, automatic: bool) -> bool:
        try:
            handle = self._submit(self._owner, indices)
        except BaseException as exc:
            self._retain(indices, None, automatic=automatic)
            raise self._submission_failure(indices, FailureStage.SUBMISSION, exc) from exc
        if handle is None:
            # A definite refusal consumes neither an attempt nor a retry.
            if len(indices) == 1:
                msg = f"The device declined the program before submission (entry {indices[0]})."
                raise self._submission_error(self._owner, msg)
            return False

        self._retain(indices, handle, automatic=automatic)
        if self._on_submit is not None:
            try:
                self._on_submit(self._owner, indices)
            except BaseException as exc:
                raise self._submission_failure(indices, FailureStage.TRACKING, exc) from exc
        return True

    def _retain(self, indices: Sequence[int], handle: Job | None, *, automatic: bool) -> None:
        for program_index, index in enumerate(indices):
            entry = self._entries[index]
            attempt: JobAttempt[_Result] = JobAttempt(
                handle=handle, program_index=program_index, program_count=len(indices)
            )
            self._entries[index] = replace(
                entry,
                attempts=(*entry.attempts, attempt),
                automatic_retries=entry.automatic_retries + int(automatic),
            )

    def _submission_failure(self, indices: Sequence[int], stage: FailureStage, exc: BaseException) -> Exception:
        for index in indices:
            self.record_failure(index, stage, exc)
        if not isinstance(exc, Exception):
            raise exc
        msg = f"Failed to submit batch entries {list(indices)}: {exc}"
        return self._submission_error(self._owner, msg)

    def _refresh(self, indices: Sequence[int], *, wait: bool = False) -> Iterator[list[int]]:
        groups: dict[int, list[int]] = {}
        for index in indices:
            entry = self._entries[index]
            if entry.attempts and (handle := entry.attempts[-1].handle) is not None:
                groups.setdefault(id(handle), []).append(index)
        for job_id, group in groups.items():
            pending = [i for i in group if self._entries[i].attempts[-1].job_status not in _TERMINAL]
            if not pending:
                yield group
                continue
            handle = self._entries[pending[0]].attempts[-1].handle
            assert handle is not None
            aggregate = self._finished_jobs.get(job_id)
            if aggregate is None:
                stage = FailureStage.WAIT if wait else FailureStage.STATUS
                try:
                    if wait and not handle.wait():
                        msg = "Timed out waiting for the QDMI job."
                        raise TimeoutError(msg)  # ruff:ignore[raise-within-try] Record timeouts with other wait failures.
                    stage = FailureStage.STATUS
                    aggregate = handle.check()
                except BaseException as exc:
                    for index in pending:
                        attempt = self._entries[index].attempts[-1]
                        self._set_attempt(index, replace(attempt, status=None))
                        self.record_failure(index, stage, exc)
                    if not isinstance(exc, Exception):
                        raise
                    yield group
                    continue
                if aggregate in _TERMINAL and self._entries[pending[0]].attempts[-1].program_count > 1:
                    self._finished_jobs[job_id] = aggregate
            # Resolve individual outcomes before attributing an aggregate failure.
            for index in pending:
                attempt = self._entries[index].attempts[-1]
                try:
                    status = aggregate
                    if attempt.program_count > 1 and aggregate in {Job.Status.FAILED, Job.Status.CANCELED}:
                        status = handle.get_program_status(attempt.program_index)
                except BaseException as exc:
                    self._set_attempt(index, replace(attempt, status=None))
                    self.record_failure(index, FailureStage.STATUS, exc)
                    if not isinstance(exc, Exception):
                        raise
                else:
                    self._set_attempt(index, replace(attempt, status=status, job_status=aggregate))
            yield group

    def statuses(self) -> tuple[Job.Status | None, ...]:
        """Query each shared job once and return ordered per-entry outcomes.

        Provider query failures propagate after being retained on the attempts.

        Returns:
            None for untouched entries or unknown program outcomes.

        """
        for group in self._refresh(range(len(self._entries))):
            for index in group:
                attempt = self._entries[index].attempts[-1]
                if attempt.status is None and attempt.job_status not in _TERMINAL and attempt.failures:
                    raise attempt.failures[-1].cause
        return tuple(entry.attempts[-1].status if entry.attempts else None for entry in self._entries)

    def collect(self, indices: Sequence[int] | None = None) -> tuple[BatchEntry[_Result], ...]:
        """Collect existing attempts without replacements or aggregate failure.

        Returns:
            Ordered entry snapshots, including every recorded failure.
        """
        selected = range(len(self._entries)) if indices is None else indices
        for group in self._refresh(selected, wait=True):
            for index in group:
                entry = self._entries[index]
                attempt = entry.attempts[-1]
                if entry.result is not None or self._terminal_failure(attempt) or attempt.status is None:
                    continue
                if attempt.status != Job.Status.DONE:
                    msg = f"QDMI program did not complete successfully: {attempt.status.name}."
                    self.record_failure(index, FailureStage.EXECUTION, RuntimeError(msg))
                    continue
                assert attempt.handle is not None
                try:
                    result = self._decode(self._owner, index, attempt.handle, attempt.program_index)
                    self._set_attempt(index, replace(attempt, result=result))
                except BaseException as exc:
                    self.record_failure(index, FailureStage.RESULT, exc)
                    if not isinstance(exc, Exception):
                        raise
        return self.entries

    @staticmethod
    def _terminal_failure(attempt: JobAttempt[_Result]) -> bool:
        return (
            attempt.status in {Job.Status.FAILED, Job.Status.CANCELED}
            and bool(attempt.failures)
            and attempt.failures[-1].stage is FailureStage.EXECUTION
        )

    def complete(self) -> None:
        """Collect and replace confirmed failures within each entry's lifetime budget.

        The adapter's error factory supplies aggregate and submission errors.
        """
        self.collect()
        while not self._cancelled:
            retry = [
                index
                for index, entry in enumerate(self._entries)
                if entry.automatic_retries < self._max_retries
                and entry.attempts
                and self._terminal_failure(entry.attempts[-1])
                and entry.attempts[-1].status == Job.Status.FAILED
            ]
            if not retry:
                break
            self._submit_entries(retry, automatic=True)
            self.collect(retry)
        missing = [index for index, entry in enumerate(self._entries) if entry.result is None]
        if missing:
            details = ", ".join(f"{i} ({len(self._entries[i].attempts)} attempts)" for i in missing[:10])
            if len(missing) > 10:
                details += ", ..."
            first = next(
                (
                    entry.attempts[-1].failures[-1].cause
                    for i in missing
                    if (entry := self._entries[i]).attempts and entry.attempts[-1].failures
                ),
                None,
            )
            msg = f"{len(missing)} batch entries have no result: {details}."
            if first is not None:
                msg += f" First failure: {first}"
            raise self._execution_error(self._owner, msg) from first

    def resubmit(self, indices: Sequence[int], *, allow_unknown: bool = False) -> None:
        """Validate all selected entries before explicitly submitting replacements.

        Raises:
            ValueError: If indices are invalid or replacement could duplicate active work.
        """
        selected = self._validate_indices(indices)
        if any(not self._entries[index].attempts for index in selected):
            msg = "Selected entries have not been attempted; use submit() for their first submission."
            raise ValueError(msg)
        for _ in self._refresh(selected):
            pass
        for index in selected:
            attempt = self._entries[index].attempts[-1]
            status = attempt.status
            if status in {Job.Status.FAILED, Job.Status.CANCELED}:
                continue
            if status is not None or not allow_unknown:
                msg = f"Cannot replace entry {index}: status {status}; unknown outcomes require allow_unknown=True."
                raise ValueError(msg)
        self._submit_entries(selected)

    def cancel(self) -> bool:
        """Disable automatic replacements and attempt every explicit cancellation.

        Returns:
            Whether all known handles accepted cancellation and no admission is uncertain.
        """
        self._cancelled = True
        success = True
        groups: dict[int, list[tuple[int, int]]] = {}
        for index, entry in enumerate(self._entries):
            for position, attempt in enumerate(entry.attempts):
                if attempt.status in _TERMINAL or id(attempt.handle) in self._finished_jobs:
                    continue
                if attempt.handle is None:
                    success = False
                    continue
                groups.setdefault(id(attempt.handle), []).append((index, position))
        for group in groups.values():
            index, position = group[0]
            handle = self._entries[index].attempts[position].handle
            assert handle is not None
            try:
                handle.cancel()
            except Exception as exc:  # ruff:ignore[blind-except] Attempt the remaining explicit cancellations.
                for index, position in group:
                    self.record_failure(index, FailureStage.CANCELLATION, exc, position)
                success = False
        return success
