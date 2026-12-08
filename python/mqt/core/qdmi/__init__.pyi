# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""QDMI sessions, devices, and jobs."""

import enum
import os
from collections.abc import Mapping, Sequence
from typing import Annotated, overload

import numpy as np
from numpy.typing import NDArray
from typing_extensions import override

from mqt.core.qdmi import builtin_driver as builtin_driver

class CustomSessionParameter(enum.Enum):
    """Provider-defined session parameter slots."""

    CUSTOM1 = 1

    CUSTOM2 = 2

    CUSTOM3 = 3

    CUSTOM4 = 4

    CUSTOM5 = 5

class CustomJobParameter(enum.Enum):
    """Provider-defined job parameter slots."""

    CUSTOM1 = 1

    CUSTOM2 = 2

    CUSTOM3 = 3

    CUSTOM4 = 4

    CUSTOM5 = 5

class Session:
    """One initialized QDMI driver session."""

    def __init__(
        self,
        *,
        driver_path: str | bytes | os.PathLike[str | bytes] | None = None,
        token: str | None = None,
        auth_file: str | bytes | os.PathLike[str | bytes] | None = None,
        auth_url: str | None = None,
        username: str | None = None,
        password: str | None = None,
        project_id: str | None = None,
        custom1: str | None = None,
        custom2: str | None = None,
        custom3: str | None = None,
        custom4: str | None = None,
        custom5: str | None = None,
        custom_parameters: Mapping[CustomSessionParameter, str | None] | None = None,
    ) -> None: ...
    @property
    def devices(self) -> list[Device]:
        """The devices visible to this authenticated session."""

    @property
    def device_ids(self) -> list[str]:
        """The stable IDs of devices visible to this session."""

    def get_device(self, device_id: str) -> Device:
        """Find a device by stable ID within this session."""

def open_device(
    device_id: str,
    *,
    driver_path: str | bytes | os.PathLike[str | bytes] | None = None,
    token: str | None = None,
    auth_file: str | bytes | os.PathLike[str | bytes] | None = None,
    auth_url: str | None = None,
    username: str | None = None,
    password: str | None = None,
    project_id: str | None = None,
    custom1: str | None = None,
    custom2: str | None = None,
    custom3: str | None = None,
    custom4: str | None = None,
    custom5: str | None = None,
    custom_parameters: Mapping[CustomSessionParameter, str | None] | None = None,
) -> Device:
    """Open a client-visible device by stable ID in a fresh session."""

def open_ddsim_device(num_qubits: int | None = None) -> Device:
    """Open an independent DDSIM session through the builtin QDMI driver.

    Args:
        num_qubits: Maximum number of qubits, from 1 to 65,535. None uses the
            configured device width.

    Returns:
        The opened DDSIM device.
    """

def device_ids() -> list[str]:
    """Return the stable IDs visible to a fresh QDMI driver session."""

class Job:
    """A job represents a submitted quantum program execution."""

    def check(self) -> Job.Status:
        """Returns the current status of the job."""

    def wait(self, timeout: int = 0) -> bool:
        """Waits for the job to complete.

        Args:
            timeout: The maximum time to wait in seconds. If 0, waits indefinitely.

        Returns:
            True if the job completed within the timeout, False otherwise.
        """

    def cancel(self) -> None:
        """Cancels the job."""

    def get_shots(self, program_index: int = 0) -> list[str]:
        """Returns the raw shot results from the job."""

    def get_counts(self, program_index: int = 0) -> dict[str, int]:
        """Returns the measurement counts from the job."""

    def get_dense_statevector(
        self, program_index: int = 0
    ) -> Annotated[NDArray[np.complex128], {"shape": (None,), "order": "C", "device": "cpu"}]:
        """Return a one-dimensional complex128 NumPy array owning the retrieved statevector."""

    def get_dense_probabilities(
        self, program_index: int = 0
    ) -> Annotated[NDArray[np.float64], {"shape": (None,), "order": "C", "device": "cpu"}]:
        """Return a one-dimensional float64 NumPy array owning the retrieved probabilities."""

    def get_sparse_statevector(self, program_index: int = 0) -> dict[str, complex]:
        """Returns the sparse statevector from the job (typically only available from simulator devices)."""

    def get_sparse_probabilities(self, program_index: int = 0) -> dict[str, float]:
        """Returns the sparse probabilities from the job (typically only available from simulator devices)."""

    @overload
    def query_custom_property(self, custom_property: CustomProperty, value_type: type[str]) -> str | None: ...
    @overload
    def query_custom_property(self, custom_property: CustomProperty, value_type: type[bool]) -> bool | None: ...
    @overload
    def query_custom_property(self, custom_property: CustomProperty, value_type: type[int]) -> int | None: ...
    @overload
    def query_custom_property(self, custom_property: CustomProperty, value_type: type[float]) -> float | None: ...
    @overload
    def query_custom_property(self, custom_property: CustomProperty, value_type: type[bytes]) -> bytes | None: ...
    @overload
    def query_custom_property(
        self, custom_property: CustomProperty, value_type: type[str | bool | int | float | bytes]
    ) -> str | bool | int | float | bytes | None:
        """Query an implementation-defined custom job property.

        The caller must provide the type documented by the device implementation.
        Use ``bytes`` to retrieve the value without interpretation. Returns ``None``
        when the custom slot is unsupported.
        """

    @overload
    def get_custom_result(self, custom_property: CustomProperty, value_type: type[str]) -> str | None: ...
    @overload
    def get_custom_result(self, custom_property: CustomProperty, value_type: type[bool]) -> bool | None: ...
    @overload
    def get_custom_result(self, custom_property: CustomProperty, value_type: type[int]) -> int | None: ...
    @overload
    def get_custom_result(self, custom_property: CustomProperty, value_type: type[float]) -> float | None: ...
    @overload
    def get_custom_result(self, custom_property: CustomProperty, value_type: type[bytes]) -> bytes | None: ...
    @overload
    def get_custom_result(
        self, custom_property: CustomProperty, value_type: type[str | bool | int | float | bytes]
    ) -> str | bool | int | float | bytes | None:
        """Return an implementation-defined custom job result.

        The caller must provide the type documented by the device implementation.
        Use ``bytes`` to retrieve the value without interpretation. Returns ``None``
        when the custom slot is unsupported.
        """

    @property
    def id(self) -> str:
        """The job ID."""

    @property
    def program_format(self) -> ProgramFormat:
        """The format of the submitted program."""

    @overload
    def get_program(self, program_index: int = 0) -> str:
        """Return one submitted text program by input index."""

    @overload
    def get_program(self, value_type: type[bytes], program_index: int = 0) -> bytes:
        """Return one submitted program's exact bytes by input index."""

    @property
    def num_programs(self) -> int:
        """The number of programs in input order."""

    def get_program_status(self, program_index: int = 0) -> Job.Status | None:
        """Return one program outcome, or None when unsupported."""

    def get_results(self, result: int, program_index: int = 0) -> bytes:
        """Returns an indexed result as exact bytes."""

    @property
    def seed(self) -> int:
        """The explicit base seed of the job."""

    @property
    def num_shots(self) -> int:
        """The number of shots."""

    @property
    def queue_position(self) -> int | None:
        """The number of jobs ahead in the queue, or None if unavailable or not applicable in the current state."""

    @override
    def __eq__(self, arg: object, /) -> bool: ...
    @override
    def __ne__(self, arg: object, /) -> bool: ...

    class Status(enum.Enum):
        """Enumeration of job status."""

        CREATED = 0

        SUBMITTED = 1

        QUEUED = 2

        RUNNING = 3

        DONE = 4

        CANCELED = 5

        FAILED = 6

class ProgramFormat(enum.Enum):
    """Enumeration of program formats."""

    QASM2 = 0

    QASM3 = 1

    QIR_BASE_STRING = 2

    QIR_BASE_MODULE = 3

    QIR_ADAPTIVE_STRING = 4

    QIR_ADAPTIVE_MODULE = 5

    QPY = 7

    IQM_JSON = 8

    CUSTOM1 = 999999995

    CUSTOM2 = 999999996

    CUSTOM3 = 999999997

    CUSTOM4 = 999999998

    CUSTOM5 = 999999999

def is_binary_program_format(program_format: ProgramFormat) -> bool:
    """Returns whether a program format carries a binary payload.

    ``QIR_BASE_MODULE``, ``QIR_ADAPTIVE_MODULE``, and ``QPY`` hold bitcode or
    another serialized object. Such a payload may contain a null byte and is not
    text, so the device must receive it as exact bytes. Pass ``bytes`` to
    :meth:`Device.submit_job` for these formats and ``str`` for the others.

    Args:
        program_format: The program format to classify.

    Returns:
        True if the format requires exact-byte submission.
    """

class CustomProperty(enum.Enum):
    """An implementation-defined custom property or result slot."""

    CUSTOM1 = 1

    CUSTOM2 = 2

    CUSTOM3 = 3

    CUSTOM4 = 4

    CUSTOM5 = 5

class Device:
    """A device represents a quantum device with its properties and capabilities."""

    class Status(enum.Enum):
        """Enumeration of device status."""

        OFFLINE = 0

        IDLE = 1

        BUSY = 2

        ERROR = 3

        MAINTENANCE = 4

        CALIBRATION = 5

    def name(self) -> str:
        """Returns the name of the device."""

    @property
    def id(self) -> str:
        """The stable client-visible device ID."""

    def version(self) -> str:
        """Returns the version of the device."""

    def status(self) -> Device.Status:
        """Returns the current status of the device."""

    def library_version(self) -> str:
        """Returns the version of the library used to define the device."""

    def qubits_num(self) -> int:
        """Returns the number of qubits available on the device."""

    def sites(self) -> list[Device.Site]:
        """Returns the list of all sites (zone and regular sites) available on the device."""

    def regular_sites(self) -> list[Device.Site]:
        """Returns the list of regular sites (without zone sites) available on the device."""

    def zones(self) -> list[Device.Site]:
        """Returns the list of zone sites (without regular sites) available on the device."""

    def operations(self) -> list[Device.Operation]:
        """Returns the list of operations supported by the device."""

    def is_fully_connected(self) -> bool | None:
        """Returns whether every ordered pair of distinct regular sites is coupled, or None if unavailable."""

    def coupling_map(self) -> list[tuple[Device.Site, Device.Site]] | None:
        """Returns the coupling map of the device as a list of site pairs."""

    def queue_length(self) -> int | None:
        """Returns the current queue length, or None if unavailable."""

    def length_unit(self) -> str | None:
        """Returns the unit of length used by the device."""

    def length_scale_factor(self) -> float | None:
        """Returns the scale factor for length used by the device."""

    def duration_unit(self) -> str | None:
        """Returns the unit of duration used by the device."""

    def duration_scale_factor(self) -> float | None:
        """Returns the scale factor for duration used by the device."""

    def min_atom_distance(self) -> int | None:
        """Returns the minimum atom distance on the device."""

    def supported_program_formats(self) -> list[ProgramFormat]:
        """Returns the list of program formats supported by the device."""

    def supports_seed(self) -> bool:
        """Check whether jobs in this session accept a simulator seed."""

    def child_devices(self) -> list[Device]:
        """Returns the direct child devices managed by this device."""

    def query_custom_operations(self, custom_property: CustomProperty) -> list[Device.Operation] | None:
        """Query a custom device property that contains operation handles.

        Returns normal :class:`Device.Operation` objects, or ``None`` when the custom
        slot is unsupported. A supported empty list is returned as an empty list.
        """

    @overload
    def query_custom_property(self, custom_property: CustomProperty, value_type: type[str]) -> str | None: ...
    @overload
    def query_custom_property(self, custom_property: CustomProperty, value_type: type[bool]) -> bool | None: ...
    @overload
    def query_custom_property(self, custom_property: CustomProperty, value_type: type[int]) -> int | None: ...
    @overload
    def query_custom_property(self, custom_property: CustomProperty, value_type: type[float]) -> float | None: ...
    @overload
    def query_custom_property(self, custom_property: CustomProperty, value_type: type[bytes]) -> bytes | None: ...
    @overload
    def query_custom_property(
        self, custom_property: CustomProperty, value_type: type[str | bool | int | float | bytes]
    ) -> str | bool | int | float | bytes | None:
        """Query an implementation-defined custom device property.

        The caller must provide the type documented by the device implementation.
        Use ``bytes`` to retrieve the value without interpretation. Returns ``None``
        when the custom slot is unsupported.
        """

    def submit_job(
        self,
        program: str | bytes | Sequence[str] | Sequence[bytes],
        program_format: ProgramFormat,
        num_shots: int | None = None,
        *,
        seed: int | None = None,
        custom1: str | bool | float | bytes | None = None,
        custom2: str | bool | float | bytes | None = None,
        custom3: str | bool | float | bytes | None = None,
        custom4: str | bool | float | bytes | None = None,
        custom5: str | bool | float | bytes | None = None,
        custom_parameters: Mapping[CustomJobParameter, str | bool | int | float | bytes | None] | None = None,
    ) -> Job:
        """Submit one program or an ordered list with common parameters."""

    def try_submit_job(
        self,
        program: str | bytes | Sequence[str] | Sequence[bytes],
        program_format: ProgramFormat,
        num_shots: int | None = None,
        *,
        seed: int | None = None,
        custom1: str | bool | float | bytes | None = None,
        custom2: str | bool | float | bytes | None = None,
        custom3: str | bool | float | bytes | None = None,
        custom4: str | bool | float | bytes | None = None,
        custom5: str | bool | float | bytes | None = None,
        custom_parameters: Mapping[CustomJobParameter, str | bool | int | float | bytes | None] | None = None,
    ) -> Job | None:
        """Return no job only when the device rejects the program before submission."""

    def retrieve_job_by_id(self, job_id: str) -> Job:
        """Retrieves an existing job by its device-provided ID."""

    @override
    def __eq__(self, arg: object, /) -> bool: ...
    @override
    def __ne__(self, arg: object, /) -> bool: ...

    class Site:
        """A site represents a potential qubit location on a quantum device."""

        def index(self) -> int:
            """Returns the index of the site."""

        def t1(self) -> int | None:
            """Returns the T1 coherence time of the site."""

        def t2(self) -> int | None:
            """Returns the T2 coherence time of the site."""

        def name(self) -> str | None:
            """Returns the name of the site."""

        def x_coordinate(self) -> int | None:
            """Returns the x coordinate of the site."""

        def y_coordinate(self) -> int | None:
            """Returns the y coordinate of the site."""

        def z_coordinate(self) -> int | None:
            """Returns the z coordinate of the site."""

        def is_zone(self) -> bool:
            """Returns whether the site is a zone."""

        def x_extent(self) -> int | None:
            """Returns the x extent of the site."""

        def y_extent(self) -> int | None:
            """Returns the y extent of the site."""

        def z_extent(self) -> int | None:
            """Returns the z extent of the site."""

        def module_index(self) -> int | None:
            """Returns the index of the module the site belongs to."""

        def submodule_index(self) -> int | None:
            """Returns the index of the submodule the site belongs to."""

        @overload
        def query_custom_property(self, custom_property: CustomProperty, value_type: type[str]) -> str | None: ...
        @overload
        def query_custom_property(self, custom_property: CustomProperty, value_type: type[bool]) -> bool | None: ...
        @overload
        def query_custom_property(self, custom_property: CustomProperty, value_type: type[int]) -> int | None: ...
        @overload
        def query_custom_property(self, custom_property: CustomProperty, value_type: type[float]) -> float | None: ...
        @overload
        def query_custom_property(self, custom_property: CustomProperty, value_type: type[bytes]) -> bytes | None: ...
        @overload
        def query_custom_property(
            self, custom_property: CustomProperty, value_type: type[str | bool | int | float | bytes]
        ) -> str | bool | int | float | bytes | None:
            """Query an implementation-defined custom site property.

            The caller must provide the type documented by the device implementation.
            Use ``bytes`` to retrieve the value without interpretation. Returns ``None``
            when the custom slot is unsupported.
            """

        @override
        def __eq__(self, arg: object, /) -> bool: ...
        @override
        def __ne__(self, arg: object, /) -> bool: ...

    class Operation:
        """An operation represents a quantum operation that can be performed on a quantum device."""

        def name(self, sites: Sequence[Device.Site] = ..., params: Sequence[float] = ...) -> str:
            """Returns the name of the operation."""

        def qubits_num(self, sites: Sequence[Device.Site] = ..., params: Sequence[float] = ...) -> int | None:
            """Returns the number of qubits the operation acts on."""

        def parameters_num(self, sites: Sequence[Device.Site] = ..., params: Sequence[float] = ...) -> int:
            """Returns the number of parameters the operation has."""

        def parameter_domain(self) -> list[list[tuple[float, float]]]:
            """Return the operation's parameter domain. An empty list means its numeric parameters are unrestricted."""

        def duration(self, sites: Sequence[Device.Site] = ..., params: Sequence[float] = ...) -> int | None:
            """Returns the duration of the operation."""

        def fidelity(self, sites: Sequence[Device.Site] = ..., params: Sequence[float] = ...) -> float | None:
            """Returns the fidelity of the operation."""

        def interaction_radius(self, sites: Sequence[Device.Site] = ..., params: Sequence[float] = ...) -> int | None:
            """Returns the interaction radius of the operation."""

        def blocking_radius(self, sites: Sequence[Device.Site] = ..., params: Sequence[float] = ...) -> int | None:
            """Returns the blocking radius of the operation."""

        def idling_fidelity(self, sites: Sequence[Device.Site] = ..., params: Sequence[float] = ...) -> float | None:
            """Returns the idling fidelity of the operation."""

        def is_applicable_everywhere(self) -> bool | None:
            """Returns whether the operation supports every ordered placement at each supported arity, or None if unavailable."""

        def supports_arbitrary_controls(self) -> bool | None:
            """Returns whether the gate accepts any number of additional positive controls, or None if unavailable."""

        def is_zoned(self) -> bool:
            """Returns whether the operation is zoned."""

        def sites(self) -> list[Device.Site] | None:
            """Returns the list of sites the operation can be performed on."""

        def site_pairs(self) -> list[tuple[Device.Site, Device.Site]] | None:
            """Returns the list of site pairs the local 2-qubit operation can be performed on."""

        def mean_shuttling_speed(self, sites: Sequence[Device.Site] = ..., params: Sequence[float] = ...) -> int | None:
            """Returns the mean shuttling speed of the operation."""

        @overload
        def query_custom_property(
            self,
            custom_property: CustomProperty,
            value_type: type[str],
            sites: Sequence[Device.Site] = ...,
            params: Sequence[float] = ...,
        ) -> str | None: ...
        @overload
        def query_custom_property(
            self,
            custom_property: CustomProperty,
            value_type: type[bool],
            sites: Sequence[Device.Site] = ...,
            params: Sequence[float] = ...,
        ) -> bool | None: ...
        @overload
        def query_custom_property(
            self,
            custom_property: CustomProperty,
            value_type: type[int],
            sites: Sequence[Device.Site] = ...,
            params: Sequence[float] = ...,
        ) -> int | None: ...
        @overload
        def query_custom_property(
            self,
            custom_property: CustomProperty,
            value_type: type[float],
            sites: Sequence[Device.Site] = ...,
            params: Sequence[float] = ...,
        ) -> float | None: ...
        @overload
        def query_custom_property(
            self,
            custom_property: CustomProperty,
            value_type: type[bytes],
            sites: Sequence[Device.Site] = ...,
            params: Sequence[float] = ...,
        ) -> bytes | None: ...
        @overload
        def query_custom_property(
            self,
            custom_property: CustomProperty,
            value_type: type[str | bool | int | float | bytes],
            sites: Sequence[Device.Site] = ...,
            params: Sequence[float] = ...,
        ) -> str | bool | int | float | bytes | None:
            """Query an implementation-defined custom operation property.

            The caller must provide the type documented by the device implementation.
            Use ``bytes`` to retrieve the value without interpretation. Returns ``None``
            when the custom slot is unsupported.
            """

        @override
        def __eq__(self, arg: object, /) -> bool: ...
        @override
        def __ne__(self, arg: object, /) -> bool: ...
