# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""QDMI Qiskit Backend.

Provides a Qiskit BackendV2-compatible interface to QDMI devices.
"""

from __future__ import annotations

__lazy_modules__ = {
    "mqt.core.mlir",
    "mqt.core.mlir._qdmi",
    "mqt.core.mlir._qiskit",
    "mqt.core.plugins.qiskit.exceptions",
    "mqt.core.plugins.qiskit.job",
    "mqt.core.qdmi",
    "mqt.core.qdmi.builtin_driver",
    "numbers",
    "qiskit.circuit",
    "qiskit.primitives",
}

from numbers import Integral
from typing import TYPE_CHECKING, Any, cast

from qiskit.circuit import Parameter, QuantumCircuit
from qiskit.primitives import BackendEstimatorV2, BackendSamplerV2
from qiskit.providers import BackendV2, Options
from typing_extensions import override

from mqt.core.mlir import CompiledProgram, CompilerTarget, compile_program, serialize_program
from mqt.core.mlir._qdmi import Context
from mqt.core.mlir._qiskit import backend_target
from mqt.core.plugins.qiskit.exceptions import (
    CircuitValidationError,
    TranslationError,
    UnsupportedDeviceError,
    UnsupportedOperationError,
)
from mqt.core.plugins.qiskit.job import QDMIJob
from mqt.core.qdmi import CustomJobParameter, open_ddsim_device
from mqt.core.qdmi.builtin_driver import open_device

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence
    from typing import Unpack

    from qiskit.circuit.parameterexpression import ParameterValueType
    from qiskit.transpiler import CouplingMap, Target

    from mqt.core.mlir import CompilationOptions
    from mqt.core.plugins.qiskit.provider import QDMIProvider
    from mqt.core.qdmi import Device as QDMIDevice
    from mqt.core.typing import QDMIJobParameters, QDMISessionParameters, QiskitEstimatorOptions, QiskitSamplerOptions

    ParametersType = Mapping[Parameter, ParameterValueType] | Iterable[ParameterValueType]

__all__ = ["DDSIMBackend", "QDMIBackend"]


def __dir__() -> list[str]:
    return __all__


class QDMIBackend(BackendV2):
    """A Qiskit BackendV2 adapter for QDMI devices.

    The backend queries the device's supported gates and qubit placements to
    construct a :class:`~qiskit.transpiler.Target`. Compile a circuit for that
    target with Qiskit's transpiler, or use :meth:`compile`, before calling
    :meth:`run`. Running a circuit validates and submits it without further
    synthesis or routing.

    Use :meth:`from_device_id` to open a configured device, or
    :class:`~mqt.core.plugins.qiskit.provider.QDMIProvider` to discover devices
    available through the driver.

    Args:
        device: QDMI device wrapper.
        provider: The provider instance that created this backend.

    Examples:
        Open a backend by stable device ID:

        >>> backend = QDMIBackend.from_device_id("mqt.ddsim.default")
    """

    _options: Options

    def __init__(
        self,
        device: QDMIDevice,
        provider: QDMIProvider | None = None,
        *,
        device_id: str | None = None,
    ) -> None:
        """Initialize the backend with a QDMI device wrapper.

        Args:
            device: QDMI device wrapper.
            provider: Provider instance that created this backend.
            device_id: Stable ID for the opened device, if known.

        Raises:
            UnsupportedDeviceError: If the device cannot be represented in Qiskit's Target model.
        """
        super().__init__(name=device.name(), provider=provider, backend_version=device.version())
        self._device = device
        self._device_id = device_id
        try:
            self._context = Context(device)
            self._environment = self._context.environment
        except ValueError as exc:
            raise UnsupportedDeviceError(str(exc)) from exc
        if device.supports_seed():
            self._options.update_options(seed_simulator=None)
        self.last_job: QDMIJob | None = None
        self._target = self._build_target()

    @classmethod
    def from_device_id(
        cls,
        device_id: str,
        *,
        provider: QDMIProvider | None = None,
        **session_parameters: Unpack[QDMISessionParameters],
    ) -> QDMIBackend:
        """Open a client-visible QDMI device and adapt it for Qiskit.

        Args:
            device_id: Stable ID reported by the QDMI driver.
            provider: Provider to associate with the backend.
            session_parameters: Optional device-session parameters for the MQT Core QDMI driver.

        Returns:
            A Qiskit backend for a fresh QDMI device session.
        """
        return cls(
            device=open_device(device_id, **session_parameters),
            provider=provider,
            device_id=device_id,
        )

    @property
    def device(self) -> QDMIDevice:
        """The QDMI device the backend runs on."""
        return self._device

    @property
    def device_id(self) -> str | None:
        """Stable QDMI device ID, if known."""
        return self._device_id

    def sampler(self, **options: Unpack[QiskitSamplerOptions]) -> BackendSamplerV2:
        """Construct Qiskit's native sampler with typed keyword options.

        Returns:
            A sampler that executes on this backend.
        """
        return BackendSamplerV2(backend=self, options=dict(options))

    def estimator(self, **options: Unpack[QiskitEstimatorOptions]) -> BackendEstimatorV2:
        """Construct Qiskit's native estimator with typed keyword options.

        Returns:
            An estimator that executes on this backend.
        """
        return BackendEstimatorV2(backend=self, options=dict(options))

    @property
    @override
    def target(self) -> Target:
        """The Target describing the capabilities of the backend."""
        return self._target

    @property
    @override
    def provider(self) -> Any | None:
        """The provider that created the backend."""
        return self._provider

    @property
    @override
    def max_circuits(self) -> int | None:
        """The maximum number of circuits that can be run in a single job."""
        return None

    @property
    @override
    def options(self) -> Options:
        """The backend options."""
        return self._options

    @classmethod
    @override
    def _default_options(cls) -> Options:
        """Return default backend options.

        Returns:
            Default options with shots=1024, memory=False, and max_retries=0.
        """
        return Options(shots=1024, memory=False, max_retries=0)

    def _job_parameters(self, options: Mapping[str, object]) -> QDMIJobParameters | None:  # ruff:ignore[no-self-use]
        """Validate and encode backend-specific execution options before submission.

        Subclasses declare supported options in :meth:`_default_options` and
        override this hook to map their values to QDMI custom job parameters.
        An override replaces this implementation and must handle every option
        it declares. The mapping contains resolved backend defaults and per-run
        overrides, excluding ``shots``, ``memory``, ``max_retries``, and ``seed_simulator``.
        This hook runs once, before any job is submitted, and must not submit
        jobs or mutate backend options.

        Args:
            options: Effective execution options for every circuit in this run.

        Returns:
            Custom parameters for :meth:`~mqt.core.qdmi.Device.submit_job`, or None for device defaults.

        Raises:
            CircuitValidationError: If an option has no submission mapping.
        """
        if options:
            msg = f"Unsupported execution options: {', '.join(sorted(options))}"
            raise CircuitValidationError(msg)
        return None

    def _build_target(self) -> Target:
        """Project the shared device snapshot into Qiskit's physical positions.

        Returns:
            The placeable native operations and their calibration.

        Raises:
            UnsupportedDeviceError: If no computational sites remain.
        """
        target = backend_target(self._environment, f"QDMI device: {self.name}")
        if target is None:
            msg = "The device has no sites with single-qubit gates and measurement."
            raise UnsupportedDeviceError(msg)
        return target

    @property
    @override
    def coupling_map(self) -> CouplingMap | None:
        """Explicit coupling constraints, without expanding all-to-all devices."""
        if self._environment.target.connectivity_kind == CompilerTarget.ConnectivityKind.ALL_TO_ALL:
            return None
        return cast("CouplingMap | None", super().coupling_map)

    def _preprocess_circuit(self, circuit: QuantumCircuit) -> QuantumCircuit:  # ruff:ignore[no-self-use]
        """Rewrite a bound circuit before validation and conversion.

        Called once per circuit in :meth:`run`, after parameter binding and
        before operation-support validation and program conversion.
        Subclasses may override this to enforce receiver-specific input
        requirements. The default implementation returns the circuit unchanged.

        Args:
            circuit: The bound circuit to preprocess.

        Returns:
            The (possibly rewritten) circuit to use for validation and conversion.
        """
        return circuit

    def compile(
        self,
        circuits: QuantumCircuit | Sequence[QuantumCircuit],
        *,
        options: CompilationOptions | None = None,
    ) -> CompiledProgram | list[CompiledProgram]:
        """Compile circuits to the backend's native gates and execution format.

        Returns:
            One compiled program, or an ordered list for a sequence.
        """
        circuits = (
            self._preprocess_circuit(circuits)
            if isinstance(circuits, QuantumCircuit)
            else [self._preprocess_circuit(circuit) for circuit in circuits]
        )
        return compile_program(circuits, target=self._environment, options=options)

    @override
    def run(
        self,
        run_input: QuantumCircuit | CompiledProgram | Sequence[QuantumCircuit | CompiledProgram],
        parameter_values: Sequence[ParametersType | None] | None = None,
        **options: Any,
    ) -> QDMIJob:
        """Submit native circuits without running compilation or routing.

        Use ``backend.run(backend.compile(circuit))`` when compilation is needed.
        Compiled programs are submitted unchanged. Serialization
        can normalize terminal measurements and retain their output mapping;
        it does not change the compiled quantum operations or placement.

        Args:
            run_input: Native circuits or compiled programs, individually or in a sequence.
            parameter_values: Optional parameter values to bind to the circuits. If provided, must be a sequence
                with one entry per circuit or compiled program. For a circuit, supply a mapping from parameters to
                values or a sequence of values in circuit parameter order. Use ``None`` for a compiled program.
            **options: Execution options: nonnegative integer ``shots`` and ``max_retries``, and boolean ``memory``.
                Memory requires genuine QDMI SHOTS results. Supporting devices accept
                ``seed_simulator`` for reproducible sampling.
                Subclasses may declare additional options and encode them in ``_job_parameters``.

        Returns:
            Job handle for the execution. For multiple circuits, the job aggregates results from all circuits.

        Raises:
            CircuitValidationError: If circuit validation fails (e.g., invalid shots, unbound parameters,
                parameter_values length mismatch).
            UnsupportedOperationError: If a circuit contains unsupported operations.
            JobSubmissionError: If job submission to the device fails.
            TranslationError: If serialization of the native program fails.
            ValueError: If the simulator seed is invalid.

        Examples:
            Run a single circuit with parameter values:

            >>> from qiskit.circuit import Parameter, QuantumCircuit
            >>> theta = Parameter("theta")
            >>> qc = QuantumCircuit(1)
            >>> qc.ry(theta, 0)
            >>> qc.measure_all()
            >>> job = backend.run(qc, parameter_values=[{theta: 1.5708}])

            Run multiple circuits with different parameter values:

            >>> qc1 = QuantumCircuit(1)
            >>> qc1.ry(theta, 0)
            >>> qc1.measure_all()
            >>> qc2 = QuantumCircuit(1)
            >>> qc2.ry(theta, 0)
            >>> qc2.measure_all()
            >>> job = backend.run([qc1, qc2], parameter_values=[{theta: 0.5}, {theta: 1.5}])
        """  # ruff:ignore[docstring-extraneous-exception] Job submission raises JobSubmissionError.
        self.last_job = None
        circuits = [run_input] if isinstance(run_input, (QuantumCircuit, CompiledProgram)) else run_input

        if not circuits:
            msg = "No circuits provided to run. At least one circuit is required."
            raise CircuitValidationError(msg)

        if parameter_values is not None and len(parameter_values) != len(circuits):
            msg = (
                f"Length of parameter_values ({len(parameter_values)}) must match "
                f"the number of circuits ({len(circuits)})"
            )
            raise CircuitValidationError(msg)

        options = {**dict(self._options), **options}
        unsupported = options.keys() - self._options.keys()
        seed = options.pop("seed_simulator", None)
        # Qiskit's primitives pass seed_simulator=None even on hardware.
        if seed is None:
            unsupported.discard("seed_simulator")
        if unsupported:
            msg = f"Unsupported execution options: {', '.join(sorted(unsupported))}"
            raise CircuitValidationError(msg)

        shots_opt = options.pop("shots")
        if not isinstance(shots_opt, Integral) or isinstance(shots_opt, bool):
            msg = f"Invalid 'shots' value: {shots_opt!r}"
            raise CircuitValidationError(msg)
        shots = int(shots_opt)
        if shots < 0:
            msg = f"'shots' must be >= 0, got {shots}"
            raise CircuitValidationError(msg)
        memory = options.pop("memory")
        if not isinstance(memory, bool):
            msg = f"Invalid 'memory' value: {memory!r}"
            raise CircuitValidationError(msg)

        max_retries = options.pop("max_retries")
        if isinstance(max_retries, bool) or not isinstance(max_retries, Integral) or max_retries < 0:
            msg = f"max_retries must be a nonnegative integer, got {max_retries!r}."
            raise CircuitValidationError(msg)
        max_retries = int(max_retries)
        job_parameters = self._job_parameters(options)
        prepared_programs: list[CompiledProgram] = []
        # Prepare every circuit before submitting any job, so validation cannot leave a partial batch.

        for idx, circuit in enumerate(circuits):
            if isinstance(circuit, CompiledProgram):
                if parameter_values is not None and parameter_values[idx] is not None:
                    msg = "Parameter bindings do not apply to compiled programs."
                    raise CircuitValidationError(msg)
                prepared_programs.append(circuit)
                continue
            if not isinstance(circuit, QuantumCircuit):
                msg = "run accepts QuantumCircuit or CompiledProgram inputs."
                raise CircuitValidationError(msg)
            bound_circuit = circuit
            if parameter_values is not None:
                try:
                    bindings = parameter_values[idx]
                    if bindings is not None:
                        bound_circuit = circuit.assign_parameters(bindings)
                        bound_circuit.name = circuit.name
                except Exception as exc:
                    msg = f"Failed to bind parameters for circuit {idx}: {exc}"
                    raise CircuitValidationError(msg) from exc
                if bindings is None:
                    msg = f"Failed to bind parameters for circuit {idx}: expected a mapping or sequence."
                    raise CircuitValidationError(msg)

            # Validate circuit has no unbound parameters
            if bound_circuit.parameters:
                params = ", ".join(sorted(p.name for p in bound_circuit.parameters))
                msg = (
                    f"Circuit contains unbound parameters: {params}. Provide `parameter_values` or bind them manually."
                )
                raise CircuitValidationError(msg)

            bound_circuit = self._preprocess_circuit(bound_circuit)
            try:
                prepared_programs.append(serialize_program(bound_circuit, target=self._environment))
            except ValueError as exc:
                # The device rejects an operation, placement, or physical site.
                msg = f"{exc} Use backend.compile to compile and place logical circuits."
                raise UnsupportedOperationError(msg) from exc
            except Exception as exc:
                msg = f"Failed to serialize circuit {idx}: {exc}"
                raise TranslationError(msg) from exc

        job = QDMIJob(
            self,
            prepared_programs,
            shots=shots,
            memory=memory,
            max_retries=max_retries,
            job_parameters=job_parameters,
            seed=seed,
        )
        self.last_job = job
        job.submit()
        return job


class DDSIMBackend(QDMIBackend):
    """Sample circuits with explicit measurements on the MQT Core DD simulator.

    Use ``sampler()`` for Sampler V2 and ``estimator()`` for sampled
    Estimator V2. ``seed_simulator`` accepts ``None`` or an unsigned 32-bit integer.
    Set ``max_workers=0`` for automatic concurrency or ``1`` for serial sampling.

    Args:
        num_qubits: Maximum circuit width, from 1 to 65,535. None selects
            the full simulator capacity. Set this to the required width
            to limit target construction and transpiler circuit expansion.
    """

    def __init__(self, num_qubits: int | None = None) -> None:
        """Create a sampling backend with its own QDMI session."""
        device = open_ddsim_device(num_qubits)
        super().__init__(device, device_id=device.id)

    @classmethod
    @override
    def _default_options(cls) -> Options:
        options = super()._default_options()
        options.update_options(max_workers=0)
        return options

    @staticmethod
    @override
    def _job_parameters(options: Mapping[str, object]) -> QDMIJobParameters:
        workers = options["max_workers"]
        if isinstance(workers, bool) or not isinstance(workers, Integral) or int(workers) not in range(2**31):
            msg = "max_workers must be an integer from 0 to 2147483647 (0 selects automatic concurrency)"
            raise ValueError(msg)
        return {CustomJobParameter.CUSTOM3: int(workers)}
