# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Contracts for converting Qiskit compiler targets through the native bridge."""

from __future__ import annotations

from io import BytesIO
from math import pi
from typing import TYPE_CHECKING, assert_type, cast

import numpy as np
import pytest
from qiskit import QuantumCircuit, qpy, transpile
from qiskit.circuit import Barrier, Delay, Duration, Gate, Measure, Parameter, Reset, Store, library
from qiskit.circuit.classical import expr, types
from qiskit.circuit.controlflow import IfElseOp, WhileLoopOp
from qiskit.circuit.library import (
    CCXGate,
    CPhaseGate,
    CRZGate,
    CU1Gate,
    CU3Gate,
    CUGate,
    CXGate,
    CYGate,
    CZGate,
    GlobalPhaseGate,
    RGate,
    RXGate,
    RXXGate,
    RYYGate,
    RZGate,
    RZXGate,
    RZZGate,
    SXGate,
    U1Gate,
    U3Gate,
    UGate,
    XGate,
    efficient_su2,
)
from qiskit.providers.fake_provider import GenericBackendV2
from qiskit.quantum_info import Operator, Statevector
from qiskit.transpiler import Target
from qiskit_support import supports_qiskit_translation
from typing_extensions import override

from mqt.core.mlir import (
    CompilationOptions,
    CompiledProgram,
    CompilerTarget,
    IQMJSONProgram,
    JeffProgram,
    OpenQASMProgram,
    OutputFormat,
    PayloadFormat,
    PayloadSpecification,
    ProgramCapability,
    QCOProgram,
    QCProgram,
    QIRProfile,
    QIRProgram,
    TargetEnvironment,
    compile_program,
    sample,
    serialize_program,
    submit_program,
)
from mqt.core.qdmi import ProgramFormat, open_ddsim_device

if TYPE_CHECKING:
    from collections.abc import Sequence

if not supports_qiskit_translation():
    pytest.skip("Qiskit version has no compiler translation adapter", allow_module_level=True)


@pytest.mark.parametrize("target_kind", [None, "backend", "qiskit", "compiler", "environment"])
def test_compile_program_qiskit_output(target_kind: str | None) -> None:
    """Compile a symbolic circuit with phase, routing, and backend constraints."""
    theta = Parameter("theta")
    circuit = QuantumCircuit(3 if target_kind is None else 4, global_phase=0.3)
    circuit.append(GlobalPhaseGate(theta / 2), [])
    circuit.h(0)
    circuit.rx(theta, 1)
    circuit.cx(0, 2)
    circuit.cx(1, 2)
    circuit.cx(0, 1)
    circuit.z(2)
    circuit.z(2)
    original = circuit.copy()

    if target_kind is None:
        compiled = compile_program(circuit)
        assert "z" not in compiled.count_ops()
    else:
        backend = GenericBackendV2(
            5, basis_gates=["sx", "x", "rz", "cx"], coupling_map=[[0, 1], [1, 2], [2, 3], [3, 4]], seed=1
        )
        target: GenericBackendV2 | Target | CompilerTarget | TargetEnvironment
        match target_kind:
            case "backend":
                target = backend
            case "qiskit":
                qiskit_target = backend.target
                assert isinstance(qiskit_target, Target)
                target = qiskit_target
            case "compiler":
                target = CompilerTarget.from_qiskit(backend)
            case "environment":
                target = TargetEnvironment.from_qiskit(backend, strict=True)
            case _:
                pytest.fail(f"Unknown target kind {target_kind}")
        compiled = compile_program(circuit, target=target, options=CompilationOptions(seed=7))
        assert isinstance(compiled, QuantumCircuit)
        assert compiled.num_qubits == backend.num_qubits
        assert compiled.layout is not None
        assert len(compiled.layout.final_index_layout()) == circuit.num_qubits
        assert all(
            backend.target.instruction_supported(
                operation_name=item.operation.name,
                qargs=tuple(compiled.find_bit(qubit).index for qubit in item.qubits),
                parameters=item.operation.params,
            )
            for item in compiled.data
        )
        with pytest.raises(RuntimeError, match="layout"):
            compile_program(compiled)

    assert_type(compiled, QuantumCircuit)
    assert circuit == original
    assert compiled.parameters == circuit.parameters
    expected = QuantumCircuit(3 if target_kind is None else 5)
    expected.compose(circuit.assign_parameters({theta: 0.7}), range(circuit.num_qubits), inplace=True)
    assert np.allclose(Operator.from_circuit(compiled.assign_parameters({theta: 0.7})).data, Operator(expected).data)


def test_recompile_qiskit_physical_wires() -> None:
    """Recompile a laid-out circuit and control layout export independently."""
    backend = GenericBackendV2(4, basis_gates=["sx", "x", "rz", "cx"], coupling_map=[[0, 1], [1, 2], [2, 3]], seed=1)
    circuit = QuantumCircuit(2, 2)
    circuit.x(0)
    circuit.cx(0, 1)
    circuit.x(1)
    circuit.measure([0, 1], [1, 0])
    mapped = transpile(circuit, backend, initial_layout=[2, 3], optimization_level=0)

    with pytest.raises(RuntimeError, match="layout"):
        compile_program(mapped, output=OutputFormat.QPY)
    target = TargetEnvironment.from_qiskit(backend, strict=True)
    physical = QuantumCircuit(*mapped.qregs, *mapped.cregs)
    physical.compose(mapped, inplace=True)
    options = CompilationOptions(seed=7)
    expected = compile_program(physical, target=target, options=options)
    assert expected.layout is not None

    recompiled = compile_program(mapped, target=target, options=options, ignore_input_layout=True)
    assert recompiled == expected
    assert recompiled.layout is not None
    assert recompiled.layout.final_index_layout() == expected.layout.final_index_layout()

    result = compile_program(
        mapped, target=target, options=options, ignore_input_layout=True, include_output_layout=False
    )
    assert result == expected
    assert result.layout is None

    (payload,) = compile_program(
        [mapped],
        target=target,
        options=options,
        output=OutputFormat.QPY,
        ignore_input_layout=True,
        include_output_layout=False,
    )
    (restored,) = qpy.load(BytesIO(payload))
    assert restored == expected
    assert restored.layout is None
    assert mapped.layout is not None
    assert mapped.layout.final_index_layout() == [2, 3]


def test_layout_options_require_qiskit_input_or_output() -> None:
    """Reject inapplicable layout options before consuming a typed input."""
    circuit = QuantumCircuit(1)
    circuit.x(0)
    program = QCProgram.from_qiskit(circuit)
    with pytest.raises(ValueError, match="ignore_input_layout=True requires a Qiskit circuit input"):
        compile_program(program, output=OutputFormat.QISKIT, ignore_input_layout=True)
    with pytest.raises(ValueError, match="include_output_layout=False requires Qiskit or explicit QPY output"):
        compile_program(program, include_output_layout=False)
    assert compile_program(program, output=OutputFormat.QISKIT, include_output_layout=False) == circuit

    with pytest.raises(ValueError, match="include_output_layout=False"):
        compile_program(circuit, output=OutputFormat.QC, include_output_layout=False)


def test_compile_program_target_without_measurement() -> None:
    """Allow unitary-only targets without accepting measurements on them."""
    target = Target(num_qubits=1)
    target.add_instruction(SXGate())
    target.add_instruction(RZGate(Parameter("theta")))
    circuit = QuantumCircuit(1)
    circuit.h(0)

    compiled = compile_program(circuit, target=target)
    assert isinstance(compiled, QuantumCircuit)
    np.testing.assert_allclose(Operator.from_circuit(compiled).data, Operator(circuit).data, atol=1e-12)

    circuit.measure_all()
    with pytest.raises(RuntimeError, match="measure"):
        compile_program(circuit, target=target)


@pytest.mark.parametrize(
    ("target_kind", "output", "result_type"),
    [
        ("backend", OutputFormat.QC, QCProgram),
        ("qiskit", OutputFormat.QCO_OPTIMIZED, QCOProgram),
        ("compiler", OutputFormat.JEFF, JeffProgram),
        ("environment", OutputFormat.OPENQASM3, OpenQASMProgram),
        ("backend", OutputFormat.OPENQASM3, OpenQASMProgram),
        ("qiskit", OutputFormat.QIR_BASE, QIRProgram),
        ("compiler", OutputFormat.QIR_ADAPTIVE, QIRProgram),
        ("device_id", OutputFormat.OPENQASM3, OpenQASMProgram),
        ("device", OutputFormat.QISKIT, QuantumCircuit),
    ],
)
def test_compile_program_explicit_output(target_kind: str, output: OutputFormat, result_type: type) -> None:
    """Execute selected representations independently of the target's native output."""
    if target_kind == "device":
        target = open_ddsim_device(3)
    elif target_kind == "device_id":
        target = "mqt.ddsim.default"
    else:
        backend = GenericBackendV2(2, basis_gates=["u", "cx"], seed=1)
        if target_kind == "compiler":
            target = CompilerTarget.from_qiskit(backend)
        elif target_kind == "environment":
            target = TargetEnvironment.from_qiskit(backend, strict=True)
        else:
            target = backend.target if target_kind == "qiskit" else backend
    circuit = QuantumCircuit(2, 2)
    circuit.x(0)
    circuit.cx(0, 1)
    circuit.x(0)
    circuit.measure([0, 1], [1, 0])

    compiled = compile_program(circuit, target=target, output=output)
    assert isinstance(compiled, result_type)
    if isinstance(compiled, QuantumCircuit):
        assert compiled.num_qubits == 3
        assert compiled.layout is not None
    if isinstance(compiled, QIRProgram):
        program_format = (
            ProgramFormat.QIR_BASE_MODULE if compiled.profile == QIRProfile.BASE else ProgramFormat.QIR_ADAPTIVE_MODULE
        )
        job = open_ddsim_device(2).submit_job(compiled.to_bitcode(), program_format, num_shots=4)
        job.wait()
        assert job.get_counts() == {"01": 4}
    else:
        assert isinstance(compiled, (QuantumCircuit, QCProgram, QCOProgram, JeffProgram, OpenQASMProgram))
        assert sample(compiled, shots=4, seed=1) == {"01": 4}


@pytest.mark.parametrize(("copy", "control_flow"), [(True, False), (False, True)])
def test_compile_program_qiskit_typed_input(*, copy: bool, control_flow: bool) -> None:
    """Compile loops with ordered outputs while copying or consuming the input."""
    source = QCProgram.from_openqasm_str(
        'OPENQASM 3.0; include "stdgates.inc"; qubit[2] q; bit[3] c = 0; '
        "for int i in [0:2] { x q[0]; } c[1] = measure q[0]; c[0] = measure q[1];"
    )
    backend = GenericBackendV2(3, basis_gates=["sx", "x", "rz", "cx"], control_flow=control_flow, seed=1)
    backend.target.add_instruction(Store, name="store")
    compiled = compile_program(source, target=backend, copy=copy)
    assert isinstance(compiled, QuantumCircuit)

    assert_type(compiled, QuantumCircuit)
    assert source.is_valid is copy
    assert ("for_loop" in compiled.count_ops()) is control_flow
    assert compiled.num_clbits == 3
    assert sample(compiled, shots=4, seed=1) == {"010": 4}


@pytest.mark.parametrize("control_flow", [False, True])
def test_compile_program_qiskit_static_switch(*, control_flow: bool) -> None:
    """Compile switches on static qubits for backends with switch support."""
    backend = GenericBackendV2(2, basis_gates=["u", "cx"], control_flow=control_flow, seed=1)
    backend.target.add_instruction(Store, name="store")
    source = """OPENQASM 3.1;
include "stdgates.inc";
output bit[2] c;
c = 0;
x $0;
c[0] = measure $0;
uint[1] value = uint[1](c[0]);
switch (value) { case 1 { x $1; } }
c[1] = measure $1;
"""
    if not control_flow:
        with pytest.raises(RuntimeError, match="legalize"):
            compile_program(source, target=backend, output=OutputFormat.QISKIT)
        return
    compiled = compile_program(source, target=backend, output=OutputFormat.QISKIT)
    assert compiled.count_ops()["switch_case"] == 1
    assert sample(compiled, shots=4, seed=1) == {"11": 4}


@pytest.mark.parametrize(
    ("unsupported", "output"),
    [
        ("while_loop", OutputFormat.QISKIT),
        ("if_else", OutputFormat.QISKIT),
        ("store", OutputFormat.QISKIT),
        (None, OutputFormat.QISKIT),
        ("while_loop", OutputFormat.OPENQASM3),
        (None, OutputFormat.OPENQASM3),
        (None, OutputFormat.QIR_BASE),
    ],
)
def test_compile_program_qiskit_control_flow(unsupported: str | None, output: OutputFormat) -> None:
    """Respect backend and output-profile limits, including generated branches."""
    target = Target(num_qubits=1)
    target.add_instruction(UGate(Parameter("a"), Parameter("b"), Parameter("c")))
    target.add_instruction(XGate())
    target.add_instruction(Measure())
    target.add_instruction(SXGate() if unsupported == "store" else Store, name="store")
    for name, operation in [("while_loop", WhileLoopOp), ("if_else", IfElseOp)]:
        if name != unsupported:
            target.add_instruction(operation, name=name)
    circuit = QuantumCircuit(1, 1)
    counter = circuit.add_var("counter", expr.lift(0, types.Uint(8)))
    loop_condition = True
    with circuit.while_loop(expr.lift(loop_condition)):
        circuit.x(0)
        circuit.store(counter, expr.add(counter, expr.lift(1, types.Uint(8))))
        with circuit.if_test(expr.greater_equal(counter, expr.lift(3, types.Uint(8)))):
            circuit.break_loop()
    circuit.measure(0, 0)
    source = QCProgram.from_qiskit(circuit)

    if bool(unsupported) or output == OutputFormat.QIR_BASE:
        copy = output != OutputFormat.QIR_BASE
        diagnostic = {"if_else": "forward-branching", "store": "classical-assignment"}.get(
            unsupported or "", "scf.while"
        )
        with pytest.raises(RuntimeError, match=diagnostic):
            compile_program(source, target=target, output=output, copy=copy)
        assert source.is_valid is copy
        return
    compiled = compile_program(source, target=target, output=output)
    assert not source.is_valid
    assert isinstance(compiled, (QuantumCircuit, OpenQASMProgram))
    assert sample(compiled, shots=4, seed=1) == {"1": 4}


def test_directed_sites_and_snapshot() -> None:
    """Undirected routing edges must not broaden native gate applicability."""
    source = Target(num_qubits=3)
    source.add_instruction(RZGate(Parameter("angle")))
    source.add_instruction(XGate(), {(0,): None})
    source.add_instruction(CXGate(), {(1, 0): None, (1, 2): None})
    converted = CompilerTarget.from_qiskit(source, name="directed")
    source.add_instruction(UGate(Parameter("a"), Parameter("b"), Parameter("c")))

    assert converted.name == "directed"
    assert converted.couplings == [(0, 1), (1, 2)]
    operations = {operation.name: operation for operation in converted.operations}
    assert set(operations) == {"rz", "x", "cx", "gphase"}
    assert not operations["rz"].site_tuples
    assert [placement.sites for placement in operations["x"].site_tuples] == [[0]]
    assert [placement.sites for placement in operations["cx"].site_tuples] == [[1, 0], [1, 2]]


def test_backend_and_global_operations() -> None:
    """A complete graph is all-to-all, without dropping ordered gate sites."""
    backend = GenericBackendV2(2, basis_gates=["sx", "rz", "cx"], control_flow=True)
    converted = CompilerTarget.from_qiskit(backend)
    assert converted.num_sites == 2
    assert converted.name == backend.name
    assert CompilerTarget.from_qiskit(backend, name="renamed").name == "renamed"
    assert converted.connectivity_kind == CompilerTarget.ConnectivityKind.ALL_TO_ALL
    assert {operation.name for operation in converted.operations} == {
        "sx",
        "rz",
        "cx",
        "measure",
        "reset",
        "delay",
        "gphase",
    }

    source = Target(num_qubits=3)
    source.add_instruction(CXGate())
    source.add_instruction(XGate(), {})
    source.add_instruction(RZGate(0.5), {})
    source.add_instruction(IfElseOp, name="if_else")
    converted = CompilerTarget.from_qiskit(source)
    assert converted.connectivity_kind == CompilerTarget.ConnectivityKind.ALL_TO_ALL
    assert {operation.name for operation in converted.operations} == {"cx", "gphase"}
    for name in ("x", "rz", "if_else"):
        with pytest.raises(ValueError, match="no native gate applicability"):
            CompilerTarget.from_qiskit(source, operation_names=["cx", name])


def test_compile_explicit_delay() -> None:
    """Compile a timed wire and enforce its native placement."""
    target = Target(num_qubits=2)
    target.add_instruction(CXGate())
    target.add_instruction(XGate())
    target.add_instruction(Measure())
    target.add_instruction(SXGate())
    target.add_instruction(RZGate(Parameter("theta")))
    target.add_instruction(Delay(Parameter("t")), {(0,): None})
    circuit = QuantumCircuit(1, 1)
    circuit.x(0)
    circuit.delay(32, 0, unit="ns")
    circuit.x(0)
    circuit.measure(0, 0)

    compiled = compile_program(circuit, target=target, output=OutputFormat.QISKIT)
    assert [item.name for item in compiled] == ["x", "delay", "x", "measure"]
    assert compiled.data[1].operation.duration == expr.lift(Duration.ns(32))
    assert all(compiled.find_bit(item.qubits[0]).index == 0 for item in compiled)
    assert sample(circuit, shots=4, seed=1) == {"0": 4}

    with pytest.raises(RuntimeError, match="delay"):
        compile_program("OPENQASM 3; delay[32ns] $1;", target=target, output=OutputFormat.QISKIT)
    fixed = Target(num_qubits=1)
    fixed.add_instruction(Delay(32, unit="ns"))
    with pytest.raises(ValueError, match="parameter constraints"):
        CompilerTarget.from_qiskit(fixed, operation_names=["delay"])


def test_global_delay_on_sparse_target() -> None:
    """Global timing support preserves the physical address space of the gates."""
    target = Target(num_qubits=3)
    target.add_instruction(CXGate(), {(0, 2): None, (2, 0): None})
    target.add_instruction(Delay(Parameter("t")))
    snapshot = CompilerTarget.from_qiskit(target)
    assert [site.id for site in snapshot.sites] == [0, 2]
    assert snapshot.supports_operation("delay", 1, 1, sites=[2])


def test_fixed_parameter_constraints() -> None:
    """Named discrete angles remain separate capabilities of one gate."""
    source = Target(num_qubits=1)
    source.add_instruction(RXGate(pi / 2), name="rx_90")
    source.add_instruction(RXGate(pi), name="rx_180")
    source.add_instruction(RZGate(Parameter("angle")))
    target = CompilerTarget.from_qiskit(source)
    operations = {operation.name: operation for operation in target.operations}
    assert operations["rx_90"].canonical_name == operations["rx_180"].canonical_name == "rx"
    assert operations["rx_90"].fixed_parameters == [pi / 2]
    assert operations["rx_180"].fixed_parameters == [pi]
    assert operations["rz"].fixed_parameters == []
    for angle in (pi / 2, pi):
        assert target.supports_operation("rx", 1, 1, parameters=[angle])
    for angle in (None, -pi / 2, 0.3):
        assert not target.supports_operation("rx", 1, 1, parameters=[angle])


def test_partially_fixed_parameter_slots() -> None:
    """Bound expressions become fixed values; remaining symbols are wildcards."""
    angle = Parameter("angle")
    source = Target(num_qubits=1)
    source.add_instruction(UGate(angle.bind({angle: pi / 2}), angle / 2, 0.0), name="native_u")
    target = CompilerTarget.from_qiskit(source)
    operation = next(operation for operation in target.operations if operation.name == "native_u")
    assert operation.canonical_name == "u"
    assert operation.fixed_parameters == [pi / 2, None, 0.0]
    assert target.supports_operation("u", 1, 3, parameters=[pi / 2, None, 0.0])
    assert not target.supports_operation("u", 1, 3, parameters=[None, None, 0.0])


@pytest.mark.filterwarnings("error:Cannot represent.*:UserWarning")
def test_target_warning_as_error() -> None:
    """A native conversion warning respects the caller's warning filters."""
    source = Target(num_qubits=1)
    source.add_instruction(RZGate(Parameter("angle")), angle_bounds=[(-1.0, 1.0)])
    with pytest.raises(UserWarning, match="parameter constraints"):
        CompilerTarget.from_qiskit(source)


def test_target_selection() -> None:
    """Selection accepts iterables and reports invalid sources."""
    source = Target(num_qubits=1)
    source.add_instruction(XGate())
    converted = CompilerTarget.from_qiskit(source, operation_names=iter(["x", "x"]), name="native")
    source.add_instruction(RZGate(Parameter("angle")))
    assert converted.name == "native"
    assert {operation.name for operation in converted.operations} == {"x", "gphase"}
    with pytest.raises(ValueError, match="no representable"):
        CompilerTarget.from_qiskit(source, operation_names=[])
    with pytest.raises(TypeError, match="Expected a Qiskit Target or BackendV2"):
        CompilerTarget.from_qiskit(cast("Target", object()))


@pytest.mark.parametrize("bounds", [None, [None] * 3, [(-float("inf"), float("inf"))] * 3])
def test_unrestricted_parameter_slots(bounds: list[tuple[float, float] | None] | None) -> None:
    """Target symbols are wildcards, not bindings shared between slots."""
    theta = Parameter("theta")
    source = Target(num_qubits=1)
    source.add_instruction(UGate(theta / 2, theta, theta), angle_bounds=bounds)
    assert source.instruction_supported("u", (0,), parameters=[0.1, 0.2, 0.3])
    converted = CompilerTarget.from_qiskit(source, operation_names=["u"])
    assert converted.supports_operation("u", 1, 3)
    with pytest.raises(ValueError, match=r"does not expose.*rz"):
        CompilerTarget.from_qiskit(source, operation_names=["rz"])


def test_restricted_operation_set() -> None:
    """An explicit subset can omit an unrepresentable operation."""
    source = Target(num_qubits=1)
    source.add_instruction(XGate())
    source.add_instruction(RZGate(Parameter("angle")), angle_bounds=[(-1.0, 1.0)])
    converted = CompilerTarget.from_qiskit(source, operation_names=["x"])
    assert {operation.name for operation in converted.operations} == {"x", "gphase"}

    with pytest.warns(UserWarning, match="parameter constraints") as warnings:
        converted = CompilerTarget.from_qiskit(source)
    assert {operation.name for operation in converted.operations} == {"x", "gphase"}
    assert warnings[0].filename == __file__


def test_angle_bounds_and_open_controls() -> None:
    """Instruction metadata also constrains the accepted gate semantics."""
    source = Target(num_qubits=2)
    source.add_instruction(CXGate(ctrl_state=0), name="cx")
    with pytest.raises(ValueError, match="open controls"):
        CompilerTarget.from_qiskit(source, operation_names=["cx"])
    source = Target(num_qubits=1)
    source.add_instruction(RZGate(Parameter("theta")), angle_bounds=[(-1.0, 1.0)])
    with pytest.raises(ValueError, match="parameter constraints"):
        CompilerTarget.from_qiskit(source, operation_names=["rz"])


def test_custom_names_and_operations() -> None:
    """Names do not override gate identity; custom gates remain unsupported."""
    source = Target(num_qubits=1)
    source.add_instruction(XGate(), name="native_x")
    source.add_instruction(Gate("x", 1, []))
    source.add_instruction(RZGate(Parameter("theta")))
    source.add_instruction(GlobalPhaseGate(0.5))
    with pytest.warns(UserWarning, match="custom"):
        converted = CompilerTarget.from_qiskit(source)
    assert {operation.name for operation in converted.operations} == {"native_x", "rz", "gphase"}
    assert converted.supports_operation("x", 1, 0)
    source.add_instruction(Measure(), name="native_measure")
    source.add_instruction(Reset(), name="native_reset")
    for name in ("x", "native_measure", "native_reset"):
        with pytest.raises(ValueError, match="custom"):
            CompilerTarget.from_qiskit(source, operation_names=[name])
    with pytest.raises(ValueError, match="no native gate applicability"):
        CompilerTarget.from_qiskit(source, operation_names=["global_phase"])


def test_environment_result_types() -> None:
    """Factory and reconstructed environments preserve their output types."""
    source = GenericBackendV2(1, basis_gates=["u"], seed=1).target
    circuit = QuantumCircuit(1)
    circuit.x(0)
    qiskit = TargetEnvironment.from_qiskit(source, strict=True)
    reconstructed = TargetEnvironment(qiskit.target, qiskit.payload_specification)
    assert_type(compile_program(circuit, target=reconstructed), QuantumCircuit)
    assert_type(compile_program([circuit], target=reconstructed), list[QuantumCircuit])
    assert_type(compile_program(circuit, target=qiskit, output=OutputFormat.QC), QCProgram)

    payload = PayloadSpecification.from_program_format(ProgramFormat.QASM3)
    device = TargetEnvironment(qiskit.target, payload)
    assert isinstance(compile_program(circuit, target=device), CompiledProgram)
    assert all(isinstance(result, CompiledProgram) for result in compile_program([circuit], target=device))
    qpy_device = TargetEnvironment(qiskit.target, PayloadSpecification.from_program_format(ProgramFormat.QPY))
    with pytest.raises(ValueError, match="include_output_layout=False"):
        compile_program([circuit], target=qpy_device, include_output_layout=False)

    gate_set = CompilerTarget.for_gate_set(CompilerTarget.NativeOperations.unrestricted())
    program_environment = TargetEnvironment[CompiledProgram](gate_set, payload)
    program_result = assert_type(
        compile_program(circuit, target=program_environment),
        QuantumCircuit
        | QCProgram
        | QCOProgram
        | JeffProgram
        | OpenQASMProgram
        | QIRProgram
        | IQMJSONProgram
        | CompiledProgram,
    )
    assert isinstance(program_result, QuantumCircuit)

    raw = PayloadSpecification[CompiledProgram](PayloadFormat("qiskit", "2.6"))
    assert_type(raw, PayloadSpecification[QuantumCircuit | CompiledProgram])
    dynamic = TargetEnvironment(qiskit.target, raw)
    result = compile_program(circuit, target=dynamic)
    assert isinstance(result, QuantumCircuit)


@pytest.mark.parametrize("native_num_qubits", [None, 2])
def test_strict_qiskit_environment(native_num_qubits: int | None) -> None:
    """Reject unsupported applicable constraints in either target mode."""
    source = Target(num_qubits=2)
    source.add_instruction(XGate())
    source.add_instruction(CXGate())
    source.add_instruction(RZGate(Parameter("theta")), angle_bounds=[(-1.0, 1.0)])

    with pytest.warns(UserWarning, match=r"parameter constraints.*'rz'"):
        TargetEnvironment.from_qiskit(source, native_num_qubits=native_num_qubits)
    with pytest.raises(ValueError, match=r"parameter constraints.*'rz'"):
        TargetEnvironment.from_qiskit(source, native_num_qubits=native_num_qubits, strict=True)


def test_native_qiskit_environment_filters_gates_by_width() -> None:
    """Build a width-specific basis while retaining Qiskit's control-flow support."""
    source = Target(num_qubits=4)
    source.add_instruction(XGate(), {(3,): None})
    source.add_instruction(SXGate())
    source.add_instruction(RZGate(Parameter("theta")))
    source.add_instruction(Measure())
    source.add_instruction(Gate("wide", 2, []))
    source.add_instruction(Gate("unavailable", 1, []), {})
    source.add_instruction(Barrier(1))
    source.add_instruction(GlobalPhaseGate(0.5))
    source.add_instruction(IfElseOp, name="if_else")

    environment = TargetEnvironment.from_qiskit(source, native_num_qubits=1, strict=True)
    assert not environment.target.has_device_constraints
    assert {operation.name for operation in environment.target.operations} == {"x", "sx", "rz", "measure", "gphase"}
    assert environment.target.supports_operation("x", 1, 0)
    assert environment.payload_specification.format.format_id == "qiskit"
    assert any(
        capability.capability_id == ProgramCapability.FORWARD_BRANCHING
        for capability in environment.payload_specification.capabilities
    )

    circuit = QuantumCircuit(1, 1)
    circuit.x(0)
    circuit.measure(0, 0)
    with circuit.if_test((circuit.clbits[0], True)):
        circuit.x(0)
    circuit.measure(0, 0)
    compiled = compile_program(circuit, target=environment)
    assert compiled.num_qubits == circuit.num_qubits
    assert compiled.layout is None
    assert sample(compiled, shots=1) == {"0": 1}

    with pytest.raises(ValueError, match=r"unsupported operation.*'wide'"):
        TargetEnvironment.from_qiskit(source, native_num_qubits=2, strict=True)
    with pytest.raises(ValueError, match="native_num_qubits must be positive"):
        TargetEnvironment.from_qiskit(source, native_num_qubits=0, strict=True)


@pytest.mark.parametrize("symbolic", [False, True])
def test_compile_named_fixed_rotations(*, symbolic: bool) -> None:
    """Compilation exports executable target names with exact gate phases."""
    source = Target(num_qubits=2)
    source.add_instruction(Measure())
    source.add_instruction(RXGate(pi / 2), name="quarter_turn")
    source.add_instruction(RXGate(pi), name="half_turn")
    source.add_instruction(RZGate(Parameter("angle")))
    source.add_instruction(CXGate())
    target = CompilerTarget.from_qiskit(source)
    circuit = QuantumCircuit(2)
    circuit.rx(pi, 0)
    circuit.ry(Parameter("theta") if symbolic else 0.3, 1)
    circuit.cx(0, 1)
    program = QCProgram.from_qiskit(circuit).to_qco()
    program.compile_for_target(TargetEnvironment(target, PayloadSpecification(PayloadFormat("openqasm", "3.0"))))
    exported = program.to_qiskit(target=target)
    assert any(item.operation.name == "quarter_turn" for item in exported.data)
    assert all(
        source.instruction_supported(
            item.operation.name,
            tuple(exported.find_bit(qubit).index for qubit in item.qubits),
            parameters=item.operation.params,
        )
        for item in exported.data
    )
    if symbolic:
        exported = exported.assign_parameters({"theta": 0.7})
        circuit = circuit.assign_parameters({"theta": 0.7})
    assert np.allclose(Operator(exported).data, Operator(circuit).data)
    restored = QCProgram.from_qiskit(exported).to_qiskit()
    assert np.allclose(Operator(restored).data, Operator(circuit).data)


@pytest.mark.parametrize("qpy_roundtrip", [False, True])
def test_export_fixed_rotations_by_parameters_and_sites(*, qpy_roundtrip: bool) -> None:
    """Select aliases by values and placement, including colliding gate names."""
    source = Target(num_qubits=2)
    source.add_instruction(RXGate(pi / 2), {(0,): None}, name="a_quarter")
    source.add_instruction(RXGate(pi), {(0,): None}, name="b_half")
    source.add_instruction(RXGate(Parameter("angle")), {(0,): None}, name="z_variable")
    source.add_instruction(RXGate(-pi / 2), {(1,): None}, name="ry")
    source.add_instruction(CXGate())
    target = CompilerTarget.from_qiskit(source)
    circuit = QuantumCircuit(2)
    circuit.rx(pi / 2, 0)
    circuit.rx(pi, 0)
    circuit.rx(Parameter("theta"), 0)
    circuit.rx(-pi / 2, 1)
    program = QCProgram.from_mlir_str("""module {
  func.func @main(%theta: f64 {mqt.input_name = "theta"}) attributes {mqt.entry_point} {
    %quarter = arith.constant 1.5707963267948966 : f64
    %negative = arith.constant -1.5707963267948966 : f64
    %half = arith.constant 3.141592653589793 : f64
    %a = qc.static 0 : !qc.qubit
    %b = qc.static 1 : !qc.qubit
    qc.rx(%quarter) %a : !qc.qubit
    qc.rx(%half) %a : !qc.qubit
    qc.rx(%theta) %a : !qc.qubit
    qc.rx(%negative) %b : !qc.qubit
    return
  }
}
""")
    exported = program.to_qiskit(target=target)
    if qpy_roundtrip:
        buffer = BytesIO()
        qpy.dump(exported, buffer, version=17)
        buffer.seek(0)
        exported = qpy.load(buffer)[0]
    assert [item.operation.name for item in exported.data] == ["a_quarter", "b_half", "z_variable", "ry"]
    bound = exported.assign_parameters({"theta": 0.3})
    expected = circuit.assign_parameters({"theta": 0.3})
    for actual, original in zip(bound.data, expected.data, strict=True):
        np.testing.assert_allclose(Operator(actual.operation).data, Operator(original.operation).data, atol=1e-12)
    restored = QCProgram.from_qiskit(exported).to_qiskit()
    assert np.allclose(
        Operator(restored.assign_parameters({"theta": 0.3})).data,
        Operator(circuit.assign_parameters({"theta": 0.3})).data,
    )


def test_named_sx_and_x_keep_phase() -> None:
    """SX and X keep their exact matrices instead of becoming RX aliases."""
    source = Target(num_qubits=1)
    source.add_instruction(SXGate(), name="native_sx")
    source.add_instruction(XGate(), name="native_x")
    target = CompilerTarget.from_qiskit(source)
    circuit = QuantumCircuit(1)
    circuit.sx(0)
    circuit.x(0)
    program = QCProgram.from_openqasm_str('OPENQASM 3.0; include "stdgates.inc"; sx $0; x $0;')
    exported = program.to_qiskit(target=target)
    assert [item.operation.name for item in exported.data] == ["native_sx", "native_x"]
    assert np.allclose(Operator(exported).data, Operator(circuit).data)


@pytest.mark.parametrize("qco", [False, True])
@pytest.mark.parametrize("symbolic", [False, True])
def test_export_standard_aliases_on_ordered_sites(*, qco: bool, symbolic: bool) -> None:
    """Keep legacy spellings as native Qiskit gates on their applicable sites."""
    theta = Parameter("theta")
    source = Target(num_qubits=2)
    source.add_instruction(U1Gate(theta), {(1,): None})
    source.add_instruction(CXGate(), {(0, 1): None})
    target = CompilerTarget.from_qiskit(source)
    circuit = QuantumCircuit(2)
    circuit.p(theta if symbolic else 0.3, 1)
    argument = '%theta: f64 {mqt.input_name = "theta"}' if symbolic else ""
    definition = "" if symbolic else "%theta = arith.constant 0.3 : f64"
    program = QCProgram.from_mlir_str(f"""module {{
  func.func @main({argument}) attributes {{mqt.entry_point}} {{
    {definition}
    %b = qc.static 1 : !qc.qubit
    qc.p(%theta) %b : !qc.qubit
    return
  }}
}}
""")
    exported = (program.to_qco() if qco else program).to_qiskit(target=target)
    assert exported.count_ops() == {"u1": 1}
    assert exported.data[0].operation.base_class is U1Gate
    assert all(
        source.instruction_supported(
            operation_name=item.operation.name,
            qargs=tuple(exported.find_bit(qubit).index for qubit in item.qubits),
            parameters=item.operation.params,
        )
        for item in exported.data
    )
    if symbolic:
        exported = exported.assign_parameters({"theta": 0.3})
        circuit = circuit.assign_parameters({theta: 0.3})
    assert Operator(exported).equiv(Operator(circuit))
    restored = QCProgram.from_qiskit(exported).to_qiskit()
    assert Operator(restored).equiv(Operator(circuit))

    reverse = QCProgram.from_openqasm_str('OPENQASM 3.0; include "stdgates.inc"; cx $1, $0;')
    with pytest.raises(RuntimeError, match="target operation cannot be emitted as native Qiskit"):
        reverse.to_qiskit(target=target)


@pytest.mark.parametrize(
    ("theta", "beta", "sites"),
    [(-np.pi / 2, 0.0, (1, 0)), (0.2, 0.0, (1, 0)), (-np.pi / 2, 0.2, (1, 0)), (-np.pi / 2, 0.0, (0, 1))],
)
def test_export_sqrt_iswap_native_signature(theta: float, beta: float, sites: tuple[int, int]) -> None:
    """The fixed exchange alias retains its parameters and ordered placement."""
    target = CompilerTarget(
        2,
        connectivity=CompilerTarget.Connectivity([(0, 1)]),
        native_operations=CompilerTarget.NativeOperations([
            CompilerTarget.OperationCapability("sqrt_iswap", 2, 0, site_tuples=[CompilerTarget.SiteTuple([1, 0])])
        ]),
    )
    circuit = QuantumCircuit(2)
    circuit.append(library.XXPlusYYGate(theta, beta), sites)
    program = QCProgram.from_mlir_str(f"""module {{
  func.func @main() attributes {{mqt.entry_point}} {{
    %theta = arith.constant {theta} : f64
    %beta = arith.constant {beta} : f64
    %a = qc.static {sites[0]} : !qc.qubit
    %b = qc.static {sites[1]} : !qc.qubit
    qc.xx_plus_yy(%theta, %beta) %a, %b : !qc.qubit, !qc.qubit
    return
  }}
}}
""")
    if (theta, beta, sites) != (-np.pi / 2, 0.0, (1, 0)):
        with pytest.raises(RuntimeError, match="target operation cannot be emitted as native Qiskit"):
            program.to_qiskit(target=target)
        return
    exported = program.to_qiskit(target=target)
    assert exported.count_ops() == {"sqrt_iswap": 1}
    assert exported.data[0].operation.params == []
    assert Operator(exported).equiv(Operator(circuit))


def test_export_aliases_inside_control_flow() -> None:
    """Select legacy gates using physical sites inside nested blocks."""
    source = Target(num_qubits=2)
    source.add_instruction(CXGate())
    source.add_instruction(U1Gate(Parameter("theta")), {(1,): None})
    source.add_instruction(Measure())
    source.add_instruction(Reset())
    program = QCProgram.from_openqasm_str("""OPENQASM 3.0;
include "stdgates.inc";
bit c = measure $1;
if (c) { reset $1; p(0.3) $1; }
""")
    exported = program.to_qiskit(target=CompilerTarget.from_qiskit(source))
    assert exported.count_ops() == {"measure": 1, "if_else": 1}
    block = exported.data[-1].operation.blocks[0]
    assert block.count_ops() == {"reset": 1, "u1": 1}
    assert block.data[-1].operation.base_class is U1Gate


@pytest.mark.parametrize(
    "basis",
    [
        ["sx", "x", "rz", "cx"],
        ["sx", "x", "rz", "ecr"],
        ["rx", "rz", "cz"],
        ["u", "cx"],
        ["r", "rxx"],
        ["u1", "u2", "u3", "cx"],
    ],
)
def test_backend_bases_compile(basis: list[str]) -> None:
    """Keep usable backend bases despite extra provider-specific operations."""
    backend = GenericBackendV2(2, basis_gates=basis, seed=1)
    backend.target.add_instruction(Gate("provider_gate", 2, []))
    with pytest.warns(UserWarning, match="provider_gate"):
        target = CompilerTarget.from_qiskit(backend)
    circuit = QuantumCircuit(2)
    circuit.h(0)
    circuit.cx(0, 1)
    circuit.ry(0.3, 1)
    program = QCProgram.from_qiskit(circuit).to_qco()
    program.compile_for_target(TargetEnvironment(target, PayloadSpecification(PayloadFormat("openqasm", "3.0"))))
    restored = program.to_qiskit(target=target)
    assert restored.data
    if "u3" in basis:
        assert any(item.operation.base_class is U3Gate for item in restored.data)
    assert all(
        backend.target.instruction_supported(
            operation_name=item.operation.name,
            qargs=tuple(restored.find_bit(qubit).index for qubit in item.qubits),
            parameters=item.operation.params,
        )
        for item in restored.data
    )


@pytest.mark.parametrize("gate", [CPhaseGate(Parameter("a")), CCXGate(), CUGate(*[Parameter("a")] * 4)])
def test_default_controlled_gate_discovery_preserves_routing(gate: Gate) -> None:
    """Circuit import support must not create unusable native routing edges."""
    source = Target(num_qubits=3)
    source.add_instruction(Measure())
    theta = Parameter("theta")
    source.add_instruction(UGate(theta, theta, theta))
    source.add_instruction(CXGate(), {(0, 1): None, (1, 2): None})
    source.add_instruction(gate, {(0, 2) if gate.num_qubits == 2 else (0, 1, 2): None})
    with pytest.warns(UserWarning, match=f"unsupported operation for '{gate.name}'"):
        target = CompilerTarget.from_qiskit(source)
    assert target.couplings == [(0, 1), (1, 2)]
    assert gate.name not in {operation.name for operation in target.operations}
    if isinstance(gate, (CPhaseGate, CUGate)):
        selected = CompilerTarget.from_qiskit(source, operation_names=list(source.operation_names))
        assert selected.supports_operation(gate.name, 2, len(gate.params), [0, 2])
        assert gate.name in {op.name for op in CompilerTarget.NativeOperations.from_qiskit(source).operations}
    else:
        with pytest.raises(ValueError, match=f"unsupported operation for '{gate.name}'"):
            CompilerTarget.from_qiskit(source, operation_names=[gate.name])
    program = QCProgram.from_openqasm_str('OPENQASM 3.0; include "stdgates.inc"; qubit[3] q; cz q[0], q[1];').to_qco()
    program.compile_for_target(TargetEnvironment(target, PayloadSpecification(PayloadFormat("openqasm", "3.0"))))
    assert program.to_qiskit(target=target).count_ops()["cx"] == 1


def test_unknown_width_and_disconnected_topology() -> None:
    """Missing connectivity must not turn into an all-to-all device."""
    with pytest.raises(ValueError, match="positive qubit count"):
        CompilerTarget.from_qiskit(Target(num_qubits=None))
    source = Target(num_qubits=2)
    source.add_instruction(XGate())
    source.add_instruction(CXGate(), {})
    with pytest.raises(ValueError, match="connected"):
        CompilerTarget.from_qiskit(source)

    for placements in ({(1, 2): None}, None):
        source = Target(num_qubits=3)
        source.add_instruction(CXGate(), {(0, 1): None})
        source.add_instruction(Gate("custom_bridge", 2, []), placements)
        with pytest.warns(UserWarning, match="custom_bridge"), pytest.raises(ValueError, match="connected"):
            CompilerTarget.from_qiskit(source)
        with pytest.raises(ValueError, match="connected"):
            CompilerTarget.from_qiskit(source, operation_names=["cx"])


@pytest.mark.parametrize("name", ["gpi", "gpi2"])
@pytest.mark.parametrize("symbolic", [False, True])
def test_native_r_capabilities(name: str, *, symbolic: bool) -> None:
    """Native names project fixed-angle R gates without changing circuit phase."""
    phi = Parameter("phi") if symbolic else 0.13
    definition = QuantumCircuit(1)
    definition.r(pi if name == "gpi" else pi / 2, phi, 0)
    if name == "gpi":
        definition.global_phase = pi / 2
    gate = Gate(name, 1, [phi])
    gate.definition = definition
    source = Target(num_qubits=2)
    source.add_instruction(Measure())
    source.add_instruction(gate)
    unrestricted = UGate(*map(Parameter, ("theta", "lambda", "beta")))
    source.add_instruction(unrestricted)
    source.add_instruction(CXGate())
    converted = CompilerTarget.from_qiskit(source)
    operation = next(operation for operation in converted.operations if operation.name == name)
    assert operation.canonical_name == "r"
    assert operation.num_parameters == 2
    assert operation.fixed_parameters == [pi if name == "gpi" else pi / 2, None if symbolic else phi]
    circuit = QuantumCircuit(2, global_phase=0.29)
    circuit.append(gate, [0])
    imported = QCProgram.from_qiskit(circuit).to_qco()
    imported.compile_for_target(TargetEnvironment(converted, PayloadSpecification(PayloadFormat("openqasm", "3.0"))))
    assert "qco.r(" in imported.ir
    exported = imported.to_qiskit(target=converted)
    for _ in range(2):
        assert exported.data[0].operation.name == name
        assert exported.data[0].operation.params == [phi]
        assert source.instruction_supported(name, (0,), parameters=exported.data[0].operation.params)
        rebound = Target(num_qubits=2)
        rebound.add_instruction(Measure())
        rebound.add_instruction(exported.data[0].operation)
        rebound.add_instruction(unrestricted)
        rebound.add_instruction(CXGate())
        target = CompilerTarget.from_qiskit(rebound)
        unmapped = QuantumCircuit(2)
        unmapped.compose(exported, inplace=True)
        program = QCProgram.from_qiskit(unmapped).to_qco()
        environment = TargetEnvironment(target, PayloadSpecification(PayloadFormat("openqasm", "3.0")))
        program.compile_for_target(environment)
        exported = program.to_qiskit(target=target)
        actual = exported.assign_parameters({phi: 0.37}) if symbolic else exported
        expected = circuit.assign_parameters({phi: 0.37}) if symbolic else circuit
        assert np.allclose(Operator(actual).data, Operator(expected).data)
    gate.definition.global_phase += 1e-12
    with pytest.raises(ValueError, match="custom"):
        CompilerTarget.from_qiskit(source, operation_names=[name])


@pytest.mark.parametrize("runtime", [False, True])
def test_gpi_target_preserves_phase(*, runtime: bool) -> None:
    """Fixed pulses synthesize gates and retain the native GPI phase convention."""
    phi = Parameter("phi")
    source = Target(num_qubits=1)
    source.add_instruction(Measure())
    for name, theta in (("gpi", pi), ("gpi2", pi / 2)):
        gate = Gate(name, 1, [phi])
        gate.definition = QuantumCircuit(1, global_phase=pi / 2 if name == "gpi" else 0)
        gate.definition.r(theta, phi, 0)
        source.add_instruction(gate)
    target = CompilerTarget.from_qiskit(source)
    assert target.synthesis_basis is not None
    assert target.synthesis_basis.single_qubit == CompilerTarget.SingleQubitBasis.GPI
    theta = Parameter("theta") if runtime else 0.37
    circuit = QuantumCircuit(1, global_phase=0.29)
    circuit.u(theta, -0.41, 0.73, 0)
    circuit.rz(theta, 0)
    program = QCProgram.from_qiskit(circuit).to_qco()
    program.compile_for_target(TargetEnvironment(target, PayloadSpecification(PayloadFormat("openqasm", "3.0"))))
    assert program.is_valid
    result = program.to_qiskit(target=target)
    assert set(result.count_ops()) <= {"gpi", "gpi2"}
    if runtime:
        assert result.num_parameters == 1
        result = result.assign_parameters({theta: -0.63})
        circuit = circuit.assign_parameters({theta: -0.63})
    assert np.allclose(Operator(result).data, Operator(circuit).data)


@pytest.mark.parametrize("name", ["gpi", "gpi2"])
def test_native_r_names_require_exact_definitions(name: str) -> None:
    """Reserved native names cannot relabel another gate or change its arity."""
    phi = Parameter("phi")
    source = Target(num_qubits=1)
    source.add_instruction(RGate(pi if name == "gpi" else pi / 2, phi), name=name)
    with pytest.raises(ValueError, match="custom"):
        CompilerTarget.from_qiskit(source, operation_names=[name])

    definition = QuantumCircuit(1, global_phase=pi / 2 if name == "gpi" else 0)
    definition.r(pi if name == "gpi" else pi / 2, phi, 0)
    gate = Gate(name, 1, [phi])
    gate.definition = definition
    source = Target(num_qubits=1)
    source.add_instruction(gate, name="renamed")
    with pytest.raises(ValueError, match="custom"):
        CompilerTarget.from_qiskit(source, operation_names=["renamed"])

    opaque = Target(num_qubits=1)
    opaque.add_instruction(Gate(name, 1, [0.25]))
    opaque.add_instruction(library.XGate())
    with pytest.warns(UserWarning, match="custom"):
        converted = CompilerTarget.from_qiskit(opaque)
    assert {operation.name for operation in converted.operations} == {"x", "gphase"}
    with pytest.raises(ValueError, match="custom"):
        CompilerTarget.from_qiskit(opaque, operation_names=[name])


@pytest.mark.parametrize("angle", [0.3, Parameter("theta")])
def test_native_r_export_rejects_incompatible_target(angle: float | Parameter) -> None:
    """Direct target construction must not bypass native alias semantics."""
    target = CompilerTarget(
        1,
        connectivity=CompilerTarget.Connectivity.all_to_all(),
        native_operations=CompilerTarget.NativeOperations([
            CompilerTarget.OperationCapability("measure", 1, 0),
            CompilerTarget.OperationCapability("gpi", 1, 2, canonical_name="r"),
        ]),
    )
    circuit = QuantumCircuit(1)
    circuit.r(angle, 0.2, 0)
    program = QCProgram.from_qiskit(circuit).to_qco()
    program.compile_for_target(TargetEnvironment(target, PayloadSpecification(PayloadFormat("openqasm", "3.0"))))
    with pytest.raises(RuntimeError, match="requires its fixed parameters"):
        program.to_qiskit(target=target)


@pytest.mark.parametrize(
    ("gate", "name"),
    [
        (CYGate(), "controlled_y"),
        (CRZGate(Parameter("a")), "native_crz"),
        (CU1Gate(Parameter("a")), "cu1"),
        (CU3Gate(*map(Parameter, ("a", "b", "c"))), "native_cu3"),
    ],
)
def test_native_controlled_gate_preserves_name_and_phase(gate: Gate, name: str) -> None:
    """Keep a supported two-qubit capability on its ordered sites."""
    source = Target(num_qubits=2)
    source.add_instruction(Measure())
    source.add_instruction(UGate(*map(Parameter, ("theta", "phi", "lambda"))))
    source.add_instruction(gate, {(0, 1): None}, name=name)
    target = CompilerTarget.from_qiskit(source, operation_names=list(source.operation_names))
    basis = target.synthesis_basis
    assert basis is not None
    if isinstance(gate, CU1Gate):
        assert basis.entangler is not None
        assert basis.entangler.gate == CompilerTarget.GateKind.CP
        operands = [1, 0]
    else:
        assert basis.entangler is None
        operands = [0, 1]
    circuit = QuantumCircuit(2)
    circuit.append(gate, operands)
    exported = compile_program(circuit, target=target)
    assert [item.operation.name for item in exported.data] == [name]
    assert [exported.find_bit(bit).index for bit in exported.data[0].qubits] == [0, 1]
    values = [0.37, -0.21, 0.63][: len(circuit.parameters)]
    bound = exported.assign_parameters(values)
    expected = circuit.assign_parameters(values)
    restored = QCProgram.from_qiskit(bound).to_qiskit()
    assert np.allclose(Operator(bound).data, Operator(expected).data)
    assert np.allclose(Operator(restored).data, Operator(expected).data)


@pytest.mark.parametrize(
    ("entangler", "with_cz"),
    [(RXXGate, False), (RYYGate, False), (RZXGate, False), (RZZGate, False), (RZZGate, True)],
)
def test_fractional_pauli_synthesis(entangler: type[RXXGate | RYYGate | RZXGate | RZZGate], *, with_cz: bool) -> None:
    """Numeric rotations fold into the native interval; runtime values use fixed gates."""
    source = Target(num_qubits=2)
    source.add_instruction(RXGate(Parameter("rx")))
    source.add_instruction(RZGate(Parameter("rz")))
    source.add_instruction(SXGate())
    if with_cz:
        source.add_instruction(CZGate())
    source.add_instruction(entangler(Parameter("fraction")), angle_bounds=[(0, pi / 2)])
    target = CompilerTarget.from_qiskit(source, operation_names=list(source.operation_names))
    operation = next(op for op in target.operations if op.name == entangler(0).name)
    assert operation.parameter_bounds == [(0, pi / 2)]
    assert target.synthesis_basis is not None
    assert target.synthesis_basis.entangler is not None
    assert target.synthesis_basis.single_qubit == CompilerTarget.SingleQubitBasis.ZXZ
    assert target.synthesis_basis.entangler.angles == CompilerTarget.AngleSupport.ZERO_TO_HALF_PI
    environment = TargetEnvironment(target, PayloadSpecification(PayloadFormat("openqasm", "3.0")))
    theta = Parameter("theta")
    # Exercise Qiskit's interval endpoints once. Each target must accept
    # a folded rotation and a symbolic circuit with phase-sensitive gates.
    rotations = [("rzz", -0.37), ("rxx", -0.37), ("rzz", theta)]
    if entangler is RZZGate and not with_cz:
        rotations.extend(("rzz", angle) for angle in [0.0, pi / 2, pi, -pi / 2, 100.0])
    for gate, angle in rotations:
        circuit = QuantumCircuit(2)
        getattr(circuit, gate)(angle, 0, 1)
        if angle is theta:
            circuit.rxx(theta / 3, 0, 1)
            circuit.cp(theta / 2, 0, 1)
        program = QCProgram.from_qiskit(circuit).to_qco()
        program.synthesize_for_target(environment)
        exported = program.to_qiskit(target=target)
        assert all(
            source.instruction_supported(item.operation.name, parameters=item.operation.params)
            for item in exported.data
        )
        if angle is theta:
            for value in (-8.2, 0.37):
                assert np.allclose(
                    Operator(exported.assign_parameters({theta: value})).data,
                    Operator(circuit.assign_parameters({theta: value})).data,
                )
        else:
            if np.isclose(angle, -0.37):
                assert exported.count_ops().get(operation.name) == 1
            assert np.allclose(Operator(exported).data, Operator(circuit).data)


def test_parameter_bound_contract() -> None:
    """Bounds constrain values and cannot be inferred by joining fixed endpoints."""
    capability = CompilerTarget.OperationCapability
    operation = capability("rzz", 2, 1, parameter_bounds=[(0, pi / 2)])
    target = CompilerTarget(
        2,
        connectivity=CompilerTarget.Connectivity.all_to_all(),
        native_operations=CompilerTarget.NativeOperations([operation]),
    )
    for angle, supported in ((0, True), (pi / 2, True), (-0.1, False), (pi, False), (None, False)):
        assert target.supports_operation("rzz", 2, 1, parameters=[angle]) is supported
    for bounds in ([(1, 0)], [(float("nan"), 1)], [(0, 1), None]):
        with pytest.raises(ValueError, match="parameter bounds"):
            capability("rzz", 2, 1, parameter_bounds=bounds)
    with pytest.raises(ValueError, match="outside its bounds"):
        capability("rzz", 2, 1, fixed_parameters=[pi], parameter_bounds=[(0, pi / 2)])
    target = CompilerTarget(
        2,
        connectivity=CompilerTarget.Connectivity.all_to_all(),
        native_operations=CompilerTarget.NativeOperations([
            capability("rx", 1, 1),
            capability("rz", 1, 1),
            capability("rzz", 2, 1, fixed_parameters=[0]),
            capability("rzz", 2, 1, fixed_parameters=[pi / 2]),
        ]),
    )
    assert target.synthesis_basis is not None
    assert target.synthesis_basis.entangler is not None
    assert not target.synthesis_basis.entangler.parameterized


@pytest.mark.parametrize("symbolic", [False, True])
def test_iqm_pauli_gate_counts(*, symbolic: bool) -> None:
    """The analytical CZ construction applies to both numeric and runtime angles."""
    source = Target(num_qubits=2)
    source.add_instruction(RGate(Parameter("theta"), Parameter("phi")))
    source.add_instruction(CZGate())
    target = CompilerTarget.from_qiskit(source)
    theta = Parameter("rotation")
    for gate in ("rxx", "ryy", "rzz", "rzx", "cp"):
        circuit = QuantumCircuit(2)
        getattr(circuit, gate)(theta if symbolic else 0.37, 0, 1)
        program = QCProgram.from_qiskit(circuit).to_qco()
        program.synthesize_for_target(TargetEnvironment(target, PayloadSpecification(PayloadFormat("openqasm", "3.0"))))
        exported = program.to_qiskit(target=target)
        assert exported.count_ops()["cz"] == 2
        if gate in {"rxx", "ryy", "rzz"}:
            assert exported.count_ops()["r"] <= 3
        if symbolic:
            exported = exported.assign_parameters({theta: -8.2})
            circuit = circuit.assign_parameters({theta: -8.2})
        assert np.allclose(Operator(exported).data, Operator(circuit).data)


@pytest.mark.parametrize("symbolic", [False, True])
def test_iqm_z_frames_across_cz(*, symbolic: bool) -> None:
    """Frame propagation preserves phase and produces bindable Qiskit expressions."""
    source = Target(num_qubits=6)
    source.add_instruction(RGate(Parameter("theta"), Parameter("phi")))
    source.add_instruction(CZGate())
    target = CompilerTarget.from_qiskit(source)
    circuit = efficient_su2(6, reps=3, entanglement="circular")
    values = dict(
        zip(circuit.parameters, np.random.default_rng(42).uniform(-10, 10, circuit.num_parameters), strict=True)
    )
    if not symbolic:
        circuit = circuit.assign_parameters(values)
    program = QCProgram.from_qiskit(circuit).to_qco()
    program.synthesize_for_target(TargetEnvironment(target, PayloadSpecification(PayloadFormat("openqasm", "3.0"))))
    exported = program.to_qiskit(target=target)
    assert exported.count_ops()["cz"] == 18
    assert exported.count_ops()["r"] <= (66 if symbolic else 48)
    if symbolic:
        circuit = circuit.assign_parameters(values)
        exported = exported.assign_parameters(values)
    assert np.allclose(Operator(exported).data, Operator(circuit).data)


def test_iqm_symbolic_frame_absorption() -> None:
    """Absorb Z rotations without redundant symbolic phase or angle wrapping."""
    source = Target(num_qubits=2)
    source.add_instruction(RGate(Parameter("theta"), Parameter("phi")))
    source.add_instruction(CZGate())
    target = CompilerTarget.from_qiskit(source)
    a, b, theta, phi = [Parameter(name) for name in ("a", "b", "theta", "phi")]
    circuit = QuantumCircuit(2)
    circuit.rz(a, 0)
    circuit.r(theta, phi, 0)
    circuit.rz(b, 0)
    circuit.rz(a, 1)
    program = QCProgram.from_qiskit(circuit).to_qco()
    program.synthesize_for_target(TargetEnvironment(target, PayloadSpecification(PayloadFormat("openqasm", "3.0"))))
    exported = program.to_qiskit(target=target)
    assert exported.count_ops() == {"r": 4}
    assert exported.global_phase == 0
    for values in [(0.0, 0.0, 0.0, 0.0), (0.4, -0.2, 0.37, 1.3), (1e300, -1e300, 1e300, -1e300)]:
        bindings = dict(zip((a, b, theta, phi), values, strict=True))
        assert np.allclose(
            Operator(exported.assign_parameters(bindings)).data,
            Operator(circuit.assign_parameters(bindings)).data,
        )


@pytest.mark.parametrize("width", [None, 3])
def test_native_import_preserves_bounds_without_placement(width: int | None) -> None:
    """Native import can ignore disconnected topology and unspecified width."""
    source = Target(num_qubits=width)
    source.add_instruction(RXGate(Parameter("rx")))
    source.add_instruction(RZGate(Parameter("rz")))
    source.add_instruction(
        RZZGate(Parameter("rzz")), {(0, 1): None} if bool(width) else None, angle_bounds=[(0, pi / 2)]
    )
    target = CompilerTarget(
        2,
        connectivity=CompilerTarget.Connectivity.all_to_all(),
        native_operations=CompilerTarget.NativeOperations.from_qiskit(source),
    )
    assert target.num_sites == 2
    assert target.connectivity_kind == CompilerTarget.ConnectivityKind.ALL_TO_ALL
    assert all(not op.site_tuples for op in target.operations)
    assert next(op for op in target.operations if op.name == "rzz").parameter_bounds == [(0, pi / 2)]


@pytest.mark.parametrize("native_rz", [False, True])
def test_z_frames_stop_at_control_flow_and_barriers(*, native_rz: bool) -> None:
    """A pending Z frame must dominate each branch and stay before barriers."""
    source = Target(num_qubits=2)
    source.add_instruction(CZGate())
    source.add_instruction(Measure())
    if native_rz:
        source.add_instruction(RZGate(Parameter("rz")))
        source.add_instruction(SXGate())
    else:
        source.add_instruction(RGate(Parameter("theta"), Parameter("phi")))
    target = CompilerTarget.from_qiskit(source)
    theta = Parameter("angle")
    circuit = QuantumCircuit(2, 1)
    circuit.sx(0)
    circuit.measure(0, 0)
    circuit.rz(theta, 0)
    circuit.cz(0, 1)
    circuit.barrier(0)
    with circuit.if_test((circuit.clbits[0], True)) as otherwise:
        circuit.ry(theta / 2, 0)
    with otherwise:
        circuit.rx(theta / 3, 0)
    circuit.rz(-theta, 0)
    circuit.cz(0, 1)
    program = QCProgram.from_qiskit(circuit).to_qco()
    program.synthesize_for_target(
        TargetEnvironment(
            target,
            PayloadSpecification(
                PayloadFormat("openqasm", "3.0"), capabilities=[ProgramCapability(ProgramCapability.FORWARD_BRANCHING)]
            ),
        )
    )
    exported = program.to_qiskit(target=target)
    assert exported.count_ops().get("if_else") == 1

    def branch_unitary(circuit: QuantumCircuit, branch: int) -> Operator:
        result = QuantumCircuit(2, global_phase=circuit.global_phase)
        for item in circuit.data:
            qubits = [circuit.find_bit(qubit).index for qubit in item.qubits]
            if isinstance(item.operation, IfElseOp):
                result.compose(item.operation.blocks[branch], qubits=qubits, inplace=True)
            elif item.operation.name not in {"barrier", "measure"}:
                result.append(item.operation, qubits)
        return Operator(result)

    for value in (-8.2, 0.37, 100.0):
        for branch in (0, 1):
            assert np.allclose(
                branch_unitary(circuit.assign_parameters({theta: value}), branch).data,
                branch_unitary(exported.assign_parameters({theta: value}), branch).data,
            )


@pytest.mark.parametrize("entangler", [CZGate(), RZZGate(Parameter("zz"))])
def test_pauli_synthesis_uses_weyl_approximation(entangler: Gate) -> None:
    """Small nonlocal angles share the matrix planner's fidelity floor."""
    source = Target(num_qubits=2)
    source.add_instruction(RXGate(Parameter("x")))
    source.add_instruction(RZGate(Parameter("z")))
    source.add_instruction(entangler)
    target = CompilerTarget.from_qiskit(source)
    environment = TargetEnvironment(target, PayloadSpecification(PayloadFormat("openqasm", "3.0")))
    for gate in ("cp", "rxx"):
        for angle in (1e-6, -1e-6, 1e-5, pi + 1e-6):
            circuit = QuantumCircuit(2)
            getattr(circuit, gate)(angle, 0, 1)
            program = QCProgram.from_qiskit(circuit).to_qco()
            program.synthesize_for_target(environment)
            exported = program.to_qiskit(target=target)
            expected, actual = Operator(circuit).data, Operator(exported).data
            fidelity = (4 + abs(np.trace(expected.conj().T @ actual)) ** 2) / 20
            assert fidelity >= 1 - 1e-12 - 2e-15
            assert np.max(np.abs(expected - actual)) < 2e-6
            count = exported.count_ops().get(entangler.name, 0)
            if abs(angle) < 2e-6 or (gate == "rxx" and angle > pi):
                assert count == 0
            elif entangler.name == "rzz":
                assert count == 1
            else:
                assert count == 2


def test_native_rz_frames_merge_across_diagonal_entanglers() -> None:
    """Merge independent wire frames without losing small or runtime angles."""
    source = Target(num_qubits=3)
    source.add_instruction(RZGate(Parameter("z")))
    source.add_instruction(SXGate())
    source.add_instruction(CZGate())
    source.add_instruction(RZZGate(Parameter("zz")))
    target = CompilerTarget.from_qiskit(source)
    a, b = Parameter("a"), Parameter("b")
    circuit = QuantumCircuit(3)
    circuit.rz(a, 0)
    circuit.rz(b, 1)
    circuit.cz(0, 1)
    circuit.rz(b, 0)
    circuit.rzz(0.37, 0, 2)
    circuit.rz(-a, 0)
    program = QCProgram.from_qiskit(circuit).to_qco()
    program.synthesize_for_target(TargetEnvironment(target, PayloadSpecification(PayloadFormat("openqasm", "3.0"))))
    exported = program.to_qiskit(target=target)
    assert exported.count_ops() == {"rz": 2, "cz": 1, "rzz": 1}
    for value in (0.3, -8.2, 1e300):
        bindings = {a: value, b: 0.19}
        assert np.allclose(
            Operator(exported.assign_parameters(bindings)).data,
            Operator(circuit.assign_parameters(bindings)).data,
            atol=1e-12,
            rtol=0,
        )


@pytest.mark.parametrize("fractional", [False, True])
def test_z_frame_merging_does_not_add_physical_rotations(*, fractional: bool) -> None:
    """Removing virtual gates must not increase the cost of local synthesis."""
    source = Target(num_qubits=3)
    source.add_instruction(RZGate(Parameter("z")))
    if fractional:
        source.add_instruction(RXGate(Parameter("x")))
        source.add_instruction(RZZGate(Parameter("zz")), angle_bounds=[(0, pi / 2)])
    else:
        source.add_instruction(SXGate())
        source.add_instruction(CZGate())
    target = CompilerTarget.from_qiskit(source)
    circuit = QuantumCircuit(3)
    for layer in range(3):
        for wire in range(3):
            angle = Parameter(f"a{layer}{wire}")
            circuit.ry(angle / 3, wire)
            circuit.rzz(angle, wire, (wire + 1) % 3)
            circuit.rxx(angle / 2, wire, (wire + 1) % 3)
    program = QCProgram.from_qiskit(circuit).to_qco()
    program.synthesize_for_target(TargetEnvironment(target, PayloadSpecification(PayloadFormat("openqasm", "3.0"))))
    exported = program.to_qiskit(target=target)
    assert exported.count_ops().get("rx" if fractional else "sx", 0) <= (36 if fractional else 63)
    bindings = dict.fromkeys(circuit.parameters, 0.37)
    assert np.allclose(
        Operator(exported.assign_parameters(bindings)).data,
        Operator(circuit.assign_parameters(bindings)).data,
        atol=1e-12,
        rtol=0,
    )


@pytest.mark.parametrize(
    ("program_format", "controlled"),
    [
        (ProgramFormat.QASM3, False),
        (ProgramFormat.QASM3, True),
        (ProgramFormat.QIR_BASE_MODULE, False),
        (ProgramFormat.QIR_ADAPTIVE_MODULE, False),
        (ProgramFormat.QIR_ADAPTIVE_MODULE, True),
    ],
)
@pytest.mark.parametrize("two_parameter", [False, True])
def test_sdk_u_preserves_exact_phase(program_format: ProgramFormat, *, controlled: bool, two_parameter: bool) -> None:
    """Native payloads preserve U and U2's exact phase, including under control."""
    circuit = QuantumCircuit(2 if controlled else 1)
    circuit.global_phase = 0.23
    gate = library.U2Gate(-0.42, 0.19) if two_parameter else library.UGate(0.37, -0.42, 0.19)
    if controlled:
        circuit.h(0)
        circuit.append(gate.control(annotated=False), [0, 1])
        circuit.h(0)
    else:
        circuit.append(gate, [0])
    expected = Statevector.from_instruction(circuit).data.tolist()
    circuit.measure_all()
    device = open_ddsim_device(circuit.num_qubits)
    job = submit_program(circuit, target=device, program_format=program_format, num_shots=0)
    assert job.wait()
    assert job.get_dense_statevector() == pytest.approx(expected, rel=0, abs=1e-12)


def test_device_executes_controlled_qir_with_exact_phase() -> None:
    """Keep DDSIM-native controlled gates and their global phase."""
    circuit = QuantumCircuit(5)
    circuit.global_phase = 0.37
    circuit.x(0)
    circuit.x(1)
    circuit.append(library.HGate().control(2, annotated=False), [0, 1, 2])
    circuit.append(library.RXGate(0.23).control(2, annotated=False), [0, 1, 2])
    circuit.append(library.RXXGate(0.31).control(annotated=False), [0, 3, 4])
    circuit.append(library.SwapGate().control(annotated=False), [0, 3, 4])
    circuit.append(library.RCCXGate().control(annotated=False), [0, 1, 2, 3])
    circuit.mcx([0, 1], 4)
    circuit.mcx([0, 1, 4], 2)
    circuit.mcp(0.41, [0, 1], 4)
    expected = Statevector.from_instruction(circuit).data

    job = submit_program(
        circuit,
        target=open_ddsim_device(5),
        program_format=ProgramFormat.QIR_ADAPTIVE_STRING,
        num_shots=0,
    )
    job.wait()

    assert job.get_dense_statevector() == pytest.approx(expected)


def test_compile_program_sequence_qiskit_target_snapshot() -> None:
    """Resolve a target once and retain batch members across Python callbacks."""

    class Circuit(QuantumCircuit):
        pass

    circuits = [QuantumCircuit(1, 1), Circuit(1, 1)]
    circuits[1].x(0)
    for circuit in circuits:
        circuit.measure(0, 0)
    originals = [circuit.copy() for circuit in circuits]
    pending = list(circuits)

    class Backend(GenericBackendV2):
        target_reads = 0

        @property
        @override
        def target(self) -> Target:
            self.target_reads += 1
            pending.clear()
            target = super().target
            assert isinstance(target, Target)
            return target

    backend = Backend(2, basis_gates=["u", "cx"], seed=1)
    backend.target_reads = 0
    assert isinstance(compile_program(circuits[0], target=backend), QuantumCircuit)
    assert backend.target_reads == 1
    backend.target_reads = 0
    pending.extend(circuits)
    inputs: Sequence[QuantumCircuit] = pending
    compiled = compile_program(inputs, target=backend)
    assert isinstance(compiled, list)
    assert all(isinstance(circuit, QuantumCircuit) for circuit in compiled)
    assert backend.target_reads == 1
    assert pending == []
    assert circuits == originals
    assert [sample(circuit, shots=1) for circuit in compiled] == [{"0": 1}, {"1": 1}]
    programs: Sequence[QCProgram] = [QCProgram.from_qiskit(circuit) for circuit in circuits]
    assert_type(compile_program(programs[0], target=backend.target, copy=True), QuantumCircuit)
    assert_type(compile_program(programs, target=backend.target, copy=True), list[QuantumCircuit])
    assert_type(compile_program(programs, target=CompilerTarget.from_qiskit(backend)), list[QCProgram])


@pytest.mark.parametrize("with_environment", [False, True])
def test_gate_set_synthesis_preserves_program_qubits(*, with_environment: bool) -> None:
    """Gate-set compilation keeps source wires, aliases, phase, and idle inputs."""
    target = Target()
    target.add_instruction(RZGate(Parameter("theta")))
    target.add_instruction(RXGate(pi / 2), name="rxpi2")
    target.add_instruction(CXGate())
    gates = CompilerTarget.NativeOperations.from_qiskit(target)
    source = QuantumCircuit(5, global_phase=0.23)
    source.x(3)
    source.h(0)
    source.cx(3, 1)
    source.swap(0, 3)
    sources = [source, QuantumCircuit(2), QuantumCircuit(0, global_phase=0.4)]
    compiler_target = CompilerTarget.for_gate_set(gates)
    assert not compiler_target.has_device_constraints
    assert compiler_target.num_sites == 0
    assert compiler_target.max_site_id is None
    selected_target = (
        TargetEnvironment(compiler_target, PayloadSpecification(PayloadFormat("openqasm", "3.0")))
        if with_environment
        else compiler_target
    )
    results = compile_program(sources, target=selected_target)
    for original, result in zip(sources, results, strict=True):
        assert isinstance(result, QuantumCircuit)
        assert result.layout is None
        assert result.num_qubits == original.num_qubits
        np.testing.assert_allclose(Operator(result).data, Operator(original).data, atol=1e-12)
    assert isinstance(results[0], QuantumCircuit)
    assert "rxpi2" in {item.operation.name for item in results[0].data}
    assert {item.operation.name for item in results[0].data} <= target.operation_names
    repeated = compile_program(results[0], target=compiler_target)
    np.testing.assert_allclose(Operator(repeated).data, Operator(source).data, atol=1e-12)


@pytest.mark.parametrize("staged", [False, True])
def test_gate_set_synthesis_restores_borrowed_ancillas(*, staged: bool) -> None:
    """Default and staged gate-set synthesis restore borrowed input wires."""
    source = QuantumCircuit(7)
    source.h([1, 2, 3, 4])
    source.ry(0.37, 5)
    source.mcx([1, 2, 3, 4], 5)
    source.swap(1, 5)
    target = Target()
    target.add_instruction(UGate(Parameter("theta"), Parameter("phi"), Parameter("lambda")))
    target.add_instruction(CXGate())
    gates = CompilerTarget.NativeOperations.from_qiskit(target)

    compiler_target = CompilerTarget.for_gate_set(gates)
    if staged:
        program = QCProgram.from_qiskit(source).to_qco()
        program.run_pass_pipeline(
            "mqt-target-prepare",
            target_environment=TargetEnvironment(
                compiler_target, PayloadSpecification(PayloadFormat("openqasm", "3.0"))
            ),
        )
        program.run_pass_pipeline("decompose-multi-controlled{use-target=true}")
        program.run_pass_pipeline("mqt-target-finalize")
        result = program.to_qiskit(target=compiler_target)
    else:
        result = compile_program(source, target=compiler_target)

    assert result.layout is None
    assert result.num_qubits == source.num_qubits
    assert any(result.find_bit(qubit).index in {0, 6} for item in result.data for qubit in item.qubits)
    # Compare every logical input with borrowed wires 0 and 6 initialized to zero.
    np.testing.assert_allclose(Operator(result).data[:, :64:2], Operator(source).data[:, :64:2], atol=1e-12)


@pytest.mark.parametrize("output", [OutputFormat.OPENQASM2, OutputFormat.OPENQASM3])
def test_gate_set_qasm_owns_program_qubits(output: OutputFormat) -> None:
    """Standalone QASM preserves program-qubit order and trailing idle wires."""
    source = QuantumCircuit(4)
    source.x(2)
    source.cx(2, 0)
    source.swap(0, 2)
    gates = CompilerTarget.NativeOperations([
        CompilerTarget.OperationCapability("rx", 1, 1),
        CompilerTarget.OperationCapability("rz", 1, 1),
        CompilerTarget.OperationCapability("cx", 2, 0),
        CompilerTarget.OperationCapability("gphase", 0, 1),
    ])
    result = compile_program(source, target=CompilerTarget.for_gate_set(gates), output=output)
    assert isinstance(result, OpenQASMProgram)
    assert "$" not in result.source
    restored = QCProgram.from_openqasm_str(result.source).to_qiskit()
    assert restored.num_qubits == source.num_qubits
    assert Operator(restored).equiv(Operator(source))


def test_gate_set_rejects_physical_constraints() -> None:
    """A gate set cannot silently acquire device placement semantics."""
    capability = CompilerTarget.OperationCapability("x", 1, 0, site_tuples=[CompilerTarget.SiteTuple([0])])
    gates = CompilerTarget.NativeOperations([capability])
    with pytest.raises(ValueError, match="site"):
        CompilerTarget.for_gate_set(gates)
    physical = QCProgram.from_openqasm_str('OPENQASM 3.0; include "stdgates.inc"; x $0;')
    with pytest.raises(RuntimeError, match="allocated program qubits"):
        compile_program(physical, target=CompilerTarget.for_gate_set(CompilerTarget.NativeOperations.unrestricted()))


@pytest.mark.parametrize("output", [OutputFormat.OPENQASM2, OutputFormat.OPENQASM3])
def test_gate_set_qasm_preserves_readout(output: OutputFormat) -> None:
    """Native reset and measurement keep their quantum and classical indices."""
    source = QuantumCircuit(4, 2)
    source.reset(2)
    source.x(2)
    source.measure(2, 1)
    target = Target()
    target.add_instruction(RXGate(Parameter("theta")))
    target.add_instruction(RZGate(Parameter("phi")))
    target.add_instruction(Measure())
    target.add_instruction(Reset())
    result = compile_program(
        source, target=CompilerTarget.for_gate_set(CompilerTarget.NativeOperations.from_qiskit(target)), output=output
    )
    assert isinstance(result, OpenQASMProgram)
    restored = QCProgram.from_openqasm_str(result.source).to_qiskit()
    assert restored.num_qubits == 4
    assert restored.num_clbits == 2
    assert sample(restored, shots=8) == {"10": 8}


def test_gate_set_cannot_serialize_executable_payload() -> None:
    """Device submission requires a device target, even for native circuits."""
    target = CompilerTarget.for_gate_set(CompilerTarget.NativeOperations.unrestricted())
    environment = TargetEnvironment(target, PayloadSpecification(PayloadFormat("openqasm", "3.0")))
    with pytest.raises(ValueError, match="require a device target"):
        serialize_program(QuantumCircuit(1), target=environment)


@pytest.mark.parametrize("output", [OutputFormat.QISKIT, OutputFormat.OPENQASM2, OutputFormat.OPENQASM3])
@pytest.mark.parametrize("active", [False, True])
def test_gate_set_preserves_register_inputs(output: OutputFormat, *, active: bool) -> None:
    """Register buffers do not own extra qubits or erase idle program inputs."""
    source = 'OPENQASM 3.0; include "stdgates.inc"; qubit[2] idle; qubit[3] work;'
    expected = QuantumCircuit(5)
    if active:
        source += " x work[1];"
        expected.x(3)
    target = CompilerTarget.for_gate_set(CompilerTarget.NativeOperations.unrestricted())
    result = compile_program(source, target=target, output=output)
    if isinstance(result, OpenQASMProgram):
        result = QCProgram.from_openqasm_str(result.source).to_qiskit()
    assert isinstance(result, QuantumCircuit)
    assert result.num_qubits == 5
    np.testing.assert_allclose(Operator(result).data, Operator(expected).data, atol=1e-12)


def test_device_capacity_counts_active_qubits() -> None:
    """Idle scalar and tensor allocations do not consume device capacity."""
    target = Target(num_qubits=1)
    target.add_instruction(SXGate())
    target.add_instruction(RZGate(Parameter("theta")))
    for source in [
        'OPENQASM 3.0; include "stdgates.inc"; qubit idle; qubit active; x active;',
        'OPENQASM 3.0; include "stdgates.inc"; qubit[3] idle; qubit[3] active; x active[2];',
    ]:
        result = compile_program(source, target=target, output=OutputFormat.QISKIT)
        assert isinstance(result, QuantumCircuit)
        assert result.num_qubits == 1
        expected = QuantumCircuit(1)
        expected.x(0)
        assert Operator(result).equiv(Operator(expected))
