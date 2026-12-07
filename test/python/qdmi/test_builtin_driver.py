# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Test MQT Core's optional packaged-driver extension."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from mqt.core import ddsim
from mqt.core.mlir import CompilerTarget, OutputFormat, compile_program
from mqt.core.qdmi import CustomSessionParameter, ProgramFormat, builtin_driver, open_ddsim_device


def test_manifest_registration_and_offline_enumeration(tmp_path: Path) -> None:
    """List configured IDs even when their libraries cannot be loaded."""
    malformed = tmp_path / "malformed.qdmi.json"
    malformed.write_text("{")
    (tmp_path / "not-a-library").touch()
    manifest = tmp_path / "offline.qdmi.json"
    manifest.write_text(
        json.dumps({
            "schema-version": 1,
            "qdmi": {
                "devices": [
                    {"id": "test.offline", "library": "not-a-library", "prefix": "MISSING"},
                    {"id": "test.disabled", "enabled": False},
                ]
            },
        })
    )
    script = """
import sys
from pathlib import Path
from mqt.core.qdmi import builtin_driver

try:
    builtin_driver.add_manifest(Path(sys.argv[1]))
except RuntimeError as error:
    assert "Library not found" in str(error)
else:
    raise AssertionError("missing manifest must fail")

try:
    builtin_driver.add_manifest(Path(sys.argv[2]))
except ValueError as error:
    assert "Invalid argument" in str(error)
else:
    raise AssertionError("malformed manifest must fail")

builtin_driver.add_manifest(Path(sys.argv[3]))
ids = builtin_driver.registered_device_ids()
assert "test.offline" in ids
assert "test.disabled" not in ids
assert ids == builtin_driver.registered_device_ids()
"""
    result = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]
        [sys.executable, "-c", script, tmp_path / "missing.qdmi.json", malformed, manifest],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "Skipping configured QDMI device" not in result.stderr


def test_open_device_uses_strict_fresh_sessions() -> None:
    """Targeted opens apply strict overrides and own independent sessions."""
    first = builtin_driver.open_device("mqt.ddsim.default")
    second = builtin_driver.open_device("mqt.ddsim.default")

    assert first.id == "mqt.ddsim.default"
    assert second.id == "mqt.ddsim.default"
    assert first != second

    with pytest.raises(RuntimeError, match="Not supported"):
        builtin_driver.open_device("mqt.ddsim.default", custom_parameters={CustomSessionParameter.CUSTOM4: "strict"})
    with pytest.raises(RuntimeError, match="Not supported"):
        builtin_driver.open_device("mqt.ddsim.default", backend="unsupported")
    with pytest.raises(ValueError, match="Invalid argument"):
        builtin_driver.open_device("mqt.ddsim.default", backend="device\0suffix")


def test_open_device_rejects_conflicting_device_configuration() -> None:
    """The Python wrapper rejects two sources for one typed configuration."""
    with pytest.raises(ValueError, match="mutually exclusive"):
        builtin_driver.open_device(
            "mqt.sc.default",
            device_config="{}",
            device_config_file="device.json",
        )


def test_sc_open_device_accepts_runtime_configuration(tmp_path: Path) -> None:
    """The built-in SC provider should materialize a per-open file model."""
    configuration = json.loads(Path("json/sc/mqt-core-qdmi-sc-device.json").read_text(encoding="utf-8"))
    configuration["name"] = "Python custom SC device"
    configuration["numQubits"] = 5
    configuration["couplings"] = [[0, 1], [1, 2], [2, 3], [3, 4]]
    configuration["qubitProperties"]["overrides"] = []
    for operation in configuration["operations"]:
        operation.pop("sites", None)
        operation["siteOverrides"] = []
    configuration_file = tmp_path / "sc-device.json"
    configuration_file.write_text(json.dumps(configuration), encoding="utf-8")

    device = builtin_driver.open_device(
        "mqt.sc.default",
        device_config_file=configuration_file,
    )
    assert device.name() == "Python custom SC device"
    assert device.qubits_num() == 5

    inline = builtin_driver.open_device("mqt.sc.default", device_config=json.dumps(configuration))
    assert inline.name() == device.name()
    assert inline.qubits_num() == device.qubits_num()
    with pytest.raises(ValueError, match="Expected object key"):
        builtin_driver.open_device("mqt.sc.default", device_config="{")


def test_ddsim_session_width_scopes_fresh_devices() -> None:
    """Session capacity must not leak into other sessions or site lists."""
    small = open_ddsim_device(2)
    assert small.qubits_num() == 2
    assert len(small.sites()) == 2
    assert CompilerTarget.from_device(small).num_sites == 2
    assert open_ddsim_device().qubits_num() == 65535
    for invalid_width in (-1, 0, 65536):
        with pytest.raises(ValueError, match="Invalid argument"):
            open_ddsim_device(invalid_width)


def test_seeded_adaptive_qir_ignores_worker_budget() -> None:
    """The process-wide slot budget does not change logical sampling streams."""
    source = (
        'OPENQASM 3; include "stdgates.inc"; qubit q; bit[2] c; h q; c[0] = measure q; reset q; h q; c[1] = measure q;'
    )
    program = compile_program(source, output=OutputFormat.QIR_ADAPTIVE).to_llvm_ir()
    script = """
import json
import sys
from mqt.core import ddsim
from mqt.core.qdmi import ProgramFormat, open_ddsim_device
program = sys.stdin.read()
device = open_ddsim_device(1)
results = []
for workers in (0, 4):
    parameters = ddsim.job_parameters(capture_qir_output=True, max_workers=workers)
    job = device.submit_job(program, ProgramFormat.QIR_ADAPTIVE_STRING, 1024, seed=0, custom_parameters=parameters)
    assert job.wait()
    results.append([job.get_counts(), job.get_shots()])
print(json.dumps(results))
"""
    results = []
    for budget in (1, 2, 4):
        # Each process initializes its own worker budget once.
        result = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]
            [sys.executable, "-c", script],
            env={**os.environ, "MQT_CORE_DD_WORKER_BUDGET": str(budget)},
            check=True,
            capture_output=True,
            input=program,
            text=True,
        )
        for counts, shots in json.loads(result.stdout):
            assert len(counts) == 4
            assert sum(counts.values()) == len(shots) == 1024
            results.append((counts, shots))
    assert all(result == results[0] for result in results[1:])


def test_adaptive_qir_histogram_preserves_bit_order() -> None:
    """Per-shot classical effects keep count-only sampling on the dynamic path."""
    source = 'OPENQASM 3; include "stdgates.inc"; qubit[2] q; h q[0]; x q[1]; bit[2] c = measure q;'
    program = compile_program(source, output=OutputFormat.QIR_ADAPTIVE).to_llvm_ir()
    program += "\n@counter = internal global i64 0\n"
    initialize = "  call void @__quantum__rt__initialize(ptr null)"
    assert initialize in program
    program = program.replace(
        initialize,
        initialize + "\n  %old = load volatile i64, ptr @counter\n"
        "  %next = add i64 %old, 1\n  store volatile i64 %next, ptr @counter",
        1,
    )
    device = open_ddsim_device(2)
    results = []
    for capture in (False, True):
        job = device.submit_job(
            program,
            ProgramFormat.QIR_ADAPTIVE_STRING,
            1024,
            seed=17,
            custom_parameters=ddsim.job_parameters(capture_qir_output=capture, max_workers=4),
        )
        assert job.wait()
        counts = job.get_counts()
        assert set(counts) == {"10", "11"}
        assert sum(counts.values()) == 1024
        results.append(counts)
    assert results[0] == results[1]
