# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Exercise the CUDA-Q target through a stock CUDA-Q wheel."""

# ruff: file-ignore[undefined-name]

from __future__ import annotations

import math
import sys
from base64 import b64decode
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import Mock, patch

import pytest

from mqt.core.plugins.cudaq import set_target

if TYPE_CHECKING:
    from collections.abc import Callable

    # CUDA-Q injects these gates into decorated kernels.
    rx: Callable[[float, object], None]
    cx: Callable[[object, object], None]
    mz: Callable[[object], None]


pytestmark = [
    pytest.mark.filterwarnings(r"ignore:cudaq-logical is in preview\.:UserWarning:cudaq"),
    pytest.mark.filterwarnings(
        "ignore:The CUDA-Q `sample` and `observe` algorithmic primitives will change:FutureWarning"
    ),
]


def test_cudaq_samples_specialized_quake(monkeypatch: pytest.MonkeyPatch) -> None:
    """Preserve rotation precision, implicit measurements, and sparse CUDA-Q columns."""
    cudaq = pytest.importorskip("cudaq")

    from mqt.core import mlir
    from mqt.core.mlir._qdmi import Context  # ruff: ignore[import-private-name]
    from mqt.core.qdmi import Job

    monkeypatch.setattr(cudaq, "has_target", lambda _: False)

    @cudaq.kernel
    def implicit(angle: float) -> None:
        qubits = cudaq.qvector(3)
        rx(angle, qubits[1])
        cx(qubits[1], qubits[2])

    @cudaq.kernel
    def vector(angles: list[float]) -> None:
        qubits = cudaq.qvector(len(angles))
        for i in range(len(angles)):
            rx(angles[i], qubits[i])
        mz(qubits[2])
        mz(qubits[0])

    try:
        assert set_target("mqt.ddsim.default") is not None
        # Rounding this half turn to float32 leaves almost a whole number of turns.
        angle = math.tau * 14_592_000 + math.pi
        angles = [0.0, math.pi, angle]
        with pytest.raises(RuntimeError, match=r"`explicit_measurements` is not supported"):
            cudaq.sample(vector, angles, shots_count=1, explicit_measurements=True)

        with patch.object(mlir, "compile_program", wraps=mlir.compile_program) as compile_program:
            assert dict(cudaq.sample(implicit, angle, shots_count=2).items()) == {"011": 2}
            assert dict(cudaq.sample(implicit, angle, shots_count=1).items()) == {"011": 1}
            assert compile_program.call_count == 1

            assert dict(cudaq.sample(vector, angles, shots_count=1).items()) == {"01": 1}
            assert dict(cudaq.sample(vector, [math.pi, 0.0, 0.0], shots_count=1).items()) == {"10": 1}
            assert dict(cudaq.sample(vector, angles, shots_count=1).items()) == {"01": 1}
            assert compile_program.call_count == 3

        # A QDMI wait can succeed even when execution has failed.
        failed = Mock(spec=Job)
        failed.wait.return_value = True
        failed.check.return_value = Job.Status.FAILED
        assert set_target("mqt.ddsim.default", job_custom1="provider-option") is not None
        with pytest.raises(RuntimeError, match=r"Setting custom parameter: Not supported"):
            cudaq.sample(implicit, angle, shots_count=16)
        monkeypatch.setattr(Context, "try_submit", Mock(return_value=failed))
        with pytest.raises(RuntimeError, match=r"QDMI job did not complete successfully .*FAILED"):
            cudaq.sample(implicit, angle, shots_count=16)
        failed.cancel.assert_not_called()

        failed.wait.side_effect = RuntimeError("poll failed")
        failed.cancel.side_effect = RuntimeError("cancel failed")
        with pytest.raises(RuntimeError, match="poll failed"):
            cudaq.sample(implicit, angle, shots_count=1)
        failed.cancel.assert_called_once_with()
    finally:
        cudaq.reset_target()


def test_cudaq_direct_bytecode() -> None:
    """Get version 4 bytecode without requesting a Python copy of the MLIR module."""
    pytest.importorskip("cudaq")
    from mqt.core.plugins._cudaq_endpoint import _quake_bytecode  # ruff: ignore[import-private-name]

    module = Mock(spec_set=["get_mlir_bytecode"])
    assert _quake_bytecode(module) is module.get_mlir_bytecode.return_value
    module.get_mlir_bytecode.assert_called_once_with(desired_version=4)


def test_cudaq_delegates_to_native_target() -> None:
    """Delegate before importing the Python compiler or QDMI modules."""
    cudaq = Mock()
    cudaq.has_target.return_value = True
    path = Path("/devices; one/manifest.qdmi.json")
    with (
        patch.dict(
            sys.modules, {"cudaq": cudaq, "cudaq._experimental": None, "mqt.core.mlir": None, "mqt.core.qdmi": None}
        ),
        patch("mqt.core._qdmi_discovery.discover_qdmi_manifests", side_effect=lambda add: add(path)),
    ):
        assert (
            set_target("iqm.default", program_format="iqm-json", job_custom1="base64_value;2\0tail", job_custom2="")
            is None
        )
    (target,) = cudaq.set_target.call_args.args
    options = cudaq.set_target.call_args.kwargs
    assert (target, options["device"], options["program_format"]) == ("qdmi", "iqm.default", "iqm-json")
    for key, value in (
        ("__qdmi_manifests", bytes(path)),
        ("job_custom1", b"base64_value;2\0tail"),
        ("job_custom2", b""),
    ):
        assert options[key].startswith("base64_")
        assert b64decode(options[key][7:], validate=True) == value


def test_cudaq_target_errors() -> None:
    """Report invalid formats and unavailable runtime features at target selection."""
    with pytest.raises(ValueError, match="Unknown QDMI program format"):
        set_target("mqt.ddsim.default", program_format="bad-format")
    with pytest.raises(TypeError, match="Unknown QDMI target option"):
        set_target("mqt.ddsim.default", shots="16")
    with patch.dict(sys.modules, {"cudaq": None}), pytest.raises(ImportError, match=r"mqt-core\[cudaq\]"):
        set_target("mqt.ddsim.default")
    cudaq = Mock()
    cudaq.has_target.return_value = False
    with (
        patch.dict(sys.modules, {"cudaq": cudaq, "cudaq._experimental": None}),
        pytest.raises(ImportError, match="CustomTarget"),
    ):
        set_target("mqt.ddsim.default")
