# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Configure the MQT Core QDMI driver."""

import os
from collections.abc import Mapping

import mqt.core.qdmi

def add_manifest(manifest_path: str | bytes | os.PathLike[str | bytes]) -> None:
    """Register an installed device manifest before listing or opening devices."""

def registered_device_ids() -> list[str]:
    """List enabled stable IDs without loading devices or contacting providers.

    The first call fixes the MQT Core QDMI driver configuration.
    """

def open_device(
    device_id: str,
    *,
    driver_path: str | bytes | os.PathLike[str | bytes] | None = None,
    base_url: str | None = None,
    token: str | None = None,
    auth_file: str | bytes | os.PathLike[str | bytes] | None = None,
    auth_url: str | None = None,
    username: str | None = None,
    password: str | None = None,
    project_id: str | None = None,
    device_config: str | None = None,
    device_config_file: str | bytes | os.PathLike[str | bytes] | None = None,
    request_timeout_ms: int | None = None,
    custom1: str | None = None,
    custom2: str | None = None,
    custom3: str | None = None,
    custom4: str | None = None,
    custom5: str | None = None,
    custom_parameters: Mapping[mqt.core.qdmi.CustomSessionParameter, str | None] | None = None,
) -> mqt.core.qdmi.Device:
    """Open an independent device session with the MQT Core QDMI driver."""
