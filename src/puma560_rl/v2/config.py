"""Central configuration loader for Version 2 PUMA-560 simulation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


DEFAULT_V2_CONFIG_PATH = Path(__file__).resolve().parents[3] / "configs" / "v2_config.json"


def load_v2_config(path: Path | str | None = None) -> dict[str, Any]:
    """Load the central Version 2 JSON configuration."""
    cfg_path = Path(path) if path is not None else DEFAULT_V2_CONFIG_PATH
    return json.loads(cfg_path.read_text(encoding="utf-8"))
