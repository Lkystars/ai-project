"""Project configuration loader.

- `config.json` at the repository root holds all tunable parameters.
- `.env` (optional, git-ignored) provides secrets such as DEEPSEEK_API_KEY.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_dotenv(path: str | Path | None = None) -> None:
    """Minimal `.env` loader. Never overrides variables already set in the environment."""
    env_path = Path(path) if path else ROOT / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)


def load_config(path: str | Path | None = None) -> dict:
    cfg_path = Path(path) if path else ROOT / "config.json"
    if not cfg_path.is_absolute():
        cfg_path = ROOT / cfg_path
    return json.loads(cfg_path.read_text(encoding="utf-8"))


def configure_stdio() -> None:
    """Make stdout/stderr UTF-8 with replacement chars so Windows GBK consoles
    never crash on accented entity names or Chinese progress/comments."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:  # noqa: BLE001 - e.g. redirected stream that cannot reconfigure
                pass


def resolve_path(path: str | Path) -> Path:
    """Resolve a config path relative to the repository root."""
    p = Path(path)
    return p if p.is_absolute() else ROOT / p
