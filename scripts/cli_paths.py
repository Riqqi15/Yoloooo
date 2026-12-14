from __future__ import annotations

import os
import tempfile
from pathlib import Path

REPO_ROOT = os.path.realpath(str(Path(__file__).resolve().parent.parent))
TEMP_ROOT = os.path.realpath(tempfile.gettempdir())


def resolve_cli_path(raw: str | Path) -> Path:
    """Canonicalize a CLI path and reject traversal outside trusted roots."""
    raw_text = os.fspath(raw)
    if "\x00" in raw_text:
        raise ValueError("CLI path must not contain null bytes")
    cwd_root = os.path.realpath(os.getcwd())
    resolved = os.path.realpath(os.path.abspath(raw_text))
    repo_prefix = REPO_ROOT if REPO_ROOT.endswith(os.sep) else REPO_ROOT + os.sep
    cwd_prefix = cwd_root if cwd_root.endswith(os.sep) else cwd_root + os.sep
    temp_prefix = TEMP_ROOT if TEMP_ROOT.endswith(os.sep) else TEMP_ROOT + os.sep
    if resolved == REPO_ROOT or resolved.startswith(repo_prefix):
        return Path(resolved)
    if resolved == cwd_root or resolved.startswith(cwd_prefix):
        return Path(resolved)
    if resolved == TEMP_ROOT or resolved.startswith(temp_prefix):
        return Path(resolved)
    raise ValueError(f"CLI path escapes allowed workspace roots: {raw}")


def resolve_optional_cli_path(raw: str | Path | None) -> Path | None:
    if raw is None:
        return None
    return resolve_cli_path(raw)
