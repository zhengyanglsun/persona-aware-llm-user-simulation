"""YAML config loader with shallow ``inherits`` deep-merge support.

A config may declare ``inherits: ../base.yaml`` (path relative to the loaded
file). The parent is loaded and recursively merged: scalar/list overrides win,
dicts are deep-merged. The ``inherits`` key itself is stripped from the result.

PyYAML is imported lazily so the rest of the package remains importable in
environments without YAML installed (e.g. early scaffold sanity checks).
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any


def _yaml_safe_load(text: str) -> Any:
    try:
        import yaml
    except ImportError as e:  # pragma: no cover
        raise ImportError(
            "PyYAML is required to load configs. Install with `pip install pyyaml` "
            "or `make setup`."
        ) from e
    return yaml.safe_load(text)


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursive dict merge: scalars and lists in *override* win; dicts merge."""
    out = deepcopy(base)
    for k, v in override.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = deepcopy(v)
    return out


def load_config(path: Path | str) -> dict[str, Any]:
    """Load a YAML config, following ``inherits`` chains.

    Cycles raise ``ValueError``. Paths in ``inherits`` are resolved relative to
    the directory of the file that contains them.
    """
    visited: list[Path] = []
    return _load_with_chain(Path(path).resolve(), visited)


def _load_with_chain(path: Path, visited: list[Path]) -> dict[str, Any]:
    if path in visited:
        chain = " -> ".join(str(p) for p in visited + [path])
        raise ValueError(f"Cyclic `inherits` chain: {chain}")
    visited.append(path)

    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    raw = _yaml_safe_load(path.read_text(encoding="utf-8"))
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise TypeError(f"Top-level YAML in {path} must be a mapping, got {type(raw).__name__}")

    inherits = raw.pop("inherits", None)
    if inherits is None:
        return raw

    parent_path = (path.parent / inherits).resolve()
    parent = _load_with_chain(parent_path, visited)
    return deep_merge(parent, raw)
