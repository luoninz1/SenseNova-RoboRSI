"""Task catalog with an optional, run-time overlay for tasks outside RoboDojo.

``skillpack/task_catalog.json`` is part of the install-time protected payload, so it is never
edited. A deployment that needs an extra task name (for example Mind2Act World's ``CP01``) names a
JSON overlay in ``ROBORSI_TASK_CATALOG_OVERLAY``::

    {"schema_version": 1, "tasks": {"CP01": {"base_task": "align_blocks"}}}

Rules: the overlay may only add task names; it may not change or shadow a catalog entry. Every
added task must map to a ``base_task`` that the protected catalog already resolves, because the
base task selects the fresh-config file. Without the variable the catalog is returned unchanged.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

OVERLAY_ENV = "ROBORSI_TASK_CATALOG_OVERLAY"
_TASK = re.compile(r"[A-Za-z][A-Za-z0-9_]*")


def _base_tasks(tasks: dict) -> set[str]:
    """Names that resolve to a fresh config: explicit base tasks and self-mapped entries."""
    return {entry.get("base_task") or name for name, entry in tasks.items()}


def load_overlay(path: str | os.PathLike, catalog_tasks: dict) -> dict:
    """Validate an overlay against the protected catalog and return its added tasks."""
    path = Path(path)
    if not path.is_absolute() or not path.is_file():
        raise ValueError(f"{OVERLAY_ENV} must name an existing absolute JSON file")
    overlay = json.loads(path.read_text())
    if not isinstance(overlay, dict) or overlay.get("schema_version") != 1 or set(overlay) != {"schema_version", "tasks"}:
        raise ValueError("Task catalog overlay must be {schema_version: 1, tasks: {...}}")
    added = overlay["tasks"]
    if not isinstance(added, dict) or not added:
        raise ValueError("Task catalog overlay must add at least one task")
    bases = _base_tasks(catalog_tasks)
    for name, entry in added.items():
        if not isinstance(name, str) or not _TASK.fullmatch(name):
            raise ValueError(f"Invalid overlay task name: {name!r}")
        if name in catalog_tasks:
            raise ValueError(f"Overlay may not change protected catalog task {name!r}")
        if not isinstance(entry, dict) or set(entry) != {"base_task"}:
            raise ValueError(f"Overlay task {name!r} needs exactly a base_task")
        if entry["base_task"] not in bases:
            raise ValueError(f"Overlay task {name!r} maps to unknown base_task {entry['base_task']!r}")
    return {name: dict(entry) for name, entry in added.items()}


def load_task_catalog(skillpack_dir: str | os.PathLike) -> dict:
    """The protected catalog, plus overlay tasks when ``ROBORSI_TASK_CATALOG_OVERLAY`` is set."""
    index = json.loads((Path(skillpack_dir) / "task_catalog.json").read_text())
    overlay = os.environ.get(OVERLAY_ENV)
    if overlay:
        index = dict(index)
        index["tasks"] = {**index["tasks"], **load_overlay(overlay, index["tasks"])}
    return index
