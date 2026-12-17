"""Loopback RPC server that hosts the RoboDojo agent ``Model`` for Mind2Act World.

Mind2Act's runner (Python 3.11, Isaac Sim) drives the episode and asks for one joint action per
control step. This server runs in the agent's own Python 3.10 environment (inside Apptainer on
hosts where unprivileged user namespaces are blocked) and answers through ``roborsi.utils.rpc``'s
HTTP/JSON transport. The Mind2Act-side client is
``code_as_actions_to_policies/src/running_clock/harnesses/roborsi_mind2act/adapter.py``.

    python -m robots.robodojo.agents.submission.mind2act_server --host 127.0.0.1 --port 0

RPC methods (all loopback only):

- ``start_episode(model_cfg)``: build ``Model(model_cfg)`` and ``reset()`` it; closes any previous
  episode first. Model credentials and routes come from the environment, as for ``Model``.
- ``update_obs(obs)``: forward one RoboDojo-shaped observation.
- ``get_action()``: one bounded poll (``--poll-s``) of ``Model.get_action``. Returns
  ``{"actions": [...], "meta": {...}}``; ``actions == []`` means the agent is still thinking. The
  meta carries ``dispatch_hold`` when the agent's model dispatch has been stopped for good. The
  meta carries the step's source (``agent``, ``background:hold`` for running-clock hold steps,
  ``vla`` for steps of an accepted VLA chunk, ``finish``), the pending request id and kind.
- ``end_episode(obs)``: deliver the terminal observation (after a finish request).
- ``close_episode()``: release the episode (stops the agent CLI).
- ``logs(cursors)``: new rows of the agent's request/tool/clock logs since the given byte offsets,
  and new ``HybridBackend.charges`` rows (one per running-clock charge) since a list index.
- ``status()``: step counter, clock summary, episode directories.
- ``healthz`` / ``shutdown``: from ``RpcFacade``.

Nothing here changes the agent's behaviour: the server only calls ``Model``'s public methods.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from roborsi.utils.rpc import RpcFacade

LOG_FILES = {
    # name: path relative to the episode's runtime directory (Model._directory)
    "model_requests": "agent/api/requests.jsonl",
    "model_outputs": "agent/output-retries.jsonl",
    "tool_calls": "agent/controller/tool_calls.jsonl",
}
TRAJECTORY_LOG_FILES = {
    # name: path relative to the trajectory directory (Model._trajectory_directory)
    "clock": "clock.jsonl",
}
_TAIL_BYTES = 256 * 1024


def _plain(value: Any) -> Any:
    """numpy arrays/scalars to plain JSON values (the client may not have numpy decoding)."""
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def last_jsonl_row(path: Path) -> dict | None:
    """Last complete JSON row of a JSONL file, reading only its tail."""
    try:
        with path.open("rb") as stream:
            stream.seek(0, os.SEEK_END)
            size = stream.tell()
            stream.seek(max(0, size - _TAIL_BYTES))
            lines = [line for line in stream.read().splitlines() if line.strip()]
    except OSError:
        return None
    for line in reversed(lines):
        try:
            return json.loads(line)
        except ValueError:
            continue
    return None


def vla_chunk_active(trajectory_dir: Path | None) -> bool:
    """True while an accepted VLA chunk is executing.

    The skillpack executor writes a ``review`` row (execution_mode ``stored_vla_joint``) to
    ``vla_review.jsonl`` before it issues the chunk's steps and an ``execution`` row after them,
    so a step requested while the last row is that ``review`` belongs to the chunk.
    """
    if trajectory_dir is None:
        return False
    rows = [last_jsonl_row(path) for path in Path(trajectory_dir).glob("controller/episodes/*/vla_review.jsonl")]
    return any(row is not None and row.get("event") == "review" and row.get("decision") in ("accept", "modify")
               and row.get("execution_mode") == "stored_vla_joint" for row in rows)


def read_new_rows(path: Path, offset: int) -> tuple[list, int]:
    """Complete JSONL rows after byte ``offset``; returns (rows, new offset)."""
    try:
        with path.open("rb") as stream:
            stream.seek(offset)
            data = stream.read()
    except FileNotFoundError:
        return [], offset
    end = data.rfind(b"\n") + 1
    rows = []
    for line in data[:end].splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except ValueError:
                rows.append({"unparsed": line[:200].decode(errors="replace")})
    return rows, offset + end


class Mind2ActAgentServer(RpcFacade):
    """Hosts one ``Model`` at a time; one episode per ``start_episode``."""

    def __init__(self, *, poll_s: float = 2.0, model_factory=None) -> None:
        super().__init__()
        from . import model as model_module

        # get_action blocks for ACTION_POLL_SECONDS while the agent thinks, under the RPC write
        # lock; a short poll keeps shutdown/close responsive. The agent itself is unaffected.
        model_module.ACTION_POLL_SECONDS = float(poll_s)
        self._model_factory = model_factory or model_module.Model
        self.model = None
        self.model_cfg: dict | None = None
        self.episode = 0
        self.started_at: float | None = None
        self.counts = {"agent": 0, "background:hold": 0, "vla": 0, "finish": 0, "other": 0, "polls": 0}
        for name in ("start_episode", "update_obs", "get_action", "end_episode", "close_episode",
                     "logs", "status"):
            self._rpc[name] = getattr(self, name)

    # ---- episode ---------------------------------------------------------------------------------
    def start_episode(self, model_cfg: dict) -> dict:
        if not isinstance(model_cfg, dict):
            raise ValueError("model_cfg must be a mapping")
        self.close_episode()
        self.model_cfg = dict(model_cfg)
        self.model = self._model_factory(self.model_cfg)
        self.model.reset()
        self.episode += 1
        self.started_at = time.time()
        self.counts = {key: 0 for key in self.counts}
        return self._directories()

    def update_obs(self, obs: dict) -> dict:
        self._require_model().update_obs(obs)
        return {"ok": True}

    def get_action(self) -> dict:
        model = self._require_model()
        self.counts["polls"] += 1
        actions = model.get_action()
        if actions == []:
            meta = {"thinking": True}
            hold = self.dispatch_hold()
            if hold is not None:
                # The capture guard stopped all model dispatch (provider error, retries exhausted,
                # profile mismatch, ...). The agent cannot produce another action in this episode.
                meta["dispatch_hold"] = hold
            return {"actions": [], "meta": meta}
        pending = model._pending
        kind = getattr(pending, "kind", "joint")
        if kind == "finish":
            source = "finish"
        elif getattr(pending, "hold", False):
            source = "background:hold"
        elif kind == "joint" and vla_chunk_active(model._trajectory_directory):
            source = "vla"
        elif kind == "joint":
            source = "agent"
        else:
            source = "other"
        self.counts[source if source in self.counts else "other"] += 1
        meta = {"thinking": False, "source": source, "kind": kind,
                "request_id": getattr(pending, "request_id", None),
                "step_index": getattr(pending, "step_index", None),
                "acknowledged_steps": model._step}
        return {"actions": _plain(actions), "meta": meta}

    def dispatch_hold(self) -> dict | None:
        """The capture guard's ``dispatch_hold.json`` for this episode, if model dispatch is held."""
        directory = getattr(self.model, "_directory", None)
        if directory is None:
            return None
        path = Path(directory) / "agent/dispatch_hold.json"
        try:
            value = json.loads(path.read_text())
        except (OSError, ValueError):
            return None
        evidence = value.get("evidence") if isinstance(value.get("evidence"), dict) else {}
        return {"kind": value.get("kind"), "at": value.get("at"), "path": str(path),
                "reason": evidence.get("reason") or evidence.get("error") or evidence.get("transport_error")}

    def end_episode(self, obs: dict) -> Any:
        return _plain(self._require_model().end_episode(obs))

    def close_episode(self) -> dict:
        model, issue = self.model, None
        if model is not None:
            try:
                issue = model.close()
            except Exception as error:      # keep closing; report the problem
                issue = {"error": f"{type(error).__name__}: {error}"}
        return {"closed": model is not None, "issue": _plain(issue)}

    # ---- observability --------------------------------------------------------------------------
    def _directories(self) -> dict:
        model = self.model
        if model is None:
            return {}
        return {"episode": self.episode,
                "runtime_dir": str(getattr(model, "_directory", "") or ""),
                "trajectory_dir": str(getattr(model, "_trajectory_directory", "") or ""),
                "episode_id": getattr(model, "_episode_id", None)}

    def logs(self, cursors: dict | None = None) -> dict:
        """New rows per log since ``cursors`` (byte offsets); returns rows and new cursors."""
        cursors = dict(cursors or {})
        model = self.model
        out: dict = {"rows": {}, "cursors": {}}
        if model is None:
            return out
        roots = [(LOG_FILES, getattr(model, "_directory", None)),
                 (TRAJECTORY_LOG_FILES, getattr(model, "_trajectory_directory", None))]
        for files, root in roots:
            for name, relative in files.items():
                if root is None:
                    continue
                rows, offset = read_new_rows(Path(root) / relative, int(cursors.get(name, 0)))
                out["rows"][name], out["cursors"][name] = rows, offset
        # HybridBackend.charges: one dict per running-clock charge (list index as cursor)
        charges = list(getattr(self._backend(), "charges", None) or [])
        start = int(cursors.get("charges", 0))
        out["rows"]["charges"], out["cursors"]["charges"] = charges[start:], len(charges)
        return _plain(out)

    def _backend(self):
        connector = getattr(self.model, "_connector", None)
        return getattr(getattr(connector, "context", None), "backend", None)

    def status(self) -> dict:
        model = self.model
        if model is None:
            return {"episode": self.episode, "model": None}
        connector = getattr(model, "_connector", None)
        backend = self._backend()
        clock = backend.clock_summary() if backend is not None and hasattr(backend, "clock_summary") else None
        return _plain({**self._directories(), "acknowledged_steps": model._step,
                       "counts": dict(self.counts), "clock": clock,
                       "agent_done": bool(getattr(connector, "done", False)) if connector else None,
                       "agent_error": repr(getattr(connector, "error", None)) if connector else None,
                       "model_cfg": self.model_cfg})

    def _require_model(self):
        if self.model is None:
            raise ValueError("start_episode first")
        return self.model

    def close(self) -> None:
        """Server teardown: stop the agent CLI and any VLA the Model owns."""
        model, self.model = self.model, None
        if model is not None:
            model.shutdown()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--poll-s", type=float, default=2.0)
    parser.add_argument("--ready-file", type=Path, help="write {host, port, pid} here once listening")
    parser.add_argument("--parent-watch", action="store_true", help="exit when stdin closes")
    args = parser.parse_args(argv)
    if args.host not in ("127.0.0.1", "localhost", "::1"):
        parser.error("the agent server is loopback only")
    server = Mind2ActAgentServer(poll_s=args.poll_s)
    if args.ready_file is not None:
        original = server._bind_and_announce

        def announce(*a, **k):
            bound = original(*a, **k)
            host, port = bound.server_address[:2]
            temporary = args.ready_file.with_suffix(args.ready_file.suffix + ".new")
            temporary.write_text(json.dumps({"host": host, "port": port, "pid": os.getpid()}))
            temporary.replace(args.ready_file)
            return bound

        server._bind_and_announce = announce
    server.serve(transport="http", host=args.host, port=args.port, parent_watch=args.parent_watch)
    return 0


if __name__ == "__main__":
    sys.exit(main())
