"""Virtual running clock for benchmarks that pause the simulator while a model thinks.

The clock converts thinking time into a number of "hold" control steps. The caller executes those
steps through the benchmark's normal action path, so step counters, budgets, videos and traces stay
consistent. The module has no dependencies and no knowledge of any benchmark or harness.

Typical use by a harness adapter::

    clock = RunningClock(ClockConfig.from_dict(cfg), control_period_s=0.04, log_path="clock.jsonl")
    clock.mark_ready()                 # a result was just handed to the agent: thinking starts
    ...                                # the agent thinks
    k = clock.due(op="act")            # hold steps owed for that thinking
    for _ in range(k): step(hold)      # caller executes them
    clock.record(executed=k, step_before=s0, step_after=s1)

Keep this file identical to the vendored copy in harness forks (a test checks it).
"""
from __future__ import annotations

import json
import math
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Iterator

MODES = ("paused", "fixed", "scaled")
CLOCK_FORMAT = "running_clock_v1"


@dataclass(frozen=True)
class ClockConfig:
    """How thinking time is charged.

    mode            "paused": never charge. "fixed": charge ``latency_s`` per decision.
                    "scaled": charge ``alpha`` times the measured thinking time.
    latency_s       Seconds charged per decision in "fixed" mode.
    alpha           Multiplier on measured thinking time in "scaled" mode (1 = true running clock).
    decision_gap_s  "fixed" mode only: a measured gap shorter than this is treated as queued
                    execution, not a model decision, and is not charged.
    inform_agent    Whether the harness should tell the agent that thinking costs time. The clock
                    only carries this flag; the harness acts on it.
    max_hold_steps  Optional cap on hold steps per charge (None = no cap).
    """

    mode: str = "paused"
    latency_s: float = 0.0
    alpha: float = 1.0
    decision_gap_s: float = 0.5
    inform_agent: bool = False
    max_hold_steps: int | None = None

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"clock mode must be one of {MODES}")
        for name in ("latency_s", "alpha", "decision_gap_s"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"clock {name} must be a finite non-negative number")
        if type(self.inform_agent) is not bool:
            raise ValueError("clock inform_agent must be a boolean")
        if self.max_hold_steps is not None and (
            type(self.max_hold_steps) is not int or self.max_hold_steps < 0
        ):
            raise ValueError("clock max_hold_steps must be a non-negative integer or None")

    @classmethod
    def from_dict(cls, value: dict[str, Any] | None) -> "ClockConfig":
        if value is None:
            return cls()
        if not isinstance(value, dict):
            raise ValueError("clock config must be a mapping")
        unknown = set(value) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown clock config keys: {sorted(unknown)}")
        return cls(**value)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def enabled(self) -> bool:
        return self.mode != "paused"


class RunningClock:
    """Turn thinking time into hold steps and keep a log of every charge."""

    def __init__(
        self,
        config: ClockConfig | None = None,
        *,
        control_period_s: float,
        log_path: str | Path | None = None,
        time_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        if (
            type(control_period_s) not in (int, float)
            or not math.isfinite(control_period_s)
            or control_period_s <= 0
        ):
            raise ValueError("control_period_s must be finite and positive")
        self.config = config or ClockConfig()
        self.control_period_s = float(control_period_s)
        self._time = time_fn
        self._log_path = Path(log_path) if log_path is not None else None
        self._ready_at: float | None = None
        self._carry = 0.0  # fractional hold steps owed from earlier charges
        self._pending: dict[str, Any] | None = None
        self.requests = 0
        self.charges = 0
        self.hold_steps = 0
        self.charged_s = 0.0
        self.thinking_wall_s = 0.0
        self.last_charge_s = 0.0
        self.model_calls = 0
        if self._log_path is not None:
            self._log_path.parent.mkdir(parents=True, exist_ok=True)
            self._write({"format": CLOCK_FORMAT, "event": "start", "config": self.config.as_dict(),
                         "control_period_s": self.control_period_s})

    # ---- measuring thinking -------------------------------------------------------------------
    def mark_ready(self) -> None:
        """A result was just returned to the agent; its thinking starts now."""
        self._ready_at = self._time()

    def count_model_call(self, n: int = 1) -> None:
        """Optional: let the harness report model calls, which differ from backend requests."""
        self.model_calls += n

    def due(self, op: str | None = None) -> int:
        """Hold steps owed for the thinking since ``mark_ready``. Call once per request."""
        now = self._time()
        gap = 0.0 if self._ready_at is None else max(0.0, now - self._ready_at)
        self._ready_at = None
        self.requests += 1
        self.thinking_wall_s += gap
        cfg = self.config
        if cfg.mode == "fixed":
            seconds = cfg.latency_s if gap >= cfg.decision_gap_s else 0.0
        elif cfg.mode == "scaled":
            seconds = cfg.alpha * gap
        else:
            seconds = 0.0
        return self._owe(seconds, op=op, wall_gap_s=gap)

    def charge(self, seconds: float, op: str | None = None) -> int:
        """Explicitly charge ``seconds`` of simulated time, whatever the mode (except paused)."""
        if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds < 0:
            raise ValueError("charged seconds must be finite and non-negative")
        self.requests += 1
        if not self.config.enabled:
            seconds = 0.0
        return self._owe(float(seconds), op=op, wall_gap_s=None)

    @contextmanager
    def thinking(self, op: str | None = None) -> Iterator[dict[str, int]]:
        """Time a block (a model call); on exit ``result["hold_steps"]`` holds the steps owed."""
        result = {"hold_steps": 0}
        self.mark_ready()
        try:
            yield result
        finally:
            result["hold_steps"] = self.due(op=op)

    def _owe(self, seconds: float, *, op: str | None, wall_gap_s: float | None) -> int:
        owed = self._carry + seconds / self.control_period_s
        steps = int(math.floor(owed + 1e-9))
        cap = self.config.max_hold_steps
        if cap is not None and steps > cap:
            steps = cap
            self._carry = 0.0
        else:
            self._carry = owed - steps
        self.last_charge_s = seconds
        self.charged_s += seconds
        self._pending = {
            "event": "charge",
            "request": self.requests,
            "op": op,
            "wall_gap_s": wall_gap_s,
            "charged_s": seconds,
            "hold_steps": steps,
        }
        if steps == 0:
            self.record(executed=0)
        return steps

    def record(self, *, executed: int, step_before: int | None = None,
               step_after: int | None = None) -> None:
        """Report how many of the owed hold steps were actually executed."""
        row = self._pending or {"event": "charge", "request": self.requests}
        self._pending = None
        row.update(executed=executed, step_before=step_before, step_after=step_after)
        self.hold_steps += executed
        if executed or row.get("charged_s"):
            self.charges += 1
        if self._log_path is not None and (executed or row.get("charged_s") or row.get("wall_gap_s")):
            self._write(row)

    # ---- reporting ----------------------------------------------------------------------------
    def summary(self) -> dict[str, Any]:
        return {
            "format": CLOCK_FORMAT,
            "config": self.config.as_dict(),
            "control_period_s": self.control_period_s,
            "requests": self.requests,
            "model_calls": self.model_calls,
            "charges": self.charges,
            "hold_steps": self.hold_steps,
            "hold_s": self.hold_steps * self.control_period_s,
            "charged_s": self.charged_s,
            "thinking_wall_s": self.thinking_wall_s,
        }

    def close(self) -> None:
        if self._log_path is not None:
            self._write({"event": "summary", **self.summary()})

    def _write(self, row: dict[str, Any]) -> None:
        with self._log_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
