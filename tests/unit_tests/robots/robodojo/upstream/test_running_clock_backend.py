"""Running-clock hook in HybridBackend: thinking time becomes hold steps on the normal path."""
import json
import time
from concurrent.futures import ThreadPoolExecutor
from importlib import import_module
from pathlib import Path

import pytest

from .test_hybrid_backend import observation, reference, robot, sha  # noqa: F401 (fixtures)

HybridBackend = import_module("robots.robodojo.agents.submission.hybrid_backend").HybridBackend
JOINT = {
    "left_arm_joint_state": [0.01] * 6, "left_ee_joint_state": [0.5],
    "right_arm_joint_state": [0.02] * 6, "right_ee_joint_state": [0.25],
}


def make(reference, robot, tmp_path, clock, step_limit=200):
    directory = tmp_path / "episode"
    directory.mkdir()
    backend = HybridBackend(
        reference, task_name="align_blocks", episode_dir=directory,
        initial_observation=observation(), step_limit=step_limit,
        metadata_path=robot.metadata, expected_metadata_sha256=sha(robot.metadata),
        resource_root=robot.root, vla_port=None, clock=clock,
    )
    backend._adapter.action_mode = "joint"   # drive plain joint steps; no IK needed here
    backend.request(op="reset", episode={"task": "align_blocks", "robot": "arx_x5"},
                    record_dir=directory / "record", observation_dir=directory / "observations")
    return backend


def run_step(backend, action, *, terminate_at=None):
    """Play the simulator side: acknowledge every queued action; return them in order."""
    seen = []
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(backend.request, op="step", action=action)
        try:
            while not future.done():
                try:
                    pending = backend.next_action(timeout=0.05)
                except Exception:
                    continue
                seen.append(pending)
                done = terminate_at is not None and pending.step_index + 1 >= terminate_at
                backend.acknowledge(pending.request_id, observation(), terminated=done)
            return future.result(timeout=2), seen
        finally:
            if not future.done():
                backend.cancel()


def set_gap(backend, seconds):
    """Pretend the agent has been thinking for ``seconds`` since the last reply."""
    backend._clock._ready_at = time.monotonic() - seconds


def test_default_and_paused_add_nothing(reference, robot, tmp_path):
    backend = make(reference, robot, tmp_path, None)
    try:
        assert backend._clock is None
        reply, seen = run_step(backend, JOINT)
        assert [p.step_index for p in seen] == [0] and not seen[0].hold
        assert reply["observation"]["control_step"] == 1
        assert "running_clock" not in reply["observation"]
        assert not (backend.directory / "clock.jsonl").exists()
    finally:
        backend.close()


def test_fixed_latency_inserts_contiguous_holds(reference, robot, tmp_path):
    backend = make(reference, robot, tmp_path, {"mode": "fixed", "latency_s": 0.2})
    try:
        set_gap(backend, 5.0)
        reply, seen = run_step(backend, JOINT)
        assert [p.step_index for p in seen] == [0, 1, 2, 3, 4, 5]        # 5 holds, then the action
        assert [p.hold for p in seen] == [True] * 5 + [False]
        first = observation()["state"]
        assert seen[0].action["left_arm_joint_state"] == [float(v) for v in first["left_arm_joint_state"]]
        assert seen[-1].action == JOINT
        assert reply["observation"]["control_step"] == 6 and backend.control_step == 6

        set_gap(backend, 5.0)                                            # next decision
        _, seen = run_step(backend, JOINT)
        assert all(p.action == JOINT for p in seen)                      # hold = last command
        assert [p.step_index for p in seen] == list(range(6, 12))

        set_gap(backend, 0.01)                                           # queued step: no decision
        _, seen = run_step(backend, JOINT)
        assert [p.step_index for p in seen] == [12]
    finally:
        backend.close()
    rows = [json.loads(line) for line in (backend.directory / "clock.jsonl").read_text().splitlines()]
    charges = [r for r in rows if r["event"] == "charge" and r["hold_steps"]]
    assert [(r["step_before"], r["step_after"], r["executed"]) for r in charges] == [(0, 5, 5), (6, 11, 5)]
    assert rows[-1]["event"] == "summary" and rows[-1]["hold_steps"] == 10


def test_scaled_mode_and_time_notice(reference, robot, tmp_path):
    backend = make(reference, robot, tmp_path,
                   {"mode": "scaled", "alpha": 0.01, "inform_agent": True})
    try:
        set_gap(backend, 40.0)                                           # 0.4 s charged = 10 steps
        reply, seen = run_step(backend, JOINT)
        assert sum(p.hold for p in seen) in (10, 11) and not seen[-1].hold
        notice = reply["observation"]["running_clock"]
        assert notice["mode"] == "scaled" and notice["hold_steps_so_far"] == len(seen) - 1
        assert abs(notice["simulated_time_s"] - len(seen) * 0.04) < 1e-6
    finally:
        backend.close()


def test_budget_runs_out_during_thinking(reference, robot, tmp_path):
    backend = make(reference, robot, tmp_path, {"mode": "fixed", "latency_s": 4.0}, step_limit=8)
    try:
        set_gap(backend, 5.0)                                            # 100 holds owed, 8 allowed
        reply, seen = run_step(backend, JOINT, terminate_at=8)
        assert len(seen) == 8 and all(p.hold for p in seen)              # the action never ran
        assert reply["done"] is True and reply["observation"]["steps_remaining"] == 0
    finally:
        backend.close()


def test_vendored_clock_matches_the_source_of_truth():
    here = Path(__file__).resolve()
    vendored = here.parents[5] / "robots/robodojo/agents/submission/running_clock.py"
    source = here.parents[7] / "src/running_clock/clock.py"
    if not source.exists():
        pytest.skip("not inside the parent repository")
    assert vendored.read_bytes() == source.read_bytes()
