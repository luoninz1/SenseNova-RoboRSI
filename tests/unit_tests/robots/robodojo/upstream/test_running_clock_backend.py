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
    return run_request(backend, terminate_at=terminate_at, op="step", action=action)


def run_request(backend, *, terminate_at=None, **request):
    """Play the simulator side: acknowledge every queued action; return them in order."""
    seen = []
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(backend.request, **request)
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
    backend._think_since = time.monotonic() - seconds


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
        assert backend.control_step == 6                       # native steps, holds included
        assert reply["observation"]["control_step"] == 1        # what the host and the agent count
        assert reply["observation"]["steps_remaining"] == 200 - 6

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


def with_fake_vla(backend, monkeypatch, inference_s=0.0):
    """Stand in for the VLA: the propose call takes ``inference_s`` and returns a marker."""
    backend.vla_enabled = True

    def propose(subgoal):
        time.sleep(inference_s)
        return {"proposal": subgoal, "seen_step": backend.control_step}

    monkeypatch.setattr(backend._adapter, "vla_propose", propose)


def test_vla_mode_charges_all_three_intervals(reference, robot, tmp_path, monkeypatch):
    """Think -> vla_propose -> VLA infers -> think (review) -> steps: nothing is dropped."""
    backend = make(reference, robot, tmp_path,
                   {"mode": "fixed", "latency_s": 0.08, "vla_latency_s": 0.2})   # 2 and 5 steps
    with_fake_vla(backend, monkeypatch)
    try:
        set_gap(backend, 5.0)                                   # the agent decides to ask the VLA
        reply, seen = run_request(backend, op="vla_propose", subgoal="pick")
        assert [p.hold for p in seen] == [True, True]           # spent BEFORE the VLA looks
        assert reply["seen_step"] == 2                          # so the VLA saw a fresh scene
        # The pinned host must not notice: its control step and the env counter stay at 0, or it
        # would reject the proposal as stale.
        assert backend.agent_step == 0 and backend._adapter.env.take_action_cnt == [0]
        set_gap(backend, 5.0)                                   # the agent reviews the proposal
        reply, seen = run_step(backend, JOINT)
        assert [p.hold for p in seen] == [True] * 7 + [False]   # review (2) + VLA inference (5)
        assert reply["observation"]["control_step"] == 1 and backend.control_step == 10
        assert reply["observation"]["steps_remaining"] == 200 - 10   # the budget is the true one
        for _ in range(3):                                      # the rest of the accepted chunk
            set_gap(backend, 0.01)
            _, seen = run_step(backend, JOINT)
            assert [p.hold for p in seen] == [False]            # a chunk is charged once
        assert backend.control_step == 2 + 7 + 1 + 3 and backend.agent_step == 4
        first, second = backend.charges[0], backend.charges[1]
        assert (first["op"], first["decisions"], first["hold_steps_executed"]) == ("vla_propose", 1, 2)
        assert (second["op"], second["vla_calls"], second["hold_steps_executed"]) == ("step", 1, 7)
        assert abs(second["charged_vla_s"] - 0.2) < 1e-9 and abs(second["charged_think_s"] - 0.08) < 1e-9
    finally:
        backend.close()


def test_vla_inference_can_be_left_uncharged_or_measured(reference, robot, tmp_path, monkeypatch):
    backend = make(reference, robot, tmp_path,
                   {"mode": "fixed", "latency_s": 0.08, "charge_vla_inference": False})
    with_fake_vla(backend, monkeypatch, inference_s=0.3)
    try:
        run_request(backend, op="vla_propose", subgoal="pick")
        set_gap(backend, 5.0)
        _, seen = run_step(backend, JOINT)
        assert [p.hold for p in seen] == [True, True, False]    # review only
        assert backend.charges[-1]["vla_wall_s"] >= 0.3 and backend.charges[-1]["charged_vla_s"] == 0.0
    finally:
        backend.close()


def test_scaled_mode_charges_measured_vla_time(reference, robot, tmp_path, monkeypatch):
    backend = make(reference, robot, tmp_path, {"mode": "scaled", "alpha": 1.0})
    with_fake_vla(backend, monkeypatch, inference_s=0.2)        # 0.2 s = 5 steps at 25 Hz
    try:
        run_request(backend, op="vla_propose", subgoal="pick")
        set_gap(backend, 0.0)
        _, seen = run_step(backend, JOINT)
        assert 5 <= sum(p.hold for p in seen) <= 7 and not seen[-1].hold
    finally:
        backend.close()


def test_thinking_is_charged_before_finish(reference, robot, tmp_path):
    backend = make(reference, robot, tmp_path, {"mode": "fixed", "latency_s": 0.08})
    try:
        set_gap(backend, 5.0)
        seen = []
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(backend.request, op="finish")
            while not future.done():
                try:
                    pending = backend.next_action(timeout=0.05)
                except Exception:
                    continue
                seen.append(pending)
                backend.acknowledge(pending.request_id, observation(), terminated=pending.kind == "finish")
            future.result(timeout=2)
        assert [(p.kind, p.hold) for p in seen] == [("joint", True), ("joint", True), ("finish", False)]
    finally:
        backend.close()


@pytest.mark.parametrize("bad", [{"mode": "fixed", "vla_latency_s": -1},
                                 {"mode": "fixed", "charge_vla_inference": "yes"}])
def test_vla_clock_options_are_validated(reference, robot, tmp_path, bad):
    with pytest.raises(ValueError):
        make(reference, robot, tmp_path, bad)


def test_vendored_clock_matches_the_source_of_truth():
    here = Path(__file__).resolve()
    vendored = here.parents[5] / "robots/robodojo/agents/submission/running_clock.py"
    source = here.parents[7] / "src/running_clock/clock.py"
    if not source.exists():
        pytest.skip("not inside the parent repository")
    assert vendored.read_bytes() == source.read_bytes()
