"""Mind2Act integration pieces: task-catalog overlay, Messages wire alias, agent RPC server."""
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
import json
import threading

import numpy as np
import pytest

SUBMISSION = Path(__file__).resolve().parents[5] / "robots/robodojo/agents/submission"


# ---- task catalog overlay -------------------------------------------------------------------------
def _overlay(tmp_path, tasks, schema=1):
    path = tmp_path / "overlay.json"
    path.write_text(json.dumps({"schema_version": schema, "tasks": tasks}))
    return path


def test_catalog_unchanged_without_overlay(monkeypatch):
    catalog = import_module("robots.robodojo.agents.submission.task_catalog")
    monkeypatch.delenv(catalog.OVERLAY_ENV, raising=False)
    index = catalog.load_task_catalog(SUBMISSION / "skillpack")
    assert index == json.loads((SUBMISSION / "skillpack/task_catalog.json").read_text())
    assert "CP01" not in index["tasks"]


def test_catalog_overlay_adds_task(monkeypatch, tmp_path):
    catalog = import_module("robots.robodojo.agents.submission.task_catalog")
    monkeypatch.setenv(catalog.OVERLAY_ENV, str(_overlay(tmp_path, {"CP01": {"base_task": "align_blocks"}})))
    index = catalog.load_task_catalog(SUBMISSION / "skillpack")
    assert index["tasks"]["CP01"] == {"base_task": "align_blocks"}
    assert len(index["tasks"]) == 55


@pytest.mark.parametrize("tasks, message", [
    ({"align_blocks": {"base_task": "align_blocks"}}, "may not change"),
    ({"CP01": {"base_task": "no_such_task"}}, "unknown base_task"),
    ({"CP01": {"base_task": "align_blocks", "extra": 1}}, "exactly a base_task"),
    ({"1bad": {"base_task": "align_blocks"}}, "Invalid overlay task name"),
    ({}, "at least one task"),
])
def test_catalog_overlay_rejects(monkeypatch, tmp_path, tasks, message):
    catalog = import_module("robots.robodojo.agents.submission.task_catalog")
    monkeypatch.setenv(catalog.OVERLAY_ENV, str(_overlay(tmp_path, tasks)))
    with pytest.raises(ValueError, match=message):
        catalog.load_task_catalog(SUBMISSION / "skillpack")


def test_catalog_overlay_used_by_every_reader(monkeypatch, tmp_path):
    catalog = import_module("robots.robodojo.agents.submission.task_catalog")
    monkeypatch.setenv(catalog.OVERLAY_ENV, str(_overlay(tmp_path, {"CP01": {"base_task": "align_blocks"}})))
    preflight = import_module("robots.robodojo.agents.submission.preflight")
    track = import_module("robots.robodojo.agents.submission.agent_track")
    profile = import_module("robots.robodojo.agents.submission.execution_profile")
    for module in (preflight, track, profile):
        assert "load_task_catalog" in Path(module.__file__).read_text()
        assert 'task_catalog.json").read_text' not in Path(module.__file__).read_text()


# ---- Claude models on the Messages route -------------------------------------------------------------
def test_supported_models_and_routes(monkeypatch):
    messages = import_module("robots.robodojo.agents.submission.anthropic_messages")
    monkeypatch.delenv(messages.EXTRA_MODELS_ENV, raising=False)
    assert {"claude-haiku-5-5", "claude-fable-5-2", messages.MODEL} <= set(messages.supported_models())
    assert messages.route_models(messages.MODEL) == messages.ROUTE_MODELS
    assert messages.route_models("claude-haiku-5-5") == ("claude-haiku-5-5",)
    monkeypatch.setenv(messages.MODEL_ENV, "claude-haiku-5-5")
    assert messages.active_model() == "claude-haiku-5-5"
    monkeypatch.setenv(messages.MODEL_ENV, "gpt-6-astra")
    assert messages.active_model() == messages.MODEL          # unchanged default for other routes
    monkeypatch.setenv(messages.EXTRA_MODELS_ENV, "claude-sonnet-5-0")
    assert "claude-sonnet-5-0" in messages.supported_models()
    monkeypatch.setenv(messages.EXTRA_MODELS_ENV, "gpt-6-astra")
    with pytest.raises(ValueError):
        messages.supported_models()


def test_beta_header_override(monkeypatch):
    messages = import_module("robots.robodojo.agents.submission.anthropic_messages")
    monkeypatch.delenv(messages.BETA_ENV, raising=False)
    assert messages.beta_header() == messages.BINDING_BETA                 # Fable route unchanged
    assert messages.beta_header(messages.ROUTE_MODELS[1]) == messages.BINDING_BETA
    assert messages.beta_header("claude-haiku-5-5") == ""                  # plain ids: no beta
    monkeypatch.setenv(messages.BETA_ENV, "")
    assert messages.beta_header() == ""
    monkeypatch.setenv(messages.BETA_ENV, "some-beta")
    assert messages.beta_header("claude-haiku-5-5") == "some-beta"


def _native_reply(model):
    return {"id": "msg_1", "type": "message", "role": "assistant", "model": model,
            "content": [{"type": "text", "text": "hi"}], "stop_reason": "end_turn",
            "usage": {"input_tokens": 1, "cache_read_input_tokens": 0,
                      "cache_creation_input_tokens": 0, "output_tokens": 1}}


@pytest.mark.parametrize("requested, returned, ok", [
    ("claude-haiku-5-5", "claude-haiku-5-5", True),
    ("claude-haiku-5-5", "claude-haiku-5-5-20261001", True),
    ("claude-haiku-5-5", "claude-fable-5-2", False),
    ("claude-fable-5-2", "claude-fable-5-2", True),
    ("claude-fable-5-2/anthropic_S/sfp", "claude-fable-5-2", True),
    ("claude-fable-5-2/anthropic_S/sfp", "claude-haiku-5-5", False),
])
def test_response_model_identity(requested, returned, ok):
    messages = import_module("robots.robodojo.agents.submission.anthropic_messages")
    request = {"model": requested, "messages": []}
    if ok:
        value, _ = messages.normalize_response(_native_reply(returned), [], {}, "0" * 64, native_request=request)
        assert value["status"] == "completed"
        assert value["model"] == (messages.MODEL if requested in messages.ROUTE_MODELS else requested)
    else:
        with pytest.raises(ValueError, match="different or missing model"):
            messages.normalize_response(_native_reply(returned), [], {}, "0" * 64, native_request=request)


def test_request_payload_names_the_configured_claude_model():
    messages = import_module("robots.robodojo.agents.submission.anthropic_messages")
    raw = {"model": "claude-haiku-5-5", "reasoning": {"effort": "xhigh"},
           "input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]}]}
    payload, _ = messages.request_to_messages(raw, {})
    assert payload["model"] == "claude-haiku-5-5"
    with pytest.raises(AssertionError):
        messages.request_to_messages(dict(raw, model="gpt-6-astra"), {})


def test_plain_claude_tools_move_top_level_anyof_into_description():
    messages = import_module("robots.robodojo.agents.submission.anthropic_messages")
    schema = {"type": "object", "properties": {"targets": {"type": "array"}, "review": {"type": "object"}},
              "anyOf": [{"required": ["targets"]}, {"required": ["review"]}]}
    tool = {"name": "mcp__robot__act", "description": "Track targets.", "input_schema": schema}
    moved = messages.provider_tool(tool)
    assert "anyOf" not in moved["input_schema"] and moved["input_schema"]["properties"] == schema["properties"]
    assert moved["description"].startswith("Track targets.") and '"anyOf"' in moved["description"]
    assert "anyOf" in tool["input_schema"]                     # the original declaration is untouched
    plain = {"name": "x", "description": "d", "input_schema": {"type": "object", "properties": {}}}
    assert messages.provider_tool(plain) is plain
    raw = {"model": "claude-haiku-5-5", "reasoning": {"effort": "xhigh"},
           "tools": [{"type": "function", "name": "act", "description": "Track targets.", "parameters": schema}],
           "input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]}]}
    payload, _ = messages.request_to_messages(raw, {})
    assert all("anyOf" not in t["input_schema"] for t in payload["tools"])
    fable, _ = messages.request_to_messages(dict(raw, model=messages.MODEL), {})
    assert "anyOf" in fable["tools"][0]["input_schema"]       # the frozen Fable route is unchanged


def test_profile_accepts_claude_model_and_rejects_others():
    fable = import_module("robots.robodojo.agents.submission.fable_profile")
    seen = []
    base = SimpleNamespace(core="CORE", transform=lambda request: (seen.append(request) or request, {}))
    profile = fable.FableCliPrefixProfile(base)
    request = {"model": "claude-haiku-5-5", "instructions": "CORE",
               "tools": [{"type": "function", "name": "x"}], "input": []}
    result, metadata = profile.transform(request)
    assert result["input"][0]["content"][0]["text"] == "CORE" and metadata["instructions_exactly_matched_pinned_core"]
    with pytest.raises(ValueError, match="unsupported model"):
        profile.transform(dict(request, model="gpt-6-astra"))


# ---- agent RPC server -----------------------------------------------------------------------------
class FakeModel:
    """Stands in for Model: a scripted queue of pending actions."""

    def __init__(self, cfg, script, trajectory_dir):
        self.cfg, self._script = cfg, list(script)
        self._step, self._pending = 0, None
        self._directory = trajectory_dir / "runtime-x"
        self._trajectory_directory = trajectory_dir
        self.observations, self.calls = [], []

    def reset(self):
        self.calls.append("reset")
        (self._directory / "agent/api").mkdir(parents=True)

    def update_obs(self, obs):
        self.observations.append(obs)
        if self._pending is not None:
            self._step += 1
            self._pending = None

    def get_action(self):
        item = self._script.pop(0)
        if item is None:
            return []
        kind, hold, action = item
        self._pending = SimpleNamespace(kind=kind, hold=hold, request_id=len(self.calls), step_index=self._step)
        self.calls.append(kind)
        return [{"_roborsi_control": "finish"}] if kind == "finish" else [action]

    def end_episode(self, obs):
        self.calls.append("end")

    def close(self):
        self.calls.append("close")

    def shutdown(self):
        self.calls.append("shutdown")


def _joint(value):
    return {"left_arm_joint_state": np.full(6, value), "left_ee_joint_state": np.array([0.5]),
            "right_arm_joint_state": np.zeros(6), "right_ee_joint_state": np.array([1.0])}


def _server(tmp_path, script, monkeypatch):
    model_module = import_module("robots.robodojo.agents.submission.model")
    # the server lowers the module-level poll; restore it for the rest of the suite
    monkeypatch.setattr(model_module, "ACTION_POLL_SECONDS", model_module.ACTION_POLL_SECONDS)
    server_module = import_module("robots.robodojo.agents.submission.mind2act_server")
    holder = {}

    def factory(cfg):
        holder["model"] = FakeModel(cfg, script, tmp_path / "traj")
        return holder["model"]

    return server_module, server_module.Mind2ActAgentServer(poll_s=0.5, model_factory=factory), holder


def test_server_sources_and_plain_actions(tmp_path, monkeypatch):
    server_module, server, holder = _server(tmp_path, [
        None, ("joint", True, _joint(0.0)), ("joint", False, _joint(0.1)),
        ("joint", False, _joint(0.2)), ("finish", False, None)], monkeypatch)
    model_module = import_module("robots.robodojo.agents.submission.model")
    assert model_module.ACTION_POLL_SECONDS == 0.5
    info = server.start_episode({"task_name": "CP01"})
    assert info["trajectory_dir"].endswith("traj") and holder["model"].calls == ["reset"]
    server.update_obs({"tick": 0})
    assert server.get_action() == {"actions": [], "meta": {"thinking": True}}
    reply = server.get_action()
    assert reply["meta"]["source"] == "background:hold" and reply["actions"][0]["left_arm_joint_state"] == [0.0] * 6
    server.update_obs({"tick": 4})
    assert server.get_action()["meta"]["source"] == "agent"
    review = tmp_path / "traj/controller/episodes/evaluation-0001/vla_review.jsonl"
    review.parent.mkdir(parents=True)
    review.write_text(json.dumps({"event": "review", "decision": "accept", "execution_mode": "stored_vla_joint"}) + "\n")
    server.update_obs({"tick": 8})
    reply = server.get_action()
    assert reply["meta"]["source"] == "vla" and reply["meta"]["acknowledged_steps"] == 2
    server.update_obs({"tick": 12})
    assert server.get_action()["actions"] == [{"_roborsi_control": "finish"}]
    assert server.status()["counts"] == {"agent": 1, "background:hold": 1, "vla": 1, "finish": 1, "other": 0, "polls": 5}
    server.end_episode({"tick": 12})
    assert server.close_episode()["closed"] is True
    server.close()
    assert holder["model"].calls[-3:] == ["end", "close", "shutdown"]


def test_get_action_reports_dispatch_hold(tmp_path, monkeypatch):
    server_module, server, holder = _server(tmp_path, [None, None], monkeypatch)
    server.start_episode({})
    server.update_obs({"tick": 0})
    assert server.get_action() == {"actions": [], "meta": {"thinking": True}}
    hold = holder["model"]._directory / "agent/dispatch_hold.json"
    hold.write_text(json.dumps({"at": 1.0, "kind": "output_retry_exhausted", "evidence": {"reason": "HTTP_429"}}))
    meta = server.get_action()["meta"]
    assert meta["thinking"] and meta["dispatch_hold"]["kind"] == "output_retry_exhausted"
    assert meta["dispatch_hold"]["reason"] == "HTTP_429"


def test_vla_chunk_ends_with_execution_row(tmp_path):
    server_module = import_module("robots.robodojo.agents.submission.mind2act_server")
    review = tmp_path / "controller/episodes/evaluation-0001/vla_review.jsonl"
    review.parent.mkdir(parents=True)
    review.write_text(json.dumps({"event": "proposal"}) + "\n")
    assert not server_module.vla_chunk_active(tmp_path)
    with review.open("a") as stream:
        stream.write(json.dumps({"event": "review", "decision": "accept", "execution_mode": "stored_vla_joint"}) + "\n")
    assert server_module.vla_chunk_active(tmp_path)
    with review.open("a") as stream:
        stream.write(json.dumps({"event": "execution", "execution_mode": "stored_vla_joint"}) + "\n")
    assert not server_module.vla_chunk_active(tmp_path)
    assert not server_module.vla_chunk_active(None)


def test_logs_return_only_complete_new_rows(tmp_path, monkeypatch):
    server_module, server, holder = _server(tmp_path, [], monkeypatch)
    server.start_episode({})
    path = holder["model"]._directory / "agent/api/requests.jsonl"
    path.write_text(json.dumps({"request_id": 1}) + "\n" + '{"request_id": 2')
    first = server.logs({})
    assert first["rows"]["model_requests"] == [{"request_id": 1}] and first["rows"]["tool_calls"] == []
    with path.open("a") as stream:
        stream.write("}\n")
    second = server.logs(first["cursors"])
    assert second["rows"]["model_requests"] == [{"request_id": 2}]
    assert first["rows"]["charges"] == [] and first["cursors"]["charges"] == 0
    backend = SimpleNamespace(charges=[{"op": "step", "hold_steps_executed": 3}])
    holder["model"]._connector = SimpleNamespace(context=SimpleNamespace(backend=backend))
    third = server.logs(second["cursors"])
    assert third["rows"]["charges"] == [{"op": "step", "hold_steps_executed": 3}] and third["cursors"]["charges"] == 1
    backend.charges.append({"op": "vla_propose"})
    assert server.logs(third["cursors"])["rows"]["charges"] == [{"op": "vla_propose"}]


def test_server_over_http_with_numpy_observation(tmp_path, monkeypatch):
    rpc = import_module("roborsi.utils.rpc")
    server_module, server, holder = _server(tmp_path, [("joint", False, _joint(0.3))], monkeypatch)
    bound = {}
    original = server._bind_and_announce

    def announce(*args, **kwargs):
        result = original(*args, **kwargs)
        bound["port"] = result.server_address[1]
        return result

    server._bind_and_announce = announce
    thread = threading.Thread(target=server.serve, kwargs=dict(transport="http", host="127.0.0.1", port=0), daemon=True)
    thread.start()
    for _ in range(100):
        if "port" in bound:
            break
        threading.Event().wait(0.05)
    client = rpc.make_rpc_client(f"http://127.0.0.1:{bound['port']}")
    client.call("start_episode", ({"task_name": "CP01"},))
    image = np.arange(12, dtype=np.uint8).reshape(2, 2, 3)
    client.call("update_obs", ({"vision": {"cam_head": {"color": image}}},))
    received = holder["model"].observations[0]["vision"]["cam_head"]["color"]
    assert received.dtype == np.uint8 and (received == image).all()
    reply = client.call("get_action")
    assert reply["actions"][0]["left_arm_joint_state"] == [0.3] * 6 and reply["meta"]["source"] == "agent"
    client.call("shutdown")
    thread.join(timeout=10)
    assert not thread.is_alive() and holder["model"].calls[-1] == "shutdown"
