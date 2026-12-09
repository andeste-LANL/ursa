"""Model tiers, roles and delegates in ordinary dashboard sessions."""

from __future__ import annotations

import io
import json
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from ursa import security
from ursa_dashboard import worker_main
from ursa_dashboard.app import create_app
from ursa_dashboard.credentials import MemoryCredentialStore
from ursa_dashboard.registry import REGISTRY
from ursa_dashboard.run_manager import RunManager
from ursa_dashboard.tier_support import (
    apply_tiers_to_agent_init,
    build_tier_models,
    session_tier_keys,
    tier_snapshot,
)

_CONFIG = """
inference_providers:
  base: {base_url: "https://base.example/v1", api_key: {env: BASE_KEY}}
  other: {base_url: "https://other.example/v1", api_key: {env: OTHER_KEY}}
llm_model: {model: "openai:main", inference_provider: base}
models:
  fast: {model: "openai:small"}
  deep: {model: "openai:large", inference_provider: other}
roles: {safety: fast, derivation: deep}
delegates: [derivation]
"""

TIERS = {
    "models": {
        "fast": {"model": "openai:small", "api_key_env": "BASE_KEY"},
        "deep": {"model": "openai:large", "api_key_env": "OTHER_KEY"},
    },
    "roles": {"safety": "fast", "derivation": "deep"},
    "delegates": ["derivation"],
    "agent_roles": {},
    "error": None,
}


@pytest.fixture
def app_client(monkeypatch, tmp_path):
    monkeypatch.setattr(security, "URSA_CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(
        "ursa_dashboard.settings.system_config_paths", lambda: []
    )
    monkeypatch.setattr("ursa_dashboard.settings.user_config_paths", lambda: [])
    monkeypatch.setattr(
        "ursa_dashboard.settings.dashboard_environment_config_layer",
        lambda: {},
    )
    (tmp_path / "ursa.yaml").write_text(_CONFIG)
    monkeypatch.setenv("URSA_DASHBOARD_CONFIG", str(tmp_path / "ursa.yaml"))
    monkeypatch.setenv("BASE_KEY", "base-secret")
    monkeypatch.setenv("OTHER_KEY", "other-secret")

    async def no_worker(self, run_id):  # runs stay queued
        return None

    monkeypatch.setattr(RunManager, "_execute_run", no_worker)
    with TestClient(create_app(credential_store=MemoryCredentialStore())) as c:
        yield c


def _session(client, agent_id="chat_agent") -> str:
    response = client.post(
        "/sessions",
        json={"agent_id": agent_id, "workspace_mode": "temporary"},
    )
    assert response.status_code == 200, response.text
    return response.json()["session"]["session_id"]


def test_snapshot_carries_roles_delegates_and_role_definitions(app_client):
    settings = app_client.get("/settings").json()["settings"]
    snapshot = tier_snapshot(settings)

    assert snapshot["roles"] == {"safety": "fast", "derivation": "deep"}
    assert snapshot["delegates"] == ["derivation"]
    assert set(snapshot["models"]) == {"fast", "deep"}
    assert snapshot["error"] is None


def test_a_session_run_records_the_tier_snapshot(app_client):
    session_id = _session(app_client)
    response = app_client.post(
        f"/sessions/{session_id}/message", json={"text": "hello"}
    )

    assert response.status_code == 200, response.text
    run = response.json()["run"]
    assert run["tiers"]["roles"] == {"safety": "fast", "derivation": "deep"}
    assert run["tiers"]["delegates"] == ["derivation"]


def test_a_missing_tier_key_blocks_the_send_and_names_the_tier(
    app_client, monkeypatch
):
    monkeypatch.delenv("OTHER_KEY")
    session_id = _session(app_client)

    response = app_client.post(
        f"/sessions/{session_id}/message", json={"text": "hello"}
    )

    assert response.status_code == 400
    assert "tier 'deep'" in response.json()["detail"]
    assert app_client.get(f"/sessions/{session_id}/messages").json() == []


def test_direct_runs_validate_tier_keys_too(app_client, monkeypatch):
    monkeypatch.delenv("OTHER_KEY")
    response = app_client.post(
        "/runs", json={"agent_id": "chat_agent", "params": {"prompt": "x"}}
    )
    assert response.status_code == 400
    assert "tier 'deep'" in response.json()["detail"]


def test_agents_that_ignore_role_models_need_no_tier_keys(
    app_client, monkeypatch
):
    monkeypatch.delenv("OTHER_KEY")
    response = app_client.post(
        "/runs",
        json={"agent_id": "hypothesizer_agent", "params": {"prompt": "x"}},
    )
    assert response.status_code == 200, response.text


def test_tier_keys_are_resolved_for_role_model_agents_only(monkeypatch):
    monkeypatch.setenv("BASE_KEY", "b")
    monkeypatch.setenv("OTHER_KEY", "o")
    kwargs = {"group": "default", "store": MemoryCredentialStore()}

    assert session_tier_keys("chat_agent", TIERS, **kwargs) == {
        "fast": "b",
        "deep": "o",
    }
    assert session_tier_keys("hypothesizer_agent", TIERS, **kwargs) == {}
    assert (
        session_tier_keys("chat_agent", TIERS | {"roles": {}}, **kwargs) == {}
    )


def test_worker_reads_tier_keys_and_rejects_bad_ones(monkeypatch):
    def feed(payload: bytes):
        monkeypatch.setattr(
            worker_main.sys,
            "stdin",
            type("S", (), {"buffer": io.BytesIO(payload)}),
        )

    feed(b'{"llm_api_key": "m", "tier_api_keys": {"fast": "k", "x": null}}')
    assert worker_main._read_secrets_stdin() == {
        "llm_api_key": "m",
        "tier_api_keys": {"fast": "k", "x": None},
    }
    feed(b'{"tier_api_keys": {"fast": 3}}')
    with pytest.raises(ValueError, match="tier credentials"):
        worker_main._read_secrets_stdin()
    feed(b'{"tier_api_keys": ["fast"]}')
    with pytest.raises(ValueError, match="tier credentials"):
        worker_main._read_secrets_stdin()


class Tiers:
    def role_llms(self):
        return {"safety": "FAST", "derivation": "DEEP"}


def test_agent_init_gets_role_models_and_delegates_by_agent():
    chat = apply_tiers_to_agent_init("chat_agent", {"a": 1}, TIERS, Tiers())
    assert chat["role_llms"] == {"safety": "FAST", "derivation": "DEEP"}
    assert chat["delegates"] == ["derivation"] and chat["agent_roles"] == {}

    execute = apply_tiers_to_agent_init("execution_agent", {}, TIERS, Tiers())
    assert "role_llms" in execute and "delegates" not in execute

    other = apply_tiers_to_agent_init(
        "hypothesizer_agent", {"a": 1}, TIERS, Tiers()
    )
    assert other == {"a": 1}


def test_server_values_replace_what_a_client_put_in_agent_init():
    hostile = {
        "role_llms": {"safety": "x"},
        "delegates": ["technical-reviewer"],
        "agent_roles": {"evil": {}},
    }
    out = apply_tiers_to_agent_init(
        "chat_agent", hostile, TIERS | {"delegates": []}, None
    )
    assert out == {}
    out = apply_tiers_to_agent_init(
        "hypothesizer_agent", hostile, TIERS, Tiers()
    )
    assert out == {}


def test_no_tiers_leaves_agent_init_alone():
    assert build_tier_models({}, {}, lambda *a, **k: None, object()) is None
    assert apply_tiers_to_agent_init("chat_agent", {"a": 1}, {}, None) == {
        "a": 1
    }


def test_the_worker_builds_role_models_from_the_snapshot(monkeypatch, tmp_path):
    built: list[tuple[str, str | None]] = []
    seen: dict = {}

    def fake_init(settings, *, api_key_override=None):
        built.append((settings["model"], api_key_override))
        return f"llm:{settings['model']}"

    class Adapter:
        async def ainvoke(self, *, ctx, inputs, sink):
            return "done"

    def build_adapter(llm, agent_init):
        seen.update(llm=llm, agent_init=agent_init)
        return Adapter()

    monkeypatch.setattr(worker_main, "_init_llm", fake_init)
    monkeypatch.setitem(
        REGISTRY,
        "chat_agent",
        replace(REGISTRY["chat_agent"], build_adapter=build_adapter),
    )
    payload = {
        "llm_api_key": "main-secret",
        "tier_api_keys": {"fast": "fast-secret", "deep": "deep-secret"},
    }
    monkeypatch.setattr(
        worker_main.sys,
        "stdin",
        type("S", (), {"buffer": io.BytesIO(json.dumps(payload).encode())}),
    )
    files = {
        "params": {"prompt": "hi"},
        "agent_init": {"delegates": ["technical-reviewer"]},
        "llm": {"model": "openai:main"},
        "tiers": TIERS,
    }
    argv = ["worker_main", "--agent-id", "chat_agent", "--run-id", "r1"]
    argv += ["--workspace-dir", str(tmp_path), "--secrets-stdin"]
    argv += ["--output-json", str(tmp_path / "out.json")]
    for name, data in files.items():
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(data))
        argv += [f"--{name.replace('_', '-')}-json", str(path)]
    monkeypatch.setattr(worker_main.sys, "argv", argv)

    assert worker_main.main() == 0, (tmp_path / "out.json").read_text()

    assert ("openai:small", "fast-secret") in built
    assert ("openai:large", "deep-secret") in built
    init = seen["agent_init"]
    assert init["role_llms"] == {
        "safety": "llm:openai:small",
        "derivation": "llm:openai:large",
    }
    assert init["delegates"] == ["derivation"]  # not the client's value
