"""Editing model tiers, roles and delegates through /user-config."""

from __future__ import annotations

import yaml

from tests.dashboard import test_user_config as base

# Reuse the fixture of the user config tests.
config_client = base.config_client
edit_payload = base.edit_payload

ROLE_FILE = """---
description: Checks a patch for off-by-one errors.
tools: [read_file]
tier: fast
---
You review patches.
"""


def payload(client, **extra):
    return edit_payload(client) | extra


def two_tiers():
    return {
        "fast": {
            "model": "openai:small",
            "options": {"reasoning_effort": "low"},
        },
        "deep": {
            "model": "openai:large",
            "endpoint": "provider",
            "inference_provider": "openai",
        },
    }


def test_tiers_roles_and_delegates_round_trip(config_client):
    client, path, _ = config_client
    body = payload(
        client,
        models=two_tiers(),
        roles={"safety": "fast", "derivation": "deep"},
        delegates=["derivation"],
    )
    response = client.put("/user-config", json=body)
    assert response.status_code == 200, response.text

    saved = yaml.safe_load(path.read_text())
    assert saved["models"]["fast"] == {
        "model": "openai:small",
        "reasoning_effort": "low",
    }
    assert saved["models"]["deep"]["inference_provider"] == "openai"
    assert saved["roles"] == {"safety": "fast", "derivation": "deep"}
    assert saved["delegates"] == ["derivation"]

    described = client.get("/user-config").json()
    assert described["models"]["fast"]["endpoint"] == "inherit"
    assert described["models"]["fast"]["options"] == {"reasoning_effort": "low"}
    assert described["models"]["deep"]["endpoint"] == "provider"
    effective = described["effective"]
    assert effective["roles"] == {"safety": "fast", "derivation": "deep"}
    assert set(effective["models"]) == {"fast", "deep"}
    assert effective["tiers_error"] is None
    sources = {r["name"]: r["source"] for r in effective["role_catalog"]}
    assert sources["derivation"] == "built-in"


def test_a_client_that_does_not_send_tiers_leaves_them_alone(config_client):
    client, path, _ = config_client
    assert (
        client.put(
            "/user-config",
            json=payload(client, models=two_tiers(), roles={"safety": "fast"}),
        ).status_code
        == 200
    )
    old_client = edit_payload(client)
    old_client["llm_model"]["model"] = "openai:changed"
    assert client.put("/user-config", json=old_client).status_code == 200
    saved = yaml.safe_load(path.read_text())
    assert set(saved["models"]) == {"fast", "deep"}
    assert saved["roles"] == {"safety": "fast"}


def test_empty_values_remove_the_keys(config_client):
    client, path, _ = config_client
    client.put(
        "/user-config",
        json=payload(client, models=two_tiers(), roles={"safety": "fast"}),
    )
    response = client.put(
        "/user-config", json=payload(client, models={}, roles={}, delegates=[])
    )
    assert response.status_code == 200, response.text
    saved = yaml.safe_load(path.read_text())
    assert not {"models", "roles", "delegates"} & saved.keys()


def test_endpoint_modes_write_absent_or_explicit_null_keys(config_client):
    client, path, _ = config_client
    models = {
        "inherit": {"model": "openai:a"},
        "native": {"model": "openai:b", "endpoint": "native"},
        "own": {
            "model": "openai:c",
            "endpoint": "base_url",
            "base_url": "https://own.example/v1",
        },
    }
    response = client.put("/user-config", json=payload(client, models=models))
    assert response.status_code == 200, response.text
    saved = yaml.safe_load(path.read_text())["models"]
    assert "inference_provider" not in saved["inherit"]
    assert "base_url" not in saved["inherit"]
    assert saved["native"]["inference_provider"] is None
    assert saved["native"]["base_url"] is None
    assert saved["own"]["inference_provider"] is None
    assert saved["own"]["base_url"] == "https://own.example/v1"
    modes = {
        name: tier["endpoint"]
        for name, tier in client.get("/user-config").json()["models"].items()
    }
    assert modes == {
        "inherit": "inherit",
        "native": "native",
        "own": "base_url",
    }


def test_invalid_tier_edits_are_rejected_without_saving(config_client):
    client, path, _ = config_client
    cases = [
        {"models": {"standard": {"model": "openai:a"}}},
        {"models": {"Bad Name": {"model": "openai:a"}}},
        {"models": {"x": {"model": "openai:a", "endpoint": "provider"}}},
        {
            "models": {
                "x": {
                    "model": "openai:a",
                    "endpoint": "provider",
                    "inference_provider": "nope",
                }
            }
        },
        {
            "models": {
                "x": {"model": "openai:a", "options": {"api_key": "sk-1"}}
            }
        },
        {
            "models": {
                "x": {"model": "openai:a", "options": {"base_url": "https://z"}}
            }
        },
        {"models": {"x": {"model": "openai:a", "endpoint": "base_url"}}},
        {"models": two_tiers(), "roles": {"safety": "missing"}},
        {"models": two_tiers(), "roles": {"Bad_Role": "fast"}},
        {"delegates": ["no-such-role"]},
        {"delegates": ["derivation", "derivation"]},
    ]
    for case in cases:
        response = client.put("/user-config", json=payload(client, **case))
        assert response.status_code == 400, (case, response.text)
    assert not path.exists()


def test_a_tier_that_cannot_be_built_is_refused(config_client, monkeypatch):
    client, path, _ = config_client
    from ursa_dashboard import app as app_module  # noqa: F401

    body = payload(
        client,
        models={
            "x": {
                "model": "openai:a",
                "endpoint": "base_url",
                "base_url": "http://[::1",
            }
        },
    )
    assert client.put("/user-config", json=body).status_code == 400
    assert not path.exists()


def test_tier_credentials_survive_a_save_with_the_same_endpoint(config_client):
    client, path, _ = config_client
    path.parent.mkdir()
    path.write_text(
        yaml.safe_dump({
            "inference_providers": {
                "lab": {"base_url": "https://lab.example/v1"},
                "other": {"base_url": "https://other.example/v1"},
            },
            "llm_model": {"model": "openai:m", "inference_provider": "lab"},
            "models": {
                "deep": {
                    "model": "openai:big",
                    "inference_provider": "other",
                    "api_key": {"env": "OTHER_KEY"},
                }
            },
        })
    )
    body = payload(client)
    assert body.get("models") is None
    tier = client.get("/user-config").json()["models"]["deep"]
    assert tier["own_credentials"] is True
    tier["model"] = "openai:bigger"
    assert (
        client.put(
            "/user-config", json=payload(client, models={"deep": tier})
        ).status_code
        == 200
    )
    saved = yaml.safe_load(path.read_text())["models"]["deep"]
    assert saved["model"] == "openai:bigger"
    assert saved["api_key"] == {"env": "OTHER_KEY"}

    # Moving the tier to another provider drops the old provider's key.
    tier["inference_provider"] = "lab"
    assert (
        client.put(
            "/user-config", json=payload(client, models={"deep": tier})
        ).status_code
        == 200
    )
    assert "api_key" not in yaml.safe_load(path.read_text())["models"]["deep"]


def test_a_tier_key_does_not_follow_a_moved_main_endpoint(config_client):
    client, path, _ = config_client
    path.parent.mkdir()
    path.write_text(
        yaml.safe_dump({
            "inference_providers": {
                "lab": {"base_url": "https://lab.example/v1"},
                "other": {"base_url": "https://other.example/v1"},
            },
            "llm_model": {"model": "openai:m", "inference_provider": "lab"},
            "models": {
                "fast": {"model": "openai:s", "api_key": {"env": "LAB_KEY"}}
            },
        })
    )
    body = payload(client)
    body["llm_model"]["inference_provider"] = "other"
    body["models"] = {
        n: t for n, t in client.get("/user-config").json()["models"].items()
    }
    response = client.put("/user-config", json=body)
    assert response.status_code == 400
    assert "own API key" in response.text


def test_role_files_show_up_in_the_effective_view(
    config_client, monkeypatch, tmp_path
):
    client, _, _ = config_client
    roles = tmp_path / "role-files"
    roles.mkdir()
    (roles / "patch-checker.md").write_text(ROLE_FILE)
    (roles / "broken.md").write_text("nope")
    monkeypatch.setenv("URSA_ROLES_DIR", str(roles))
    client.put(
        "/user-config",
        json=payload(client, models=two_tiers(), roles={"safety": "fast"}),
    )
    effective = client.get("/user-config").json()["effective"]
    entry = next(
        r for r in effective["role_catalog"] if r["name"] == "patch-checker"
    )
    assert entry["source"] == "user file"
    assert entry["delegate"] is True
    assert entry["tier"] == "fast"
    assert "broken.md" in effective["role_file_problems"]


def test_delegates_may_name_a_role_file(config_client, monkeypatch, tmp_path):
    client, path, _ = config_client
    roles = tmp_path / "role-files"
    roles.mkdir()
    (roles / "patch-checker.md").write_text(ROLE_FILE)
    monkeypatch.setenv("URSA_ROLES_DIR", str(roles))
    response = client.put(
        "/user-config", json=payload(client, delegates=["patch-checker"])
    )
    assert response.status_code == 200, response.text
