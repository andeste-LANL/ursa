"""Model tiers and roles in the dashboard: settings, credentials, worker."""

from __future__ import annotations

import io
import json

import pytest

from ursa import security
from ursa_dashboard import environment_worker_main
from ursa_dashboard.credentials import (
    CredentialConfigurationError,
    MemoryCredentialStore,
)
from ursa_dashboard.environment_run_manager import (
    EnvironmentRunManager,
    EnvironmentRunManagerConfig,
    _member_tier_names,
    validate_environment_launch,
)
from ursa_dashboard.settings import DashboardConfigResolver, GlobalSettings

_CONFIG = """
inference_providers:
  base: {base_url: "https://base.example/v1", api_key: {env: BASE_KEY}}
  other: {base_url: "https://other.example/v1", api_key: {env: OTHER_KEY}}
llm_model: {model: "openai:main-model", inference_provider: base}
models:
  fast: {model: "openai:small-model"}
  deep: {model: "openai:large-model", inference_provider: other,
         reasoning_effort: high}
roles: {safety: fast, technical-reviewer: deep}
"""


@pytest.fixture
def resolver(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "ursa_dashboard.settings.system_config_paths", lambda: []
    )
    monkeypatch.setattr("ursa_dashboard.settings.user_config_paths", lambda: [])
    monkeypatch.setattr(
        "ursa_dashboard.settings.dashboard_environment_config_layer",
        lambda: {},
    )

    def make(text: str = _CONFIG) -> DashboardConfigResolver:
        path = tmp_path / "ursa.yaml"
        path.write_text(text)
        return DashboardConfigResolver(group="default", explicit_config=path)

    return make


def test_settings_carry_tiers_with_their_own_credentials(resolver):
    settings, _ = resolver().resolve(GlobalSettings())

    assert settings.tiers_error is None
    assert settings.roles == {"safety": "fast", "technical-reviewer": "deep"}
    fast, deep = settings.models["fast"], settings.models["deep"]
    assert (fast.model, fast.api_key_env) == ("openai:small-model", "BASE_KEY")
    assert fast.base_url == "https://base.example/v1"
    # The tier's own provider brings its own key, not the main model's.
    assert (deep.model, deep.api_key_env) == ("openai:large-model", "OTHER_KEY")
    assert deep.base_url == "https://other.example/v1"
    assert deep.model_kwargs["reasoning_effort"] == "high"
    assert settings.llm.api_key_env == "BASE_KEY"


def test_settings_without_tiers_have_none(resolver):
    settings, _ = resolver(
        "llm_model: {model: 'openai:main-model', credential_source: none}\n"
    ).resolve(GlobalSettings())

    assert settings.models == {} and settings.roles == {}


def test_a_bad_tier_is_reported_without_breaking_settings(resolver):
    bad = _CONFIG.replace("fast: {model:", "fast: {reasoning_effort: low, x:")
    settings, _ = resolver(bad).resolve(GlobalSettings())

    assert settings.models == {}
    assert "models.fast must set 'model'" in settings.tiers_error
    assert settings.roles  # kept, so a run that needs tiers can say why
    assert settings.llm.model == "openai:main-model"


def test_member_tier_names_are_found_at_any_depth():
    config = {
        "pi": {"name": "pi", "model": "deep"},
        "members": [
            {"name": "a", "model": {"model": "openai:x"}},
            {
                "name": "nested",
                "config": {"members": [{"name": "b", "model": "fast"}]},
            },
        ],
    }
    assert _member_tier_names(config) == {"deep", "fast"}


def test_launch_accepts_tier_names_as_member_models(monkeypatch, tmp_path):
    monkeypatch.setattr(security, "URSA_CACHE_DIR", tmp_path / "ursa")
    launch = validate_environment_launch(
        "agent_team",
        "name: t\npi: {name: pi, model: deep}\n"
        "members: [{name: a, agent: ChatAgent, model: fast}]\n",
        group="default",
    )
    assert launch.config.pi.model == "deep"
    assert launch.config.members[0].model == "fast"


def _manager(tmp_path, monkeypatch):
    monkeypatch.setattr(security, "URSA_CACHE_DIR", tmp_path / "ursa")
    return EnvironmentRunManager(
        group="default",
        credential_store=MemoryCredentialStore(),
        config=EnvironmentRunManagerConfig(concurrency=0),
    )


def _tiers(resolver):
    settings, _ = resolver().resolve(GlobalSettings())
    return {
        "models": {n: m.model_dump() for n, m in settings.models.items()},
        "roles": settings.roles,
        "error": settings.tiers_error,
    }


def test_credentials_resolve_only_the_tiers_a_run_uses(
    tmp_path, monkeypatch, resolver
):
    manager = _manager(tmp_path, monkeypatch)
    monkeypatch.setenv("BASE_KEY", "base-secret")
    monkeypatch.setenv("OTHER_KEY", "other-secret")
    llm = {"model": "openai:main-model", "credential_source": "none"}

    secrets = manager._resolve_credentials(
        llm=llm, config_mapping={}, tiers=_tiers(resolver)
    )
    assert secrets["tier_api_keys"] == {
        "fast": "base-secret",
        "deep": "other-secret",
    }

    only_fast = _tiers(resolver)
    only_fast["roles"] = {"safety": "fast"}
    secrets = manager._resolve_credentials(
        llm=llm, config_mapping={}, tiers=only_fast
    )
    assert secrets["tier_api_keys"] == {"fast": "base-secret"}

    no_roles = _tiers(resolver) | {"roles": {}}
    assert (
        manager._resolve_credentials(
            llm=llm, config_mapping={}, tiers=no_roles
        )["tier_api_keys"]
        == {}
    )


def test_member_models_make_their_tier_used(tmp_path, monkeypatch, resolver):
    manager = _manager(tmp_path, monkeypatch)
    monkeypatch.setenv("OTHER_KEY", "other-secret")
    tiers = _tiers(resolver) | {"roles": {}}

    keys = manager._resolve_tier_keys(
        config_mapping={"members": [{"name": "a", "model": "deep"}]},
        tiers=tiers,
    )
    assert keys == {"deep": "other-secret"}


def test_credential_problems_name_the_tier(tmp_path, monkeypatch, resolver):
    manager = _manager(tmp_path, monkeypatch)
    monkeypatch.setenv("BASE_KEY", "base-secret")
    monkeypatch.delenv("OTHER_KEY", raising=False)
    tiers = _tiers(resolver)

    with pytest.raises(CredentialConfigurationError, match="tier 'deep'"):
        manager._resolve_tier_keys(config_mapping={}, tiers=tiers)
    with pytest.raises(
        CredentialConfigurationError, match="Unknown model tier"
    ):
        manager._resolve_tier_keys(
            config_mapping={"members": [{"name": "a", "model": "huge"}]},
            tiers=tiers | {"roles": {}},
        )
    with pytest.raises(CredentialConfigurationError, match="misconfigured"):
        manager._resolve_tier_keys(
            config_mapping={}, tiers={"roles": {"safety": "fast"}, "error": "x"}
        )


def test_worker_reads_tier_keys_from_stdin(monkeypatch):
    payload = {"llm_api_key": "m", "tier_api_keys": {"fast": "k", "x": None}}
    monkeypatch.setattr(
        "sys.stdin",
        type("S", (), {"buffer": io.BytesIO(json.dumps(payload).encode())}),
    )
    secrets = environment_worker_main._read_secrets_stdin()
    assert secrets["tier_api_keys"] == {"fast": "k", "x": None}

    monkeypatch.setattr(
        "sys.stdin",
        type("S", (), {"buffer": io.BytesIO(b'{"tier_api_keys": {"a": 1}}')}),
    )
    with pytest.raises(ValueError, match="tier credentials"):
        environment_worker_main._read_secrets_stdin()


def test_worker_builds_tiers_lazily_with_resolved_keys(monkeypatch, resolver):
    built = []

    def fake_init(settings, *, api_key_override):
        built.append((settings["model"], api_key_override))
        return f"llm:{settings['model']}"

    monkeypatch.setattr(environment_worker_main, "_init_llm", fake_init)
    tiers = environment_worker_main._build_tiers(
        _tiers(resolver), {"fast": "base-secret"}
    )

    assert built == []
    assert tiers.get("fast") == "llm:openai:small-model"
    assert built == [("openai:small-model", "base-secret")]
    assert tiers.role_llms().keys() == {"safety", "technical-reviewer"}
    assert environment_worker_main._build_tiers({}, {}) is None


def test_settings_api_reports_tiers_read_only(monkeypatch, tmp_path, resolver):
    from fastapi.testclient import TestClient

    from ursa_dashboard.app import create_app

    resolver()  # patches the config layers
    monkeypatch.setattr(security, "URSA_CACHE_DIR", tmp_path / "ursa")
    monkeypatch.setenv("URSA_DASHBOARD_GROUP", "default")
    monkeypatch.setenv("URSA_DASHBOARD_CONFIG", str(tmp_path / "ursa.yaml"))

    with TestClient(create_app(credential_store=MemoryCredentialStore())) as c:
        settings = c.get("/settings").json()["settings"]
        assert settings["roles"]["safety"] == "fast"
        assert settings["models"]["deep"]["model"] == "openai:large-model"
        assert settings["tiers_error"] is None
        assert "Model tiers and roles" in c.get("/ui").text

        # Saving settings never writes the derived tiers to the dashboard file.
        c.patch("/settings", json={"patch": {"llm": {"model": "openai:x"}}})

    saved = json.loads(
        (
            tmp_path
            / "ursa"
            / "default"
            / "dashboard"
            / "_meta"
            / "settings.json"
        ).read_text()
    )
    assert saved["models"] == {} and saved["roles"] == {}
    assert saved["tiers_error"] is None
