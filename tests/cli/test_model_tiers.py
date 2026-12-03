from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError

from ursa.agents.base import AgentContext
from ursa.cli.config import (
    TierConfig,
    UrsaConfig,
    resolve_tiers,
    resolve_ursa_config,
)
from ursa.cli.runtime import HITL

PROVIDERS = {"gw": {"base_url": "https://gw.example/v1"}}
MAIN = {
    "model": "openai:main-model",
    "inference_provider": "gw",
    "reasoning_effort": "high",
    "profile": {"max_input_tokens": 1000},
}


def _config(**overrides) -> UrsaConfig:
    values = {
        "inference_providers": PROVIDERS,
        "llm_model": MAIN,
        "models": {
            "fast": {"model": "openai:small-model", "reasoning_effort": "low"}
        },
        "roles": {"safety": "fast"},
    }
    return UrsaConfig.model_validate(values | overrides)


def test_tier_inherits_endpoint_but_not_model_specific_fields():
    tier = resolve_tiers(resolve_ursa_config(_config()))["fast"]

    assert tier.model == "small-model"
    assert tier.model_provider == "openai"
    assert tier.inference_provider == "gw"
    assert tier.base_url == "https://gw.example/v1"
    assert tier.model_extra == {"reasoning_effort": "low"}  # no profile


def test_tier_endpoint_override_replaces_inherited_endpoint():
    config = _config(
        models={
            "fast": {"model": "openai:small-model", "base_url": "https://o/v1"}
        }
    )
    tier = resolve_tiers(config)["fast"]

    assert tier.base_url == "https://o/v1"
    assert tier.inference_provider is None


def test_tier_can_opt_out_of_inheriting_a_field():
    config = _config(
        models={"fast": {"model": "openai:small-model", "ssl_verify": False}}
    )

    assert resolve_tiers(config)["fast"].ssl_verify is False


def test_resolution_is_idempotent_and_does_not_write_back():
    config = _config()
    first = resolve_ursa_config(config)
    second = resolve_ursa_config(first)

    assert first.models == config.models == second.models
    assert resolve_tiers(first)["fast"] == resolve_tiers(second)["fast"]
    assert resolve_tiers(config)["fast"].base_url == "https://gw.example/v1"


def test_unknown_tier_in_roles_is_an_error():
    with pytest.raises(ValidationError, match="unknown tier 'nope'"):
        _config(roles={"safety": "nope"})


def test_standard_tier_is_reserved_but_usable_in_roles():
    with pytest.raises(ValidationError, match="reserved"):
        _config(models={"standard": {"model": "openai:x"}})
    assert _config(roles={"safety": "standard"}).roles == {"safety": "standard"}


def test_unknown_inference_provider_in_tier_is_an_error():
    with pytest.raises(ValidationError, match="unknown inference_provider"):
        _config(
            models={
                "fast": {"model": "openai:h", "inference_provider": "missing"}
            }
        )


def test_tier_rejects_base_url_with_inference_provider():
    with pytest.raises(ValidationError, match="cannot both"):
        TierConfig.model_validate({
            "model": "x",
            "base_url": "https://a",
            "inference_provider": "gw",
        })


def test_tier_on_its_own_endpoint_does_not_inherit_the_main_key():
    providers = {
        "gw": {"base_url": "https://gw.example/v1", "api_key": {"env": "GW"}},
        "other": {
            "base_url": "https://other.example/v1",
            "api_key": {"env": "OTHER"},
        },
    }
    main = MAIN | {"api_key": {"env": "GW"}}  # explicit, as the dashboard does
    config = _config(
        inference_providers=providers,
        llm_model=main,
        models={
            "same": {"model": "openai:a"},
            "provider": {"model": "openai:b", "inference_provider": "other"},
            "url": {"model": "openai:c", "base_url": "https://u.example/v1"},
            "keyed": {
                "model": "openai:d",
                "inference_provider": "other",
                "api_key": {"env": "OWN"},
            },
        },
        roles={},
    )
    tiers = resolve_tiers(resolve_ursa_config(config))

    assert tiers["same"].api_key_env == "GW"
    assert tiers["provider"].api_key_env == "OTHER"
    assert tiers["url"].api_key_env is None
    assert tiers["keyed"].api_key_env == "OWN"


def test_tier_without_model_fails_at_resolution():
    config = _config(models={"fast": {"reasoning_effort": "low"}})

    with pytest.raises(ValueError, match="models.fast must set 'model'"):
        resolve_ursa_config(config)


def test_tier_literal_secret_is_rejected_on_save():
    config = _config(
        models={
            "fast": {"model": "openai:small-model", "api_key": "sk-literal"}
        }
    )

    with pytest.raises(ValueError, match="Literal secrets"):
        config.editable_values()


def test_tier_merge_keeps_endpoint_exclusive():
    base = TierConfig.model_validate({"model": "a", "inference_provider": "gw"})
    merged = base.model_merge({"base_url": "https://x/v1"})

    assert merged.base_url == "https://x/v1"
    assert merged.inference_provider is None
    back = merged.model_merge({"inference_provider": "gw"})
    assert back.inference_provider == "gw" and back.base_url is None


def test_no_tiers_configured_changes_nothing():
    config = UrsaConfig.model_validate({
        "llm_model": MAIN,
        "inference_providers": PROVIDERS,
    })

    assert config.models == {} and config.roles == {}
    assert resolve_tiers(config) == {}


def test_context_llm_for_falls_back_to_main():
    main, safety = MagicMock(name="main"), MagicMock(name="safety")
    kwargs = dict(llm=main, workspace=".", agent_name="a", group="g", den=None)

    assert AgentContext(**kwargs).llm_for("safety") is main
    ctx = AgentContext(**kwargs, role_llms={"safety": safety})
    assert ctx.llm_for("safety") is safety
    assert ctx.llm_for("other") is main


@pytest.fixture(autouse=True)
def _no_provider_validation(monkeypatch):
    monkeypatch.setattr(
        "ursa.cli.runtime.validate_model_provider", lambda _c, _t: None
    )
    monkeypatch.setattr(
        "ursa.util.tiers.validate_model_provider", lambda _c, _t: None
    )


@pytest.fixture
def built_models(monkeypatch):
    """Record each model `init_chat_model` is asked to build."""
    built = []

    def fake_init(**kwargs):
        model = MagicMock(name=kwargs["model"])
        model.bind.return_value = model
        built.append(kwargs)
        return model

    monkeypatch.setattr("langchain.chat_models.init_chat_model", fake_init)
    return built


async def test_hitl_builds_role_models_and_shares_them_per_tier(
    tmp_path, built_models
):
    config = _config(
        workspace=tmp_path,
        roles={"safety": "fast", "summary": "fast", "x": "standard"},
    )
    hitl = HITL(config)
    try:
        hitl.model  # the main model is built before the tiers
        assert sorted(hitl.role_llms) == ["safety", "summary"]
        assert hitl.role_llms["safety"] is hitl.role_llms["summary"]
        assert [k["model"] for k in built_models] == [
            "main-model",
            "small-model",
        ]
    finally:
        await hitl.aclose()


async def test_hitl_without_roles_builds_no_role_models(tmp_path, built_models):
    hitl = HITL(UrsaConfig(workspace=tmp_path))
    try:
        assert hitl.role_llms == {}
    finally:
        await hitl.aclose()


async def test_reconfigure_model_rebuilds_tiers_on_new_endpoint(
    tmp_path, built_models
):
    config = _config(
        workspace=tmp_path,
        inference_providers=PROVIDERS | {"other": {"base_url": "https://o/v1"}},
    )
    hitl = HITL(config)
    try:
        before = hitl.role_llms["safety"]
        await hitl.reconfigure_model("openai:large-model", "other")

        assert hitl.role_llms["safety"] is not before
        assert built_models[-1]["model"] == "small-model"
        assert built_models[-1]["base_url"] == "https://o/v1"
        assert hitl.role_llm_error is None
    finally:
        await hitl.aclose()


async def test_reconfigure_model_survives_tier_failure(
    tmp_path, built_models, monkeypatch
):
    hitl = HITL(_config(workspace=tmp_path))
    try:
        monkeypatch.setattr(
            "ursa.util.tiers.validate_model_provider",
            MagicMock(side_effect=ValueError("tier down")),
        )
        await hitl.reconfigure_model("openai:large-model", "gw")

        assert hitl.config.llm_model.model == "large-model"
        assert hitl.role_llms == {}
        assert "tier down" in hitl.role_llm_error
    finally:
        await hitl.aclose()


async def test_a_tier_that_cannot_be_built_fails_when_first_needed(
    tmp_path, built_models, monkeypatch
):
    monkeypatch.setattr(
        "ursa.util.tiers.validate_model_provider",
        MagicMock(side_effect=ValueError("no key for small-model")),
    )
    hitl = HITL(_config(workspace=tmp_path))
    try:
        with pytest.raises(ValueError, match="no key for small-model"):
            hitl.role_llms
    finally:
        await hitl.aclose()


def test_setup_retarget_follows_provider_rename_for_tiers():
    from ursa.cli.setup.config import replace_inference_providers

    config = _config(
        models={
            "fast": {"model": "openai:small-model", "inference_provider": "gw"}
        }
    )
    providers = {"gw2": config.inference_providers["gw"]}
    updated = replace_inference_providers(
        config, providers, renamed={"gw": "gw2"}
    )

    assert updated.models["fast"].inference_provider == "gw2"
    assert updated.llm_model.inference_provider == "gw2"


_ROLE = {"description": "d", "prompt": "p", "tools": ["read_file"]}


def test_agent_roles_and_delegates_validate():
    config = _config(
        agent_roles={"scribe": _ROLE},
        delegates=["scribe", "derivation"],
    )
    assert config.delegates == ["scribe", "derivation"]
    assert config.agent_roles["scribe"].max_turns == 40


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"delegates": ["ghost"]}, "unknown role 'ghost'"),
        ({"delegates": ["derivation", "derivation"]}, "duplicates"),
        ({"agent_roles": {"safety": _ROLE}}, "reserved"),
        ({"agent_roles": {"delegate": _ROLE}}, "reserved"),
        ({"agent_roles": {"Bad Name": _ROLE}}, "invalid role name"),
        ({"agent_roles": {"x": _ROLE | {"tools": ["delegate"]}}}, "nesting"),
        ({"agent_roles": {"x": _ROLE | {"max_turns": 0}}}, "max_turns"),
        (
            {"agent_roles": {"x": {"prompt": "p", "tools": ["a"]}}},
            "description",
        ),
    ],
)
def test_bad_agent_roles_are_rejected(overrides, message):
    with pytest.raises(ValidationError, match=message):
        _config(**overrides)


def test_unknown_role_in_roles_warns_once_on_resolve(caplog):
    config = _config(roles={"safety": "fast", "derivaton": "fast"})
    with caplog.at_level("WARNING", logger="ursa.cli.config"):
        resolve_ursa_config(config)

    warnings = [r.getMessage() for r in caplog.records]
    assert any("roles.derivaton" in w for w in warnings)
    assert not any("roles.safety" in w for w in warnings)


def test_user_defined_role_name_is_known_to_roles(caplog):
    config = _config(agent_roles={"scribe": _ROLE}, roles={"scribe": "fast"})
    with caplog.at_level("WARNING", logger="ursa.cli.config"):
        resolve_ursa_config(config)
    assert not caplog.records


async def test_hitl_passes_delegates_to_chat_agent_only_when_set(
    tmp_path, built_models
):
    plain = HITL(UrsaConfig(workspace=tmp_path))
    enabled = HITL(
        UrsaConfig(
            workspace=tmp_path,
            agent_roles={"scribe": _ROLE},
            delegates=["scribe"],
        )
    )
    try:
        assert "delegates" not in plain.agents["chat"].config
        assert enabled.agents["chat"].config["delegates"] == ["scribe"]
        assert "scribe" in enabled.agents["chat"].config["agent_roles"]
        assert "delegates" not in enabled.agents["execute"].config
    finally:
        await plain.aclose()
        await enabled.aclose()
