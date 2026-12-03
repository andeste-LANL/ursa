"""Model tiers and roles in agent team, symposium and Elo environments."""

from __future__ import annotations

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from ursa.cli.config import STANDARD_TIER, ChatModelConfig, UrsaConfig
from ursa.environments import (
    AgentEloEnvironment,
    AgentSymposiumConfig,
    AgentSymposiumEnvironment,
    AgentTeamConfig,
    AgentTeamEnvironment,
)
from ursa.environments.config import make_llm
from ursa.util import tiers as tiers_module
from ursa.util.tiers import TierModels, tier_models_from

RECORDING = "tests.environments.test_environments.RecordingMember"


class ToolFake(FakeListChatModel):
    def bind_tools(self, tools, *, tool_choice=None, **kwargs):
        return self


def _llm(tag: str) -> ToolFake:
    return ToolFake(responses=[tag])


class FakeTiers:
    """Stands in for `TierModels` with prebuilt models."""

    def __init__(self, models, roles):
        self.models = models
        self.roles = roles

    def get(self, name):
        if name == STANDARD_TIER:
            return None
        if name not in self.models:
            raise ValueError(f"Unknown model tier '{name}'")
        return self.models[name]

    def role_llms(self):
        return {role: self.models[tier] for role, tier in self.roles.items()}


@pytest.fixture
def tiers():
    return FakeTiers(
        {"fast": _llm("fast"), "deep": _llm("deep")},
        {"safety": "fast", "technical-reviewer": "deep"},
    )


def test_make_llm_resolves_a_tier_name(tiers):
    default = _llm("default")
    assert make_llm(default, "fast", tiers) is tiers.models["fast"]
    assert make_llm(default, STANDARD_TIER, tiers) is default
    assert make_llm(default, None, tiers) is default


def test_make_llm_rejects_unknown_or_unconfigured_tier(tiers):
    default = _llm("default")
    with pytest.raises(ValueError, match="Unknown model tier"):
        make_llm(default, "huge", tiers)
    with pytest.raises(ValueError, match="no tiers are configured"):
        make_llm(default, "fast", None)
    # The standard tier is the default model even without tiers.
    assert make_llm(default, STANDARD_TIER, None) is default


def test_team_members_get_their_tier_model_and_role_models(tmp_path, tiers):
    team = AgentTeamEnvironment(
        llm=_llm("default"),
        name="tiered_team",
        workspace=tmp_path,
        persist_members=False,
        tiers=tiers,
        pi={"name": "pi", "agent": "ExecutionAgent", "model": "deep"},
        members=[
            {"name": "helper", "agent": "ExecutionAgent", "model": "fast"},
            {"name": "plain", "agent": "ExecutionAgent"},
        ],
    )

    assert team.pi.role_llms.keys() == {"safety", "technical-reviewer"}
    assert team.members["helper"].role_llms.keys() == team.pi.role_llms.keys()
    assert team.members["plain"].role_llms.keys() == team.pi.role_llms.keys()
    assert team.pi.llm is not team.members["helper"].llm


def test_members_without_tiers_have_no_role_models(tmp_path):
    team = AgentTeamEnvironment(
        llm=_llm("default"), name="plain_team", persist_members=False
    )
    assert team.pi.role_llms == {}


def test_a_member_config_can_set_its_own_role_models(tmp_path, tiers):
    own = {"safety": _llm("own")}
    team = AgentTeamEnvironment(
        llm=_llm("default"),
        name="own_roles",
        persist_members=False,
        tiers=tiers,
        pi={
            "name": "pi",
            "agent": "ExecutionAgent",
            "config": {"role_llms": own},
        },
    )
    assert team.pi.role_llms.keys() == {"safety"}


def test_unknown_tier_in_a_member_fails_at_construction(tmp_path, tiers):
    with pytest.raises(ValueError, match="Unknown model tier"):
        AgentTeamEnvironment(
            llm=_llm("default"),
            name="bad_tier",
            persist_members=False,
            tiers=tiers,
            members=[{"name": "m", "agent": RECORDING, "model": "huge"}],
        )


def test_symposium_passes_tiers_to_members_and_nested_teams(tmp_path, tiers):
    env = AgentSymposiumEnvironment(
        llm=_llm("default"),
        name="tiered_symposium",
        workspace=tmp_path,
        persist_members=False,
        tiers=tiers,
        organizer={"name": "organizer", "agent": "ChatAgent", "model": "deep"},
        members=[
            {"name": "solo", "agent": "ExecutionAgent", "model": "fast"},
            {
                "name": "nested",
                "agent": "AgentTeamEnvironment",
                "config": {
                    "pi": {
                        "name": "lead",
                        "agent": "ExecutionAgent",
                        "model": "deep",
                    },
                    "members": [],
                },
            },
        ],
    )
    nested = env.members["nested"]
    assert env.members["solo"].role_llms.keys() == {
        "safety",
        "technical-reviewer",
    }
    assert nested.tiers is tiers
    assert nested.pi.role_llms.keys() == {"safety", "technical-reviewer"}


def test_elo_members_accept_tier_names(tmp_path, tiers):
    env = AgentEloEnvironment(
        llm=_llm("default"),
        name="tiered_elo",
        workspace=tmp_path,
        persist_members=False,
        tiers=tiers,
        members=[
            {"name": "a", "agent": "ExecutionAgent", "model": "fast"},
            {"name": "b", "agent": "ExecutionAgent", "model": "deep"},
        ],
    )
    assert env.members["a"].role_llms.keys() == {
        "safety",
        "technical-reviewer",
    }


def test_tier_names_survive_config_loading():
    team = AgentTeamConfig.from_mapping({
        "name": "t",
        "pi": {"name": "pi", "model": "deep"},
        "members": [{"name": "m", "model": "fast"}],
    })
    assert team.pi.model == "deep"
    assert team.members[0].model == "fast"

    symposium = AgentSymposiumConfig.from_mapping({
        "name": "s",
        "organizer": {"name": "o", "model": "deep"},
        "members": [{"name": "m", "model": "fast"}],
    })
    assert symposium.organizer.model == "deep"


# -- TierModels -----------------------------------------------------------


def _ursa_config(**overrides) -> UrsaConfig:
    values = {
        "inference_providers": {
            "base": {"base_url": "https://base.example/v1"},
            "other": {"base_url": "https://other.example/v1"},
        },
        "llm_model": {
            "model": "openai:main-model",
            "inference_provider": "base",
        },
        "models": {
            "fast": {"model": "openai:small-model"},
            "deep": {
                "model": "openai:large-model",
                "inference_provider": "other",
            },
            "unused": {"model": "openai:never"},
        },
        "roles": {
            "safety": "fast",
            "technical-reviewer": "deep",
            "derivation": STANDARD_TIER,
        },
    }
    return UrsaConfig.model_validate(values | overrides).resolve()


@pytest.fixture
def built(monkeypatch):
    """Record each tier that is actually built."""
    seen: list[ChatModelConfig] = []

    def fake_init(self):
        seen.append(self)
        return _llm(self.model)

    monkeypatch.setattr(ChatModelConfig, "init_chat_model", fake_init)
    monkeypatch.setattr(
        tiers_module, "validate_model_provider", lambda *a: None
    )
    return seen


def test_tier_models_build_lazily_and_cache(built):
    tiers = TierModels.from_config(_ursa_config(), group="default")
    assert built == []

    fast = tiers.get("fast")
    assert tiers.get("fast") is fast
    assert [c.model for c in built] == ["small-model"]
    assert tiers.get(STANDARD_TIER) is None


def test_tier_models_follow_main_endpoint_unless_overridden(built):
    tiers = TierModels.from_config(_ursa_config(), group="default")
    tiers.get("fast")
    tiers.get("deep")
    endpoints = {c.model: c.base_url for c in built}

    assert endpoints == {
        "small-model": "https://base.example/v1",
        "large-model": "https://other.example/v1",
    }


def test_role_llms_skip_standard_and_unused_tiers(built):
    tiers = TierModels.from_config(_ursa_config(), group="default")
    roles = tiers.role_llms()

    assert roles.keys() == {"safety", "technical-reviewer"}
    assert sorted(c.model for c in built) == [
        "large-model",
        "small-model",
    ]  # not "never"


def test_unknown_tier_lists_known_ones(built):
    tiers = TierModels.from_config(_ursa_config(), group="default")
    with pytest.raises(ValueError, match="Known tiers: standard, fast, deep"):
        tiers.get("huge")


def test_tier_models_from_is_none_without_tiers():
    assert tier_models_from(_ursa_config(models={}, roles={})) is None
    assert tier_models_from(_ursa_config()) is not None
