"""Model tiers, roles and delegates for dashboard runs.

Sessions and environments share one path: the manager snapshots the effective
tiers into the run record, resolves each used tier's key into the worker's
stdin secret message, and the worker builds the tier models lazily.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping
from typing import TYPE_CHECKING, Any

from ursa.cli.config import STANDARD_TIER

from .credentials import (
    CredentialConfigurationError,
    CredentialStore,
    resolve_api_key,
)

if TYPE_CHECKING:
    from ursa.util.tiers import TierModels

# Agents that hand `role_llms` to the tools that use them (the `safety` model
# of run_command). Every BaseAgent accepts the argument, but the other
# registered workflows build their child agents without it.
ROLE_MODEL_AGENTS = frozenset({
    "chat_agent",
    "execution_agent",
    "planning_executor_workflow",
})
# Agents with a `delegate` tool.
DELEGATING_AGENTS = frozenset({"chat_agent"})
# Keys of `agent_init` that only the server may set from the tier snapshot.
SERVER_OWNED_INIT_KEYS = ("role_llms", "delegates", "agent_roles")


def tier_snapshot(settings: Mapping[str, Any]) -> dict[str, Any]:
    """The tier part of effective dashboard ``settings`` (no secret values)."""
    return {
        "models": dict(settings.get("models") or {}),
        "roles": dict(settings.get("roles") or {}),
        "delegates": list(settings.get("delegates") or []),
        "agent_roles": dict(settings.get("agent_roles") or {}),
        "error": settings.get("tiers_error"),
    }


def used_tier_names(
    tiers: Mapping[str, Any] | None, extra: Collection[str] = ()
) -> set[str]:
    """Non-standard tiers that roles (and ``extra`` members) refer to."""
    roles = (tiers or {}).get("roles") or {}
    return ({*roles.values(), *extra}) - {STANDARD_TIER}


def resolve_tier_keys(
    tiers: Mapping[str, Any] | None,
    *,
    used: Collection[str],
    group: str,
    store: CredentialStore,
) -> dict[str, str | None]:
    """API keys for the tiers in ``used``; fails before a run is created."""
    tiers = tiers or {}
    models = tiers.get("models") or {}
    used = sorted(set(used) - {STANDARD_TIER})
    if tiers.get("error") and used:
        raise CredentialConfigurationError(
            f"Model tiers are misconfigured: {tiers['error']}"
        )
    keys: dict[str, str | None] = {}
    for name in used:
        if name not in models:
            known = ", ".join([STANDARD_TIER, *models])
            raise CredentialConfigurationError(
                f"Unknown model tier '{name}'. Known tiers: {known}"
            )
        try:
            keys[name] = resolve_api_key(
                models[name], group=group, kind="llm", store=store
            )
        except CredentialConfigurationError as exc:
            raise CredentialConfigurationError(
                f"Model tier '{name}': {exc}"
            ) from exc
    return keys


def session_tier_keys(
    agent_id: str,
    tiers: Mapping[str, Any] | None,
    *,
    group: str,
    store: CredentialStore,
) -> dict[str, str | None]:
    """Tier keys for a single-agent run; empty for agents without role models."""
    if agent_id not in ROLE_MODEL_AGENTS:
        return {}
    return resolve_tier_keys(
        tiers, used=used_tier_names(tiers), group=group, store=store
    )


def build_tier_models(
    tiers: Mapping[str, Any],
    keys: Mapping[str, str | None],
    init_llm: Callable[..., Any],
    unset: object,
) -> TierModels | None:
    """`TierModels` over a snapshot's tier settings, or ``None`` without any."""
    from ursa.util.tiers import TierModels

    models = tiers.get("models") or {}
    if not models:
        return None

    def factory(name: str, settings: dict[str, Any]):
        def build():
            return init_llm(settings, api_key_override=keys.get(name, unset))

        return build

    return TierModels(
        {name: factory(name, cfg) for name, cfg in models.items()},
        tiers.get("roles") or {},
    )


def apply_tiers_to_agent_init(
    agent_id: str,
    agent_init: dict[str, Any],
    tiers: Mapping[str, Any] | None,
    tier_models: TierModels | None,
) -> dict[str, Any]:
    """``agent_init`` with the server's role models, delegates and roles.

    Values a client put into ``agent_init`` for these keys are dropped, so the
    run uses what the dashboard's own configuration says.
    """
    out = {
        key: value
        for key, value in agent_init.items()
        if key not in SERVER_OWNED_INIT_KEYS
    }
    tiers = tiers or {}
    if agent_id in ROLE_MODEL_AGENTS and tier_models is not None:
        role_llms = tier_models.role_llms()
        if role_llms:
            out["role_llms"] = role_llms
    if agent_id in DELEGATING_AGENTS and tiers.get("delegates"):
        out["delegates"] = list(tiers["delegates"])
        out["agent_roles"] = dict(tiers.get("agent_roles") or {})
    return out
