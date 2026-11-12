"""Delegation role definitions: a prompt, a tool subset and a turn budget."""

import re
from functools import lru_cache
from importlib import resources

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

# Names a role cannot take: ``safety`` is the command-check model role and
# ``delegate`` is the tool itself.
RESERVED_ROLE_NAMES = frozenset({"safety", "delegate"})
MAX_TURNS_LIMIT = 200
_ROLE_NAME = re.compile(r"[a-z][a-z0-9]*(-[a-z0-9]+)*")


def check_role_name(name: str) -> str:
    if not _ROLE_NAME.fullmatch(name) or len(name) > 64:
        raise ValueError(
            f"invalid role name '{name}': use lowercase letters, digits and "
            "single hyphens, starting with a letter"
        )
    if name in RESERVED_ROLE_NAMES:
        raise ValueError(f"'{name}' is a reserved role name")
    return name


class AgentRoleConfig(BaseModel):
    """A role the chat agent can delegate a bounded job to."""

    model_config = ConfigDict(extra="forbid")

    description: str = Field(min_length=1)
    """One line shown to the chat agent so it can choose the role."""

    prompt: str = Field(min_length=1)
    """System prompt of the delegated run."""

    tools: list[str] = Field(min_length=1)
    """Names of ChatAgent tools the role may call. Never ``delegate``."""

    max_turns: int = Field(default=40, gt=0, le=MAX_TURNS_LIMIT)
    """Maximum model calls in one delegated run."""

    @field_validator("tools")
    @classmethod
    def _check_tools(cls, tools: list[str]) -> list[str]:
        if "delegate" in tools:
            raise ValueError("a role cannot use 'delegate' (no nesting)")
        if len(set(tools)) != len(tools):
            raise ValueError("tools contains duplicates")
        return tools

    @field_validator("description")
    @classmethod
    def _one_line(cls, description: str) -> str:
        return " ".join(description.split())


@lru_cache(maxsize=1)
def _load_builtin_roles() -> dict[str, AgentRoleConfig]:
    roles: dict[str, AgentRoleConfig] = {}
    folder = resources.files(__package__) / "builtin"
    for entry in sorted(folder.iterdir(), key=lambda e: e.name):
        if not entry.name.endswith(".yaml"):
            continue
        name = check_role_name(entry.name.removesuffix(".yaml"))
        roles[name] = AgentRoleConfig.model_validate(
            yaml.safe_load(entry.read_text(encoding="utf-8"))
        )
    return roles


def builtin_roles() -> dict[str, AgentRoleConfig]:
    """Roles shipped with URSA. They are opt-in via ``delegates``."""
    return dict(_load_builtin_roles())


def available_roles(
    user_roles: dict[str, AgentRoleConfig] | None = None,
) -> dict[str, AgentRoleConfig]:
    """Built-in roles, each replaced wholesale by a user role of that name."""
    return {**builtin_roles(), **(user_roles or {})}


__all__ = [
    "MAX_TURNS_LIMIT",
    "RESERVED_ROLE_NAMES",
    "AgentRoleConfig",
    "available_roles",
    "builtin_roles",
    "check_role_name",
]
