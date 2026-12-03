"""Build the chat models behind ``models`` (tiers) and ``roles``.

One place turns tier definitions into chat models, for the TUI/CLI, for
environments (agent team, symposium, Elo) and for the dashboard worker. Tiers
derived from a ``UrsaConfig`` follow the main model's endpoint unless they set
their own.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING

from ursa.cli.config import (
    STANDARD_TIER,
    ChatModelConfig,
    UrsaConfig,
    resolve_tiers,
)
from ursa.security import enforce_model_group_policy
from ursa.util.inference_providers import validate_model_provider

if TYPE_CHECKING:
    from langchain.chat_models import BaseChatModel


class TierModels:
    """Lazily built chat models for the tiers of one configuration.

    ``get`` builds a tier on first use and caches it, so a tier that nothing
    refers to is never built (and its credentials never read).

    Args:
        factories: Tier name to a function that builds that tier's model.
        roles: Role name to tier name.
    """

    def __init__(
        self,
        factories: Mapping[str, Callable[[], BaseChatModel]],
        roles: Mapping[str, str],
    ):
        self._factories = dict(factories)
        self.roles: dict[str, str] = dict(roles)
        self._built: dict[str, BaseChatModel] = {}

    @classmethod
    def from_config(
        cls,
        config: UrsaConfig,
        main: ChatModelConfig | None = None,
        group: str | None = None,
    ) -> TierModels:
        """Tiers of a resolved ``config``, derived from ``main``."""
        group = group if group is not None else config.group

        def factory(tier: ChatModelConfig) -> Callable[[], BaseChatModel]:
            def build() -> BaseChatModel:
                validate_model_provider(tier, "chat")
                llm = tier.init_chat_model()
                enforce_model_group_policy(llm, group)
                return llm

            return build

        return cls(
            {
                name: factory(tier)
                for name, tier in resolve_tiers(config, main).items()
            },
            config.roles,
        )

    @property
    def names(self) -> list[str]:
        """Tier names a member may refer to, ``standard`` included."""
        return [STANDARD_TIER, *self._factories]

    def get(self, name: str) -> BaseChatModel | None:
        """The model for tier ``name``; ``None`` for the standard tier.

        The caller uses its own main model for ``None``. Raises ``ValueError``
        for an unknown tier, or if the tier's model cannot be built.
        """
        if name == STANDARD_TIER:
            return None
        if name not in self._factories:
            raise ValueError(
                f"Unknown model tier '{name}'. Known tiers: "
                f"{', '.join(self.names)}"
            )
        if name not in self._built:
            self._built[name] = self._factories[name]()
        return self._built[name]

    def role_llms(self) -> dict[str, BaseChatModel]:
        """Chat model for each role that names a non-standard tier."""
        built: dict[str, BaseChatModel] = {}
        for role, tier_name in self.roles.items():
            llm = self.get(tier_name)
            if llm is not None:
                built[role] = llm
        return built


def tier_models_from(
    config: UrsaConfig, group: str | None = None
) -> TierModels | None:
    """`TierModels` for ``config``, or ``None`` when it defines no tiers."""
    if not config.models:
        return None
    return TierModels.from_config(config, config.llm_model, group)
