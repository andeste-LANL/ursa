"""Track terminal sessions owned by a managed agent invocation."""

from contextvars import ContextVar

terminal_sessions: ContextVar[set[str] | None] = ContextVar(
    "ursa_terminal_sessions", default=None
)
