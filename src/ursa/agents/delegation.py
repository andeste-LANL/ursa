"""The ``delegate`` tool: hand a bounded job to a role in a fresh context.

A role is a prompt, a subset of the owning agent's tools and a turn budget (see
:mod:`ursa.roles`). The child runs as a ``langchain.agents.create_agent`` graph
that shares the parent's run context (workspace, sandbox, store, callbacks),
keeps its own message history, writes no checkpoints, and returns only its
final message. A child cannot delegate further.
"""

from __future__ import annotations

import asyncio
import logging
import os
import threading
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

from langchain.agents import create_agent
from langchain.agents.middleware import (
    AgentMiddleware,
    ModelCallLimitMiddleware,
    SummarizationMiddleware,
)
from langchain.tools import ToolRuntime
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import BaseTool, StructuredTool
from langgraph.errors import GraphBubbleUp

from ursa.roles import AgentRoleConfig
from ursa.sandbox import SandboxError
from ursa.tools.run_command_tool import _model_name, _snip_text
from ursa.util.model_context import (
    DEFAULT_SUMMARIZATION_THRESHOLD,
    model_context_window,
)

if TYPE_CHECKING:
    from langchain.chat_models import BaseChatModel

    from ursa.agents.base import AgentContext

logger = logging.getLogger(__name__)

DELEGATE_TOOL_NAME = "delegate"
_LIMIT_MESSAGE_PREFIX = "Model call limits exceeded"
# Graph super-steps per model call (model, tools and middleware hooks). The
# model-call limit ends a run; this only stops a runaway graph.
_STEPS_PER_TURN = 6
# Room for the "... [snipped N chars] ..." line `_snip_text` inserts.
_SNIP_MARKER_ALLOWANCE = 60


class _ToolErrorsToMessages(AgentMiddleware):
    """Report a failing tool to the child model instead of aborting its run.

    ``SandboxError`` is a configuration problem the child cannot fix, and
    cancellation or interrupts must reach the parent graph, so those pass.
    """

    @staticmethod
    def _error_message(request, exc: Exception) -> ToolMessage:
        return ToolMessage(
            content=f"Error: {type(exc).__name__}: {exc}",
            tool_call_id=request.tool_call["id"],
            name=request.tool_call["name"],
            status="error",
        )

    def wrap_tool_call(self, request, handler):
        try:
            return handler(request)
        except (SandboxError, GraphBubbleUp):
            raise
        except Exception as exc:  # noqa: BLE001
            return self._error_message(request, exc)

    async def awrap_tool_call(self, request, handler):
        try:
            return await handler(request)
        except (SandboxError, GraphBubbleUp, asyncio.CancelledError):
            raise
        except Exception as exc:  # noqa: BLE001
            return self._error_message(request, exc)


def _sandbox_enabled() -> bool:
    """Whether ``run_command`` runs inside the sandbox (see run_command)."""
    return (
        os.getenv("URSA_SBX", "1") == "1"
        and os.getenv("URSA_SAFETY_LEVEL", "default").lower() != "yolo"
    )


def _last_ai_text(messages: list[Any]) -> tuple[str, bool]:
    """Final report text and whether the run was cut off by the turn limit."""
    limited = False
    for message in reversed(messages):
        if not isinstance(message, AIMessage):
            continue
        text = message.text.strip()
        if text.startswith(_LIMIT_MESSAGE_PREFIX) and not message.tool_calls:
            limited = True
            continue
        if text:
            return text, limited
    return "", limited


def _describe(roles: Mapping[str, AgentRoleConfig]) -> str:
    lines = [f"- {name}: {role.description}" for name, role in roles.items()]
    return (
        "Hand a bounded job to a specialist role that works in a fresh "
        "context and returns only its final report. It shares the workspace "
        "but sees nothing of this conversation, so the brief must be "
        "self-contained: state the goal, name the files, and say how to know "
        "it is done. One delegation runs at a time. Roles:\n" + "\n".join(lines)
    )


class Delegator:
    """Runs delegated jobs for one owning agent."""

    def __init__(
        self,
        owner: Any,
        roles: Mapping[str, AgentRoleConfig],
        base_llm: Callable[[], BaseChatModel],
    ):
        self.owner = owner
        self.roles = dict(roles)
        self._base_llm = base_llm
        self._busy = threading.Lock()

    def tool(self) -> BaseTool:
        return StructuredTool.from_function(
            func=self.run,
            coroutine=self.arun,
            name=DELEGATE_TOOL_NAME,
            description=_describe(self.roles),
        )

    # -- setup ---------------------------------------------------------

    def _status(self, role: str, status: str, detail: str = "") -> str:
        header = f"[delegate:{role} status={status}]"
        return f"{header}\n{detail}".rstrip()

    def _prepare(self, role_name: str, brief: str, ctx: AgentContext):
        """Return ``(graph, model, role)`` or an error string."""
        role = self.roles.get(role_name)
        if role is None:
            known = ", ".join(self.roles)
            return self._status(
                role_name, "error", f"Unknown role. Available roles: {known}"
            )
        if not brief.strip():
            return self._status(role_name, "error", "The brief is empty.")
        if "run_command" in role.tools and not _sandbox_enabled():
            return self._status(
                role_name,
                "refused",
                "This role runs shell commands, which are not delegated "
                "while the sandbox is off (URSA_SBX=0 or URSA_SAFETY_LEVEL="
                "yolo). Do the work directly or enable the sandbox.",
            )
        available = {
            name: tool
            for name, tool in self.owner.tools.items()
            if name != DELEGATE_TOOL_NAME
        }
        missing = [name for name in role.tools if name not in available]
        if missing:
            return self._status(
                role_name,
                "error",
                f"Tools not available on this agent: {', '.join(missing)}",
            )
        model = ctx.role_llms.get(role_name) or self._base_llm()
        window = model_context_window(model)
        threshold = (
            int(window * 0.7) if window else DEFAULT_SUMMARIZATION_THRESHOLD
        )
        graph = create_agent(
            model,
            tools=[available[name] for name in role.tools],
            system_prompt=role.prompt,
            middleware=[
                ModelCallLimitMiddleware(
                    run_limit=role.max_turns, exit_behavior="end"
                ),
                SummarizationMiddleware(
                    model=model,
                    trigger=("tokens", threshold),
                    keep=("messages", 20),
                ),
                _ToolErrorsToMessages(),
            ],
            context_schema=type(ctx),
            # False, not None: None would inherit the parent's checkpointer
            # and persist the child transcript in the session database.
            checkpointer=False,
        )
        return graph, model, role

    def _config(self, role_name: str, role: AgentRoleConfig, model) -> dict:
        return {
            "recursion_limit": role.max_turns * _STEPS_PER_TURN + 10,
            "tags": [f"delegate:{role_name}"],
            "metadata": {"model": _model_name(model), "delegate": role_name},
        }

    # -- results -------------------------------------------------------

    def _report(self, role_name: str, result: dict, limit: int) -> str:
        messages = result.get("messages", [])
        text, limited = _last_ai_text(messages)
        turns = sum(isinstance(m, AIMessage) for m in messages) - int(limited)
        if limited:
            status = "max_turns"
            text = text or "The role ran out of turns before reporting."
        else:
            status = "ok" if text else "empty"
            text = text or "The role finished without a report."
        header = f"[delegate:{role_name} status={status} turns={turns}]"
        # _snip_text adds its own marker line on top of the text budget.
        budget = max(0, limit - len(header) - 1 - _SNIP_MARKER_ALLOWANCE)
        snipped, _ = _snip_text(text, budget)
        return f"{header}\n{snipped}"

    def _failure(self, role_name: str, exc: Exception) -> str:
        logger.warning("Delegated run %s failed: %s", role_name, exc)
        return self._status(role_name, "error", f"{type(exc).__name__}: {exc}")

    # -- entry points --------------------------------------------------

    def run(self, role: str, brief: str, runtime: ToolRuntime) -> str:
        """Delegate ``brief`` to ``role`` and return its final report."""
        if not self._busy.acquire(blocking=False):
            return self._status(
                role, "busy", "Another delegation is running; retry after it."
            )
        try:
            prepared = self._prepare(role, brief, runtime.context)
            if isinstance(prepared, str):
                return prepared
            graph, model, spec = prepared
            try:
                result = graph.invoke(
                    {"messages": [HumanMessage(content=brief)]},
                    context=runtime.context,
                    config=self._config(role, spec, model),
                )
            except (GraphBubbleUp, KeyboardInterrupt):
                raise
            except Exception as exc:  # noqa: BLE001
                return self._failure(role, exc)
            return self._report(
                role, result, runtime.context.tool_character_limit
            )
        finally:
            self._busy.release()

    async def arun(self, role: str, brief: str, runtime: ToolRuntime) -> str:
        """Async form of :meth:`run`."""
        if not self._busy.acquire(blocking=False):
            return self._status(
                role, "busy", "Another delegation is running; retry after it."
            )
        try:
            prepared = self._prepare(role, brief, runtime.context)
            if isinstance(prepared, str):
                return prepared
            graph, model, spec = prepared
            try:
                result = await graph.ainvoke(
                    {"messages": [HumanMessage(content=brief)]},
                    context=runtime.context,
                    config=self._config(role, spec, model),
                )
            except (GraphBubbleUp, asyncio.CancelledError, KeyboardInterrupt):
                raise
            except Exception as exc:  # noqa: BLE001
                return self._failure(role, exc)
            return self._report(
                role, result, runtime.context.tool_character_limit
            )
        finally:
            self._busy.release()


def build_delegate_tool(
    owner: Any,
    roles: Mapping[str, AgentRoleConfig],
    base_llm: Callable[[], BaseChatModel],
) -> BaseTool:
    """The ``delegate`` tool for ``owner`` over the given roles."""
    return Delegator(owner, roles, base_llm).tool()
