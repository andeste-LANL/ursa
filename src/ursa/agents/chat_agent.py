from collections.abc import Mapping, Sequence
from typing import Annotated, Any, Literal, NotRequired, TypedDict

from langchain.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END
from langgraph.graph.message import add_messages
from langgraph.runtime import Runtime

from ursa.agents.base import AgentContext, AgentWithTools, BaseAgent
from ursa.agents.delegation import build_delegate_tool
from ursa.prompt_library.chatter_prompts import get_chatter_system_prompt
from ursa.roles import AgentRoleConfig, available_roles
from ursa.tools import (
    download_file_tool,
    edit_code,
    edit_experience,
    list_experiences,
    read_experience,
    read_file,
    run_command,
    write_code,
    write_experience,
)
from ursa.tools.read_image_tool import read_image_tool


class ChatState(TypedDict):
    messages: Annotated[list, add_messages]
    thread_id: str
    chat_system_prompt: NotRequired[str]


class BasicChatAgent(BaseAgent[ChatState]):
    """Basic Chat Agent"""

    state_type = ChatState

    def _response_node(
        self, state: ChatState, runtime: Runtime[AgentContext]
    ) -> ChatState:
        new_state, full_overwrite = self.prepare_messages_context(state)
        # A session's history is shared with other agents, so the system
        # message that leads it (theirs, or none) must not decide which prompt
        # chat runs under. The prompt format_query recorded goes first in the
        # request only; the stored history is left as it is.
        request = self._ensure_system_first(
            new_state["messages"],
            new_state.get("chat_system_prompt"),
            replace=True,
        )
        res = self.llm.invoke(request)
        return self.messages_update(
            new_state, [res], full_overwrite=full_overwrite
        )

    def format_query(self, prompt: str, state: ChatState | None = None):
        if state is None:
            chat_prompt = get_chatter_system_prompt()
            state = ChatState(
                messages=[SystemMessage(content=chat_prompt)],
                chat_system_prompt=chat_prompt,
            )
        elif "chat_system_prompt" in state:
            # Rebuilt for every query. A state the caller built without
            # format_query has no such key and keeps the caller's own prompt.
            state["chat_system_prompt"] = get_chatter_system_prompt()
        state["messages"].append(HumanMessage(content=prompt))

        return state

    def format_result(self, result: ChatState) -> str:
        return result["messages"][-1].text

    def _build_graph(self):
        self.add_node(self._response_node)
        self.graph.set_entry_point("_response_node")
        self.graph.set_finish_point("_response_node")


def should_continue(state: ChatState) -> Literal["finish", "continue"]:
    """Return 'finish' if no tool calls in the last message, else 'continue'.

    Args:
        state: The current execution state containing messages.

    Returns:
        A literal "finish" if the last message has no tool calls,
        otherwise "continue".
    """
    messages = state["messages"]
    last_message = messages[-1]
    # If there is no tool call, then we finish
    if not last_message.tool_calls:
        return "finish"
    # Otherwise if there is, we continue
    else:
        return "continue"


class ChatAgent(AgentWithTools, BasicChatAgent):
    """Chat Agent

    ``delegates`` names roles (built-in, or defined in ``agent_roles``) that
    the agent may hand a bounded job to through the ``delegate`` tool. With no
    delegates the tool does not exist.
    """

    state_type = ChatState

    def __init__(
        self,
        llm: BaseChatModel,
        use_web: bool = False,
        delegates: Sequence[str] | None = None,
        agent_roles: Mapping[str, AgentRoleConfig | dict[str, Any]]
        | None = None,
        **kwargs,
    ):
        self._plain_llm: BaseChatModel | None = None
        default_tools = [
            run_command,
            write_code,
            edit_code,
            read_file,
            download_file_tool,
            read_image_tool,
            list_experiences,
            write_experience,
            read_experience,
            edit_experience,
        ]
        if use_web:
            from ursa.tools.search_tools import (
                run_arxiv_search,
                run_osti_search,
                run_web_search,
            )

            default_tools.extend([
                run_web_search,
                run_osti_search,
                run_arxiv_search,
            ])
        if delegates:
            roles = available_roles({
                name: AgentRoleConfig.model_validate(role)
                for name, role in (agent_roles or {}).items()
            })
            unknown = [name for name in delegates if name not in roles]
            if unknown:
                raise ValueError(
                    f"Unknown delegate roles: {', '.join(unknown)}. "
                    f"Known roles: {', '.join(roles)}"
                )
            default_tools.append(
                build_delegate_tool(
                    self,
                    {name: roles[name] for name in delegates},
                    lambda: self._plain_llm or self.llm,
                )
            )
        super().__init__(llm=llm, tools=default_tools, **kwargs)

    def _build_graph(self):
        # Delegated runs bind their own tools to the model without ours.
        if self._plain_llm is None:
            self._plain_llm = self.llm
        # Bind tools to llm and context summarizer
        self.llm = self._plain_llm.bind_tools(self.tools.values())

        self.add_node(self._response_node, "respond")
        self.add_node(self.tool_node, "tool_node")
        self.graph.set_entry_point("respond")
        self.graph.add_conditional_edges(
            "respond",
            self._wrap_cond(should_continue, "should_continue"),
            {"continue": "tool_node", "finish": END},
        )
        self.graph.add_edge("tool_node", "respond")
