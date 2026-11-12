import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import ValidationError

from ursa.agents.chat_agent import ChatAgent
from ursa.roles import AgentRoleConfig, available_roles, builtin_roles


class Scripted(GenericFakeChatModel):
    """Plays back a fixed list of messages and records what it was sent."""

    seen: list = []

    @property
    def model_name(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, *args, **kwargs):
        self.seen.append(list(messages))
        return super()._generate(messages, *args, **kwargs)


def script(*messages: AIMessage) -> Scripted:
    return Scripted(messages=iter(messages), seen=[])


def call(name: str, call_id: str, **args) -> AIMessage:
    return AIMessage(
        content="", tool_calls=[{"name": name, "args": args, "id": call_id}]
    )


ROLE = {
    "scribe": {
        "description": "Reads files and reports.",
        "prompt": "You are the scribe.",
        "tools": ["read_file", "explode"],
        "max_turns": 4,
    }
}


@tool
def explode() -> str:
    """Always fails."""
    raise RuntimeError("kaboom")


def make_agent(tmp_path, parent, child=None, **kwargs):
    agent = ChatAgent(
        llm=parent,
        workspace=tmp_path,
        delegates=["scribe"],
        agent_roles=ROLE,
        role_llms={"scribe": child} if child is not None else None,
        **kwargs,
    )
    agent.add_tool(explode)
    return agent


def run(agent, text="go", **kwargs):
    result = agent.invoke(
        {"messages": [("user", text)], "thread_id": agent.thread_id}, **kwargs
    )
    return result["messages"]


def delegate_result(messages) -> str:
    return next(m for m in messages if m.type == "tool").text


def test_no_delegate_tool_without_delegates(chat_model, tmp_path):
    agent = ChatAgent(llm=chat_model, workspace=tmp_path)
    assert "delegate" not in agent.tools


def test_builtin_roles_are_valid_and_opt_in(chat_model, tmp_path):
    assert {"code-implementer", "derivation", "technical-reviewer"} <= set(
        builtin_roles()
    )
    agent = ChatAgent(
        llm=chat_model, workspace=tmp_path, delegates=["derivation"]
    )
    assert "delegate" in agent.tools
    assert "derivation" in agent.tools["delegate"].description


def test_unknown_delegate_is_rejected(chat_model, tmp_path):
    with pytest.raises(ValueError, match="nope"):
        ChatAgent(llm=chat_model, workspace=tmp_path, delegates=["nope"])


def test_user_role_replaces_builtin_wholesale():
    custom = AgentRoleConfig(
        description="mine", prompt="p", tools=["read_file"]
    )
    roles = available_roles({"derivation": custom})
    assert roles["derivation"] is custom


@pytest.mark.parametrize(
    "change",
    [
        {"tools": ["delegate"]},
        {"tools": []},
        {"tools": ["read_file", "read_file"]},
        {"max_turns": 0},
        {"max_turns": 10_000},
        {"description": ""},
        {"extra": 1},
    ],
)
def test_role_validation(change):
    base = {"description": "d", "prompt": "p", "tools": ["read_file"]}
    with pytest.raises(ValidationError):
        AgentRoleConfig.model_validate({**base, **change})


def test_child_runs_on_role_model_and_returns_only_its_report(tmp_path):
    (tmp_path / "notes.txt").write_text("alpha")
    parent = script(
        call("delegate", "p1", role="scribe", brief="read notes.txt"),
        AIMessage(content="parent done"),
    )
    child = script(
        call("read_file", "c1", filename="notes.txt"),
        AIMessage(content="The file says alpha."),
    )
    messages = run(make_agent(tmp_path, parent, child))

    text = delegate_result(messages)
    assert text.startswith("[delegate:scribe status=ok turns=2]")
    assert text.endswith("The file says alpha.")
    assert messages[-1].text == "parent done"
    # The child saw its own prompt and the brief, not the parent's chat.
    first = child.seen[0]
    assert first[0].content == "You are the scribe."
    assert "read notes.txt" in first[1].content
    assert len(parent.seen) == 2  # only the parent's own two turns


def test_child_without_role_model_uses_main_model_unbound(tmp_path):
    parent = script(
        call("delegate", "p1", role="scribe", brief="say hi"),
        AIMessage(content="child on main"),
        AIMessage(content="parent done"),
    )
    messages = run(make_agent(tmp_path, parent))
    assert "child on main" in delegate_result(messages)


def test_turn_limit_returns_status_not_error(tmp_path):
    parent = script(
        call("delegate", "p1", role="scribe", brief="loop"),
        AIMessage(content="parent done"),
    )
    loops = [call("read_file", f"c{i}", filename="x") for i in range(20)]
    child = script(*loops)
    messages = run(make_agent(tmp_path, parent, child))
    text = delegate_result(messages)
    assert text.startswith("[delegate:scribe status=max_turns")
    assert messages[-1].text == "parent done"


def test_tool_failure_in_child_is_reported_to_the_child(tmp_path):
    parent = script(
        call("delegate", "p1", role="scribe", brief="try it"),
        AIMessage(content="parent done"),
    )
    child = script(
        call("explode", "c1"),
        AIMessage(content="The tool failed with kaboom."),
    )
    agent = make_agent(tmp_path, parent, child)
    text = delegate_result(run(agent))
    assert "status=ok" in text
    assert "kaboom" in text
    tool_msgs = [m for m in child.seen[1] if m.type == "tool"]
    assert tool_msgs and "kaboom" in tool_msgs[0].text


def test_model_failure_is_a_status_string(tmp_path):
    class Broken(Scripted):
        def _generate(self, *args, **kwargs):
            raise RuntimeError("gateway down")

    parent = script(
        call("delegate", "p1", role="scribe", brief="x"),
        AIMessage(content="parent done"),
    )
    child = Broken(messages=iter([]), seen=[])
    messages = run(make_agent(tmp_path, parent, child))
    text = delegate_result(messages)
    assert text.startswith("[delegate:scribe status=error]")
    assert "gateway down" in text
    assert messages[-1].text == "parent done"


def test_long_report_keeps_head_and_tail(tmp_path):
    parent = script(
        call("delegate", "p1", role="scribe", brief="x"),
        AIMessage(content="parent done"),
    )
    child = script(AIMessage(content="HEAD" + "m" * 60000 + "TAIL"))
    agent = make_agent(tmp_path, parent, child)
    text = delegate_result(run(agent))
    assert "HEAD" in text and "TAIL" in text and "snipped" in text
    assert len(text) <= agent.context.tool_character_limit


def test_unknown_role_and_empty_brief_are_status_strings(tmp_path):
    parent = script(
        call("delegate", "p1", role="ghost", brief="x"),
        call("delegate", "p2", role="scribe", brief="  "),
        AIMessage(content="parent done"),
    )
    messages = run(make_agent(tmp_path, parent))
    results = [m.text for m in messages if m.type == "tool"]
    assert "Unknown role" in results[0] and "scribe" in results[0]
    assert "brief is empty" in results[1]


def test_child_cannot_delegate(tmp_path):
    parent = script(
        call("delegate", "p1", role="scribe", brief="x"),
        AIMessage(content="parent done"),
    )
    child = script(
        call("delegate", "c1", role="scribe", brief="again"),
        AIMessage(content="could not"),
    )
    agent = make_agent(tmp_path, parent, child)
    text = delegate_result(run(agent))
    tool_msgs = [m for m in child.seen[1] if m.type == "tool"]
    assert tool_msgs and "not a valid tool" in tool_msgs[0].text
    assert "status=ok" in text


def test_run_command_role_refused_without_sandbox(tmp_path, monkeypatch):
    monkeypatch.setenv("URSA_SBX", "0")
    roles = {
        "runner": {
            "description": "d",
            "prompt": "p",
            "tools": ["run_command"],
        }
    }
    parent = script(
        call("delegate", "p1", role="runner", brief="x"),
        AIMessage(content="parent done"),
    )
    agent = ChatAgent(
        llm=parent, workspace=tmp_path, delegates=["runner"], agent_roles=roles
    )
    text = delegate_result(run(agent))
    assert text.startswith("[delegate:runner status=refused]")


def test_role_with_missing_tool_reports_it(tmp_path):
    roles = {"odd": {"description": "d", "prompt": "p", "tools": ["nope"]}}
    parent = script(
        call("delegate", "p1", role="odd", brief="x"),
        AIMessage(content="parent done"),
    )
    agent = ChatAgent(
        llm=parent, workspace=tmp_path, delegates=["odd"], agent_roles=roles
    )
    assert "nope" in delegate_result(run(agent))


def test_child_leaves_no_checkpoints_of_its_own(tmp_path):
    saver = InMemorySaver()
    parent = script(
        call("delegate", "p1", role="scribe", brief="x"),
        AIMessage(content="parent done"),
    )
    child = script(AIMessage(content="done"))
    agent = make_agent(tmp_path, parent, child, checkpointer=saver)
    run(
        agent,
        config={"configurable": {"thread_id": "t1"}},
    )
    namespaces = {
        tuple(c.config["configurable"].get("checkpoint_ns", ""))
        for c in saver.list(None)
    }
    assert all("tools:" not in "".join(ns) for ns in namespaces), namespaces


def test_concurrent_delegation_reports_busy(tmp_path):
    parent = script(AIMessage(content="unused"))
    agent = make_agent(tmp_path, parent)
    delegator_tool = agent.tools["delegate"]
    func = delegator_tool.func
    owner = func.__self__
    assert owner._busy.acquire(blocking=False)
    try:
        assert "status=busy" in func("scribe", "x", runtime=None)
    finally:
        owner._busy.release()
