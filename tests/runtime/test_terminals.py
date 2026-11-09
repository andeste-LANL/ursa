"""Terminal inspection stays available during a managed model invocation."""

import asyncio
import sys
from types import SimpleNamespace

import pytest

from ursa.runtime import AgentManager, AgentSpec, RuntimeConfig
from ursa.runtime.agent_runtime import _UrsaProcessAgent
from ursa.runtime.terminals import RuntimeTerminals
from ursa.tools import term_tool
from ursa.tools.terminal import term_manager


class TerminalAgent:
    def __init__(self, workspace):
        self.workspace = workspace

    def format_query(self, prompt, state=None):
        return prompt

    def format_result(self, result):
        return result

    async def ainvoke(self, query, config=None):
        result = await term_tool.term.coroutine(
            None,
            SimpleNamespace(context=SimpleNamespace(workspace=self.workspace)),
            session=True,
            shell=[sys.executable],
        )
        await asyncio.sleep(2)
        return result


def terminal_agent_factory(config, context):
    return _UrsaProcessAgent(
        TerminalAgent(config["workspace"]), context, "root"
    )


@pytest.mark.parametrize("backend", ["process", "thread"])
async def test_worker_terminals_are_visible_during_invocation(
    tmp_path, monkeypatch, backend
):
    monkeypatch.setenv("URSA_TERM_BACKEND", "process")
    manager = AgentManager(runtime=RuntimeConfig(backend=backend))
    try:
        await manager.register(
            AgentSpec(
                agent_id="terminal-agent",
                factory="tests.runtime.test_terminals:terminal_agent_factory",
                config={"workspace": str(tmp_path)},
            )
        )
        await manager.start_agent("terminal-agent")
        runtime = SimpleNamespace(
            _manager=manager,
            _registered={"chat"},
            _dynamic_runtime_ids=set(),
            agents={"chat": SimpleNamespace(runtime_id="terminal-agent")},
        )
        view = RuntimeTerminals(runtime)
        invocation = asyncio.create_task(
            manager.invoke("terminal-agent", "start")
        )
        async with asyncio.timeout(5):
            while not view.terminals():
                await view.refresh()
                await asyncio.sleep(0.01)
        assert not invocation.done(), (
            "inspection waited for the model to finish"
        )
        terminal = view.terminals()[0]
        snapshot = await view.render_snapshot(terminal.term_id)
        assert snapshot.term_id == terminal.term_id
        result = await invocation
        assert terminal.term_id in result
    finally:
        await manager.aclose()
    if backend == "thread":
        assert terminal.term_id not in {
            item.term_id for item in term_manager.terminals()
        }


async def test_closing_one_runner_preserves_another_runners_terminal(
    tmp_path, monkeypatch, process_runner
):
    monkeypatch.setenv("URSA_TERM_BACKEND", "process")
    first, second = process_runner(), process_runner()
    first.agent = second.agent = TerminalAgent(tmp_path)
    first_result, second_result = await asyncio.gather(
        first.ainvoke("start"), second.ainvoke("start")
    )
    first_id, second_id = first_result.split()[-1], second_result.split()[-1]
    await first.aclose()
    remaining = {item.term_id for item in term_manager.terminals()}
    assert first_id not in remaining
    assert second_id in remaining
    await second.aclose()
