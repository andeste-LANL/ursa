"""Read-only terminal views across an interactive host's worker processes."""

from __future__ import annotations

import asyncio

from ursa.runtime.manager import AgentStatus
from ursa.tools.terminal import term_manager


class RuntimeTerminals:
    """Adapt worker registries to the terminal widgets' manager interface."""

    def __init__(self, runtime):
        self.runtime = runtime
        self._owners = {}
        self._terminals = ()
        self._lock = asyncio.Lock()

    def terminals(self):
        return self._terminals

    async def refresh(self):
        async with self._lock:
            terminals = {
                item.term_id: item for item in term_manager.terminals()
            }
            owners = dict.fromkeys(terminals)
            runtime = self.runtime
            if not getattr(runtime, "_closed", False):
                worker_ids = {
                    runtime.agents[name].runtime_id
                    for name in getattr(runtime, "_registered", ())
                } | set(getattr(runtime, "_dynamic_runtime_ids", ()))

                async def read(worker_id):
                    try:
                        state = await runtime._manager.snapshot(worker_id)
                        if state.status is not AgentStatus.READY:
                            return worker_id, ()
                        result = await runtime._manager.call(
                            worker_id, "terminal_view", "list", timeout=2
                        )
                        return worker_id, result
                    except Exception:
                        # A worker may exit while the dialog is open.
                        return worker_id, ()

                for worker_id, items in await asyncio.gather(
                    *(read(worker_id) for worker_id in worker_ids)
                ):
                    for item in items:
                        if item.term_id not in terminals:
                            terminals[item.term_id] = item
                            owners[item.term_id] = worker_id
            self._owners = owners
            self._terminals = tuple(
                sorted(terminals.values(), key=lambda item: item.created_at)
            )

    async def _read(self, term_id, operation):
        if term_id not in self._owners:
            await self.refresh()
        if term_id not in self._owners:
            raise KeyError(term_id)
        owner = self._owners[term_id]
        if owner is None:
            method = "render_snapshot" if operation == "snapshot" else operation
            return await getattr(term_manager, method)(term_id)
        try:
            return await self.runtime._manager.call(
                owner, "terminal_view", operation, term_id, timeout=2
            )
        except Exception as error:
            raise KeyError(term_id) from error

    async def contents(self, term_id):
        return await self._read(term_id, "contents")

    async def render_snapshot(self, term_id):
        return await self._read(term_id, "snapshot")
