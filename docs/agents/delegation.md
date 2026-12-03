# Delegating to roles

`ChatAgent` can hand a bounded job to a **role**: a prompt, a small set of
tools and a turn budget that run in a fresh context, on their own model tier,
and return only a final report. This keeps a cheap model on mechanical work
and a strong model on derivations and reviews, without growing the main
conversation.

Delegation is off by default. With no `delegates`, the chat agent has no
`delegate` tool and behaves as before.

## Enable it

```yaml
models:
  deep:
    model: openai:my-strongest-model
    reasoning_effort: high
  fast:
    model: openai:my-small-model   # no reasoning_effort: faster
roles:
  code-implementer: fast
  derivation: deep
  technical-reviewer: deep
delegates: [code-implementer, derivation, technical-reviewer]
```

`roles` maps a role to a [model tier](../configuration/models.md); a role
without an entry runs on the main model. `delegates` lists the roles the chat
agent may use. Each listed role appears, with its description, in the
`delegate` tool the model sees.

## Built-in roles

| Role | Tools | Turns | For |
|------|-------|-------|-----|
| `code-implementer` | `read_file`, `write_code`, `edit_code`, `run_command` | 40 | Fully specified, small coding tasks. The brief needs Goal, Files and Acceptance criteria. |
| `derivation` | `read_file`, `run_command` | 30 | Deriving or checking a formula, algorithm or invariant. The brief needs Claim and Mode (`plan` or `review`). |
| `technical-reviewer` | `read_file`, `run_command` | 40 | Reviewing a plan, design or derivation. The brief needs the artifact and its goal. |

## Define your own

```yaml
agent_roles:
  doc-writer:
    description: Writes or edits Markdown documentation from a given outline.
    prompt: |
      You write documentation. Follow the brief exactly and report the files
      you changed.
    tools: [read_file, write_code, edit_code]
    max_turns: 20
```

- `description`, `prompt` and `tools` are required. `max_turns` defaults to 40
  and may not exceed 200.
- `tools` names tools of the chat agent. A role can never use `delegate`.
- A role with the name of a built-in role replaces it entirely.
- Names use lowercase letters, digits and hyphens. `safety` and `delegate`
  are reserved.

## How a delegated run behaves

- The role sees its prompt and the brief, nothing of the conversation, so the
  brief must be self-contained.
- It shares the workspace, sandbox and file store. Its steps do not appear in
  the saved conversation; only the returned report does.
- The report starts with `[delegate:<role> status=... turns=N]`. Status is
  `ok`, `max_turns` (the budget ran out), `error`, `refused` or `busy`. Long
  reports keep their beginning and end.
- Model calls are tagged `delegate:<role>` in the run metrics.
- A failing tool is reported to the role, which can try something else. A
  failing model returns an `error` status; it never aborts the chat.
- One delegation runs at a time; a second concurrent call returns `busy`.
- Long runs are summarized when they near the role model's context window.

## Safety

A delegated `run_command` goes through the same sandbox and command safety
check as the chat agent's. A role that can run commands is **refused** while
the sandbox is off (`URSA_SBX=0` or `URSA_SAFETY_LEVEL=yolo`), because then
the safety check is the only barrier and a delegated run on a cheaper model
should not have it alone. The built-in roles never include
`download_file_tool`. Treat any role you add as having the full authority of
its tools.

`ursa self doctor` checks that each tier used by a delegated role can call
tools.

The web dashboard ignores `agent_roles` and `delegates`, and so do environment
members. Environment members do use the model of each role, such as `safety`;
see [Model tiers in environments](../environments/index.md#model-tiers).
