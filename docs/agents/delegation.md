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

## Role files

A role can also be a Markdown file with YAML frontmatter, the format Claude Code
uses for agents:

```markdown
---
description: Reviews a patch for off-by-one and boundary errors.
tools: [read_file]
max_turns: 20
tier: deep
---
You review patches. Read the files the brief names, look only for boundary
errors, and report each one with the file and line.
```

- The file name is the role name: `patch-reviewer.md`. Naming rules are the same
  as for `agent_roles`.
- `description` is required. `tools` is a list or a comma-separated string of
  chat-agent tools. `max_turns` and `tier` are optional. The text after the
  frontmatter is the prompt.
- Put files in the roles folder: `roles/` next to your user config file
  (`~/.config/ursa/roles/` by default), or the folder named by the
  `URSA_ROLES_DIR` environment variable. Only that folder is read; a project
  cannot bring its own roles.
- Every valid file there is a role the chat agent may delegate to. You do not
  list it in `delegates`.
- `tier` suggests a model tier. A `roles` entry in your config wins, and a tier
  that does not exist is reported and the main model is used.
- A role in `agent_roles` replaces a file role of the same name.
- An invalid file (bad name, unknown tool, over 64 KiB, a symlink) is skipped
  with one warning; the rest keep working.

Manage the files with the `ursa role` command:

```bash
ursa role list                       # all roles and where each comes from
ursa role check my-role.md           # validate a file without installing it
ursa role import my-role.md          # copy it into the roles folder
ursa role import ~/.claude/agents/reviewer.md --name patch-reviewer
```

`import` accepts Claude Code agent files. It maps tools it knows (`Read` to
`read_file`, `Write` to `write_code`, `Edit` to `edit_code`, `Bash` to
`run_command`, `WebSearch` to `run_web_search`), drops the others, ignores
`model`, and prints what it changed. It will not overwrite an existing role
without `--force`.

### Ask URSA to draft one

The built-in `create-role` skill lets the chat agent build a role with you. Say
what you want ("make me a role that checks my LaTeX for unit errors"). The
agent asks what is missing, picks the fewest tools that do the job, writes a
draft to `role-drafts/<name>.md` in the workspace, and checks it with
`ursa role check`. It cannot install the role: you read the draft and run
`ursa role import role-drafts/<name>.md`. New roles apply to the next session.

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

The web dashboard's chat agent delegates too, with the roles and tiers of your
config (see [Tiers in the dashboard](../configuration/models.md#tiers-in-the-dashboard)).
Environment members do not delegate. They do use the model of each role, such as
`safety`; see
[Model tiers in environments](../environments/index.md#model-tiers).
