---
name: create-role
description: Use when the user asks to create, design or draft a new delegation role (a specialist the chat agent can hand a bounded job to with the delegate tool). Produces a validated role file for the user to import.
---

# Create a delegation role

A role is a Markdown file: YAML frontmatter plus a prompt. When the chat agent
delegates to it, the role runs in a fresh context with only the tools the file
lists, then returns its final message. You draft the file and validate it; the
user installs it. You cannot install it yourself: the roles folder is outside
the workspace on purpose.

## 1. Pin down the role

Ask only what you cannot infer: what job the role does, what it must never do,
what a good brief and a good report look like, and whether a model tier
(for example a cheap fast one or a strong deep one) suits it. A role with
two unrelated jobs should be two roles.

## 2. Choose tools (least privilege)

Give the role only the tools the job needs.

- `read_file`: read files (nearly always).
- `edit_code`, `write_code`: change or create files in the workspace.
- `run_command`: run shell commands. Add it only if the role must run tests,
  builds or scripts. It is refused while the sandbox is off.
- `run_web_search`, `run_osti_search`, `run_arxiv_search`: literature and web
  lookup.
- `read_image_tool`, `download_file_tool`: images and downloads.
- `list_experiences`, `read_experience`, `write_experience`, `edit_experience`:
  the shared experience notes.

`delegate` is never allowed: roles cannot delegate further.

## 3. Write the file

```
---
description: <one line; what it does, what it is NOT for, what the brief must contain>
tools: [read_file, edit_code]
max_turns: 30        # optional, default 40, at most 200
tier: fast           # optional: a model tier from the user's config
---
<prompt>
```

- The file name (without `.md`) is the role name: lowercase letters, digits and
  single hyphens, starting with a letter. `safety` and `delegate` are reserved.
- `description` is what the chat agent reads to decide whether to delegate, so
  say when to use it and what the brief must include. Keep it to one line.
- The prompt is the role's whole world. It sees nothing of this conversation.
  State its job, how to work, its limits, and the form of its final report
  (short, with evidence such as file paths and command results).
- Omit `tier:` unless the user wants one; if used it must name a tier in their
  config, otherwise the role falls back to the main model.

## 4. Save the draft and validate it

1. Write the draft inside the workspace as `role-drafts/<name>.md` with
   `write_code`. Show the user the file.
2. Run `ursa role check role-drafts/<name>.md` with `run_command`. Fix every
   error it reports and run it again. If the command is unavailable, say so and
   ask the user to run it.

## 5. Hand over

Tell the user to install it themselves:

    ursa role import role-drafts/<name>.md

Add `--force` to replace a role of that name. Roles apply to sessions started
after the import, and they are enabled automatically. Mention the tier (if any)
and that `run_command` roles need the sandbox.
