"""Role files: a Markdown file with YAML frontmatter defines one role.

::

    ---
    description: Reviews a diff for bugs.
    tools: [read_file, run_command]
    max_turns: 30        # optional
    tier: deep           # optional model tier
    ---
    The prompt of the delegated run.

The role name is the file name without ``.md``. Files live in the user roles
folder (:func:`ursa.util.crossplatform.user_roles_dir`) and nowhere else, so a
repository cannot supply roles. A file that is not valid is reported and
skipped, never fatal.
"""

from __future__ import annotations

import logging
import re
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from ursa.roles import AgentRoleConfig, check_role_name

logger = logging.getLogger(__name__)
# Each ignored file is reported once per version of it, not on every load.
_reported: set[tuple[str, int]] = set()

MAX_ROLE_FILE_BYTES = 64 * 1024
_FRONTMATTER = re.compile(
    r"\A---[ \t]*\r?\n(.*?\r?\n)?---[ \t]*(\r?\n|\Z)", re.S
)

# Claude Code tool names a role file imported from ``~/.claude/agents`` may use.
CLAUDE_TOOL_NAMES = {
    "Read": "read_file",
    "Write": "write_code",
    "Edit": "edit_code",
    "MultiEdit": "edit_code",
    "Bash": "run_command",
    "WebSearch": "run_web_search",
}


@dataclass(frozen=True)
class RoleFile:
    """A role read from a file."""

    name: str
    role: AgentRoleConfig
    tier: str | None
    path: Path


def chat_tool_names() -> set[str]:
    """Names of the ChatAgent tools a role may use (``delegate`` excluded)."""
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
    from ursa.tools.search_tools import (
        run_arxiv_search,
        run_osti_search,
        run_web_search,
    )

    return {
        tool.name
        for tool in (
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
            run_web_search,
            run_osti_search,
            run_arxiv_search,
        )
    }


def _lenient_mapping(block: str) -> dict[str, Any]:
    """``key: value`` lines of a frontmatter that is not strictly valid YAML.

    Claude Code accepts unquoted values with colons in them; a value runs to
    the next line that starts a key.
    """
    meta: dict[str, Any] = {}
    key = None
    for line in block.splitlines():
        match = re.match(r"([A-Za-z_][\w-]*):[ \t]*(.*)$", line)
        if match:
            key = match.group(1)
            meta[key] = match.group(2).strip()
        elif key is not None and line.strip():
            meta[key] = f"{meta[key]} {line.strip()}".strip()
    return meta


def split_frontmatter(
    text: str, *, lenient: bool = False
) -> tuple[dict[str, Any], str]:
    """Split ``text`` into frontmatter mapping and body.

    ``lenient`` accepts the loose frontmatter Claude Code files often have.
    """
    text = text.lstrip("\ufeff")
    match = _FRONTMATTER.match(text)
    if match is None:
        raise ValueError("missing YAML frontmatter ('---' ... '---')")
    try:
        meta = yaml.safe_load(match.group(1) or "") or {}
    except yaml.YAMLError as exc:
        if not lenient:
            raise ValueError(f"invalid frontmatter: {exc}") from exc
        meta = _lenient_mapping(match.group(1) or "")
    if not isinstance(meta, dict):
        raise ValueError("frontmatter must be a mapping")
    return meta, text[match.end() :].strip()


def parse_role_text(
    name: str, text: str, *, valid_tools: set[str] | None = None
) -> tuple[AgentRoleConfig, str | None]:
    """Validate one role file's text; returns the role and its tier hint.

    Raises ``ValueError`` describing the first problem.
    """
    check_role_name(name)
    meta, body = split_frontmatter(text)
    meta = dict(meta)
    tier = meta.pop("tier", None)
    if tier is not None and (not isinstance(tier, str) or not tier.strip()):
        raise ValueError("tier must be a non-empty string")
    tools = meta.get("tools")
    if isinstance(tools, str):
        meta["tools"] = [t.strip() for t in tools.split(",") if t.strip()]
    meta["prompt"] = body
    try:
        role = AgentRoleConfig.model_validate(meta)
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(str(p) for p in err['loc']) or 'file'}: {err['msg']}"
            for err in exc.errors()
        )
        raise ValueError(problems) from exc
    known = valid_tools if valid_tools is not None else chat_tool_names()
    unknown = [t for t in role.tools if t not in known]
    if unknown:
        raise ValueError(
            f"unknown tools: {', '.join(unknown)}. "
            f"Known tools: {', '.join(sorted(known))}"
        )
    return role, tier.strip() if tier else None


def read_role_file(
    path: Path, *, valid_tools: set[str] | None = None
) -> RoleFile:
    """Read and validate one role file. Raises ``ValueError``."""
    try:
        info = path.lstat()
    except OSError as exc:
        raise ValueError(f"cannot read {path}: {exc}") from exc
    if stat.S_ISLNK(info.st_mode):
        raise ValueError("symbolic links are not accepted")
    if not stat.S_ISREG(info.st_mode):
        raise ValueError("not a regular file")
    if info.st_size > MAX_ROLE_FILE_BYTES:
        raise ValueError(f"larger than {MAX_ROLE_FILE_BYTES} bytes")
    if path.suffix != ".md":
        raise ValueError("role files end in .md")
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ValueError(f"cannot read: {exc}") from exc
    role, tier = parse_role_text(path.stem, text, valid_tools=valid_tools)
    return RoleFile(path.stem, role, tier, path)


def load_role_files(
    directory: Path | None = None,
) -> tuple[dict[str, RoleFile], dict[Path, str]]:
    """Valid role files of ``directory`` and ``{path: problem}`` for the rest.

    ``directory`` defaults to the user roles folder; a missing folder is empty.
    """
    from ursa.util.crossplatform import user_roles_dir

    directory = directory if directory is not None else user_roles_dir()
    found: dict[str, RoleFile] = {}
    problems: dict[Path, str] = {}
    try:
        entries = sorted(directory.iterdir())
    except OSError:
        return found, problems
    valid_tools = chat_tool_names()
    for path in entries:
        if path.name.startswith(".") or path.suffix != ".md":
            continue
        try:
            role_file = read_role_file(path, valid_tools=valid_tools)
        except ValueError as exc:
            problems[path] = str(exc)
            try:
                version = (str(path), path.lstat().st_mtime_ns)
            except OSError:
                version = (str(path), 0)
            if version not in _reported:
                _reported.add(version)
                logger.warning("Ignoring role file %s: %s", path, exc)
            continue
        found[role_file.name] = role_file
    return found, problems


def convert_claude_agent(text: str, name: str) -> tuple[str, list[str]]:
    """Role file text for a Claude Code agent file; plus notes on changes."""
    meta, body = split_frontmatter(text, lenient=True)
    notes: list[str] = []
    raw_tools = meta.get("tools")
    if raw_tools is None:
        claude_tools: list[str] = []
        notes.append(
            "no tools listed: defaulting to read_file (add more by hand)"
        )
    elif isinstance(raw_tools, str):
        claude_tools = [t.strip() for t in raw_tools.split(",") if t.strip()]
    else:
        claude_tools = [str(t) for t in raw_tools]
    tools: list[str] = []
    for tool in claude_tools:
        mapped = CLAUDE_TOOL_NAMES.get(tool)
        if mapped is None:
            notes.append(f"dropped tool '{tool}' (no URSA equivalent)")
        elif mapped not in tools:
            tools.append(mapped)
    if not tools:
        tools = ["read_file"]
    if meta.get("model"):
        notes.append(
            f"ignored model '{meta['model']}': choose a tier in your config "
            f"(roles: {{{name}: <tier>}}) or add 'tier:' to the file"
        )
    description = " ".join(str(meta.get("description", "")).split())
    header = yaml.safe_dump(
        {"description": description, "tools": tools},
        sort_keys=False,
        allow_unicode=True,
        width=1000,
    )
    return f"---\n{header}---\n{body}\n", notes
