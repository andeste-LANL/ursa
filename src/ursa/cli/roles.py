"""Manage the user's delegation role files (``ursa role ...``)."""

# ruff: noqa: T201

from __future__ import annotations

import os
import sys
import tempfile
from argparse import SUPPRESS
from pathlib import Path

from jsonargparse import ArgumentParser

from ursa.roles import builtin_roles, check_role_name
from ursa.roles.files import (
    convert_claude_agent,
    load_role_files,
    parse_role_text,
    read_role_file,
    split_frontmatter,
)
from ursa.util.crossplatform import user_roles_dir


def add_roles_subcommands(subparsers) -> None:
    """Add ``ursa role`` commands.

    The command is ``role``, not ``roles``: the top-level ``roles`` option of
    the configuration already owns that name in the parsed namespace.
    """
    roles_parser = ArgumentParser()
    subparsers.add_subcommand(
        "role",
        roles_parser,
        help="List, check and import delegation role files",
        dest="subcommand",
    )
    commands = roles_parser.add_subcommands(required=True)

    list_parser = ArgumentParser()
    list_parser.add_argument("--handler", default=None, help=SUPPRESS)
    commands.add_subcommand(
        "list", list_parser, help="List built-in roles and your role files"
    )
    list_parser.set_defaults(handler=list_roles)

    check_parser = ArgumentParser()
    check_parser.add_argument("file", type=Path, help="Role file to validate")
    check_parser.add_argument("--handler", default=None, help=SUPPRESS)
    commands.add_subcommand(
        "check", check_parser, help="Validate a role file without installing"
    )
    check_parser.set_defaults(handler=check_role)

    import_parser = ArgumentParser()
    import_parser.add_argument(
        "file",
        type=Path,
        help=(
            "Role file to install. A Claude Code agent file (frontmatter "
            "with a 'name') is converted."
        ),
    )
    import_parser.add_argument(
        "--name", default=None, help="Role name (default: from the file)"
    )
    import_parser.add_argument(
        "--force",
        action="store_true",
        default=False,
        help="Replace an installed role of the same name",
    )
    import_parser.add_argument("--handler", default=None, help=SUPPRESS)
    commands.add_subcommand(
        "import",
        import_parser,
        help="Validate a role file and install it in your roles folder",
    )
    import_parser.set_defaults(handler=import_role)

    roles_parser.default_env = False


def _short(description: str, width: int = 100) -> str:
    return (
        description
        if len(description) <= width
        else (description[: width - 1].rstrip() + "…")
    )


def _summary(name: str, role, tier: str | None) -> str:
    tier_text = f", tier {tier}" if tier else ""
    return (
        f"{name}: {_short(role.description)}\n"
        f"  tools: {', '.join(role.tools)}; max_turns {role.max_turns}"
        f"{tier_text}"
    )


def list_roles(**_) -> None:
    print("Built-in roles (enable them with `delegates`):")
    for name, role in builtin_roles().items():
        print(f"  {name}: {_short(role.description)}")
    folder = user_roles_dir()
    found, problems = load_role_files(folder)
    print(f"\nYour role files in {folder} (enabled automatically):")
    if not found and not problems:
        print("  none")
    for name, role_file in found.items():
        tier = f" [tier {role_file.tier}]" if role_file.tier else ""
        print(f"  {name}{tier}: {_short(role_file.role.description)}")
    for path, problem in problems.items():
        print(f"  IGNORED {path.name}: {problem}")


def check_role(file: Path, **_) -> None:
    try:
        role_file = read_role_file(file)
    except ValueError as exc:
        print(f"{file}: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    print(f"OK  {_summary(role_file.name, role_file.role, role_file.tier)}")
    if "run_command" in role_file.role.tools:
        print(
            "  note: run_command runs shell commands; the role is refused "
            "while the sandbox is off."
        )


def import_role(
    file: Path, name: str | None = None, force: bool = False, **_
) -> None:
    try:
        text = file.read_text(encoding="utf-8")
        meta, _body = split_frontmatter(text, lenient=True)
        notes: list[str] = []
        if "name" in meta:
            name = name or str(meta["name"])
            text, notes = convert_claude_agent(text, check_role_name(name))
        name = name or file.stem
        check_role_name(name)
        role, tier = parse_role_text(name, text)
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        print(f"{file}: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

    folder = user_roles_dir()
    target = folder / f"{name}.md"
    if (target.exists() or target.is_symlink()) and not force:
        print(f"{target} exists; use --force to replace it.", file=sys.stderr)
        raise SystemExit(1)
    folder.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=folder, prefix=".role-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.chmod(tmp, 0o644)
        os.replace(tmp, target)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    print(f"Installed {target}")
    print(_summary(name, role, tier))
    for note in notes:
        print(f"  note: {note}")
    print("It applies to sessions started from now on.")
