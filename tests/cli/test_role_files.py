"""Role files, the user roles folder and ``ursa role``."""

from __future__ import annotations

import pytest

from ursa.cli import main
from ursa.cli.config import UrsaConfig
from ursa.roles.files import (
    convert_claude_agent,
    load_role_files,
    parse_role_text,
    read_role_file,
)
from ursa.util.crossplatform import user_roles_dir

GOOD = """---
description: Checks a patch for off-by-one errors.
tools: [read_file, run_command]
max_turns: 12
tier: fast
---
You review patches.
"""


@pytest.fixture
def roles_dir(tmp_path, monkeypatch):
    folder = tmp_path / "roles"
    folder.mkdir()
    monkeypatch.setenv("URSA_ROLES_DIR", str(folder))
    return folder


def test_user_roles_dir_follows_the_override_then_the_user_config(
    monkeypatch, tmp_path
):
    monkeypatch.setenv("URSA_ROLES_DIR", str(tmp_path / "x"))
    assert user_roles_dir() == tmp_path / "x"
    monkeypatch.delenv("URSA_ROLES_DIR")
    assert user_roles_dir().name == "roles"
    assert user_roles_dir().parent.name == "ursa"


def test_a_role_file_parses_into_a_role_and_tier():
    role, tier = parse_role_text("patch-checker", GOOD)
    assert role.tools == ["read_file", "run_command"]
    assert role.max_turns == 12
    assert role.prompt == "You review patches."
    assert tier == "fast"


def test_tools_may_be_a_comma_string():
    text = GOOD.replace("[read_file, run_command]", "read_file, edit_code")
    assert parse_role_text("x", text)[0].tools == ["read_file", "edit_code"]


@pytest.mark.parametrize(
    ("name", "text", "match"),
    [
        ("Bad_Name", GOOD, "invalid role name"),
        ("safety", GOOD, "reserved"),
        ("x", "no frontmatter", "frontmatter"),
        ("x", GOOD.replace("read_file", "teleport"), "unknown tools: teleport"),
        (
            "x",
            GOOD.replace("[read_file, run_command]", "[delegate]"),
            "no nesting",
        ),
        ("x", GOOD.replace("description:", "describe:"), "description"),
        ("x", GOOD.replace("max_turns: 12", "max_turns: 0"), "max_turns"),
        ("x", GOOD.replace("tier: fast", "tier: 3"), "tier"),
        ("x", GOOD.replace("tier: fast", "colour: red"), "colour"),
        ("x", GOOD.rsplit("---", 1)[0] + "---\n", "prompt"),
    ],
)
def test_invalid_role_files_are_rejected(name, text, match):
    with pytest.raises(ValueError, match=match):
        parse_role_text(name, text)


def test_symlinks_and_non_regular_files_are_rejected(roles_dir, tmp_path):
    real = tmp_path / "real.md"
    real.write_text(GOOD)
    (roles_dir / "linked.md").symlink_to(real)
    with pytest.raises(ValueError, match="symbolic"):
        read_role_file(roles_dir / "linked.md")
    (roles_dir / "dir.md").mkdir()
    with pytest.raises(ValueError, match="regular"):
        read_role_file(roles_dir / "dir.md")


def test_loading_skips_bad_files_and_reports_them(roles_dir):
    (roles_dir / "patch-checker.md").write_text(GOOD)
    (roles_dir / "broken.md").write_text("nope")
    (roles_dir / "notes.txt").write_text("ignored")
    found, problems = load_role_files()
    assert list(found) == ["patch-checker"]
    assert [p.name for p in problems] == ["broken.md"]


def test_resolve_folds_role_files_into_the_config(roles_dir):
    (roles_dir / "patch-checker.md").write_text(GOOD)
    config = UrsaConfig.model_validate({
        "llm_model": {"model": "openai:main"},
        "models": {"fast": {"model": "openai:small"}},
    }).resolve()
    assert "patch-checker" in config.agent_roles
    assert "patch-checker" in config.delegates
    assert config.roles["patch-checker"] == "fast"


def test_config_wins_over_a_role_file_of_the_same_name(roles_dir):
    (roles_dir / "patch-checker.md").write_text(GOOD)
    config = UrsaConfig.model_validate({
        "llm_model": {"model": "openai:main"},
        "models": {
            "fast": {"model": "openai:small"},
            "deep": {"model": "openai:big"},
        },
        "roles": {"patch-checker": "deep"},
        "agent_roles": {
            "patch-checker": {
                "description": "mine",
                "prompt": "p",
                "tools": ["read_file"],
            }
        },
    }).resolve()
    assert config.agent_roles["patch-checker"].description == "mine"
    assert config.roles["patch-checker"] == "deep"


def test_a_role_file_with_an_unknown_tier_uses_the_main_model(roles_dir):
    (roles_dir / "patch-checker.md").write_text(GOOD)
    config = UrsaConfig.model_validate({
        "llm_model": {"model": "openai:main"}
    }).resolve()
    assert "patch-checker" in config.agent_roles
    assert "patch-checker" not in config.roles


def test_resolving_twice_is_stable(roles_dir):
    (roles_dir / "patch-checker.md").write_text(GOOD)
    config = UrsaConfig.model_validate({"llm_model": {"model": "openai:main"}})
    once = config.resolve()
    twice = once.resolve()
    assert twice.delegates == once.delegates == ["patch-checker"]


def test_claude_agent_conversion_maps_tools_and_notes_the_rest():
    text = (
        "---\nname: helper\ndescription: Does: things\n"
        "tools: Read, Grep, Bash\nmodel: small-model\n---\nBody.\n"
    )
    converted, notes = convert_claude_agent(text, "helper")
    role, tier = parse_role_text("helper", converted)
    assert role.tools == ["read_file", "run_command"]
    assert role.description == "Does: things"
    assert tier is None
    assert any("Grep" in n for n in notes)
    assert any("small-model" in n for n in notes)


def test_cli_check_import_and_list(roles_dir, tmp_path, capsys):
    draft = tmp_path / "patch-checker.md"
    draft.write_text(GOOD)

    main(["role", "check", str(draft)])
    assert "OK" in capsys.readouterr().out

    main(["role", "import", str(draft)])
    assert (roles_dir / "patch-checker.md").read_text() == GOOD
    with pytest.raises(SystemExit):
        main(["role", "import", str(draft)])
    main(["role", "import", str(draft), "--force"])

    main(["role", "list"])
    assert "patch-checker" in capsys.readouterr().out


def test_cli_rejects_an_invalid_draft_without_installing(
    roles_dir, tmp_path, capsys
):
    draft = tmp_path / "bad.md"
    draft.write_text(GOOD.replace("read_file", "teleport"))
    with pytest.raises(SystemExit):
        main(["role", "import", str(draft)])
    assert list(roles_dir.iterdir()) == []
