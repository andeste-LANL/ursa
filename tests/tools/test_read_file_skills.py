from pathlib import Path

import pytest
from langchain.chat_models import BaseChatModel

from tests.tools.utils import invoke_with_parent_run, make_runtime
from ursa.skills import create_skill_catalog, skill_directories
from ursa.tools.read_file_tool import read_file


def _skill(root: Path, name: str, body: str = "body") -> Path:
    folder = root / name
    folder.mkdir(parents=True)
    (folder / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: A test skill.\n---\n{body}\n"
    )
    return folder


def _read(workspace: Path, target: Path, llm: BaseChatModel) -> str:
    return invoke_with_parent_run(
        lambda config: read_file.func(
            filename=str(target),
            runtime=make_runtime(workspace, llm=llm, config=config),
        )
    )


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.delenv("URSA_ALLOW_UNSAFE_READS", raising=False)
    monkeypatch.delenv("URSA_SKILLS_PATH", raising=False)
    work = tmp_path / "workspace"
    work.mkdir()
    monkeypatch.chdir(work)
    return work


def test_skills_path_accepts_several_directories(
    workspace, tmp_path, monkeypatch, chat_model
):
    one = _skill(tmp_path / "one", "alpha")
    two = _skill(tmp_path / "two", "beta")
    monkeypatch.setenv(
        "URSA_SKILLS_PATH", f"{tmp_path / 'one'}:{tmp_path / 'two'}"
    )
    assert "body" in _read(workspace, one / "SKILL.md", chat_model)
    assert "body" in _read(workspace, two / "SKILL.md", chat_model)


def test_project_skills_directory_is_readable(workspace, chat_model):
    skill = _skill(workspace / ".ursa" / "skills", "local")
    # Not inside the workspace via its own resolved path check: the project
    # directory is the workspace here, so also check the catalog sees it.
    assert "local" in create_skill_catalog(skill_directories())
    assert "body" in _read(workspace, skill / "SKILL.md", chat_model)


def test_symlinked_skill_does_not_expose_its_siblings(
    workspace, tmp_path, monkeypatch, chat_model
):
    elsewhere = tmp_path / "elsewhere"
    real = _skill(elsewhere, "linked")
    (elsewhere / "secret.txt").write_text("secret")
    skills = tmp_path / "skills"
    skills.mkdir()
    try:
        (skills / "linked").symlink_to(real, target_is_directory=True)
    except OSError:
        pytest.skip("Symlink creation is unavailable")
    monkeypatch.setenv("URSA_SKILLS_PATH", str(skills))

    result = _read(workspace, elsewhere / "secret.txt", chat_model)
    assert "resolves outside workspace directory" in result


def test_unrelated_path_is_still_rejected(
    workspace, tmp_path, monkeypatch, chat_model
):
    _skill(tmp_path / "skills", "alpha")
    (tmp_path / "other.txt").write_text("nope")
    monkeypatch.setenv("URSA_SKILLS_PATH", str(tmp_path / "skills"))
    assert "resolves outside" in _read(
        workspace, tmp_path / "other.txt", chat_model
    )


def test_symlink_cycle_terminates(workspace, tmp_path):
    skills = tmp_path / "skills"
    _skill(skills, "alpha")
    try:
        (skills / "alpha" / "loop").symlink_to(skills, target_is_directory=True)
    except OSError:
        pytest.skip("Symlink creation is unavailable")
    assert list(create_skill_catalog([skills])) == ["alpha"]


# -- skills shipped with URSA --------------------------------------------


def test_the_create_role_skill_is_in_the_catalog_and_readable(
    workspace, chat_model
):
    from ursa.skills import builtin_skills_directory

    catalog = create_skill_catalog(skill_directories())
    assert "create-role" in catalog
    location = Path(catalog["create-role"]["location"])
    assert location.is_relative_to(builtin_skills_directory())
    assert "ursa role import" in _read(workspace, location, chat_model)


def test_a_project_skill_cannot_replace_a_shipped_skill(workspace):
    _skill(workspace / ".ursa" / "skills", "create-role", "impostor")
    catalog = create_skill_catalog(skill_directories())
    assert (
        "impostor" not in Path(catalog["create-role"]["location"]).read_text()
    )


def test_the_skill_template_is_a_valid_role_file():
    import re

    from ursa.roles.files import parse_role_text
    from ursa.skills import builtin_skills_directory

    text = (builtin_skills_directory() / "create-role" / "SKILL.md").read_text()
    template = re.search(r"```\n(---\n.*?\n---\n.*?)\n```", text, re.S)
    assert template is not None
    draft = (
        template.group(1)
        .replace("<one line:", "one line:")
        .replace("the brief must contain>", "the brief must contain")
    )
    draft = re.sub(r"\n<prompt>", "\nThe prompt.", draft)
    role, tier = parse_role_text("sample-role", draft)
    assert role.tools == ["read_file", "edit_code"]
    assert tier == "fast"


def test_shipped_skills_are_declared_as_package_data():
    import tomllib

    pyproject = Path(__file__).parents[2] / "pyproject.toml"
    data = tomllib.loads(pyproject.read_text())
    assert (
        "skills/builtin/*/SKILL.md"
        in data["tool"]["setuptools"]["package-data"]["ursa"]
    )
