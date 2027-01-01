"""The pages keep up with the code. What no test can see, such as prose, is on the list in AGENTS.md."""

import ast
import re
import runpy
from pathlib import Path

import pytest

from zarr_checkup.cli import main

ROOT = Path(__file__).parents[1]
SRC = ROOT / "src" / "zarr_checkup"
ON_GITHUB = "https://github.com/siligam/zarr-checkup/blob/main/"  # the README is also shown on PyPI
PAGES = {
    name: (ROOT / name).read_text("utf-8")
    for name in ("README.md", "docs/rules.md", "docs/reading-a-report.md")
}
AGENTS = (ROOT / "AGENTS.md").read_text("utf-8")
SNIPPETS = [
    pytest.param(re.sub("^" + indent, "", code, flags=re.MULTILINE), id=f"{name}-{i}")
    for name, text in PAGES.items()
    for i, (indent, code) in enumerate(
        re.findall(r"^( *)```python\n(.*?)^ *```", text, re.DOTALL | re.MULTILINE)
    )
]


@pytest.fixture(scope="module")
def example(tmp_path_factory):
    """The folder with the made-up store of the README."""
    folder = tmp_path_factory.mktemp("docs")
    runpy.run_path(str(ROOT / "docs" / "example_store.py"))["main"](str(folder / "example.zarr"))
    return folder


def findings_in_code() -> set[str]:
    """The second argument of every `rep.add(level, kind, ...)` and `Finding(level, kind, ...)`."""
    calls = [
        n
        for p in SRC.glob("*.py")
        for n in ast.walk(ast.parse(p.read_text("utf-8")))
        if isinstance(n, ast.Call)
    ]
    named = [c for c in calls if getattr(c.func, "attr", getattr(c.func, "id", "")) in {"add", "Finding"}]
    return {c.args[1].value for c in named if len(c.args) > 1 and isinstance(c.args[1], ast.Constant)}


def test_every_finding_is_explained_and_every_explained_finding_exists():
    explained = re.findall(r"^\| `([\w-]+)` \| (?:CHECK|NOTE) \|", PAGES["docs/rules.md"], re.MULTILINE)
    assert len(explained) == len(set(explained)) >= 20
    assert set(explained) == findings_in_code()


def test_readme_shows_what_the_example_prints(example, monkeypatch, capsys):
    command, shown = re.search(
        r"^\$ zarr-checkup (.*?)\n(.*?)^```", PAGES["README.md"], re.DOTALL | re.MULTILINE
    ).groups()
    monkeypatch.chdir(example)
    assert main(command.split()) == 1
    seconds = re.compile(r"[\d.]+ s$", re.MULTILINE)
    assert seconds.sub("", capsys.readouterr().out) == seconds.sub("", shown)


@pytest.mark.parametrize("code", SNIPPETS)
def test_python_on_the_pages_runs(example, monkeypatch, capsys, code):
    monkeypatch.chdir(example)
    main(["example.zarr", "--json"])
    Path("report.json").write_text(capsys.readouterr().out)
    exec(code.replace("path/to/store.zarr", "example.zarr"), {})  # noqa: S102 - our own pages


def test_there_are_snippets_to_try():
    assert len(SNIPPETS) >= 3


def test_options_on_the_pages_exist(capsys):
    with pytest.raises(SystemExit):
        main(["--help"])
    options = set(re.findall(r"--[a-z]+", capsys.readouterr().out))
    for name, text in PAGES.items():
        assert set(re.findall(r"(?<![\w-])--[a-z]+", text)) <= options, name


def test_agents_md_names_every_module_and_only_files_that_exist():
    modules = {f"src/zarr_checkup/{p.name}" for p in SRC.glob("*.py") if not p.name.startswith("__")}
    named = set(re.findall(r"`((?:src|tests|docs|\.github)/[^`\s]+|[\w-]+\.(?:md|toml))`", AGENTS))
    assert modules <= named
    assert sorted(n for n in named if not (ROOT / n).is_file()) == []


def test_links_between_the_pages_work():
    for name, text in PAGES.items():
        for link in re.findall(r"\]\(([^)]+)\)", text):
            file, _, heading = link.partition("#")
            if file.startswith(ON_GITHUB):
                target = ROOT / file.removeprefix(ON_GITHUB)
            elif file.startswith(("https:", "http:")):
                continue
            else:
                assert name != "README.md", f"does not work on PyPI: {link}"
                target = (ROOT / name).parent / file
            assert target.is_file(), f"{name}: {link}"
            headings = re.findall(r"^#+ (.+)", target.read_text("utf-8"), re.MULTILINE)
            assert not heading or heading in {h.lower().replace(" ", "-") for h in headings}, (
                f"{name}: {link}"
            )
