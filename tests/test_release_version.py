"""Release tag selection must control both package build versions."""

import runpy
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "prepare_release_version.py"
release_environment = runpy.run_path(str(SCRIPT))["release_environment"]


@pytest.mark.parametrize(
    ("tag", "expected"),
    [
        ("V0.4.3", "0.4.3"),
        ("v0.4.4", "0.4.4"),
        ("0.4.4", "0.4.4"),
        ("v0.4.4rc1", "0.4.4rc1"),
        ("v0.4.4-post1", "0.4.4.post1"),
        ("v0.4.4-dev1", "0.4.4.dev1"),
    ],
)
def test_canonical_version_controls_both_distribution_overrides(tag, expected):
    variables = release_environment(tag)
    assert variables["PAL_RELEASE_VERSION"] == expected
    assert variables["SETUPTOOLS_SCM_PRETEND_VERSION_FOR_PROTEUSLLP_ACTUARIAL_LIBRARY"] == expected
    assert variables["SETUPTOOLS_SCM_PRETEND_VERSION_FOR_PROTEUS_ACTUARIAL_LIBRARY"] == expected
    assert "SETUPTOOLS_SCM_PRETEND_VERSION" not in variables


@pytest.mark.parametrize("tag", ["", "release-latest", "v0.4.4+local", "v0.4.4\nOTHER=value"])
def test_unpublishable_versions_rejected(tag):
    with pytest.raises(ValueError):
        release_environment(tag)


def test_ci_environment_appended_before_builds(tmp_path, monkeypatch, capsys):
    path = tmp_path / "github-env"
    path.write_text("EXISTING=value\n")
    monkeypatch.setenv("PAL_RELEASE_TAG", "V0.4.4")
    monkeypatch.setenv("GITHUB_ENV", str(path))
    monkeypatch.chdir(tmp_path)
    runpy.run_path(str(SCRIPT), run_name="__main__")
    assert "Selected release version: 0.4.4" in capsys.readouterr().out
    lines = path.read_text().splitlines()
    assert lines[0] == "EXISTING=value"
    assert dict(line.split("=", 1) for line in lines[1:]) == release_environment("V0.4.4")


def test_invalid_tag_cannot_modify_ci_environment(tmp_path, monkeypatch):
    path = tmp_path / "github-env"
    path.write_text("EXISTING=value\n")
    monkeypatch.setenv("PAL_RELEASE_TAG", "v0.4.4\nOTHER=value")
    monkeypatch.setenv("GITHUB_ENV", str(path))
    with pytest.raises(SystemExit, match="Invalid release tag"):
        runpy.run_path(str(SCRIPT), run_name="__main__")
    assert path.read_text() == "EXISTING=value\n"


@pytest.mark.parametrize(("tag", "expected"), [("V0.4.3", "0.4.3"), ("v0.4.4", "0.4.4")])
def test_selected_tag_controls_scm_with_two_tags_on_one_commit(tmp_path, monkeypatch, tag, expected):
    scm = pytest.importorskip("setuptools_scm")
    git = shutil.which("git")
    if git is None:
        pytest.skip("git is required for the release-version fixture")

    def command(*args):
        subprocess.run(  # noqa: S603 - fixed git commands in an isolated fixture directory
            [git, "-C", str(tmp_path), *args], check=True, capture_output=True
        )

    command("init")
    command(
        "-c",
        "user.name=Release Test",
        "-c",
        "user.email=release@example.invalid",
        "commit",
        "--allow-empty",
        "-m",
        "Fixture",
    )
    command("tag", "V0.4.3")
    command("tag", "v0.4.4")
    for name, value in release_environment(tag).items():
        monkeypatch.setenv(name, value)
    for distribution in ("proteusllp-actuarial-library", "proteus-actuarial-library"):
        assert scm.get_version(root=str(tmp_path), dist_name=distribution) == expected
