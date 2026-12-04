"""Select package versions from the release tag before building artifacts."""

from __future__ import annotations

import os
from pathlib import Path

from packaging.version import InvalidVersion, Version


def release_environment(tag: str) -> dict[str, str]:
    """Normalize a release tag and configure both distributions' SCM versions.

    Args:
        tag: Selected release tag, optionally prefixed with v or V.

    Returns:
        The canonical release version and distribution-specific build overrides.

    Raises:
        ValueError: If the tag is not a PEP 440 version or has a local suffix
            that cannot be published to PyPI.
    """
    try:
        version = Version(tag)
    except InvalidVersion as error:
        raise ValueError(f"Invalid release tag: {tag!r}") from error
    if version.local is not None:
        raise ValueError("Release tags must not contain a local version suffix")
    canonical = str(version)
    return {
        "PAL_RELEASE_VERSION": canonical,
        "SETUPTOOLS_SCM_PRETEND_VERSION_FOR_PROTEUSLLP_ACTUARIAL_LIBRARY": canonical,
        "SETUPTOOLS_SCM_PRETEND_VERSION_FOR_PROTEUS_ACTUARIAL_LIBRARY": canonical,
    }


def main() -> None:
    """Append validated release build variables to the GitHub environment file.

    Raises:
        SystemExit: If the release tag or GitHub environment file is missing,
            or the tag is not a supported release version.
    """
    tag = os.environ.get("PAL_RELEASE_TAG")
    environment_file = os.environ.get("GITHUB_ENV")
    if not tag or not environment_file:
        raise SystemExit("PAL_RELEASE_TAG and GITHUB_ENV must be set")
    try:
        variables = release_environment(tag)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    with Path(environment_file).open("a", encoding="utf-8") as destination:
        for name, value in variables.items():
            destination.write(f"{name}={value}\n")
    print(f"Selected release version: {variables['PAL_RELEASE_VERSION']}")


if __name__ == "__main__":
    main()
