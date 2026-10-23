"""Enforce the dependency direction of the package.

The layering is only real if it is checked: an adapter that imports the use case
(or the domain importing the filesystem) turns the packages into decoration.  The
rule is one-way --

    domain  <-  infrastructure  <-  application

-- and the checks below apply it to the source tree, so a future import cannot
break it silently.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from rfstream.domain.backends import Backend
from rfstream.infrastructure.backends.fake import FakeBackend
from rfstream.infrastructure.backends.remote import RemoteBackend
from rfstream.infrastructure.backends.uhd import UHDBackend

PACKAGE = Path(__file__).resolve().parents[1] / "python" / "rfstream"

APPLICATION = {
    "rfstream.client",
    "rfstream.campaign",
    "rfstream.catalog",
    "rfstream.recovery",
    "rfstream.device",
    "rfstream.fakeserver",
}

FORBIDDEN: dict[str, set[str]] = {
    "domain": APPLICATION | {"rfstream.infrastructure"},
    "infrastructure": APPLICATION,
}


def imported_modules(path: Path) -> set[str]:
    """Return the absolute module names imported by ``path``.

    Relative imports are resolved against the file's own package, so
    ``from ...core import X`` inside ``rfstream/infrastructure/backends/fake.py``
    becomes ``rfstream.core``.

    Args:
        path: Python source file.

    Returns:
        Every module imported by the file, both absolute and resolved relative.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    package = path.relative_to(PACKAGE).with_suffix("").parts[:-1]
    absolute = ("rfstream", *package)
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0:
                if node.module:
                    found.add(node.module)
                continue
            base = absolute[: len(absolute) - (node.level - 1)]
            resolved = ".".join(base + tuple((node.module or "").split(".")))
            found.add(resolved.rstrip("."))
    return found


def modules_under(layer: str) -> list[Path]:
    """Return the Python files of one layer, sorted for stable failures."""
    return sorted((PACKAGE / layer).rglob("*.py"))


@pytest.mark.parametrize("layer", sorted(FORBIDDEN))
def test_a_layer_does_not_import_the_layers_above_it(layer: str) -> None:
    banned_modules = FORBIDDEN[layer]
    offenders: list[str] = []
    for path in modules_under(layer):
        for module in imported_modules(path):
            if any(
                module == banned or module.startswith(banned + ".") for banned in banned_modules
            ):
                offenders.append(f"{path.relative_to(PACKAGE)} imports {module}")
    assert not offenders, "\n".join(offenders)


def test_the_domain_is_importable_without_the_outer_layers() -> None:
    """`import rfstream.domain` must not drag in numpy-free adapters by accident."""
    forbidden = {
        module
        for path in modules_under("domain")
        for module in imported_modules(path)
        if module.startswith(("rfstream.infrastructure", "rfstream.client"))
    }
    assert not forbidden


def test_the_shims_are_the_only_users_of_the_old_paths() -> None:
    """Internal code imports the real modules; only the shims keep old names."""
    shims = {"fake.py", "file.py", "hdf5.py", "observation.py", "udp.py", "uhd.py"}
    offenders: list[str] = []
    for path in sorted(PACKAGE.glob("*.py")):
        if path.name in shims:
            continue
        for module in imported_modules(path):
            if module in {
                "rfstream.fake",
                "rfstream.file",
                "rfstream.hdf5",
                "rfstream.observation",
                "rfstream.udp",
                "rfstream.uhd",
            }:
                offenders.append(f"{path.name} imports {module}")
    assert not offenders, "\n".join(offenders)


@pytest.mark.parametrize("backend", [FakeBackend, RemoteBackend, UHDBackend])
def test_every_backend_satisfies_the_domain_contract(backend: type) -> None:
    """The Protocol is the only thing the client knows; keep it honest.

    ``issubclass`` is not available here: ``Backend`` declares the ``source``
    attribute, and a runtime-checkable protocol with data members only supports
    ``isinstance``.
    """
    assert isinstance(_unstarted(backend), Backend)


def _unstarted(backend: type) -> object:
    """Build a backend without touching hardware or sockets."""
    if backend is FakeBackend:
        return FakeBackend()
    if backend is RemoteBackend:
        return RemoteBackend(host="127.0.0.1")
    return UHDBackend(address="127.0.0.1")
