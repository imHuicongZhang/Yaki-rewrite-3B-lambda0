"""Regression tests for the pinned cuSPARSELt ARM64 packaging discrepancy."""
import hashlib
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from packaging.tags import Tag

from scripts import check_dependencies as checks


def run_check(monkeypatch, rc=1, log=checks.MESSAGE + "\n", system="linux", machine="aarch64"):
    monkeypatch.setattr(checks.sys, "platform", system)
    monkeypatch.setattr(checks.platform, "machine", lambda: machine)
    run = Mock(return_value=SimpleNamespace(returncode=rc, stdout=log))
    monkeypatch.setattr(checks.subprocess, "run", run)
    result = checks.main()
    assert run.call_args.args[0] == [checks.sys.executable, "-I", "-m", "pip", "--isolated", "--no-cache-dir", "check"]
    assert run.call_args.kwargs["stderr"] == checks.subprocess.STDOUT
    return result


@pytest.mark.parametrize("options,expected,verified", [
    ({"rc": 0, "log": "No broken requirements found.\n", "machine": "x86_64"}, 0, False),
    ({"rc": 0, "log": "No broken requirements found.\n"}, 0, True),
    ({}, 0, True),
    ({"machine": "x86_64"}, 1, False),
    ({"system": "darwin"}, 1, False),
    ({"rc": 2}, 1, False),
    ({"log": ""}, 1, False),
    ({"log": checks.MESSAGE.replace("0.8.0", "0.8.1")}, 1, False),
    ({"log": checks.MESSAGE + "\nmissing dependency\n"}, 1, False),
    ({"log": "WARNING: another problem\n" + checks.MESSAGE}, 1, False),
    ({"log": checks.MESSAGE + "\n" + checks.MESSAGE}, 1, False),
])
def test_strict_diagnostic(monkeypatch, options, expected, verified):
    verify = Mock()
    monkeypatch.setattr(checks, "verify_arm_wheel", verify)
    assert run_check(monkeypatch, **options) == expected
    assert verify.call_count == int(verified)


@pytest.fixture
def installed(tmp_path, monkeypatch):
    root = tmp_path / "rewrite"
    monkeypatch.setattr(checks.sys, "prefix", str(root))
    files = {}
    for rel in checks.DIGESTS:
        path = root / rel
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(rel.encode())
        files[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setattr(checks, "DIGESTS", files)
    dist = SimpleNamespace(version=checks.VERSION, locate_file=lambda rel: root / rel)
    monkeypatch.setattr(checks.metadata, "distributions", lambda *, name: [dist] if name == checks.NAME else [])
    monkeypatch.setattr("packaging.tags.sys_tags", lambda: iter([Tag("py3", "none", "manylinux2014_aarch64")]))
    load = Mock(return_value=SimpleNamespace(cusparseLtInit=object()))
    monkeypatch.setattr(checks.ctypes, "CDLL", load)
    return root, dist, load


def test_verified_library_is_loaded_by_absolute_path(installed, monkeypatch):
    root, _, load = installed
    assert run_check(monkeypatch) == 0
    load.assert_called_once_with(str((root / checks.LIB).resolve()))


@pytest.mark.parametrize("rel", list(checks.DIGESTS))
def test_reject_changed_files(installed, monkeypatch, rel):
    root, _, load = installed
    (root / rel).write_bytes(b"changed")
    assert run_check(monkeypatch) == 1
    assert run_check(monkeypatch, 0, "No broken requirements found.\n") == 1
    load.assert_not_called()


@pytest.mark.parametrize("problem", [
    "wrong-version", "duplicate", "unsupported-tag", "wrong-pin", "load-error", "missing-symbol", "outside",
])
def test_reject_unverified_library(installed, monkeypatch, problem, tmp_path):
    root, dist, load = installed
    if problem == "wrong-version":
        dist.version = "0.8.1"
    elif problem == "duplicate":
        monkeypatch.setattr(checks.metadata, "distributions", lambda **kw: [dist, dist])
    elif problem == "unsupported-tag":
        monkeypatch.setattr("packaging.tags.sys_tags", lambda: iter([]))
    elif problem == "wrong-pin":
        monkeypatch.setattr(checks, "WHEEL_SHA", "0" * 64)
    elif problem == "load-error":
        load.side_effect = OSError("missing dependency")
    elif problem == "missing-symbol":
        load.return_value = object()
    elif problem == "outside":
        lib = root / checks.LIB
        moved = lib.rename(tmp_path / "external-lib")
        lib.symlink_to(moved)
    assert run_check(monkeypatch) == 1
    assert load.call_count == int(problem in ("load-error", "missing-symbol"))
