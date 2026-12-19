"""Tests for the fingerprints that decide when a cached result can be reused."""

from __future__ import annotations

import importlib
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

from driving_scenes import cache, config
from driving_scenes.cache import (
    code_digest,
    fingerprint,
    is_current,
    read_stamp,
    record,
    stamp_path,
)


def test_the_same_inputs_give_the_same_fingerprint():
    parts = (
        np.arange(6, dtype=np.float32).reshape(2, 3),
        ["a.jpg", "b.jpg"],
        {"lr": 3e-5, "epochs": 4},
        42,
    )
    assert fingerprint(*parts) == fingerprint(*parts)


def test_any_change_in_data_settings_or_order_changes_the_fingerprint():
    base = fingerprint(np.array([1.0, 2.0]), {"lr": 3e-5}, 42)
    assert fingerprint(np.array([1.0, 2.5]), {"lr": 3e-5}, 42) != base
    assert fingerprint(np.array([1.0, 2.0]), {"lr": 1e-4}, 42) != base
    assert fingerprint(np.array([1.0, 2.0]), {"lr": 3e-5}, 43) != base
    assert fingerprint(np.array([2.0, 1.0]), {"lr": 3e-5}, 42) != base


def test_dictionary_order_does_not_matter_but_dtype_does():
    assert fingerprint({"a": 1, "b": 2}) == fingerprint({"b": 2, "a": 1})
    assert fingerprint(np.array([1, 2], dtype=np.int64)) != fingerprint(
        np.array([1, 2], dtype=np.int32)
    )


def test_tensors_hash_like_their_arrays():
    values = np.arange(4, dtype=np.float32)
    assert fingerprint(torch.from_numpy(values)) == fingerprint(values)


def test_a_target_is_current_only_with_a_matching_stamp(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    assert not is_current(run, "abc"), "no stamp yet"
    record(run, "abc")
    assert stamp_path(run) == run / "fingerprint.txt"
    assert is_current(run, "abc") and not is_current(run, "xyz")
    assert read_stamp(run) == "abc"


def test_a_cached_file_keeps_its_stamp_beside_it(tmp_path):
    path = tmp_path / "scores.npy"
    record(path, "abc")
    assert stamp_path(path) == tmp_path / "scores.npy.fingerprint"
    assert not is_current(path, "abc"), "the stamp alone is not a cached result"
    np.save(path, np.zeros(2))
    assert is_current(path, "abc")


def test_a_run_folder_with_a_dot_in_its_name_keeps_its_stamp_inside(tmp_path):
    run = tmp_path / "lr_0.0001"
    run.mkdir()
    record(run, "abc")
    assert (run / "fingerprint.txt").exists() and is_current(run, "abc")


def write_package(root: Path, constant: int = 1, other: int = 2, logic: str = "A + 1") -> None:
    """A two-module package with its own config, standing in for driving_scenes."""
    package = root / "toypackage"
    package.mkdir(exist_ok=True)
    (package / "__init__.py").write_text("")
    (package / "config.py").write_text(
        f"from pathlib import Path\nA = {constant}\nB = {other}\nROOT = Path('{root}')\n"
    )
    (package / "core.py").write_text(
        f'"""Core."""\nfrom toypackage.config import A, ROOT\n\n\ndef f():\n    return {logic}\n'
    )
    (package / "user.py").write_text(
        "from toypackage import core\n\n\ndef g():\n    return core.f()\n"
    )


def digest_of(root: Path, monkeypatch, **package) -> str:
    write_package(root, **package)
    # A rewritten file of the same size within the same second would load from stale bytecode.
    shutil.rmtree(root / "toypackage" / "__pycache__", ignore_errors=True)
    importlib.invalidate_caches()
    for name in [name for name in sys.modules if name.startswith("toypackage")]:
        del sys.modules[name]
    monkeypatch.syspath_prepend(str(root))
    monkeypatch.setattr(cache, "PACKAGE", "toypackage")
    monkeypatch.setattr(cache, "CONFIG_MODULE", "toypackage.config")
    return code_digest("toypackage.user")


def test_the_code_fingerprint_follows_imports_and_the_constants_they_read(tmp_path, monkeypatch):
    base = digest_of(tmp_path, monkeypatch)
    assert digest_of(tmp_path, monkeypatch) == base
    assert digest_of(tmp_path, monkeypatch, logic="A + 2") != base, "a line of an imported module"
    assert digest_of(tmp_path, monkeypatch, constant=5) != base, "a constant the code reads"
    assert digest_of(tmp_path, monkeypatch, other=7) == base, "a constant nobody reads"


def test_docstrings_comments_and_locations_leave_the_code_fingerprint_alone(tmp_path, monkeypatch):
    base = digest_of(tmp_path, monkeypatch)
    core = tmp_path / "toypackage" / "core.py"
    core.write_text(core.read_text().replace('"""Core."""', '"""Reworded."""\n# A comment.'))
    assert code_digest("toypackage.user") == base
    monkeypatch.setattr(sys.modules["toypackage.config"], "ROOT", tmp_path / "elsewhere")
    assert code_digest("toypackage.user") == base, "a path says nothing about the result"


def test_the_training_fingerprint_covers_the_road_head_constants(monkeypatch):
    base = code_digest("driving_scenes.modeling.train")
    monkeypatch.setattr(config, "ROAD_HEAD_GROUPS", config.ROAD_HEAD_GROUPS // 2)
    assert code_digest("driving_scenes.modeling.train") != base
    monkeypatch.undo()
    monkeypatch.setattr(config, "RAW_DIR", Path("/somewhere/else"))
    assert code_digest("driving_scenes.modeling.train") == base
