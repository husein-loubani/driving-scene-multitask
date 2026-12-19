"""
Fingerprints for every result cached on disk.

A cached result is reused only when the fingerprint stored beside it matches
the fingerprint of the inputs, the settings and the code that would produce it
now. Change the training frames, a label, a hyperparameter, a seed, a line of
the network or one of the constants it reads, and the old result is recomputed
instead of being reloaded because its name still matches.
"""

from __future__ import annotations

import ast
import hashlib
import importlib
import importlib.util
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import torch

STAMP_NAME = "fingerprint.txt"
DIGEST_LENGTH = 16
PACKAGE = "driving_scenes"
CONFIG_MODULE = f"{PACKAGE}.config"


def fingerprint(*parts) -> str:
    """A short SHA-256 over arrays, tensors, mappings, sequences, strings and numbers."""
    digest = hashlib.sha256()
    for part in parts:
        _feed(digest, part)
    return digest.hexdigest()[:DIGEST_LENGTH]


def _feed(digest, part) -> None:
    if isinstance(part, torch.Tensor):
        part = part.detach().cpu().numpy()
    if isinstance(part, np.ndarray):
        array = part.astype(str) if part.dtype == object else np.ascontiguousarray(part)
        digest.update(f"array{array.dtype}{array.shape}".encode())
        digest.update(array.tobytes())
    elif isinstance(part, Mapping):
        digest.update(f"map{len(part)}".encode())
        for key in sorted(part, key=str):
            _feed(digest, str(key))
            _feed(digest, part[key])
    elif isinstance(part, list | tuple):
        digest.update(f"seq{len(part)}".encode())
        for item in part:
            _feed(digest, item)
    else:
        digest.update(f"{type(part).__name__}:{part!r}".encode())


def code_digest(module: str) -> str:
    """
    A fingerprint of the code behind a module, for the keys of what that code computes.

    It covers the module and every module of the package it imports, directly or
    through another, as code: docstrings, comments and layout are left out, so
    rewording a docstring keeps the caches while changing a line of logic does
    not. It also covers the value of every constant those modules take from
    `config`, except locations on disk, which differ between machines and say
    nothing about what is computed. A module that imports `config` whole
    depends on every constant.
    """
    sources: dict[str, str] = {}
    constants: set[str] = set()
    pending = [module]
    while pending:
        name = pending.pop()
        if name in sources or name == CONFIG_MODULE:
            continue
        tree = ast.parse(Path(importlib.util.find_spec(name).origin).read_text())
        imported, taken = _package_imports(tree)
        sources[name] = ast.unparse(_without_docstrings(tree))
        constants |= taken
        pending.extend(imported)
    config = importlib.import_module(CONFIG_MODULE)
    if "*" in constants:
        constants = {name for name in vars(config) if name.isupper()}
    values = {
        name: getattr(config, name)
        for name in sorted(constants)
        if not isinstance(getattr(config, name), Path)
    }
    return fingerprint("code", sources, values)


def _package_imports(tree: ast.Module) -> tuple[set[str], set[str]]:
    """The package's modules a module imports, and the names it takes from `config`."""
    modules: set[str] = set()
    constants: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and _in_package(node.module or ""):
            if node.module == CONFIG_MODULE:
                constants |= {alias.name for alias in node.names}
            elif importlib.util.find_spec(node.module).submodule_search_locations is not None:
                # `from driving_scenes import cache` names a module, not a function.
                modules |= {f"{node.module}.{alias.name}" for alias in node.names}
            else:
                modules.add(node.module)
        elif isinstance(node, ast.Import):
            modules |= {alias.name for alias in node.names if _in_package(alias.name)}
    if CONFIG_MODULE in modules:
        constants.add("*")
    return modules, constants


def _in_package(name: str) -> bool:
    return name == PACKAGE or name.startswith(f"{PACKAGE}.")


def _without_docstrings(tree: ast.Module) -> ast.Module:
    for node in ast.walk(tree):
        if isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
            first = node.body[0] if node.body else None
            if (
                isinstance(first, ast.Expr)
                and isinstance(first.value, ast.Constant)
                and isinstance(first.value.value, str)
            ):
                node.body = node.body[1:] or [ast.Pass()]
    return tree


def stamp_path(target: Path) -> Path:
    """
    Where a target's fingerprint lives: inside a run folder, or beside a cached file.

    A folder is recognized on disk rather than by its name, since run names such
    as `lr_0.0001` contain dots. A target that does not exist yet is never
    current, so its stamp location only matters once it has been written.
    """
    target = Path(target)
    if target.is_dir():
        return target / STAMP_NAME
    return target.with_name(target.name + ".fingerprint")


def is_current(target: Path, key: str) -> bool:
    """True when the target exists and was produced from exactly these inputs."""
    stamp = stamp_path(target)
    return target.exists() and stamp.exists() and stamp.read_text().strip() == key


def record(target: Path, key: str) -> None:
    stamp = stamp_path(target)
    stamp.parent.mkdir(parents=True, exist_ok=True)
    stamp.write_text(key + "\n")


def read_stamp(target: Path) -> str:
    """The fingerprint a finished run or cached file was recorded with."""
    return stamp_path(target).read_text().strip()
