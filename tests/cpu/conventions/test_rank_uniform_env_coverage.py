"""AST gate ensuring 100% of training HALO_* toggles are rank-uniform and never cached at module import."""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

from tests.common.repo import REPO_ROOT

_HALO_ENV_RE = re.compile(r"^HALO_[A-Z0-9_]+$")

_LOCAL_ENV_PREFIXES = ("HALO_S3_", "HALO_SANDBOX_")
_LOCAL_ENV_SUFFIXES = (
    "_TIMEOUT_SECONDS",
    "_DATA_ROOT",
    "_TORCH_NUM_THREADS",
    "_EVAL_EXTRA_BODY",
    "_PREFLIGHT_PARALLELISM",
    "_WEIGHT_SYNC_MEM_LOG",
)

_UPSTREAM_STATIC_ENV_MODULES = frozenset(
    {
        "data.sources.dataset_cache",
        "data.sources.s3_client",
        "diagnostics.py_spy",
        "distributed.expert_parallel.deepep.capacity",
        "distributed.expert_parallel.deepep.settings",
        "distributed.grad_reduce",
        "kernels.fused_glu",
        "trainers.grpo.rollout.engine_preflight",
        "weight_sync.chunking",
        "weight_sync.clients.base",
        "weight_sync.transport.bounded_waits",
    }
)


def _is_rank_local(var: str) -> bool:
    return var.startswith(_LOCAL_ENV_PREFIXES) or var.endswith(_LOCAL_ENV_SUFFIXES)


def _dotted_module(py: Path, pkg_root: Path) -> str:
    rel = py.relative_to(pkg_root).with_suffix("")
    return ".".join(rel.parts)


def _extract_halo_env_vars_in_file(src: str) -> set[str]:
    tree = ast.parse(src)
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            for arg in [*node.args, *(kw.value for kw in node.keywords)]:
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and _HALO_ENV_RE.match(arg.value):
                    found.add(arg.value)
    return found


def _extract_rank_uniform_keys(ru_src: str) -> set[str]:
    tree = ast.parse(ru_src)
    keys: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "rank_uniform_settings":
            for sub in ast.walk(node):
                if isinstance(sub, ast.Dict):
                    for k in sub.keys:
                        if isinstance(k, ast.Constant) and isinstance(k.value, str) and _HALO_ENV_RE.match(k.value):
                            keys.add(k.value)
    return keys


def _find_top_level_env_caches(pkg_root: Path) -> list[str]:
    env_src = (pkg_root / "env.py").read_text(encoding="utf-8")
    env_funcs = {n.name for n in ast.parse(env_src).body if isinstance(n, ast.FunctionDef)}
    violations: list[str] = []
    for py in sorted(pkg_root.rglob("*.py")):
        mod = _dotted_module(py, pkg_root)
        if mod == "env" or mod in _UPSTREAM_STATIC_ENV_MODULES:
            continue
        src = py.read_text(encoding="utf-8")
        if ".env" not in src:
            continue
        tree = ast.parse(src)
        imported: set[str] = set()
        for node in tree.body:
            if isinstance(node, ast.ImportFrom) and node.module and node.module.endswith(".env"):
                for alias in node.names:
                    imported.add(alias.asname or alias.name)
        for node in tree.body:
            if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
                for sub in ast.walk(node.value):
                    if isinstance(sub, ast.Call):
                        fn = sub.func
                        nm = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else None)
                        if nm in imported and nm in env_funcs:
                            violations.append(f"{mod}:{node.lineno} caches env.{nm}() at import time")
    return violations


def scan_rank_uniform_coverage(pkg_root: Path) -> list[str]:
    issues: list[str] = []
    ru_path = pkg_root / "distributed" / "rank_uniform_env.py"
    ru_keys = _extract_rank_uniform_keys(ru_path.read_text(encoding="utf-8"))
    defined: dict[str, set[str]] = {}
    for py in sorted(pkg_root.rglob("*.py")):
        mod = _dotted_module(py, pkg_root)
        if mod == "distributed.rank_uniform_env":
            continue
        for var in _extract_halo_env_vars_in_file(py.read_text(encoding="utf-8")):
            if not _is_rank_local(var):
                defined.setdefault(var, set()).add(mod)
    for var in sorted(defined):
        if var not in ru_keys:
            issues.append(f"unregistered toggle {var} read in {sorted(defined[var])}")
    issues.extend(_find_top_level_env_caches(pkg_root))
    return issues


def test_all_halo_toggles_registered_and_never_cached_at_import():
    issues = scan_rank_uniform_coverage(REPO_ROOT / "halo")
    assert issues == [], "Rank-uniform env violations:\n" + "\n".join(issues)


def test_detector_catches_unregistered_toggle_and_import_cache(tmp_path: Path):
    pkg_name = "samplepkg"
    pkg = tmp_path / pkg_name
    (pkg / "distributed").mkdir(parents=True)
    (pkg / "kernels").mkdir(parents=True)
    (pkg / "env.py").write_text(
        'def env_flag(name, default=False): return default\n'
        'def rogue_toggle_enabled(): return env_flag("HALO_ROGUE_TOGGLE", True)\n',
        encoding="utf-8",
    )
    (pkg / "distributed" / "rank_uniform_env.py").write_text(
        "def rank_uniform_settings(): return {}\n",
        encoding="utf-8",
    )
    (pkg / "kernels" / "bad.py").write_text(
        f"from {pkg_name}.env import rogue_toggle_enabled\n"
        "_ROGUE = rogue_toggle_enabled()\n",
        encoding="utf-8",
    )
    issues = scan_rank_uniform_coverage(pkg)
    assert any("HALO_ROGUE_TOGGLE" in m for m in issues)
    assert any("kernels.bad:2" in m for m in issues)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
