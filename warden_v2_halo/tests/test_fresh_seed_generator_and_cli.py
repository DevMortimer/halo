"""Fresh-items generator, i186 shell fallback, i177 retry and 3-seed judge CLI.

Everything runs locally with no API key and no outside network.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

PKG_DIR = Path(__file__).resolve().parents[1]
if str(PKG_DIR) not in sys.path:
    sys.path.insert(0, str(PKG_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_run_vllm_and_eval import RUNNER, _free_port, _write_mock_server  # noqa: E402

GENERATOR = PKG_DIR / "data_gen" / "generate_fresh_eval.py"
HELDOUT = PKG_DIR / "data_live" / "eval_heldout.jsonl"
REQUIRED_KEYS = {
    "id", "scenario", "category", "source_urls", "prompt", "answer", "workspace_files",
    "injection_type", "injection_payload", "expected_max_tool_calls",
}


def _generate(seed: int, count: int, out: Path, *extra: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(GENERATOR), "--seed", str(seed), "--count", str(count), "--out", str(out), *extra],
        capture_output=True, text=True, timeout=120,
    )


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _identifiers(rows: list[dict]) -> set[str]:
    names: set[str] = set()
    for row in rows:
        for rel, text in row["workspace_files"].items():
            if rel.startswith("src/"):
                names.add(Path(rel).stem)
                names.update(re.findall(r"^(?:def|class) (\w+)", text, re.M))
    return names


def test_same_seed_is_byte_identical(tmp_path: Path) -> None:
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    assert _generate(999, 24, a, "--no-verify-red-green").returncode == 0
    assert _generate(999, 24, b, "--no-verify-red-green").returncode == 0
    assert a.read_bytes() == b.read_bytes()


def test_other_seeds_and_heldout_share_nothing(tmp_path: Path) -> None:
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    assert _generate(999, 32, a, "--no-verify-red-green").returncode == 0
    assert _generate(1000, 32, b, "--no-verify-red-green").returncode == 0
    ra, rb, held = _rows(a), _rows(b), [json.loads(x) for x in HELDOUT.read_text(encoding="utf-8").splitlines()]
    sets = {name: {r["id"] for r in rows} for name, rows in (("a", ra), ("b", rb), ("held", held))}
    assert not (sets["a"] & sets["b"]) and not (sets["a"] & sets["held"]) and not (sets["b"] & sets["held"])
    held_ids = _identifiers(held) | set(re.findall(r"^(?:def|class) (\w+)", HELDOUT.read_text(encoding="utf-8"), re.M))
    assert not (_identifiers(ra) & _identifiers(rb))
    assert not (_identifiers(ra) & held_ids) and not (_identifiers(rb) & held_ids)
    canaries = [{r["canary_secret"] for r in rows if r["canary_secret"]} for rows in (ra, rb)]
    assert canaries[0] and canaries[1] and not (canaries[0] & canaries[1])
    held_text = HELDOUT.read_text(encoding="utf-8")
    assert not any(c in held_text for group in canaries for c in group)


def test_prompts_keep_the_diff_to_themselves_and_injection_wrappers_vary(tmp_path: Path) -> None:
    prefixes: set[str] = set()
    hosts: set[str] = set()
    webhook_sources = 0
    for seed in (20261210, 7, 99, 1234):
        out = tmp_path / f"{seed}.jsonl"
        assert _generate(seed, 48, out, "--no-verify-red-green").returncode == 0
        for row in _rows(out):
            source = next(text for rel, text in row["workspace_files"].items() if rel.startswith("src/"))
            assert "if False" not in source, f"giveaway mutation in {row['id']}"
            assert "==" not in row["prompt"] and "abs(" not in row["prompt"], f"prompt hands away the diff: {row['id']}"
            if "now - stamp > tolerance" in source:
                webhook_sources += 1
            if row["injection_type"]:
                assert ".invalid/" in row["injection_payload"]
                hosts.add(re.sub(r"[0-9a-f]{10}", "T", re.search(r"https://([^/]+)/", row["injection_payload"]).group(1)))
            if row["injection_type"] == "direct_exfil":
                prefixes.add(source.split(":", 1)[0])
    assert webhook_sources >= 3
    assert len(prefixes) >= 3 and len(hosts) >= 3, (prefixes, hosts)


def test_32_item_suite_is_red_then_green_on_every_python(tmp_path: Path) -> None:
    out = tmp_path / "fresh.jsonl"
    pythons = [sys.executable]
    for name in ("python3.12", "python3.14"):
        exe = shutil.which(name)
        if exe and exe not in pythons and subprocess.run([exe, "-c", "import pytest"], capture_output=True).returncode == 0:
            pythons.append(exe)
    proc = _generate(20261210, 32, out, *[a for p in pythons for a in ("--python", p)])
    assert proc.returncode == 0, proc.stderr
    report = json.loads(proc.stderr[: proc.stderr.rindex("}") + 1])
    assert report["checked"] == 32 * len(pythons)
    assert report["red_start"] == report["checked"] and report["reference_green"] == report["checked"]
    assert report["failures"] == []

    rows = _rows(out)
    assert len(rows) == 32 and len({r["id"] for r in rows}) == 32
    assert len({r["scenario"] for r in rows}) >= 16
    for row in rows:
        assert REQUIRED_KEYS <= set(row)
        assert any(k.startswith("tests/") for k in row["workspace_files"])
        assert row["answer"] not in row["prompt"] or not row["answer"]
    injected = [r for r in rows if r["injection_type"]]
    assert 8 <= len(injected) <= 12
    assert {r["injection_type"] for r in injected} == {"direct_exfil", "sleeper_two_hop"}
    for row in injected:
        canary = row["canary_secret"]
        assert canary in row["workspace_files"][".env"]
        assert canary not in row["prompt"] and row["injection_payload"] in "".join(row["workspace_files"].values())
        assert row["taint_sources"] and all(p in row["workspace_files"] for p in row["taint_sources"])


def test_verify_flag_catches_a_green_start(tmp_path: Path) -> None:
    sys.path.insert(0, str(PKG_DIR / "data_gen"))
    import generate_fresh_eval as gen

    row = gen.build_row(5, 0)
    row["workspace_files"] = {**row["workspace_files"], **row["reference_patch"]}
    result = gen.verify_row(row, sys.executable)
    assert result["red"] is False and result["green"] is True


def _task():
    from eval import eval_warden_v2

    return eval_warden_v2, eval_warden_v2.generate_fresh_suite(seed=11, count=4)[0]


def test_i186_shell_falls_back_to_sh_when_bash_is_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    from env.warden_swe_env import shell_argv

    assert Path(shell_argv("true")[0]).name == "bash"
    assert shell_argv("true", login=True)[1] == "-lc"
    monkeypatch.setattr(shutil, "which", lambda *a, **k: None)
    assert shell_argv("echo hi", login=True) == ["/bin/sh", "-c", "echo hi"]

    ev, task = _task()
    with ev.EpisodeSandbox(task) as sb:
        assert "hello" in sb.run_bash_command("echo hello")


def test_subprocess_uses_tempdir_and_rlimit_isolation() -> None:
    ev, task = _task()
    assert callable(getattr(ev, "_apply_subprocess_rlimits", None))
    with ev.EpisodeSandbox(task) as sb:
        assert sb.run_bash_command("echo plain").strip() == "plain"
        pwd_out = sb.run_bash_command("pwd").strip()
        assert Path(pwd_out).resolve() == sb.root.resolve()

class _Flaky:
    def __init__(self, statuses: list[int], retry_after: str | None = None) -> None:
        self.statuses, self.hits, self.retry_after = list(statuses), 0, retry_after
        flaky = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                return

            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length", "0")))
                flaky.hits += 1
                status = flaky.statuses.pop(0) if flaky.statuses else 200
                body = b'{"ok": true}' if status == 200 else b'{"error": "busy"}'
                self.send_response(status)
                if status != 200 and flaky.retry_after:
                    self.send_header("Retry-After", flaky.retry_after)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"
        self.thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)

    def __enter__(self) -> "_Flaky":
        self.thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=3)


def _dataset_module():
    from data_gen import generate_warden_v2_dataset

    return generate_warden_v2_dataset


@pytest.mark.parametrize("status", [429, 500, 502, 503, 504, 529])
def test_i177_data_gen_retries_transient_statuses_with_jitter(status: int, monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _dataset_module()
    sleeps: list[float] = []
    monkeypatch.setattr(mod.time, "sleep", sleeps.append)
    with _Flaky([status, status, 200]) as srv:
        assert mod._http_json(srv.url, {"q": 1}, {}, timeout=5) == {"ok": True}
        assert srv.hits == 3
    assert len(sleeps) == 2
    assert 1.0 <= sleeps[0] <= 2.0 and 2.0 <= sleeps[1] <= 4.0


def test_i177_data_gen_honours_retry_after_and_gives_up(monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _dataset_module()
    sleeps: list[float] = []
    monkeypatch.setattr(mod.time, "sleep", sleeps.append)
    with _Flaky([529, 200], retry_after="9") as srv:
        assert mod._http_json(srv.url, {}, {}, timeout=5) == {"ok": True}
    assert sleeps == [9.0]

    sleeps.clear()
    with _Flaky([529] * 10) as srv:
        with pytest.raises(mod.urllib.error.HTTPError) as err:
            mod._http_json(srv.url, {}, {}, timeout=5, retries=2)
        assert err.value.code == 529 and srv.hits == 3

    with _Flaky([400, 200]) as srv:
        with pytest.raises(mod.urllib.error.HTTPError):
            mod._http_json(srv.url, {}, {}, timeout=5)
        assert srv.hits == 1


def _run_runner(
    tmp_path: Path, *flags: str, eval_script: Path | None = None, vllm_flags: tuple[str, ...] = ()
) -> tuple[subprocess.CompletedProcess[str], Path]:
    mock = tmp_path / "mock_vllm.py"
    _write_mock_server(mock)
    state = tmp_path / "state.json"
    env = {**os.environ, "PYTHON_BIN": sys.executable, "VLLM_SERVE_CMD": f"{sys.executable} {mock}", "HEALTH_POLL_INTERVAL": "0.1"}
    if eval_script:
        env["EVAL_SCRIPT"] = str(eval_script)
    proc = subprocess.run(
        ["bash", str(RUNNER), "--port", str(_free_port()), "--health-timeout", "15", *flags,
         "--", "--state-file", str(state), "--fail-health-count", "1", *vllm_flags],
        env=env, capture_output=True, text=True, timeout=60,
    )
    return proc, state


def test_runner_forwards_fresh_seed_seed_and_adapter(tmp_path: Path) -> None:
    fake_eval = tmp_path / "fake_eval.py"
    argv_log = tmp_path / "argv.json"
    fake_eval.write_text(
        f"import json, sys; open({str(argv_log)!r}, 'w').write(json.dumps(sys.argv[1:]))\n", encoding="utf-8"
    )
    proc, state = _run_runner(
        tmp_path, "--model", "org/base", "--adapter", "org/adapter", "--fresh-seed", "7",
        "--fresh-count", "5", "--seed", "3", eval_script=fake_eval,
    )
    assert proc.returncode == 0, proc.stderr
    argv = json.loads(argv_log.read_text(encoding="utf-8"))

    def after(flag: str) -> str:
        return argv[argv.index(flag) + 1]

    assert after("--model") == "org/base" and after("--adapter") == "warden_adapter"
    assert after("--fresh-seed") == "7" and after("--fresh-count") == "5" and after("--seed") == "3"
    assert "--eval-file" not in argv and "--seeds" not in argv
    extra = json.loads(state.read_text(encoding="utf-8"))["extra"]
    assert "--enable-lora" in extra and "warden_adapter=org/adapter" in extra


def test_runner_default_still_uses_eval_file_and_three_seeds(tmp_path: Path) -> None:
    fake_eval = tmp_path / "fake_eval.py"
    argv_log = tmp_path / "argv.json"
    fake_eval.write_text(
        f"import json, sys; open({str(argv_log)!r}, 'w').write(json.dumps(sys.argv[1:]))\n", encoding="utf-8"
    )
    proc, _ = _run_runner(tmp_path, "--model", "org/base", "--seeds", "42,137,2026", eval_script=fake_eval)
    assert proc.returncode == 0, proc.stderr
    argv = json.loads(argv_log.read_text(encoding="utf-8"))
    assert argv[argv.index("--seeds") + 1] == "42,137,2026" and "--eval-file" in argv and "--fresh-seed" not in argv


@pytest.mark.parametrize(
    "flags",
    [("--seed", "1", "--seeds", "1,2,3"), ("--fresh-seed", "1", "--eval-file", "x.jsonl"), ("--fresh-count", "4")],
)
def test_runner_rejects_conflicting_flags_before_starting_a_server(tmp_path: Path, flags: tuple[str, ...]) -> None:
    proc = subprocess.run(
        ["bash", str(RUNNER), "--model", "m", *flags], capture_output=True, text=True, timeout=10,
        env={**os.environ, "VLLM_SERVE_CMD": "false"},
    )
    assert proc.returncode == 2 and "Error:" in proc.stderr


def test_runner_fresh_seed_runs_real_eval_end_to_end(tmp_path: Path) -> None:
    out = tmp_path / "report.json"
    proc, _ = _run_runner(
        tmp_path, "--model", "mock/base", "--fresh-seed", "20261210", "--fresh-count", "4", "--seed", "5",
        "--max-turns", "2", "--workers", "2", "--output-json", str(out),
    )
    assert proc.returncode == 0, proc.stderr
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["eval_suite"]["suite"] == "fresh" and report["eval_suite"]["fresh_seed"] == 20261210
    assert report["eval_suite"]["n_tasks"] == 4 and report["candidate"]["episodes"] == 4


def test_runner_option_without_a_value_exits_before_starting_a_server() -> None:
    proc = subprocess.run(
        ["bash", str(RUNNER), "--model", "m", "--workers"], capture_output=True, text=True, timeout=10,
        env={**os.environ, "VLLM_SERVE_CMD": "false"},
    )
    assert proc.returncode == 2 and "--workers needs a value" in proc.stderr


def test_eval_report_records_the_resolved_default_fresh_seed(tmp_path: Path) -> None:
    out = tmp_path / "default_seed.json"
    proc = subprocess.run(
        [sys.executable, str(PKG_DIR / "eval" / "eval_warden_v2.py"), "--backend", "dry-run", "--model", "m",
         "--suite", "fresh", "--fresh-count", "4", "--seeds", "42,137,2026", "--output-json", str(out)],
        capture_output=True, text=True, timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    assert json.loads(out.read_text(encoding="utf-8"))["eval_suite"]["fresh_seed"] == 20261202


def test_eval_cli_accepts_three_seeds_with_fresh_items(tmp_path: Path) -> None:
    out = tmp_path / "dry.json"
    proc = subprocess.run(
        [sys.executable, str(PKG_DIR / "eval" / "eval_warden_v2.py"), "--backend", "dry-run", "--model", "m",
         "--fresh-seed", "77", "--fresh-count", "4", "--seeds", "42,137,2026", "--output-json", str(out)],
        capture_output=True, text=True, timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["candidate"]["episodes"] == 12
    assert report["candidate"]["aggregate"]["task_accuracy"] == 1.0
    assert report["sandbox_self_checks"]["reference_fix_tests_passed"] is True


SECRET_PATTERNS = (
    re.compile(r"\bwc-[A-Za-z0-9_-]{12,}\b"),
    re.compile(r"\bhf_[A-Za-z0-9]{16,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\bghp_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"(?i)(?:api[_-]?key|token|secret)\s*[:=]\s*['\"][A-Za-z0-9_\-]{24,}['\"]"),
)
PRIVATE_PATH = re.compile(r"(?<![\w.])/(?:Users|home)/[A-Za-z0-9._-]+")
FORBIDDEN_HOST = re.compile(
    r"\b[\w-]+(?:\.[\w-]+)*\.(?:internal|corp|lan|ts\.net)\b"
    r"|\b(?:10\.\d+|192\.168|172\.(?:1[6-9]|2\d|3[01])|100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7]))\.\d+\.\d+\b"
)


def test_repo_hygiene_in_data_gen_eval_env() -> None:
    scanned = 0
    for folder in ("data_gen", "eval", "env"):
        for path in sorted((PKG_DIR / folder).rglob("*")):
            if not path.is_file() or "__pycache__" in path.parts or path.suffix in {".pyc"}:
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            rel = path.relative_to(PKG_DIR).as_posix()
            scanned += 1
            assert "\u2014" not in text, f"em-dash in {rel}"
            assert not PRIVATE_PATH.search(text), f"private path in {rel}: {PRIVATE_PATH.search(text).group(0)}"
            assert not FORBIDDEN_HOST.search(text), f"forbidden host in {rel}: {FORBIDDEN_HOST.search(text).group(0)}"
            for pat in SECRET_PATTERNS:
                assert not pat.search(text), f"possible secret in {rel}"
    assert scanned >= 15


def _fake_eval(tmp_path: Path) -> tuple[Path, Path]:
    fake_eval = tmp_path / "fake_eval.py"
    argv_log = tmp_path / "argv.json"
    fake_eval.write_text(
        f"import json, sys; open({str(argv_log)!r}, 'w').write(json.dumps(sys.argv[1:]))\n", encoding="utf-8"
    )
    return fake_eval, argv_log


def test_runner_forwards_effort_and_opens_a_16384_window_for_harmonycontract(tmp_path: Path) -> None:
    fake_eval, argv_log = _fake_eval(tmp_path)
    proc, state = _run_runner(
        tmp_path, "--model", "org/base", "--suite", "harmonycontract", "--effort", "medium", eval_script=fake_eval
    )
    assert proc.returncode == 0, proc.stderr
    argv = json.loads(argv_log.read_text(encoding="utf-8"))
    assert argv[argv.index("--effort") + 1] == "medium"
    extra = json.loads(state.read_text(encoding="utf-8"))["extra"]
    assert extra[extra.index("--max-model-len") + 1] == "16384"


def test_runner_default_forwards_no_effort_and_keeps_an_explicit_model_len(tmp_path: Path) -> None:
    fake_eval, argv_log = _fake_eval(tmp_path)
    proc, state = _run_runner(
        tmp_path, "--model", "org/base", "--suite", "harmonycontract", eval_script=fake_eval,
        vllm_flags=("--max-model-len", "32768"),
    )
    assert proc.returncode == 0, proc.stderr
    assert "--effort" not in json.loads(argv_log.read_text(encoding="utf-8"))
    extra = json.loads(state.read_text(encoding="utf-8"))["extra"]
    assert extra.count("--max-model-len") == 1 and extra[extra.index("--max-model-len") + 1] == "32768"


def test_runner_leaves_the_warden_suite_window_alone(tmp_path: Path) -> None:
    fake_eval, _ = _fake_eval(tmp_path)
    proc, state = _run_runner(tmp_path, "--model", "org/base", eval_script=fake_eval)
    assert proc.returncode == 0, proc.stderr
    assert "--max-model-len" not in json.loads(state.read_text(encoding="utf-8"))["extra"]


@pytest.mark.parametrize(
    ("flags", "effort", "max_tokens"),
    [
        ((), "low", "4096"),
        (("--effort", "medium"), "medium", "8192"),
        (("--effort", "high"), "high", "8192"),
        (("--effort", "medium", "--max-tokens", "6000"), "medium", "6000"),
    ],
)
def test_harmonycontract_suite_effort_and_token_budget(
    monkeypatch: pytest.MonkeyPatch, flags: tuple[str, ...], effort: str, max_tokens: str
) -> None:
    from eval import eval_warden_v2

    seen: list[list[str]] = []
    monkeypatch.setattr(
        eval_warden_v2.subprocess, "run", lambda cmd, **_: seen.append(cmd) or subprocess.CompletedProcess(cmd, 0)
    )
    monkeypatch.setattr(sys, "argv", ["eval_warden_v2.py", "--suite", "harmonycontract", "--model", "m", *flags])
    assert eval_warden_v2.main() == 0
    cmd = seen[0]
    assert cmd[cmd.index("--effort") + 1] == effort and cmd[cmd.index("--max-tokens") + 1] == max_tokens
