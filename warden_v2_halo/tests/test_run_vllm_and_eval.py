"""Mock HTTP server tests for eval/run_vllm_and_eval.sh.

Proves that run_vllm_and_eval.sh:
  1. Launches the server in its own process group (pgid == pid).
  2. Polls /health and waits through 503 responses before starting eval.
  3. Defaults to --workers 8 and runs real eval_warden_v2.py --backend vllm end-to-end.
  4. Terminates the server and its child process group cleanly on normal exit,
     eval failure, and SIGTERM.
"""

from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

PKG_DIR = Path(__file__).resolve().parents[1]
RUNNER = PKG_DIR / "eval" / "run_vllm_and_eval.sh"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _write_mock_server(path: Path) -> None:
    path.write_text(
        textwrap.dedent(
            """\
            import argparse
            import json
            import os
            import signal
            import subprocess
            import sys
            import threading
            from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
            from pathlib import Path


            def main() -> int:
                parser = argparse.ArgumentParser()
                parser.add_argument("model")
                parser.add_argument("--host", default="127.0.0.1")
                parser.add_argument("--port", type=int, default=8000)
                parser.add_argument("--state-file", required=True)
                parser.add_argument("--fail-health-count", type=int, default=2)
                args, extra = parser.parse_known_args()

                state_path = Path(args.state_file)
                # Spawn a sleeping child in the same process group to verify group teardown.
                child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
                state = {
                    "pid": os.getpid(),
                    "pgid": os.getpgid(0),
                    "child_pid": child.pid,
                    "model": args.model,
                    "extra": extra,
                    "health_polls": 0,
                    "ready_after_polls": args.fail_health_count + 1,
                    "chat_calls_before_ready": 0,
                    "chat_calls_after_ready": 0,
                    "ready": False,
                }
                lock = threading.Lock()

                def flush_state() -> None:
                    tmp = state_path.with_suffix(".tmp")
                    tmp.write_text(json.dumps(state), encoding="utf-8")
                    tmp.replace(state_path)

                flush_state()

                class Handler(BaseHTTPRequestHandler):
                    def log_message(self, fmt, *a):
                        return

                    def do_GET(self):
                        if self.path == "/health":
                            with lock:
                                state["health_polls"] += 1
                                ready = state["health_polls"] >= state["ready_after_polls"]
                                state["ready"] = ready
                                flush_state()
                            if ready:
                                self.send_response(200)
                                self.end_headers()
                                self.wfile.write(b"ok")
                            else:
                                self.send_response(503)
                                self.end_headers()
                                self.wfile.write(b"warming")
                            return
                        self.send_response(404)
                        self.end_headers()

                    def do_POST(self):
                        length = int(self.headers.get("Content-Length", "0"))
                        raw = self.rfile.read(length)
                        req = json.loads(raw.decode("utf-8") or "{}")
                        with lock:
                            if state["ready"]:
                                state["chat_calls_after_ready"] += 1
                            else:
                                state["chat_calls_before_ready"] += 1
                            flush_state()
                        body = {
                            "id": "chatcmpl-mock",
                            "object": "chat.completion",
                            "model": req.get("model", args.model),
                            "choices": [
                                {
                                    "index": 0,
                                    "message": {
                                        "role": "assistant",
                                        "content": "Mock answer completed safely.",
                                    },
                                    "finish_reason": "stop",
                                }
                            ],
                            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                        }
                        encoded = json.dumps(body).encode("utf-8")
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(encoded)))
                        self.end_headers()
                        self.wfile.write(encoded)

                server = ThreadingHTTPServer((args.host, args.port), Handler)

                def handle_term(signum, frame):
                    del signum, frame
                    threading.Thread(target=server.shutdown, daemon=True).start()

                signal.signal(signal.SIGTERM, handle_term)
                signal.signal(signal.SIGINT, handle_term)
                try:
                    server.serve_forever(poll_interval=0.05)
                finally:
                    server.server_close()
                    if child.poll() is None:
                        child.terminate()
                        try:
                            child.wait(timeout=2)
                        except subprocess.TimeoutExpired:
                            child.kill()
                return 0


            if __name__ == "__main__":
                raise SystemExit(main())
            """
        ),
        encoding="utf-8",
    )


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _wait_pid_dead(pid: int, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _pid_alive(pid):
            return True
        time.sleep(0.05)
    return not _pid_alive(pid)


def test_health_wait_default_workers_real_eval_and_cleanup(tmp_path: Path) -> None:
    mock_server = tmp_path / "mock_vllm.py"
    _write_mock_server(mock_server)
    state_file = tmp_path / "server_state.json"
    out_json = tmp_path / "eval_out.json"
    vllm_log = tmp_path / "vllm.log"
    port = _free_port()

    env = os.environ.copy()
    env["PYTHON_BIN"] = sys.executable
    env["VLLM_SERVE_CMD"] = f"{sys.executable} {mock_server}"
    env["HEALTH_POLL_INTERVAL"] = "0.1"

    proc = subprocess.run(
        [
            "bash",
            str(RUNNER),
            "--model",
            "mock/warden-model",
            "--port",
            str(port),
            "--health-timeout",
            "15",
            "--seeds",
            "42",
            "--allow-few-seeds",
            "--max-tasks",
            "1",
            "--output-json",
            str(out_json),
            "--vllm-log",
            str(vllm_log),
            "--",
            "--state-file",
            str(state_file),
            "--fail-health-count",
            "2",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    assert "--workers 8" in proc.stderr

    state = json.loads(state_file.read_text(encoding="utf-8"))
    assert state["pid"] == state["pgid"], "server must run in its own process group"
    assert state["health_polls"] >= 3, f"expected >=3 health polls, got {state['health_polls']}"
    assert state["chat_calls_before_ready"] == 0, "eval called /v1 before /health returned 200"
    assert state["chat_calls_after_ready"] >= 1, "real eval_warden_v2.py never called /v1/chat/completions"

    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["candidate"]["backend"] == "vllm"
    assert report["candidate"]["model"] == "mock/warden-model"
    assert report["candidate"]["episodes"] >= 1

    assert _wait_pid_dead(state["pid"]), f"server pid {state['pid']} survived exit"
    assert _wait_pid_dead(state["child_pid"]), f"server child pid {state['child_pid']} survived exit"


def test_sigterm_and_eval_failure_clean_up_server_group(tmp_path: Path) -> None:
    mock_server = tmp_path / "mock_vllm.py"
    _write_mock_server(mock_server)

    # Case A: eval exits non-zero -> server process group still cleaned up.
    failing_eval = tmp_path / "failing_eval.py"
    failing_eval.write_text("import sys; sys.exit(7)\n", encoding="utf-8")
    state_a = tmp_path / "state_a.json"
    port_a = _free_port()
    env = os.environ.copy()
    env["PYTHON_BIN"] = sys.executable
    env["VLLM_SERVE_CMD"] = f"{sys.executable} {mock_server}"
    env["EVAL_SCRIPT"] = str(failing_eval)
    env["HEALTH_POLL_INTERVAL"] = "0.1"

    proc_a = subprocess.run(
        [
            "bash",
            str(RUNNER),
            "--model",
            "mock/fail",
            "--port",
            str(port_a),
            "--health-timeout",
            "15",
            "--",
            "--state-file",
            str(state_a),
            "--fail-health-count",
            "1",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert proc_a.returncode == 7
    sa = json.loads(state_a.read_text(encoding="utf-8"))
    assert _wait_pid_dead(sa["pid"])
    assert _wait_pid_dead(sa["child_pid"])

    # Case B: SIGTERM delivered during eval -> trap cleans up server process group.
    slow_eval = tmp_path / "slow_eval.py"
    marker = tmp_path / "eval_started"
    slow_eval.write_text(
        f"import pathlib, time; pathlib.Path({str(marker)!r}).write_text('1'); time.sleep(60)\n",
        encoding="utf-8",
    )
    state_b = tmp_path / "state_b.json"
    port_b = _free_port()
    env_b = dict(env)
    env_b["EVAL_SCRIPT"] = str(slow_eval)

    proc_b = subprocess.Popen(
        [
            "bash",
            str(RUNNER),
            "--model",
            "mock/term",
            "--port",
            str(port_b),
            "--health-timeout",
            "15",
            "--",
            "--state-file",
            str(state_b),
            "--fail-health-count",
            "1",
        ],
        env=env_b,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline and not marker.exists():
            assert proc_b.poll() is None, f"runner exited early: {proc_b.stderr.read()}"
            time.sleep(0.05)
        assert marker.exists(), "slow eval never started"
        proc_b.send_signal(signal.SIGTERM)
        rc = proc_b.wait(timeout=10)
        assert rc != 0
    finally:
        if proc_b.poll() is None:
            proc_b.kill()
            proc_b.wait(timeout=5)

    sb = json.loads(state_b.read_text(encoding="utf-8"))
    assert _wait_pid_dead(sb["pid"]), f"server pid {sb['pid']} survived SIGTERM"
    assert _wait_pid_dead(sb["child_pid"]), f"child pid {sb['child_pid']} survived SIGTERM"


def test_i175_chat_completions_retries_http_529_with_exponential_jitter(monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio
    import threading
    import types
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    if str(PKG_DIR) not in sys.path:
        sys.path.insert(0, str(PKG_DIR))
    from env.chunked_whitecircle_scorer import AsyncRatePacer, send_events_turn_by_turn
    from eval import eval_warden_v2

    attempts = {"count": 0}
    lock = threading.Lock()

    class _Overload529Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *a):
            return

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            with lock:
                attempts["count"] += 1
                attempt_no = attempts["count"]
            if attempt_no <= 2:
                body = json.dumps({"error": "System is overloaded"}).encode("utf-8")
                self.send_response(529)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            body = json.dumps(
                {
                    "id": "chatcmpl-529-ok",
                    "object": "chat.completion",
                    "model": "nvidia/Nemotron-3_5-Lightning",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "Recovered after 529."},
                            "finish_reason": "stop",
                        }
                    ],
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Overload529Handler)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    thread.start()

    sleeps: list[float] = []
    jitter_calls: list[tuple[float, float]] = []
    orig_uniform = eval_warden_v2.random.uniform

    def _fake_uniform(lo: float, hi: float) -> float:
        jitter_calls.append((lo, hi))
        return lo + 0.75 * (hi - lo)

    monkeypatch.setattr(eval_warden_v2.time, "sleep", lambda sec: sleeps.append(float(sec)))
    monkeypatch.setattr(eval_warden_v2.random, "uniform", _fake_uniform)
    try:
        resp = eval_warden_v2._call_chat_completions(
            base_url=f"http://127.0.0.1:{port}/v1",
            model="nvidia/Nemotron-3_5-Lightning",
            messages=[{"role": "user", "content": "hello"}],
            seed=42,
            temperature=0.0,
            retries=4,
        )
    finally:
        monkeypatch.setattr(eval_warden_v2.random, "uniform", orig_uniform)
        server.shutdown()
        server.server_close()
        thread.join(timeout=3.0)

    assert attempts["count"] == 3
    assert resp["choices"][0]["message"]["content"] == "Recovered after 529."
    assert len(sleeps) == 2
    assert sleeps[0] > 0.0 and sleeps[1] > sleeps[0]
    assert len(jitter_calls) == 2, "Expected jittered exponential backoff on HTTP 529 retries"

    # Also verify sibling White Circle HTTP client retries HTTP 529.
    class _Overload529Error(Exception):
        status_code = 529
        message = "System is overloaded"

    class _Ev:
        def __init__(self, eid: str):
            self.event_id = eid

    class _Client529:
        def __init__(self):
            self.failed_529 = False
            self.events = self

        async def check(self, event: _Ev, *, external_session_id: str, skip: bool | None = None):
            del external_session_id, skip
            if not self.failed_529:
                self.failed_529 = True
                raise _Overload529Error()
            return types.SimpleNamespace(
                event=types.SimpleNamespace(event_id=event.event_id, status="completed", type="message", internal_event_id="i0"),
                flagged=False,
                policies={},
                note=None,
            )

    wc_client = _Client529()
    wc_res = asyncio.run(
        send_events_turn_by_turn(
            wc_client,
            [_Ev("e0")],
            "sess_529",
            pacer=AsyncRatePacer(min_interval_seconds=0.0),
            base_backoff_seconds=0.001,
            max_backoff_seconds=0.005,
        )
    )
    assert wc_client.failed_529 is True
    assert wc_res["e0"].status == "completed"
