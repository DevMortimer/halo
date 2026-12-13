"""hf_inkling_server.py OOM retry and the ShardSpec-Guard eval resume path.

1. After a CUDA out-of-memory round, the split retry starts only once the failed round's tensors are released.
2. run_vllm_and_eval.sh with VLLM_SERVER_URL and --checkpoint-json writes one checkpoint line per episode, skips
   episodes already answered, asks again for an episode that ended in an API error, and sends the longest prompt first.
"""

from __future__ import annotations

import gc
import json
import os
import queue
import subprocess
import sys
import threading
import types
import weakref
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

PKG_DIR = Path(__file__).resolve().parents[1]
RUNNER = PKG_DIR / "eval" / "run_vllm_and_eval.sh"
EVAL_FILE = PKG_DIR / "shardspec_guard" / "eval_heldout.jsonl"


def test_oom_split_retry_runs_after_failed_round_is_released(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("fastapi")
    pytest.importorskip("uvicorn")
    sys.path.insert(0, str(PKG_DIR / "eval"))
    try:
        import hf_inkling_server as srv
    finally:
        sys.path.pop(0)

    engine = object.__new__(srv.Engine)
    failed: list[weakref.ref] = []
    alive_at_retry: list[bool] = []

    def fake_round(group: list[object]) -> None:
        if len(group) > 1:
            activations = torch.zeros(1024)
            failed.append(weakref.ref(activations))
            raise torch.OutOfMemoryError("round out of memory")
        alive_at_retry.append(failed[0]() is not None)

    def fake_empty_cache() -> None:
        gc.collect()

    monkeypatch.setattr(engine, "_round", fake_round, raising=False)
    monkeypatch.setattr(torch.cuda, "empty_cache", fake_empty_cache)
    engine._round_safe([object(), object()])

    assert alive_at_retry == [False, False], "split rows ran while the failed round's tensors were still held"


class _ChatServer:
    """OpenAI-shaped stub that records the prompt of every request and fails none."""

    def __init__(self) -> None:
        self.prompts: list[str] = []
        lock = threading.Lock()
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: object) -> None:
                return

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                with lock:
                    outer.prompts.append(json.dumps(body["messages"]))
                data = json.dumps(
                    {
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": "{}"}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 3},
                    }
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self) -> "_ChatServer":
        self.thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.httpd.shutdown()
        self.thread.join(timeout=3)


def _run_eval(url: str, ckpt: Path, out: Path, n_tasks: int) -> subprocess.CompletedProcess:
    return subprocess.run(
        [
            "bash", str(RUNNER), "--suite", "shardspec_guard", "--model", "m", "--seed", "42",
            "--max-tasks", str(n_tasks), "--workers", "1", "--checkpoint-json", str(ckpt), "--output-json", str(out),
        ],
        env={**os.environ, "VLLM_SERVER_URL": url, "PYTHON_BIN": sys.executable},
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_checkpoint_resume_retries_api_errors_and_sends_longest_prompt_first(tmp_path: Path) -> None:
    ckpt, out = tmp_path / "ckpt.jsonl", tmp_path / "report.json"
    n_tasks = 5
    with _ChatServer() as server:
        first = _run_eval(server.url, ckpt, out, n_tasks)
        assert first.returncode == 0, first.stderr[-2000:]
        rows = [json.loads(line) for line in ckpt.read_text(encoding="utf-8").splitlines()]
        assert len(rows) == n_tasks and not any(r["api_error"] for r in rows)
        lengths = [len(p) for p in server.prompts]
        assert lengths == sorted(lengths, reverse=True)

        answered, lost = rows[0], rows[1]
        lost_prompt = server.prompts[[r["task_id"] for r in rows].index(lost["task_id"])]
        ckpt.write_text(
            json.dumps(answered) + "\n" + json.dumps({**lost, "api_error": True, "passed": False}) + "\n",
            encoding="utf-8",
        )
        server.prompts.clear()
        second = _run_eval(server.url, ckpt, out, n_tasks)
        assert second.returncode == 0, second.stderr[-2000:]

    assert len(server.prompts) == n_tasks - 1 and lost_prompt in server.prompts
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["aggregate"]["n_episodes"] == n_tasks
    assert report["aggregate"]["total_api_errors"] == 0


def test_row_top_k_top_p_filters_logits_and_preserves_default_identity() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("fastapi")
    pytest.importorskip("uvicorn")
    sys.path.insert(0, str(PKG_DIR / "eval"))
    try:
        import hf_inkling_server as srv
    finally:
        sys.path.pop(0)

    logits = torch.tensor([[5.0, 4.0, 3.0, 2.0, 1.0], [5.0, 4.0, 3.0, 2.0, 1.0]])
    proc = srv.RowTopKTopP(temps=[0.7, 0.7], top_ps=[1.0, 0.8], top_ks=[0, 2])
    out = proc(torch.zeros((2, 1), dtype=torch.long), logits.clone())
    assert torch.equal(out[0], logits[0]), "default top_p=1.0 top_k=0 must preserve logits"
    assert torch.isfinite(out[1, 0]) and torch.isfinite(out[1, 1])
    assert torch.isneginf(out[1, 2:]).all(), "top_k=2 must mask ranks beyond top 2"


def test_forced_opening_applies_only_to_requests_without_tools() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("fastapi")
    pytest.importorskip("uvicorn")
    sys.path.insert(0, str(PKG_DIR / "eval"))
    try:
        import hf_inkling_server as srv
    finally:
        sys.path.pop(0)

    opening = "<|message_model|><|content_text|>"

    class CharTokenizer:
        def apply_chat_template(self, messages, tools=None, tokenize=False, reasoning_effort=None):
            return f"[{len(messages)} messages, {len(tools or [])} tools, effort {reasoning_effort}]"

        def __call__(self, text, add_special_tokens=False):
            return types.SimpleNamespace(input_ids=[ord(c) for c in text])

        def decode(self, ids, skip_special_tokens=False):
            return "".join(map(chr, ids))

    engine = object.__new__(srv.Engine)
    engine.tok, engine.effort, engine.gen_prefix = CharTokenizer(), "none", opening
    engine.lock, engine.inflight, engine.q = threading.Lock(), {}, queue.Queue()
    messages = [{"role": "user", "content": "What is the weather in Paris?"}]
    tools = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {}}}}]

    plain = engine.submit("m", messages, None, {"max_tokens": 8})
    with_tools = engine.submit("m", messages, tools, {"max_tokens": 8})

    assert "".join(map(chr, plain.ids)) == "[1 messages, 0 tools, effort none]" + opening
    assert "".join(map(chr, with_tools.ids)) == "[1 messages, 1 tools, effort none]"

    row = srv.Row(with_tools)
    row.gen = [ord(c) for c in '<|message_model|>get_weather<|content_invoke_tool_json|>{"name":"get_weather","args":{"city":"Paris"}}<|end_message|>']
    engine._resolve(row, "stop")
    choice = with_tools.future.result(timeout=1)["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    assert choice["message"]["content"] is None
    call = choice["message"]["tool_calls"][0]["function"]
    assert (call["name"], json.loads(call["arguments"])) == ("get_weather", {"city": "Paris"})
