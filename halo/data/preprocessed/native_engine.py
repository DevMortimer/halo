"""Native C++17 zero-fork engine for parallel Parquet decoding, BPE tokenization, BFD packing, and Arrow IPC output."""

from __future__ import annotations

import base64
import ctypes
import hashlib
import json
import logging
import os
import platform
import shutil
import struct
import subprocess
import tempfile
import threading
import unicodedata
import zlib
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from datasets import Dataset, Features

from halo.env import fast_text_native_enabled

logger = logging.getLogger(__name__)

# Zlib-compressed 2-stage Unicode 16.0 category + NFC_QC table (4352 stage1 uint16 + 144x128B stage2 pages).
_UNICODE_TBL_B64 = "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"

_lib_lock = threading.Lock()
_native_lib: ctypes.CDLL | None = None
_native_init_attempted = False
# One output stream per 64 MiB written by its own thread: a single writer is bound by one core's copy into the page cache.
_WRITE_SHARD_BYTES = 64 << 20
_WRITE_MAX_SHARDS = 8
_unicode_keepalive: tuple[np.ndarray, np.ndarray] | None = None


_VP, _I32, _I64, _U64 = ctypes.c_void_p, ctypes.c_int32, ctypes.c_int64, ctypes.c_uint64


def _cstruct(name: str, fields: list[tuple[str, Any]]) -> type[ctypes.Structure]:
    return type(name, (ctypes.Structure,), {"_fields_": fields})


_ParquetChunkDesc = _cstruct("_ParquetChunkDesc", [("data_off", _U64), ("data_len", _U64), ("off_index", _U64), ("val_off", _U64), ("num_rows", _I32), ("null_count", _I32)])
_ParquetChunkedResult = _cstruct("_ParquetChunkedResult", [("data_pool", _VP), ("data_pool_bytes", _U64), ("data_pool_mmap", _I32), ("num_chunks", _I32), ("off_pool", _VP), ("val_pool", _VP), ("chunks", ctypes.POINTER(_ParquetChunkDesc)), ("num_rows", _I64), ("status", _I32)])
_InputChunkDesc = _cstruct("_InputChunkDesc", [("offsets_ptr", _VP), ("data_ptr", _VP), ("validity_ptr", _VP), ("array_offset", _I64), ("num_rows", _I64), ("is_large", _I32), ("_pad", _I32)])
_OutputListChunkDesc = _cstruct("_OutputListChunkDesc", [("offsets_ptr", _VP), ("values_ptr", _VP), ("num_rows", _I64), ("num_tokens", _I64)])
_SlabDesc = _cstruct("_SlabDesc", [("ptr", _VP), ("bytes", _U64), ("is_mmap", _I32), ("_pad", _I32)])
_BpeChunkedResult = _cstruct("_BpeChunkedResult", [("chunks", ctypes.POINTER(_OutputListChunkDesc)), ("slabs", ctypes.POINTER(_SlabDesc)), ("off_pool", _VP), ("nfc_rows_ptr", _VP), ("num_chunks", _I32), ("num_slabs", _I32), ("total_rows", _I64), ("total_tokens", _I64), ("nfc_count", _I64), ("status", _I32)])
_ListChunkDesc = _cstruct("_ListChunkDesc", [("offsets_ptr", _VP), ("values_ptr", _VP), ("array_offset", _I64), ("num_rows", _I64), ("is_large", _I32), ("_pad", _I32)])
_BfdPackResult = _cstruct("_BfdPackResult", [("ids_offsets_ptr", _VP), ("ids_values_ptr", _VP), ("ids_values_bytes", _U64), ("ids_values_mmap", _I32), ("large_offsets", _I32), ("sl_offsets_ptr", _VP), ("sl_values_ptr", _VP), ("num_bins", _I64), ("total_tokens", _I64), ("total_docs", _I64), ("status", _I32)])


class _NativeBufOwner:
    """Lifetime owner for C-allocated Arrow buffers exposed zero-copy via ``pa.foreign_buffer``."""

    def __init__(self, lib: ctypes.CDLL, bufs: list[int], huges: list[tuple[int, int, int]]) -> None:
        self._lib = lib
        self._bufs = bufs
        self._huges = huges

    def __del__(self) -> None:
        for ptr, nbytes, is_mmap in self._huges:
            if ptr:
                self._lib.halo_free_huge(ptr, nbytes, is_mmap)
        for ptr in self._bufs:
            if ptr:
                self._lib.halo_free_buf(ptr)


_CGROUP_ROOT = Path("/sys/fs/cgroup")
_PROC_SELF_CGROUP = Path("/proc/self/cgroup")


def _read_cgroup_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return None


def _v2_cpu_max_limit(directory: Path) -> int | None:
    raw = _read_cgroup_text(directory / "cpu.max")
    if not raw:
        return None
    parts = raw.split()
    if len(parts) < 2 or parts[0] == "max":
        return None
    try:
        quota, period = int(parts[0]), int(parts[1])
    except ValueError:
        return None
    return max(1, quota // period) if quota > 0 and period > 0 else None


def _v1_cfs_limit(directory: Path) -> int | None:
    q_raw = _read_cgroup_text(directory / "cpu.cfs_quota_us")
    p_raw = _read_cgroup_text(directory / "cpu.cfs_period_us")
    if not q_raw or not p_raw:
        return None
    try:
        quota, period = int(q_raw), int(p_raw)
    except ValueError:
        return None
    return max(1, quota // period) if quota > 0 and period > 0 else None


def _cgroup_ancestors(root: Path, rel: str) -> list[Path]:
    parts = [p for p in rel.split("/") if p]
    return [root.joinpath(*parts[:depth]) for depth in range(len(parts), 0, -1)]


def _cgroup_cpu_limit() -> int | None:
    limits: list[int] = []
    for val in (
        _v2_cpu_max_limit(_CGROUP_ROOT),
        _v1_cfs_limit(_CGROUP_ROOT / "cpu"),
        _v1_cfs_limit(_CGROUP_ROOT / "cpu,cpuacct"),
    ):
        if val is not None:
            limits.append(val)
    proc_cg = _read_cgroup_text(_PROC_SELF_CGROUP)
    if proc_cg:
        for line in proc_cg.splitlines():
            parts = line.split(":", 2)
            if len(parts) != 3:
                continue
            _, controllers, rel = parts
            if not controllers:
                for d in _cgroup_ancestors(_CGROUP_ROOT, rel):
                    val = _v2_cpu_max_limit(d)
                    if val is not None:
                        limits.append(val)
            elif "cpu" in controllers.split(","):
                for base in (_CGROUP_ROOT / "cpu", _CGROUP_ROOT / "cpu,cpuacct"):
                    for d in _cgroup_ancestors(base, rel):
                        val = _v1_cfs_limit(d)
                        if val is not None:
                            limits.append(val)
    return min(limits) if limits else None


def _env_thread_override() -> int | None:
    raw = os.environ.get("HASTEGA_THREADS", "").strip()
    if not raw:
        return None
    try:
        val = int(raw)
    except ValueError:
        return None
    return min(val, 256) if val > 0 else None


def _pinned_thread_limit(requested: int | None) -> int:
    env_t = _env_thread_override()
    if env_t is not None:
        return max(1, min(requested, env_t)) if requested is not None else env_t
    try:
        avail = max(1, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        avail = os.cpu_count() or 1
    quota = _cgroup_cpu_limit()
    if quota is not None:
        avail = min(avail, quota)
    return max(1, min(requested or 64, avail))


_MANIFEST_NAME = "NATIVE_BUILD_MANIFEST.json"
_PREBUILT_NAME = "halo_native_prep_linux_x86_64.so"
_X86_64_MACHINES = frozenset({"x86_64", "amd64"})


def _resolve_prebuilt_so(cpp_path: Path, src_sha: str) -> Path | None:
    if platform.system() != "Linux" or platform.machine().lower() not in _X86_64_MACHINES:
        return None
    try:
        manifest = json.loads(cpp_path.with_name(_MANIFEST_NAME).read_text(encoding="utf-8"))
        if not isinstance(manifest, dict) or manifest.get("source_sha256") != src_sha:
            return None
        bin_name = manifest.get("binary", _PREBUILT_NAME)
        if not isinstance(bin_name, str) or Path(bin_name).name != bin_name:
            return None
        so_path = cpp_path.with_name(bin_name)
        if hashlib.sha256(so_path.read_bytes()).hexdigest() != manifest.get("binary_sha256"):
            return None
        return so_path
    except (OSError, ValueError):
        return None


def _compile_fallback_so(cpp_path: Path, src_sha: str) -> Path | None:
    cxx = shutil.which("g++")
    if not cxx:
        return None
    machine = platform.machine().lower()
    try:
        cache_dir = Path(tempfile.gettempdir()) / "halo_native_prep"
        cache_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        return None
    key = f"{src_sha[:16]}_{machine}"
    so_path = cache_dir / f"halo_native_prep_{key}.so"
    if so_path.is_file():
        return so_path
    tmp_so = cache_dir / f"halo_native_prep_{key}.{os.getpid()}.tmp.so"
    arch_flags = ["-mavx2", "-mfma", "-mbmi2"] if machine in _X86_64_MACHINES else []
    cmd = [cxx, "-O3", *arch_flags, "-std=c++17", "-pthread", "-shared", "-fPIC", str(cpp_path), "-o", str(tmp_so)]
    try:
        subprocess.run(cmd, check=True, capture_output=True, timeout=60)
        os.replace(tmp_so, so_path)
        return so_path
    except Exception as exc:
        logger.debug(f"Native C++ prep engine build failed ({exc}); falling back to Python/Rust path.")
        tmp_so.unlink(missing_ok=True)
        return None


def _configure_signatures(lib: ctypes.CDLL) -> None:
    vp, cp, i32, i64 = ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int32, ctypes.c_int64
    u32, u64, ci, ptr = ctypes.c_uint32, ctypes.c_uint64, ctypes.c_int, ctypes.POINTER
    specs: tuple[tuple[str, list[Any], Any], ...] = (
        ("halo_free_buf", [vp], None),
        ("halo_free_huge", [vp, u64, ci], None),
        ("halo_init_unicode_table", [vp, vp, i32], ci),
        ("halo_parquet_decode_string_chunks", [cp, i64, i64, i32, i32, i64, i32, ptr(_ParquetChunkedResult)], ci),
        ("halo_bpe_load_auto", [cp, i32], vp),
        ("halo_bpe_free", [vp], None),
        ("halo_bpe_vocab_size", [vp], u32),
        ("halo_bpe_content_hash", [vp], u64),
        ("halo_bpe_token_to_id", [vp, cp, i32], i32),
        ("halo_bpe_encode_arrow_chunked", [vp, ptr(_InputChunkDesc), i32, i32, i32, i32, i32, ptr(_BpeChunkedResult)], ci),
        ("halo_bfd_pack_arrow_chunked", [ptr(_ListChunkDesc), i32, i32, i32, i32, i32, ptr(_BfdPackResult)], ci),
    )
    for name, argtypes, restype in specs:
        fn = getattr(lib, name)
        fn.argtypes = argtypes
        if restype is not None:
            fn.restype = restype


def get_native_lib() -> ctypes.CDLL | None:
    """Load the verified prebuilt native C++17 engine (or build into TMPDIR on mismatch), or return None."""
    global _native_lib, _native_init_attempted, _unicode_keepalive
    if not fast_text_native_enabled():
        return None
    if _native_lib is not None:
        return _native_lib
    with _lib_lock:
        if _native_lib is not None:
            return _native_lib
        if _native_init_attempted:
            return None
        _native_init_attempted = True
        if platform.system() != "Linux":
            return None
        cpp_path = Path(__file__).with_name("native_engine.cpp")
        if not cpp_path.is_file():
            return None
        src_sha = hashlib.sha256(cpp_path.read_bytes()).hexdigest()
        so_path = _resolve_prebuilt_so(cpp_path, src_sha) or _compile_fallback_so(cpp_path, src_sha)
        if so_path is None:
            return None
        try:
            lib = ctypes.CDLL(str(so_path))
            _configure_signatures(lib)
            raw = zlib.decompress(base64.b64decode(_UNICODE_TBL_B64))
            n_s1, n_s2 = struct.unpack_from("<II", raw, 0)
            s1_end = 8 + n_s1 * 2
            s1 = np.frombuffer(raw[8:s1_end], dtype=np.uint16).copy()
            s2 = np.frombuffer(raw[s1_end:], dtype=np.uint8).copy()
            if lib.halo_init_unicode_table(s1.ctypes.data, s2.ctypes.data, n_s2) != 0:
                return None
            _unicode_keepalive = (s1, s2)
            _native_lib = lib
            return _native_lib
        except Exception as exc:
            logger.debug(f"Native C++ prep engine load failed ({exc}); falling back.")
            return None


def load_native_parquet_table(path: str, num_threads: int | None = None) -> pa.Table | None:
    """Decode a single-row-group Snappy/UNCOMPRESSED string Parquet file in parallel across pinned threads."""
    lib = get_native_lib()
    if lib is None:
        return None
    try:
        pf = pq.ParquetFile(path)
        meta = pf.metadata
        if meta.num_row_groups != 1 or meta.num_rows == 0:
            return None
        rg = meta.row_group(0)
        schema = pf.schema
        arrow_schema = pf.schema_arrow
        codecs: list[int] = []
        for ci in range(rg.num_columns):
            field = arrow_schema.field(ci)
            if not (pa.types.is_string(field.type) or pa.types.is_large_string(field.type)):
                return None
            sc = schema.column(ci)
            if sc.max_repetition_level != 0 or sc.max_definition_level not in (0, 1):
                return None
            comp = rg.column(ci).compression
            if comp == "SNAPPY":
                codecs.append(1)
            elif comp == "UNCOMPRESSED":
                codecs.append(0)
            else:
                return None
    except Exception:
        return None
    workers = _pinned_thread_limit(num_threads)
    path_b = os.fsencode(path)
    cols: list[pa.ChunkedArray] = []
    names: list[str] = []
    for ci in range(rg.num_columns):
        col = rg.column(ci)
        sc = schema.column(ci)
        start = col.dictionary_page_offset if col.has_dictionary_page else col.data_page_offset
        res = _ParquetChunkedResult()
        rc = lib.halo_parquet_decode_string_chunks(
            path_b,
            start,
            col.total_compressed_size,
            codecs[ci],
            sc.max_definition_level,
            rg.num_rows,
            workers,
            ctypes.byref(res),
        )
        if rc != 0:
            return None
        chunks_ptr = ctypes.cast(res.chunks, ctypes.c_void_p).value or 0
        owner = _NativeBufOwner(
            lib,
            [res.off_pool or 0, res.val_pool or 0, chunks_ptr],
            [(res.data_pool or 0, res.data_pool_bytes, res.data_pool_mmap)],
        )
        arrs: list[pa.Array] = []
        dp_base = res.data_pool
        op_base = res.off_pool
        vp_base = res.val_pool
        for k in range(res.num_chunks):
            ch = res.chunks[k]
            ob = pa.foreign_buffer(op_base + ch.off_index * 4, (ch.num_rows + 1) * 4, base=owner)
            db = pa.foreign_buffer(dp_base + ch.data_off, ch.data_len, base=owner)
            vb = (
                pa.foreign_buffer(vp_base + ch.val_off, (ch.num_rows + 7) // 8, base=owner)
                if ch.null_count > 0
                else None
            )
            arrs.append(pa.Array.from_buffers(pa.string(), ch.num_rows, [vb, ob, db], null_count=ch.null_count))
        cols.append(pa.chunked_array(arrs, type=pa.string()))
        names.append(sc.name)
    return pa.table(cols, names=names)


def _extract_tok_str(val: Any) -> str | None:
    if isinstance(val, str):
        return val
    if isinstance(val, dict) and isinstance(val.get("content"), str):
        return val["content"]
    return None


class NativeTextTokenizer:
    """Fast local byte-level BPE tokenizer proxy with transparent lazy HuggingFace AutoTokenizer materialization."""

    def __init__(
        self,
        *,
        lib: ctypes.CDLL,
        handle: int,
        model_dir: str,
        vocab_size: int,
        content_sig: str,
        eos_token: str | None,
        eos_token_id: int | None,
        pad_token: str | None,
        bos_token: str | None,
        fallback_loader: Callable[[], Any],
    ) -> None:
        self._lib = lib
        self._native_handle = handle
        self.name_or_path = model_dir
        self.vocab_size = vocab_size
        self._content_sig = content_sig
        self._eos_token = eos_token
        self._eos_token_id = eos_token_id
        self._pad_token = pad_token
        self._bos_token = bos_token
        self._chat_template: Any = None
        self.is_fast = True
        self._fallback_loader = fallback_loader
        self._hf_tok: Any = None
        self._mutated = False

    def __del__(self) -> None:
        h = getattr(self, "_native_handle", 0)
        if h:
            self._lib.halo_bpe_free(h)
            self._native_handle = 0

    def __len__(self) -> int:
        if self._hf_tok is not None:
            return len(self._hf_tok)
        return self.vocab_size

    @property
    def eos_token(self) -> str | None:
        return self._hf_tok.eos_token if self._hf_tok is not None else self._eos_token

    @eos_token.setter
    def eos_token(self, value: str | None) -> None:
        self._eos_token = value
        if value is None:
            self._eos_token_id = None
        else:
            enc = value.encode("utf-8")
            tid = self._lib.halo_bpe_token_to_id(self._native_handle, enc, len(enc))
            self._eos_token_id = int(tid) if tid >= 0 else None
        if self._hf_tok is not None:
            self._hf_tok.eos_token = value

    @property
    def eos_token_id(self) -> int | None:
        return self._hf_tok.eos_token_id if self._hf_tok is not None else self._eos_token_id

    @property
    def pad_token(self) -> str | None:
        return self._hf_tok.pad_token if self._hf_tok is not None else self._pad_token

    @pad_token.setter
    def pad_token(self, value: str | None) -> None:
        self._pad_token = value
        if self._hf_tok is not None:
            self._hf_tok.pad_token = value

    @property
    def bos_token(self) -> str | None:
        return self._hf_tok.bos_token if self._hf_tok is not None else self._bos_token

    @bos_token.setter
    def bos_token(self, value: str | None) -> None:
        self._bos_token = value
        if self._hf_tok is not None:
            self._hf_tok.bos_token = value

    @property
    def chat_template(self) -> Any:
        return self._hf_tok.chat_template if self._hf_tok is not None else self._chat_template

    @chat_template.setter
    def chat_template(self, value: Any) -> None:
        self._chat_template = value
        if self._hf_tok is not None:
            self._hf_tok.chat_template = value

    def _materialize(self) -> Any:
        if self._hf_tok is None:
            self._hf_tok = self._fallback_loader()
        return self._hf_tok

    def add_tokens(self, *args: Any, **kwargs: Any) -> Any:
        self._mutated = True
        return self._materialize().add_tokens(*args, **kwargs)

    def add_special_tokens(self, *args: Any, **kwargs: Any) -> Any:
        self._mutated = True
        return self._materialize().add_special_tokens(*args, **kwargs)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._materialize()(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._materialize(), name)


def load_native_text_tokenizer(
    model_dir: str,
    fallback_loader: Callable[[], Any],
    *,
    num_threads: int | None = None,
) -> NativeTextTokenizer | None:
    """Load a local byte-level BPE ``tokenizer.json`` directly in C++ (~25-45 ms), or return None to fall back."""
    lib = get_native_lib()
    if lib is None or not model_dir:
        return None
    base = Path(model_dir)
    tj = base / "tokenizer.json"
    tc_path = base / "tokenizer_config.json"
    if not tj.is_file():
        return None
    workers = _pinned_thread_limit(num_threads)
    handle = lib.halo_bpe_load_auto(os.fsencode(str(tj)), workers)
    if not handle:
        return None
    eos_token: str | None = None
    pad_token: str | None = None
    bos_token: str | None = None
    try:
        if tc_path.is_file():
            tc = json.loads(tc_path.read_text(encoding="utf-8"))
            eos_token = _extract_tok_str(tc.get("eos_token"))
            pad_token = _extract_tok_str(tc.get("pad_token"))
            bos_token = _extract_tok_str(tc.get("bos_token"))
        stm_path = base / "special_tokens_map.json"
        if (eos_token is None or pad_token is None or bos_token is None) and stm_path.is_file():
            stm = json.loads(stm_path.read_text(encoding="utf-8"))
            if eos_token is None:
                eos_token = _extract_tok_str(stm.get("eos_token"))
            if pad_token is None:
                pad_token = _extract_tok_str(stm.get("pad_token"))
            if bos_token is None:
                bos_token = _extract_tok_str(stm.get("bos_token"))
    except Exception:
        lib.halo_bpe_free(handle)
        return None
    eos_id: int | None = None
    if eos_token is not None:
        enc = eos_token.encode("utf-8")
        tid = lib.halo_bpe_token_to_id(handle, enc, len(enc))
        if tid < 0:
            lib.halo_bpe_free(handle)
            return None
        eos_id = int(tid)
    vocab_size = int(lib.halo_bpe_vocab_size(handle))
    content_sig = f"{int(lib.halo_bpe_content_hash(handle)):016x}"
    return NativeTextTokenizer(
        lib=lib,
        handle=handle,
        model_dir=model_dir,
        vocab_size=vocab_size,
        content_sig=content_sig,
        eos_token=eos_token,
        eos_token_id=eos_id,
        pad_token=pad_token,
        bos_token=bos_token,
        fallback_loader=fallback_loader,
    )


def _arrow_chunks_to_input_descs(text_col: pa.ChunkedArray) -> tuple[Any, list[pa.Array]]:
    chunks = list(text_col.chunks)
    descs = (_InputChunkDesc * len(chunks))()
    for i, arr in enumerate(chunks):
        bufs = arr.buffers()
        is_large = 1 if pa.types.is_large_string(arr.type) else 0
        val_addr = bufs[0].address if (arr.null_count > 0 and bufs[0] is not None) else 0
        off_addr = bufs[1].address if bufs[1] is not None else 0
        dat_addr = bufs[2].address if bufs[2] is not None else 0
        descs[i] = _InputChunkDesc(off_addr, dat_addr, val_addr, arr.offset, len(arr), is_large, 0)
    return descs, chunks


def encode_text_column_native(
    text_col: pa.ChunkedArray,
    tok: NativeTextTokenizer,
    *,
    eos_id: int | None,
    add_eos: bool,
    cap: int | None,
    emit_mask: bool,
    workers: int,
) -> pa.Table | None:
    """Zero-copy Arrow multi-chunk BPE encode with fused EOS/truncation and exact NFC verification."""
    lib = tok._lib
    handle = tok._native_handle
    if not handle or tok._mutated:
        return None
    nthreads = _pinned_thread_limit(workers)
    descs, _keepalive = _arrow_chunks_to_input_descs(text_col)
    res = _BpeChunkedResult()
    rc = lib.halo_bpe_encode_arrow_chunked(
        handle,
        descs,
        len(_keepalive),
        eos_id if eos_id is not None else -1,
        1 if add_eos else 0,
        cap if cap is not None else -1,
        nthreads,
        ctypes.byref(res),
    )
    if rc != 0:
        return None
    if res.nfc_count > 0 and res.nfc_rows_ptr:
        raw_nfc = ctypes.string_at(res.nfc_rows_ptr, int(res.nfc_count))
        try:
            needs_norm = not unicodedata.is_normalized("NFC", raw_nfc.decode("utf-8"))
        except UnicodeDecodeError:
            needs_norm = True
        if needs_norm:
            for s in range(res.num_slabs):
                sl = res.slabs[s]
                lib.halo_free_huge(sl.ptr, sl.bytes, sl.is_mmap)
            lib.halo_free_buf(ctypes.cast(res.slabs, ctypes.c_void_p).value or 0)
            lib.halo_free_buf(ctypes.cast(res.chunks, ctypes.c_void_p).value or 0)
            lib.halo_free_buf(res.off_pool or 0)
            lib.halo_free_buf(ctypes.cast(res.nfc_rows_ptr, ctypes.c_void_p).value or 0)
            return None
    if res.nfc_rows_ptr:
        lib.halo_free_buf(ctypes.cast(res.nfc_rows_ptr, ctypes.c_void_p).value or 0)
    huges = [(res.slabs[s].ptr, res.slabs[s].bytes, res.slabs[s].is_mmap) for s in range(res.num_slabs)]
    bufs = [
        res.off_pool or 0,
        ctypes.cast(res.chunks, ctypes.c_void_p).value or 0,
        ctypes.cast(res.slabs, ctypes.c_void_p).value or 0,
    ]
    owner = _NativeBufOwner(lib, bufs, huges)
    if res.total_rows == 0:
        return None
    id_chunks: list[pa.Array] = []
    mask_chunks: list[pa.Array] = []
    for k in range(res.num_chunks):
        ch = res.chunks[k]
        if ch.num_rows == 0:
            continue
        ob = pa.foreign_buffer(ch.offsets_ptr, (ch.num_rows + 1) * 4, base=owner)
        vb = (
            pa.foreign_buffer(ch.values_ptr, ch.num_tokens * 4, base=owner)
            if ch.num_tokens > 0
            else pa.allocate_buffer(0)
        )
        off_arr = pa.Array.from_buffers(pa.int32(), ch.num_rows + 1, [None, ob])
        val_arr = pa.Array.from_buffers(pa.int32(), ch.num_tokens, [None, vb])
        id_chunks.append(pa.ListArray.from_arrays(off_arr, val_arr))
        if emit_mask:
            mask_chunks.append(pa.ListArray.from_arrays(off_arr, pa.array(np.ones(ch.num_tokens, dtype=np.int8))))
    if not id_chunks:
        return None
    if not emit_mask:
        return pa.table({"input_ids": pa.chunked_array(id_chunks, type=pa.list_(pa.int32()))})
    return pa.table(
        {
            "input_ids": pa.chunked_array(id_chunks, type=pa.list_(pa.int32())),
            "attention_mask": pa.chunked_array(mask_chunks, type=pa.list_(pa.int8())),
        }
    )


def pack_bfd_native(
    table: pa.Table,
    seq_length: int,
    *,
    split_overflow: bool = False,
    batch_rows: int = 1000,
    workers: int = 16,
) -> pa.Table | None:
    """Multi-chunk native C++ exact BFD packer for single-column ``int32`` ``input_ids`` tables."""
    lib = get_native_lib()
    if lib is None or table.num_columns != 1 or table.column_names[0] != "input_ids":
        return None
    col = table.column(0)
    if not (
        (pa.types.is_list(col.type) or pa.types.is_large_list(col.type)) and pa.types.is_int32(col.type.value_type)
    ):
        return None
    if col.null_count > 0:
        return None
    chunks = list(col.chunks)
    for arr in chunks:
        if arr.values.null_count > 0:
            return None
    descs = (_ListChunkDesc * len(chunks))()
    for i, arr in enumerate(chunks):
        is_large = 1 if pa.types.is_large_list(arr.type) else 0
        off_buf = arr.buffers()[1]
        val_arr = arr.values
        val_buf = val_arr.buffers()[1]
        val_addr = (val_buf.address + val_arr.offset * 4) if val_buf is not None else 0
        descs[i] = _ListChunkDesc(off_buf.address, val_addr, arr.offset, len(arr), is_large, 0)
    nthreads = _pinned_thread_limit(workers)
    res = _BfdPackResult()
    rc = lib.halo_bfd_pack_arrow_chunked(
        descs, len(chunks), seq_length, 1 if split_overflow else 0, batch_rows, nthreads, ctypes.byref(res)
    )
    if rc != 0:
        return None
    owner = _NativeBufOwner(
        lib,
        [res.ids_offsets_ptr or 0, res.sl_offsets_ptr or 0, res.sl_values_ptr or 0],
        [(res.ids_values_ptr or 0, res.ids_values_bytes, res.ids_values_mmap)],
    )
    off_type = pa.int64() if res.large_offsets else pa.int32()
    off_bytes = (res.num_bins + 1) * (8 if res.large_offsets else 4)
    ids_off_arr = pa.Array.from_buffers(
        off_type, res.num_bins + 1, [None, pa.foreign_buffer(res.ids_offsets_ptr, off_bytes, base=owner)]
    )
    ids_val_arr = pa.Array.from_buffers(
        pa.int32(), res.total_tokens, [None, pa.foreign_buffer(res.ids_values_ptr, res.total_tokens * 4, base=owner)]
    )
    list_cls = pa.LargeListArray if res.large_offsets else pa.ListArray
    ids_arr = list_cls.from_arrays(ids_off_arr, ids_val_arr)
    sl_off_arr = pa.Array.from_buffers(
        pa.int32(), res.num_bins + 1, [None, pa.foreign_buffer(res.sl_offsets_ptr, (res.num_bins + 1) * 4, base=owner)]
    )
    sl_val_arr = pa.Array.from_buffers(
        pa.int32(), res.total_docs, [None, pa.foreign_buffer(res.sl_values_ptr, res.total_docs * 4, base=owner)]
    )
    sl_arr = pa.ListArray.from_arrays(sl_off_arr, sl_val_arr)
    return pa.Table.from_arrays([ids_arr, sl_arr], names=["input_ids", "seq_lengths"])


def _write_arrow_shards(table: pa.Table, split_dir: str) -> list[str]:
    """Writes ``table`` as parallel Arrow IPC streams, one per ``_WRITE_SHARD_BYTES``, and returns their names in row order."""
    count = max(1, min(_WRITE_MAX_SHARDS, table.nbytes // _WRITE_SHARD_BYTES, table.num_rows))
    names = [f"data-{i:05d}-of-{count:05d}.arrow" for i in range(count)]

    def write(i: int) -> None:
        part = table.slice(table.num_rows * i // count, table.num_rows * (i + 1) // count - table.num_rows * i // count)
        with pa.OSFile(os.path.join(split_dir, names[i]), "wb") as sink, pa.ipc.new_stream(sink, table.schema) as writer:
            writer.write_table(part, max_chunksize=1024)

    with ThreadPoolExecutor(count) as pool:
        list(pool.map(write, range(count)))
    return names


def write_dataset_dict_direct(splits: dict[str, Dataset], output_dir: str) -> None:
    """Write a HuggingFace ``DatasetDict`` directly to Arrow IPC streams without ``datasets`` copy overhead."""
    os.makedirs(output_dir, exist_ok=True)
    for split_name, ds in splits.items():
        split_dir = os.path.join(output_dir, split_name)
        os.makedirs(split_dir, exist_ok=True)
        table = ds.data.table
        if ds._indices is not None:
            table = table.take(ds._indices.column(0).combine_chunks())
        data_files = _write_arrow_shards(table, split_dir)
        info = {
            "citation": "",
            "description": "",
            "features": ds.features.to_dict() if ds.features else Features.from_arrow_schema(table.schema).to_dict(),
            "homepage": "",
            "license": "",
        }
        with open(os.path.join(split_dir, "dataset_info.json"), "w", encoding="utf-8") as f:
            json.dump(info, f)
        state = {
            "_data_files": [{"filename": name} for name in data_files],
            "_fingerprint": ds._fingerprint,
            "_format_columns": ds.format["columns"] if ds.format["type"] is not None else None,
            "_format_kwargs": ds.format["format_kwargs"],
            "_format_type": ds.format["type"],
            "_output_all_columns": ds.format["output_all_columns"],
            "_split": split_name,
        }
        with open(os.path.join(split_dir, "state.json"), "w", encoding="utf-8") as f:
            json.dump(state, f)
    with open(os.path.join(output_dir, "dataset_dict.json"), "w", encoding="utf-8") as f:
        json.dump({"splits": list(splits.keys())}, f)


# Compile/load static native shared library at import time (zero dataset/model work).
get_native_lib()
