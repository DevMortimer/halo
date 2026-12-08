"""Raw-stream Triton launch cache bypassing JITFunction.__call__ wrapper overhead."""

from __future__ import annotations

import torch

_TENSOR = torch.Tensor
_PARAM = torch.nn.Parameter
_fast_cache: dict[tuple, tuple] = {}
_spec_idx_cache: dict[int, tuple[int, ...]] = {}
_get_raw_stream = torch._C._cuda_getCurrentRawStream


def _specialize_indices(kernel, n_args: int) -> tuple[int, ...] | None:
    kid = id(kernel)
    if (cached := _spec_idx_cache.get(kid)) is not None:
        return cached
    if (params := getattr(kernel, "params", None)) is None:
        return None
    dns = set(getattr(kernel, "do_not_specialize", ()))
    spec = tuple(i for i in range(min(n_args, len(params))) if not getattr(params[i], "do_not_specialize", False) and params[i].name not in dns)
    _spec_idx_cache[kid] = spec
    return spec


def _fast_launch(kernel, grid: tuple[int, ...], runtime_args: tuple, key: tuple | None = None, **kwargs) -> None:
    ng = len(grid)
    gx, gy, gz = (grid[0], 1, 1) if ng == 1 else ((grid[0], grid[1], 1) if ng == 2 else (grid[0], grid[1], grid[2]))
    if gx <= 0 or gy <= 0 or gz <= 0:
        return
    if key is not None and (entry := _fast_cache.get(key)) is not None:
        run_fn, fn_h, pm, extra, dev = entry
        run_fn(gx, gy, gz, _get_raw_stream(dev), fn_h, pm, None, None, None, *runtime_args, *extra)
        return
    t0 = runtime_args[0]
    if isinstance(t0, _TENSOR):
        if not t0.is_cuda:
            kernel[grid](*runtime_args, **kwargs)
            return
        dev = t0.get_device()
    else:
        dev = torch.cuda.current_device()
    if key is None:
        if (spec := _specialize_indices(kernel, len(runtime_args))) is None:
            kernel[grid](*runtime_args, **kwargs)
            return
        sig = tuple(
            (a.dtype, (a.data_ptr() & 15) == 0)
            if (type(a) is _TENSOR or type(a) is _PARAM or isinstance(a, _TENSOR))
            else (0 if a == 0 else 1 if a == 1 else 2 if (a & 15) == 0 else 3)
            if type(a) is int
            else (5 if a is None else 4)
            for a in (runtime_args[i] for i in spec)
        )
        ck_key = (id(kernel), dev, tuple(kwargs.items()), sig)
    else:
        ck_key = key
    if (entry := _fast_cache.get(ck_key)) is not None:
        run_fn, fn_h, pm, extra, dev = entry
        run_fn(gx, gy, gz, _get_raw_stream(dev), fn_h, pm, None, None, None, *runtime_args, *extra)
        return
    ck = kernel[grid](*runtime_args, **kwargs)
    if hasattr(ck, "run") and hasattr(ck, "function") and hasattr(ck, "packed_metadata"):
        extra = tuple(kwargs[p.name] for p in kernel.params[len(runtime_args) :] if p.name in kwargs)
        _fast_cache[ck_key] = (ck.run, ck.function, ck.packed_metadata, extra, dev)
