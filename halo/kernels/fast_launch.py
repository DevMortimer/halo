"""Raw-stream cached Triton launcher avoiding per-call Python and stream-object overhead."""

from __future__ import annotations

import torch

_FAST_CACHE: dict[tuple, tuple] = {}
_get_raw_stream = torch._C._cuda_getCurrentRawStream


def _fast_launch(kernel, grid: tuple[int, ...], runtime_args: tuple, key: tuple | None = None, **kwargs) -> None:
    t0 = runtime_args[0]
    dev = t0.device.index if isinstance(t0, torch.Tensor) else torch.cuda.current_device()
    if key is None:
        sig = tuple(
            (a.dtype, (a.data_ptr() & 15) == 0)
            if isinstance(a, torch.Tensor)
            else (0 if a == 0 else 1 if a == 1 else 2 if (a & 15) == 0 else 3)
            if isinstance(a, int)
            else (5 if a is None else 4)
            for a in runtime_args
        )
        ck_key = (id(kernel), dev, tuple(kwargs.items()), sig)
    else:
        ck_key = key
    entry = _FAST_CACHE.get(ck_key)
    if entry is not None:
        run_fn, fn_h, pm, extra = entry
        gx = grid[0]
        gy = grid[1] if len(grid) > 1 else 1
        gz = grid[2] if len(grid) > 2 else 1
        if extra:
            run_fn(gx, gy, gz, _get_raw_stream(dev), fn_h, pm, None, None, None, *runtime_args, *extra)
        else:
            run_fn(gx, gy, gz, _get_raw_stream(dev), fn_h, pm, None, None, None, *runtime_args)
        return
    ck = kernel[grid](*runtime_args, **kwargs)
    if hasattr(ck, "run") and hasattr(ck, "function") and hasattr(ck, "packed_metadata"):
        extra = tuple(kwargs[p.name] for p in kernel.params[len(runtime_args) :] if p.name in kwargs)
        _FAST_CACHE[ck_key] = (ck.run, ck.function, ck.packed_metadata, extra)
