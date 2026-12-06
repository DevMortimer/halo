"""The lazy loader reads its planned tensors on several threads and installs them as a serial read would."""

import json
import threading

import pytest
import torch
import torch.nn as nn
from safetensors.torch import save_file

from halo.checkpoint.reading import resolve_checkpoint_weights
from halo.model_loading.lazy_safetensors.materialization import SafetensorsWeightLoader, WeightAction, WeightPlan

SHARDS = 3
PER_SHARD = 4


def _checkpoint(tmp_path):
    stored = {}
    for shard in range(SHARDS):
        part = {f"w{shard}_{i}": torch.randn(16, 8) for i in range(PER_SHARD)}
        save_file(part, str(tmp_path / f"model-{shard}.safetensors"))
        stored.update({key: (f"model-{shard}.safetensors", value) for key, value in part.items()})
    weight_map = {key: shard for key, (shard, _) in stored.items()}
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    plans = [WeightPlan(WeightAction.REPLICATE, shard, key, key) for key, (shard, _) in stored.items()]
    return stored, plans, weight_map


def _shell(plans):
    with torch.device("meta"):
        model = nn.Module()
        for plan in plans:
            model.register_parameter(plan.model_key, nn.Parameter(torch.empty(16, 8)))
    return model


def test_threads_install_the_tensors_a_serial_read_does(tmp_path, monkeypatch):
    stored, plans, _ = _checkpoint(tmp_path)
    weight_map = resolve_checkpoint_weights(str(tmp_path)).weight_map
    monkeypatch.setenv("HALO_LAZY_LOAD_THREADS", "4")
    model = _shell(plans)

    SafetensorsWeightLoader(str(tmp_path), weight_map, device="cpu").load_into_model(model, plans)

    assert all(torch.equal(model.get_parameter(key).detach(), value) for key, (_, value) in stored.items())


def test_reads_overlap_on_worker_threads(tmp_path, monkeypatch):
    _, plans, _ = _checkpoint(tmp_path)
    weight_map = resolve_checkpoint_weights(str(tmp_path)).weight_map
    monkeypatch.setenv("HALO_LAZY_LOAD_THREADS", "2")
    loader = SafetensorsWeightLoader(str(tmp_path), weight_map, device="cpu")
    meet = threading.Barrier(2, timeout=5)
    read = loader._read
    first_two = iter(range(2))

    def read_after_meeting(disk_key, plan):
        if next(first_two, None) is not None:
            meet.wait()
        return read(disk_key, plan)

    monkeypatch.setattr(loader, "_read", read_after_meeting)
    loader.load_into_model(_shell(plans), plans)


def test_a_missing_key_fails_the_load_in_plan_order(tmp_path, monkeypatch):
    _, plans, _ = _checkpoint(tmp_path)
    weight_map = resolve_checkpoint_weights(str(tmp_path)).weight_map
    monkeypatch.setenv("HALO_LAZY_LOAD_THREADS", "4")
    del weight_map["w1_2"]

    with pytest.raises(RuntimeError, match="w1_2"):
        SafetensorsWeightLoader(str(tmp_path), weight_map, device="cpu").load_into_model(_shell(plans), plans)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
