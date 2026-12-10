"""The shared-expert side stream runs where a family opts in, and ``HALO_EP_SHARED_OVERLAP`` sets it either way."""

import pytest

from halo.distributed.expert_parallel.families.nemotron_h import EPNemotronHMoELayer
from halo.distributed.expert_parallel.families.qwen3 import EPQwen3MoELayer

ENV = "HALO_EP_SHARED_OVERLAP"


@pytest.mark.cpu
@pytest.mark.parametrize(
    ("layer", "env", "expected"),
    [
        (EPNemotronHMoELayer, None, True),
        (EPNemotronHMoELayer, "0", False),
        (EPQwen3MoELayer, None, False),
        (EPQwen3MoELayer, "1", True),
    ],
)
def test_family_default_and_env_override(layer, env, expected, monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    if env is not None:
        monkeypatch.setenv(ENV, env)
    assert layer._overlaps_shared_expert() is expected

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
