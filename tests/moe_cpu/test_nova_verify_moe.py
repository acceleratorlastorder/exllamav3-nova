"""Fallbacks for the SM86 2-bit graph specialization."""
from types import SimpleNamespace as NS

import pytest
import torch

from exllamav3.modules import nova_verify_moe as moe

pytestmark = pytest.mark.nogpu


def _module():
    def group(k, n):
        return NS(in_features=k, out_features=n, K=2, mul1=True, mcg=False, num_linears=304,
                  linears=[NS(inner=NS(bias=None)) for _ in range(304)])

    return NS(multi_up=group(768, 4096), multi_down=group(4096, 768), cpu_split_first=304,
              experts_cfg=NS(min_expert=0, max_expert=304), gated=False, num_experts_per_tok=10,
              activation_fn="clamped_relu2", act_limit=16., interm_dtype=torch.half,
              expert_size=768, intermediate_size=4096, intermediate_size_padded=4096)


def test_only_verification_widths():
    m = _module()
    assert [n for n in range(17) if moe._compatible(m, n)] == [3, 4, 5]
    assert not moe._compatible(NS(), 3)


def test_reject_other_quantizations_and_projections():
    for group in ("multi_up", "multi_down"):
        for key, value in (("K", 1.5), ("K", 3), ("mul1", False), ("mcg", True),
                           ("num_linears", 303), ("out_features", 8192), ("in_features", 2048)):
            m = _module()
            setattr(getattr(m, group), key, value)
            assert not moe._compatible(m, 5)
        m = _module()
        getattr(m, group).linears[-1].inner.bias = object()
        assert not moe._compatible(m, 4)


def test_reject_unsupported_geometry_and_math():
    m = _module()
    for key, value in (("gated", True), ("num_experts_per_tok", 8), ("interm_dtype", torch.float),
                       ("act_limit", float("nan")), ("act_limit", None), ("act_limit", 0.),
                       ("activation_fn", "relu2"), ("expert_size", 1024),
                       ("intermediate_size", 4064), ("intermediate_size_padded", 4224),
                       ("cpu_split_first", None), ("multi_up", None), ("multi_down", None),
                       ("experts_cfg", NS(min_expert=1, max_expert=304))):
        assert not moe._compatible(NS(**(vars(m) | {key: value})), 4)


def test_check_scratch_size_dtype_contiguity_and_alignment():
    t = torch.empty(32, dtype=torch.float)
    assert moe._buffer(t, t.device, torch.float, 32)
    assert not moe._buffer(t[1:], t.device, torch.float, 31)
    assert not moe._buffer(t, t.device, torch.half, 32)
    assert not moe._buffer(t, t.device, torch.float, 33)
    assert not moe._buffer(t[::2], t.device, torch.float, 16)
    assert not moe._buffer(None, t.device, torch.float, 16)


def test_skip_without_opt_in_or_when_native_overrides_are_set(monkeypatch):
    monkeypatch.delenv("EXL3_NOVA_VERIFY", raising=False)
    assert moe._load() is None
    monkeypatch.setenv("EXL3_NOVA_VERIFY", "1")
    monkeypatch.setenv("EXL3_NOVA_VERIFY_MOE", "0")
    assert moe._load() is None
    monkeypatch.setenv("EXL3_NOVA_VERIFY_MOE", "1")
    for flag in ("EXL3_MOE_COOP_WIDE", "EXL3_MOE_COOP_KSPLIT", "EXL3_MOE_COOP_DBG"):
        with monkeypatch.context() as patch:
            patch.setenv(flag, "1")
            assert moe._load() is None
