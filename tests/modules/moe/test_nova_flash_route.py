"""Numerics for the optional SM86 Flash companions."""
from types import SimpleNamespace

import pytest
import torch

from exllamav3.ext import exllamav3_ext as ext
from exllamav3.modules import block_sparse_mlp_routing as routing, nova_flash as flash
from exllamav3.modules import nova_flash_decode as fd


@pytest.fixture
def sm86(device):
    if torch.version.hip is not None or torch.cuda.get_device_capability(device) != (8, 6):
        pytest.skip("Requires SM86")
    return device


def _cfg(device, gen):
    return SimpleNamespace(
        num_experts = 512, num_experts_per_tok = 10, routed_scaling_factor = 3.16,
        gate_tensor = torch.randn((5632, 512), device = device, generator = gen, dtype = torch.half) * 0.01,
        gate_tensor_f32 = None, gate_tensor_t = None, router_logits_f32_bsz1 = None,
        selected_experts_bsz1 = torch.empty((1, 10), device = device, dtype = torch.long),
        routing_weights_bsz1 = torch.empty((1, 10), device = device, dtype = torch.half),
        e_score_correction_bias = torch.randn(512, device = device, generator = gen),
    )


@pytest.mark.parametrize("rows, gemv", [(1, True), (1, False), (7, False), (8, True), (32, True), (33, True), (128, False)])
def test_logit_bias_only_affects_selection(sm86, monkeypatch, rows, gemv):
    if flash._route_kernel() is None:
        pytest.skip("Build flash_route first")
    gen = torch.Generator(device = sm86).manual_seed(411)
    cfg = _cfg(sm86, gen)
    x = torch.randn((rows, 5632), device = sm86, generator = gen, dtype = torch.half)
    cfg.e_score_correction_bias[400] = 100
    monkeypatch.setattr(routing, "_flash_route", False)
    ids, weights = routing.routing_sigmoid_logit(rows, cfg, x, {})
    monkeypatch.setattr(flash, "_gemv", gemv)
    actual, w = flash.route(rows, cfg, x)
    assert (cfg.gate_tensor_t is not None) == (gemv and rows <= 32)
    assert torch.equal(actual, ids) and (actual[:, 0] == 400).all()
    torch.testing.assert_close(w, weights, rtol = 0.002, atol = 0.0002)


def test_ties_and_fallbacks(sm86, monkeypatch):
    if flash._route_kernel() is None:
        pytest.skip("Build flash_route first")
    cfg = _cfg(sm86, torch.Generator(device = sm86).manual_seed(219))
    cfg.e_score_correction_bias.zero_()
    x = torch.zeros((1, 5632), device = sm86, dtype = torch.half)
    ids, weights = flash.route(1, cfg, x)
    assert ids.tolist() == [list(range(10))]
    assert weights.float().sum().item() == pytest.approx(3.16, abs = 0.002)
    monkeypatch.setattr(routing, "_flash_route", True)
    all_ids, _ = routing.routing_sigmoid_logit(1, cfg, x, {"activate_all_experts": True})
    assert all_ids.shape == (1, 512)
    assert flash.route(1, cfg, x.float()) is None
    assert flash.route(1, cfg, x[:, :-1]) is None
    with monkeypatch.context() as context:
        context.setattr(cfg, "selected_experts_bsz1", ids[:, :-1])
        assert flash.route(1, cfg, x) is None
    with monkeypatch.context() as context:
        context.setattr(torch, "are_deterministic_algorithms_enabled", lambda: True)
        assert flash.route(1, cfg, x) is None
    monkeypatch.setattr(flash, "_route_kernel", lambda: None)
    assert flash.route(1, cfg, x) is None


@pytest.mark.nogpu
@pytest.mark.parametrize("fail", [False, True])
def test_cpu_issue_before_attention_and_collect_on_failure(fail):
    log = []
    plan = fd._Plan(torch.empty(1), 0)
    graph = lambda tag: SimpleNamespace(replay = lambda: log.append(tag))
    plan.route, plan.experts, plan.project = (graph(s) for s in ("route", "experts", "project"))
    plan.latent, plan.selected, plan.weights = object(), object(), object()
    plan.partial = torch.tensor([2.])
    plan.out = torch.tensor([5.])

    def submit(*args):
        assert args == (plan.latent, 1, plan.selected, plan.weights)
        log.append("submit")
        return None, "pending"

    def attention():
        log.append("attention")
        if fail:
            raise RuntimeError("attention failed")

    def collect(out, partial, pending, shape):
        assert pending == "pending" and partial is None and shape == out.shape
        log.append("collect")
        return out + 1

    def shared(x, params):
        assert x is plan.post
        log.append("shared")
        return torch.tensor([7.])

    m = SimpleNamespace(cpu_split_submit = submit, cpu_split_combine = collect,
                        shared_experts = SimpleNamespace(forward = shared),
                        _flash_cache = SimpleNamespace(refresh = 1, after_resident = lambda *_: log.append("refresh")))
    if fail:
        with pytest.raises(RuntimeError, match = "attention failed"):
            plan.run(m, attention, {})
        assert log == ["route", "submit", "attention", "collect"]
    else:
        assert plan.run(m, attention, {}).item() == 12
        assert plan.partial.item() == 3
        assert log == ["route", "submit", "attention", "experts", "shared", "refresh", "collect", "project"]


def test_scatter_strided_metadata_and_repeated_destinations(sm86):
    if flash._scatter_kernel() is None:
        pytest.skip("Build flash_route first")
    gen = torch.Generator(device = sm86).manual_seed(271)
    meta = torch.zeros((12, 8), device = sm86, dtype = torch.long)[:, :3]
    meta[1:3] = torch.tensor([[6, 0, 4], [1, 3, 2]], device = sm86)
    positions = torch.tensor([6, 0, 1, 2, 4, 5], device = sm86)
    ids = torch.tensor([0, 1, 2, 3, 0, 2, 0], device = sm86)
    weights = torch.randn(7, generator = gen, device = sm86, dtype = torch.half)
    down = torch.randn((6, 1536), generator = gen, device = sm86)
    out = torch.randn((4, 1536), generator = gen, device = sm86)
    expected = out.clone()
    expected.index_add_(0, ids[positions], down * weights[positions, None].float())
    assert flash.scatter(ids, weights, meta, down, out)
    torch.testing.assert_close(out, expected)
    assert not flash.scatter(ids.int(), weights, meta, down, out)
    assert not flash.scatter(ids, weights, meta, down.half(), out)


@pytest.mark.parametrize("rows, alternate", [(1, True), (1, False), (7, True), (128, False), (511, True)])
def test_flash_shortcut_read_and_updates(sm86, rows, alternate):
    legacy = rows == 1 and alternate
    kernels = fd._kernels() if legacy else fd._row_kernels()
    if kernels is None:
        pytest.skip("Build flash_residual first")
    read, update, write = kernels
    tail = () if legacy else (rows,)
    gen = torch.Generator(device = sm86).manual_seed(417)
    rand = lambda *shape: torch.randn(*shape, generator = gen, device = sm86)
    x = rand(1, rows, 3, 5632)
    a, b, c, w, g = (rand(1, 1, 3, 1) for _ in range(5))
    u, v, t = (rand(5632).bfloat16() for _ in range(3))
    y = rand(1, rows, 5632)
    pre, z, post = (torch.empty_like(y, dtype = torch.half) for _ in range(3))
    stream = torch.cuda.current_stream(sm86).cuda_stream
    eps = 1e-5

    def norm(coef, weight):
        inp = (x * coef).sum(dim = 2).view(rows, 5632)
        out = torch.empty_like(inp, dtype = torch.half)
        ext.rms_norm(inp, weight, out, eps, 0., 1., False, False, 1)
        return out.view_as(y)

    extra = (b.data_ptr(), v.data_ptr(), pre.data_ptr()) if alternate else (None, None, None)
    assert not read(stream, x.data_ptr(), a.data_ptr(), u.data_ptr(), z.data_ptr(), eps, *extra, *tail)
    assert torch.equal(z, norm(a, u))
    if alternate:
        assert torch.equal(pre, norm(b, v))
    ref = x * g + w * y.unsqueeze(2)
    assert not update(stream, x.data_ptr(), y.data_ptr(), w.data_ptr(), g.data_ptr(),
                      c.data_ptr(), t.data_ptr(), post.data_ptr(), eps, *tail)
    assert torch.equal(x, ref) and torch.equal(post, norm(c, t))
    assert not write(stream, x.data_ptr(), y.data_ptr(), w.data_ptr(), g.data_ptr(), *tail)
    assert torch.equal(x, ref * g + w * y.unsqueeze(2))


def test_flash_dsa_layout(sm86, monkeypatch):
    from exllamav3.modules.attention_fn import bc_attn
    inner = SimpleNamespace(bc = object(), K = 6, bias = None, su = None, sv = None,
                            in_features = 5632, out_features = 1024, trellis = torch.empty(1, device = sm86))
    proj = SimpleNamespace(inner = inner, quant_type = "exl3", out_features_unpadded = 1024)
    idx = SimpleNamespace(wq_b = proj, n_heads = 8, head_dim = 128)
    module = SimpleNamespace(config = type("MistralLarge5Config", (), {})(), tp_reduce = False,
                             hidden_size = 5632, device = inner.trellis.device)
    monkeypatch.setattr(bc_attn, "_flash_dsa", False)
    assert not bc_attn._flash_dsa_eligible(module, idx)
    monkeypatch.setattr(bc_attn, "_flash_dsa", True)
    assert bc_attn._flash_dsa_eligible(module, idx)
    for obj, attr, value in ((module, "tp_reduce", True), (inner, "K", 4), (inner, "bias", object()),
                             (proj, "out_features_unpadded", 512), (idx, "n_heads", 16)):
        with monkeypatch.context() as ctx:
            ctx.setattr(obj, attr, value)
            assert not bc_attn._flash_dsa_eligible(module, idx)


@pytest.mark.nogpu
@pytest.mark.parametrize("batch, rows", [(1, 16), (2, 1)])
def test_expanded_dsa_declines_other_shapes(batch, rows):
    from exllamav3.modules.attention_fn.bc_attn import BCAttn
    plan = SimpleNamespace(expanded_dsa_query = True)
    x = torch.empty((batch, rows, 5632), dtype = torch.half)
    assert BCAttn.step(plan, x, None, None, 0, None, None, None) is None


@pytest.mark.nogpu
@pytest.mark.parametrize("name", ["wq_b", "wk", "weights_proj"])
def test_dsa_adapter_disables_static_weights(name):
    from exllamav3.modules.attn import Attention
    proj = SimpleNamespace(lora_a_tensors = {})
    m = SimpleNamespace(qsa_indexer = SimpleNamespace(**{name: proj}), rel_bias = None, sink_proj = None,
                        q_proj = None, k_proj = None, v_proj = None, o_proj = None, g_proj = None)
    for attached in (False, True, False):
        proj.lora_a_tensors = {object(): object()} if attached else {}
        Attention._lora_refresh(m)
        assert m._lora_bc == (not attached)


@pytest.mark.parametrize("drain_rows", [1, 512])
def test_refresh_fifo_and_next_use(sm86, monkeypatch, drain_rows):
    monkeypatch.setenv("EXL3_NOVA_FLASH_ASYNC", "1")
    monkeypatch.setenv("EXL3_NOVA_FLASH_REFRESH", "1")
    promoted = []
    transfer = torch.cuda.Stream(device = sm86)

    def promote(idx, expert, linears):
        promoted.append((idx, expert))
        with torch.cuda.stream(transfer):
            linears[1].trellis.fill_(idx + 11)
            return transfer.record_event()

    host = SimpleNamespace(promote_ready = lambda *_: True, promote_expert = promote)
    spec = {"variants": [{"ids": [0, 1, 2], "proj_bytes": (0, 4, 4)}]}

    def make_layer(idx):
        def proj():
            return SimpleNamespace(inner = SimpleNamespace(trellis = torch.empty(2, dtype = torch.int16, device = sm86)))
        m = SimpleNamespace(device = sm86, cpu_split_first = 1, _split_wfirst = 0, cpu_host = host,
                            cpu_layer_idx = idx, num_experts = 3, ups = [proj()], downs = [proj()],
                            _split_hist = torch.tensor([0., 8., 2.], device = sm86))
        m._flash_cache = flash.PromptCache(m, spec)
        m._flash_cache.steps = 7
        return m

    layers = [make_layer(i) for i in range(3)]
    for m in layers:
        m._flash_cache.after_resident(m, 1)
        m._split_hist.zero_()  # A delayed reader must see the snapshot.
    assert promoted == [(0, 1)]
    one, two, last = (m._flash_cache for m in layers)
    assert not one.queued and two.queued and last.queued
    last.discard_refresh()
    assert not last.queued and list(one.queue) == [two]
    one.before_submit(host, drain_rows)
    if drain_rows == 1:
        assert two.queued
    else:
        assert not two.queued
    two.before_submit(host, 1)
    assert not one.queue and promoted == [(0, 1), (1, 1)]
    for i, cache in enumerate((one, two)):
        assert cache.pending is None
        assert cache.device_map.tolist() == cache.mapping == [1, 0, 3]
        assert cache.linears[0][0].trellis.tolist() == [i + 11] * 2
