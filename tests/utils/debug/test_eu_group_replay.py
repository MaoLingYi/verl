"""Test production carry-tail replay. CUDA cases require an explicit local opt-in."""
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch


HERE = Path(__file__).resolve().parent
MODULE = HERE.parents[2] / "verl" / "utils" / "debug" / "eu_group_replay.py"
CUDA_TEST = os.environ.get("EU_DERPO_TEST_CUDA") == "1"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def modules(monkeypatch):
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    fixture = _load("_eu_group_test_fixture", HERE / "test_eu_derpo_v1_2_1_step_e_on_cpu.py")
    original = fixture.load_module()
    monkeypatch.setitem(sys.modules, "verl.utils.debug.eu_derpo", original)
    module_name = "verl.utils.debug.eu_group_replay"
    # These modules need only torch. Avoid importing unrelated veRL training backends.
    previous = sys.modules.get(module_name)
    try:
        yield _load(module_name, MODULE), original
    finally:
        if previous is None:
            sys.modules.pop(module_name, None)
        else:
            sys.modules[module_name] = previous
        torch.set_num_threads(old_threads)


class Router(torch.nn.Module):
    def __init__(self, weight):
        super().__init__()
        self.weight = torch.nn.Parameter(weight)
        self.history = []
        self.bias = None
        self.config = SimpleNamespace(moe_router_dtype=None)
        self.cuda_gating = None
        if self.weight.is_cuda:
            from megatron.core.transformer.moe.router import Router as MCoreRouter
            from megatron.core.transformer.moe.moe_utils import te_general_gemm

            assert te_general_gemm is not None, "the opt-in production CUDA test requires the TE GEMM backend"
            self.cuda_gating = MCoreRouter.gating.__get__(self)

    def _verl_eu_derpo_original_gating(self, hidden):
        self.history.append(hidden.shape[0])
        if self.cuda_gating is not None:
            return self.cuda_gating(hidden)
        return torch.nn.functional.linear(hidden, self.weight)


def _legacy(eu, routers, hidden, support, row_map, ids, stats, normalized, active):
    obs = object.__new__(eu.EUDERPOObserver)
    n = len(routers)
    obs.utility_execution_mode = "legacy"
    obs.routers, obs.staging_mib = routers, 1
    obs.hidden_size, obs.topk = hidden.shape[-1], support.shape[-1]
    obs._sample_ids_by_row = ids
    obs._provenance = {"sample_row": row_map}
    obs._file_store = None
    obs._hidden_cache = list(hidden.detach().unbind())
    obs._support_cache = list(support.unbind())
    obs._cache_metrics = {"planned_valid_rows": len(row_map)}
    obs._cache_consumed_by_layer = [0] * n
    obs._main_grad_add_count, obs._aux_reduce_count = [0] * n, [0] * n
    obs._h2d_seconds = 0.
    obs._full_auxiliary_transformer_forward_count = obs._step_e_natural_topk_call_count = 0
    obs._step_e_router_forward_call_count = obs._step_e_routing_call_count = obs._step_e_dispatch_count = 0
    obs._native_finalize_count, obs._native_finalize_completed = 1, True
    obs._step_e_started, obs._optimizer_generation = False, 0
    obs._parameter_snapshot = [[("weight", r.weight, id(r.weight), r.weight._version)] for r in routers]
    raw = []
    # Simulate identity reduction of an already-local gradient and retain its pre-merge value.
    with patch.object(eu, "_reduce_router_auxiliary_grad", side_effect=lambda g: raw.append(g.clone())):
        results = obs.run_router_only_step_e(ids, stats, normalized, active, .2, 0)
    return results["utility_objective"], raw


def _compare(modules, dtype, device):
    gb, eu = modules
    gen = torch.Generator().manual_seed(183)
    lengths = (1, 0, 2, 5, 17, *([0] * 10), 3)
    layer_count, width, k, experts = 3, 32, 3, 16
    chunk = 5
    groups = len(lengths)
    n = sum(lengths)
    weights = torch.randn(layer_count, experts, width, generator=gen).to(device, dtype)
    hidden = torch.randn(layer_count, n, width, generator=gen).to(torch.bfloat16)
    hidden.requires_grad_(True)
    support = torch.rand(layer_count, n, experts, generator=gen).argsort(dim=-1)[..., :k].to(torch.uint8)
    normalized = torch.randn(groups * 8, layer_count, experts, generator=gen)
    # Include partial masks, positive/negative coefficients and a skipped group.
    mask = torch.rand(normalized.shape, generator=gen) > .2
    normalized[:8].zero_()
    group_indices = [torch.arange(size) % 8 for size in lengths]
    rows = torch.cat([ix + i * 8 for i, ix in enumerate(group_indices)])
    counts = torch.zeros_like(normalized)
    for layer in range(layer_count):
        idx = rows[:, None].expand(-1, k).reshape(-1), support[layer].long().reshape(-1)
        counts[:, layer].index_put_(idx, torch.ones(n * k), accumulate=True)
    active = (counts > 0).sum((1, 2)).float().clamp_min(1)
    ids = torch.arange(128)
    native = torch.randn(weights.shape, generator=gen).to(device)
    def new_routers():
        routers = [Router(w.clone()) for w in weights]
        for r, g in zip(routers, native):
            r.weight.main_grad = g.clone()
        return routers
    with patch.object(eu, "_staging_chunk_rows", return_value=chunk):
        legacy_routers = new_routers()
        reference, gradients = _legacy(eu, legacy_routers, hidden, support, rows, ids,
                                        SimpleNamespace(count=counts, mask=mask), normalized, active)
        for async_copy in (False, True):
            plan = gb.GroupReplayPlan.build(lengths, layer_count, width, k, 1, async_copy)
            assert (plan.arena_rows, plan.tail_capacity, plan.slots) == (17, 3, 1 + int(async_copy))
            routers = new_routers()
            replay = gb.GroupRouterReplay(plan, routers, .2, len(ids))
            assert replay.arena_hidden.data_ptr() != replay.tail_hidden.data_ptr()
            for slot in replay.slots:
                assert slot.host[0].is_pinned() == (device == "cuda")
            if device == "cuda" and async_copy:
                # Delay the consumer to expose missing GPU slot ownership dependencies.
                for router in routers:
                    original = router._verl_eu_derpo_original_gating
                    def delayed(x, original=original):
                        torch.cuda._sleep(1_000_000)
                        return original(x)
                    router._verl_eu_derpo_original_gating = delayed
            cursor = 0
            for ordinal, (size, local_ids) in enumerate(zip(lengths, group_indices)):
                end = cursor + size
                for li in range(layer_count):
                    replay.capture(li, cursor, end, hidden[li, cursor:end].to(device),
                                   support[li, cursor:end].to(device))
                subset = slice(ordinal * 8, (ordinal + 1) * 8)
                if device == "cuda" and async_copy and size == max(lengths):
                    # Fill multiple pinned slots while the copy stream is deliberately behind.
                    with torch.cuda.stream(replay.copy_stream):
                        torch.cuda._sleep(3_000_000)
                replay.close_group(SimpleNamespace(count=counts[subset], mask=mask[subset]),
                                   normalized[subset], active[subset], local_ids)
                assert replay.tail_rows == (end % chunk if ordinal < groups - 1 else 0)
                cursor = end
            assert replay.consumed_by_layer == (n,) * layer_count
            assert reference == replay.objective()
            assert all(r.history == [5, 5, 5, 5, 5, 3] for r in routers + legacy_routers)
            for li, (actual, ref) in enumerate(zip(replay.accumulators, gradients)):
                assert routers[li].weight.grad is None
                assert torch.equal(routers[li].weight.main_grad, native[li])
                assert torch.equal(actual, ref)
                assert torch.equal(native[li] + actual, legacy_routers[li].weight.main_grad)
                assert torch.linalg.vector_norm(actual) > 0
            if device == "cpu":
                for label, actual, expected in (
                    ("aux", torch.stack(replay.accumulators), torch.stack(gradients)),
                    ("merged", native + torch.stack(replay.accumulators),
                     torch.stack([r.weight.main_grad for r in legacy_routers])),
                ):
                    a, b = actual.double().flatten(1), expected.double().flatten(1)
                    error = (a - b).norm(dim=1)
                    norm = b.norm(dim=1)
                    nonzero = norm > 0
                    cosine = torch.nn.functional.cosine_similarity(a[nonzero], b[nonzero], dim=1)
                    print(f"{dtype} AB={async_copy} {label} J={reference:.12g} "
                          f"max_abs={(a-b).abs().max().item():.3g} "
                          f"max_rel_L2={(error[nonzero]/norm[nonzero]).max().item():.3g} "
                          f"min_cosine={cosine.min().item():.12g}")
            replay.release_payloads()
            assert replay.complete and replay.payloads_released and not replay.slots
            assert replay.arena_hidden is replay.tail_hidden is None
            m = replay.metrics()
            assert m["resident_hidden_bytes"] == 0 and m["tail_peak_bytes"] == 3 * layer_count * (2 * width + 5 * k)
            assert m["hidden_logical_capture_bytes"] == n * layer_count * width * 2
            assert m["resident_hidden_high_water_bytes"] == plan.payload_bytes
            assert m["group_slots_completed"] == groups
            if device == "cuda":
                assert m["h2d_replay_bytes"] == n * layer_count * (2 * width + 5 * k)
                assert m["pinned_staging_bytes"] == plan.pinned_bytes and m["gpu_staging_bytes"] == plan.gpu_staging_bytes
            assert replay.objective() == reference and hidden.grad is None
            replay.clear()
            assert not replay.accumulators


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_legacy_and_group_replay_are_identical_on_cpu(modules, dtype):
    _compare(modules, dtype, "cpu")


@pytest.mark.skipif(not CUDA_TEST, reason="set EU_DERPO_TEST_CUDA=1 for explicit single-GPU comparison")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_cuda_copy_slot_ownership_and_vjp_with_legacy(modules, dtype):
    _compare(modules, dtype, "cuda")


def test_zero_owner_and_abort_cleanup(modules):
    gb, eu = modules
    r = Router(torch.ones(3, 2))
    empty = gb.GroupRouterReplay(gb.GroupReplayPlan.build([0, 0], 1, 2, 2, 64, True), [r], .2, 128)
    for _ in range(2):
        empty.capture(0, 0, 0, torch.empty(0, 2, dtype=torch.bfloat16), torch.empty(0, 2, dtype=torch.uint8))
        empty.close_group(None, None, None, torch.empty(0, dtype=torch.long))
    empty.release_payloads()
    assert empty.objective() == 0 and empty.consumed_by_layer == (0,)
    assert empty.metrics()["resident_hidden_high_water_bytes"] == 0 and empty.plan.pinned_bytes == 0
    assert torch.count_nonzero(empty.accumulators[0]) == 0

    replay = gb.GroupRouterReplay(gb.GroupReplayPlan.build([1, 2], 1, 2, 2, 64, True), [r], .2, 128)
    with pytest.raises(RuntimeError, match="incomplete group"):
        replay.close_group(None, None, None, torch.empty(1))
    with pytest.raises(RuntimeError, match="unconsumed"):
        replay.release_payloads()
    replay.clear()
    replay.clear()
    assert replay.arena_hidden is replay.tail_hidden is None and not replay.accumulators


def test_nonfinite_gradient_aborts_before_merge(modules):
    gb, _ = modules
    r = Router(torch.ones(3, 2))
    replay = gb.GroupRouterReplay(gb.GroupReplayPlan.build([1], 1, 2, 2, 64, True), [r], .2, 128)
    r.weight.main_grad = torch.ones_like(r.weight)
    replay.capture(0, 0, 1, torch.full((1, 2), float("nan"), dtype=torch.bfloat16),
                   torch.tensor([[0, 1]], dtype=torch.uint8))
    table = torch.ones(1, 1, 3)
    with pytest.raises(FloatingPointError):
        replay.close_group(SimpleNamespace(count=table, mask=table.bool()), table, torch.ones(1), torch.tensor([0]))
    replay.clear()
    assert torch.equal(r.weight.main_grad, torch.ones_like(r.weight)) and not replay.accumulators


def test_two_slot_producer_never_overwrites_unconsumed_cpu_chunk(modules, monkeypatch):
    gb, eu = modules
    monkeypatch.setattr(eu, "_staging_chunk_rows", lambda *args: 2)
    replay = gb.GroupRouterReplay(gb.GroupReplayPlan.build([11], 1, 2, 2, 64, True),
                                  [Router(torch.ones(2, 2))], .2, 128)
    original_submit, original_vjp = replay._submit, replay._vjp
    outstanding, issued, consumed = {}, [], []
    def submit(slot, job, teacher):
        assert slot not in outstanding
        outstanding[slot] = job
        issued.append(replay.slots.index(slot))
        return original_submit(slot, job, teacher)
    def vjp(slot, job, invalid):
        assert outstanding.pop(slot) == job
        consumed.append(job)
        return original_vjp(slot, job, invalid)
    monkeypatch.setattr(replay, "_submit", submit)
    monkeypatch.setattr(replay, "_vjp", vjp)
    table = torch.ones(1, 1, 2)
    replay.capture(0, 0, 11, torch.ones(11, 2, dtype=torch.bfloat16),
                   torch.tensor([[0, 1]], dtype=torch.uint8).expand(11, 2))
    replay.close_group(SimpleNamespace(count=table, mask=table.bool()),
                       table, torch.ones(1), torch.zeros(11, dtype=torch.long))
    assert issued == [0, 1] * 3 and not outstanding
    assert [job[-1] for job in consumed] == [2, 2, 2, 2, 2, 1]


@pytest.mark.skipif(not CUDA_TEST or os.environ.get("EU_DERPO_TEST_PROFILE") != "1",
                    reason="set EU_DERPO_TEST_CUDA=1 and EU_DERPO_TEST_PROFILE=1 for Kineto")
def test_profile_copy_gemm_overlap(modules, tmp_path):
    """Optional single-GPU trace of H2D and MCore/TE BF16 Router GEMMs, no synthetic sleeps."""
    gb, _ = modules
    device = torch.device("cuda")
    plan = gb.GroupReplayPlan.build([4 * 16225], 1, 2048, 8, 64, True)
    assert plan.chunk_rows == 16225
    router = Router(torch.randn(128, 2048, device=device, dtype=torch.bfloat16))
    replay = gb.GroupRouterReplay(plan, [router], .2, 128)
    # Fill the actual arena before profiling so only replay copies appear in the trace.
    n = plan.group_rows[0]
    capture = torch.randn(n, 2048, dtype=torch.bfloat16)
    support = torch.arange(8, dtype=torch.uint8).expand(n, 8)
    replay.capture(0, 0, n, capture, support)
    del capture
    cluster = torch.ones(8, 1, 128)
    teacher = torch.randn_like(cluster)
    rows = torch.arange(n) % 8
    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    # This process is an explicit profiling run. Include the TE path's real
    # allocator high-water in addition to the analytical workspace estimate.
    torch.cuda.synchronize(device)
    baseline = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    with torch.profiler.profile(activities=activities, profile_memory=True) as profiler:
        replay.close_group(SimpleNamespace(count=cluster, mask=cluster.bool()),
                           teacher, torch.ones(8), rows)
    trace = os.environ.get("EU_DERPO_TRACE_PATH") or str(tmp_path / "group_replay_trace.json")
    peak = torch.cuda.max_memory_allocated(device)
    print(f"CUDA allocated baseline={baseline}, peak={peak}, replay increase={peak-baseline} bytes")
    profiler.export_chrome_trace(trace)
    events = json.loads(Path(trace).read_text(encoding="utf-8"))["traceEvents"]
    def intervals(category, matches):
        return [(event["ts"], event["ts"] + event["dur"]) for event in events
                if event.get("cat") == category and "dur" in event and matches(event["name"].lower())]
    copies = intervals("gpu_memcpy", lambda name: "htod" in name or "h2d" in name)
    kernels = intervals("kernel", lambda name: any(tag in name for tag in ("gemm", "mma", "cutlass")))
    assert copies and kernels, f"CUDA profiler did not identify H2D or GEMM activities in {trace}"
    overlap_us = sum(max(0, min(be, de) - max(bs, ds)) for bs, be in copies for ds, de in kernels)
    print(f"copy/GEMM overlap {overlap_us:.1f} us across {len(copies)} H2D intervals; trace {trace}")
    assert overlap_us > 0, f"No copy/GEMM overlap observed on this hardware; inspect {trace}"
    replay.release_payloads()


def test_actual_staging_and_tail_capacity_use_the_owner_rows(modules):
    gb, _ = modules
    rows = (50001, 63005, 12005, 9300)
    plan = gb.GroupReplayPlan.build(rows, 48, 2048, 8, 64, True)
    remainders = [sum(rows[:i]) % 16225 for i in range(1, len(rows))]
    assert plan.chunk_rows == 16225 and plan.arena_rows == max(rows)
    assert plan.tail_capacity == max(remainders)
    assert plan.payload_bytes == (max(rows) + max(remainders)) * 48 * 2048 * 2
    assert plan.pinned_bytes == plan.gpu_staging_bytes == 2 * 16225 * 4136
    bf16 = gb._router_workspace_bytes(16225, 2048, 128, 8, 2, 2)
    fp32 = gb._router_workspace_bytes(16225, 2048, 128, 8, 4, 4)
    assert bf16 > 16225 * 2048 * 2  # MCore always computes dX.
    assert fp32 > bf16 + 16225 * 2048 * 4  # FP32 input cast from the BF16 staging slot.
    assert plan.nonpayload_bytes == plan.pinned_bytes + max(rows) * 48 * 8 + max(remainders) * 48 * 40


@pytest.mark.parametrize("async_copy", [False, True])
def test_moonlight_sigmoid_full_reference_and_lambda(modules, async_copy):
    gb, eu = modules
    torch.manual_seed(183)
    tokens, width, experts, k = 128, 4, 64, 6
    hidden = torch.randn(tokens, width).bfloat16()
    weight = torch.randn(experts, width)
    support = torch.rand(tokens, experts).topk(k).indices
    counts = torch.zeros(tokens, 1, experts)
    counts[:, 0].scatter_(1, support, 1.)
    keep = (counts > 0) & (torch.rand_like(counts) > .25)
    teacher = torch.randn_like(counts)
    active = counts[:, 0].sum(1)
    coeff = (teacher[:, 0] * keep[:, 0]).gather(1, support) / (tokens * k)

    def objective(w):
        scores = (hidden.double() @ w.T).gather(1, support).sigmoid()
        return ((scores / scores.sum(1, keepdim=True)).log() * coeff).sum()

    w = weight.double().requires_grad_()
    reference, = torch.autograd.grad(objective(w), w)
    direction = torch.randn_like(w)
    fd = (objective(w + 1e-5 * direction) - objective(w - 1e-5 * direction)) / 2e-5
    torch.testing.assert_close(fd, (reference * direction).sum(), rtol=1e-7, atol=1e-10)
    assert eu._staging_chunk_rows(64, 2048, 6) == 16264
    for lam in (.1, .2, .4):
        router = Router(weight.clone())
        with patch.object(eu, "_staging_chunk_rows", return_value=13):
            plan = gb.GroupReplayPlan.build([8]*16, 1, width, k, 64, async_copy)
        replay = gb.GroupRouterReplay(plan, [router], lam, tokens, normalized_sigmoid=True)
        for first in range(0, tokens, 8):
            sl = slice(first, first + 8)
            replay.capture(0, first, first + 8, hidden[sl], support[sl])
            replay.close_group(SimpleNamespace(count=counts[sl], mask=keep[sl]), teacher[sl], active[sl], torch.arange(8))
        assert replay.objective() == pytest.approx(objective(w).item(), abs=3e-7)
        torch.testing.assert_close(replay.accumulators[0].double(), -lam * reference, rtol=3e-5, atol=2e-9)
        assert router.weight.grad is None and replay.tail_rows == 0
        replay.release_payloads()
        replay.clear()
