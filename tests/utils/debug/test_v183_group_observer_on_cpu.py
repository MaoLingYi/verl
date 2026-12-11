"""Drive the production group close/finalize transitions with small CPU Router weights."""
import importlib.util
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

import test_eu_derpo_observer_on_cpu as harness
from test_eu_derpo_streaming_on_cpu import configure_moonlight
from test_v183_hidden_store_on_cpu import configure_hybrid_fixture


@pytest.fixture
def observer_case(monkeypatch):
    case = harness.TestEUDERPOObserver()
    case.setUp()
    try:
        configure_moonlight(case, "group_bounded")
        obs = case.observer
        obs.utility_execution_mode = "group_bounded"
        obs.lambda_u = .2
        for router in obs.routers:
            router.weight.data = router.weight.data.bfloat16()
        monkeypatch.setitem(sys.modules, "verl.utils.debug.eu_derpo", case.observer_module)
        name = "verl.utils.debug.eu_group_replay"
        spec = importlib.util.spec_from_file_location(name, harness.OBSERVER_MODULE.with_name("eu_group_replay.py"))
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, module)
        spec.loader.exec_module(module)
        # Shrink only the chunk for cheap cross-group/last-partial coverage.
        monkeypatch.setattr(case.observer_module, "_staging_chunk_rows", lambda *args: 19)
        opt = configure_hybrid_fixture(obs, monkeypatch, 192 * 1024**3)
        ids = torch.arange(1000, 1128)
        groups = torch.arange(16).repeat_interleave(8)
        inputs = torch.ones(128, 3, dtype=torch.int64)
        mask = torch.ones(128, 2, dtype=torch.bool)
        mask[::2, 1] = False
        yield case, opt, ids, groups, inputs, mask
    finally:
        case.tearDown()


def test_full_schedule_group_teacher_and_finalize(observer_case, monkeypatch):
    case, opt, ids, groups, inputs, mask = observer_case
    obs = case.observer
    obs.start_main_batch(ids, groups, inputs.bool(), mask, 2, 0, opt)
    replay = obs._group_replay
    plan = replay.plan
    assert plan.group_rows == (12,) * 16 and plan.arena_rows == 12
    assert obs._hidden_cache is obs._support_cache is obs._file_store is None
    assert obs._cache_metrics["node_hidden_ram_approved_bytes"] == plan.payload_bytes
    assert obs._cache_metrics["node_hidden_future_hdo_reserve_bytes"] == 16 * 12
    assert obs._cache_metrics["eu_cache_required_bytes"] == 16 * 192 + plan.nonpayload_bytes
    eu = sys.modules["verl.trainer.ppo.eu_derpo"]
    closed = []

    def teacher(first, stop, sums, squares, counts):
        assert first == 8 * len(closed) and stop == first + 8 and not obs._native_finalize_completed
        assert torch.equal(counts, obs._utility_count[first:stop] * 2)
        assert torch.equal(sums, obs._utility_sum[first:stop] * 2)
        assert torch.equal(squares, obs._utility_sum_sq[first:stop] * 2)
        assert len(list(obs.consume_post_backward_rows(ids[first:stop]))) == 8
        assert not obs.route_cache and not obs.current_logprob_cache
        closed.append(stop)
        normalized, _ = eu.normalize_group_utility(sums, counts, groups[first:stop], 1e-6, 2, 5e-7)
        return SimpleNamespace(count=counts, mask=counts > 0), normalized, (counts > 0).sum((1, 2))

    obs.group_teacher = teacher
    teacher_tp_calls = []
    def reduce(tensor, op=None, group=None):
        if group == "tp" and tensor.shape == (8, 26, 64):
            tensor.mul_(2)
            teacher_tp_calls.append(tensor.shape)
        elif group == "tp" and tensor.shape == (128, 26, 64):
            pytest.fail("full teacher was reduced twice")
        elif group == "dp":
            tensor.mul_(4)

    # The input packer above models one SP owner. A matching TP peer is emulated
    # for teacher arithmetic only. MCore scheduling and NCCL are outside this test.
    monkeypatch.setattr(torch.distributed, "all_reduce", reduce)
    monkeypatch.setattr(case.parallel_state, "get_tensor_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(obs, "_gather_variable", lambda values, group: values)
    expert = torch.linspace(-.25, .75, 64)
    for i, sample in enumerate(ids):
        before = [r.weight.grad.clone() for r in obs.routers] if i and i % 8 == 0 else []
        obs.before_main_forward()
        if before:
            assert all(torch.equal(g, r.weight.grad) for g, r in zip(before, obs.routers))
        sample = sample.reshape(1)
        x, valid = inputs[i:i+1], mask[i:i+1]
        hidden = case.hidden[i % 2].bfloat16()
        obs.begin_main_microbatch(x, x.bool(), sample, valid, 2)
        with torch.no_grad():
            case.model(hidden)
        actual = obs.finish_main_microbatch(x, x.bool(), sample, 2)
        obs.record_main_logprobs(sample, actual, torch.zeros(1, 2))
        outputs = case.model(hidden)
        sum((prob * expert).sum() * ((i % 5) - 2) / 128 for prob, _ in outputs).backward()
    originals = [r.weight.grad.detach().float().clone() for r in obs.routers]
    for r, native in zip(obs.routers, originals):
        r.weight.main_grad = native.clone()

    def finalize(token):
        assert token == 11 and closed == list(range(8, 129, 8))
        assert replay.payloads_released and all(torch.equal(n, r.weight.main_grad) for n, r in zip(originals, obs.routers))
        return token + 1

    assert obs.wrap_native_finalize(finalize)(11) == 12
    sums, squares, counts, capture = obs.finish_main_batch()
    assert torch.equal(counts, 2 * obs._utility_count) and len(teacher_tp_calls) == 16 * 3
    assert capture["gradient_hook_count"] == capture["expected_gradient_hook_count"] == 3328
    assert capture["native_finalize_count"] == 1 and capture["route_mismatch_count"] == 0
    expected = [n + a for n, a in zip(originals, replay.accumulators)]
    result = obs.run_router_only_step_e(ids, None, None, None, .2, 0)
    assert result["group_slots_completed"] == 16 and result["max_active_groups"] == 1
    assert result["utility_router_grad_norm"] > 0
    assert result["main_grad_add_count_by_layer"] == result["aux_reduce_count_by_layer"] == [1] * 26
    assert all(torch.equal(r.weight.main_grad, g) for r, g in zip(obs.routers, expected))
    metrics = obs.hidden_store_metrics(capture, result, .1)
    assert metrics["hidden_payload_bytes"] == 192 * 26 * 4 * 2
    assert metrics["hidden_nas_read_bytes"] == metrics["hidden_nas_write_bytes"] == 0
    assert metrics["hidden_rank_max_owner_high_water_bytes"] == plan.payload_bytes
    assert metrics["hidden_node_ram_hidden_bytes_at_seal"] == 0
    obs.validate_before_optimizer_step(0)
    reclaim = Mock()
    monkeypatch.setattr(sys.modules["verl.utils.memory_utils"], "post_step_e_host_reclaim", reclaim)
    obs.reclaim_step_e_payloads()
    assert reclaim.call_args.kwargs["hidden_storage"]["group_resident_hidden_bytes"] == 0
    assert obs._group_replay is obs.group_teacher is None
    assert not replay.accumulators
    obs.validate_before_optimizer_step(0)
    obs.finish_optimizer_step(1)


def test_group_admission_and_incomplete_backward_abort(observer_case):
    case, opt, ids, groups, inputs, mask = observer_case
    obs = case.observer
    with pytest.raises(RuntimeError, match="contiguous groups"):
        obs.start_main_batch(ids, groups.roll(1), inputs.bool(), mask, 2, 0, opt)
    with pytest.raises(RuntimeError, match="Group RAM admission"):
        obs.start_main_batch(ids, groups, inputs.bool(), mask, 2, 0, None)
    assert obs._group_replay is None
    obs.cache_ram_node_bytes = 1
    with pytest.raises(RuntimeError, match="Group RAM admission"):
        obs.start_main_batch(ids, groups, inputs.bool(), mask, 2, 0, opt)
    assert obs._group_replay is None
    obs.cache_ram_node_bytes = 192 * 1024**3
    obs.start_main_batch(ids, groups, inputs.bool(), mask, 2, 0, opt)
    replay = obs._group_replay
    finalize = Mock()
    with pytest.raises(RuntimeError, match="Incomplete backward"):
        obs.wrap_native_finalize(finalize)()
    finalize.assert_not_called()
    assert obs._native_finalize_count == 0 and obs._main_grad_add_count == [0] * 26
    obs.clear()
    assert replay.payloads_released and not replay.accumulators


def test_group_runtime_pressure_fails_before_teacher(observer_case, monkeypatch):
    case, opt, ids, groups, inputs, mask = observer_case
    obs = case.observer
    obs.start_main_batch(ids, groups, inputs.bool(), mask, 2, 0, opt)
    # Isolate the pressure branch after the first group's backward ledger.
    obs._group_forward_count = 8
    obs._main_hook_count = 8 * len(obs.routers)
    obs._main_hook_count_by_layer.fill_(8)
    obs._cache_cursor_by_layer = [obs._group_row_bounds[1]] * len(obs.routers)
    obs._edge_count_by_layer.fill_(obs._group_row_bounds[1] * obs.topk)
    monkeypatch.setattr(obs._group_pressure, "refresh", lambda: -1)
    obs.group_teacher = Mock()
    replay = obs._group_replay
    with pytest.raises(RuntimeError, match="headroom"):
        obs.before_main_forward()
    obs.group_teacher.assert_not_called()
    assert replay.groups_completed == 0 and obs._native_finalize_count == 0
    obs.clear()
    assert replay.payloads_released and obs.group_teacher is None
