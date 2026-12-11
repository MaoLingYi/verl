"""Execute the production Actor group teacher and boundary/cleanup branches on CPU.

No fake normalization, formula replica, model launch, or CUDA collective is used.
The underlying frozen post-backward statistics and normalization are imported by
file, matching the existing CPU actor harness.
"""
from __future__ import annotations

import ast
import copy
import math
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(ROOT / "tests/trainer/ppo"))
from test_eu_derpo_v1_8_execution_on_cpu import eu, v18, v183
sys.path.insert(0, str(ROOT / "tests/utils/debug"))
from test_v183_group_observer_on_cpu import observer_case

ACTOR = ROOT / "verl/workers/actor/megatron_actor.py"


def actor_tree():
    return ast.parse(ACTOR.read_text(encoding="utf-8"))


def execute_nodes(nodes, namespace):
    module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)]
                        + nodes, type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(ACTOR), "exec"), namespace)


def teacher_type(normalize=eu.normalize_group_utility):
    node = next(n for n in actor_tree().body if isinstance(n, ast.ClassDef) and n.name == "_GroupBoundedTeacher")
    namespace = dict(torch=torch, time=time, eu_derpo_v183=v183, normalize_group_utility=normalize)
    execute_nodes([node], namespace)
    return namespace["_GroupBoundedTeacher"]


def fixture(batch=16, all_mask=False):
    torch.manual_seed(18317)
    tokens, layers, topk, experts = 9, 3, 2, 128
    lengths = (torch.arange(batch) % tokens) + 1
    mask = torch.arange(tokens)[None] < lengths[:, None]
    behavior = torch.full((batch, tokens), -5.)
    # Different group distributions make a quantile-of-group-quantiles observable.
    shift = torch.linspace(.1, 3., batch)[:, None] + torch.arange(tokens)[None] * .03
    current = (behavior + shift).masked_fill(~mask, torch.nan)
    advantages = torch.ones(batch, tokens)
    routes = ((torch.arange(tokens)[:, None, None] * 3 + torch.arange(layers)[None, :, None]
               + torch.arange(topk)[None, None, :])[None] + torch.arange(batch)[:, None, None, None]) % experts
    routes = routes.byte()
    sample_ids = 300 + torch.randperm(batch) * 7
    groups = (torch.arange(batch) // 8) * 13 + 901
    data = dict(eu_derpo_sample_ids=sample_ids, eu_derpo_prompt_group=groups,
                rollout_log_probs=behavior, advantages=advantages, response_mask=mask)
    delta = 0. if all_mask else .025
    original, numerator = v183.post_backward_statistics(
        ((routes[i], current[i]) for i in range(batch)), behavior, advantages, mask,
        experts, delta, False, "rollout",
    )
    utility_sum = torch.randn_like(original.count) * 2e-6 * original.count
    utility_sq = utility_sum.square() / original.count.clamp_min(1)
    # Include identical utilities and a below-threshold standard deviation.
    utility_sum[:8, 0, 0] = original.count[:8, 0, 0] * 1e-6
    config = SimpleNamespace(eps_u=1e-6, min_group_size=2, min_std=5e-7)
    original_norm, original_skip = eu.normalize_group_utility(
        utility_sum, original.count, groups, config.eps_u, config.min_group_size, config.min_std,
    )
    class Cache:
        num_experts = experts
        def __init__(self):
            self.routes = {int(s): routes[i] for i, s in enumerate(sample_ids)}
            self.logprobs = {int(s): current[i] for i, s in enumerate(sample_ids)}
            self.consumed = []
            self.main_grad = torch.randn(128, 32)
            self.parameter = torch.nn.Parameter(torch.randn(128, 32))
            self.parameter.main_grad = self.main_grad
        def consume_post_backward_rows(self, ids):
            for sid in ids.tolist():
                self.consumed.append(sid)
                yield self.routes.pop(sid), self.logprobs.pop(sid)
    return SimpleNamespace(batch=batch, data=data, config=config, delta=delta, cache=Cache(),
                           stats=original, numerator=numerator, utility_sum=utility_sum,
                           utility_sq=utility_sq, normalized=original_norm, skipped=original_skip)


def make_teacher(f, normalize=eu.normalize_group_utility):
    return teacher_type(normalize)(f.cache, f.data, f.config, f.delta, False, "rollout")


def close_group(teacher, f, first, stop):
    span = slice(first, stop)
    return teacher(first, stop, f.utility_sum[span], f.utility_sq[span], f.stats.count[span])


@pytest.mark.parametrize("batch", [16, 128])
def test_production_group_teacher_reassembles_exact_full_step(batch):
    f = fixture(batch)
    normalized_calls = []
    def traced_normalize(*args, **kwargs):
        normalized_calls.append(args[2].clone())
        return eu.normalize_group_utility(*args, **kwargs)
    teacher = make_teacher(f, traced_normalize)
    before_native = f.cache.main_grad.clone()
    before_parameter = f.cache.parameter.detach().clone()
    before_version = f.cache.parameter._version
    before_utility = f.utility_sum.clone()
    for first in range(0, batch, 8):
        stats, norm, active = close_group(teacher, f, first, first + 8)
        assert torch.equal(norm, f.normalized[first:first + 8])
        assert torch.equal(active, f.stats.active[first:first + 8].sum((1, 2)).float())
        assert torch.equal(stats.count, f.stats.count[first:first + 8])
        assert torch.equal(f.cache.main_grad, before_native)
        assert f.cache.parameter.grad is None
    stats, numerator, normalized, skipped, active = teacher.finish()
    for field in ("count", "rho", "divergence", "mask", "advantage", "directional_outward", "log_arithmetic_ratio"):
        assert torch.equal(getattr(stats, field), getattr(f.stats, field)), field
    assert torch.equal(numerator, f.numerator)
    assert torch.equal(normalized, f.normalized)
    assert torch.equal(skipped, f.skipped)
    assert torch.equal(active, f.stats.active.sum((1, 2)).float())
    assert len(normalized_calls) == batch // 8 and all(len(ids) == 8 for ids in normalized_calls)
    assert f.cache.consumed == f.data["eu_derpo_sample_ids"].tolist()
    assert not f.cache.routes and not f.cache.logprobs
    assert torch.equal(f.utility_sum, before_utility)
    assert torch.equal(f.cache.parameter, before_parameter) and f.cache.parameter._version == before_version
    # Execute the actual actor's two reuse branches. Neither repeats normalization/pop.
    tree = actor_tree()
    selection = next(n for n in ast.walk(tree) if isinstance(n, ast.If)
                     and ast.unparse(n.test) == "group_teacher is not None"
                     and any(isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute)
                             and c.func.attr == "finish" for stmt in n.body for c in ast.walk(stmt)))
    normalization = next(n for n in ast.walk(tree) if isinstance(n, ast.If)
                         and ast.unparse(n.test) == "group_teacher is None"
                         and any(isinstance(c, ast.Call) and isinstance(c.func, ast.Name)
                                 and c.func.id == "normalize_group_utility" for stmt in n.body for c in ast.walk(stmt)))
    namespace = dict(group_teacher=teacher, normalize_group_utility=lambda *args: pytest.fail("duplicate normalization"))
    execute_nodes([selection, normalization], namespace)
    assert namespace["objective"].equal(f.numerator)
    assert f.cache.consumed == f.data["eu_derpo_sample_ids"].tolist()


def test_full_step_mctr_and_population_diagnostics_not_group_averages():
    f = fixture(128)
    teacher = make_teacher(f)
    group_quantiles = []
    for first in range(0, 128, 8):
        stats, _, _ = close_group(teacher, f, first, first + 8)
        group_quantiles.append(eu.exact_p95(stats.divergence[stats.directional_outward]))
    stats, _, normalized, skipped, _ = teacher.finish()
    # Execute the production global P95 wrapper with one CPU owner; distributed gathering
    # itself is outside this CPU test. The population handed to it is the actual full table.
    namespace = dict(torch=torch, distributed_exact_p95=eu.distributed_exact_p95,
                     get_device_id=lambda: torch.device("cpu"),
                     mpu=SimpleNamespace(get_pipeline_model_parallel_world_size=lambda: 1,
                         get_tensor_model_parallel_rank=lambda: 0, get_data_parallel_group=lambda: None,
                         get_tensor_model_parallel_world_size=lambda: 1))
    node = next(n for n in actor_tree().body if isinstance(n, ast.FunctionDef) and n.name == "_global_mctr_outward_p95")
    execute_nodes([node], namespace)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(torch.distributed, "all_reduce", lambda *args, **kwargs: None)
        got, count = namespace["_global_mctr_outward_p95"](stats.divergence[stats.directional_outward])
    expected = eu.exact_p95(f.stats.divergence[f.stats.directional_outward])
    assert got == expected and count == int(f.stats.directional_outward.sum())
    assert not math.isclose(got, sum(group_quantiles) / len(group_quantiles), rel_tol=1e-3)
    assert torch.equal(skipped[f.stats.active], f.skipped[f.stats.active])
    assert torch.equal(normalized[f.stats.active], f.normalized[f.stats.active])
    # All group work leaves the controller frozen; update exactly once after the step.
    controller = eu.P95MCTRController(.012, .0027, .012, .018)
    assert controller.controller_step == 0 and controller.delta_current == .012
    controller.update(got, count)
    assert controller.controller_step == 1


def test_masked_active_responses_still_participate_in_normalization():
    f = fixture(16, all_mask=True)
    teacher = make_teacher(f)
    for first in (0, 8):
        stats, normalized, _ = close_group(teacher, f, first, first + 8)
        assert not stats.mask.any()
        assert normalized.abs().sum() > 0
    assert torch.equal(teacher.finish()[2], f.normalized)


@pytest.mark.parametrize("first,stop", [(8, 16), (0, 4), (0, 9), (0, 17)])
def test_incomplete_or_out_of_order_group_fails_before_destructive_pop(first, stop):
    f = fixture()
    teacher = make_teacher(f)
    with pytest.raises(RuntimeError, match="group teacher"):
        close_group(teacher, f, first, stop)
    assert not f.cache.consumed
    with pytest.raises(RuntimeError, match="complete optimizer minibatch"):
        teacher.finish()


def test_tp_reduced_count_mismatch_cannot_produce_partial_update():
    f = fixture()
    teacher = make_teacher(f)
    before = f.cache.main_grad.clone()
    with pytest.raises(RuntimeError, match="edge counts differ"):
        teacher(0, 8, f.utility_sum[:8], f.utility_sq[:8], f.stats.count[:8] * 2)
    assert torch.equal(before, f.cache.main_grad)
    assert teacher.cursor == 0
    with pytest.raises(RuntimeError, match="complete optimizer minibatch"):
        teacher.finish()


@pytest.mark.parametrize("mode,forward_only,expected", [
    ("group_bounded", False, ["close", "next"]),
    ("group_bounded", True, ["next"]),
    ("legacy", False, ["next"]),
    ("streaming_diagnostic", False, ["next"]),
])
def test_actual_forward_entry_closes_before_advancing_batch(mode, forward_only, expected):
    events = []
    node = copy.deepcopy(next(n for n in ast.walk(actor_tree()) if isinstance(n, ast.FunctionDef) and n.name == "forward_step"))
    endpoint = next(i for i, n in enumerate(node.body) if isinstance(n, ast.Assign)
                    and any(isinstance(c, ast.Call) and isinstance(c.func, ast.Name) and c.func.id == "next" for c in ast.walk(n)))
    start = next(i for i, n in enumerate(node.body) if isinstance(n, ast.Assign)
                 and any(isinstance(t, ast.Name) and t.id == "eu_derpo_observer" for t in n.targets))
    node.body = node.body[start:endpoint + 1]
    observer = SimpleNamespace(mode="main", utility_execution_mode=mode, before_main_forward=lambda: events.append("close"))
    namespace = dict(self=SimpleNamespace(eu_derpo_observer=observer), forward_only=forward_only)
    execute_nodes([node], namespace)
    def batches():
        events.append("next")
        yield {"sample_id": 999}
    namespace["forward_step"](iter(batches()), None)
    assert events == expected


def test_actor_finally_restores_finalize_and_drops_teacher_closure_on_failure():
    update = next(n for n in ast.walk(actor_tree()) if isinstance(n, ast.FunctionDef) and n.name == "update_policy")
    final = next(n.finalbody for n in ast.walk(update) if isinstance(n, ast.Try)
                 and any(isinstance(s, ast.Assign) and any(isinstance(t, ast.Attribute)
                         and t.attr == "finalize_model_grads_func" for t in s.targets) for s in n.finalbody))
    marker = object()
    original = object()
    actor = SimpleNamespace(tf_config=SimpleNamespace(finalize_model_grads_func=marker),
                            eu_derpo_observer=SimpleNamespace(group_teacher=marker))
    namespace = dict(self=actor, original_finalize=original, group_teacher=marker)
    body = ast.Try(body=[ast.Raise(exc=ast.Call(func=ast.Name(id="RuntimeError", ctx=ast.Load()), args=[], keywords=[]), cause=None)],
                   handlers=[], orelse=[], finalbody=copy.deepcopy(final))
    with pytest.raises(RuntimeError):
        execute_nodes([body], namespace)
    assert actor.tf_config.finalize_model_grads_func is original
    assert actor.eu_derpo_observer.group_teacher is None and namespace["group_teacher"] is None


def test_production_actor_teacher_with_observer_capture_replay_and_merge(observer_case):
    """The real Actor callback consumes real observer F/R data for all 128 MBs.

    The existing fixture uses a differentiable 26-router normalized-sigmoid toy model and CPU owner;
    it does not claim MCore scheduling, CUDA/TE, or real TP/DP communication.
    """
    case, opt, ids, groups, inputs, mask = observer_case
    obs = case.observer
    obs.start_main_batch(ids, groups, inputs.bool(), mask, 2, 0, opt)
    behavior = torch.full((128, 2), -5.)
    advantages = torch.ones_like(behavior)
    data = dict(eu_derpo_sample_ids=ids, eu_derpo_prompt_group=groups,
                rollout_log_probs=behavior, advantages=advantages, response_mask=mask)
    config = SimpleNamespace(eps_u=1e-6, min_group_size=2, min_std=5e-7)
    teacher = teacher_type()(obs, data, config, .012, False, "rollout")
    obs.group_teacher = teacher
    expert = torch.linspace(-.25, .75, 64)
    route_reference, logp_reference = [], []
    for i, sample in enumerate(ids):
        native_before = [r.weight.grad.clone() for r in obs.routers] if i and i % 8 == 0 else []
        obs.before_main_forward()
        if native_before:
            assert all(torch.equal(before, router.weight.grad) for before, router in zip(native_before, obs.routers))
        sample = sample.reshape(1)
        x, valid = inputs[i:i+1], mask[i:i+1]
        hidden = case.hidden[i % 2].bfloat16()
        obs.begin_main_microbatch(x, x.bool(), sample, valid, 2)
        with torch.no_grad():
            case.model(hidden)
        actual = obs.finish_main_microbatch(x, x.bool(), sample, 2)
        current = torch.full((1, 2), -5. + .1 * (i % 5))
        obs.record_main_logprobs(sample, actual, current)
        route_reference.append(actual[0].clone())
        logp_reference.append(current[0].clone())
        outputs = case.model(hidden)
        sum((prob * expert).sum() * ((i % 5) - 2) / 128 for prob, _ in outputs).backward()
    native = [r.weight.grad.detach().float().clone() for r in obs.routers]
    for router, value in zip(obs.routers, native):
        router.weight.main_grad = value.clone()
    finalize_calls = []
    def finalize():
        finalize_calls.append(teacher.cursor)
        assert teacher.cursor == 128
        assert all(torch.equal(value, router.weight.main_grad) for value, router in zip(native, obs.routers))
    obs.wrap_native_finalize(finalize)()
    sums, squares, counts, metrics = obs.finish_main_batch()
    stats, numerator, normalized, skipped, active = teacher.finish()
    expected, expected_numerator = v183.post_backward_statistics(
        zip(route_reference, logp_reference), behavior, advantages, mask, 64, .012, False, "rollout",
    )
    for field in ("count", "rho", "divergence", "mask", "advantage", "directional_outward", "log_arithmetic_ratio"):
        assert torch.equal(getattr(stats, field), getattr(expected, field)), field
    expected_norm, expected_skip = eu.normalize_group_utility(sums, counts, groups, 1e-6, 2, 5e-7)
    assert torch.equal(numerator, expected_numerator)
    assert torch.equal(normalized, expected_norm) and torch.equal(skipped, expected_skip)
    assert torch.equal(stats.count, counts)
    assert not obs.route_cache and not obs.current_logprob_cache
    assert finalize_calls == [128] and obs._native_finalize_count == 1
    auxiliary = [value.clone() for value in obs._group_replay.accumulators]
    assert sum(float(value.square().sum()) for value in auxiliary) > 0
    result = obs.run_router_only_step_e(ids, stats, normalized, active, .2, 0)
    assert result["main_grad_add_count_by_layer"] == [1] * 26
    assert result["aux_reduce_count_by_layer"] == [1] * 26
    assert all(torch.equal(router.weight.main_grad, main + aux)
               for router, main, aux in zip(obs.routers, native, auxiliary))
    assert eu.exact_p95(stats.divergence[stats.directional_outward]) == eu.exact_p95(
        expected.divergence[expected.directional_outward])
