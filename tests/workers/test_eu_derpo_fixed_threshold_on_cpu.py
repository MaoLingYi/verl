"""Fixed-delta V1.8.3. Run the production controller, Actor math, group teacher and CPU replay."""
import ast
import math
from types import SimpleNamespace as NS

import pytest
import torch

from test_eu_derpo_group_teacher_on_cpu import actor_tree, execute_nodes, teacher_type, eu, v18, v183
from test_eu_derpo_v1_8_execution_on_cpu import actor_loss
from test_eu_group_replay import Router, modules


def actor_controller(mode):
    # Exercise the actual Actor constructor binding; ignoring mctr.mode must fail this suite.
    actor = NS()
    call = next(node for node in ast.walk(actor_tree()) if isinstance(node, ast.Assign)
                and isinstance(node.value, ast.Call) and ast.unparse(node.value.func) == "P95MCTRController")
    execute_nodes([call], dict(self=actor, P95MCTRController=eu.P95MCTRController,
                               dppo=NS(delta_e=.012), mctr=NS(mode=mode, beta=.0027, delta_min=.012, delta_max=.018)))
    return actor.mctr_controller


def test_successive_steps_preserve_threshold_and_real_p95():
    fixed = actor_controller("fixed")
    adaptive = eu.P95MCTRController(.012, .0027, .012, .018)
    expected = .012
    for step, (q, count) in enumerate([(.005, 2), (.012, 1), (.015, 8), (.018, 3), (.025, 1),
                                        (None, 0), (float("nan"), 4), (float("inf"), 1)], 1):
        valid = count > 0 and q is not None and math.isfinite(q)
        f = fixed.update(q, count)
        a = adaptive.update(q, count)
        if valid:
            clipped = min(.018, max(.012, q))
            expected = max(.012, min(.018, (1 - .0027) * expected + .0027 * clipped))
        assert adaptive.delta_current == a["mctr/delta_next"] == expected
        assert fixed.controller_step == adaptive.controller_step == step
        assert f["mctr/delta_current"] == f["mctr/delta_next"] == fixed.delta_current == .012
        assert f["mctr/delta_change"] == f["mctr/adaptive_enabled"] == 0
        assert f["mctr/bound_hit_min"] == f["mctr/bound_hit_max"] == 0
        assert f["mctr/outward_candidate_count"] == count
        assert f["mctr/fallback_invalid_q"] == float(not valid)
        assert f["mctr/q_outward_p95_clipped"] == (clipped if valid else .012)
        raw = f["mctr/q_outward_p95_raw"]
        assert (math.isnan(raw) if q is None or math.isnan(q) else raw == q)


def test_next_step_masks_diverge_only_after_adaptive_threshold_moves():
    adaptive, fixed = actor_controller("adaptive"), actor_controller("fixed")
    b = torch.tensor([[.05]], dtype=torch.float64).log()
    z = torch.tensor([[.06201]], dtype=torch.float64).log()
    routes = torch.zeros(1, 1, 1, 1, dtype=torch.long)
    def keep(controller):
        return v18.cluster_statistics(z, b, torch.ones_like(z), torch.ones_like(z).bool(),
                                      routes, 1, controller.delta_current).mask.item()
    assert not keep(adaptive) and not keep(fixed)
    for controller in (adaptive, fixed):
        controller.update(.025, 16)
    assert keep(adaptive) and not keep(fixed)


def test_controller_resume_compatibility():
    fixed, adaptive = actor_controller("fixed"), actor_controller("adaptive")
    fixed.update(.025, 3)
    resumed = actor_controller("fixed")
    resumed.load_state_dict(fixed.state_dict())
    assert resumed.state_dict() == fixed.state_dict()
    assert resumed.update(.017, 2)["mctr/delta_next"] == .012 and resumed.controller_step == 2
    adaptive.update(.018, 7)
    old = adaptive.state_dict()
    old.pop("mctr_mode")
    legacy_restore = actor_controller("adaptive")
    legacy_restore.load_state_dict(old)
    assert legacy_restore.state_dict() == adaptive.state_dict()
    for controller, state in ((fixed, old), (fixed, adaptive.state_dict()), (adaptive, fixed.state_dict()),
                              (fixed, dict(fixed.state_dict(), mctr_delta_current=.01201))):
        before = controller.state_dict()
        with pytest.raises(ValueError):
            controller.load_state_dict(state)
        assert controller.state_dict() == before


def test_directional_boundary_cap_and_empty_cluster():
    delta = actor_controller("fixed").delta_current
    # In float64 exp(log(0.01208)) - exp(log(0.00008)) rounds exactly to the test threshold.
    behavior = torch.tensor([.00008] * 3 + [.04, .04, .04, .001, .001, .001], dtype=torch.float64)
    prob = torch.tensor([.011, .01208, .013, .02, .02, .06, .0049, .005, .0051], dtype=torch.float64)
    b, z = behavior.log()[:, None], prob.log()[:, None]
    adv = torch.tensor([1, 1, 1, -1, 1, 0, 1, 1, 1])[:, None]
    valid = torch.ones_like(adv, dtype=torch.bool)
    routes = torch.zeros(len(adv), 1, 1, 1, dtype=torch.long)
    stats = v18.cluster_statistics(z, b, adv, valid, routes, 2, delta)
    assert stats.divergence[1, 0, 0].item() == delta
    assert stats.mask[:, 0, 0].tolist() == [True, True, False, False, True, True, True, True, True]
    assert not stats.active[:, 0, 1].any() and not stats.mask[:, 0, 1].any()
    torch.testing.assert_close(stats.token_weight[-3:, 0], z.new_tensor([4.9, 5., 5.]))
    # A single large raw ratio flips the cluster outward; capping before the mean would flip it inward.
    b = torch.full((1, 8), .002, dtype=torch.float64).log()
    z = b + torch.tensor([[100.] + [.01] * 7], dtype=b.dtype).log()
    stats = v18.cluster_statistics(z, b, torch.ones_like(z), torch.ones_like(z).bool(),
                                   torch.zeros(1, 8, 1, 1, dtype=torch.long), 1, delta)
    assert stats.directional_outward.item() and not stats.mask.item()


def test_same_threshold_native_and_group_bounded_auxiliary_gradients(modules, monkeypatch):
    replay_module, observer_module = modules
    # A single CPU owner. Production reduce/merge ordering is covered by the observer lifecycle suite.
    monkeypatch.setattr(observer_module, "_reduce_router_auxiliary_grad", lambda grad: None)
    teacher = teacher_type()
    ids = torch.arange(128)
    valid = torch.ones(128, 2, dtype=torch.bool)
    valid[::2, 1] = False
    gen = torch.Generator().manual_seed(183)
    hidden = torch.randn(128, 2, 8, generator=gen).bfloat16()
    weights = torch.randn(3, 8, generator=gen).bfloat16()
    groups = ids // 8
    advantages = torch.where(ids % 2 == 0, 1., -1.)[:, None].expand_as(valid)

    def step(mode):
        delta = actor_controller(mode).delta_current
        router = Router(weights.clone())
        logits = router._verl_eu_derpo_original_gating(hidden)
        support = logits.topk(2).indices
        alpha = logits.gather(-1, support).float().softmax(-1)
        z = (alpha * torch.tensor([.08, .16, .24])[support]).sum(-1).log()
        b = z.detach() - torch.where(ids % 4 == 0, .4, .005)[:, None]
        routes = support.unsqueeze(2).byte()
        stats = v18.cluster_statistics(z, b, advantages, valid, routes, 3, delta)
        assert stats.mask.any() and (stats.active & ~stats.mask).any()
        # Four equally sized dense-DP shards; local MB1 scheduling divides by 128.
        total = int(valid.sum()) * 4
        coeff = v183.schedule_coefficients(stats, routes, valid, total, 128, 4)
        loss, _ = actor_loss(z, b, advantages, valid, routes, delta, "1.8.3", counts=(total, 128, 4))
        sensitivity, native = torch.autograd.grad(loss / 128, (alpha, router.weight))
        utility = eu.centered_routing_utility(alpha, -sensitivity).unsqueeze(2)
        sums, count = eu.aggregate_edge_utility(utility, routes, valid, 3)
        data = dict(eu_derpo_sample_ids=ids, eu_derpo_prompt_group=groups, rollout_log_probs=b,
                    advantages=advantages, response_mask=valid)
        cache = NS(num_experts=3, consume_post_backward_rows=lambda rows: ((routes[i], z.detach()[i]) for i in rows))
        build = teacher(cache, data, NS(eps_u=1e-6, min_group_size=2, min_std=5e-7), delta, False, "rollout")
        plan = replay_module.GroupReplayPlan.build(valid.reshape(16, -1).sum(1), 1, 8, 2, 1, True)
        replay = replay_module.GroupRouterReplay(plan, [router], .2, 128)
        cursor = 0
        for first in range(0, 128, 8):
            span = slice(first, first + 8)
            group_valid = valid[span]
            end = cursor + int(group_valid.sum())
            group_stats, norm, active = build(first, first + 8, sums[span], None, count[span])
            assert torch.equal(group_stats.mask, stats.mask[span])
            replay.capture(0, cursor, end, hidden[span][group_valid], support[span][group_valid])
            replay.close_group(group_stats, norm, active, group_valid.nonzero()[:, 0])
            cursor = end
        compact, numerator, norm, _, active = build.finish()
        assert torch.equal(compact.count, stats.count) and torch.equal(active, stats.active.sum((1, 2)))
        aux = replay.accumulators[0]
        assert native.norm() > 0 and aux.norm() > 0 and replay.objective() != 0
        router.weight.main_grad = native.float().clone()
        merge = NS(_aux_reduce_count=[0], _main_grad_add_count=[0])
        observer_module.EUDERPOObserver._merge_router_gradient(merge, 0, router.weight, aux)
        assert merge._aux_reduce_count == merge._main_grad_add_count == [1]
        return (compact.divergence, compact.rho, compact.mask, coeff, loss, numerator / total, native, norm,
                replay.objective(), .2 * replay.objective(), aux, router.weight.main_grad)

    for adaptive, fixed in zip(step("adaptive"), step("fixed")):
        torch.testing.assert_close(adaptive, fixed, rtol=0, atol=0)
