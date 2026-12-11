"""Calibration at production math boundaries; no model, CUDA or trainer startup."""
import csv
import math
from pathlib import Path
import pytest
import torch

from .test_eu_derpo_v1_8_execution_on_cpu import actor_loss, eu, v18, v183


@pytest.mark.parametrize("cap", [2., 3., 5., 10.])
def test_capped_loss_numerator_and_mass(cap):
    ratio = torch.tensor([.5, cap, cap * 2], dtype=torch.float64)
    x = ratio.log().requires_grad_()
    value = v18.capped_surrogate(x, cap)
    grad, = torch.autograd.grad(value.sum(), x)
    torch.testing.assert_close(grad, ratio.clamp(max=cap))
    torch.testing.assert_close(value, torch.tensor([.5, cap, cap*(1+math.log(2))],dtype=x.dtype))
    z = torch.full((1,3), -6., dtype=x.dtype, requires_grad=True)
    behavior = z.detach() - x.detach()[None,:]
    mask = torch.ones_like(z, dtype=torch.bool)
    advantage = -torch.ones_like(z)
    routes = torch.zeros(1,3,1,1,dtype=torch.long)
    stats = actor_loss(z,behavior,advantage,mask,routes,.008,"1.8.3",counts=(3,1,1),
                       return_stats=True,importance_cap=cap)
    torch.testing.assert_close(stats.token_weight, ratio.clamp(max=cap)[None,:])
    totals = v183.coefficient_accumulator()
    _, numerator = v183.post_backward_statistics([(routes[0],z.detach()[0])],behavior,advantage,mask,
                                                  3,.008,False,"rollout",cap,totals)
    assert numerator.item() == pytest.approx(-value.sum().item())
    metrics = v183.coefficient_metrics(totals[None,:])
    assert 1/3 <= metrics["cap_hit_valid_token_fraction"] <= 2/3
    assert metrics["cap_effective_valid_token_fraction"] == metrics["cap_hit_valid_token_fraction"]
    assert metrics["cap_removed_abs_coefficient_fraction"] == pytest.approx(1-grad.sum().item()/ratio.sum().item())
    assert metrics["mask_removed_abs_capped_coefficient_fraction"] == 0


@pytest.mark.parametrize("delta", [.008,.010,.012,.015,.018])
def test_fixed_and_adaptive_state(delta):
    fixed = eu.P95MCTRController(delta,.0027,.008,.012,mode="fixed")
    step = fixed.update(.0102, 7)
    assert step["mctr/delta_next"] == delta and step["mctr/q_outward_p95_raw"] == .0102
    state = fixed.state_dict()
    restored = eu.P95MCTRController(delta,.0027,.008,.012,mode="fixed")
    restored.load_state_dict(state)
    assert restored.state_dict() == state
    adaptive = eu.P95MCTRController(.008,.0027,.008,.012)
    with pytest.raises(ValueError):
        adaptive.load_state_dict(state)
    assert adaptive.update(.02,4)["mctr/delta_next"] == pytest.approx(.008+.0027*(.012-.008))


def test_teacher_counterfactual_shares_occurrence_weighted_statistics():
    count = torch.ones(2,1,4)
    count[1,0,0] = 0
    count[0] *= 2
    means = torch.tensor([[[4.,1.,-2e-7,-1e-6]],[[0.,1.,2e-7,1e-6]]])
    keep = count > 0
    keep[0,0,3] = False
    totals = {}
    y, skip = eu.normalize_group_utility(means*count,count,torch.zeros(2),1e-7,2,1e-7,totals,keep)
    old, old_skip = eu.normalize_group_utility(means*count,count,torch.zeros(2),1e-6,2,5e-7)
    active = count > 0
    metrics = eu.teacher_diagnostic_metrics(totals)
    assert metrics["small_active_entry_fraction"] == pytest.approx(1/7)
    assert metrics["low_std_active_entry_fraction"] == pytest.approx(2/7)
    assert metrics["zero_variance_active_entry_fraction"] == pytest.approx(3/7)
    assert metrics["direct_active_entry_fraction"] == pytest.approx(3/7)
    for label, scores, skips in [("actual",y,skip),("old",old,old_skip)]:
        assert metrics[label+"_skip_fraction"] == pytest.approx(skips[active].float().mean().item())
        assert metrics[label+"_normalized_std"] == pytest.approx(scores[active].std(unbiased=False).item())
        assert metrics[label+"_nonzero_mean_abs"] == pytest.approx(scores[scores!=0].abs().mean().item())
    assert y[1,0,2] == pytest.approx(2/3) and old[1,0,2] == 0


def test_historical_370_outward_quantiles_in_calibrated_controller():
    workspace = Path(__file__).resolve().parents[6]
    archive = workspace / "tmp/moonlight_audit_20261210/training_all_scalars.csv"
    if not archive.is_file():
        pytest.skip("archived Moonlight scalar evidence is not in this checkout")
    controller = eu.P95MCTRController(.008, .0027, .008, .012)
    with archive.open(encoding="utf-8-sig", newline="") as source:
        rows = [r for r in csv.DictReader(source) if r["model"] == "Moonlight" and r["method"] == "EU-DERPO"]
    assert [int(r["step"]) for r in rows] == list(range(1, 371))
    for row in rows:
        controller.update(float(row["actor/eu_derpo/mctr/q_outward_p95_raw"]),
                          int(float(row["actor/eu_derpo/mctr/outward_candidate_count"])))
    assert controller.delta_current == pytest.approx(.009047072517983182, abs=1e-12)
