"""Global valid-response-token mean on the V1.8.2 expert-cluster objective."""
import math

import torch

from verl.trainer.ppo.eu_derpo_v18 import TokenAwareStatistics, cluster_statistics

from verl.trainer.ppo.eu_derpo_v182 import structural_coefficients


def coefficient_accumulator():
    totals = torch.zeros(8, dtype=torch.float64)
    totals[-1] = -torch.inf
    return totals


def coefficient_metrics(replicas):
    totals = replicas[:, :7].sum(0).tolist()
    valid, hit, kept_hit, memberships, removed, pre, post = totals
    log_raw = torch.logsumexp(replicas[:, 7], 0).item()
    return {
        "cap_hit_valid_token_fraction": hit / max(1, valid),
        "cap_effective_valid_token_fraction": kept_hit / max(1, valid),
        "cap_removed_abs_coefficient_fraction": max(0., -math.expm1(math.log(post) - log_raw)) if post else 0.,
        "mask_removed_membership_fraction": removed / max(1, memberships),
        "mask_removed_abs_capped_coefficient_fraction": max(0., 1 - post / pre) if pre else 0.,
    }


def _numerator_weights(stats, routes, response_mask):
    lengths = response_mask.bool().sum(dim=1, keepdim=True)
    return structural_coefficients(stats, routes, response_mask) * lengths


@torch.no_grad()
def schedule_coefficients(stats, routes, response_mask, global_tokens, microbatches, dense_dp):
    if global_tokens <= 0:
        raise ValueError("V1.8.3 requires a nonempty accepted token population")
    weights = _numerator_weights(stats, routes, response_mask)
    gamma = weights * stats.token_weight * (microbatches * dense_dp / global_tokens)
    if not torch.isfinite(gamma).all():
        raise FloatingPointError("V1.8.3 non-finite schedule coefficient")
    return gamma


@torch.no_grad()
def objective_numerator(stats, routes, response_mask):
    weights = _numerator_weights(stats, routes, response_mask)
    return _weighted_numerator(weights, stats.token_surrogate, response_mask)


def _weighted_numerator(weights, surrogate, response_mask):
    numerator = (weights * surrogate.masked_fill(~response_mask.bool(), 0)).sum(dtype=torch.float64)
    if not torch.isfinite(numerator):
        raise FloatingPointError("V1.8.3 non-finite objective numerator")
    return numerator

@torch.no_grad()
def post_backward_statistics(rows, behavior, advantages, response_mask, num_experts, delta, diagnostics_only, anchor, importance_cap=5.0, coefficient_totals=None):
    """Consume CPU actual-F rows in minibatch order; a response contains every member of each cluster."""
    batch = len(response_mask)
    fields = ("count", "rho", "divergence", "mask", "advantage", "directional_outward", "log_arithmetic_ratio")
    compact = {}
    numerator = torch.zeros((), dtype=torch.float64)
    seen = 0
    for row, (routes, current) in enumerate(rows):
        span = slice(row, row + 1)
        routes = routes.unsqueeze(0)
        mask = response_mask[span].cpu()
        stats = cluster_statistics(current.unsqueeze(0), behavior[span].cpu(), advantages[span].cpu(),
                                   mask, routes, num_experts, delta, diagnostics_only, optimization_anchor=anchor,
                                   importance_cap=importance_cap)
        weights = _numerator_weights(stats, routes, mask)
        numerator += _weighted_numerator(weights, stats.token_surrogate, mask)
        if coefficient_totals is not None:
            valid = mask.bool()
            log_ratio = (current.unsqueeze(0).to(stats.token_weight.dtype) - behavior[span].cpu().to(stats.token_weight.dtype))[valid]
            log_r = log_ratio.double()
            kept = weights[valid].abs().double()
            capped = stats.token_weight[valid].double()
            hit = log_ratio > math.log(importance_cap)
            pre = stats.advantage.abs().double().item()
            removed = stats.count.masked_fill(stats.mask, 0).sum()
            coefficient_totals[:7] += torch.stack((
                valid.sum(), hit.sum(), (hit & (kept > 0)).sum(), stats.count.sum(), removed,
                (pre * capped).sum(), (kept * capped).sum(),
            )).double()
            coefficient_totals[7] = torch.logaddexp(coefficient_totals[7], torch.logsumexp(kept.log() + log_r, 0))
        for name in fields:
            value = getattr(stats, name)
            if row == 0:
                compact[name] = value.new_empty((batch, *value.shape[1:]))
            compact[name][span].copy_(value)
        seen += 1
    if seen != batch or not seen:
        raise ValueError("V1.8.3 actual-F cache rows differ from response batch")
    return TokenAwareStatistics(**compact), numerator
