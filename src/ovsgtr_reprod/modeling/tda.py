from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence, Set

import torch
import torch.nn.functional as F


def as_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y"}
    return bool(value)


@dataclass
class TDAOptions:
    enabled: bool = False
    preset: str = "off"

    obj_enabled: bool = False
    obj_pos_alpha: float = 0.0
    obj_pos_beta: float = 5.0
    obj_pos_shot_capacity: int = 5
    obj_neg_alpha: float = 0.001
    obj_neg_beta: float = 5.0
    obj_neg_shot_capacity: int = 3
    obj_neg_entropy_lower: float = 0.5
    obj_neg_entropy_upper: float = 0.9
    obj_neg_mask_lower: float = 0.03
    obj_neg_mask_upper: float = 1.0
    obj_score_threshold: float = 0.3

    rln_enabled: bool = False
    rln_pos_alpha: float = 0.01
    rln_pos_beta: float = 3.0
    rln_pos_shot_capacity: int = 5
    rln_neg_alpha: float = 0.005
    rln_neg_beta: float = 3.0
    rln_neg_shot_capacity: int = 3
    rln_neg_entropy_lower: float = 0.2
    rln_neg_entropy_upper: float = 0.35
    rln_neg_mask_lower: float = 0.03
    rln_neg_mask_upper: float = 1.0
    rln_score_threshold: float = 0.1
    rln_conf_weight: bool = True
    rln_conf_gamma: float = 1.0
    rln_conf_weight_pos: bool = False
    rln_conf_weight_neg: bool = True
    rln_neg_clamp: bool = True
    rln_neg_clamp_value: float = 0.25

    tde_adaptive_enabled: bool = False
    tde_counterfactual_type: str = "mean"
    tde_lambda_max: float = 0.05
    tde_delta_clamp: float = 0.08
    tde_entropy_low: float = 0.45
    tde_entropy_high: float = 0.85
    tde_margin_low: float = 0.01
    tde_margin_high: float = 0.08
    tde_sensitivity_low: float = 0.03
    tde_sensitivity_high: float = 0.25
    tde_disagree_bonus: float = 0.25
    tde_predicate_mask: str = "head_safe"

    @classmethod
    def from_cfg(cls, cfg) -> "TDAOptions":
        eval_cfg = cfg.eval if hasattr(cfg, "eval") else cfg
        preset = str(getattr(eval_cfg, "tda_preset", "off"))
        enabled = as_bool(getattr(eval_cfg, "tda_enabled", False)) or preset == "h5_tde_mean_conservative"
        options = cls(enabled=enabled, preset=preset)
        if preset == "h5_tde_mean_conservative":
            options.obj_enabled = True
            options.rln_enabled = True
            options.tde_adaptive_enabled = True

        mapping = {
            "tda_obj_enabled": "obj_enabled",
            "tda_obj_pos_alpha": "obj_pos_alpha",
            "tda_obj_pos_beta": "obj_pos_beta",
            "tda_obj_pos_shot_capacity": "obj_pos_shot_capacity",
            "tda_obj_neg_alpha": "obj_neg_alpha",
            "tda_obj_neg_beta": "obj_neg_beta",
            "tda_obj_neg_shot_capacity": "obj_neg_shot_capacity",
            "tda_obj_neg_entropy_lower": "obj_neg_entropy_lower",
            "tda_obj_neg_entropy_upper": "obj_neg_entropy_upper",
            "tda_obj_neg_mask_lower": "obj_neg_mask_lower",
            "tda_obj_neg_mask_upper": "obj_neg_mask_upper",
            "tda_obj_score_threshold": "obj_score_threshold",
            "tda_rln_enabled": "rln_enabled",
            "tda_rln_pos_alpha": "rln_pos_alpha",
            "tda_rln_pos_beta": "rln_pos_beta",
            "tda_rln_pos_shot_capacity": "rln_pos_shot_capacity",
            "tda_rln_neg_alpha": "rln_neg_alpha",
            "tda_rln_neg_beta": "rln_neg_beta",
            "tda_rln_neg_shot_capacity": "rln_neg_shot_capacity",
            "tda_rln_neg_entropy_lower": "rln_neg_entropy_lower",
            "tda_rln_neg_entropy_upper": "rln_neg_entropy_upper",
            "tda_rln_neg_mask_lower": "rln_neg_mask_lower",
            "tda_rln_neg_mask_upper": "rln_neg_mask_upper",
            "tda_rln_score_threshold": "rln_score_threshold",
            "tda_rln_conf_weight": "rln_conf_weight",
            "tda_rln_conf_gamma": "rln_conf_gamma",
            "tda_rln_conf_weight_pos": "rln_conf_weight_pos",
            "tda_rln_conf_weight_neg": "rln_conf_weight_neg",
            "tda_rln_neg_clamp": "rln_neg_clamp",
            "tda_rln_neg_clamp_value": "rln_neg_clamp_value",
            "tda_tde_adaptive_enabled": "tde_adaptive_enabled",
            "tda_tde_counterfactual_type": "tde_counterfactual_type",
            "tda_tde_lambda_max": "tde_lambda_max",
            "tda_tde_delta_clamp": "tde_delta_clamp",
            "tda_tde_entropy_low": "tde_entropy_low",
            "tda_tde_entropy_high": "tde_entropy_high",
            "tda_tde_margin_low": "tde_margin_low",
            "tda_tde_margin_high": "tde_margin_high",
            "tda_tde_sensitivity_low": "tde_sensitivity_low",
            "tda_tde_sensitivity_high": "tde_sensitivity_high",
            "tda_tde_disagree_bonus": "tde_disagree_bonus",
            "tda_tde_predicate_mask": "tde_predicate_mask",
        }
        for cfg_key, attr in mapping.items():
            if hasattr(eval_cfg, cfg_key):
                value = getattr(eval_cfg, cfg_key)
                if isinstance(getattr(options, attr), bool):
                    value = as_bool(value)
                setattr(options, attr, value)
        return options


@dataclass
class TDAState:
    obj_pos_cache: Dict[int, list] = field(default_factory=dict)
    obj_neg_cache: Dict[int, list] = field(default_factory=dict)
    rln_pos_cache: Dict[int, list] = field(default_factory=dict)
    rln_neg_cache: Dict[int, list] = field(default_factory=dict)


@torch.no_grad()
def update_cache(cache, pred_class, feature, loss, shot_capacity, prob_map=None, weight=None) -> None:
    pred = int(pred_class)
    item = [feature.detach(), float(loss)]
    if prob_map is not None:
        item.append(prob_map.detach())
    if weight is not None:
        item.append(float(weight))
    if pred in cache:
        if len(cache[pred]) < int(shot_capacity):
            cache[pred].append(item)
        elif float(loss) < float(cache[pred][-1][1]):
            cache[pred][-1] = item
        cache[pred] = sorted(cache[pred], key=lambda x: x[1])
    else:
        cache[pred] = [item]


@torch.no_grad()
def compute_cache_logits(
    features: torch.Tensor,
    cache: Dict[int, list],
    alpha: float,
    beta: float,
    num_classes: int,
    neg_mask_thresholds: Optional[tuple[float, float]] = None,
) -> Optional[torch.Tensor]:
    if not cache or float(alpha) == 0.0:
        return None

    cache_keys = []
    cache_values = []
    cache_weights = []
    for class_index in sorted(cache.keys()):
        for item in cache[class_index]:
            cache_keys.append(item[0].to(features.device))
            if neg_mask_thresholds is not None:
                cache_values.append(item[2].to(features.device))
                cache_weights.append(item[3] if len(item) > 3 else 1.0)
            else:
                cache_values.append(class_index)
                cache_weights.append(item[2] if len(item) > 2 else 1.0)

    cache_keys = torch.cat(cache_keys, dim=0)
    if neg_mask_thresholds is not None:
        cache_values = torch.cat(cache_values, dim=0)
        low, high = neg_mask_thresholds
        cache_values = ((cache_values > low) & (cache_values < high)).float()
    else:
        cache_values = F.one_hot(
            torch.tensor(cache_values, dtype=torch.long, device=features.device),
            num_classes=num_classes,
        ).float()

    cache_weights_t = torch.tensor(cache_weights, dtype=torch.float32, device=features.device).view(1, -1)
    affinity = features @ cache_keys.T
    cache_logits = (((-1) * (float(beta) - float(beta) * affinity)).exp() * cache_weights_t) @ cache_values
    return float(alpha) * cache_logits


def normalized_entropy(prob: torch.Tensor) -> torch.Tensor:
    entropy = -(prob * torch.log(prob + 1e-8)).sum(dim=-1)
    return entropy / math.log(max(2, prob.shape[-1]))


def smoothstep(low: float, high: float, value: torch.Tensor) -> torch.Tensor:
    if float(high) <= float(low):
        return (value >= float(high)).to(value.dtype)
    value = (value - float(low)) / (float(high) - float(low))
    return value.clamp(0.0, 1.0)


def _parse_predicate_ids(name2predicates: Dict[str, int], predicate_names: Sequence[str] | str) -> Set[int]:
    if not predicate_names:
        return set()
    if isinstance(predicate_names, str):
        names = [name.strip() for name in predicate_names.replace("|", ",").split(",")]
    else:
        names = []
        for name in predicate_names:
            names.extend(part.strip() for part in str(name).replace("|", ",").split(","))
    return {
        int(name2predicates[name.replace("_", " ")])
        for name in names
        if name and name.replace("_", " ") in name2predicates
    }


def predicate_mask(name2predicates: Dict[str, int], mask_name: str, num_classes: int, device) -> torch.Tensor:
    mask = torch.ones(num_classes, device=device)
    if num_classes > 0:
        mask[0] = 0.0
    mask_name = str(mask_name or "all").strip().lower()
    if mask_name == "all":
        return mask
    head_names = {"on", "of", "has", "in", "wearing", "with"}
    if mask_name == "head_safe":
        for pred_id in _parse_predicate_ids(name2predicates, head_names):
            if 0 <= pred_id < num_classes:
                mask[pred_id] = 0.0
    return mask


def apply_adaptive_tde(
    relation_logits: torch.Tensor,
    counterfactual_logits: torch.Tensor,
    name2predicates: Dict[str, int],
    obj_scores: torch.Tensor,
    node_pairs: torch.Tensor,
    options: TDAOptions,
) -> torch.Tensor:
    tde_logits = relation_logits - counterfactual_logits
    with torch.no_grad():
        factual_prob = relation_logits.softmax(-1)
        tde_prob = tde_logits.softmax(-1)
        pred_prob = factual_prob[:, 1:]
        tde_pred_prob = tde_prob[:, 1:]
        if pred_prob.shape[-1] >= 2:
            top_scores, top_labels = pred_prob.topk(2, dim=1)
            margin = top_scores[:, 0] - top_scores[:, 1]
            factual_top1 = top_labels[:, 0] + 1
        else:
            margin = torch.ones(relation_logits.shape[0], device=relation_logits.device)
            factual_top1 = torch.zeros(relation_logits.shape[0], dtype=torch.long, device=relation_logits.device)
        tde_top1 = tde_pred_prob.argmax(dim=1) + 1 if tde_pred_prob.numel() else factual_top1

        entropy = normalized_entropy(pred_prob)
        entropy_weight = smoothstep(options.tde_entropy_low, options.tde_entropy_high, entropy)
        margin_weight = 1.0 - smoothstep(options.tde_margin_low, options.tde_margin_high, margin)
        sensitivity = (relation_logits - counterfactual_logits).abs().mean(dim=1)
        sensitivity_weight = smoothstep(options.tde_sensitivity_low, options.tde_sensitivity_high, sensitivity)
        base_weight = (entropy_weight + margin_weight + sensitivity_weight) / 3.0
        disagree = (factual_top1 != tde_top1).to(base_weight.dtype)
        base_weight = base_weight * (1.0 + float(options.tde_disagree_bonus) * disagree)

        # H5 does not use rank gating, but keep the arguments to mirror the original function shape.
        _ = obj_scores, node_pairs
        lam = (float(options.tde_lambda_max) * base_weight).clamp(0.0, float(options.tde_lambda_max))

    delta = tde_logits - relation_logits
    if float(options.tde_delta_clamp) > 0.0:
        delta = delta.clamp(min=-float(options.tde_delta_clamp), max=float(options.tde_delta_clamp))
    delta = delta * predicate_mask(
        name2predicates,
        options.tde_predicate_mask,
        relation_logits.shape[-1],
        relation_logits.device,
    ).view(1, -1)
    return relation_logits + lam.view(-1, 1) * delta
