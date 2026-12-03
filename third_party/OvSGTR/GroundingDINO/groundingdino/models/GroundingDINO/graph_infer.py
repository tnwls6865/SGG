# modified from https://github.com/suprosanna/relationformer/blob/scene_graph/inference.py
import math
import torch
import numpy as np

from typing import List, Dict
import copy

from .utils import apply_relation_bias_adapter, tda_update_cache, tda_compute_cache_logits


def _tda_deep_split_name(diag):
    total = max(1, int(diag.get('deep_total_images', 0)))
    idx = int(diag.get('deep_img_count', 0))
    if idx < total * 0.25:
        return 'first25'
    if idx >= total * 0.75:
        return 'last25'
    return 'middle50'


def _tda_update_deep_relation_diag(diag, pre_relation, post_relation, node_pairs,
                                  obj_scores, pre_top1, post_top1):
    if pre_relation is None or post_relation is None or node_pairs.numel() == 0:
        return

    split_name = _tda_deep_split_name(diag)
    diag['deep_img_count'] += 1
    split_stats = diag['deep_splits'][split_name]
    split_stats['images'] += 1

    pair_count = int(post_relation.shape[0])
    changed = int((pre_top1 != post_top1).sum().item()) if pre_top1 is not None else 0
    split_stats['rln_top1_changed'] += changed
    split_stats['rln_pairs'] += pair_count

    topk = min(50, pair_count)
    if topk == 0:
        return

    obj_scores_cpu = obj_scores.detach().cpu()
    pair_scores = obj_scores_cpu[node_pairs[:, 0]] * obj_scores_cpu[node_pairs[:, 1]]

    def _top_entries(relation):
        pred_scores, pred_labels = relation[:, 1:].max(dim=1)
        pred_labels = pred_labels + 1
        triplet_scores = pred_scores * pair_scores
        order = triplet_scores.sort(descending=True)[1][:topk]
        entries = {}
        pair_to_pred = {}
        for rank, rel_idx in enumerate(order.tolist()):
            pair = node_pairs[rel_idx]
            pred = int(pred_labels[rel_idx].item())
            score = float(triplet_scores[rel_idx].item())
            key = (int(pair[0].item()), int(pair[1].item()), pred)
            pair_key = (key[0], key[1])
            entries[key] = (rank, score)
            pair_to_pred[pair_key] = pred
        return entries, pair_to_pred

    pre_entries, pre_pair_to_pred = _top_entries(pre_relation)
    post_entries, post_pair_to_pred = _top_entries(post_relation)
    pre_keys = set(pre_entries)
    post_keys = set(post_entries)
    common = pre_keys & post_keys
    overlap = len(common)
    new_count = len(post_keys - pre_keys)
    removed_count = len(pre_keys - post_keys)

    common_pairs = set(pre_pair_to_pred) & set(post_pair_to_pred)
    same_pair_pred_changed = sum(
        1 for pair in common_pairs
        if pre_pair_to_pred[pair] != post_pair_to_pred[pair])

    diag['deep_top50_images'] += 1
    diag['deep_top50_overlap_sum'] += overlap
    diag['deep_top50_new_sum'] += new_count
    diag['deep_top50_removed_sum'] += removed_count
    diag['deep_same_pair_pred_changed_sum'] += same_pair_pred_changed

    split_stats['overlap_sum'] += overlap
    split_stats['new_sum'] += new_count
    split_stats['removed_sum'] += removed_count
    split_stats['same_pair_pred_changed_sum'] += same_pair_pred_changed

    for key in common:
        pre_rank, pre_score = pre_entries[key]
        post_rank, post_score = post_entries[key]
        score_delta = abs(post_score - pre_score)
        rank_delta = abs(post_rank - pre_rank)
        diag['deep_score_delta_sum'] += score_delta
        diag['deep_score_delta_max'] = max(diag['deep_score_delta_max'], score_delta)
        diag['deep_score_delta_count'] += 1
        diag['deep_rank_delta_sum'] += rank_delta
        diag['deep_rank_delta_max'] = max(diag['deep_rank_delta_max'], rank_delta)
        diag['deep_rank_delta_count'] += 1
        split_stats['score_delta_sum'] += score_delta
        split_stats['score_delta_count'] += 1
        split_stats['rank_delta_sum'] += rank_delta
        split_stats['rank_delta_count'] += 1


def _tda_parse_predicate_ids(name2predicates, predicate_names):
    if not predicate_names:
        return set()
    if isinstance(predicate_names, str):
        names = [name.strip() for name in predicate_names.replace("|", ",").split(",")]
    else:
        names = [str(name).strip() for name in predicate_names]
    return {
        int(name2predicates[name.replace("_", " ")])
        for name in names
        if name and name.replace("_", " ") in name2predicates
    }


def _tda_parse_class_ids(name2classes, class_names):
    if not name2classes or not class_names:
        return set()
    names = []
    for name in class_names:
        if isinstance(name, str):
            names.extend(part.strip() for part in name.replace("|", ",").split(","))
    return {
        int(name2classes[name.replace("_", " ")])
        for name in names
        if name and name.replace("_", " ") in name2classes
    }


def _tda_context_class_ids(name2classes, context_names):
    if not name2classes:
        return set(), set()
    if not context_names:
        context_names = ["any"]
    if isinstance(context_names, str):
        contexts = [name.strip() for name in context_names.replace("|", ",").split(",")]
    else:
        contexts = []
        for name in context_names:
            contexts.extend(part.strip() for part in str(name).replace("|", ",").split(","))
    contexts = {name for name in contexts if name}
    if not contexts or "any" in contexts:
        return set(), set()

    subject_names = set()
    object_names = set()
    person = {"person", "man", "woman", "boy", "girl", "people", "men", "lady", "guy", "kid", "player", "skier"}
    vehicle = {"car", "truck", "bus", "train", "motorcycle", "bike", "bicycle", "vehicle", "plane"}
    surface = {"road", "street", "sidewalk", "track", "snow", "beach", "field", "ground", "floor", "hill", "mountain"}
    clothing = {"shirt", "jacket", "pant", "jean", "short", "shoe", "hat", "helmet", "tie", "sock", "sneaker", "glove"}
    spatial_objects = surface | {"tree", "building", "wall", "pole", "sign", "window", "table", "chair", "house", "room"}

    if "vehicle_surface" in contexts:
        subject_names |= vehicle
        object_names |= surface
    if "person_surface" in contexts:
        subject_names |= person
        object_names |= surface | {"skateboard", "surfboard", "ski", "snowboard", "horse", "bike", "bicycle"}
    if "person_clothing" in contexts:
        subject_names |= person
        object_names |= clothing
    if "spatial" in contexts:
        subject_names |= person | vehicle | spatial_objects
        object_names |= spatial_objects
    return _tda_parse_class_ids(name2classes, subject_names), _tda_parse_class_ids(name2classes, object_names)


def _tda_smoothstep(low, high, value):
    if float(high) <= float(low):
        return (value >= float(high)).to(value.dtype)
    value = (value - float(low)) / (float(high) - float(low))
    return value.clamp(0.0, 1.0)


def _tda_as_bool(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y"}
    return bool(value)


def _tda_rank_window_mask(logits, node_pairs_rel, obj_scores, keep_top, max_rank):
    if int(max_rank) <= int(keep_top):
        return None
    pair_count = logits.shape[0]
    if pair_count == 0:
        return None
    rel_score = logits[:, 1:].max(1)[0]
    obj_score0 = obj_scores[node_pairs_rel[:, 0]].to(rel_score.device)
    obj_score1 = obj_scores[node_pairs_rel[:, 1]].to(rel_score.device)
    rank_score = rel_score * obj_score0 * obj_score1
    order = rank_score.sort(descending=True)[1]
    max_rank = min(max(0, int(max_rank)), int(order.numel()))
    keep_top = min(max(0, int(keep_top)), max_rank)
    if max_rank <= keep_top:
        return None
    mask = torch.zeros(pair_count, dtype=torch.bool, device=logits.device)
    mask[order[keep_top:max_rank].to(logits.device)] = True
    return mask


def _tda_tde_predicate_mask(name2predicates, mask_name, num_classes, device):
    mask = torch.ones(num_classes, device=device)
    if num_classes > 0:
        mask[0] = 0.0
    mask_name = str(mask_name or "all").strip().lower()
    if mask_name == "all":
        return mask

    spatial_names = {
        "above", "across", "against", "along", "at", "attached to", "behind",
        "between", "covered in", "covering", "flying in", "growing on",
        "hanging from", "in", "in front of", "laying on", "lying on",
        "mounted on", "near", "on", "on back of", "over", "painted on",
        "parked on", "riding", "sitting on", "standing on", "under",
        "walking in", "walking on",
    }
    head_names = {"on", "of", "has", "in", "wearing", "with"}
    if mask_name == "spatial":
        ids = _tda_parse_predicate_ids(name2predicates, spatial_names)
        mask = torch.zeros(num_classes, device=device)
        for pred_id in ids:
            if 0 <= int(pred_id) < num_classes:
                mask[int(pred_id)] = 1.0
        return mask
    if mask_name == "head_safe":
        for pred_id in _tda_parse_predicate_ids(name2predicates, head_names):
            if 0 <= int(pred_id) < num_classes:
                mask[int(pred_id)] = 0.0
        return mask
    return mask


def _tda_apply_adaptive_tde(
        relation_logits, counterfactual_logits, name2predicates,
        node_pairs_rel, obj_scores, tda_rln_diag,
        lambda_max=0.0, delta_clamp=0.1,
        entropy_low=0.35, entropy_high=0.8,
        margin_low=0.02, margin_high=0.12,
        disagree_bonus=0.0,
        sensitivity_low=0.02, sensitivity_high=0.2,
        lambda_min_apply=0.0,
        disagree_only=False,
        sensitivity_max=0.0,
        keep_top=0, max_rank=0,
        predicate_mask="all"):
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

        entropy = -(pred_prob * torch.log(pred_prob + 1e-8)).sum(dim=1)
        max_entropy = math.log(max(2, pred_prob.shape[-1]))
        entropy = entropy / max_entropy
        entropy_weight = _tda_smoothstep(entropy_low, entropy_high, entropy)
        margin_weight = 1.0 - _tda_smoothstep(margin_low, margin_high, margin)
        sensitivity = (relation_logits - counterfactual_logits).abs().mean(dim=1)
        sensitivity_weight = _tda_smoothstep(sensitivity_low, sensitivity_high, sensitivity)
        base_weight = (entropy_weight + margin_weight + sensitivity_weight) / 3.0

        disagree = (factual_top1 != tde_top1).to(base_weight.dtype)
        if _tda_as_bool(disagree_only):
            base_weight = base_weight * disagree
        if float(disagree_bonus) > 0.0:
            base_weight = base_weight * (1.0 + float(disagree_bonus) * disagree)
        if float(sensitivity_max) > 0.0:
            base_weight = base_weight * (sensitivity <= float(sensitivity_max)).to(base_weight.dtype)

        rank_mask = _tda_rank_window_mask(
            relation_logits, node_pairs_rel, obj_scores, keep_top, max_rank)
        if rank_mask is not None:
            base_weight = base_weight * rank_mask.to(base_weight.dtype)

        lam = (float(lambda_max) * base_weight).clamp(0.0, float(lambda_max))
        if float(lambda_min_apply) > 0.0:
            lam = torch.where(
                lam >= float(lambda_min_apply),
                lam,
                torch.zeros_like(lam))
        nonzero = lam > 1e-8

        if tda_rln_diag is not None:
            pair_count = int(relation_logits.shape[0])
            tda_rln_diag['tde_adaptive_pairs_total'] += pair_count
            tda_rln_diag['tde_applied_total'] += int(nonzero.sum().item())
            tda_rln_diag['tde_lambda_sum'] += float(lam.sum().item())
            tda_rln_diag['tde_sensitivity_sum'] += float(sensitivity.sum().item())
            tda_rln_diag['tde_sensitivity_count'] += int(sensitivity.numel())
            tda_rln_diag['tde_disagree_total'] += int(disagree.sum().item())
            if rank_mask is not None:
                tda_rln_diag['tde_rank_window_applied'] += int((nonzero & rank_mask).sum().item())

    delta = tde_logits - relation_logits
    if float(delta_clamp) > 0.0:
        delta = delta.clamp(min=-float(delta_clamp), max=float(delta_clamp))
    pred_mask = _tda_tde_predicate_mask(
        name2predicates, predicate_mask, relation_logits.shape[-1], relation_logits.device)
    delta = delta * pred_mask.view(1, -1)
    final_logits = relation_logits + lam.view(-1, 1) * delta

    if tda_rln_diag is not None:
        with torch.no_grad():
            final_top1 = final_logits[:, 1:].argmax(dim=1) + 1
            tda_rln_diag['tde_top1_changed'] += int((factual_top1 != final_top1).sum().item())
            on_ids = _tda_parse_predicate_ids(name2predicates, "on")
            parked_ids = _tda_parse_predicate_ids(name2predicates, "parked on")
            if on_ids and parked_ids:
                on_id = next(iter(on_ids))
                parked_id = next(iter(parked_ids))
                tda_rln_diag['tde_on_to_parked_top1_changes'] += int(
                    ((factual_top1 == on_id) & (final_top1 == parked_id) & nonzero).sum().item())
                tda_rln_diag['tde_parked_to_on_top1_changes'] += int(
                    ((factual_top1 == parked_id) & (final_top1 == on_id) & nonzero).sum().item())

    return final_logits


def graph_infer(outputs : List[Dict], 
                rln_proj, rln_classifier,  
                rln_freq_bias,
                rln_bias_adapter,
                text_dict, 
                name2predicates, 
                tokenizer,
                name2classes=None,
                use_sigmoid=False,
                use_classifier=False,
                save_features=False,
                # ==================== TDA: Relation Classification 파라미터 ====================
                tda_rln_enabled=False,
                tda_rln_pos_cache=None,
                tda_rln_neg_cache=None,
                tda_rln_pos_alpha=1.0,
                tda_rln_pos_beta=5.0,
                tda_rln_pos_shot_capacity=5,
                tda_rln_neg_alpha=0.1,
                tda_rln_neg_beta=1.0,
                tda_rln_neg_shot_capacity=3,
                tda_rln_neg_entropy_lower=0.2,
                tda_rln_neg_entropy_upper=0.5,
                tda_rln_neg_mask_lower=0.03,
                tda_rln_neg_mask_upper=1.0,
                tda_rln_score_threshold=0.3,
                tda_rln_neg_clamp=False,
                tda_rln_neg_clamp_value=0.25,
                tda_rln_conf_weight=False,
                tda_rln_conf_gamma=1.0,
                tda_rln_conf_weight_pos=True,
                tda_rln_conf_weight_neg=True,
                tda_rln_triplet_rerank=False,
                tda_rln_triplet_rerank_weight=0.05,
                tda_triplet_boundary_rerank=False,
                tda_triplet_obj_score_gamma=1.0,
                tda_triplet_boundary_keep_top=0,
                tda_triplet_boundary_max_rank=100,
                tda_triplet_boundary_mix=1.0,
                tda_pair_rescue_boost=False,
                tda_pair_rescue_alpha=0.0,
                tda_pair_rescue_min_rel_score=0.0,
                tda_pair_rescue_keep_top=45,
                tda_pair_rescue_max_rank=100,
                tda_predicate_confusion_calib=False,
                tda_generic_predicates="on,of,has,wearing",
                tda_generic_suppress=0.0,
                tda_generic_margin_max=0.05,
                tda_generic_boundary_only=True,
                tda_generic_keep_top=45,
                tda_generic_max_rank=100,
                tda_freq_bias_scale=1.0,
                tda_bias_subtract_enabled=False,
                tda_bias_subtract_alpha=0.0,
                tda_bias_subtract_predicates="on,of,has,wearing",
                tda_bias_subtract_candidate_predicates="",
                tda_bias_subtract_margin_max=0.05,
                tda_bias_subtract_keep_top=45,
                tda_bias_subtract_max_rank=100,
                tda_bias_subtract_context="any",
                tda_tde_adaptive_enabled=False,
                tda_tde_counterfactual_type="zero",
                tda_tde_lambda_max=0.0,
                tda_tde_delta_clamp=0.1,
                tda_tde_entropy_low=0.35,
                tda_tde_entropy_high=0.8,
                tda_tde_margin_low=0.02,
                tda_tde_margin_high=0.12,
                tda_tde_disagree_bonus=0.0,
                tda_tde_sensitivity_low=0.02,
                tda_tde_sensitivity_high=0.2,
                tda_tde_lambda_min_apply=0.0,
                tda_tde_disagree_only=False,
                tda_tde_sensitivity_max=0.0,
                tda_tde_keep_top=0,
                tda_tde_max_rank=0,
                tda_tde_predicate_mask="all",
                tda_rln_stats=None,
                tda_rln_diag=None,
                # ==================== TDA End ====================
                ):
    dst = []
    if rln_freq_bias is not None:
        use_sigmoid = False 

    for batch_id, output in enumerate(outputs):
        obj_token = output['obj_token'] # (#obj, dim)
        rln_token = output['rln_token'] # (#query, dim)

        if not use_classifier and text_dict is not None:
            encoded_text = text_dict['encoded_text'][batch_id]
            text_mask = text_dict['text_token_mask'][batch_id]
            input_ids = text_dict['input_ids'][batch_id]
            sep_idx = [i for i in range(len(input_ids)) if input_ids[i] in [101, 102, 1012]]

        boxes = copy.deepcopy(output['boxes']) #(#obj, 4)
        scores = copy.deepcopy(output['scores']) # (#obj)
        labels = copy.deepcopy(output['labels']) # (#obj)

        node_id = torch.nonzero(labels).squeeze() 

        obj_token = obj_token[node_id]
        pred_classes = labels[node_id]
        pred_cls_score = scores[node_id]

        pred_boxes = boxes[node_id]
        pred_boxes_score = pred_cls_score
        pred_boxes_class = pred_classes
        rln_diag_adjustment = None
        rln_rerank_adjustment = None
        pre_relation_for_deep = None
        pre_top1_for_deep = None
        post_top1_for_deep = None


        if node_id.dim() !=0 and node_id.nelement() != 0 and node_id.shape[0]>1:
            # all possible node pairs in all token ordering
            tmp = torch.arange(len(node_id))
            node_pairs = torch.cat((torch.combinations(tmp),
                                    torch.combinations(tmp)[:,[1,0]]),0)

            id_rel = torch.tensor(list(range(len(node_id))))
            node_pairs_rel = torch.cat((torch.combinations(id_rel),torch.combinations(id_rel)[:,[1,0]]),0)

            # feature
            relation_feat = torch.cat((
                                           obj_token[node_pairs[:, 0], :],
                                           obj_token[node_pairs[:, 1], :],
                                           rln_token.flatten().repeat(len(node_pairs), 1), 
                                           ),
                                           dim=1)
            relation_feat = rln_proj(relation_feat)

            if use_classifier:
                relation_logits = rln_classifier(relation_feat)
                freq_bias_logits = None
                if rln_freq_bias is not None:
                    pair_labels = torch.stack((pred_classes[node_pairs[:, 0]], 
                                               pred_classes[node_pairs[:, 1]]), 1)
                    bias = rln_freq_bias(pair_labels)
                    freq_bias_logits = bias

                    relation_logits += float(tda_freq_bias_scale) * bias
                else:
                    pair_labels = torch.stack((pred_classes[node_pairs[:, 0]],
                                               pred_classes[node_pairs[:, 1]]), 1)
                predicate_names = None
                if name2predicates:
                    predicate_names = [""] * (max(name2predicates.values()) + 1)
                    for name, idx in name2predicates.items():
                        predicate_names[int(idx)] = name
                relation_logits, _ = apply_relation_bias_adapter(
                    relation_logits, relation_feat, pair_labels, rln_bias_adapter,
                    predicate_names=predicate_names)
                if tda_tde_adaptive_enabled:
                    cf_type = str(tda_tde_counterfactual_type).lower()
                    if cf_type in {"mean", "running_mean"}:
                        counterfactual_feat = relation_feat.mean(dim=0, keepdim=True).expand_as(relation_feat)
                    else:
                        counterfactual_feat = torch.zeros_like(relation_feat)
                    counterfactual_logits = rln_classifier(counterfactual_feat)
                    if freq_bias_logits is not None:
                        counterfactual_logits = counterfactual_logits + float(tda_freq_bias_scale) * freq_bias_logits
                    counterfactual_logits, _ = apply_relation_bias_adapter(
                        counterfactual_logits, counterfactual_feat, pair_labels, rln_bias_adapter,
                        predicate_names=predicate_names)
                    relation_logits = _tda_apply_adaptive_tde(
                        relation_logits, counterfactual_logits, name2predicates,
                        node_pairs_rel, pred_boxes_score, tda_rln_diag,
                        lambda_max=tda_tde_lambda_max,
                        delta_clamp=tda_tde_delta_clamp,
                        entropy_low=tda_tde_entropy_low,
                        entropy_high=tda_tde_entropy_high,
                        margin_low=tda_tde_margin_low,
                        margin_high=tda_tde_margin_high,
                        disagree_bonus=tda_tde_disagree_bonus,
                        sensitivity_low=tda_tde_sensitivity_low,
                        sensitivity_high=tda_tde_sensitivity_high,
                        lambda_min_apply=tda_tde_lambda_min_apply,
                        disagree_only=tda_tde_disagree_only,
                        sensitivity_max=tda_tde_sensitivity_max,
                        keep_top=tda_tde_keep_top,
                        max_rank=tda_tde_max_rank,
                        predicate_mask=tda_tde_predicate_mask)
                if tda_rln_enabled and tda_rln_diag is not None:
                    pre_relation_for_deep = relation_logits.softmax(-1).detach().cpu()
                    pre_top1_for_deep = relation_logits[:, 1:].argmax(dim=-1).detach().cpu()

                # ==================== TDA: Relation Classification Logit 보정 ====================
                if tda_rln_enabled and tda_rln_pos_cache is not None:
                    num_rln_cat = relation_logits.shape[-1]
                    _collect = tda_rln_stats is not None
                    _diag = tda_rln_diag is not None
                    rln_diag_adjustment = None

                    if _diag:
                        pre_tda_top1 = relation_logits[:, 1:].argmax(dim=-1)
                        tda_rln_diag['rln_total_pairs'] += relation_logits.shape[0]
                        tda_rln_diag['rln_num_classes'] = max(
                            tda_rln_diag.get('rln_num_classes', 0), int(num_rln_cat))
                        n_pos = sum(len(v) for v in tda_rln_pos_cache.values())
                        n_neg = sum(len(v) for v in tda_rln_neg_cache.values())
                        tda_rln_diag['rln_cache_pos_sizes'].append(n_pos)
                        tda_rln_diag['rln_cache_neg_sizes'].append(n_neg)

                    # TDA: L2 normalize relation features
                    rln_feat_norm = relation_feat / (relation_feat.norm(dim=-1, keepdim=True) + 1e-8)

                    # TDA Step 1: 기존 캐시로 relation logit 보정
                    pos_cache_logits = tda_compute_cache_logits(
                        rln_feat_norm, tda_rln_pos_cache,
                        tda_rln_pos_alpha, tda_rln_pos_beta, num_rln_cat,
                        affinity_collector=tda_rln_stats['affinities_pos'] if _collect else None)
                    neg_cache_logits = tda_compute_cache_logits(
                        rln_feat_norm, tda_rln_neg_cache,
                        tda_rln_neg_alpha, tda_rln_neg_beta, num_rln_cat,
                        neg_mask_thresholds=(tda_rln_neg_mask_lower, tda_rln_neg_mask_upper),
                        affinity_collector=tda_rln_stats['affinities_neg'] if _collect else None)
                    if neg_cache_logits is not None and tda_rln_neg_clamp:
                        neg_cache_logits = neg_cache_logits.clamp(
                            min=-float(tda_rln_neg_clamp_value),
                            max=float(tda_rln_neg_clamp_value))

                    if _diag and pos_cache_logits is not None:
                        mag = pos_cache_logits.abs().max().item()
                        tda_rln_diag['rln_max_adj_pos'] = max(tda_rln_diag['rln_max_adj_pos'], mag)
                        tda_rln_diag['rln_mean_adj_pos'] += pos_cache_logits.abs().mean().item()
                        tda_rln_diag['rln_adj_pos_count'] += 1
                    if _diag and neg_cache_logits is not None:
                        mag = neg_cache_logits.abs().max().item()
                        tda_rln_diag['rln_max_adj_neg'] = max(tda_rln_diag['rln_max_adj_neg'], mag)
                        tda_rln_diag['rln_mean_adj_neg'] += neg_cache_logits.abs().mean().item()
                        tda_rln_diag['rln_adj_neg_count'] += 1

                    if _diag or tda_rln_triplet_rerank:
                        total_adjustment = torch.zeros_like(relation_logits)
                        if pos_cache_logits is not None:
                            total_adjustment = total_adjustment + pos_cache_logits
                        if neg_cache_logits is not None:
                            total_adjustment = total_adjustment - neg_cache_logits
                        rln_diag_adjustment = total_adjustment.detach().abs()
                        rln_rerank_adjustment = total_adjustment.detach()

                    if pos_cache_logits is not None:
                        relation_logits = relation_logits + pos_cache_logits
                    if neg_cache_logits is not None:
                        relation_logits = relation_logits - neg_cache_logits

                    if (tda_bias_subtract_enabled and freq_bias_logits is not None
                            and float(tda_bias_subtract_alpha) > 0.0):
                        target_ids = _tda_parse_predicate_ids(
                            name2predicates, tda_bias_subtract_predicates)
                        candidate_ids = _tda_parse_predicate_ids(
                            name2predicates, tda_bias_subtract_candidate_predicates)
                        if target_ids:
                            pred_scores = relation_logits[:, 1:]
                            top_scores, top_labels = pred_scores.topk(2, dim=1)
                            top1_pred = top_labels[:, 0] + 1
                            top2_pred = top_labels[:, 1] + 1
                            margin = top_scores[:, 0] - top_scores[:, 1]
                            target_mask = torch.zeros_like(top1_pred, dtype=torch.bool)
                            for pred_id in target_ids:
                                target_mask |= top1_pred == int(pred_id)
                            calib_mask = target_mask & (margin <= float(tda_bias_subtract_margin_max))
                            if candidate_ids:
                                candidate_mask = torch.zeros_like(top2_pred, dtype=torch.bool)
                                for pred_id in candidate_ids:
                                    candidate_mask |= top2_pred == int(pred_id)
                                calib_mask &= candidate_mask

                            subj_ids, obj_ids = _tda_context_class_ids(
                                name2classes, tda_bias_subtract_context)
                            if subj_ids or obj_ids:
                                subj_cls = pred_classes[node_pairs[:, 0]].to(calib_mask.device)
                                obj_cls = pred_classes[node_pairs[:, 1]].to(calib_mask.device)
                                pair_mask = torch.ones_like(calib_mask)
                                if subj_ids:
                                    subj_mask = torch.zeros_like(calib_mask)
                                    for cls_id in subj_ids:
                                        subj_mask |= subj_cls == int(cls_id)
                                    pair_mask &= subj_mask
                                if obj_ids:
                                    obj_mask = torch.zeros_like(calib_mask)
                                    for cls_id in obj_ids:
                                        obj_mask |= obj_cls == int(cls_id)
                                    pair_mask &= obj_mask
                                calib_mask &= pair_mask

                            if int(tda_bias_subtract_max_rank) > int(tda_bias_subtract_keep_top):
                                relation_score_for_rank = relation_logits[:, 1:].max(1)[0]
                                obj_score0_for_rank = pred_boxes_score[node_pairs_rel[:, 0]]
                                obj_score1_for_rank = pred_boxes_score[node_pairs_rel[:, 1]]
                                rank_score = relation_score_for_rank.to(obj_score0_for_rank.device) * obj_score0_for_rank * obj_score1_for_rank
                                order = rank_score.sort(descending=True)[1].to(calib_mask.device)
                                max_rank = min(max(0, int(tda_bias_subtract_max_rank)), int(order.numel()))
                                keep_top = min(max(0, int(tda_bias_subtract_keep_top)), max_rank)
                                boundary_mask = torch.zeros_like(calib_mask)
                                if max_rank > keep_top:
                                    boundary_mask[order[keep_top:max_rank]] = True
                                calib_mask &= boundary_mask

                            if calib_mask.any():
                                row_idx = calib_mask.nonzero(as_tuple=False).view(-1)
                                pred_idx = top1_pred[row_idx]
                                bias_selected = freq_bias_logits[row_idx, pred_idx].clamp(min=0.0)
                                relation_logits[row_idx, pred_idx] = (
                                    relation_logits[row_idx, pred_idx]
                                    - float(tda_bias_subtract_alpha) * bias_selected)

                    if _diag:
                        post_tda_top1 = relation_logits[:, 1:].argmax(dim=-1)
                        tda_rln_diag['rln_top1_changed'] += (pre_tda_top1 != post_tda_top1).sum().item()
                        post_top1_for_deep = post_tda_top1.detach().cpu()

                    # TDA Step 2: high-confidence relation을 캐시에 추가
                    rln_prob_for_cache = relation_logits.softmax(-1)
                    rln_scores_max, rln_preds = rln_prob_for_cache[:, 1:].max(dim=-1)
                    rln_preds = rln_preds + 1  # index 0은 background이므로 +1

                    for rid in range(relation_feat.shape[0]):
                        score = rln_scores_max[rid].item()
                        pred_class = rln_preds[rid].item()

                        if score < tda_rln_score_threshold:
                            continue

                        feat = rln_feat_norm[rid].unsqueeze(0)
                        det_prob = rln_prob_for_cache[rid]
                        entropy = -(det_prob * torch.log(det_prob + 1e-8)).sum()
                        max_entropy = math.log(num_rln_cat)
                        prop_entropy = float(entropy / max_entropy)
                        loss_val = float(entropy)
                        cache_weight = None
                        if tda_rln_conf_weight:
                            cache_weight = score ** float(tda_rln_conf_gamma)
                        pos_cache_weight = cache_weight if tda_rln_conf_weight_pos else None
                        neg_cache_weight = cache_weight if tda_rln_conf_weight_neg else None

                        if _collect:
                            tda_rln_stats['entropies'].update_single(prop_entropy)
                            tda_rln_stats['scores'].update_single(score)

                        # TDA: Positive cache 업데이트
                        tda_update_cache(
                            tda_rln_pos_cache, pred_class,
                            feat, loss_val, tda_rln_pos_shot_capacity,
                            weight=pos_cache_weight)

                        # TDA: Negative cache 업데이트 (중간 entropy 영역)
                        if tda_rln_neg_entropy_lower < prop_entropy < tda_rln_neg_entropy_upper:
                            prob_map = det_prob.unsqueeze(0)
                            tda_update_cache(
                                tda_rln_neg_cache, pred_class,
                                feat, loss_val, tda_rln_neg_shot_capacity,
                                prob_map=prob_map, weight=neg_cache_weight)
                # ==================== TDA: Relation Classification End ====================

            else:
                relation_logits = torch.einsum("a d, b d -> a b", relation_feat, encoded_text)
                relation_logits.masked_fill(~text_mask, float('-inf'))


            all_node_pairs = node_pairs_rel.cpu()
            if use_sigmoid:
                relation_prob = relation_logits.sigmoid().detach().cpu()
            else:
                relation_prob = relation_logits.softmax(-1).detach().cpu()
            
            if use_classifier:
                all_relation = relation_prob
            else:
                all_relation = torch.zeros((relation_prob.shape[0], len(name2predicates)))
                for ii in range(1, len(sep_idx)):
                    right_idx = sep_idx[ii]
                    left_idx = sep_idx[ii-1] + 1
                    if left_idx >= right_idx:
                        continue
                    name = tokenizer.decode(input_ids[left_idx:right_idx])
                    all_relation[:, name2predicates[name]] = relation_prob[:, left_idx:right_idx].mean(-1)



            # sort by score: relation score * subject score * object score
            obj_score0 = pred_boxes_score[all_node_pairs[:, 0]]
            obj_score1 = pred_boxes_score[all_node_pairs[:, 1]]
            if tda_predicate_confusion_calib and all_relation.shape[1] > 2:
                generic_ids = _tda_parse_predicate_ids(name2predicates, tda_generic_predicates)
                if generic_ids:
                    pred_scores_all = all_relation[:, 1:]
                    top_scores, top_labels = pred_scores_all.topk(2, dim=1)
                    top1_pred = top_labels[:, 0] + 1
                    margin = top_scores[:, 0] - top_scores[:, 1]
                    generic_mask = torch.zeros_like(top1_pred, dtype=torch.bool)
                    for pred_id in generic_ids:
                        generic_mask |= top1_pred == int(pred_id)
                    calib_mask = generic_mask & (margin <= float(tda_generic_margin_max))

                    if bool(tda_generic_boundary_only):
                        base_relation_score = pred_scores_all.max(1)[0]
                        base_rel_score = base_relation_score.to(obj_score0.device) * obj_score0 * obj_score1
                        base_order = base_rel_score.sort(descending=True)[1].to(calib_mask.device)
                        max_rank = min(max(0, int(tda_generic_max_rank)), int(base_order.numel()))
                        keep_top = min(max(0, int(tda_generic_keep_top)), max_rank)
                        boundary_mask = torch.zeros_like(calib_mask)
                        if max_rank > keep_top:
                            boundary_mask[base_order[keep_top:max_rank]] = True
                        calib_mask &= boundary_mask

                    if calib_mask.any():
                        row_idx = calib_mask.nonzero(as_tuple=False).view(-1)
                        pred_idx = top1_pred[row_idx]
                        updated = all_relation[row_idx, pred_idx] - float(tda_generic_suppress)
                        all_relation[row_idx, pred_idx] = updated.clamp(min=0.0)

            relation_score = all_relation[:, 1:].max(1)[0]
            rel_score = relation_score.to(obj_score0.device) * obj_score0 * obj_score1
            if (tda_rln_enabled and tda_rln_triplet_rerank and
                    rln_rerank_adjustment is not None and use_classifier):
                pred_rln = all_relation[:, 1:].argmax(1) + 1
                rerank_adj = rln_rerank_adjustment.to(all_relation.device).gather(
                    1, pred_rln.view(-1, 1)).squeeze(1)
                rerank_factor = 1.0 + float(tda_rln_triplet_rerank_weight) * rerank_adj.clamp(min=-1.0, max=1.0)
                rerank_factor = rerank_factor.clamp(min=0.0)
                rel_score = rel_score * rerank_factor.to(rel_score.device)

            rel_idx = rel_score.sort(descending=True)[1].to(all_relation.device)
            if tda_pair_rescue_boost and rel_idx.numel() > 0:
                max_rank = min(max(0, int(tda_pair_rescue_max_rank)), int(rel_idx.numel()))
                keep_top = min(max(0, int(tda_pair_rescue_keep_top)), max_rank)
                if max_rank > keep_top:
                    prefix = rel_idx[:keep_top]
                    window = rel_idx[keep_top:max_rank]
                    tail = rel_idx[max_rank:]
                    window_score = rel_score[window.to(rel_score.device)].clone()
                    window_rel_score = relation_score[window.to(relation_score.device)].to(window_score.device)
                    eligible = window_rel_score >= float(tda_pair_rescue_min_rel_score)
                    if eligible.any():
                        window_score[eligible] = (
                            window_score[eligible]
                            + float(tda_pair_rescue_alpha) * window_rel_score[eligible])
                    window_order = window_score.sort(descending=True)[1].to(window.device)
                    rel_idx = torch.cat([prefix, window[window_order], tail], dim=0)
            if tda_triplet_boundary_rerank and rel_idx.numel() > 0:
                gamma = float(tda_triplet_obj_score_gamma)
                mix = max(0.0, min(1.0, float(tda_triplet_boundary_mix)))
                obj0_adj = obj_score0.clamp(min=1e-8).pow(gamma)
                obj1_adj = obj_score1.clamp(min=1e-8).pow(gamma)
                boundary_score = relation_score.to(obj_score0.device) * obj0_adj * obj1_adj
                if mix < 1.0:
                    boundary_score = (1.0 - mix) * rel_score + mix * boundary_score

                max_rank = min(max(0, int(tda_triplet_boundary_max_rank)), int(rel_idx.numel()))
                keep_top = min(max(0, int(tda_triplet_boundary_keep_top)), max_rank)
                if max_rank > keep_top:
                    prefix = rel_idx[:keep_top]
                    window = rel_idx[keep_top:max_rank]
                    tail = rel_idx[max_rank:]
                    window_score = boundary_score[window.to(boundary_score.device)]
                    window_order = window_score.sort(descending=True)[1].to(window.device)
                    rel_idx = torch.cat([prefix, window[window_order], tail], dim=0)
            all_relation = all_relation[rel_idx]
            all_node_pairs = all_node_pairs[rel_idx]

            if tda_rln_enabled and tda_rln_diag is not None and pre_relation_for_deep is not None:
                _tda_update_deep_relation_diag(
                    tda_rln_diag, pre_relation_for_deep, relation_prob.detach().cpu(),
                    node_pairs_rel.cpu(),
                    pred_boxes_score, pre_top1_for_deep, post_top1_for_deep)

            if tda_rln_enabled and tda_rln_diag is not None and rln_diag_adjustment is not None:
                topk = min(50, rel_idx.numel())
                if topk > 0:
                    selected_adj = rln_diag_adjustment[rel_idx[:topk]][:, 1:].max(dim=1)[0]
                    tda_rln_diag['rln_top50_adj_sum'] += selected_adj.sum().item()
                    tda_rln_diag['rln_top50_adj_max'] = max(
                        tda_rln_diag['rln_top50_adj_max'], selected_adj.max().item())
                    tda_rln_diag['rln_top50_adj_count'] += selected_adj.numel()
                    tda_rln_diag['rln_top50_adj_large'] += (selected_adj > 1e-3).sum().item()

        else:
            assert node_id.nelement() == 1, "#obj != 1"

            print("Warning: #obj==1!")
            all_node_pairs = torch.zeros(1, 2).long()
            all_relation = torch.zeros(1, 51) # 
            relation_feat = None
            pred_boxes = pred_boxes.view(1, -1).repeat(2, 1)
            pred_boxes_score = pred_boxes_score.view(1, -1).repeat(2, 1)
            pred_boxes_class = pred_boxes_class.view(1, -1).repeat(2, 1)
            #pred_boxes_score.fill_(0.)

        out = {}
        if all_relation is not None:
            out['node_id'] = node_id.cpu()
            out['pred_boxes'] = pred_boxes.cpu()
            out['pred_boxes_score'] = pred_boxes_score.cpu()
            out['pred_boxes_class'] = pred_boxes_class.cpu()

            out['all_node_pairs'] = all_node_pairs
            out['all_relation'] = all_relation
            if save_features and relation_feat is not None:
                out['rln_features'] = relation_feat.data.cpu()

        dst.append(out)

    return dst
