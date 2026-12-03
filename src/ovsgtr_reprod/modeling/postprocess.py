from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import torch
from torch import nn
from torchvision.ops import batched_nms

from ovsgtr_reprod.modeling.tda import (
    TDAOptions,
    TDAState,
    apply_adaptive_tde,
    compute_cache_logits,
    normalized_entropy,
    update_cache,
)
from ovsgtr_reprod.utils.box_ops import box_cxcywh_to_xyxy


def build_caption_and_token_spans(class_names: Sequence[str]) -> tuple[str, Dict[str, List[List[int]]]]:
    """Build the GroundingDINO-style class prompt and character spans."""
    caption = ""
    spans: Dict[str, List[List[int]]] = {}
    for class_name in class_names:
        normalized = class_name.lower()
        class_spans: List[List[int]] = []
        for token in [item.strip() for item in normalized.split(" ")]:
            if not token:
                continue
            if caption:
                caption += " "
            start = len(caption)
            caption += token
            class_spans.append([start, len(caption)])
        if class_spans:
            caption += " ."
            spans[normalized] = class_spans
    return caption, spans


def create_positive_map(tokenized, token_spans: Sequence[Sequence[Sequence[int]]], max_text_len: int) -> torch.Tensor:
    """Map each class name span to the tokenizer positions that represent it."""
    positive_map = torch.zeros((len(token_spans), max_text_len), dtype=torch.float32)
    for class_id, spans in enumerate(token_spans):
        for start, end in spans:
            start_token = tokenized.char_to_token(start)
            end_token = tokenized.char_to_token(end - 1)
            if start_token is None:
                start_token = tokenized.char_to_token(start + 1)
                if start_token is None:
                    start_token = tokenized.char_to_token(start + 2)
            if end_token is None:
                end_token = tokenized.char_to_token(end - 2)
                if end_token is None:
                    end_token = tokenized.char_to_token(end - 3)
            if start_token is None or end_token is None:
                continue
            positive_map[class_id, start_token: end_token + 1] = 1.0
    return positive_map / (positive_map.sum(-1, keepdim=True) + 1e-6)


class PositiveMapBuilder:
    def __init__(self, tokenizer, name2classes: Dict[str, int], max_text_len: int) -> None:
        self.tokenizer = tokenizer
        self.name2classes = name2classes
        self.max_text_len = max_text_len
        self._positive_map: Optional[torch.Tensor] = None

    def __call__(self) -> torch.Tensor:
        if self._positive_map is not None:
            return self._positive_map

        class_names = list(self.name2classes.keys())
        from groundingdino.util.vl_utils import (  # noqa: WPS433
            build_captions_and_token_span,
            create_positive_map_from_span,
        )

        caption, spans = build_captions_and_token_span(class_names, True)
        token_spans = [spans[name] for name in class_names]
        positive_map = create_positive_map_from_span(
            self.tokenizer(caption),
            token_spans,
            self.max_text_len,
        )

        num_classes = max(self.name2classes.values()) + 1
        class_positive_map = torch.zeros((num_classes, positive_map.shape[1]), dtype=positive_map.dtype)
        for row_id, name in enumerate(class_names):
            class_positive_map[self.name2classes[name]] = positive_map[row_id]

        self._positive_map = class_positive_map
        return class_positive_map


def graph_infer_closed_set(
    results: List[dict],
    rln_proj: nn.Module,
    rln_classifier: nn.Module,
    rln_freq_bias: Optional[nn.Module],
    name2predicates: Optional[Dict[str, int]] = None,
    tda_options: Optional[TDAOptions] = None,
    tda_state: Optional[TDAState] = None,
) -> List[dict]:
    """Infer closed-set predicate scores for every ordered object pair."""
    graph_results: List[dict] = []
    for result in results:
        labels = result["labels"]
        node_id = torch.nonzero(labels, as_tuple=False).flatten()
        obj_token = result["obj_token"][node_id]
        pred_classes = labels[node_id]
        pred_scores = result["scores"][node_id]
        pred_boxes = result["boxes"][node_id]

        if node_id.numel() <= 1:
            all_node_pairs = torch.zeros((1, 2), dtype=torch.long)
            all_relation = torch.zeros((1, rln_classifier.out_features), dtype=torch.float32)
            graph_results.append(
                {
                    "node_id": node_id.detach().cpu(),
                    "pred_boxes": pred_boxes.detach().cpu(),
                    "pred_boxes_score": pred_scores.detach().cpu(),
                    "pred_boxes_class": pred_classes.detach().cpu(),
                    "all_node_pairs": all_node_pairs,
                    "all_relation": all_relation,
                }
            )
            continue

        local_ids = torch.arange(node_id.numel(), device=obj_token.device)
        unordered_pairs = torch.combinations(local_ids)
        node_pairs = torch.cat([unordered_pairs, unordered_pairs[:, [1, 0]]], dim=0)

        relation_token = result["rln_token"].flatten().repeat(node_pairs.shape[0], 1)
        relation_feat = torch.cat(
            [obj_token[node_pairs[:, 0]], obj_token[node_pairs[:, 1]], relation_token],
            dim=1,
        )
        relation_feat = rln_proj(relation_feat)
        relation_logits = rln_classifier(relation_feat)
        freq_bias_logits = None
        if rln_freq_bias is not None:
            pair_labels = torch.stack([pred_classes[node_pairs[:, 0]], pred_classes[node_pairs[:, 1]]], dim=1)
            freq_bias_logits = rln_freq_bias(pair_labels)
            relation_logits = relation_logits + freq_bias_logits

        if tda_options is not None and tda_options.enabled and tda_options.tde_adaptive_enabled:
            cf_type = str(tda_options.tde_counterfactual_type).lower()
            if cf_type in {"mean", "running_mean"}:
                counterfactual_feat = relation_feat.mean(dim=0, keepdim=True).expand_as(relation_feat)
            else:
                counterfactual_feat = torch.zeros_like(relation_feat)
            counterfactual_logits = rln_classifier(counterfactual_feat)
            if freq_bias_logits is not None:
                counterfactual_logits = counterfactual_logits + freq_bias_logits
            relation_logits = apply_adaptive_tde(
                relation_logits=relation_logits,
                counterfactual_logits=counterfactual_logits,
                name2predicates=name2predicates or {},
                obj_scores=pred_scores,
                node_pairs=node_pairs,
                options=tda_options,
            )

        if (
            tda_options is not None
            and tda_state is not None
            and tda_options.enabled
            and tda_options.rln_enabled
        ):
            num_rln_cat = relation_logits.shape[-1]
            rln_feat_norm = relation_feat / (relation_feat.norm(dim=-1, keepdim=True) + 1e-8)
            pos_cache_logits = compute_cache_logits(
                rln_feat_norm,
                tda_state.rln_pos_cache,
                tda_options.rln_pos_alpha,
                tda_options.rln_pos_beta,
                num_rln_cat,
            )
            neg_cache_logits = compute_cache_logits(
                rln_feat_norm,
                tda_state.rln_neg_cache,
                tda_options.rln_neg_alpha,
                tda_options.rln_neg_beta,
                num_rln_cat,
                neg_mask_thresholds=(tda_options.rln_neg_mask_lower, tda_options.rln_neg_mask_upper),
            )
            if neg_cache_logits is not None and tda_options.rln_neg_clamp:
                neg_cache_logits = neg_cache_logits.clamp(
                    min=-float(tda_options.rln_neg_clamp_value),
                    max=float(tda_options.rln_neg_clamp_value),
                )
            if pos_cache_logits is not None:
                relation_logits = relation_logits + pos_cache_logits
            if neg_cache_logits is not None:
                relation_logits = relation_logits - neg_cache_logits

            with torch.no_grad():
                relation_prob_for_cache = relation_logits.softmax(-1)
                det_scores, pred_classes_for_cache = relation_prob_for_cache[:, 1:].max(dim=1)
                pred_classes_for_cache = pred_classes_for_cache + 1
                entropy = normalized_entropy(relation_prob_for_cache)
                for row_id in range(relation_prob_for_cache.shape[0]):
                    pred_class = int(pred_classes_for_cache[row_id].item())
                    score = float(det_scores[row_id].item())
                    conf_weight = score ** float(tda_options.rln_conf_gamma) if tda_options.rln_conf_weight else None
                    if score > float(tda_options.rln_score_threshold):
                        update_cache(
                            tda_state.rln_pos_cache,
                            pred_class,
                            rln_feat_norm[row_id: row_id + 1],
                            1.0 - score,
                            tda_options.rln_pos_shot_capacity,
                            weight=conf_weight if tda_options.rln_conf_weight_pos else None,
                        )
                    entropy_value = float(entropy[row_id].item())
                    if tda_options.rln_neg_entropy_lower < entropy_value < tda_options.rln_neg_entropy_upper:
                        update_cache(
                            tda_state.rln_neg_cache,
                            pred_class,
                            rln_feat_norm[row_id: row_id + 1],
                            entropy_value,
                            tda_options.rln_neg_shot_capacity,
                            prob_map=relation_prob_for_cache[row_id: row_id + 1],
                            weight=conf_weight if tda_options.rln_conf_weight_neg else None,
                        )
        all_relation = relation_logits.softmax(-1).detach().cpu()

        all_node_pairs = node_pairs.detach().cpu()
        rel_score = all_relation[:, 1:].max(1)[0].to(pred_scores.device)
        rel_score = rel_score * pred_scores[node_pairs[:, 0]] * pred_scores[node_pairs[:, 1]]
        order = rel_score.sort(descending=True)[1].detach().cpu()

        graph_results.append(
            {
                "node_id": node_id.detach().cpu(),
                "pred_boxes": pred_boxes.detach().cpu(),
                "pred_boxes_score": pred_scores.detach().cpu(),
                "pred_boxes_class": pred_classes.detach().cpu(),
                "all_node_pairs": all_node_pairs[order],
                "all_relation": all_relation[order],
            }
        )
    return graph_results


class ClosedSetPostProcessor(nn.Module):
    def __init__(
        self,
        tokenizer,
        name2classes: Dict[str, int],
        name2predicates: Dict[str, int],
        rln_proj: nn.Module,
        rln_classifier: nn.Module,
        rln_freq_bias: Optional[nn.Module],
        num_select: int = 300,
        detections_per_img: int = 100,
        nms_iou_threshold: float = 0.5,
        max_text_len: int = 2048,
        tda_options: Optional[TDAOptions] = None,
    ) -> None:
        super().__init__()
        self.tokenizer = tokenizer
        self.name2classes = name2classes
        self.name2predicates = name2predicates
        self.rln_proj = rln_proj
        self.rln_classifier = rln_classifier
        self.rln_freq_bias = rln_freq_bias
        self.num_select = num_select
        self.detections_per_img = detections_per_img
        self.nms_iou_threshold = nms_iou_threshold
        self.max_text_len = max_text_len
        self.positive_map_builder = PositiveMapBuilder(tokenizer, name2classes, max_text_len)
        self.tda_options = tda_options or TDAOptions()
        self.tda_state = TDAState()

    def reset_tda_state(self) -> None:
        self.tda_state = TDAState()

    @torch.no_grad()
    def forward(self, outputs: dict, target_sizes: torch.Tensor) -> List[dict]:
        logits = outputs["pred_logits"]
        boxes = outputs["pred_boxes"]
        obj_token = outputs["hs_obj"]
        rln_token = outputs["hs_rln"]

        class_positive_map = self.positive_map_builder().to(logits.device)
        class_probs = logits.sigmoid() @ class_positive_map.T
        num_classes = class_probs.shape[-1]
        if self.tda_options.enabled and self.tda_options.obj_enabled:
            obj_token_norm = obj_token / (obj_token.norm(dim=-1, keepdim=True) + 1e-8)
            adjusted = class_probs.clone()
            for batch_id in range(class_probs.shape[0]):
                pos_cache_logits = compute_cache_logits(
                    obj_token_norm[batch_id],
                    self.tda_state.obj_pos_cache,
                    self.tda_options.obj_pos_alpha,
                    self.tda_options.obj_pos_beta,
                    num_classes,
                )
                neg_cache_logits = compute_cache_logits(
                    obj_token_norm[batch_id],
                    self.tda_state.obj_neg_cache,
                    self.tda_options.obj_neg_alpha,
                    self.tda_options.obj_neg_beta,
                    num_classes,
                    neg_mask_thresholds=(self.tda_options.obj_neg_mask_lower, self.tda_options.obj_neg_mask_upper),
                )
                if pos_cache_logits is not None:
                    adjusted[batch_id] = adjusted[batch_id] + pos_cache_logits
                if neg_cache_logits is not None:
                    adjusted[batch_id] = adjusted[batch_id] - neg_cache_logits

                with torch.no_grad():
                    scores, pred_classes = adjusted[batch_id].max(dim=1)
                    entropy = normalized_entropy(adjusted[batch_id].softmax(-1))
                    for query_id in range(adjusted.shape[1]):
                        pred_class = int(pred_classes[query_id].item())
                        score = float(scores[query_id].item())
                        if score > float(self.tda_options.obj_score_threshold):
                            update_cache(
                                self.tda_state.obj_pos_cache,
                                pred_class,
                                obj_token_norm[batch_id, query_id: query_id + 1],
                                1.0 - score,
                                self.tda_options.obj_pos_shot_capacity,
                            )
                        entropy_value = float(entropy[query_id].item())
                        if self.tda_options.obj_neg_entropy_lower < entropy_value < self.tda_options.obj_neg_entropy_upper:
                            update_cache(
                                self.tda_state.obj_neg_cache,
                                pred_class,
                                obj_token_norm[batch_id, query_id: query_id + 1],
                                entropy_value,
                                self.tda_options.obj_neg_shot_capacity,
                                prob_map=adjusted[batch_id, query_id: query_id + 1],
                            )
            class_probs = adjusted

        topk_values, topk_indices = torch.topk(class_probs.flatten(1), self.num_select, dim=1)
        topk_boxes = topk_indices // num_classes
        labels = topk_indices % num_classes
        boxes = torch.gather(boxes, 1, topk_boxes.unsqueeze(-1).repeat(1, 1, 4))
        obj_token = torch.gather(obj_token, 1, topk_boxes.unsqueeze(-1).repeat(1, 1, obj_token.shape[-1]))

        boxes = box_cxcywh_to_xyxy(boxes)
        img_h, img_w = target_sizes.unbind(1)
        scale_fct = torch.stack([img_w, img_h, img_w, img_h], dim=1)
        boxes = boxes * scale_fct[:, None, :]

        keep_indices = [
            batched_nms(box, score, label, iou_threshold=self.nms_iou_threshold)[: self.detections_per_img]
            for box, score, label in zip(boxes, topk_values, labels)
        ]

        results = [
            {
                "scores": score[keep],
                "labels": label[keep],
                "boxes": box[keep],
                "obj_token": token[keep],
                "rln_token": rln_token[batch_id],
                "scale_fct": scale_fct[batch_id],
            }
            for batch_id, (score, label, box, token, keep) in enumerate(
                zip(topk_values, labels, boxes, obj_token, keep_indices)
            )
        ]

        graphs = graph_infer_closed_set(
            results,
            self.rln_proj,
            self.rln_classifier,
            self.rln_freq_bias,
            name2predicates=self.name2predicates,
            tda_options=self.tda_options,
            tda_state=self.tda_state,
        )
        for result, graph in zip(results, graphs):
            result["graph"] = graph
            del result["obj_token"]
            del result["rln_token"]
        return results

