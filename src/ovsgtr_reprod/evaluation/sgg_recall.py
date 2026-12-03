from __future__ import annotations

from functools import reduce
from typing import Dict, List, Sequence

import numpy as np
import torch


def _to_numpy(value) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def intersect_2d(rows_a: np.ndarray, rows_b: np.ndarray) -> np.ndarray:
    """Return a boolean matrix where entries mark equal rows from two arrays."""
    if rows_a.shape[1] != rows_b.shape[1]:
        raise ValueError("Input arrays must have the same number of columns.")
    return (rows_a[..., None] == rows_b.T[None, ...]).all(1)


def bbox_overlaps(boxes1: np.ndarray, boxes2: np.ndarray) -> np.ndarray:
    """Compute legacy pixel-inclusive IoU between two xyxy box arrays."""
    boxes1 = boxes1.astype(np.float32)
    boxes2 = boxes2.astype(np.float32)
    if boxes1.size == 0 or boxes2.size == 0:
        return np.zeros((boxes1.shape[0], boxes2.shape[0]), dtype=np.float32)

    lt = np.maximum(boxes1[:, None, :2], boxes2[None, :, :2])
    rb = np.minimum(boxes1[:, None, 2:], boxes2[None, :, 2:])
    wh = np.clip(rb - lt + 1.0, a_min=0, a_max=None)
    inter = wh[..., 0] * wh[..., 1]

    area1 = np.clip(boxes1[:, 2] - boxes1[:, 0] + 1.0, a_min=0, a_max=None) * np.clip(
        boxes1[:, 3] - boxes1[:, 1] + 1.0, a_min=0, a_max=None
    )
    area2 = np.clip(boxes2[:, 2] - boxes2[:, 0] + 1.0, a_min=0, a_max=None) * np.clip(
        boxes2[:, 3] - boxes2[:, 1] + 1.0, a_min=0, a_max=None
    )
    union = area1[:, None] + area2[None, :] - inter
    return inter / union


def triplet(
    relations: np.ndarray,
    classes: np.ndarray,
    boxes: np.ndarray,
    predicate_scores: np.ndarray | None = None,
    class_scores: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Convert relation indices to semantic triplets and paired boxes."""
    sub_id, obj_id, pred_label = relations[:, 0], relations[:, 1], relations[:, 2]
    triplets = np.column_stack((classes[sub_id], pred_label, classes[obj_id]))
    triplet_boxes = np.column_stack((boxes[sub_id], boxes[obj_id]))

    triplet_scores = None
    if predicate_scores is not None and class_scores is not None:
        triplet_scores = np.column_stack((class_scores[sub_id], predicate_scores, class_scores[obj_id]))
    return triplets, triplet_boxes, triplet_scores


def compute_pred_matches(
    gt_triplets: np.ndarray,
    pred_triplets: np.ndarray,
    gt_boxes: np.ndarray,
    pred_boxes: np.ndarray,
    iou_threshold: float,
) -> List[List[int]]:
    """Match predicted triplets to GT triplets using class equality and subject/object IoU."""
    class_matches = intersect_2d(gt_triplets, pred_triplets)
    gt_has_match = class_matches.any(1)
    pred_to_gt: List[List[int]] = [[] for _ in range(pred_boxes.shape[0])]

    for gt_index, gt_box, keep_indices in zip(
        np.where(gt_has_match)[0],
        gt_boxes[gt_has_match],
        class_matches[gt_has_match],
    ):
        candidate_boxes = pred_boxes[keep_indices]
        sub_iou = bbox_overlaps(gt_box[None, :4], candidate_boxes[:, :4])[0]
        obj_iou = bbox_overlaps(gt_box[None, 4:], candidate_boxes[:, 4:])[0]
        matched_candidate_ids = np.where(keep_indices)[0][(sub_iou >= iou_threshold) & (obj_iou >= iou_threshold)]
        for pred_index in matched_candidate_ids:
            pred_to_gt[pred_index].append(int(gt_index))
    return pred_to_gt


def evaluate_sgdet_recall(
    groundtruth: dict,
    prediction_graph: dict,
    ks: Sequence[int] = (20, 50, 100),
    iou_threshold: float = 0.5,
) -> Dict[int, float]:
    """Compute graph-constrained SGDET Recall@K for one image."""
    gt_rels = _to_numpy(groundtruth["edges"]).astype(np.int64)
    if len(gt_rels) == 0:
        return {k: 0.0 for k in ks}

    gt_boxes = _to_numpy(groundtruth["boxes"]).astype(np.float32)
    gt_classes = _to_numpy(groundtruth["labels"]).astype(np.int64)

    pred_rel_inds = _to_numpy(prediction_graph["all_node_pairs"]).astype(np.int64)
    rel_scores = _to_numpy(prediction_graph["all_relation"]).astype(np.float32)
    pred_boxes = _to_numpy(prediction_graph["pred_boxes"]).astype(np.float32)
    pred_classes = _to_numpy(prediction_graph["pred_boxes_class"]).astype(np.int64)
    obj_scores = _to_numpy(prediction_graph["pred_boxes_score"]).astype(np.float32)

    pred_rels = np.column_stack((pred_rel_inds, 1 + rel_scores[:, 1:].argmax(1)))
    pred_scores = rel_scores[:, 1:].max(1)

    gt_triplets, gt_triplet_boxes, _ = triplet(gt_rels, gt_classes, gt_boxes)
    pred_triplets, pred_triplet_boxes, _ = triplet(
        pred_rels,
        pred_classes,
        pred_boxes,
        pred_scores,
        obj_scores,
    )
    pred_to_gt = compute_pred_matches(
        gt_triplets,
        pred_triplets,
        gt_triplet_boxes,
        pred_triplet_boxes,
        iou_threshold,
    )

    recalls: Dict[int, float] = {}
    for k in ks:
        matched_gt = reduce(np.union1d, pred_to_gt[:k]) if pred_to_gt[:k] else np.array([], dtype=np.int64)
        recalls[k] = float(len(matched_gt)) / float(gt_rels.shape[0])
    return recalls


class SGRecallAccumulator:
    """Accumulate per-image SGDET Recall@K values and report their mean."""

    def __init__(self, ks: Sequence[int] = (20, 50, 100)) -> None:
        self.ks = tuple(ks)
        self.values: Dict[int, List[float]] = {k: [] for k in self.ks}

    def update(self, recalls: Dict[int, float]) -> None:
        for k in self.ks:
            self.values[k].append(float(recalls[k]))

    def summarize(self) -> Dict[int, float]:
        return {
            k: float(np.mean(values)) if values else 0.0
            for k, values in self.values.items()
        }

    @property
    def count(self) -> int:
        first_k = self.ks[0]
        return len(self.values[first_k])

