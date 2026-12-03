"""Draw qualitative scene graphs for a closed-set SGDet checkpoint.

The reported model is exp_ft_ctf_from_ep1 (test SGDet R@50 37.28).
Each figure shows the ground-truth graph and the top-scoring predictions
on the same Visual Genome test image.
"""

from __future__ import annotations

import html
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

# Match the certification eval import path before any CUDA or third-party import.
os.environ.pop("PYTHONPATH", None)
os.environ.pop("OVSGTR_REFERENCE_REPO", None)
sys.path[:] = [
    p
    for p in sys.path
    if "/taeheon_ws/OvSGTR" not in p.replace("\\", "/")
    and "/taeheon_ws/ovsgtr_reprod" not in p.replace("\\", "/")
]
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("NVIDIA_TF32_OVERRIDE", "0")

import hydra
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib import font_manager
from matplotlib.patches import Rectangle
from omegaconf import DictConfig, OmegaConf
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import evaluate_official_checkpoint as eval_lib  # noqa: E402
from ovsgtr_reprod.data.vg import build_vg_dataset  # noqa: E402
from ovsgtr_reprod.evaluation.sgg_recall import (  # noqa: E402
    compute_pred_matches,
    evaluate_sgdet_recall,
    triplet,
)
from ovsgtr_reprod.modeling.groundingdino_adapter import build_official_ovsgtr_model  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = (
    "/home/user_cau/ETRI2026/checkpoints/sgg/exp_ft_ctf_from_ep1/"
    "exp_ft_ctf_from_ep1_epoch0002.pth"
)
DEFAULT_OUTPUT = REPO_ROOT / "outputs" / "visualization" / "exp_ft_ctf_from_ep1"
FONT_SOURCE = Path("/home/user_cau/.local/share/fonts/NotoSansKR.ttf")
FONT_CACHE = Path("/tmp/sgg_vis_fonts")

REPORTED_RECALL = {20: 28.21, 50: 37.28, 100: 43.03}
OBJECT_COLORS = [
    "#1d4ed8",
    "#c2410c",
    "#0f766e",
    "#7c3aed",
    "#be123c",
    "#0369a1",
    "#a16207",
    "#4338ca",
    "#047857",
    "#9f1239",
]
HIT_COLOR = "#15803d"
MISS_COLOR = "#dc2626"
UNMATCHED_GT_COLOR = "#64748b"
INK = "#111827"
MUTED = "#4b5563"
PANEL = "#ffffff"
PAGE = "#eef1f4"


def _viz(cfg: DictConfig, key: str, default):
    value = OmegaConf.select(cfg, f"viz.{key}")
    return default if value is None else value


def _ensure_fonts() -> Dict[str, Path]:
    """Noto Sans KR ships as a variable font whose default instance is Thin."""
    FONT_CACHE.mkdir(parents=True, exist_ok=True)
    targets = {"regular": (400, FONT_CACHE / "NotoSansKR-Regular.ttf"), "semibold": (600, FONT_CACHE / "NotoSansKR-SemiBold.ttf")}
    missing = [item for item in targets.values() if not item[1].is_file()]
    if missing:
        if not FONT_SOURCE.is_file():
            raise FileNotFoundError(f"Korean font not found: {FONT_SOURCE}")
        from fontTools.ttLib import TTFont
        from fontTools.varLib import instancer

        for weight, dest in missing:
            font = TTFont(str(FONT_SOURCE))
            instancer.instantiateVariableFont(font, {"wght": weight}, inplace=True)
            font.save(str(dest))
            print("font_instance:", dest, "wght", weight)
    for path in (targets["regular"][1], targets["semibold"][1]):
        font_manager.fontManager.addfont(str(path))
    return {"regular": targets["regular"][1], "semibold": targets["semibold"][1]}


def _font(fonts: Dict[str, Path], size: float, weight: str = "regular"):
    return font_manager.FontProperties(fname=str(fonts[weight]), size=size)


def _nice(name: str) -> str:
    return str(name).replace("_", " ").replace("-", " ")


def _scale_boxes(boxes: np.ndarray, src_wh, dst_wh) -> np.ndarray:
    src_w, src_h = src_wh
    dst_w, dst_h = dst_wh
    if src_w <= 0 or src_h <= 0 or (src_w, src_h) == (dst_w, dst_h):
        return boxes
    scaled = boxes.astype(np.float32).copy()
    scaled[:, 0::2] *= dst_w / float(src_w)
    scaled[:, 1::2] *= dst_h / float(src_h)
    return scaled


def _candidate_pool(dataset, stride: int, limit: int) -> List[int]:
    pool: List[int] = []
    for index in range(0, len(dataset), stride):
        ann = dataset.annotations[index]
        n_rel = len(ann["edges"])
        n_obj = len(ann["boxes"])
        if not (4 <= n_rel <= 7 and 3 <= n_obj <= 12):
            continue
        info = dataset.images[index]
        width = int(info["width"])
        height = int(info["height"])
        ratio = width / max(height, 1)
        if width < 280 or height < 240 or not (0.8 <= ratio <= 1.65):
            continue
        path = Path(info["file_name"])
        if not path.is_file():
            continue
        pool.append(index)
    if len(pool) > limit:
        chosen = np.linspace(0, len(pool) - 1, limit).astype(int)
        pool = [pool[int(i)] for i in chosen]
    return pool


def _graph_arrays(graph: dict):
    pairs = np.asarray(graph["all_node_pairs"]).astype(np.int64)
    relation = np.asarray(graph["all_relation"]).astype(np.float32)
    boxes = np.asarray(graph["pred_boxes"]).astype(np.float32)
    classes = np.asarray(graph["pred_boxes_class"]).astype(np.int64)
    obj_scores = np.asarray(graph["pred_boxes_score"]).astype(np.float32)
    return pairs, relation, boxes, classes, obj_scores


def _prediction_rows(graph: dict, pred_names: Sequence[str], class_names: Sequence[str]):
    pairs, relation, boxes, classes, obj_scores = _graph_arrays(graph)
    if pairs.size == 0 or boxes.shape[0] <= 1 or relation.shape[0] == 0:
        return [], boxes, classes, obj_scores
    predicate_ids = 1 + relation[:, 1:].argmax(axis=1)
    predicate_scores = relation[:, 1:].max(axis=1)
    triplet_scores = predicate_scores * obj_scores[pairs[:, 0]] * obj_scores[pairs[:, 1]]
    rows = []
    for rank, (sub_id, obj_id, pred_id, score) in enumerate(
        zip(pairs[:, 0], pairs[:, 1], predicate_ids, triplet_scores)
    ):
        if sub_id < 0 or obj_id < 0 or sub_id >= len(classes) or obj_id >= len(classes):
            continue
        pred_name = pred_names[int(pred_id)] if int(pred_id) < len(pred_names) else str(int(pred_id))
        rows.append(
            {
                "rank": rank,
                "sub": int(sub_id),
                "obj": int(obj_id),
                "predicate_id": int(pred_id),
                "predicate": _nice(pred_name),
                "score": float(score),
                "sub_name": _nice(class_names[int(classes[sub_id])]),
                "obj_name": _nice(class_names[int(classes[obj_id])]),
            }
        )
    return rows, boxes, classes, obj_scores


def _match_displayed(groundtruth: dict, graph: dict, topk: int):
    """Match top-k predictions with the same SGDet rule used by Recall@K."""
    gt_rels = np.asarray(groundtruth["edges"]).astype(np.int64)
    gt_boxes = np.asarray(groundtruth["boxes"]).astype(np.float32)
    gt_classes = np.asarray(groundtruth["labels"]).astype(np.int64)
    pairs, relation, boxes, classes, obj_scores = _graph_arrays(graph)
    if gt_rels.size == 0 or pairs.size == 0 or boxes.shape[0] == 0:
        return [[] for _ in range(topk)]
    pred_rels = np.column_stack((pairs, 1 + relation[:, 1:].argmax(1)))
    pred_scores = relation[:, 1:].max(1)
    gt_triplets, gt_triplet_boxes, _ = triplet(gt_rels, gt_classes, gt_boxes)
    pred_triplets, pred_triplet_boxes, _ = triplet(pred_rels, classes, boxes, pred_scores, obj_scores)
    pred_to_gt = compute_pred_matches(
        gt_triplets,
        pred_triplets,
        gt_triplet_boxes,
        pred_triplet_boxes,
        iou_threshold=0.5,
    )
    return pred_to_gt


def _select_examples(scored: List[dict], num_images: int) -> List[dict]:
    eligible = [item for item in scored if item["display_hits"] >= 1]
    eligible.sort(key=lambda item: (item["display_hits"], item["recall"][50], -item["n_gt"]), reverse=True)
    selected: List[dict] = []
    selected_ids = set()
    used_predicates: Dict[str, int] = {}

    def _take(min_hits: int, predicate_cap: int) -> None:
        for item in eligible:
            if len(selected) >= num_images:
                return
            if item["image_id"] in selected_ids or item["display_hits"] < min_hits:
                continue
            predicate = item["dominant_predicate"]
            if used_predicates.get(predicate, 0) >= predicate_cap:
                continue
            selected.append(item)
            selected_ids.add(item["image_id"])
            used_predicates[predicate] = used_predicates.get(predicate, 0) + 1

    _take(min_hits=2, predicate_cap=1)
    _take(min_hits=2, predicate_cap=2)
    _take(min_hits=1, predicate_cap=2)
    for item in eligible:
        if len(selected) >= num_images:
            break
        if item["image_id"] not in selected_ids:
            selected.append(item)
            selected_ids.add(item["image_id"])
    return selected


def _local_objects(relations: Sequence[dict], boxes: np.ndarray, names: Sequence[str], scores: Optional[np.ndarray]):
    order: List[int] = []
    for rel in relations:
        for key in ("sub", "obj"):
            node = int(rel[key])
            if node not in order:
                order.append(node)
    remap = {node: local for local, node in enumerate(order)}
    local_boxes = boxes[order] if order else np.zeros((0, 4), dtype=np.float32)
    local_names = [names[node] for node in order]
    local_scores = None if scores is None else [float(scores[node]) for node in order]
    local_rels = []
    for rel in relations:
        copied = dict(rel)
        copied["sub"] = remap[int(rel["sub"])]
        copied["obj"] = remap[int(rel["obj"])]
        local_rels.append(copied)
    return local_boxes, local_names, local_scores, local_rels


def _arc_midpoint(p0, p1, rad: float):
    x1, y1 = p0
    x2, y2 = p1
    dx, dy = x2 - x1, y2 - y1
    mid_x = (x1 + x2) / 2.0 + 0.5 * rad * dy
    mid_y = (y1 + y2) / 2.0 - 0.5 * rad * dx
    return mid_x, mid_y


def _draw_arrow(ax, p0, p1, rad: float, color: str) -> None:
    styles = ((5.2, "white", 3), (2.15, color, 4))
    for width, stroke, zorder in styles:
        ax.annotate(
            "",
            xy=p1,
            xytext=p0,
            arrowprops={
                "arrowstyle": "-|>",
                "color": stroke,
                "lw": width,
                "connectionstyle": f"arc3,rad={rad}",
                "shrinkA": 14,
                "shrinkB": 14,
                "mutation_scale": 13,
            },
            zorder=zorder,
        )


def _rects_overlap(a, b, pad: float = 2.0) -> bool:
    return not (a[2] + pad < b[0] or b[2] + pad < a[0] or a[3] + pad < b[1] or b[3] + pad < a[1])


def _place_chip(anchor_x: float, anchor_y: float, chip_w: float, chip_h: float, bounds, occupied) -> tuple:
    width, height = bounds
    candidates = [
        (anchor_x, anchor_y),
        (anchor_x, anchor_y - chip_h - 4),
        (anchor_x, anchor_y + chip_h + 4),
        (anchor_x + chip_w * 0.35, anchor_y),
        (anchor_x, anchor_y + 2 * (chip_h + 4)),
    ]
    fallback = None
    for raw_x, raw_y in candidates:
        x = min(max(0.0, raw_x), max(0.0, width - chip_w))
        y = min(max(0.0, raw_y), max(0.0, height - chip_h))
        rect = (x, y, x + chip_w, y + chip_h)
        if fallback is None:
            fallback = rect
        if all(not _rects_overlap(rect, other) for other in occupied):
            occupied.append(rect)
            return rect
    occupied.append(fallback)
    return fallback


def _draw_scene(ax, image: np.ndarray, boxes: np.ndarray, names: Sequence[str], scores, relations, fonts, px_per_pt: float) -> None:
    height, width = image.shape[:2]
    ax.imshow(image)
    ax.set_xlim(-0.5, width - 0.5)
    ax.set_ylim(height - 0.5, -0.5)
    ax.axis("off")
    centers = []
    for index, box in enumerate(boxes):
        x1, y1, x2, y2 = [float(v) for v in box]
        centers.append(((x1 + x2) / 2.0, (y1 + y2) / 2.0))
        color = OBJECT_COLORS[index % len(OBJECT_COLORS)]
        ax.add_patch(Rectangle((x1, y1), max(1.0, x2 - x1), max(1.0, y2 - y1), fill=True, fc=color, ec="none", alpha=0.10, zorder=2))
        ax.add_patch(Rectangle((x1, y1), max(1.0, x2 - x1), max(1.0, y2 - y1), fill=False, ec="white", lw=3.2, zorder=3))
        ax.add_patch(Rectangle((x1, y1), max(1.0, x2 - x1), max(1.0, y2 - y1), fill=False, ec=color, lw=1.7, zorder=4))

    pair_seen: Dict[tuple, int] = {}
    badge_centers: List[tuple] = []
    for rel_index, rel in enumerate(relations):
        key = tuple(sorted((rel["sub"], rel["obj"])))
        seen = pair_seen.get(key, 0)
        pair_seen[key] = seen + 1
        sign = 1.0 if rel["sub"] <= rel["obj"] else -1.0
        rad = sign * (0.18 + 0.12 * seen)
        color = rel["color"]
        p0 = centers[rel["sub"]]
        p1 = centers[rel["obj"]]
        _draw_arrow(ax, p0, p1, rad, color)
        label_x, label_y = _arc_midpoint(p0, p1, rad)
        for _shift in range(6):
            if all((label_x - ox) ** 2 + (label_y - oy) ** 2 >= 28.0 ** 2 for ox, oy in badge_centers):
                break
            label_y += 16 if rel_index % 2 == 0 else -16
        badge_centers.append((label_x, label_y))
        ax.text(
            label_x,
            label_y,
            str(rel_index + 1),
            fontproperties=_font(fonts, 8.0, "semibold"),
            color="white",
            ha="center",
            va="center",
            zorder=6,
            bbox={"boxstyle": "circle,pad=0.22", "fc": color, "ec": "white", "lw": 0.8},
        )

    occupied = []
    chip_h = max(16.0, 8.2 * px_per_pt * 1.55)
    for index, (box, name) in enumerate(zip(boxes, names)):
        color = OBJECT_COLORS[index % len(OBJECT_COLORS)]
        x1, y1, x2, y2 = [float(v) for v in box]
        caption = f"{index + 1}  {name}"
        if scores is not None:
            caption += f"  {scores[index]:.2f}"
        chip_w = max(36.0, 8.0 * px_per_pt * 0.58 * len(caption))
        rect = _place_chip(x1 + 2, y1 + 2, chip_w, chip_h, (width, height), occupied)
        ax.text(
            rect[0],
            rect[1],
            caption,
            fontproperties=_font(fonts, 8.0, "semibold"),
            color="white",
            ha="left",
            va="top",
            zorder=7,
            clip_on=True,
            bbox={"boxstyle": "round,pad=0.16", "fc": color, "ec": "white", "lw": 0.6, "alpha": 0.95},
        )


def _draw_relation_list(ax, rows: Sequence[dict], fonts, empty_text: str) -> None:
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_facecolor(PANEL)
    if not rows:
        ax.text(0.03, 0.5, empty_text, fontproperties=_font(fonts, 11), color=MUTED, va="center")
        return
    top = 0.9
    gap = 0.78 / max(len(rows), 1)
    for index, row in enumerate(rows):
        y = top - index * gap
        ax.plot([0.012, 0.012], [y - 0.02, y + 0.02], color=row["color"], lw=6, solid_capstyle="butt", clip_on=False)
        ax.text(
            0.035,
            y,
            str(index + 1),
            fontproperties=_font(fonts, 11, "semibold"),
            color=row["color"],
            va="center",
            ha="left",
        )
        ax.text(
            0.075,
            y,
            row["text"],
            fontproperties=_font(fonts, 10.5),
            color=INK,
            va="center",
            ha="left",
        )
        ax.text(
            0.985,
            y,
            row["tag"],
            fontproperties=_font(fonts, 10, "semibold"),
            color=row["color"],
            va="center",
            ha="right",
        )


def _render_figure(sample: dict, fonts: Dict[str, Path], output_path: Path, topk: int) -> None:
    image = np.asarray(sample["image"])
    height, width = image.shape[:2]
    aspect = width / max(height, 1)
    n_lines = max(len(sample["gt_relations"]), len(sample["pred_relations"]), 1)
    column_w = min(7.1, max(5.4, 5.2 * min(aspect, 1.35)))
    image_in = min(6.5, max(4.5, column_w / max(aspect, 0.62)))
    text_in = min(3.4, max(1.85, 0.46 + 0.34 * n_lines))
    header_in = 0.92
    label_in = 0.42
    footer_in = 0.46
    fig_h = header_in + label_in + image_in + text_in + footer_in
    header_frac = header_in / fig_h
    label_frac = label_in / fig_h
    footer_frac = footer_in / fig_h
    wspace = 0.05
    side_pad = 0.018
    fig_w = column_w * (2.0 + wspace) / (1.0 - 2.0 * side_pad)
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=150, facecolor=PAGE)
    fig.patches.append(
        plt.Rectangle((0, 1 - header_frac), 1, header_frac, transform=fig.transFigure, color="#111827", zorder=0, clip_on=False)
    )
    title_font = _font(fonts, 16, "semibold")
    sub_font = _font(fonts, 10.5)
    fig.text(
        0.024,
        1 - header_frac * 0.38,
        f"exp_ft_ctf_from_ep1    이미지 {sample['image_id']}",
        fontproperties=title_font,
        color="white",
        va="center",
    )
    recall = sample["recall"]
    fig.text(
        0.976,
        1 - header_frac * 0.34,
        f"테스트 평균  R@50  {REPORTED_RECALL[50]:.2f}",
        fontproperties=sub_font,
        color="#d1d5db",
        va="center",
        ha="right",
    )
    fig.text(
        0.976,
        1 - header_frac * 0.72,
        f"이 이미지  R@20 {recall[20] * 100:.1f}    R@50 {recall[50] * 100:.1f}    R@100 {recall[100] * 100:.1f}",
        fontproperties=sub_font,
        color="white",
        va="center",
        ha="right",
    )
    px_per_pt = (height / image_in) / 72.0

    grid = fig.add_gridspec(
        2,
        2,
        height_ratios=[image_in, text_in],
        left=side_pad,
        right=1 - side_pad,
        top=1 - header_frac - label_frac,
        bottom=footer_frac + 0.008,
        wspace=wspace,
        hspace=0.10,
    )
    panels = (
        ("정답", sample["gt_boxes"], sample["gt_names"], None, sample["gt_relations"], "정답 관계가 없습니다."),
        (
            f"예측  상위 {topk}",
            sample["pred_boxes"],
            sample["pred_names"],
            sample["pred_scores"],
            sample["pred_relations"],
            "예측 관계가 없습니다.",
        ),
    )
    for column, (heading, boxes, names, scores, relations, empty_text) in enumerate(panels):
        image_ax = fig.add_subplot(grid[0, column])
        list_ax = fig.add_subplot(grid[1, column])
        _draw_scene(image_ax, image, boxes, names, scores, relations, fonts, px_per_pt)
        panel_pos = image_ax.get_position()
        fig.text(
            panel_pos.x0,
            1 - header_frac - label_frac * 0.58,
            heading,
            fontproperties=_font(fonts, 14, "semibold"),
            color=INK,
            va="center",
            ha="left",
        )
        _draw_relation_list(list_ax, relations, fonts, empty_text)

    fig.text(
        0.02,
        footer_frac * 0.38,
        "화살표 번호는 아래 목록과 같다.  초록은 화면에 그린 상위 예측이 정답 triplet과 맞고 IoU가 0.5 이상인 경우,  빨강은 불일치,  회색은 그 상위 예측에서 놓친 정답.  "
        "제목의 R@K는 상위 K개 전체 기준이라 그림보다 높을 수 있다.",
        fontproperties=_font(fonts, 8.5),
        color=MUTED,
        va="center",
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _relation_view(rel: dict, color: str, tag: str, with_score: bool) -> dict:
    copied = dict(rel)
    copied["color"] = color
    copied["tag"] = tag
    copied["text"] = ""
    copied["with_score"] = with_score
    return copied


def _dedupe_relations(relations: Sequence[dict]) -> List[dict]:
    kept: Dict[tuple, dict] = {}
    order = []
    rank = {"재현": 2, "일치": 2, "미재현": 1, "불일치": 1}
    for rel in relations:
        key = (int(rel["sub"]), int(rel["obj"]), rel["predicate"])
        if key not in kept:
            kept[key] = rel
            order.append(key)
            continue
        if rank.get(rel["tag"], 0) > rank.get(kept[key]["tag"], 0):
            kept[key] = rel
    return [kept[key] for key in order]


def _refresh_relation_text(relations: Sequence[dict]) -> None:
    for rel in relations:
        text = f"{rel['sub'] + 1} {rel['sub_name']}   →   {rel['predicate']}   →   {rel['obj'] + 1} {rel['obj_name']}"
        if rel.get("with_score") and rel.get("score") is not None:
            text += f"     {rel['score']:.2f}"
        rel["text"] = text


def _build_sample(dataset, index: int, result: dict, topk: int) -> dict:
    info = dataset.images[index]
    image = Image.open(info["file_name"]).convert("RGB")
    gt_boxes_t, gt_labels_t, gt_edges_t = dataset.get_groundtruth(index)
    groundtruth = {"boxes": gt_boxes_t, "labels": gt_labels_t, "edges": gt_edges_t}
    graph = result["graph"]
    recalls = evaluate_sgdet_recall(groundtruth, graph)
    pred_to_gt = _match_displayed(groundtruth, graph, topk=max(topk, 1))

    ann_wh = (int(info["width"]), int(info["height"]))
    image_wh = image.size
    gt_boxes = _scale_boxes(gt_boxes_t.numpy(), ann_wh, image_wh)
    gt_labels = gt_labels_t.numpy().astype(np.int64)
    gt_edges = gt_edges_t.numpy().astype(np.int64)
    class_names = dataset.ind_to_classes
    pred_names = dataset.ind_to_predicates

    pred_rows, pred_boxes, pred_classes, pred_obj_scores = _prediction_rows(graph, pred_names, class_names)
    pred_boxes = _scale_boxes(pred_boxes, ann_wh, image_wh) if len(pred_boxes) else pred_boxes
    displayed_pred = pred_rows[:topk]
    matched_gt = set()
    for row in displayed_pred:
        hits = pred_to_gt[row["rank"]] if row["rank"] < len(pred_to_gt) else []
        row["hit"] = len(hits) > 0
        matched_gt.update(int(gt_index) for gt_index in hits)

    gt_relations = []
    for gt_index, (sub_id, obj_id, pred_id) in enumerate(gt_edges.tolist()):
        hit = gt_index in matched_gt
        gt_relations.append(
            _relation_view(
                {
                    "sub": int(sub_id),
                    "obj": int(obj_id),
                    "predicate": _nice(pred_names[int(pred_id)]),
                    "sub_name": _nice(class_names[int(gt_labels[sub_id])]),
                    "obj_name": _nice(class_names[int(gt_labels[obj_id])]),
                    "score": None,
                },
                HIT_COLOR if hit else UNMATCHED_GT_COLOR,
                "재현" if hit else "미재현",
                with_score=False,
            )
        )
    pred_relations = [
        _relation_view(row, HIT_COLOR if row["hit"] else MISS_COLOR, "일치" if row["hit"] else "불일치", with_score=True)
        for row in displayed_pred
    ]
    gt_draw_boxes, gt_draw_names, _, gt_draw_rels = _local_objects(
        gt_relations, gt_boxes, [_nice(class_names[int(label)]) for label in gt_labels], None
    )
    pred_name_list = [_nice(class_names[int(label)]) for label in pred_classes] if len(pred_classes) else []
    pred_draw_boxes, pred_draw_names, pred_draw_scores, pred_draw_rels = _local_objects(
        pred_relations, pred_boxes, pred_name_list, pred_obj_scores
    )
    gt_draw_rels = _dedupe_relations(gt_draw_rels)
    pred_draw_rels = _dedupe_relations(pred_draw_rels)
    _refresh_relation_text(gt_draw_rels)
    _refresh_relation_text(pred_draw_rels)

    dominant = "none"
    if displayed_pred:
        counts: Dict[str, int] = {}
        for row in displayed_pred:
            counts[row["predicate"]] = counts.get(row["predicate"], 0) + 1
        dominant = max(counts, key=counts.get)

    return {
        "index": index,
        "image_id": int(info["image_id"]),
        "image": image,
        "n_gt": int(len(gt_edges)),
        "n_pred_total": int(len(pred_rows)),
        "display_hits": int(sum(1 for rel in pred_draw_rels if rel["tag"] == "일치")),
        "dominant_predicate": dominant,
        "recall": recalls,
        "gt_boxes": gt_draw_boxes,
        "gt_names": gt_draw_names,
        "gt_relations": gt_draw_rels,
        "pred_boxes": pred_draw_boxes,
        "pred_names": pred_draw_names,
        "pred_scores": pred_draw_scores,
        "pred_relations": pred_draw_rels,
    }


def _write_gallery(output_dir: Path, records: Sequence[dict], checkpoint: str, topk: int) -> None:
    cards = []
    for record in records:
        recall = record["recall"]
        cards.append(
            f"""
            <article>
              <img src="{html.escape(record['file'])}" alt="image {record['image_id']}">
              <div class="meta">
                <strong>이미지 {record['image_id']}</strong>
                <span>R@20 {recall['R@20'] * 100:.1f} · R@50 {recall['R@50'] * 100:.1f} · R@100 {recall['R@100'] * 100:.1f}</span>
                <span>상위 {topk}개 중 일치 {record['display_hits']}개 · 정답 관계 {record['n_gt']}개</span>
              </div>
            </article>
            """
        )
    page = f"""<!DOCTYPE html>
<html lang="ko">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>exp_ft_ctf_from_ep1 scene graph</title>
  <style>
    :root {{ color-scheme: light; }}
    body {{
      margin: 0;
      background: #f4f6f8;
      color: #111827;
      font-family: "Noto Sans KR", "Apple SD Gothic Neo", sans-serif;
    }}
    header {{
      background: #111827;
      color: white;
      padding: 28px 32px 22px;
    }}
    header p, .note {{ color: #d1d5db; }}
    main {{ max-width: 1280px; margin: 0 auto; padding: 28px 24px 64px; }}
    article {{
      background: white;
      border: 1px solid #e5e7eb;
      border-radius: 12px;
      margin: 0 0 28px;
      overflow: hidden;
    }}
    img {{ display: block; width: 100%; height: auto; }}
    .meta {{
      display: flex;
      gap: 18px;
      flex-wrap: wrap;
      padding: 14px 16px 16px;
      color: #374151;
    }}
    .note {{ max-width: 860px; line-height: 1.55; }}
  </style>
</head>
<body>
  <header>
    <h1>exp_ft_ctf_from_ep1 장면 그래프</h1>
    <p class="note">Visual Genome test SGDet R@20 {REPORTED_RECALL[20]:.2f} / R@50 {REPORTED_RECALL[50]:.2f} / R@100 {REPORTED_RECALL[100]:.2f}. 아래 그림은 관계가 4–7개인 테스트 이미지 가운데 상위 {topk}개 예측이 정답을 일부 맞힌 예시입니다. 데이터셋 평균 점수는 14,700장 기준입니다.</p>
    <p class="note">체크포인트 {html.escape(checkpoint)}</p>
  </header>
  <main>
    {''.join(cards)}
  </main>
</body>
</html>
"""
    (output_dir / "index.html").write_text(page, encoding="utf-8")


def _to_cpu(value):
    if torch.is_tensor(value):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: _to_cpu(item) for key, item in value.items()}
    return value


def _run_inference(cfg: DictConfig, dataset, indices: Sequence[int], device: torch.device):
    model, _criterion, official_postprocessors = build_official_ovsgtr_model(cfg)
    checkpoint = str(_viz(cfg, "checkpoint", DEFAULT_CHECKPOINT))
    _checkpoint, load_result = eval_lib._load_model_checkpoint(model, checkpoint)
    print("checkpoint:", checkpoint)
    print("missing_keys:", len(load_result.missing_keys), "unexpected_keys:", len(load_result.unexpected_keys))
    model.to(device).eval()
    postprocessor = eval_lib._build_postprocessor(cfg, model, official_postprocessors, dataset, device)
    if hasattr(postprocessor, "reset_tda_state"):
        postprocessor.reset_tda_state()

    from groundingdino.util.misc import nested_tensor_from_tensor_list  # noqa: WPS433

    results = {}
    for step, index in enumerate(indices, start=1):
        image, target = dataset[index]
        samples = nested_tensor_from_tensor_list([image]).to(device)
        target = {key: eval_lib._move_to_device(value, device) for key, value in target.items()}
        target_sizes = target["orig_size"].view(1, 2)
        with torch.no_grad(), torch.cuda.amp.autocast(enabled=bool(cfg.eval.amp) and device.type == "cuda"):
            outputs = model(samples, [target])
            prediction = postprocessor(outputs, target_sizes)[0]
        results[index] = _to_cpu(prediction)
        print(f"infer {step}/{len(indices)} index={index} image_id={dataset.images[index]['image_id']}")
    return results, checkpoint


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    eval_lib._set_eval_seed(int(cfg.train.seed))
    fonts = _ensure_fonts()
    output_dir = Path(str(_viz(cfg, "output_dir", DEFAULT_OUTPUT))).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    topk = int(_viz(cfg, "topk", 6))
    num_images = int(_viz(cfg, "num_images", 6))
    stride = int(_viz(cfg, "stride", 30))
    pool_limit = int(_viz(cfg, "pool_limit", 48))

    device = eval_lib._device(str(cfg.eval.device))
    print("device:", device)
    dataset = build_vg_dataset(cfg, split=cfg.dataset.image_set_eval)
    pool = _candidate_pool(dataset, stride=stride, limit=pool_limit)
    print("candidate_pool:", len(pool))
    if not pool:
        raise RuntimeError("No visualization candidates matched the relation and image-size filter.")

    checkpoint = str(_viz(cfg, "checkpoint", DEFAULT_CHECKPOINT))
    cache_path = Path("/tmp/sgg_vis_ep1_cache.pt")
    cache_key = {"checkpoint": checkpoint, "indices": [int(index) for index in pool], "seed": int(cfg.train.seed)}
    predictions = None
    if cache_path.is_file():
        cached = torch.load(cache_path, map_location="cpu")
        if cached.get("key") == cache_key:
            predictions = cached["predictions"]
            checkpoint = cached["checkpoint"]
            print("loaded inference cache:", len(predictions))
    if predictions is None:
        predictions, checkpoint = _run_inference(cfg, dataset, pool, device)
        torch.save({"key": cache_key, "predictions": predictions, "checkpoint": checkpoint}, cache_path)
    scored = []
    for index in pool:
        sample = _build_sample(dataset, index, predictions[index], topk=topk)
        print(
            f"score image_id={sample['image_id']} gt={sample['n_gt']} "
            f"hits@{topk}={sample['display_hits']} "
            f"R@50={sample['recall'][50] * 100:.1f} pred={sample['dominant_predicate']}"
        )
        scored.append(sample)

    selected = _select_examples(scored, num_images=num_images)
    if not selected:
        raise RuntimeError("Inference finished, but no image had a displayable relation match.")

    manifest = []
    for sample in selected:
        filename = f"{sample['image_id']}.png"
        _render_figure(sample, fonts, output_dir / filename, topk=topk)
        record = {
            "image_id": sample["image_id"],
            "dataset_index": sample["index"],
            "file": filename,
            "n_gt": sample["n_gt"],
            "display_hits": sample["display_hits"],
            "dominant_predicate": sample["dominant_predicate"],
            "recall": {f"R@{k}": float(v) for k, v in sample["recall"].items()},
            "predictions": [
                {
                    "subject": rel["sub_name"],
                    "predicate": rel["predicate"],
                    "object": rel["obj_name"],
                    "score": rel["score"],
                    "matched": rel["tag"] == "일치",
                }
                for rel in sample["pred_relations"]
            ],
        }
        manifest.append(record)
        print("saved:", output_dir / filename)

    (output_dir / "manifest.json").write_text(
        json.dumps(
            {
                "checkpoint": checkpoint,
                "split": cfg.dataset.image_set_eval,
                "reported_test_recall_percent": REPORTED_RECALL,
                "topk": topk,
                "images": manifest,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    _write_gallery(output_dir, manifest, checkpoint, topk)
    print("gallery:", output_dir / "index.html")


if __name__ == "__main__":
    main()
