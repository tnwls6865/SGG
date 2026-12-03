import json
import random
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Tuple

import h5py
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from ovsgtr_reprod.data.transforms import build_eval_transform
from ovsgtr_reprod.utils.box_ops import pairwise_iou


BOX_SCALE = 1024
PREDICATE_BACKGROUND = "[UNK]"
CORRUPTED_IMAGES = {"1592.jpg", "1722.jpg", "4616.jpg", "4617.jpg"}


def preprocess_caption(text: str) -> str:
    text = text.lower().strip()
    return text if text.endswith(".") else text + "."


def load_info(dict_file: str) -> Tuple[List[str], List[str]]:
    with open(dict_file, "r") as f:
        info = json.load(f)

    label_to_idx = dict(info["label_to_idx"])
    predicate_to_idx = dict(info["predicate_to_idx"])
    label_to_idx["__background__"] = 0
    predicate_to_idx["__background__"] = 0

    classes = sorted(label_to_idx, key=label_to_idx.get)
    predicates = sorted(predicate_to_idx, key=predicate_to_idx.get)
    if predicates[0] == "__background__":
        predicates[0] = PREDICATE_BACKGROUND
    return classes, predicates


def load_image_filenames(img_dir: str, image_file: str) -> Tuple[List[str], List[dict]]:
    with open(image_file, "r") as f:
        image_data = json.load(f)

    filenames: List[str] = []
    image_info: List[dict] = []
    img_root = Path(img_dir)
    for item in image_data:
        filename = f"{item['image_id']}.jpg"
        if filename in CORRUPTED_IMAGES:
            continue
        path = img_root / filename
        if path.exists():
            copied = dict(item)
            copied["file_name"] = str(path)
            copied["id"] = copied["image_id"]
            filenames.append(str(path))
            image_info.append(copied)
    return filenames, image_info


def _cxcywh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
    xyxy = boxes.copy()
    xyxy[:, :2] = boxes[:, :2] - boxes[:, 2:] / 2.0
    xyxy[:, 2:] = xyxy[:, :2] + boxes[:, 2:]
    return xyxy


def load_graphs(
    roidb_file: str,
    split: str,
    roidb_key: str = "split",
    num_im: int = -1,
    num_val_im: int = 5000,
    filter_empty_rels: bool = True,
) -> Tuple[np.ndarray, List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
    split_value = 2 if split == "test" else 0
    with h5py.File(roidb_file, "r") as roi_h5:
        data_split = roi_h5[roidb_key][:]
        keep = data_split == split_value
        keep &= roi_h5["img_to_first_box"][:] >= 0
        if filter_empty_rels:
            keep &= roi_h5["img_to_first_rel"][:] >= 0

        image_indices = np.where(keep)[0]
        if num_im > -1:
            image_indices = image_indices[:num_im]
        if num_val_im > 0:
            if split == "val":
                image_indices = image_indices[:num_val_im]
            elif split == "train":
                image_indices = image_indices[num_val_im:]

        split_mask = np.zeros_like(data_split, dtype=bool)
        split_mask[image_indices] = True

        labels = roi_h5["labels"][:, 0]
        boxes_1024 = _cxcywh_to_xyxy(roi_h5[f"boxes_{BOX_SCALE}"][:])
        relationships = roi_h5["relationships"][:]
        predicates = roi_h5["predicates"][:, 0]

        first_box = roi_h5["img_to_first_box"][split_mask]
        last_box = roi_h5["img_to_last_box"][split_mask]
        first_rel = roi_h5["img_to_first_rel"][split_mask]
        last_rel = roi_h5["img_to_last_rel"][split_mask]

        per_image_boxes: List[np.ndarray] = []
        per_image_labels: List[np.ndarray] = []
        per_image_edges: List[np.ndarray] = []
        for box_start, box_end, rel_start, rel_end in zip(first_box, last_box, first_rel, last_rel):
            boxes_i = boxes_1024[box_start: box_end + 1]
            labels_i = labels[box_start: box_end + 1]
            if rel_start >= 0:
                pair_indices = relationships[rel_start: rel_end + 1] - box_start
                pred_i = predicates[rel_start: rel_end + 1]
                edges_i = np.column_stack([pair_indices, pred_i]).astype(np.int64)
            else:
                edges_i = np.zeros((0, 3), dtype=np.int64)

            per_image_boxes.append(boxes_i)
            per_image_labels.append(labels_i.astype(np.int64))
            per_image_edges.append(edges_i)

    return split_mask, per_image_boxes, per_image_labels, per_image_edges


class VGDataset(Dataset):
    def __init__(
        self,
        split: str,
        img_dir: str,
        roidb_file: str,
        dict_file: str,
        image_file: str,
        transforms=None,
        roidb_key: str = "split",
        filter_duplicate_rels: bool = True,
        max_objects: int = 100,
        use_text_labels: bool = True,
    ) -> None:
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Unsupported VG split: {split}")
        self.split = split
        self.transforms = transforms
        self.filter_duplicate_rels = filter_duplicate_rels and split == "train"
        self.max_objects = max_objects
        self.use_text_labels = use_text_labels

        self.ind_to_classes, self.ind_to_predicates = load_info(dict_file)
        self.name2classes = OrderedDict(
            (name, idx) for idx, name in enumerate(self.ind_to_classes) if name != "__background__"
        )
        self.name2predicates = {name: idx for idx, name in enumerate(self.ind_to_predicates)}

        split_mask, boxes, labels, edges = load_graphs(
            roidb_file=roidb_file,
            split=split,
            roidb_key=roidb_key,
        )
        filenames, image_info = load_image_filenames(img_dir, image_file)
        selected_image_info = [image_info[i] for i in np.where(split_mask)[0]]
        if len(selected_image_info) != len(boxes):
            raise RuntimeError("Image metadata and graph annotations are misaligned.")

        self.images = selected_image_info
        self.ids = [item["image_id"] for item in self.images]
        self.annotations = [
            {"image_id": item["image_id"], "boxes": box, "labels": label, "edges": edge}
            for item, box, label, edge in zip(self.images, boxes, labels, edges)
        ]

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int):
        image_info = self.images[index]
        image = Image.open(image_info["file_name"]).convert("RGB")
        boxes, labels, edges = self.get_groundtruth(index)

        if self.filter_duplicate_rels and len(edges) > 0:
            grouped: Dict[Tuple[int, int], List[int]] = {}
            for sub_id, obj_id, pred_id in edges.tolist():
                grouped.setdefault((sub_id, obj_id), []).append(pred_id)
            edges = torch.tensor(
                [[sub_id, obj_id, random.choice(pred_ids)] for (sub_id, obj_id), pred_ids in grouped.items()],
                dtype=torch.int64,
            )

        target = {
            "boxes": boxes,
            "labels": labels,
            "edges": edges,
            "image_id": image_info["image_id"],
            "orig_size": torch.tensor([int(image_info["height"]), int(image_info["width"])], dtype=torch.int64),
            "iscrowd": torch.zeros(len(boxes), dtype=torch.float32),
        }
        if self.use_text_labels:
            self._add_text_targets(target)

        if self.transforms is not None:
            image, target = self.transforms(image, target)
        return image, target

    def get_groundtruth(self, index: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        image_info = self.images[index]
        ann = self.annotations[index]
        boxes = np.asarray(ann["boxes"], dtype=np.float32)
        labels = np.asarray(ann["labels"], dtype=np.int64)
        edges = np.asarray(ann["edges"], dtype=np.int64)

        if len(boxes) > self.max_objects:
            chosen = np.random.choice(np.arange(len(boxes)), self.max_objects, replace=False)
            remap = {old_id: new_id for new_id, old_id in enumerate(chosen.tolist())}
            edges = np.asarray(
                [[remap[s], remap[o], p] for s, o, p in edges.tolist() if s in remap and o in remap],
                dtype=np.int64,
            )
            boxes = boxes[chosen]
            labels = labels[chosen]

        scale = max(float(image_info["width"]), float(image_info["height"])) / BOX_SCALE
        boxes_t = torch.as_tensor(boxes * scale, dtype=torch.float32)
        labels_t = torch.as_tensor(labels, dtype=torch.int64)
        edges_t = torch.as_tensor(edges.reshape(-1, 3), dtype=torch.int64)
        return self._merge_duplicate_entities(boxes_t, labels_t, edges_t)

    def _merge_duplicate_entities(
        self,
        boxes: torch.Tensor,
        labels: torch.Tensor,
        edges: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if len(boxes) == 0:
            return boxes, labels, edges

        same_class = labels[:, None] == labels[None, :]
        matched = (pairwise_iou(boxes, boxes) > 0.9) & same_class
        kept_ids: List[int] = []
        old_to_new: Dict[int, int] = {}
        for old_id in range(len(boxes)):
            duplicate_ids = torch.nonzero(matched[old_id], as_tuple=False).flatten().tolist()
            if len(duplicate_ids) > 0:
                kept_ids.append(old_id)
                new_id = len(kept_ids) - 1
                for duplicate_id in duplicate_ids:
                    old_to_new[duplicate_id] = new_id
                matched[:, duplicate_ids] = False

        remapped_edges = []
        for sub_id, obj_id, pred_id in edges.tolist():
            remapped_edges.append([old_to_new[sub_id], old_to_new[obj_id], pred_id])

        return (
            boxes[kept_ids],
            labels[kept_ids],
            torch.as_tensor(remapped_edges, dtype=torch.int64),
        )

    def _add_text_targets(self, target: dict) -> None:
        gt_names = [self.ind_to_classes[int(label)] for label in target["labels"].tolist()]
        relations = []
        rel_names = []
        for sub_id, obj_id, pred_id in target["edges"].tolist():
            predicate = self.ind_to_predicates[int(pred_id)]
            relations.append((gt_names[sub_id], gt_names[obj_id], predicate))
            rel_names.append(predicate)

        all_object_names = self.ind_to_classes[1:]
        all_predicate_names = self.ind_to_predicates[1:]
        if self.split == "train":
            all_object_names = list(all_object_names)
            all_predicate_names = list(all_predicate_names)
            random.shuffle(all_object_names)
            random.shuffle(all_predicate_names)

        target["gt_names"] = gt_names
        target["relations"] = relations
        target["gt_rels"] = sorted(set(rel_names))
        target["caption"] = preprocess_caption(". ".join(all_object_names))
        target["rel_caption"] = ". ".join(all_predicate_names) + "."


def build_vg_dataset(cfg, split: str = "test") -> VGDataset:
    transform = build_eval_transform()
    files = cfg.dataset.files
    return VGDataset(
        split=split,
        img_dir=files.image_dir,
        roidb_file=files.roidb_file,
        dict_file=files.dict_file,
        image_file=files.image_file,
        transforms=transform,
        roidb_key=cfg.dataset.vg_roidb_key,
        use_text_labels=cfg.model.use_text_labels,
    )

