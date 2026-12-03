import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, List, Optional, Tuple

# Direct `python scripts/evaluate_official_checkpoint.py` must not inherit
# lab PYTHONPATH (ovsgtr_new activate.d prepends taeheon_ws/OvSGTR).
os.environ.pop("PYTHONPATH", None)
os.environ.pop("OVSGTR_REFERENCE_REPO", None)
sys.path[:] = [
    p
    for p in sys.path
    if "/taeheon_ws/OvSGTR" not in p.replace("\\", "/")
    and "/taeheon_ws/ovsgtr_reprod" not in p.replace("\\", "/")
]

# Must be set before the first cuBLAS call. Required for deterministic CUDA matmul.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("NVIDIA_TF32_OVERRIDE", "0")

import hydra
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader, Dataset


def _set_eval_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if hasattr(torch.backends.cuda, "enable_flash_sdp"):
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
    # CUDA cumsum in GroundingDINO pos encoding is routed through CPU, so
    # this can stay strict.
    torch.use_deterministic_algorithms(True)


def _seed_worker(worker_id: int) -> None:
    worker_seed = (torch.initial_seed() + worker_id) % 2**32
    random.seed(worker_seed)
    np.random.seed(worker_seed)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ovsgtr_reprod.data.vg import build_vg_dataset  # noqa: E402
from ovsgtr_reprod.evaluation.sgg_recall import SGRecallAccumulator, evaluate_sgdet_recall  # noqa: E402
from ovsgtr_reprod.modeling.groundingdino_adapter import (  # noqa: E402
    build_official_ovsgtr_model,
    load_official_checkpoint,
)
from ovsgtr_reprod.modeling.postprocess import ClosedSetPostProcessor  # noqa: E402
from ovsgtr_reprod.modeling.tda import TDAOptions  # noqa: E402


def _load_model_checkpoint(model: torch.nn.Module, checkpoint_path: str) -> Tuple[dict, Any]:
    """Load either an official checkpoint or a checkpoint saved by our trainer."""
    checkpoint, load_result = load_official_checkpoint(model, checkpoint_path)
    if "epoch" in checkpoint:
        print("checkpoint_epoch:", checkpoint["epoch"])
    if "global_step" in checkpoint:
        print("checkpoint_global_step:", checkpoint["global_step"])
    return checkpoint, load_result


class IndexedDataset(Dataset):
    """Attach dataset indices so predictions can be matched with original GT annotations."""

    def __init__(self, dataset: Dataset, max_images: Optional[int] = None) -> None:
        self.dataset = dataset
        self.max_images = len(dataset) if max_images is None else min(max_images, len(dataset))

    def __len__(self) -> int:
        return self.max_images

    def __getitem__(self, index: int):
        image, target = self.dataset[index]
        return index, image, target


def collate_eval_batch(batch) -> Tuple[List[int], List[torch.Tensor], List[dict]]:
    indices, images, targets = zip(*batch)
    return list(indices), list(images), list(targets)


def _device(requested: str) -> torch.device:
    if requested == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(requested)


def _move_to_device(value: Any, device: torch.device) -> Any:
    if isinstance(value, torch.Tensor):
        return value.to(device)
    return value


def _build_postprocessor(cfg: DictConfig, model, official_postprocessors, dataset, device: torch.device):
    official_postprocessor = official_postprocessors["bbox"]
    if cfg.eval.use_official_postprocessor:
        official_postprocessor = official_postprocessor.to(device)
        official_postprocessor.name2classes = dataset.name2classes
        official_postprocessor.name2predicates = dataset.name2predicates
        official_postprocessor.rln_proj = model.rln_proj
        official_postprocessor.rln_classifier = model.rln_classifier
        official_postprocessor.rln_freq_bias = model.rln_freq_bias
        return official_postprocessor.eval()

    tda_options = TDAOptions.from_cfg(cfg)
    postprocessor = ClosedSetPostProcessor(
        tokenizer=model.tokenizer,
        name2classes=dataset.name2classes,
        name2predicates=dataset.name2predicates,
        rln_proj=model.rln_proj,
        rln_classifier=model.rln_classifier,
        rln_freq_bias=model.rln_freq_bias,
        num_select=cfg.model.num_select,
        detections_per_img=cfg.model.detections_per_img,
        nms_iou_threshold=cfg.model.nms_iou_threshold,
        max_text_len=official_postprocessor.max_text_len,
        tda_options=tda_options,
    )
    return postprocessor.to(device).eval()


def _evaluate_with_official_metric(cfg: DictConfig, groundtruth: dict, prediction_graph: dict):
    reference_repo = str(Path(cfg.paths.reference_repo).resolve())
    if reference_repo not in sys.path:
        sys.path.insert(0, reference_repo)

    from datasets.sgg_metrics import SGRecall  # noqa: WPS433

    result_dict = {}
    evaluator = SGRecall(result_dict)
    evaluator.register_container("sgdet")
    global_container = {"iou_thres": 0.5}
    local_container = {
        "gt_rels": groundtruth["edges"],
        "gt_boxes": groundtruth["boxes"],
        "gt_classes": groundtruth["labels"],
        "pred_rel_inds": prediction_graph["all_node_pairs"].numpy(),
        "rel_scores": prediction_graph["all_relation"].numpy(),
        "pred_boxes": prediction_graph["pred_boxes"].numpy(),
        "pred_classes": prediction_graph["pred_boxes_class"].numpy(),
        "obj_scores": prediction_graph["pred_boxes_score"].numpy(),
    }
    evaluator.calculate_recall(global_container, local_container, "sgdet")
    return {k: values[-1] for k, values in result_dict["sgdet_recall"].items()}


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    seed = int(cfg.train.seed)
    _set_eval_seed(seed)
    print("eval_seed:", seed)
    print("eval_deterministic: CUBLAS_WORKSPACE_CONFIG=:4096:8 use_deterministic_algorithms=True")

    device = _device(cfg.eval.device)
    dataset = build_vg_dataset(cfg, split=cfg.dataset.image_set_eval)
    eval_dataset = IndexedDataset(dataset, max_images=cfg.eval.max_images)
    generator = torch.Generator()
    generator.manual_seed(seed)
    dataloader = DataLoader(
        eval_dataset,
        batch_size=cfg.eval.batch_size,
        shuffle=False,
        num_workers=cfg.dataset.num_workers,
        collate_fn=collate_eval_batch,
        worker_init_fn=_seed_worker,
        generator=generator,
    )

    model, _criterion, official_postprocessors = build_official_ovsgtr_model(cfg)
    _checkpoint, load_result = _load_model_checkpoint(model, cfg.eval.checkpoint)
    model.to(device).eval()
    postprocessor = _build_postprocessor(cfg, model, official_postprocessors, dataset, device)
    if hasattr(postprocessor, "reset_tda_state"):
        postprocessor.reset_tda_state()

    from groundingdino.util.misc import nested_tensor_from_tensor_list  # noqa: WPS433

    accumulator = SGRecallAccumulator()
    skipped_no_relation = 0
    start_time = time.time()

    for step, (indices, images, targets) in enumerate(dataloader, start=1):
        samples = nested_tensor_from_tensor_list(images).to(device)
        targets = [{key: _move_to_device(value, device) for key, value in target.items()} for target in targets]
        target_sizes = torch.stack([target["orig_size"] for target in targets], dim=0)

        with torch.no_grad(), torch.cuda.amp.autocast(enabled=bool(cfg.eval.amp) and device.type == "cuda"):
            outputs = model(samples, targets)
            results = postprocessor(outputs, target_sizes)

        for dataset_index, result in zip(indices, results):
            gt_boxes, gt_labels, gt_edges = dataset.get_groundtruth(dataset_index)
            if len(gt_edges) == 0:
                skipped_no_relation += 1
                continue
            groundtruth = {"boxes": gt_boxes, "labels": gt_labels, "edges": gt_edges}
            if cfg.eval.use_official_metric:
                recalls = _evaluate_with_official_metric(cfg, groundtruth, result["graph"])
            else:
                recalls = evaluate_sgdet_recall(groundtruth, result["graph"])
            accumulator.update(recalls)

        if step % cfg.eval.print_every == 0 or step == len(dataloader):
            summary = accumulator.summarize()
            elapsed = time.time() - start_time
            print(
                f"step={step}/{len(dataloader)} "
                f"images={accumulator.count} "
                f"R@20={summary[20]:.4f} R@50={summary[50]:.4f} R@100={summary[100]:.4f} "
                f"elapsed_sec={elapsed:.1f}"
            )

    summary = accumulator.summarize()
    output = {
        "checkpoint": cfg.eval.checkpoint,
        "split": cfg.dataset.image_set_eval,
        "dataset_images": len(dataset),
        "evaluated_images": accumulator.count,
        "skipped_no_relation": skipped_no_relation,
        "missing_keys_count": len(load_result.missing_keys),
        "unexpected_keys_count": len(load_result.unexpected_keys),
        "recall": {f"R@{k}": value for k, value in summary.items()},
        "tda": OmegaConf.to_container(cfg.eval, resolve=True),
        "config": OmegaConf.to_container(cfg, resolve=True),
    }

    output_dir = Path(cfg.eval.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "phase1_reprod_eval.json"
    with output_path.open("w") as f:
        json.dump(output, f, indent=2)

    print("evaluation_result:")
    for key, value in output["recall"].items():
        print(f"  {key}: {value:.4f}")
    print("evaluated_images:", accumulator.count)
    print("skipped_no_relation:", skipped_no_relation)
    print("output_path:", output_path)


if __name__ == "__main__":
    main()

