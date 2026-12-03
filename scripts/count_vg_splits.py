import sys
from pathlib import Path

import hydra
import numpy as np
from omegaconf import DictConfig

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ovsgtr_reprod.data.vg import build_vg_dataset  # noqa: E402


def _split_stats(dataset) -> dict:
    num_objects = [len(ann["boxes"]) for ann in dataset.annotations]
    num_relations = [len(ann["edges"]) for ann in dataset.annotations]
    return {
        "num_images": len(dataset),
        "num_objects": int(sum(num_objects)),
        "num_relations": int(sum(num_relations)),
        "objects_per_image_mean": float(np.mean(num_objects)) if num_objects else 0.0,
        "relations_per_image_mean": float(np.mean(num_relations)) if num_relations else 0.0,
        "images_without_objects": int(sum(count == 0 for count in num_objects)),
        "images_without_relations": int(sum(count == 0 for count in num_relations)),
    }


def _image_names(dataset) -> list:
    return [Path(item["file_name"]).name for item in dataset.images]


def _overlap_report(name_sets: dict) -> tuple:
    pairs = (("train", "val"), ("train", "test"), ("val", "test"))
    counts = []
    lines = []
    for left, right in pairs:
        shared = sorted(name_sets[left] & name_sets[right])
        summary = f"{left} & {right}: {len(shared)}"
        counts.append(summary)
        lines.append(summary)
        lines.extend(shared)
    return counts, lines


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    print("roidb_key:", cfg.dataset.vg_roidb_key)
    print("roidb_file:", cfg.dataset.files.roidb_file)

    name_sets = {}
    loaded = {}
    for split in ("train", "val", "test"):
        dataset = build_vg_dataset(cfg, split=split)
        names = _image_names(dataset)
        loaded[split] = (dataset, names)
        name_sets[split] = set(names)

    list_dir = Path.cwd() / "split_filenames"
    list_dir.mkdir(parents=True, exist_ok=True)
    overlap_counts, overlap_lines = _overlap_report(name_sets)
    overlap_path = list_dir / "overlap.txt"
    overlap_path.write_text("\n".join(overlap_lines) + "\n")

    print("overlap:")
    for line in overlap_counts:
        print(f"  {line}")
    print("overlap_list:", overlap_path)

    for split, (dataset, names) in loaded.items():
        stats = _split_stats(dataset)
        list_path = list_dir / f"{split}.txt"
        list_path.write_text("\n".join(names) + ("\n" if names else ""))
        print(f"split: {split}")
        for key, value in stats.items():
            if isinstance(value, float):
                print(f"  {key}: {value:.2f}")
            else:
                print(f"  {key}: {value}")
        print(f"  filename_list: {list_path}")


if __name__ == "__main__":
    main()
