import json
import random
import subprocess
import sys
from pathlib import Path

import hydra
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ovsgtr_reprod.data.collate import collate_train_batch  # noqa: E402
from ovsgtr_reprod.data.vg import build_vg_dataset  # noqa: E402
from ovsgtr_reprod.modeling.groundingdino_adapter import build_official_ovsgtr_model  # noqa: E402
from ovsgtr_reprod.modeling.training_adapter import (  # noqa: E402
    attach_relation_modules_to_criterion,
    build_lr_scheduler,
    build_optimizer,
    load_pretrained_model,
)
from ovsgtr_reprod.training.loop import (  # noqa: E402
    load_training_checkpoint,
    run_limited_train_epoch,
    save_training_checkpoint,
)


def _device(requested: str) -> torch.device:
    if requested == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(requested)


def _evaluate_epoch_checkpoint(cfg: DictConfig, checkpoint_path: Path, epoch: int) -> dict:
    repo_root = Path(__file__).resolve().parents[1]
    output_dir = Path(cfg.train.output_dir) / "epoch_eval" / f"epoch_{epoch:04d}"
    command = [
        sys.executable,
        "-u",
        str(repo_root / "scripts/evaluate_official_checkpoint.py"),
        f"eval.checkpoint={checkpoint_path}",
        f"eval.output_dir={output_dir}",
        f"eval.device={cfg.train.device}",
        f"eval.max_images={cfg.train.epoch_eval_max_images if cfg.train.epoch_eval_max_images is not None else 'null'}",
    ]
    subprocess.run(command, cwd=repo_root, check=True)
    result_path = output_dir / "phase1_reprod_eval.json"
    with result_path.open("r") as f:
        result = json.load(f)
    return {
        "eval_output_dir": str(output_dir),
        "eval_recall": result["recall"],
        "eval_evaluated_images": result["evaluated_images"],
    }


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    random.seed(cfg.train.seed)
    np.random.seed(cfg.train.seed)
    torch.manual_seed(cfg.train.seed)

    device = _device(cfg.train.device)
    dataset = build_vg_dataset(cfg, split=cfg.train.image_set)
    dataloader = DataLoader(
        dataset,
        batch_size=cfg.train.batch_size,
        shuffle=True,
        num_workers=cfg.train.num_workers,
        collate_fn=collate_train_batch,
        pin_memory=True,
    )

    model, criterion, _postprocessors = build_official_ovsgtr_model(cfg)
    criterion = attach_relation_modules_to_criterion(criterion, model, dataset.ind_to_predicates)
    model.to(device)
    criterion.to(device)
    optimizer = build_optimizer(model, cfg)
    lr_scheduler = build_lr_scheduler(optimizer, cfg)

    output_dir = Path(cfg.train.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    start_epoch = 0
    global_step = 0

    if cfg.train.resume:
        loaded = load_training_checkpoint(Path(cfg.train.resume), model, optimizer, lr_scheduler)
        start_epoch = int(loaded["epoch"]) + 1
        global_step = int(loaded.get("global_step", 0))
        print("resumed_from:", cfg.train.resume)
        print("resume_start_epoch:", start_epoch)
    else:
        load_result = load_pretrained_model(model, cfg.train.pretrain_checkpoint)
        print("pretrain_checkpoint:", cfg.train.pretrain_checkpoint)
        print("pretrain_missing_keys_count:", len(load_result.missing_keys))
        print("pretrain_unexpected_keys_count:", len(load_result.unexpected_keys))

    log_path = output_dir / cfg.train.train_log_name
    resolved_cfg = OmegaConf.to_container(cfg, resolve=True)

    for epoch in range(start_epoch, cfg.train.epochs):
        logs = run_limited_train_epoch(
            model=model,
            criterion=criterion,
            optimizer=optimizer,
            lr_scheduler=lr_scheduler,
            dataloader=dataloader,
            cfg=cfg,
            device=device,
            epoch=epoch,
        )
        global_step += len(logs)
        epoch_summary = {
            "epoch": epoch,
            "num_steps": len(logs),
            "global_step": global_step,
            "last_loss": logs[-1]["loss"] if logs else None,
            "last_loss_edges": logs[-1]["loss_edges"] if logs else None,
            "last_loss_rln_ctf_sibling": logs[-1].get("loss_rln_ctf_sibling") if logs else None,
            "lr": optimizer.param_groups[0]["lr"],
        }

        checkpoint_path = output_dir / "checkpoint.pth"
        save_training_checkpoint(
            checkpoint_path,
            model=model,
            optimizer=optimizer,
            lr_scheduler=lr_scheduler,
            epoch=epoch,
            global_step=global_step,
            cfg=resolved_cfg,
        )
        if (epoch + 1) % cfg.train.save_every_epochs == 0:
            save_training_checkpoint(
                output_dir / f"checkpoint_{epoch:04d}.pth",
                model=model,
                optimizer=optimizer,
                lr_scheduler=lr_scheduler,
                epoch=epoch,
                global_step=global_step,
                cfg=resolved_cfg,
            )

        if cfg.train.eval_after_each_epoch:
            epoch_ckpt = output_dir / f"checkpoint_{epoch:04d}.pth"
            if not epoch_ckpt.exists():
                epoch_ckpt = checkpoint_path
            epoch_summary.update(_evaluate_epoch_checkpoint(cfg, epoch_ckpt, epoch))

        with log_path.open("a") as f:
            f.write(json.dumps(epoch_summary) + "\n")

        print("epoch_summary:", epoch_summary)
        print("checkpoint_path:", checkpoint_path)
        print("log_path:", log_path)


if __name__ == "__main__":
    main()

