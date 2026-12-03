from pathlib import Path
import time
from typing import Any, Dict, List

import torch

from ovsgtr_reprod.modeling.training_adapter import train_step


def move_target_to_device(target: dict, device: torch.device) -> dict:
    return {
        key: value.to(device) if isinstance(value, torch.Tensor) else value
        for key, value in target.items()
    }


def scalar_loss_items(loss_dict: Dict[str, torch.Tensor]) -> Dict[str, float]:
    return {
        key: float(value.detach().cpu())
        for key, value in sorted(loss_dict.items())
        if isinstance(value, torch.Tensor) and value.ndim == 0
    }


def _format_seconds(seconds: float) -> str:
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours > 0:
        return f"{hours:d}:{minutes:02d}:{seconds:02d}"
    return f"{minutes:02d}:{seconds:02d}"


def run_limited_train_epoch(
    model: torch.nn.Module,
    criterion: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    lr_scheduler,
    dataloader,
    cfg,
    device: torch.device,
    epoch: int = 0,
) -> List[dict]:
    from groundingdino.util.misc import nested_tensor_from_tensor_list  # noqa: WPS433

    logs: List[dict] = []
    global_step = 0
    start_time = time.time()
    total_steps = len(dataloader)
    if cfg.train.max_steps is not None:
        total_steps = min(total_steps, cfg.train.max_steps)
    model.train()
    criterion.train()

    for images, targets in dataloader:
        samples = nested_tensor_from_tensor_list(images).to(device)
        targets = [move_target_to_device(target, device) for target in targets]
        loss_dict, total_loss, grad_norm = train_step(
            model,
            criterion,
            optimizer,
            samples,
            targets,
            cfg,
            global_iter=global_step,
        )

        global_step += 1
        loss_items = scalar_loss_items(loss_dict)
        log = {
            "epoch": epoch,
            "step": global_step,
            "total_steps": total_steps,
            "loss": float(total_loss.detach().cpu()),
            "grad_norm": float(grad_norm.detach().cpu()) if grad_norm is not None else None,
            "lr": optimizer.param_groups[0]["lr"],
            "loss_ce": loss_items.get("loss_ce"),
            "loss_bbox": loss_items.get("loss_bbox"),
            "loss_giou": loss_items.get("loss_giou"),
            "loss_edges": loss_items.get("loss_edges"),
            "loss_rln_ctf_group": loss_items.get("loss_rln_ctf_group"),
            "loss_rln_ctf_sibling": loss_items.get("loss_rln_ctf_sibling"),
        }
        logs.append(log)

        if global_step % cfg.train.log_every == 0:
            elapsed = time.time() - start_time
            eta = elapsed / max(global_step, 1) * max(total_steps - global_step, 0)
            print(
                f"epoch={epoch} "
                f"step={global_step}/{total_steps} "
                f"loss={log['loss']:.4f} "
                f"loss_edges={log['loss_edges']:.4f} "
                f"loss_ctf_sibling={log['loss_rln_ctf_sibling'] if log['loss_rln_ctf_sibling'] is not None else 0.0:.4f} "
                f"grad_norm={log['grad_norm']:.4f} "
                f"lr={log['lr']:.6g} "
                f"elapsed={_format_seconds(elapsed)} "
                f"eta={_format_seconds(eta)}"
            )

        if cfg.train.max_steps is not None and global_step >= cfg.train.max_steps:
            break

    lr_scheduler.step()
    return logs


def run_limited_train_steps(
    model: torch.nn.Module,
    criterion: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    lr_scheduler,
    dataloader,
    cfg,
    device: torch.device,
    max_steps: int,
) -> List[dict]:
    from groundingdino.util.misc import nested_tensor_from_tensor_list  # noqa: WPS433

    logs: List[dict] = []
    global_step = 0
    epoch = 0
    model.train()
    criterion.train()

    while global_step < max_steps:
        for images, targets in dataloader:
            samples = nested_tensor_from_tensor_list(images).to(device)
            targets = [move_target_to_device(target, device) for target in targets]
            loss_dict, total_loss, grad_norm = train_step(
                model,
                criterion,
                optimizer,
                samples,
                targets,
                cfg,
                global_iter=global_step,
            )

            global_step += 1
            loss_items = scalar_loss_items(loss_dict)
            log = {
                "epoch": epoch,
                "step": global_step,
                "loss": float(total_loss.detach().cpu()),
                "grad_norm": float(grad_norm.detach().cpu()) if grad_norm is not None else None,
                "lr": optimizer.param_groups[0]["lr"],
                "loss_ce": loss_items.get("loss_ce"),
                "loss_bbox": loss_items.get("loss_bbox"),
                "loss_giou": loss_items.get("loss_giou"),
                "loss_edges": loss_items.get("loss_edges"),
                "loss_rln_ctf_group": loss_items.get("loss_rln_ctf_group"),
                "loss_rln_ctf_sibling": loss_items.get("loss_rln_ctf_sibling"),
            }
            logs.append(log)

            if global_step % cfg.train.log_every == 0:
                print(
                    f"epoch={epoch} "
                    f"step={global_step}/{max_steps} "
                    f"loss={log['loss']:.4f} "
                    f"loss_edges={log['loss_edges']:.4f} "
                    f"loss_ctf_sibling={log['loss_rln_ctf_sibling'] if log['loss_rln_ctf_sibling'] is not None else 0.0:.4f} "
                    f"grad_norm={log['grad_norm']:.4f} "
                    f"lr={log['lr']:.6g}"
                )

            if global_step >= max_steps:
                break

        epoch += 1
        lr_scheduler.step()

    return logs


def save_training_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    lr_scheduler,
    epoch: int,
    global_step: int,
    cfg,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "lr_scheduler": lr_scheduler.state_dict(),
            "epoch": epoch,
            "global_step": global_step,
            "cfg": cfg,
        },
        path,
    )


def load_training_checkpoint(path: Path, model: torch.nn.Module, optimizer: torch.optim.Optimizer, lr_scheduler) -> dict:
    checkpoint = torch.load(path, map_location="cpu")
    model.load_state_dict(checkpoint["model"], strict=True)
    optimizer.load_state_dict(checkpoint["optimizer"])
    lr_scheduler.load_state_dict(checkpoint["lr_scheduler"])
    return checkpoint

