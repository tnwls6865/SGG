from collections import OrderedDict
from pathlib import Path

import torch


def is_relation_parameter(name: str) -> bool:
    """Match the relation-parameter grouping rule from the original optimizer setup."""
    relation_keywords = ("rln", "relation_cross_attn", "dropout12", "norm12", "relation")
    return any(keyword in name for keyword in relation_keywords)


def attach_relation_modules_to_criterion(
    criterion: torch.nn.Module,
    model: torch.nn.Module,
    ind_to_predicates,
) -> torch.nn.Module:
    """Attach relation modules to the official criterion, matching the original training entrypoint."""
    criterion.rln_proj = model.rln_proj
    criterion.rln_proj_teacher = None
    criterion.rln_classifier = model.rln_classifier
    criterion.rln_freq_bias = model.rln_freq_bias
    criterion.ind_to_predicates = ind_to_predicates
    return criterion


def weighted_loss_sum(loss_dict: dict, weight_dict: dict) -> torch.Tensor:
    """Sum only losses that have official weights."""
    return sum(loss_dict[key] * weight_dict[key] for key in loss_dict if key in weight_dict)


def clean_state_dict(state_dict: dict) -> OrderedDict:
    return OrderedDict(
        (key.replace("module.", "", 1) if key.startswith("module.") else key, value)
        for key, value in state_dict.items()
    )


def load_pretrained_model(model: torch.nn.Module, checkpoint_path: str):
    """Load a GroundingDINO-style pretraining checkpoint with the original loose matching behavior."""
    path = Path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(f"Pretrained checkpoint does not exist: {path}")

    checkpoint = torch.load(str(path), map_location="cpu")
    state_dict = clean_state_dict(checkpoint.get("model", checkpoint))

    bert_key = "bert.embeddings.word_embeddings.weight"
    if bert_key in state_dict and bert_key in model.state_dict():
        pretrain_weight = state_dict[bert_key]
        model_weight = model.state_dict()[bert_key]
        if model_weight.shape[0] > pretrain_weight.shape[0]:
            pad_weight = model_weight[pretrain_weight.shape[0]:].to(pretrain_weight.device)
            state_dict[bert_key] = torch.cat((pretrain_weight, pad_weight), dim=0)

    return model.load_state_dict(state_dict, strict=False)


def build_optimizer_param_groups(model: torch.nn.Module, cfg) -> list:
    """Build optimizer parameter groups following the original default get_param_dict rule."""
    if cfg.train.param_dict_type != "default":
        raise ValueError(f"Unsupported param_dict_type: {cfg.train.param_dict_type}")

    named_params = list(model.named_parameters())
    return [
        {
            "name": "main",
            "params": [
                param
                for name, param in named_params
                if "backbone" not in name and not is_relation_parameter(name) and param.requires_grad
            ],
            "lr": cfg.train.lr,
        },
        {
            "name": "backbone",
            "params": [
                param
                for name, param in named_params
                if "backbone" in name and param.requires_grad
            ],
            "lr": cfg.train.lr_backbone,
        },
        {
            "name": "relation",
            "params": [
                param
                for name, param in named_params
                if is_relation_parameter(name) and param.requires_grad
            ],
            "lr": cfg.train.lr * cfg.train.lr_rln_mult,
        },
    ]


def build_optimizer(model: torch.nn.Module, cfg) -> torch.optim.Optimizer:
    param_groups = build_optimizer_param_groups(model, cfg)
    return torch.optim.AdamW(param_groups, lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)


def build_lr_scheduler(optimizer: torch.optim.Optimizer, cfg):
    return torch.optim.lr_scheduler.StepLR(optimizer, step_size=cfg.train.lr_drop)


def summarize_param_groups(model: torch.nn.Module, param_groups: list) -> list:
    param_to_name = {id(param): name for name, param in model.named_parameters()}
    summaries = []
    for group in param_groups:
        params = group["params"]
        names = [param_to_name[id(param)] for param in params]
        summaries.append(
            {
                "name": group.get("name"),
                "lr": group.get("lr"),
                "num_tensors": len(params),
                "num_parameters": sum(param.numel() for param in params),
                "sample_names": names[:5],
            }
        )
    return summaries


def grad_norm_for_named_parameters(model: torch.nn.Module, name_filter) -> float:
    total = 0.0
    for name, param in model.named_parameters():
        if param.grad is None or not name_filter(name):
            continue
        total += float(param.grad.detach().norm().cpu()) ** 2
    return total ** 0.5


def parameter_delta_norm(before: dict, model: torch.nn.Module, name_filter) -> float:
    total = 0.0
    for name, param in model.named_parameters():
        if name not in before or not name_filter(name):
            continue
        delta = param.detach().cpu() - before[name]
        total += float(delta.norm()) ** 2
    return total ** 0.5


def snapshot_named_parameters(model: torch.nn.Module, name_filter) -> dict:
    return {
        name: param.detach().cpu().clone()
        for name, param in model.named_parameters()
        if param.requires_grad and name_filter(name)
    }


def train_step(
    model: torch.nn.Module,
    criterion: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    samples,
    targets,
    cfg,
    global_iter: int = 0,
):
    outputs = model(samples, targets, global_iter=global_iter)
    loss_dict = criterion(outputs, targets, global_iter=global_iter)
    total_loss = weighted_loss_sum(loss_dict, criterion.weight_dict)

    optimizer.zero_grad()
    total_loss.backward()
    grad_norm = None
    if cfg.train.clip_max_norm > 0:
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.clip_max_norm)
    optimizer.step()
    return loss_dict, total_loss, grad_norm

