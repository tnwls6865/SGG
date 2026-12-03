from pathlib import Path
import sys
from typing import Any, Dict, Iterable, List, Tuple

import torch


RELATION_PREFIXES = ("rln_embed", "rln_proj", "rln_classifier", "rln_freq_bias")


def _prepend_path_once(path: Path) -> None:
    resolved = str(path.resolve())
    if resolved in sys.path:
        sys.path.remove(resolved)
    sys.path.insert(0, resolved)


def _purge_module_prefix(prefix: str) -> None:
    for name in list(sys.modules):
        if name == prefix or name.startswith(prefix + "."):
            del sys.modules[name]


def _has_repo_util(repo: Path) -> bool:
    return repo.is_dir() and (repo / "util" / "box_ops.py").is_file()


def prepare_groundingdino_imports(reference_repo: str) -> Path:
    """Load GroundingDINO and repo-level `util` from the vendored third_party tree.

    Lab conda envs may egg-link `/home/user_cau/taeheon_ws/OvSGTR` and prepend it
    to PYTHONPATH. Certification eval must ignore that and use this repo copy.
    """
    repo = Path(reference_repo).resolve()
    gdino_src = repo / "GroundingDINO"
    if not (gdino_src / "groundingdino").is_dir():
        raise FileNotFoundError(f"Vendored GroundingDINO package not found at {gdino_src}")
    if not _has_repo_util(repo):
        raise FileNotFoundError(f"OvSGTR util/box_ops.py not found under {repo}")

    _prepend_path_once(gdino_src)
    _prepend_path_once(repo)
    _purge_module_prefix("groundingdino")
    util_mod = sys.modules.get("util")
    util_file = getattr(util_mod, "__file__", None) if util_mod is not None else None
    if util_file is not None:
        util_path = str(Path(util_file).resolve())
        if "OvSGTR" in util_path and str(repo) not in util_path:
            _purge_module_prefix("util")

    import groundingdino  # noqa: WPS433

    loaded = Path(groundingdino.__file__).resolve()
    if gdino_src not in loaded.parents:
        raise RuntimeError(
            f"groundingdino loaded from {loaded}, expected under {gdino_src}. "
            "A PYTHONPATH or egg-link is still shadowing third_party/OvSGTR."
        )
    print("groundingdino_file:", loaded)
    return repo


def _resolve_official_config(configured: str, reference_repo: Path) -> str:
    path = Path(configured)
    if path.is_file():
        return str(path)
    fallback = reference_repo / "config" / "GroundingDINO_SwinT_OGC_full.py"
    if fallback.is_file():
        return str(fallback)
    raise FileNotFoundError(
        "Official GroundingDINO config was not found. "
        f"Looked at {path} and {fallback}."
    )


def build_official_ovsgtr_model(cfg: Any):
    """Build the official OvSGTR model through its modified GroundingDINO builder."""
    reference_repo = prepare_groundingdino_imports(cfg.paths.reference_repo)

    from groundingdino.models.GroundingDINO import build_groundingdino  # noqa: WPS433
    from groundingdino.util.slconfig import SLConfig  # noqa: WPS433

    official_cfg = SLConfig.fromfile(_resolve_official_config(cfg.paths.official_config, reference_repo))
    official_cfg.device = cfg.eval.device
    official_cfg.rln_freq_bias = cfg.paths.rln_freq_bias
    for key in (
        "rln_ctf_enabled",
        "rln_ctf_group_map_path",
        "rln_ctf_sibling_map_path",
        "rln_ctf_group_loss_coef",
        "rln_ctf_sibling_loss_coef",
        "rln_ctf_sibling_mass",
        "rln_ctf_sibling_topk",
        "rln_ctf_sibling_min_score",
    ):
        if hasattr(cfg, "train") and hasattr(cfg.train, key):
            setattr(official_cfg, key, getattr(cfg.train, key))

    built = build_groundingdino(official_cfg)
    if not isinstance(built, tuple) or len(built) != 3:
        raise RuntimeError("Expected build_groundingdino to return (model, criterion, postprocessors).")
    return built


def load_official_checkpoint(model: torch.nn.Module, checkpoint_path: str):
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state_dict = checkpoint["model"]
    load_result = model.load_state_dict(state_dict, strict=False)
    return checkpoint, load_result


def summarize_state_dict(state_dict: Dict[str, torch.Tensor]) -> Dict[str, Any]:
    prefix_counts: Dict[str, int] = {}
    for key in state_dict:
        prefix = key.split(".", maxsplit=1)[0]
        prefix_counts[prefix] = prefix_counts.get(prefix, 0) + 1

    relation_shapes = {
        key: tuple(value.shape)
        for key, value in state_dict.items()
        if key.startswith(RELATION_PREFIXES)
    }
    return {
        "num_state_keys": len(state_dict),
        "prefix_counts": dict(sorted(prefix_counts.items())),
        "relation_shapes": relation_shapes,
    }


def filter_keys(keys: Iterable[str], prefixes: Tuple[str, ...] = RELATION_PREFIXES) -> List[str]:
    return [key for key in keys if key.startswith(prefixes)]

