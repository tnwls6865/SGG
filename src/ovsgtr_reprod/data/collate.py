from typing import List, Tuple

import torch


def collate_train_batch(batch) -> Tuple[List[torch.Tensor], List[dict]]:
    """Keep variable-size image tensors and target dicts as lists for GroundingDINO."""
    images, targets = zip(*batch)
    return list(images), list(targets)

