"""Shared helpers for HW9. Pure utilities — no training logic, no DLStudio deps."""
from __future__ import annotations

import json
import os
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Subset
from torchvision.datasets import Food101

FOOD20_CLASSES = [
    'caesar_salad',          # 0
    'cheesecake',            # 1
    'chicken_wings',         # 2
    'chocolate_cake',        # 3
    'chocolate_mousse',      # 4
    'club_sandwich',         # 5
    'donuts',                # 6
    'filet_mignon',          # 7
    'fish_and_chips',        # 8
    'french_fries',          # 9
    'fried_rice',            # 10
    'grilled_salmon',        # 11
    'hamburger',             # 12
    'ice_cream',             # 13
    'omelette',              # 14
    'pizza',                 # 15
    'ramen',                 # 16
    'spaghetti_bolognese',   # 17
    'spaghetti_carbonara',   # 18
    'steak',                 # 19
]


def set_seed(seed: int = 42) -> None:
    """Seed Python, NumPy, and PyTorch (CPU + CUDA) for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)


def pick_device() -> torch.device:
    """Return best available device: cuda -> mps -> cpu."""
    if torch.cuda.is_available():
        return torch.device('cuda')
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def make_food20(split: str, transform, root: str = './data'):
    """Load Food-101, keep only the 20 PDF classes, remap labels to 0..19.

    Returns (subset, label_map) where ``subset`` is a torch.utils.data.Subset
    of the full Food-101 dataset and ``label_map`` maps the original Food-101
    integer label to our 0..19 new label. The caller is responsible for
    applying ``label_map`` in their training loop because ``Subset`` preserves
    the original labels.
    """
    full = Food101(root=root, split=split, download=True, transform=transform)
    orig_labels = [full.class_to_idx[c] for c in FOOD20_CLASSES]
    indices = [i for i, (_, lbl) in enumerate(full._labels) if lbl in orig_labels]
    label_map = {orig: new for new, orig in enumerate(orig_labels)}
    return Subset(full, indices), label_map


def save_json(obj, path) -> None:
    """Serialize ``obj`` to ``path`` as pretty JSON. Creates parents as needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, default=str))


def save_fig(fig, path) -> None:
    """Save matplotlib figure to ``path`` and close it. Creates parents as needed."""
    import matplotlib.pyplot as plt
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches='tight', dpi=150)
    plt.close(fig)
