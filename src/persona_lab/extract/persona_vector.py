
from __future__ import annotations
from typing import Dict
import torch
from torch import Tensor

def mean_diff_vectors(pos: Dict[int, Tensor], neg: Dict[int, Tensor]) -> Dict[int, Tensor]:
    vecs = {}
    for li in pos:
        vecs[li] = pos[li].mean(dim=0) - neg[li].mean(dim=0)
    return vecs

def normalize_vectors(vecs: Dict[int, Tensor]) -> Dict[int, Tensor]:
    return {li: v / (v.norm() + 1e-8) for li, v in vecs.items()}
