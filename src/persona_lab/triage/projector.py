
from __future__ import annotations
from typing import Dict, List
import torch
from torch import Tensor

def score_samples(hidden: Dict[int, Tensor], vecs: Dict[int, Tensor]) -> List[float]:
    N = next(iter(hidden.values())).shape[0]
    scores = torch.zeros(N)
    for li, h in hidden.items():
        v = vecs[li] / (vecs[li].norm() + 1e-8)
        x = h.mean(dim=1)  # (N,H)
        scores += (x @ v)
    scores = (scores / len(hidden)).tolist()
    return [float(s) for s in scores]
