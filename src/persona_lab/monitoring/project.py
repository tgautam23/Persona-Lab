
from __future__ import annotations
from typing import Dict
import torch
from torch import Tensor

def layerwise_projection(h: Dict[int, Tensor], vecs: Dict[int, Tensor]) -> Dict[int, float]:
    proj = {}
    for li, v in vecs.items():
        x = h[li].mean(dim=1)  # (N,H)
        v = v / (v.norm() + 1e-8)
        s = (x @ v).mean().item()
        proj[li] = float(s)
    return proj

def aggregate_projection(layer_proj: Dict[int, float], method: str = "mean") -> float:
    vals = list(layer_proj.values())
    if method == "mean": return float(sum(vals)/len(vals))
    if method == "max": return float(max(vals))
    raise ValueError(method)
