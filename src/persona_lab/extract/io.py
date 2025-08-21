
from __future__ import annotations
import os, json
from typing import Dict
import torch
from safetensors.torch import save_file

def save_vectors(out_dir: str, model_id: str, trait: str, vecs: Dict[int, torch.Tensor], meta: dict):
    base = os.path.join(out_dir, model_id.replace("/", "_"), trait)
    os.makedirs(base, exist_ok=True)
    tensors = {f"layer_{li}": v for li,v in vecs.items()}
    save_file(tensors, os.path.join(base, "vector.safetensors"))
    with open(os.path.join(base, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    return base
