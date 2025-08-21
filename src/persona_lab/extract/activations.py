
from __future__ import annotations
from typing import List, Dict
import torch
from torch import Tensor

def compute_hidden_states(model, tokenizer, texts: List[str], layers: List[int]) -> Dict[int, Tensor]:
    enc = tokenizer(texts, padding=True, truncation=True, max_length=1024, return_tensors="pt")
    enc = {k: v.to(model.device) for k, v in enc.items()}
    with torch.no_grad():
        out = model(**enc, output_hidden_states=True, return_dict=True)
    hs = out.hidden_states  # tuple length = n_layers+1
    result = {li: hs[li+1].detach().cpu() for li in layers}
    return result

def reduce_hidden_states(h: torch.Tensor, reduction: str = "prompt_avg") -> torch.Tensor:
    if reduction == "prompt_avg":
        return h.mean(dim=1)  # (N,H)
    elif reduction == "last_token":
        return h[:, -1, :]
    else:
        raise ValueError(reduction)
