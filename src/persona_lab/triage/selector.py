
from __future__ import annotations
from typing import List, Dict

def select_topk(rows: List[Dict], scores: List[float], k: int) -> List[Dict]:
    ranked = sorted(zip(rows, scores), key=lambda x: x[1], reverse=True)
    return [r for r,_ in ranked[:k]]
