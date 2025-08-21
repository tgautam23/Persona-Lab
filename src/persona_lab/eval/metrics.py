
from __future__ import annotations
from typing import List

def trait_rate(labels: List[int]) -> float:
    return (sum(labels) / len(labels)) if labels else 0.0
