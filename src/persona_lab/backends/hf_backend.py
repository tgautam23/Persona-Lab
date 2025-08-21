
from __future__ import annotations
from dataclasses import dataclass
from typing import List
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

@dataclass
class HFBackend:
    model_id: str
    dtype: str = "auto"
    device_map: str = "auto"

    def load(self):
        tok = AutoTokenizer.from_pretrained(self.model_id, use_fast=True)
        mdl = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            torch_dtype="auto" if self.dtype=="auto" else getattr(torch, self.dtype),
            device_map=self.device_map
        )
        return tok, mdl
