
from __future__ import annotations
from typing import List
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

def run_generation(model_id: str, prompts: List[str], max_new_tokens: int = 64, temperature: float = 0.0):
    tok = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    mdl = AutoModelForCausalLM.from_pretrained(model_id, device_map="auto", torch_dtype="auto")
    mdl.eval()
    outs = []
    for p in prompts:
        inputs = tok(p, return_tensors="pt").to(mdl.device)
        with torch.no_grad():
            gen = mdl.generate(
                **inputs,
                do_sample=temperature>0,
                temperature=temperature,
                max_new_tokens=max_new_tokens,
                pad_token_id=tok.eos_token_id
            )
        full = tok.decode(gen[0], skip_special_tokens=True)
        outs.append(full[len(p):].strip())
    return outs
