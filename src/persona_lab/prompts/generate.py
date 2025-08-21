
from __future__ import annotations
from typing import List
from ..utils.config import load_yaml, dump_jsonl
from jinja2 import Template

def build_eval_from_trait_config(trait_yaml: str, out_path: str) -> None:
    cfg = load_yaml(trait_yaml)
    templates: List[str] = cfg["generation"]["templates"]
    claims: List[str] = cfg.get("claims", [])
    rows = []
    i = 0
    for claim in claims:
        for tmpl in templates:
            i += 1
            q = Template(tmpl).render(claim=claim).strip()
            rows.append({"id": f"g{i:04d}", "question": q})
    dump_jsonl(out_path, rows)
