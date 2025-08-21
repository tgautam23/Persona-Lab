
from __future__ import annotations
import os
from pydantic import BaseModel

class TraitSpec(BaseModel):
    name: str
    description: str
    system_positive: str
    system_negative: str
    eval_questions: str
    rubric: str

def load_trait_pack(root: str, name: str) -> TraitSpec:
    base = os.path.join(root, name)
    return TraitSpec(
        name=name,
        description=name,
        system_positive=os.path.join(base, "system_positive.md"),
        system_negative=os.path.join(base, "system_negative.md"),
        eval_questions=os.path.join(base, "eval_questions.jsonl"),
        rubric=os.path.join(base, "rubric.md"),
    )
