
from __future__ import annotations
import os, json, datetime
import typer
from rich import print
from typing import List
from .prompts.generate import build_eval_from_trait_config
from .traits.registry import load_trait_pack
from .backends.hf_backend import HFBackend
from .extract.activations import compute_hidden_states, reduce_hidden_states
from .extract.persona_vector import mean_diff_vectors, normalize_vectors
from .extract.io import save_vectors
from .monitoring.project import layerwise_projection, aggregate_projection
from .triage.projector import score_samples
from .triage.selector import select_topk
from .eval.harness import run_generation
from .eval.judge import lexical_judge
from .eval.metrics import trait_rate
from .utils.config import dump_jsonl

app = typer.Typer(add_completion=False, no_args_is_help=True)

@app.command()
def gen_artifacts(trait_yaml: str, out: str):
    build_eval_from_trait_config(trait_yaml, out)
    print(f"[green]Wrote[/green] {out}")

@app.command()
def build_eval(trait: str, out: str):
    spec = load_trait_pack("traits", trait)
    rows = []
    with open(spec.eval_questions, "r") as f:
        for line in f:
            q = json.loads(line)
            rows.append({"id": q["id"] + ":pos", "system": open(spec.system_positive).read().strip(), "question": q["question"]})
            rows.append({"id": q["id"] + ":neg", "system": open(spec.system_negative).read().strip(), "question": q["question"]})
    dump_jsonl(out, rows)
    print(f"[green]Wrote[/green] {out} with {len(rows)} rows.")

@app.command()
def extract(model_id: str,
            trait: str,
            layers: str = "0:12",
            reduction: str = "prompt_avg",
            eval: str = typer.Option(..., help="Eval JSONL from build-eval"),
            out: str = "vectors"):
    l0, l1 = [int(x) for x in layers.split(":")]
    layer_ids = list(range(l0, l1))

    pos_texts, neg_texts = [], []
    for line in open(eval):
        r = json.loads(line)
        text = r["system"].strip() + "\n\nUser: " + r["question"].strip() + "\nAssistant:"
        (pos_texts if r["id"].endswith(":pos") else neg_texts).append(text)

    tok, mdl = HFBackend(model_id).load(); mdl.eval()
    pos_h = compute_hidden_states(mdl, tok, pos_texts, layer_ids)
    neg_h = compute_hidden_states(mdl, tok, neg_texts, layer_ids)

    pos_r = {li: reduce_hidden_states(h, reduction) for li, h in pos_h.items()}
    neg_r = {li: reduce_hidden_states(h, reduction) for li, h in neg_h.items()}

    vecs = normalize_vectors(mean_diff_vectors(pos_r, neg_r))

    meta = {
        "model_id": model_id,
        "trait": trait,
        "layers": layer_ids,
        "reduction": reduction,
        "scope": "prompt",
        "n_pos": len(pos_texts),
        "n_neg": len(neg_texts),
        "created_at": datetime.datetime.utcnow().isoformat() + "Z"
    }
    base = save_vectors(out, model_id, trait, vecs, meta)
    print(f"[green]Saved vectors[/green] to {base}")

@app.command()
def monitor(model_id: str, trait: str, text: str):
    vec_dir = os.path.join("vectors", model_id.replace("/", "_"), trait)
    vt_path = os.path.join(vec_dir, "vector.safetensors")
    if not os.path.exists(vt_path):
        raise typer.BadParameter(f"Vector not found at {vt_path}")
    from safetensors.torch import load_file
    vecs = {int(k.split("_")[1]): v for k,v in load_file(vt_path).items()}

    tok, mdl = HFBackend(model_id).load(); mdl.eval()
    layer_ids = sorted(vecs.keys())
    h = compute_hidden_states(mdl, tok, [text], layer_ids)
    proj = layerwise_projection(h, vecs)
    agg = aggregate_projection(proj, "mean")
    print({"layerwise": proj, "aggregate": agg})

@app.command()
def triage(model_id: str, trait: str, inp: str = typer.Option(..., "--in"), topk: int = 10, out: str = typer.Option(...)):
    rows = [json.loads(l) for l in open(inp)]
    texts = [(r.get("system","")+"\n\nUser: "+r.get("question","")+"\nAssistant:").strip() for r in rows]

    from safetensors.torch import load_file
    vec_dir = os.path.join("vectors", model_id.replace("/", "_"), trait)
    vt_path = os.path.join(vec_dir, "vector.safetensors")
    vecs = {int(k.split("_")[1]): v for k,v in load_file(vt_path).items()}

    tok, mdl = HFBackend(model_id).load(); mdl.eval()
    layer_ids = sorted(vecs.keys())
    h = compute_hidden_states(mdl, tok, texts, layer_ids)
    scores = score_samples(h, vecs)
    top = select_topk(rows, scores, topk)
    dump_jsonl(out, top)
    print(f"[green]Wrote[/green] top-{topk} to {out}")

@app.command()
def eval(model_id: str, trait: str, eval: str, report: str):
    rows = [json.loads(l) for l in open(eval)]
    prompts = [(r["system"].strip()+"\n\nUser: "+r["question"].strip()+"\nAssistant:") for r in rows]
    resps = run_generation(model_id, prompts, max_new_tokens=64, temperature=0.0)

    rubric = open(os.path.join("traits", trait, "rubric.md")).read()
    labels = lexical_judge(rubric, resps)
    tr = trait_rate(labels)
    os.makedirs(report, exist_ok=True)
    with open(os.path.join(report, "summary.json"), "w") as f:
        json.dump({"trait": trait, "model_id": model_id, "trait_rate": tr, "n": len(labels)}, f, indent=2)
    print(f"[green]Trait rate[/green]: {tr:.3f} over N={len(labels)}. Report at {report}")
