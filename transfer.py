#!/usr/bin/env python3
"""Run a live Plato's Key cross-model hidden-state swap between two frozen LLMs.

Examples:
    # Auto-selects Qwen2.5-7B -> Qwen2.5-1.5B on >=20 GB CUDA GPU, or a lightweight pair on MPS/CPU:
    python transfer.py

    # Custom entity swap on a specific paper model pair:
    python transfer.py --donor llama3.1-8b --recipient llama3.2-3b --entity "France" --context "Germany" --relation capital

    # Also measure held-out transfer accuracy and save outputs to JSONL:
    python transfer.py --eval-heldout --out samples.jsonl
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import sys
from pathlib import Path
from typing import Optional, Sequence

ROOT = Path(__file__).resolve().parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import torch

from platos_key import Fact, MODELS, ModelSpec, PlatosKey, grade, load_facts, make_splits, render
from platos_key.data import RELATION_TEMPLATES, answers_overlap, entity_key, fact_splits, published_pair_layers, unique_by_prefix
from platos_key.extract import PatchSpec, encode_prompt, load_model, pick_device, run_greedy
from platos_key.maps import OutlierRowsError, drop_outlier_rows

LIGHTWEIGHT_SPECS: dict[str, ModelSpec] = {
    "qwen2.5-0.5b": ModelSpec("qwen2.5-0.5b", "Qwen/Qwen2.5-0.5B", "qwen", "Qwen2.5-0.5B", 24, dtype="float32"),
    "smollm2-360m": ModelSpec("smollm2-360m", "HuggingFaceTB/SmolLM2-360M", "smollm", "SmolLM2-360M", 32, dtype="float32"),
}
LIGHTWEIGHT_LAYERS: dict[tuple[str, str], tuple[int, int]] = {
    ("qwen2.5-0.5b", "smollm2-360m"): (8, 10),
}


def resolve_spec(name: str) -> ModelSpec:
    if name in MODELS:
        return MODELS[name]
    if name in LIGHTWEIGHT_SPECS:
        return LIGHTWEIGHT_SPECS[name]
    available = ", ".join(sorted([*MODELS.keys(), *LIGHTWEIGHT_SPECS.keys()]))
    raise ValueError(f"Unknown model {name!r}. Choose from: {available}")


def default_pair(device: torch.device) -> tuple[str, str, Optional[int], int]:
    if device.type == "cuda" and torch.cuda.get_device_properties(device).total_memory > 20e9:
        return "qwen2.5-7b", "qwen2.5-1.5b", None, 64
    return "qwen2.5-0.5b", "smollm2-360m", 1200, 16


def default_layers(donor: ModelSpec, recipient: ModelSpec) -> tuple[int, int]:
    key = (donor.name, recipient.name)
    published = published_pair_layers()
    if key in published:
        return published[key]
    if key in LIGHTWEIGHT_LAYERS:
        return LIGHTWEIGHT_LAYERS[key]
    return max(1, round(0.42 * donor.n_layers)), max(1, round(0.28 * recipient.n_layers))


def _extract_states(model, tok, fact_list: Sequence[Fact], layer: int, batch_size: int, max_new_tokens: int, device: torch.device):
    encs = [encode_prompt(tok, render(f)) for f in fact_list]
    res = run_greedy(
        model,
        tok,
        encs,
        batch_size=batch_size,
        max_new_tokens=max_new_tokens,
        device=device,
        record_sites=[("resid", layer)],
        record_positions=("subj",),
    )
    Z = res.records[("resid", layer, "subj")]
    ok = [grade(txt, f).correct for txt, f in zip(res.gen_text, fact_list)]
    return Z, ok, res.gen_text


def _generate_with_swap(
    model,
    tok,
    context_facts: Sequence[Fact],
    layer: int,
    swap_states: Optional[torch.Tensor],
    batch_size: int,
    max_new_tokens: int,
    device: torch.device,
) -> list[str]:
    encs = [encode_prompt(tok, render(f)) for f in context_facts]
    patch = None
    if swap_states is not None:
        patch = PatchSpec(
            site="resid",
            layer=layer,
            rel_positions=[e.position("subj") for e in encs],
            values=swap_states.to(device),
        )
    return run_greedy(
        model,
        tok,
        encs,
        batch_size=batch_size,
        max_new_tokens=max_new_tokens,
        device=device,
        patch=patch,
    ).gen_text


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--donor", default=None, help="donor model key (default: qwen2.5-7b on >=20 GB CUDA, else qwen2.5-0.5b)")
    ap.add_argument("--recipient", default=None, help="recipient model key (default: qwen2.5-1.5b on >=20 GB CUDA, else smollm2-360m)")
    ap.add_argument("--donor-layer", type=int, default=None, help="donor residual layer (default: published layer or 42%% depth)")
    ap.add_argument("--recipient-layer", type=int, default=None, help="recipient residual layer (default: published layer or 28%% depth)")
    ap.add_argument("--entity", default="France", help="donor entity whose hidden state is transferred (default: France)")
    ap.add_argument("--context", default="Germany", help="recipient prompt entity to overwrite (default: Germany)")
    ap.add_argument("--relation", default="capital", choices=sorted(RELATION_TEMPLATES.keys()), help="factual relation (default: capital)")
    ap.add_argument("--facts", default=str(ROOT / "data" / "facts.jsonl"), help="path to facts.jsonl")
    ap.add_argument("--max-facts", type=int, default=None, help="optional subsample of facts for faster fitting")
    ap.add_argument("--eval-heldout", action="store_true", help="also evaluate transfer accuracy across held-out test facts")
    ap.add_argument("--device", default="auto", help="device: auto (CUDA > MPS > CPU), cuda, mps, or cpu")
    ap.add_argument("--precision", default=None, choices=("bf16", "fp32"), help="model precision (default: bf16 on CUDA, fp32 on MPS/CPU)")
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--max-new-tokens", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="optional JSONL file to save swap outputs")
    ap.add_argument("--dry-run", action="store_true", help="print resolved configuration and exit without loading models")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    device = pick_device(args.device)
    def_donor, def_rec, def_max_facts, def_bs = default_pair(device)

    donor_spec = resolve_spec(args.donor or def_donor)
    rec_spec = resolve_spec(args.recipient or def_rec)
    la, lb = default_layers(donor_spec, rec_spec)
    la = args.donor_layer if args.donor_layer is not None else la
    lb = args.recipient_layer if args.recipient_layer is not None else lb
    max_facts = args.max_facts if args.max_facts is not None else (def_max_facts if args.donor is None and args.recipient is None else None)
    batch_size = args.batch_size or def_bs
    dtype_name = {"bf16": "bfloat16", "fp32": "float32"}[args.precision] if args.precision else None

    def _eff_dtype(spec: ModelSpec) -> str:
        if dtype_name is not None:
            return dtype_name
        return spec.dtype if device.type == "cuda" else "float32"

    prec_a, prec_b = _eff_dtype(donor_spec), _eff_dtype(rec_spec)
    prec_str = prec_a if prec_a == prec_b else f"{prec_a}/{prec_b}"
    print(f"Device    : {device} (precision={prec_str})")
    print(f"Donor     : {donor_spec.display} ({donor_spec.hf_id}) @ layer {la}")
    print(f"Recipient : {rec_spec.display} ({rec_spec.hf_id}) @ layer {lb}")
    print(f"Swap      : '{args.entity}' -> '{args.context}' (relation={args.relation})")
    if max_facts is not None:
        print(f"Fact pool : {max_facts:,} sampled facts from {args.facts}")
    if args.dry_run:
        return

    facts = load_facts(args.facts)
    splits = fact_splits(args.facts) or make_splits(facts)
    if max_facts is not None:
        keep = set(random.Random(args.seed).sample(range(len(facts)), min(max_facts, len(facts))))
        splits = {k: [i for i in v if i in keep] for k, v in splits.items()}

    eval_rows = splits["train"] + (splits["test"] if args.eval_heldout else [])
    sub_facts = [facts[i] for i in eval_rows]
    donor_fact = Fact(idx=-1, subject=args.entity, relation=args.relation, object="")
    context_fact = Fact(idx=-2, subject=args.context, relation=args.relation, object="")

    print(f"Loading donor {donor_spec.display}...", flush=True)
    donor, tok_a = load_model(donor_spec, device=device, dtype=dtype_name)
    try:
        print(f"Extracting donor states on {len(sub_facts):,} facts...", flush=True)
        Z_a_all, ok_a_list, _ = _extract_states(donor, tok_a, sub_facts, la, batch_size, args.max_new_tokens, device)
        z_a_ent, _, _ = _extract_states(donor, tok_a, [donor_fact], la, 1, args.max_new_tokens, device)
    finally:
        del donor, tok_a
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"Loading recipient {rec_spec.display}...", flush=True)
    recipient, tok_b = load_model(rec_spec, device=device, dtype=dtype_name)
    try:
        print(f"Extracting recipient states on {len(sub_facts):,} facts...", flush=True)
        Z_b_all, ok_b_list, _ = _extract_states(recipient, tok_b, sub_facts, lb, batch_size, args.max_new_tokens, device)

        pos_of = {r: p for p, r in enumerate(eval_rows)}
        ok_a = {r: ok_a_list[p] for p, r in enumerate(eval_rows)}
        ok_b = {r: ok_b_list[p] for p, r in enumerate(eval_rows)}
        held_out_entities = {entity_key(args.entity), entity_key(args.context)}
        train_both = unique_by_prefix(
            facts,
            [r for r in splits["train"] if ok_a[r] and ok_b[r] and entity_key(facts[r].subject) not in held_out_entities],
        )
        if not train_both:
            raise RuntimeError("No shared training facts recalled by both models; increase --max-facts or choose a larger pair.")

        Z_a_train = Z_a_all[[pos_of[r] for r in train_both]]
        Z_b_train = Z_b_all[[pos_of[r] for r in train_both]]
        if len(train_both) >= 20:
            try:
                keep_idx, _ = drop_outlier_rows(Z_a_train, Z_b_train, name="transfer")
                idx_t = torch.as_tensor(keep_idx, dtype=torch.long)
                Z_a_train, Z_b_train = Z_a_train[idx_t], Z_b_train[idx_t]
            except OutlierRowsError:
                pass
        pk = PlatosKey().fit(Z_a_train, Z_b_train)
        print(f"Fitted Plato's Key on {len(Z_a_train):,} shared training entities (R={tuple(pk.R_core.shape)}, s={pk.s:.3f})\n")

        z_b_ent, _, _ = _extract_states(recipient, tok_b, [donor_fact], lb, 1, args.max_new_tokens, device)
        z_hat_ent = pk.transform(z_a_ent)

        prompt_text = render(context_fact).text
        records = []
        for label, state in [("No swap", None), ("Within-model", z_b_ent), ("Plato's Key", z_hat_ent)]:
            out = _generate_with_swap(recipient, tok_b, [context_fact], lb, state, 1, args.max_new_tokens, device)[0].strip()
            print(f"  {label:>13} | {prompt_text} {out}")
            records.append({"mode": label, "prompt": prompt_text, "completion": out, "donor_entity": args.entity})

        if args.eval_heldout:
            rng = random.Random(args.seed)
            test_both = [r for r in splits["test"] if ok_a[r] and ok_b[r]]
            rec_pool = [r for r in splits["test"] if ok_b[r]]
            pairs = []
            for tr in test_both:
                tf = facts[tr]
                cands = [
                    c for c in rec_pool
                    if facts[c].relation == tf.relation
                    and entity_key(facts[c].subject) != entity_key(tf.subject)
                    and not answers_overlap(facts[c], tf)
                ]
                if cands:
                    pairs.append((tr, rng.choice(cands)))
            if pairs:
                targets = [facts[t] for t, _ in pairs]
                contexts = [facts[c] for _, c in pairs]
                Z_a_te = Z_a_all[[pos_of[t] for t, _ in pairs]]
                Z_b_te = Z_b_all[[pos_of[t] for t, _ in pairs]]
                acc = {}
                for name, state in [("No swap", None), ("Within-model", Z_b_te), ("Plato's Key", pk.transform(Z_a_te))]:
                    outs = _generate_with_swap(recipient, tok_b, contexts, lb, state, batch_size, args.max_new_tokens, device)
                    acc[name] = sum(grade(o, t).correct for o, t in zip(outs, targets)) / len(targets)
                pk_acc = acc["Plato's Key"]
                ret = pk_acc / acc["Within-model"] if acc["Within-model"] > 0 else float("nan")
                print(f"\nHeld-out evaluation ({len(targets):,} pairs):")
                print(f"  No swap      : {acc['No swap']:.1%}")
                print(f"  Within-model : {acc['Within-model']:.1%}")
                print(f"  Plato's Key  : {pk_acc:.1%} (retention: {ret:.1%})")
    finally:
        del recipient
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec) + "\n")
        print(f"\nSaved swap outputs to {out_path}")


if __name__ == "__main__":
    main()
