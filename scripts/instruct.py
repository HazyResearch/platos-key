"""Section 4.1: Instruction-tuned model transfer on completion prompts (Table 3).

Evaluates 3 instruction-tuned counterparts across 12 directed pairs:
  - 6 within-family Base <-> Instruct pairs (Llama-3.1-8B, Qwen2.5-7B, Gemma-2-9B)
  - 6 cross-family Instruct <-> Instruct pairs

Stages:
  --stage extract : Probe completion-prompt recall and cache resid_subj activations for Instruct models.
  --stage eval    : Run validation layer selection and held-out transfer with all 5 controls.
"""

from __future__ import annotations

import argparse
import logging
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional, Sequence

import torch

from _common import add_common_args, loaded_model, setup_run
from platos_key.data import (
    ALL_MODELS,
    DEFAULT_KEY_BANDS,
    INSTRUCT_EVAL_PAIRS,
    INSTRUCT_MODEL_NAMES,
    INSTRUCT_MODELS,
    INSTRUCT_TO_BASE,
    RECIPIENT_LAYER_WINDOWS,
    Fact,
    dump_json,
    effective_batch_size,
    grade,
    load_facts,
    load_json,
    render,
    sample_rows,
    shard_models_balanced,
    unseen_answer_mask,
)
from platos_key.eval import accuracy_summary, load_fit_states, run_transfer
from platos_key.extract import (
    ActivationStore,
    encode_prompt,
    extract_model,
    pick_device,
    run_greedy,
    split_rows,
)
from platos_key.layers import select_layers_causal_dev
from platos_key.maps import PlatosKey

log = logging.getLogger("platos_key")


def instruct_probe_path(results_dir: Path, model_name: str) -> Path:
    return results_dir / "instruct" / "probe" / f"{model_name}.json"


def instruct_selection_path(results_dir: Path, A: str, B: str, site: str = "resid", position: str = "subj") -> Path:
    return results_dir / "instruct" / "selection" / f"{A}__{B}__{site}_{position}.json"


def instruct_pair_path(results_dir: Path, A: str, B: str) -> Path:
    return results_dir / "instruct" / "pairs" / f"{A}__{B}.json"


def wide_donor_band(model_name: str) -> list[int]:
    """Pre-readout candidate layer band [1..hi] from the family's base checkpoint."""
    base = INSTRUCT_TO_BASE.get(model_name, model_name)
    lo, hi = DEFAULT_KEY_BANDS[base]
    return list(range(lo, hi + 1))


def wide_recipient_band(model_name: str, *, pad_lo: int = 0, pad_hi: int = 0) -> list[int]:
    """Recipient search window matching RECIPIENT_LAYER_WINDOWS (optionally widened by pad_lo/pad_hi)."""
    base = INSTRUCT_TO_BASE.get(model_name, model_name)
    lo, hi = RECIPIENT_LAYER_WINDOWS[base]
    n_layers = ALL_MODELS[model_name].n_layers
    return list(range(max(1, lo - pad_lo), min(n_layers - 1, hi + pad_hi) + 1))


@torch.no_grad()
def probe_instruct_cloze(
    model: Any,
    tok: Any,
    facts: Sequence[Fact],
    *,
    cache_dir: Path,
    model_name: str,
    device: torch.device | str,
    n_probe: int = 64,
    batch_size: int = 64,
    max_new_tokens: int = 24,
    seed: int = 0,
) -> dict[str, Any]:
    """Verify completion-prompt recall for an instruction-tuned checkpoint without chat templates."""
    dev_pool = split_rows(cache_dir, "dev") if (cache_dir / "splits.json").exists() else list(range(len(facts)))
    rows = sample_rows(dev_pool, n_probe, seed, "instruct_probe")
    encs = [encode_prompt(tok, render(facts[r])) for r in rows]
    gr = run_greedy(model, tok, encs, batch_size=batch_size, max_new_tokens=max_new_tokens, device=device)
    graded = [grade(t, facts[r]) for t, r in zip(gr.gen_text, rows)]
    acc = sum(int(g.correct) for g in graded) / max(1, len(graded))
    samples = [
        {"fact_id": int(r), "prompt": render(facts[r]).text, "gold": facts[r].object, "gen": t, "correct": bool(g.correct)}
        for r, t, g in zip(rows[:10], gr.gen_text[:10], graded[:10])
    ]
    log.info("[instruct probe] %s completion recall: %.1f%% (%d/%d)", model_name, 100.0 * acc, sum(int(g.correct) for g in graded), len(graded))
    return {
        "model": model_name,
        "hf_id": ALL_MODELS[model_name].hf_id,
        "prompt_mode": "completion_no_chat_template",
        "n_probe": len(rows),
        "raw_cloze_recall": acc,
        "n_correct": sum(int(g.correct) for g in graded),
        "samples": samples,
    }


def compute_rotation_drift_metrics(pk: PlatosKey) -> dict[str, Any]:
    """Measure orthogonal drift from identity when d_A == d_B (Base <-> Instruct)."""
    if pk.R is None:
        return {}
    R = pk.R.detach().double().cpu()
    d_A, d_B = int(R.shape[0]), int(R.shape[1])
    out: dict[str, Any] = {"d_A": d_A, "d_B": d_B, "s": float(pk.s)}
    if d_A == d_B:
        eye = torch.eye(d_A, dtype=torch.float64)
        out["mean_diag_R"] = float(torch.trace(R).item()) / float(d_A)
        out["rel_fro_R_minus_I"] = float(torch.linalg.norm(R - eye, ord="fro").item()) / math.sqrt(2.0 * d_A)
    return out


def run_instruct_pair(
    model: Any,
    tok: Any,
    facts: Sequence[Fact],
    *,
    cache_dir: Path,
    results_dir: Path,
    A: str,
    B: str,
    block: str,
    device: torch.device | str,
    site: str = "resid",
    position: str = "subj",
    dev_n: int = 192,
    pad_lo: int = 0,
    pad_hi: int = 0,
    search_max_new_tokens: int = 6,
    max_new_tokens: int = 24,
    batch_size: int = 64,
    outliers: str = "drop",
    seed: int = 0,
    limit_rows: Optional[int] = None,
    force: bool = False,
) -> dict[str, Any]:
    """Run validation layer search and held-out transfer with all 5 controls for one Instruct pair."""
    out_p = instruct_pair_path(results_dir, A, B)
    if out_p.exists() and not force:
        log.info("skip %s->%s: %s exists", A, B, out_p)
        return load_json(out_p)

    sel_p = instruct_selection_path(results_dir, A, B, site, position)
    if sel_p.exists() and not force:
        sel = load_json(sel_p)
        layers = [int(x) for x in sel["causal_dev"]["layers"]]
        log.info("[instruct] %s->%s: loaded saved layers %s", A, B, layers)
    else:
        LA = wide_donor_band(A)
        LB = wide_recipient_band(B, pad_lo=pad_lo, pad_hi=pad_hi)
        log.info("[instruct] %s->%s (%s): dev layer search over %d x %d cells", A, B, block, len(LA), len(LB))
        sel = select_layers_causal_dev(
            model, tok, facts,
            cache_dir=cache_dir, A=A, B=B, LA=LA, LB=LB, device=device,
            site=site, position=position, outliers=outliers, n_dev=dev_n,
            batch_size=batch_size, search_max_new_tokens=search_max_new_tokens, seed=seed,
        )
        sel["block"] = block
        dump_json(sel, sel_p)
        layers = [int(x) for x in sel["causal_dev"]["layers"]]

    la, lb = layers[0], layers[1]
    fit = load_fit_states(facts, cache_dir, A, B, site, position, la, lb, outliers=outliers, device=device)
    main_map = PlatosKey().fit(fit.Z_A, fit.Z_B)
    drift = compute_rotation_drift_metrics(main_map)

    res = run_transfer(
        model, tok, facts,
        cache_dir=cache_dir, A=A, B=B, layers=layers, device=device,
        site=site, position=position, main_map=main_map, controls_mode="full",
        seed=seed, batch_size=batch_size, max_new_tokens=max_new_tokens,
        outliers=outliers, limit_rows=limit_rows,
    )
    per_row = res.pop("per_row")
    unseen_map = unseen_answer_mask(facts, fit.rows, res["rows"])
    unseen_mask = [bool(unseen_map[r]) for r in res["rows"]]
    unseen_summary = {
        cname: accuracy_summary([c for c, u, v in zip(pr["correct"], unseen_mask, pr["valid"]) if u and v])
        for cname, pr in per_row.items()
    }
    res.update(
        {
            "block": block,
            "rotation_drift": drift,
            "n_unseen_answer": int(sum(unseen_mask)),
            "unseen_answer_conditions": unseen_summary,
            "search_max_new_tokens": search_max_new_tokens,
        }
    )
    dump_json(res, out_p)
    log.info(
        "[instruct] wrote %s [%s] L%s: rot=%.3f self=%.3f",
        out_p, block, layers,
        res["conditions"]["map:rotation"]["correct"]["acc"],
        res["conditions"]["self_patch"]["correct"]["acc"],
    )
    return res


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=("extract", "eval"), required=True)
    add_common_args(ap, default_batch_size=128)
    ap.add_argument("--models", nargs="+", choices=list(INSTRUCT_MODEL_NAMES), default=list(INSTRUCT_MODEL_NAMES))
    ap.add_argument("--dev-n", type=int, default=192)
    ap.add_argument("--pad-lo", type=int, default=0)
    ap.add_argument("--pad-hi", type=int, default=0)
    ap.add_argument("--search-max-new-tokens", type=int, default=6)
    args = ap.parse_args(argv)

    cache_dir, results_dir = setup_run(args)

    if args.stage == "extract":
        selected = shard_models_balanced(list(args.models), args.shard_id, args.num_shards)
        if args.dry_run:
            for m in selected:
                done = ActivationStore(cache_dir, m).exists() and not args.force
                print(f"  [instruct:extract] {m:18s} ({INSTRUCT_MODELS[m].hf_id:34s}) status={'skip' if done else 'RUN '}")
            print(f"Shard {args.shard_id}/{args.num_shards}: {len(selected)} instruct models")
            return
        facts = load_facts(args.facts)
        device = pick_device(args.device)
        for m in selected:
            if ActivationStore(cache_dir, m).exists() and not args.force:
                log.info("[instruct:extract] skip %s: cache exists", m)
                continue
            spec = INSTRUCT_MODELS[m]
            bs = effective_batch_size(m, args.batch_size)
            with loaded_model(spec, device, args.dtype) as (model, tok):
                probe = probe_instruct_cloze(
                    model, tok, facts, cache_dir=cache_dir, model_name=m, device=device, batch_size=bs, seed=args.seed
                )
                dump_json(probe, instruct_probe_path(results_dir, m))
                extract_model(
                    model, tok, facts, spec, cache_dir,
                    positions=("subj",), batch_size=bs, max_new_tokens=args.max_new_tokens, device=device,
                    facts_path=args.facts,
                )
        return

    by_rec: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for a, b, block in INSTRUCT_EVAL_PAIRS:
        by_rec[b].append((a, block))
    rec_order = shard_models_balanced(
        sorted(by_rec), args.shard_id, args.num_shards, counts={b: len(v) for b, v in by_rec.items()}
    )

    if args.dry_run:
        n_total = n_run = 0
        for b in rec_order:
            for a, block in by_rec[b]:
                n_total += 1
                done = instruct_pair_path(results_dir, a, b).exists() and not args.force
                n_run += int(not done)
                print(f"  [instruct:eval] {a:18s} -> {b:18s} ({block:20s}) status={'skip' if done else 'RUN '}")
        print(f"Shard {args.shard_id}/{args.num_shards}: {n_total} pairs ({n_run} to run, {n_total - n_run} done)")
        return

    facts = load_facts(args.facts)
    device = pick_device(args.device)
    for B in rec_order:
        pending = [(A, blk) for A, blk in by_rec[B] if args.force or not instruct_pair_path(results_dir, A, B).exists()]
        if not pending:
            log.info("[instruct:eval] recipient %s: all %d donors complete", B, len(by_rec[B]))
            continue
        with loaded_model(ALL_MODELS[B], device, args.dtype) as (model, tok):
            bs = effective_batch_size(B, args.batch_size)
            for A, block in pending:
                run_instruct_pair(
                    model, tok, facts,
                    cache_dir=cache_dir, results_dir=results_dir, A=A, B=B, block=block,
                    device=device, dev_n=args.dev_n, pad_lo=args.pad_lo, pad_hi=args.pad_hi,
                    search_max_new_tokens=args.search_max_new_tokens, max_new_tokens=args.max_new_tokens,
                    batch_size=bs, outliers=args.outliers, seed=args.seed,
                    limit_rows=args.limit_rows, force=args.force,
                )


if __name__ == "__main__":
    main()
