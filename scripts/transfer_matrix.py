"""Section 4.1: Full 12x12 cross-model transfer matrix (132 directed pairs + 5 controls on 20 primary pairs)."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any, Optional, Sequence

import torch

from _common import add_common_args, group_pairs_by_recipient, loaded_model, setup_run
from platos_key.data import (
    ALL_12X12_PAIRS,
    MODEL_NAMES,
    MODELS,
    PRIMARY_PAIRS,
    dump_json,
    effective_batch_size,
    load_facts,
    load_json,
)
from platos_key.eval import run_transfer
from platos_key.extract import pick_device
from platos_key.layers import recipient_search_layers, resolve_key_band, select_layers_causal_dev

log = logging.getLogger("platos_key")
PRIMARY_SET = frozenset(PRIMARY_PAIRS)


def matrix_out_path(results_dir: Path, A: str, B: str) -> Path:
    return results_dir / "matrix" / f"{A}__{B}.json"


def selection_out_path(results_dir: Path, A: str, B: str, site: str = "resid", position: str = "subj") -> Path:
    return results_dir / "selection" / f"{A}__{B}__{site}_{position}.json"


def run_recipient_pairs(
    model: Any,
    tok: Any,
    facts: Sequence,
    *,
    cache_dir: Path,
    results_dir: Path,
    B: str,
    donors: Sequence[str],
    device: torch.device | str,
    site: str = "resid",
    position: str = "subj",
    use_layer_window: bool = True,
    dev_n: int = 300,
    search_max_new_tokens: int = 6,
    max_new_tokens: int = 24,
    batch_size: int = 64,
    outliers: str = "drop",
    seed: int = 0,
    limit_rows: Optional[int] = None,
    force: bool = False,
) -> list[dict[str, Any]]:
    """Run validation layer selection and held-out transfer for every donor into loaded recipient B."""
    completed: list[dict[str, Any]] = []
    LB = recipient_search_layers(B, cache_dir, results_dir, use_layer_window=use_layer_window)

    for A in donors:
        out_p = matrix_out_path(results_dir, A, B)
        if out_p.exists() and not force:
            log.info("skip %s->%s: %s exists", A, B, out_p)
            completed.append({"donor": A, "recipient": B, "status": "skipped", "path": str(out_p)})
            continue

        sel_p = selection_out_path(results_dir, A, B, site, position)
        if sel_p.exists() and not force:
            sel = load_json(sel_p)
            layers = [int(x) for x in sel["causal_dev"]["layers"]]
            log.info("%s->%s: loaded saved layers %s", A, B, layers)
        else:
            LA = resolve_key_band(A, cache_dir, results_dir)
            log.info("%s->%s: validation search over %d x %d cells (%d-token decode)", A, B, len(LA), len(LB), search_max_new_tokens)
            sel = select_layers_causal_dev(
                model,
                tok,
                facts,
                cache_dir=cache_dir,
                A=A,
                B=B,
                LA=LA,
                LB=LB,
                device=device,
                site=site,
                position=position,
                outliers=outliers,
                n_dev=dev_n,
                batch_size=batch_size,
                search_max_new_tokens=search_max_new_tokens,
                seed=seed,
            )
            dump_json(sel, sel_p)
            layers = [int(x) for x in sel["causal_dev"]["layers"]]

        controls_mode = "full" if (A, B) in PRIMARY_SET else "none"
        res = run_transfer(
            model,
            tok,
            facts,
            cache_dir=cache_dir,
            A=A,
            B=B,
            layers=layers,
            device=device,
            site=site,
            position=position,
            controls_mode=controls_mode,
            seed=seed,
            batch_size=batch_size,
            max_new_tokens=max_new_tokens,
            outliers=outliers,
            limit_rows=limit_rows,
        )
        res.pop("per_row", None)
        res["is_primary_pair"] = (A, B) in PRIMARY_SET
        res["search_max_new_tokens"] = search_max_new_tokens
        res["use_layer_window"] = use_layer_window
        dump_json(res, out_p)
        rot = res["conditions"]["map:rotation"]["correct"]["acc"]
        sp = res["conditions"]["self_patch"]["correct"]["acc"]
        log.info("wrote %s (L%s: rot=%.3f self=%.3f controls=%s)", out_p, layers, rot, sp, controls_mode)
        completed.append({"donor": A, "recipient": B, "status": "ran", "layers": layers, "rotation": rot, "self_patch": sp, "path": str(out_p)})
    return completed


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap, default_batch_size=64)
    ap.add_argument("--recipients", nargs="+", choices=list(MODEL_NAMES), default=list(MODEL_NAMES))
    ap.add_argument("--donors", nargs="+", choices=list(MODEL_NAMES), default=list(MODEL_NAMES))
    ap.add_argument("--full-band", action="store_true", help="search full recipient pre-readout band instead of early-to-middle window")
    ap.add_argument("--dev-n", type=int, default=300)
    ap.add_argument("--search-max-new-tokens", type=int, default=6)
    args = ap.parse_args(argv)

    cache_dir, results_dir = setup_run(args)
    donor_set, rec_set = set(args.donors), set(args.recipients)
    pairs = [(a, b) for a, b in ALL_12X12_PAIRS if a in donor_set and b in rec_set]
    by_rec, rec_order = group_pairs_by_recipient(pairs, args.shard_id, args.num_shards)

    if args.dry_run:
        n_total = n_run = 0
        for b in rec_order:
            for a in by_rec[b]:
                n_total += 1
                done = matrix_out_path(results_dir, a, b).exists() and not args.force
                n_run += int(not done)
                ctrl = "full(5)" if (a, b) in PRIMARY_SET else "none(2)"
                print(f"  {a:15s} -> {b:15s}  status={'skip' if done else 'RUN ':4s}  controls={ctrl}")
        print(f"Shard {args.shard_id}/{args.num_shards}: {n_total} pairs ({n_run} to run, {n_total - n_run} done)")
        return

    facts = load_facts(args.facts)
    device = pick_device(args.device)
    for B in rec_order:
        pending = [A for A in by_rec[B] if args.force or not matrix_out_path(results_dir, A, B).exists()]
        if not pending:
            log.info("recipient %s: all %d donors complete", B, len(by_rec[B]))
            continue
        with loaded_model(MODELS[B], device, args.dtype) as (model, tok):
            run_recipient_pairs(
                model,
                tok,
                facts,
                cache_dir=cache_dir,
                results_dir=results_dir,
                B=B,
                donors=pending,
                device=device,
                use_layer_window=not args.full_band,
                dev_n=args.dev_n,
                search_max_new_tokens=args.search_max_new_tokens,
                max_new_tokens=args.max_new_tokens,
                batch_size=effective_batch_size(B, args.batch_size),
                outliers=args.outliers,
                seed=args.seed,
                limit_rows=args.limit_rows,
                force=args.force,
            )


if __name__ == "__main__":
    main()
