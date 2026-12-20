"""Section 4.3: Dark-memory storage probes and cross-model recovery across all 132 pairs (Fig. 6, Fig. 8, Table 6)."""

from __future__ import annotations

import argparse
import logging
from typing import Optional, Sequence

from _common import add_common_args, group_pairs_by_recipient, loaded_model, setup_run
from platos_key.dark_memories import (
    load_or_compute_storage,
    pair_dark_out_path,
    run_dark_memories_pair,
    storage_cache_path,
)
from platos_key.data import (
    ALL_12X12_PAIRS,
    MODELS,
    PRIMARY_PAIRS,
    dump_json,
    effective_batch_size,
    load_facts,
    resolve_pair_layers,
)
from platos_key.extract import pick_device

log = logging.getLogger("platos_key")


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap, default_batch_size=64)
    ap.add_argument("--pairs", default="all132", choices=("all132", "primary"))
    ap.add_argument(
        "--contexts",
        nargs="+",
        default=["counterfactual", "native"],
        choices=("counterfactual", "native"),
        help="swap evaluation contexts (default: counterfactual native)",
    )
    ap.add_argument("--controls", default="full", choices=("full", "none"))
    ap.add_argument("--n-examples", type=int, default=3, help="worked examples for 3-shot storage probe")
    ap.add_argument("--no-rows-jsonl", action="store_true", help="skip writing per-row JSONL files")
    ap.add_argument("--storage-only", action="store_true", help="compute only recipient storage probes and exit")
    args = ap.parse_args(argv)

    cache_dir, results_dir = setup_run(args)
    pairs = list(ALL_12X12_PAIRS if args.pairs == "all132" else PRIMARY_PAIRS)
    by_rec, rec_order = group_pairs_by_recipient(pairs, args.shard_id, args.num_shards)

    if args.dry_run:
        for b in rec_order:
            st_done = storage_cache_path(results_dir, b).exists() and not args.force
            print(f"  [storage] {b:15s}  status={'skip' if st_done else 'RUN '}")
            if not args.storage_only:
                for a in by_rec[b]:
                    done = pair_dark_out_path(results_dir, a, b).exists() and not args.force
                    print(f"  [pair   ] {a:15s} -> {b:15s}  status={'skip' if done else 'RUN '}")
        return

    facts = load_facts(args.facts)
    device = pick_device(args.device)
    rows_dir = None if args.no_rows_jsonl else (results_dir / "dark" / "pairs")

    for B in rec_order:
        storage_pending = args.force or not storage_cache_path(results_dir, B).exists()
        pending_donors = (
            []
            if args.storage_only
            else [A for A in by_rec[B] if args.force or not pair_dark_out_path(results_dir, A, B).exists()]
        )
        if not storage_pending and not pending_donors:
            log.info("recipient %s: storage and all %d donors complete", B, len(by_rec[B]))
            continue

        with loaded_model(MODELS[B], device, args.dtype) as (model, tok):
            bs = effective_batch_size(B, args.batch_size)
            storage_doc = load_or_compute_storage(
                model, tok, facts,
                cache_dir=cache_dir, results_dir=results_dir, recipient=B, device=device,
                n_examples=args.n_examples, batch_size=bs, max_new_tokens=args.max_new_tokens,
                seed=args.seed, force=args.force,
            )
            c = storage_doc["counts"]
            log.info(
                "recipient %s storage: dark=%d/%d (3-shot=%d, paraphrase=%d)",
                B, c["dark_memory"], storage_doc["n_recipient_misses"], c["worked_examples"], c["paraphrase"],
            )
            for A in pending_donors:
                layers = resolve_pair_layers(results_dir, A, B)
                out = run_dark_memories_pair(
                    model, tok, facts,
                    cache_dir=cache_dir, A=A, B=B, layers=layers, storage_doc=storage_doc,
                    device=device, contexts=args.contexts, controls_mode=args.controls,
                    seed=args.seed, batch_size=bs, max_new_tokens=args.max_new_tokens,
                    outliers=args.outliers, limit_rows=args.limit_rows, write_rows_dir=rows_dir,
                )
                out_p = pair_dark_out_path(results_dir, A, B)
                dump_json(out, out_p)
                cf = out["contexts"].get("counterfactual", {})
                dm_acc = cf.get("by_storage", {}).get("map:rotation", {}).get("dark_memory", {}).get("acc", float("nan"))
                un_acc = cf.get("by_storage_unseen", {}).get("map:rotation", {}).get("dark_memory", {}).get("acc", float("nan"))
                log.info("wrote %s (misses=%d, cf_dark=%.3f, cf_dark_unseen=%.3f)", out_p, out["n_misses"], dm_acc, un_acc)


if __name__ == "__main__":
    main()
