"""Section 4.2: Three-model map composition across full and entity-disjoint triples (Table 5)."""

from __future__ import annotations

import argparse
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional, Sequence

from _common import add_common_args, loaded_model, setup_run
from platos_key.chaining import LRUMapCache, run_disjoint_chain, run_full_chain
from platos_key.data import (
    ALL_1320_CHAINS,
    BALANCED_132_CHAINS,
    CHAIN_TRIPLES,
    DISJOINT_143_CHAINS,
    MODELS,
    dump_json,
    effective_batch_size,
    load_facts,
    resolve_pair_layers,
    shard_models_balanced,
)
from platos_key.extract import pick_device

log = logging.getLogger("platos_key")

CHAIN_PANELS = {
    "representative": CHAIN_TRIPLES,
    "balanced132": BALANCED_132_CHAINS,
    "disjoint143": DISJOINT_143_CHAINS,
    "all1320": ALL_1320_CHAINS,
}


def chain_out_path(results_dir: Path, A: str, B: str, C: str, eval_mode: str = "disjoint") -> Path:
    sub = "chaining" if eval_mode == "disjoint" else "chaining_full"
    return results_dir / sub / f"{A}__{B}__{C}.json"


def resolve_chain_layers(results_dir: Path, A: str, B: str, C: str) -> list[int]:
    la, lb = resolve_pair_layers(results_dir, A, B)
    _, lc = resolve_pair_layers(results_dir, B, C)
    return [la, lb, lc]


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap, default_batch_size=64)
    ap.add_argument(
        "--chains",
        default="disjoint143",
        choices=tuple(CHAIN_PANELS),
        help="chain panel: representative (12), balanced132 (132), disjoint143 (143), or all1320 (1,320)",
    )
    ap.add_argument(
        "--eval-mode",
        default="disjoint",
        choices=("disjoint", "full_only"),
        help="disjoint (entity-disjoint halves + full chain) or full_only (full chain vs. direct)",
    )
    ap.add_argument("--controls", default="full", choices=("full", "none"))
    args = ap.parse_args(argv)

    cache_dir, results_dir = setup_run(args)
    chains = list(CHAIN_PANELS[args.chains])
    by_rec: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for a, b, c in chains:
        by_rec[c].append((a, b))
    rec_order = shard_models_balanced(
        sorted(by_rec), args.shard_id, args.num_shards, counts={c: len(v) for c, v in by_rec.items()}
    )

    if args.dry_run:
        n_run = n_skip = 0
        for c in rec_order:
            for a, b in by_rec[c]:
                done = chain_out_path(results_dir, a, b, c, args.eval_mode).exists() and not args.force
                n_skip += int(done)
                n_run += int(not done)
                if len(chains) <= 150:
                    print(f"  [{args.eval_mode:9s}] {a:14s} -> {b:14s} -> {c:14s}  status={'skip' if done else 'RUN '}")
        if len(chains) > 150:
            print(f"  [{args.eval_mode:9s}] panel={args.chains} shard={args.shard_id}/{args.num_shards}: run={n_run}, skip={n_skip}")
        return

    facts = load_facts(args.facts)
    device = pick_device(args.device)
    map_cache = LRUMapCache(max_entries=48)
    for C in rec_order:
        map_cache.clear()
        pending = [
            (A, B)
            for A, B in by_rec[C]
            if args.force or not chain_out_path(results_dir, A, B, C, args.eval_mode).exists()
        ]
        if not pending:
            continue
        with loaded_model(MODELS[C], device, args.dtype) as (model, tok):
            bs = effective_batch_size(C, args.batch_size)
            verified_layers: set[int] = set()
            gen_cache: dict[tuple[Any, ...], dict[int, tuple[str, bool]]] = {}
            for A, B in pending:
                layers = resolve_chain_layers(results_dir, A, B, C)
                if args.eval_mode == "disjoint":
                    out = run_disjoint_chain(
                        model, tok, facts,
                        cache_dir=cache_dir, A=A, B=B, C=C, layers=layers, device=device,
                        controls_mode=args.controls, seed=args.seed, batch_size=bs,
                        max_new_tokens=args.max_new_tokens, outliers=args.outliers, limit_rows=args.limit_rows,
                    )
                else:
                    out = run_full_chain(
                        model, tok, facts,
                        cache_dir=cache_dir, A=A, B=B, C=C, layers=layers, device=device,
                        controls_mode=args.controls, seed=args.seed, batch_size=bs,
                        max_new_tokens=args.max_new_tokens, outliers=args.outliers, limit_rows=args.limit_rows,
                        verified_layers=verified_layers, map_cache=map_cache, gen_cache=gen_cache,
                    )
                out_p = chain_out_path(results_dir, A, B, C, args.eval_mode)
                dump_json(out, out_p)
                cnd = out["conditions"]
                log.info(
                    "wrote %s (full=%.3f direct=%.3f self=%.3f)",
                    out_p,
                    cnd["map:full_chain"]["correct"]["acc"],
                    cnd["map:direct_full"]["correct"]["acc"],
                    cnd["self_patch"]["correct"]["acc"],
                )


if __name__ == "__main__":
    main()
