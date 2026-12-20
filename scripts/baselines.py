"""Sections 4.1 & 4.2: Alignment map baselines (Table 4) and top-r PCA subspace sweep (Fig. 5a)."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any, Optional, Sequence

import torch

from _common import add_common_args, group_pairs_by_recipient, loaded_model, setup_run
from platos_key.data import (
    ALL_12X12_PAIRS,
    MODELS,
    PRIMARY_PAIRS,
    Fact,
    dump_json,
    effective_batch_size,
    entity_key,
    load_facts,
    resolve_pair_layers,
)
from platos_key.eval import load_fit_states, paired_sign_flip_test, run_transfer
from platos_key.extract import load_pair, pick_device
from platos_key.maps import fit_map_suite

log = logging.getLogger("platos_key")

ALL_BASELINE_MAPS = (
    "rotation",
    "rotation_ls_scale",
    "ridge",
    "ridge_rescaled",
    "whitening",
    "mlp",
    "mlp_rescaled",
    "wasserstein",
    "gromov_wasserstein",
    "maiorca_std_ortho",
    "maiorca_std_ortho_rescaled",
    "relative_rep",
    "relative_rep_rescaled",
)
COMPRESSION_RANKS = (16, 32, 64, 128, 256, 512, 1024)


def baseline_out_path(results_dir: Path, mode: str, A: str, B: str) -> Path:
    return results_dir / "baselines" / mode / f"{A}__{B}.json"


def run_baselines_pair(
    model: Any,
    tok: Any,
    facts: Sequence[Fact],
    *,
    cache_dir: Path,
    A: str,
    B: str,
    layers: Sequence[int],
    map_names: Sequence[str],
    device: torch.device | str,
    site: str = "resid",
    position: str = "subj",
    controls_mode: str = "full",
    seed: int = 0,
    batch_size: int = 64,
    max_new_tokens: int = 24,
    outliers: str = "drop",
    limit_rows: Optional[int] = None,
    mlp_kwargs: Optional[dict[str, Any]] = None,
    ot_kwargs: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Fit and evaluate a suite of alignment maps on identical test rows for (A -> B)."""
    la, lb = int(layers[0]), int(layers[1])
    fit = load_fit_states(facts, cache_dir, A, B, site, position, la, lb, outliers=outliers, device=device)
    dev_pair = load_pair(cache_dir, A, B, fit.dev_rows, site, position, la, lb, device) if fit.dev_rows else None
    fitted, logs = fit_map_suite(map_names, fit.Z_A, fit.Z_B, dev=dev_pair, mlp_kwargs=mlp_kwargs, ot_kwargs=ot_kwargs)

    main_map = fitted["rotation"]
    extra = {k: v for k, v in fitted.items() if k != "rotation"}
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
        main_map=main_map,
        extra_maps=extra,
        controls_mode=controls_mode,
        seed=seed,
        batch_size=batch_size,
        max_new_tokens=max_new_tokens,
        outliers=outliers,
        limit_rows=limit_rows,
    )
    per_row = res.pop("per_row")
    clusters = [entity_key(facts[r].subject) for r in res["rows"]]
    extra_tests: dict[str, Any] = {}
    for cname in ("mlp_rescaled", "maiorca_std_ortho", "maiorca_std_ortho_rescaled", "relative_rep", "relative_rep_rescaled"):
        mkey = f"map:{cname}"
        if mkey in per_row:
            extra_tests[f"{cname}_vs_rotation"] = paired_sign_flip_test(
                per_row[mkey]["correct"], per_row["map:rotation"]["correct"], clusters
            )
    if "map:mlp_rescaled" in per_row and "map:mlp" in per_row:
        extra_tests["mlp_rescaled_vs_mlp"] = paired_sign_flip_test(
            per_row["map:mlp_rescaled"]["correct"], per_row["map:mlp"]["correct"], clusters
        )
    res["map_tuning"] = logs
    res["extra_paired_tests"] = extra_tests
    return res


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap, default_batch_size=64)
    ap.add_argument("--mode", default="all", choices=("all", "maps", "compression"))
    ap.add_argument("--pairs", default="all132", choices=("all132", "primary"))
    ap.add_argument("--ranks", default=None, help="comma-separated PCA ranks (default: 16,32,64,128,256,512,1024)")
    ap.add_argument("--controls", default="none", choices=("full", "none"))
    args = ap.parse_args(argv)

    cache_dir, results_dir = setup_run(args)
    comp_ranks = tuple(int(x.strip()) for x in args.ranks.split(",") if x.strip()) if args.ranks else COMPRESSION_RANKS
    modes = ("maps", "compression") if args.mode == "all" else (args.mode,)
    mode_maps = {
        "maps": ALL_BASELINE_MAPS,
        "compression": ("rotation", *(f"rotation_top{r}" for r in comp_ranks)),
    }

    pairs = list(ALL_12X12_PAIRS if args.pairs == "all132" else PRIMARY_PAIRS)
    by_rec, rec_order = group_pairs_by_recipient(pairs, args.shard_id, args.num_shards)

    if args.dry_run:
        for mode in modes:
            for b in rec_order:
                for a in by_rec[b]:
                    done = baseline_out_path(results_dir, mode, a, b).exists() and not args.force
                    print(f"  [{mode:12s}] {a:15s} -> {b:15s}  status={'skip' if done else 'RUN '}")
        return

    facts = load_facts(args.facts)
    device = pick_device(args.device)
    for B in rec_order:
        if not any(args.force or not baseline_out_path(results_dir, m, A, B).exists() for m in modes for A in by_rec[B]):
            continue
        with loaded_model(MODELS[B], device, args.dtype) as (model, tok):
            bs = effective_batch_size(B, args.batch_size)
            for mode in modes:
                for A in by_rec[B]:
                    out_p = baseline_out_path(results_dir, mode, A, B)
                    if out_p.exists() and not args.force:
                        continue
                    layers = resolve_pair_layers(results_dir, A, B)
                    out = run_baselines_pair(
                        model,
                        tok,
                        facts,
                        cache_dir=cache_dir,
                        A=A,
                        B=B,
                        layers=layers,
                        map_names=mode_maps[mode],
                        device=device,
                        controls_mode=args.controls,
                        seed=args.seed,
                        batch_size=bs,
                        max_new_tokens=args.max_new_tokens,
                        outliers=args.outliers,
                        limit_rows=args.limit_rows,
                    )
                    dump_json(out, out_p)
                    log.info("wrote %s", out_p)


if __name__ == "__main__":
    main()
