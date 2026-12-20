#!/usr/bin/env python3
"""Unified entry point for reproducing all Plato's Key paper experiments.

Examples:
    python evaluate.py --list
    python evaluate.py --experiment extract --cache-dir /path/to/activations
    python evaluate.py --experiment transfer --cache-dir /path/to/activations --results-dir out
    python evaluate.py --experiment dark-memories --cache-dir /path/to/activations --results-dir out --dry-run
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import Optional, Sequence

ROOT = Path(__file__).resolve().parent

EXPERIMENTS: dict[str, tuple[str, list[list[str]]]] = {
    "extract": (
        "Setup: Extract residual-stream activations across all 12 base LLMs (Table 1)",
        [["-m", "platos_key.extract"]],
    ),
    "transfer": (
        "Sec. 4.1: All 132 pairs + 5 negative controls on 20 representative pairs (Fig. 4a, Fig. 7)",
        [["scripts/transfer_matrix.py"]],
    ),
    "baselines": (
        "Sec. 4.1 & 4.2: All 13 alignment map families + top-r PCA subspace sweep (Fig. 4b, Fig. 5a, Table 4)",
        [["scripts/baselines.py", "--mode", "all", "--pairs", "all132"]],
    ),
    "stitching": (
        "Sec. 4.1: End-to-end KL stitching adapters on 6 cross-family pairs (Table 4)",
        [["scripts/stitching.py"]],
    ),
    "unseen-relations": (
        "Sec. 4.1: 4-fold held-out relation splits across all 132 pairs (Table 3)",
        [["scripts/unseen_relations.py", "--pairs", "all132"]],
    ),
    "paraphrases": (
        "Sec. 4.1: Held-out paraphrase templates (t1, t2) with fixed t0 map (Table 3)",
        [
            ["scripts/paraphrases.py", "--stage", "extract"],
            ["scripts/paraphrases.py", "--stage", "eval", "--pairs", "primary"],
        ],
    ),
    "instruct": (
        "Sec. 4.1: Instruction-tuned model transfer on completion prompts (Table 3)",
        [
            ["scripts/instruct.py", "--stage", "extract"],
            ["scripts/instruct.py", "--stage", "eval"],
        ],
    ),
    "layers": (
        "Sec. 4.1: Layer-selection baselines: fixed 30% depth, CKA, mKNN, Procrustes (Table 3)",
        [["scripts/layer_selection.py", "--pairs", "all132"]],
    ),
    "chains": (
        "Sec. 4.2: 3-model composition across 1,320 full and 143 entity-disjoint triples (Table 5)",
        [
            ["scripts/chaining.py", "--chains", "all1320", "--eval-mode", "full_only"],
            ["scripts/chaining.py", "--chains", "disjoint143", "--eval-mode", "disjoint"],
        ],
    ),
    "shared-space": (
        "Sec. 4.2: One shared GPA space across all 12 models (Fig. 2, Table 5)",
        [["scripts/shared_space.py", "--pairs", "all132"]],
    ),
    "multihop": (
        "Sec. 4.2: Multi-hop chains up to 11 hops on 12 paths vs. shared GPA space (Fig. 5b, Table 5)",
        [["scripts/multihop.py"]],
    ),
    "dark-memories": (
        "Sec. 4.3: 3-shot and paraphrase dark-memory probes and recovery across 132 pairs (Fig. 6, Fig. 8, Table 6)",
        [["scripts/dark_memories.py", "--pairs", "all132"]],
    ),
}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--experiment", choices=list(EXPERIMENTS.keys()), help="paper experiment to run")
    ap.add_argument("--list", action="store_true", help="list all available paper experiments and exit")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_parser()
    args, extra = parser.parse_known_args(argv)
    if args.list or not args.experiment:
        print("Available paper experiments:\n")
        for key, (desc, _) in EXPERIMENTS.items():
            print(f"  {key:<18s} {desc}")
        if not args.list:
            print("\nRun: python evaluate.py --experiment <name> [--cache-dir ...] [--results-dir ...] [--dry-run]")
        return

    desc, cmds = EXPERIMENTS[args.experiment]
    print(f"Running [{args.experiment}]: {desc}")
    env = os.environ.copy()
    src_dir = str(ROOT / "src")
    env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else src_dir
    for cmd_parts in cmds:
        full_cmd = [sys.executable, *cmd_parts, *extra]
        print(f"  $ {' '.join(full_cmd)}")
        subprocess.run(full_cmd, cwd=str(ROOT), env=env, check=True)


if __name__ == "__main__":
    main()
