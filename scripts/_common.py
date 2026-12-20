"""Shared CLI, sharding, and model-loading helpers for experiment scripts."""

from __future__ import annotations

import argparse
import contextlib
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterator, Optional, Sequence

import torch

from platos_key.data import (
    DEFAULT_FACTS_PATH,
    DEFAULT_RESULTS_DIR,
    ModelSpec,
    resolve_cache_dir,
    shard_models_balanced,
)
from platos_key.extract import load_model


def add_common_args(ap: argparse.ArgumentParser, *, default_batch_size: int = 64) -> None:
    """Register standard cache, output, sharding, inference, and run-control flags."""
    ap.add_argument("--cache-dir", default=None, help="activation cache directory (or set PLATOS_KEY_CACHE_DIR)")
    ap.add_argument("--results-dir", default=str(DEFAULT_RESULTS_DIR))
    ap.add_argument("--facts", default=str(DEFAULT_FACTS_PATH))
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=default_batch_size)
    ap.add_argument("--max-new-tokens", type=int, default=24)
    ap.add_argument("--outliers", default="drop", choices=("drop", "raise"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dtype", default=None, help="model precision (default: bfloat16 on CUDA, float32 on MPS/CPU)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--limit-rows", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true")


def setup_run(args: argparse.Namespace) -> tuple[Path, Path]:
    """Configure standard logging and resolve cache and results directories."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    return resolve_cache_dir(args.cache_dir), Path(args.results_dir).resolve()


def group_pairs_by_recipient(
    pairs: Sequence[tuple[str, str]],
    shard_id: int = 0,
    num_shards: int = 1,
) -> tuple[dict[str, list[str]], list[str]]:
    """Group (donor, recipient) pairs by recipient and return balanced sharded recipient order."""
    by_rec: dict[str, list[str]] = defaultdict(list)
    for donor, rec in pairs:
        by_rec[rec].append(donor)
    counts = {rec: len(donors) for rec, donors in by_rec.items()}
    rec_order = shard_models_balanced(sorted(by_rec), shard_id, num_shards, counts=counts)
    return by_rec, rec_order


@contextlib.contextmanager
def loaded_model(spec: ModelSpec, device: torch.device | str, dtype: Optional[str] = None) -> Iterator[tuple[Any, Any]]:
    """Load one frozen model and tokenizer, releasing GPU memory on exit."""
    model, tok = load_model(spec, device, dtype)
    try:
        yield model, tok
    finally:
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
