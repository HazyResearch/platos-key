"""Plato's Key: closed-form cross-model hidden-state transfer for frozen LLMs."""

from __future__ import annotations

from platos_key.data import (
    ALL_12X12_PAIRS,
    MODELS,
    PRIMARY_PAIRS,
    Fact,
    ModelSpec,
    grade,
    load_facts,
    make_splits,
    render,
    resolve_cache_dir,
    resolve_pair_layers,
)
from platos_key.maps import PlatosKey

__all__ = [
    "ALL_12X12_PAIRS",
    "Fact",
    "MODELS",
    "ModelSpec",
    "PRIMARY_PAIRS",
    "PlatosKey",
    "grade",
    "load_facts",
    "make_splits",
    "render",
    "resolve_cache_dir",
    "resolve_pair_layers",
]
