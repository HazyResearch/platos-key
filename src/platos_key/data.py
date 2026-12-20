"""Model checkpoints, factual dataset, splits, prompts, and grading (Section 4, Appendix A)."""

from __future__ import annotations

import csv
import functools
import hashlib
import json
import os
import random
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FACTS_PATH = REPO_ROOT / "data" / "facts.jsonl"
DEFAULT_RESULTS_DIR = REPO_ROOT / "results"
CACHE_ENV_VAR = "PLATOS_KEY_CACHE_DIR"
PROMPT_VERSION = "v6"

SPLITS = ("train", "dev", "test")
DEFAULT_SPLIT_FRACS = (0.70, 0.15, 0.15)
FILE_SPLITS = {"train": "train", "validation": "dev", "test": "test"}


@dataclass(frozen=True)
class ModelSpec:
    """Frozen base checkpoint configuration with pinned Hugging Face revision."""

    name: str
    hf_id: str
    family: str
    display: str
    n_layers: int
    dtype: str = "bfloat16"
    attn_implementation: Optional[str] = "sdpa"
    trust_remote_code: bool = False
    revision: Optional[str] = None
    boundary: str = "auto"


MODELS: dict[str, ModelSpec] = {
    m.name: m
    for m in (
        ModelSpec(
            "llama3.1-8b", "meta-llama/Llama-3.1-8B", "llama", "Llama-3.1-8B", 32,
            revision="d04e592bb4f6aa9cfee91e2e20afa771667e1d4b",
        ),
        ModelSpec(
            "qwen2.5-7b", "Qwen/Qwen2.5-7B", "qwen", "Qwen2.5-7B", 28,
            revision="d149729398750b98c0af14eb82c78cfe92750796",
        ),
        ModelSpec(
            "gemma2-9b", "google/gemma-2-9b", "gemma", "Gemma-2-9B", 42,
            attn_implementation="eager",
            revision="33c193028431c2fde6c6e51f29e6f17b60cbfac6",
        ),
        ModelSpec(
            "mistral-7b", "mistralai/Mistral-7B-v0.3", "mistral", "Mistral-7B-v0.3", 32,
            revision="caa1feb0e54d415e2df31207e5f4e273e33509b1",
        ),
        ModelSpec(
            "falcon3-7b", "tiiuae/Falcon3-7B-Base", "falcon", "Falcon3-7B", 28,
            boundary="none",
            revision="bf3d7ed586cb22a921520e2d681a9d3d7642cde8",
        ),
        ModelSpec(
            "granite3.1-2b", "ibm-granite/granite-3.1-2b-base", "granite", "Granite-3.1-2B", 40,
            revision="bcf4e33e7debde263041db41869f9cdbeaae3f01",
        ),
        ModelSpec(
            "deepseek-7b", "deepseek-ai/deepseek-llm-7b-base", "deepseek", "DeepSeek-LLM-7B", 30,
            revision="7683fea62db869066ddaff6a41d032262c490d4f",
        ),
        ModelSpec(
            "glm4-9b", "zai-org/glm-4-9b-hf", "glm", "GLM-4-9B", 40,
            revision="b44e98fcc8df0faba03a48b405356af6b91821e7",
        ),
        ModelSpec(
            "qwen2.5-1.5b", "Qwen/Qwen2.5-1.5B", "qwen", "Qwen2.5-1.5B", 28,
            revision="8faed761d45a263340a0528343f099c05c9a4323",
        ),
        ModelSpec(
            "qwen2.5-14b", "Qwen/Qwen2.5-14B", "qwen", "Qwen2.5-14B", 48,
            revision="97e1e76335b7017d8f67c08a19d103c0504298c9",
        ),
        ModelSpec(
            "gemma2-27b", "google/gemma-2-27b", "gemma", "Gemma-2-27B", 46,
            attn_implementation="eager",
            revision="938270f5272feb02779b55c2bb2fffdd0f53ff0c",
        ),
        ModelSpec(
            "llama3.2-3b", "meta-llama/Llama-3.2-3B", "llama", "Llama-3.2-3B", 28,
            revision="13afe5124825b4f3751f836b40dafda64c1ed062",
        ),
    )
}

MODEL_NAMES: tuple[str, ...] = tuple(MODELS)

# Instruction-tuned counterparts evaluated on completion prompts without chat templates (Section 4.1, Table 3).
INSTRUCT_MODELS: dict[str, ModelSpec] = {
    m.name: m
    for m in (
        ModelSpec(
            "llama3.1-8b-inst", "meta-llama/Llama-3.1-8B-Instruct", "llama", "Llama-3.1-8B-Instruct", 32,
        ),
        ModelSpec(
            "qwen2.5-7b-inst", "Qwen/Qwen2.5-7B-Instruct", "qwen", "Qwen2.5-7B-Instruct", 28,
        ),
        ModelSpec(
            "gemma2-9b-it", "google/gemma-2-9b-it", "gemma", "Gemma-2-9B-it", 42,
            attn_implementation="eager",
        ),
    )
}

INSTRUCT_MODEL_NAMES: tuple[str, ...] = tuple(INSTRUCT_MODELS)
INSTRUCT_BASE_PAIRING: tuple[tuple[str, str], ...] = (
    ("llama3.1-8b", "llama3.1-8b-inst"),
    ("qwen2.5-7b", "qwen2.5-7b-inst"),
    ("gemma2-9b", "gemma2-9b-it"),
)
INSTRUCT_TO_BASE: dict[str, str] = {inst: base for base, inst in INSTRUCT_BASE_PAIRING}

# 12 directed pairs: 6 within-family Base <-> Instruct and 6 cross-family Instruct <-> Instruct.
INSTRUCT_EVAL_PAIRS: tuple[tuple[str, str, str], ...] = tuple(
    [(base, inst, "base_to_instruct") for base, inst in INSTRUCT_BASE_PAIRING]
    + [(inst, base, "instruct_to_base") for base, inst in INSTRUCT_BASE_PAIRING]
    + [(a, b, "instruct_to_instruct") for a in INSTRUCT_MODEL_NAMES for b in INSTRUCT_MODEL_NAMES if a != b]
)

ALL_MODELS: dict[str, ModelSpec] = {**MODELS, **INSTRUCT_MODELS}

PRIMARY_PAIRS: tuple[tuple[str, str], ...] = (
    ("llama3.1-8b", "qwen2.5-7b"),
    ("llama3.1-8b", "gemma2-9b"),
    ("gemma2-9b", "llama3.1-8b"),
    ("gemma2-9b", "qwen2.5-7b"),
    ("llama3.1-8b", "mistral-7b"),
    ("llama3.1-8b", "falcon3-7b"),
    ("deepseek-7b", "llama3.1-8b"),
    ("glm4-9b", "llama3.1-8b"),
    ("granite3.1-2b", "llama3.1-8b"),
    ("qwen2.5-14b", "llama3.1-8b"),
    ("gemma2-27b", "llama3.1-8b"),
    ("llama3.2-3b", "llama3.1-8b"),
    ("llama3.1-8b", "llama3.2-3b"),
    ("qwen2.5-7b", "qwen2.5-1.5b"),
    ("qwen2.5-7b", "qwen2.5-14b"),
    ("qwen2.5-1.5b", "qwen2.5-7b"),
    ("qwen2.5-14b", "qwen2.5-1.5b"),
    ("qwen2.5-14b", "qwen2.5-7b"),
    ("gemma2-9b", "gemma2-27b"),
    ("gemma2-27b", "gemma2-9b"),
)

ALL_12X12_PAIRS: tuple[tuple[str, str], ...] = tuple(
    (a, b) for a in MODEL_NAMES for b in MODEL_NAMES if a != b
)

ALL_1320_CHAINS: tuple[tuple[str, str, str], ...] = tuple(
    (a, b, c) for a in MODEL_NAMES for b in MODEL_NAMES for c in MODEL_NAMES if a != b and b != c and a != c
)


def _build_balanced_132_chains() -> tuple[tuple[str, str, str], ...]:
    """Select one cross-family bridge B for every ordered (A, C) pair, balanced equally across all 12 models."""
    counts: Counter[str] = Counter()
    chains: list[tuple[str, str, str]] = []
    # Process cross-family (A, C) pairs first so every bridge receives equal representation.
    ordered_pairs = sorted(
        ALL_12X12_PAIRS,
        key=lambda ac: (MODELS[ac[0]].family == MODELS[ac[1]].family, MODEL_NAMES.index(ac[0]), MODEL_NAMES.index(ac[1])),
    )
    chosen: dict[tuple[str, str], tuple[str, str, str]] = {}
    for a, c in ordered_pairs:
        fa, fc = MODELS[a].family, MODELS[c].family
        cands = [b for b in MODEL_NAMES if b != a and b != c and MODELS[b].family not in (fa, fc)]
        if not cands:
            cands = [b for b in MODEL_NAMES if b != a and b != c]
        b = min(cands, key=lambda m: (counts[m], MODEL_NAMES.index(m)))
        counts[b] += 1
        chosen[(a, c)] = (a, b, c)
    for a, c in ALL_12X12_PAIRS:
        chains.append(chosen[(a, c)])
    return tuple(chains)


BALANCED_132_CHAINS: tuple[tuple[str, str, str], ...] = _build_balanced_132_chains()

# Balanced 4-fold partition over all 16 relations (Table 3).
RELATION_FOLDS_4: tuple[tuple[str, ...], ...] = (
    ("capital", "author", "birth year", "chemical symbol"),
    ("country", "place of birth", "death year", "atomic number"),
    ("citizenship", "director", "publication year", "mother"),
    ("Nobel Prize year", "founding year", "release year", "father"),
)

# 6 cross-family pairs used for end-to-end KL stitching (Table 4).
STITCHING_PAIRS: tuple[tuple[str, str], ...] = (
    ("llama3.1-8b", "qwen2.5-7b"),
    ("gemma2-9b", "qwen2.5-7b"),
    ("gemma2-9b", "llama3.1-8b"),
    ("llama3.1-8b", "mistral-7b"),
    ("llama3.1-8b", "falcon3-7b"),
    ("deepseek-7b", "llama3.1-8b"),
)

# 12 representative 3-model chains used alongside BALANCED_132_CHAINS for the 143 entity-disjoint triples (Table 5).
CHAIN_TRIPLES: tuple[tuple[str, str, str], ...] = (
    ("gemma2-9b", "qwen2.5-7b", "qwen2.5-14b"),
    ("gemma2-9b", "qwen2.5-7b", "qwen2.5-1.5b"),
    ("gemma2-27b", "gemma2-9b", "qwen2.5-7b"),
    ("gemma2-27b", "gemma2-9b", "llama3.1-8b"),
    ("llama3.1-8b", "gemma2-9b", "qwen2.5-7b"),
    ("llama3.1-8b", "qwen2.5-7b", "qwen2.5-14b"),
    ("qwen2.5-14b", "qwen2.5-1.5b", "qwen2.5-7b"),
    ("deepseek-7b", "llama3.1-8b", "qwen2.5-7b"),
    ("glm4-9b", "llama3.1-8b", "gemma2-9b"),
    ("granite3.1-2b", "llama3.1-8b", "mistral-7b"),
    ("qwen2.5-14b", "llama3.1-8b", "falcon3-7b"),
    ("gemma2-9b", "llama3.1-8b", "qwen2.5-7b"),
)

DISJOINT_143_CHAINS: tuple[tuple[str, str, str], ...] = tuple(
    dict.fromkeys([*BALANCED_132_CHAINS, *CHAIN_TRIPLES])
)

# Inclusive early-to-middle recipient layer windows [lo, hi] for validation search (Appendix A).
RECIPIENT_LAYER_WINDOWS: dict[str, tuple[int, int]] = {
    "llama3.1-8b": (5, 10),
    "qwen2.5-7b": (6, 11),
    "gemma2-9b": (11, 16),
    "mistral-7b": (5, 10),
    "falcon3-7b": (5, 10),
    "granite3.1-2b": (8, 18),
    "deepseek-7b": (6, 13),
    "glm4-9b": (8, 16),
    "qwen2.5-1.5b": (5, 10),
    "qwen2.5-14b": (15, 21),
    "gemma2-27b": (12, 18),
    "llama3.2-3b": (6, 11),
}

# Pre-readout candidate layer bands [1, hi] from attention knockout on training facts (Appendix A).
DEFAULT_KEY_BANDS: dict[str, tuple[int, int]] = {
    "llama3.1-8b": (1, 14),
    "qwen2.5-7b": (1, 19),
    "gemma2-9b": (1, 25),
    "mistral-7b": (1, 15),
    "falcon3-7b": (1, 19),
    "granite3.1-2b": (1, 29),
    "deepseek-7b": (1, 16),
    "glm4-9b": (1, 22),
    "qwen2.5-1.5b": (1, 18),
    "qwen2.5-14b": (1, 32),
    "gemma2-27b": (1, 22),
    "llama3.2-3b": (1, 11),
}


@functools.lru_cache(maxsize=8)
def published_pair_layers(results_dir: Path = DEFAULT_RESULTS_DIR) -> dict[tuple[str, str], tuple[int, int]]:
    """Load published validation-selected (donor_layer, recipient_layer) pairs from transfer_12x12.csv."""
    for base in (Path(results_dir), DEFAULT_RESULTS_DIR):
        csv_path = base / "transfer_12x12.csv"
        if csv_path.exists():
            out: dict[tuple[str, str], tuple[int, int]] = {}
            with open(csv_path, encoding="utf-8", newline="") as fh:
                for row in csv.DictReader(fh):
                    out[(row["donor"], row["recipient"])] = (int(row["donor_layer"]), int(row["recipient_layer"]))
            return out
    return {}


def resolve_pair_layers(
    results_dir: Path,
    A: str,
    B: str,
    *,
    site: str = "resid",
    position: str = "subj",
    explicit: Optional[Sequence[int]] = None,
) -> list[int]:
    """Resolve (l_A, l_B) from CLI override, saved selection/matrix JSON, or published transfer_12x12.csv."""
    if explicit is not None:
        return [int(explicit[0]), int(explicit[1])]
    sel_p = results_dir / "selection" / f"{A}__{B}__{site}_{position}.json"
    if sel_p.exists():
        sel = load_json(sel_p)
        if "causal_dev" in sel:
            return [int(x) for x in sel["causal_dev"]["layers"]]
    mat_p = results_dir / "matrix" / f"{A}__{B}.json"
    if mat_p.exists():
        return [int(x) for x in load_json(mat_p)["layers"]]
    published = published_pair_layers(Path(results_dir))
    if (A, B) in published:
        return list(published[(A, B)])
    raise FileNotFoundError(
        f"no saved swap layers for {A}->{B}; run 'python evaluate.py --experiment transfer' or pass --layers"
    )


def resolve_cache_dir(cli_path: Optional[str | Path] = None) -> Path:
    """Resolve activation cache root: explicit CLI flag > PLATOS_KEY_CACHE_DIR > repo ./activations."""
    if cli_path is not None:
        return Path(cli_path).expanduser().resolve()
    env = os.environ.get(CACHE_ENV_VAR)
    if env:
        return Path(env).expanduser().resolve()
    return (REPO_ROOT / "activations").resolve()


def spec_dict(spec: ModelSpec) -> dict:
    """Serialize a ModelSpec for cache provenance metadata."""
    d = asdict(spec)
    if d.get("boundary") == "auto":
        d.pop("boundary")
    return d


# Relative runtime weights for balanced multi-worker sharding.
MODEL_RUNTIME_WEIGHT: dict[str, float] = {
    "gemma2-27b": 12.0,
    "qwen2.5-14b": 6.0,
    "gemma2-9b": 3.5,
    "deepseek-7b": 3.0,
    "glm4-9b": 2.5,
    "llama3.1-8b": 2.5,
    "mistral-7b": 2.5,
    "qwen2.5-7b": 2.2,
    "falcon3-7b": 2.0,
    "llama3.2-3b": 2.0,
    "granite3.1-2b": 2.0,
    "qwen2.5-1.5b": 1.5,
    "gemma2-9b-it": 3.5,
    "llama3.1-8b-inst": 2.5,
    "qwen2.5-7b-inst": 2.2,
}


def shard_models_balanced(
    names: Sequence[str],
    shard_id: int = 0,
    num_shards: int = 1,
    counts: Optional[dict[str, int]] = None,
) -> list[str]:
    """Deterministic longest-processing-time-first (LPT) sharding across workers."""
    if num_shards < 1 or not (0 <= shard_id < num_shards):
        raise ValueError(f"invalid shard ({shard_id}/{num_shards})")
    if num_shards == 1:
        return list(names)
    weights = {
        m: MODEL_RUNTIME_WEIGHT.get(m, 1.0) * float(counts.get(m, 1) if counts is not None else 1)
        for m in names
    }
    ordered = sorted(names, key=lambda m: (-weights[m], m))
    buckets: list[list[str]] = [[] for _ in range(num_shards)]
    loads = [0.0] * num_shards
    for m in ordered:
        best = min(range(num_shards), key=lambda i: (loads[i], i))
        buckets[best].append(m)
        loads[best] += weights[m]
    return buckets[shard_id]


_CAP64_MODELS = frozenset({"gemma2-27b"})


def effective_batch_size(model_name: str, batch_size: int) -> int:
    """Cap batch size for large checkpoints to limit memory use."""
    bs = int(batch_size)
    return min(bs, 64) if model_name in _CAP64_MODELS else bs


TEMPLATE_LEAD = "Fact: "
_TEMPLATE_BODIES: dict[str, list[str]] = {
    "place of birth": [
        "{subject} was born in the city of",
        "The city where {subject} was born is",
        "The birthplace of {subject} was the city of",
    ],
    "author": [
        "{subject} was written by",
        "The author of {subject} is",
        "{subject} is a work by the author",
    ],
    "country": [
        "{subject} is located in the country of",
        "The country where {subject} is located is",
        "{subject} can be found in the country of",
    ],
    "birth year": [
        "{subject} was born in the year",
        "The birth year of {subject} is",
        "In terms of birth year, {subject} was born in the year",
    ],
    "citizenship": [
        "{subject} is a citizen of the country of",
        "The country of citizenship of {subject} is",
        "{subject} holds citizenship in the country of",
    ],
    "director": [
        "{subject} was directed by",
        "The director of {subject} is",
        "{subject} is a film directed by",
    ],
    "publication year": [
        "{subject} was first published in the year",
        "The publication year of {subject} is",
        "{subject} first appeared in print in the year",
    ],
    "death year": [
        "{subject} died in the year",
        "The year of death of {subject} is",
        "{subject} passed away in the year",
    ],
    "capital": [
        "The capital of {subject} is",
        "The capital city of {subject} is",
        "{subject} has its capital in",
    ],
    "Nobel Prize year": [
        "{subject} was awarded the Nobel Prize in the year",
        "{subject} won the Nobel Prize in the year",
        "The year {subject} received the Nobel Prize was",
    ],
    "father": [
        "The father of {subject} was named",
        "The name of the father of {subject} is",
        "The father of {subject} was a man named",
    ],
    "founding year": [
        "{subject} was founded in the year",
        "The founding year of {subject} is",
        "{subject} was established in the year",
    ],
    "release year": [
        "{subject} was released in the year",
        "The release year of {subject} is",
        "{subject} came out in the year",
    ],
    "mother": [
        "The mother of {subject} was named",
        "The name of the mother of {subject} is",
        "The mother of {subject} was a woman named",
    ],
    "atomic number": [
        "The atomic number of {subject} is",
        "{subject} has the atomic number",
        "{subject} is the chemical element with atomic number",
    ],
    "chemical symbol": [
        "The chemical symbol of {subject} is",
        "The chemical symbol for {subject} is",
        "{subject} has the chemical symbol",
    ],
}

RELATION_TEMPLATES: dict[str, list[str]] = {
    rel: [TEMPLATE_LEAD + body for body in bodies] for rel, bodies in _TEMPLATE_BODIES.items()
}

_LEADING_ARTICLES = ("the ", "a ", "an ")
SUBJECT_DESCRIPTORS = ("the novel ", "the film ")


@dataclass(frozen=True)
class Fact:
    """One factual triple (subject, relation, object) with accepted aliases."""

    idx: int
    subject: str
    relation: str
    object: str
    aliases: tuple[str, ...] = ()


@dataclass(frozen=True)
class Prompt:
    """Cloze prompt ending immediately before the answer."""

    fact_idx: int
    text: str
    prefix: str
    template_id: int = 0
    subj_char: int = -1


def _read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def fact_records(path: str | Path = DEFAULT_FACTS_PATH) -> list[dict]:
    """Load fact records in canonical fact_id order (0..N-1)."""
    path = Path(path)
    recs = _read_jsonl(path)
    if not any("fact_id" in r for r in recs):
        return [{**r, "fact_id": i} for i, r in enumerate(recs)]
    if not all("fact_id" in r for r in recs):
        raise ValueError(f"{path}: mixed records with and without fact_id")
    recs = sorted(recs, key=lambda r: r["fact_id"])
    if [r["fact_id"] for r in recs] != list(range(len(recs))):
        raise ValueError(f"{path}: fact ids must run 0..{len(recs) - 1}")
    return recs


def load_facts(path: str | Path = DEFAULT_FACTS_PATH, limit: Optional[int] = None) -> list[Fact]:
    """Load facts as immutable Fact instances indexed by fact_id."""
    facts: list[Fact] = []
    for r in fact_records(path):
        if r["relation"] not in RELATION_TEMPLATES:
            raise KeyError(f"unknown relation {r['relation']!r} on fact {r['fact_id']}")
        facts.append(
            Fact(
                idx=int(r["fact_id"]),
                subject=str(r["subject"]).strip(),
                relation=str(r["relation"]),
                object=str(r["object"]).strip(),
                aliases=tuple(str(a) for a in (r.get("aliases") or ())),
            )
        )
        if limit is not None and len(facts) >= limit:
            break
    return facts


def facts_digest(facts: Sequence[Fact]) -> str:
    """Stable SHA-256 prefix over all fact fields and aliases."""
    h = hashlib.sha256()
    for f in facts:
        h.update(f"{f.idx}\x00{f.subject}\x00{f.relation}\x00{f.object}\x00{json.dumps(list(f.aliases))}\n".encode())
    return h.hexdigest()[:16]


def render(fact: Fact, template_id: int = 0) -> Prompt:
    """Render a fact into its completion prompt (template 0 is canonical)."""
    tmpl = RELATION_TEMPLATES[fact.relation][template_id]
    subj = fact.subject
    if not subj.strip():
        raise ValueError(f"empty subject on fact {fact.idx}")
    head, tail = tmpl.split("{subject}")
    if head == TEMPLATE_LEAD and subj[:1].islower() and subj.lower().startswith(_LEADING_ARTICLES):
        subj = subj[0].upper() + subj[1:]
    prefix = head + subj
    return Prompt(fact_idx=fact.idx, text=prefix + tail, prefix=prefix, template_id=template_id, subj_char=len(head))


def fact_statement(fact: Fact, template_id: int = 0) -> str:
    """Render a fact as a completed statement ending with one period."""
    obj = fact.object
    return f"{render(fact, template_id).text} {obj}{'' if obj.endswith('.') else '.'}"


def worked_examples_prompt(fact: Fact, demos: Sequence[Fact], template_id: int = 0) -> Prompt:
    """Few-shot prompt: each demo statement on its own line followed by the query fact's prompt."""
    q = render(fact, template_id)
    head = "".join(fact_statement(d, template_id) + "\n" for d in demos)
    return Prompt(
        fact_idx=fact.idx,
        text=head + q.text,
        prefix=head + q.prefix,
        template_id=template_id,
        subj_char=len(head) + q.subj_char,
    )


def pick_demos(
    fact: Fact,
    pool: Sequence[Fact],
    k: int = 3,
    seed: int = 0,
    avoid: Sequence[Fact] = (),
) -> list[Fact]:
    """Deterministically sample up to k same-relation demos whose subject and answer do not overlap fact or avoid."""
    banned = tuple(dict.fromkeys((fact, *avoid)))
    keys = {entity_key(b.subject) for b in banned}
    cands = [
        d
        for d in pool
        if d.relation == fact.relation
        and entity_key(d.subject) not in keys
        and not any(answers_overlap(d, b) for b in banned)
    ]
    rng = random.Random(f"demos:{seed}:{fact.idx}")
    return rng.sample(cands, min(k, len(cands)))


def unseen_answer_mask(facts: Sequence[Fact], train_rows: Sequence[int], query_rows: Sequence[int]) -> dict[int, bool]:
    """Return {row_id: True if row_id's answer overlaps no same-relation training fact's answer}."""
    by_rel: dict[str, list[Fact]] = defaultdict(list)
    for r in train_rows:
        by_rel[facts[r].relation].append(facts[r])
    out: dict[int, bool] = {}
    for q in query_rows:
        f = facts[q]
        out[q] = not any(answers_overlap(f, tr) for tr in by_rel[f.relation])
    return out


PERSON_RELATIONS = frozenset({"father", "mother", "author", "director"})
GENERIC_ALIASES = frozenset(
    "lady tree papa dugout pete castor tiff tiffy fatty fellas burt federico ossie sukanta taslima "
    "alfred yang cape upland parachute terminus assumption cola liber revel monte pallet bandar wapping".split()
)
_WORD = re.compile(r"\w+", re.UNICODE)
_EXACT_PUNCT = frozenset(".,;:!?()[]{}\"'\n\u2014|")
_DASHES = ("-", "\u2013")
_CONTINUATION_WORDS = frozenset(
    "in on at and to where who which when during as from by after before with near for "
    "is was are were but while since until".split()
)
_RANGE_WORDS = frozenset({"to", "and", "or"})
_HONORIFICS = frozenset(
    "king queen emperor empress prince princess pharaoh tsar czar tsarina sultan duke duchess "
    "archduke archduchess count countess sir dame dr prof professor mr mrs ms".split()
)
_DESCRIPTOR_ENDS = frozenset(
    "author writer novelist poet playwright dramatist screenwriter director filmmaker journalist philosopher "
    "essayist named called".split()
)
_SENTENCE_STARTERS = frozenset("He She It They We I This That These Those His Her Its Their The A An There".split())
_REGNAL_OF = re.compile(r"^(?P<head>\S.*?\s[IVXLC]+)(?P<extra>\s[A-Z][a-z][\w'-]*)?\s+of\s+\S")
_COMMA_TITLE = re.compile(
    r"^(?P<head>[^,]+),\s+(?:\S+\s+){0,3}?(?:Duke|Duchess|Earl|Count|Countess|Marquess|Marquis|Baron|"
    r"Baroness|Baronet|Viscount|Lord|Prince|Princess|King|Queen|Emperor|Empress|Elector|Margrave)\b"
)


@functools.lru_cache(maxsize=None)
def _fold_char(ch: str) -> str:
    d = unicodedata.normalize("NFKD", ch)
    stripped = "".join(c for c in d if not 0x300 <= ord(c) < 0x370)
    out = unicodedata.normalize("NFKC", ch if stripped == d else stripped)
    return out.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')


@functools.lru_cache(maxsize=1 << 16)
def fold(s: str) -> str:
    """Normalize compatibility characters, curly quotes, and combining Latin/Greek/Cyrillic diacritics."""
    return "".join(_fold_char(ch) for ch in s)


@functools.lru_cache(maxsize=1 << 16)
def _tokens(folded: str, casefold: bool) -> tuple[tuple[str, int, int], ...]:
    return tuple(
        ((m.group(0).casefold() if casefold else m.group(0)), m.start(), m.end())
        for m in _WORD.finditer(folded)
    )


def _drop_article(ws: Sequence) -> Sequence:
    return ws[1:] if len(ws) > 1 and ws[0][0].lower() in ("the", "a", "an") else ws


def _drop_honorific(ws: Sequence, min_rest: int) -> Sequence:
    return ws[1:] if len(ws) > min_rest and ws[0][0].casefold() in _HONORIFICS else ws


def _norm(s: str) -> str:
    return " ".join(w for w, _, _ in _drop_article(_tokens(fold(s), True)))


def _variants(ws: Sequence, person: bool, min_rest: int, generation: bool = False) -> list[Sequence]:
    ws = _drop_article(ws)
    if not person:
        return [ws]
    dropped = _drop_honorific(ws, min_rest)
    out = [ws] if dropped is ws else [ws, dropped]
    if generation:
        out += [ws[k:] for k in range(1, 5) if len(ws) - k >= 2 and ws[k - 1][0].casefold() in _DESCRIPTOR_ENDS]
    return out


def _is_short(candidate: str) -> bool:
    return sum(ch.isalnum() for ch in candidate) <= 3


def answer_candidates(fact: Fact) -> tuple[str, ...]:
    """Accepted canonical object and filtered aliases for grading."""
    seen: set[str] = set()
    out: list[str] = []
    for j, c in enumerate((fact.object, *fact.aliases)):
        c = c.strip()
        if j > 0 and ((len(c) <= 3 and c.islower()) or c.casefold() in GENERIC_ALIASES):
            continue
        if c and c not in seen:
            seen.add(c)
            out.append(c)
    return tuple(out)


def derived_candidates(fact: Fact) -> tuple[str, ...]:
    """Short regnal forms accepted for person-name relations."""
    if fact.relation not in PERSON_RELATIONS:
        return ()
    cands = answer_candidates(fact)
    have = {_norm(c) for c in cands}
    out: list[str] = []
    for c in cands:
        m = _COMMA_TITLE.match(c)
        heads = [m.group("head").strip()] if m else []
        for h in (c, *heads):
            r = _REGNAL_OF.match(h)
            if r:
                heads.append(r.group("head") + (r.group("extra") or ""))
        for h in heads:
            ws = _drop_honorific(_drop_article(_tokens(fold(h), True)), 2)
            if len(ws) >= 2 and _norm(h) not in have:
                have.add(_norm(h))
                out.append(h)
    return tuple(out)


def _head_match(line: str, gw: Sequence, cw: Sequence, numeric: bool, own_period: bool = False) -> bool:
    n = len(cw)
    if not cw or len(gw) < n or any(g[0] != c[0] for g, c in zip(gw, cw)):
        return False
    if len(gw) == n:
        return True
    end = gw[n - 1][2]
    between = line[end : gw[n][1]]
    nxt = gw[n][0].lower()
    if own_period and between.startswith("."):
        rest = between[1:]
        rest_dash = rest.strip() in _DASHES and rest[:1].isspace() and rest[-1:].isspace()
        nxt_raw = line[gw[n][1] : gw[n][2]]
        return (
            rest_dash
            or any(ch in _EXACT_PUNCT for ch in rest)
            or nxt in _CONTINUATION_WORDS
            or nxt_raw in _SENTENCE_STARTERS
        )
    if numeric and not between.strip() and nxt in _RANGE_WORDS and len(gw) > n + 1 and gw[n + 1][0].isdigit():
        return False
    spaced_dash = between.strip() in _DASHES and between[0].isspace() and between[-1].isspace()
    if spaced_dash and numeric and nxt.isdigit():
        return False
    return spaced_dash or any(ch in _EXACT_PUNCT for ch in between) or nxt in _CONTINUATION_WORDS


def _scan(line: str, candidates: Sequence[str], person: bool) -> bool:
    for cand in candidates:
        short = _is_short(cand)
        cw_all = _tokens(fold(cand), not short)
        gw_all = _tokens(line, not short)
        numeric = cand.strip().isdigit()
        own_period = fold(cand).rstrip().endswith(".")
        for cw in _variants(cw_all, person, 2):
            for gw in _variants(gw_all, person, 1, generation=True):
                if _head_match(line, gw, cw, numeric, own_period):
                    return True
    return False


@dataclass(frozen=True)
class Grade:
    correct: bool


def grade_generation(
    generation: str,
    candidates: Sequence[str],
    *,
    person: bool = False,
    derived: Sequence[str] = (),
) -> Grade:
    """Grade whether the first clause of the first line matches an accepted answer form."""
    line = fold(generation).lstrip().split("\n", 1)[0]
    return Grade(_scan(line, (*candidates, *derived), person=person))


@functools.lru_cache(maxsize=None)
def _grading_spec(fact: Fact) -> tuple[tuple[str, ...], tuple[str, ...], bool, frozenset[str]]:
    person = fact.relation in PERSON_RELATIONS
    cands, derived = answer_candidates(fact), derived_candidates(fact)
    forms = (*cands, *derived)
    firsts = frozenset(
        v[0][0].casefold()
        for c in forms
        for v in _variants(_tokens(fold(c), True), True, 1)
        if v
    )
    return cands, derived, person, firsts


def grade(generation: str, fact: Fact) -> Grade:
    """Deterministically grade a greedy continuation against a fact."""
    cands, derived, person, _ = _grading_spec(fact)
    return grade_generation(generation, cands, person=person, derived=derived)


def answers_overlap(a: Fact, b: Fact) -> bool:
    """True if any accepted answer form of one fact grades correct for the other."""
    sa, sb = _grading_spec(a), _grading_spec(b)
    if not (sa[3] & sb[3]):
        return False
    for (ca, da, _, _), (cb, db, pb, _) in ((sa, sb), (sb, sa)):
        if any(grade_generation(g, cb, person=pb, derived=db).correct for g in (*ca, *da)):
            return True
    return False


def _hash01(*parts: object) -> float:
    h = hashlib.sha256("\x00".join(map(str, parts)).encode("utf-8")).hexdigest()
    return int(h[:15], 16) / float(16**15)


@functools.lru_cache(maxsize=1 << 16)
def entity_key(subject: str) -> str:
    """Normalized subject entity key used for entity-disjoint splits and subject clustering."""
    s = subject.strip()
    low = s.casefold()
    for desc in SUBJECT_DESCRIPTORS:
        if low.startswith(desc) and len(s) > len(desc):
            s = s[len(desc) :]
            break
    return " ".join(fold(s).casefold().split())


def entity_groups(facts: Sequence[Fact]) -> dict[str, list[Fact]]:
    groups: dict[str, list[Fact]] = defaultdict(list)
    for f in facts:
        groups[entity_key(f.subject)].append(f)
    return dict(groups)


def fact_splits(path: str | Path = DEFAULT_FACTS_PATH) -> Optional[dict[str, list[int]]]:
    """Read pre-assigned subject-disjoint splits from facts.jsonl, or None if absent."""
    recs = fact_records(path)
    if not any(r.get("split") for r in recs):
        return None
    out: dict[str, list[int]] = {s: [] for s in SPLITS}
    for r in recs:
        split = r.get("split")
        if split is not None:
            out[FILE_SPLITS.get(split, split)].append(int(r["fact_id"]))
    return out


def make_splits(
    facts: Sequence[Fact],
    fracs: Sequence[float] = DEFAULT_SPLIT_FRACS,
    seed: int = 0,
    names: Sequence[str] = SPLITS,
) -> dict[str, list[int]]:
    """Build deterministic subject-disjoint train/dev/test splits balanced across relations."""
    if abs(sum(fracs) - 1.0) > 1e-9 or len(fracs) != len(names):
        raise ValueError(f"invalid split fractions {fracs}")
    groups = entity_groups(facts)
    n_rel = Counter(f.relation for f in facts)
    target = {s: {r: fr * n for r, n in n_rel.items()} for s, fr in zip(names, fracs)}
    count = {s: Counter() for s in names}
    size: Counter[str] = Counter()
    order = sorted(groups, key=lambda key: (-len(groups[key]), _hash01("split", seed, key)))
    out: dict[str, list[int]] = {s: [] for s in names}
    for key in order:
        g = groups[key]
        rels = Counter(f.relation for f in g)

        def deficit(s: str) -> tuple[float, float, float]:
            d = sum(c * (target[s][r] - count[s][r]) / max(target[s][r], 1e-9) for r, c in rels.items())
            fr = fracs[names.index(s)]
            return (d, fr * len(facts) - size[s], _hash01("tie", seed, key, s))

        best = max(names, key=deficit)
        for f in g:
            out[best].append(f.idx)
            count[best][f.relation] += 1
        size[best] += len(g)
    return {s: sorted(v) for s, v in out.items()}


def require_disjoint(**row_sets: Iterable[int]) -> None:
    """Raise RuntimeError if any two named row sets share a fact ID."""
    sets = {k: set(v) for k, v in row_sets.items()}
    names = list(sets)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            both = sets[a] & sets[b]
            if both:
                raise RuntimeError(f"{a} and {b} share {len(both)} fact IDs (e.g. {sorted(both)[:5]})")


def assert_relation_and_subject_disjoint(
    facts: Sequence[Fact],
    fit_rows: Sequence[int],
    eval_rows: Sequence[int],
) -> None:
    """Enforce zero shared fact IDs, zero shared subjects, and zero shared relations."""
    require_disjoint(fit=fit_rows, eval=eval_rows)
    shared_subjs = {entity_key(facts[i].subject) for i in fit_rows} & {
        entity_key(facts[i].subject) for i in eval_rows
    }
    if shared_subjs:
        raise RuntimeError(f"fit and eval share {len(shared_subjs)} subjects")
    shared_rels = {facts[i].relation for i in fit_rows} & {facts[i].relation for i in eval_rows}
    if shared_rels:
        raise RuntimeError(f"fit and eval share relations: {sorted(shared_rels)}")


def relation_fold_split(
    facts: Sequence[Fact],
    train_rows: Sequence[int],
    eval_rows: Sequence[int],
    held_out_relations: Sequence[str],
) -> tuple[list[int], list[int]]:
    """Filter train_rows to seen relations and eval_rows to held_out_relations with disjointness checks."""
    held = set(held_out_relations)
    fit_pool = [r for r in train_rows if facts[r].relation not in held]
    test_pool = [r for r in eval_rows if facts[r].relation in held]
    if fit_pool and test_pool:
        assert_relation_and_subject_disjoint(facts, fit_pool, test_pool)
    return fit_pool, test_pool


def unique_by_prefix(facts: Sequence[Fact], rows: Iterable[int]) -> list[int]:
    """Keep the first fact ID for each distinct canonical prompt prefix up to the subject."""
    seen: set[str] = set()
    out: list[int] = []
    for i in sorted(rows):
        pref = render(facts[i]).prefix
        if pref not in seen:
            seen.add(pref)
            out.append(i)
    return out


def dedupe(facts: Sequence[Fact], rows: Sequence[int], position: str = "subj") -> list[int]:
    """Deduplicate by prompt prefix at the subject-key position, or sort all rows at the final token."""
    return unique_by_prefix(facts, rows) if position == "subj" else sorted(rows)


def relation_rows(
    facts: Sequence[Fact],
    fit_rows: Sequence[int],
    pool_rows: Sequence[int],
    position: str = "subj",
) -> tuple[list[int], list[str]]:
    """Map each (fit_row, relation) pair carrying the same prompt prefix so relation means weight all relations."""
    if position != "subj":
        return list(range(len(fit_rows))), [facts[i].relation for i in fit_rows]
    pref_to_pos = {render(facts[i]).prefix: pos for pos, i in enumerate(fit_rows)}
    seen: set[tuple[int, str]] = set()
    positions: list[int] = []
    labels: list[str] = []
    for i in sorted(pool_rows):
        pos = pref_to_pos.get(render(facts[i]).prefix)
        if pos is None:
            continue
        key = (pos, facts[i].relation)
        if key not in seen:
            seen.add(key)
            positions.append(pos)
            labels.append(facts[i].relation)
    return positions, labels


def subject_representatives(facts: Sequence[Fact], rows: Optional[Iterable[int]] = None) -> list[int]:
    """Select one canonical fact per unique subject entity (shortest prompt prefix, tie-break by fact ID)."""
    best: dict[str, tuple[int, int]] = {}
    for i in (range(len(facts)) if rows is None else rows):
        ek = entity_key(facts[i].subject)
        cand = (len(render(facts[i]).prefix), i)
        if ek not in best or cand < best[ek]:
            best[ek] = cand
    return sorted(idx for _, idx in best.values())


def sample_rows(rows: Sequence[int], n: Optional[int], seed: int, tag: str) -> list[int]:
    """Deterministically subsample up to n rows in sorted order."""
    if n is None or len(rows) <= n:
        return list(rows)
    return sorted(random.Random(f"{tag}:{seed}").sample(list(rows), n))


def dump_json(obj: object, path: str | Path) -> Path:
    """Write JSON atomically using a process-unique temp file, creating parent directories."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def load_json(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))
