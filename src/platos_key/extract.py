"""Model loading, prompt tokenization, hooks, greedy decoding, and activation cache (Section 3, Appendix A)."""

from __future__ import annotations

import argparse
from collections import OrderedDict
import contextlib
import logging
import os
import weakref
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, NamedTuple, Optional, Sequence

import torch

from platos_key.data import (
    DEFAULT_FACTS_PATH,
    MODELS,
    PROMPT_VERSION,
    TEMPLATE_LEAD,
    Fact,
    ModelSpec,
    Prompt,
    dump_json,
    effective_batch_size,
    fact_splits,
    facts_digest,
    grade,
    load_facts,
    load_json,
    make_splits,
    render,
    resolve_cache_dir,
    shard_models_balanced,
    spec_dict,
)

log = logging.getLogger("platos_key")
Tensor = torch.Tensor

SITES = ("resid",)
SPANS = ("subj", "subj_all", "last", "non_subject", "relation")


class TokenizerPrefixError(ValueError):
    """Raised when a prompt prefix up to the subject is not an exact token prefix."""


def _cached_tok_attr(tokenizer: Any, attr: str, compute):
    if attr in getattr(tokenizer, "__dict__", {}):
        return tokenizer.__dict__[attr]
    value = compute()
    try:
        setattr(tokenizer, attr, value)
    except Exception:
        pass
    return value


def _appends_eos(tokenizer: Any) -> bool:
    def compute() -> bool:
        eos = tokenizer.eos_token_id
        ids = tokenizer("a", add_special_tokens=True)["input_ids"]
        plain = tokenizer("a", add_special_tokens=False)["input_ids"]
        return bool(eos is not None and len(ids) > len(plain) and ids[-1] == eos)

    return _cached_tok_attr(tokenizer, "_pk_appends_eos", compute)


def adds_bos(tokenizer: Any) -> bool:
    """True when the tokenizer prepends its own start token."""

    def compute() -> bool:
        ids = list(tokenizer("a", add_special_tokens=True)["input_ids"])
        plain = list(tokenizer("a", add_special_tokens=False)["input_ids"])
        special = set(getattr(tokenizer, "all_special_ids", []) or [])
        return bool(ids) and ids[0] in special and ids[:1] != plain[:1]

    return _cached_tok_attr(tokenizer, "_pk_adds_bos", compute)


def boundary_token_id(tokenizer: Any) -> Optional[int]:
    """Leading boundary token ID prepended when the tokenizer adds no start token."""

    def compute() -> Optional[int]:
        if adds_bos(tokenizer):
            return None
        for tid in (tokenizer.bos_token_id, tokenizer.eos_token_id):
            if tid is not None:
                return int(tid)
        raise ValueError("tokenizer adds no start token and defines neither BOS nor EOS")

    return _cached_tok_attr(tokenizer, "_pk_boundary_token_id", compute)


def set_boundary(tokenizer: Any, mode: str) -> None:
    if mode == "none":
        tokenizer._pk_boundary_token_id = None
    elif mode == "auto":
        if hasattr(tokenizer, "_pk_boundary_token_id"):
            delattr(tokenizer, "_pk_boundary_token_id")
    else:
        raise ValueError(f"unknown boundary mode {mode!r}")


def encode(tokenizer: Any, text: str) -> list[int]:
    """Encode prompt text with start token and without trailing EOS."""
    ids = list(tokenizer(text, add_special_tokens=True)["input_ids"])
    if _appends_eos(tokenizer) and ids and ids[-1] == tokenizer.eos_token_id:
        ids = ids[:-1]
    boundary = boundary_token_id(tokenizer)
    return ids if boundary is None else [boundary, *ids]


def get_subject_last_token_idx(tokenizer: Any, prefix: str, full_prompt: str) -> int:
    """Return the token index of the subject's final token, verifying exact prefix alignment."""
    if not full_prompt.startswith(prefix):
        raise TokenizerPrefixError(f"not a string prefix: {prefix!r} vs {full_prompt!r}")
    full_ids = encode(tokenizer, full_prompt)
    prefix_ids = encode(tokenizer, prefix)
    if len(prefix_ids) <= len(encode(tokenizer, "")):
        raise TokenizerPrefixError(f"prefix adds no tokens: {prefix!r}")
    if full_ids[: len(prefix_ids)] != prefix_ids:
        raise TokenizerPrefixError(f"tokenized prefix diverges for prompt {full_prompt!r}")
    idx = len(prefix_ids) - 1
    if idx == 0:
        raise TokenizerPrefixError(f"subject final token lands at position 0: {full_prompt!r}")
    return idx


@dataclass
class EncodedPrompt:
    prompt: Prompt
    input_ids: list[int]
    subj_idx: int
    last_idx: int
    subj_start: int = -1
    lead_end: int = -1
    query_start: int = -1

    @property
    def length(self) -> int:
        return len(self.input_ids)

    def position(self, name: str) -> int:
        if name == "subj":
            return self.subj_idx
        if name == "last":
            return self.last_idx
        raise KeyError(f"unknown position {name!r}")

    def prediction_positions(self) -> list[int]:
        q0 = self.last_idx if self.query_start < 0 else self.query_start
        return list(range(q0, self.last_idx + 1))

    def span(self, name: str) -> list[int]:
        if name in ("subj", "last"):
            return [self.position(name)]
        if name not in SPANS:
            raise KeyError(f"unknown span {name!r}")
        if self.subj_start < 0:
            raise TokenizerPrefixError(f"subject start boundary unknown for {self.prompt.text!r}")
        subj = set(range(self.subj_start, self.subj_idx + 1))
        if name == "subj_all":
            return sorted(subj)
        lo = 1
        if name == "relation":
            if self.lead_end < 0:
                raise TokenizerPrefixError(f"lead-in boundary unknown for {self.prompt.text!r}")
            lo = self.lead_end
        return [p for p in range(lo, self.prediction_positions()[0]) if p not in subj]


def _token_prefix_len(tokenizer: Any, text: str, full_ids: Sequence[int]) -> int:
    ids = encode(tokenizer, text)
    return len(ids) if list(full_ids[: len(ids)]) == ids else -1


def encode_prompt(tokenizer: Any, prompt: Prompt) -> EncodedPrompt:
    """Encode a rendered prompt and locate subject and prediction token indices."""
    subj_idx = get_subject_last_token_idx(tokenizer, prompt.prefix, prompt.text)
    ids = encode(tokenizer, prompt.text)
    subj_start = lead_end = -1
    if prompt.subj_char >= 0:
        subj_start = _token_prefix_len(tokenizer, prompt.text[: prompt.subj_char].rstrip(), ids)
        if not 1 <= subj_start <= subj_idx:
            subj_start = -1
    if prompt.text.startswith(TEMPLATE_LEAD):
        lead_end = _token_prefix_len(tokenizer, TEMPLATE_LEAD.rstrip(), ids)
        if subj_start >= 0 and lead_end > subj_start:
            lead_end = -1
    return EncodedPrompt(
        prompt=prompt,
        input_ids=ids,
        subj_idx=subj_idx,
        last_idx=len(ids) - 1,
        subj_start=subj_start,
        lead_end=lead_end,
    )


def answer_ids_in_context(tokenizer: Any, prompt_text: str, answer: str) -> list[int]:
    p_ids = encode(tokenizer, prompt_text)
    ids = encode(tokenizer, f"{prompt_text} {answer}")
    if ids[: len(p_ids)] == p_ids and len(ids) > len(p_ids):
        return ids[len(p_ids) :]
    return list(tokenizer(" " + answer, add_special_tokens=False)["input_ids"])


def split_leading_space(tokenizer: Any, ans_ids: Sequence[int]) -> tuple[list[int], list[int]]:
    ids = list(ans_ids)
    j = 0
    while j < len(ids) and not tokenizer.decode(ids[: j + 1]).strip():
        j += 1
    return ids[:j], ids[j:]


def pick_device(pref: Optional[str] = None) -> torch.device:
    """Select compute device: explicit pref > PLATOS_KEY_DEVICE env > CUDA > MPS > CPU."""
    choice = pref if (pref and pref != "auto") else os.environ.get("PLATOS_KEY_DEVICE", "auto")
    if choice and choice != "auto":
        return torch.device(choice)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _dtype_kwarg(dt: torch.dtype, version: Optional[str] = None) -> dict[str, torch.dtype]:
    """Use `dtype` on transformers >= 4.56 (including 5.x) and `torch_dtype` on earlier 4.x releases."""
    if version is None:
        import transformers

        version = transformers.__version__
    parts = []
    for tok in version.split(".")[:2]:
        digits = "".join(ch for ch in tok if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    key = "dtype" if tuple(parts) >= (4, 56) else "torch_dtype"
    return {key: dt}


def load_model(spec: ModelSpec, device: torch.device | str, dtype: Optional[str] = None):
    """Load a frozen base model and tokenizer at its pinned revision.

    Uses BF16 by default on CUDA and falls back to FP32 on MPS/CPU unless ``dtype`` is set.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = torch.device(device)
    if dtype is not None:
        dt = getattr(torch, dtype)
    elif dev.type == "cuda":
        dt = getattr(torch, spec.dtype)
    else:
        dt = torch.float32
    kw: dict[str, Any] = dict(trust_remote_code=spec.trust_remote_code, revision=spec.revision)
    if spec.attn_implementation and dev.type == "cuda":
        kw["attn_implementation"] = spec.attn_implementation
    model = AutoModelForCausalLM.from_pretrained(spec.hf_id, **_dtype_kwarg(dt), **kw)
    model.to(dev).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    tok = AutoTokenizer.from_pretrained(spec.hf_id, trust_remote_code=spec.trust_remote_code, revision=spec.revision)
    if spec.boundary != "auto":
        set_boundary(tok, spec.boundary)
    return model, tok


def pad_id(tokenizer: Any) -> int:
    for t in (tokenizer.pad_token_id, tokenizer.eos_token_id, tokenizer.bos_token_id):
        if t is not None:
            return int(t)
    return 0


def get_decoder_layers(model: Any) -> torch.nn.ModuleList:
    for chain in (
        ("model", "layers"),
        ("model", "language_model", "layers"),
        ("language_model", "model", "layers"),
        ("backbone", "layers"),
    ):
        cur = model
        for attr in chain:
            cur = getattr(cur, attr, None)
        if isinstance(cur, torch.nn.ModuleList) and len(cur) > 0:
            return cur
    raise AttributeError(f"cannot locate decoder layers on {type(model).__name__}")


def num_layers(model: Any) -> int:
    return len(get_decoder_layers(model))


def assert_finite(t: Tensor, where: str) -> None:
    if not bool(torch.isfinite(t).all()):
        raise FloatingPointError(f"non-finite values in {where} (dtype={t.dtype}, shape={tuple(t.shape)})")


def forward(model: Any, batch_kwargs: dict[str, Any], logits_to_keep: int):
    return model(**batch_kwargs, logits_to_keep=logits_to_keep)


@dataclass
class Batch:
    input_ids: Tensor
    attention_mask: Tensor
    position_ids: Tensor
    offsets: Tensor

    @property
    def seq_len(self) -> int:
        return int(self.input_ids.shape[1])

    def abs_positions(self, rel: Sequence[int]) -> Tensor:
        return self.offsets + torch.as_tensor(list(rel), dtype=torch.long, device=self.offsets.device)


def make_batch(seqs: Sequence[Sequence[int]], pad: int, device: torch.device | str) -> Batch:
    """Left-pad token sequences so every row's final token aligns at column T - 1."""
    T = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), T), pad, dtype=torch.long)
    mask = torch.zeros((len(seqs), T), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, T - len(s) :] = torch.as_tensor(list(s), dtype=torch.long)
        mask[i, T - len(s) :] = 1
    pos = (mask.cumsum(-1) - 1).clamp_min(0)
    offsets = torch.as_tensor([T - len(s) for s in seqs], dtype=torch.long)
    return Batch(ids.to(device), mask.to(device), pos.to(device), offsets.to(device))


def length_sorted_batches(lengths: Sequence[int], batch_size: int) -> list[list[int]]:
    order = sorted(range(len(lengths)), key=lambda i: (lengths[i], i))
    return [order[i : i + batch_size] for i in range(0, len(order), batch_size)]


_STOP_CACHE: dict[tuple[int, int], tuple[Any, Tensor]] = {}


def stop_token_mask(tokenizer: Any, vocab_size: int) -> Tensor:
    key = (id(tokenizer), int(vocab_size))
    hit = _STOP_CACHE.get(key)
    if hit is not None and hit[0]() is tokenizer:
        return hit[1]
    mask = torch.zeros(vocab_size, dtype=torch.bool)
    for i in range(min(vocab_size, len(tokenizer))):
        if "\n" in tokenizer.decode([i]):
            mask[i] = True
    eos = tokenizer.eos_token_id
    if eos is not None and eos < vocab_size:
        mask[eos] = True
    try:
        ref = weakref.ref(tokenizer, lambda _r, k=key: _STOP_CACHE.pop(k, None))
    except TypeError:
        ref = lambda t=tokenizer: t
    _STOP_CACHE[key] = (ref, mask)
    return mask


def trim_at_stop(ids: Sequence[int], stop_mask: Optional[Tensor]) -> list[int]:
    out = [int(i) for i in ids]
    if stop_mask is None:
        return out
    V = stop_mask.numel()
    for j, tok_id in enumerate(out):
        if tok_id < V and bool(stop_mask[tok_id]):
            return out[: j + 1]
    return out


@torch.no_grad()
def greedy_generate(
    model: Any,
    batch: Batch,
    max_new_tokens: int,
    stop_mask: Optional[Tensor] = None,
    prefill_hooks: Sequence[contextlib.AbstractContextManager] = (),
) -> Tensor:
    """Greedy KV-cached decoding with prefill-only hooks."""
    with contextlib.ExitStack() as stack:
        for h in prefill_hooks:
            stack.enter_context(h)
        out = forward(
            model,
            dict(
                input_ids=batch.input_ids,
                attention_mask=batch.attention_mask,
                position_ids=batch.position_ids,
                use_cache=True,
            ),
            1,
        )
    logits = out.logits[:, -1].float()
    assert_finite(logits, "prefill logits")
    past = out.past_key_values
    mask, pos = batch.attention_mask, batch.position_ids[:, -1:]
    toks: list[Tensor] = []
    done = torch.zeros(batch.input_ids.shape[0], dtype=torch.bool, device=logits.device)
    for step in range(max_new_tokens):
        nxt = logits.argmax(-1)
        toks.append(nxt)
        if stop_mask is not None:
            done |= stop_mask.to(nxt.device)[nxt.clamp(max=stop_mask.numel() - 1)]
            if bool(done.all()):
                break
        if step == max_new_tokens - 1:
            break
        mask = torch.cat([mask, torch.ones_like(mask[:, :1])], dim=1)
        pos = pos + 1
        out = forward(
            model,
            dict(input_ids=nxt[:, None], attention_mask=mask, position_ids=pos, past_key_values=past, use_cache=True),
            1,
        )
        logits, past = out.logits[:, -1].float(), out.past_key_values
        assert_finite(logits, f"decode step {step + 1} logits")
    return torch.stack(toks, dim=1)


class SiteTarget(NamedTuple):
    module: torch.nn.Module
    kind: str


def _site_target(model: Any, site: str, layer: int) -> SiteTarget:
    if site not in SITES:
        raise ValueError(f"unknown site {site!r}")
    blocks = get_decoder_layers(model)
    if not 0 <= layer <= len(blocks):
        raise ValueError(f"layer {layer} out of range 0..{len(blocks)}")
    return SiteTarget(blocks[0], "pre") if layer == 0 else SiteTarget(blocks[layer - 1], "post")


def _get_hidden_in(args: tuple, kwargs: dict) -> Tensor:
    if args and isinstance(args[0], Tensor):
        return args[0]
    if isinstance(kwargs.get("hidden_states"), Tensor):
        return kwargs["hidden_states"]
    raise TypeError("cannot locate hidden_states in module inputs")


def _set_hidden_in(args: tuple, kwargs: dict, h: Tensor) -> tuple[tuple, dict]:
    if args and isinstance(args[0], Tensor):
        return (h, *args[1:]), kwargs
    kw = dict(kwargs)
    kw["hidden_states"] = h
    return args, kw


def _get_hidden_out(output: Any) -> Tensor:
    if isinstance(output, Tensor):
        return output
    if isinstance(output, tuple) and output and isinstance(output[0], Tensor):
        return output[0]
    raise TypeError(f"expected Tensor or tuple module output, got {type(output).__name__}")


def _set_hidden_out(output: Any, h: Tensor) -> Any:
    if isinstance(output, Tensor):
        return h
    if isinstance(output, tuple):
        return (h, *output[1:])
    raise TypeError(f"expected Tensor or tuple module output, got {type(output).__name__}")


class _HookBase(contextlib.AbstractContextManager):
    def __init__(self) -> None:
        self.handles: list[Any] = []

    def __enter__(self):
        try:
            self._attach()
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def _attach(self) -> None:
        raise NotImplementedError

    def _register(self, module: torch.nn.Module, kind: str, fn) -> None:
        if kind == "pre":
            self.handles.append(module.register_forward_pre_hook(fn, with_kwargs=True))
        else:
            self.handles.append(module.register_forward_hook(fn))

    def __exit__(self, *exc) -> None:
        for h in self.handles:
            h.remove()
        self.handles.clear()


class ActivationRecorder(_HookBase):
    """Record float32 residual states at named positions during prefill."""

    def __init__(self, model: Any, sites: Iterable[tuple[str, int]], positions: dict[str, Tensor], seq_len: int):
        super().__init__()
        self.model = model
        self.sites = list(sites)
        self.positions = positions
        self.seq_len = seq_len
        self.records: dict[tuple[str, int, str], Tensor] = {}

    def _attach(self) -> None:
        for site, layer in self.sites:
            target = _site_target(self.model, site, layer)
            self._register(target.module, target.kind, self._make(site, layer, target.kind))

    def _make(self, site: str, layer: int, kind: str):
        def grab(h: Tensor) -> None:
            if h.shape[1] != self.seq_len:
                return
            rows = torch.arange(h.shape[0], device=h.device)
            for pname, pos in self.positions.items():
                x = h[rows, pos.to(h.device)].detach().float()
                assert_finite(x, f"recorded state ({site}, L{layer}, {pname})")
                self.records[(site, layer, pname)] = x.cpu()

        if kind == "pre":
            def fn(module, args, kwargs):
                grab(_get_hidden_in(args, kwargs))
                return None
        else:
            def fn(module, args, output):
                grab(_get_hidden_out(output))
                return None
        return fn


class ActivationPatcher(_HookBase):
    """Overwrite one token's residual state per row during prefill."""

    def __init__(
        self,
        model: Any,
        site: str,
        layer: int,
        positions: Tensor,
        values: Tensor,
        seq_len: int,
        rows: Optional[Tensor] = None,
    ):
        super().__init__()
        self.model = model
        self.site = site
        self.layer = layer
        self.positions = positions
        self.values = values
        self.seq_len = seq_len
        self.rows = rows
        self.n_applied = 0

    def _attach(self) -> None:
        target = _site_target(self.model, self.site, self.layer)
        self._register(target.module, target.kind, self._make(target.kind))

    def _patch(self, h: Tensor) -> Optional[Tensor]:
        if h.shape[1] != self.seq_len:
            return None
        h = h.clone()
        b = torch.arange(h.shape[0], device=h.device)
        pos, val = self.positions.to(h.device), self.values.to(h.device)
        if self.rows is not None:
            m = self.rows.to(h.device)
            b, pos, val = b[m], pos[m], val[m]
        h[b, pos] = val.to(dtype=h.dtype)
        self.n_applied += 1
        return h

    def _make(self, kind: str):
        if kind == "pre":
            def fn(module, args, kwargs):
                h = self._patch(_get_hidden_in(args, kwargs))
                return None if h is None else _set_hidden_in(args, kwargs, h)
        else:
            def fn(module, args, output):
                h = self._patch(_get_hidden_out(output))
                return None if h is None else _set_hidden_out(output, h)
        return fn


def _knockout_mask(mask: Optional[Tensor], blocked: Tensor, dtype: torch.dtype) -> Tensor:
    B, T, _ = blocked.shape
    if mask is None:
        causal = torch.ones(T, T, dtype=torch.bool, device=blocked.device).tril()
        mask = torch.zeros(B, 1, T, T, dtype=dtype, device=blocked.device).masked_fill(
            ~causal, torch.finfo(dtype).min
        )
    if not isinstance(mask, Tensor) or mask.dim() != 4:
        raise ValueError("attention knockout requires a 4-D attention mask (eager or sdpa)")
    mask = mask.expand(B, mask.shape[1], T, mask.shape[-1]).clone()
    blk = torch.zeros(B, 1, T, mask.shape[-1], dtype=torch.bool, device=mask.device)
    blk[:, 0, :, mask.shape[-1] - T :] = blocked.to(mask.device)
    if mask.dtype == torch.bool:
        mask &= ~blk
        allowed = mask
    else:
        lo = torch.finfo(mask.dtype).min
        mask = mask.masked_fill(blk, lo)
        allowed = mask > lo / 2
    if bool((blk.any(-1) & ~allowed.any(-1)).any()):
        raise ValueError("attention knockout removed all allowed keys for a query token")
    return mask


class AttentionKnockout(_HookBase):
    """Block specified query-to-key attention edges across a window of decoder layers."""

    def __init__(self, model: Any, layers: Sequence[int], blocked: Tensor, seq_len: int):
        super().__init__()
        self.model = model
        self.layers = sorted(set(layers))
        self.blocked = blocked
        self.seq_len = seq_len
        self.n_applied = 0

    def _attach(self) -> None:
        blocks = get_decoder_layers(self.model)
        for layer in self.layers:
            if not 1 <= layer <= len(blocks):
                raise ValueError(f"attention knockout layer {layer} out of range 1..{len(blocks)}")
            self._register(blocks[layer - 1].self_attn, "pre", self._fn)

    def _fn(self, module, args, kwargs):
        h = _get_hidden_in(args, kwargs)
        if h.shape[1] != self.seq_len or not bool(self.blocked.any()):
            return None
        kw = dict(kwargs)
        kw["attention_mask"] = _knockout_mask(kw.get("attention_mask"), self.blocked, h.dtype)
        self.n_applied += 1
        return args, kw


@dataclass
class PatchSpec:
    site: str
    layer: int
    rel_positions: list[int]
    values: Tensor
    rows: Optional[Tensor] = None


@dataclass
class GreedyResult:
    gen_ids: list[list[int]]
    gen_text: list[str]
    records: dict[tuple[str, int, str], Tensor] = field(default_factory=dict)
    patch_counts: list[int] = field(default_factory=list)


def run_greedy(
    model: Any,
    tok: Any,
    encs: Sequence[EncodedPrompt],
    *,
    batch_size: int,
    max_new_tokens: int,
    device: torch.device | str,
    patch: Optional[PatchSpec] = None,
    record_sites: Sequence[tuple[str, int]] = (),
    record_positions: Sequence[str] = ("subj",),
) -> GreedyResult:
    """Run length-sorted greedy decoding, optionally patching and/or recording residual states."""
    n = len(encs)
    pad = pad_id(tok)
    stop = stop_token_mask(tok, model.get_output_embeddings().weight.shape[0])
    gen_ids: list[list[int]] = [[] for _ in range(n)]
    records: dict[tuple[str, int, str], Tensor] = {}
    patch_counts: list[int] = []
    for idx in length_sorted_batches([e.length for e in encs], batch_size):
        batch = make_batch([encs[i].input_ids for i in idx], pad, device)
        hooks: list[Any] = []
        rec = patcher = None
        if record_sites:
            pos = {p: batch.abs_positions([encs[i].position(p) for i in idx]) for p in record_positions}
            rec = ActivationRecorder(model, record_sites, pos, batch.seq_len)
            hooks.append(rec)
        if patch is not None:
            sel = torch.as_tensor(idx, dtype=torch.long)
            rows = None if patch.rows is None else patch.rows[sel.to(patch.rows.device)]
            patcher = ActivationPatcher(
                model,
                patch.site,
                patch.layer,
                batch.abs_positions([patch.rel_positions[i] for i in idx]),
                patch.values[sel.to(patch.values.device)],
                batch.seq_len,
                rows,
            )
            hooks.append(patcher)
        out = greedy_generate(model, batch, max_new_tokens, stop, prefill_hooks=hooks).cpu()
        for j, i in enumerate(idx):
            gen_ids[i] = trim_at_stop(out[j].tolist(), stop)
        if patcher is not None:
            patch_counts.append(patcher.n_applied)
        if rec is not None:
            sel = torch.as_tensor(idx, dtype=torch.long)
            for key, val in rec.records.items():
                if key not in records:
                    records[key] = torch.empty(n, val.shape[1], dtype=torch.float32)
                records[key][sel] = val
    texts = [tok.decode(g, skip_special_tokens=True) for g in gen_ids]
    return GreedyResult(gen_ids, texts, records, patch_counts)


_ACT_LRU: OrderedDict[tuple[str, int, int], Tensor] = OrderedDict()
_ACT_LRU_MAX = 24


def _load_tensor_cached(path: Path) -> Tensor:
    st = path.stat()
    key = (str(path.resolve()), int(st.st_mtime_ns), int(st.st_size))
    hit = _ACT_LRU.get(key)
    if hit is not None:
        _ACT_LRU.move_to_end(key)
        return hit
    X = torch.load(path, map_location="cpu", weights_only=True)
    _ACT_LRU[key] = X
    while len(_ACT_LRU) > _ACT_LRU_MAX:
        _ACT_LRU.popitem(last=False)
    return X


class ActivationStore:
    """Read/write per-layer cached residual activations and zero-shot factual recall masks."""

    def __init__(self, cache_dir: str | Path, model_name: str):
        self.root = Path(cache_dir)
        self.model = model_name
        self.dir = self.root / model_name

    def exists(self) -> bool:
        return (self.dir / "meta.json").exists() and (self.dir / "native.pt").exists()

    def meta(self) -> dict[str, Any]:
        return load_json(self.dir / "meta.json")

    def path(self, site: str, pos: str, layer: int) -> Path:
        return self.dir / f"{site}_{pos}_L{layer:03d}.pt"

    def layers(self, site: str = "resid") -> list[int]:
        m = self.meta()
        sl = m.get("site_layers") or {}
        if site in sl:
            return [int(x) for x in sl[site]]
        return [int(x) for x in m.get("layers", [])]

    def native(self) -> dict[str, Any]:
        return torch.load(self.dir / "native.pt", map_location="cpu", weights_only=False)

    def load(self, site: str, pos: str, layer: int, rows: Optional[Sequence[int]] = None) -> Tensor:
        X = _load_tensor_cached(self.path(site, pos, layer))
        if rows is not None:
            return X[torch.as_tensor(list(rows), dtype=torch.long)].float()
        return X.float().clone()

    def save(self, site: str, pos: str, layer: int, tensor: Tensor) -> Path:
        self.dir.mkdir(parents=True, exist_ok=True)
        p = self.path(site, pos, layer)
        torch.save(tensor.detach().cpu().float(), p)
        return p


def load_splits(cache_dir: str | Path) -> dict[str, list[int]]:
    return load_json(Path(cache_dir) / "splits.json")["splits"]


def split_rows(cache_dir: str | Path, split: str) -> list[int]:
    return load_splits(cache_dir)[split]


def recall_mask(cache_dir: str | Path, models: Sequence[str]) -> Tensor:
    mask: Optional[Tensor] = None
    for name in models:
        c = ActivationStore(cache_dir, name).native()["correct"].bool()
        mask = c if mask is None else (mask & c)
    assert mask is not None
    return mask


def both_recall_rows(cache_dir: str | Path, models: Sequence[str], split: str) -> list[int]:
    mask = recall_mask(cache_dir, models)
    return [i for i in split_rows(cache_dir, split) if bool(mask[i])]


def load_pair(
    cache_dir: str | Path,
    A: str,
    B: str,
    rows: Sequence[int],
    site: str,
    position: str,
    la: int,
    lb: int,
    device: Optional[torch.device | str] = None,
) -> tuple[Tensor, Tensor]:
    ZA = ActivationStore(cache_dir, A).load(site, position, la, rows)
    ZB = ActivationStore(cache_dir, B).load(site, position, lb, rows)
    if device is not None:
        ZA, ZB = ZA.to(device), ZB.to(device)
    return ZA, ZB


def extract_model(
    model: Any,
    tok: Any,
    facts: Sequence[Fact],
    spec: ModelSpec,
    cache_dir: str | Path,
    *,
    layers: Optional[Sequence[int]] = None,
    positions: Sequence[str] = ("subj", "last"),
    batch_size: int = 64,
    max_new_tokens: int = 24,
    device: torch.device | str = "cuda",
    splits: Optional[dict[str, list[int]]] = None,
    facts_path: Optional[str | Path] = None,
) -> dict[str, Any]:
    """Extract and cache residual-stream hidden states and zero-shot factual recall accuracy for one model."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    splits_path = cache_dir / "splits.json"
    if not splits_path.exists():
        sp = splits if splits is not None else (fact_splits(facts_path or DEFAULT_FACTS_PATH) or make_splits(facts))
        dump_json({"facts_digest": facts_digest(facts), "splits": sp}, splits_path)

    L = num_layers(model)
    target_layers = list(range(0, L + 1)) if layers is None else [int(l) for l in layers]
    encs = [encode_prompt(tok, render(f)) for f in facts]
    sites = [("resid", l) for l in target_layers]
    gr = run_greedy(
        model,
        tok,
        encs,
        batch_size=batch_size,
        max_new_tokens=max_new_tokens,
        device=device,
        record_sites=sites,
        record_positions=positions,
    )
    correct = torch.as_tensor([grade(t, f).correct for t, f in zip(gr.gen_text, facts)], dtype=torch.bool)
    store = ActivationStore(cache_dir, spec.name)
    store.dir.mkdir(parents=True, exist_ok=True)
    for lyr in target_layers:
        for pos in positions:
            store.save("resid", pos, lyr, gr.records[("resid", lyr, pos)])
    torch.save({"correct": correct, "gen_text": gr.gen_text}, store.dir / "native.pt")
    meta = {
        "facts_digest": facts_digest(facts),
        "prompt_version": PROMPT_VERSION,
        "spec": spec_dict(spec),
        "n_layers": L,
        "layers": target_layers,
        "site_layers": {"resid": target_layers},
        "sites": ["resid"],
        "positions": list(positions),
        "n_facts": len(facts),
        "n_recalled": int(correct.sum()),
    }
    dump_json(meta, store.dir / "meta.json")
    log.info("extracted %s: %d/%d recalled (%.1f%%)", spec.name, int(correct.sum()), len(facts), 100.0 * float(correct.float().mean()))
    return meta


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Extract and cache hidden states for frozen base LLMs.")
    ap.add_argument("--models", nargs="+", choices=list(MODELS), default=list(MODELS))
    ap.add_argument("--cache-dir", default=None, help="activation cache directory (or set PLATOS_KEY_CACHE_DIR)")
    ap.add_argument("--results-dir", default=None, help="unused; accepted for CLI uniformity with evaluate.py")
    ap.add_argument("--facts", default=str(DEFAULT_FACTS_PATH))
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--positions", nargs="+", default=["subj"], choices=("subj", "last"))
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--max-new-tokens", type=int, default=24)
    ap.add_argument("--dtype", default=None, help="model precision (default: bfloat16 on CUDA, float32 on MPS/CPU)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cache_dir = resolve_cache_dir(args.cache_dir)
    selected = shard_models_balanced(list(args.models), args.shard_id, args.num_shards)
    if args.dry_run:
        for name in selected:
            done = ActivationStore(cache_dir, name).exists() and not args.force
            print(f"  [extract] {name:15s} ({MODELS[name].hf_id:36s}) status={'skip' if done else 'RUN '}")
        print(f"Shard {args.shard_id}/{args.num_shards}: {len(selected)} models")
        return

    facts = load_facts(args.facts)
    device = pick_device(args.device)
    for name in selected:
        store = ActivationStore(cache_dir, name)
        if store.exists() and not args.force:
            log.info("skip %s: cache exists under %s", name, store.dir)
            continue
        spec = MODELS[name]
        model, tok = load_model(spec, device, args.dtype)
        try:
            extract_model(
                model,
                tok,
                facts,
                spec,
                cache_dir,
                positions=args.positions,
                batch_size=effective_batch_size(name, args.batch_size),
                max_new_tokens=args.max_new_tokens,
                device=device,
                facts_path=args.facts,
            )
        finally:
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
