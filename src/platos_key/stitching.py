"""End-to-end KL stitching adapters initialized from Plato's Key (Section 4.1, Table 4).

Optimizes an unconstrained linear or residual MLP adapter by backpropagating full-vocabulary KL
divergence against the frozen recipient's self-patch next-token distribution at the first
informative answer token:
    L(f) = KL( P_B(. | c_i, patch=z_{B,i}) || P_B(. | c_i, patch=f(z_{A,i})) ).
All recipient weights remain frozen; gradients flow through layers l_B..L into the adapter via
out-of-place index_put.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Optional, Sequence

import torch
import torch.nn.functional as F

from platos_key.data import Fact
from platos_key.eval import EvalContexts
from platos_key.extract import (
    _HookBase,
    _get_hidden_in,
    _get_hidden_out,
    _set_hidden_in,
    _set_hidden_out,
    _site_target,
    assert_finite,
    forward,
    length_sorted_batches,
    make_batch,
    pad_id,
)
from platos_key.layers import answer_probe_prompts
from platos_key.maps import BaseMap, PlatosKey, _cosine_lr

log = logging.getLogger("platos_key")
Tensor = torch.Tensor


class DifferentiablePatcher(_HookBase):
    """Out-of-place residual-stream patcher preserving autograd flow into `values` through frozen layers."""

    def __init__(
        self,
        model: Any,
        site: str,
        layer: int,
        positions: Tensor,
        values: Tensor,
        seq_len: int,
    ) -> None:
        super().__init__()
        self.model = model
        self.site = site
        self.layer = layer
        self.positions = positions
        self.values = values
        self.seq_len = seq_len
        self.n_applied = 0

    def _attach(self) -> None:
        target = _site_target(self.model, self.site, self.layer)
        self._register(target.module, target.kind, self._make(target.kind))

    def _patch(self, h: Tensor) -> Optional[Tensor]:
        if h.shape[1] != self.seq_len:
            return None
        b = torch.arange(h.shape[0], device=h.device)
        pos = self.positions.to(h.device)
        val = self.values.to(device=h.device, dtype=h.dtype)
        # Out-of-place index_put creates a differentiable tensor whose gradient flows directly into `val`.
        h_new = h.index_put((b, pos), val)
        self.n_applied += 1
        return h_new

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


class _LinearStitchNet(torch.nn.Module):
    def __init__(self, d_in: int, d_out: int) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(d_in, d_out)

    def forward(self, x: Tensor) -> Tensor:
        return self.linear(x)


class _MLPStitchNet(torch.nn.Module):
    def __init__(self, d_in: int, d_out: int, hidden: int = 1024, dropout: float = 0.1) -> None:
        super().__init__()
        self.skip = torch.nn.Linear(d_in, d_out)
        self.fc1 = torch.nn.Linear(d_in, hidden)
        self.norm = torch.nn.LayerNorm(hidden)
        self.fc2 = torch.nn.Linear(hidden, d_out)
        self.drop = torch.nn.Dropout(dropout)
        torch.nn.init.zeros_(self.fc2.weight)
        torch.nn.init.zeros_(self.fc2.bias)

    def forward(self, x: Tensor) -> Tensor:
        return self.skip(x) + self.fc2(self.drop(F.gelu(self.norm(self.fc1(x)))))


@torch.no_grad()
def precompute_teacher_probs(
    model: Any,
    tok: Any,
    facts: Sequence[Fact],
    ctx: EvalContexts,
    own_states: Tensor,
    *,
    site: str,
    layer: int,
    position: str,
    batch_size: int,
    device: torch.device | str,
) -> tuple[list[Any], Tensor, Tensor]:
    """Build answer-aligned counterfactual probe prompts and cache frozen self-patch teacher probabilities on CPU."""
    rels = [facts[r].relation for r in ctx.rows]
    answers = [facts[r].object for r in ctx.rows]
    probe_encs, targets = answer_probe_prompts(tok, ctx.encs, answers, groups=rels)
    n = len(probe_encs)
    pad = pad_id(tok)
    positions = [e.position(position) for e in probe_encs]

    teacher_probs: Optional[Tensor] = None
    for idx in length_sorted_batches([e.length for e in probe_encs], batch_size):
        batch = make_batch([probe_encs[i].input_ids for i in idx], pad, device)
        sel = torch.as_tensor(idx, dtype=torch.long)
        pos_abs = batch.abs_positions([positions[i] for i in idx])
        with DifferentiablePatcher(model, site, layer, pos_abs, own_states[sel], batch.seq_len):
            logits = forward(
                model,
                dict(
                    input_ids=batch.input_ids,
                    attention_mask=batch.attention_mask,
                    position_ids=batch.position_ids,
                    use_cache=False,
                ),
                1,
            ).logits[:, -1].float()
        assert_finite(logits, "e2e teacher logits")
        probs = F.softmax(logits, dim=-1).to(dtype=torch.bfloat16).cpu()
        if teacher_probs is None:
            teacher_probs = torch.empty((n, probs.shape[1]), dtype=torch.bfloat16)
        teacher_probs[sel] = probs
    assert teacher_probs is not None
    return probe_encs, targets, teacher_probs


def _kl_div_batch(student_logits: Tensor, teacher_probs: Tensor) -> Tensor:
    """Exact mean KL(p_teacher || p_student) = sum p_t (log p_t - log p_s) in float32."""
    log_p_s = F.log_softmax(student_logits.float(), dim=-1)
    p_t = teacher_probs.to(device=student_logits.device, dtype=torch.float32)
    p_t = p_t / p_t.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    log_p_t = p_t.clamp_min(1e-12).log()
    return (p_t * (log_p_t - log_p_s)).sum(dim=-1).mean()


class E2EStitchMap(BaseMap):
    """End-to-end KL-trained model stitcher (linear or residual MLP) initialized from closed-form Plato's Key."""

    def __init__(
        self,
        arch: str = "linear",
        *,
        hidden: int = 1024,
        dropout: float = 0.1,
        lr: float = 1e-3,
        weight_decay: float = 1e-2,
        epochs: int = 15,
        batch_size: int = 32,
        patience: int = 4,
        seed: int = 0,
    ) -> None:
        if arch not in ("linear", "mlp"):
            raise ValueError(f"arch must be 'linear' or 'mlp', got {arch!r}")
        self.arch = arch
        self.name = f"e2e_{arch}_stitch"
        self.hidden = int(hidden)
        self.dropout = float(dropout)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.patience = int(patience)
        self.seed = int(seed)
        self.net: Optional[torch.nn.Module] = None
        self.mu_A: Optional[Tensor] = None
        self.mu_B: Optional[Tensor] = None
        self.s_in: float = 1.0
        self.s_out: float = 1.0
        self.extra: dict[str, Any] = {}

    def fit(self, Z_A: Tensor, Z_B: Tensor, relations=None, dev=None) -> "E2EStitchMap":
        raise RuntimeError("fit E2EStitchMap via fit_e2e(...)")

    def _init_from_procrustes(self, pk: PlatosKey, Z_A: Tensor, Z_B: Tensor, device: torch.device) -> None:
        assert pk.mu_A is not None and pk.mu_B is not None
        A = Z_A.to(device=device, dtype=torch.float32)
        B = Z_B.to(device=device, dtype=torch.float32)
        self.mu_A = pk.mu_A.to(device=device, dtype=torch.float32)
        self.mu_B = pk.mu_B.to(device=device, dtype=torch.float32)
        Xc, Yc = A - self.mu_A, B - self.mu_B
        d_in, d_out = int(A.shape[1]), int(B.shape[1])
        self.s_in = float(Xc.norm() / math.sqrt(max(Xc.numel(), 1))) or 1.0
        self.s_out = float(Yc.norm() / math.sqrt(max(Yc.numel(), 1))) or 1.0
        torch.manual_seed(self.seed)
        if self.arch == "linear":
            net: torch.nn.Module = _LinearStitchNet(d_in, d_out).to(device)
            lin = net.linear
        else:
            net = _MLPStitchNet(d_in, d_out, hidden=self.hidden, dropout=self.dropout).to(device)
            lin = net.skip
        # Exact identity initialization matching Plato's Key:
        # mu_B + s_out * ((z - mu_A) / s_in @ W^T) == mu_B + pk.s * (z - mu_A) @ pk.R
        # => W^T = (pk.s * s_in / s_out) * pk.R
        W_init = (pk.s * self.s_in / self.s_out) * pk.R.to(device=device, dtype=torch.float32)
        with torch.no_grad():
            lin.weight.copy_(W_init.T)
            lin.bias.zero_()
        self.net = net

    def _forward_diff(self, Z_A: Tensor) -> Tensor:
        assert self.net is not None and self.mu_A is not None and self.mu_B is not None
        p = next(self.net.parameters())
        X = (Z_A.to(device=p.device, dtype=torch.float32) - self.mu_A.to(p.device)) / self.s_in
        return self.mu_B.to(p.device) + self.s_out * self.net(X)

    @torch.no_grad()
    def _transform(self, Z_A: Tensor) -> Tensor:
        assert self.net is not None
        was_training = self.net.training
        self.net.eval()
        try:
            return self._forward_diff(Z_A).to(Z_A.device)
        finally:
            if was_training:
                self.net.train()

    def fit_e2e(
        self,
        model: Any,
        tok: Any,
        *,
        pk_init: PlatosKey,
        Z_A_train_fit: Tensor,
        Z_B_train_fit: Tensor,
        train_probe_encs: Sequence[Any],
        train_donor_states: Tensor,
        train_teacher_probs: Tensor,
        dev_probe_encs: Sequence[Any],
        dev_donor_states: Tensor,
        dev_teacher_probs: Tensor,
        site: str,
        layer: int,
        position: str,
        device: torch.device | str,
    ) -> "E2EStitchMap":
        """Train stitcher end-to-end against frozen recipient KL with strict dev early stopping."""
        dev = torch.device(device)
        self._init_from_procrustes(pk_init, Z_A_train_fit, Z_B_train_fit, dev)
        assert self.net is not None

        pad = pad_id(tok)
        tr_pos = [e.position(position) for e in train_probe_encs]
        dv_pos = [e.position(position) for e in dev_probe_encs]

        @torch.no_grad()
        def eval_kl(encs: Sequence[Any], pos_list: Sequence[int], d_states: Tensor, t_probs: Tensor) -> float:
            assert self.net is not None
            self.net.eval()
            tot_kl, tot_n = 0.0, 0
            for idx in length_sorted_batches([e.length for e in encs], max(self.batch_size, 64)):
                batch = make_batch([encs[i].input_ids for i in idx], pad, dev)
                sel = torch.as_tensor(idx, dtype=torch.long)
                val = self._forward_diff(d_states[sel.to(d_states.device)])
                pos_abs = batch.abs_positions([pos_list[i] for i in idx])
                with DifferentiablePatcher(model, site, layer, pos_abs, val, batch.seq_len):
                    logits = forward(
                        model,
                        dict(
                            input_ids=batch.input_ids,
                            attention_mask=batch.attention_mask,
                            position_ids=batch.position_ids,
                            use_cache=False,
                        ),
                        1,
                    ).logits[:, -1].float()
                kl = float(_kl_div_batch(logits, t_probs[sel]))
                tot_kl += kl * len(idx)
                tot_n += len(idx)
            return tot_kl / max(tot_n, 1)

        if self.arch == "mlp":
            skip_params = list(self.net.skip.parameters())
            rest_params = [p for n_, p in self.net.named_parameters() if not n_.startswith("skip.")]
            opt = torch.optim.AdamW(
                [{"params": rest_params}, {"params": skip_params, "lr": self.lr * 0.25, "weight_decay": self.weight_decay}],
                lr=self.lr,
                weight_decay=self.weight_decay,
            )
        else:
            opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)

        n_tr = len(train_probe_encs)
        steps_per_ep = max(1, math.ceil(n_tr / self.batch_size))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, _cosine_lr(steps_per_ep * max(1, self.epochs)))
        g = torch.Generator().manual_seed(self.seed)

        dev_init = eval_kl(dev_probe_encs, dv_pos, dev_donor_states, dev_teacher_probs)
        best_dev = dev_init
        best_ep = 0
        best_state = {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()}
        bad = 0
        ep_run = 0

        for ep in range(1, self.epochs + 1):
            self.net.train()
            perm = torch.randperm(n_tr, generator=g).tolist()
            for s in range(0, n_tr, self.batch_size):
                idx = perm[s : s + self.batch_size]
                batch = make_batch([train_probe_encs[i].input_ids for i in idx], pad, dev)
                sel = torch.as_tensor(idx, dtype=torch.long)
                val = self._forward_diff(train_donor_states[sel.to(train_donor_states.device)])
                pos_abs = batch.abs_positions([tr_pos[i] for i in idx])
                opt.zero_grad(set_to_none=True)
                with DifferentiablePatcher(model, site, layer, pos_abs, val, batch.seq_len):
                    logits = forward(
                        model,
                        dict(
                            input_ids=batch.input_ids,
                            attention_mask=batch.attention_mask,
                            position_ids=batch.position_ids,
                            use_cache=False,
                        ),
                        1,
                    ).logits[:, -1].float()
                loss = _kl_div_batch(logits, train_teacher_probs[sel])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                opt.step()
                sched.step()
            ep_run = ep
            cur_dev = eval_kl(dev_probe_encs, dv_pos, dev_donor_states, dev_teacher_probs)
            if cur_dev < best_dev - 1e-4:
                best_dev = cur_dev
                best_ep = ep
                best_state = {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()}
                bad = 0
            else:
                bad += 1
                if bad >= self.patience:
                    break

        self.net.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
        self.net.eval()
        self.extra = {
            "arch": self.arch,
            "lr": self.lr,
            "weight_decay": self.weight_decay,
            "n_train_prompts": n_tr,
            "n_dev_prompts": len(dev_probe_encs),
            "dev_kl_init": dev_init,
            "dev_kl_best": best_dev,
            "best_epoch": best_ep,
            "epochs_run": ep_run,
        }
        return self

    def info(self) -> dict[str, Any]:
        return {"name": self.tag, **self.extra}


def tune_e2e_stitcher(
    arch: str,
    model: Any,
    tok: Any,
    *,
    lrs: Sequence[float] = (3e-4, 1e-3),
    epochs: int = 15,
    batch_size: int = 32,
    patience: int = 4,
    seed: int = 0,
    **fit_kwargs: Any,
) -> tuple[E2EStitchMap, dict[str, Any]]:
    """Select best learning rate strictly on dev KL divergence."""
    best_m: Optional[E2EStitchMap] = None
    scores: dict[str, float] = {}
    for lr in lrs:
        cand = E2EStitchMap(
            arch=arch, lr=float(lr), epochs=epochs, batch_size=batch_size, patience=patience, seed=seed
        ).fit_e2e(model, tok, **fit_kwargs)
        sc = float(cand.extra["dev_kl_best"])
        scores[f"lr={lr:g}"] = sc
        if best_m is None or sc < float(best_m.extra["dev_kl_best"]):
            best_m = cand
    assert best_m is not None
    return best_m, {"arch": arch, "selected_lr": best_m.lr, "dev_kl_by_lr": scores, **best_m.extra}
