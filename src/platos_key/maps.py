"""Plato's Key (Eq. 1), low-rank PCA maps, and alignment baselines (Sections 3, 4.1, 4.2, Table 4)."""

from __future__ import annotations

import abc
import math
import random
from typing import Any, Callable, Optional, Sequence

import torch

Tensor = torch.Tensor
DTYPE = torch.float64
LINALG_TOL = 1e-8


class LinAlgCheckError(RuntimeError):
    """Raised when a matrix factorization fails numerical verification."""


class NonFiniteMapError(FloatingPointError):
    """Raised when a map yields NaN or Inf outputs."""


class OutlierRowsError(ValueError):
    """Raised when fit rows violate second-moment dominance thresholds."""

    def __init__(self, msg: str, stats: dict[str, Any]):
        super().__init__(msg)
        self.stats = stats


def f64(x: Tensor, device: Optional[torch.device | str] = None) -> Tensor:
    return x.to(device=device if device is not None else x.device, dtype=DTYPE)


def _orth_err(Q: Tensor) -> float:
    if not Q.numel():
        return 0.0
    eye = torch.eye(Q.shape[1], dtype=Q.dtype, device=Q.device)
    return float((Q.T @ Q - eye).abs().max())


def svd_checked(M: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Validated thin SVD M = U diag(S) Vh in float64."""
    M = f64(M)
    if not bool(torch.isfinite(M).all()):
        raise LinAlgCheckError(f"svd input {tuple(M.shape)} contains non-finite values")
    U, S, Vh = torch.linalg.svd(M, full_matrices=False)
    if not (torch.isfinite(U).all() and torch.isfinite(S).all() and torch.isfinite(Vh).all()):
        raise LinAlgCheckError("svd produced non-finite factors")
    rec = float(((U * S) @ Vh - M).norm())
    if rec > LINALG_TOL * float(M.norm()):
        raise LinAlgCheckError(f"svd relative reconstruction error {rec / max(float(M.norm()), 1e-300):.2e}")
    if max(_orth_err(U), _orth_err(Vh.T)) > LINALG_TOL:
        raise LinAlgCheckError("svd factors failed orthonormality check")
    return U, S, Vh


def eigh_checked(C: Tensor) -> tuple[Tensor, Tensor]:
    """Validated symmetric eigendecomposition in float64."""
    C = f64(C)
    if not bool(torch.isfinite(C).all()):
        raise LinAlgCheckError(f"eigh input {tuple(C.shape)} contains non-finite values")
    w, V = torch.linalg.eigh(C)
    if not (torch.isfinite(w).all() and torch.isfinite(V).all()):
        raise LinAlgCheckError("eigh produced non-finite factors")
    rec = float(((V * w) @ V.T - C).norm())
    if rec > LINALG_TOL * float(C.norm()):
        raise LinAlgCheckError(f"eigh relative reconstruction error {rec / max(float(C.norm()), 1e-300):.2e}")
    if _orth_err(V) > LINALG_TOL:
        raise LinAlgCheckError("eigh eigenvectors failed orthonormality check")
    return w, V


def pca_basis(X_centered: Tensor, k: Optional[int] = None) -> tuple[Tensor, Tensor]:
    """Top-k principal directions [d, k] and variances of centered rows [n, d] with deterministic signs."""
    X = f64(X_centered)
    n, d = X.shape
    if n - 1 < d:
        _, S, Vh = svd_checked(X)
        evecs, evals = Vh.T, S**2 / max(n - 1, 1)
    else:
        evals, evecs = eigh_checked(X.T @ X / max(n - 1, 1))
        order = torch.argsort(evals, descending=True)
        evals, evecs = evals[order], evecs[:, order]
    if k is not None:
        evals, evecs = evals[:k], evecs[:, :k]
    sign = torch.sign(evecs.gather(0, evecs.abs().argmax(0, keepdim=True)))
    sign[sign == 0] = 1
    return evecs * sign, evals


def orthogonal_procrustes(X: Tensor, Y: Tensor) -> tuple[Tensor, Tensor]:
    """Semi-orthogonal Procrustes matrix R = U V^T from thin SVD X^T Y = U diag(S) V^T."""
    U, S, Vh = svd_checked(X.T @ Y)
    bound = float(X.norm() * Y.norm())
    if float(S.sum()) > bound * (1 + 1e-9):
        raise LinAlgCheckError("Procrustes trace exceeded Holder bound")
    return U @ Vh, S


def polar(M: Tensor) -> Tensor:
    U, _, Vh = svd_checked(M)
    return U @ Vh


def haar_orthogonal(d_in: int, d_out: int, seed: int = 0, device: Optional[torch.device | str] = None) -> Tensor:
    """Seeded Haar-random semi-orthogonal [d_in, d_out] matrix in float64."""
    g = torch.Generator().manual_seed(seed)
    n = max(d_in, d_out)
    Q, Rr = torch.linalg.qr(torch.randn(n, n, generator=g, dtype=DTYPE))
    Q = Q * torch.sign(torch.diagonal(Rr))
    out = Q[:d_in, :d_out]
    return out.to(device) if device is not None else out


def check_fit_rows(
    Z: Tensor,
    *,
    name: str,
    max_ratio: float = 10.0,
    max_share: float = 0.05,
    strict: bool = True,
) -> dict[str, Any]:
    Zf = f64(Z)
    n = int(Zf.shape[0])
    finite = torch.isfinite(Zf).all(1)
    share_thr = max(max_share, 10.0 / max(n, 1))
    c = (Zf[finite] - Zf[finite].mean(0)).norm(dim=1) if bool(finite.any()) else Zf.new_zeros(0)
    med = float(c.median()) if c.numel() else 0.0
    ratio = torch.full((n,), math.inf, dtype=DTYPE, device=Zf.device)
    share = torch.full((n,), math.inf, dtype=DTYPE, device=Zf.device)
    if c.numel():
        ratio[finite] = c / med if med > 0 else torch.where(c > 0, math.inf, 0.0)
        tot = float((c**2).sum())
        share[finite] = c**2 / tot if tot > 0 else torch.zeros_like(c)
    flagged = (ratio > max_ratio) | (share > share_thr)
    rows = torch.nonzero(flagged).squeeze(1).tolist()
    stats = {
        "name": name,
        "n": n,
        "max_over_median_norm": float(ratio.max()) if n else 0.0,
        "max_row_share": float(share.max()) if n else 0.0,
        "n_flagged": len(rows),
        "flagged_rows": rows,
    }
    if rows and strict:
        raise OutlierRowsError(f"{name}: {len(rows)}/{n} fit rows flagged as outliers", stats)
    return stats


def drop_outlier_rows(
    *Zs: Tensor,
    name: str,
    max_ratio: float = 10.0,
    max_share: float = 0.05,
    max_drop_frac: float = 0.01,
    max_rounds: int = 5,
) -> tuple[list[int], dict[str, Any]]:
    """Iteratively drop row-aligned outliers across paired activation matrices."""
    n = int(Zs[0].shape[0])
    if any(int(Z.shape[0]) != n for Z in Zs):
        raise ValueError(f"{name}: row counts differ across views")
    keep, dropped, rounds = list(range(n)), [], 0
    budget = max(1, int(max_drop_frac * n))
    while True:
        idx = torch.as_tensor(keep, dtype=torch.long)
        flagged: set[int] = set()
        for side, Z in enumerate(Zs):
            st = check_fit_rows(
                Z[idx.to(Z.device)], name=f"{name}[{side}]", max_ratio=max_ratio, max_share=max_share, strict=False
            )
            flagged.update(keep[i] for i in st["flagged_rows"])
        if not flagged:
            break
        if rounds == max_rounds or len(dropped) + len(flagged) > budget:
            raise OutlierRowsError(
                f"{name}: {len(dropped) + len(flagged)}/{n} rows flagged (budget {budget})",
                {"name": name, "n": n, "dropped": sorted(dropped), "flagged": sorted(flagged)},
            )
        rounds += 1
        dropped.extend(sorted(flagged))
        keep = [i for i in keep if i not in flagged]
    return keep, {"n": n, "n_dropped": len(dropped), "dropped": sorted(dropped), "rounds": rounds}


class BaseMap(abc.ABC):
    name: str = "base"
    uses_pairs: bool = True

    @abc.abstractmethod
    def fit(
        self,
        Z_A: Tensor,
        Z_B: Tensor,
        relations: Optional[Sequence[str]] = None,
        dev: Optional[tuple[Tensor, Tensor]] = None,
    ) -> "BaseMap": ...

    @abc.abstractmethod
    def _transform(self, Z_A: Tensor) -> Tensor: ...

    def transform(self, Z_A: Tensor) -> Tensor:
        out = self._transform(Z_A)
        bad = ~torch.isfinite(out).all(1) if out.dim() == 2 else ~torch.isfinite(out)
        if bool(bad.any()):
            raise NonFiniteMapError(f"{self.tag}: produced non-finite output rows")
        return out

    @property
    def tag(self) -> str:
        return self.name

    def info(self) -> dict[str, Any]:
        return {"name": self.tag}


class LinearMap(BaseMap):
    """Affine map z_hat = mu_B + s (z - mu_A) [P_A] R_core [P_B^T] evaluated in float64."""

    name = "linear"

    def __init__(self) -> None:
        self.mu_A: Optional[Tensor] = None
        self.mu_B: Optional[Tensor] = None
        self.P_A: Optional[Tensor] = None
        self.P_B: Optional[Tensor] = None
        self.R_core: Optional[Tensor] = None
        self.s: float = 1.0
        self.extra: dict[str, Any] = {}

    def _center(self, Z_A: Tensor, Z_B: Tensor) -> tuple[Tensor, Tensor]:
        if Z_A.shape[0] != Z_B.shape[0] and self.uses_pairs:
            raise ValueError(f"row mismatch: {tuple(Z_A.shape)} vs {tuple(Z_B.shape)}")
        A, B = f64(Z_A), f64(Z_B, Z_A.device)
        self.mu_A, self.mu_B = A.mean(0), B.mean(0)
        return A - self.mu_A, B - self.mu_B

    def _lin(self, X: Tensor) -> Tensor:
        dev = X.device
        if self.P_A is not None:
            X = X @ self.P_A.to(dev)
        assert self.R_core is not None
        X = X @ self.R_core.to(dev)
        if self.P_B is not None:
            X = X @ self.P_B.to(dev).T
        return X

    def _apply(self, X: Tensor) -> Tensor:
        assert self.mu_A is not None and self.mu_B is not None
        dev = X.device
        return self.mu_B.to(dev) + self.s * self._lin(X - self.mu_A.to(dev))

    def _transform(self, Z_A: Tensor) -> Tensor:
        return self._apply(f64(Z_A)).float()

    @property
    def R(self) -> Tensor:
        assert self.R_core is not None
        R = self.R_core
        if self.P_A is not None:
            R = self.P_A @ R
        if self.P_B is not None:
            R = R @ self.P_B.T
        return R

    def affine(self) -> tuple[Tensor, Tensor]:
        assert self.mu_A is not None and self.mu_B is not None
        W = self.s * self.R
        return W, self.mu_B - self.mu_A @ W

    def info(self) -> dict[str, Any]:
        return {"name": self.tag, "s": self.s, **self.extra}


class PlatosKey(LinearMap):
    """Scaled orthogonal Procrustes map (Eq. 1): z_hat = mu_B + s (z - mu_A) R, s = ||Y||_F / ||X||_F."""

    name = "rotation"

    def fit(
        self,
        Z_A: Tensor,
        Z_B: Tensor,
        relations: Optional[Sequence[str]] = None,
        dev: Optional[tuple[Tensor, Tensor]] = None,
    ) -> "PlatosKey":
        X, Y = self._center(Z_A, Z_B)
        self.R_core, S = orthogonal_procrustes(X, Y)
        self.s = self._scale(X, Y, S, X @ self.R_core)
        rank = int((S > S[0] * 1e-10).sum()) if S.numel() and float(S[0]) > 0 else 0
        self.extra.update(n_fit=int(X.shape[0]), d_A=int(X.shape[1]), d_B=int(Y.shape[1]), rank_XtY=rank)
        return self

    def _scale(self, X: Tensor, Y: Tensor, S: Tensor, XR: Tensor) -> float:
        s_trace = float(S.sum() / (X * X).sum().clamp_min(1e-300))
        s_ls = float(S.sum() / (XR * XR).sum().clamp_min(1e-300))
        s_rms = float(Y.norm() / X.norm().clamp_min(1e-300))
        self.extra.update(s_trace=s_trace, s_ls=s_ls, s_rms=s_rms)
        return s_rms


class TraceProcrustes(PlatosKey):
    """Orthogonal Procrustes with classical trace least-squares scale s = Tr(S) / ||X||_F^2."""

    name = "rotation_ls_scale"

    def _scale(self, X: Tensor, Y: Tensor, S: Tensor, XR: Tensor) -> float:
        super()._scale(X, Y, S, XR)
        return self.extra["s_trace"]


class PCAProcrustes(PlatosKey):
    """Scaled orthogonal Procrustes fit inside each model's top-r principal components."""

    name = "rotation_top"

    def __init__(self, rank: int = 256):
        super().__init__()
        self.rank = int(rank)

    @property
    def tag(self) -> str:
        return f"rotation_top{self.rank}"

    def fit(
        self,
        Z_A: Tensor,
        Z_B: Tensor,
        relations: Optional[Sequence[str]] = None,
        dev: Optional[tuple[Tensor, Tensor]] = None,
    ) -> "PCAProcrustes":
        X, Y = self._center(Z_A, Z_B)
        r = min(self.rank, X.shape[1], Y.shape[1], X.shape[0] - 1)
        self.P_A, _ = pca_basis(X, r)
        self.P_B, _ = pca_basis(Y, r)
        Xr, Yr = X @ self.P_A, Y @ self.P_B
        self.R_core, S = orthogonal_procrustes(Xr, Yr)
        self.s = self._scale(Xr, Yr, S, Xr @ self.R_core)
        self.extra.update(
            n_fit=int(X.shape[0]),
            rank_used=r,
            var_explained_A=float((Xr * Xr).sum() / (X * X).sum().clamp_min(1e-300)),
            var_explained_B=float((Yr * Yr).sum() / (Y * Y).sum().clamp_min(1e-300)),
        )
        return self


def _rms(X: Tensor) -> float:
    return float(X.norm()) / math.sqrt(max(int(X.shape[0]), 1))


def relative_mse(pred: Tensor, target: Tensor, center: Tensor) -> float:
    p = f64(pred)
    y = f64(target, p.device)
    mu = f64(center, p.device)
    return float(((p - y) ** 2).sum() / ((y - mu) ** 2).sum().clamp_min(1e-300))


def _tune_grid(grid: Sequence[float], score_fn: Callable[[float], float]) -> tuple[float, dict[float, float]]:
    vals = list(grid)
    scores: dict[float, float] = {}
    for v in vals:
        scores[v] = score_fn(v)
    best = min(vals, key=lambda v: scores[v])
    for _ in range(4):
        if best != vals[-1]:
            break
        nxt = vals[-1] * 10.0
        vals.append(nxt)
        scores[nxt] = score_fn(nxt)
        if scores[nxt] < scores[best]:
            best = nxt
    return best, scores


class Ridge(LinearMap):
    """Regularized linear regression with dev-tuned relative penalty lam_rel."""

    name = "ridge"
    DEFAULT_GRID = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)

    def __init__(self, lam_rel: float = 1e-2):
        super().__init__()
        self.lam_rel = float(lam_rel)

    @staticmethod
    def _svd_solution(X: Tensor, Y: Tensor):
        U, S, Vh = svd_checked(X)
        return U, S, Vh, U.T @ Y

    def _set_from_svd(self, S: Tensor, Vh: Tensor, UtY: Tensor, d_A: int) -> None:
        lam = self.lam_rel * float((S**2).sum()) / d_A
        self.R_core = Vh.T @ ((S / (S**2 + lam))[:, None] * UtY)
        self.extra.update(lam=lam, lam_rel=self.lam_rel)

    def fit(
        self,
        Z_A: Tensor,
        Z_B: Tensor,
        relations: Optional[Sequence[str]] = None,
        dev: Optional[tuple[Tensor, Tensor]] = None,
    ) -> "Ridge":
        X, Y = self._center(Z_A, Z_B)
        _, S, Vh, UtY = self._svd_solution(X, Y)
        self._set_from_svd(S, Vh, UtY, X.shape[1])
        self.extra["n_fit"] = int(X.shape[0])
        return self

    @classmethod
    def tune(
        cls,
        Z_A: Tensor,
        Z_B: Tensor,
        Z_A_dev: Tensor,
        Z_B_dev: Tensor,
        grid: Sequence[float] = DEFAULT_GRID,
    ) -> tuple["Ridge", dict[str, Any]]:
        m = cls(grid[0])
        X, Y = m._center(Z_A, Z_B)
        _, S, Vh, UtY = cls._svd_solution(X, Y)
        assert m.mu_A is not None and m.mu_B is not None
        Xd = f64(Z_A_dev, X.device) - m.mu_A

        def score(lam_rel: float) -> float:
            m.lam_rel = lam_rel
            m._set_from_svd(S, Vh, UtY, X.shape[1])
            assert m.R_core is not None
            return relative_mse(m.mu_B + Xd @ m.R_core, Z_B_dev, m.mu_B)

        best, scores = _tune_grid(grid, score)
        m.lam_rel = best
        m._set_from_svd(S, Vh, UtY, X.shape[1])
        m.extra.update(n_fit=int(X.shape[0]), dev_scores=scores)
        return m, {"lam_rel": best, "dev_rel_mse": scores}


class RidgeRescaled(LinearMap):
    """Ridge regression rescaled on training states to match recipient Frobenius norm."""

    name = "ridge_rescaled"

    @classmethod
    def from_map(cls, m: LinearMap, Z_A: Tensor, Z_B: Tensor) -> "RidgeRescaled":
        out = cls()
        X, Y = out._center(Z_A, Z_B)
        out.P_A, out.P_B, out.R_core = m.P_A, m.P_B, m.R_core
        XW = m.s * m._lin(X)
        out.s = m.s * float(Y.norm() / XW.norm().clamp_min(1e-300))
        out.mu_A, out.mu_B = m.mu_A, m.mu_B
        out.extra.update(n_fit=int(X.shape[0]), base_s=m.s, rms_factor=out.s / m.s if m.s else float("nan"))
        return out

    def fit(self, Z_A: Tensor, Z_B: Tensor, relations=None, dev=None) -> "RidgeRescaled":
        raise RuntimeError("construct RidgeRescaled via RidgeRescaled.from_map")


def _reg_cov(X: Tensor, reg: float) -> Tensor:
    C = X.T @ X / max(X.shape[0] - 1, 1)
    return C + reg * torch.trace(C) / C.shape[0] * torch.eye(C.shape[0], dtype=DTYPE, device=X.device)


def _inv_sqrt_and_sqrt(C: Tensor) -> tuple[Tensor, Tensor]:
    evals, evecs = eigh_checked(C)
    evals = evals.clamp_min(evals.max() * 1e-12)
    return (evecs * evals.rsqrt()) @ evecs.T, (evecs * evals.sqrt()) @ evecs.T


class Whitening(LinearMap):
    """Whitened orthogonal rotation (whiten A and B, rotate, de-whiten into B)."""

    name = "whitening"
    GRID = (1e-3, 1e-2, 1e-1, 1.0)

    def __init__(self, reg: float = 1e-2):
        super().__init__()
        self.reg = float(reg)

    def fit(
        self,
        Z_A: Tensor,
        Z_B: Tensor,
        relations: Optional[Sequence[str]] = None,
        dev: Optional[tuple[Tensor, Tensor]] = None,
    ) -> "Whitening":
        X, Y = self._center(Z_A, Z_B)
        Wa, _ = _inv_sqrt_and_sqrt(_reg_cov(X, self.reg))
        Wb, Cbb_half = _inv_sqrt_and_sqrt(_reg_cov(Y, self.reg))
        U, _, Vh = svd_checked(Wa @ (X.T @ Y / max(X.shape[0] - 1, 1)) @ Wb)
        self.R_core = (Wa @ U) @ (Vh @ Cbb_half)
        self.extra.update(n_fit=int(X.shape[0]), reg=self.reg)
        return self

    @classmethod
    def tune(cls, Z_A: Tensor, Z_B: Tensor, dev: Optional[tuple[Tensor, Tensor]]) -> tuple["Whitening", dict[str, Any]]:
        if dev is None:
            m = cls(cls.GRID[0]).fit(Z_A, Z_B)
            return m, {"reg": m.reg}
        fitted: dict[float, Whitening] = {}

        def score(reg: float) -> float:
            m = cls(reg).fit(Z_A, Z_B)
            fitted[reg] = m
            assert m.mu_B is not None
            return relative_mse(m.transform(dev[0]), dev[1], m.mu_B)

        best, scores = _tune_grid(cls.GRID, score)
        return fitted[best], {"reg": best, "dev_rel_mse": scores}


class _ResidualMLPNet(torch.nn.Module):
    def __init__(self, d_in: int, d_out: int, hidden: int, dropout: float):
        super().__init__()
        self.skip = torch.nn.Linear(d_in, d_out)
        self.fc1 = torch.nn.Linear(d_in, hidden)
        self.norm = torch.nn.LayerNorm(hidden)
        self.fc2 = torch.nn.Linear(hidden, d_out)
        self.drop = torch.nn.Dropout(dropout)
        torch.nn.init.zeros_(self.fc2.weight)
        torch.nn.init.zeros_(self.fc2.bias)

    def forward(self, x: Tensor) -> Tensor:
        return self.skip(x) + self.fc2(self.drop(torch.nn.functional.gelu(self.norm(self.fc1(x)))))


def _cosine_lr(total: int, warmup_frac: float = 0.05) -> Callable[[int], float]:
    warm = max(1, int(warmup_frac * total))

    def f(step: int) -> float:
        if step < warm:
            return (step + 1) / warm
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, (step - warm) / max(1, total - warm))))

    return f


class ResidualMLP(BaseMap):
    """Residual MLP initialized from dev-tuned ridge with zero-initialized GELU residual branch."""

    name = "mlp"
    GRID = (
        {"lr": 3e-3, "weight_decay": 0.01, "dropout": 0.0},
        {"lr": 1e-3, "weight_decay": 0.1, "dropout": 0.1},
        {"lr": 3e-4, "weight_decay": 0.1, "dropout": 0.2},
    )

    def __init__(
        self,
        hidden: int = 1024,
        epochs: int = 300,
        batch_size: int = 256,
        lr: float = 3e-3,
        weight_decay: float = 0.01,
        dropout: float = 0.0,
        patience: int = 50,
        seed: int = 0,
        init_ridge: Optional[float] = 1e-2,
        skip_lr_mult: float = 0.1,
        min_epochs: int = 100,
        tune_init: bool = True,
    ):
        self.hidden = hidden
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.dropout = dropout
        self.patience = patience
        self.seed = seed
        self.init_ridge = init_ridge
        self.skip_lr_mult = skip_lr_mult
        self.min_epochs = min_epochs
        self.tune_init = tune_init
        self.net: Optional[_ResidualMLPNet] = None
        self.mu_A: Optional[Tensor] = None
        self.mu_B: Optional[Tensor] = None
        self.sx = 1.0
        self.sy = 1.0
        self.extra: dict[str, Any] = {}

    def fit(
        self,
        Z_A: Tensor,
        Z_B: Tensor,
        relations: Optional[Sequence[str]] = None,
        dev: Optional[tuple[Tensor, Tensor]] = None,
    ) -> "ResidualMLP":
        devc = Z_A.device
        A, B = Z_A.to(devc, torch.float32), Z_B.to(devc, torch.float32)
        self.mu_A, self.mu_B = A.mean(0), B.mean(0)
        Xc, Yc = A - self.mu_A, B - self.mu_B
        self.sx = _rms(Xc) / math.sqrt(A.shape[1]) or 1.0
        self.sy = _rms(Yc) / math.sqrt(B.shape[1]) or 1.0
        X, Y = Xc / self.sx, Yc / self.sy
        torch.manual_seed(self.seed)
        self.net = _ResidualMLPNet(A.shape[1], B.shape[1], self.hidden, self.dropout).to(devc)
        self.extra = {"n_fit": int(A.shape[0])}

        dev_eval: Optional[Callable[[], float]] = None
        init: Optional[tuple[Tensor, Tensor]] = None
        if dev is not None:
            Xd = (dev[0].to(devc, torch.float32) - self.mu_A) / self.sx
            Yd = dev[1].to(devc, torch.float32)
            if self.tune_init:
                r, rlog = Ridge.tune(X, Y, Xd, (Yd - self.mu_B) / self.sy)
                assert r.R_core is not None and r.mu_A is not None and r.mu_B is not None
                init = (r.R_core.float(), (r.mu_B - r.mu_A @ r.R_core).float())
                self.extra["init_lam_rel"] = rlog["lam_rel"]

            def dev_eval() -> float:
                assert self.net is not None and self.mu_B is not None
                return relative_mse(self.net(Xd) * self.sy + self.mu_B, Yd, self.mu_B)

        if init is None and self.init_ridge is not None:
            r = Ridge(self.init_ridge).fit(X, Y)
            assert r.R_core is not None and r.mu_A is not None and r.mu_B is not None
            init = (r.R_core.float(), (r.mu_B - r.mu_A @ r.R_core).float())
            self.extra["init_lam_rel"] = self.init_ridge
        if init is not None:
            with torch.no_grad():
                self.net.skip.weight.copy_(init[0].T.to(devc))
                self.net.skip.bias.copy_(init[1].to(devc))

        skip_params = list(self.net.skip.parameters())
        rest_params = [p for n_, p in self.net.named_parameters() if not n_.startswith("skip.")]
        opt = torch.optim.AdamW(
            [{"params": rest_params}, {"params": skip_params, "lr": self.lr * self.skip_lr_mult, "weight_decay": 0.0}],
            lr=self.lr,
            weight_decay=self.weight_decay,
        )
        n = X.shape[0]
        total_steps = max(1, math.ceil(n / self.batch_size)) * max(1, self.epochs)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, _cosine_lr(total_steps))
        g = torch.Generator().manual_seed(self.seed)

        best, best_state, best_epoch, bad, epochs_run = float("inf"), None, 0, 0, 0
        dev_init: Optional[float] = None

        def score(ep: int) -> None:
            nonlocal best, best_state, best_epoch, dev_init
            assert self.net is not None and dev_eval is not None
            self.net.eval()
            with torch.no_grad():
                v = dev_eval()
            if ep == 0:
                dev_init = v
            if v < best - 1e-6 * (ep > 0):
                best, best_epoch = v, ep
                best_state = {k: t.detach().clone() for k, t in self.net.state_dict().items()}

        if dev_eval is not None:
            score(0)
        for ep in range(1, self.epochs + 1):
            self.net.train()
            perm = torch.randperm(n, generator=g).to(devc)
            for i in range(0, n, self.batch_size):
                idx = perm[i : i + self.batch_size]
                loss = torch.nn.functional.mse_loss(self.net(X[idx]), Y[idx])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
            epochs_run = ep
            if dev_eval is not None:
                prev = best_epoch
                score(ep)
                bad = 0 if best_epoch != prev else bad + 1
                if bad >= self.patience and ep >= self.min_epochs:
                    break
        if best_state is not None:
            self.net.load_state_dict(best_state)
        self.net.eval()
        self.extra.update(
            dev_init=dev_init,
            dev_best=best if dev_eval is not None else None,
            best_epoch=best_epoch if dev_eval is not None else epochs_run,
            epochs_run=epochs_run,
        )
        return self

    @classmethod
    def tune(cls, Z_A: Tensor, Z_B: Tensor, dev: tuple[Tensor, Tensor]) -> tuple["ResidualMLP", dict[str, Any]]:
        best: Optional[tuple[float, ResidualMLP]] = None
        scores: dict[str, Optional[float]] = {}
        for cfg in cls.GRID:
            cand = cls(**cfg).fit(Z_A, Z_B, dev=dev)
            sc = cand.extra.get("dev_best")
            scores[",".join(f"{k}={v}" for k, v in cfg.items())] = sc
            if best is None or (sc is not None and sc < best[0]):
                best = (float(sc) if sc is not None else float("inf"), cand)
        assert best is not None
        return best[1], {"grid_dev_best": scores}

    @torch.no_grad()
    def _transform(self, Z_A: Tensor) -> Tensor:
        assert self.net is not None and self.mu_A is not None and self.mu_B is not None
        p = next(self.net.parameters())
        X = (Z_A.to(p.device, torch.float32) - self.mu_A.to(p.device)) / self.sx
        return (self.net(X) * self.sy + self.mu_B.to(p.device)).to(Z_A.device)

    def info(self) -> dict[str, Any]:
        return {"name": self.tag, **self.extra}


def _assignment(cost: Tensor) -> Tensor:
    from scipy.optimize import linear_sum_assignment

    _, cols = linear_sum_assignment(cost.detach().cpu().numpy())
    return torch.as_tensor(cols, device=cost.device)


def _sorted_similarity_perm(Xs: Tensor, Ys: Tensor) -> Tensor:
    def sig(Z: Tensor) -> Tensor:
        U, S, _ = svd_checked(Z)
        M = ((U * S) @ U.T).sort(dim=1, descending=True).values
        return torch.nn.functional.normalize(M - M.mean(1, keepdim=True), dim=1)

    return _assignment(-(sig(Xs) @ sig(Ys).T))


def _csls_score(P: Tensor, Q: Tensor, k: int = 10) -> float:
    sims = torch.nn.functional.normalize(P, dim=1) @ torch.nn.functional.normalize(Q, dim=1).T
    r_q = sims.topk(min(k, sims.shape[1]), dim=1).values.mean(1)
    r_p = sims.topk(min(k, sims.shape[0]), dim=0).values.mean(0)
    return float((2 * sims - r_q[:, None] - r_p[None]).max(1).values.mean())


def _mutual_nn_refine(Xr: Tensor, Yr: Tensor, R: Tensor, n_refine: int) -> tuple[Tensor, int]:
    n, r = Xr.shape
    n_mutual = 0
    Yn = torch.nn.functional.normalize(Yr, dim=1)
    for _ in range(n_refine):
        sims = torch.nn.functional.normalize(Xr @ R, dim=1) @ Yn.T
        fwd, bwd = sims.argmax(1), sims.argmax(0)
        mutual = torch.nonzero(bwd[fwd] == torch.arange(n, device=Xr.device)).squeeze(1)
        if mutual.numel() < max(2, r // 4):
            break
        n_mutual = int(mutual.numel())
        R, _ = orthogonal_procrustes(Xr[mutual], Yr[fwd[mutual]])
    return R, n_mutual


def _sinkhorn_uniform(cost: Tensor, eps: float, n_iter: int = 500, tol: float = 1e-7) -> Tensor:
    m, k = cost.shape
    M = -cost / eps
    f = torch.zeros(m, dtype=cost.dtype, device=cost.device)
    g = torch.zeros(k, dtype=cost.dtype, device=cost.device)
    for it in range(n_iter):
        f = -math.log(m) - torch.logsumexp(M + g[None, :], dim=1)
        g = -math.log(k) - torch.logsumexp(M + f[:, None], dim=0)
        if it % 20 == 19:
            err = float((torch.logsumexp(M + f[:, None] + g[None, :], dim=1).exp() - 1 / m).abs().sum())
            if err < tol:
                break
    return torch.exp(M + f[:, None] + g[None, :])


def _entropic_gw(
    C1: Tensor,
    C2: Tensor,
    T0: Tensor,
    eps_schedule: Sequence[float] = (0.03, 0.01, 0.003),
    n_outer: int = 20,
    n_sinkhorn: int = 500,
) -> tuple[Tensor, float]:
    const = (C1**2).mean(1)[:, None] + (C2**2).mean(1)[None, :]
    T = T0
    for eps in eps_schedule:
        for _ in range(n_outer):
            lin = const - 2 * C1 @ T @ C2
            T_new = _sinkhorn_uniform(lin, eps * float(lin.std()), n_sinkhorn)
            step = float((T_new - T).abs().sum())
            T = T_new
            if step < 1e-5:
                break
    return T, float(((const - 2 * C1 @ T @ C2) * T).sum())


def _seeded_gen(tag: str) -> torch.Generator:
    return torch.Generator().manual_seed(random.Random(tag).getrandbits(63))


class WassersteinProcrustes(LinearMap):
    """Unsupervised Wasserstein Procrustes in the top-r principal subspace."""

    name = "wasserstein"
    uses_pairs = False

    def __init__(
        self,
        rank: int = 256,
        n_iter: int = 300,
        batch_size: int = 512,
        n_init: int = 4096,
        momentum: float = 0.9,
        n_refine: int = 3,
        seed: int = 0,
        n_restarts: int = 3,
        csls_k: int = 10,
        n_score: int = 4096,
    ):
        super().__init__()
        self.rank, self.n_iter, self.batch_size, self.n_init = rank, n_iter, batch_size, n_init
        self.momentum, self.n_refine, self.seed = momentum, n_refine, seed
        self.n_restarts, self.csls_k, self.n_score = n_restarts, csls_k, n_score

    def fit(self, Z_A: Tensor, Z_B: Tensor, relations=None, dev=None) -> "WassersteinProcrustes":
        X, Y = self._center(Z_A, Z_B)
        n = X.shape[0]
        r = min(self.rank, X.shape[1], Y.shape[1], n - 1)
        self.P_A, _ = pca_basis(X, r)
        self.P_B, _ = pca_basis(Y, r)
        ra, rb = _rms(X), _rms(Y)
        g = _seeded_gen(f"wasserstein:{self.seed}")
        Xr = X @ self.P_A / ra
        Yr = (Y @ self.P_B / rb)[torch.randperm(n, generator=g).to(X.device)]
        n_sc = min(self.n_score, n)
        Xs = Xr[torch.randperm(n, generator=g)[:n_sc].to(X.device)]
        Ys = Yr[torch.randperm(n, generator=g)[:n_sc].to(X.device)]
        m_batch = min(self.batch_size, n)
        runs: list[tuple[float, Tensor, int]] = []
        for k in range(self.n_restarts):
            gk = _seeded_gen(f"wasserstein:{self.seed}:restart{k}")
            m_init = min(self.n_init, n) if k == 0 else max(2, min(self.n_init, n) // 2)
            xs = Xr[torch.randperm(n, generator=gk)[:m_init].to(X.device)]
            ys = Yr[torch.randperm(n, generator=gk)[:m_init].to(X.device)]
            R = orthogonal_procrustes(xs, ys[_sorted_similarity_perm(xs, ys)])[0]
            M = R.clone()
            for _ in range(self.n_iter):
                xb = Xr[torch.randperm(n, generator=gk)[:m_batch].to(X.device)]
                yb = Yr[torch.randperm(n, generator=gk)[:m_batch].to(X.device)]
                cols = _assignment(torch.cdist(xb @ R, yb) ** 2)
                M = self.momentum * M + (1 - self.momentum) * (xb.T @ yb[cols]) / m_batch
                R = polar(M)
            R, n_mut = _mutual_nn_refine(Xr, Yr, R, self.n_refine)
            runs.append((_csls_score(Xs @ R, Ys, self.csls_k), R, n_mut))
        best = max(range(len(runs)), key=lambda i: runs[i][0])
        self.R_core, self.s = runs[best][1], rb / ra
        self.extra.update(rank_used=r, n_fit=n, n_mutual=runs[best][2], selected_restart=best)
        return self


class GromovWasserstein(LinearMap):
    """Unsupervised entropic Gromov-Wasserstein alignment in the top-r principal subspace."""

    name = "gromov_wasserstein"
    uses_pairs = False

    def __init__(
        self,
        rank: int = 256,
        eps_schedule: Sequence[float] = (0.03, 0.01, 0.003),
        n_outer: int = 20,
        n_sinkhorn: int = 500,
        n_max: int = 4096,
        n_refine: int = 3,
        seed: int = 0,
    ):
        super().__init__()
        self.rank, self.eps_schedule, self.n_outer = rank, tuple(eps_schedule), n_outer
        self.n_sinkhorn, self.n_max, self.n_refine, self.seed = n_sinkhorn, n_max, n_refine, seed

    def fit(self, Z_A: Tensor, Z_B: Tensor, relations=None, dev=None) -> "GromovWasserstein":
        X, Y = self._center(Z_A, Z_B)
        n = X.shape[0]
        r = min(self.rank, X.shape[1], Y.shape[1], n - 1)
        self.P_A, _ = pca_basis(X, r)
        self.P_B, _ = pca_basis(Y, r)
        ra, rb = _rms(X), _rms(Y)
        g = _seeded_gen(f"gw:{self.seed}")
        Xr = X @ self.P_A / ra
        Yr = (Y @ self.P_B / rb)[torch.randperm(n, generator=g).to(X.device)]
        m = min(self.n_max, n)
        Xs = Xr[torch.randperm(n, generator=g)[:m].to(X.device)] if m < n else Xr
        Ys = Yr[torch.randperm(n, generator=g)[:m].to(X.device)] if m < n else Yr
        Xn = torch.nn.functional.normalize(Xs, dim=1)
        Yn = torch.nn.functional.normalize(Ys, dim=1)
        C1 = 1.0 - Xn @ Xn.T
        C2 = 1.0 - Yn @ Yn.T
        C1, C2 = C1 / C1.mean().clamp_min(1e-12), C2 / C2.mean().clamp_min(1e-12)
        T0 = torch.zeros(m, m, dtype=DTYPE, device=X.device)
        T0[torch.arange(m, device=X.device), _sorted_similarity_perm(Xs, Ys)] = 1.0 / m
        T, gw_loss = _entropic_gw(C1, C2, T0, self.eps_schedule, self.n_outer, self.n_sinkhorn)
        R0, _ = orthogonal_procrustes(Xs, m * T @ Ys)
        R, n_mut = _mutual_nn_refine(Xr, Yr, R0, self.n_refine)
        self.R_core, self.s = R, rb / ra
        self.extra.update(rank_used=r, n_fit=n, n_gw=m, gw_loss=gw_loss, n_mutual=n_mut)
        return self


class MaiorcaStdOrtho(BaseMap):
    """Per-channel z-score standardization + orthogonal Procrustes + de-standardization (Maiorca et al., 2023)."""

    name = "maiorca_std_ortho"

    def __init__(self, eps: float = 1e-6) -> None:
        self.eps = float(eps)
        self.mu_A: Optional[Tensor] = None
        self.mu_B: Optional[Tensor] = None
        self.inv_sigma_A: Optional[Tensor] = None
        self.sigma_B: Optional[Tensor] = None
        self.R_core: Optional[Tensor] = None
        self.extra: dict[str, Any] = {}

    def fit(
        self,
        Z_A: Tensor,
        Z_B: Tensor,
        relations: Optional[Sequence[str]] = None,
        dev: Optional[tuple[Tensor, Tensor]] = None,
    ) -> "MaiorcaStdOrtho":
        if Z_A.shape[0] != Z_B.shape[0]:
            raise ValueError(f"row mismatch: {tuple(Z_A.shape)} vs {tuple(Z_B.shape)}")
        A, B = f64(Z_A), f64(Z_B, Z_A.device)
        self.mu_A, self.mu_B = A.mean(0), B.mean(0)
        Xc, Yc = A - self.mu_A, B - self.mu_B
        sig_A = Xc.std(dim=0, correction=0)
        sig_B = Yc.std(dim=0, correction=0)
        # Zero-out dead/constant channels instead of dividing by tiny eps to prevent test-time norm blow-up.
        inv_sig_A = torch.where(sig_A > self.eps, 1.0 / sig_A.clamp_min(self.eps), torch.zeros_like(sig_A))
        inv_sig_B = torch.where(sig_B > self.eps, 1.0 / sig_B.clamp_min(self.eps), torch.zeros_like(sig_B))
        Xa_std = Xc * inv_sig_A
        Yb_std = Yc * inv_sig_B
        self.R_core, _ = orthogonal_procrustes(Xa_std, Yb_std)
        self.inv_sigma_A = inv_sig_A
        self.sigma_B = sig_B
        self.extra = {
            "n_fit": int(A.shape[0]),
            "d_A": int(A.shape[1]),
            "d_B": int(B.shape[1]),
            "n_dead_A": int((sig_A <= self.eps).sum()),
            "n_dead_B": int((sig_B <= self.eps).sum()),
        }
        return self

    def _transform(self, Z_A: Tensor) -> Tensor:
        assert self.mu_A is not None and self.mu_B is not None
        assert self.inv_sigma_A is not None and self.sigma_B is not None and self.R_core is not None
        X = f64(Z_A)
        dev = X.device
        Xa_std = (X - self.mu_A.to(dev)) * self.inv_sigma_A.to(dev)
        out = self.mu_B.to(dev) + (Xa_std @ self.R_core.to(dev)) * self.sigma_B.to(dev)
        return out.float()

    def info(self) -> dict[str, Any]:
        return {"name": self.tag, **self.extra}


class RelativeRepMap(BaseMap):
    """Relative Representations (Moschella et al., 2023) with dev-tuned closed-form cosine-kernel ridge decoding.

    Encodes each centered donor state z_A via its cosine similarities r_A(z_A) = [cos(z_A - mu_A, a_k - mu_A)]_k
    to all K paired training anchors, then decodes into recipient space via:
        z_hat_B = mu_B + r_A(z_A) (S_A + lam * I_K)^{-1} (Z_B - mu_B),  where (S_A)_{ij} = cos(a_i - mu_A, a_j - mu_A).
    """

    name = "relative_rep"
    DEFAULT_GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)

    def __init__(self, lam: float = 1e-1) -> None:
        self.lam = float(lam)
        self.mu_A: Optional[Tensor] = None
        self.mu_B: Optional[Tensor] = None
        self.M_unit: Optional[Tensor] = None
        self.extra: dict[str, Any] = {}

    @staticmethod
    def _unit_rows(X: Tensor) -> Tensor:
        return X / X.norm(dim=1, keepdim=True).clamp_min(1e-12)

    @staticmethod
    def _gram_factors(A_hat: Tensor, Yc: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Eigendecompose cosine Gram matrix S_A = A_hat @ A_hat^T once for fast exact ridge solves."""
        S_A = A_hat @ A_hat.T
        S_A = 0.5 * (S_A + S_A.T)
        w, V = eigh_checked(S_A)
        w = w.clamp_min(0.0)
        VtY = V.T @ Yc
        return w, V, VtY

    def _set_from_gram(self, A_hat: Tensor, w: Tensor, V: Tensor, VtY: Tensor) -> None:
        # W_dec = (S_A + lam I)^{-1} Yc = V diag(1 / (w + lam)) (V^T Yc)
        # By associativity: r_A(z) @ W_dec = (z_hat @ A_hat^T) @ W_dec = z_hat @ (A_hat^T @ W_dec).
        W_dec = V @ (VtY / (w + self.lam)[:, None])
        self.M_unit = A_hat.T @ W_dec
        self.extra["lam"] = self.lam

    def fit(
        self,
        Z_A: Tensor,
        Z_B: Tensor,
        relations: Optional[Sequence[str]] = None,
        dev: Optional[tuple[Tensor, Tensor]] = None,
    ) -> "RelativeRepMap":
        if Z_A.shape[0] != Z_B.shape[0]:
            raise ValueError(f"row mismatch: {tuple(Z_A.shape)} vs {tuple(Z_B.shape)}")
        A, B = f64(Z_A), f64(Z_B, Z_A.device)
        self.mu_A, self.mu_B = A.mean(0), B.mean(0)
        A_hat = self._unit_rows(A - self.mu_A)
        Yc = B - self.mu_B
        w, V, VtY = self._gram_factors(A_hat, Yc)
        self._set_from_gram(A_hat, w, V, VtY)
        self.extra.update(n_anchors=int(A.shape[0]), d_A=int(A.shape[1]), d_B=int(B.shape[1]))
        return self

    @classmethod
    def tune(
        cls,
        Z_A: Tensor,
        Z_B: Tensor,
        Z_A_dev: Tensor,
        Z_B_dev: Tensor,
        grid: Sequence[float] = DEFAULT_GRID,
    ) -> tuple["RelativeRepMap", dict[str, Any]]:
        m = cls(grid[0])
        A, B = f64(Z_A), f64(Z_B, Z_A.device)
        m.mu_A, m.mu_B = A.mean(0), B.mean(0)
        A_hat = cls._unit_rows(A - m.mu_A)
        Yc = B - m.mu_B
        w, V, VtY = cls._gram_factors(A_hat, Yc)
        Xd_hat = cls._unit_rows(f64(Z_A_dev, A.device) - m.mu_A)

        def score(lam: float) -> float:
            m.lam = lam
            m._set_from_gram(A_hat, w, V, VtY)
            assert m.M_unit is not None and m.mu_B is not None
            return relative_mse(m.mu_B + Xd_hat @ m.M_unit, Z_B_dev, m.mu_B)

        best, scores = _tune_grid(grid, score)
        m.lam = best
        m._set_from_gram(A_hat, w, V, VtY)
        m.extra.update(n_anchors=int(A.shape[0]), d_A=int(A.shape[1]), d_B=int(B.shape[1]), dev_scores=scores)
        return m, {"lam": best, "dev_rel_mse": scores}

    def _transform(self, Z_A: Tensor) -> Tensor:
        assert self.mu_A is not None and self.mu_B is not None and self.M_unit is not None
        X = f64(Z_A)
        dev = X.device
        X_hat = self._unit_rows(X - self.mu_A.to(dev))
        return (self.mu_B.to(dev) + X_hat @ self.M_unit.to(dev)).float()

    def info(self) -> dict[str, Any]:
        return {"name": self.tag, **self.extra}


class RescaledBaseMap(BaseMap):
    """Wrap any fitted BaseMap with training-set mean & Frobenius-norm matching to recipient states."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.base: Optional[BaseMap] = None
        self.mu_pred: Optional[Tensor] = None
        self.mu_B: Optional[Tensor] = None
        self.s: float = 1.0
        self.extra: dict[str, Any] = {}

    @classmethod
    def from_map(cls, base: BaseMap, Z_A: Tensor, Z_B: Tensor, *, name: str) -> "RescaledBaseMap":
        out = cls(name)
        out.base = base
        with torch.no_grad():
            Y_pred = f64(base.transform(Z_A))
            Y = f64(Z_B, Y_pred.device)
            mu_pred, mu_B = Y_pred.mean(0), Y.mean(0)
            pred_norm = float((Y_pred - mu_pred).norm().clamp_min(1e-300))
            targ_norm = float((Y - mu_B).norm())
            out.mu_pred = mu_pred.detach().clone()
            out.mu_B = mu_B.detach().clone()
            out.s = targ_norm / pred_norm
            out.extra = {
                "n_fit": int(Z_A.shape[0]),
                "base_name": base.tag,
                "rms_factor": out.s,
                "mean_shift_norm": float((mu_pred - mu_B).norm()),
            }
        return out

    def fit(self, Z_A: Tensor, Z_B: Tensor, relations=None, dev=None) -> "RescaledBaseMap":
        raise RuntimeError("construct RescaledBaseMap via RescaledBaseMap.from_map")

    @torch.no_grad()
    def _transform(self, Z_A: Tensor) -> Tensor:
        assert self.base is not None and self.mu_pred is not None and self.mu_B is not None
        Y_pred = f64(self.base.transform(Z_A))
        dev = Y_pred.device
        return (self.mu_B.to(dev) + self.s * (Y_pred - self.mu_pred.to(dev))).float().to(Z_A.device)

    def info(self) -> dict[str, Any]:
        return {"name": self.tag, "s": self.s, **self.extra}


def fit_map_suite(
    names: Sequence[str],
    Z_A: Tensor,
    Z_B: Tensor,
    *,
    dev: Optional[tuple[Tensor, Tensor]] = None,
    mlp_kwargs: Optional[dict[str, Any]] = None,
    ot_kwargs: Optional[dict[str, Any]] = None,
) -> tuple[dict[str, BaseMap], dict[str, Any]]:
    """Fit a named set of alignment maps on identical training states."""
    fitted: dict[str, BaseMap] = {}
    logs: dict[str, Any] = {}
    ridge_cached: Optional[Ridge] = None
    mlp_cached: Optional[ResidualMLP] = None
    maiorca_cached: Optional[MaiorcaStdOrtho] = None
    relrep_cached: Optional[RelativeRepMap] = None

    def get_maiorca() -> MaiorcaStdOrtho:
        nonlocal maiorca_cached
        if maiorca_cached is None:
            maiorca_cached = MaiorcaStdOrtho().fit(Z_A, Z_B)
            logs["maiorca_std_ortho"] = maiorca_cached.info()
        return maiorca_cached

    def get_relrep() -> RelativeRepMap:
        nonlocal relrep_cached
        if relrep_cached is None:
            if dev is not None:
                relrep_cached, logs["relative_rep"] = RelativeRepMap.tune(Z_A, Z_B, dev[0], dev[1])
            else:
                relrep_cached = RelativeRepMap().fit(Z_A, Z_B)
                logs["relative_rep"] = relrep_cached.info()
        return relrep_cached

    def get_ridge() -> Ridge:
        nonlocal ridge_cached
        if ridge_cached is None:
            if dev is not None:
                ridge_cached, logs["ridge"] = Ridge.tune(Z_A, Z_B, dev[0], dev[1])
            else:
                ridge_cached = Ridge().fit(Z_A, Z_B)
                logs["ridge"] = {"lam_rel": ridge_cached.lam_rel}
        return ridge_cached

    def get_mlp() -> ResidualMLP:
        nonlocal mlp_cached
        if mlp_cached is None:
            if mlp_kwargs:
                mlp_cached = ResidualMLP(**mlp_kwargs).fit(Z_A, Z_B, dev=dev)
                logs["mlp"] = {**mlp_cached.extra, "custom_kwargs": dict(mlp_kwargs)}
            elif dev is not None:
                mlp_cached, mlog = ResidualMLP.tune(Z_A, Z_B, dev)
                logs["mlp"] = {**mlog, **mlp_cached.extra}
            else:
                mlp_cached = ResidualMLP().fit(Z_A, Z_B)
                logs["mlp"] = dict(mlp_cached.extra)
        return mlp_cached

    for name in names:
        if name == "rotation":
            m = PlatosKey().fit(Z_A, Z_B)
            fitted[name] = m
            logs[name] = m.info()
        elif name == "rotation_ls_scale":
            m = TraceProcrustes().fit(Z_A, Z_B)
            fitted[name] = m
            logs[name] = m.info()
        elif name == "ridge":
            fitted[name] = get_ridge()
        elif name == "ridge_rescaled":
            m = RidgeRescaled.from_map(get_ridge(), Z_A, Z_B)
            fitted[name] = m
            logs[name] = m.info()
        elif name == "whitening":
            m, wlog = Whitening.tune(Z_A, Z_B, dev)
            fitted[name] = m
            logs[name] = wlog
        elif name == "mlp":
            fitted[name] = get_mlp()
        elif name == "mlp_rescaled":
            m = RescaledBaseMap.from_map(get_mlp(), Z_A, Z_B, name="mlp_rescaled")
            fitted[name] = m
            logs[name] = m.info()
        elif name == "wasserstein":
            m = WassersteinProcrustes(**(ot_kwargs or {})).fit(Z_A, Z_B)
            fitted[name] = m
            logs[name] = m.info()
        elif name == "gromov_wasserstein":
            m = GromovWasserstein(**(ot_kwargs or {})).fit(Z_A, Z_B)
            fitted[name] = m
            logs[name] = m.info()
        elif name == "maiorca_std_ortho":
            m = get_maiorca()
            fitted[name] = m
        elif name == "maiorca_std_ortho_rescaled":
            m = RescaledBaseMap.from_map(get_maiorca(), Z_A, Z_B, name="maiorca_std_ortho_rescaled")
            fitted[name] = m
            logs[name] = m.info()
        elif name == "relative_rep":
            m = get_relrep()
            fitted[name] = m
        elif name == "relative_rep_rescaled":
            m = RescaledBaseMap.from_map(get_relrep(), Z_A, Z_B, name="relative_rep_rescaled")
            fitted[name] = m
            logs[name] = m.info()
        elif name.startswith("rotation_top"):
            rank = int(name.removeprefix("rotation_top"))
            m = PCAProcrustes(rank=rank).fit(Z_A, Z_B)
            fitted[name] = m
            logs[name] = m.info()
        else:
            raise KeyError(f"unknown map name {name!r}")
    return fitted, logs
