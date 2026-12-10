"""Gen4 multi-task + GEMD + Adaptive JS objective and early-eligible EarlyStop (P1).

Combines:
  - 3-view equal Crystal System CE (7 classes)
  - 3-view equal Space Group CE (230 classes) + GEMD maximal-subgroup graph distance loss
    (adapted from OpenAlphaDiffract BSD-3-Clause maxsub graph)
  - 3-view Smooth-L1 regression on normalized conventional lattice parameters
    [log1p(a), log1p(b), log1p(c), alpha/180, beta/180, gamma/180], aligned per-view
    with isotropic d_scale
  - 3-view symmetric non-detached Adaptive JS consistency on crystal-system logits,
    balancing ||grad_W(lambda_t * L_JS)|| ~= alpha * ||grad_W(L_sup)|| on the last
    shared backbone block
  - EarlyStopGen4 unlocking eligible checkpoint selection from epoch 10 (fixing Gen3's
    legacy epoch-50 eligibility floor) and tracking both Macro-F1 and NLL.
"""
from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, replace
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F


MAXSUB_DEFAULT_PATH = Path(__file__).with_name("maxsub_230.json")


def load_gemd_distance_matrix(
    path: str | Path = MAXSUB_DEFAULT_PATH,
    *,
    num_sg_classes: int = 230,
) -> torch.Tensor:
    """Build exact symmetric [230, 230] BFS shortest-path graph distance matrix from maximal-subgroup LUT."""
    p = Path(path)
    payload = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not payload:
        raise ValueError(f"invalid GEMD adjacency table at {p}")
    adj: list[set[int]] = [set() for _ in range(num_sg_classes)]
    for k, nbrs in payload.items():
        src = int(k) - 1
        if not 0 <= src < num_sg_classes:
            raise ValueError(f"space-group index out of range: {k}")
        for raw_dst in nbrs:
            dst = int(raw_dst) - 1
            if not 0 <= dst < num_sg_classes:
                raise ValueError(f"neighbor index out of range: {raw_dst}")
            adj[src].add(dst)
            adj[dst].add(src)
    dist = torch.zeros((num_sg_classes, num_sg_classes), dtype=torch.float32)
    for src in range(num_sg_classes):
        d = [-1] * num_sg_classes
        d[src] = 0
        q = deque([src])
        while q:
            cur = q.popleft()
            for nxt in adj[cur]:
                if d[nxt] == -1:
                    d[nxt] = d[cur] + 1
                    q.append(nxt)
        if any(v < 0 for v in d):
            raise ValueError("GEMD space-group graph is disconnected")
        dist[src] = torch.tensor(d, dtype=torch.float32)
    if not torch.allclose(dist, dist.T):
        raise ValueError("GEMD distance matrix must be symmetric")
    return dist


def encode_lattice_targets(lp_physical: torch.Tensor) -> torch.Tensor:
    """Map physical conventional lattice [..., 6] (a,b,c A; alpha,beta,gamma deg) to normalized target space."""
    if lp_physical.shape[-1] != 6:
        raise ValueError("expected last dimension 6 for (a, b, c, alpha, beta, gamma)")
    lens = torch.log1p(lp_physical[..., :3].clamp_min(0.0))
    angs = (lp_physical[..., 3:] / 180.0).clamp(0.0, 1.0)
    return torch.cat([lens, angs], dim=-1)


@dataclass(frozen=True)
class Gen4LossConfig:
    w_cs: float = 1.0
    w_sg: float = 0.5
    mu_gemd: float = 0.5
    w_lp: float = 2.0
    lp_huber_beta: float = 0.1
    w_sg_js: float = 0.0
    js_warmup_steps: int = 2 * 7749  # 2 epochs for 80% split (123,974 / 16 = 7,749 steps/epoch)
    js_probe_every: int = 32
    js_beta: float = 0.9
    js_target_ratio: float = 0.3
    js_cap: float = 12.0
    eps: float = 1e-8


@dataclass(frozen=True)
class Gen4WeightState:
    next_step: int = 0
    ema_sup: float | None = None
    ema_js: float | None = None
    coefficient: float = 0.0
    last_probe: int | None = None

    def payload(self) -> dict:
        return {"schema": "gen4_multitask_adaptive_js.v1", **asdict(self)}

    @classmethod
    def restore(cls, payload: dict, expected_next: int, cfg: Gen4LossConfig) -> "Gen4WeightState":
        data = dict(payload)
        if data.pop("schema", None) != "gen4_multitask_adaptive_js.v1":
            raise ValueError("wrong Gen4 loss state schema")
        s = cls(**data)
        if s.next_step != expected_next or not (0.0 <= s.coefficient <= cfg.js_cap):
            raise ValueError("invalid Gen4 loss state cursor or coefficient")
        if (s.ema_sup is None) != (s.ema_js is None):
            raise ValueError("partial EMA state")
        if s.ema_sup is not None and not all(math.isfinite(g) and g >= 0.0 for g in (s.ema_sup, s.ema_js)):
            raise ValueError("invalid EMA state")
        if expected_next <= cfg.js_warmup_steps:
            if s.last_probe is not None or s.ema_sup is not None or s.coefficient != 0.0:
                raise ValueError("unexpected warm-up state")
        else:
            want = cfg.js_warmup_steps + (expected_next - 1 - cfg.js_warmup_steps) // cfg.js_probe_every * cfg.js_probe_every
            if s.last_probe != want or s.ema_sup is None:
                raise ValueError("invalid Gen4 probe cursor")
        return s


def multitask_and_js_losses(
    cs_logits: torch.Tensor,  # [3, B, 7]
    sg_logits: torch.Tensor,  # [3, B, 230]
    lp_norm: torch.Tensor,  # [3, B, 6]
    labels_cs: torch.Tensor,  # [B]
    labels_sg: torch.Tensor,  # [B]
    lattice_targets_phys: torch.Tensor,  # [3, B, 6]
    gemd_matrix: torch.Tensor,  # [230, 230]
    cfg: Gen4LossConfig,
) -> dict[str, torch.Tensor]:
    """Compute FP32 multi-task supervised loss terms and 3-view symmetric JS divergence."""
    if cs_logits.ndim != 3 or cs_logits.shape[0] != 3 or cs_logits.shape[1] == 0:
        raise ValueError("expected [3, B, 7] crystal-system logits")
    b = cs_logits.shape[1]
    if sg_logits.shape != (3, b, 230) or lp_norm.shape != (3, b, 6):
        raise ValueError("mismatched multi-task prediction shapes")
    if labels_cs.shape != (b,) or labels_sg.shape != (b,) or lattice_targets_phys.shape != (3, b, 6):
        raise ValueError("mismatched multi-task target shapes")

    with torch.autocast(device_type=cs_logits.device.type, enabled=False):
        z_cs = cs_logits.float()
        z_sg = sg_logits.float()
        lp_p = lp_norm.float()
        lp_t = encode_lattice_targets(lattice_targets_phys.float())

        y_cs3 = labels_cs.repeat(3)
        y_sg3 = labels_sg.repeat(3)

        l_cs = F.cross_entropy(z_cs.flatten(0, 1), y_cs3, reduction="mean")
        l_sg = F.cross_entropy(z_sg.flatten(0, 1), y_sg3, reduction="mean")

        if cfg.mu_gemd > 0.0:
            sg_probs = F.softmax(z_sg.flatten(0, 1), dim=-1)
            row_dist = gemd_matrix.index_select(0, y_sg3)  # [3B, 230]
            l_gemd = (row_dist * sg_probs).sum(dim=-1).mean()
        else:
            l_gemd = z_cs.new_zeros(())

        l_lp = F.smooth_l1_loss(lp_p, lp_t, beta=cfg.lp_huber_beta, reduction="mean")

        l_sup = cfg.w_cs * l_cs + cfg.w_sg * (l_sg + cfg.mu_gemd * l_gemd) + cfg.w_lp * l_lp

        # 3-view symmetric non-detached JS on crystal-system predictions (and optionally space-group logits)
        log_p = z_cs.log_softmax(dim=-1)
        log_m = torch.logsumexp(log_p, dim=0) - math.log(3.0)
        l_js_cs = (log_p.exp() * (log_p - log_m.unsqueeze(0))).sum(dim=-1).mean()
        if cfg.w_sg_js > 0.0:
            log_p_sg = z_sg.log_softmax(dim=-1)
            log_m_sg = torch.logsumexp(log_p_sg, dim=0) - math.log(3.0)
            l_js_sg = (log_p_sg.exp() * (log_p_sg - log_m_sg.unsqueeze(0))).sum(dim=-1).mean()
            l_js = l_js_cs + float(cfg.w_sg_js) * l_js_sg
        else:
            l_js_sg = z_cs.new_zeros(())
            l_js = l_js_cs

    return {
        "l_sup": l_sup,
        "l_cs": l_cs,
        "l_sg": l_sg,
        "l_gemd": l_gemd,
        "l_lp": l_lp,
        "l_js": l_js,
        "l_js_cs": l_js_cs,
        "l_js_sg": l_js_sg,
    }


def compute_gen4_objective(
    cs_logits: torch.Tensor,
    sg_logits: torch.Tensor,
    lp_norm: torch.Tensor,
    labels_cs: torch.Tensor,
    labels_sg: torch.Tensor,
    lattice_targets_phys: torch.Tensor,
    gemd_matrix: torch.Tensor,
    last_shared_block,
    state: Gen4WeightState,
    global_step: int,
    cfg: Gen4LossConfig = Gen4LossConfig(),
):
    """Compute combined Gen4 loss and updated Adaptive JS weight state without mutating RNG or grads."""
    if global_step != state.next_step:
        raise ValueError("optimizer/update cursor mismatch")
    parts = multitask_and_js_losses(
        cs_logits, sg_logits, lp_norm, labels_cs, labels_sg, lattice_targets_phys, gemd_matrix, cfg
    )
    if not bool(torch.isfinite(torch.stack(list(parts.values()))).all()):
        raise FloatingPointError("nonfinite Gen4 multi-task loss")

    new_state = replace(state, next_step=global_step + 1)
    probe_report = None
    l_sup = parts["l_sup"]
    l_js = parts["l_js"]

    if global_step >= cfg.js_warmup_steps and (global_step - cfg.js_warmup_steps) % cfg.js_probe_every == 0:
        weights = tuple(last_shared_block)
        if not weights or not all(w.requires_grad for w in weights):
            raise ValueError("Adaptive JS probe requires trainable last shared block")
        g_sup = torch.autograd.grad(l_sup, weights, retain_graph=True)
        g_js = torch.autograd.grad(l_js, weights, retain_graph=True)
        with torch.no_grad(), torch.autocast(device_type=cs_logits.device.type, enabled=False):
            a_vec = torch.cat([g.detach().float().reshape(-1) for g in g_sup])
            b_vec = torch.cat([g.detach().float().reshape(-1) for g in g_js])
            a, b, dot = torch.stack(
                (torch.linalg.vector_norm(a_vec), torch.linalg.vector_norm(b_vec), torch.dot(a_vec, b_vec))
            ).cpu().tolist()
        if not all(math.isfinite(v) for v in (a, b, dot)):
            raise FloatingPointError("nonfinite Gen4 gradient probe")
        ea = a if state.ema_sup is None else cfg.js_beta * state.ema_sup + (1.0 - cfg.js_beta) * a
        eb = b if state.ema_js is None else cfg.js_beta * state.ema_js + (1.0 - cfg.js_beta) * b
        lam = 0.0 if max(a, b) <= cfg.eps else min(cfg.js_cap, cfg.js_target_ratio * ea / (eb + cfg.eps))
        if not math.isfinite(lam):
            raise FloatingPointError("nonfinite Gen4 JS coefficient")
        new_state = replace(new_state, ema_sup=ea, ema_js=eb, last_probe=global_step, coefficient=lam)
        probe_report = {
            "step": global_step,
            "g_sup": a,
            "g_js": b,
            "ema_sup": ea,
            "ema_js": eb,
            "coefficient": lam,
            "gradient_cosine": (max(-1.0, min(1.0, dot / (a * b))) if min(a, b) > cfg.eps else None),
            "effective_ratio": lam * b / (a + cfg.eps),
        }

    total = l_sup if new_state.coefficient == 0.0 else l_sup + new_state.coefficient * l_js
    if not bool(torch.isfinite(total)):
        raise FloatingPointError("nonfinite combined Gen4 loss")
    return total, new_state, parts, probe_report


@dataclass(frozen=True)
class EarlyStopGen4:
    """Gen4 early-stopping & checkpoint selection starting at epoch 10 (fixing legacy E50 floor).

    Evaluates every ``eval_every`` epochs (default 5), establishes eligibility at
    ``eligible_start_epoch`` (default 10), stops after ``patience`` consecutive checks
    without ``min_delta`` Macro-F1 gain (earliest stop = 10 + 4*5 = 30), or at ``max_epochs`` (60).
    Tracks both strict-best Macro-F1 and best validation NLL for calibration monitoring.
    """

    last_epoch: int = 0
    strict_epoch: int | None = None
    strict_best: float | None = None
    best_nll_epoch: int | None = None
    best_nll: float | None = None
    improvement_reference: float | None = None
    no_improve: int = 0
    eligible_start_epoch: int = 10
    eval_every: int = 5
    patience: int = 4
    min_delta: float = 0.002
    max_epochs: int = 60

    def update(self, epoch: int, macro_f1: float, val_nll: float | None = None) -> "EarlyStopGen4":
        if (
            epoch != self.last_epoch + self.eval_every
            or epoch > self.max_epochs
            or not math.isfinite(macro_f1)
            or not 0.0 <= macro_f1 <= 1.0
        ):
            raise ValueError("invalid or duplicated Gen4 validation reading")
        if val_nll is not None and (not math.isfinite(val_nll) or val_nll < 0.0):
            raise ValueError("invalid Gen4 validation NLL")
        if self.no_improve >= self.patience:
            raise ValueError("cannot add validation after early stop")

        s = replace(self, last_epoch=epoch)
        if epoch < self.eligible_start_epoch:
            return s

        if val_nll is not None and (s.best_nll is None or val_nll < s.best_nll):
            s = replace(s, best_nll=val_nll, best_nll_epoch=epoch)

        if epoch == self.eligible_start_epoch:
            return replace(
                s,
                strict_epoch=epoch,
                strict_best=macro_f1,
                improvement_reference=macro_f1,
                no_improve=0,
            )

        if s.strict_best is None or s.improvement_reference is None:
            raise ValueError("missing eligible baseline")
        if macro_f1 > s.strict_best:
            s = replace(s, strict_best=macro_f1, strict_epoch=epoch)
        if macro_f1 >= s.improvement_reference + self.min_delta:
            return replace(s, improvement_reference=macro_f1, no_improve=0)
        return replace(s, no_improve=s.no_improve + 1)

    @property
    def done(self) -> bool:
        return self.no_improve >= self.patience or self.last_epoch >= self.max_epochs
