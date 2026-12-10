"""Gen4 multi-task optimizer step, strong regularization, warmup+cosine LR, and reversible checkpoints."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import math
import os
from pathlib import Path
import random
import re

import numpy as np
import torch

from .model import Gen4ModelConfig, Gen4MultiTaskModel
from .objective import (
    EarlyStopGen4,
    Gen4LossConfig,
    Gen4WeightState,
    compute_gen4_objective,
    load_gemd_distance_matrix,
)

SCHEMA = "ai4science.gen4.multitask.checkpoint.v1"
HASH64 = re.compile(r"^[a-f0-9]{64}$")


@dataclass(frozen=True)
class Gen4TrainConfig:
    seed: int = 20261209
    train_n: int = 123976  # exact 80% stratified count of 154,968 canonical parents
    batch_size: int = 16
    max_epochs: int = 60
    lr: float = 2e-4
    min_lr: float = 1e-5
    lr_warmup_epochs: int = 1
    weight_decay: float = 0.01  # 100x stronger than Gen3 (matching OpenAlphaDiffract)
    grad_clip: float = 1.0  # matching OpenAlphaDiffract
    model: Gen4ModelConfig = Gen4ModelConfig()

    @property
    def steps_per_epoch(self) -> int:
        return math.ceil(self.train_n / self.batch_size)

    @property
    def total_steps(self) -> int:
        return self.max_epochs * self.steps_per_epoch

    def make_loss_config(self) -> Gen4LossConfig:
        w_sg_js = 0.5 if self.model.backbone == "resnet18_mp9_mt" else 0.0
        return Gen4LossConfig(js_warmup_steps=2 * self.steps_per_epoch, w_sg_js=w_sg_js)


def lr_at(step: int, cfg: Gen4TrainConfig) -> float:
    """Linear warmup for lr_warmup_epochs followed by cosine decay to min_lr."""
    if type(step) is not int or not 0 <= step <= cfg.total_steps:
        raise ValueError("invalid Gen4 scheduler cursor")
    warmup = cfg.lr_warmup_epochs * cfg.steps_per_epoch
    if warmup > 0 and step < warmup:
        return cfg.lr * float(step + 1) / float(warmup)
    denom = max(1, cfg.total_steps - warmup)
    progress = min(1.0, max(0.0, (step - warmup) / denom))
    return cfg.min_lr + (cfg.lr - cfg.min_lr) * 0.5 * (1.0 + math.cos(math.pi * progress))


class Gen4ParentOrder:
    """Deterministic per-epoch parent shuffle matching V11/Gen3 SeedSequence policy."""

    def __init__(self, train_n: int, batch_size: int, seed: int) -> None:
        self.train_n = int(train_n)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.steps_per_epoch = math.ceil(self.train_n / self.batch_size)
        self._epoch = -1
        self._order: np.ndarray | None = None

    def get(self, step: int) -> tuple[np.ndarray, int]:
        epoch, slot = divmod(step, self.steps_per_epoch)
        if self._epoch != epoch:
            self._order = np.random.default_rng(np.random.SeedSequence([self.seed, epoch])).permutation(self.train_n)
            self._epoch = epoch
        start = slot * self.batch_size
        stop = min(start + self.batch_size, self.train_n)
        return self._order[start:stop].copy(), epoch


def state_hash(model: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        t = tensor.detach().cpu().contiguous()
        h.update((name + "|" + str(t.dtype) + "|" + repr(tuple(t.shape)) + "\n").encode())
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def build_adamw_param_groups(model: torch.nn.Module, weight_decay: float) -> list[dict]:
    """Decay >=2D weights only; exempt 1D biases, norms, and LayerScale gamma."""
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or name.endswith(".bias") or "norm" in name or "gn" in name or name.endswith(".gamma"):
            no_decay.append(param)
        else:
            decay.append(param)
    return [
        {"params": decay, "weight_decay": float(weight_decay)},
        {"params": no_decay, "weight_decay": 0.0},
    ]


class Gen4Step:
    """Isolated Gen4 multi-task + Adaptive JS training step and reversible checkpoint engine."""

    def __init__(
        self,
        device: str | torch.device = "cuda:0",
        cfg: Gen4TrainConfig = Gen4TrainConfig(),
        loss_cfg: Gen4LossConfig | None = None,
    ) -> None:
        self.cfg = cfg
        self.loss_cfg = loss_cfg if loss_cfg is not None else cfg.make_loss_config()
        self.device = torch.device(device)
        random.seed(cfg.seed)
        torch.manual_seed(cfg.seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(cfg.seed)

        self.model = Gen4MultiTaskModel(cfg.model).to(self.device)
        self.init_hash = state_hash(self.model)
        self.gemd_matrix = load_gemd_distance_matrix().to(self.device)
        self.optimizer = torch.optim.AdamW(
            build_adamw_param_groups(self.model, cfg.weight_decay),
            lr=cfg.lr,
            fused=(self.device.type == "cuda"),
        )
        self.amp = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        self.weight = Gen4WeightState()
        self.early = EarlyStopGen4(max_epochs=cfg.max_epochs)
        self.probe = self.model.shared_probe_parameters()
        self.probe_names = self.model.shared_probe_names()

    def train_step(
        self,
        views: torch.Tensor,  # [3, B, L]
        labels_cs: torch.Tensor,  # [B]
        labels_sg: torch.Tensor,  # [B]
        lattice_targets: torch.Tensor,  # [3, B, 6]
        *,
        prevalidated: bool = False,
    ) -> dict:
        k = self.weight.next_step
        b = len(labels_cs)
        L = self.cfg.model.input_length
        if (
            views.ndim != 3
            or views.shape != (3, b, L)
            or labels_cs.shape != (b,)
            or labels_sg.shape != (b,)
            or lattice_targets.shape != (3, b, 6)
            or b == 0
        ):
            raise ValueError(f"expected views [3, B, {L}] and aligned multi-task targets")

        if not prevalidated:
            good = (
                torch.isfinite(views).all()
                & ((views.amax(dim=-1) - views.amin(dim=-1)) > 0).all()
                & (labels_cs >= 0).all()
                & (labels_cs < 7).all()
                & (labels_sg >= 0).all()
                & (labels_sg < 230).all()
                & torch.isfinite(lattice_targets).all()
            )
            if not bool(good):
                raise FloatingPointError("invalid or empty Gen4 training inputs/targets")

        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        cur_lr = lr_at(k, self.cfg)
        for group in self.optimizer.param_groups:
            group["lr"] = cur_lr

        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.amp):
            out = self.model(views.flatten(0, 1))
            cs_z = out["cs_logits"].reshape(3, b, 7)
            sg_z = out["sg_logits"].reshape(3, b, 230)
            lp_n = out["lp_norm"].reshape(3, b, 6)

        total, proposal, parts, probe = compute_gen4_objective(
            cs_z,
            sg_z,
            lp_n,
            labels_cs,
            labels_sg,
            lattice_targets,
            self.gemd_matrix,
            self.probe,
            self.weight,
            k,
            self.loss_cfg,
        )
        total.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            self.model.parameters(), self.cfg.grad_clip, error_if_nonfinite=True
        )
        self.optimizer.step()
        self.weight = proposal

        vals = torch.stack(
            [
                total.detach(),
                parts["l_sup"].detach(),
                parts["l_cs"].detach(),
                parts["l_sg"].detach(),
                parts["l_gemd"].detach(),
                parts["l_lp"].detach(),
                parts["l_js"].detach(),
                parts["l_js_cs"].detach(),
                parts["l_js_sg"].detach(),
                grad_norm.detach(),
            ]
        ).cpu().tolist()
        return {
            "step": k,
            "parent_count": b,
            "loss": vals[0],
            "l_sup": vals[1],
            "l_cs": vals[2],
            "l_sg": vals[3],
            "l_gemd": vals[4],
            "l_lp": vals[5],
            "l_js": vals[6],
            "l_js_cs": vals[7],
            "l_js_sg": vals[8],
            "grad_norm": vals[9],
            "lr": cur_lr,
            "coefficient": proposal.coefficient,
            "probe": probe,
        }

    @torch.inference_mode()
    def predict(self, views: torch.Tensor) -> dict[str, torch.Tensor]:
        """FP32 inference returning averaged multi-view crystal-system & space-group probabilities and lattice."""
        L = self.cfg.model.input_length
        if not (views.ndim == 3 and views.shape[0] in (1, 2) and views.shape[-1] == L and views.dtype == torch.float32):
            raise ValueError(f"expected [1|2, B, {L}] float32 views")
        if not bool(torch.isfinite(views).all()):
            raise FloatingPointError("nonfinite Gen4 inference input")
        self.model.eval()
        v_n, b, _ = views.shape
        with torch.autocast(self.device.type, enabled=False):
            out = self.model(views.flatten(0, 1))
            cs_p = out["cs_logits"].float().reshape(v_n, b, 7).softmax(dim=-1).mean(dim=0)
            sg_p = out["sg_logits"].float().reshape(v_n, b, 230).softmax(dim=-1).mean(dim=0)
            lp = out["lp_physical"].float().reshape(v_n, b, 6).mean(dim=0)
        if not bool((torch.isfinite(cs_p).all() & torch.isfinite(sg_p).all() & torch.isfinite(lp).all()).item()):
            raise FloatingPointError("nonfinite Gen4 inference outputs")
        return {"cs_probs": cs_p, "sg_probs": sg_p, "lp_physical": lp}

    def save(self, path: str | Path, run_id: str, contract_hash: str, *, pending_val: bool = False, extra=None) -> None:
        if not run_id or not HASH64.fullmatch(contract_hash):
            raise ValueError("unbound Gen4 checkpoint")
        path = Path(path)
        part = path.with_suffix(".partial")
        payload = {
            "schema": SCHEMA,
            "run_id": run_id,
            "contract_sha256": contract_hash,
            "seed": self.cfg.seed,
            "next_step": self.weight.next_step,
            "initial_model_sha256": self.init_hash,
            "model_config": asdict(self.cfg.model),
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "use_bf16": self.amp,
            "loss": self.weight.payload(),
            "early_stop": asdict(self.early),
            "pending_validation": pending_val,
            "probe_names": self.probe_names,
            "python_rng": random.getstate(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(self.device) if self.device.type == "cuda" else None,
            "extra": extra,
        }
        with part.open("wb") as f:
            torch.save(payload, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(part, path)

    def restore(self, path: str | Path, run_id: str, contract_hash: str):
        p = torch.load(path, map_location="cpu", weights_only=False)
        ii = p.get("next_step")
        if (
            p.get("schema") != SCHEMA
            or p.get("run_id") != run_id
            or not HASH64.fullmatch(contract_hash)
            or p.get("contract_sha256") != contract_hash
            or p.get("seed") != self.cfg.seed
            or p.get("initial_model_sha256") != self.init_hash
            or p.get("probe_names") != self.probe_names
            or p.get("use_bf16") != self.amp
            or type(ii) is not int
            or not 0 <= ii <= self.cfg.total_steps
        ):
            raise ValueError("foreign or invalid Gen4 checkpoint")
        ws = Gen4WeightState.restore(p["loss"], ii, self.loss_cfg)
        es = EarlyStopGen4(**p["early_stop"])
        self.model.load_state_dict(p["model"], strict=True)
        self.optimizer.load_state_dict(p["optimizer"])
        random.setstate(p["python_rng"])
        torch.set_rng_state(p["torch_rng"])
        if self.device.type == "cuda" and p["cuda_rng"] is not None:
            torch.cuda.set_rng_state(p["cuda_rng"], self.device)
        self.weight = ws
        self.early = es
        return p["pending_validation"], p["extra"]
