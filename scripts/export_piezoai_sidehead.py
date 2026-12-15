#!/usr/bin/env python3
"""Deterministically package or verify the optional PiezoAI Plan D sidehead artifact.

Packages a 5-seed synthetic sidehead bundle (e.g., ``step5_all_5seed_models.pt``)
into the weights-only ``ood_sidehead_v4_s12.pt`` format bound to the frozen
encoder and 4-class linear head SHA-256 digests in ``deployment.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import torch

DEFAULT_PROTOCOL = "Protocol_A_full10_80_train"
DEFAULT_VERSION = "PiezoAI-Sidehead-v4-S12-5SeedEnsemble"
DEFAULT_WINDOW_DEG = [20.0, 80.0]
DEFAULT_RAW_THRESHOLD = 0.430579


def build_sidehead_state(
    bundle: dict[str, Any],
    protocol: str,
    encoder_sha256: str,
    head_sha256: str,
    default_threshold: float = DEFAULT_RAW_THRESHOLD,
    version: str = DEFAULT_VERSION,
) -> dict[str, Any]:
    if protocol not in bundle:
        available = ", ".join(sorted(bundle.keys()))
        raise KeyError(f"Protocol {protocol!r} not found in bundle (available: {available})")

    entry = bundle[protocol]
    models_raw = entry[0] if isinstance(entry, tuple) else entry
    if not models_raw:
        raise ValueError(f"No models recorded under protocol {protocol!r}")

    packed_models = []
    seeds = []
    in_dim = None
    hidden_dim = None
    for item in models_raw:
        seed = int(item["seed"])
        mean = item["mean"].detach().cpu().float()
        sd = item["sd"].detach().cpu().float()
        raw_sd = item.get("state_dict", item.get("net"))
        if raw_sd is None:
            raise KeyError("Model entry missing 'state_dict' / 'net'")
        state_dict = {k: v.detach().cpu().float() for k, v in raw_sd.items()}
        if in_dim is None:
            in_dim = int(mean.numel())
            hidden_dim = int(state_dict["0.weight"].shape[0])
        seeds.append(seed)
        packed_models.append(
            {
                "seed": seed,
                "mean": mean,
                "sd": sd,
                "state_dict": state_dict,
            }
        )

    assert in_dim is not None and hidden_dim is not None
    return {
        "version": version,
        "encoder_sha256": encoder_sha256.lower(),
        "head_sha256": head_sha256.lower(),
        "window_deg": list(DEFAULT_WINDOW_DEG),
        "in_dim": in_dim,
        "hidden_dim": hidden_dim,
        "seeds": seeds,
        "default_threshold": float(default_threshold),
        "models": packed_models,
    }


def verify_parity(expected: dict[str, Any], actual: dict[str, Any]) -> None:
    for key in (
        "version",
        "encoder_sha256",
        "head_sha256",
        "window_deg",
        "in_dim",
        "hidden_dim",
        "seeds",
    ):
        if expected.get(key) != actual.get(key):
            raise ValueError(
                f"Metadata mismatch on {key!r}: expected {expected.get(key)!r}, got {actual.get(key)!r}"
            )
    if abs(float(expected["default_threshold"]) - float(actual["default_threshold"])) > 1e-9:
        raise ValueError(
            f"Threshold mismatch: expected {expected['default_threshold']}, got {actual['default_threshold']}"
        )
    exp_models = expected["models"]
    act_models = actual["models"]
    if len(exp_models) != len(act_models):
        raise ValueError(f"Model count mismatch: {len(exp_models)} vs {len(act_models)}")
    for idx, (em, am) in enumerate(zip(exp_models, act_models)):
        if int(em["seed"]) != int(am["seed"]):
            raise ValueError(f"Seed mismatch at index {idx}: {em['seed']} vs {am['seed']}")
        if not torch.equal(em["mean"], am["mean"]) or not torch.equal(em["sd"], am["sd"]):
            raise ValueError(f"Normalization tensor mismatch at index {idx}")
        if set(em["state_dict"]) != set(am["state_dict"]):
            raise ValueError(f"state_dict key mismatch at index {idx}")
        for k in em["state_dict"]:
            if not torch.equal(em["state_dict"][k], am["state_dict"][k]):
                raise ValueError(f"Weight mismatch at index {idx}, key {k!r}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Source 5-seed bundle .pt path")
    parser.add_argument(
        "--deployment-json",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "deployments/PiezoAI_v1.0.0/deployment.json",
        help="Deployment config JSON providing encoder/head SHA-256 bindings",
    )
    parser.add_argument("--output", type=Path, required=True, help="Target sidehead .pt path")
    parser.add_argument("--protocol", default=DEFAULT_PROTOCOL, help="Protocol key in source bundle")
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_RAW_THRESHOLD,
        help="Default sidehead score threshold stored in artifact metadata",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify exact tensor & metadata parity against an existing --output artifact without overwriting it",
    )
    args = parser.parse_args()

    cfg = json.loads(args.deployment_json.read_text(encoding="utf-8"))
    bundle = torch.load(args.input, map_location="cpu", weights_only=False)
    state = build_sidehead_state(
        bundle=bundle,
        protocol=args.protocol,
        encoder_sha256=cfg["encoder_sha256"],
        head_sha256=cfg["head_sha256"],
        default_threshold=args.threshold,
    )

    if args.verify:
        existing = torch.load(args.output, map_location="cpu", weights_only=True)
        verify_parity(state, existing)
        sha = hashlib.sha256(args.output.read_bytes()).hexdigest()
        expected_sha = cfg.get("optional_sidehead_sha256")
        if expected_sha and sha != expected_sha.lower():
            raise ValueError(f"SHA-256 mismatch vs deployment.json: {sha} != {expected_sha}")
        print(
            json.dumps(
                {
                    "status": "VERIFIED",
                    "protocol": args.protocol,
                    "seeds": state["seeds"],
                    "default_threshold": state["default_threshold"],
                    "output_sha256": sha,
                },
                indent=2,
            )
        )
        return 0

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, args.output)
    sha = hashlib.sha256(args.output.read_bytes()).hexdigest()
    print(
        json.dumps(
            {
                "status": "EXPORTED",
                "protocol": args.protocol,
                "seeds": state["seeds"],
                "default_threshold": state["default_threshold"],
                "output_sha256": sha,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
