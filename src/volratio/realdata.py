"""Glue for the real Fashion-MNIST networks: Ξ̄_x, Ñ_b as ReLUNets, a cached interior start.

    python -m src.volratio.realdata --model cnn --idx 0      # precompute the start point
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from src.models.networks import FashionCNN_Small, FashionMLP_Large
from src.optim.build_polytopes import build_all_polytopes
from src.optim.build_polytopes_cnn import build_cnn_all_polytopes, model_to_sequential
from src.partition.relu_net import ReLUNet
from src.quantization.quantize import quantize_model

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINTS = {"mlp": "checkpoints/fashion_mlp_best.pth", "cnn": "checkpoints/fashion_cnn_best.pth"}
DATASETS = {"mlp": "data/fashionMNIST_correct_mlp.pt", "cnn": "data/fashionMNIST_correct_cnn.pt"}
CACHE = ROOT / "results" / "volratio" / "starts"


def load_model(model_type: str):
    Net = FashionCNN_Small if model_type == "cnn" else FashionMLP_Large
    model = Net()
    model.load_state_dict(torch.load(ROOT / CHECKPOINTS[model_type], map_location="cpu",
                                     weights_only=True))
    return model.eval()


def load_point(model_type: str, idx: int):
    ds = torch.load(ROOT / DATASETS[model_type], map_location="cpu", weights_only=False)
    x, c = ds[idx]
    return x, int(c)


def extended_polytope(model, model_type: str, x, c: int):
    """Ξ̄_x of (9), (10) as (A, b) with A y + b <= 0 (float64); the box (12) is [-1, 1]^n."""
    if model_type == "cnn":
        A, b, _ = build_cnn_all_polytopes(model, {}, x.unsqueeze(0), c)
    else:
        A, b, _ = build_all_polytopes(model, {}, x.flatten().unsqueeze(0), c)
    return A.double().numpy(), b.double().numpy()


def approx_nets(model, bits_list):
    """{b: Ñ_b} — the b-bit quantised model as a ReLUNet (max-pools linearised)."""
    return {b: ReLUNet.from_torch(model_to_sequential(quantize_model(model, b).eval()),
                                  (1, 28, 28)) for b in bits_list}


def interior_start(A, b, model_type: str, idx: int, time_limit=2400, recompute=False):
    """Chebyshev centre of Ξ̄_x ∩ [-1, 1]^n, cached on disk (one LP per data point)."""
    from src.optim.chebyshev import chebyshev_radius
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"{model_type}_s{idx}.npz"
    if f.exists() and not recompute:
        z = np.load(f)
        return z["centre"], float(z["radius"]), float(z["seconds"])
    t0 = time.perf_counter()
    ch = chebyshev_radius(A, b, box=(-1.0, 1.0), method="auto", time_limit=time_limit)
    sec = time.perf_counter() - t0
    if ch["centre"] is None or not ch["radius"] > 0:
        raise RuntimeError(f"no interior point: status {ch['status']} ({ch['lp_message']})")
    np.savez(f, centre=ch["centre"], radius=ch["radius"], seconds=sec)
    return ch["centre"], float(ch["radius"]), sec


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["mlp", "cnn"], required=True)
    ap.add_argument("--idx", type=int, default=0)
    a = ap.parse_args()
    model = load_model(a.model)
    x, c = load_point(a.model, a.idx)
    A, b = extended_polytope(model, a.model, x, c)
    print(f"{a.model} sample {a.idx}: class {c}, Xi_bar_x has {A.shape[0]} rows", flush=True)
    z, r, s = interior_start(A, b, a.model, a.idx)
    print(f"Chebyshev radius {r:.4e} in {s:.0f}s", flush=True)
