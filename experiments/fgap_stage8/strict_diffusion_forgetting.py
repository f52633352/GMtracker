import csv
import os
from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class TinyDescriptorDenoiser(nn.Module):
    def __init__(self, dim: int, hidden: int = 256, t_dim: int = 32):
        super().__init__()
        self.t_embed = nn.Sequential(nn.Linear(1, t_dim), nn.SiLU(), nn.Linear(t_dim, t_dim), nn.SiLU())
        self.net = nn.Sequential(
            nn.Linear(dim + t_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        t = t.float().view(-1, 1)
        t_feat = self.t_embed(t)
        return self.net(torch.cat([x_t, t_feat], dim=1))


@dataclass
class DiffusionBundle:
    model: TinyDescriptorDenoiser
    dim: int
    timesteps: int
    betas: torch.Tensor
    alphas: torch.Tensor
    alphas_cumprod: torch.Tensor
    descriptor_pool: np.ndarray
    model_path: str


def _safe_l2(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    return arr / np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-12)


def write_csv(path: str, fieldnames: Iterable[str], rows: List[Dict[str, object]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def collect_descriptors_from_graphs(graphs) -> np.ndarray:
    desc = []
    for graph in graphs:
        desc.append(np.asarray(graph.descriptors0, dtype=np.float32))
        desc.append(np.asarray(graph.descriptors1, dtype=np.float32))
    if not desc:
        raise RuntimeError("STRICT_PIPELINE_BLOCKED_DIFFUSION_FORGETTING_UNAVAILABLE: no descriptors")
    pool = _safe_l2(np.concatenate(desc, axis=0))
    if pool.ndim != 2 or pool.shape[0] < 8:
        raise RuntimeError("STRICT_PIPELINE_BLOCKED_DIFFUSION_FORGETTING_UNAVAILABLE: insufficient descriptors")
    return pool


def train_tiny_descriptor_diffusion(
    descriptors: np.ndarray,
    output_dir: str,
    steps: int = 500,
    timesteps: int = 64,
    seed: int = 0,
    batch_size: int = 64,
) -> DiffusionBundle:
    os.makedirs(output_dir, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    pool = _safe_l2(descriptors)
    dim = int(pool.shape[1])
    x = torch.as_tensor(pool, dtype=torch.float32)
    model = TinyDescriptorDenoiser(dim=dim)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    betas = torch.linspace(1e-4, 0.02, timesteps)
    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)
    rows = []
    for step in range(1, int(steps) + 1):
        idx = torch.randint(0, len(x), (min(batch_size, len(x)),))
        clean = x[idx]
        t_idx = torch.randint(0, timesteps, (len(clean),))
        noise = torch.randn_like(clean)
        ac = alphas_cumprod[t_idx].view(-1, 1)
        x_t = torch.sqrt(ac) * clean + torch.sqrt(1.0 - ac) * noise
        pred = model(x_t, t_idx.float() / max(1, timesteps - 1))
        loss = F.mse_loss(pred, noise)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step == 1 or step % max(1, steps // 25) == 0 or step == steps:
            rows.append({"step": step, "loss": float(loss.item()), "num_descriptors": int(len(pool)), "dim": dim})
    model_path = os.path.join(output_dir, "diffusion_model.pt")
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "dim": dim,
            "timesteps": timesteps,
            "betas": betas,
            "alphas": alphas,
            "alphas_cumprod": alphas_cumprod,
            "descriptor_pool": pool,
        },
        model_path,
    )
    write_csv(os.path.join(output_dir, "diffusion_training_log.csv"), ["step", "loss", "num_descriptors", "dim"], rows)
    return DiffusionBundle(model, dim, timesteps, betas, alphas, alphas_cumprod, pool, model_path)


def generate_diffusion_counterfactual(
    embedding: np.ndarray,
    bundle: DiffusionBundle,
    noise_level: float = 0.55,
    reverse_steps: int = 12,
) -> Tuple[np.ndarray, Dict[str, object]]:
    original = _safe_l2(np.asarray(embedding, dtype=np.float32).reshape(1, -1))[0]
    if original.shape[0] != bundle.dim:
        raise RuntimeError("DIFFUSION_DESCRIPTOR_DIM_MISMATCH")
    model = bundle.model
    model.eval()
    t_start = int(np.clip(round(noise_level * (bundle.timesteps - 1)), 1, bundle.timesteps - 1))
    x = torch.as_tensor(original[None], dtype=torch.float32)
    noise = torch.randn_like(x)
    ac = bundle.alphas_cumprod[t_start]
    x_t = torch.sqrt(ac) * x + torch.sqrt(1.0 - ac) * noise
    with torch.no_grad():
        cur = x_t
        schedule = np.linspace(t_start, 0, int(reverse_steps), dtype=np.int64)
        for t_idx in schedule:
            t_norm = torch.tensor([float(t_idx) / max(1, bundle.timesteps - 1)], dtype=torch.float32)
            pred_noise = model(cur, t_norm)
            alpha_t = bundle.alphas[t_idx]
            ac_t = bundle.alphas_cumprod[t_idx]
            cur = (cur - (1 - alpha_t) / torch.sqrt(1 - ac_t) * pred_noise) / torch.sqrt(alpha_t)
    cf = _safe_l2(cur.cpu().numpy())[0]
    pool = _safe_l2(bundle.descriptor_pool)
    sims = pool @ original
    nearest_idx = int(np.argmax(sims))
    cf_sim_original = float(np.dot(cf, original))
    cf_sim_nearest = float(np.dot(cf, pool[nearest_idx]))
    shift = float(1.0 - cf_sim_original)
    valid = bool(np.isfinite(cf).all() and 0.02 <= shift <= 0.95)
    meta = {
        "diffusion_model_used": True,
        "diffusion_counterfactual_used": True,
        "descriptor_norm_before": float(np.linalg.norm(original)),
        "descriptor_norm_after": float(np.linalg.norm(cf)),
        "descriptor_similarity_to_original": cf_sim_original,
        "descriptor_similarity_to_replacement_source": cf_sim_nearest,
        "identity_shift_score": shift,
        "nearest_descriptor_index": nearest_idx,
        "valid_for_full_method": valid,
        "invalid_reason": "" if valid else "diffusion_counterfactual_shift_out_of_range",
    }
    return cf.astype(np.float32), meta


def apply_diffusion_node_forgetting(graph, node_id: int, graph_side: str, counterfactual: np.ndarray):
    from experiments.fgap_gmatcher_mini.gmatcher_fapmatcher_adapter import ScanNetGraph

    if graph_side not in {"source", "target"}:
        raise ValueError("graph_side must be source or target")
    d0 = np.asarray(graph.descriptors0, dtype=np.float32).copy()
    d1 = np.asarray(graph.descriptors1, dtype=np.float32).copy()
    if graph_side == "source":
        d0[int(node_id)] = np.asarray(counterfactual, dtype=np.float32)
    else:
        d1[int(node_id)] = np.asarray(counterfactual, dtype=np.float32)
    forgotten = ScanNetGraph(
        graph.keypoints0,
        graph.keypoints1,
        d0,
        d1,
        image0=graph.image0,
        image1=graph.image1,
        K0=graph.K0,
        K1=graph.K1,
        T_0to1=graph.T_0to1,
        pair_id=f"{graph.pair_id}_diff_forget_{graph_side}_{node_id}",
        edge_k=graph.edge_k,
        edges0=graph.edges0,
        edges1=graph.edges1,
    )
    if hasattr(graph, "pairwise_iou_prior"):
        forgotten.pairwise_iou_prior = np.asarray(graph.pairwise_iou_prior, dtype=np.float32).copy()
    if hasattr(graph, "kf_gate_prior"):
        forgotten.kf_gate_prior = np.asarray(graph.kf_gate_prior, dtype=np.float32).copy()
    if hasattr(graph, "adapter_variant"):
        forgotten.adapter_variant = graph.adapter_variant
    return forgotten
