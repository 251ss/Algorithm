from __future__ import annotations

import json
import math
import pathlib
import time
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F

import qaia_infer as qi
import qaia_models as qm
import synth_data as sd


@dataclass
class ValPoint:
    N: int
    K: int
    R: float
    snr: float
    irregular: bool
    d_info: int
    graph: qm.SparseParityGraph
    llr: torch.Tensor
    codewords: np.ndarray
    h_sha256: str
    row_weight_range: tuple[int, int]
    mean_rw: float
    row_mean_delta: float
    h: np.ndarray


def compute_loss(x_traj: torch.Tensor, codewords: np.ndarray, K: int) -> torch.Tensor:
    c = torch.as_tensor(codewords, dtype=torch.float32, device=x_traj.device)
    sigma_star = 1.0 - 2.0 * c
    target = 1.0 - c
    half = x_traj.shape[0]
    weights = torch.linspace(0.2, 1.0, half, device=x_traj.device, dtype=torch.float32)
    weights[-1] = weights[-1] + 1.0
    weights = weights / weights.sum()
    soft_info = torch.sigmoid(-12.0 * x_traj[:, :, :K] * sigma_star[:, :K].unsqueeze(0))
    soft_par = torch.sigmoid(-12.0 * x_traj[:, :, K:] * sigma_star[:, K:].unsqueeze(0))
    log_ber = torch.log(1e-6 + soft_info.mean(dim=(1, 2))) + 0.1 * torch.log(
        1e-6 + soft_par.mean(dim=(1, 2))
    )
    bce = F.binary_cross_entropy_with_logits(
        4.0 * x_traj, target.unsqueeze(0).expand_as(x_traj), reduction="none"
    )
    bce_loss = bce[:, :, :K].mean(dim=(1, 2)) + 0.1 * bce[:, :, K:].mean(dim=(1, 2))
    return (weights * (log_ber + 0.25 * bce_loss)).sum()


def count_errors(pred: np.ndarray, point: ValPoint) -> int:
    return int(np.count_nonzero(pred[:, : point.K] != point.codewords[:, : point.K]))


@torch.inference_mode()
def eval_model(model: qm.DULQALogBarrier, points: list[ValPoint], S: int) -> tuple[int, float, list[dict[str, Any]]]:
    model.eval()
    total_errors = 0
    rows: list[dict[str, Any]] = []
    total_time = 0.0
    for point in points:
        if point.llr.device.type == "cuda":
            torch.cuda.synchronize()
        started = time.perf_counter()
        pred = model(point.llr, point.graph, S=S, delta_snr=qm.snr_offset(point.snr, qm.snr_reference(point.R))).cpu().numpy()
        if point.llr.device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        errors = count_errors(pred, point)
        bits = point.codewords.shape[0] * point.K
        total_errors += errors
        total_time += elapsed
        rows.append({"errors": errors, "bits": bits, "ber": errors / bits, "score": score(errors / bits), "seconds": elapsed})
    model.train()
    return total_errors, total_time, rows


def score(ber: float) -> float:
    return -10.0 * math.log10(max(ber, 1e-10))


def eval_hard(points: list[ValPoint]) -> list[dict[str, Any]]:
    rows = []
    for point in points:
        pred = (point.llr < 0.0).to(torch.uint8).cpu().numpy()
        errors = count_errors(pred, point)
        bits = point.codewords.shape[0] * point.K
        rows.append({"errors": errors, "bits": bits, "ber": errors / bits, "score": score(errors / bits), "seconds": 0.0})
    return rows


def training_batch_size(N: int) -> int:
    return {648: 48, 1296: 32, 1944: 24, 3888: 12}[N]


def clip_grad_norm_graph_safe(parameters: Any, max_norm: float = 1.0) -> None:
    grads = [p.grad for p in parameters if p.grad is not None]
    total_sq = torch.zeros((), dtype=torch.float32, device=grads[0].device)
    for grad in grads:
        total_sq = total_sq + torch.sum(grad * grad)
    scale = torch.clamp(max_norm / (torch.sqrt(total_sq) + 1e-12), max=1.0)
    for grad in grads:
        grad.mul_(scale)


def make_static_graph(N: int, row_adj: list[np.ndarray], device: torch.device, dmax: int = 12) -> qm.SparseParityGraph:
    """Fixed-width buffers so a CUDA graph can accept a new synthetic H each step."""
    M = len(row_adj)
    row_idx = torch.full((M, dmax), N, dtype=torch.long, device=device)
    row_weights = torch.empty((M,), dtype=torch.float32, device=device)
    col_deg = torch.ones((N,), dtype=torch.float32, device=device)
    col_type = torch.zeros((N,), dtype=torch.long, device=device)
    graph = qm.SparseParityGraph(N, M, dmax, row_idx, row_idx.reshape(-1), row_weights, col_deg, col_type)
    update_static_graph(graph, row_adj)
    return graph


def update_static_graph(graph: qm.SparseParityGraph, row_adj: list[np.ndarray]) -> None:
    N, M, D = graph.N, graph.M, graph.D_max
    rows = np.full((M, D), N, dtype=np.int64)
    weights = np.fromiter(map(len, row_adj), dtype=np.int64, count=M)
    cols = np.concatenate(row_adj)
    rows[np.arange(D) < weights[:, None]] = cols
    degree = np.bincount(cols, minlength=N)
    graph.row_idx.copy_(torch.as_tensor(rows, device=graph.row_idx.device))
    graph.row_weights.copy_(torch.as_tensor(weights, dtype=torch.float32, device=graph.row_weights.device))
    graph.col_deg.copy_(torch.as_tensor(np.maximum(degree, 1), dtype=torch.float32, device=graph.col_deg.device))
    graph.col_type.copy_(torch.as_tensor((degree > 1).astype(np.int64), dtype=torch.long, device=graph.col_type.device))


def train_one(
    N: int, R: float, steps: int, model: qm.DULQALogBarrier, device: torch.device,
    seed: int, val_points: list[ValPoint], ckpt_path: pathlib.Path, log_path: pathlib.Path,
    band: str, draw: Callable[[np.random.Generator], tuple[int, bool, float, float]],
    lr_value: float | None = None,
) -> tuple[qm.DULQALogBarrier, dict[str, Any]]:
    rng = np.random.default_rng(seed)
    if lr_value is None:
        lr_value = 0.002 if N == 648 else 0.0015
    lr_tensor = torch.tensor(lr_value, dtype=torch.float32, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr_tensor, weight_decay=1e-4, capturable=True)
    bsz = training_batch_size(N)
    interval = max(100, steps // 4)
    early_checks = {50, 100}
    best_errors: int | None = None
    best_score = -math.inf
    coverage: dict[str, int] = {}
    observed_min, observed_max = math.inf, -math.inf
    checkpoints = []
    best_state: dict[str, torch.Tensor] | None = None
    best_step = 0
    val_seconds = 0.0
    loss_sum = torch.zeros((), dtype=torch.float32, device=device)
    t0 = time.perf_counter()
    model.train()

    def validate_checkpoint(step: int) -> None:
        nonlocal best_errors, best_score, best_state, best_step, val_seconds
        v0 = time.perf_counter()
        errors, _, rows = eval_model(model, val_points, S=6)
        total_score = sum(row["score"] for row in rows)
        checkpoints.append({"step": step, "score_sum": total_score, "errors": errors})
        val_seconds += time.perf_counter() - v0
        if best_errors is None or (total_score, -errors) > (best_score, -best_errors):
            best_score = total_score
            best_errors = errors
            best_step = step
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"state_dict": best_state, "N": N, "R": R, "step": step, "val_errors": errors}, ckpt_path)
        print(f"  checkpoint step={step:4d} val_score={total_score:.5f} val_errors={errors} best_score={best_score:.5f} (best_step={best_step})", flush=True)

    def log_step(step: int, loss: torch.Tensor) -> None:
        loss_sum.add_(loss.detach())
        if step % 25 == 0 or step == steps:
            window = (step - 1) % 25 + 1
            item = {"N": N, "R": R, "band": band, "step": step, "mean_loss": float(loss_sum.cpu()) / window,
                    "lr": float(lr_tensor.cpu())}
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(item, allow_nan=False) + "\n")
            loss_sum.zero_()

    def sample_inputs() -> tuple[dict[str, Any], list[np.ndarray]]:
        nonlocal observed_min, observed_max
        d_info, irregular, delta, snr = draw(rng)
        batch = sd.sample_batch(N, R, B=bsz, snr_db=snr, rng=rng,
                                d_info=d_info, irregular=irregular, row_mean_delta=delta)
        row_adj = batch["h_row_adj"]
        assert isinstance(row_adj, list)
        mean_rw = sum(map(len, row_adj)) / len(row_adj)
        if qi.choose_config(N, int(batch["K"]), mean_rw)[2] != band:
            raise RuntimeError(f"training graph routed outside {band}: {mean_rw}")
        observed_min, observed_max = min(observed_min, snr), max(observed_max, snr)
        key = f"d{d_info}_{'irregular' if irregular else 'regular'}"
        coverage[key] = coverage.get(key, 0) + 1
        return batch, row_adj

    def update_schedule(step: int) -> None:
        frac = min(max(step / max(steps, 1), 0.0), 1.0)
        lr_now = 0.00015 + 0.5 * (lr_value - 0.00015) * (1.0 + math.cos(math.pi * frac))
        lr_tensor.fill_(lr_now)

    @torch.no_grad()
    def project_parameters() -> None:
        model.eta.clamp_(-1.5, 1.5)
        model.gamma.clamp_(0.0, 2.0)
        model.nu.clamp_(0.0, 0.999)
        model.Gamma.clamp_(0.0, 2.0)
        for name in (*qm.ADAPTIVE_FIELDS, "snr_c0"):
            getattr(model, name).clamp_(-0.8, 0.8)

    snr_mid = qm.snr_reference(R)
    validate_checkpoint(0)
    # A few genuine, independently synthesized eager steps initialize Adam's CUDA state
    # before capture. They count toward the requested total update budget.
    eager_steps = min(3, steps)
    for step in range(1, eager_steps + 1):
        batch, row_adj = sample_inputs()
        graph = qm.SparseParityGraph.from_row_adj(row_adj, N, device)
        llr = torch.as_tensor(batch["llr"], dtype=torch.float32, device=device)
        codewords = torch.as_tensor(batch["codewords"], dtype=torch.float32, device=device)
        update_schedule(step)
        optimizer.zero_grad(set_to_none=True)
        trajectory, _ = model(llr, graph, S=1, return_traj=True,
                              delta_snr=qm.snr_offset(float(batch["snr"]), snr_mid))
        loss = compute_loss(trajectory, codewords, int(batch["K"]))
        loss.backward()
        clip_grad_norm_graph_safe(model.parameters(), 1.0)
        optimizer.step()
        project_parameters()
        log_step(step, loss)
        if step in early_checks or step % interval == 0 or step == steps:
            validate_checkpoint(step)

    del trajectory, loss

    if steps > eager_steps:
        # Capture only the fixed-shape QAIA tensor program. Every replay receives a new
        # online-generated LLR, codeword batch, and H through these mutable static buffers.
        batch, row_adj = sample_inputs()
        static_graph = make_static_graph(N, row_adj, device)
        static_llr = torch.empty((bsz, N), dtype=torch.float32, device=device)
        static_codewords = torch.empty((bsz, N), dtype=torch.float32, device=device)
        static_snr = torch.empty((), dtype=torch.float32, device=device)

        def copy_batch(source: dict[str, Any], source_rows: list[np.ndarray]) -> None:
            static_llr.copy_(torch.as_tensor(source["llr"], dtype=torch.float32, device=device))
            static_codewords.copy_(torch.as_tensor(source["codewords"], dtype=torch.float32, device=device))
            update_static_graph(static_graph, source_rows)
            static_snr.fill_(qm.snr_offset(float(source["snr"]), snr_mid))

        copy_batch(batch, row_adj)
        update_schedule(eager_steps + 1)
        optimizer.zero_grad(set_to_none=False)
        cuda_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cuda_graph):
            optimizer.zero_grad(set_to_none=False)
            static_traj, _ = model(static_llr, static_graph, S=1, return_traj=True, delta_snr=static_snr)
            static_loss = compute_loss(static_traj, static_codewords, int(batch["K"]))
            static_loss.backward()
            clip_grad_norm_graph_safe(model.parameters(), 1.0)
            optimizer.step()

        for step in range(eager_steps + 1, steps + 1):
            if step != eager_steps + 1:
                batch, row_adj = sample_inputs()
                copy_batch(batch, row_adj)
            update_schedule(step)
            cuda_graph.replay()
            project_parameters()
            log_step(step, static_loss)
            if step in early_checks or step % interval == 0 or step == steps:
                validate_checkpoint(step)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    train_seconds = max(0.0, elapsed - val_seconds)
    if best_state is None:
        raise RuntimeError("validation did not produce a checkpoint")
    model.load_state_dict(best_state)
    model.to(device).eval()
    return model, {"steps": steps, "best_step": best_step, "train_seconds": train_seconds, "validation_seconds": val_seconds, "initial_lr": lr_value, "train_seed": seed, "val_errors": best_errors, "batch_size": bsz, "checkpoint_trials": checkpoints,
                   "val_score_sum": best_score, "training_degree_draws": coverage,
                   "cuda_graph_replays": steps - eager_steps, "observed_snr_db": [observed_min, observed_max]}
def choose_perturbation(
    model: qm.DULQALogBarrier, points: list[ValPoint], grid: tuple,
) -> tuple[tuple[float, float, float], dict[str, Any]]:
    candidates = []
    for sx, sy, kappa in grid:
        model.set_initial_perturbation(sx, sy, kappa)
        errors, infer_time, rows = eval_model(model, points, S=6)
        points_score = sum(row["score"] for row in rows)
        candidates.append({"perturbation": (sx, sy, kappa), "errors": errors,
                           "score_sum": points_score, "seconds": infer_time, "rows": rows})
        print(f"    grid sx={sx:.2f} sy={sy:.2f} kappa={kappa:.2f}: score={points_score:.4f} "
              f"errors={errors}, infer={infer_time:.2f}s", flush=True)
    best = max(candidates, key=lambda c: (c["score_sum"], -c["errors"]))
    model.set_initial_perturbation(*best["perturbation"])
    return best["perturbation"], {"errors": best["errors"], "score_sum": best["score_sum"], "candidates": candidates}




if __name__ == "__main__":
    from task6 import main

    main()
