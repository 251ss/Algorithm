from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

import qaia_models as qm
import synth_data as sd

CONFIGS: list[tuple[int, float]] = [
    (648, 0.5),
    (648, 2.0 / 3.0),
    (648, 0.75),
    (1944, 0.5),
    (1944, 2.0 / 3.0),
    (1944, 0.75),
]

VAL_SNRS: dict[float, tuple[float, float, float]] = {
    0.5: (6.0, 6.8, 7.6),
    2.0 / 3.0: (9.0, 9.8, 10.6),
    0.75: (10.5, 11.2, 12.0),
}


@dataclass
class ValPoint:
    N: int
    K: int
    R: float
    snr: float
    irregular: bool
    graph: qm.SparseParityGraph
    llr: torch.Tensor       # (B, N) float32 on device
    codewords: np.ndarray   # (B, N) uint8 on CPU


def build_validation_set(
    configs: list[tuple[int, float]],
    B_val: int,
    device: torch.device,
    seed: int = 20261128,
) -> dict[tuple[int, float], list[ValPoint]]:
    rng = np.random.default_rng(seed)
    val_map: dict[tuple[int, float], list[ValPoint]] = {}
    for N, R in configs:
        rk = sd.rate_key(R)
        pts: list[ValPoint] = []
        for idx, snr in enumerate(VAL_SNRS[rk]):
            irr = (idx % 2 == 1)
            batch = sd.sample_batch(N, rk, B=B_val, snr_db=snr, rng=rng, irregular=irr)
            graph = qm.SparseParityGraph.from_row_adj(batch["h_row_adj"], N, device)  # type: ignore[arg-type]
            llr_t = torch.from_numpy(batch["llr"]).to(device=device, dtype=torch.float32)  # type: ignore[arg-type]
            pts.append(
                ValPoint(
                    N=N,
                    K=int(batch["K"]),  # type: ignore[arg-type]
                    R=rk,
                    snr=snr,
                    irregular=irr,
                    graph=graph,
                    llr=llr_t,
                    codewords=batch["codewords"],  # type: ignore[arg-type]
                )
            )
        val_map[(N, rk)] = pts
    return val_map


def compute_loss(
    x_traj: torch.Tensor,
    c_np: np.ndarray,
    K: int,
    device: torch.device,
    kappa_ber: float = 12.0,
    kappa_bce: float = 4.0,
) -> torch.Tensor:
    c_t = torch.from_numpy(c_np).to(device=device, dtype=torch.float32)
    sigma_star = 1.0 - 2.0 * c_t
    y_tgt = 1.0 - c_t

    T_half = x_traj.shape[0]
    w = torch.linspace(0.2, 1.0, T_half, device=device, dtype=torch.float32)
    w[-1] = w[-1] + 1.0
    w = w / w.sum()

    soft_info = torch.sigmoid(-kappa_ber * x_traj[:, :, :K] * sigma_star[:, :K].unsqueeze(0))
    soft_par = torch.sigmoid(-kappa_ber * x_traj[:, :, K:] * sigma_star[:, K:].unsqueeze(0))
    log_ber = torch.log(1e-6 + soft_info.mean(dim=(1, 2))) + 0.1 * torch.log(
        1e-6 + soft_par.mean(dim=(1, 2))
    )

    bce_all = F.binary_cross_entropy_with_logits(
        kappa_bce * x_traj,
        y_tgt.unsqueeze(0).expand_as(x_traj),
        reduction="none",
    )
    bce_loss = bce_all[:, :, :K].mean(dim=(1, 2)) + 0.1 * bce_all[:, :, K:].mean(dim=(1, 2))
    return (w * (log_ber + 0.25 * bce_loss)).sum()


def train_model(
    model_name: str,
    N: int,
    R: float,
    steps: int,
    batch_size: int,
    lr: float,
    device: torch.device,
    train_seed: int,
    sigma_x0: float | None = None,
    sigma_y0: float | None = None,
    kappa0: float | None = None,
) -> tuple[qm.BaseQAIADecoder, float]:
    torch.manual_seed(train_seed)
    kwargs: dict[str, object] = {"n_steps": 50}
    if sigma_x0 is not None:
        kwargs["sigma_x0"] = sigma_x0
    if sigma_y0 is not None:
        kwargs["sigma_y0"] = sigma_y0
    if kappa0 is not None:
        kwargs["kappa0"] = kappa0
    model = qm.MODEL_REGISTRY[model_name](**kwargs).to(device)  # type: ignore[arg-type]
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=lr * 0.05)

    rng = np.random.default_rng(train_seed)
    rk = sd.rate_key(R)
    lo, hi = sd.SNR_RANGES[rk]

    t0 = time.perf_counter()
    for step in range(steps):
        # Mix SNR slightly weighted toward lower-mid SNR + both regular & irregular H
        u = float(rng.random())
        snr = lo + (u ** 1.15) * (hi - lo)
        irr = (step % 2 == 1)
        batch = sd.sample_batch(N, rk, B=batch_size, snr_db=snr, rng=rng, irregular=irr)
        graph = qm.SparseParityGraph.from_row_adj(batch["h_row_adj"], N, device)  # type: ignore[arg-type]
        llr_t = torch.from_numpy(batch["llr"]).to(device=device, dtype=torch.float32)  # type: ignore[arg-type]

        optimizer.zero_grad(set_to_none=True)
        x_traj, _ = model(llr_t, graph, S=1, return_traj=True)
        loss = compute_loss(x_traj, batch["codewords"], int(batch["K"]), device)  # type: ignore[arg-type]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    return model, elapsed


@torch.no_grad()
def eval_model_on_points(
    model: qm.BaseQAIADecoder | None,
    points: list[ValPoint],
    S: int,
    device: torch.device,
) -> list[tuple[float, float, float]]:
    """Return list of (ber, score, time_s) per validation point."""
    if model is not None:
        model.eval()
    results: list[tuple[float, float, float]] = []
    for pt in points:
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        if model is None:
            pred = (pt.llr < 0.0).to(torch.uint8).cpu().numpy()
        else:
            pred = model(pt.llr, pt.graph, S=S, return_traj=False).cpu().numpy()
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0

        err = int(np.count_nonzero(pred[:, : pt.K] != pt.codewords[:, : pt.K]))
        ber = err / float(pt.codewords.shape[0] * pt.K)
        score = -10.0 * math.log10(max(ber, 1e-10))
        results.append((ber, score, dt))
    return results


def run_compare(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"Device: {device} | steps={args.steps} | B_val={args.b_val} | lr={args.lr}")

    configs = CONFIGS[:1] if args.quick else CONFIGS
    val_map = build_validation_set(configs, B_val=args.b_val, device=device, seed=20261128)

    model_names = ["DU-SB-Poly", "DU-SB-LogBarrier", "DU-LQA-LogBarrier"]
    summary: dict[tuple[int, float], dict[str, list[tuple[float, float, float]]]] = {}
    train_times: dict[tuple[int, float], dict[str, float]] = {}
    trained_models: dict[tuple[int, float], dict[str, qm.BaseQAIADecoder]] = {}

    for cfg_idx, (N, R) in enumerate(configs):
        rk = sd.rate_key(R)
        pts = val_map[(N, rk)]
        cfg_res: dict[str, list[tuple[float, float, float]]] = {}
        cfg_tt: dict[str, float] = {}
        cfg_models: dict[str, qm.BaseQAIADecoder] = {}

        cfg_res["Hard"] = eval_model_on_points(None, pts, S=1, device=device)

        for mname in model_names:
            bs = args.batch_648 if N <= 648 else args.batch_1944
            model, tt = train_model(
                model_name=mname,
                N=N,
                R=rk,
                steps=args.steps,
                batch_size=bs,
                lr=args.lr,
                device=device,
                train_seed=10000 + cfg_idx,
                sigma_x0=args.sigma_x0,
                sigma_y0=args.sigma_y0,
                kappa0=args.kappa0,
            )
            cfg_tt[mname] = tt
            cfg_models[mname] = model
            cfg_res[f"{mname}(S=1)"] = eval_model_on_points(model, pts, S=1, device=device)
            cfg_res[f"{mname}(S=6)"] = eval_model_on_points(model, pts, S=6, device=device)

        summary[(N, rk)] = cfg_res
        train_times[(N, rk)] = cfg_tt
        trained_models[(N, rk)] = cfg_models

        # Print per-config progress immediately
        print(
            f"\n=== Config N={N}, R={rk:.4f} | Train time: "
            + ", ".join(f"{k}={v:.1f}s" for k, v in cfg_tt.items())
            + " ==="
        )
        for idx, pt in enumerate(pts):
            row_str = f"  SNR={pt.snr:>4.1f} (irr={int(pt.irregular)}): "
            parts = []
            for key in ["Hard"] + [f"{m}(S={s})" for m in model_names for s in (1, 6)]:
                ber, sc, _ = cfg_res[key][idx]
                parts.append(f"{key}={ber:.4e}({sc:.2f})")
            print(row_str + " | ".join(parts))

    # Aggregate table across all validation points
    keys = ["Hard"] + [f"{m}(S={s})" for m in model_names for s in (1, 6)]
    totals = {k: 0.0 for k in keys}
    inf_times = {k: 0.0 for k in keys}
    mean_bers = {k: 0.0 for k in keys}
    n_pts = sum(len(pts) for pts in val_map.values())
    for cfg_res in summary.values():
        for k in keys:
            totals[k] += sum(sc for _, sc, _ in cfg_res[k])
            inf_times[k] += sum(dt for _, _, dt in cfg_res[k])
            mean_bers[k] += sum(ber for ber, _, _ in cfg_res[k])

    print("\n=== AGGREGATE ACROSS ALL VALIDATION POINTS ===")
    for k in keys:
        print(
            f"  {k:<24s}: TotalScore={totals[k]:>8.3f} | MeanBER={mean_bers[k]/n_pts:.4e} | TotalInfTime={inf_times[k]:>6.3f}s"
        )
    print("\n=== TOTAL TRAIN TIME BY ROUTE ===")
    for mname in model_names:
        tt_sum = sum(train_times[cfg][mname] for cfg in configs)
        n_params = trained_models[configs[0]][mname].count_parameters()
        print(f"  {mname:<20s}: Params={n_params} | TotalTrainTime={tt_sum:.1f}s")

    if args.ablate_pert:
        print("\n=== PERTURBATION ABLATION (S=6, ZERO-RETRAIN) ===")
        pert_grid = [(0.0, 0.0, 1.0), (0.35, 0.10, 0.8), (0.65, 0.25, 0.7), (0.90, 0.35, 0.6), (1.20, 0.50, 0.5)]
        for mname in model_names:
            grid_scores = {p: 0.0 for p in pert_grid}
            for N, R in configs:
                rk = sd.rate_key(R)
                pts = val_map[(N, rk)]
                model = trained_models[(N, rk)][mname]
                for sx, sy, k0 in pert_grid:
                    model.set_initial_perturbation(sx, sy, k0)
                    res = eval_model_on_points(model, pts, S=6, device=device)
                    grid_scores[(sx, sy, k0)] += sum(sc for _, sc, _ in res)
            print(f"  {mname:<20s}: " + " | ".join(f"({sx},{sy},{k0})->{sc:.3f}" for (sx, sy, k0), sc in grid_scores.items()))


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare candidate QAIA routes on synthetic LDPC data")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--b-val", type=int, default=200)
    parser.add_argument("--batch-648", type=int, default=64)
    parser.add_argument("--batch-1944", type=int, default=48)
    parser.add_argument("--lr", type=float, default=2.5e-2)
    parser.add_argument("--sigma-x0", type=float, default=None)
    parser.add_argument("--sigma-y0", type=float, default=None)
    parser.add_argument("--kappa0", type=float, default=None)
    parser.add_argument("--quick", action="store_true", help="Run only first config (N=648, R=1/2)")
    parser.add_argument("--ablate-pert", action="store_true", help="Run S=6 perturbation ablation")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    run_compare(args)


if __name__ == "__main__":
    main()
