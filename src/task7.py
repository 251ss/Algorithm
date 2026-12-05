"""Task 8: warm-start v5 on synth_data only, with S=6 equation (8) selection."""
from __future__ import annotations

import json
import math
import pathlib
import time

import numpy as np
import torch

import qaia_infer as qi
import qaia_models as qm
import synth_data as sd
from task6 import DESIGN, LEGACY_KEYS, SNRS, draw, encode_h_llr, legacy_band
from train_full import clip_grad_norm_graph_safe, make_static_graph, score, update_static_graph

ROOT = pathlib.Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / 'weights'
TRAIN_SEED, SELECT_SEED, HOLDOUT_SEED, ALIGN_SEED = 820263000, 820261128, 720261129, 720261130
BATCH = {648: 20, 1296: 14, 1944: 10, 3888: 6}
B_PANEL, S, WALL_BUDGET = 150, 6, 895.0
VAL_INTERVAL = 225


def load_v4():
    doc = qi.loads_params((WEIGHTS / 'params_v4.json').read_text(encoding='utf-8'))
    assert tuple(doc.get(x) for x in qi.SCHEMA_FIELDS) == (4, *qi.SCHEMA[1:])
    # Zero confidence/correction and look-ahead gains represent the frozen v4 exactly.
    zeros = np.zeros((50, 2), dtype=np.float32)
    return {(c['N'], c['K'], c['band']): qi.normalize_config(
        {'params': dict(c['params'], theta_q=zeros, eta_nag=zeros, kappa_q=0.6)}) for c in doc['configs']}


@torch.no_grad()
def warm_v4(p, device):
    model = qm.DULQALogBarrier().to(device)
    for name in ('dt', 'alpha', 'xi', 'lambda0', 'beta', 'kappa_q'):
        v = torch.as_tensor(p[name], device=device)
        getattr(model, name + '_raw').copy_(v + torch.log(-torch.expm1(-v)))
    for name, scale in (('mu', 1.), ('rho', 1.), ('tau', .99), ('kappa_gate', .95)):
        v = torch.as_tensor(p[name], device=device)
        getattr(model, name + '_raw').copy_(torch.logit(v / scale))
    model.kappa_opp_raw.copy_(model.kappa_gate_raw)
    for name in ('nu', 'gamma', 'eta', 'Gamma', 'c0', *qm.ADAPTIVE_FIELDS, 'snr_c0', 'omega', 'theta_q', 'eta_nag'):
        getattr(model, name).copy_(torch.as_tensor(p[name], device=device))
    model.set_initial_perturbation(*(float(p[x]) for x in ('sigma_x0', 'sigma_y0', 'kappa0')))
    return model


def panel(key, seed):
    n, k, band = key
    rate = k / n
    cfg_index = LEGACY_KEYS.index(key)
    for i, (degree, irregular, delta, lane) in enumerate(DESIGN[rate, band]):
        rng = np.random.default_rng(np.random.SeedSequence([seed, cfg_index, i]))
        snr = float(np.float32(SNRS[rate][lane]))
        data = sd.sample_batch(n, rate, B_PANEL, snr, rng, d_info=degree,
                               irregular=irregular, row_mean_delta=delta)
        mean_rw = np.count_nonzero(data['H']) / (n-k)
        assert legacy_band(rate, mean_rw) == band
        yield data


def joint_loss(trajectory, signs, k, weights):
    # The flattened model order is (word, state); weights apply to steps 26..50.
    margin = trajectory.reshape(len(weights), signs.shape[0], S, -1) * signs[None, :, None]
    soft = torch.sigmoid(-12.0 * margin)
    by_step = soft[..., :k].mean(dim=-1) + 0.1 * soft[..., k:].mean(dim=-1)
    ell = (weights[:, None, None] * by_step).sum(dim=0)
    detached = ell.detach()
    tau_sm = (0.30 * detached.mean(dim=1, keepdim=True)).clamp_min(1e-6)
    w_sm = torch.softmax(-detached / tau_sm, dim=1)
    ell_best = (w_sm * ell).sum(dim=1)
    bce_mean = torch.nn.functional.softplus(-4.0 * margin).mean()
    return 0.80 * torch.log(1e-7 + ell_best.mean()) + 0.20 * torch.log(1e-7 + ell.mean()) + 0.15 * bce_mean


def fit_bucket(key, v4, index, device, bucket_budget):
    started = time.perf_counter()
    n, k, band = key
    rate = k / n
    rng = np.random.default_rng(TRAIN_SEED + index)
    model = warm_v4(v4, device)
    size = BATCH[n]
    candidates = []
    points = [(torch.from_numpy(p['llr']).to(device), torch.from_numpy(p['codewords'][:, :k].copy()).to(device),
               qm.SparseParityGraph.from_row_adj(p['h_row_adj'], n, device), p['snr']) for p in panel(key, SELECT_SEED)]
    best, best_params = None, None

    def validate(step, params):
        nonlocal best, best_params
        errors = []
        torch.use_deterministic_algorithms(True)
        try:
            for llr, truth, graph, snr in points:
                decoded = qi.decode(llr, graph, params, S=S, snr=snr)
                errors.append(int(torch.count_nonzero(decoded[:, :k] != truth).item()))
        finally:
            torch.use_deterministic_algorithms(False)
        row = {'step': step, 'score': sum(score(e / (B_PANEL*k)) for e in errors), 'errors': sum(errors)}
        candidates.append(row)
        if best is None or row['score'] > best['score']:
            best, best_params = row, params

    validate(0, v4)
    val_seconds = time.perf_counter() - started
    deadline = started + bucket_budget
    reserve = val_seconds * 1.15 + 0.25
    target = 1050 if rate == 0.75 or band == 'low' else 900
    lr = torch.tensor(0.0015, device=device)
    lr_omega = lr * 3
    optimizer = torch.optim.AdamW([
        {'params': [p for p in model.parameters() if p is not model.omega]},
        {'params': [model.omega], 'lr': lr_omega},
    ], lr=lr, capturable=True, fused=True, weight_decay=1e-4)
    weights = torch.linspace(0.2, 1.0, 25, device=device)
    weights[-1] += 1.0
    weights /= weights.sum()
    static_llr = torch.empty((size, n), device=device)
    static_sign = torch.empty_like(static_llr)
    static_snr = torch.empty((), device=device)
    static_eps = torch.empty((size, S - 1, n), device=device)
    static_eta = torch.empty_like(static_eps)
    ref = qm.snr_reference(rate)
    dmax = ({0.5: 7, 2/3: 6}[rate] if band == 'low' else 9)
    graph = None

    def copy_sample():
        nonlocal graph
        degree, irregular, delta, snr = draw(rate, band, rng)
        batch = sd.sample_batch(n, rate, size, snr, rng, d_info=degree,
                                irregular=irregular, row_mean_delta=delta)
        rows = batch['h_row_adj']
        if graph is None:
            graph = make_static_graph(n, rows, device, dmax=dmax)
        else:
            update_static_graph(graph, rows)
        static_llr.copy_(torch.from_numpy(batch['llr']))
        static_sign.copy_(torch.from_numpy(1.0 - 2.0 * batch['codewords'].astype(np.float32)))
        static_snr.fill_(qm.snr_offset(snr, ref))
        # Refresh before each real update, outside CUDA graph capture.
        static_eps.uniform_(-1.0, 1.0)
        static_eta.uniform_(-1.0, 1.0)

    def update():
        optimizer.zero_grad(set_to_none=False)
        trajectory, _ = model(static_llr, graph, S=S, return_traj=True, delta_snr=static_snr,
                              noise=(static_eps, static_eta))
        loss = joint_loss(trajectory, static_sign, k, weights)
        loss.backward()
        clip_grad_norm_graph_safe(model.parameters())
        optimizer.step()
        with torch.no_grad():
            model.omega.clamp_(0.0, 0.98)
            model.theta_q.clamp_(-0.5, 0.90)
            model.eta_nag.clamp_(0.0, 1.0)
            model.nu.clamp_(0.0, 0.999)
        return loss.detach()

    for _ in range(3):
        copy_sample()
        update()
    cuda_graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cuda_graph):
        live_loss = update()
    calibration = time.perf_counter()
    planned = target
    for step in range(4, target+1):
        copy_sample()
        progress = min(1., (step-1) / max(1, planned-1))
        rate_now = 0.00015 + 0.000675 * (1 + math.cos(math.pi * progress))
        lr.fill_(rate_now)
        lr_omega.fill_(3 * rate_now)
        cuda_graph.replay()
        if step == 24:
            torch.cuda.synchronize()
            seconds_per_update = (time.perf_counter() - calibration) / 21
            available = deadline - time.perf_counter()
            planned = min(target, max(48, step + int((available - reserve) /
                                                   (seconds_per_update + reserve / VAL_INTERVAL))))
            print(f'  budget={bucket_budget:.1f}s projected={planned}/{target} @ {seconds_per_update*1000:.1f}ms/update', flush=True)
        done = step >= planned or (step >= 48 and step % 8 == 0 and time.perf_counter() >= deadline-reserve)
        if step % VAL_INTERVAL == 0 or done:
            before = time.perf_counter()
            validate(step, qi.params_from_model(model))
            reserve = (time.perf_counter() - before) * 1.15 + 0.25
        if done:
            break
    final_loss = float(live_loss.item())
    assert math.isfinite(final_loss)
    return {'N': n, 'K': k, 'R': rate, 'band': band, 'params': best_params}, {
        'N': n, 'K': k, 'band': band, 'batch': size, 'updates': step, 'target': target,
        'seconds': time.perf_counter() - started, 'selected': best['step'], 'candidates': candidates,
        'final_loss': final_loss,
    }


def train():
    device = torch.device('cuda')
    torch.set_num_threads(4)
    torch.manual_seed(TRAIN_SEED)
    print(f'GPU={torch.cuda.get_device_name()} torch={torch.__version__}', flush=True)
    v4 = load_v4()
    configs, results = [], []
    started = time.perf_counter()
    for i, key in enumerate(qi.CONFIG_KEYS):
        budget = (started + WALL_BUDGET - time.perf_counter()) / (len(qi.CONFIG_KEYS) - i)
        print(f'[{i+1}/28] {key}', flush=True)
        config, row = fit_bucket(key, v4[key], i, device, budget)
        print(f"  updates={row['updates']} selected={row['selected']} seconds={row['seconds']:.2f} scores="
              f"{[(c['step'], round(c['score'], 5)) for c in row['candidates']]}", flush=True)
        configs.append(config)
        results.append(row)
    doc = dict(zip(qi.SCHEMA_FIELDS, qi.SCHEMA), selection='equation_1_energy', configs=configs)
    (WEIGHTS / 'params.json').write_text(qi.dumps_compact(doc), encoding='utf-8')
    receipt = {'train_seed': TRAIN_SEED, 'selection_seed': SELECT_SEED, 'selection_B': B_PANEL,
               'seconds': time.perf_counter()-started, 'gpu': torch.cuda.get_device_name(), 'configs': results}
    (WEIGHTS / 'task8_training.json').write_text(json.dumps(receipt, indent=2), encoding='utf-8')
    print(f"TRAIN complete: {receipt['seconds']:.2f}s", flush=True)


if __name__ == '__main__':
    train()
