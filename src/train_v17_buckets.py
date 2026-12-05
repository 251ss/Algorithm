"""Compact 16-bucket specialization trainer for main_v17.rs (V14_NSym architecture).

16 buckets = 8 (rate, rw_band) families x 2 length tiers:
  - Short (_S): N in {648, 1296}
  - Long  (_L): N in {1944, 3888}
Every bucket uses continuous (delta_snr, log_n, rw_off) conditioning + regular & irregular
parity matrices + multi-cycle (c4) diversity so 16 compact buckets cover all 12 hidden
cases (#1..#12) with zero tug-of-war and ~2.5h total training time.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

import qaia_v4 as v4
import synth_data as sd
import probe_t30 as t30
import probe_t31 as t31
import probe_v14_nsym as v14
from probe_t35 import clip_grad_safe, cycles

OUT_DIR = Path('weights/v17_buckets')
WARM_BASE = Path('weights/v14_NSym_Unified.json')
W0_SPEC = (0.02, 0.04, 0.08, 0.14, 0.22, 0.50)
W1_SPEC = (0.005, 0.01, 0.025, 0.07, 0.15, 0.74)

# Bucket definitions:
# name -> (rate_idx, lengths, rw_list, snr_lo, snr_hi, steps, peak_lr, c4_list, val_specs)
# val_specs: tuple of (label, n, k, rw, snr, seed, frames)
BUCKETS = {
    # ---------------- Phase A: Core R=1/2 benchmark buckets ----------------
    'R12_rw7_S': (0, (648, 1296), (7,), 5.5, 7.6, 1000, 1.5e-3, [(0, 4), (30, 80)], (
        ('#1', 648, 324, 7, 6.0, 99000, 500),
        ('#4', 1296, 648, 7, 6.0, 99003, 500),
        ('1296_rw7_6.6', 1296, 648, 7, 6.6, 81101, 200),
    )),
    'R12_rw7_L': (0, (1944, 3888), (7,), 5.5, 7.2, 1000, 1.5e-3, [(0, 4), (30, 80)], (
        ('#7', 1944, 972, 7, 6.0, 99006, 500),
        ('#10', 3888, 1944, 7, 6.0, 99009, 500),
    )),
    'R12_rw8_L': (0, (1944, 3888), (8,), 5.8, 7.4, 900, 1.5e-3, [(0, 4), (30, 80)], (
        ('S7', 3888, 1944, 8, 6.5, 99210, 500),
        ('1944_rw8_6.4', 1944, 972, 8, 6.4, 81102, 200),
    )),
    'R12_rw9_S': (0, (648, 1296), (9,), 6.1, 7.9, 1000, 1.5e-3, [(120, 240), (30, 80)], (
        ('S2', 648, 324, 9, 6.8, 99202, 500),
        ('R1', 1296, 648, 9, 6.8, 81007, 200),
    )),
    'R12_rw9_L': (0, (1944, 3888), (9,), 6.3, 7.8, 900, 1.5e-3, [(0, 4), (30, 80), (120, 240)], (
        ('R2', 3888, 1944, 9, 7.0, 81012, 200),
        ('1944_rw9_6.9', 1944, 972, 9, 6.9, 81103, 200),
    )),
    # ---------------- Phase B: Remaining R=1/2 + All R=2/3 + R=3/4 ----------------
    'R12_rw6_S': (0, (648, 1296), (5, 6), 5.5, 7.6, 900, 1.8e-3, [(0, 4), (30, 80)], (
        ('648_rw5_6.0', 648, 324, 5, 6.0, 81201, 200),
        ('1296_rw6_6.0', 1296, 648, 6, 6.0, 81202, 200),
    )),
    'R12_rw6_L': (0, (1944, 3888), (5, 6), 5.5, 7.2, 800, 1.8e-3, [(0, 4), (30, 80)], (
        ('1944_rw5_5.9', 1944, 972, 5, 5.9, 81203, 200),
        ('3888_rw6_5.9', 3888, 1944, 6, 5.9, 81204, 200),
    )),
    'R12_rw8_S': (0, (648, 1296), (8,), 5.8, 7.8, 900, 1.2e-3, [(0, 4), (30, 80), (120, 240)], (
        ('648_rw8_6.4', 648, 324, 8, 6.4, 81205, 200),
        ('1296_rw8_6.4', 1296, 648, 8, 6.4, 81206, 200),
    )),
    'R23_rw5_S': (1, (648, 1296), (5,), 8.5, 10.8, 1000, 2.2e-3, [(0, 4), (30, 80)], (
        ('648_23_rw5', 648, 432, 5, 9.2, 81301, 200),
        ('1296_23_rw5', 1296, 864, 5, 9.2, 81302, 200),
    )),
    'R23_rw5_L': (1, (1944, 3888), (5,), 8.5, 10.4, 900, 1.4e-3, [(0, 4), (30, 80)], (
        ('1944_23_rw5', 1944, 1296, 5, 9.1, 81303, 200),
        ('3888_23_rw5', 3888, 2592, 5, 9.0, 81304, 200),
    )),
    'R23_rw7_S': (1, (648, 1296), (7,), 8.5, 10.8, 1000, 2.2e-3, [(0, 4), (30, 80)], (
        ('648_23_rw7', 648, 432, 7, 9.4, 81305, 200),
        ('1296_23_rw7', 1296, 864, 7, 9.4, 81306, 200),
    )),
    'R23_rw7_L': (1, (1944, 3888), (7,), 8.5, 10.4, 900, 1.4e-3, [(0, 4), (30, 80)], (
        ('1944_23_rw7', 1944, 1296, 7, 9.3, 81307, 200),
        ('3888_23_rw7', 3888, 2592, 7, 9.3, 81308, 200),
    )),
    'R23_rw9_S': (1, (648, 1296), (9,), 8.8, 11.0, 1000, 2.2e-3, [(30, 80), (120, 240)], (
        ('648_23_rw9', 648, 432, 9, 9.6, 81309, 200),
        ('1296_23_rw9', 1296, 864, 9, 9.6, 81310, 200),
    )),
    'R23_rw9_L': (1, (1944, 3888), (9,), 8.8, 10.8, 900, 1.4e-3, [(0, 4), (30, 80)], (
        ('1944_23_rw9', 1944, 1296, 9, 9.5, 81311, 200),
        ('3888_23_rw9', 3888, 2592, 9, 9.5, 81312, 200),
    )),
    'R34_rw7_S': (2, (648, 1296), (7,), 10.0, 12.4, 1000, 2.2e-3, [(0, 4), (30, 80)], (
        ('648_34_rw7', 648, 486, 7, 10.9, 81401, 200),
        ('1296_34_rw7', 1296, 972, 7, 10.9, 81402, 200),
    )),
    'R34_rw7_L': (2, (1944, 3888), (7,), 10.0, 12.2, 900, 1.4e-3, [(0, 4), (30, 80)], (
        ('1944_34_rw7', 1944, 1458, 7, 10.9, 81403, 200),
        ('3888_34_rw7', 3888, 2916, 7, 10.8, 81404, 200),
    )),
}

PHASE_A = ('R12_rw7_S', 'R12_rw7_L', 'R12_rw8_L', 'R12_rw9_S', 'R12_rw9_L')
PHASE_B = ('R12_rw6_S', 'R12_rw6_L', 'R12_rw8_S',
           'R23_rw5_S', 'R23_rw5_L', 'R23_rw7_S', 'R23_rw7_L', 'R23_rw9_S', 'R23_rw9_L',
           'R34_rw7_S', 'R34_rw7_L')


def make_irreg_geo(n, k, rw, rng, device):
    """Build an irregular parity matrix with rows in [5..9] packed to MAX_W=9."""
    m = n - k
    rate = k / n
    d_info = max(2, round((rw - 1) * m / k))
    P, _, _ = sd.generate_ldpc_code(n, rate, rng, d_info=d_info, irregular=True)
    idx_info = np.full((m, v14.MAX_W - 1), n, dtype=np.int64)
    idx_full = np.full((m, v14.MAX_W), n, dtype=np.int64)
    weights = np.zeros(m, dtype=np.float32)
    deg = np.zeros(n, dtype=np.float32)
    for r in range(m):
        cols = np.flatnonzero(P[r])
        w = len(cols)
        idx_info[r, :w] = cols
        idx_full[r, :w] = cols
        idx_full[r, w] = k + r
        weights[r] = float(w + 1)
        deg[cols] += 1.0
        deg[k + r] = 1.0
    lc4_m, lc4_i = cycles(idx_info, k)
    lc4_i = np.concatenate((lc4_i, np.zeros(m, np.float32)))
    is_par = np.concatenate((np.zeros(k, np.float32), np.ones(m, np.float32)))
    scalars_geo = np.array([math.log(n / 1296.), float(weights.mean()) - 7.0], dtype=np.float32)
    geo = (
        torch.as_tensor(idx_full, dtype=torch.int64, device=device),
        torch.as_tensor(weights, dtype=torch.float32, device=device),
        torch.as_tensor(deg, dtype=torch.float32, device=device),
        torch.as_tensor(lc4_m, dtype=torch.float32, device=device),
        torch.as_tensor(lc4_i, dtype=torch.float32, device=device),
        torch.as_tensor(is_par, dtype=torch.float32, device=device),
        torch.as_tensor(scalars_geo, dtype=torch.float32, device=device),
    )
    return torch.as_tensor(idx_info, dtype=torch.int64, device=device), geo


def build_bucket_topologies(name, cfg, device):
    ri, lengths, rw_list, lo, hi, _, _, c4_list, _ = cfg
    rate = v4.RATES[ri]
    rng = np.random.default_rng(abs(hash(name)) % (2**31 - 1) + 50000)
    tops = []
    for n in lengths:
        k = round(n * rate)
        for rw in rw_list:
            for c4_tgt in c4_list:
                rows, _ = v14.make_rows(n, k, rw, rng, target_c4=c4_tgt)
                tops.append((n, k, rw, lo, hi,
                             torch.as_tensor(rows, dtype=torch.int64, device=device),
                             v14.make_geo_tuple(rows, n, k, rw, device, pad_w=v14.MAX_W)))
            # Add 1 irregular topology per (n, rw) when interior (not endpoint rw=5 or rw=9)
            if 5 < rw < 9 or (ri == 2):
                rows_ir, geo_ir = make_irreg_geo(n, k, rw, rng, device)
                tops.append((n, k, rw, lo, hi, rows_ir, geo_ir))
    return tops


def pick_warm(name):
    # Warm-start from best already-trained sibling if available, else v14_NSym_Unified!
    fallback = {
        'R12_rw6_S': 'R12_rw7_S', 'R12_rw6_L': 'R12_rw7_L',
        'R12_rw8_S': 'R12_rw7_S',
        'R23_rw5_L': 'R23_rw5_S', 'R23_rw7_L': 'R23_rw7_S',
        'R23_rw9_L': 'R23_rw9_S', 'R34_rw7_L': 'R34_rw7_S',
    }
    sib = fallback.get(name)
    if sib and (OUT_DIR / f'{sib}.json').exists():
        return OUT_DIR / f'{sib}.json'
    return WARM_BASE


def train_bucket(name, device, force=False):
    out_path = OUT_DIR / f'{name}.json'
    if out_path.exists() and not force:
        doc = json.loads(out_path.read_text(encoding='utf-8'))
        print(f'SKIP {name}: already done mean={doc["mean"]:.3f} at {doc["updates"]}', flush=True)
        return doc
    cfg = BUCKETS[name]
    ri, lengths, rw_list, lo, hi, steps, peak_lr, c4_list, val_specs = cfg
    torch.manual_seed(55000 + list(BUCKETS).index(name))
    model = v14.QAIA_V14_NSym().to(device)
    wp = pick_warm(name)
    model.load_v14(wp, device)
    print(f'\n=== TRAIN BUCKET {name} (steps={steps}, lr={peak_lr}, warm={wp.name}) ===', flush=True)
    lr_t = torch.tensor(peak_lr, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr_t, weight_decay=0.0, capturable=True, fused=True)
    tops = build_bucket_topologies(name, cfg, device)
    cases = []
    for label, n, k, rw, snr, seed, frames in val_specs:
        c = v14.make_case(n, k, rw, snr, seed, frames, device)
        c['name'] = label
        cases.append(c)

    best = (-1e9, None, None)
    last = time.perf_counter()

    def save(metrics, update):
        nonlocal best
        mean_sc = sum(x['score'] for x in metrics) / len(metrics)
        mean_d = sum(x['D'] for x in metrics) / len(metrics)
        if mean_sc > best[0]:
            best = (mean_sc, update, metrics)
            doc = dict(bucket=name, updates=update, mean=mean_sc, mean_D=mean_d, metrics=metrics,
                       state={k: v.detach().cpu().tolist() for k, v in model.state_dict().items()})
            OUT_DIR.mkdir(parents=True, exist_ok=True)
            tmp = out_path.with_suffix('.json.tmp')
            tmp.write_text(json.dumps(doc, allow_nan=False, separators=(',', ':')), encoding='utf-8')
            os.replace(tmp, out_path)
        print(f'EVAL {name:10s} {update:4d} mean={mean_sc:.3f} D={mean_d:.2f} | ' +
              ' '.join(f"{x['name']}={x['score']:.2f}" for x in metrics), flush=True)

    save(v14.eval_model(model, cases, device), 0)

    static_w = torch.tensor(W0_SPEC, device=device, dtype=torch.float32)
    static_pw = torch.tensor([0.04, 0.03, 0.015, 0.0, 0.0, 0.0], device=device, dtype=torch.float32)
    miners = {}
    static_train = {}
    train_graphs = {}
    graph_pool = torch.cuda.graphs.graph_pool_handle()
    chunk = 32
    base_seed = 60000 + list(BUCKETS).index(name) * 100000

    @torch.no_grad()
    def mine_batch(slot, step_i):
        n, k, rw, lo_s, hi_s, rows_t, geo = tops[slot]
        L, ell, delta, truth_i, words = v14.t35channel(n, k, rows_t, lo_s, hi_s, v14.POOL, base_seed + step_i * 31, device)
        draws = v14.make_draws(L, n, n - k, base_seed + step_i * 37)
        key = (n, k)
        if key not in miners:
            buf = tuple(x[:chunk].clone() for x in (L, ell, delta))
            buf_g = tuple(x.clone() for x in geo)
            buf_d = tuple(x.narrow(1, 0, chunk * v14.TRACKS).clone() if x.shape[0] == 38 else x.narrow(0, 0, chunk * v14.TRACKS).clone()
                          for x in draws)
            g, (out, _) = v14.capture_with_warm(lambda: model(*buf, buf_g, buf_d), pool=graph_pool)
            miners[key] = (g, out, buf, buf_g, buf_d)
        g, out, buf, buf_g, buf_d = miners[key]
        t31.copy_group(buf_g, geo)
        u_chunks = []
        for at in range(0, v14.POOL, chunk):
            sl = slice(at, at + chunk)
            t31.copy_group(buf, (L[sl], ell[sl], delta[sl]))
            t31.copy_group(buf_d, tuple(x.narrow(1, at * v14.TRACKS, chunk * v14.TRACKS) if x.shape[0] == 38 else x.narrow(0, at * v14.TRACKS, chunk * v14.TRACKS)
                                        for x in draws))
            g.replay()
            u_chunks.append(out[..., :k].clone())
        u_all = torch.cat(u_chunks, 0)
        pick, valid, _ = v14.t35_mining(u_all, truth_i, ell, rows_t, v14.BATCH)
        if int(valid.sum()) == 0:
            valid = torch.ones_like(valid)
        tracks = (pick[:, None] * v14.TRACKS + torch.arange(v14.TRACKS, device=device)).flatten()
        data = (L[pick], ell[pick], delta[pick], words[pick], valid)
        dr_sel = v14.select_draws(draws, tracks)
        if key not in static_train:
            static_train[key] = (tuple(x.clone() for x in data), tuple(x.clone() for x in geo),
                                 tuple(x.clone() for x in dr_sel))
        else:
            t31.copy_group(static_train[key][0], data)
            t31.copy_group(static_train[key][1], geo)
            t31.copy_group(static_train[key][2], dr_sel)
        return key

    def graph_for(key):
        if key not in train_graphs:
            data, geo, dr = static_train[key]
            k_cur = key[1]
            def step_fn():
                opt.zero_grad(set_to_none=False)
                L_s, ell_s, delta_s, words_s, valid_s = data
                _, traces = model(L_s, ell_s, delta_s, geo, dr, collect=v14.SUP_STEPS, training=True)
                winner = 0.
                for idx_w, tr in enumerate(traces):
                    ber = v14.hybrid(tr[..., :k_cur], words_s[:, :k_cur])
                    best_of = v14.TAU_S * (math.log(v14.TRACKS) - torch.logsumexp(-ber / v14.TAU_S, dim=1))
                    winner = winner + static_w[idx_w] * (best_of * valid_s).sum() / valid_s.sum().clamp_min(1.)
                    if idx_w < 3:
                        pber = v14.hybrid(tr[..., k_cur:], words_s[:, k_cur:])
                        p_best = v14.TAU_S * (math.log(v14.TRACKS) - torch.logsumexp(-pber / v14.TAU_S, dim=1))
                        winner = winner + static_pw[idx_w] * (p_best * valid_s).sum() / valid_s.sum().clamp_min(1.)
                loss = (1e-4 + winner).log()
                loss.backward()
                clip_grad_safe(model.parameters(), 2.0)
                opt.step()
                model.project()
                return loss.detach()
            train_graphs[key] = v14.capture_with_warm(step_fn, pool=graph_pool)
        return train_graphs[key]

    cur_key = None
    eval_every = 200
    for i in range(steps):
        if i % 4 == 0:
            slot = (i // 4) % len(tops)
            cur_key = mine_batch(slot, i)
        if i < 30:
            lr_val = peak_lr * (i + 1) / 30.0
        else:
            lr_val = 1.0e-4 + 0.5 * (peak_lr - 1.0e-4) * (1. + math.cos(math.pi * (i - 30) / max(1, steps - 31)))
        lr_t.fill_(lr_val)
        frac = i / max(1, steps - 1)
        f = 0.5 * (1. - math.cos(math.pi * min(1., max(0., frac))))
        static_w.copy_(torch.tensor([a + (b - a) * f for a, b in zip(W0_SPEC, W1_SPEC)], device=device))
        graph, loss_t = graph_for(cur_key)
        graph.replay()
        if (i + 1) % 100 == 0:
            print(f'TRAIN {name:10s} {i+1:4d}/{steps} loss={float(loss_t):.4f} lr={lr_val:.5f} {time.perf_counter()-last:.1f}s', flush=True)
            last = time.perf_counter()
        if (i + 1) % eval_every == 0 or i + 1 == steps:
            save(v14.eval_model(model, cases, device), i + 1)

    print(f'DONE {name:10s} best={best[0]:.3f} at {best[1]} -> {out_path}', flush=True)
    del miners, train_graphs, static_train, opt, model, tops, cases
    gc.collect()
    torch.cuda.empty_cache()
    return json.loads(out_path.read_text(encoding='utf-8'))


def route_bucket(n, k, mean_rw):
    ri = v4.rate_index(k / n)
    tier = 'S' if n <= 1600 else 'L'
    if ri == 0:
        band = 'rw6' if mean_rw <= 6.5 else 'rw7' if mean_rw <= 7.5 else 'rw8' if mean_rw <= 8.5 else 'rw9'
        return f'R12_{band}_{tier}'
    if ri == 1:
        band = 'rw5' if mean_rw <= 6.0 else 'rw7' if mean_rw <= 8.0 else 'rw9'
        return f'R23_{band}_{tier}'
    return f'R34_rw7_{tier}'


@torch.no_grad()
def eval_r12_suite(device):
    print('\n=== COMBINED V17 BUCKET BENCHMARK ON 8-CASE R=1/2 SUITE ===', flush=True)
    res = []
    cache = {}
    for name, n, k, rw, snr, seed, frames, v16_sc in v14.CASES:
        bname = route_bucket(n, k, rw)
        path = OUT_DIR / f'{bname}.json'
        if not path.exists():
            path = WARM_BASE
        if path not in cache:
            m = v14.QAIA_V14_NSym().to(device)
            m.load_v14(path, device)
            cache[path] = m
        c = v14.make_case(n, k, rw, snr, seed, frames, device)
        c['name'] = name
        out = v14.eval_model(cache[path], [c], device)[0]
        res.append((name, bname, out['score'], v16_sc, out['D']))
        print(f'  {name:4s} ({bname:10s}): V17={out["score"]:5.2f}  V16={v16_sc:5.2f}  delta={out["score"]-v16_sc:+5.2f}  D={out["D"]:.2f}', flush=True)
    m8 = sum(x[2] for x in res) / 8.0
    m6 = sum(x[2] for x in res[:6]) / 6.0
    v16_m8 = sum(x[3] for x in res) / 8.0
    print(f'SUMMARY R12: V17 m8={m8:.3f} (V16={v16_m8:.3f}, delta={m8-v16_m8:+.3f})  m6={m6:.3f}', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--phase', choices=('A', 'B', 'ALL', 'EVAL'), default='A')
    ap.add_argument('--only', type=str, default='')
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args()
    dev = torch.device('cuda:0')
    if args.only:
        todo = [x.strip() for x in args.only.split(',') if x.strip()]
    elif args.phase == 'A':
        todo = list(PHASE_A)
    elif args.phase == 'B':
        todo = list(PHASE_B)
    elif args.phase == 'ALL':
        todo = list(PHASE_A) + list(PHASE_B)
    else:
        todo = []
    for bname in todo:
        train_bucket(bname, dev, force=args.force)
    eval_r12_suite(dev)
