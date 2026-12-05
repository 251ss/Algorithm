"""Task 23 driver: error decomposition, gradient attribution and the pilot arms against v12.

Stage 1 decomposes the v12 errors on a fixed synthetic pilot panel (no training) from the
last 20 node states of every trajectory: terminal vs best-history readout, oracle selection,
the exact-ML ceiling and the error classes. Stage 2 measures which frame classes carry the
parameter gradient, then trains the pilot buckets from the v12 weights with the
repairable-failure weighted loss and scores them at the v12 initialisation. No arm cleared the
pilot gate, so there is no v13 transfer or acceptance; the kernel modules tried and rejected
in this task (history readout, SNR slopes, BoxPlus residual) are not in src/tap_lqa* any more.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch
import torch.nn.functional as F

import qaia_infer as qi
import tap_lqa as tl
import task21 as t21
import task22 as t22
from task10 import LowFour
from task13 import PanelKernel
from train_full import score

ROOT, WEIGHTS = tl.ROOT, tl.WEIGHTS
V12_ROWS = WEIGHTS / 'task22_progress.json'
DECOMPOSITION = WEIGHTS / 'task23_decomposition.json'
PILOT_RESULT = WEIGHTS / 'task23_pilot.json'
GRADIENT_MIX = WEIGHTS / 'task23_gradient_mix.json'
REPORT = WEIGHTS / 'TASK23_REPORT.md'
SELECT_SEED = t21.SELECT_SEED
PILOT_SEED = 21261132   # pilot panel: disjoint from training (…129), selection (…130) and unseen (…131)
DEVICE = torch.device('cuda')
HISTORY, STATES = tl.HISTORY, tl.STATES

# Fixed pilot panel: geometry and SNR points (dB). The last group is a zero-shot point: the
# N=1296 weights of the same band run at N=1944, while v12 is scored with its own N=1944 bucket.
PILOT_POINTS = (
    ((1296, 648, 'rw8'), (7.00, 7.75, 8.00)),
    ((1296, 648, 'rw9'), (7.00, 7.75, 8.00)),
    ((1296, 648, 'rw9'), (5.75, 6.50)),
    ((1296, 972, 'rw7'), (11.50, 12.50)),
    ((1944, 972, 'rw8'), (7.75,)),
)
PILOT_BUCKETS = ((1296, 648, 'rw8', 'high'), (1296, 648, 'rw9', 'high'), (1296, 648, 'rw9', 'low'),
                 (1296, 972, 'rw7', 'high'))


def key_text(key):
    return str(tuple(key))


def opposite(key):
    return (*key[:3], 'high' if key[3] == 'low' else 'low')


def load_json(path, default):
    return qi.loads_params(path.read_text(encoding='utf-8')) if path.exists() else default


def v12_selection():
    """The frozen v12 selection rows: params (init included), searched initialisation, paired-band
    count, bracket spread and selection-panel score."""
    rows = t22.load_progress(V12_ROWS)['rows']
    return {tuple(r['key']): dict(params=r['params'], mode=r['mode'], spread=r['spread'], init=dict(r['init']),
                                  score=r['score']) for r in rows.values()}


def bank_of(selection, key):
    """(params, paired schedule, mode, spread) of one selected bucket."""
    row = selection[key]
    return row['params'], (selection[opposite(key)]['params'] if row['mode'] else None), row['mode'], row['spread']


def pilot_cases(builder, seed=PILOT_SEED, b=500):
    """The fixed pilot panel; each point carries the bucket it routes to and, for zero-shot
    points, the N=1296 source bucket whose weights run there."""
    panel = []
    for index, (geom, snrs) in enumerate(PILOT_POINTS):
        for j, snr in enumerate(snrs):
            data = t21.synthetic_case(geom, snr, seed + 10 * index + j, builder, False, b)
            route = qi.choose_config(geom[0], geom[1], float(data[1].mean()), data[4])
            # Zero-shot: a code length other than 1296 runs the N=1296 weights of the same band.
            zero_shot = geom[0] != 1296
            panel.append(dict(geom=geom, snr=data[4], route=route, data=data, zero_shot=zero_shot,
                              source=(1296, round(1296 * geom[1] / geom[0]), route[2], route[3]) if zero_shot else route))
    return panel


def context(directory):
    """Synthetic builder, the Rust kernel panel and the frozen v10 panel."""
    builder = LowFour(directory)
    (Path(directory) / 'tap').mkdir()
    (Path(directory) / 'v10').mkdir()
    return builder, t21.TapPanel(Path(directory) / 'tap'), PanelKernel(Path(directory) / 'v10')


# ------------------------------------------------------------------ stage 1: error decomposition
def pair_metric(words, ell):
    """Sum of the pair log-likelihoods of complete words (..., N); ell is (B, N/2, 4)."""
    index = 2 * words[..., 0::2].long() + words[..., 1::2].long()
    return ell.expand(*words.shape[:-1], -1, -1).gather(-1, index.unsqueeze(-1)).squeeze(-1).sum(-1)


def candidates(states, truth, case, ell):
    """Re-encoded words of every (trajectory, step) state.

    states (S, B, T, K) -> errors (S, T, B) information-bit errors against the truth,
    metric (S, T, B) exact 16-QAM pair log-likelihood, words (S, T, B, N) and the truth
    metric (B,). Synthetic H=[P|I] keeps information in columns 0..K-1 and the parity of
    row r in column K+r."""
    idx, _, _, _, _, llr, _ = case
    k, m, n = truth.shape[1], idx.shape[0], llr.shape[1]
    pcol = torch.as_tensor(np.sort(np.where(idx < k, idx, k), axis=1))
    pcol = pcol[:, :int((pcol < k).sum(1).max())]
    u = torch.from_numpy(states).permute(0, 2, 1, 3).reshape(STATES * HISTORY, -1, k)
    bits = u < 0.
    padded = torch.cat((bits, torch.zeros((*bits.shape[:-1], 1), dtype=torch.bool)), -1)
    words = torch.cat((bits, (padded[..., pcol].sum(-1) & 1).bool()), -1)
    metric = pair_metric(words, ell).reshape(STATES, HISTORY, -1)
    errors = (bits != torch.as_tensor(truth.astype(bool))[None]).sum(-1).reshape(STATES, HISTORY, -1)
    truth_word = words.new_zeros((truth.shape[0], n))
    truth_bits = torch.as_tensor(truth.astype(bool))
    truth_word[:, :k] = truth_bits
    truth_word[:, k:] = (torch.cat((truth_bits, torch.zeros((truth.shape[0], 1), dtype=torch.bool)), -1)[:, pcol].sum(-1) & 1).bool()
    return errors, metric, words.reshape(STATES, HISTORY, -1, n), pair_metric(truth_word, ell)


def distinct(words):
    """Mean number of distinct words among the S candidates of every frame; words (S, B, N)."""
    same = (words[:, None] == words[None]).all(-1)            # (S, S, B)
    duplicates = same.permute(2, 0, 1).triu(1).any(1)         # (B, S): a later copy of an earlier word
    return float((words.shape[0] - duplicates.sum(-1)).float().mean())


def breakdown(errors, metric, truth_metric, words):
    """The six diagnostics for one point from candidate errors/metrics (S, T, B) and words (S, T, B, N)."""
    S, T, B = errors.shape
    frames = torch.arange(B)
    # 1. Terminal readout (v12): last step of each trajectory, largest metric wins, lowest lane on ties.
    m_end, e_end = metric[:, -1], errors[:, -1]
    w_end = m_end.argmax(0)
    err_end, m_end_sel = e_end[w_end, frames], m_end[w_end, frames]
    # 2. Oracle over the six terminals.
    e_oracle_end = e_end.min(0).values
    # 3. Best history state of each trajectory by metric, then one winner among the six.
    t_best = metric.argmax(1)                                 # (S, B), earliest maximum
    e_best = errors.gather(1, t_best.unsqueeze(1)).squeeze(1)
    m_best = metric.gather(1, t_best.unsqueeze(1)).squeeze(1)
    w_hist = m_best.argmax(0)
    err_hist, m_hist_sel = e_best[w_hist, frames], m_best[w_hist, frames]
    # 4. Oracle over all S*T history candidates.
    e_oracle_hist = errors.reshape(S * T, B).min(0).values
    # 5. Error classes: the truth never appeared among the candidates; it appeared but the
    #    metric did not select it; and (among the never-appeared frames) whether the selected
    #    word scores at least the truth (ML noise) or less (a repairable search failure).
    def classes(err, m_sel, appeared):
        wrong = err > 0
        never = wrong & ~appeared
        repairable, noise = never & (m_sel < truth_metric), never & (m_sel >= truth_metric)
        return dict(wrong=int(wrong.sum()), bits=int(err[wrong].sum()),
                    appeared_not_selected=int((wrong & appeared).sum()), bits_appeared=int(err[wrong & appeared].sum()),
                    never=int(never.sum()), never_ml_noise=int(noise.sum()), bits_ml_noise=int(err[noise].sum()),
                    never_repairable=int(repairable.sum()), bits_repairable=int(err[repairable].sum()),
                    frames_with_truth=int(appeared.sum()))
    end, hist = classes(err_end, m_end_sel, e_oracle_end == 0), classes(err_hist, m_hist_sel, e_oracle_hist == 0)
    # 6. Diversity: distinct words among the six terminals / six incumbents.
    incumbents = words.gather(1, t_best[:, None, :, None].expand(-1, 1, -1, words.shape[-1])).squeeze(1)
    return dict(errors_end=int(err_end.sum()), errors_oracle_end=int(e_oracle_end.sum()),
                errors_history=int(err_hist.sum()), errors_oracle_history=int(e_oracle_hist.sum()),
                classes_end=end, classes_history=hist,
                # Bits that an exact-ML readout could still recover: the repairable failures.
                ceiling_end=int(err_end.sum() - end['bits_repairable']),
                winner_end=[int(x) for x in torch.bincount(w_end, minlength=S)],
                winner_history=[int(x) for x in torch.bincount(w_hist, minlength=S)],
                best_step=[int(x) for x in torch.bincount(t_best.reshape(-1), minlength=T)],
                distinct_end=distinct(words[:, -1]), distinct_history=distinct(incumbents))


def decompose(directory):
    """v12 on the fixed pilot panel: terminal readout, best-history readout, oracles, ML ceiling
    and error classes, all from the dumped node states."""
    builder, tap, _ = context(directory)
    selection = v12_selection()
    rows = []
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=3) as executor:
        for i, point in enumerate(pilot_cases(builder)):
            data, route, source = point['data'], point['route'], point['source']
            params, paired, mode, spread = bank_of(selection, source)
            states, out, winners = tap.trace(data, params, paired, mode, spread)
            k, b = data[6].shape[1], data[6].shape[0]
            ell = tl.channel_terms(torch.from_numpy(np.ascontiguousarray(data[5], np.float32)), data[4])
            errors, metric, words, truth_metric = candidates(states, data[6], data, ell)
            row = breakdown(errors, metric, truth_metric, words)
            # v12 baseline on the same frames is the routed bucket (v12's own N=1944 bucket for the
            # zero-shot point); the source weights' terminal readout is scored alongside it.
            baseline = bank_of(selection, route)
            base_score = tap.evaluate([data], baseline[0], baseline[1], baseline[2], baseline[3], executor)[0][0]
            kb = b * k
            row.update(geom=point['geom'], snr=point['snr'], route=route, source=source, zero_shot=point['zero_shot'],
                       v12=base_score, terminal_source=score(row['errors_end'] / kb),
                       history=score(row['errors_history'] / kb), oracle_end=score(row['errors_oracle_end'] / kb),
                       oracle_history=score(row['errors_oracle_history'] / kb), ceiling=score(row['ceiling_end'] / kb),
                       per_lane_terminal_errors=[int(x) for x in out[1:]])
            # The Python terminal count must equal the kernel's selected-word count on the source weights.
            assert row['errors_end'] == int(out[0]), (row['errors_end'], int(out[0]))
            rows.append(row)
            c = row['classes_end']
            print(f"POINT {point['geom']} {point['snr']:.2f} dB{' zero-shot' if point['zero_shot'] else ''}: "
                  f"v12 {base_score:.3f} -> history {row['history']:.3f} | oracle terminals {row['oracle_end']:.3f} "
                  f"history {row['oracle_history']:.3f} | ML ceiling {row['ceiling']:.3f} | wrong {c['wrong']} "
                  f"(never {c['never']}, appeared {c['appeared_not_selected']}; repairable {c['never_repairable']}, "
                  f"ml-noise {c['never_ml_noise']}) | distinct {row['distinct_end']:.2f}/{row['distinct_history']:.2f} "
                  f"| best step {row['best_step']}", flush=True)
            del states, errors, metric, words
            t21.write_json(DECOMPOSITION, dict(rows=rows, seconds=time.perf_counter() - started))
    return rows


# ------------------------------------------------------------------ stage 2: weighted loss and gradient attribution
TAU, FLOOR_WEIGHT = 2.0, 0.05
# The arm that is still runnable against the current kernel: the repairable-failure weighted
# loss, everything trained, from the v12 weights. The other arms of this task (C: three SNR
# slopes with the full fine-tune; BC: both; S: slopes alone; D: BoxPlus residual alone) were
# run while their kernel modules existed and their numbers stay in task23_pilot.json.
ARMS = dict(B=dict(weighted=True, lr=3e-3, updates=1600))
REPORT_ARMS = dict(B='可修复加权损失，1600 步 lr 3e-3', C='三个 SNR 斜率 + 全参微调，1600 步 lr 3e-3',
                   BC='B + C', S='只训练三个斜率，600 步 lr 1e-2', D='只训练 BoxPlus 残差，600 步 lr 1e-2')


def pair_metric_train(word, ell):
    """Σ_p ell[b, p, c_{2p}, c_{2p+1}] of complete words (B, N); ell is (B, N/2, 4)."""
    index = 2 * word[:, 0::2] + word[:, 1::2]
    return ell.gather(-1, index.unsqueeze(-1)).squeeze(-1).sum(-1)


def frame_weights(traj, info, ell, idx):
    """Per-frame Task 23 weights w = 0.05 + [c_hat != y] * sigmoid(D / tau), with the stop-gradient
    exact-ML gap D = M(y) - M(c_hat) of the terminal readout. Also returns the frame class:
    0 correct, 1 repairable search failure (wrong, D > 0), 2 ML noise (wrong, D <= 0)."""
    _, b, k = traj.shape
    with torch.no_grad():
        pcol = torch.where(idx < k, idx, k)
        zero = torch.zeros((b, 1), dtype=torch.bool, device=info.device)
        parity_of = lambda bits: (torch.cat((bits, zero), 1)[:, pcol].sum(-1) & 1).long()
        truth_bits = info.bool()
        truth_word = torch.cat((info.long(), parity_of(truth_bits)), 1)
        bits = traj[-1] < 0.
        word = torch.cat((bits.long(), parity_of(bits)), 1)
        gap = pair_metric_train(truth_word, ell) - pair_metric_train(word, ell)
        wrong = (bits != truth_bits).any(-1)
        w = FLOOR_WEIGHT + wrong.float() * torch.sigmoid(gap / TAU)
        cls = torch.where(~wrong, 0, torch.where(gap > 0, 1, 2))
    return w, cls


def weighted_loss(margin, w, weights, half):
    """Stratified log-BER with every stratum normalized by its weight sum, plus the weighted
    soft-margin term; margin (T, B, K), w (B,)."""
    steps = margin.shape[0]
    soft = torch.sigmoid(-4. * margin).mean(-1).view(steps, 4, -1)
    ws = w.view(4, -1)
    strat = (soft * ws).sum(-1) / ws.sum(-1)
    log_ber = torch.log((.15 if half == 'high' else .5) / (ws.shape[1] * margin.shape[-1]) + strat).mean(1)
    softplus = (F.softplus(-4. * margin).mean(-1) * w[None]).sum(1) / w.sum()
    return (weights * (log_ber + .08 * softplus)).sum()


def repairable_loss(traj, info, ell, idx, weights, half):
    """Task 23 loss: the gradient concentrates on repairable search failures while ML-noise
    frames and correct frames keep a small share."""
    w, _ = frame_weights(traj, info, ell, idx)
    return weighted_loss(traj * (1. - 2. * info)[None], w, weights, half)


def gradient_mix(directory, seed=21261199):
    """Share of the parameter gradient carried by each frame class (correct / repairable / ML
    noise) under the v12 stratified loss and the Task 23 weighted loss: one batch, batch 48,
    v12 weights. The loss depends on each frame only through its own margins, so detaching the
    other frames gives a frame class's exact gradient share."""
    rows = {}
    builder = LowFour(directory)
    selection = v12_selection()
    torch.manual_seed(seed)
    for key in PILOT_BUCKETS:
        geo = t21.geometry_bank(key[:3], 0, qi.CONFIG_KEYS.index(key), builder, DEVICE)
        geo['key'], geo['batch'] = key, t21.BATCH[key[0]]
        model = tl.warm(selection[key]['params'], DEVICE)
        captured = {}

        def capture(traj, info, ell, idx, weights, half):
            captured.update(traj=traj, info=info, ell=ell, idx=idx, weights=weights, half=half)
            return traj.sum() * 0.

        t21.make_step(geo, model, key[3], geo['batch'], DEVICE, loss_fn=capture)()
        traj, info, ell, idx, weights, half = (captured[n] for n in ('traj', 'info', 'ell', 'idx', 'weights', 'half'))
        w, cls = frame_weights(traj, info, ell, idx)
        margin = traj * (1. - 2. * info)[None]
        params = [p for p in model.parameters() if p.requires_grad]
        flat = lambda g: torch.cat([x.reshape(-1) for x in g])
        row = dict(frames=[int((cls == c).sum()) for c in range(3)],
                   mean_w=[float(w[cls == c].mean()) if (cls == c).any() else None for c in range(3)])
        for name, loss_of in (('v12', lambda m: t21.stratified_loss(m, weights, half, info.shape[1])),
                              ('weighted', lambda m: weighted_loss(m, w, weights, half))):
            total = flat(torch.autograd.grad(loss_of(margin), params, retain_graph=True))
            shares = []
            for c in range(3):
                keep = (cls == c).float()[:, None]
                partial = margin.detach() + keep[None] * (margin - margin.detach())
                g = flat(torch.autograd.grad(loss_of(partial), params, retain_graph=True))
                shares.append(float((g * total).sum() / (total * total).sum()))
            row[name] = shares
        rows[key_text(key)] = row
        print(f"GRADMIX {key}: frames {row['frames']} mean w {[round(x, 3) if x else None for x in row['mean_w']]} | "
              f"v12 shares {[round(x, 3) for x in row['v12']]} | weighted shares {[round(x, 3) for x in row['weighted']]}", flush=True)
    t21.write_json(GRADIENT_MIX, rows)
    return rows


# ------------------------------------------------------------------ stage 3: pilot
def train_file(arm, key):
    return WEIGHTS / f'task23_pilot_{arm}_{key_text(key)}.json'


def train_worker(arm, index, directory):
    """One (arm, bucket) run from the v12 weights; snapshots are left for the shared panel."""
    key, recipe = PILOT_BUCKETS[index], ARMS[arm]
    start = v12_selection()[key]['params']
    geo = t21.geometry_bank(key[:3], 0, qi.CONFIG_KEYS.index(key), LowFour(directory), DEVICE)
    geo['key'], geo['batch'] = key, t21.BATCH[key[0]]
    params, info = t21.train_bucket(geo, start, key[3], recipe['updates'], DEVICE, lr0=recipe['lr'], snapshots=t21.SNAPSHOT,
                                    repeats=2, loss_fn=repairable_loss if recipe['weighted'] else None)
    info.update(arm=arm, key=key, final=params, recipe=recipe)
    t21.write_json(train_file(arm, key), info)
    print(f'TRAINED {arm} {key}: loss {info["loss"]:.4f} in {info["seconds"]:.0f}s', flush=True)


def best_snapshot(tap, key, cases, states, selection, executor):
    """Best of the (step, params) states on the selection panel at the v12 initialisation,
    bracket and cross-band count; returns (score, step, params at the v12 init, all scores)."""
    row = selection[key]
    paired = selection[opposite(key)]['params'] if row['mode'] else None

    def evaluate(state):
        # A gated field at its clamp can round past the bound in binary16; such a snapshot is
        # skipped exactly as train_select does.
        try:
            return tap.evaluate(cases, t21.with_init(state, row['init']), paired, row['mode'], row['spread'], executor)[0][0]
        except ValueError:
            return -math.inf

    scored = [(evaluate(state), step) for step, state in states.items()]
    merit, step = max(scored)
    return merit, step, t21.with_init(states[step], row['init']), scored


def score_arm(tap, arm, cases, selection, executor):
    """Best snapshot of every bucket on the selection panel at the v12 initialisation, bracket
    and cross-band count, against the v12 score on the same panel."""
    rows = {}
    for key in PILOT_BUCKETS:
        row = selection[key]
        paired = selection[opposite(key)]['params'] if row['mode'] else None
        v12 = tap.evaluate(cases[key], row['params'], paired, row['mode'], row['spread'], executor)[0][0]
        doc = load_json(train_file(arm, key), {})
        states = dict(doc['snapshots'])
        states[doc['steps']] = doc['final']
        merit, step, params, scored = best_snapshot(tap, key, cases[key], states, selection, executor)
        best = dict(arm=arm, key=key, score=merit, step=step, v12=v12, gain=merit - v12, params=params, snapshots=scored)
        if merit < v12:
            best['params'], best['floor'] = row['params'], True
        rows[key_text(key)] = best
        print(f"ARM {arm} {key}: best {merit:.3f} (step {step}) vs v12 {v12:.3f} | gain {merit - v12:+.3f} | "
              f"snapshots {[round(s, 2) for s, _ in scored]}", flush=True)
    return rows


def v12_baseline(tap, panel, selection, executor):
    rows = []
    for point in panel:
        params, paired, mode, spread = bank_of(selection, point['route'])
        errors = tap.evaluate([point['data']], params, paired, mode, spread, executor)[0][1][0]
        k, b = point['data'][6].shape[1], point['data'][6].shape[0]
        rows.append(dict(v12=score(errors / (b * k)), v12_errors=int(errors)))
    return rows


def evaluate_pilot(tap, panel, candidate, baseline, executor):
    """Pilot-panel scores of candidate buckets {key: (params, paired, mode, spread)} against v12.
    Zero-shot points run the N=1296 source bucket; v12 uses its own bucket there."""
    rows = []
    for point, base in zip(panel, baseline, strict=True):
        data, source = point['data'], point['source']
        params, paired, mode, spread = candidate[source]
        errors = tap.evaluate([data], params, paired, mode, spread, executor)[0][1][0]
        k, b = data[6].shape[1], data[6].shape[0]
        rows.append(dict(geom=point['geom'], snr=point['snr'], route=point['route'], zero_shot=point['zero_shot'],
                         v13=score(errors / (b * k)), v12=base['v12'], delta=score(errors / (b * k)) - base['v12'],
                         v13_errors=int(errors), v12_errors=base['v12_errors']))
    return rows


def gate_of(rows):
    """Promotion gate of the brief: mean >= +1.0, R=3/4 never below v12, worst point >= -0.3,
    a positive zero-shot point, and a gain that does not come from one SNR point alone."""
    deltas = [r['delta'] for r in rows]
    rate34 = [r['delta'] for r in rows if r['route'][1] / r['route'][0] == .75]
    zero = [r['delta'] for r in rows if r['zero_shot']]
    trimmed = (sum(deltas) - max(deltas)) / (len(deltas) - 1)
    return dict(mean=float(np.mean(deltas)), worst=min(deltas), rate34_min=min(rate34), zero_shot=zero,
                trimmed_mean=trimmed,
                passed=bool(np.mean(deltas) >= 1.0 and min(rate34) >= 0. and min(deltas) >= -.3
                            and any(d > 0 for d in zero) and trimmed > 0.))


def pilot(directory):
    """Train the runnable arm on the four pilot buckets, score it at the v12 initialisation,
    and for an arm with at least one bucket +0.3 above v12 search the initialisation and
    evaluate the pilot-panel gate. Earlier arms' results in task23_pilot.json are kept."""
    t21.SNAPSHOT = 200
    selection = v12_selection()
    for arm in ARMS:
        pending = [i for i, key in enumerate(PILOT_BUCKETS) if not train_file(arm, key).exists()]
        if pending:
            # Four buckets share the GPU; each writes its snapshots for the shared panel.
            procs = [subprocess.Popen([sys.executable, __file__, 'train', arm, str(i)]) for i in pending]
            for p in procs:
                if p.wait():
                    raise RuntimeError(f'training {arm} failed')
    builder, tap, _ = context(directory)
    cases = {key: t21.selection_cases(qi.CONFIG_KEYS.index(key), key, builder, SELECT_SEED) for key in PILOT_BUCKETS}
    panel = pilot_cases(builder)
    result = load_json(PILOT_RESULT, {})
    with ThreadPoolExecutor(max_workers=3) as executor:
        for arm in ARMS:
            if f'{arm}:v12init' not in result:
                result[f'{arm}:v12init'] = score_arm(tap, arm, cases, selection, executor)
                t21.write_json(PILOT_RESULT, result)
        promising = [arm for arm in ARMS if f'{arm}:pilot' not in result
                     and max(r['gain'] for r in result[f'{arm}:v12init'].values()) >= .3]
        print(f'PROMISING {promising}', flush=True)
        if promising:
            baseline = v12_baseline(tap, panel, selection, executor)
        for arm in promising:
            selected = {}
            for key in PILOT_BUCKETS:
                best = result[f'{arm}:v12init'][key_text(key)]
                paired = selection[opposite(key)]['params']
                row = t22.select_bucket(tap, cases[key], [best['params']], paired, executor, key[3] == 'high')
                selected[key] = (row['params'], paired if row['mode'] else None, row['mode'], row['spread'])
                print(f"SELECT {arm} {key}: {row['score']:.3f} (v12 init {best['score']:.3f}) | mode {row['mode']} "
                      f"spread {row['spread']}", flush=True)
            rows = evaluate_pilot(tap, panel, selected, baseline, executor)
            gate = gate_of(rows)
            result[f'{arm}:pilot'] = dict(selected={key_text(k): dict(mode=v[2], spread=v[3], params=v[0]) for k, v in selected.items()},
                                          rows=rows, gate=gate)
            t21.write_json(PILOT_RESULT, result)
            for r in rows:
                print(f"PILOT {arm} {r['geom']} {r['snr']:.2f}{' zs' if r['zero_shot'] else ''}: "
                      f"v13 {r['v13']:.3f} v12 {r['v12']:.3f} {r['delta']:+.3f}", flush=True)
            print(f'GATE {arm} {gate}', flush=True)
    return result


# ------------------------------------------------------------------ report
def report():
    decomposition, pilot = load_json(DECOMPOSITION, {}), load_json(PILOT_RESULT, {})
    mix = load_json(GRADIENT_MIX, {})
    lines = ['# Task 23｜错误分解、可修复加权、SNR 力平衡与 BoxPlus 残差：全部未超过 v12', '',
             f'**{time.strftime("%Y-%m-%d")} · 结论：四个候选模块没有一个通过先导门槛，不生成 v13；'
             '`main_v12.rs` / `params_v12.json` 仍是当前交付。**', '',
             '## 1. 错误分解（v12，固定先导面板，每点 B=500，训练与评估种子不同）', '',
             '候选一律是 `Encode(sign(u))` 的完整码字，metric 用 `channel_terms()` 的精确 16-QAM 对数似然'
             '（已核对：与真实 pair 对数似然逐符号只差常数）。"历史读出"是每条轨迹在末 20 步按 metric 取最优再在六条间取单胜者；'
             '"ML 上限"是修掉所有可修复帧（选中码字 metric 低于真值）、保留 ML 噪声帧后的分数。', '',
             '| 点 | SNR | v12 | 历史读出 | 六终点 oracle | 120 态 oracle | ML 上限 | 错帧 | 可修复 | ML 噪声 | 不同解（终点/历史） |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    rows = decomposition.get('rows', [])
    for r in rows:
        c = r['classes_end']
        lines.append(f"| {r['geom']}{'（零样本）' if r['zero_shot'] else ''} | {r['snr']:.2f} | {r['v12']:.3f} | {r['history']:.3f} | "
                     f"{r['oracle_end']:.3f} | {r['oracle_history']:.3f} | {r['ceiling']:.3f} | {c['wrong']} | "
                     f"{c['never_repairable']} | {c['never_ml_noise']} | {r['distinct_end']:.2f} / {r['distinct_history']:.2f} |")
    if rows:
        hist = np.mean([r['history'] - r['terminal_source'] for r in rows])
        orc = np.mean([r['oracle_end'] - r['terminal_source'] for r in rows])
        lines += ['', f"11 点均差（相对源权重终态读出）：终态 → 历史读出 **{hist:+.3f}**；终态 → 六终点真值 oracle **{orc:+.3f}**。", '']
    lines += ['## 2. 梯度来源（v12 权重，每桶一个 batch 48 帧；各类帧对总梯度的贡献份额）', '',
              '类别按终点读出的精确 ML 差 D = M(y) − M(c_hat) 划分：正确 / 可修复（错且 D>0）/ ML 噪声（错且 D≤0）。', '',
              '| 桶 | 帧数（正确/可修复/ML 噪声） | v12 损失份额 | 加权损失份额 |', '|---|---|---|---|']
    for text, row in mix.items():
        lines.append(f"| {text} | {row['frames']} | {[round(x, 3) for x in row['v12']]} | {[round(x, 3) for x in row['weighted']]} |")
    lines += ['', '## 3. 先导（N=1296 四桶，从 v12 热启动，在 v12 的初始化/跨带条数/括号下对选优面板 6×500 帧取最好快照）', '',
              '| 臂 | 配方 |', '|---|---|', *[f'| {a} | {note} |' for a, note in REPORT_ARMS.items()], '',
              '| 桶 | v12 | ' + ' | '.join(REPORT_ARMS) + ' |', '|---|---:|' + '---:|' * len(REPORT_ARMS)]
    for key in PILOT_BUCKETS:
        v12 = next((pilot[f'{a}:v12init'][key_text(key)]['v12'] for a in REPORT_ARMS if f'{a}:v12init' in pilot),
                   v12_selection()[key]['score'])
        cells = [f"{pilot[f'{a}:v12init'][key_text(key)]['gain']:+.3f}" if f'{a}:v12init' in pilot else '—' for a in REPORT_ARMS]
        lines.append(f"| {key} | {v12:.3f} | " + ' | '.join(cells) + ' |')
    gains = {a: [r['gain'] for r in pilot[f'{a}:v12init'].values()] for a in REPORT_ARMS if f'{a}:v12init' in pilot}
    lines.append('| 合计 | | ' + ' | '.join(f'{sum(gains[a]):+.3f}' if a in gains else '—' for a in REPORT_ARMS) + ' |')
    lines += ['', '## 4. 初始化搜索后的先导面板（11 点）', '',
              '| 臂 | 均差 | 最差点 | 3/4 最小 | 去最大点均差 | 零样本 | 门槛 |', '|---|---:|---:|---:|---:|---:|---|']
    for arm in REPORT_ARMS:
        if f'{arm}:pilot' in pilot:
            g = pilot[f'{arm}:pilot']['gate']
            lines.append(f"| {arm} | {g['mean']:+.3f} | {g['worst']:+.3f} | {g['rate34_min']:+.3f} | {g['trimmed_mean']:+.3f} | "
                         f"{g['zero_shot'][0]:+.3f} | {'通过' if g['passed'] else '未过'} |")
    for arm in REPORT_ARMS:
        if f'{arm}:pilot' in pilot:
            lines += ['', f'{arm} 逐点：', '', '| 点 | SNR | v12 | 候选 | 差 |', '|---|---:|---:|---:|---:|']
            lines += [f"| {r['geom']}{'（零样本）' if r['zero_shot'] else ''} | {r['snr']:.2f} | {r['v12']:.3f} | {r['v13']:.3f} | "
                      f"{r['delta']:+.3f} |" for r in pilot[f'{arm}:pilot']['rows']]
    lines += ['', '## 5. 被否定模块及原因', '',
              '- **A 每轨迹最优历史读出**：v12 权重上直接推理，11 点均差 +0.000（相对源权重终态），正负各半。中高 SNR 下终点就是 metric 最优态'
              '（best_step 分布集中在第 20 步），低 SNR 下轨迹仍在游走、metric 最优的历史态并不更接近真值，反而略伤。'
              '高 SNR 的 120 态真值 oracle 余量（如 rw9 7.75 dB 47.3 vs 40.8）全部来自"真值出现过但 metric 低于选中码字"的帧，'
              '属于 ML 噪声；`channel_terms()` 的 pair metric 已验证精确，不是 metric 偏差。按约定不扩展。',
              '- **B 可修复错帧加权损失**：四桶在 v12 初始化下全部为负（−0.16 ~ −0.67）。第 2 节给出机制：原损失的 sigmoid '
              'σ(−4·margin) 在比特置信后饱和，沉入错误盆地的帧没有梯度，还在边界的帧才有——这些恰好是可修复帧。'
              '所以 rw8-high / rw9-low 上原损失已 99–100% 来自可修复帧，加权是空操作；3/4 桶上 sigmoid(D/τ) 在 D≈0⁻ 时约 0.5，'
              '把 ML 噪声帧的份额从 60% 提到 86%；rw9-high 上 85% 梯度来自正确帧的不确定比特，加权只能降到 77%。'
              'rw9-low 训练到第 800 步后 `kappa_gate` 顶到 clamp 上界，是退化方向。',
              '- **C / S SNR 条件化力平衡**：只训练三个斜率（S）四桶全 ≤ 0，rw9-high −1.76——斜率学到的是让正确帧更尖锐；'
              '加全参微调（C）只在 rw8-high 出现一个训练轨迹上的局部峰（+1.16，前后快照 203–205），面板均差 −0.03、最差 −0.46，未过。',
              '- **BC 加权 + 斜率**：选优面板两正两平；11 点面板均差 +0.10，中 SNR 有 +0.33 ~ +0.79，但高 SNR 回退 −0.32 ~ −0.46，'
              '最差 −0.46 超过 −0.3 的容许，均分远低于 +1.0，未过。rw9-low 与 3/4 桶初始化搜索后未超过 v12，沿用 v12 行。',
              '- **D BoxPlus 残差力**：数学上恒等于现有校验力。恒等式 2·atanh(tanh(Lp/2)·tanh(z/2)) = Lp ⊞ z，'
              '而 F0 = λ·2atanh(α·s_ch·E) 正是左边（s_ch = tanh(Lp/2)，z = 2atanh(αE)），所以 Fbox − F0 ≡ 0：'
              '精确算术核下 97×97 网格 max |Fbox − F0| = 1.4e-5（相对 1e-5），Rust 面板对 ρ = ±0.5 逐例错误数不变，'
              '训练出的 `rho_box`（±0.3）只是沿舍入噪声漂移。v12 的校验力本身就是 tanh 法则（即 box-plus）形式，'
              '任务书里"残差"的前提不成立。相关代码已移除。',
              '',
              '共同背景：v12 在选优面板上已是约 16 个快照 × 初始化搜索选出的局部最优，从它热启动的 lr 3e-3 再训练在所有臂上都是'
              '"先掉 2–10 分再回升"；11 个先导点里 9 个的残余错误以 ML 噪声为主（ML 上限只比 v12 高 +0.4 ~ +5.7），'
              '门槛要求的 +1.0 均分需要全域提升，而真正的可修复余量集中在 rw9 低 SNR，那里的梯度已经饱和、末端 20 步的监督够不着'
              '第 30 步左右的提前沉底。', '',
              '本轮顺带修正：`quantize_params` 在 binary16 舍入后把带 clamp 的步场夹回合法范围'
              '（f32 的 0.95 舍入成 f16 的 0.9502 会越过校验上界；此前靠跳过无效快照绕过）。', '']
    lines += ['## 6. 文件', '',
              '- 代码：`src/task23.py`（唯一入口：`decompose` / `gradmix` / `pilot` / `report`）；`src/tap_lqa.py`、'
              '`src/tap_lqa_decoder.rs` 保留 `quantize_params` 的 binary16 越界夹回和面板的末 20 步轨迹 dump；'
              '`src/task21.py` 的 `make_step` / `train_bucket` / `train_select` 增加 `loss_fn` / `frozen` 钩子。',
              '- 证据：`weights/task23_decomposition.json`、`task23_gradient_mix.json`、`task23_pilot.json`、'
              '`task23_pilot_{B,C,BC,S,D}_*.json`（各臂快照）、`task23_pilot_runs.log`、`task23_decompose.log`。',
              '- 未创建：`weights/params_v13.json`、`submission/main_v13.rs`、`task23_progress.json`、`task23_acceptance.json`、'
              '`task23_public37.json`。未导出，故本轮没有最大例时间/内存与源文件大小；v12 的记录见 `TASK22_REPORT.md`。'
              '未读取 public37；`main_v12.rs`、`params_v12.json` 与 task22 证据未改动；未提交平台，未 git 提交。',
              '- 清理后的内核与 v12 字段布局相同（27×50+11 = 1361 字），在四个先导桶的选优面板上与 v12 记录逐例一致，'
              '`rustc -Dwarnings` 零警告；小例 Python 参考与 Rust 胜者、错误数一致。', '']
    REPORT.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(f'{REPORT.name} written', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'decompose'
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
        if mode == 'decompose':
            decompose(directory)
        elif mode == 'train':
            train_worker(sys.argv[2], int(sys.argv[3]), directory)
        elif mode == 'gradmix':
            gradient_mix(directory)
        elif mode == 'pilot':
            pilot(directory)
        elif mode == 'report':
            report()
        else:
            raise SystemExit('usage: task23.py decompose | train ARM BUCKET | gradmix | pilot | report')
