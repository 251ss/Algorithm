"""Task 26 synthetic-only QAIA experiment. Run one --stage at a time."""
from __future__ import annotations

import argparse
import base64
import gc
import json
import math
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

import qaia_v5 as v5
from probe_t25 import LowFour, eq8_score, joint_bp, make_case, topology
from task25 import generate_pool, mining

v4 = v5.v4
CUDA = torch.device('cuda:0')
STATE, REPORT = (v5.WEIGHTS / name for name in ('task26_probe.json', 'TASK26_PROBE_REPORT.md'))
TRAIN_SEED, SELECT_SEED, EVAL_SEED = 26261201, 26261202, 26261203
B, STEPS, TRACKS = 500, 50, 6
NAMES = ('baselines', 'A1', 'A2', 'A3', 'A4', 'A5', 'timing', 'report')
KEYS = ((1296, 648, 'rw9', 'mid'), (1296, 648, 'rw8', 'mid'),
        (648, 324, 'rw9', 'high'), (1296, 864, 'rw9', 'low'))
POINTS = (
    (648, 324, 8, 7.60, 2), (648, 324, 9, 7.60, 2), (648, 324, 9, 8.00, 2),
    (1296, 648, 9, 7.60, 2), (3888, 1944, 8, 6.50, 1), (1296, 648, 8, 6.80, 1),
    (1296, 864, 9, 9.00, 3), (648, 324, 9, 7.00, 0), (1296, 648, 9, 6.80, 0),
    (3888, 1944, 9, 6.50, 0),
)
EXTRA = {
    'A1': dict(chi_power=(0., 1.5, .5), tap2=(-1., 1., .08)),
    'A2': dict(rho_z=(.7, 1., .98), eta_z=(0., .7, .18), tau_z=(0., .7, .26),
               rho_w=(.7, 1., .96), eta_w=(0., .7, .15), tau_w=(0., .7, .26),
               eta_amp=(0., .5, .04), alpha_w=(0., 1., .65), w_chk=(0., 1., .22),
               w_ch=(0., 1., .18), sigma_z0=(0., 2., .35)),
    'A3': dict(escape=(0., 2., .18), melt=(0., .98, .35), reheat=(0., 1.5, .28),
               jitter=(0., 2., .20), h_fail=(0., 4., 1.2), em_fail=(0., 3., .6)),
    'A4': dict(poly=(0., 3., .18), weak=(0., 1., .8), hubo=(0., 3., .32), r_bif=(1.5, 4., 2.2)),
}


def say(message):
    print(message, flush=True)


def save(doc):
    tmp = STATE.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(doc, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    tmp.replace(STATE)


def params_tensor(params, device):
    return {k: torch.as_tensor(v, dtype=torch.float32, device=device) for k, v in params.items()}


def qam(L, ell, h, weight):
    a, b, c, d = ell.unbind(-1)
    h0, h1 = h[:, 0::2], h[:, 1::2]
    q0 = torch.logaddexp(a + h1, b - h1) - torch.logaddexp(c + h1, d - h1)
    q1 = torch.logaddexp(a + h0, c - h0) - torch.logaddexp(b + h0, d - h0)
    return (1 - weight) * L + weight * torch.stack((q0, q1), -1).flatten(1)


def exclusive(spin):
    # cumprod's general backward checks for zeros on the host during CUDA capture.
    row = spin.unbind(-1)
    one = torch.ones_like(row[0])
    left, right = [one], [one]
    for j in range(len(row) - 1):
        left.append(left[-1] * row[j])
        right.append(right[-1] * row[-1-j])
    return torch.stack(left, -1) * torch.stack(right[::-1], -1)

def row_product(row):
    cells = row.unbind(-1)
    result = cells[0]
    for value in cells[1:]:
        result = result * value
    return result


def edges(spin, a, lam, num, chi):
    """V5 row force and the A1 susceptibility-weighted X^1 coefficient."""
    a = (a[..., None] * exclusive(spin)).clamp(-.99999, .99999)
    at = a.atanh()
    rho = torch.where(a.abs() <= 1e-3, 2 + (2 / 3) * a.square(),
                      (2 * at.abs() / a.abs().clamp_min(1e-3)).clamp(2, 16))
    a2, b = spin.square(), chi * (1 - spin.square()) * rho
    x, y = torch.cat((a2, a2.flip(-1)), 1), torch.cat((b, b.flip(-1)), 1)
    p0, p1 = [torch.ones_like(x[..., 0])], [torch.zeros_like(x[..., 0])]
    for j in range(spin.shape[-1] - 1):
        p1.append(p1[-1] * x[..., j] + p0[-1] * y[..., j])
        p0.append(p0[-1] * x[..., j])
    l0, r0 = torch.stack(p0, -1).chunk(2, 1)
    l1, r1 = torch.stack(p1, -1).chunk(2, 1)
    return 2 * lam[..., None] * at, num[..., None] * (l1*r0.flip(-1) + l0*r1.flip(-1)) / (1-a.square()).clamp_min(.02)


def dynamics(L, ell, delta, graph, p, draws, arms, *, training=False, ablate=''):
    rows, weights, degree, info, par = graph
    if not arms:
        return v5.dynamics(L, ell, delta, rows, weights, degree, info, par, p, draws[:7],
                           collect=4 if training else 0, checkpoint=training)
    a1, a2, a3, a4 = (name in arms for name in ('A1', 'A2', 'A3', 'A4'))
    b, k, m, width = len(L), len(info), len(par), rows.shape[-1]
    L, ell, delta = (x.repeat_interleave(TRACKS, 0) for x in (L, ell, delta))
    li, lp = L[:, :k], L[:, k:]
    rms = (L.square().mean(1, keepdim=True) + 1e-6).sqrt()
    zu, zv, ze, zh, zp, zn, zc = draws[:7]
    conf = (p['kappa0'] * li.abs()).tanh()
    low = p['pert_floor'] + (1 - p['pert_floor']) * (1 - conf.square())
    u = p['c0'] * li + p['sigma_u0'] * rms * low * (.35 + 1.65 * (1-conf)) * torch.where(zu < 0, -1., 1.)
    v = p['sigma_v0'] * rms * zv
    zero = torch.zeros_like(li)
    flat = rows.flatten()
    inv_d = degree.clamp_min(1).reciprocal()
    inv_w = (rows < k).sum(-1).clamp_min(1).reciprocal()
    mask = rows < k

    def gather(x, fill=0.):
        return F.pad(x, (0, 1), value=fill).index_select(1, flat).reshape(b*TRACKS, m, width)

    def hard(x):
        return torch.where(x < 0, -1., 1.)

    em_scale, h_scale = p['sigma_em0'], p['sigma_h0']
    if a3:
        fail0 = ((hard(gather(u, 1)).prod(-1)*hard(lp)) < 0).any(1, keepdim=True)
        if p['_high']:
            h_scale = torch.where(fail0, p['h_fail'], h_scale)
            em_scale = torch.where(fail0, p['em_fail'], em_scale)
        else:
            h_scale, em_scale = p['h_fail'], p['em_fail']
    em = (em_scale * ze).exp().clamp(.2, 8.)
    cp = (p['kappa0'] * lp.abs()).tanh()
    hp = p['sigma_hp0'] * (p['pert_floor'] + (1 - p['pert_floor']) * (1 - cp.square())) * zp
    z = (p['sigma_z0'] * draws[7]).clamp(-2.5, 3.2) if a2 else torch.zeros_like(em)
    state = (u, v, zero, zero, zero, zero, em, zero, h_scale * low * zh, hp,
             torch.ones_like(li), zero, z, zero)
    bscale, lscale, tscale, cscale = [(p[n] * delta).exp() for n in ('beta_snr', 'lam_snr', 'tap_snr', 'ch_snr')]
    lrow = p['lambda0'][:, None] * (p['eta_rw'][:, None] * (weights - 7.)).exp()
    ds = (-p['gamma_deg'][:, None] * degree.clamp_min(1).log()).exp()
    dts = (-p['gamma_tap_deg'][:, None] * degree.clamp_min(1).log()).exp()
    rchk = p['delta_chk'].exp()
    curve_names = (*v5.CURVES, *(k for arm in arms for k in EXTRA[arm] if k not in ('sigma_z0', 'h_fail', 'em_fail')))

    def step(t, u, v, avg, ef, g2, prev, em, phi_prev, ni, hp, chi, prev_spin, z, w):
        g = {key: p[key][t] for key in curve_names}
        mou = min(1., max(0., (38 - t) / 8.))
        x = g['beta'] * bscale * (u + g['eta_nag'] * v)
        # A3 computes the frame gate from one frozen row view. Parity hard/soft
        # states use the channel field, including the frozen V5 parity bias.
        xrow = gather(x)
        parity_field = .5 * (lp + mou*hp)
        hard_f = .5*(1 - hard(parity_field)*torch.where(mask, hard(xrow), 1.).prod(-1)) if a2 or a3 or a4 else None
        envelope = 0. if t < 6 else min(1., (49-t)/7.)
        fail = 0.
        if a3 and envelope:
            if training:
                sharp = row_product(torch.where(mask, (8*xrow).tanh(), 1.)) * (8*parity_field).tanh()
                fail = (15*(1-sharp).mean(-1, keepdim=True)).tanh() * envelope
            else:
                fail = (hard_f.sum(-1, keepdim=True) > 0).to(x.dtype) * envelope
            reheat = (-g['reheat'] * fail).exp()
            x, xrow = x * reheat, xrow * reheat[..., None]
        spin = x.clamp(-12, 12).tanh()
        chkspin = (rchk[t] * x).clamp(-12, 12).tanh()
        sr = torch.where(mask, (rchk[t] * xrow).clamp(-12, 12).tanh(), 1.)
        product = row_product(sr)
        alpha = g['alpha_loggap']
        hpar = (alpha * product).clamp(-.99995, .99995).atanh()
        hinfo = (g['c_ext_qam'] * prev).clamp(-18, 18)
        lt = qam(L, ell, torch.cat((hinfo, hpar), 1), g['q_qam'])
        sch = (.5*(lt[:, k:] + mou*hp)).clamp(-14, 14).tanh()
        parity = sch * product
        f_m = .5 * (1 - parity)
        row_em = z.exp() if a2 else em
        if a2:
            arg = z + g['k_cac_hp'] * (em - parity)
            z = (g['rho_z'] * z + g['eta_z']*(f_m - g['tau_z'])).clamp(-2.5, 3.2)
        else:
            phi_row = gather(phi_prev).sum(-1) * inv_w
            arg = (g['k_cac'] * (1 - em) + g['k_cac_hp'] * (em - parity)
                   + (g['k_nb_sat'] * (1-f_m) + g['k_nb_unsat'] * f_m) * phi_row)
        if mou:
            arg = arg + g['sig_chk_log'] * f_m * zc[t]
        if a3 and envelope:
            arg = arg + g['jitter'] * fail * f_m * draws[9][t]
        lam = lrow[t] * lscale * (arg.clamp(-5., 5.) if a2 else arg.clamp(-2.2, 2.2)).exp()
        a = alpha * sch
        lam_f = lam * (1 - g['omega'] * parity) / (1 + g['tau'] * parity)
        num = (lam*a).square()
        if a1:
            norm = (chi / (chi.mean(-1, keepdim=True) + 1e-6)).clamp_min(1e-6)
            f, gam = edges(sr, a, lam_f, num, gather(norm.pow(g['chi_power']), 1.))
        else:
            f, gam = v4._edges(sr, a, lam_f, num, width)
        if a4 and ablate != 'poly':
            excess = F.softplus(4*((sr.abs()*mask).sum(-1) + sch.abs() - (weights-2))) / 4
            f = f - (g['poly']*row_em*hard_f*excess)[..., None] * hard(sr) * (1-g['weak']*sr.abs())
        if a4 and ablate != 'hubo':
            gain = g['r_bif'] * rchk[t]
            bif = torch.where(mask, (gain*xrow).clamp(-12, 12).tanh(), 1.)
            bif_par = (g['r_bif'] * .5 * (lt[:, k:] + mou*hp)).clamp(-12, 12).tanh()
            f = f + (g['hubo']*row_em*bif_par)[..., None] * exclusive(bif)
        stack = [f, gam, f_m[..., None].expand_as(f)]
        if a2:
            stack.append(hard_f[..., None].expand_as(f))
        parts = L.new_zeros((len(stack), b*TRACKS, k+1)).index_add_(
            2, flat, torch.stack(stack).reshape(len(stack), b*TRACKS, -1))[..., :k]
        agg, gam, phi = parts[0], parts[1], parts[2] * inv_d
        tap_state = g['gamma_tap']*prev_spin + g['tap2']*avg if a1 else g['gamma_tap']*avg
        tap = tscale * bscale * rchk[t] * dts[t] * gam * tap_state
        if a2:
            w = torch.where(parts[3] > 0, w, w.clamp_max(0))
        pre = (1 + g['c_pre_log'] * gam).clamp_min(1e-6).sqrt()
        ceff = (ds[t]*agg - tap) / pre
        csfc = ceff + g['k_sfc'] * (ceff - ef)
        s2 = spin.square()
        kappa = torch.where(spin * csfc >= 0, g['kappa_gate'], g['kappa_opp'])
        gate = 1 - kappa*s2
        check = gate * csfc
        if a2:
            check = check * (g['w_chk'] * w.relu()).exp()
        if a1:
            # The parity force above stays based on the frozen field. Only the info drive is refreshed.
            fresh = (g['c_ext_qam'] * check).clamp(-18, 18)
            lt = qam(L, ell, torch.cat((fresh, hpar), 1), g['q_qam'])
        lt_info = lt[:, :k]
        channel = g['c_ch'] * cscale * (1 - g['rho_ch']*s2) * lt_info
        if a2:
            channel = channel * (-g['w_ch'] * w.relu()).exp()
            w = (g['rho_w']*w + g['eta_w']*(phi - g['tau_w']) + g['eta_amp']*(g['alpha_w'] - s2)).clamp(-2., 2.5)
        if a3 and envelope:
            channel = channel * (1 - g['melt'] * fail * phi)
        force = channel + g['eta_tr'] * spin * (1-.99*s2).sqrt() + check - u
        if a3 and envelope:
            force = force + g['escape'] * fail * (.2 + phi) * rms * draws[8][t]
        if mou:
            channel_gate = mou*g['g_low']*(1-(p['kappa_ch']*lt_info.abs()).tanh().square())
            rnd = rms * zn[t]
            ni = mou*(g['rho_ou']*ni + g['sig_ou']*phi*rnd)
            hp = mou*g['rho_hp']*hp
            force = (force - channel*channel_gate + g['c_ou']*mou*ni
                     + (g['sig_base_log'] + g['sig_frust_log']*phi + g['sig_unc_log']*(1-s2))*rnd)
        else:
            ni, hp = zero, torch.zeros_like(hp)
        g2 = g['rho_rms']*g2 + (1-g['rho_rms'])*force.square()
        dt = g['dt'] / (1+g['c_rms_log']*g2).clamp_min(1e-6).sqrt()
        v = g['mu']*v + dt*force
        chi = dt * gate * ds[t] / pre if a1 else chi
        return (u+v, v, g['ema']*avg+(1-g['ema'])*chkspin, g['rho_sfc']*ef+(1-g['rho_sfc'])*ceff,
                g2, check, g['rho_cac']*em+(1-g['rho_cac'])*parity,
                phi, ni, hp, chi, chkspin if a1 else prev_spin, z, w)

    trace = []
    for t in range(STEPS):
        state = checkpoint(step, t, *state, use_reentrant=False, preserve_rng_state=False) if training else step(t, *state)
        if training and t >= STEPS - 4:
            trace.append(state[0].reshape(b, TRACKS, k))
    return state[0].reshape(b, TRACKS, k), trace


def noise(L, k, m, arms, generator=None):
    base = v5.random_draws(L, k, m, generator)
    bs = len(L)*TRACKS
    normal = lambda *size: torch.randn(size, device=L.device, generator=generator)
    return (*base, normal(bs, m) if 'A2' in arms else None,
            normal(STEPS, bs, k) if 'A3' in arms else None,
            normal(STEPS, bs, m) if 'A3' in arms else None)


def codewords(bits, rows):
    k = bits.shape[-1]
    parity = v4.parity_of(bits, rows, k + len(rows), k)
    return torch.cat((bits, parity), -1)


def graph_of(idx, rw, degree, k, device):
    rows = np.sort(np.where(idx < k, idx, k), axis=1)[:, :int(max(rw))-1]
    return tuple(torch.as_tensor(val, device=device) for val in
                 (rows, np.float32(rw), np.float32(degree[:k]), np.arange(k), np.arange(k, k+len(rows))))


def case_at(builder, n, k, rw, snr, seed):
    return make_case(dict(N=n, R=k/n, rw=rw, snr=snr), seed, builder, B)


def tensors(case, device):
    idx, rw, deg, _, snr, llr, truth = case['data']
    L = torch.as_tensor(llr, device=device)
    k = truth.shape[1]
    ell = v4.channel_terms(L, snr)
    delta = L.new_full((len(L), 1), (snr-v4.SNR_MID[v4.rate_index(k/L.shape[1])])*.5).clamp(-2, 2)
    return L, ell, delta, graph_of(idx, rw, deg, k, device)


def readout(u, ell, rows, extended=False):
    bits = (u < 0).long()
    likelihood = v4.pair_metric(codewords(bits, rows), ell.double())
    # Systematic encoding is injective. Count equality by info bits, with no hashes.
    distinct = torch.ones(len(u), dtype=torch.int64, device=u.device)
    for i in range(1, TRACKS):
        distinct += (~(bits[:, :i] == bits[:, i:i+1]).all(-1).any(1)).long()
    gap = likelihood.amax(1, keepdim=True) - likelihood
    def weighted(scale, values=u):
        return (values * (-scale*gap).softmax(1).to(u.dtype)[..., None]).sum(1)
    consensus = [u.sum(1), weighted(.25), weighted(.5), weighted(.5, (.5*u).tanh())]
    if extended:
        best3 = likelihood.topk(3, dim=1).indices
        top3 = u.gather(1, best3[..., None].expand(-1, -1, u.shape[-1])).mean(1)
        consensus.extend((weighted(.05), weighted(.12), top3, u.tanh().sum(1)))
    candidates = torch.cat((bits, (torch.stack(consensus, 1) < 0).long()), 1)
    ll_cons = v4.pair_metric(codewords(candidates[:, TRACKS:], rows), ell.double())
    score = torch.cat((likelihood, ll_cons), 1)
    batch = torch.arange(len(u), device=u.device)
    j10 = score[:, :10].argmax(1)
    output = (candidates[batch, j10], distinct)
    return (*output, candidates[batch, score.argmax(1)]) if extended else output


@torch.no_grad()
def decode(case, params, arms=(), *, extended=False, ablate='', device=CUDA, chunk=32):
    L, ell, delta, geo = tensors(case, device)
    p = params_tensor(params, device)
    p['_high'] = bool(params.get('_high', False))
    gen = torch.Generator(device=device).manual_seed(EVAL_SEED + 17)
    results = []
    for start in range(0, len(L), chunk):
        end = start + chunk
        x = L[start:end]
        # Separate generator makes each arm's seven V5 draws identical, including A2/A3 arms.
        dr = noise(x, len(geo[3]), len(geo[4]), (), gen)
        if 'A2' in arms or 'A3' in arms:
            extra_gen = torch.Generator(device=device).manual_seed(EVAL_SEED + 101 + start)
            bs = len(x)*TRACKS
            m, k = len(geo[4]), len(geo[3])
            draw = lambda *s: torch.randn(s, device=device, generator=extra_gen)
            dr = (*dr[:7], draw(bs, m), draw(STEPS, bs, k), draw(STEPS, bs, m))
        u, _ = dynamics(x, ell[start:end], delta[start:end], geo, p, dr, arms, ablate=ablate)
        results.append(readout(u, ell[start:end], geo[0], extended))
    return tuple(torch.cat(xs) for xs in zip(*results))


def measure(pred, case, distinct=None):
    L, ell, _, geo = tensors(case, pred.device)
    info = torch.as_tensor(case['data'][-1], device=pred.device)
    true_ll = v4.pair_metric(codewords(info[:, None].long(), geo[0]), ell.double())[:, 0]
    pred_ll = v4.pair_metric(codewords(pred[:, None].long(), geo[0]), ell.double())[:, 0]
    errors = (pred != info).sum(-1)
    gap = true_ll - pred_ll
    sub = (errors > 0) & (gap > 1e-9)
    vals = errors.tolist()
    metrics = dict(score=eq8_score(sum(vals), len(vals), info.shape[1]), errors=sum(vals),
                   catastrophic=sum(e > 20 for e in vals), suboptimal_frames=int(sub.sum()),
                   D=float(distinct.float().mean()) if distinct is not None else None, frame_errors=vals)
    return metrics, gap, errors


def baselines(doc, builder, weights):
    rows = doc['results'].setdefault('baselines', {})
    for i, (n, k, rw, snr, source) in enumerate(POINTS, 1):
        point = f'P{i}'
        if point in rows:
            continue
        start = time.perf_counter()
        case = case_at(builder, n, k, rw, snr, EVAL_SEED)
        main = weights[v4.choose_config(n, k, rw, snr)]
        match = weights[KEYS[source]]
        scores, gaps, errors = {}, [], []
        for name, param in (('V5_v14', main), ('V5_matched', match)):
            pred, distinct = decode(case, param)
            scores[name], gap, err = measure(pred, case, distinct)
            gaps.append(gap)
            errors.append(err)
        for name, count, damp in (('jBP50', 50, 0.), ('djBP500', 500, .5)):
            pred, _ = joint_bp(case, count, damp, CUDA)
            scores[name], gap, err = measure(torch.as_tensor(pred, device=CUDA), case)
            gaps.append(gap)
            errors.append(err)
        # Truth + best-likelihood observed baseline per frame, analogous to Task 25's noise-floor diagnostic.
        # It is a candidate-set oracle, not exhaustive decoding or a bit-error bound for exact ML.
        gap, choice = torch.stack(gaps).min(0)
        err = torch.stack(errors)[choice, torch.arange(B, device=CUDA)] * (gap <= 1e-9)
        vals = err.tolist()
        scores['ML_upper'] = dict(score=eq8_score(sum(vals), B, k), errors=sum(vals),
                                  catastrophic=sum(e > 20 for e in vals), D=None)
        rows[point] = scores
        save(doc)
        say(f"baselines {point} {time.perf_counter()-start:.1f}s | " +
            ' | '.join(f"{name} {row['score']:.2f}" for name, row in scores.items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', required=True, choices=NAMES)
    args = parser.parse_args()
    doc = json.loads(STATE.read_text(encoding='utf-8')) if STATE.exists() else dict(
        seeds=dict(training=TRAIN_SEED, selection=SELECT_SEED, evaluation=EVAL_SEED),
        points=POINTS, frames=B, results={}, training={}, completed={})
    stage = args.stage
    if stage in doc['completed'] and stage != 'report':
        say(f'{stage} already complete, {doc["completed"][stage]:.1f}s')
        return
    before = NAMES[:NAMES.index(stage)]
    missing = [s for s in before if s not in doc['completed']]
    if missing:
        parser.error('complete prerequisite stages first: ' + ', '.join(missing))
    start = time.perf_counter()
    say(f'{stage} starting')
    torch.set_num_threads(1)
    if stage == 'report':
        report(doc)
    else:
        bank = v5.loads(v5.WEIGHTS / 'params_v14.json')
        if bank['use_post']:
            raise ValueError('expected 10-candidate frozen baseline')
        weights = {(c['N'], c['K'], c['band'], c['snr_band']): v5.decode_bucket(base64.b64decode(c['encoded']))
                   for c in bank['configs']}
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp:
            builder = LowFour(Path(temp))
            if stage == 'baselines':
                baselines(doc, builder, weights)
            elif stage == 'timing':
                timing(doc, builder, weights)
            else:
                run_arm(stage, doc, builder, weights)
    doc['completed'][stage] = time.perf_counter()-start
    save(doc)
    say(f'{stage} complete | {doc["completed"][stage]:.1f}s')



def bounded_model(start, arms, cold):
    base_start = dict(start)
    if cold:
        base_start['c_ch'] = np.linspace(.35, 1.2, STEPS, dtype=np.float32)
        timegrid = np.arange(STEPS)/49
        base_start['eta_tr'] = (.28*np.sin(np.pi*timegrid)**2 - .20*np.sin(2*np.pi*timegrid)).astype(np.float32)
    base = v5.Model(base_start).to(CUDA)
    limits = {name: bounds for arm in arms for name, bounds in EXTRA[arm].items()}
    scalars = ('sigma_z0', 'h_fail', 'em_fail')
    new = torch.nn.ParameterDict({name: torch.nn.Parameter(torch.full(
        () if name in scalars else (STEPS,), initial, device=CUDA)) for name, (_, _, initial) in limits.items()})
    return base, new, limits


def training_graphs(key, builder):
    n, k, _, _ = key
    rng = np.random.default_rng(np.random.SeedSequence([TRAIN_SEED, v4.KEYS.index(key)]))
    geos = [graph_of(*topology(key[:3], rng, builder, False)[:3], k, CUDA) for _ in range(16)]
    return tuple(torch.stack(group) for group in zip(*geos))


def pick_data(key, geos, pool, batch, effective, arms, seed_gen, stats):
    n, k, _, seg = key
    choice = int(torch.randint(len(geos[0]), (), generator=seed_gen))
    geo = tuple(t[choice] for t in geos)
    rows = geo[0]
    levels = torch.as_tensor(v4.sd._PAM4_LEVELS, dtype=torch.float32, device=CUDA)
    L, ell, info, snr = generate_pool(pool, n, k, rows, v4.seg_range(k/n, seg), levels)
    delta = ((snr-v4.SNR_MID[v4.rate_index(k/n)])*.5).clamp(-2, 2)
    draws = noise(L, k, n-k, arms)
    # Forward only and batched to bound transient GPU memory. Reuse these exact draws for gradients.
    terms = []
    for i in range(0, pool, 64):
        rr = slice(i*TRACKS, (i+64)*TRACKS)
        dr = tuple(None if x is None else (x[rr] if x.ndim == 2 else x[:, rr]) for x in draws)
        terms.append(dynamics(L[i:i+64], ell[i:i+64], delta[i:i+64], geo, effective, dr, arms)[0])
    pick, valid, counts = mining(torch.cat(terms), info, ell, rows, batch)
    stats.add_(counts)
    tracks = (pick[:, None]*TRACKS + torch.arange(TRACKS, device=CUDA)).flatten()
    subset = tuple(None if x is None else x.index_select(0 if x.ndim == 2 else 1, tracks) for x in draws)
    return (L[pick], ell[pick], delta[pick], info[pick], valid), geo, subset


def train(key, builder, start_params, arms, cold, on_snapshot):
    n, k, _, seg = key
    high = seg == 'high'
    pool, batch = (512, 24) if high else (256, 20)
    old = (4e-4, 4e-5) if high else (8e-4, 6e-5)
    rates = (old, (3e-3, 2e-4))
    torch.manual_seed(TRAIN_SEED + v4.KEYS.index(key))
    seed_gen = torch.Generator().manual_seed(TRAIN_SEED + v4.KEYS.index(key))
    geos = training_graphs(key, builder)
    base, new, limits = bounded_model(start_params, arms, cold)
    lrs = [torch.tensor(a, device=CUDA) for a, _ in rates]
    opt = torch.optim.Adam([dict(params=base.parameters(), lr=lrs[0]),
                            dict(params=new.parameters(), lr=lrs[1])], fused=True, capturable=True)
    parameters = list(base.parameters()) + list(new.parameters())
    stats = torch.zeros(4, device=CUDA, dtype=torch.int64)

    def effective():
        return {**base.effective(), **{name: x.clamp(*limits[name][:2]) for name, x in new.items()}, '_high': high}

    def replenish():
        with torch.no_grad():
            return pick_data(key, geos, pool, batch, effective(), arms, seed_gen, stats)

    stack = replenish()

    def update():
        (L, ell, delta, info, valid), geo, draws = stack
        opt.zero_grad(set_to_none=False)
        _, trace = dynamics(L, ell, delta, geo, effective(), draws, arms, training=True)
        winner = 0.
        for weight, u in zip((.04, .06, .10, .80), trace):
            signed = u*(1.-2*info[:, None])
            ber = (.75*torch.sigmoid(-4*signed)+.25*torch.sigmoid(-1.5*signed)).mean(-1)
            winner = winner + weight*.08*(math.log(TRACKS)-torch.logsumexp(-ber/.08, dim=1))
        loss = (1e-4 + (winner*valid).sum()/valid.sum().clamp_min(1)).log()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 5.)
        opt.step()
        base.project()
        with torch.no_grad():
            for name, x in new.items():
                x.clamp_(*limits[name][:2])
        return loss.detach()

    started = time.perf_counter()
    warm = torch.cuda.Stream()
    warm.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warm):
        loss = update()
    torch.cuda.current_stream().wait_stream(warm)
    first = float(loss)
    captured = torch.cuda.CUDAGraph()
    with torch.cuda.graph(captured):
        loss = update()
    for i in range(1, 360):
        # Refresh and re-mine complete OHFM pools every 8 Adam steps.
        if i % 8 == 0:
            for old_group, new_group in zip(stack, replenish(), strict=True):
                for dst, src in zip(old_group, new_group, strict=True):
                    if dst is not None:
                        dst.copy_(src)
        for lr, (a, z) in zip(lrs, rates):
            lr.fill_(z + .5*(a-z)*(1+math.cos(math.pi*i/359)))
        captured.replay()
        if (i+1) % 90 == 0:
            last = float(loss)
            if not math.isfinite(last):
                raise RuntimeError(f'nonfinite loss at update {i+1}')
            snap = {name: x.detach().tolist() if torch.is_tensor(x) else x for name, x in effective().items()}
            on_snapshot(str(i+1), snap)
            say(f'  {key} {i+1}/360 loss {last:.5f} | {time.perf_counter()-started:.1f}s')
    summary = dict(updates=360, graph=True, seconds=time.perf_counter()-started, pool=pool, batch=batch,
                   refresh=8, initial_loss=first, final_loss=last, lr=rates,
                   ohfm=dict(zip(('positive_gap_failures', 'correct_low_margin_fill', 'excluded_negative_gap',
                                  'masked_slots'), stats.tolist())))
    del captured, opt, base, new, parameters, stack, loss
    gc.collect()
    torch.cuda.empty_cache()
    return summary


def select(builder, key, snapshots, arms):
    n, k, band, seg = key
    lo, hi = v4.seg_range(k/n, seg)
    near = [case_at(builder, n, k, int(band[2:]), lo+(hi-lo)*frac, SELECT_SEED)
            for frac in (.2, .5, .8)]
    scores = {}
    for name, params in snapshots.items():
        scores[name] = [measure(pred, case, distinct)[0]['score'] for case in near
                        for pred, distinct in [decode(case, params, arms)]]
    winner = max(scores, key=lambda name: (np.mean(scores[name]), -int(name)))
    return winner, scores


def mean_delta(values, baselines, names, baseline='V5_v14'):
    return float(np.mean([values[n]['score'] - baselines[n][baseline]['score'] for n in names]))


def run_arm(stage, doc, builder, weights):
    base = doc['results']['baselines']
    point_names = tuple(base)
    arms = (stage,) if stage != 'A5' else ('A1', *(arm for arm in ('A2', 'A3', 'A4')
        if mean_delta(doc['results'][arm], base, point_names, 'V5_matched') > 0))
    doc.setdefault('arms', {})[stage] = arms
    say(f'{stage} mechanisms {arms}')
    records = doc['training'].setdefault(stage, {})
    for label, key in [(str(i), k) for i, k in enumerate(KEYS)] + ([('cold', KEYS[0])] if stage == 'A5' else []):
        entry = records.setdefault(label, {'snapshots': {}})
        if 'selected' in entry:
            continue
        say(f'{stage} training {key} {label}')
        snaps = entry['snapshots']
        def save_snapshot(name, values):
            snaps[name] = values
            save(doc)
        if 'summary' not in entry:
            entry['summary'] = train(key, builder, weights[key], arms, label == 'cold', save_snapshot)
            save(doc)
        entry['selected'], entry['selection_scores'] = select(builder, key, snaps, arms)
        save(doc)
        say(f'{stage} {key} {label} selected step {entry["selected"]} | ' +
            ', '.join(f'{name}={np.mean(scores):.2f}' for name, scores in entry['selection_scores'].items()))
    names = [stage]
    if stage == 'A4':
        names += ['A4a_only', 'A4b_only']
    if stage == 'A5':
        names += ['A5+A6', 'A5_cold']
    rows = {name: doc['results'].setdefault(name, {}) for name in names}
    for i, (n, k, rw, snr, source) in enumerate(POINTS, 1):
        point = f'P{i}'
        if all(point in values for name, values in rows.items() if name != 'A5_cold' or source == 0):
            continue
        case = case_at(builder, n, k, rw, snr, EVAL_SEED)
        params = chosen(records, str(source))
        pred, distinct, *extra = decode(case, params, arms, extended=stage == 'A5')
        rows[stage][point] = measure(pred, case, distinct)[0]
        if stage == 'A4':
            for name, off in (('A4a_only', 'hubo'), ('A4b_only', 'poly')):
                pred, distinct = decode(case, params, arms, ablate=off)
                rows[name][point] = measure(pred, case, distinct)[0]
        if stage == 'A5':
            rows['A5+A6'][point] = measure(extra[0], case, distinct)[0]
            if source == 0:
                pred, distinct = decode(case, chosen(records, 'cold'), arms)
                rows['A5_cold'][point] = measure(pred, case, distinct)[0]
        save(doc)
        say(f'{stage} {point} {rows[stage][point]["score"]:.2f} | ' +
            f'delta v14 {rows[stage][point]["score"]-base[point]["V5_v14"]["score"]:+.2f}')


def chosen(records, label):
    record = records[label]
    return record['snapshots'][record['selected']]



def strongest(doc):
    labels = ['A1', 'A2', 'A3', 'A4', 'A5', 'A5+A6']
    base = doc['results']['baselines']
    return max(labels, key=lambda lab: mean_delta(doc['results'][lab], base, base))


@torch.no_grad()
def timing(doc, builder, weights):
    best = strongest(doc)
    source = best.split('+')[0]
    arms = tuple(doc['arms'][source])
    n, k, rw, snr, bucket = POINTS[-1]
    case = case_at(builder, n, k, rw, snr, EVAL_SEED)
    base = weights[v4.choose_config(n, k, rw, snr)]
    new = chosen(doc['training'][source], str(bucket))
    receipt = dict(winner=best, arms=arms, p10={}, projection_base_seconds=37.)
    for device in (torch.device('cpu'), CUDA):
        L, ell, delta, geo = tensors(case, device)
        batch = 16 if device.type == 'cpu' else 64
        gen = torch.Generator(device=device).manual_seed(EVAL_SEED+17)
        draws = noise(L[:batch], k, n-k, arms, gen)
        jobs = [(params_tensor(base, device), ()), (params_tensor(new, device), arms)]
        jobs[1][0]['_high'] = False
        sync = torch.cuda.synchronize if device.type == 'cuda' else lambda: None
        samples = [[], []]
        for trial in range(6):
            for j in (range(2) if trial % 2 == 0 else (1, 0)):
                p, active = jobs[j]
                sync()
                start = time.perf_counter()
                dynamics(L[:batch], ell[:batch], delta[:batch], geo, p, draws, active)
                sync()
                if trial:
                    samples[j].append(time.perf_counter()-start)
        a, b = [float(np.median(s)) for s in samples]
        receipt['p10'][device.type] = dict(frames=batch, sample_seconds=samples, v5_seconds=a, winner_seconds=b,
                                          ratio=b/a, v5_ms_per_step=a/STEPS*1000, winner_ms_per_step=b/STEPS*1000)
        say(f'{device.type} {batch} frames V5 {a/STEPS*1000:.3f}ms/step | {best} {b/STEPS*1000:.3f}ms/step | {b/a:.3f}x')
    gpu_wall = {}
    for name, p, active in (('V5_v14', base, ()), (best, new, arms)):
        torch.cuda.synchronize()
        start = time.perf_counter()
        decode(case, p, active, extended=name.endswith('+A6'))
        torch.cuda.synchronize()
        gpu_wall[name] = time.perf_counter()-start
    receipt['gpu_b500_seconds'] = gpu_wall
    receipt['projected_online_seconds'] = 37. * receipt['p10']['cpu']['ratio']
    doc['timing'] = receipt
    save(doc)
    say(f'GPU B500 {gpu_wall} | projected online peak {receipt["projected_online_seconds"]:.1f}s')


def paired_upper(new, base, k, seed):
    """One-sided bootstrap upper bound on score delta, resampling the paired frames."""
    rng = np.random.default_rng(seed)
    draw = rng.integers(B, size=(12000, B), dtype=np.int16)
    x = np.asarray(new['frame_errors'])[draw].sum(1) / (B*k)
    y = np.asarray(base['frame_errors'])[draw].sum(1) / (B*k)
    return float(np.quantile(10*np.log10(np.maximum(y, 1e-10) / np.maximum(x, 1e-10)), .995))


def report(doc):
    result, speed = doc['results'], doc['timing']
    baseline = result['baselines']
    winner = speed['winner']
    win = result[winner]
    p = list(baseline)
    high, waterfall, deep = p[:4], p[4:7], p[7:]
    avg = mean_delta(win, baseline, p)
    catastrophes = sum(baseline[n]['V5_v14']['catastrophic'] for n in high)
    left = sum(win[n]['catastrophic'] for n in high)
    reduction = 1 - left / catastrophes if catastrophes else None
    regressions = []
    bounds = {}
    for i, point in enumerate(p):
        bounds[point] = paired_upper(win[point], baseline[point]['V5_v14'], POINTS[i][1], EVAL_SEED+i)
        if bounds[point] < 0:
            regressions.append(point)
    estimate = speed['projected_online_seconds']
    gates = dict(mean_gain=avg >= 2, catastrophic_reduction=reduction is not None and reduction >= .5,
                 no_significant_regression=not regressions, projected_online=estimate < 65)
    go = all(gates.values())
    doc['decision'] = dict(candidate=winner, go=go, gates=gates, mean_gain=avg, catastrophic_reduction=reduction,
                           regressions=regressions, paired_upper=bounds)
    def cell(row):
        d = '—' if row['D'] is None else f'{row["D"]:.2f}'
        return f'{row["score"]:.2f} / {row["errors"]} / {row["catastrophic"]} / {d}'
    labels = ('V5_v14', 'V5_matched', 'jBP50', 'djBP500', 'ML_upper', 'A1', 'A2', 'A3', 'A4', 'A5', 'A5+A6')
    lines = ['# Task 26 Phase 0 实测报告', '',
             f'**{"GO" if go else "NO-GO"}**。十点均分最高的 {winner} 相对 96 桶冻结 V5 为 **{avg:+.2f} 分/H**。', '',
             '## 10 点合成对照', '',
             '每格依次为 Eq.(8) 分 / 信息位错比特 / 信息位 >20b 灾难帧 / 六轨不同终态码字数 D。BP 和 ML 代理没有六轨 D。',
             '同点共用 500 帧规则 LowFour 拓扑及 16-QAM AWGN。种子分别为训练 26261201、选优 26261202、评估 26261203。'
             'V5 使用冻结量化参数和原 `v5.dynamics`，所有 QAIA 臂共用固定 PyTorch V5 随机流，原生 Rust 随机序列未复刻。',
             'ML_upper 是从真值和四路基线候选中按精确成对对数似然择优得到的有限候选噪声代理。精确似然适用于这些候选，穷举 ML 与 BER 上界未验证。', '',
             '| 点 | N/K rw @ SNR | ' + ' | '.join(labels) + ' |',
             '|---|---|' + '|'.join(['---:']*len(labels)) + '|']
    for point, (n, k, rw, snr, _) in zip(p, POINTS):
        entries = [cell(baseline[point][lab] if lab in baseline[point] else result[lab][point]) for lab in labels]
        lines.append(f'| {point} | {n}/{k} rw{rw} @ {snr:.2f} | ' + ' | '.join(entries) + ' |')
    lines.extend(['', '## 机制与同伦', '',
                  '| 臂 | 相对 V5(96) 十点 | 相对 V5(4) 十点 | 高 SNR / 过渡 / 深瀑布 ΔV5(96) |',
                  '|---|---:|---:|---:|'])
    for label in ('A1', 'A2', 'A3', 'A4', 'A4a_only', 'A4b_only', 'A5', 'A5+A6'):
        values = result[label]
        grouped = ' / '.join(f'{mean_delta(values, baseline, group):+.2f}' for group in (high, waterfall, deep))
        lines.append(f'| {label} | {mean_delta(values, baseline, p):+.2f} | '
                     f'{mean_delta(values, baseline, p, "V5_matched"):+.2f} | {grouped} |')
    lines.extend(['', f'A5 热启动启用 {", ".join(doc["arms"]["A5"])}。A2–A4 以相对同桶控制的全板净增益决定是否并入。'
                  'A4a_only 和 A4b_only 使用同一 A4 快照，分别把 HUBO 与多胞体幅度置零后直接推理。', '',
                  '| A4 代表桶 | 选中步 | λ_poly 均值 | λ_hubo 均值 | r_bif 均值 |', '|---|---:|---:|---:|---:|'])
    for i, key in enumerate(KEYS):
        rec = doc['training']['A4'][str(i)]
        schedule = chosen(doc['training']['A4'], str(i))
        lines.append(f'| {key} | {rec["selected"]} | {np.mean(schedule["poly"]):.3f} | '
                     f'{np.mean(schedule["hubo"]):.3f} | {np.mean(schedule["r_bif"]):.3f} |')
    cold = result['A5_cold']
    cold_delta = float(np.mean([cold[x]['score']-result['A5'][x]['score'] for x in deep]))
    a6_delta = float(np.mean([result['A5+A6'][x]['score']-result['A5'][x]['score'] for x in p]))
    a3_high = sum(result['A3'][x]['catastrophic'] for x in high)
    a3_d = float(np.mean([result['A3'][x]['D'] - baseline[x]['V5_matched']['D'] for x in high]))
    total_minutes = sum(seconds for stage, seconds in doc['completed'].items() if stage != 'report') / 60
    reduction_text = f'{reduction:.1%}' if reduction is not None else '不可计算（基线为零）'
    lines.extend(['', f'- P1–P4 灾难帧 {catastrophes} → {left}，降幅 {reduction_text}，'
                  f'均分 {mean_delta(win, baseline, high):+.2f} 分/H。A3 单臂为 {a3_high} 帧，'
                  f'高 SNR D 相对同桶 V5 平均变化 {a3_d:+.3f}。',
                  f'- P5–P7 相对 V5(96) {mean_delta(win, baseline, waterfall):+.2f} 分/H，'
                  f'相对 djBP500 {mean_delta(win, baseline, waterfall, "djBP500"):+.2f} 分/H。',
                  f'- P8–P10 相对 V5(96) {mean_delta(win, baseline, deep):+.2f} 分/H，'
                  f'相对 djBP500 {mean_delta(win, baseline, deep, "djBP500"):+.2f} 分/H，'
                  f'相对 ML_upper {mean_delta(win, baseline, deep, "ML_upper"):+.2f} 分/H。',
                  f'- A5 同伦冷启动相对热启动 {cold_delta:+.2f} 分/H，P8/P9/P10 分别为 ' +
                  ' / '.join(f'{cold[x]["score"]:.2f} vs {result["A5"][x]["score"]:.2f}' for x in deep) + '。',
                  f'- A6 共用 A5 终态，10 → 14 候选的十点均分增量为 {a6_delta:+.2f} 分/H。', '',
                  '## 耗时与验收', '',
                  '| P10 平台 | 每批帧数 | V5 ms/步 | 候选 ms/步 | 倍率 |', '|---|---:|---:|---:|---:|'])
    for platform, item in speed['p10'].items():
        lines.append(f'| {platform} | {item["frames"]} | {item["v5_ms_per_step"]:.3f} | '
                     f'{item["winner_ms_per_step"]:.3f} | {item["ratio"]:.3f}× |')
    wall = speed['gpu_b500_seconds']
    lines.extend(['', f'P10 的 GPU B=500 含终态读出耗时为 V5 {wall["V5_v14"]:.2f} s、{winner} {wall[winner]:.2f} s。'
                  f'用本机 Torch 单线程 CPU 动力学倍率乘简报给出的原生峰值 37.0 s，预计 {estimate:.1f} s。'
                  '该外推尚未经过原生 Rust 实现与部署机复测。', '',
                  '| 验收项 | 结果 |', '|---|---|',
                  f'| 相对冻结 V5 均分 ≥+2.0 | {avg:+.2f}，{"通过" if gates["mean_gain"] else "未达标"} |',
                  f'| P1–P4 灾难帧降幅 ≥50% | {reduction_text}，{"通过" if gates["catastrophic_reduction"] else "未达标"} |',
                  f'| 无显著单点退步 | {", ".join(regressions) if regressions else "未检出"} |',
                  f'| 预计峰值 <65 s | {estimate:.1f} s，{"通过" if gates["projected_online"] else "未达标"} |', '',
                  '单点退步用每点 12,000 次帧级配对 bootstrap，逐点单侧 99.5% 上界低于 0 判为退步。'
                  '同一十点板参与组合选择和验收，统计量仅用于探针诊断。', '',
                  (f'建议 Phase 1 先复验 {winner}，随后对其原生同步单遍实现测时，再决定 Phase 2 是否进入 main_v15.rs。' if go else
                   f'建议暂停 DU-QAIA-V6 的 96 桶扩训与 main_v15.rs。可先在独立拓扑复验 {winner} 的分区收益，'
                   '优先验证高 SNR 灾难帧门槛和深瀑布缺口，再用原生同步单遍实现核实开销。'), '',
                  '训练每桶 360 次 CUDA Graph Adam 更新。OHFM 池每 8 步重新挖掘，90/180/270/360 步快照在独立 3×500 帧选优。'
                  '同伦保留冻结 V5 的其他参数，仅重新初始化 c_ch 和 eta_tr。'
                  'A3 的奇偶违约门控在冻结态计算。奇偶位取带上一拍偏置的信道场。',
                  'V5 骨架和新增参数同时训练。A1–A4 的分差反映机制加热启动微调的合计变化。'
                  'A4 置零实验与 A6 读出实验固定已选参数。',
                  '断点复用已完成的训练桶和评估点。中断时尚未训练完的桶会重跑，90 步快照用于选优。', '',
                  f'各阶段成功运行合计 {total_minutes:.1f} 分钟。训练臂超过简报的单阶段 3–6 分钟目标，'
                  '保留了完整训练和选优预算。', '',
                  '阶段墙钟（秒） ' + ' / '.join(f'{s} {sec:.1f}' for s, sec in doc['completed'].items() if s != 'report') + '。'])
    REPORT.write_text('\n'.join(lines)+'\n', encoding='utf-8')
    say(f'{"GO" if go else "NO-GO"} | {winner} {avg:+.2f}/H | high catastrophes {catastrophes}->{left} | {estimate:.1f}s')


if __name__ == '__main__':
    main()
