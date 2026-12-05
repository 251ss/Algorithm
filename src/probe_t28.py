"""Task 28 Phase 0. Synthetic QAIA probes with one durable stage at a time."""
from __future__ import annotations

import argparse
import base64
import gc
import json
import math
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from probe_t26 import (B, CUDA, EVAL_SEED, KEYS, POINTS, SELECT_SEED, STEPS, TRACKS, TRAIN_SEED,
                       LowFour, case_at, eq8_score, exclusive, graph_of, joint_bp, measure,
                       paired_upper, params_tensor, qam, readout, row_product, say, tensors,
                       topology, v4, v5)
from probe_t27 import (BASES, EXTRA as T27, NAMES, REGIONS, dual_excluding, extra_draws,
                       track_slice, validate_panel)
from task25 import generate_pool, mining

STATE = v5.WEIGHTS / 'task28_probe.json'
REPORT = v5.WEIGHTS / 'TASK28_PROBE_REPORT.md'
BASELINE = v5.WEIGHTS / 'task26_probe.json'
STAGES = ('baselines', 'M1', 'M2', 'M3', 'M4', 'timing', 'report')
ARMS = ('M1', 'M2', 'M3_warm', 'M3_cold', 'M4')
CLIFF_SEED = 26261204
CLIFF_POINTS = ((648, 324, 9, 8.00, 2), (648, 324, 8, 7.60, 2),
                (1296, 648, 9, 7.60, 2), (1296, 972, 7, 11.50, None))
CLIFF = tuple(f'C{i}' for i in range(1, 5))
REFRESH, WINNER_TAU = 8, .015
WARM_STEPS, COLD_STEPS = (120, 240, 360, 480), (180, 360, 540, 720)
XRAY = (14, 19, 24, 29, 39, 49)


def save(doc):
    tmp = STATE.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(doc, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    tmp.replace(STATE)


def load_state():
    if STATE.exists():
        doc = json.loads(STATE.read_text(encoding='utf-8'))
        validate_panel(doc)
        if doc['cliff_seed'] != CLIFF_SEED or doc['cliff_points'] != list(map(list, CLIFF_POINTS)):
            raise ValueError('Task 28 cliff panel does not match checkpoint')
        return doc
    old = json.loads(BASELINE.read_text(encoding='utf-8'))
    validate_panel(old)
    for name, (_, k, _, _, _) in zip(NAMES, POINTS, strict=True):
        for model, row in old['results']['baselines'][name].items():
            if row['score'] != eq8_score(row['errors'], B, k):
                raise ValueError(f'Task 26 score mismatch at {name}/{model}')
            if model != 'ML_upper':
                err = row['frame_errors']
                if (len(err), sum(err), sum(e > 20 for e in err)) != (B, row['errors'], row['catastrophic']):
                    raise ValueError(f'Task 26 paired-frame counts mismatch at {name}/{model}')
    return dict(seeds=old['seeds'], frames=B, points=old['points'], baseline_source=BASELINE.name,
                cliff_seed=CLIFF_SEED, cliff_points=list(map(list, CLIFF_POINTS)),
                results={'baselines': old['results']['baselines'], 'cliff_baselines': {}},
                training={}, arms={}, completed={})


def low_cycle(m, k, degree, width, rng, candidates=12):
    """Greedily place each column in distinct rows with exact residual capacities."""
    if m * width != k * degree or not 0 < degree <= m:
        raise ValueError('infeasible regular degree profile')
    rows = np.empty((m, width), dtype=np.int64)
    capacity = np.full(m, width, dtype=np.int32)
    overlap = np.zeros((m, m), dtype=np.int16)
    for col in range(k):
        # A row needing one socket in every remaining column must be included now.
        chosen = list(np.flatnonzero(capacity == k - col))
        available = capacity.copy()
        available[chosen] = 0
        penalty = overlap[chosen].sum(axis=0, dtype=np.int32)
        while len(chosen) < degree:
            active = np.flatnonzero(available)
            pick = rng.choice(active, min(candidates, len(active)), replace=False)
            # Each prior common column between two rows closes one new 4-cycle.
            row = pick[np.argmin(penalty[pick] * (width + 1) - available[pick])]
            chosen.append(row)
            available[row] = 0
            penalty += overlap[row]
        rows[chosen, width - capacity[chosen]] = col
        capacity[chosen] -= 1
        overlap[np.ix_(chosen, chosen)] += 1
    if capacity.any() or not np.all(np.bincount(rows.ravel(), minlength=k) == degree):
        raise RuntimeError('regular graph socket count mismatch')
    a, b = np.triu_indices(width, 1)
    _, shared = np.unique(rows[:, a] * k + rows[:, b], return_counts=True)
    cycles = int((shared * (shared - 1) // 2).sum())
    return rows, cycles


def cliff_case(point):
    n, k, rw, snr, _ = point
    return case_at(low_cycle, n, k, rw, snr, CLIFF_SEED)


def load_bank():
    bank = v5.loads(v5.WEIGHTS / 'params_v14.json')
    if bank['use_post']:
        raise ValueError('expected the frozen V5 ten-candidate readout')
    return {(row['N'], row['K'], row['band'], row['snr_band']):
            v5.decode_bucket(base64.b64decode(row['encoded'])) for row in bank['configs']}


def fmt_scores(values):
    return ' | '.join(f'{name} {row["score"]:.2f}/{row["errors"]}/{row["catastrophic"]}'
                      for name, row in values.items())


def baselines(doc, weights):
    from probe_t26 import decode as decode_frozen

    table = doc['results']['cliff_baselines']
    geometry = doc.setdefault('cliff_geometry', {})
    for name, point in zip(CLIFF, CLIFF_POINTS, strict=True):
        if name in table:
            continue
        n, k, rw, snr, _ = point
        case = cliff_case(point)
        _, row_weights, degrees, cycles, *_ = case['data']
        geometry[name] = dict(c4=cycles, rw=int(row_weights[0]), d_info=int(degrees[0]))
        # BP is called only for the synthetic benchmarks. QAIA never consumes their outputs.
        pred, distinct = decode_frozen(case, weights[v4.choose_config(n, k, rw, snr)])
        scores, gaps, errors = {}, [], []
        scores['V5_v14'], gap, err = measure(pred, case, distinct)
        gaps.append(gap)
        errors.append(err)
        for tag, steps, damp in (('jBP50', 50, 0.), ('djBP500', 500, .5)):
            pred, _ = joint_bp(case, steps, damp, CUDA)
            scores[tag], gap, err = measure(torch.as_tensor(pred, device=CUDA), case)
            gaps.append(gap)
            errors.append(err)
        gap, winner = torch.stack(gaps).min(0)
        vals = (torch.stack(errors)[winner, torch.arange(B, device=CUDA)] * (gap <= 1e-9)).tolist()
        scores['ML_upper'] = dict(score=eq8_score(sum(vals), B, k), errors=sum(vals),
                                  catastrophic=sum(e > 20 for e in vals), D=None, frame_errors=vals)
        table[name] = scores
        save(doc)
        say(f'{name} c4={cycles} rw={rw} d_info={degrees[0]} | {fmt_scores(scores)}')


# QAIA recurrence. T27's H1/H3 formulas and V5's arithmetic order are preserved at zero residual.
FEATURES = {
    'check': ('P', 'e_m', 'parity_confidence', 'susceptibility', 'phi_row', 'time'),
    'node': ('u_saturation', 'susceptibility', 'channel_confidence', 'channel_state', 'check_state',
             'channel_check', 'phi', 'phi_z', 'speed', 'Z_fail', 'time'),
}
OUTPUTS = {'check': ('lambda', 'FE_denominator', 'alpha'),
           'node': ('xi', 'TAP', 'channel', 'transverse', 'dt', 'mu')}
NETWORKS = {'check': (6, 10, 3), 'node': (11, 16, 6)}
CAP = dict(inv_ucap=(0., .35, 0.))
LIMITS = {
    'M1': T27['H1'] | T27['H3'] | dict(w_u_qam=(0., 1., 0.)),
    'M2': CAP,
    'M3': T27['H1'] | CAP | dict(w_fe=(0., .8, 0.), eps_fe=(.05, .5, .15),
                                 p_chi=(.25, 1.5, 1.), g_nl=(0., 2., 0.), c_nl=(0., 4., 1.)),
}
# In M3 the H1 contribution is the HVP alone. QAM blending belongs to M1.
LIMITS['M3'].pop('w_qam')
SCALARS = ('c_mix', 'sigma_z0')


def limits_for(mechanisms):
    return {name: bounds for arm in mechanisms for name, bounds in LIMITS[arm].items()}


def cold_start(seg):
    line = lambda a, b: np.linspace(a, b, STEPS, dtype=np.float32)
    return v5.upgrade(v4.baseline(beta=line(.2, .75), mu=line(.65, .55), dt=line(.25, .25),
                                  c_ch=line(.9, .9), lambda0=line(.85, .85), gamma_tap=line(.45, .45),
                                  eta_tr=line(0., 0.), q_qam=line(.35, .90)), seg)


def trainable(start, mechanisms, cold):
    base = v5.Model(start).to(CUDA)
    limits = limits_for(mechanisms)
    added = torch.nn.ParameterDict({name: torch.nn.Parameter(torch.full(
        () if name in SCALARS else (STEPS,), .15 if cold and name == 'w_fe' else init, device=CUDA))
        for name, (_, _, init) in limits.items()})
    nets = torch.nn.ParameterDict()
    if 'M2' in mechanisms:
        for name, (d_in, hidden, d_out) in NETWORKS.items():
            first, last = torch.nn.Linear(d_in, hidden), torch.nn.Linear(hidden, d_out)
            nets.update({f'{name}_w1': first.weight, f'{name}_b1': first.bias,
                         f'{name}_w2': torch.nn.Parameter(torch.zeros_like(last.weight)),
                         f'{name}_b2': torch.nn.Parameter(torch.zeros_like(last.bias))})
    nets.to(CUDA)
    frozen = params_tensor(start, CUDA)
    with torch.no_grad():
        origin = base.effective()

    def effective():
        # Subtract identical transformed values first, so even the float32 start is exact.
        return ({name: frozen[name] + (value - origin[name]) for name, value in base.effective().items()}
                | {name: value.clamp(*limits[name][:2]) for name, value in added.items()} | dict(nets))

    return base, added, nets, effective


def mlp(features, p, name, sensitivities):
    w1, b1, w2, b2 = (p[f'{name}_{suffix}'] for suffix in ('w1', 'b1', 'w2', 'b2'))
    hidden = F.linear(torch.stack(features, -1), w1, b1).tanh()
    output = F.linear(hidden, w2, b2).tanh()
    if sensitivities is not None:
        # Deterministic subsample across rows/nodes and tracks on an independent validation case.
        h = hidden.flatten(0, 1)[::31]
        y = output.flatten(0, 1)[::31]
        jac = ((w2 * (1 - h.square())[:, None, :]) @ w1) * (1 - y.square())[..., None]
        sensitivities[name].append(jac.abs().mean(0))
    return output.unbind(-1)


def row_edges(sr, a_scale, lam, lam_f, parity, g, fe):
    a = (a_scale[..., None] * exclusive(sr)).clamp(-.99999, .99999)
    at = 2. * a.atanh()
    f = lam_f[..., None] * at
    if fe:
        f = (1 - g['w_fe']) * f + (g['w_fe'] * lam)[..., None] * (
            2. * a / (1 + parity).clamp_min(g['eps_fe'])[..., None])
    spin2 = sr * sr
    chi = 1. - spin2
    if fe:
        # This is chi**p_chi for chi>0, with exact chi at p_chi=1 and a finite derivative at chi=0.
        chi = chi * chi.clamp_min(1e-12).pow(g['p_chi'] - 1.)
    rho = torch.where(a.abs() <= 1e-3, 2. + (2. / 3.) * a * a,
                      (at.abs() / a.abs().clamp_min(1e-3)).clamp(2., 16.))
    q = dual_excluding(spin2, chi * rho)
    denom = 1. - a * a
    return f, (lam * a_scale).square()[..., None] / denom.clamp_min(.02) * q, denom


def dynamics(L, ell, delta, geo, p, draws, mechanisms, *, training=False, collect=(), sensitivities=None):
    """Fifty frozen-state updates. Edge tensors are only algebraic row-scan scratch."""
    m1, m2, fe = (name in mechanisms for name in ('M1', 'M2', 'M3'))
    hvp, soft_cap = m1 or fe, m2 or fe
    rows, weights, degree, info, par = geo
    b, k = len(L), len(info)
    m, width = rows.shape
    bs = b * TRACKS
    L, ell, delta = (x.repeat_interleave(TRACKS, 0) for x in (L, ell, delta))
    li, lp = L.index_select(1, info), L.index_select(1, par)
    rms = (L.square().mean(1, keepdim=True) + 1e-6).sqrt()
    zu, zv, ze, zh, zp, zn, zc = draws[:7]
    conf = (p['kappa0'] * li.abs()).tanh()
    low = p['pert_floor'] + (1 - p['pert_floor']) * (1 - conf.square())
    u = p['c0'] * li + p['sigma_u0'] * rms * low * (.35 + 1.65 * (1 - conf)) * torch.where(zu < 0, -1., 1.)
    v = p['sigma_v0'] * rms * zv
    zero = torch.zeros_like(li)
    em = (p['sigma_em0'] * ze).exp().clamp(.2, 8.)
    cp = (p['kappa0'] * lp.abs()).tanh()
    hp = p['sigma_hp0'] * (p['pert_floor'] + (1 - p['pert_floor']) * (1 - cp.square())) * zp
    ni = p['sigma_h0'] * low * zh
    zeros_row = torch.zeros_like(em)
    z = zeros_row
    if m1:
        mix, z_row, z_node = draws[7:]
        scale = 1. + p['c_mix'] * mix
        ni, hp, z = ni * scale, hp * scale, (p['sigma_z0'] * scale * z_row).clamp(-1.5, 2.)
    if m1 or m2:
        pe = (-lp.abs()).sigmoid()
        mean_e = pe.sum(-1, keepdim=True)
        std_e = (1. + (pe * (1. - pe)).sum(-1, keepdim=True)).sqrt()
        gate_par = (3. * lp).tanh() if training else torch.where(lp < 0, -1., 1.)
    state = (u, v, zero, zero, zero, zero, em, zero, ni, hp, z)
    bscale, lscale, tscale, cscale = [(p[name] * delta).exp() for name in ('beta_snr', 'lam_snr', 'tap_snr', 'ch_snr')]
    flat = rows.flatten()
    inv_w = (rows < k).sum(-1).clamp_min(1).reciprocal()
    inv_d = degree.clamp_min(1).reciprocal()
    log_d = degree.clamp_min(1).log()
    lrow = p['lambda0'][:, None] * (p['eta_rw'][:, None] * (weights - 7.)).exp()
    ds = (-p['gamma_deg'][:, None] * log_d).exp()
    dts = (-p['gamma_tap_deg'][:, None] * log_d).exp()
    rchk = p['delta_chk'].exp()
    curves = (*v5.CURVES, *(name for name in limits_for(mechanisms) if name not in SCALARS))

    def gather(x, fill=0.):
        return F.pad(x, (0, 1), value=fill).index_select(1, flat).reshape(bs, m, width)

    def scatter(*edge_terms):
        stack = torch.stack(edge_terms).reshape(len(edge_terms), bs, m * width)
        return L.new_zeros((len(edge_terms), bs, k + 1)).index_add_(2, flat, stack)[..., :k].unbind(0)

    def step(t, u, v, avg, ef, g2, prev, em, phi_prev, ni, hp, z):
        g = {name: p[name][t] for name in curves}
        mou = min(1., max(0., (38 - t) / 8.))
        env = min(1., (46 - t) / 8.) if m1 and 8 <= t < 46 else 0.
        beta = g['beta'] * bscale
        x = beta * (u + g['eta_nag'] * v)
        x_chk = rchk[t] * x
        cap_denom = 1.
        if soft_cap:
            cap_denom = 1 + g['inv_ucap'] * x_chk.abs()
            x_chk = x_chk / cap_denom
        spin, chk = x.clamp(-12, 12).tanh(), x_chk.clamp(-12, 12).tanh()
        if m2 or env:
            gate_node = (6. * x).tanh() if training else torch.where(x < 0, -1., 1.)
            row_data = torch.stack((F.pad(chk, (0, 1), value=1.), F.pad(phi_prev, (0, 1)),
                                    F.pad(gate_node, (0, 1), value=1.)))
            sr, phi_old, signs = row_data.index_select(2, flat).reshape(3, bs, m, width).unbind(0)
            z_fail = (.5 * (1. - gate_par * row_product(signs))).sum(-1, keepdim=True)
            z_fail = (z_fail - mean_e) / std_e
            phi_row = phi_old.sum(-1) * inv_w
        else:
            sr = gather(chk, 1.)
            phi_row = gather(phi_prev).sum(-1) * inv_w
        product = row_product(sr)
        alpha = g['alpha_loggap']
        hpar = (alpha * product).clamp(-.99995, .99995).atanh()
        ext = prev
        if m1:
            w = g['w_u_qam']
            ext = (1 - w) * prev + w * (u - li)
        hinfo = (g['c_ext_qam'] * ext).clamp(-18, 18)
        lt = qam(L, ell, torch.cat((hinfo, hpar), 1), g['q_qam'])
        lt_par = lt.index_select(1, par)
        sch = (.5 * (lt_par + mou * hp)).clamp(-14, 14).tanh()
        parity = sch * product
        f_m = .5 * (1 - parity)
        arg = g['k_cac'] * (1 - em) + g['k_cac_hp'] * (em - parity)
        arg = arg + (g['k_nb_sat'] * (1 - f_m) + g['k_nb_unsat'] * f_m) * phi_row
        if mou:
            arg = arg + g['sig_chk_log'] * f_m * zc[t]
        if m1:
            arg = arg + g['c_z'] * z
            z = (g['rho_z'] * z + g['eta_z'] * (f_m - pe - g['tau_z'])).clamp(-1.5, 2.)
        lam = lrow[t] * lscale * arg.clamp(-2.2, 2.2).exp()
        diag = sensitivities if t in XRAY else None
        if m2:
            time_coord = 2. * t / 49. - 1.
            o_lam, o_fe, o_alpha = mlp((parity, em, (.2 * lt_par.abs()).tanh(),
                                      (1 - sr.square()).mean(-1), phi_row,
                                      torch.full_like(parity, time_coord)), p, 'check', diag)
            lam = lam * (1.2 * o_lam).exp()
            asym = 1. + .4 * o_fe * parity
            alpha = (alpha + .08 * (1. - alpha) * o_alpha).clamp(.5, .99998)
        a_scale = alpha * sch
        lam_f = lam * (1 - g['omega'] * parity) / (1 + g['tau'] * parity)
        f, gam_edge, denom = row_edges(sr, a_scale, lam, lam_f, parity, g, fe)
        if m2:
            f = f / asym[..., None]
        agg, gam, frust = scatter(f, gam_edge, f_m[..., None].expand_as(f))
        phi = frust * inv_d
        tap = g['gamma_tap'] * tscale * bscale * rchk[t] * dts[t] * gam * avg
        pre = (1 + g['c_pre_log'] * gam).clamp_min(1e-6).sqrt()
        agg_scaled = ds[t] * agg
        echo = g['g_nl'] * agg * (g['c_nl'] * gam).tanh() if fe else 0.
        ceff = (agg_scaled - tap) / pre
        if fe:
            ceff = ceff - echo
        lt_info = lt.index_select(1, info)
        s2 = spin.square()
        dt, mu = g['dt'], g['mu']
        if m2:
            ut = u.tanh()
            relative = phi - phi.mean(-1, keepdim=True)
            std = phi.std(-1, correction=0, keepdim=True)
            z_phi = (relative / (std + .05)).clamp(-4., 4.) * .25
            o_xi, o_tap, o_ch, o_tr, o_dt, o_mu = mlp((
                (.12 * u.abs()).tanh(), 1. - s2, (.20 * lt_info.abs()).tanh(),
                (.20 * lt_info * ut).tanh(), (.15 * ceff * ut).tanh(),
                (.15 * lt_info * ceff.tanh()).tanh(), phi, z_phi, (.25 * v.abs()).tanh(),
                (.30 * z_fail).tanh().expand_as(u), torch.full_like(u, time_coord)), p, 'node', diag)
            ceff = (agg_scaled - tap * o_tap.exp()) / pre
            if fe:
                ceff = ceff - echo
            dt = dt * o_dt.exp()
            # Equivalent to sigmoid(logit(mu) + 1.5*o_mu), with exact float32 identity at zero.
            odds_shift = (1.5 * o_mu).expm1()
            mu = mu + mu * (1 - mu) * odds_shift / (1 + mu * odds_shift)
        csfc = ceff + g['k_sfc'] * (ceff - ef)
        kappa = torch.where(spin * csfc >= 0, g['kappa_gate'], g['kappa_opp'])
        check = (1 - kappa * s2) * csfc
        if m2:
            check = check * o_xi.exp()
        if m1:
            fresh = (g['c_ext_qam'] * check).clamp(-18, 18)
            fresh_info = qam(L, ell, torch.cat((fresh, hpar), 1), g['q_qam']).index_select(1, info)
            lt_info = lt_info + g['w_qam'] * (fresh_info - lt_info)
        channel = g['c_ch'] * cscale * (1 - g['rho_ch'] * s2) * lt_info
        transverse = g['eta_tr']
        escape = 0.
        if m2:
            channel = channel * (1.2 * o_ch).exp()
            transverse = transverse + 2. * o_tr
        if m1:
            relative = phi - phi.mean(-1, keepdim=True)
            transverse = transverse + g['eta_pin'] * (-relative).relu()
            if env:
                fail = (2. * (z_fail - 2.5)).sigmoid() * env
                affected = fail * relative.relu()
                transverse = transverse - g['eta_melt_tr'] * affected
                channel = channel * (-g['c_melt_ch'] * affected).exp()
                escape = g['c_esc'] * fail * phi.relu() * rms * z_node[t - 8]
        # Keep the original multiplication order for the V5 transverse term.
        force = channel + transverse * spin * (1. - .99 * s2).sqrt() + check - u
        if hvp:
            direction = g['c_f'] * force + g['c_v'] * v
            tangent = beta * rchk[t] * (1. - chk.square() + g['eps_hvp']) * (direction / 8.).tanh() * 8.
            if soft_cap:
                tangent = tangent / cap_denom.square()
            coeff = dual_excluding(sr, gather(tangent))
            # Analytic exclusion-product JVP, with the Task 27 self-echo subtraction.
            factor = 2. * lam_f * a_scale
            if m2:
                factor = factor / asym
            jvp, = scatter(factor[..., None] / denom.clamp_min(.04) * coeff)
            cav = (ds[t] * jvp - g['gamma_hvp_echo'] * gam * chk) / pre
            force = force + g['eta_hvp'] * cav.clamp(-18., 18.)
        if m1:
            force = force + escape
        if mou:
            channel_gate = mou * g['g_low'] * (1 - (p['kappa_ch'] * lt_info.abs()).tanh().square())
            rnd = rms * zn[t]
            ni = mou * (g['rho_ou'] * ni + g['sig_ou'] * phi * rnd)
            hp = mou * g['rho_hp'] * hp
            force = force - channel * channel_gate + g['c_ou'] * mou * ni
            force = force + (g['sig_base_log'] + g['sig_frust_log'] * phi + g['sig_unc_log'] * (1 - s2)) * rnd
        else:
            ni, hp = zero, zeros_row
        g2 = g['rho_rms'] * g2 + (1 - g['rho_rms']) * force.square()
        v = mu * v + dt * force / (1 + g['c_rms_log'] * g2).clamp_min(1e-6).sqrt()
        return (u + v, v, g['ema'] * avg + (1 - g['ema']) * chk,
                g['rho_sfc'] * ef + (1 - g['rho_sfc']) * ceff, g2, check,
                g['rho_cac'] * em + (1 - g['rho_cac']) * parity, phi, ni, hp, z)

    trace = []
    for t in range(STEPS):
        state = checkpoint(step, t, *state, use_reentrant=False, preserve_rng_state=False) if training else step(t, *state)
        if t in collect:
            trace.append(state[0].reshape(b, TRACKS, k))
    return state[0].reshape(b, TRACKS, k), trace


def draws_for(L, k, m, mechanisms, gen, extra_gen):
    draws = v5.random_draws(L, k, m, gen)
    return draws + extra_draws(L, k, m, extra_gen) if 'M1' in mechanisms else draws


@torch.no_grad()
def identity(key, builder, start, p, mechanisms):
    n, k, band, seg = key
    lo, hi = v4.seg_range(k/n, seg)
    case = case_at(builder, n, k, int(band[2:]), (lo+hi) / 2., SELECT_SEED)
    L, ell, delta, geo = tensors(case, CUDA)
    L, ell, delta = L[:64], ell[:64], delta[:64]
    gen = torch.Generator(device=CUDA).manual_seed(SELECT_SEED + 17)
    extra_gen = torch.Generator(device=CUDA).manual_seed(SELECT_SEED + 101)
    draws = draws_for(L, k, n-k, mechanisms, gen, extra_gen)
    # Non-deterministic CUDA scatter order by itself can separate V5 from a repeat of V5.
    old = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        ref, trace = v5.dynamics(L, ell, delta, *geo, params_tensor(start, CUDA), draws[:7], collect=STEPS)
        new, first = dynamics(L, ell, delta, geo, p, draws, mechanisms, collect=(0,))
        first_diff = float((trace[0] - first[0]).abs().max())
        terminal_diff = float((ref - new).abs().max())
        truth = torch.as_tensor(case['data'][-1][:64], device=CUDA)
        errors = [int((readout(u, ell, geo[0])[0] != truth).sum()) for u in (ref, new)]
        score_diff = eq8_score(errors[1], 64, k) - eq8_score(errors[0], 64, k)
        say(f'  {key} Step-0 B=64 initial={first_diff:.8g} terminal={terminal_diff:.8g} score={score_diff:.8g}')
        if (first_diff, terminal_diff, score_diff) != (0., 0., 0.):
            raise RuntimeError(f'{mechanisms} failed exact V5 identity for {key}')
        return dict(frames=64, initial_max=first_diff, terminal_max=terminal_diff,
                    score_diff=score_diff, errors=errors)
    finally:
        torch.use_deterministic_algorithms(old)



# Training and checkpoint selection.
@torch.no_grad()
def capture_forward(inputs, geo, p, draws, mechanisms):
    buffers = tuple(tuple(x.clone() for x in group) for group in (inputs, geo, draws))
    params = {name: value.detach().clone() for name, value in p.items()}
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        u, _ = dynamics(*buffers[0], buffers[1], params, buffers[2], mechanisms)

    def replay(inputs, geo, draws, p):
        for before, after in zip(buffers, (inputs, geo, draws), strict=True):
            for dst, src in zip(before, after, strict=True):
                dst.copy_(src)
        if p is not None:
            for name, value in p.items():
                params[name].copy_(value)
        graph.replay()
        return u

    return replay


def training_pool(key, builder):
    n, k, _, _ = key
    rng = np.random.default_rng(np.random.SeedSequence([TRAIN_SEED, v4.KEYS.index(key)]))
    # Alternating these pairs gives each family exactly half the Adam updates.
    def avoid_cycles(m, k, degree, width, rng):
        return low_cycle(m, k, degree, width, rng, candidates=2)

    raw = [topology(key[:3], rng, family, False) for _ in range(8) for family in (builder, avoid_cycles)]
    cycles = [row[3] for row in raw]
    return [graph_of(*row[:3], k, CUDA) for row in raw], dict(LowFour=cycles[::2], low_cycle=cycles[1::2])


def train(key, builder, frozen, mechanisms, cold, record, persist):
    n, k, _, seg = key
    pool, batch = (512, 24) if seg == 'high' else (256, 20)
    snapshots = COLD_STEPS if cold else WARM_STEPS
    steps = snapshots[-1]
    resumed = record.get('optimizer_checkpoint')
    begin = resumed['updates'] if resumed else 0
    seed = TRAIN_SEED + v4.KEYS.index(key)
    torch.manual_seed(seed)
    if 'step0' not in record:
        if cold and len(mechanisms) == 1:
            record['step0'] = dict(exempt='M3_cold')
        else:
            _, _, _, zero_effective = trainable(frozen, mechanisms, False)
            record['step0'] = identity(key, builder, frozen, zero_effective(), mechanisms)
            if cold:
                record['step0']['scope'] = 'zero-residual fusion before applying the selected cold schedule'
            del zero_effective
        persist()
    torch.manual_seed(seed)
    base, added, nets, effective = trainable(cold_start(seg) if cold else frozen, mechanisms, cold)
    geos, record['training_c4'] = training_pool(key, builder)
    limits = limits_for(mechanisms)
    levels = torch.as_tensor(v4.sd._PAM4_LEVELS, dtype=torch.float32, device=CUDA)
    rates = [(.002, .0002) if cold else (.001, .0001), (.003, .0003)]
    groups = [base.raw, added]
    if len(nets):
        rates.append((.003, .0003))
        groups.append(nets)
    rates = [list(x) for x in rates]
    lrs = [torch.tensor(a, device=CUDA) for a, _ in rates]
    opt = torch.optim.Adam([dict(params=group.parameters(), lr=lr) for group, lr in zip(groups, lrs, strict=True)],
                           fused=True, capturable=True)
    parameters = [p for group in groups for p in group.parameters()]
    stats = torch.zeros(4, device=CUDA, dtype=torch.int64)
    mine = None
    if resumed:
        with torch.no_grad():
            stats.copy_(torch.as_tensor(resumed['mining'], device=CUDA))
            for p, (raw, avg, avg_sq) in zip(parameters, resumed['adam'], strict=True):
                p.copy_(p.new_tensor(raw))
                opt.state[p] = dict(step=p.new_tensor(float(begin)), exp_avg=p.new_tensor(avg),
                                    exp_avg_sq=p.new_tensor(avg_sq))
        say(f'  {key} restoring Adam and OHFM at {begin}/{steps}')

    @torch.no_grad()
    def replenish(update):
        nonlocal mine
        block = update // REFRESH
        frame_seed = seed + 20_000 + block * 1000
        torch.manual_seed(frame_seed)
        gen = torch.Generator(device=CUDA).manual_seed(frame_seed + 17)
        extra_gen = torch.Generator(device=CUDA).manual_seed(frame_seed + 101)
        geo = geos[block % len(geos)]
        L, ell, truth, snr = generate_pool(pool, n, k, geo[0], v4.seg_range(k/n, seg), levels)
        delta = ((snr - v4.SNR_MID[v4.rate_index(k/n)]) * .5).clamp(-2, 2)
        draws = draws_for(L, k, n-k, mechanisms, gen, extra_gen)
        p = effective()
        terminal = []
        for i in range(0, pool, 64):
            sl = slice(i, i + 64)
            dr = track_slice(draws, slice(i*TRACKS, (i+64)*TRACKS))
            inputs = (L[sl], ell[sl], delta[sl])
            if mine is None:
                mine = capture_forward(inputs, geo, p, dr, mechanisms)
            terminal.append(mine(inputs, geo, dr, p if i == 0 else None).clone())
        pick, valid, counts = mining(torch.cat(terminal), truth, ell, geo[0], batch)
        stats.add_(counts)
        tracks = (pick[:, None] * TRACKS + torch.arange(TRACKS, device=CUDA)).flatten()
        chosen = tuple(x.index_select(0 if x.ndim == 2 else 1, tracks) for x in draws)
        return (L[pick], ell[pick], delta[pick], truth[pick], valid), geo, chosen

    started = time.perf_counter()
    if begin < steps:
        data, geo, draws = replenish(begin)
        # Graph replay changes the static geometry in place. Keep the training pool read-only.
        static = data, tuple(x.clone() for x in geo), draws

    def update():
        (L, ell, delta, info, valid), geo, draws = static
        opt.zero_grad(set_to_none=False)
        _, trace = dynamics(L, ell, delta, geo, effective(), draws, mechanisms, training=True,
                            collect=tuple(range(STEPS - 4, STEPS)))
        winner = 0.
        for weight, u in zip((.04, .06, .10, .80), trace, strict=True):
            signed = u * (1. - 2. * info[:, None])
            ber = (.75 * torch.sigmoid(-4. * signed) + .25 * torch.sigmoid(-1.5 * signed)).mean(-1)
            winner = winner + weight * WINNER_TAU * (math.log(TRACKS) - torch.logsumexp(-ber / WINNER_TAU, dim=1))
        loss = (1e-4 + (winner * valid).sum() / valid.sum().clamp_min(1)).log()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 5.)
        opt.step()
        base.project()
        with torch.no_grad():
            for name, p in added.items():
                p.clamp_(*limits[name][:2])
        return loss.detach()

    def set_lr(i):
        for lr, (a, z) in zip(lrs, rates, strict=True):
            lr.fill_(z + .5 * (a-z) * (1 + math.cos(math.pi * i / (steps-1))))

    @torch.no_grad()
    def save_adam(count):
        record['optimizer_checkpoint'] = dict(updates=count, mining=stats.tolist(), adam=[
            [p.tolist(), opt.state[p]['exp_avg'].tolist(), opt.state[p]['exp_avg_sq'].tolist()]
            for p in parameters])
        persist()

    captured = None
    if begin < steps:
        set_lr(begin)
        warm = torch.cuda.Stream()
        warm.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warm):
            first = update()  # This warmup is an actual, counted Adam update.
        torch.cuda.current_stream().wait_stream(warm)
        first = float(first)
        if not math.isfinite(first):
            raise RuntimeError(f'{mechanisms}/{key} nonfinite loss at update {begin+1}')
        record.setdefault('first_loss', first)
        captured = torch.cuda.CUDAGraph()
        with torch.cuda.graph(captured):
            loss = update()
        say(f'  {key} CUDA Graph Adam, c4={record["training_c4"]} | {time.perf_counter()-started:.1f}s')
        # A cold snapshot can fall inside an OHFM block. Resume just before that block.
        checkpoint_steps = {(s // REFRESH) * REFRESH for s in snapshots}
        for i in range(begin + 1, steps):
            if i % REFRESH == 0:
                for before, after in zip(static, replenish(i), strict=True):
                    for dst, src in zip(before, after, strict=True):
                        dst.copy_(src)
            set_lr(i)
            captured.replay()
            count = i + 1
            if count in snapshots:
                last = float(loss)
                if not math.isfinite(last):
                    raise RuntimeError(f'{mechanisms}/{key} nonfinite loss at update {count}')
                with torch.no_grad():
                    p = effective()
                    if not torch.stack([x.isfinite().all() for x in p.values()]).all().item():
                        raise RuntimeError(f'{mechanisms}/{key} nonfinite checkpoint at update {count}')
                    record['snapshots'][str(count)] = {name: x.tolist() for name, x in p.items()}
                record['last_loss'] = last
                say(f'  {key} Adam {count}/{steps} loss {last:.5f} | {time.perf_counter()-started:.1f}s')
                if count not in checkpoint_steps:
                    persist()
            if count in checkpoint_steps:
                if not all(int(opt.state[p]['step']) == count for p in parameters):
                    raise RuntimeError(f'{mechanisms}/{key} Adam update counter mismatch at {count}')
                save_adam(count)
    if set(record['snapshots']) != set(map(str, snapshots)):
        raise RuntimeError(f'{mechanisms}/{key} missing checkpoint snapshots')
    record.pop('optimizer_checkpoint', None)
    names = ('positive_gap_failures', 'correct_low_margin_fill', 'excluded_negative_gap', 'masked_slots')
    return dict(updates=steps, graph=True, seconds=time.perf_counter()-started, pool=pool, batch=batch,
                refresh=REFRESH, tau=WINNER_TAU, lr=rates, cold=cold,
                ohfm=dict(zip(names, stats.tolist(), strict=True)))


@torch.no_grad()
def decode(case, params, mechanisms, seed, *, device=CUDA, chunk=32, cache=None, xray=False):
    L, ell, delta, geo = tensors(case, device)
    k, m = len(geo[3]), len(geo[4])
    p = params_tensor(params, device)
    gen = torch.Generator(device=device).manual_seed(seed + 17)
    extra_gen = torch.Generator(device=device).manual_seed(seed + 101)
    output = []
    series = []
    collect = tuple(step for t in XRAY for step in (t-1, t)) if xray else ()
    for start in range(0, len(L), chunk):
        sl = slice(start, start + chunk)
        inputs = (L[sl], ell[sl], delta[sl])
        draws = draws_for(inputs[0], k, m, mechanisms, gen, extra_gen)
        if not mechanisms:
            u, states = v5.dynamics(*inputs, *geo, p, draws[:7], collect=STEPS if xray else 0)
            trace = [states[t] for t in collect]
        elif cache is None:
            u, trace = dynamics(*inputs, geo, p, draws, mechanisms, collect=collect)
        else:
            size = len(inputs[0])
            if size not in cache:
                cache[size] = capture_forward(inputs, geo, p, draws, mechanisms)
            u = cache[size](inputs, geo, draws, p if start == 0 or size != chunk else None)
            trace = []
        output.append(readout(u, inputs[1], geo[0]))
        if xray:
            truth = torch.as_tensor(case['data'][-1][sl], device=device)
            values = []
            for prev, state in zip(trace[::2], trace[1::2], strict=True):
                wrong = (state < 0) != truth[:, None]
                before = (prev < 0) != truth[:, None]
                flipped = before != wrong
                mag = state.abs()
                values.append(torch.stack((before.sum(), wrong.sum(), wrong.sum(-1).amin(1).sum(),
                                           (mag >= 10.).sum(), (mag >= 50.).sum(),
                                           (flipped & wrong).sum(), (flipped & ~wrong).sum())))
            series.append(torch.stack(values))
    pred, distinct = (torch.cat(group) for group in zip(*output, strict=True))
    traces = {}
    if series:
        stats = torch.stack(series).sum(0).tolist()
        for t, (before, wrong, best, sat10, sat50, new_bad, new_good) in zip(XRAY, stats, strict=True):
            count = len(L) * TRACKS * k
            traces[str(t)] = dict(ber_before=before/count, ber=wrong/count, best_track_ber=best/(len(L)*k),
                                  abs_u_ge10=sat10/count, abs_u_ge50=sat50/count,
                                  flip_to_wrong=new_bad/count, flip_to_correct=new_good/count)
    return pred, distinct, traces


def select(builder, key, snapshots, mechanisms):
    n, k, band, seg = key
    rw = int(band[2:])
    lo, hi = v4.seg_range(k/n, seg)
    validation = [case_at(family, n, k, rw, lo + frac * (hi-lo), SELECT_SEED)
                  for frac, family in ((.2, builder), (.5, low_cycle), (.8, builder))]
    cache = {}
    by_step = {}
    for step, p in snapshots.items():
        scores = []
        for case in validation:
            pred, distinct, _ = decode(case, p, mechanisms, SELECT_SEED, cache=cache)
            scores.append(measure(pred, case, distinct)[0]['score'])
        by_step[step] = scores
    return max(by_step, key=lambda step: (np.mean(by_step[step]), -int(step))), by_step


def chosen(doc, label, bucket):
    rec = doc['training'][label][str(bucket)]
    return rec['snapshots'][rec['selected']]


def evaluate_arm(doc, label, builder, weights, mechanisms):
    results = doc['results'].setdefault(label, {})
    for names, points in ((NAMES, POINTS), (CLIFF[:3], CLIFF_POINTS[:3])):
        for name, point in zip(names, points, strict=True):
            if name in results:
                continue
            n, k, rw, snr, bucket = point
            if label == 'M3_cold' and bucket == 3:
                results[name] = doc['results']['M3_warm'][name]
                save(doc)
                say(f'{label} {name} uses the completed M3_warm b3 receipt')
                continue
            is_cliff = name.startswith('C')
            case = cliff_case(point) if is_cliff else case_at(builder, n, k, rw, snr, EVAL_SEED)
            p = chosen(doc, label, bucket)
            seed = CLIFF_SEED if is_cliff else EVAL_SEED
            pred, distinct, trace = decode(case, p, mechanisms, seed, xray=label == 'M3_cold')
            results[name] = measure(pred, case, distinct)[0]
            if trace:
                frozen = weights[v4.choose_config(n, k, rw, snr)]
                _, _, v5_trace = decode(case, frozen, (), seed, xray=True)
                doc.setdefault('xray', {})[name] = {'V5_v14': v5_trace, 'M3_cold': trace}
                say(f'{name} X-ray t={XRAY} BER % V5 ' + '/'.join(f'{100*r["ber"]:.2f}' for r in v5_trace.values()) +
                    ' M3_cold ' + '/'.join(f'{100*r["ber"]:.2f}' for r in trace.values()))
            save(doc)
            base = doc['results']['cliff_baselines' if is_cliff else 'baselines'][name]['V5_v14']
            say(f'{label} {name} | {fmt_scores({label: results[name]})} | delta {results[name]["score"]-base["score"]:+.2f}')


def run_arm(doc, label, builder, weights, mechanisms, cold_buckets=(), buckets=range(len(KEYS))):
    doc['arms'][label] = list(mechanisms)
    entries = doc['training'].setdefault(label, {})
    for bucket in buckets:
        key = KEYS[bucket]
        entry = entries.setdefault(str(bucket), dict(snapshots={}))
        say(f'{label} b{bucket} {key}')
        if 'summary' not in entry:
            entry['summary'] = train(key, builder, weights[key], mechanisms, bucket in cold_buckets,
                                     entry, lambda: save(doc))
            save(doc)
            gc.collect()
            torch.cuda.empty_cache()
        if 'selected' not in entry:
            entry['selected'], entry['selection_scores'] = select(builder, key, entry['snapshots'], mechanisms)
            save(doc)
            gc.collect()
            torch.cuda.empty_cache()
        means = ', '.join(f'{s}={np.mean(x):.2f}' for s, x in entry['selection_scores'].items())
        say(f'  {label} b{bucket} selected {entry["selected"]} | validation {means}')
    evaluate_arm(doc, label, builder, weights, mechanisms)


def run_stage(stage, doc, builder, weights):
    if stage in ('M1', 'M2'):
        run_arm(doc, stage, builder, weights, (stage,))
        if stage == 'M2':
            sensitivity_report(doc, builder)
    elif stage == 'M3':
        run_arm(doc, 'M3_warm', builder, weights, ('M3',))
        run_arm(doc, 'M3_cold', builder, weights, ('M3',), cold_buckets=(0, 1, 2), buckets=range(3))
    else:
        run_merge(doc, builder, weights)



@torch.no_grad()
def sensitivity_report(doc, builder):
    result = doc.setdefault('M2_sensitivity', {})
    for bucket, (n, k, band, seg) in enumerate(KEYS):
        if str(bucket) in result:
            continue
        lo, hi = v4.seg_range(k/n, seg)
        case = case_at(builder, n, k, int(band[2:]), (lo+hi) / 2., SELECT_SEED)
        L, ell, delta, geo = tensors(case, CUDA)
        inputs = (L[:32], ell[:32], delta[:32])
        gen = torch.Generator(device=CUDA).manual_seed(SELECT_SEED + 17)
        draws = v5.random_draws(inputs[0], k, n-k, gen)
        p = params_tensor(chosen(doc, 'M2', bucket), CUDA)
        collected = {name: [] for name in NETWORKS}
        dynamics(*inputs, geo, p, draws, ('M2',), sensitivities=collected)
        result[str(bucket)] = dict(frames=32, steps=XRAY, by_network={
            name: torch.stack(vals).mean(0).tolist() for name, vals in collected.items()})
        save(doc)
        say(f'M2 b{bucket} measured check/node MLP Jacobians on 32 validation frames')
    count = {name: d*h + h + h*o + o for name, (d, h, o) in NETWORKS.items()}
    total = sum(count.values()) + STEPS
    doc['M2_parameter_count'] = dict(**count, inv_ucap=STEPS, total=total, fp32_bytes=4*total, fp16_bytes=2*total)


def mean_delta(doc, rows, names=NAMES, baseline='V5_v14'):
    table = doc['results']['cliff_baselines' if names[0].startswith('C') else 'baselines']
    return float(np.mean([rows[name]['score'] - table[name][baseline]['score'] for name in names]))


def paired_bounds(doc, rows, baseline='V5_v14', cliff=False):
    names, points = (CLIFF[:3], CLIFF_POINTS[:3]) if cliff else (NAMES, POINTS)
    table = doc['results']['cliff_baselines' if cliff else 'baselines']
    seed = CLIFF_SEED if cliff else EVAL_SEED
    return {name: paired_upper(rows[name], table[name][baseline], point[1], seed + i)
            for i, (name, point) in enumerate(zip(names, points, strict=True))}


def run_merge(doc, builder, weights):
    results = doc['results']
    if 'M4_admission' not in doc:
        def validation_mean(label, bucket):
            entry = doc['training'][label][str(bucket)]
            return float(np.mean(entry['selection_scores'][entry['selected']]))

        cold_buckets = [b for b in range(3) if validation_mean('M3_cold', b) > validation_mean('M3_warm', b)]
        m3 = {p: results['M3_cold' if row[-1] in cold_buckets else 'M3_warm'][p]
              for p, row in zip(NAMES, POINTS, strict=True)}
        rows = dict(M1=results['M1'], M2=results['M2'], M3=m3)
        admission = {}
        for name, values in rows.items():
            gain = mean_delta(doc, values, baseline='V5_matched')
            bounds = paired_bounds(doc, values, baseline='V5_matched')
            regressions = [p for p, x in bounds.items() if x < 0.]
            admission[name] = dict(delta_vs_matched=gain, paired_upper=bounds, regressions=regressions,
                                   eligible=gain > .20 and not regressions)
        keep = [name for name, row in admission.items() if row['eligible']]
        doc['M4_admission'] = dict(mechanisms=admission, eligible=keep, m3_cold_buckets=cold_buckets,
                                   skipped=len(keep) < 2)
        save(doc)
    receipt = doc['M4_admission']
    keep = tuple(receipt['eligible'])
    for name, row in receipt['mechanisms'].items():
        say(f'M4 admission {name}: mean vs matched {row["delta_vs_matched"]:+.3f}, regressions {row["regressions"]}')
    if receipt['skipped']:
        doc['arms']['M4'] = []
        results['M4'] = {}
        say(f'M4 skipped | {len(keep)} eligible mechanism families')
        return
    cold = receipt['m3_cold_buckets'] if 'M3' in keep else ()
    run_arm(doc, 'M4', builder, weights, keep, cold_buckets=cold)


@torch.no_grad()
def timing(doc, builder, weights):
    n, k, rw, snr, bucket = POINTS[-1]
    case = case_at(builder, n, k, rw, snr, EVAL_SEED)
    labels = ['V5_v14', *(name for name in ARMS if doc['results'][name])]
    configs = [weights[v4.choose_config(n, k, rw, snr)], *(chosen(doc, name, bucket) for name in labels[1:])]
    mechanisms = [(), *(tuple(doc['arms'][name]) for name in labels[1:])]
    receipt = doc.setdefault('timing', dict(projection_base_seconds=37., cpu_threads=torch.get_num_threads(),
                                           gpu=torch.cuda.get_device_name(CUDA), models={}))
    if len(receipt['models']) == len(labels) and all('gpu_b500' in t for t in receipt['models'].values()):
        return
    for tag, device, batch in (('cpu', torch.device('cpu'), 16), ('gpu_b64', CUDA, 64), ('gpu_b500', CUDA, B)):
        if all(tag in receipt['models'].get(name, {}) for name in labels):
            continue
        data = tensors(case, device)
        inputs = tuple(x[:batch] for x in data[:3])
        geo = data[3]
        if batch != B:
            gen = torch.Generator(device=device).manual_seed(EVAL_SEED + 17)
            extra_gen = torch.Generator(device=device).manual_seed(EVAL_SEED + 101)
            draws = draws_for(inputs[0], k, n-k, ('M1',), gen, extra_gen)
            params = [params_tensor(p, device) for p in configs]
        sync = torch.cuda.synchronize if device.type == 'cuda' else lambda: None
        samples = {name: [] for name in labels}
        for trial in range(4):
            order = range(len(labels)) if trial % 2 == 0 else reversed(range(len(labels)))
            for j in order:
                sync()
                start = time.perf_counter()
                if batch == B:
                    decode(case, configs[j], mechanisms[j], EVAL_SEED, device=CUDA)
                elif j == 0:
                    v5.dynamics(*inputs, *geo, params[j], draws[:7])
                else:
                    dynamics(*inputs, geo, params[j], draws, mechanisms[j])
                sync()
                if trial:
                    samples[labels[j]].append(time.perf_counter() - start)
        reference = float(np.median(samples['V5_v14']))
        for name in labels:
            seconds = float(np.median(samples[name]))
            row = receipt['models'].setdefault(name, {})
            row[tag] = dict(frames=batch, sample_seconds=samples[name], seconds=seconds,
                            ms_per_step=seconds*1000./STEPS, ratio=seconds/reference)
            if tag == 'cpu':
                row['projected_online_seconds'] = 37. * seconds / reference
            if tag == 'gpu_b500':
                row[tag]['chunk'] = 32
            say(f'P10 {tag} {name} {seconds*1000./STEPS:.3f} ms/step | {seconds/reference:.3f}x')
        save(doc)



def assessment(doc, name):
    rows = doc['results'][name]
    overall = mean_delta(doc, rows)
    cliff = mean_delta(doc, rows, CLIFF[:3])
    regions = {title: mean_delta(doc, rows, points) for title, points in REGIONS}
    bounds = paired_bounds(doc, rows)
    regressions = [p for p, value in bounds.items() if value < 0]
    before = sum(doc['results']['baselines'][p]['V5_v14']['catastrophic'] for p in NAMES[:4])
    after = sum(rows[p]['catastrophic'] for p in NAMES[:4])
    reduction = 1. - after/before if before else None
    seconds = doc['timing']['models'][name]['projected_online_seconds']
    strong = (overall >= 1.50 or (cliff >= 5. and overall >= 1.)) and not regressions and seconds < 75.
    robust = (overall >= .85 and all(v > 0 for v in regions.values()) and reduction is not None
              and reduction >= .25 and not regressions and seconds < 65.)
    return dict(mean_gain=overall, cliff_gain=cliff, regions=regions, high_catastrophic=[before, after],
                catastrophic_reduction=reduction, paired_upper=bounds, regressions=regressions,
                cliff_paired_upper=paired_bounds(doc, rows, cliff=True), projected_online_seconds=seconds,
                strong_go=strong, robust_go=robust)


def md_table(lines, headers, rows):
    lines.extend(['', '| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join('---' for _ in headers) + ' |'])
    lines.extend('| ' + ' | '.join(map(str, row)) + ' |' for row in rows)
    lines.append('')


def metric_cell(row):
    if row is None:
        return '—'
    d = '—' if row['D'] is None else f'{row["D"]:.3f}'
    return f'{row["score"]:.3f} / {row["errors"]} / {row["catastrophic"]} / {d}'


def report(doc):
    data = doc['results']
    labels = [name for name in ARMS if data[name]]
    decisions = {name: assessment(doc, name) for name in labels}
    best = max(labels, key=lambda name: (decisions[name]['strong_go'], decisions[name]['robust_go'],
                                         decisions[name]['mean_gain']))
    summary = decisions[best]
    verdict = '强突破 GO' if summary['strong_go'] else '稳健升级 GO' if summary['robust_go'] else 'NO-GO'
    doc['decision'] = dict(verdict=verdict, candidate=best, go=verdict != 'NO-GO', arms=decisions)
    lines = ['# Task 28 Phase 0 合成探针报告', '',
             f'**{verdict}**。{best} 的十点均差为 **{summary["mean_gain"]:+.3f} 分/H**，'
             f'悬崖三点均差为 **{summary["cliff_gain"]:+.3f} 分/H**，'
             f'主面板显著退步 {len(summary["regressions"])} 点，线上峰值外推 **{summary["projected_online_seconds"]:.2f} s**。', '',
             f'实测 GPU 为 {doc["environment"]["gpu"]}，PyTorch {doc["environment"]["torch"]}。'
             f'各点 {B} 帧。主面板使用种子 `{EVAL_SEED}`，悬崖面板使用 `{CLIFF_SEED}`，'
             f'训练与选优分别使用 `{TRAIN_SEED}`、`{SELECT_SEED}`。', '',
             '## 主面板 P1–P10', '',
             '单元格依次为 Eq.(8) 分 / 信息位错比特 / >20b 灾难帧 / 六轨不同终态数 D。'
             '主面板五列基线直接沿用 `task26_probe.json`。`ML_upper` 为真值与已测基线组成的有限候选似然代理。'
             '`M3_cold` 在 P7 使用 `M3_warm` 的 b3。']
    rows = []
    for p, (n, k, rw, snr, _) in zip(NAMES, POINTS, strict=True):
        cells = [metric_cell(data['baselines'][p][label]) for label in BASES]
        cells.extend(metric_cell(data[label][p]) for label in labels)
        rows.append((p, f'{n}/{k} · {rw} · {snr:.2f}', *cells))
    md_table(lines, ('点', 'N/K · rw · SNR(dB)', *BASES, *labels), rows)
    lines.extend(['## 分区收益与配对 bootstrap', '', '分区单元格为相对 `V5_v14` / `djBP500` 的均分差。'])
    md_table(lines, ('分区', *labels), [
        (title, *(f'{mean_delta(doc, data[a], ps):+.3f} / {mean_delta(doc, data[a], ps, "djBP500"):+.3f}'
                  for a in labels)) for title, ps in (*REGIONS, ('P1–P10', NAMES))])
    lines.extend(['`paired_upper` 采用 Task 26 的 12,000 次逐帧配对重采样和单侧 99.5% 上界。上界小于零判为显著退步。'])
    md_table(lines, ('臂', *NAMES, '显著退步'), [
        (name, *(f'{row["paired_upper"][p]:+.3f}' for p in NAMES), ', '.join(row['regressions']) or '0')
        for name, row in decisions.items()])
    lines.extend(['## 高 SNR 低四环面板', '', '每个 H 保持精确行重和信息位列度。C4 仅评估基线。'])
    cliff_bases = ('V5_v14', 'jBP50', 'djBP500', 'ML_upper')
    rows = []
    for name, (n, k, rw, snr, _) in zip(CLIFF, CLIFF_POINTS, strict=True):
        g = doc['cliff_geometry'][name]
        cells = [metric_cell(data['cliff_baselines'][name][arm]) for arm in cliff_bases]
        cells.extend(metric_cell(data[arm].get(name)) for arm in labels)
        rows.append((name, f'{n}/{k} · {rw} · {snr:.2f}', g['c4'], g['d_info'], *cells))
    md_table(lines, ('点', 'N/K · rw · SNR(dB)', 'c4', 'd_info', *cliff_bases, *labels), rows)
    md_table(lines, ('臂', 'C1–C3 Δ vs V5', '每点灾难帧 V5→臂', '零错比特 100.0', 'C1–C3 显著退步'), [
        (a, f'{decisions[a]["cliff_gain"]:+.3f}',
         ' / '.join(f'{data["cliff_baselines"][p]["V5_v14"]["catastrophic"]}→{data[a][p]["catastrophic"]}' for p in CLIFF[:3]),
         ', '.join(p for p in CLIFF[:3] if data[a][p]['errors'] == 0) or '无',
         ', '.join(p for p, ub in decisions[a]['cliff_paired_upper'].items() if ub < 0) or '0') for a in labels])
    lines.extend(['## 混合图池、零残差与融合准入', '',
                  '每桶含 8 张原 LowFour 与 8 张贪心避四环图。OHFM 每 8 次更新重挖并交替两类图。'
                  'Best-of-6 温度 0.015，末四步权重 0.04 / 0.06 / 0.10 / 0.80。独立选优包含三个 SNR。', '',
                  '热启动以相同随机流和确定性累加比较 64 帧。表中零残差依次为首步最大差、终态最大差及 Eq.(8) 分差。'])
    rows = []
    for name in labels:
        for b, item in doc['training'][name].items():
            zero = item['step0']
            gate = ('冷启动' if 'exempt' in zero else
                    f'{zero["initial_max"]:g} / {zero["terminal_max"]:g} / {zero["score_diff"]:g}')
            cycles = item['training_c4']
            spans = [f'{min(v)}–{max(v)}' for v in cycles.values()]
            rows.append((name, b, *spans, item['summary']['updates'], item['selected'], gate))
    md_table(lines, ('臂', '桶', 'LowFour c4', '避四环 c4', 'Adam 更新', '选中快照', 'Step-0'), rows)
    admission = doc['M4_admission']
    kept = ' + '.join(admission['eligible']) or '无'
    cold = ', '.join(f'b{b}' for b in admission['m3_cold_buckets']) or '无'
    lines.append(f'M4 按相对 `V5_matched` 的十点均差严格 `> +0.20` 且零显著退步准入。'
                 f'M3 冷启动在独立选优面板胜出的桶为 {cold}。达标机制为 {kept}。')
    if admission['skipped']:
        lines.append('合格机制少于两条，M4 阶段完成准入计算后跳过融合训练。')
    else:
        parents = [admission['mechanisms'][a]['delta_vs_matched'] for a in admission['eligible']]
        delta = mean_delta(doc, data['M4'], baseline='V5_matched') - max(parents)
        lines.append(f'M4 相对最佳获准父臂的十点增量为 {delta:+.3f} 分/H。')
        fusion_cold = [f'b{b}' for b, r in doc['training']['M4'].items() if r['summary']['cold']]
        if fusion_cold:
            lines.append(f'M4 的 {", ".join(fusion_cold)} 先用冻结 V5 验证新增机制零残差，'
                         '之后按 M3 的光滑初值完成 720 次更新。')
    md_table(lines, ('机制', 'Δ vs V5_matched', '显著退步', '准入'), [
        (name, f'{r["delta_vs_matched"]:+.3f}', ', '.join(r['regressions']) or '0', '是' if r['eligible'] else '否')
        for name, r in admission['mechanisms'].items()])
    count = doc['M2_parameter_count']
    lines.extend(['## M2 特征灵敏度与参数量', '',
                  f'Check-MLP 6→10→3 有 {count["check"]} 个参数，Node-MLP 11→16→6 有 {count["node"]} 个参数。'
                  f'加上 50 个软限幅系数，每桶新增 {count["total"]} 个参数，FP32 为 {count["fp32_bytes"]} B，'
                  f'FP16 存储估计为 {count["fp16_bytes"]} B。探针以 FP32 实测。', '',
                  '下表为实际选优帧上有界输出对输入特征的平均绝对偏导。'
                  '每桶 32 帧，采样六个时间点，对四桶取等权平均。逐桶矩阵见 JSON。'])
    for layer in NETWORKS:
        jac = np.mean([r['by_network'][layer] for r in doc['M2_sensitivity'].values()], axis=0)
        md_table(lines, (f'{layer} 输入', *OUTPUTS[layer]),
                 [(key, *(f'{v:.5f}' for v in col)) for key, col in zip(FEATURES[layer], jac.T, strict=True)])
    lines.extend(['## M3_cold 与 V5 的 X-ray 轨迹', '',
                  '每格为 V5→M3_cold 的六轨平均 BER / 原始 `|u|≥10` 占比 / 原始 `|u|≥50` 占比，单位均为 %。'
                  '步索引从 0 起，对比相同帧和相同随机流。P7 使用热启动桶。'])
    rows = []
    for p, by_arm in doc['xray'].items():
        cells = []
        for t in XRAY:
            a, b = (by_arm[arm][str(t)] for arm in ('V5_v14', 'M3_cold'))
            cells.append(' / '.join(f'{a[m]*100:.2f}→{b[m]*100:.2f}' for m in ('ber', 'abs_u_ge10', 'abs_u_ge50')))
        rows.append((p, *cells))
    md_table(lines, ('点', *(f't={t}' for t in XRAY)), rows)
    traced = [doc['xray'][p] for p in NAMES if p in doc['xray']]
    pulse_summary = {}
    for t in (19, 29):
        pulse_summary[str(t)] = {}
        for arm in ('V5_v14', 'M3_cold'):
            vals = [r[arm][str(t)] for r in traced]
            pulse_summary[str(t)][arm] = dict(
                ber_before=float(np.mean([v['ber_before'] for v in vals])), ber=float(np.mean([v['ber'] for v in vals])),
                flip_to_wrong=float(np.mean([v['flip_to_wrong'] for v in vals])),
                flip_to_correct=float(np.mean([v['flip_to_correct'] for v in vals])))
    doc['xray_pulse_summary'] = pulse_summary
    doc['xray_main_mean'] = {str(t): {arm: {metric: float(np.mean([r[arm][str(t)][metric] for r in traced]))
                                            for metric in ('ber', 'abs_u_ge10', 'abs_u_ge50')}
                                     for arm in ('V5_v14', 'M3_cold')} for t in XRAY}
    lines.append('主面板九个冷启动实测点按点等权汇总。翻错及纠正占比分母为全部轨道信息位。')
    md_table(lines, ('步', '臂', 'BER 更新前→后 %', '翻错 %', '纠正 %'), [
        (t, a, f'{100*r["ber_before"]:.3f}→{100*r["ber"]:.3f}',
         f'{100*r["flip_to_wrong"]:.3f}', f'{100*r["flip_to_correct"]:.3f}')
        for t, arms in pulse_summary.items() for a, r in arms.items()])
    terminal = doc['xray_main_mean']['49']
    a, b = (terminal[arm] for arm in ('V5_v14', 'M3_cold'))
    lines.extend([f'九点等权终态 BER 为 {100*a["ber"]:.3f}%→{100*b["ber"]:.3f}%，'
                  f'`|u|≥10` 为 {100*a["abs_u_ge10"]:.3f}%→{100*b["abs_u_ge10"]:.3f}%，'
                  f'`|u|≥50` 为 {100*a["abs_u_ge50"]:.3f}%→{100*b["abs_u_ge50"]:.3f}%。', ''])
    lines.extend(['## P10 耗时与晋级门槛', '',
                  'CPU 单线程 B=16 与 GPU B=64 测 50 步 recurrence，GPU B=500 每批最多 32 帧并含十候选读出。'
                  '以三次计时中位数计算步耗。线上峰值外推为 `37.0 s × CPU 步耗比`。'])
    md_table(lines, ('臂', 'CPU 16 ms/步', 'GPU 64 ms/步', 'GPU 500 ms/步', 'CPU 比值', '线上外推 s'), [
        (a, f'{r["cpu"]["ms_per_step"]:.3f}', f'{r["gpu_b64"]["ms_per_step"]:.3f}',
         f'{r["gpu_b500"]["ms_per_step"]:.3f}', f'{r["cpu"]["ratio"]:.3f}', f'{r["projected_online_seconds"]:.2f}')
        for a, r in doc['timing']['models'].items()])
    md_table(lines, ('臂', 'P 均差', 'C 均差', 'P1–P4 灾难帧 V5→臂', '降幅', 'P 显著退步', '强 GO', '稳健 GO'), [
        (a, f'{r["mean_gain"]:+.3f}', f'{r["cliff_gain"]:+.3f}', '→'.join(map(str, r['high_catastrophic'])),
         f'{r["catastrophic_reduction"]:.1%}' if r['catastrophic_reduction'] is not None else '—',
         len(r['regressions']), '是' if r['strong_go'] else '否', '是' if r['robust_go'] else '否')
        for a, r in decisions.items()])
    lines.extend(['强 GO 要求 P 均差 ≥1.50，或 C 均差 ≥5.0 且 P 均差 ≥1.00，并满足主面板零显著退步及峰值 <75 s。', '',
                  '稳健 GO 要求 P 均差 ≥0.85、三区均正、P1–P4 灾难帧降幅 ≥25%、主面板零显著退步及峰值 <65 s。', '',
                  '六轨更新共享同一参数表，各轨只读本轨上一拍状态与独立随机流。每步同步更新一次。'
                  '状态仅保留在节点和校验，边张量为解析行扫描临时量。纯节点自旋作用力与恢复项 `−u` 构成 QAIA 方程，'
                  '读出通过系统码重编码和精确 16-QAM 对似然选出十个候选中的最优项。BP 仅用于基线表。', ''])
    v5_p7, m2_p7 = data['baselines']['P7']['V5_v14'], data['M2']['P7']
    overhead = doc['timing']['models']['M2']['cpu']['ratio'] - 1.
    lines.extend(['## 诊断', '',
                  f'M2 在 C1–C3 的均差为 {decisions["M2"]["cliff_gain"]:+.3f} 分/H，'
                  f'P7 的灾难帧由 {v5_p7["catastrophic"]} 变为 {m2_p7["catastrophic"]}。'
                  f'P10 的单线程步耗变化为 {overhead:+.1%}，对应设计目标为额外 <10%。', ''])
    REPORT.write_text('\n'.join(lines), encoding='utf-8')
    say(f'{verdict} | {best} | P {summary["mean_gain"]:+.3f} | C {summary["cliff_gain"]:+.3f} | '
        f'{summary["projected_online_seconds"]:.2f}s')



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', required=True, choices=STAGES)
    stage = parser.parse_args().stage
    doc = load_state()
    if stage in doc['completed'] and stage != 'report':
        say(f'{stage} already complete | {doc["completed"][stage]:.1f}s')
        return
    missing = [s for s in STAGES[:STAGES.index(stage)] if s not in doc['completed']]
    if missing:
        parser.error('complete prerequisite stages first: ' + ', '.join(missing))
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.set_num_threads(1)
    started = time.perf_counter()
    say(f'{stage} starting')
    if stage == 'report':
        report(doc)
    else:
        if not torch.cuda.is_available():
            raise RuntimeError('Task 28 stages require CUDA')
        doc['environment'] = dict(gpu=torch.cuda.get_device_name(CUDA), torch=str(torch.__version__),
                                  cuda=torch.version.cuda)
        weights = load_bank()
        if stage == 'baselines':
            baselines(doc, weights)
        else:
            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp:
                builder = LowFour(Path(temp))
                if stage == 'timing':
                    timing(doc, builder, weights)
                else:
                    run_stage(stage, doc, builder, weights)
    doc['completed'][stage] = time.perf_counter() - started
    save(doc)
    say(f'{stage} complete | {doc["completed"][stage]:.1f}s')


if __name__ == '__main__':
    main()
