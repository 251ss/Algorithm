"""Task 27 Phase 0: staged, synthetic-only QAIA probe."""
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
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from probe_t26 import (B, CUDA, EVAL_SEED, KEYS, POINTS, SELECT_SEED, STEPS, TRACKS, TRAIN_SEED,
                       LowFour, case_at, eq8_score, exclusive, measure, paired_upper, params_tensor, qam,
                       readout, row_product, say, tensors, training_graphs, v4, v5)
from task25 import generate_pool, mining

STATE = v5.WEIGHTS / 'task27_probe.json'
REPORT = v5.WEIGHTS / 'TASK27_PROBE_REPORT.md'
BASELINE = v5.WEIGHTS / 'task26_probe.json'
SEEDS = dict(training=TRAIN_SEED, selection=SELECT_SEED, evaluation=EVAL_SEED)
ARMS = ('H1', 'H2', 'H3', 'H4')
STAGES = (*ARMS, 'timing', 'report')
BASES = ('V5_v14', 'V5_matched', 'jBP50', 'djBP500', 'ML_upper')
NAMES = tuple(f'P{i}' for i in range(1, 11))
REGIONS = (('高 SNR', NAMES[:4]), ('瀑布过渡', NAMES[4:7]), ('深自旋玻璃', NAMES[7:]))
SNAPSHOTS = (90, 180, 270, 360)
# (lower bound, upper bound, initial value). Gains that change V5 start at zero.
EXTRA = {
    'H1': dict(eta_hvp=(-.5, 1.5, 0.), w_qam=(0., 1., 0.), c_f=(0., 2., 1.),
               c_v=(-1., 1., .25), eps_hvp=(0., .10, .01), gamma_hvp_echo=(0., 4., .25)),
    'H2': dict(w_sec=(0., 2., 0.), w_ema=(0., 2., 0.), gamma_chi=(0., 1.5, 0.),
               w_lag=(0., 1., 0.), tap2=(-1., 1., 0.), c_3=(0., 1.5, 0.), p_cap=(0., .8, 0.)),
    'H3': dict(eta_pin=(0., 3., 0.), eta_melt_tr=(0., 3., 0.), rho_z=(.7, 1., .98),
               eta_z=(0., .7, .12), tau_z=(0., .7, .05), c_z=(0., 1.5, 0.),
               c_melt_ch=(0., 2., 0.), c_esc=(0., 2., 0.), c_mix=(0., 8., 0.),
               sigma_z0=(0., .5, .10)),
}


def validate_panel(doc):
    if doc['points'] != list(map(list, POINTS)) or doc['frames'] != B or doc['seeds'] != SEEDS:
        raise ValueError('Task 26/27 panel, frame count, or seed mismatch')
    base = doc['results']['baselines']
    if set(base) != set(NAMES) or any(set(base[point]) != set(BASES) for point in NAMES):
        raise ValueError('Task 26 baseline table is incomplete')


def load_state():
    if STATE.exists():
        doc = json.loads(STATE.read_text(encoding='utf-8'))
        validate_panel(doc)
        return doc
    old = json.loads(BASELINE.read_text(encoding='utf-8'))
    validate_panel(old)
    return dict(seeds=old['seeds'], points=old['points'], frames=B, baseline_source=BASELINE.name,
                results={'baselines': old['results']['baselines']}, arms={}, training={}, completed={})


def save(doc):
    tmp = STATE.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(doc, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    tmp.replace(STATE)


def dual_excluding(x, y):
    """[X] product_{l != i}(x_l + y_l X), using two degree-linear scans."""
    forward = torch.cat((x, x.flip(-1)), dim=1).unbind(-1)
    tangent = torch.cat((y, y.flip(-1)), dim=1).unbind(-1)
    p0 = [torch.ones_like(forward[0])]
    p1 = [torch.zeros_like(forward[0])]
    for a, b in zip(forward[:-1], tangent[:-1]):
        p1.append(p1[-1] * a + p0[-1] * b)
        p0.append(p0[-1] * a)
    l0, r0 = torch.stack(p0, -1).chunk(2, dim=1)
    l1, r1 = torch.stack(p1, -1).chunk(2, dim=1)
    return l1 * r0.flip(-1) + l0 * r1.flip(-1)


def row_edges(spin, a_scale, lam_f, num, susceptibility):
    a = (a_scale[..., None] * exclusive(spin)).clamp(-.99999, .99999)
    at = 2. * a.atanh()
    rho = torch.where(a.abs() <= 1e-3, 2. + (2. / 3.) * a * a,
                      (at.abs() / a.abs().clamp_min(1e-3)).clamp(2., 16.))
    spin2 = spin.square()
    if susceptibility is None:
        susceptibility = 1. - spin2
    q = dual_excluding(spin2, susceptibility * rho)
    denom = 1. - a.square()
    return lam_f[..., None] * at, num[..., None] / denom.clamp_min(.02) * q, denom


def limits_for(arms):
    return {key: bounds for arm in arms for key, bounds in EXTRA[arm].items()}


def extra_draws(L, k, m, generator):
    bs = len(L) * TRACKS
    return (torch.rand((bs, 1), device=L.device, generator=generator).square(),
            torch.randn((bs, m), device=L.device, generator=generator),
            torch.randn((38, bs, k), device=L.device, generator=generator))


def dynamics(L, ell, delta, geo, p, draws, arms, *, training=False, gate_check=False, diagnostic=False):
    """One synchronous update per step, and a common schedule across six independent tracks."""
    if not arms:
        return v5.dynamics(L, ell, delta, *geo, p, draws[:7])[0], [], None
    h1, h2, h3 = ('H1' in arms, 'H2' in arms, 'H3' in arms)
    rows, weights, degree, info, par = geo
    b, k, m, width = len(L), len(info), len(par), rows.shape[-1]
    bs = b * TRACKS
    L, ell, delta = (x.repeat_interleave(TRACKS, 0) for x in (L, ell, delta))
    li, lp = L[:, :k], L[:, k:]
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
    if h3:
        mix, z_row, z_node = draws[7:]
        scale = 1. + p['c_mix'] * mix
        ni, hp, z = ni * scale, hp * scale, (p['sigma_z0'] * scale * z_row).clamp(-1.5, 2.)
        pe = (-lp.abs()).sigmoid()
        mean_e = pe.sum(-1, keepdim=True)
        std_e = (1. + (pe * (1. - pe)).sum(-1, keepdim=True)).sqrt()
        # Use the same raw channel parity in the violation count and its noise reference.
        gate_par = (3. * lp).tanh() if training else torch.where(lp < 0, -1., 1.)
    state = (u, v, zero, zero, zero, zero, em, zero, ni, hp,
             zero, zero, zero, torch.ones_like(li) if h2 else zero, z)
    bscale, lscale, tscale, cscale = [(p[name] * delta).exp() for name in ('beta_snr', 'lam_snr', 'tap_snr', 'ch_snr')]
    flat = rows.flatten()
    inv_w = (rows < k).sum(-1).clamp_min(1).reciprocal()
    inv_d = degree.clamp_min(1).reciprocal()
    log_d = degree.clamp_min(1).log()
    lrow = p['lambda0'][:, None] * (p['eta_rw'][:, None] * (weights - 7.)).exp()
    ds = (-p['gamma_deg'][:, None] * log_d).exp()
    dts = (-p['gamma_tap_deg'][:, None] * log_d).exp()
    rchk = p['delta_chk'].exp()
    curves = (*v5.CURVES, *(name for name in limits_for(arms) if name not in ('c_mix', 'sigma_z0')))

    def gather(x, fill=0.):
        return F.pad(x, (0, 1), value=fill).index_select(1, flat).reshape(bs, m, width)

    def scatter(*edges):
        stack = torch.stack(edges).reshape(len(edges), bs, m * width)
        return L.new_zeros((len(edges), bs, k + 1)).index_add_(2, flat, stack)[..., :k].unbind(0)

    observed = None

    def step(t, u, v, avg, ef, g2, prev, em, phi_prev, ni, hp, s_prev, du, chi_ema, chi_node, z):
        nonlocal observed
        g = {name: p[name][t] for name in curves}
        mou = min(1., max(0., (38 - t) / 8.))
        u_eff = u / (1. + (u / 20.).square()).pow(.5 * g['p_cap']) if h2 else u
        beta = g['beta'] * bscale
        x = beta * (u_eff + g['eta_nag'] * v)
        spin, chk = x.clamp(-12, 12).tanh(), (rchk[t] * x).clamp(-12, 12).tanh()
        sr = gather(chk, 1.)
        product = row_product(sr)
        alpha = g['alpha_loggap']
        hpar = (alpha * product).clamp(-.99995, .99995).atanh()
        hinfo = (g['c_ext_qam'] * prev).clamp(-18, 18)
        lt = qam(L, ell, torch.cat((hinfo, hpar), 1), g['q_qam'])
        sch = (.5 * (lt[:, k:] + mou * hp)).clamp(-14, 14).tanh()
        parity = sch * product
        f_m = .5 * (1 - parity)
        phi_row = gather(phi_prev).sum(-1) * inv_w
        arg = g['k_cac'] * (1 - em) + g['k_cac_hp'] * (em - parity)
        arg = arg + (g['k_nb_sat'] * (1 - f_m) + g['k_nb_unsat'] * f_m) * phi_row
        if mou:
            arg = arg + g['sig_chk_log'] * f_m * zc[t]
        if h3:
            arg = arg + g['c_z'] * z
            z = (g['rho_z'] * z + g['eta_z'] * (f_m - pe - g['tau_z'])).clamp(-1.5, 2.)
        lam = lrow[t] * lscale * arg.clamp(-2.2, 2.2).exp()
        a_scale = alpha * sch
        lam_f = lam * (1 - g['omega'] * parity) / (1 + g['tau'] * parity)
        num = (lam * a_scale).square()
        susceptibility = None
        if h2:
            local = 1. - chk.square()
            sec = ((chk - s_prev).abs() / (beta * rchk[t] * du.abs() + .05)).clamp(0., 1.) if t else zero
            chi_ema = .9 * chi_ema + .1 * local
            gain = (chi_node / (chi_node.mean(-1, keepdim=True) + 1e-6)).clamp_min(1e-6).pow(g['gamma_chi'])
            susceptibility = gather((local + g['w_sec'] * sec + g['w_ema'] * chi_ema) * gain)
        f, gam_edge, denom = row_edges(sr, a_scale, lam_f, num, susceptibility)
        agg, gam, phi = scatter(f, gam_edge, f_m[..., None].expand_as(f))
        phi = phi * inv_d
        lag = avg + g['w_lag'] * (s_prev - avg) if h2 else avg
        tap = g['gamma_tap'] * tscale * bscale * rchk[t] * dts[t] * gam * lag
        if h2:
            tap = tap + tscale * bscale * rchk[t] * dts[t] * gam * g['tap2'] * avg
        pre = (1 + g['c_pre_log'] * gam).clamp_min(1e-6).sqrt()
        ceff = (ds[t] * agg - tap) / pre
        csfc = ceff + g['k_sfc'] * (ceff - ef)
        s2 = spin.square()
        kappa = torch.where(spin * csfc >= 0, g['kappa_gate'], g['kappa_opp'])
        gate = 1 - kappa * s2
        check = gate * csfc
        lt_info = lt[:, :k]
        if h1:
            fresh = (g['c_ext_qam'] * check).clamp(-18, 18)
            fresh_info = qam(L, ell, torch.cat((fresh, hpar), 1), g['q_qam'])[:, :k]
            lt_info = lt_info + g['w_qam'] * (fresh_info - lt_info)
        channel = g['c_ch'] * cscale * (1 - g['rho_ch'] * s2) * lt_info
        transverse = g['eta_tr']
        escape = 0.
        if h3:
            env = min(1., (46 - t) / 8.) if 8 <= t < 46 else 0.
            relative = phi - phi.mean(-1, keepdim=True)
            transverse = transverse + g['eta_pin'] * (-relative).relu()
            if env:
                gate_node = (6. * x).tanh() if training else torch.where(x < 0, -1., 1.)
                violations = .5 * (1. - gate_par * row_product(gather(gate_node, 1.)))
                z_fail = (violations.sum(-1, keepdim=True) - mean_e) / std_e
                fail = (2. * (z_fail - 2.5)).sigmoid() * env
                if diagnostic and t == 38:
                    observed = (z_fail.reshape(b, TRACKS), (x < 0).reshape(b, TRACKS, k))
                affected = fail * relative.relu()
                transverse = transverse - g['eta_melt_tr'] * affected
                channel = channel * (-g['c_melt_ch'] * affected).exp()
                escape = g['c_esc'] * fail * phi.relu() * rms * z_node[t - 8]
        force = channel + transverse * spin * (1. - .99 * s2).sqrt() + check - u
        if h1:
            direction = g['c_f'] * force + g['c_v'] * v
            # Limit and transform the node direction before the purely algebraic row JVP.
            tangent = beta * rchk[t] * (1. - chk.square() + g['eps_hvp']) * (direction / 8.).tanh() * 8.
            coeff = dual_excluding(sr, gather(tangent))
            jvp, = scatter((2. * lam_f * a_scale)[..., None] / denom.clamp_min(.04) * coeff)
            cav = (ds[t] * jvp - g['gamma_hvp_echo'] * gam * chk) / pre
            force = force + g['eta_hvp'] * cav.clamp(-18., 18.)
        if h2:
            u2 = u.square()
            force = force - g['c_3'] * u * (u2 / (144. + u2))
        if h3:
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
        denom_rms = (1 + g['c_rms_log'] * g2).clamp_min(1e-6).sqrt()
        v = g['mu'] * v + g['dt'] * force / denom_rms
        new_u = u + v
        if h2:
            s_prev, du = chk, new_u - u
            chi_node = (g['dt'] / denom_rms) * gate * ds[t] / pre
        return (new_u, v, g['ema'] * avg + (1 - g['ema']) * chk,
                g['rho_sfc'] * ef + (1 - g['rho_sfc']) * ceff, g2, check,
                g['rho_cac'] * em + (1 - g['rho_cac']) * parity, phi, ni, hp,
                s_prev, du, chi_ema, chi_node, z)

    trace = []
    for t in range(STEPS):
        state = checkpoint(step, t, *state, use_reentrant=False, preserve_rng_state=False) if training else step(t, *state)
        if (training and t >= STEPS - 4) or (gate_check and t == 0):
            trace.append(state[0].reshape(b, TRACKS, k))
    return state[0].reshape(b, TRACKS, k), trace, observed


@torch.no_grad()
def identity(key, builder, params, effective, arms):
    n, k, band, seg = key
    lo, hi = v4.seg_range(k/n, seg)
    case = case_at(builder, n, k, int(band[2:]), (lo + hi) / 2., SELECT_SEED)
    L, ell, delta, geo = tensors(case, CUDA)
    L, ell, delta = L[:64], ell[:64], delta[:64]
    gen = torch.Generator(device=CUDA).manual_seed(SELECT_SEED + 17)
    draws = v5.random_draws(L, k, n-k, gen)
    if 'H3' in arms:
        draws += extra_draws(L, k, n-k, gen)
    old = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        ref, ref_trace = v5.dynamics(L, ell, delta, *geo, params_tensor(params, CUDA), draws[:7], collect=STEPS)
        new, new_trace, _ = dynamics(L, ell, delta, geo, effective(), draws, arms, gate_check=True)
        max_u = float((ref_trace[0] - new_trace[0]).abs().max())
        terminal = float((ref - new).abs().max())
        truth = torch.as_tensor(case['data'][-1][:64], device=CUDA)
        errors = [int((readout(u, ell, geo[0])[0] != truth).sum()) for u in (ref, new)]
        delta_score = eq8_score(errors[1], 64, k) - eq8_score(errors[0], 64, k)
        say(f'  Step-0 B=64 max|u_arm - u_V5|={max_u:.8g} | terminal {terminal:.8g} | score {delta_score:+.5f}')
        if not max_u < 1e-4 or abs(delta_score) >= .05:
            raise RuntimeError(f'{arms} failed Step-0 identity in {key}')
        return dict(frames=64, max_u=max_u, terminal_max_u=terminal, delta_score=delta_score, errors=errors)
    finally:
        torch.use_deterministic_algorithms(old)


def track_slice(draws, index):
    return tuple(x[index] if x.ndim == 2 else x[:, index] for x in draws)


@torch.no_grad()
def capture_forward(inputs, geo, p, draws, arms):
    """Reuse a CUDA graph for fixed-shape forward passes."""
    buffers = tuple(tuple(x.clone() for x in group) for group in (inputs, geo, draws))
    params = {name: value.clone() for name, value in p.items()}
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        u, _, _ = dynamics(*buffers[0], buffers[1], params, buffers[2], arms)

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


def train(key, builder, start, arms, record, persist):
    n, k, _, seg = key
    high = seg == 'high'
    pool, batch = (512, 24) if high else (256, 20)
    rates = ((4e-4, 4e-5) if high else (8e-4, 6e-5), (4e-3, 2e-4))
    seed = TRAIN_SEED + v4.KEYS.index(key)
    torch.manual_seed(seed)
    seed_gen = torch.Generator().manual_seed(seed)
    extra_gen = torch.Generator(device=CUDA).manual_seed(seed + 1000)
    geos = training_graphs(key, builder)
    levels = torch.as_tensor(v4.sd._PAM4_LEVELS, dtype=torch.float32, device=CUDA)
    base = v5.Model(start).to(CUDA)
    limits = limits_for(arms)
    new = torch.nn.ParameterDict({name: torch.nn.Parameter(torch.full(
        () if name in ('c_mix', 'sigma_z0') else (STEPS,), initial, device=CUDA))
        for name, (_, _, initial) in limits.items()})
    frozen = params_tensor(start, CUDA)
    with torch.no_grad():
        # Preserve the exact quantized V5 start across the trainable parameter transforms.
        correction = {name: frozen[name] - value for name, value in base.effective().items()}

    def effective():
        return ({name: value + correction[name] for name, value in base.effective().items()}
                | {name: x.clamp(*limits[name][:2]) for name, x in new.items()})

    record['step0'] = identity(key, builder, start, effective, arms)
    persist()
    lrs = [torch.tensor(a, device=CUDA) for a, _ in rates]
    opt = torch.optim.Adam([dict(params=base.parameters(), lr=lrs[0]),
                            dict(params=new.parameters(), lr=lrs[1])], fused=True, capturable=True)
    parameters = list(base.parameters()) + list(new.parameters())
    stats = torch.zeros(4, device=CUDA, dtype=torch.int64)
    mine = None

    @torch.no_grad()
    def replenish():
        nonlocal mine
        choice = int(torch.randint(len(geos[0]), (), generator=seed_gen))
        geo = tuple(x[choice] for x in geos)
        L, ell, info, snr = generate_pool(pool, n, k, geo[0], v4.seg_range(k/n, seg), levels)
        delta = ((snr - v4.SNR_MID[v4.rate_index(k/n)]) * .5).clamp(-2, 2)
        draws = v5.random_draws(L, k, n-k, None)
        if 'H3' in arms:
            draws += extra_draws(L, k, n-k, extra_gen)
        p = effective()
        terms = []
        for i in range(0, pool, 64):
            ii = slice(i, i + 64)
            dr = track_slice(draws, slice(i*TRACKS, (i+64)*TRACKS))
            inputs = (L[ii], ell[ii], delta[ii])
            if mine is None:
                mine = capture_forward(inputs, geo, p, dr, arms)
            terms.append(mine(inputs, geo, dr, p if i == 0 else None).clone())
        pick, valid, counts = mining(torch.cat(terms), info, ell, geo[0], batch)
        stats.add_(counts)
        tracks = (pick[:, None] * TRACKS + torch.arange(TRACKS, device=CUDA)).flatten()
        return (L[pick], ell[pick], delta[pick], info[pick], valid), geo, track_slice(draws, tracks)

    started = time.perf_counter()
    static = replenish()
    say(f'  {key} first OHFM pool ready')

    def update():
        (L, ell, delta, info, valid), geo, draws = static
        opt.zero_grad(set_to_none=False)
        _, trace, _ = dynamics(L, ell, delta, geo, effective(), draws, arms, training=True)
        winner = 0.
        for weight, u in zip((.04, .06, .10, .80), trace):
            signed = u * (1. - 2. * info[:, None])
            ber = (.75 * torch.sigmoid(-4. * signed) + .25 * torch.sigmoid(-1.5 * signed)).mean(-1)
            winner = winner + weight * .08 * (math.log(TRACKS) - torch.logsumexp(-ber / .08, dim=1))
        loss = (1e-4 + (winner * valid).sum() / valid.sum().clamp_min(1)).log()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 5.)
        opt.step()
        base.project()
        with torch.no_grad():
            for name, x in new.items():
                x.clamp_(*limits[name][:2])
        return loss.detach()

    warm = torch.cuda.Stream()
    warm.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warm):
        loss = update()  # Counts as Adam update 1.
    torch.cuda.current_stream().wait_stream(warm)
    first = float(loss)
    captured = torch.cuda.CUDAGraph()
    with torch.cuda.graph(captured):
        loss = update()
    say(f'  {key} Adam graph captured | {time.perf_counter()-started:.1f}s')
    for i in range(1, SNAPSHOTS[-1]):
        if i % 8 == 0:
            for before, after in zip(static, replenish(), strict=True):
                for dst, src in zip(before, after, strict=True):
                    dst.copy_(src)
        for lr, (a, z) in zip(lrs, rates, strict=True):
            lr.fill_(z + .5 * (a - z) * (1 + math.cos(math.pi * i / (SNAPSHOTS[-1] - 1))))
        captured.replay()
        if (i+1) in SNAPSHOTS:
            last = float(loss)
            if not math.isfinite(last):
                raise RuntimeError(f'{key} nonfinite loss at Adam update {i+1}')
            with torch.no_grad():
                record['snapshots'][str(i+1)] = {name: value.tolist() for name, value in effective().items()}
            persist()
            say(f'  {key} {i+1}/360 loss {last:.5f} | {time.perf_counter()-started:.1f}s')
    updates = {int(opt.state[x]['step'].item()) for x in parameters if x in opt.state}
    if updates != {360}:
        raise RuntimeError(f'Adam update count differs from 360: {updates}')
    summary = dict(updates=360, graph=True, seconds=time.perf_counter()-started, pool=pool, batch=batch,
                   refresh=8, initial_loss=first, final_loss=last, lr=rates,
                   ohfm=dict(zip(('positive_gap_failures', 'correct_low_margin_fill', 'excluded_negative_gap',
                                  'masked_slots'), stats.tolist())))
    # Closures own the static tensors and graph pools for only this bucket.
    del captured, mine, opt, base, new, parameters, static, loss
    gc.collect()
    torch.cuda.empty_cache()
    return summary


def distribution(x):
    x = np.asarray(x, dtype=np.float64)
    if not x.size:
        return dict(n=0, mean=None, p10=None, p50=None, p90=None, frac_gt_2p5=None)
    p10, p50, p90 = np.quantile(x, [.10, .50, .90]).tolist()
    return dict(n=len(x), mean=float(x.mean()), p10=p10, p50=p50, p90=p90,
                frac_gt_2p5=float((x > 2.5).mean()))


@torch.no_grad()
def decode(case, params, arms, *, diagnostic=False, device=CUDA, chunk=32, forward_cache=None):
    L, ell, delta, geo = tensors(case, device)
    k, m = len(geo[3]), len(geo[4])
    p = params_tensor(params, device)
    gen = torch.Generator(device=device).manual_seed(EVAL_SEED + 17)
    extra_gen = torch.Generator(device=device).manual_seed(EVAL_SEED + 101)
    output, observed = [], []
    for start in range(0, len(L), chunk):
        sl = slice(start, start + chunk)
        draws = v5.random_draws(L[sl], k, m, gen)
        if 'H3' in arms:
            draws += extra_draws(L[sl], k, m, extra_gen)
        inputs = (L[sl], ell[sl], delta[sl])
        z = None
        if forward_cache is None:
            u, _, z = dynamics(*inputs, geo, p, draws, arms, diagnostic=diagnostic)
        else:
            frames = len(inputs[0])
            if frames not in forward_cache:
                forward_cache[frames] = capture_forward(inputs, geo, p, draws, arms)
            u = forward_cache[frames](inputs, geo, draws, p if start == 0 or frames != chunk else None)
        output.append(readout(u, ell[sl], geo[0]))
        if z is not None:
            observed.append(z)
    pred, distinct = (torch.cat(items) for items in zip(*output))
    result = {}
    if observed:
        z, bits = (torch.cat(items) for items in zip(*observed))
        truth = torch.as_tensor(case['data'][-1], device=device)
        frame_ok = (pred == truth).all(-1).cpu().numpy()
        track_ok = (bits == truth[:, None]).all(-1).cpu().numpy()
        values = z.cpu().numpy()
        frame_z = values.mean(1)
        result = dict(step=38, frame_success=distribution(frame_z[frame_ok]),
                      frame_failure=distribution(frame_z[~frame_ok]),
                      track_success=distribution(values[track_ok]), track_failure=distribution(values[~track_ok]))
    return pred, distinct, result


def select(builder, key, snapshots, arms):
    n, k, band, seg = key
    lo, hi = v4.seg_range(k/n, seg)
    near = [case_at(builder, n, k, int(band[2:]), lo + (hi-lo) * f, SELECT_SEED) for f in (.2, .5, .8)]
    forward_cache = {}
    scores = {step: [measure(pred, case, distinct)[0]['score'] for case in near
                     for pred, distinct, _ in [decode(case, p, arms, forward_cache=forward_cache)]]
              for step, p in snapshots.items()}
    return max(scores, key=lambda step: (np.mean(scores[step]), -int(step))), scores


def mean_delta(doc, label, points=NAMES, benchmark='V5_v14'):
    result = doc['results']
    return float(np.mean([result[label][p]['score'] - result['baselines'][p][benchmark]['score'] for p in points]))


def chosen(doc, label, bucket):
    record = doc['training'][label][str(bucket)]
    return record['snapshots'][record['selected']]


def run_arm(stage, doc, builder, weights):
    arms = (stage,)
    if stage == 'H4':
        net = {name: mean_delta(doc, name, benchmark='V5_matched') for name in ARMS[:3]}
        arms = tuple(name for name, gain in net.items() if gain > 0.)
        doc['H4_eligibility'] = net
    doc['arms'][stage] = arms
    if not arms:
        doc['results'][stage] = {}
        say('H4 skipped | no mechanism with strictly positive 10-point gain over V5_matched')
        return
    say(f'{stage} mechanisms {arms}')
    records = doc['training'].setdefault(stage, {})
    for bucket, key in enumerate(KEYS):
        entry = records.setdefault(str(bucket), {'snapshots': {}})
        if 'summary' not in entry:
            # A partially trained bucket restarts from frozen V5. Completed buckets are reused.
            entry['snapshots'].clear()
            say(f'{stage} training bucket {bucket} {key}')
            entry['summary'] = train(key, builder, weights[key], arms, entry, lambda: save(doc))
            save(doc)
        if 'selected' not in entry:
            entry['selected'], entry['selection_scores'] = select(builder, key, entry['snapshots'], arms)
            save(doc)
            say(f'{stage} bucket {bucket} selected {entry["selected"]} | ' + ', '.join(
                f'{name}={np.mean(scores):.2f}' for name, scores in entry['selection_scores'].items()))
    results = doc['results'].setdefault(stage, {})
    for point, (n, k, rw, snr, bucket) in zip(NAMES, POINTS):
        if point in results:
            continue
        case = case_at(builder, n, k, rw, snr, EVAL_SEED)
        pred, distinct, diag = decode(case, chosen(doc, stage, bucket), arms, diagnostic='H3' in arms)
        results[point] = measure(pred, case, distinct)[0]
        if diag:
            results[point]['z_fail'] = diag
        save(doc)
        ref = doc['results']['baselines'][point]['V5_v14']['score']
        say(f'{stage} {point} {results[point]["score"]:.2f} | vs V5_v14 {results[point]["score"]-ref:+.2f}')
    if stage in ('H1', 'H2'):
        for bucket in range(len(KEYS)):
            p = chosen(doc, stage, bucket)
            keys = ('eta_hvp',) if stage == 'H1' else ('w_sec', 'c_3')
            for name in keys:
                say(f'{stage} bucket {bucket} {name} ' + ' '.join(f'{x:+.4f}' for x in p[name]))
    if 'H3' in arms:
        for point in NAMES:
            z = results[point]['z_fail']
            say(f'{stage} {point} t=38 frame Z success {z["frame_success"]} | failure {z["frame_failure"]}')
    say(f'{stage} ten-point delta vs V5_v14 {mean_delta(doc, stage):+.3f} | '
        f'vs V5_matched {mean_delta(doc, stage, benchmark="V5_matched"):+.3f}')


@torch.no_grad()
def timing(doc, builder, weights):
    n, k, rw, snr, bucket = POINTS[-1]
    case = case_at(builder, n, k, rw, snr, EVAL_SEED)
    names = ('V5_v14', *(name for name in ARMS if doc['results'][name]))
    params = (weights[v4.choose_config(n, k, rw, snr)], *(chosen(doc, name, bucket) for name in names[1:]))
    active = ((), *(tuple(doc['arms'][name]) for name in names[1:]))
    receipt = dict(projection_base_seconds=37., cpu_threads=torch.get_num_threads(),
                   gpu=torch.cuda.get_device_name(CUDA), torch_version=str(torch.__version__), models={})
    for device, batch in ((torch.device('cpu'), 16), (CUDA, 64)):
        L, ell, delta, geo = tensors(case, device)
        L, ell, delta = L[:batch], ell[:batch], delta[:batch]
        gen = torch.Generator(device=device).manual_seed(EVAL_SEED + 17)
        draws = v5.random_draws(L, k, n-k, gen) + extra_draws(L, k, n-k, gen)
        jobs = tuple(params_tensor(p, device) for p in params)
        sync = torch.cuda.synchronize if device.type == 'cuda' else lambda: None
        samples = {name: [] for name in names}
        for trial in range(4):
            order = range(len(names)) if trial % 2 == 0 else reversed(range(len(names)))
            for j in order:
                sync()
                start = time.perf_counter()
                dynamics(L, ell, delta, geo, jobs[j], draws, active[j])
                sync()
                if trial:
                    samples[names[j]].append(time.perf_counter() - start)
        base = float(np.median(samples[names[0]]))
        for name in names:
            elapsed = float(np.median(samples[name]))
            rec = receipt['models'].setdefault(name, {})
            rec[device.type] = dict(frames=batch, sample_seconds=samples[name],
                                    ms_per_step=elapsed*1000./STEPS, ratio=elapsed/base)
            say(f'timing {device.type} {name} {elapsed*1000./STEPS:.3f} ms/step | {elapsed/base:.3f}x')
    for name, p, arms in zip(names, params, active):
        torch.cuda.synchronize()
        start = time.perf_counter()
        decode(case, p, arms)
        torch.cuda.synchronize()
        rec = receipt['models'][name]
        rec['gpu_b500_seconds'] = time.perf_counter() - start
        rec['projected_online_seconds'] = receipt['projection_base_seconds'] * rec['cpu']['ratio']
        say(f'timing {name} GPU B=500 {rec["gpu_b500_seconds"]:.3f}s | '
            f'peak projection {rec["projected_online_seconds"]:.2f}s')
    doc['timing'] = receipt


def assessment(doc, name):
    base, arm = doc['results']['baselines'], doc['results'][name]
    orig = sum(base[p]['V5_v14']['catastrophic'] for p in NAMES[:4])
    left = sum(arm[p]['catastrophic'] for p in NAMES[:4])
    reduction = 1. - left / orig if orig else None
    bounds = {p: paired_upper(arm[p], base[p]['V5_v14'], k, EVAL_SEED+i)
              for i, (p, (_, k, _, _, _)) in enumerate(zip(NAMES, POINTS))}
    regressions = [p for p in NAMES if bounds[p] < 0.]
    overall, waterfall = mean_delta(doc, name), mean_delta(doc, name, NAMES[4:7])
    peak = doc['timing']['models'][name]['projected_online_seconds']
    gates = dict(mean_gain=overall >= 1.5,
                 high_or_waterfall=(reduction is not None and reduction >= .4) or waterfall >= 2.,
                 no_significant_regression=not regressions, projected_online=peak < 65.)
    return dict(go=all(gates.values()), mean_gain=overall, waterfall_gain=waterfall, high_catastrophic=[orig, left],
                catastrophic_reduction=reduction, regressions=regressions, paired_upper=bounds,
                projected_online_seconds=peak, gates=gates)


def report(doc):
    results = doc['results']
    labels = [name for name in ARMS if results[name]]
    decisions = {name: assessment(doc, name) for name in labels}
    best = max(labels, key=lambda name: (decisions[name]['go'], decisions[name]['mean_gain']))
    go = decisions[best]['go']
    doc['decision'] = dict(candidate=best, go=go, arms=decisions)
    s = decisions[best]
    lines = ['# Task 27 Phase 0 实测报告', '',
             f'**{"GO" if go else "NO-GO"}**。{best} 相对冻结 V5 十点均差 **{s["mean_gain"]:+.2f} 分/H**。', '',
             '## 10 点合成面板', '',
             '每格为 Eq.(8) 分 / 信息位错比特 / >20b 灾难帧 / 六轨不同终态数 D。'
             '每点 500 帧，训练、选优、评估种子依次为 26261201、26261202、26261203。'
             '五列基线直接沿用 Task 26 收据。`ML_upper` 是真值与四路基线输出构成的有限候选似然代理。', '',
             '| 点 | N/K · rw · SNR(dB) | ' + ' | '.join((*BASES, *ARMS)) + ' |',
             '|---|---|' + '---:|' * (len(BASES) + len(ARMS))]

    def cell(r):
        if r is None:
            return '—'
        d = '—' if r['D'] is None else f'{r["D"]:.2f}'
        return f'{r["score"]:.2f} / {r["errors"]} / {r["catastrophic"]} / {d}'

    for point, (n, k, rw, snr, _) in zip(NAMES, POINTS):
        row = results['baselines'][point]
        vals = [cell(row[label]) for label in BASES] + [cell(results[label].get(point)) for label in ARMS]
        lines.append(f'| {point} | {n}/{k} · {rw} · {snr:.2f} | ' + ' | '.join(vals) + ' |')
    keep = ' + '.join(doc['arms']['H4']) or '无合格机制，跳过 H4'
    net = '，'.join(f'{h} {v:+.3f}' for h, v in doc['H4_eligibility'].items())
    lines += ['', f'H4 准入按相对 `V5_matched` 的十点均差严格 `>0`，实测 {net} 分/H。H4 = {keep}。'
              'H4 的机制准入和结果报告共用这十点，属于自适应探针。', '',
              '## 分区收益', '', '单元格为对 `V5_v14` / `djBP500` 的均分差（分/H）。', '',
              '| 分区 | ' + ' | '.join(labels) + ' |', '|---|' + '---:|' * len(labels)]
    for title, points in (*REGIONS, ('全部 10 点', NAMES)):
        vals = [f'{mean_delta(doc, h, points):+.2f} / {mean_delta(doc, h, points, "djBP500"):+.2f}' for h in labels]
        lines.append(f'| {title} | ' + ' | '.join(vals) + ' |')
    verification = doc.get('verification', {}).get('H4_bucket1')
    if verification:
        scores = verification['p5_p6_scores']
        lines += ['', f'H4 桶 1 的四个快照用非捕获前向复算后仍选中第 {verification["selected"]} 步。'
                  f'P5/P6 复算分别为 {scores["P5"]:.2f} / {scores["P6"]:.2f} 分/H。']
    lines += ['', '## 零残差与诊断', '',
              '每臂每桶使用相同 64 帧、相同 V5 随机数核对首拍状态及完整 50 步读出分差。'
              'H1 用零初始化混合权重启用即时 QAM，H2 用零初始化权重接入上一拍自旋。'
              '各桶使用 CUDA Graph Adam 360 次更新，每 8 次重挖 OHFM，按独立 3×500 帧面板从四个快照择优。'
'六轨共用参数表并各自演化 50 步，每步由冻结旧态算一次校验力和一次同步更新。'
'H1 的二阶行遍历使用对偶数乘加，步间状态按节点或校验存储，终态读出使用 10 个候选。', '',
              '| 臂 | 桶 0/1/2/3 选中更新 | 最大首拍残差 | 最大终态残差 | 最大绝对分差 |',
              '|---|---|---:|---:|---:|']
    for h in labels:
        records = list(doc['training'][h].values())
        s0 = [r['step0'] for r in records]
        selected = '/'.join(r['selected'] for r in records)
        lines.append(f'| {h} | {selected} | {max(r["max_u"] for r in s0):.3g} | '
                     f'{max(r["terminal_max_u"] for r in s0):.3g} | {max(abs(r["delta_score"]) for r in s0):.3g} |')
    lines += ['', 'H1/H2 选中曲线在 `t=0,9,19,29,39,49` 的值如下。JSON 保存全部 50 个时间点。', '',
              '| 桶 | H1 `eta_hvp` | H2 `w_sec` | H2 `c_3` |', '|---|---|---|---|']
    for i in range(len(KEYS)):
        schedule = [(chosen(doc, h, i), field) for h, field in (('H1', 'eta_hvp'), ('H2', 'w_sec'), ('H2', 'c_3'))]
        lines.append(f'| {i} | ' + ' | '.join(' '.join(f'{p[field][t]:+.3f}' for t in (0, 9, 19, 29, 39, 49))
                                            for p, field in schedule) + ' |')
    lines += ['', 'H3 在最后一个全幅门控时刻 `t=38` 记录六轨 Z 的帧均值，按最终读出信息位是否全对分组。'
              '噪声标定与硬违约计数共用原始校验位 LLR。轨级统计按该拍硬判决是否全对分组。', '',
              '| 点 | 成功 n / 均值 / P10 / P50 / P90 | 失败 n / 均值 / P10 / P50 / P90 |',
              '|---|---|---|']
    for point in NAMES:
        z = results['H3'][point]['z_fail']
        groups = [z['frame_success'], z['frame_failure']]
        lines.append(f'| {point} | ' + ' | '.join(
            f'{g["n"]} / ' + ' / '.join(f'{g[name]:.2f}' for name in ('mean', 'p10', 'p50', 'p90'))
            if g['n'] else '0 / —' for g in groups) + ' |')
    def pooled(group):
        groups = [results['H3'][point]['z_fail'][group] for point in NAMES]
        n = sum(g['n'] for g in groups)
        return sum(g['n'] * g['frac_gt_2p5'] for g in groups if g['n']) / n if n else None

    def percentage(value):
        return f'{value:.1%}' if value is not None else '—'

    lines += ['', '超过名义阈值 `Z > 2.5` 的样本占比，'
              f'帧均值按成功/失败分组为 {percentage(pooled("frame_success"))} / {percentage(pooled("frame_failure"))}，'
              f'单轨为 {percentage(pooled("track_success"))} / {percentage(pooled("track_failure"))}。']
    lines += ['', '## 耗时与决策', '',
              f'P10 为 `N=3888, rw9`。CPU 单线程 B=16、{doc["timing"]["gpu"]} B=64 用三次热运行中位数除以 50。'
              'GPU B=500 计入生成扰动及 10 候选读出。线上峰值按 Task 26 的原生 37.0 s 乘本机 CPU 倍率外推。'
              '规划门槛为 65 s，评测上限为 120 s。', '',
              '| 臂 | CPU ms/步 · 倍率 | GPU ms/步 · 倍率 | GPU B=500 s | 线上外推 s |',
              '|---|---:|---:|---:|---:|']
    for h, r in doc['timing']['models'].items():
        lines.append(f'| {h} | {r["cpu"]["ms_per_step"]:.3f} · {r["cpu"]["ratio"]:.3f}× | '
                     f'{r["cuda"]["ms_per_step"]:.3f} · {r["cuda"]["ratio"]:.3f}× | '
                     f'{r["gpu_b500_seconds"]:.3f} | {r["projected_online_seconds"]:.1f} |')
    lines += ['', '单点退步沿用 Task 26 的配对 bootstrap。每点重采样 12,000 次，'
              '十点 Bonferroni 校正后差值的单侧 99.5% 上界低于 0 才记显著退步。', '',
              '| 臂 | 十点均差 ≥+1.5 | 高 SNR 灾难帧降 ≥40% 或瀑布均涨 ≥+2.0 | 显著退步点 | 外推 <65 s | 结论 |',
              '|---|---:|---|---|---:|---|']
    for h, r in decisions.items():
        reduction = '—' if r['catastrophic_reduction'] is None else f'{r["catastrophic_reduction"]:+.1%}'
        a, b = r['high_catastrophic']
        lines.append(f'| {h} | {r["mean_gain"]:+.2f} | {a}→{b}（降幅 {reduction}）或 {r["waterfall_gain"]:+.2f} | '
                     f'{", ".join(r["regressions"]) or "无"} | {r["projected_online_seconds"]:.1f} | '
                     f'{"GO" if r["go"] else "NO-GO"} |')
    lines += ['', '阶段墙钟（秒） ' + ' / '.join(f'{s} {doc["completed"][s]:.1f}' for s in STAGES[:-1]) + '。']
    REPORT.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    say(f'{"GO" if go else "NO-GO"} | {best} {s["mean_gain"]:+.3f} points/H | {REPORT.name}')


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
    torch.set_num_threads(1)
    started = time.perf_counter()
    say(f'{stage} starting')
    if stage == 'report':
        report(doc)
    else:
        bank = v5.loads(v5.WEIGHTS / 'params_v14.json')
        if bank['use_post']:
            raise ValueError('expected frozen V5 with ten-candidate readout')
        weights = {(c['N'], c['K'], c['band'], c['snr_band']): v5.decode_bucket(base64.b64decode(c['encoded']))
                   for c in bank['configs']}
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp:
            builder = LowFour(Path(temp))
            if stage == 'timing':
                timing(doc, builder, weights)
            else:
                run_arm(stage, doc, builder, weights)
    doc['completed'][stage] = time.perf_counter() - started
    save(doc)
    say(f'{stage} complete | {doc["completed"][stage]:.1f}s')


if __name__ == '__main__':
    main()
