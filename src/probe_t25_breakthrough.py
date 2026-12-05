"""Task 25 Phase 0.6. Synthetic 16-QAM LDPC probes on a synchronous K-spin trunk."""
from __future__ import annotations

import json
import math
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as recompute

import qaia_v4 as v4
import task24 as t24

OUT = v4.WEIGHTS / 'task25_breakthrough.json'
SEED, TRAIN_SEED, FRAMES, FAST = 20261203, 20261204, 500, 64
T, S = v4.STEPS, v4.STATES
GPU = torch.device('cuda:0')
RUNS = {'B1': (250, .001, .0001, 6.2), 'B2': (250, .001, .0001, 6.2),
        'B3': (450, .0012, .00008, 6.0)}
OU = ('sigma_h0', 'sigma_hp0', 'rho_ou', 'rho_hp', 'sig_ou', 'c_ou')
NB = ('k_nb_sat', 'k_nb_unsat', 'g_low', 'kappa_ch')

def codewords(info, idx):
    k = info.shape[-1]
    return torch.cat((info, v4.parity_of(info, idx, k + len(idx), k)), -1)

def make_case(p, seed, frames, builder, device=GPU):
    n, rate, rw, snr = (p[key] for key in ('N', 'R', 'rw', 'snr'))
    k = round(n * rate)
    gs, ws = np.random.SeedSequence([seed, n, round(rate * 1e6), rw, round(snr * 100)]).spawn(2)
    packed, weight, degree, _ = t24.topology((n, k, f'rw{rw}'), np.random.default_rng(gs), builder, False)
    rng = np.random.default_rng(ws)
    info = rng.integers(0, 2, (frames, k), dtype=np.uint8)
    parity = np.pad(info, ((0, 0), (0, 1)))[:, np.minimum(packed, k)].sum(-1) & 1
    llr = t24.sd.modulate_awgn_llr_16qam(np.concatenate((info, parity), 1), snr, rng)
    g = lambda x, dtype: torch.as_tensor(x, dtype=dtype, device=device)
    L, rows = g(llr, torch.float32), g(np.minimum(packed[:, :rw - 1], k), torch.long)
    geo = (rows, g(weight - 7, torch.float32), g(degree[:k], torch.float32))
    return (L, v4.channel_terms(L, snr), g(info, torch.long), L.new_full((frames, 1), snr)), geo

def run_sync(data, geo, e, x, gen, *, checkpoint=False, collect=0, bias=None, plain=False):
    L, ell, info, snr = data
    idx, w, degree = geo
    b, k = info.shape
    m, width, flat = *idx.shape, idx.flatten()
    rep = lambda a: a.repeat_interleave(S, 0)
    L, delta = rep(L), rep(((snr - v4.SNR_MID[0]) * .5).clamp(-2, 2))
    l0, l1, l2, l3 = rep(ell).unbind(-1)
    li, lp = L.split((k, m), 1)
    rms = (L.square().mean(1, keepdim=True) + 1e-6).sqrt()
    sch = v4.schedule(e | {'sig_traj_b': L.new_zeros(())}, delta, L.new_zeros(b * S), w, degree.clamp_min(1).log())
    rand = lambda *shape: torch.rand(shape, dtype=L.dtype, device=L.device, generator=gen) * 2 - 1
    normal = lambda ref: torch.randn(ref.shape, dtype=L.dtype, device=L.device, generator=gen)
    z_u, z_v = rand(b * S, k), rand(b * S, k)
    conf = torch.tanh(e['kappa0'] * li.abs())
    low = 1 - conf.square()
    if not plain:
        z_u = (.35 + 1.65 * (1 - conf)) * z_u.sign()
    init = (e['c0'] * li + e['sigma_u0'] * rms * (e['pert_floor'] + (1 - e['pert_floor']) * low) * z_u,
            e['sigma_v0'] * rms * z_v)
    zn, zc = rand(3, T, b * S, k).sum(0), rand(3, T, b * S, m).sum(0)
    zero, zero_p = torch.zeros_like(li), torch.zeros_like(lp)
    ou, nb = 'rho_ou' in x, 'k_nb_sat' in x
    em = torch.ones_like(lp) if plain else (x['sigma_em0'] * normal(lp)).exp().clamp(.2, 8)
    ni = x['sigma_h0'] * low * normal(li) if ou else zero
    hp = x['sigma_hp0'] * (1 - torch.tanh(e['kappa0'] * lp.abs()).square()) * normal(lp) if ou else zero_p
    field = bias[0] * low * normal(li) if bias is not None else None
    state = (*init, zero, zero, zero, zero, em, zero, ni, hp)
    mask = (idx < k).to(L.dtype)
    inv_w, inv_d = mask.sum(-1).clamp_min(1).reciprocal(), degree.clamp_min(1).reciprocal()

    def step(t, u, v, spin_avg, ef, rms2, last_check, em, fr_prev, ni, hp):
        g = {key: sch[key][t] for key in v4.CURVES}
        beta, rchk = g['beta'] * sch['bscale'], sch['r_chk'][t]
        y = beta * (u + g['eta_nag'] * v)
        spin, check_spin = y.clamp(-12, 12).tanh(), (rchk * y).clamp(-12, 12).tanh()
        sr = F.pad(check_spin, (0, 1), value=1).index_select(1, flat).reshape(-1, m, width)
        E = sr.prod(-1)
        alpha = g['alpha_loggap']
        h = torch.cat(((g['c_ext_qam'] * last_check).clamp(-18, 18), (alpha * E).clamp(-.99995, .99995).atanh()), 1)
        h0, h1 = h[:, 0::2], h[:, 1::2]
        q0 = torch.logaddexp(l0 + h1, l1 - h1) - torch.logaddexp(l2 + h1, l3 - h1)
        q1 = torch.logaddexp(l0 + h0, l2 - h0) - torch.logaddexp(l1 + h0, l3 - h0)
        lt, lpar = ((1 - g['q_qam']) * L + g['q_qam'] * torch.stack((q0, q1), -1).flatten(1)).split((k, m), 1)
        # Fade the added fields over steps 31–38, then set them exactly to zero.
        cold = min(1., max(0., (38 - t) / 8.))
        if ou and cold:
            lpar = lpar + cold * hp
            hp = x['rho_hp'][t] * hp
        if field is not None and t < 35:
            lt = lt + bias[1] ** t * field
        s_ch = (.5 * lpar).clamp(-14, 14).tanh()
        P = s_ch * E
        f_m = .5 * (1 - P)
        cac = g['k_cac'] * (1 - em) + g['k_cac_hp'] * (em - P) + g['sig_chk_log'] * f_m * zc[t]
        if nb:
            bar_phi = F.pad(fr_prev, (0, 1)).index_select(1, flat).reshape(-1, m, width).sum(-1) * inv_w
            cac = cac + (x['k_nb_sat'][t] * (1 - f_m) + x['k_nb_unsat'][t] * f_m) * bar_phi
        bound = 2.5 if nb else 1.8
        lam = sch['lam_row'][t] * sch['lscale'] * cac.clamp(-bound, bound).exp()
        a = alpha * s_ch
        f, G = v4._edges(sr, a, lam * (1 - g['omega'] * P) / (1 + g['tau'] * P), (lam * a).square(), width)
        scatter = lambda r: L.new_zeros((b * S, k + 1)).index_add_(1, flat, r.reshape(b * S, -1))[:, :k]
        agg, gam, frust = scatter(f), scatter(G), scatter(f_m[..., None].expand_as(f)) * inv_d
        tap = g['gamma_tap'] * sch['tscale'] * sch['bscale'] * rchk * sch['d_tap'][t] * gam * spin_avg
        ceff = (sch['dscale'][t] * agg - tap) / (1 + g['c_pre_log'] * gam).clamp_min(1e-6).sqrt()
        csfc = ceff + g['k_sfc'] * (ceff - ef)
        s2 = spin.square()
        kap = torch.where(spin * csfc >= 0, g['kappa_gate'], g['kappa_opp'])
        check = (1 - kap * s2) * csfc
        gate = 1 - cold * x['g_low'][t] * (1 - (x['kappa_ch'] * lt.abs()).tanh().square()) if nb and cold else 1
        channel = g['c_ch'] * sch['cscale'] * (1 - g['rho_ch'] * s2) * lt * gate
        noise = (g['sig_base_log'] + g['sig_frust_log'] * frust + g['sig_unc_log'] * (1 - s2)) * rms * zn[t]
        force = channel + g['eta_tr'] * spin * (1 - .99 * s2).sqrt() + check - u + noise
        if ou and cold:
            ni = x['rho_ou'][t] * ni + x['sig_ou'][t] * frust * rms * zn[t]
            force = force + cold * x['c_ou'][t] * ni
        elif t == 38:
            ni, hp = zero, zero_p
        ms = g['rho_rms'] * rms2 + (1 - g['rho_rms']) * force.square()
        vn = g['mu'] * v + g['dt'] * force / (1 + g['c_rms_log'] * ms).clamp_min(1e-6).sqrt()
        return (u + vn, vn, g['ema'] * spin_avg + (1 - g['ema']) * check_spin,
                g['rho_sfc'] * ef + (1 - g['rho_sfc']) * ceff, ms, check,
                g['rho_cac'] * em + (1 - g['rho_cac']) * P, frust if nb else zero, ni, hp)

    trace = []
    for t in range(T):
        state = recompute(step, t, *state, use_reentrant=False, preserve_rng_state=False) if checkpoint else step(t, *state)
        if t >= T - collect:
            trace.append(state[0].view(b, S, k))
    return state[0].view(b, S, k), trace

def generator(seed, device=GPU):
    return torch.Generator(device=device).manual_seed(seed)
def make_pool(idx, n, b, bounds, gen):
    info = torch.randint(2, (b, n - len(idx)), device=GPU, generator=gen)
    bits = codewords(info, idx).view(b, n // 2, 2)
    levels = torch.as_tensor(t24.sd._PAM4_LEVELS, device=GPU, dtype=torch.float32)
    lo, hi = bounds
    snr = lo + (hi - lo) * torch.rand((b, 1), device=GPU, generator=gen)
    var = .5 * torch.pow(10., -snr / 10.)
    rx = levels[2 * bits[..., 0] + bits[..., 1]] + var.sqrt() * torch.randn((b, n // 2), device=GPU, generator=gen)
    a, b1, c, d = (-(rx[..., None] - levels).square() / (2 * var[..., None])).unbind(-1)
    L = torch.stack((torch.logaddexp(a, b1) - torch.logaddexp(c, d),
                     torch.logaddexp(a, c) - torch.logaddexp(b1, d)), -1).flatten(1)
    return L, v4.channel_terms(L, snr), info, snr

def train(name, start, geo_bank, bias, warm):
    steps, lr0, lrmin, low = RUNS[name]
    model = v4.warm(start, GPU)
    initial = {'sigma_em0': .25}
    if name in ('B1', 'B3'):
        sig, rho = bias or (.8, .92)
        initial.update(sigma_h0=sig, sigma_hp0=.2, rho_ou=[rho] * T, rho_hp=[rho] * T,
                       sig_ou=[.08] * T, c_ou=[1.] * T)
    if name in ('B2', 'B3'):
        initial.update(k_nb_sat=[0.] * T, k_nb_unsat=[0.] * T, g_low=[0.] * T, kappa_ch=.4)
    raw = {k: torch.nn.Parameter(torch.as_tensor(warm.get(k, v), device=GPU, dtype=torch.float32).clone()) for k, v in initial.items()}
    caps = {'rho_ou': (.5, .995), 'rho_hp': (.5, .995), 'g_low': (0., .95), 'kappa_ch': (.05, 2.)}
    effective = lambda: {k: p.clamp(*caps.get(k, (-3., 3.) if k in NB else (0., 4.))) for k, p in raw.items()}
    pars = list(model.parameters()) + list(raw.values())
    opt = torch.optim.Adam(pars, lr=lr0, fused=True)
    data_rng, state_rng = generator(TRAIN_SEED + 17), generator(TRAIN_SEED + 31)
    stats = dict(pool_mid=192, pool_high=256, selected=0, suboptimal=0, edge_fill=0, excluded_ml_noise=0)
    losses, started = [], time.perf_counter()
    for i in range(steps):
        high = i % 2
        pick = int(torch.randint(len(geo_bank['idx']), (), device=GPU, generator=data_rng))
        idx = geo_bank['rowcols'][pick].view(geo_bank['n'] - geo_bank['k'], -1)
        geo = (idx, geo_bank['w_m'][pick], geo_bank['d'][pick])
        with torch.no_grad():
            pool = make_pool(idx, geo_bank['n'], 256 if high else 192, (7.25, 7.6) if high else (low, 7.25), data_rng)
            u, _ = run_sync(pool, geo, model.effective(), effective(), state_rng)
            hard, truth, ll = (u < 0).long(), pool[2], pool[1].double()
            best_err, track = (hard != truth[:, None]).sum(-1).min(1)
            gap = v4.pair_metric(codewords(truth[:, None], idx), ll)[:, 0] - v4.pair_metric(codewords(hard, idx), ll).amax(1)
            trap, edge = (best_err > 0) & (gap > 0), (best_err == 0) & (gap >= 0)
            a = torch.where(trap)[0]
            a = a[gap[a].argsort()[:24]]
            z = torch.where(edge)[0]
            margin = u[z, track[z]].abs().amin(1)
            picked = torch.cat((a, z[margin.argsort()[:24 - len(a)]]))
            if len(picked) != 24:
                raise RuntimeError(f'{name}: OHFM pool yielded {len(picked)} eligible frames')
            stats['selected'] += 24
            stats['suboptimal'] += len(a)
            stats['edge_fill'] += 24 - len(a)
            stats['excluded_ml_noise'] += int((~trap & ~edge).sum())
        batch = tuple(v[picked] for v in pool)
        opt.param_groups[0]['lr'] = lrmin + .5 * (lr0 - lrmin) * (1 + math.cos(math.pi * i / (steps - 1)))
        opt.zero_grad(set_to_none=True)
        _, trace = run_sync(batch, geo, model.effective(), effective(), state_rng, checkpoint=True, collect=4)
        winner = 0.
        for weight, state in zip((.04, .07, .14, .75), trace):
            margin = state * (1 - 2 * batch[2][:, None])
            ber = (.75 * torch.sigmoid(-4 * margin) + .25 * torch.sigmoid(-1.5 * margin)).mean(-1)
            winner = winner + weight * (.08 * (math.log(S) - torch.logsumexp(-ber / .08, 1)))
        loss = torch.log(1e-4 + winner.mean())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(pars, 5., error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            for key, cap in caps.items():
                if key in raw:
                    raw[key].clamp_(*cap)
        losses.append(float(loss.detach()))
        if i == 0 or (i + 1) % 25 == 0:
            print(f'{name} {i + 1}/{steps} loss={losses[-1]:.4f}', flush=True)
    e = {key: value.tolist() if key in v4.CURVES else value for key, value in v4.params_from_model(model).items()}
    e['sig_traj_b'] = 0.
    return dict(optimizer_updates=len(losses), checkpoint=True, lr=[lr0, lrmin], snr=[low, 7.6], ohfm=stats,
                loss=losses, seconds=time.perf_counter() - started, params=e, extra={k: v.detach().tolist() for k, v in effective().items()}, warm_components=list(warm))

def metric(pred, truth):
    errors = int((pred != truth).sum())
    return dict(errors=errors, score=t24.score(errors / truth.numel()))
@torch.no_grad()
def decode(data, geo, e, x, seed, bias=None, plain=False):
    gen = generator(seed, data[0].device)
    started = time.perf_counter()
    u = torch.cat([run_sync(chunk, geo, e, x, gen, bias=bias, plain=plain)[0] for chunk in zip(*(v.split(64) for v in data))])
    bits = (u < 0).long()
    energy = v4.pair_metric(codewords(bits, geo[0]), data[1].double())
    pred = bits[torch.arange(len(u), device=u.device), energy.argmax(1)]
    equal = (bits[:, :, None] == bits[:, None, :]).all(-1)
    distinct = (~equal.tril(-1).any(-1)).sum(-1).float().mean().item()
    return metric(pred, data[2]) | dict(distinct_codewords_mean=distinct, seconds=time.perf_counter() - started), u, pred

def mrb(cols, hard, reliability, m):
    basis, combo, dep = [0] * m, [0] * m, []
    for c in reliability.argsort(kind='stable'):
        v, mask = cols[c], 0
        while v:
            p = v.bit_length() - 1
            if not basis[p]:
                basis[p], combo[p] = v, mask ^ (1 << len(dep))
                dep.append(c)
                break
            v, mask = v ^ basis[p], mask ^ combo[p]
        if len(dep) == m:
            break
    if len(dep) != m:
        raise RuntimeError('H is not full row rank')
    free = hard.copy()
    free[dep] = 0
    rhs, sol = 0, 0
    for c in np.flatnonzero(free):
        rhs ^= cols[c]
    while rhs:
        p = rhs.bit_length() - 1
        rhs, sol = rhs ^ basis[p], sol ^ combo[p]
    free[dep] = [(sol >> j) & 1 for j in range(m)]
    return free

@torch.no_grad()
def osd0(data, geo, e, u, pred, base):
    started = time.perf_counter()
    L, ell, truth, snr = data
    idx = geo[0]
    k, m = truth.shape[1], len(idx)
    uf = u.mean(1)
    beta = e['beta'][-1] * (e['delta_chk'][-1] + e['beta_snr'] * ((snr - v4.SNR_MID[0]) * .5).clamp(-2, 2)).exp()
    E = F.pad((beta * uf).tanh(), (0, 1), value=1)[:, idx].prod(-1)
    soft = torch.cat((uf, L[:, k:] + 2 * E.clamp(-.99995, .99995).atanh()), 1)
    hard = (soft < 0).long()
    unsat = (codewords(hard[:, :k], idx)[:, k:] != hard[:, k:]).any(1)
    low = soft.abs().amin(1) < .25
    ids = torch.where(unsat | low)[0]
    cols = [0] * k + [1 << r for r in range(m)]
    for r, row in enumerate(idx.tolist()):
        for c in row:
            if c < k:
                cols[c] |= 1 << r
    picked, rel = hard[ids].cpu().numpy(), soft[ids].abs().cpu().numpy()
    out = pred.clone()
    elapsed_ge, accepted = 0., 0
    if len(ids):
        tick = time.perf_counter()
        projected = np.stack([mrb(cols, w, r, m) for w, r in zip(picked, rel)])
        elapsed_ge = time.perf_counter() - tick
        cand = torch.as_tensor(projected, device=L.device)
        encoded = codewords(cand[:, :k], idx)
        if not torch.equal(encoded, cand):
            raise RuntimeError('OSD-0 returned a word outside the code space')
        words = torch.stack((codewords(pred[ids], idx), cand), 1)
        ll = v4.pair_metric(words, ell[ids].double())
        take = ll[:, 1] > ll[:, 0]
        accepted = int(take.sum())
        out[ids] = torch.where(take[:, None], cand[:, :k], pred[ids])
    result = metric(out, truth)
    seconds = time.perf_counter() - started
    return result | dict(delta_score=result['score'] - base['score'], triggered=len(ids), unsat=int(unsat.sum()),
                         low_margin=int(low.sum()), accepted=accepted, trigger_ratio=len(ids) / len(L), seconds=seconds,
                         ms_per_frame=1000 * seconds / len(L), ms_per_projection=1000 * elapsed_ge / len(ids) if len(ids) else None)

def save(payload):
    tmp = OUT.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2) + '\n', encoding='utf-8')
    tmp.replace(OUT)

def main():
    if not torch.cuda.is_available() or 'RTX 5080' not in torch.cuda.get_device_name(GPU):
        raise RuntimeError('Training requires the RTX 5080')
    src = json.loads((v4.WEIGHTS / 'task25_probe.json').read_text(encoding='utf-8'))
    old = src['part_b']['points']
    if (src['seeds']['part_b'], src['frames_per_point'], len(old)) != (SEED, FRAMES, 7):
        raise ValueError('Expected the saved seven-point synthetic baseline')
    rows = [dict(point=r['point'], baseline=r['baselines'] | {'ML': r['ML'], **{k: r['models'][k] for k in ('S0', 'M1')}}) for r in old]
    result = (json.loads(OUT.read_text(encoding='utf-8')) if sys.argv[1:] == ['--resume'] else
              dict(phase='0.6', status='running', seed=SEED, training_seed=TRAIN_SEED, frames=FRAMES, gpu=torch.cuda.get_device_name(GPU),
                   torch_version=torch.__version__, trajectories=S, synchronous_steps=T, points=rows, training={}))
    rows = result['points']
    start = v4.load_bucket(t24.PARAMS, 1296, 648, 9., 7.0)
    with tempfile.TemporaryDirectory(prefix='task25-breakthrough-', ignore_cleanup_errors=True) as tmp:
        builder = t24.LowFour(Path(tmp))
        cases = [make_case(r['point'], SEED, FRAMES, builder) for r in rows]
        if 'B0' not in result:
            tick = time.perf_counter()
            grid = [(s, r) for s in (0., .4, .8, 1.5, 2.5) for r in (.85, .92)]
            e = v4.effective_values(start, GPU)
            for i in (0, 1, 2, 4):
                data, geo = cases[i]
                rows[i]['B0'] = [dict(sigma_h=s, rho_h=r, **decode(tuple(x[:FAST] for x in data), geo, e, {}, SEED + i * 7919,
                                                                bias=(s, r), plain=True)[0]) for s, r in grid]
            sweep = [rows[i]['B0'] for i in (0, 1, 2, 4)]
            best = min(range(len(grid)), key=lambda j: sum(r[j]['errors'] for r in sweep) if sweep[2][j]['errors'] <= sweep[2][0]['errors'] else math.inf)
            result['B0'] = dict(frames=FAST, seconds=time.perf_counter() - tick, selected=grid[best] if best else None,
                                bucket=[1296, 648, 'rw9', 'mid'], selection='min total bit errors under no 8 dB regression')
            print(f"B0 {result['B0']}", flush=True)
            save(result)
        bank = t24.geometry_bank((1296, 648, 'rw9'), 25, builder, GPU)
        for name in RUNS:
            if name not in result['training']:
                warm = {p: x for variant, keys in (('B1', OU), ('B2', NB)) if name == 'B3'
                        and sum(r[variant]['errors'] for r in rows) < sum(r['baseline']['M1']['errors'] for r in rows)
                        and all(r[variant]['errors'] <= r['baseline']['M1']['errors'] for r in rows if r['point']['snr'] == 8)
                        for p, x in result['training'][variant]['extra'].items() if p in keys}
                result['training'][name] = train(name, start, bank, result['B0']['selected'], warm)
                save(result)
            trained = result['training'][name]
            e = v4.effective_values(trained['params'], GPU)
            x = {k: torch.as_tensor(v, device=GPU) for k, v in trained['extra'].items()}
            for i, (row, (data, geo)) in enumerate(zip(rows, cases)):
                if name in row and (name != 'B3' or 'B4' in row):
                    continue
                row[name], u, pred = decode(data, geo, e, x, SEED + i * 7919)
                print(f"{name} {row['point']} score={row[name]['score']:.3f}", flush=True)
                save(result)
                if name == 'B3':
                    row['B4'] = osd0(data, geo, e, u, pred, row[name])
                    save(result)
    result['status'] = 'complete'
    save(result)

if __name__ == '__main__':
    main()
