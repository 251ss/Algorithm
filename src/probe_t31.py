"""Task 31 Phase 0, synthetic QAIA architecture probe."""
from __future__ import annotations

import argparse
import base64
import _ctypes
import os
import functools
import gc
import json
import math
import tempfile
import time
from statistics import mean, median

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

import qaia_v6 as v6
import probe_t30 as t30
from probe_t25 import eq8_score, make_case
from probe_t26 import codewords, tensors
from probe_t28 import low_cycle
from task25 import mining
from train_full import clip_grad_norm_graph_safe

v4, v5 = v6.v4, v6.v5
GPU = torch.device('cuda:0')
STATE, REPORT = (v6.WEIGHTS / x for x in ('task31_probe.json', 'TASK31_PROBE_REPORT.md'))
TRAIN, SELECT, EVAL = 31261201, 31261202, 30261203
B, TRACKS, STEPS, PANEL = t30.B, t30.TRACKS, t30.STEPS, t30.PANEL
ARMS = ('V7A', 'V7B', 'V7C', 'V7D')
BASES = ('V6', 'jBP50', 'jBP200', 'ML_upper')
REGIME = t30.REGIME
XRAY = (1, 10, 18, 19, 20, 30, 40, 50)
WARM = dict(W=(1296,648,'rw8','mid'), G=(1296,648,'rw9','mid'),
            H1=(1296,864,'rw9','low'), H2=(1944,1458,'rw7','low'))
SPECS = dict(W=[(n,n//2,rw,5.9,7.6) for n in (648,1296) for rw in (7,8)],
             G=[(n,n//2,9,6.3,7.3) for n in (648,1296)],
             H1=[(1296,864,9,8.6,9.6)], H2=[(1944,1458,7,10.1,11.1)])
CORE = dict(gamma_nb=(0.,1.5,0.), p_hvp=(.15,1.5,1.),
            gamma_cav=(-1.5,1.5,0.), c_ext_u=(-.5,1.5,0.))
MEM = dict(rho_z=(.5,.98,.90), rho_a=(.5,.98,.90))
DSB = dict(beta_hard=(1.5,8.,3.), lam_dsb=(0.,1.5,.10))
PAIR = dict(w_pair=(0.,2.,1.))
DIV = dict.fromkeys(('sig_b0','sig_l0','sig_dt0'), (0.,.35,0.))
V6_LIMIT = v6.EXTRA | dict(eps_hvp=(0.,.50,.01), inv_ucap=(0.,.60,0.))
SUP = ((24,34,42,46,48,49), (.03,.04,.06,.09,.13,.65))
SMOOTH = ((14,24,34,42,47,49), (.06,.08,.10,.12,.14,.50))
WARM_SUP = ((42,46,48,49), (.05,.08,.12,.75))


def log(*args):
    print(*args, flush=True)


def save(doc):
    temp = STATE.with_suffix('.tmp')
    temp.write_text(json.dumps(doc, allow_nan=False, separators=(',', ':')), encoding='utf-8')
    temp.replace(STATE)


def load():
    if STATE.exists():
        return json.loads(STATE.read_text(encoding='utf-8'))
    old = json.loads(t30.STATE.read_text(encoding='utf-8'))
    points = {p: list(x) for p,x in PANEL.items()}
    assert (old['frames'], old['seeds']['eval'], old['points']) == (B, EVAL, points)
    return dict(points=points, frames=B, seeds=dict(train=TRAIN, select=SELECT, eval=EVAL),
                baseline_source=t30.STATE.name, panel={p: {'c4': r['c4']} for p,r in old['panel'].items()},
                metrics={p: {a: old['metrics'][p][a] for a in BASES} for p in PANEL},
                xray={'V6': old['xray']['V6'], 'failed': old['xray']['failed']},
                training={}, completed=[])


def limits(arm):
    return CORE | (MEM if arm != 'V7A' else {}) | (DSB if arm == 'V7C' else {}) | (PAIR if arm == 'V7D' else {})


def cold():
    lin = lambda a,b: np.linspace(a,b,STEPS,dtype=np.float32)
    return v6.upgrade_from_v5(v5.upgrade(v4.baseline(), 'mid')) | dict(
        beta=lin(.25,.70), delta_chk=lin(0,0), lambda0=lin(.85,1), c_ch=lin(1,1),
        gamma_tap=lin(.35,.55), eta_hvp=lin(.15,.30), inv_ucap=lin(.06,.06), w_fe=lin(.10,.10),
        mu=lin(.65,.55), dt=lin(.25,.22), q_qam=lin(.35,.92), sigma_u0=.45, sigma_em0=.35)


def mlp(inputs, hidden, outputs):
    layer = nn.Sequential(nn.Linear(inputs, hidden), nn.Tanh(), nn.Linear(hidden, outputs), nn.Tanh())
    nn.init.zeros_(layer[2].weight)
    nn.init.zeros_(layer[2].bias)
    return layer


class Model(v6.Model):
    def __init__(self, arm, params, device):
        super().__init__(params, device=device)
        self.arm = arm
        self.cold = arm in ('V7C', 'V7D')
        self.extra = nn.ParameterDict({key: nn.Parameter(torch.full((STEPS,), .75 if self.cold and key == 'gamma_nb' else init))
                                       for key, (_, _, init) in limits(arm).items()})
        self.div = nn.ParameterDict({key: nn.Parameter(torch.tensor(init if self.cold else 0.))
                                     for key,init in zip(DIV,(.08,.08,.05),strict=True)})
        if arm != 'V7A':
            self.check_net = mlp(6 if arm == 'V7D' else 7, 10, 3)
            self.node_net = mlp(12, 16, 7)
        self.to(device)

    def effective(self):
        return (super().effective() | {key: value.clamp(*V6_LIMIT[key][:2]) for key,value in self.added.items()}
                | {key: value.clamp(*limits(self.arm)[key][:2]) for key,value in self.extra.items()}
                | {key: value.clamp(0., .35) for key,value in self.div.items()})

    @torch.no_grad()
    def project(self):
        v5.Model.project(self)
        for group, specs in ((self.added,V6_LIMIT),(self.extra,limits(self.arm)),(self.div,DIV)):
            for key,value in group.items():
                value.clamp_(*specs[key][:2])

    def forward(self, L, ell, delta, geo, draws, collect=(), *, training=False):
        return dynamics(L, ell, delta, *geo[:5], self.effective(), draws, self,
                        collect=collect, training=training)


exclusive, dual_excluding, row_edges = v6.exclusive, v6.dual_excluding, v6.row_edges


def dynamics(L, ell, delta, rows, weights, degree, info, par, p, draws, model, *, collect=(), training=False):
    """Exactly 50 synchronous updates of node/check states, independently per track."""
    b, k = len(L), len(info)
    full = model.arm == 'V7D'
    m2 = model.arm != 'V7A'
    dsb = model.arm == 'V7C'
    m, width = rows.shape
    bs = b * TRACKS
    L, delta = (x.repeat_interleave(TRACKS, 0) for x in (L, delta))
    if ell is not None:
        l0, l1, l2, l3 = ell.repeat_interleave(TRACKS, 0).unbind(-1)
    rms = (L.square().mean(1, keepdim=True) + 1e-6).sqrt()
    li = L.index_select(1, info)
    zu, zv, ze, zh, zp, zn, zc, zb, zl, zdt = draws
    if full:
        pair = ((l0 - l2) / 6.).repeat_interleave(2, dim=1)
    if m2:
        lp = L[:, -m:]
        pe = (-lp.abs()).sigmoid()
        mean_e = pe.sum(-1, keepdim=True)
        std_e = (1. + (pe * (1. - pe)).sum(-1, keepdim=True)).sqrt()
        gate_par = (3. * lp).tanh() if training else torch.where(lp < 0, -1., 1.)
    conf = (p['kappa0'] * li.abs()).tanh()
    low = p['pert_floor'] + (1 - p['pert_floor']) * (1 - conf.square())
    u = p['c0'] * li + p['sigma_u0'] * rms * low * (.35 + 1.65 * (1 - conf)) * torch.where(zu < 0, -1., 1.)
    v = p['sigma_v0'] * rms * zv
    zero = torch.zeros_like(li)
    em = (p['sigma_em0'] * ze).exp().clamp(.2, 8.)
    zeros_row = torch.zeros_like(em)
    hp = zeros_row
    if not full:
        cp = (p['kappa0'] * L.index_select(1, par).abs()).tanh()
        hp = p['sigma_hp0'] * (p['pert_floor'] + (1 - p['pert_floor']) * (1 - cp.square())) * zp
    state = (u, v, zero, zero, zero, zero, em, zero, p['sigma_h0'] * low * zh, hp, zeros_row, zero)
    bscale, lscale, tscale, cscale = [(p[n] * delta).exp() for n in ('beta_snr', 'lam_snr', 'tap_snr', 'ch_snr')]
    bscale = bscale * (p['sig_b0'] * zb).exp()
    lscale = lscale * (p['sig_l0'] * zl).exp()
    dtscale = (p['sig_dt0'] * zdt).exp()
    flat = rows.flatten()
    inv_w = (rows < k).sum(-1).clamp_min(1).reciprocal()
    inv_d = degree.clamp_min(1).reciprocal()
    log_d = degree.clamp_min(1).log()
    lrow = p['lambda0'][:, None] * (p['eta_rw'][:, None] * (weights - 7.)).exp()
    ds = (-p['gamma_deg'][:, None] * log_d).exp()
    dts = (-p['gamma_tap_deg'][:, None] * log_d).exp()
    rchk = p['delta_chk'].exp()

    def gather(x, fill=0.):
        return F.pad(x, (0, 1), value=fill).index_select(1, flat).reshape(bs, m, width)

    def scatter(*edges):
        stack = torch.stack(edges).reshape(len(edges), bs, m * width)
        return L.new_zeros((len(edges), bs, k + 1)).index_add_(2, flat, stack)[..., :k].unbind(0)

    curve_keys = (*v6.CURVES, *model.extra.keys())

    def product_of(x):
        product = x[..., 0]
        for j in range(1, width):
            product = product * x[..., j]
        return product

    def step(t, u, v, avg, ef, g2, prev, em, phi_prev, ni, hp, z, a_mem):
        g = {key: p[key][t] for key in curve_keys}
        time_coord = 2 * t / (STEPS - 1) - 1.
        mou = min(1., max(0., (38 - t) / 8.))
        beta = g['beta'] * bscale
        x_base = u + g['eta_nag'] * v
        x = beta * x_base
        x_chk = rchk[t] * (beta * (x_base - g['gamma_cav'] * prev * inv_d))
        cap = 1 + g['inv_ucap'] * x_chk.abs()
        spin, chk = x.clamp(-12, 12).tanh(), (x_chk / cap).clamp(-12, 12).tanh()
        sr = gather(chk, 1.)
        product = product_of(sr)
        alpha = g['alpha_loggap']
        lt = L
        if ell is not None:
            h_info = (g['c_ext_qam'] * prev + g['c_ext_u'] * (u - g['c_ch'] * cscale * li)).clamp(-18, 18)
            h = h_info if full else torch.zeros_like(L).index_copy(1, info, h_info)
            if not full:
                h = h.index_copy(1, par, (alpha * product).clamp(-.99995, .99995).atanh())
            h0, h1 = h[:, 0::2], h[:, 1::2]
            q0 = torch.logaddexp(l0 + h1, l1 - h1) - torch.logaddexp(l2 + h1, l3 - h1)
            q1 = torch.logaddexp(l0 + h0, l2 - h0) - torch.logaddexp(l1 + h0, l3 - h0)
            lt = (1 - g['q_qam']) * L + g['q_qam'] * torch.stack((q0, q1), -1).flatten(1)
        sch = torch.ones_like(product) if full else (.5 * (lt.index_select(1, par) + mou * hp)).clamp(-14, 14).tanh()
        parity = sch * product
        f_m = .5 * (1 - parity)
        phi_row = gather(phi_prev).sum(-1) * inv_w
        arg = g['k_cac'] * (1 - em) + g['k_cac_hp'] * (em - parity)
        arg = arg + (g['k_nb_sat'] * (1 - f_m) + g['k_nb_unsat'] * f_m) * phi_row
        if mou:
            arg = arg + g['sig_chk_log'] * f_m * zc[t]
        lam = lrow[t] * lscale * arg.clamp(-2.2, 2.2).exp()
        if m2:
            lt_par = lt[:, -m:]
            z = g['rho_z'] * z + (1 - g['rho_z']) * (f_m - (-lt_par.abs()).sigmoid())
            check_features = [parity, (em - 1.).clamp(-3., 3.), z.clamp(-2., 2.)]
            if not full:
                check_features.append((.2 * lt_par.abs()).tanh())
            check_features += [(1. - sr.square()).sum(-1) * inv_w, phi_row, torch.full_like(z, time_coord)]
            o_lam, o_fe, o_alpha = model.check_net(torch.stack(check_features, -1)).unbind(-1)
            lam = lam * (.55 * o_lam).exp()
            asym = 1. + .35 * o_fe * parity
            alpha = (alpha + .08 * (1. - alpha) * o_alpha).clamp(.5, .99998)
        a_scale = alpha.expand_as(product) if full else alpha * sch
        lam_f = lam * (1 - g['omega'] * parity) / (1 + g['tau'] * parity)
        f, gam_edge, denom = row_edges(sr, a_scale, lam, lam_f, parity, g)
        if m2:
            f = f / asym[..., None]
        if dsb:
            s_hard = (g['beta_hard'] * x_chk).clamp(-12., 12.).tanh()
            f = f + (g['lam_dsb'] * lam * sch)[..., None] * exclusive(gather(s_hard, 1.))
        agg, gam, frust = scatter(f, gam_edge, f_m[..., None].expand_as(f))
        phi = frust * inv_d
        tap = g['gamma_tap'] * tscale * bscale * rchk[t] * dts[t] * gam * avg
        pre = (1 + g['c_pre_log'] * gam).clamp_min(1e-6).sqrt()
        ceff = (ds[t] * agg - tap) / pre - g['g_nl'] * agg * (g['c_nl'] * gam).tanh()
        csfc = ceff + g['k_sfc'] * (ceff - ef)
        s2 = spin.square()
        kappa = torch.where(spin * csfc >= 0, g['kappa_gate'], g['kappa_opp'])
        check = (1 - kappa * s2) * csfc
        lt_info = lt.index_select(1, info)
        channel = g['c_ch'] * cscale * (1 - g['rho_ch'] * s2) * lt_info
        eta_hvp, transverse = g['eta_hvp'], g['eta_tr']
        dt, mu = g['dt'] * dtscale, g['mu']
        if m2:
            gate_node = (6. * x).tanh() if training else torch.where(x < 0., -1., 1.)
            gate = 1. if full else gate_par
            violations = .5 * (1. - gate * product_of(gather(gate_node, 1.)))
            phi_mean = phi.mean(-1, keepdim=True)
            phi_std = phi.std(-1, keepdim=True, unbiased=False)
            z_fail = (violations.sum(-1, keepdim=True) - mean_e) / std_e
            z_phi = ((phi - phi_mean) / (phi_std + .05)).clamp(-4., 4.) * .25
            a_mem = g['rho_a'] * a_mem + (1. - g['rho_a']) * phi
            us = u.tanh()
            features = ((.12 * u.abs()).tanh(), 1. - s2, (.20 * lt_info.abs()).tanh(),
                        (.20 * lt_info * us).tanh(), (.15 * ceff * us).tanh(),
                        (.15 * lt_info * ceff.tanh()).tanh(), phi, z_phi, a_mem,
                        (.25 * v.abs()).tanh(), (.30 * z_fail).tanh().expand_as(u), torch.full_like(u, time_coord))
            o_tap, o_xi, o_ch, o_hvp, o_tr, o_dt, o_mu = model.node_net(torch.stack(features, -1)).unbind(-1)
            tap = tap * (.55 * o_tap).exp()
            ceff = (ds[t] * agg - tap) / pre - g['g_nl'] * agg * (g['c_nl'] * gam).tanh()
            csfc = ceff + g['k_sfc'] * (ceff - ef)
            kappa = torch.where(spin * csfc >= 0, g['kappa_gate'], g['kappa_opp'])
            xi = (.55 * o_xi).exp()
            check = (1. - kappa * s2) * csfc * xi
            channel = channel * (.55 * o_ch).exp()
            eta_hvp = eta_hvp * (.55 * o_hvp).exp()
            transverse = transverse + .8 * o_tr
            dt = dt * (.5 * o_dt).exp()
            odds = (.8 * o_mu).expm1()
            mu = mu + mu * (1. - mu) * odds / (1. + mu * odds)
        if full:
            channel = channel + g['w_pair'] * pair * t30.partner(spin)
        force = channel + transverse * spin * (1 - .99 * s2).sqrt() + check - u

        # Directional derivative of the check exclusion product. No second atanh force.
        direction = g['c_f'] * force + g['c_v'] * v
        node_scale = (ds[t] / pre) * (1. - kappa * s2) * (1. + g['k_sfc'])
        if m2:
            node_scale = node_scale * xi
        dir_row = gather(direction) - g['gamma_nb'] * g['c_f'] * gather(node_scale) * f
        chi = 1. - chk.square()
        # At p=1 the zero-residual arm retains V6's exact susceptibility, including at saturation.
        bounded = chi.clamp_min(1e-6)
        generalized = bounded.pow(g['p_hvp'])
        if not model.cold:
            generalized = torch.where(g['p_hvp'] == 1., generalized + (chi - bounded), generalized)
        beta_chi = beta * rchk[t] * (generalized + g['eps_hvp'])
        tan_row = (gather(beta_chi) * (dir_row / 8.).tanh() * 8.) / gather(cap.square(), 1.)
        coeff = dual_excluding(sr, tan_row)
        jvp, = scatter((2. * lam_f * a_scale)[..., None] / denom.clamp_min(.04) * coeff)
        cav = (ds[t] * jvp - g['gamma_hvp_echo'] * gam * chk) / pre
        force = force + eta_hvp * cav.clamp(-18., 18.)
        if mou:
            gate = mou * g['g_low'] * (1 - (p['kappa_ch'] * lt_info.abs()).tanh().square())
            rnd = rms * zn[t]
            ni = mou * (g['rho_ou'] * ni + g['sig_ou'] * phi * rnd)
            hp = mou * g['rho_hp'] * hp
            force = force - channel * gate + g['c_ou'] * mou * ni
            force = force + (g['sig_base_log'] + g['sig_frust_log'] * phi + g['sig_unc_log'] * (1 - s2)) * rnd
        else:
            ni, hp = zero, zeros_row
        g2 = g['rho_rms'] * g2 + (1 - g['rho_rms']) * force.square()
        v = mu * v + dt * force / (1 + g['c_rms_log'] * g2).clamp_min(1e-6).sqrt()
        return (u + v, v, g['ema'] * avg + (1 - g['ema']) * chk,
                g['rho_sfc'] * ef + (1 - g['rho_sfc']) * ceff, g2, check,
                g['rho_cac'] * em + (1 - g['rho_cac']) * parity, phi, ni, hp, z, a_mem)

    trace = []
    for t in range(STEPS):
        state = (checkpoint(step, t, *state, use_reentrant=False, preserve_rng_state=False)
                 if training else step(t, *state))
        if t in collect:
            trace.append(state[0].reshape(b, TRACKS, k))
    return state[0].reshape(b, TRACKS, k), trace


def rnd(L, nodes, m, seed, first=0, legacy=False):
    """Six independent PRNG streams with interleaved frame/track layout."""
    if legacy:
        draws = tuple(x.to(L.device) for x in v6.xorshift_draws(first, len(L), nodes, m))
    bs = len(L) * TRACKS
    streams = [torch.Generator(device=L.device).manual_seed(seed*TRACKS+s) for s in range(TRACKS)]

    def draw(*shape, irwin=False):
        temporal = len(shape) == 3
        shape = (*shape, 3) if irwin else shape
        values = torch.stack([torch.rand(shape, device=L.device, generator=g) for g in streams],
                             dim=2 if temporal else 1) * 2. - 1.
        if irwin:
            a, b, c = values.unbind(-1)
            values = (a + b) + c
        return values.flatten(1, 2) if temporal else values.flatten(0, 1)

    if not legacy:
        b = len(L)
        draws = (draw(b, nodes), draw(b, nodes), draw(b, m, irwin=True),
                 draw(b, nodes, irwin=True), draw(b, m, irwin=True),
                 draw(38, b, nodes, irwin=True), draw(38, b, m, irwin=True))
    return (*draws, *[draw(len(L), 1, irwin=True).reshape(bs, 1) for _ in range(3)])


def geometry(rows, n, k, rw, arm, device):
    m = n-k
    full = arm == 'V7D'
    nodes = n if full else k
    support = np.full((m, rw - int(not full)), nodes, np.int64)
    support[:m, :rows.shape[1]] = rows
    if full:
        support[:m, rows.shape[1]] = k + np.arange(m)
    degree = np.bincount(support[support < nodes], minlength=nodes).astype(np.float32)
    weights = (support < nodes).sum(axis=1).astype(np.float32) + int(not full)
    return tuple(torch.as_tensor(x, device=device) for x in
                 (support, weights, degree, np.arange(nodes), np.arange(k,k+m)))


def setup(case, arm, device):
    L, ell, delta, old = tensors(case, device)
    if arm == 'V7D':
        rows = case['data'][0][:, :-2]
        old = geometry(rows, L.shape[1], len(old[3]), rows.shape[1]+1, arm, device)
    return L, ell, delta, old


def train_topologies(regime, seed):
    rng = np.random.default_rng(np.random.SeedSequence([seed, tuple(SPECS).index(regime)]))
    topologies = []
    for n,k,rw,lo,hi in SPECS[regime]:
        for bounds in ([(120,240)] if regime == 'G' else [(0,4),(30,80)]):
            m = n-k
            if seed == TRAIN:
                targets = [bounds, (bounds[0], (bounds[0]+bounds[1])//2)]
            else:
                targets = [bounds]
            for target in targets:
                rows, cycles = low_cycle(m,k,(rw-1)*m//k,rw-1,rng,candidates=12)
                rows, cycles = t30.set_cycles(rows, cycles, *target, rng)
                topologies.append((n,k,rw,lo,hi,rows,cycles))
    rng.shuffle(topologies)
    return topologies


def channel(n, k, lo, hi, rows, frames, seed):
    g = torch.Generator(device=GPU).manual_seed(seed)
    truth = torch.randint(2, (frames,k), device=GPU, generator=g)
    words = codewords(truth, rows)
    snr = lo + (hi-lo) * torch.rand((frames,1), device=GPU, generator=g)
    levels = torch.as_tensor(v4.sd._PAM4_LEVELS, dtype=torch.float32, device=GPU)
    var = .5 * torch.exp(-math.log(10.) / 10. * snr)
    rx = levels[2*words[:,0::2]+words[:,1::2]] + var.sqrt() * torch.randn((frames,n//2), device=GPU, generator=g)
    ell = -(rx[...,None]-levels).square()/(2*var[...,None])
    a,b,c,d = ell.unbind(-1)
    L = torch.stack((torch.logaddexp(a,b)-torch.logaddexp(c,d),torch.logaddexp(a,c)-torch.logaddexp(b,d)),-1).flatten(1)
    delta = ((snr - v4.SNR_MID[v4.rate_index(k/n)])*.5).clamp(-2.,2.)
    return L, ell, delta, truth, words


def capture(fn, pool=None):
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, pool=pool):
        out = fn()
    return graph, out


def warm(fn, count=2):
    """Eager capture-stream warm-up so cuBLAS handles exist before any graph capture."""
    with torch.no_grad():
        for _ in range(count):
            fn()
    torch.cuda.synchronize()


def copy_group(dst, src):
    for a,b in zip(dst,src,strict=True):
        a.copy_(b)


def slice_draws(draws, index):
    return tuple(x.index_select(x.ndim-2, index) for x in draws)


def snapshot(model):
    return {k: v.detach().cpu().tolist() for k,v in model.state_dict().items()}


def restore(arm, state, device):
    model = Model(arm, cold(), device)
    model.load_state_dict({k: torch.tensor(v, device=device) for k,v in state.items()})
    return model


def hybrid(u, truth):
    """Scale-normalized soft BER with an exact zero floor on confident correct bits."""
    m = u * (1. - 2. * truth[:, None])
    norm = u.abs().mean(-1, keepdim=True).detach().clamp_min(1.)
    term = .70 * (-4. * m).sigmoid() + .15 * (-1.5 * m).sigmoid() + .15 * F.softplus(-4. * m) / (4. * norm)
    return term.mean(-1)


def bucket(arm, regime, bank):
    return cold() if arm in ('V7C','V7D') else v6.decode_bucket(base64.b64decode(bank[WARM[regime]]))


def fit(arm, regime, rec, bank, persist):
    started = time.perf_counter()
    cold_arm = arm in ('V7C', 'V7D')
    cuts = (400,800,1200,1600) if cold_arm else (400,800,1200)
    total = cuts[-1]
    if rec.get('updates') == total:
        return
    start = rec.get('updates', 0)
    torch.manual_seed(TRAIN + tuple(SPECS).index(regime))
    model = Model(arm,bucket(arm,regime,bank),GPU)
    params = list(model.parameters())
    inherited, added = list(model.raw.parameters()), list(model.added.parameters())
    residual = list(model.extra.parameters()) + list(model.div.parameters())
    mlps = [] if arm == 'V7A' else [*model.check_net.parameters(), *model.node_net.parameters()]
    groups = ([inherited, added+residual] if arm == 'V7A' else
              [inherited, added+residual, mlps] if arm == 'V7B' else [inherited+added+residual, mlps])
    decay = ([0.,0.] if arm == 'V7A' else [0.,0.,1e-4] if arm == 'V7B' else [0.,1e-4])
    lr = [torch.zeros((),device=GPU) for _ in groups]
    opt = torch.optim.AdamW([dict(params=g,lr=x,weight_decay=d) for g,x,d in zip(groups,lr,decay,strict=True)],
                            fused=True,capturable=True)
    rec.setdefault('snapshots',{}).setdefault('0',dict(state=snapshot(model),loss=None,updates=0))
    if start:
        snap = rec['snapshots'][str(start)]
        model.load_state_dict({k: torch.as_tensor(v,device=GPU) for k,v in snap['state'].items()})
        for p, data in zip(params,snap['adam'],strict=True):
            opt.state[p] = {k: torch.as_tensor(v,device=GPU) for k,v in data.items()}
    tops = train_topologies(regime,TRAIN)
    width = max(t[2] for t in tops)
    supports = [geometry(t[5],t[0],t[1],width,arm,GPU) for t in tops]
    rows = [torch.as_tensor(t[5],device=GPU) for t in tops]
    batch, pool_size, chunk = (12 if regime == 'H2' else 16),256,32
    counts = torch.zeros(4,device=GPU,dtype=torch.long)
    miners = {}

    def lr_at(i):
        if cold_arm:
            if i < 400:
                return (.004,.002)
            peaks, ends, fraction = (.003,.0015),(.00015,.0001),(i-400)/1199
            return tuple(lo+.5*(hi-lo)*(1.+math.cos(math.pi*fraction)) for hi,lo in zip(peaks,ends,strict=True))
        peaks = (1e-3,3e-3) if arm == 'V7A' else (1e-3,3e-3,1.5e-3)
        ends = tuple(.05*x for x in peaks)
        cosine = .5*(1.+math.cos(math.pi*i/1199))
        rates = [lo+(hi-lo)*cosine for hi,lo in zip(peaks,ends,strict=True)]
        rates[0] *= min(1., i/40.)
        return tuple(rates)

    @torch.no_grad()
    def replenish(step):
        slot = (step//8)%len(tops)
        n,k,_,lo,hi,_,_ = tops[slot]
        geo = supports[slot]
        seed = TRAIN + (tuple(SPECS).index(regime)+1)*1_000_000 + step*31
        L, ell, delta, truth, words = channel(n,k,lo,hi,rows[slot],pool_size,seed)
        key = (n,k)
        draw = rnd(L,len(geo[3]),len(geo[4]),seed+3)
        if key not in miners:
            buf = tuple(x[:chunk].clone() for x in (L,ell,delta))
            buf_g = tuple(x.clone() for x in geo)
            buf_d = tuple(x.narrow(x.ndim-2,0,chunk*TRACKS).clone() for x in draw)
            warm(lambda: model(*buf,buf_g,buf_d))
            g, (out,_) = capture(lambda: model(*buf,buf_g,buf_d))
            miners[key] = g,out,buf,buf_g,buf_d
        graph,out,buf,buf_g,buf_d = miners[key]
        copy_group(buf_g,geo)
        u = []
        for at in range(0,pool_size,chunk):
            sl = slice(at,at+chunk)
            copy_group(buf,(L[sl],ell[sl],delta[sl]))
            copy_group(buf_d,tuple(x.narrow(x.ndim-2,at*TRACKS,chunk*TRACKS) for x in draw))
            graph.replay()
            u.append(out[...,:k].clone())
        pick,valid,stat = mining(torch.cat(u),truth,ell,rows[slot],batch)
        counts.add_(stat)
        tracks = (pick[:,None]*TRACKS+torch.arange(TRACKS,device=GPU)).flatten()
        return (L[pick],ell[pick],delta[pick],words[pick],valid),geo,slice_draws(draw,tracks),key

    static = {}

    def store(key, data, geo, draws):
        if key not in static:
            static[key] = (tuple(x.clone() for x in data), tuple(x.clone() for x in geo),
                           tuple(x.clone() for x in draws))
        else:
            copy_group(static[key][0],data)
            copy_group(static[key][1],geo)
            copy_group(static[key][2],draws)
        return static[key]

    def update(data, geo, draws, cold_stage):
        opt.zero_grad(set_to_none=False)
        L,ell,delta,truth,valid = data
        checkpoints, weights = (SMOOTH if cold_stage else SUP) if cold_arm else WARM_SUP
        _, traces = model(L,ell,delta,geo,draws,checkpoints,training=True)
        nodes = int(geo[3].numel())
        winner = 0.
        for wt,u in zip(weights,traces,strict=True):
            ber = hybrid(u, truth[:, :nodes])
            if cold_stage and arm == 'V7D':
                info = nodes - int(geo[4].numel())
                ber = ber + .15 * hybrid(u[...,info:],truth[:,info:])
            best = .018*(math.log(TRACKS)-torch.logsumexp(-ber/.018,dim=1))
            winner = winner + wt*(best*valid).sum()/valid.sum().clamp_min(1.)
        loss = (1e-4+winner).log()
        loss.backward()
        clip_grad_norm_graph_safe(model.parameters(),2.)
        opt.step()
        model.project()
        return loss.detach()

    data, geo, draws, current = replenish(start)
    store(current, data, geo, draws)
    for v,rate in zip(lr,lr_at(start),strict=True):
        v.fill_(rate)
    first = update(*static[current], cold_arm and start<400)
    if not math.isfinite(float(first)):
        raise RuntimeError(f'{arm}/{regime}: non-finite first loss')
    graphs = {}

    def graph_for(key, cold_stage):
        if key not in graphs:
            data, geo, draws = static[key]
            warm(lambda: model(*data[:3],geo,draws))
            graphs[key] = capture(lambda: update(data,geo,draws,cold_stage))
        return graphs[key]

    graph, loss = graph_for(current, cold_arm and start<400)
    log('TRAIN',arm,regime,'captured',f'{time.perf_counter()-started:.1f}s','resume',start)
    rec.setdefault('initial_loss',float(first))
    rec.update(batch=batch,pool_frames=pool_size,refresh=8,graph_adam=True,graph_mining=True,
               training_c4=[t[-1] for t in tops])
    last_saved = started
    for i in range(start+1,total):
        if i%8==0:
            data, geo, draws, shape = replenish(i)
            store(shape, data, geo, draws)
            current = shape
        if cold_arm and i == 400:
            del graph, loss
            graphs.clear()
            gc.collect()
            torch.cuda.synchronize()
        for v,rate in zip(lr,lr_at(i),strict=True):
            v.fill_(rate)
        graph, loss = graph_for(current, cold_arm and i<400)
        graph.replay()
        count = i+1
        if count in cuts:
            counter = {int(s['step']) for s in opt.state.values() if s}
            final = float(loss)
            if counter != {count} or not math.isfinite(final):
                raise RuntimeError(f'{arm}/{regime}: invalid optimizer snapshot {counter}, loss {final}')
            snap = dict(state=snapshot(model),loss=final,updates=count,
                        adam=[{k: v.detach().cpu().tolist() for k,v in opt.state[p].items()} for p in params])
            rec.setdefault('snapshots',{})[str(count)] = snap
            # Only the most recent cut needs optimizer state for resume.
            for tag, old in rec['snapshots'].items():
                if tag != str(count) or count == total:
                    old.pop('adam',None)
            names = ('positive_gap_failures','low_margin_correct','negative_gap_excluded','masked_slots')
            stats = rec.setdefault('ohfm',dict.fromkeys(names,0))
            for k,v in zip(names,counts.tolist(),strict=True):
                stats[k] += v
            counts.zero_()
            now = time.perf_counter()
            rec.update(updates=count,seconds=rec.get('seconds',0.)+now-last_saved)
            last_saved = now
            persist()
            log('FIT',arm,regime,count,f'loss={final:.6f}',f'{now-started:.1f}s')
    del graph, miners


def readouts(u, ell, rows, full=False, native=None):
    """Exact pair likelihood on ten systematic candidates and optionally six raw N-spin candidates."""
    k = 2*ell.shape[1] - len(rows)
    ui = u[...,:k]
    bits, ll = t30.candidates(ui,ell,rows)
    sys_ll = ll[:,:TRACKS]
    if full:
        raw = (u < 0).long()
        parity = codewords(raw[...,:k],rows)[...,k:]
        violations = (raw[...,k:] != parity).sum(-1)
        raw_ll = v4.pair_metric(raw,ell.double()) - 200.*violations
        bits = torch.cat((bits,raw[...,:k].bool()),1)
        ll = torch.cat((ll,raw_ll),1)
    ix = torch.arange(len(u),device=u.device)
    if native is None:
        base = bits[ix,ll.argmax(1)]
        base_ll = ll.amax(1)
    else:
        base, base_ll = native, t30.pair_score(native[:,None],ell,rows)[:,0]
    gap = sys_ll.amax(1,keepdim=True) - sys_ll
    w50, w100 = [(-scale*gap).softmax(1).to(ui.dtype)[...,None] for scale in (.5,1.)]
    normed = ui / ui.square().mean(-1,keepdim=True).sqrt().clamp_min(1e-6)
    top1 = sys_ll.argmax(1)
    distinct = (ui < 0).ne((ui < 0)[ix,top1,None]).any(-1)
    top2 = sys_ll.masked_fill(~distinct,-torch.inf).argmax(1)
    top2 = torch.where(distinct.any(1),top2,top1)
    additional = torch.stack(((w50*normed).sum(1),(w100*(.5*ui).tanh()).sum(1),
                              (w50*ui.sign()).sum(1),.5*(normed[ix,top1]+normed[ix,top2])),1) < 0
    ll_plus = t30.pair_score(additional,ell,rows)
    better = ll_plus.amax(1) > base_ll
    plus = torch.where(better[:,None],additional[ix,ll_plus.argmax(1)],base)
    return base, base_ll, plus, torch.maximum(ll_plus.amax(1),base_ll)


@torch.no_grad()
def decode(model, inputs, seed, collect=(), *, chunk=20, legacy=False):
    L,ell,delta,geo = inputs
    u, observed = [], []
    buffers = tuple(x.new_zeros((chunk,*x.shape[1:])) for x in (L,ell,delta))
    static_draws = rnd(buffers[0],len(geo[3]),len(geo[4]),seed,legacy=legacy)
    warm(lambda: model(*buffers,geo,static_draws,collect))
    graph,(terminal,trace) = capture(lambda: model(*buffers,geo,static_draws,collect))
    for start in range(0,len(L),chunk):
        stop = min(start+chunk,len(L))
        valid = stop-start
        for target,source in zip(buffers,(L,ell,delta),strict=True):
            target[:valid].copy_(source[start:stop])
        draw = rnd(buffers[0],len(geo[3]),len(geo[4]),seed+start,first=start,legacy=legacy)
        copy_group(static_draws,draw)
        graph.replay()
        u.append(terminal[:valid].clone())
        if collect:
            observed.append(torch.stack([x[:valid] for x in trace],dim=1))
    return torch.cat(u),torch.cat(observed) if observed else None


@functools.lru_cache(maxsize=None)
def panel_case(name):
    return t30.case_at(PANEL[name],EVAL,B)


@torch.no_grad()
def select_checkpoint(arm, regime, rec, doc):
    if 'selected' in rec:
        return
    cases = []
    for i,(n,k,rw,lo,hi,r,c4) in enumerate(train_topologies(regime,SELECT)):
        rows = torch.as_tensor(r,device=GPU)
        L,e,d,truth,_ = channel(n,k,lo,hi,rows,250,SELECT+1_000*(tuple(SPECS).index(regime)+1)+i)
        geo = geometry(r,n,k,rw,arm,GPU)
        cases.append(((L,e,d,geo),e,rows,truth,c4,SELECT+101+i))
    results = {}
    model = Model(arm,cold(),GPU)
    for cut,entry in rec['snapshots'].items():
        model.load_state_dict({k: torch.as_tensor(v,device=GPU) for k,v in entry['state'].items()})
        scores = []
        for inputs,e,rows,truth,c4,seed in cases:
            u,_ = decode(model,inputs,seed,chunk=25)
            pred,*_ = readouts(u,e,rows,full=arm=='V7D')
            err = int((pred!=truth).sum())
            scores.append(dict(score=eq8_score(err,250,truth.shape[1]),errors=err,c4=c4,frames=250))
        results[cut] = scores
    rec['selection'] = results
    rec['selected'] = max(results,key=lambda cut: mean(x['score'] for x in results[cut]))
    log('SELECT',arm,regime,rec['selected'],f"{mean(x['score'] for x in results[rec['selected']]):.4f}")
    save(doc)


@torch.no_grad()
def eval_regime(arm, regime, rec, doc):
    rec_state = rec['snapshots'][rec['selected']]['state']
    model = restore(arm,rec_state,GPU)
    for name, rows_metrics in doc['metrics'].items():
        if REGIME[name] != regime or arm in rows_metrics:
            continue
        case = panel_case(name)
        inputs = setup(case,arm,GPU)
        _,ell,rows,truth = t30.evidence(case)
        u,trace = decode(model,inputs,EVAL+173,tuple(t-1 for t in XRAY) if name=='W1' else ())
        pred,ll,plus,plus_ll = readouts(u,ell,rows,full=arm=='V7D')
        k = truth.shape[1]
        D = t30.diversity(u[...,:k])
        row = t30.metrics(pred,ll,truth,D)
        row['diversity'] = row['D']
        row.update(delta={b:row['score']-rows_metrics[b]['score'] for b in BASES[:-1]})
        if arm == 'V7D':
            row['D_full'] = float(t30.diversity(u).float().mean())
            row['raw_winners'] = int((ll > t30.candidates(u[...,:k],ell,rows)[1].amax(1)).sum())
        rows_metrics[arm] = row
        doc.setdefault('candidate_readout_plus',{}).setdefault(name,{})[arm] = t30.metrics(plus,plus_ll,truth,D)
        if trace is not None:
            mask = torch.as_tensor(rows_metrics['V6']['frame_errors'],device=GPU)>0
            spins = trace[mask,...,:k]
            err = (spins.lt(0) != truth[mask,None,None]).sum(-1).float()
            doc['xray'][arm] = {str(t): dict(errors=float(err[:,i].mean()),
                                            best_errors=float(err[:,i].amin(-1).mean()),
                                            mean_abs_u=float(spins[:,i].abs().mean())) for i,t in enumerate(XRAY)}
            doc['xray'][arm]['flip_18_19'] = float((spins[:,2].lt(0)!=spins[:,3].lt(0)).float().mean())
            doc['xray'][arm]['flip_19_20'] = float((spins[:,3].lt(0)!=spins[:,4].lt(0)).float().mean())
        save(doc)
        log('EVAL',name,arm,f"{row['score']:.4f}",row['errors'],row['catastrophic'],f"D={row['D']:.3f}")


@torch.no_grad()
def zero_parity(case, raw, native_pred, frozen_row):
    L,ell,delta,geo = setup(case,'V7A',GPU)
    params = v6.decode_bucket(base64.b64decode(raw[v4.choose_config(*PANEL['W1'])]))
    old = {k: torch.as_tensor(x,device=GPU) for k,x in params.items()}
    models = {arm: Model(arm,params,GPU) for arm in ('V7A','V7B')}
    checks = {arm: dict(max_abs_state_diff=0.,spin_mismatches=0,info_errors=0) for arm in models}
    truth = torch.as_tensor(case['data'][-1],device=GPU)
    torch.use_deterministic_algorithms(True)
    try:
        for first in range(0,B,20):
            sl = slice(first,first+20)
            draw = rnd(L[sl],len(geo[3]),len(geo[4]),EVAL,first,legacy=True)
            base,_ = v6.dynamics(L[sl],ell[sl],delta[sl],*geo,old,draw[:7])
            for arm,model in models.items():
                u,_ = model(L[sl],ell[sl],delta[sl],geo,draw)
                r = checks[arm]
                r['max_abs_state_diff'] = max(r['max_abs_state_diff'],float((base-u).abs().amax()))
                r['spin_mismatches'] += int((base.lt(0)!=u.lt(0)).sum())
                pred,_ = t30.readout(u,ell[sl],geo[0])
                r['info_errors'] += int((pred!=truth[sl]).sum())
    finally:
        torch.use_deterministic_algorithms(False)
    native_errors = (native_pred!=truth).sum(-1).tolist()
    assert native_errors == frozen_row['frame_errors'], 'W1 native V6 differs from frozen frame-error vector'
    for r in checks.values():
        r['score'] = eq8_score(r['info_errors'],B,truth.shape[-1])
        r['delta_vs_frozen'] = r['score'] - frozen_row['score']
        assert r['max_abs_state_diff'] == 0. and r['spin_mismatches'] == 0, 'W1 zero-residual state parity failed'
    log('W1 parity',checks,'native V6 frozen frame-error exact match')
    return dict(native_exact_frame_error_match=True,frames=B,arms=checks)


@torch.no_grad()
def frozen_readout(doc, bank, *, w1_only=False, persist=True):
    done = doc.setdefault('v6_readout_plus',{})
    names = [name for name in PANEL if name not in done and (not w1_only or name=='W1')]
    if not names:
        return
    with tempfile.TemporaryDirectory(prefix='qaia_t31_') as tmp:
        native = t30.Native(tmp)
        try:
            for name in names:
                case = panel_case(name)
                _,ell,rows,truth = t30.evidence(case)
                pred,u = native.decode(case,bank[v4.choose_config(*PANEL[name])],False)
                if name=='W1' and 'step_0' not in doc:
                    doc['step_0'] = zero_parity(case,bank,pred,doc['metrics'][name]['V6'])
                _,_,out,ll = readouts(u[:,0],ell,rows,native=pred)
                done[name] = t30.metrics(out,ll,truth,t30.diversity(u[:,0]))
                if persist:
                    save(doc)
                log('READOUT+',name,'V6',f"{done[name]['score']:.4f}")
        finally:
            if os.name=='nt':
                _ctypes.FreeLibrary(native.lib._handle)


def eliminate(H):
    m,n = H.shape
    k = n-m
    if not np.array_equal(H[:,k:],np.eye(m,dtype=H.dtype)):
        return v4.eliminate(H)
    rows = [np.flatnonzero(r) for r in H[:,:k]]
    packed = np.full((m,max(1,max(map(len,rows)))),k,np.int64)
    for dst, src in zip(packed,rows,strict=True):
        dst[:len(src)] = src
    return packed,np.arange(k),np.arange(k,n)


def eliminate_check(doc):
    out = []
    for n,k,snr in ((1944,972,6.),(1296,864,9.)):
        def irregular(m,k,degree,width,rng):
            rows,c4 = low_cycle(m,k,degree,width,rng,candidates=8)
            locations = np.argwhere(rows==0)
            for i,j in locations[1:]:
                replacement = rng.choice(np.setdiff1d(np.arange(1,k),rows[i]))
                rows[i,j] = replacement
                rows[i].sort()
            pairs = t30.Counter((a,b) for row in rows for j,a in enumerate(row) for b in row[j+1:])
            return rows,sum(v*(v-1)//2 for v in pairs.values())
        case = make_case(dict(N=n,R=k/n,rw=7,snr=snr),EVAL+1301,irregular,200)
        H = np.zeros((n-k,n),np.uint8)
        H[np.arange(n-k)[:,None],case['data'][0][:,:-1]] = 1
        assert (H[:,:k].sum(0)==1).any() and v4.eliminate(H) is None
        rows,info,par = eliminate(H)
        words = codewords(torch.from_numpy(case['data'][-1]).long(),torch.from_numpy(rows)).numpy()
        syndrome = np.bitwise_xor.reduce(words[:,case['data'][0][:,:-1]],axis=-1)
        np.testing.assert_array_equal(syndrome,0)
        np.testing.assert_array_equal(words,case['truth'])
        assert np.array_equal(info,np.arange(k)) and np.array_equal(par,np.arange(k,n))
        out.append(dict(N=n,K=k,rw=7,snr=snr,singleton_info_cols=int((H[:,:k].sum(0)==1).sum()),
                        baseline_fallback=True,fixed_systematic=True,frames=200,syndrome_failures=0))
    doc['eliminate'] = out
    save(doc)
    log('ELIMINATE',out)


def flop_projection(arm, n, k, width):
    """Nominal per-track, per-step scalar-op model, including MLP affine MACs as two FLOPs."""
    m = n-k
    full = arm == 'V7D'
    m2 = arm in ('V7B','V7C','V7D')
    nodes = n if full else k
    edges = m*(width if full else width-1)
    # V6 per node/check/edge/pair. Transcendentals count as one operation each.
    node_ops, check_ops, edge_ops, pair_ops = 100, 32, 50, 20
    if arm != 'V6':
        node_ops += 17  # PreCav, zero-lag channel, generalized susceptibility, NB scale.
        edge_ops += 4   # Remove the originating check force and form tangent.
    if m2:
        node_ops += 2*(12*16+16*7) + 80
        check_ops += 2*((6 if full else 7)*10+10*3) + 25
        edge_ops += 4
    if arm == 'V7C':
        node_ops += 2
        edge_ops += 5
    if full:
        node_ops += 2
        check_ops -= 4
    return nodes*node_ops + m*check_ops + edges*edge_ops + n//2*pair_ops


@torch.no_grad()
def timing(doc, bank):
    ready = [a for a in ARMS if 'selected' in doc['training'].get(f'{a}_W',{})]
    n,k,rw,_ = PANEL['W3']
    case = panel_case('W3')
    num = 8
    results = {}
    base_count = len(v6.CURVES)*STEPS + len(v6.SCALARS)
    ready = ('V6',*ready)
    if all(a in doc.get('timing',{}) and 'projected_online_s' in doc['timing'][a] for a in ready):
        return
    for arm in ready:
        state = None
        if arm != 'V6':
            r = doc['training'][f'{arm}_W']
            state = r['snapshots'][r['selected']]['state']
        for device in ('cpu',GPU):
            L,ell,delta,geo = setup(case,arm,device)
            L,ell,delta = (x[:num] for x in (L,ell,delta))
            draw = rnd(L,len(geo[3]),len(geo[4]),EVAL+190)
            if arm == 'V6':
                p = t30.frozen(bank,PANEL['W3'],device)
                run = lambda: v6.dynamics(L,ell,delta,*geo,p,draw[:7])
                param_count, bucket_bytes = base_count, v6.BUCKET_BYTES
            else:
                model = restore(arm,state,device)
                run = lambda: model(L,ell,delta,geo,draw)
                mlp_params = 0 if arm=='V7A' else sum(p.numel() for net in (model.check_net,model.node_net) for p in net.parameters())
                param_count = sum(p.numel() for p in model.parameters())
                bucket_bytes = v6.BUCKET_BYTES + len(model.extra)*v6.STRIDE + 2*(len(model.div)+mlp_params)
                assert param_count == base_count + len(model.extra)*STEPS + len(model.div) + mlp_params
            run()
            durations = []
            if device == 'cpu':
                for _ in range(5):
                    start = time.perf_counter()
                    run()
                    durations.append(1000.*(time.perf_counter()-start))
            else:
                warm(run)
                graph,out = capture(run)
                graph.replay()
                for _ in range(5):
                    start,end = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                    start.record()
                    for _ in range(3):
                        graph.replay()
                    end.record()
                    end.synchronize()
                    durations.append(start.elapsed_time(end)/3)
                del graph,out
            r = results.setdefault(arm,{})
            r['cpu' if device=='cpu' else 'gpu'] = dict(ms_per_step=median(durations)/STEPS,trial_ms=durations)
        r.update(flop_estimate=flop_projection(arm,n,k,rw),parameter_count=param_count,
                 parameters_96_buckets=param_count*96,bucket_bytes=bucket_bytes,projected_96_KiB=bucket_bytes*96/1024)
    old = results['V6']
    for r in results.values():
        r['flop_ratio'] = r['flop_estimate']/old['flop_estimate']
        r['projected_online_s'] = 59.2*r['cpu']['ms_per_step']/old['cpu']['ms_per_step']
    doc['timing'] = results
    doc['timing_protocol'] = dict(point='W3',frames=num,trajectories=TRACKS,steps=STEPS,cpu_threads=1,
                                  gpu='CUDA events, graph replay',cpu='PyTorch eager, median of five',
                                  reference_online_s=59.2,projection='59.2 × W3 eager CPU runtime ratio',
                                  flop='Nominal per-trajectory scalar-op count, with transcendental=1 and affine MAC=2',
                                  size='96 parameter payloads, each curve 50 uint8 + two FP16, scalars and all MLP parameters FP16')
    save(doc)
    log('TIMING', {a:(round(r['gpu']['ms_per_step'],3),round(r['cpu']['ms_per_step'],3),round(r['projected_online_s'],1))
                   for a,r in results.items()})


def decide(doc):
    metrics = doc['metrics']
    results = {}
    for arm in ARMS:
        if not all(arm in metrics[p] for p in PANEL):
            continue
        delta = {p: metrics[p][arm]['delta']['V6'] for p in PANEL}
        groups = {g: mean(d for p,d in delta.items() if p.startswith(g)) for g in 'WGH'}
        gain = mean(delta.values())
        floor = min(delta[p] for p in PANEL if p[0]!='W')
        r = doc.get('timing',{}).get(arm)
        size = bool(r and r['projected_96_KiB'] < 480.)
        breakthrough_score = (gain>=1.8 or (groups['W']>=2.2 and groups['G']>=1.)) and floor>=-.25
        strong_score = gain>=1. and min(groups.values())>0.
        breakthrough = bool(breakthrough_score and size and r['projected_online_s']<95.)
        strong = bool(strong_score and size and r['projected_online_s']<90.)
        results[arm] = dict(mean=gain,groups=groups,min_non_W=floor,delta=delta,
                            breakthrough_score=breakthrough_score,strong_score=strong_score,
                            verdict='Breakthrough GO' if breakthrough else 'Strong Upgrade GO' if strong else 'NO-GO' if r else 'Pending timing')
    doc['decision'] = results
    complete = len(results)==len(ARMS) and all(a in doc.get('timing',{}) for a in ARMS)
    verdict = 'Pending'
    if complete:
        verdict = next((v for v in ('Breakthrough GO','Strong Upgrade GO') if any(r['verdict']==v for r in results.values())),'NO-GO')
    doc['verdict'] = verdict
    doc['best_arm'] = max(results,key=lambda a:results[a]['mean']) if results else None
    return results


def report(doc):
    decision = decide(doc)
    best = doc['best_arm']
    if best and all(p in doc.get('v6_readout_plus',{}) for p in PANEL):
        doc['readout_plus'] = {arm:{p: (doc['v6_readout_plus'][p] if arm == 'V6' else
                                       doc['candidate_readout_plus'][p][arm]) for p in PANEL}
                               for arm in ('V6',best)}
    lines = ['# Task 31 Phase 0 — Full-strength QAIA architecture probe', '',
             f'**Verdict: {doc["verdict"]}.** The synthetic panel has 500 frames per point.', '',
             'V6, jBP50, jBP200 and the finite-candidate ML reference come from `task30_probe.json`. '
             'Higher Eq. (8) scores indicate fewer information-bit errors.', '']
    if doc.get('step_0'):
        p = doc['step_0']['arms']
        lines += [f"W1 zero-residual V7A and V7B matched V6 exactly over 500 frames. Each had "
                  f"{p['V7A']['info_errors']} information-bit errors and {p['V7A']['score']:.8f} pts/H. "
                  'The native V6 frame-error vector matched the frozen receipt.', '']
    tab = t30.table
    def have(row):
        return f"{row['score']:.4f}" if row else '—'
    lines += ['## Eight-point panel', ''] + tab(['Point','c4',*BASES,*ARMS], [
        [p,doc['panel'][p]['c4'],*(have(doc['metrics'][p].get(a)) for a in (*BASES,*ARMS))] for p in PANEL])
    lines += ['## Candidate comparison', '', 'The error columns give total information-bit errors, frames with more than 20 errors, and mean distinct terminal information-bit decisions.', '']
    lines += tab(['Arm','Point','Δ V6','Δ jBP50','Δ jBP200','Info errors','Catastrophic','D'], [
        [a,p,*(f"{r['delta'][b]:+.4f}" for b in BASES[:-1]),r['errors'],r['catastrophic'],f"{r['D']:.3f}"]
        for a in ARMS for p in PANEL if (r:=doc['metrics'][p].get(a))])
    if decision:
        lines += ['## Preregistered gate', ''] + tab(['Arm','All','W','G','H','Worst G/H','Verdict'], [
            [a,f"{r['mean']:+.4f}",*(f"{r['groups'][g]:+.4f}" for g in 'WGH'),f"{r['min_non_W']:+.4f}",r['verdict']]
            for a,r in decision.items()])
        if best:
            peak_arm, peak_point, peak = max(((a,p,d) for a,r in decision.items() for p,d in r['delta'].items()),key=lambda v:v[2])
            lines += [f"**{best}** had the highest mean gain ({decision[best]['mean']:+.4f} pts/H). "
                      f"The largest point gain was {peak:+.4f} on {peak_point} with {peak_arm}.", '']
    if 'readout_plus' in doc:
        lines += ['## Readout+ ablation', '', 'Readout+ adds four terminal consensus candidates. ' 
                  'The N-spin arm also ranks six raw N-spin candidates with a 200-unit penalty per failed parity check.', '']
        rows = []
        for a, points in doc['readout_plus'].items():
            gains = [r['score']-doc['metrics'][p][a]['score'] for p,r in points.items()]
            raised = sum(sum(x>y+1e-9 for x,y in zip(r['likelihood'],doc['metrics'][p][a]['likelihood'],strict=True))
                         for p,r in points.items())
            rows.append([a,*[f'{v:+.4f}' for v in (mean(gains),min(gains),max(gains))],raised])
        lines += tab(['Arm','Mean Δ','Min Δ','Max Δ','Frames with higher likelihood'],rows)
    lines += ['## W1 X-ray', '',
              f"The table uses all {doc['xray']['failed']} frames with a frozen V6 error. Each cell gives mean information errors per track and mean |u|.", '']
    models = [a for a in ('V6',*ARMS) if a in doc['xray']]
    lines += tab(['Step',*models], [[t,*[
        f"{r['errors']:.3f} / {r['mean_abs_u']:.3f}" if (r:=doc['xray'][a].get(str(t))) else '—'
        for a in models]] for t in XRAY])
    if len(models)>1:
        lines += tab(['Arm','Spin flips 18→19','Spin flips 19→20'], [
            [a,*(f"{doc['xray'][a][f'flip_{t}_{t+1}']:.2%}" for t in (18,19))] for a in models[1:]])
    if 'timing' in doc:
        lines += ['## W3 timing and 96-bucket projection', '',
                  'Each trial uses eight frames and six tracks. CPU uses one PyTorch thread. The #10 estimate scales 59.2 s by the CPU recurrence ratio. '
                  'The FLOP ratio counts scalar and transcendental operations equally and counts each affine MAC as two FLOPs. '
                  'The size projection covers the quantized parameter payload.', '']
        lines += tab(['Arm','GPU ms/step','CPU ms/step','#10 s','FLOP ratio','Params/bucket','96-bucket KiB'], [
            [a,f"{r['gpu']['ms_per_step']:.4f}",f"{r['cpu']['ms_per_step']:.4f}",f"{r['projected_online_s']:.2f}",
             f"{r['flop_ratio']:.3f}",r['parameter_count'],f"{r['projected_96_KiB']:.2f}"] for a,r in doc['timing'].items()])
    if 'eliminate' in doc:
        lines += ['## Irregular-column elimination', '',
                  'The identity-tail check retained systematic elimination at both sizes. Each fixture had one degree-one information column and 200 re-encoded words with zero parity violations.', '']
        lines += tab(['N/K','SNR','Old systematic fallback','New systematic path','Syndrome failures'], [
            [f"{r['N']}/{r['K']}",r['snr'],r['baseline_fallback'],r['fixed_systematic'],r['syndrome_failures']]
            for r in doc['eliminate']])
    lines += ['## Training and recurrence', '',
              'Each CUDA-Graph fit uses AdamW, gradient clip 2.0, and best-of-six hybrid loss with temperature 0.018. '
              'OHFM refreshes the 256-frame pool every eight updates. Checkpoint selection uses separate synthetic graphs of 250 frames each.', '',
              'Each recurrence uses six independent trajectories, 50 synchronous spin writes, full `2*atanh` and analytic `dual_excluding` TAP. '
              'Persistent state is per node and per check. Row-edge values are step-local temporaries. Readout ranks terminal candidates in one pass.', '']
    lines += tab(['Fit','Updates','Selected','Selection mean','OHFM failures','Seconds'],[
        [a,r['updates'],r.get('selected','—'),f"{mean(e['score'] for e in r['selection'][r['selected']]):.4f}" if 'selected' in r else '—',
         r['ohfm']['positive_gap_failures'],f"{r['seconds']:.1f}"] for a,r in doc['training'].items() if 'updates' in r])
    REPORT.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    save(doc)
    log('REPORT',doc['verdict'],REPORT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=(*ARMS,'readout','timing','report','all'),default='all')
    stage = parser.parse_args().stage
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    doc = load()
    if stage == 'report':
        report(doc)
        return
    bank = t30.bank()
    if stage in (*ARMS,'all'):
        frozen_readout(doc,bank,w1_only=True)
        if 'eliminate' not in doc:
            eliminate_check(doc)
        for arm in ARMS if stage == 'all' else (stage,):
            for regime in SPECS:
                rec = doc['training'].setdefault(f'{arm}_{regime}',{})
                fit(arm,regime,rec,bank,lambda:save(doc))
                gc.collect()
                torch.cuda.empty_cache()
                select_checkpoint(arm,regime,rec,doc)
                eval_regime(arm,regime,rec,doc)
            if arm not in doc['completed']:
                doc['completed'].append(arm)
                save(doc)
    if stage in ('readout','all'):
        frozen_readout(doc,bank)
        if 'eliminate' not in doc:
            eliminate_check(doc)
    if stage in ('timing','all'):
        timing(doc,bank)
    report(doc)


if __name__ == '__main__':
    main()
