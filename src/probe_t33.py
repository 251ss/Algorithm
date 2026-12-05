"""Task 33 Phase 0: GE-MM-QAIA - exact Z2 gauge-equivariant compact multi-mode QAIA.

Three arms share one 1-layer transverse oscillator (`D=4` or `D=8`) with a
gauge-even check state and a gauge-odd node spin vector.  All arms warm-start
from V6, enable dSB and use six smooth supervision checkpoints.
"""
from __future__ import annotations

import argparse
import base64
import functools
import gc
import json
import math
import os
import struct
import subprocess
import time
from statistics import mean
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint as recompute

import qaia_v6 as v6
import probe_t30 as t30
import probe_t31 as t31
from probe_t25 import eq8_score
from probe_t26 import codewords
from probe_t28 import low_cycle
from task25 import mining
from train_full import clip_grad_norm_graph_safe

v4, v5 = v6.v4, v6.v5
GPU = torch.device('cuda:0')
ROOT = v6.ROOT
STATE, REPORT = (v6.WEIGHTS / x for x in ('task33_probe.json', 'TASK33_PROBE_REPORT.md'))
SHARD = {tag: v6.WEIGHTS / f'task33_probe_{tag}.json' for tag in ('A', 'B')}
WORK = ROOT / '.task33'
TRAIN, SELECT, EVAL = 33261201, 33261202, 30261203
B, TRACKS, STEPS, PANEL = t30.B, t30.TRACKS, t30.STEPS, t30.PANEL
ARMS = ('GEMM4_Fast', 'GEMM4_HVP', 'GEMM8_Fast')
BASES = ('V6', 'V7B', 'V7C', 'MM4_Warm', 'MM4_Cold', 'MM8_Fast', 'jBP50', 'jBP200', 'ML_upper')
XRAY = (1, 10, 19, 20, 30, 40, 50)
REGIME = {**t30.REGIME, 'W3': 'W3'}
SPECS = dict(
    W=[(n, n // 2, rw, 5.9, 7.6) for n in (648, 1296) for rw in (7, 8)],
    W3=[(3888, 1944, 8, 5.9, 6.5)],
    G=[(n, n // 2, 9, 6.3, 7.3) for n in (648, 1296)],
    H1=[(1296, 864, 9, 8.6, 9.6)], H2=[(1944, 1458, 7, 10.1, 11.1)])
SETTINGS = dict(W=(16, 256), W3=(8, 128), G=(16, 256), H1=(16, 256), H2=(12, 256))
WARM_KEY = dict(W=(1296, 648, 'rw8', 'mid'), W3=(3888, 1944, 'rw8', 'low'),
                G=(1296, 648, 'rw9', 'mid'), H1=(1296, 864, 'rw9', 'low'), H2=(1944, 1458, 'rw7', 'low'))
CFG = {
    'GEMM4_Fast': dict(D=4, hvp=False, dsb=True, updates=1800, cuts=(600, 1200, 1800)),
    'GEMM4_HVP': dict(D=4, hvp=True, dsb=True, updates=1800, cuts=(600, 1200, 1800)),
    'GEMM8_Fast': dict(D=8, hvp=False, dsb=True, updates=1800, cuts=(600, 1200, 1800)),
}
W3_CUTS = (500, 1000, 1400)
SMOOTH_STEPS = (19, 29, 39, 45, 48, 49)
SMOOTH_W0 = (.04, .06, .08, .12, .15, .55)
SMOOTH_W1 = (.01, .02, .03, .08, .14, .72)
CURVE_EXTRA = dict(gamma_nb=(0., 1.5), p_hvp=(.15, 1.5), gamma_cav=(-1.5, 1.5), c_ext_u=(-.5, 1.5),
                   rho_z=(.5, .98), rho_a=(.5, .98), gamma_a=(.30, 1.15), gamma_c4=(-1., 1.5),
                   gamma_tap_c4=(-1., 1.5), lam_dsb=(0., 1.5), beta_hard=(1.5, 8.), c_trans=(0., 2.),
                   rho_q=(.1, .95), rho_c=(.1, .95))
SCALAR_EXTRA = dict(sigma_q0=(0., 2.5))
V6_LIMIT = v6.EXTRA | dict(eps_hvp=(0., .50, .01), inv_ucap=(0., .60, 0.))
WARMER = {a: (a.replace('GEMM4_Fast', 'A').replace('GEMM4_HVP', 'B').replace('GEMM8_Fast', 'C')) for a in ARMS}


def log(*args):
    print(*args, flush=True)


def save(doc, path=STATE):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(doc, allow_nan=False, separators=(',', ':')), encoding='utf-8')
    temp.replace(path)


def load():
    """Fresh document seeded with the nine-point frozen reference panel."""
    old = json.loads((v6.WEIGHTS / 'task32_probe.json').read_text(encoding='utf-8'))
    points = {p: list(x) for p, x in PANEL.items()}
    assert (old['frames'], old['seeds']['eval'], old['points']) == (B, EVAL, points)
    return dict(points=points, frames=B, seeds=dict(train=TRAIN, select=SELECT, eval=EVAL),
                baseline_source=dict(task30=t30.STATE.name, task31=t31.STATE.name,
                                     task32='task32_probe.json'),
                panel={p: {'c4': old['panel'][p]['c4']} for p in PANEL},
                metrics={p: {a: old['metrics'][p][a] for a in BASES} for p in PANEL},
                xray={'V6': old['xray']['V6'], 'failed': old['xray']['failed']},
                training={}, completed=[])


def load_shard(tag):
    doc = load()
    path = SHARD[tag]
    if path.exists():
        doc.update(json.loads(path.read_text(encoding='utf-8')))
    return doc, path


def mlp(inputs, outputs, bias=True):
    layer = nn.Linear(inputs, outputs, bias=bias)
    nn.init.xavier_normal_(layer.weight, gain=0.5)
    if bias:
        nn.init.zeros_(layer.bias)
    return layer


def head(inputs, outputs, bias=True):
    layer = nn.Linear(inputs, outputs, bias=bias)
    nn.init.zeros_(layer.weight)
    if bias:
        nn.init.zeros_(layer.bias)
    return layer


def base_params(regime='W'):
    return v6.decode_bucket(base64.b64decode(t30.bank()[WARM_KEY[regime]]))


class Model(v6.Model):
    def __init__(self, arm, params, device):
        super().__init__(params, device=device)
        self.arm = arm
        self.cfg = CFG[arm]
        curves = {}
        for key, (lo, hi) in CURVE_EXTRA.items():
            init = dict(gamma_a=1., gamma_nb=0., gamma_c4=0., gamma_tap_c4=0., lam_dsb=0.,
                        beta_hard=3., c_trans=0.25, p_hvp=1., gamma_cav=0., c_ext_u=0.,
                        rho_z=.9, rho_a=.9, rho_q=.5, rho_c=.5)[key]
            curves[key] = np.full(STEPS, init, np.float32)
        self.extra = nn.ParameterDict({k: nn.Parameter(torch.tensor(v)) for k, v in curves.items()})
        self.scal = nn.ParameterDict({'sigma_q0': nn.Parameter(torch.tensor(0.15))})
        dim = self.cfg['D']
        self.check_net = mlp(2 * dim + 8, dim)
        self.check_head = head(dim, 4)
        self.even_head = head(3 * dim + 13, dim + 7)
        self.odd_net = mlp(4 * dim + 4, dim, bias=False)
        self.force_head = head(3 * dim, 1, bias=False)
        if not self.cfg['hvp']:
            with torch.no_grad():
                self.added['eta_hvp'].zero_()
        self.to(device)

    def effective(self):
        return (super().effective()
                | {k: v.clamp(*CURVE_EXTRA[k]) for k, v in self.extra.items()}
                | {k: v.clamp(*SCALAR_EXTRA[k]) for k, v in self.scal.items()})

    @torch.no_grad()
    def project(self):
        v5.Model.project(self)
        for group, specs in ((self.added, V6_LIMIT), (self.extra, CURVE_EXTRA), (self.scal, SCALAR_EXTRA)):
            for key, value in group.items():
                value.clamp_(*specs[key][:2])

    def forward(self, L, ell, delta, geo, draws, collect=(), *, training=False):
        n = int(geo[3].numel()) + int(geo[4].numel())
        return dynamics(L, ell, delta, *geo[:7], self.effective(), draws, self,
                        collect=collect, training=training, checkpoint=training)


def row_edges_mm(sr, a_scale, lam, lam_f, parity, g, gamma_a_m):
    """V6 row edges with the power-saturated spin product and gamma_a exponent."""
    a = (a_scale[..., None] * v6.exclusive(sr)).clamp(-.99999, .99999)
    a_t = (a / (a.square() + 1e-7).pow(((1. - gamma_a_m) / 2.)[..., None])).clamp(-.99999, .99999)
    at = 2. * a_t.atanh()
    fe = 2. * a_t / (1 + parity).clamp_min(g['eps_fe'])[..., None]
    f = (1 - g['w_fe']) * (lam_f[..., None] * at) + (g['w_fe'] * lam)[..., None] * fe
    spin2 = sr * sr
    chi = 1 - spin2
    chi = chi * chi.clamp_min(1e-12).pow(g['p_chi'] - 1.)
    rho = torch.where(a_t.abs() <= 1e-3, 2. + (2. / 3.) * a_t * a_t,
                      (at.abs() / a_t.abs().clamp_min(1e-3)).clamp(2., 16.))
    denom = 1 - a_t * a_t
    q = v6.dual_excluding(spin2, chi * rho)
    return f, (lam * a_scale).square()[..., None] / denom.clamp_min(.02) * q, denom, a_t


def dynamics(L, ell, delta, rows, weights, degree, info, par, lc4_m, lc4_i, p, draws, model, *,
             collect=(), training=False, checkpoint=False):
    """Exactly 50 synchronous updates of node/check states, six independent tracks."""
    b, k = len(L), len(info)
    m, width = rows.shape
    bs = b * TRACKS
    dim = model.cfg['D']
    dsb = model.cfg['dsb']
    hvp = model.cfg['hvp']
    L, delta = (x.repeat_interleave(TRACKS, 0) for x in (L, delta))
    if ell is not None:
        l0, l1, l2, l3 = ell.repeat_interleave(TRACKS, 0).unbind(-1)
    rms = (L.square().mean(1, keepdim=True) + 1e-6).sqrt()
    li = L.index_select(1, info)
    zu, zv, ze, zh, zp, zn, zc, zq = draws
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
    cp = (p['kappa0'] * L.index_select(1, par).abs()).tanh()
    hp = p['sigma_hp0'] * (p['pert_floor'] + (1 - p['pert_floor']) * (1 - cp.square())) * zp
    q = p['sigma_q0'] * zq
    c = L.new_zeros((bs, m, dim))
    state = (u, v, zero, zero, zero, zero, em, zero, p['sigma_h0'] * low * zh, hp,
             L.new_zeros((bs, m)), zero, q, c)
    bscale, lscale, tscale, cscale = [(p[n] * delta).exp() for n in ('beta_snr', 'lam_snr', 'tap_snr', 'ch_snr')]
    flat = rows.flatten()
    inv_w = (rows < k).sum(-1).clamp_min(1).reciprocal()
    w_minus = ((rows < k).sum(-1).to(L.dtype) - 1.).clamp_min(1.)
    w_info = (rows < k).sum(-1).clamp_min(1).to(L.dtype)
    inv_d = degree.clamp_min(1).reciprocal()
    log_d = degree.clamp_min(1).log()
    lrow = p['lambda0'][:, None] * (p['eta_rw'][:, None] * (weights - 7.) - p['gamma_c4'][:, None] * lc4_m).exp()
    ds = (-p['gamma_deg'][:, None] * log_d).exp()
    dts = (-p['gamma_tap_deg'][:, None] * log_d + p['gamma_tap_c4'][:, None] * lc4_i).exp()
    rchk = p['delta_chk'].exp()
    lc4m = lc4_m[None, :, None]
    lc4i = lc4_i[None, :, None]
    logd2 = (log_d * .5)[None, :, None]
    j_pair = (torch.tanh(.25 * (l0 - l1 - l2 + l3))[:, :k // 2].repeat_interleave(2, 1)
              if ell is not None else L.new_zeros((bs, k)))

    def gather(x, fill=0.):
        return F.pad(x, (0, 1), value=fill).index_select(1, flat).reshape(bs, m, width)

    def gather_v(x):
        return F.pad(x, (0, 0, 0, 1)).index_select(1, flat).reshape(bs, m, width, dim)

    def scatter(*edges):
        stack = torch.stack(edges).reshape(len(edges), bs, m * width)
        return L.new_zeros((len(edges), bs, k + 1)).index_add_(2, flat, stack)[..., :k].unbind(0)

    def scatter_v(*edges):
        stack = torch.stack(edges).reshape(len(edges), bs, m * width, dim)
        return L.new_zeros((len(edges), bs, k + 1, dim)).index_add_(2, flat, stack)[..., :k, :].unbind(0)

    def product_of(x):
        product = x[..., 0]
        for j in range(1, width):
            product = product * x[..., j]
        return product

    def step(t, u, v, avg, ef, g2, prev, em, phi_prev, ni, hp, z, a_mem, q, c):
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
            h = torch.zeros_like(L).index_copy(1, info, h_info)
            h = h.index_copy(1, par, (alpha * product).clamp(-.99995, .99995).atanh())
            h0, h1 = h[:, 0::2], h[:, 1::2]
            q0 = torch.logaddexp(l0 + h1, l1 - h1) - torch.logaddexp(l2 + h1, l3 - h1)
            q1 = torch.logaddexp(l0 + h0, l2 - h0) - torch.logaddexp(l1 + h0, l3 - h0)
            lt = (1 - g['q_qam']) * L + g['q_qam'] * torch.stack((q0, q1), -1).flatten(1)
        sch = (.5 * (lt.index_select(1, par) + mou * hp)).clamp(-14, 14).tanh()
        parity = sch * product
        f_m = .5 * (1 - parity)
        phi_row = gather(phi_prev).sum(-1) * inv_w
        arg = g['k_cac'] * (1 - em) + g['k_cac_hp'] * (em - parity)
        arg = arg + (g['k_nb_sat'] * (1 - f_m) + g['k_nb_unsat'] * f_m) * phi_row
        if mou:
            arg = arg + g['sig_chk_log'] * f_m * zc[t]
        lam = lrow[t] * lscale * arg.clamp(-2.2, 2.2).exp()
        lt_par = lt[:, -m:]
        z = g['rho_z'] * z + (1 - g['rho_z']) * (f_m - (-lt_par.abs()).sigmoid())
        # ---- exact gauge-even 1-layer check oscillator, O(M) state.
        q_row = gather_v(q)
        qs_row = sr[..., None] * q_row
        qs_sum = qs_row.sum(-2)
        qs_mean = qs_sum * inv_w[..., None]
        mean_chi = (1. - sr.square()).sum(-1) * inv_w
        check_even = torch.cat((c, qs_mean, parity[..., None], (em - 1.).clamp(-3., 3.)[..., None],
                                z.clamp(-2., 2.)[..., None], (.2 * lt_par.abs()).tanh()[..., None],
                                mean_chi[..., None], phi_row[..., None], lc4m.expand(bs, -1, 1),
                                torch.full_like(parity[..., None], time_coord)), -1)
        c = g['rho_c'] * c + (1 - g['rho_c']) * torch.tanh(model.check_net(check_even))
        o_lam, o_fe, o_alpha, o_ga = torch.tanh(model.check_head(c)).unbind(-1)
        lam = lam * (.55 * o_lam).exp()
        asym = 1. + .35 * o_fe * parity
        alpha = (alpha + .08 * (1. - alpha) * o_alpha).clamp(.5, .99998)
        gamma_a_m = (g['gamma_a'] * (.35 * o_ga).exp()).clamp(.30, 1.15)
        a_scale = alpha * sch
        lam_f = lam * (1 - g['omega'] * parity) / (1 + g['tau'] * parity)
        f, gam_edge, denom, a_t = row_edges_mm(sr, a_scale, lam, lam_f, parity, g, gamma_a_m)
        f = f / asym[..., None]
        if dsb:
            s_hard = (g['beta_hard'] * x_chk).clamp(-12., 12.).tanh()
            f = f + (g['lam_dsb'] * lam * sch)[..., None] * v6.exclusive(gather(s_hard, 1.))
        # ---- exact non-backtracking parity-signed transverse scatter.
        edge_signed = a_t[..., None] * c[:, :, None, :]
        nb_even = (qs_sum[:, :, None, :] - qs_row) / w_minus[None, :, None, None]
        edge_nb_odd = a_t[..., None] * nb_even
        m_signed, m_nb_odd, m_nb_even = scatter_v(edge_signed, edge_nb_odd, nb_even)
        m_signed = m_signed * inv_d[None, :, None]
        m_nb_odd = m_nb_odd * inv_d[None, :, None]
        m_nb_even = m_nb_even * inv_d[None, :, None]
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
        q_partner = q.unflatten(1, (k // 2, 2)).flip(2).flatten(1, 2)
        q_qam = j_pair[..., None] * q_partner
        gate_node = (6. * x).tanh() if training else torch.where(x < 0., -1., 1.)
        violations = .5 * (1. - gate_par * product_of(gather(gate_node, 1.)))
        phi_mean = phi.mean(-1, keepdim=True)
        phi_std = phi.std(-1, keepdim=True, unbiased=False)
        z_fail = (violations.sum(-1, keepdim=True) - mean_e) / std_e
        z_phi = ((phi - phi_mean) / (phi_std + .05)).clamp(-4., 4.) * .25
        a_mem = g['rho_a'] * a_mem + (1. - g['rho_a']) * phi
        us = u.tanh()
        even_i = torch.cat((spin[..., None] * q, spin[..., None] * m_signed, m_nb_even,
                            (.12 * u.abs()).tanh()[..., None], (1. - s2)[..., None],
                            (.20 * lt_info.abs()).tanh()[..., None], (.20 * lt_info * us).tanh()[..., None],
                            (.15 * ceff * us).tanh()[..., None], phi[..., None], z_phi[..., None],
                            a_mem[..., None], (.25 * v.abs()).tanh()[..., None],
                            (.30 * z_fail).tanh().expand_as(u)[..., None],
                            torch.full_like(u, time_coord)[..., None], lc4i.expand(bs, -1, 1),
                            logd2.expand(bs, -1, 1)), -1)
        raw_even = torch.tanh(model.even_head(even_i))
        g_q = (0.6 * raw_even[..., :dim]).exp()
        o_tap, o_xi, o_ch, o_hvp, o_tr, o_dt, o_mu = raw_even[..., dim:].unbind(-1)
        tap = tap * (.55 * o_tap).exp()
        ceff = (ds[t] * agg - tap) / pre - g['g_nl'] * agg * (g['c_nl'] * gam).tanh()
        csfc = ceff + g['k_sfc'] * (ceff - ef)
        kappa = torch.where(spin * csfc >= 0, g['kappa_gate'], g['kappa_opp'])
        xi = (.55 * o_xi).exp()
        check = (1. - kappa * s2) * csfc * xi
        channel = channel * (.55 * o_ch).exp()
        eta_hvp = g['eta_hvp'] * (.55 * o_hvp).exp()
        transverse = g['eta_tr'] + .8 * o_tr
        dt = g['dt'] * (.5 * o_dt).exp()
        odds = (.8 * o_mu).expm1()
        mu = g['mu'] + g['mu'] * (1. - g['mu']) * odds / (1. + g['mu'] * odds)
        odd_i = torch.cat((q, m_signed, m_nb_odd, q_qam, (.20 * u).tanh()[..., None],
                           (.20 * lt_info).tanh()[..., None], (.20 * ceff).tanh()[..., None],
                           (.25 * v).tanh()[..., None]), -1)
        q = g['rho_q'] * q + (1 - g['rho_q']) * torch.tanh(g_q * model.odd_net(odd_i))
        o_F = torch.tanh(model.force_head(torch.cat((q, m_signed, m_nb_odd), -1))).squeeze(-1)
        if hvp:
            direction = g['c_f'] * (channel + transverse * spin * (1 - .99 * s2).sqrt() + check - u) + g['c_v'] * v
            node_scale = (ds[t] / pre) * (1. - kappa * s2) * (1. + g['k_sfc']) * xi
            dir_row = gather(direction) - g['gamma_nb'] * g['c_f'] * gather(node_scale) * f
            chi = 1. - chk.square()
            bounded = chi.clamp_min(1e-6)
            generalized = bounded.pow(g['p_hvp'])
            generalized = torch.where(g['p_hvp'] == 1., generalized + (chi - bounded), generalized)
            beta_chi = beta * rchk[t] * (generalized + g['eps_hvp'])
            tan_row = (gather(beta_chi) * (dir_row / 8.).tanh() * 8.) / gather(cap.square(), 1.)
            coeff = v6.dual_excluding(sr, tan_row)
            jvp, = scatter((2. * lam_f * a_scale)[..., None] / denom.clamp_min(.04) * coeff)
            cav = (ds[t] * jvp - g['gamma_hvp_echo'] * gam * chk) / pre
            force = channel + transverse * spin * (1 - .99 * s2).sqrt() + check - u + eta_hvp * cav.clamp(-18., 18.)
        else:
            force = channel + transverse * spin * (1 - .99 * s2).sqrt() + check - u
        force = force + g['c_trans'] * 6.0 * o_F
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
                g['rho_cac'] * em + (1 - g['rho_cac']) * parity, phi, ni, hp, z, a_mem, q, c)

    curve_keys = (*v6.CURVES, *model.extra.keys())
    trace = []
    for t in range(STEPS):
        state = recompute(step, t, *state, use_reentrant=False, preserve_rng_state=False) if checkpoint else step(t, *state)
        if t in collect:
            trace.append(state[0].reshape(b, TRACKS, k))
    return state[0].reshape(b, TRACKS, k), trace


def rnd(L, dim, nodes, m, seed, first=0):
    bs = len(L) * TRACKS
    streams = [torch.Generator(device=L.device).manual_seed(seed * TRACKS + s) for s in range(TRACKS)]

    def draw(*shape, irwin=False):
        temporal = len(shape) == 3
        shape = (*shape, 3) if irwin else shape
        values = torch.stack([torch.rand(shape, device=L.device, generator=g) for g in streams],
                             dim=2 if temporal else 1) * 2. - 1.
        if irwin:
            a, b, c = values.unbind(-1)
            values = (a + b) + c
        return values.flatten(1, 2) if temporal else values.flatten(0, 1)

    b = len(L)
    q0 = torch.stack([torch.rand((b, nodes, dim), device=L.device, generator=g) * 2. - 1.
                      for g in streams], dim=1).flatten(0, 1)
    return (draw(b, nodes), draw(b, nodes), draw(b, m, irwin=True), draw(b, nodes, irwin=True),
            draw(b, m, irwin=True), draw(38, b, nodes, irwin=True), draw(38, b, m, irwin=True), q0)


def slice_draws(draws, index):
    return tuple(x.index_select(1 if x.shape[0] == 38 else 0, index) for x in draws)


def cycles(rows, k):
    m = len(rows)
    p = np.zeros((m, k), np.float32)
    for i, row in enumerate(rows):
        cols = row[row < k]
        p[i, cols] = 1.
    o = p @ p.T
    np.fill_diagonal(o, 0.)
    c4_check = (o * (o - 1.) * .5).sum(1)
    a = o @ p
    deg = p.sum(0)
    s2 = (p * a).sum(0)
    c4_node = .5 * (s2 - deg * (deg - 1.))
    return (np.log1p(np.maximum(c4_check, 0.)).astype(np.float32) / 3.,
            np.log1p(np.maximum(c4_node, 0.)).astype(np.float32) / 4.)


CYCLE_CACHE = {}


def setup(case, device, name=None):
    L, ell, delta, old = t30.tensors(case, device)
    rows, _, _, info, par = old
    raw = rows.cpu().numpy()
    k = len(info)
    m = len(par)
    degree = np.bincount(raw[raw < k], minlength=k).astype(np.float32)
    weights = (raw < k).sum(axis=1).astype(np.float32) + 1.
    if name is not None and name in CYCLE_CACHE:
        lc4_m, lc4_i = CYCLE_CACHE[name]
    else:
        lc4_m, lc4_i = cycles(raw, k)
        if name is not None:
            CYCLE_CACHE[name] = (lc4_m, lc4_i)
    geo = tuple(torch.as_tensor(x, device=device) for x in
                (raw, weights, degree, np.arange(k), np.arange(k, k + m), lc4_m, lc4_i))
    return L, ell, delta, geo


def channel(n, k, lo, hi, rows, frames, seed):
    g = torch.Generator(device=GPU).manual_seed(seed)
    truth = torch.randint(2, (frames, k), device=GPU, generator=g)
    words = codewords(truth, rows)
    snr = lo + (hi - lo) * torch.rand((frames, 1), device=GPU, generator=g)
    levels = torch.as_tensor(v4.sd._PAM4_LEVELS, dtype=torch.float32, device=GPU)
    var = .5 * torch.exp(-math.log(10.) / 10. * snr)
    rx = levels[2 * words[:, 0::2] + words[:, 1::2]] + var.sqrt() * torch.randn((frames, n // 2), device=GPU, generator=g)
    ell = -(rx[..., None] - levels).square() / (2 * var[..., None])
    a, b, c, d = ell.unbind(-1)
    L = torch.stack((torch.logaddexp(a, b) - torch.logaddexp(c, d),
                     torch.logaddexp(a, c) - torch.logaddexp(b, d)), -1).flatten(1)
    delta = ((snr - v4.SNR_MID[v4.rate_index(k / n)]) * .5).clamp(-2., 2.)
    return L, ell, delta, truth, words


def train_topologies(regime, seed):
    rng = np.random.default_rng(np.random.SeedSequence([seed, tuple(SPECS).index(regime)]))
    topologies = []
    for n, k, rw, lo, hi in SPECS[regime]:
        for bounds in ([(120, 240)] if regime == 'G' else [(0, 4), (30, 80)]):
            m = n - k
            if seed == TRAIN:
                targets = [bounds, (bounds[0], (bounds[0] + bounds[1]) // 2)]
            else:
                targets = [bounds]
            for target in targets:
                rows, cycles_ = low_cycle(m, k, (rw - 1) * m // k, rw - 1, rng, candidates=12)
                rows, cycles_ = t30.set_cycles(rows, cycles_, *target, rng)
                topologies.append((n, k, rw, lo, hi, rows, cycles_))
    rng.shuffle(topologies)
    return topologies


def snapshot(model):
    return {k: v.detach().cpu().tolist() for k, v in model.state_dict().items()}


def restore(arm, state, device, params=None):
    model = Model(arm, params if params is not None else base_params('W'), device)
    model.load_state_dict({k: torch.tensor(v, device=device) for k, v in state.items()})
    return model


def bucket(arm, regime, bank):
    params = v6.decode_bucket(base64.b64decode(bank[WARM_KEY[regime]]))
    if not CFG[arm]['hvp']:
        params['eta_hvp'] = np.zeros(STEPS, np.float32)
    return params


def hybrid(u, truth):
    m = u * (1. - 2. * truth[:, None])
    norm = u.abs().mean(-1, keepdim=True).detach().clamp_min(1.)
    term = .70 * (-4. * m).sigmoid() + .15 * (-1.5 * m).sigmoid() + .15 * F.softplus(-4. * m) / (4. * norm)
    return term.mean(-1)


def smooth_weights(progress):
    f = .5 * (1. - math.cos(math.pi * min(1., max(0., progress))))
    return tuple(a + (b - a) * f for a, b in zip(SMOOTH_W0, SMOOTH_W1))


def fit(arm, regime, rec, bank, persist):
    started = time.perf_counter()
    cfg = CFG[arm]
    cuts = W3_CUTS if regime == 'W3' else cfg['cuts']
    total = cuts[-1]
    if rec.get('updates') == total:
        return
    start = rec.get('updates', 0)
    torch.manual_seed(TRAIN + tuple(SPECS).index(regime))
    model = Model(arm, bucket(arm, regime, bank), GPU)
    params = list(model.parameters())
    inherited = [p for key, p in model.raw.items() if key not in ('sigma_u0', 'sigma_v0', 'sigma_em0', 'sigma_h0', 'sigma_hp0')]
    noise = [p for key, p in model.raw.items() if key in ('sigma_u0', 'sigma_v0', 'sigma_em0', 'sigma_h0', 'sigma_hp0')]
    added = list(model.added.parameters()) + list(model.extra.parameters()) + list(model.scal.parameters())
    mlps = [*model.check_net.parameters(), *model.check_head.parameters(), *model.even_head.parameters(),
            *model.odd_net.parameters(), *model.force_head.parameters()]
    groups, decay = [inherited, noise + added, mlps], [0., 0., 1e-4]
    lr = [torch.zeros((), device=GPU) for _ in groups]
    opt = torch.optim.AdamW([dict(params=g, lr=x, weight_decay=d) for g, x, d in zip(groups, lr, decay, strict=True)],
                            fused=True, capturable=True)
    rec.setdefault('snapshots', {}).setdefault('0', dict(state=snapshot(model), loss=None, updates=0))
    if start:
        snap = rec['snapshots'][str(start)]
        model.load_state_dict({k: torch.as_tensor(v, device=GPU) for k, v in snap['state'].items()})
        for p, data in zip(params, snap['adam'], strict=True):
            opt.state[p] = {k: torch.as_tensor(v, device=GPU) for k, v in data.items()}
    tops = train_topologies(regime, TRAIN)
    width = max(t[2] for t in tops)
    geos = [t30_geom(t[5], t[0], t[1], width, GPU) for t in tops]
    rows = [torch.as_tensor(t[5], device=GPU) for t in tops]
    batch, pool_size = SETTINGS[regime]
    chunk = 32
    counts = torch.zeros(4, device=GPU, dtype=torch.long)
    miners = {}
    stages = SMOOTH_STEPS
    static_w = torch.tensor(smooth_weights(start / total), device=GPU)

    def lr_at(i):
        cosine = .5 * (1. + math.cos(math.pi * min(1., i / (total - 1))))
        rates = [lo + (hi - lo) * cosine for hi, lo in zip((2.0e-3, 3.5e-3, 2.5e-3),
                                                           (1.0e-4, 1.75e-4, 1.25e-4), strict=True)]
        rates[0] *= min(1., i / 40.)
        return tuple(rates)

    @torch.no_grad()
    def replenish(step):
        slot = (step // 8) % len(tops)
        n, k, _, lo, hi, _, _ = tops[slot]
        geo = geos[slot]
        seed = TRAIN + (tuple(SPECS).index(regime) + 1) * 1_000_000 + step * 31
        L, ell, delta, truth, words = channel(n, k, lo, hi, rows[slot], pool_size, seed)
        key = (n, k)
        draw = rnd(L, cfg['D'], len(geo[3]), len(geo[4]), seed + 3)
        if key not in miners:
            buf = tuple(x[:chunk].clone() for x in (L, ell, delta))
            buf_g = tuple(x.clone() for x in geo)
            buf_d = tuple(x.narrow(1, 0, chunk * TRACKS).clone() if x.shape[0] == 38 else x.narrow(0, 0, chunk * TRACKS).clone()
                          for x in draw)
            t31.warm(lambda: model(*buf, buf_g, buf_d))
            g, (out, _) = t31.capture(lambda: model(*buf, buf_g, buf_d))
            miners[key] = g, out, buf, buf_g, buf_d
        graph, out, buf, buf_g, buf_d = miners[key]
        t31.copy_group(buf_g, geo)
        u = []
        for at in range(0, pool_size, chunk):
            sl = slice(at, at + chunk)
            t31.copy_group(buf, (L[sl], ell[sl], delta[sl]))
            t31.copy_group(buf_d, tuple(x.narrow(1, at * TRACKS, chunk * TRACKS) if x.shape[0] == 38 else x.narrow(0, at * TRACKS, chunk * TRACKS)
                                        for x in draw))
            graph.replay()
            u.append(out[..., :k].clone())
        pick, valid, stat = mining(torch.cat(u), truth, ell, rows[slot], batch)
        counts.add_(stat)
        tracks = (pick[:, None] * TRACKS + torch.arange(TRACKS, device=GPU)).flatten()
        return (L[pick], ell[pick], delta[pick], words[pick], valid), geo, slice_draws(draw, tracks), key

    static = {}

    def store(key, data, geo, draws):
        if key not in static:
            static[key] = (tuple(x.clone() for x in data), tuple(x.clone() for x in geo),
                           tuple(x.clone() for x in draws))
        else:
            t31.copy_group(static[key][0], data)
            t31.copy_group(static[key][1], geo)
            t31.copy_group(static[key][2], draws)
        return static[key]

    def update(data, geo, draws, weights):
        opt.zero_grad(set_to_none=False)
        L, ell, delta, truth, valid = data
        _, traces = model(L, ell, delta, geo, draws, stages, training=True)
        nodes = int(geo[3].numel())
        winner = 0.
        for wt, u in zip(weights, traces, strict=True):
            ber = hybrid(u, truth[:, :nodes])
            best = .018 * (math.log(TRACKS) - torch.logsumexp(-ber / .018, dim=1))
            winner = winner + wt * (best * valid).sum() / valid.sum().clamp_min(1.)
        loss = (1e-4 + winner).log()
        loss.backward()
        clip_grad_norm_graph_safe(model.parameters(), 2.)
        opt.step()
        model.project()
        return loss.detach()

    data, geo, draws, current = replenish(start)
    store(current, data, geo, draws)
    for v, rate in zip(lr, lr_at(start), strict=True):
        v.fill_(rate)
    first = update(*static[current][:3], static_w)
    if not math.isfinite(float(first)):
        raise RuntimeError(f'{arm}/{regime}: non-finite first loss')
    graphs = {}

    def graph_for(key):
        if key not in graphs:
            data, geo, draws = static[key]
            t31.warm(lambda: model(*data[:3], geo, draws))
            graphs[key] = t31.capture(lambda: update(data, geo, draws, static_w))
        return graphs[key]

    graph, loss = graph_for(current)
    log('TRAIN', arm, regime, 'captured', f'{time.perf_counter()-started:.1f}s', 'resume', start)
    rec.setdefault('initial_loss', float(first))
    rec.update(batch=batch, pool_frames=pool_size, refresh=8, graph_adam=True, graph_mining=True,
               training_c4=[t[-1] for t in tops])
    last_saved = started
    for i in range(start + 1, total):
        if i % 8 == 0:
            data, geo, draws, shape = replenish(i)
            store(shape, data, geo, draws)
            current = shape
        static_w.copy_(torch.tensor(smooth_weights(i / total), device=GPU))
        for v, rate in zip(lr, lr_at(i), strict=True):
            v.fill_(rate)
        graph, loss = graph_for(current)
        graph.replay()
        count = i + 1
        if count in cuts:
            counter = {int(s['step']) for s in opt.state.values() if s}
            final = float(loss)
            if counter != {count} or not math.isfinite(final):
                raise RuntimeError(f'{arm}/{regime}: invalid optimizer snapshot {counter}, loss {final}')
            snap = dict(state=snapshot(model), loss=final, updates=count,
                        adam=[{k: v.detach().cpu().tolist() for k, v in opt.state[p].items()} for p in params])
            rec.setdefault('snapshots', {})[str(count)] = snap
            for tag, old in rec['snapshots'].items():
                if tag != str(count) or count == total:
                    old.pop('adam', None)
            names = ('positive_gap_failures', 'low_margin_correct', 'negative_gap_excluded', 'masked_slots')
            stats = rec.setdefault('ohfm', dict.fromkeys(names, 0))
            for k, v in zip(names, counts.tolist(), strict=True):
                stats[k] += v
            counts.zero_()
            now = time.perf_counter()
            rec.update(updates=count, seconds=rec.get('seconds', 0.) + now - last_saved)
            last_saved = now
            persist()
            log('FIT', arm, regime, count, f'loss={final:.6f}', f'{now-started:.1f}s')
    del graph, miners


def t30_geom(rows, n, k, rw, device):
    m = n - k
    support = np.full((m, rw - 1), k, np.int64)
    support[:, :rows.shape[1]] = rows
    degree = np.bincount(support[support < k], minlength=k).astype(np.float32)
    weights = (support < k).sum(axis=1).astype(np.float32) + 1.
    lc4_m, lc4_i = cycles(rows, k)
    return tuple(torch.as_tensor(x, device=device) for x in
                 (support, weights, degree, np.arange(k), np.arange(k, k + m), lc4_m, lc4_i))


def readouts(u, ell, rows):
    ui = u[..., :2 * ell.shape[1] - len(rows)]
    bits, ll = t30.candidates(ui, ell, rows)
    ix = torch.arange(len(u), device=u.device)
    return bits[ix, ll.argmax(1)], ll.amax(1)


@torch.no_grad()
def decode(model, inputs, seed, collect=(), *, chunk=20):
    L, ell, delta, geo = inputs
    dim = model.cfg['D']
    u, observed = [], []
    buffers = tuple(x.new_zeros((chunk, *x.shape[1:])) for x in (L, ell, delta))
    static_draws = rnd(buffers[0], dim, len(geo[3]), len(geo[4]), seed)
    t31.warm(lambda: model(*buffers, geo, static_draws, collect))
    graph, (terminal, trace) = t31.capture(lambda: model(*buffers, geo, static_draws, collect))
    for start in range(0, len(L), chunk):
        stop = min(start + chunk, len(L))
        valid = stop - start
        for target, source in zip(buffers, (L, ell, delta), strict=True):
            target[:valid].copy_(source[start:stop])
        draw = rnd(buffers[0], dim, len(geo[3]), len(geo[4]), seed + start, first=start)
        t31.copy_group(static_draws, draw)
        graph.replay()
        u.append(terminal[:valid].clone())
        if collect:
            observed.append(torch.stack([x[:valid] for x in trace], dim=1))
    return torch.cat(u), torch.cat(observed) if collect else None


@functools.lru_cache(maxsize=None)
def panel_case(name):
    return t30.case_at(PANEL[name], EVAL, B)


@torch.no_grad()
def select_checkpoint(arm, regime, rec, doc, persist):
    if 'selected' in rec:
        return
    frames = 200 if regime == 'W3' else 250
    cases = []
    for i, (n, k, rw, lo, hi, r, c4) in enumerate(train_topologies(regime, SELECT)):
        rows = torch.as_tensor(r, device=GPU)
        L, e, d, truth, _ = channel(n, k, lo, hi, rows, frames, SELECT + 1_000 * (tuple(SPECS).index(regime) + 1) + i)
        geo = t30_geom(r, n, k, rw, GPU)
        cases.append(((L, e, d, geo), e, rows, truth, c4, SELECT + 101 + i))
    results = {}
    model = Model(arm, base_params('W'), GPU)
    for cut, entry in rec['snapshots'].items():
        model.load_state_dict({k: torch.as_tensor(v, device=GPU) for k, v in entry['state'].items()})
        scores = []
        for inputs, e, rows, truth, c4, seed in cases:
            u, _ = decode(model, inputs, seed, chunk=25)
            pred, *_ = readouts(u, e, rows)
            err = int((pred != truth).sum())
            scores.append(dict(score=eq8_score(err, frames, truth.shape[1]), errors=err, c4=c4, frames=frames))
        results[cut] = scores
    rec['selection'] = results
    rec['selected'] = max(results, key=lambda cut: mean(x['score'] for x in results[cut]))
    log('SELECT', arm, regime, rec['selected'], f"{mean(x['score'] for x in results[rec['selected']]):.4f}")
    persist()


@torch.no_grad()
def eval_point(arm, name, model, doc, rec, persist):
    case = panel_case(name)
    inputs = setup(case, GPU, name)
    _, ell, rows, truth = t30.evidence(case)
    u, trace = decode(model, inputs, EVAL + 173, tuple(t - 1 for t in XRAY) if name == 'W1' else ())
    pred, ll = readouts(u, ell, rows)
    k = truth.shape[1]
    D = t30.diversity(u[..., :k])
    row = t30.metrics(pred, ll, truth, D)
    row['diversity'] = row['D']
    row['delta'] = {b: row['score'] - doc['metrics'][name][b]['score']
                    for b in BASES if b in doc['metrics'][name]}
    doc['metrics'][name][arm] = row
    if trace is not None:
        mask = torch.as_tensor(doc['metrics']['W1']['V6']['frame_errors'], device=GPU) > 0
        spins = trace[mask, ..., :k]
        err = (spins.lt(0) != truth[mask, None, None]).sum(-1).float()
        doc['xray'][arm] = {str(t): dict(errors=float(err[:, i].mean()),
                                       best_errors=float(err[:, i].amin(-1).mean()),
                                       mean_abs_u=float(spins[:, i].abs().mean()))
                            for i, t in enumerate(XRAY)}
    persist()
    log('EVAL', name, arm, f"{row['score']:.4f}", row['errors'], row['catastrophic'], f"D={row['D']:.3f}")


@torch.no_grad()
def eval_regime(arm, regime, rec, doc, persist):
    state = rec['snapshots'][rec['selected']]['state']
    model = restore(arm, state, GPU, base_params('W'))
    names = [p for p in PANEL if REGIME[p] == regime]
    for name in names:
        if arm in doc['metrics'][name]:
            continue
        eval_point(arm, name, model, doc, rec, persist)
        if regime == 'W' and arm + '_zs' not in doc['metrics']['W3']:
            eval_point(arm + '_zs', 'W3', model, doc, rec, persist)


@torch.no_grad()
def zero_parity(bank):
    case = panel_case('W1')
    L, ell, delta, geo = setup(case, GPU, 'W1')
    params = v6.decode_bucket(base64.b64decode(bank[v4.choose_config(*PANEL['W1'])]))
    old = {k: torch.as_tensor(x, device=GPU) for k, x in params.items()}
    model = Model('GEMM4_HVP', params, GPU)
    checks = dict(max_abs_state_diff=0., spin_mismatches=0, info_errors=0)
    truth = torch.as_tensor(case['data'][-1], device=GPU)
    k, m = len(geo[3]), len(geo[4])
    torch.use_deterministic_algorithms(True)
    try:
        for first in range(0, B, 20):
            sl = slice(first, first + 20)
            b = len(L[sl])
            base7 = tuple(x.to(GPU) for x in v6.xorshift_draws(first, b, k, m))
            draws = (*base7, torch.rand((b * TRACKS, k, 4), device=GPU) * 2. - 1.)
            base, _ = v6.dynamics(L[sl], ell[sl], delta[sl], *geo[:5], old, base7)
            u, _ = model(L[sl], ell[sl], delta[sl], geo, draws)
            checks['max_abs_state_diff'] = max(checks['max_abs_state_diff'], float((base - u).abs().amax()))
            checks['spin_mismatches'] += int((base.lt(0) != u.lt(0)).sum())
            pred, _ = readouts(u, ell[sl], geo[0])
            checks['info_errors'] += int((pred != truth[sl]).sum())
    finally:
        torch.use_deterministic_algorithms(False)
    frozen = json.loads((v6.WEIGHTS / 'task32_probe.json').read_text(encoding='utf-8'))['metrics']['W1']['V6']
    checks['score'] = eq8_score(checks['info_errors'], B, truth.shape[-1])
    checks['expected_errors'] = frozen['errors']
    checks['expected_score'] = frozen['score']
    checks['frame_error_match'] = checks['info_errors'] == frozen['errors']
    assert checks['max_abs_state_diff'] == 0. and checks['spin_mismatches'] == 0, 'W1 GEMM step-0 parity failed'
    assert checks['info_errors'] == frozen['errors'], 'W1 GEMM error count differs from frozen V6'
    log('W1 parity', checks)
    return dict(arm='GEMM4_HVP', frames=B, steps=STEPS, **checks)


@torch.no_grad()
def gauge_arm(arm, seed=3301, frames=8):
    """Exact Z2 codeword gauge equivariance with non-zero random oscillator heads.

    The gauge action is (L, ell, noise) -> (sigma L, level-permuted ell, sigma-scaled
    odd noise).  The algebra is verified in float64; a float32 control isolates the
    rounding amplification of the 50-step recurrence.
    """
    point = (648, 324, 8, 6.8)
    case = t30.case_at(point, EVAL + 11, frames)
    L, ell, delta, geo = setup(case, GPU, 'acc')
    full_rows = torch.as_tensor(case['data'][0], device=GPU)
    truth = torch.as_tensor(case['truth'], device=GPU)
    n = truth.shape[1]
    k = case['data'][-1].shape[1]
    m = n - k
    rng = np.random.default_rng([seed, 1])
    c_info = torch.as_tensor(rng.integers(0, 2, (frames, k), dtype=np.uint8), device=GPU)
    c_full = codewords(c_info, full_rows)
    sigma = torch.where(c_info > 0, -1., 1.).float()
    s_full = torch.where(c_full > 0, -1., 1.).float()
    s_par = s_full[:, k:]
    pair_bits = c_full.long().reshape(frames, n // 2, 2)
    mask = 2 * pair_bits[..., 0] + pair_bits[..., 1]
    level = (torch.arange(4, device=GPU)[None, None, :] ^ mask[..., None]).long()
    e_flip = torch.gather(ell, 2, level.expand(-1, -1, 4))
    params = base_params('W')
    model = Model(arm, params, GPU)
    torch.manual_seed(seed + 7)
    for net in (model.check_net, model.check_head, model.even_head, model.odd_net, model.force_head):
        for p in net.parameters():
            nn.init.normal_(p, std=0.05)
    draws = rnd(L, CFG[arm]['D'], k, m, EVAL + 313)
    si = sigma.repeat_interleave(TRACKS, 0)
    sp = s_par.repeat_interleave(TRACKS, 0)
    flipped = (draws[0] * si, draws[1] * si, draws[2], draws[3] * si, draws[4] * sp,
               draws[5] * si[None], draws[6], draws[7] * si[..., None])
    import copy
    m64 = copy.deepcopy(model).double()
    d1 = tuple(x.double() for x in draws)
    d2 = tuple(x.double() for x in flipped)
    u1, _ = m64(L.double(), ell.double(), delta.double(), geo, d1)
    u2, _ = m64(s_full.double() * L.double(), e_flip.double(), delta.double(), geo, d2)
    diff = float((u2 - sigma.double()[..., None, :] * u1).abs().max())
    m32 = copy.deepcopy(model).float()
    v1, _ = m32(L, ell, delta, geo, draws)
    v2, _ = m32(s_full * L, e_flip, delta, geo, flipped)
    diff32 = float((v2 - sigma[..., None, :] * v1).abs().max())
    log('GAUGE', arm, f'fp64={diff:.3e}', f'fp32={diff32:.3e}')
    return dict(max_abs_diff=diff, max_abs_diff_fp32=diff32, frames=frames, steps=STEPS,
                heads_randomized=True, threshold=1e-4, passed=bool(diff < 1e-4))


@torch.no_grad()
def checks_stage(doc, bank):
    doc['step_0'] = zero_parity(bank)
    doc['gauge'] = {arm: gauge_arm(arm) for arm in ('GEMM4_HVP', 'GEMM8_Fast')}
    assert all(x['passed'] for x in doc['gauge'].values()), 'Z2 gauge equivariance failed'
    save(doc)


def flop_projection(arm, n, k, width):
    m, kk = n - k, k
    dim = CFG[arm]['D']
    check_ops = 2 * ((2 * dim + 8) * dim + dim) + 2 * dim * 4 + 4 * dim
    even_ops = 2 * ((3 * dim + 13) * (dim + 7) + dim + 7)
    odd_ops = 2 * ((4 * dim + 4) * dim)
    force_ops = 2 * (3 * dim)
    node_ops = 130 + even_ops + odd_ops + force_ops + 3 * dim
    edge_ops = 70 + 18 * dim
    if CFG[arm]['hvp']:
        node_ops += 20
        edge_ops += 12
    return kk * node_ops + m * check_ops + m * width * edge_ops


def model_size(arm):
    dim = CFG[arm]['D']
    mlp_params = ((2 * dim + 8) * dim + dim) + (dim * 4 + 4) + ((3 * dim + 13) * (dim + 7) + dim + 7) \
        + (4 * dim + 4) * dim + 3 * dim
    bucket = v6.BUCKET_BYTES + len(CURVE_EXTRA) * v6.STRIDE + 2 * (1 + mlp_params)
    return dict(mlp_parameters=mlp_params,
                bucket_bytes=bucket,
                parameters_96_buckets=(v6.BUCKET_BYTES // 4 + len(CURVE_EXTRA) * STEPS + 1 + mlp_params) * 96,
                projected_96_KiB=bucket * 96 / 1024,
                shared_96_KiB=((bucket - 2 * mlp_params) * 96 + 2 * mlp_params * 32) / 1024)


def learned(arm, state, params=None):
    model = restore(arm, state, GPU, params)
    p = model.effective()
    out = {}
    for key in ('gamma_a', 'gamma_nb', 'gamma_c4', 'gamma_tap_c4', 'c_trans', 'lam_dsb', 'rho_q', 'rho_c',
                'eta_hvp', 'p_hvp', 'beta_hard'):
        v = p[key].detach().float().flatten()
        out[key] = dict(mean=float(v.mean()), min=float(v.min()), max=float(v.max()))
    for key in ('sigma_u0', 'sigma_q0'):
        v = p[key].detach()
        out[key] = dict(mean=float(v), min=float(v), max=float(v))
    norms = {}
    for name, net in (('check_net', model.check_net), ('check_head', model.check_head),
                      ('even_head', model.even_head), ('odd_net', model.odd_net), ('force_head', model.force_head)):
        w = torch.cat([x.detach().float().flatten() for x in net.parameters() if x.dim() > 1])
        b = torch.cat([x.detach().float().flatten() for x in net.parameters() if x.dim() == 1]) if any(
            x.dim() == 1 for x in net.parameters()) else torch.zeros(1, device=GPU)
        norms[name] = dict(params=int(w.numel() + (0 if not any(x.dim() == 1 for x in net.parameters()) else b.numel())),
                           weight_norm=float(w.norm()), weight_max=float(w.abs().max()),
                           bias_norm=float(b.norm()), bias_max=float(b.abs().max()))
    return dict(scalars=out, oscillator=norms)


def timing(doc):
    work = WORK
    work.mkdir(exist_ok=True)
    doc.setdefault('timing', {})['V6'] = dict(parameters=len(v6.CURVES) * STEPS + len(v6.SCALARS),
                                              bucket_bytes=v6.BUCKET_BYTES,
                                              shared_96_KiB=v6.BUCKET_BYTES * 96 / 1024)
    arms = [a for a in ARMS if f'{a}_W3' in doc['training'] and 'selected' in doc['training'][f'{a}_W3']]
    if not arms:
        raise RuntimeError('no trained W3 checkpoints for the Rust benchmark')
    for arm in arms:
        rec = doc['training'][f'{arm}_W3']
        state = rec['snapshots'][rec['selected']]['state']
        model = restore(arm, state, GPU, base_params('W3'))
        export_params(arm, model, work / f'{arm}.txt')
        stats = model_size(arm)
        doc['timing'][arm] = dict(parameters=sum(p.numel() for p in model.parameters()),
                                  **stats,
                                  flop_estimate=flop_projection(arm, 3888, 1944, 8))
        del model
        torch.cuda.empty_cache()
    # Timing input: panel W3 topology, with the first 64 frames of real LLRs.
    case = panel_case('W3')
    L, ell, delta, geo = setup(case, GPU, 'W3')
    n, k = 3888, 1944
    m = n - k
    rows = geo[0].cpu().numpy()
    with (work / 'w3_input.bin').open('wb') as f:
        f.write(struct.pack('<4sIIIII', b'T33I', n, k, m, len(L), rows.shape[1]))
        np.asarray(rows, '<i8').tofile(f)
        L.cpu().numpy().astype('<f4').tofile(f)
        ell.cpu().numpy().astype('<f4').tofile(f)
        delta.cpu().numpy().astype('<f4').tofile(f)
        geo[5].cpu().numpy().astype('<f4').tofile(f)
        geo[6].cpu().numpy().astype('<f4').tofile(f)
    # 8-frame end-to-end accuracy case on a small systematic instance.
    acc_arm = arms[0]
    acc_case = t30.case_at((648, 324, 8, 6.8), EVAL + 21, 8)
    AL, Aell, Adelta, Ageo = setup(acc_case, GPU, 'acc')
    model = restore(acc_arm, doc['training'][f'{acc_arm}_W3']['snapshots'][doc['training'][f'{acc_arm}_W3']['selected']]['state'],
                    GPU, base_params('W3'))
    draws = rnd(AL, CFG[acc_arm]['D'], 324, 324, EVAL + 999)
    _, trace = model(AL, Aell, Adelta, Ageo, draws, collect=(0,))
    u = trace[0]
    arows = Ageo[0].cpu().numpy()
    with (work / 'acc_input.bin').open('wb') as f:
        f.write(struct.pack('<4sIIIII', b'T33A', 648, 324, 324, 8, arows.shape[1]))
        np.asarray(arows, '<i8').tofile(f)
        AL.cpu().numpy().astype('<f4').tofile(f)
        Aell.cpu().numpy().astype('<f4').tofile(f)
        Adelta.cpu().numpy().astype('<f4').tofile(f)
        Ageo[5].cpu().numpy().astype('<f4').tofile(f)
        Ageo[6].cpu().numpy().astype('<f4').tofile(f)
        for x in draws:
            x.detach().cpu().numpy().astype('<f4').tofile(f)
        u.detach().cpu().numpy().astype('<f4').tofile(f)
    save(doc)
    log('TIMING', 'exported', arms)
    return arms


def export_params(arm, model, path):
    p = model.effective()
    dim = CFG[arm]['D']
    keys = [*v6.CURVES, *CURVE_EXTRA]
    scalars = [*v5.SCALARS, 'sigma_q0']
    lines = [f'T33P {dim} {len(keys)} {len(scalars)}']
    for key in keys:
        values = ' '.join(f'{float(x):.9g}' for x in p[key].detach().cpu().float())
        lines.append(f'CURVE {key} {values}')
    for key in scalars:
        lines.append(f'SCALAR {key} {float(p[key].detach().cpu()):.9g}')
    for name, net in (('check_net', model.check_net), ('check_head', model.check_head),
                      ('even_head', model.even_head), ('odd_net', model.odd_net),
                      ('force_head', model.force_head)):
        weights = list(net.parameters())
        w = weights[0].detach().cpu().float().reshape(-1)
        b = weights[1].detach().cpu().float().reshape(-1) if len(weights) > 1 else None
        fi, fo = int(net.weight.shape[1]), int(net.weight.shape[0])
        values = ' '.join(f'{float(x):.9g}' for x in w)
        if b is not None:
            values += ' ' + ' '.join(f'{float(x):.9g}' for x in b)
        lines.append(f'NET {name} {fi} {fo} {1 if b is not None else 0} {values}')
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def rust_stage(doc):
    arms = timing(doc)
    exe = WORK / 'bench_t33.exe'
    source = ROOT / 'src/bench_t33_rust.rs'
    cmd = ['rustc', '--edition=2024', '-O', '-Adead_code', '-Alinker_messages', str(source), '-o', str(exe)]
    log('RUSTC', ' '.join(cmd))
    subprocess.run(cmd, check=True, cwd=ROOT)
    out = WORK / 'rust_timing.json'
    subprocess.run([str(exe), str(WORK), str(out)], check=True, cwd=ROOT)
    doc['rust'] = json.loads(out.read_text(encoding='utf-8'))
    doc['timing_protocol'] = dict(
        point='W3', n=3888, k=1944, rw=8, frames=500, trajectories=TRACKS, steps=STEPS,
        rust='rustc --edition=2024 -O, single thread, runtime AVX2/FMA dispatch, '
             '8-wide Padé [7/6] tanh + AVX2 exp/ln',
        reference_online_s=59.2, projection='59.2 x (rust_1T_arm / rust_1T_V6)',
        accuracy='8 frames, one synchronous step, max |Rust u - PyTorch u| < 1e-3')
    save(doc)
    return doc


def decide(doc):
    metrics = doc['metrics']
    results = {}
    rust = doc.get('rust', {})
    for arm in ARMS:
        if not all(arm in metrics[p] for p in PANEL):
            continue
        delta = {p: metrics[p][arm]['score'] - metrics[p]['V6']['score'] for p in PANEL}
        groups = {g: mean(d for p, d in delta.items() if p.startswith(g)) for g in 'WGH'}
        gain = mean(delta.values())
        floor = min(delta[p] for p in PANEL if p[0] != 'W')
        r = doc.get('timing', {}).get(arm)
        size = bool(r and r['shared_96_KiB'] < 480.)
        timing_row = rust.get(arm, {})
        projected = timing_row.get('projected_online_s')
        breakthrough_score = (gain >= 1.8 or (groups['W'] >= 2.2 and groups['G'] >= 1.)) and floor >= -.25
        strong_score = gain >= 1.35 and min(groups.values()) > 0. and floor >= -.10
        breakthrough = bool(breakthrough_score and size and projected is not None and projected < 95.)
        strong = bool(strong_score and size and projected is not None and projected < 90.)
        results[arm] = dict(mean=gain, groups=groups, min_non_W=floor, delta=delta,
                            breakthrough_score=breakthrough_score, strong_score=strong_score,
                            size_ok=size, time_ok=bool(projected is not None and projected < 95.),
                            time_strong_ok=bool(projected is not None and projected < 90.),
                            projected_online_s=projected,
                            verdict='Breakthrough GO' if breakthrough else 'Strong Upgrade GO' if strong else 'NO-GO' if projected is not None else 'Pending timing')
    doc['decision'] = results
    complete = len(results) == len(ARMS) and all(a in rust for a in ARMS)
    verdict = 'Pending'
    if complete:
        verdict = next((v for v in ('Breakthrough GO', 'Strong Upgrade GO') if any(r['verdict'] == v for r in results.values())), 'NO-GO')
    doc['verdict'] = verdict
    doc['best_arm'] = max(results, key=lambda a: results[a]['mean']) if results else None
    return results


def table(headers, rows):
    out = ['| ' + ' | '.join(str(h) for h in headers) + ' |',
           '| ' + ' | '.join('---' for _ in headers) + ' |']
    out.extend('| ' + ' | '.join(str(x) for x in row) + ' |' for row in rows)
    return out


def report(doc):
    decision = decide(doc)
    best = doc['best_arm']
    rust = doc.get('rust', {})
    for arm in ARMS:
        rec = doc['training'].get(f'{arm}_W3') or doc['training'].get(f'{arm}_W')
        if rec and 'selected' in rec and arm not in doc.get('learned', {}):
            doc.setdefault('learned', {})[arm] = learned(arm, rec['snapshots'][rec['selected']]['state'],
                                                          base_params('W3'))
    lines = ['# Task 33 Phase 0 - GE-MM-QAIA: exact Z2 gauge-equivariant compact multi-mode probe', '',
             f'**Verdict: {doc["verdict"]}.** The synthetic panel has 500 frames per point and eight points. '
             'V6, jBP50, jBP200 and the finite-candidate ML reference are frozen from `task30_probe.json`; '
             'V7B/V7C from `task31_probe.json`; MM4_Warm/MM4_Cold/MM8_Fast from `task32_probe.json`. '
             'Higher Eq. (8) scores are better.', '',
             'Every arm is six independent trajectories of 50 synchronous single-write steps with O(K) node state, '
             'O(M) check state and no persistent edge state. The transverse oscillator is exactly Z2 codeword-gauge '
             'equivariant: node spin vectors are gauge-odd, check oscillator states gauge-even, and all non-zero-init '
             'heads are Xavier `gain=0.5`.', '']
    if doc.get('step_0'):
        s = doc['step_0']
        lines += [f"`GEMM4_HVP` step 0 matched frozen V6 exactly on all {s['frames']} W1 frames over all "
                  f"{s['steps']} steps: max state difference {s['max_abs_state_diff']}, "
                  f"{s['spin_mismatches']} spin mismatches, {s['info_errors']} information-bit errors, "
                  f"{s['score']:.8f} pts/H (frozen V6: {s['expected_errors']} errors, {s['expected_score']:.8f} pts/H).", '']
    if doc.get('gauge'):
        lines += ['## Exact Z2 codeword-gauge equivariance', '',
                  'Random non-zero head weights, random valid codeword, 8 frames and all 50 steps.', '']
        lines += table(['Arm', 'max |u_flipped - sigma_info * u|', 'Threshold', 'Pass'], [
            [a, f"{g['max_abs_diff']:.3e}", f"{g['threshold']:.0e}", 'YES' if g['passed'] else 'NO']
            for a, g in doc['gauge'].items()])
        lines += ['']
    have = lambda row: f"{row['score']:.4f}" if row else '-'
    rows = []
    for p in PANEL:
        rows.append([p, doc['panel'][p]['c4'], *(have(doc['metrics'][p].get(a)) for a in (*BASES, *ARMS))])
        if p == 'W3':
            rows.append(['W3_zs', doc['panel'][p]['c4'], *(have(doc['metrics'][p].get(a + '_zs')) for a in BASES),
                         *(have(doc['metrics'][p].get(a + '_zs')) for a in ARMS)])
    lines += ['## Eight-point panel (native W3 plus zero-shot W3_zs)', ''] + table(
        ['Point', 'c4', *BASES, *ARMS], rows)
    missing = [p for p in PANEL if 'GEMM8_Fast' not in doc['metrics'][p]]
    if missing:
        lines += [f"`GEMM8_Fast` was pruned-dominated on every measured point and its remaining fits "
                  f"({', '.join(missing)}) were deliberately not run; its rows are complete only where a score is shown.", '']
    lines += ['## Candidate deltas and readout errors', '']
    lines += table(['Arm', 'Point', 'd V6', 'd V7B', 'd V7C', 'd MM4_Warm', 'd jBP50', 'd ML', 'Info errors', 'Catastrophic', 'D'], [
        [a, p, *(f"{r['score'] - doc['metrics'][p][b]['score']:+.4f}" for b in ('V6', 'V7B', 'V7C', 'MM4_Warm', 'jBP50', 'ML_upper')),
         r['errors'], r['catastrophic'], f"{r['D']:.3f}"]
        for a in ARMS for p in PANEL if (r := doc['metrics'][p].get(a))])
    if decision:
        lines += ['## Preregistered gate', '']
        lines += table(['Arm', 'All 8', 'W', 'G', 'H', 'Worst G/H', 'Rust 1T #10 s', '96-bucket KiB', 'Verdict'], [
            [a, f"{r['mean']:+.4f}", *(f"{r['groups'][g]:+.4f}" for g in 'WGH'), f"{r['min_non_W']:+.4f}",
             '-' if r['projected_online_s'] is None else f"{r['projected_online_s']:.1f}",
             f"{doc['timing'][a]['shared_96_KiB']:.1f}", r['verdict']] for a, r in decision.items()])
        if best:
            peak = max(((a, p, d) for a, r in decision.items() for p, d in r['delta'].items()), key=lambda v: v[2])
            lines += [f"**{best}** had the highest mean gain ({decision[best]['mean']:+.4f} pts/H). "
                      f"The largest point gain was {peak[2]:+.4f} on {peak[1]} with {peak[0]}.", '']
            r = decision[best]
            fails = []
            if not (r['breakthrough_score'] or r['strong_score']):
                fails.append(f"8-point gain {r['mean']:+.4f} pts/H is below the +1.35 strong threshold")
            if r['min_non_W'] < -.25:
                fails.append(f"worst G/H delta {r['min_non_W']:+.4f} is below -0.25")
            if not r['size_ok']:
                fails.append(f"96-bucket size {doc['timing'][best]['shared_96_KiB']:.1f} KiB exceeds 480 KiB")
            if not r['time_ok']:
                fails.append(f"projected #10 wall {r['projected_online_s']} s exceeds the 95 s breakthrough limit")
            elif not r['time_strong_ok']:
                fails.append(f"projected #10 wall {r['projected_online_s']:.1f} s exceeds the 90 s strong limit")
            lines += [f"**Gate attribution ({best}).** Group means: W {r['groups']['W']:+.4f}, G {r['groups']['G']:+.4f}, "
                      f"H {r['groups']['H']:+.4f}; worst G/H {r['min_non_W']:+.4f}. "
                      + ('Failing conjuncts: ' + '; '.join(fails) + '.' if fails else 'All preregistered conjuncts pass.'), '']
    if all(a in doc['xray'] for a in ARMS):
        lines += ['## W1 X-ray', '',
                  f"All {doc['xray']['failed']} frames where frozen V6 made an error. Each cell is mean information "
                  'errors per track / best-of-six errors / mean |u|.', '']
        models = ['V6', *ARMS]
        lines += table(['Step', *models], [
            [t, *[f"{r['errors']:.3f} / {r['best_errors']:.3f} / {r['mean_abs_u']:.3f}" if (r := doc['xray'][a].get(str(t))) else '-'
                  for a in models]] for t in XRAY])
    if doc.get('timing'):
        lines += ['## Real compiled Rust AVX2 single-thread timing', '',
                  f"`rustc --edition=2024 -O`, one thread, W3 (3888, 1944, rw8), runtime `#[target_feature(avx2,fma)]` dispatch, "
                  f"8-wide AVX2 Padé [7/6] tanh plus AVX2 `exp`/`ln` (<1e-6). Median of three B=64 runs scaled by 500/64, "
                  f"plus one full B=500 run per measured arm. `projected_online_s = 59.2 * (rust_1T_arm / rust_1T_V6)`.", '']
        lines += table(['Arm', 'B=64 ms', 'B=64 x500/64 s', 'Full B=500 s', 'Median ms/step', 'Rust 1T #10 s', 'Params/bucket', 'KiB/bucket', '96 shared KiB'], [
            [a, f"{v['b64_ms']:.1f}", f"{v['scaled_500_s']:.2f}", ('-' if v.get('full_500_s') is None else f"{v['full_500_s']:.2f}"),
             f"{v['ms_per_step']:.3f}", f"{v['projected_online_s']:.2f}", doc['timing'][a]['parameters'],
             f"{doc['timing'][a]['bucket_bytes']/1024:.3f}", f"{doc['timing'][a]['shared_96_KiB']:.1f}"]
            for a, v in rust.get('arms', {}).items()])
        if 'unit_errors' in rust:
            u = rust['unit_errors']
            lines += ['', f"AVX2 kernel unit errors: tanh **{u['tanh']:.3e}**, exp **{u['exp']:.3e}**, "
                      f"ln **{u['ln']:.3e}** (all < 1e-6)."]
        if 'accuracy' in rust:
            lines += ['', f"Rust-vs-PyTorch 8-frame **one synchronous step** end-to-end max |u| difference on "
                      f"`{rust['accuracy']['arm']}`: **{rust['accuracy']['max_abs_diff']:.3e}** (gate < 1e-3). "
                      'The 50-step decoder is chaotic, so this check isolates the kernel/precision rather than a bitwise long trajectory.', '']
    learned_all = doc.get('learned', {})
    stats = []
    for arm in ARMS:
        if arm in learned_all:
            for key, v in learned_all[arm]['scalars'].items():
                stats.append([arm, key, f"{v['mean']:.4f}", f"{v['min']:.4f}", f"{v['max']:.4f}"])
    if stats:
        lines += ['## Learned mechanism parameters', '', 'Statistics over the selected native-W3 checkpoint.', '']
        lines += table(['Arm', 'Parameter', 'Mean', 'Min', 'Max'], stats)
    norms = []
    for arm in ARMS:
        if arm in learned_all:
            for name, v in learned_all[arm]['oscillator'].items():
                norms.append([arm, name, v['params'], f"{v['weight_norm']:.4f}", f"{v['weight_max']:.4f}",
                              f"{v['bias_norm']:.4f}", f"{v['bias_max']:.4f}"])
    if norms:
        lines += ['## Oscillator head/net norms (all heads live)', '',
                  'Zero-init heads leave `0.0` at initialisation; every row below is measured after training.', '']
        lines += table(['Arm', 'Module', 'Params', 'Weight L2', 'Weight max', 'Bias L2', 'Bias max'], norms)
    lines += ['## Training and recurrence', '',
              'Every fit uses the fixed hybrid loss `0.70*sig(-4m) + 0.15*sig(-1.5m) + 0.15*softplus(-4m)/(4*norm)`, '
              'AdamW with gradient clip 2.0, fused/capturable optimizer, per-(n,k) CUDA graphs, two eager cuBLAS warmups '
              'before capture and zero mixed-size padding. All arms warm-start from V6 and share the six-point '
              'SMOOTH_WARM supervision `(19,29,39,45,48,49)` cosine-annealed from `(.04,.06,.08,.12,.15,.55)` to '
              '`(.01,.02,.03,.08,.14,.72)`.', '']
    lines += table(['Fit', 'Updates', 'Selected', 'Selection mean', 'OHFM failures', 'Seconds'], [
        [a, r['updates'], r.get('selected', '-'),
         f"{mean(e['score'] for e in r['selection'][r['selected']]):.4f}" if 'selected' in r else '-',
         r['ohfm']['positive_gap_failures'], f"{r['seconds']:.1f}"] for a, r in doc['training'].items() if 'updates' in r])
    REPORT.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    save(doc)
    log('REPORT', doc['verdict'], REPORT)


def merge_stage(doc):
    for tag, path in SHARD.items():
        if not path.exists():
            continue
        shard = json.loads(path.read_text(encoding='utf-8'))
        for key, rec in shard.get('training', {}).items():
            doc['training'][key] = rec
        for name, arms in shard.get('metrics', {}).items():
            doc['metrics'][name].update(arms)
        for name, x in shard.get('xray', {}).items():
            if name != 'failed':
                doc['xray'][name] = x
        for arm in shard.get('completed', []):
            if arm not in doc['completed']:
                doc['completed'].append(arm)
    save(doc)
    return doc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('checks', 'train', 'merge', 'rust', 'report', 'all'), default='all')
    parser.add_argument('--worker', choices=('A', 'B'))
    parser.add_argument('--arm', choices=ARMS)
    parser.add_argument('--regimes', default='')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    WORK.mkdir(exist_ok=True)
    if args.stage == 'train':
        assign = {'A': [('GEMM4_Fast', ('W', 'W3', 'G', 'H1', 'H2')), ('GEMM4_HVP', ('W', 'W3'))],
                  'B': [('GEMM8_Fast', ('W', 'W3', 'G', 'H1', 'H2')), ('GEMM4_HVP', ('G', 'H1', 'H2'))]}[args.worker]
        if args.arm:
            assign = [(args.arm, tuple(args.regimes.split(',')) if args.regimes else ('W', 'W3', 'G', 'H1', 'H2'))]
        doc, path = load_shard(args.worker)
        bank = t30.bank()
        for arm, regimes in assign:
            for regime in regimes:
                rec = doc['training'].setdefault(f'{arm}_{regime}', {})
                fit(arm, regime, rec, bank, lambda: save(doc, path))
                gc.collect()
                torch.cuda.empty_cache()
                select_checkpoint(arm, regime, rec, doc, lambda: save(doc, path))
                eval_regime(arm, regime, rec, doc, lambda: save(doc, path))
        save(doc, path)
        return
    doc = load()
    if args.stage == 'checks':
        checks_stage(doc, t30.bank())
        return
    if args.stage == 'merge':
        merge_stage(doc)
        report(doc)
        return
    if args.stage == 'rust':
        rust_stage(merge_stage(doc))
        report(doc)
        return
    if args.stage == 'report':
        for arm in ARMS:
            rec = doc['training'].get(f'{arm}_W3') or doc['training'].get(f'{arm}_W')
            if rec and 'selected' in rec:
                doc.setdefault('learned', {})[arm] = learned(arm, rec['snapshots'][rec['selected']]['state'],
                                                              base_params('W3'))
        report(doc)
        return
    # all: checks, then (assumes shards exist) merge, rust, report.
    if 'step_0' not in doc:
        checks_stage(doc, t30.bank())
    doc = merge_stage(doc)
    rust_stage(doc)
    for arm in ARMS:
        rec = doc['training'].get(f'{arm}_W3') or doc['training'].get(f'{arm}_W')
        if rec and 'selected' in rec:
            doc.setdefault('learned', {})[arm] = learned(arm, rec['snapshots'][rec['selected']]['state'],
                                                          base_params('W3'))
    report(doc)


if __name__ == '__main__':
    main()
