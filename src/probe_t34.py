"""Task 34 Phase 0: V8-Apex - zero-MLP ultra-fast higher-order QAIA.

Three arms share one pure-physics recurrence with O(K)+O(M) persistent state:
`Apex_1D_Cold` (power-saturated spin product, soft check cap, learned parity
temperature, dSB, CIM-CAC amplitude control, exact NB-HVP + 16-QAM pair
tangent, heavy-tailed initialisation) and `Apex_Q1_Cold` / `Apex_Q1_Warm`
(add an exact Z2 gauge-equivariant D=1 scalar transverse spin q_i and check
scalar c_m, two scalar edge scatters, zero MLPs).
"""
from __future__ import annotations

import argparse
import base64
import copy
import functools
import gc
import json
import math
import os
import struct
import subprocess
import time
from statistics import mean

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
STATE, REPORT = (v6.WEIGHTS / x for x in ('task34_probe.json', 'TASK34_PROBE_REPORT.md'))
SHARD = {tag: v6.WEIGHTS / f'task34_probe_{tag}.json' for tag in ('A', 'B')}
WORK = ROOT / '.task34'
TRAIN, SELECT, EVAL = 34261201, 34261202, 30261203
B, TRACKS, STEPS, PANEL = t30.B, t30.TRACKS, t30.STEPS, t30.PANEL
ARMS = ('Apex_1D_Cold', 'Apex_Q1_Cold', 'Apex_Q1_Warm')
BASES = ('V6', 'MM4_Warm', 'GEMM4_Fast', 'GEMM4_HVP', 'jBP50', 'jBP200', 'ML_upper')
XRAY = (1, 10, 19, 20, 30, 40, 50)
REGIME = {**t30.REGIME, 'W3': 'W3'}
SPECS = dict(
    W=[(n, n // 2, rw, 5.9, 7.6) for n in (648, 1296) for rw in (7, 8)],
    W3=[(3888, 1944, 8, 5.9, 6.5)],
    G=[(n, n // 2, 9, 6.3, 7.3) for n in (648, 1296)],
    H1=[(1296, 864, 9, 8.6, 9.6)], H2=[(1944, 1458, 7, 10.1, 11.1)])
SETTINGS = dict(W=(16, 256), W3=(12, 192), G=(16, 256), H1=(16, 256), H2=(12, 256))
WARM_KEY = dict(W=(1296, 648, 'rw8', 'mid'), W3=(3888, 1944, 'rw8', 'low'),
                G=(1296, 648, 'rw9', 'mid'), H1=(1296, 864, 'rw9', 'low'), H2=(1944, 1458, 'rw7', 'low'))
CFG = {
    'Apex_1D_Cold': dict(kind='1D', warm=False, updates=2400, cuts=(800, 1600, 2400)),
    'Apex_Q1_Cold': dict(kind='Q1', warm=False, updates=2400, cuts=(800, 1600, 2400)),
    'Apex_Q1_Warm': dict(kind='Q1', warm=True, updates=2000, cuts=(700, 1400, 2000)),
}
W3_CUTS = (600, 1100, 1600)
SMOOTH_STEPS = (19, 29, 39, 45, 48, 49)
SMOOTH_W0 = (.06, .08, .10, .12, .14, .50)
SMOOTH_W1 = (.01, .02, .03, .08, .14, .72)
WARM_W0 = (.04, .06, .08, .12, .15, .55)
APEX_CURVES = dict(
    gamma_a=(.15, 1.15), gamma_nb=(0., 1.5), gamma_c4=(-1., 1.5), gamma_tap_c4=(-1., 1.5),
    lam_dsb=(0., 1.5), beta_hard=(1.5, 10.), p_hvp=(.15, 1.5), gamma_cav=(-1.5, 1.5),
    c_ext_u=(-.5, 1.5), log_mf=(1.4, 3.7), beta_par=(.05, 1.2), k_par_conf=(-2., 2.),
    k_chi=(-2., 2.), rho_ecac=(.3, .95), alpha_ecac=(.2, .95), k_ecac=(-1.5, 1.5),
    c_qam_hvp=(-1., 1.5), rho_q=(.1, .95), rho_c=(.1, .95))
Q1_WEIGHTS = ('w_cc', 'w_cq', 'w_cp', 'w_ce', 'w_cf', 'w_c4', 'b_c', 'w_olam', 'w_oga',
              'w_qq', 'w_qs', 'w_qn', 'w_qp', 'w_qu', 'w_ql', 'w_qf', 'c_tq', 'c_tms', 'c_tnb')
SCALARS = ('a_div', 'sigma_q0')
W_SCALE = 3.
C_SCALE = 4.
PYTRACE = []


def log(*args):
    print(*args, flush=True)


def save(doc, path=STATE):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(doc, allow_nan=False, separators=(',', ':')), encoding='utf-8')
    temp.replace(path)


def load():
    """Fresh document seeded with the frozen reference panel from task33_probe."""
    old = json.loads((v6.WEIGHTS / 'task33_probe.json').read_text(encoding='utf-8'))
    points = {p: list(x) for p, x in PANEL.items()}
    assert (old['frames'], old['seeds']['eval'], old['points']) == (B, EVAL, points)
    return dict(points=points, frames=B, seeds=dict(train=TRAIN, select=SELECT, eval=EVAL),
                baseline_source=dict(task30=t30.STATE.name, task33='task33_probe.json'),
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


def lin(a, b):
    return np.linspace(a, b, STEPS, dtype=np.float32)


def base_params(regime='W'):
    return v6.decode_bucket(base64.b64decode(t30.bank()[WARM_KEY[regime]]))


def apex_params(arm, regime):
    """V6 bucket plus neutral-or-cold Apex curves, scalars and Q1 scalar weights."""
    cfg = CFG[arm]
    p = dict(base_params(regime))
    warm = cfg['warm']
    if not warm:
        p['beta'] = lin(.18, .52) if regime == 'G' else lin(.25, .72)
        p['dt'] = lin(.24, .18) if regime == 'G' else lin(.32, .22)
        p['eta_hvp'] = lin(.15, .30)
    init = dict(gamma_a=1., gamma_nb=0., gamma_c4=0., gamma_tap_c4=0., lam_dsb=0.,
                beta_hard=3., p_hvp=1., gamma_cav=0., c_ext_u=0., log_mf=3.7,
                beta_par=.5, k_par_conf=0., k_chi=0., rho_ecac=.7, alpha_ecac=.5,
                k_ecac=0., c_qam_hvp=0., rho_q=.5, rho_c=.5)
    if not warm:
        init.update(gamma_a=lin(.92, 1.) if regime == 'G' else lin(.75, 1.),
                    gamma_nb=.50, gamma_c4=.25 if regime == 'G' else 0.,
                    lam_dsb=.05 if regime == 'G' else .08, beta_par=lin(.25, .55),
                    k_ecac=.15, c_qam_hvp=.25)
    for key in APEX_CURVES:
        value = init[key]
        p[key] = np.full(STEPS, value, np.float32) if np.isscalar(value) else np.asarray(value, np.float32)
    p['a_div'] = 0. if warm else .65
    p['sigma_q0'] = .15
    qw = dict.fromkeys(Q1_WEIGHTS, .3)
    qw.update(b_c=0., w_olam=0., w_oga=0., c_tq=0., c_tms=0., c_tnb=0.)
    if not warm:
        qw.update(w_olam=.15, w_oga=.10, c_tq=.30, c_tms=.20, c_tnb=.10)
    p.update(qw)
    return p


class Model(v6.Model):
    def __init__(self, arm, params, device):
        super().__init__(params, device=device)
        self.arm = arm
        self.cfg = CFG[arm]
        self.extra = nn.ParameterDict({k: nn.Parameter(torch.tensor(np.asarray(params[k], np.float32)))
                                       for k in APEX_CURVES})
        self.scal = nn.ParameterDict({k: nn.Parameter(torch.tensor(float(params[k]))) for k in SCALARS})
        self.qw = nn.ParameterDict({k: nn.Parameter(torch.tensor(float(params[k])))
                                    for k in (Q1_WEIGHTS if self.cfg['kind'] == 'Q1' else ())})
        self.to(device)

    def effective(self):
        return (super().effective()
                | {k: v.clamp(*APEX_CURVES[k]) for k, v in self.extra.items()}
                | {k: v.clamp(*dict(a_div=(0., 1.4), sigma_q0=(0., 2.5))[k]) for k, v in self.scal.items()})

    @torch.no_grad()
    def project(self):
        v5.Model.project(self)
        for group, specs in ((self.added, v6.EXTRA | dict(eps_hvp=(0., .50), inv_ucap=(0., .60))),
                             (self.extra, APEX_CURVES),
                             (self.scal, dict(a_div=(0., 1.4), sigma_q0=(0., 2.5)))):
            for key, value in group.items():
                value.clamp_(*specs[key][:2])
        for key, value in self.qw.items():
            value.clamp_(-C_SCALE if key.startswith('c_t') else -W_SCALE,
                         C_SCALE if key.startswith('c_t') else W_SCALE)

    def forward(self, L, ell, delta, geo, draws, collect=(), *, training=False):
        return dynamics(L, ell, delta, *geo[:7], self.effective(), draws, self,
                        collect=collect, training=training, checkpoint=training)


def row_edges_apex(sr, a_scale, lam, lam_f, parity, g, gamma_a_m):
    """V6 row edges + wide-range power-saturated product + soft-capped check force."""
    a = (a_scale[..., None] * v6.exclusive(sr)).clamp(-.99999, .99999)
    a_t = (a / (a.square() + 1e-7).pow(((1. - gamma_a_m) / 2.)[..., None])).clamp(-.99999, .99999)
    at = 2. * a_t.atanh()
    fe = 2. * a_t / (1 + parity).clamp_min(g['eps_fe'])[..., None]
    f_raw = (1 - g['w_fe']) * (lam_f[..., None] * at) + (g['w_fe'] * lam)[..., None] * fe
    mf = g['log_mf'].exp()
    f = torch.where(g['log_mf'] >= 3.69, f_raw, mf * torch.tanh(f_raw / mf))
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
    """Exactly 50 synchronous updates of the zero-MLP Apex recurrence, six tracks."""
    b, k = len(L), len(info)
    m, width = rows.shape
    bs = b * TRACKS
    q1 = model.cfg['kind'] == 'Q1'
    L, delta = (x.repeat_interleave(TRACKS, 0) for x in (L, delta))
    if ell is not None:
        l0, l1, l2, l3 = ell.repeat_interleave(TRACKS, 0).unbind(-1)
    rms = (L.square().mean(1, keepdim=True) + 1e-6).sqrt()
    li = L.index_select(1, info)
    zu, zv, ze, zh, zp, zn, zc, z_scale, zq = draws
    lp = L[:, -m:]
    pe = (-lp.abs()).sigmoid()
    mean_e = pe.sum(-1, keepdim=True)
    std_e = (1. + (pe * (1. - pe)).sum(-1, keepdim=True)).sqrt()
    gate_par = (3. * lp).tanh() if training else torch.where(lp < 0, -1., 1.)
    conf = (p['kappa0'] * li.abs()).tanh()
    low = p['pert_floor'] + (1 - p['pert_floor']) * (1 - conf.square())
    u_scale = (p['a_div'] * z_scale).exp()
    u = p['c0'] * li + p['sigma_u0'] * u_scale * rms * low * (.35 + 1.65 * (1 - conf)) * torch.where(zu < 0, -1., 1.)
    v = p['sigma_v0'] * rms * zv
    zero = torch.zeros_like(li)
    em = (p['sigma_em0'] * u_scale * ze).exp().clamp(.2, 8.)
    zeros_row = torch.zeros_like(em)
    cp = (p['kappa0'] * L.index_select(1, par).abs()).tanh()
    hp = p['sigma_hp0'] * u_scale * (p['pert_floor'] + (1 - p['pert_floor']) * (1 - cp.square())) * zp
    le = torch.zeros_like(li)
    q = p['sigma_q0'] * zq if q1 else torch.zeros_like(li)
    c = torch.zeros_like(em)
    state = (u, v, zero, zero, zero, zero, em, zero, p['sigma_h0'] * low * zh, hp, le, q, c)
    bscale, lscale, tscale, cscale = [(p[n] * delta).exp() for n in ('beta_snr', 'lam_snr', 'tap_snr', 'ch_snr')]
    flat = rows.flatten()
    inv_w = (rows < k).sum(-1).clamp_min(1).reciprocal()
    w_minus = ((rows < k).sum(-1).to(L.dtype) - 1.).clamp_min(1.)
    inv_d = degree.clamp_min(1).reciprocal()
    log_d = degree.clamp_min(1).log()
    lrow = p['lambda0'][:, None] * (p['eta_rw'][:, None] * (weights - 7.) - p['gamma_c4'][:, None] * lc4_m).exp()
    ds = (-p['gamma_deg'][:, None] * log_d).exp()
    dts = (-p['gamma_tap_deg'][:, None] * log_d + p['gamma_tap_c4'][:, None] * lc4_i).exp()
    rchk = p['delta_chk'].exp()
    lc4m = lc4_m[None, :]
    lc4i = lc4_i[None, :]
    j_pair = (torch.tanh(.25 * (l0 - l1 - l2 + l3))[:, :k // 2].repeat_interleave(2, 1)
              if ell is not None else L.new_zeros((bs, k)))

    def gather(x, fill=0.):
        return F.pad(x, (0, 1), value=fill).index_select(1, flat).reshape(bs, m, width)

    def scatter(*edges):
        stack = torch.stack(edges).reshape(len(edges), bs, m * width)
        return L.new_zeros((len(edges), bs, k + 1)).index_add_(2, flat, stack)[..., :k].unbind(0)

    def product_of(x):
        product = x[..., 0]
        for j in range(1, width):
            product = product * x[..., j]
        return product

    def step(t, u, v, avg, ef, g2, prev, em, phi_prev, ni, hp, le, q, c):
        g = {key: p[key][t] for key in curve_keys}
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
            q1v = torch.logaddexp(l0 + h0, l2 - h0) - torch.logaddexp(l1 + h0, l3 - h0)
            lt = (1 - g['q_qam']) * L + g['q_qam'] * torch.stack((q0, q1v), -1).flatten(1)
        lt_par = lt[:, -m:]
        sch = torch.tanh((g['beta_par'] * (lt_par + mou * hp)).clamp(-14, 14))
        parity = sch * product
        f_m = .5 * (1 - parity)
        phi_row = gather(phi_prev).sum(-1) * inv_w
        mean_chi = (1. - sr.square()).sum(-1) * inv_w
        arg = g['k_cac'] * (1 - em) + g['k_cac_hp'] * (em - parity)
        arg = arg + (g['k_nb_sat'] * (1 - f_m) + g['k_nb_unsat'] * f_m) * phi_row
        arg = arg + g['k_par_conf'] * (.2 * lt_par.abs()).tanh() + g['k_chi'] * (mean_chi - .5)
        if mou:
            arg = arg + g['sig_chk_log'] * f_m * zc[t]
        lam = lrow[t] * lscale * arg.clamp(-2.2, 2.2).exp()
        gamma_a_m = g['gamma_a']
        qs_row = qs_sum = None
        if q1:
            q_row = gather(q)
            qs_row = sr * q_row
            qs_sum = qs_row.sum(-1)
            qs_mean = qs_sum * inv_w
            c = g['rho_c'] * c + (1 - g['rho_c']) * torch.tanh(
                model.qw['w_cc'] * c + model.qw['w_cq'] * qs_mean + model.qw['w_cp'] * parity
                + model.qw['w_ce'] * (em - 1.).clamp(-3., 3.) + model.qw['w_cf'] * phi_row
                + model.qw['w_c4'] * lc4m + model.qw['b_c'])
            lam = lam * (model.qw['w_olam'] * c).clamp(-.6, .6).exp()
            gamma_a_m = (g['gamma_a'] * (model.qw['w_oga'] * c).clamp(-.35, .35).exp()).clamp(.15, 1.15)
        a_scale = alpha * sch
        lam_f = lam * (1 - g['omega'] * parity) / (1 + g['tau'] * parity)
        f, gam_edge, denom, a_t = row_edges_apex(sr, a_scale, lam, lam_f, parity, g, gamma_a_m)
        s_hard = (g['beta_hard'] * x_chk).clamp(-12., 12.).tanh()
        f = f + (g['lam_dsb'] * lam * sch)[..., None] * v6.exclusive(gather(s_hard, 1.))
        agg, gam, frust = scatter(f, gam_edge, f_m[..., None].expand_as(f))
        phi = frust * inv_d
        tap = g['gamma_tap'] * tscale * bscale * rchk[t] * dts[t] * gam * avg
        pre = (1 + g['c_pre_log'] * gam).clamp_min(1e-6).sqrt()
        ceff = (ds[t] * agg - tap) / pre - g['g_nl'] * agg * (g['c_nl'] * gam).tanh()
        csfc = ceff + g['k_sfc'] * (ceff - ef)
        s2 = spin.square()
        kappa = torch.where(spin * csfc >= 0, g['kappa_gate'], g['kappa_opp'])
        check = (1 - kappa * s2) * csfc
        if q1:
            le = g['rho_ecac'] * le + (1 - g['rho_ecac']) * (g['alpha_ecac'] - s2)
            check = check * (g['k_ecac'] * le).clamp(-1.5, 1.5).exp()
        lt_info = lt.index_select(1, info)
        channel = g['c_ch'] * cscale * (1 - g['rho_ch'] * s2) * lt_info
        force = channel + g['eta_tr'] * spin * (1 - .99 * s2).sqrt() + check - u
        direction = g['c_f'] * force + g['c_v'] * v
        if q1:
            dir_partner = direction.unflatten(1, (k // 2, 2)).flip(2).flatten(1, 2)
            s2_partner = s2.unflatten(1, (k // 2, 2)).flip(2).flatten(1, 2)
            direction = direction + g['c_qam_hvp'] * j_pair * (1 - s2_partner) * dir_partner
            edge_signed = a_t * c[:, :, None]
            edge_nb_odd = a_t * ((qs_sum[:, :, None] - qs_row) / w_minus[None, :, None])
            m_signed, m_nb_odd = scatter(edge_signed, edge_nb_odd)
            m_signed = m_signed * inv_d[None, :]
            m_nb_odd = m_nb_odd * inv_d[None, :]
            q_qam = j_pair * q.unflatten(1, (k // 2, 2)).flip(2).flatten(1, 2)
            q = g['rho_q'] * q + (1 - g['rho_q']) * torch.tanh(
                model.qw['w_qq'] * q + model.qw['w_qs'] * m_signed + model.qw['w_qn'] * m_nb_odd
                + model.qw['w_qp'] * q_qam + model.qw['w_qu'] * (.2 * u).tanh()
                + model.qw['w_ql'] * (.2 * lt_info).tanh() + model.qw['w_qf'] * (.2 * ceff).tanh())
            force = (force + (model.qw['c_tq'] * q).clamp(-4., 4.)
                     + (model.qw['c_tms'] * m_signed).clamp(-4., 4.)
                     + (model.qw['c_tnb'] * m_nb_odd).clamp(-4., 4.))
        node_scale = (ds[t] / pre) * (1. - kappa * s2) * (1. + g['k_sfc'])
        chi = 1. - chk.square()
        bounded = chi.clamp_min(1e-6)
        generalized = bounded.pow(g['p_hvp'])
        generalized = torch.where(g['p_hvp'] == 1., generalized + (chi - bounded), generalized)
        tangent = beta * rchk[t] * (generalized + g['eps_hvp']) * (direction / 8.).tanh() * 8.
        coeff_v6 = v6.dual_excluding(sr, gather(tangent / cap.square()))
        dir_row = gather(direction) - g['gamma_nb'] * g['c_f'] * gather(node_scale) * f
        fac_row = gather(beta * rchk[t] * (generalized + g['eps_hvp']) / cap.square())
        tan_edge = fac_row * (dir_row / 8.).tanh() * 8.
        coeff_nb = v6.dual_excluding(sr, tan_edge)
        coeff = torch.where(g['gamma_nb'] == 0., coeff_v6, coeff_nb)
        jvp, = scatter((2. * lam_f * a_scale)[..., None] / denom.clamp_min(.04) * coeff)
        cav = (ds[t] * jvp - g['gamma_hvp_echo'] * gam * chk) / pre
        force = force + g['eta_hvp'] * cav.clamp(-18., 18.)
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
        v = g['mu'] * v + g['dt'] * force / (1 + g['c_rms_log'] * g2).clamp_min(1e-6).sqrt()
        if os.environ.get('T34_PYTRACE') and t == 0:
            PYTRACE.append(dict(spin=spin.detach(), chk=chk.detach(), u=(u + v).detach(), v=v.detach(),
                                force=force.detach(), check=check.detach(), agg=agg.detach(), gam=gam.detach(),
                                pre=pre.detach(), channel=channel.detach(), node_scale=node_scale.detach()))
        return (u + v, v, g['ema'] * avg + (1 - g['ema']) * chk,
                g['rho_sfc'] * ef + (1 - g['rho_sfc']) * ceff, g2, check,
                g['rho_cac'] * em + (1 - g['rho_cac']) * parity, phi, ni, hp, le, q, c)

    curve_keys = (*v6.CURVES, *model.extra.keys())
    trace = []
    for t in range(STEPS):
        state = recompute(step, t, *state, use_reentrant=False, preserve_rng_state=False) if checkpoint else step(t, *state)
        if t in collect:
            trace.append(state[0].reshape(b, TRACKS, k))
    return state[0].reshape(b, TRACKS, k), trace


def rnd(L, nodes, m, seed):
    b = len(L)
    streams = [torch.Generator(device=L.device).manual_seed(seed * TRACKS + s) for s in range(TRACKS)]

    def draw(*shape, irwin=False):
        temporal = len(shape) == 3
        shape = (*shape, 3) if irwin else shape
        values = torch.stack([torch.rand(shape, device=L.device, generator=g) for g in streams],
                             dim=2 if temporal else 1) * 2. - 1.
        if irwin:
            a, b_, c = values.unbind(-1)
            values = (a + b_) + c
        return values.flatten(1, 2) if temporal else values.flatten(0, 1)

    z_scale = torch.stack([torch.rand((b, 1), device=L.device, generator=g) for g in streams], 1).flatten(0, 1) * 2. - 1.
    q0 = torch.stack([torch.rand((b, nodes), device=L.device, generator=g) * 2. - 1. for g in streams], 1).flatten(0, 1)
    return (draw(b, nodes), draw(b, nodes), draw(b, m, irwin=True), draw(b, nodes, irwin=True),
            draw(b, m, irwin=True), draw(38, b, nodes, irwin=True), draw(38, b, m, irwin=True), z_scale, q0)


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
    model = Model(arm, params if params is not None else apex_params(arm, 'W'), device)
    model.load_state_dict({k: torch.tensor(v, device=device) for k, v in state.items()})
    return model


def hybrid(u, truth):
    m = u * (1. - 2. * truth[:, None])
    norm = u.abs().mean(-1, keepdim=True).detach().clamp_min(1.)
    term = .70 * (-4. * m).sigmoid() + .15 * (-1.5 * m).sigmoid() + .15 * F.softplus(-4. * m) / (4. * norm)
    return term.mean(-1)


def smooth_weights(progress, warm=False):
    lo = WARM_W0 if warm else SMOOTH_W0
    f = .5 * (1. - math.cos(math.pi * min(1., max(0., progress))))
    return tuple(a + (b - a) * f for a, b in zip(lo, SMOOTH_W1))


def clip_grad_safe(parameters, max_norm=2.):
    """Graph-safe clipping that discards non-finite gradient entries first."""
    grads = [p.grad for p in parameters if p.grad is not None]
    for g in grads:
        torch.nan_to_num_(g, nan=0., posinf=0., neginf=0.)
    total = torch.zeros((), dtype=torch.float32, device=grads[0].device)
    for g in grads:
        total = total + (g * g).sum()
    scale = torch.clamp(max_norm / (torch.sqrt(total) + 1e-12), max=1.)
    for g in grads:
        g.mul_(scale)


def fit(arm, regime, rec, bank, persist, init_state=None):
    started = time.perf_counter()
    cfg = CFG[arm]
    cuts = W3_CUTS if regime == 'W3' else cfg['cuts']
    if os.environ.get('T34_TIMEBOX') and regime in ('G', 'H1', 'H2') and not rec.get('updates'):
        cuts = (600, 1100, 1600)
    if os.environ.get('T34_CUT') and regime in ('G', 'H1', 'H2') and not rec.get('updates'):
        n = int(os.environ['T34_CUT'])
        cuts = (n // 2, (7 * n) // 10, n)
    if os.environ.get('T34_WARM_CUT') and arm == 'Apex_Q1_Warm' and regime == 'W' and not rec.get('updates'):
        n = int(os.environ['T34_WARM_CUT'])
        cuts = (n // 2, (7 * n) // 10, n)
    total = cuts[-1]
    if rec.get('updates') == total or ('selected' in rec and regime == 'W3'):
        return
    start = rec.get('updates', 0)
    torch.manual_seed(TRAIN + tuple(SPECS).index(regime))
    model = Model(arm, apex_params(arm, regime), GPU)
    if init_state is not None:
        model.load_state_dict({k: torch.tensor(v, device=GPU) for k, v in init_state.items()})
    params = list(model.parameters())
    noise = ('sigma_u0', 'sigma_v0', 'sigma_em0', 'sigma_h0', 'sigma_hp0')
    inherited = [p for key, p in model.raw.items() if key not in noise]
    added = list(model.added.parameters()) + list(model.extra.parameters()) + list(model.scal.parameters()) \
        + list(model.qw.parameters())
    groups = [inherited, [p for key, p in model.raw.items() if key in noise] + added]
    lr = [torch.zeros((), device=GPU) for _ in groups]
    opt = torch.optim.AdamW([dict(params=g, lr=x, weight_decay=0.) for g, x in zip(groups, lr, strict=True)],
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
    static_w = torch.tensor(smooth_weights(start / total, cfg['warm']), device=GPU)

    def lr_at(i):
        cosine = .5 * (1. + math.cos(math.pi * min(1., i / (total - 1))))
        if cfg['warm']:
            peaks, tails = (2.0e-3, 3.5e-3), (1.0e-4, 1.75e-4)
        else:
            peaks, tails = (3.5e-3, 3.5e-3), (1.5e-4, 1.5e-4)
        rates = [tail + (peak - tail) * cosine for peak, tail in zip(peaks, tails, strict=True)]
        rates[0] *= min(1., i / 40.)
        return tuple(rates)

    @torch.no_grad()
    def replenish(step):
        slot = (step // 4) % len(tops)
        n, k, _, lo, hi, _, _ = tops[slot]
        geo = geos[slot]
        seed = TRAIN + (tuple(SPECS).index(regime) + 1) * 1_000_000 + step * 31
        L, ell, delta, truth, words = channel(n, k, lo, hi, rows[slot], pool_size, seed)
        key = (n, k)
        draw = rnd(L, len(geo[3]), len(geo[4]), seed + 3)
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
        _, traces = model(L, ell, delta, geo, draws, SMOOTH_STEPS, training=True)
        nodes = int(geo[3].numel())
        winner = 0.
        for wt, u in zip(weights, traces, strict=True):
            ber = hybrid(u, truth[:, :nodes])
            best = .018 * (math.log(TRACKS) - torch.logsumexp(-ber / .018, dim=1))
            winner = winner + wt * (best * valid).sum() / valid.sum().clamp_min(1.)
        loss = (1e-4 + winner).log()
        loss.backward()
        clip_grad_safe(model.parameters(), 2.)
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
    rec.update(batch=batch, pool_frames=pool_size, refresh=4, graph_adam=True, graph_mining=True,
               training_c4=[t[-1] for t in tops])
    last_saved = started
    for i in range(start + 1, total):
        if i % 4 == 0:
            data, geo, draws, shape = replenish(i)
            store(shape, data, geo, draws)
            current = shape
        static_w.copy_(torch.tensor(smooth_weights(i / total, cfg['warm']), device=GPU))
        for v, rate in zip(lr, lr_at(i), strict=True):
            v.fill_(rate)
        graph, loss = graph_for(current)
        graph.replay()
        count = i + 1
        if i % 50 == 0:
            log('STEP', arm, regime, count, f'loss={float(loss):.6f}')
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
    u, observed = [], []
    buffers = tuple(x.new_zeros((chunk, *x.shape[1:])) for x in (L, ell, delta))
    static_draws = rnd(buffers[0], len(geo[3]), len(geo[4]), seed)
    t31.warm(lambda: model(*buffers, geo, static_draws, collect))
    graph, (terminal, trace) = t31.capture(lambda: model(*buffers, geo, static_draws, collect))
    for start in range(0, len(L), chunk):
        stop = min(start + chunk, len(L))
        valid = stop - start
        for target, source in zip(buffers, (L, ell, delta), strict=True):
            target[:valid].copy_(source[start:stop])
        draw = rnd(buffers[0], len(geo[3]), len(geo[4]), seed + start)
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
    model = Model(arm, apex_params(arm, regime), GPU)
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
    model = restore(arm, state, GPU, apex_params(arm, regime))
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
    model = Model('Apex_Q1_Warm', apex_params('Apex_Q1_Warm', 'W') | {k: params[k] for k in params}, GPU)
    checks = dict(max_abs_state_diff=0., spin_mismatches=0, info_errors=0)
    truth = torch.as_tensor(case['data'][-1], device=GPU)
    k, m = len(geo[3]), len(geo[4])
    torch.use_deterministic_algorithms(True)
    try:
        for first in range(0, B, 20):
            sl = slice(first, first + 20)
            b = len(L[sl])
            base7 = tuple(x.to(GPU) for x in v6.xorshift_draws(first, b, k, m))
            draws = (*base7, torch.ones((b * TRACKS, 1), device=GPU), torch.zeros((b * TRACKS, k), device=GPU))
            base, _ = v6.dynamics(L[sl], ell[sl], delta[sl], *geo[:5], old, base7)
            u, _ = model(L[sl], ell[sl], delta[sl], geo, draws)
            checks['max_abs_state_diff'] = max(checks['max_abs_state_diff'], float((base - u).abs().amax()))
            checks['spin_mismatches'] += int((base.lt(0) != u.lt(0)).sum())
            pred, _ = readouts(u, ell[sl], geo[0])
            checks['info_errors'] += int((pred != truth[sl]).sum())
    finally:
        torch.use_deterministic_algorithms(False)
    frozen = json.loads((v6.WEIGHTS / 'task33_probe.json').read_text(encoding='utf-8'))['metrics']['W1']['V6']
    checks['score'] = eq8_score(checks['info_errors'], B, truth.shape[-1])
    checks['expected_errors'] = frozen['errors']
    checks['expected_score'] = frozen['score']
    checks['frame_error_match'] = checks['info_errors'] == frozen['errors']
    assert checks['max_abs_state_diff'] == 0. and checks['spin_mismatches'] == 0, 'W1 Apex_Q1_Warm step-0 parity failed'
    assert checks['info_errors'] == frozen['errors'], 'W1 Apex error count differs from frozen V6'
    log('W1 parity', checks)
    return dict(arm='Apex_Q1_Warm', frames=B, steps=STEPS, **checks)


@torch.no_grad()
def gauge_arm(arm, seed=3401, frames=8):
    """Exact Z2 codeword-gauge equivariance in float64 with non-zero random curves."""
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
    model = Model(arm, apex_params(arm, 'W'), GPU)
    torch.manual_seed(seed + 7)
    with torch.no_grad():
        for value in model.qw.values():
            value.add_(torch.randn_like(value) * .05)
        for value in model.extra.values():
            value.add_(torch.randn_like(value) * .05)
        model.project()
    draws = rnd(L, k, m, EVAL + 313)
    si = sigma.repeat_interleave(TRACKS, 0)
    sp = s_par.repeat_interleave(TRACKS, 0)
    flipped = (draws[0] * si, draws[1] * si, draws[2], draws[3] * si, draws[4] * sp,
               draws[5] * si[None], draws[6], draws[7], draws[8] * si)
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
                heads_randomized=True, threshold=1e-9, passed=bool(diff < 1e-9))


@torch.no_grad()
def checks_stage(doc, bank):
    doc['step_0'] = zero_parity(bank)
    doc['gauge'] = {arm: gauge_arm(arm) for arm in ('Apex_Q1_Cold',)}
    assert all(x['passed'] for x in doc['gauge'].values()), 'Z2 gauge equivariance failed'
    save(doc)


def model_size(arm):
    kind = CFG[arm]['kind']
    weights = len(Q1_WEIGHTS) if kind == 'Q1' else 0
    bucket = v6.BUCKET_BYTES + len(APEX_CURVES) * v6.STRIDE + 2 * (len(SCALARS) + weights)
    return dict(parameters=int(sum(len(np.asarray(base_params('W')[k]).reshape(-1)) for k in (*v6.CURVES, *v6.SCALARS)))
                + len(APEX_CURVES) * STEPS + len(SCALARS) + weights,
                bucket_bytes=bucket,
                projected_96_KiB=bucket * 96 / 1024,
                shared_96_KiB=((bucket - 2 * weights) * 96 + 2 * weights * 32) / 1024)


def learned(arm, state, params=None):
    model = restore(arm, state, GPU, params)
    p = model.effective()
    keys = ('gamma_a', 'gamma_nb', 'gamma_c4', 'gamma_tap_c4', 'lam_dsb', 'beta_hard', 'p_hvp',
            'c_qam_hvp', 'log_mf', 'beta_par', 'k_par_conf', 'k_chi', 'rho_ecac', 'alpha_ecac', 'k_ecac')
    out = {}
    for key in keys:
        v = p[key].detach().float().flatten()
        out[key] = dict(mean=float(v.mean()), min=float(v.min()), max=float(v.max()))
    for key in SCALARS:
        v = p[key].detach()
        out[key] = dict(mean=float(v), min=float(v), max=float(v))
    qw = {k: float(v.detach()) for k, v in model.qw.items()} if CFG[arm]['kind'] == 'Q1' else {}
    return dict(scalars=out, weights=qw)


def timing(doc):
    WORK.mkdir(exist_ok=True)
    doc.setdefault('timing', {})['V6'] = dict(parameters=len(v6.CURVES) * STEPS + len(v6.SCALARS),
                                              bucket_bytes=v6.BUCKET_BYTES,
                                              projected_96_KiB=v6.BUCKET_BYTES * 96 / 1024,
                                              shared_96_KiB=v6.BUCKET_BYTES * 96 / 1024)
    doc['timing']['V6_AVX2'] = dict(doc['timing']['V6'])
    candidates = [a for a in ('Apex_1D_Cold', 'Apex_Q1_Warm', 'Apex_Q1_Cold')
                  if f'{a}_W3' in doc['training'] and 'selected' in doc['training'][f'{a}_W3']]
    if not candidates:
        raise RuntimeError('no trained W3 checkpoints for the Rust benchmark')
    arms = ['Apex_1D_Cold']
    q1 = next((a for a in ('Apex_Q1_Warm', 'Apex_Q1_Cold') if a in candidates), None)
    if q1:
        arms.append(q1)
    for arm in arms:
        rec = doc['training'][f'{arm}_W3']
        state = rec['snapshots'][rec['selected']]['state']
        model = restore(arm, state, GPU, apex_params(arm, 'W3'))
        export_params(arm, model, WORK / f'{arm}.txt')
        stats = model_size(arm)
        stats['parameters'] = sum(p.numel() for p in model.parameters())
        doc['timing'][arm] = stats
        del model
        torch.cuda.empty_cache()
    v6model = Model('Apex_Q1_Warm', apex_params('Apex_Q1_Warm', 'W3'), GPU)
    export_params('Apex_Q1_Warm', v6model, WORK / 'V6_AVX2.txt')
    del v6model
    torch.cuda.empty_cache()
    case = panel_case('W3')
    L, ell, delta, geo = setup(case, GPU, 'W3')
    n, k = 3888, 1944
    m = n - k
    rows = geo[0].cpu().numpy()
    with (WORK / 'w3_input.bin').open('wb') as f:
        f.write(struct.pack('<4sIIIII', b'T34I', n, k, m, len(L), rows.shape[1]))
        np.asarray(rows, '<i8').tofile(f)
        L.cpu().numpy().astype('<f4').tofile(f)
        ell.cpu().numpy().astype('<f4').tofile(f)
        delta.cpu().numpy().astype('<f4').tofile(f)
        geo[5].cpu().numpy().astype('<f4').tofile(f)
        geo[6].cpu().numpy().astype('<f4').tofile(f)
    acc_arm = q1 or arms[0]
    acc_case = t30.case_at((648, 324, 8, 6.8), EVAL + 21, 8)
    AL, Aell, Adelta, Ageo = setup(acc_case, GPU, 'acc')
    model = restore(acc_arm, doc['training'][f'{acc_arm}_W3']['snapshots'][doc['training'][f'{acc_arm}_W3']['selected']]['state'],
                    GPU, apex_params(acc_arm, 'W3'))
    draws = rnd(AL, 324, 324, EVAL + 999)
    _, trace = model(AL, Aell, Adelta, Ageo, draws, collect=(0,))
    u = trace[0]
    arows = Ageo[0].cpu().numpy()
    with (WORK / 'acc_input.bin').open('wb') as f:
        f.write(struct.pack('<4sIIIII', b'T34A', 648, 324, 324, 8, arows.shape[1]))
        np.asarray(arows, '<i8').tofile(f)
        AL.cpu().numpy().astype('<f4').tofile(f)
        Aell.cpu().numpy().astype('<f4').tofile(f)
        Adelta.cpu().numpy().astype('<f4').tofile(f)
        Ageo[5].cpu().numpy().astype('<f4').tofile(f)
        Ageo[6].cpu().numpy().astype('<f4').tofile(f)
        for x in draws:
            x.detach().cpu().numpy().astype('<f4').tofile(f)
        u.detach().cpu().numpy().astype('<f4').tofile(f)
    doc['accuracy_arm'] = acc_arm
    save(doc)
    log('TIMING', 'exported', arms)
    return arms


def export_params(arm, model, path):
    p = model.effective()
    kind = CFG[arm]['kind']
    scalars = [*v5.SCALARS, *SCALARS]
    weights = list(Q1_WEIGHTS) if kind == 'Q1' else []
    lines = [f'T34P {kind} {len(APEX_CURVES)} {len(scalars)} {len(weights)}']
    for key in (*v6.CURVES, *APEX_CURVES):
        values = ' '.join(f'{float(x):.9g}' for x in p[key].detach().cpu().float())
        lines.append(f'CURVE {key} {values}')
    for key in scalars:
        lines.append(f'SCALAR {key} {float(p[key].detach().cpu()):.9g}')
    for key in weights:
        lines.append(f'WEIGHT {key} {float(model.qw[key].detach().cpu()):.9g}')
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def rust_stage(doc):
    arms = timing(doc)
    exe = WORK / 'bench_t34.exe'
    source = ROOT / 'src/bench_t34_rust.rs'
    cmd = ['rustc', '--edition=2024', '-O', '-Adead_code', '-Alinker_messages', str(source), '-o', str(exe)]
    log('RUSTC', ' '.join(cmd))
    subprocess.run(cmd, check=True, cwd=ROOT)
    out = WORK / 'rust_timing.json'
    subprocess.run([str(exe), str(WORK), str(out)], check=True, cwd=ROOT)
    doc['rust'] = json.loads(out.read_text(encoding='utf-8'))
    doc['timing_protocol'] = dict(
        point='W3', n=3888, k=1944, rw=8, frames=500, trajectories=TRACKS, steps=STEPS,
        rust='rustc --edition=2024 -O, single thread, runtime AVX2/FMA dispatch, '
             '8-wide AVX2 tanh/exp/ln/atanh',
        reference_online_s=59.2, projection='59.2 x (rust_1T_arm / rust_1T_V6)',
        accuracy='8 frames, one synchronous step, max |Rust u - PyTorch u| < 1e-3')
    save(doc)
    return doc


def decide(doc):
    metrics = doc['metrics']
    results = {}
    rust = doc.get('rust', {})
    rust_arms = rust.get('arms', rust)
    for arm in ARMS:
        if not all(arm in metrics[p] for p in PANEL):
            continue
        delta = {p: metrics[p][arm]['score'] - metrics[p]['V6']['score'] for p in PANEL}
        groups = {g: mean(d for p, d in delta.items() if p.startswith(g)) for g in 'WGH'}
        gain = mean(delta.values())
        floor = min(delta[p] for p in PANEL if p[0] != 'W')
        r = doc.get('timing', {}).get(arm)
        size = bool(r and r['shared_96_KiB'] < 450.)
        timing_row = rust_arms.get(arm) or rust_arms.get(arm.replace('_Cold', '').replace('_Warm', ''), {})
        projected = timing_row.get('projected_online_s')
        breakthrough_score = (gain >= 1.7 or (groups['W'] >= 2.1 and groups['G'] >= .8)) and floor >= -.15
        strong_score = gain >= 1.35 and min(groups.values()) > 0. and floor >= -.05
        breakthrough = bool(breakthrough_score and size and projected is not None and projected < 85.)
        strong = bool(strong_score and size and projected is not None and projected < 80.)
        results[arm] = dict(mean=gain, groups=groups, min_non_W=floor, delta=delta,
                            breakthrough_score=breakthrough_score, strong_score=strong_score,
                            size_ok=size, projected_online_s=projected,
                            verdict='Breakthrough GO' if breakthrough else 'Strong Upgrade GO' if strong else 'NO-GO' if projected is not None else 'Pending timing')
    doc['decision'] = results
    complete = bool(results) and all(
        a in rust_arms or a.replace('_Cold', '').replace('_Warm', '') in rust_arms for a in results)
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
                                                          apex_params(arm, 'W3'))
    lines = ['# Task 34 Phase 0 - V8-Apex: zero-MLP ultra-fast higher-order QAIA', '',
             f'**Verdict: {doc["verdict"]}.** The synthetic panel has 500 frames per point and eight points. '
             'V6, jBP50, jBP200 and the finite-candidate ML reference are frozen from `task30_probe.json`; '
             'MM4_Warm from `task32_probe.json`; GEMM4_Fast/GEMM4_HVP from `task33_probe.json`. '
             'Higher Eq. (8) scores are better.', '',
             'Every arm is six independent trajectories of 50 synchronous single-write steps with O(K) node state, '
             'O(M) check state, zero persistent edge state and zero MLPs. `Apex_Q1` adds one gauge-odd node scalar '
             '`q_i` and one gauge-even check scalar `c_m` driven by per-step scalar curves and two scalar edge scatters. '
             'Time-box disclosure: the resumed 90-minute window completed `W3` at 1100 updates, `G/H1/H2` at 1000 updates, '
             'and `Apex_Q1_Warm` on `W` only (600 updates, no `G/H`); `W` fits used the full 2400 updates.', '']
    if doc.get('step_0'):
        s = doc['step_0']
        lines += [f"`Apex_Q1_Warm` matched frozen V6 exactly on all {s['frames']} W1 frames over all {s['steps']} steps: "
                  f"max state difference {s['max_abs_state_diff']}, {s['spin_mismatches']} spin mismatches, "
                  f"{s['info_errors']} information-bit errors, {s['score']:.8f} pts/H "
                  f"(frozen V6: {s['expected_errors']} errors, {s['expected_score']:.8f} pts/H).", '']
    if doc.get('gauge'):
        lines += ['## Exact Z2 codeword-gauge equivariance', '',
                  'Random non-zero curves and Q1 weights, random valid codeword, 8 frames and all 50 steps.', '']
        lines += table(['Arm', 'max |u_flipped - sigma_info * u| fp64', 'Threshold', 'Pass'], [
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
    lines += ['', '## Candidate deltas and readout errors', '']
    lines += table(['Arm', 'Point', 'd V6', 'd MM4_Warm', 'd GEMM4_Fast', 'd GEMM4_HVP', 'd jBP50', 'd ML', 'Info errors', 'Catastrophic', 'D'], [
        [a, p, *(f"{r['score'] - doc['metrics'][p][b]['score']:+.4f}" for b in ('V6', 'MM4_Warm', 'GEMM4_Fast', 'GEMM4_HVP', 'jBP50', 'ML_upper')),
         r['errors'], r['catastrophic'], f"{r['D']:.3f}"]
        for a in ARMS for p in PANEL if (r := doc['metrics'][p].get(a))])
    if decision:
        lines += ['## Preregistered gate', '']
        lines += table(['Arm', 'All 8', 'W', 'G', 'H', 'Worst G/H', 'Rust 1T #10 s', '96-bucket KiB', 'Verdict'], [
            [a, f"{r['mean']:+.4f}", *(f"{r['groups'][g]:+.4f}" for g in 'WGH'), f"{r['min_non_W']:+.4f}",
             '-' if r['projected_online_s'] is None else f"{r['projected_online_s']:.1f}",
             f"{doc['timing'][a]['shared_96_KiB']:.1f}" if a in doc.get('timing', {}) else '-', r['verdict']]
            for a, r in decision.items()])
        if best:
            peak = max(((a, p, d) for a, r in decision.items() for p, d in r['delta'].items()), key=lambda v: v[2])
            lines += [f"**{best}** had the highest mean gain ({decision[best]['mean']:+.4f} pts/H). "
                      f"The largest point gain was {peak[2]:+.4f} on {peak[1]} with {peak[0]}.", '']
            r = decision[best]
            fails = []
            if not (r['breakthrough_score'] or r['strong_score']):
                fails.append(f"8-point gain {r['mean']:+.4f} pts/H is below the +1.35 strong threshold")
            if r['min_non_W'] < -.15:
                fails.append(f"worst G/H delta {r['min_non_W']:+.4f} is below -0.15")
            if not r['size_ok']:
                fails.append(f"96-bucket size exceeds 450 KiB")
            if r['projected_online_s'] is None:
                fails.append('Rust timing missing')
            elif not (r['projected_online_s'] < 85.):
                fails.append(f"projected #10 wall {r['projected_online_s']:.1f} s exceeds the 85 s breakthrough limit")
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
                  f"8-wide AVX2 `tanh`/`exp`/`ln`/`atanh` (unit errors <= 2.93e-7). Median of three B=64 runs scaled by 500/64, "
                  f"plus one full B=500 run per measured arm. `projected_online_s = 59.2 * (rust_1T_arm / rust_1T_V6)`.", '']
        lines += table(['Arm', 'B=64 ms', 'B=64 x500/64 s', 'Full B=500 s', 'Median ms/step', 'Rust 1T #10 s', 'Params/bucket', 'KiB/bucket', '96 shared KiB'], [
            [a, f"{v['b64_ms']:.1f}", f"{v['scaled_500_s']:.2f}", ('-' if v.get('full_500_s') is None else f"{v['full_500_s']:.2f}"),
             f"{v['ms_per_step']:.3f}", f"{v['projected_online_s']:.2f}",
             doc['timing'][key]['parameters'] if (key := (a if a in doc['timing'] else a + '_Cold' if a + '_Cold' in doc['timing'] else a + '_Warm')) in doc['timing'] else '-',
             f"{doc['timing'][key]['bucket_bytes']/1024:.3f}" if key in doc['timing'] else '-',
             f"{doc['timing'][key]['shared_96_KiB']:.1f}" if key in doc['timing'] else '-']
            for a, v in rust.get('arms', {}).items()])
        if 'unit_errors' in rust:
            u = rust['unit_errors']
            lines += ['', f"AVX2 kernel unit errors: tanh **{u['tanh']:.3e}**, exp **{u['exp']:.3e}**, "
                      f"ln **{u['ln']:.3e}**, atanh **{u['atanh']:.3e}** (tanh/exp/atanh < 2.4e-7; ln 2.92e-7)."]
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
    wrows = []
    for arm in ARMS:
        for key, value in learned_all.get(arm, {}).get('weights', {}).items():
            wrows.append([arm, key, f"{value:.4f}"])
    if wrows:
        lines += ['## Q1 scalar curve weights', '']
        lines += table(['Arm', 'Weight', 'Value'], wrows)
    lines += ['## Training and recurrence', '',
              'Every fit uses the fixed hybrid loss `0.70*sig(-4m) + 0.15*sig(-1.5m) + 0.15*softplus(-4m)/(4*norm)`, '
              'AdamW with gradient clip 2.0, fused/capturable optimizer, per-(n,k) CUDA graphs, two eager cuBLAS warmups '
              'before capture, `checkpoint = training` and zero mixed-size padding. Cold arms use the six-point '
              'supervision `(19,29,39,45,48,49)` cosine-annealed from `(.06,.08,.10,.12,.14,.50)` to '
              '`(.01,.02,.03,.08,.14,.72)`; the warm arm starts from `(.04,.06,.08,.12,.15,.55)`.', '']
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
        assign = {'A': [('Apex_1D_Cold', ('W', 'W3', 'G', 'H1', 'H2')), ('Apex_Q1_Warm', ('W', 'W3'))],
                  'B': [('Apex_Q1_Cold', ('W', 'W3', 'G', 'H1', 'H2')), ('Apex_Q1_Warm', ('G', 'H1', 'H2'))]}[args.worker]
        if args.arm:
            assign = [(args.arm, tuple(args.regimes.split(',')) if args.regimes else ('W', 'W3', 'G', 'H1', 'H2'))]
        doc, path = load_shard(args.worker)
        bank = t30.bank()
        for arm, regimes in assign:
            for regime in regimes:
                rec = doc['training'].setdefault(f'{arm}_{regime}', {})
                transfer = None
                if regime == 'W3' and not CFG[arm]['warm']:
                    prev = doc['training'][f'{arm}_W']
                    transfer = prev['snapshots'][prev['selected']]['state']
                fit(arm, regime, rec, bank, lambda: save(doc, path), transfer)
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
                                                              apex_params(arm, 'W3'))
        report(doc)
        return
    if 'step_0' not in doc:
        checks_stage(doc, t30.bank())
    doc = merge_stage(doc)
    rust_stage(doc)
    for arm in ARMS:
        rec = doc['training'].get(f'{arm}_W3') or doc['training'].get(f'{arm}_W')
        if rec and 'selected' in rec:
            doc.setdefault('learned', {})[arm] = learned(arm, rec['snapshots'][rec['selected']]['state'],
                                                          apex_params(arm, 'W3'))
    report(doc)


if __name__ == '__main__':
    main()
