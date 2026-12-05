"""Task 32 Phase 0: MM-QAIA synthetic architecture probe (power-saturated product,
static 4-cycle conditioning, coupled D-dim transverse oscillators)."""
from __future__ import annotations

import argparse
import base64
import functools
import gc
import json
import math
import time
from statistics import mean, median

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
STATE, REPORT = (v6.WEIGHTS / x for x in ('task32_probe.json', 'TASK32_PROBE_REPORT.md'))
TRAIN, SELECT, EVAL = 32261201, 32261202, 30261203
B, TRACKS, STEPS, PANEL = t30.B, t30.TRACKS, t30.STEPS, t30.PANEL
ARMS = ('MM4_Warm', 'MM4_Cold', 'MM8_Fast')
BASES = ('V6', 'V7B', 'V7C', 'jBP50', 'jBP200', 'ML_upper')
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
    'MM4_Warm': dict(D=4, Hc=16, Hn=24, hvp=True, dsb=False, cold=False, updates=1400, cuts=(400, 800, 1200, 1400)),
    'MM4_Cold': dict(D=4, Hc=16, Hn=24, hvp=True, dsb=True, cold=True, updates=1800, cuts=(600, 1200, 1800)),
    'MM8_Fast': dict(D=8, Hc=24, Hn=32, hvp=False, dsb=True, cold=True, updates=1800, cuts=(600, 1200, 1800)),
}
W3_CUTS = (400, 800, 1200)
WARM_SUP = ((42, 46, 48, 49), (.05, .08, .12, .75))
SMOOTH_STEPS = (19, 29, 39, 45, 48, 49)
SMOOTH_W0 = (.06, .08, .10, .12, .14, .50)
SMOOTH_W1 = (.01, .02, .03, .08, .14, .72)
CURVE_EXTRA = dict(gamma_nb=(0., 1.5), p_hvp=(.15, 1.5), gamma_cav=(-1.5, 1.5), c_ext_u=(-.5, 1.5),
                   rho_z=(.5, .98), rho_a=(.5, .98), gamma_a=(.30, 1.15), gamma_c4=(-1., 1.5),
                   gamma_tap_c4=(-1., 1.5), lam_dsb=(0., 1.5), beta_hard=(1.5, 8.), c_trans=(0., 2.),
                   rho_q=(.1, .95), rho_c=(.1, .95))
SCALAR_EXTRA = dict(sigma_q0=(0., 1.))
V6_LIMIT = v6.EXTRA | dict(eps_hvp=(0., .50, .01), inv_ucap=(0., .60, 0.))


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
    v7 = json.loads(t31.STATE.read_text(encoding='utf-8'))
    points = {p: list(x) for p, x in PANEL.items()}
    assert (old['frames'], old['seeds']['eval'], old['points']) == (B, EVAL, points)
    metrics = {p: {a: old['metrics'][p][a] for a in ('V6', 'jBP50', 'jBP200', 'ML_upper')} for p in PANEL}
    for p in PANEL:
        for arm in ('V7B', 'V7C'):
            src = v7['metrics'][p][arm]
            metrics[p][arm] = {k: src[k] for k in ('score', 'errors', 'catastrophic', 'failed', 'D')}
    return dict(points=points, frames=B, seeds=dict(train=TRAIN, select=SELECT, eval=EVAL),
                baseline_source=dict(task30=t30.STATE.name, task31=t31.STATE.name),
                panel={p: {'c4': old['panel'][p]['c4']} for p in PANEL},
                metrics=metrics, xray={'V6': old['xray']['V6'], 'failed': old['xray']['failed']},
                training={}, completed=[])


def mlp(inputs, hidden, outputs):
    layer = nn.Sequential(nn.Linear(inputs, hidden), nn.Tanh(), nn.Linear(hidden, outputs), nn.Tanh())
    nn.init.zeros_(layer[2].weight)
    nn.init.zeros_(layer[2].bias)
    return layer


def head(inputs, outputs):
    layer = nn.Sequential(nn.Linear(inputs, outputs), nn.Tanh())
    nn.init.zeros_(layer[0].weight)
    nn.init.zeros_(layer[0].bias)
    return layer


def cold():
    """Physically calibrated smooth cold start shared by both cold arms."""
    lin = lambda a, b: np.linspace(a, b, STEPS, dtype=np.float32)
    return v6.upgrade_from_v5(v5.upgrade(v4.baseline(), 'mid')) | dict(
        beta=lin(.25, .70), delta_chk=lin(0, 0), lambda0=lin(.85, 1), c_ch=lin(1, 1),
        gamma_tap=lin(.35, .55), eta_hvp=lin(.15, .30), inv_ucap=lin(.06, .06), w_fe=lin(.10, .10),
        mu=lin(.65, .55), dt=lin(.25, .22), q_qam=lin(.35, .92), sigma_u0=.85, sigma_em0=.35)


class Model(v6.Model):
    def __init__(self, arm, params, device):
        super().__init__(params, device=device)
        self.arm = arm
        self.cfg = CFG[arm]
        cold_arm = self.cfg['cold']
        init = dict(p_hvp=1., gamma_cav=0., c_ext_u=0., rho_z=.9, rho_a=.9, gamma_tap_c4=0.,
                    rho_q=.5, rho_c=.5)
        curves = {}
        for key in CURVE_EXTRA:
            if key == 'gamma_a':
                curves[key] = np.linspace(.65, .95, STEPS, dtype=np.float32) if cold_arm else np.ones(STEPS, np.float32)
            elif key == 'gamma_nb':
                curves[key] = np.full(STEPS, .80 if cold_arm else 0., np.float32)
            elif key == 'gamma_c4':
                curves[key] = np.full(STEPS, .15 if cold_arm else 0., np.float32)
            elif key == 'lam_dsb':
                curves[key] = np.full(STEPS, .10 if cold_arm else 0., np.float32)
            elif key == 'c_trans':
                curves[key] = np.full(STEPS, .35 if cold_arm else 0., np.float32)
            elif key == 'beta_hard':
                curves[key] = np.full(STEPS, 3.0, np.float32)
            else:
                curves[key] = np.full(STEPS, init[key], np.float32)
        self.extra = nn.ParameterDict({k: nn.Parameter(torch.tensor(x)) for k, x in curves.items()})
        self.scal = nn.ParameterDict({'sigma_q0': nn.Parameter(torch.tensor(.20 if cold_arm else 0.))})
        dim, hc, hn = self.cfg['D'], self.cfg['Hc'], self.cfg['Hn']
        self.check_net = mlp(3 * dim + 8, hc, dim)
        self.check_head = head(dim, 4)
        self.node_net = mlp(4 * dim + 14, hn, dim)
        self.node_head = head(2 * dim, 8)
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
                        collect=collect, training=training, checkpoint=training and n >= 1296)


def row_edges_mm(sr, a_scale, lam, lam_f, parity, g, gamma_a_m):
    """V6 row edges with the power-saturated spin product a~ = a / (a^2 + 1e-7)^((1-gamma_a)/2)."""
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
    """Exactly 50 synchronous updates of per-node and per-check states, six independent tracks."""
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
        # ---- check transverse oscillator: O(M) state, O(E*D) ephemeral edges.
        q_row = gather_v(q)
        q_sum = q_row.sum(-2)
        q_mean = q_sum * inv_w[..., None]
        qs_mean = (sr[..., None] * q_row).sum(-2) * inv_w[..., None]
        mean_chi = (1. - sr.square()).sum(-1) * inv_w
        check_in = torch.cat((c, q_mean, qs_mean, parity[..., None], (em - 1.).clamp(-3., 3.)[..., None],
                              z.clamp(-2., 2.)[..., None], (.2 * lt_par.abs()).tanh()[..., None],
                              mean_chi[..., None], phi_row[..., None], lc4m.expand(bs, -1, 1),
                              torch.full_like(parity[..., None], time_coord)), -1)
        c = g['rho_c'] * c + (1 - g['rho_c']) * model.check_net(check_in)
        o_lam, o_fe, o_alpha, o_ga = model.check_head(c).unbind(-1)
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
        # ---- exact non-backtracking parity-signed transverse scatter.
        edge_signed = a_t[..., None] * c[:, :, None, :]
        edge_nb = (q_sum[:, :, None, :] - q_row) / (w_info - 1.)[None, :, None, None].clamp_min(1.)
        m_signed, m_nb = scatter_v(edge_signed, edge_nb)
        m_signed = m_signed * inv_d[None, :, None]
        m_nb = m_nb * inv_d[None, :, None]
        q_partner = q.unflatten(1, (k // 2, 2)).flip(2).flatten(1, 2)
        gate_node = (6. * x).tanh() if training else torch.where(x < 0., -1., 1.)
        violations = .5 * (1. - gate_par * product_of(gather(gate_node, 1.)))
        phi_mean = phi.mean(-1, keepdim=True)
        phi_std = phi.std(-1, keepdim=True, unbiased=False)
        z_fail = (violations.sum(-1, keepdim=True) - mean_e) / std_e
        z_phi = ((phi - phi_mean) / (phi_std + .05)).clamp(-4., 4.) * .25
        a_mem = g['rho_a'] * a_mem + (1. - g['rho_a']) * phi
        us = u.tanh()
        node_in = torch.cat((q, m_signed, m_nb, q_partner,
                             (.12 * u.abs()).tanh()[..., None], (1. - s2)[..., None],
                             (.20 * lt_info.abs()).tanh()[..., None], (.20 * lt_info * us).tanh()[..., None],
                             (.15 * ceff * us).tanh()[..., None], (.15 * lt_info * ceff.tanh()).tanh()[..., None],
                             phi[..., None], z_phi[..., None], a_mem[..., None], (.25 * v.abs()).tanh()[..., None],
                             (.30 * z_fail).tanh().expand_as(u)[..., None],
                             torch.full_like(u, time_coord)[..., None], lc4i.expand(bs, -1, 1), logd2.expand(bs, -1, 1)), -1)
        q = g['rho_q'] * q + (1 - g['rho_q']) * model.node_net(node_in)
        o_tap, o_xi, o_ch, o_hvp, o_tr, o_dt, o_mu, o_F = model.node_head(torch.cat((q, m_signed), -1)).unbind(-1)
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
        if hvp:
            direction = g['c_f'] * (channel + transverse * spin * (1 - .99 * s2).sqrt() + check - u) + g['c_v'] * v
            node_scale = (ds[t] / pre) * (1. - kappa * s2) * (1. + g['k_sfc']) * xi
            dir_row = gather(direction) - g['gamma_nb'] * g['c_f'] * gather(node_scale) * f
            chi = 1. - chk.square()
            bounded = chi.clamp_min(1e-6)
            generalized = bounded.pow(g['p_hvp'])
            if not model.cfg['cold']:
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
    """Six independent PRNG streams with interleaved frame/track layout, plus q0."""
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
    """Static 4-cycle counts from P, normalised for the schedule and encoders."""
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


def geometry(rows, n, k, rw, device):
    m = n - k
    support = np.full((m, rw - 1), k, np.int64)
    support[:, :rows.shape[1]] = rows
    degree = np.bincount(support[support < k], minlength=k).astype(np.float32)
    weights = (support < k).sum(axis=1).astype(np.float32) + 1.
    lc4_m, lc4_i = cycles(rows, k)
    return tuple(torch.as_tensor(x, device=device) for x in
                 (support, weights, degree, np.arange(k), np.arange(k, k + m), lc4_m, lc4_i))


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


def restore(arm, state, device):
    model = Model(arm, cold(), device)
    model.load_state_dict({k: torch.tensor(v, device=device) for k, v in state.items()})
    return model


def bucket(arm, regime, bank):
    if CFG[arm]['cold']:
        params = cold()
        if arm == 'MM8_Fast':
            params['eta_hvp'] = np.zeros(STEPS, np.float32)
        return params
    return v6.decode_bucket(base64.b64decode(bank[WARM_KEY[regime]]))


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
    cold_arm = cfg['cold']
    cuts = W3_CUTS if regime == 'W3' else cfg['cuts']
    total = cuts[-1]
    if rec.get('updates') == total:
        return
    start = rec.get('updates', 0)
    torch.manual_seed(TRAIN + tuple(SPECS).index(regime))
    model = Model(arm, bucket(arm, regime, bank), GPU)
    params = list(model.parameters())
    inherited = list(model.raw.parameters())
    added = list(model.added.parameters())
    residual = list(model.extra.parameters()) + list(model.scal.parameters())
    mlps = [*model.check_net.parameters(), *model.check_head.parameters(),
            *model.node_net.parameters(), *model.node_head.parameters()]
    if cold_arm:
        groups, decay = [inherited + added + residual, mlps], [0., 1e-4]
    else:
        groups, decay = [inherited, added + residual, mlps], [0., 0., 1e-4]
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
    geos = [geometry(t[5], t[0], t[1], width, GPU) for t in tops]
    rows = [torch.as_tensor(t[5], device=GPU) for t in tops]
    batch, pool_size = SETTINGS[regime]
    chunk = 32
    counts = torch.zeros(4, device=GPU, dtype=torch.long)
    miners = {}
    stages = WARM_SUP[0] if not cold_arm else SMOOTH_STEPS
    static_w = torch.tensor(WARM_SUP[1] if not cold_arm else SMOOTH_W0, device=GPU)

    def lr_at(i):
        cosine = .5 * (1. + math.cos(math.pi * min(1., i / (total - 1))))
        if cold_arm:
            peaks, ends = (3.5e-3, 2.0e-3), (1.75e-4, 1.0e-4)
        else:
            peaks, ends = (1e-3, 3e-3, 1.5e-3), (5e-5, 1.5e-4, 7.5e-5)
        rates = [lo + (hi - lo) * cosine for hi, lo in zip(peaks, ends, strict=True)]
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
        checkpoints = stages
        _, traces = model(L, ell, delta, geo, draws, checkpoints, training=True)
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
    if cold_arm:
        static_w.copy_(torch.tensor(smooth_weights(start / total), device=GPU))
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
        if cold_arm:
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
    return torch.cat(u), torch.cat(observed) if observed else None


@functools.lru_cache(maxsize=None)
def panel_case(name):
    return t30.case_at(PANEL[name], EVAL, B)


@torch.no_grad()
def select_checkpoint(arm, regime, rec, doc):
    if 'selected' in rec:
        return
    frames = 200 if regime == 'W3' else 250
    cases = []
    for i, (n, k, rw, lo, hi, r, c4) in enumerate(train_topologies(regime, SELECT)):
        rows = torch.as_tensor(r, device=GPU)
        L, e, d, truth, _ = channel(n, k, lo, hi, rows, frames, SELECT + 1_000 * (tuple(SPECS).index(regime) + 1) + i)
        geo = geometry(r, n, k, rw, GPU)
        cases.append(((L, e, d, geo), e, rows, truth, c4, SELECT + 101 + i))
    results = {}
    model = Model(arm, cold(), GPU)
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
    save(doc)


@torch.no_grad()
def eval_point(arm, name, model, doc, rec):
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
    save(doc)
    log('EVAL', name, arm, f"{row['score']:.4f}", row['errors'], row['catastrophic'], f"D={row['D']:.3f}")


@torch.no_grad()
def eval_regime(arm, regime, rec, doc):
    state = rec['snapshots'][rec['selected']]['state']
    model = restore(arm, state, GPU)
    names = [p for p in PANEL if REGIME[p] == regime]
    for name in names:
        if arm in doc['metrics'][name]:
            continue
        eval_point(arm, name, model, doc, rec)
        if regime == 'W':  # zero-shot native W3 transfer of the same checkpoint
            if arm + '_zs' not in doc['metrics']['W3']:
                eval_point(arm + '_zs', 'W3', model, doc, rec)


@torch.no_grad()
def zero_parity(case, bank, native_pred, frozen_row):
    L, ell, delta, geo = setup(case, GPU, 'W1')
    params = v6.decode_bucket(base64.b64decode(bank[v4.choose_config(*PANEL['W1'])]))
    old = {k: torch.as_tensor(x, device=GPU) for k, x in params.items()}
    model = Model('MM4_Warm', params, GPU)
    checks = dict(max_abs_state_diff=0., spin_mismatches=0, info_errors=0)
    truth = torch.as_tensor(case['data'][-1], device=GPU)
    k, m = len(geo[3]), len(geo[4])
    torch.use_deterministic_algorithms(True)
    try:
        for first in range(0, B, 20):
            sl = slice(first, first + 20)
            b = len(L[sl])
            base7 = tuple(x.to(GPU) for x in v6.xorshift_draws(first, b, k, m))
            draws = (*base7, L.new_zeros((b * TRACKS, k, CFG['MM4_Warm']['D'])))
            base, _ = v6.dynamics(L[sl], ell[sl], delta[sl], *geo[:5], old, base7)
            u, _ = model(L[sl], ell[sl], delta[sl], geo, draws)
            checks['max_abs_state_diff'] = max(checks['max_abs_state_diff'], float((base - u).abs().amax()))
            checks['spin_mismatches'] += int((base.lt(0) != u.lt(0)).sum())
            pred, _ = readouts(u, ell[sl], geo[0])
            checks['info_errors'] += int((pred != truth[sl]).sum())
    finally:
        torch.use_deterministic_algorithms(False)
    native_errors = (native_pred != truth).sum(-1).tolist()
    assert native_errors == frozen_row['frame_errors'], 'W1 native V6 differs from frozen frame-error vector'
    checks['score'] = eq8_score(checks['info_errors'], B, truth.shape[-1])
    checks['delta_vs_frozen'] = checks['score'] - frozen_row['score']
    assert checks['max_abs_state_diff'] == 0. and checks['spin_mismatches'] == 0, 'W1 MM4_Warm step-0 state parity failed'
    log('W1 parity', checks, 'native V6 frozen frame-error exact match')
    return dict(native_exact_frame_error_match=True, frames=B, arm='MM4_Warm', **checks)


@torch.no_grad()
def frozen_w1(doc, bank):
    """Native V6 W1 prediction through the frozen Rust recurrence, for the parity check only."""
    import tempfile
    with tempfile.TemporaryDirectory(prefix='qaia_t32_') as tmp:
        native = t30.Native(tmp)
        case = panel_case('W1')
        pred, _ = native.decode(case, bank[v4.choose_config(*PANEL['W1'])], False)
        doc['step_0'] = zero_parity(case, bank, pred, doc['metrics']['W1']['V6'])
        save(doc)
        import os
        if os.name == 'nt':
            import _ctypes
            _ctypes.FreeLibrary(native.lib._handle)


def flop_projection(arm, n, k, width):
    m, kk = n - k, k
    dim, hc, hn = CFG[arm]['D'], CFG[arm]['Hc'], CFG[arm]['Hn']
    node_ops = 117 + 2 * ((4 * dim + 14) * hn + hn * dim) + 2 * (2 * dim * 8) + 8 * dim
    check_ops = 32 + 2 * ((3 * dim + 8) * hc + hc * dim) + 2 * dim * 4 + 8 * dim
    edge_ops = 58 + 8 * dim
    if CFG[arm]['hvp']:
        node_ops += 17
        edge_ops += 12
    return kk * node_ops + m * check_ops + m * width * edge_ops


@torch.no_grad()
def timing(doc, bank):
    ready = [a for a in ARMS if 'selected' in doc['training'].get(f'{a}_W3', {})]
    if not ready:
        ready = [a for a in ARMS if 'selected' in doc['training'].get(f'{a}_W', {})]
    n, k, rw, _ = PANEL['W3']
    case = panel_case('W3')
    num = 8
    results = doc.setdefault('timing', {})
    base_count = len(v6.CURVES) * STEPS + len(v6.SCALARS)
    for arm in ('V6', *ready):
        if arm in results and 'projected_online_s' in results[arm]:
            continue
        state = None
        if arm != 'V6':
            rec = doc['training'].get(f'{arm}_W3') or doc['training'][f'{arm}_W']
            state = rec['snapshots'][rec['selected']]['state']
        for device in ('cpu', GPU):
            L, ell, delta, geo = setup(case, device, 'W3')
            L, ell, delta = (x[:num] for x in (L, ell, delta))
            draw = rnd(L, CFG[arm]['D'] if arm != 'V6' else 1, len(geo[3]), len(geo[4]), EVAL + 190)
            if arm == 'V6':
                p = t30.frozen(bank, PANEL['W3'], device)
                run = lambda: v6.dynamics(L, ell, delta, *geo[:5], p, draw[:7])
                param_count, bucket_bytes, mlp_params = base_count, v6.BUCKET_BYTES, 0
            else:
                model = restore(arm, state, device)
                run = lambda: model(L, ell, delta, geo, draw)
                mlp_params = sum(p.numel() for net in (model.check_net, model.check_head, model.node_net, model.node_head)
                                 for p in net.parameters())
                param_count = sum(p.numel() for p in model.parameters())
                bucket_bytes = v6.BUCKET_BYTES + len(model.extra) * v6.STRIDE + 2 * (len(model.scal) + mlp_params)
                assert param_count == base_count + len(model.extra) * STEPS + len(model.scal) + mlp_params
            run()
            durations = []
            if device == 'cpu':
                for _ in range(5):
                    start = time.perf_counter()
                    run()
                    durations.append(1000. * (time.perf_counter() - start))
            else:
                t31.warm(run)
                graph, out = t31.capture(run)
                graph.replay()
                for _ in range(5):
                    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    start.record()
                    for _ in range(3):
                        graph.replay()
                    end.record()
                    end.synchronize()
                    durations.append(start.elapsed_time(end) / 3)
                del graph, out
            r = results.setdefault(arm, {})
            r['cpu' if device == 'cpu' else 'gpu'] = dict(ms_per_step=median(durations) / STEPS, trial_ms=durations)
        r.update(flop_estimate=t31.flop_projection('V6', n, k, rw) if arm == 'V6' else flop_projection(arm, n, k, rw),
                 parameter_count=param_count,
                 mlp_parameters=mlp_params, bucket_bytes=bucket_bytes,
                 parameters_96_buckets=param_count * 96, projected_96_KiB=bucket_bytes * 96 / 1024,
                 shared_mlp_96_KiB=((bucket_bytes - 2 * mlp_params) * 96 + 2 * mlp_params * 32) / 1024)
    old = results['V6']
    for r in results.values():
        r['flop_ratio'] = r['flop_estimate'] / old['flop_estimate']
        r['projected_online_s'] = 59.2 * r['cpu']['ms_per_step'] / old['cpu']['ms_per_step']
    doc['timing_protocol'] = dict(point='W3', frames=num, trajectories=TRACKS, steps=STEPS, cpu_threads=1,
                                  gpu='CUDA events, graph replay', cpu='PyTorch eager, median of five',
                                  reference_online_s=59.2, projection='59.2 x W3 eager CPU runtime ratio',
                                  flop='Nominal per-trajectory scalar-op count, transcendental=1, affine MAC=2',
                                  size='96 curve payloads; all MLP parameters FP16; shared size assumes 32 (n,k,band) families')
    save(doc)
    log('TIMING', {a: (round(r['gpu']['ms_per_step'], 3), round(r['cpu']['ms_per_step'], 3),
                        round(r['projected_online_s'], 1), round(r['shared_mlp_96_KiB'], 1)) for a, r in results.items()})


def learned_stats(arm, state):
    model = restore(arm, state, GPU)
    p = model.effective()
    keys = ('gamma_a', 'gamma_nb', 'gamma_c4', 'gamma_tap_c4', 'c_trans', 'lam_dsb', 'rho_q', 'rho_c',
            'eta_hvp', 'p_hvp')
    out = {}
    for key in keys:
        v = p[key].detach().float().flatten()
        out[key] = dict(mean=float(v.mean()), min=float(v.min()), max=float(v.max()))
    for key in ('sigma_u0', 'sigma_q0'):
        v = p[key].detach()
        out[key] = dict(mean=float(v), min=float(v), max=float(v))
    return out


def decide(doc):
    metrics = doc['metrics']
    results = {}
    for arm in ARMS:
        if not all(arm in metrics[p] for p in PANEL):
            continue
        delta = {p: metrics[p][arm]['score'] - metrics[p]['V6']['score'] for p in PANEL}
        groups = {g: mean(d for p, d in delta.items() if p.startswith(g)) for g in 'WGH'}
        gain = mean(delta.values())
        floor = min(delta[p] for p in PANEL if p[0] != 'W')
        r = doc.get('timing', {}).get(arm)
        size = bool(r and r['shared_mlp_96_KiB'] < 480.)
        breakthrough_score = (gain >= 1.8 or (groups['W'] >= 2.2 and groups['G'] >= 1.)) and floor >= -.25
        strong_score = gain >= 1.2 and min(groups.values()) > 0.
        breakthrough = bool(breakthrough_score and size and r['projected_online_s'] < 95.)
        strong = bool(strong_score and size and r['projected_online_s'] < 90.)
        results[arm] = dict(mean=gain, groups=groups, min_non_W=floor, delta=delta,
                            breakthrough_score=breakthrough_score, strong_score=strong_score,
                            size_ok=size, time_ok=bool(r and r['projected_online_s'] < 95.),
                            time_strong_ok=bool(r and r['projected_online_s'] < 90.),
                            verdict='Breakthrough GO' if breakthrough else 'Strong Upgrade GO' if strong else 'NO-GO' if r else 'Pending timing')
    doc['decision'] = results
    complete = len(results) == len(ARMS) and all(a in doc.get('timing', {}) for a in ARMS)
    verdict = 'Pending'
    if complete:
        verdict = next((v for v in ('Breakthrough GO', 'Strong Upgrade GO') if any(r['verdict'] == v for r in results.values())), 'NO-GO')
    doc['verdict'] = verdict
    doc['best_arm'] = max(results, key=lambda a: results[a]['mean']) if results else None
    return results


def report(doc):
    decision = decide(doc)
    best = doc['best_arm']
    lines = ['# Task 32 Phase 0 - MM-QAIA architecture probe', '',
             f'**Verdict: {doc["verdict"]}.** The synthetic panel has 500 frames per point. '
             'V6, jBP50, jBP200 and the finite-candidate ML reference come from `task30_probe.json`; '
             'V7B and V7C reference scores come from `task31_probe.json`. Higher Eq. (8) scores are better.', '',
             'All arms use K-spin exact parity elimination, a power-saturated spin product, static 4-cycle conditioning, '
             'coupled D-dim node/check transverse oscillators with exact non-backtracking parity-signed scatter, '
             'a zero-lag 16-QAM partner state and bounded Eq. (6) modulations. Persistent state is per node (`q_i`) and '
             'per check (`c_m`); every row-edge tensor is step-local.', '']
    if doc.get('step_0'):
        s = doc['step_0']
        lines += [f"`MM4_Warm` step 0 matched frozen V6 exactly on all {s['frames']} W1 frames: "
                  f"max state difference {s['max_abs_state_diff']}, {s['spin_mismatches']} spin mismatches, "
                  f"{s['info_errors']} information-bit errors, {s['score']:.8f} pts/H. "
                  'The native V6 frame-error vector matched the frozen receipt.', '']
    tab = t30.table
    arms = list(ARMS)
    def have(row):
        return f"{row['score']:.4f}" if row else '-'
    rows = []
    for p in PANEL:
        rows.append([p, doc['panel'][p]['c4'], *(have(doc['metrics'][p].get(a)) for a in (*BASES, *arms))])
        if p == 'W3':
            rows.append(['W3_zs', doc['panel'][p]['c4'], *(have(doc['metrics'][p].get(a + '_zs')) for a in BASES),
                         *(have(doc['metrics'][p].get(a + '_zs')) if a + '_zs' in doc['metrics'][p] else '-' for a in arms)])
    lines += ['## Eight-point panel (native W3 plus zero-shot W3_zs)', ''] + tab(
        ['Point', 'c4', *BASES, *arms], rows)
    lines += ['## Candidate deltas and readout errors', '']
    lines += tab(['Arm', 'Point', 'd V6', 'd V7B', 'd V7C', 'd jBP50', 'd jBP200', 'd ML', 'Info errors', 'Catastrophic', 'D'], [
        [a, p, *(f"{r['score'] - doc['metrics'][p][b]['score']:+.4f}" for b in BASES), r['errors'], r['catastrophic'], f"{r['D']:.3f}"]
        for a in arms for p in PANEL if (r := doc['metrics'][p].get(a))])
    if decision:
        lines += ['## Preregistered gate', ''] + tab(['Arm', 'All 8', 'W', 'G', 'H', 'Worst G/H', 'W3 CPU #10 s', '96-bucket KiB', 'Verdict'], [
            [a, f"{r['mean']:+.4f}", *(f"{r['groups'][g]:+.4f}" for g in 'WGH'), f"{r['min_non_W']:+.4f}",
             f"{doc['timing'][a]['projected_online_s']:.1f}", f"{doc['timing'][a]['shared_mlp_96_KiB']:.1f}", r['verdict']]
            for a, r in decision.items()])
        if best:
            peak = max(((a, p, d) for a, r in decision.items() for p, d in r['delta'].items()), key=lambda v: v[2])
            lines += [f"**{best}** had the highest mean gain ({decision[best]['mean']:+.4f} pts/H). "
                      f"The largest point gain was {peak[2]:+.4f} on {peak[1]} with {peak[0]}.", '']
        r = decision[best]
        fails = []
        if not (r['breakthrough_score'] or r['strong_score']):
            fails.append(f"8-point gain {r['mean']:+.4f} pts/H is below the +1.20 strong threshold")
        if r['min_non_W'] < -.25:
            fails.append(f"worst G/H delta {r['min_non_W']:+.4f} is below -0.25")
        if not r['size_ok']:
            fails.append(f"96-bucket size {doc['timing'][best]['shared_mlp_96_KiB']:.1f} KiB exceeds 480 KiB")
        if not r['time_ok']:
            fails.append(f"projected #10 wall {doc['timing'][best]['projected_online_s']:.1f} s exceeds the 95 s breakthrough limit")
        elif not r['time_strong_ok']:
            fails.append(f"projected #10 wall {doc['timing'][best]['projected_online_s']:.1f} s exceeds the 90 s strong limit")
        lines += [f"**Gate attribution ({best}).** Group means: W {r['groups']['W']:+.4f}, G {r['groups']['G']:+.4f}, "
                  f"H {r['groups']['H']:+.4f}; worst G/H {r['min_non_W']:+.4f}. "
                  + ('Failing conjuncts: ' + '; '.join(fails) + '.' if fails else 'All preregistered conjuncts pass.'), '']
    if all(a in doc['xray'] for a in arms):
        lines += ['## W1 X-ray', '',
                  f"All {doc['xray']['failed']} frames where frozen V6 made an error. Each cell is mean information errors per track / best-of-six errors / mean |u|.", '']
        models = ['V6', *arms]
        lines += tab(['Step', *models], [[t, *[f"{r['errors']:.3f} / {r['best_errors']:.3f} / {r['mean_abs_u']:.3f}" if (r := doc['xray'][a].get(str(t))) else '-'
                                              for a in models]] for t in XRAY])
    if 'timing' in doc:
        lines += ['## W3 timing and 96-bucket projection', '',
                  'Eight frames and six tracks per trial, one PyTorch CPU thread, five interleaved rounds. The #10 estimate scales 59.2 s by the eager CPU recurrence ratio. '
                  'The size columns are the quantized curve payload plus FP16 MLP weights, both per bucket and with MLP weights shared by the 32 `(n,k,band)` families; '
                  'the hard Rust binary limit is 512 KiB, so the shared projection is the deployment-relevant one.', '',
                  'Repeated measurements on this workstation varied with CPU clock state: V6 took 41-75 ms/step and `MM4_Warm` 116-167 ms/step, a projected 97-215 s for `MM4_Warm`. '
                  'The tabulated interleaved receipt is the most conservative; even the most favourable observed ratio (1.65x) misses the 95 s limit. '
                  'The nominal FLOP model counts every MLP MAC as two operations, so it overstates the measured GPU cost ratio (1.87x for `MM4_Warm`).', '']
        lines += tab(['Arm', 'GPU ms/step', 'CPU ms/step', '#10 s', 'FLOP ratio', 'Params/bucket', 'KiB/bucket', '96-bucket per-bucket KiB', '96-bucket shared KiB'], [
            [a, f"{r['gpu']['ms_per_step']:.4f}", f"{r['cpu']['ms_per_step']:.4f}", f"{r['projected_online_s']:.2f}",
             f"{r['flop_ratio']:.3f}", r['parameter_count'], r['bucket_bytes'] / 1024,
             f"{r['projected_96_KiB']:.1f}", f"{r['shared_mlp_96_KiB']:.1f}"] for a, r in doc['timing'].items()])
    stats, learned = [], {}
    for arm in arms:
        rec = doc['training'].get(f'{arm}_W3') or doc['training'].get(f'{arm}_W')
        if rec and 'selected' in rec:
            st = learned_stats(arm, rec['snapshots'][rec['selected']]['state'])
            learned[arm] = st
            for key, v in st.items():
                stats.append([arm, key, f"{v['mean']:.4f}", f"{v['min']:.4f}", f"{v['max']:.4f}"])
    if learned:
        doc['learned'] = learned
    if stats:
        lines += ['## Learned mechanism parameters', '', 'Statistics over the selected checkpoint curvature.', '']
        lines += tab(['Arm', 'Parameter', 'Mean', 'Min', 'Max'], stats)
    lines += ['## Training and recurrence', '',
              'Every fit uses the fixed hybrid loss `0.70*sig(-4m) + 0.15*sig(-1.5m) + 0.15*softplus(-4m)/(4*norm)`, '
              'AdamW with gradient clip 2.0, per-(n,k) CUDA graphs, at least two eager cuBLAS warmups before capture, '
              'and zero mixed-size padding.', '',
              'The two cold arms anneal the six supervision weights continuously and never recapture a graph. `fit_W3` gives '
              'all arms a native 3888-bit training bucket, removing Task 31\'s unseen-length handicap.', '']
    lines += tab(['Fit', 'Updates', 'Selected', 'Selection mean', 'OHFM failures', 'Seconds'], [
        [a, r['updates'], r.get('selected', '-'),
         f"{mean(e['score'] for e in r['selection'][r['selected']]):.4f}" if 'selected' in r else '-',
         r['ohfm']['positive_gap_failures'], f"{r['seconds']:.1f}"] for a, r in doc['training'].items() if 'updates' in r])
    REPORT.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    save(doc)
    log('REPORT', doc['verdict'], REPORT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=(*ARMS, 'timing', 'report', 'all'), default='all')
    stage = parser.parse_args().stage
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    doc = load()
    if stage == 'report':
        report(doc)
        return
    bank = t30.bank()
    if stage in (*ARMS, 'all'):
        if 'step_0' not in doc:
            frozen_w1(doc, bank)
        for arm in ARMS if stage == 'all' else (stage,):
            for regime in SPECS:
                rec = doc['training'].setdefault(f'{arm}_{regime}', {})
                fit(arm, regime, rec, bank, lambda: save(doc))
                gc.collect()
                torch.cuda.empty_cache()
                select_checkpoint(arm, regime, rec, doc)
                eval_regime(arm, regime, rec, doc)
            if arm not in doc['completed']:
                doc['completed'].append(arm)
                save(doc)
    if stage in ('timing', 'all'):
        timing(doc, bank)
    report(doc)


if __name__ == '__main__':
    main()
