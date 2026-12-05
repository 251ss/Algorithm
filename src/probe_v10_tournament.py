"""Task 37A: three-arm pure-QAIA breakthrough tournament.

Lean, synthetic-only probe.  Every arm uses six independent trajectories, exactly
50 synchronous single-write steps, O(K)/O(N) node state, O(M) check state, no
persistent per-edge state, zero BP/Min-Sum and a single-pass systematic readout.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint as recompute

import qaia_v4 as v4
import qaia_v6 as v6
import synth_data as sd
import probe_t31 as t31
from probe_t28 import low_cycle
from probe_t35 import clip_grad_safe, cycles, dual_excluding_with_full
from qaia_v6 import dual_excluding

STEPS, TRACKS, BATCH, POOL = 50, 6, 12, 192
CKPT_CUTS = tuple(range(0, 36, 2)) + (36, 38, 40, 42, 44, 46, 48, 49, 50)
SUP_STEPS = (35, 41, 45, 48, 49)
W0 = (0.08, 0.12, 0.16, 0.22, 0.42)
W1 = (0.02, 0.05, 0.10, 0.18, 0.65)
TAU_S = 0.008
CASES = (
    ('#1', 648, 324, 7, 6.0, 99000, 15.43),
    ('#4', 1296, 648, 7, 6.0, 99003, 17.90),
    ('#7', 1944, 972, 7, 6.0, 99006, 19.48),
    ('#10', 3888, 1944, 7, 6.0, 99009, 22.68),
    ('S2', 648, 324, 9, 6.8, 99202, 17.09),
    ('S7', 3888, 1944, 8, 6.5, 99210, 27.47),
)
TRAIN_TOPOLOGIES = ((648, 7), (1296, 7), (1944, 7), (3888, 7), (1296, 9), (3888, 8))
ARMS = ('FastSymp_PredDSB', 'MultiSpin_D4_QAIA', 'NSym_DualQAIA')
_lin = lambda a, b: np.linspace(a, b, STEPS, dtype=np.float32)
_B = v4.baseline()
_ones = lambda v: np.full(STEPS, v, np.float32)


# ------------------------------------------------------------------ parameters
CURVES = {
    'beta': (0.02, 2.0, _B['beta']), 'dt': (0.02, 1.2, _B['dt']),
    'mu': (0.0, 0.995, _B['mu']), 'c_ch': (0.0, 4.0, _B['c_ch']),
    'lambda0': (0.0, 6.0, _B['lambda0']), 'delta_chk': (-2.0, 2.0, _B['delta_chk']),
    'alpha_loggap': (0.5, 0.9999, _B['alpha_loggap']), 'eta_rw': (-3.0, 3.0, _B['eta_rw']),
    'gamma_deg': (-3.0, 3.0, _B['gamma_deg']), 'gamma_tap': (-4.0, 8.0, _B['gamma_tap']),
    'gamma_tap_deg': (-3.0, 3.0, _B['gamma_tap_deg']), 'c_pre_log': (1e-4, 1.0, _B['c_pre_log']),
    'ema': (0.0, 0.99, _B['ema']), 'q_qam': (0.0, 1.0, _B['q_qam']),
    'c_ext_qam': (0.0, 3.0, _B['c_ext_qam']), 'k_sfc': (-1.5, 2.5, _B['k_sfc']),
    'rho_sfc': (0.0, 0.99, _B['rho_sfc']), 'c_rms_log': (1e-4, 1.0, _B['c_rms_log']),
    'rho_rms': (0.0, 0.99, _B['rho_rms']), 'omega': (-1.5, 1.5, _B['omega']),
    'tau': (1e-4, 0.95, _B['tau']), 'eta_tr': (-3.0, 3.0, _B['eta_tr']),
    'kappa_gate': (1e-4, 0.5, _B['kappa_gate']), 'kappa_opp': (1e-4, 0.5, _B['kappa_opp']),
    'rho_ch': (1e-4, 0.5, _B['rho_ch']), 'rho_cac': (0.0, 0.99, _B['rho_cac']),
    'k_cac': (-1.5, 2.0, _B['k_cac']), 'k_cac_hp': (-1.5, 1.5, _B['k_cac_hp']),
    'sig_base_log': (1e-5, 0.5, _B['sig_base_log']), 'sig_frust_log': (1e-5, 0.5, _B['sig_frust_log']),
    'sig_unc_log': (1e-5, 0.5, _B['sig_unc_log']), 'sig_chk_log': (1e-5, 0.5, _B['sig_chk_log']),
    'beta_par': (0.05, 1.2, _lin(0.25, 0.55)), 'k_par_lin': (-2.0, 2.0, _ones(0.25)),
    'k_par_conf': (-2.0, 2.0, _ones(0.0)), 'k_chi': (-2.0, 2.0, _ones(0.0)),
    'k_iso': (-2.0, 2.0, _ones(0.0)), 'k_nb_sat': (-3.0, 3.0, _ones(0.0)),
    'k_nb_unsat': (-3.0, 3.0, _ones(0.0)), 'gamma_cav': (-1.5, 1.5, _ones(0.0)),
    'gamma_nb': (0.0, 1.5, _ones(0.5)), 'gamma_c4': (-1.0, 1.5, _ones(0.25)),
    'gamma_tap_c4': (-1.0, 1.5, _ones(0.0)), 'c_f': (0.0, 2.0, _ones(1.0)),
    'c_v': (-1.0, 1.0, _ones(0.25)), 'eps_hvp': (0.0, 0.5, _ones(0.01)),
    'gamma_hvp_echo': (0.0, 4.0, _ones(0.25)), 'eta_hvp': (-0.5, 1.5, _lin(0.15, 0.30)),
    'log_mf': (1.2, 3.8, _ones(2.6)), 'lam_dsb': (0.0, 1.5, _ones(0.08)),
    'beta_hard': (1.5, 10.0, _ones(3.0)), 'c_dsb_sat': (0.0, 2.0, _ones(0.25)),
    'c_pred_f': (-0.5, 2.0, _ones(1.0)), 'c_pred_v': (-1.0, 1.0, _ones(0.1)),
    'c_qam_hvp': (-1.0, 1.5, _ones(0.25)), 'rho_ech': (0.1, 0.99, _ones(0.7)),
    'k_ech': (-1.0, 2.0, _ones(0.5)), 'rho_ecac': (0.1, 0.99, _ones(0.7)),
    'alpha_ecac': (0.2, 0.95, _ones(0.5)), 'k_ecac': (-1.5, 1.5, _ones(0.15)),
    'rho_q': (0.1, 0.95, _ones(0.5)), 'rho_c': (0.1, 0.95, _ones(0.5)),
    'rho_q1': (0.1, 0.95, _ones(0.5)), 'rho_q2': (0.1, 0.95, _ones(0.5)),
    'rho_c1': (0.1, 0.95, _ones(0.5)), 'rho_c2': (0.1, 0.95, _ones(0.5)),
    'rho_w': (0.0, 0.9, _ones(0.5)), 'c_ext_u': (-0.5, 1.5, _ones(0.0)),
    'g_low': (0.0, 0.95, _ones(0.0)), 'rho_ou': (0.5, 0.995, _ones(0.92)),
    'sig_ou': (0.0, 4.0, _ones(0.08)), 'c_ou': (0.0, 4.0, _ones(0.0)),
    'rho_hp': (0.5, 0.995, _ones(0.92)),
}
SCALARS = {
    'c0': (0.0, 2.0, _B['c0']), 'sigma_u0': (0.0, 2.0, _B['sigma_u0']),
    'sigma_v0': (0.0, 1.0, _B['sigma_v0']), 'sigma_em0': (0.0, 3.0, 0.25),
    'sigma_h0': (0.0, 4.0, 0.35), 'sigma_hp0': (0.0, 4.0, 0.20),
    'kappa0': (0.05, 2.0, 0.40), 'pert_floor': (0.0, 0.5, 0.10),
    'a_div': (0.0, 1.4, 0.65), 'sigma_q0': (0.0, 2.5, 0.15),
    'sigma_w0': (0.0, 1.5, 0.25), 'eta_nag': (-1.0, 1.0, 0.35),
    'beta_snr': (-1.5, 1.5, 0.0), 'lam_snr': (-1.5, 1.5, 0.0),
    'tap_snr': (-1.5, 1.5, 0.0), 'ch_snr': (-1.5, 1.5, 0.0),
    'c_len_beta': (-0.5, 0.5, 0.0), 'c_len_lam': (-0.5, 0.5, 0.0),
    'c_len_dt': (-0.5, 0.5, 0.0), 'c_len_ch': (-0.5, 0.5, 0.0),
    'w_olam1': (-1.5, 1.5, 0.15), 'w_olam2': (-1.5, 1.5, 0.10),
    'kappa_ch': (0.05, 2.0, 0.40), 'c_ch_par': (0.0, 3.0, 1.0), 'dt_par': (0.0, 3.0, 1.0),
}
BASIS = {
    'w12': (-2.0, 2.0, (0.35, 0.0, 0.0)), 'w21': (-2.0, 2.0, (-0.35, 0.0, 0.0)),
    'b_c1': (-1.0, 1.0, (0.0, 0.0, 0.0)), 'b_c2': (-1.0, 1.0, (0.0, 0.0, 0.0)),
    'c_tq1': (-2.0, 2.0, (0.20, 0.0, 0.0)), 'c_tq2': (-2.0, 2.0, (0.10, 0.0, 0.0)),
    'c_tms1': (-2.0, 2.0, (0.15, 0.0, 0.0)), 'c_tms2': (-2.0, 2.0, (0.08, 0.0, 0.0)),
    'c_tnb': (-2.0, 2.0, (0.10, 0.0, 0.0)), 'c_tcof1': (-2.0, 2.0, (0.12, 0.0, 0.0)),
    'c_tcof2': (-2.0, 2.0, (0.06, 0.0, 0.0)),
}
VEC = {
    'beta_orb': (0.1, 3.0, (1.0, 0.8, 0.8, 0.8)), 'eta_nag4': (-1.0, 1.0, (0.35, 0.2, 0.2, 0.2)),
    'beta_par_d': (0.05, 1.5, (0.45, 0.35, 0.30, 0.25)), 'alpha_4': (0.5, 0.9999, (0.985, 0.97, 0.95, 0.92)),
    'mf_4': (2.0, 40.0, (13.5, 13.5, 13.5, 13.5)),
}


def _mat(entries, cols):
    a = np.zeros((3, cols), np.float32)
    for i, j, val in entries:
        a[i, j] = val
    return a


def _mat4(diag):
    a = np.zeros((3, 4, 4), np.float32)
    for k in range(4):
        a[0, k, k] = diag
    return a


BASIS_MAT = {
    'M_c1': (-1.5, 1.5, _mat([(0, 0, .20), (0, 1, .10), (0, 2, .20), (0, 3, -.10),
                              (0, 4, .10), (0, 6, .10)], 8)),
    'M_c2': (-1.5, 1.5, _mat([(0, 0, .20), (0, 1, .10), (0, 2, .15), (0, 3, -.05),
                              (0, 4, .10), (0, 6, .05), (0, 7, .05), (0, 8, .05), (0, 9, .05)], 10)),
    'M_q1': (-2.0, 2.0, _mat([(0, 0, .20), (0, 1, .10), (0, 2, .10), (0, 3, .05),
                              (0, 4, .08), (0, 5, .10), (0, 6, .05), (0, 7, .10), (0, 8, .05)], 9)),
    'M_q2': (-2.0, 2.0, _mat([(0, 0, .20), (0, 1, -.10), (0, 2, .10), (0, 3, .08),
                              (0, 4, .10), (0, 5, .05), (0, 6, .10), (0, 7, .05)], 8)),
    'W_C': (-1.0, 1.0, _mat4(0.20)), 'W_Cp': (-1.0, 1.0, _mat4(0.20)),
    'b_C': (-1.0, 1.0, np.zeros((3, 4), np.float32)),
    'e_c': (-1.0, 1.0, _mat([(0, i, 0.10) for i in range(4)], 4)),
    'f_c': (-1.0, 1.0, _mat([(0, i, 0.10) for i in range(4)], 4)),
    'c4_c': (-1.0, 1.0, _mat([(0, i, 0.10) for i in range(4)], 4)),
    'M_agg': (-2.0, 2.0, _mat4(1.0)), 'M_cof': (-2.0, 2.0, _mat4(0.5)),
    'M_ms': (-2.0, 2.0, _mat4(0.5)), 'M_U': (-2.0, 2.0, _mat4(-1.0)),
    'M_tU': (-2.0, 2.0, np.zeros((3, 4, 4), np.float32)),
    'M_pair': (-2.0, 2.0, np.zeros((3, 4, 4), np.float32)),
    'M_sat': (-2.0, 2.0, _mat4(0.10)), 'M_prev': (-2.0, 2.0, np.zeros((3, 4, 4), np.float32)),
    'w_l': (-2.0, 2.0, np.array([[1.0, 0.5, 0.5, 0.5], [0, 0, 0, 0], [0, 0, 0, 0]], np.float32)),
}
SPECS = {**{k: v[:2] for k, v in CURVES.items()}, **{k: v[:2] for k, v in SCALARS.items()},
         **{k: v[:2] for k, v in BASIS.items()}, **{k: v[:2] for k, v in VEC.items()},
         **{k: v[:2] for k, v in BASIS_MAT.items()}}


# ------------------------------------------------------------------ operators
def cos3(p, t):
    return p[0] + p[1] * math.cos(math.pi * t / 49.) + p[2] * math.cos(2. * math.pi * t / 49.)


def cos3v(p, t):
    return p[0] + p[1] * math.cos(math.pi * t / 49.) + p[2] * math.cos(2. * math.pi * t / 49.)


def cos3m(p, t):
    return p[0] + p[1] * math.cos(math.pi * t / 49.) + p[2] * math.cos(2. * math.pi * t / 49.)


def mix4(p, x, t):
    return F.linear(x, cos3m(p, t))


def exclusive_dim(x, dim):
    return v6.exclusive(x.movedim(dim, -1)).movedim(-1, dim)


def product_of(x):
    out = x[..., 0]
    for j in range(1, x.shape[-1]):
        out = out * x[..., j]
    return out


def demap(L_eff, ell, h, q):
    a, b, c, d = ell.unbind(-1)
    h0, h1 = h[:, 0::2], h[:, 1::2]
    q0 = torch.logaddexp(a + h1, b - h1) - torch.logaddexp(c + h1, d - h1)
    q1 = torch.logaddexp(a + h0, c - h0) - torch.logaddexp(b + h0, d - h0)
    return (1. - q) * L_eff + q * torch.stack((q0, q1), -1).flatten(1)


def codewords(bits, rows):
    k = bits.shape[-1]
    return torch.cat((bits, v4.parity_of(bits, rows, k + len(rows), k)), -1)


def exact_ll(bits, ell, rows):
    return v4.pair_metric(codewords(bits, rows), ell.double())


def hybrid(u, truth):
    m = u * (1. - 2. * truth[:, None, :])
    return (0.70 * torch.sigmoid(-4. * m) + 0.15 * torch.sigmoid(-1.5 * m)
            + 0.15 * F.softplus(-4. * m) / 4.).mean(-1)


class QAIA(nn.Module):
    """The three pure-QAIA arms share one compact parameter container."""

    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        self.p = nn.ParameterDict()
        for key, (lo, hi, init) in CURVES.items():
            self.p[key] = nn.Parameter(torch.tensor(np.asarray(init, np.float32)))
        for key, (lo, hi, init) in SCALARS.items():
            self.p[key] = nn.Parameter(torch.tensor(float(init)))
        for key, (lo, hi, init) in BASIS.items():
            self.p[key] = nn.Parameter(torch.tensor(np.asarray(init, np.float32)))
        for key, (lo, hi, init) in VEC.items():
            self.p[key] = nn.Parameter(torch.tensor(np.asarray(init, np.float32)))
        for key, (lo, hi, init) in BASIS_MAT.items():
            self.p[key] = nn.Parameter(torch.tensor(np.asarray(init, np.float32)))

    def project(self):
        with torch.no_grad():
            for key, value in self.p.items():
                value.clamp_(*SPECS[key])

    def forward(self, L, ell, delta, geo, draws, collect=(), training=False):
        if self.arm == 'MultiSpin_D4_QAIA':
            return self._arm2(L, ell, delta, geo, draws, collect, training)
        return self._arm13(L, ell, delta, geo, draws, collect, training, self.arm == 'NSym_DualQAIA')

    # -------------------------------------------------------------- Arm 1 / 3
    def _arm13(self, L, ell, delta, geo, draws, collect, training, full):
        p = self.p
        b, n = L.shape
        k, m = geo['k'], geo['m']
        nodes = n if full else k
        bs = b * TRACKS
        rep = lambda x: x.repeat_interleave(TRACKS, 0)
        Lr, delta, ell_rep = rep(L), rep(delta), rep(ell)
        l0, l1, l2, l3 = ell_rep.unbind(-1)
        rms = (Lr.square().mean(1, keepdim=True) + 1e-6).sqrt()
        z_w, z_scale, zu, zv, ze, zh, zp, zn, zc, zq1, zq2 = draws
        scale = torch.exp(p['a_div'] * z_scale).reshape(bs, 1)
        conf = torch.tanh(p['kappa0'] * Lr.abs())
        low = p['pert_floor'] + (1. - p['pert_floor']) * (1. - conf.square())
        w_n = torch.exp((p['sigma_w0'] * scale * low * z_w).clamp(-2., 2.))
        L_eff = Lr * w_n
        u = p['c0'] * L_eff[:, :nodes] + (p['sigma_u0'] * scale * rms * low[:, :nodes]) * torch.where(zu < 0, -1., 1.)
        v = (p['sigma_v0'] * scale * rms) * zv
        zero = torch.zeros_like(u)
        em = (p['sigma_em0'] * scale * ze).exp().clamp(0.2, 8.)
        hp = p['sigma_hp0'] * scale * (p['pert_floor'] + (1. - p['pert_floor'])
                                       * (1. - torch.tanh(p['kappa0'] * Lr[:, k:].abs()).square())) * zp
        idx = geo['idx_full'] if full else geo['rows']
        flat, width = idx.flatten(), idx.shape[1]
        inv_w = (idx < nodes).sum(-1).clamp_min(1).reciprocal()
        w_minus = ((idx < nodes).sum(-1).float() - 1.).clamp_min(1.)
        inv_d, log_d = geo['degree'].clamp_min(1).reciprocal(), geo['degree'].clamp_min(1).log()
        rchk = p['delta_chk'].exp()
        bscale = (p['beta_snr'] * delta + p['c_len_beta'] * geo['log_n']).exp()
        lscale = (p['lam_snr'] * delta + p['c_len_lam'] * geo['log_n']).exp()
        cscale = (p['ch_snr'] * delta + p['c_len_ch'] * geo['log_n']).exp()
        dt_len = (p['c_len_dt'] * geo['log_n']).exp()
        j_pair = torch.tanh(0.25 * (l0 - l1 - l2 + l3))[:, :nodes // 2].repeat_interleave(2, 1)
        lc4m, is_par = geo['lc4_m'][None, :], geo['is_par']
        state = (u, v, zero, zero, zero, zero, em, zero, zero, hp,
                 zero, p['sigma_q0'] * zq1, p['sigma_q0'] * zq2, torch.ones_like(u),
                 torch.zeros_like(em), torch.zeros_like(em), w_n)

        def gather(x, fill=0.):
            return F.pad(x, (0, 1), value=fill).index_select(1, flat).reshape(bs, m, width)

        def scatter(*edges):
            stack = torch.stack(edges).reshape(len(edges), bs, -1)
            return stack.new_zeros((len(edges), bs, nodes + 1)).index_add_(2, flat, stack)[..., :nodes].unbind(0)

        def step(t, u, v, avg, ef, g2, prev, em, phi_prev, ni, hp, le, q1, q2, e_ch, c1, c2, w_n):
            g = {key: p[key][t] for key in CURVES}
            lrow = g['lambda0'] * (g['eta_rw'] * (geo['weights'] - 7.) - g['gamma_c4'] * geo['lc4_m']).exp()
            ds = (-g['gamma_deg'] * log_d).exp()
            dts = (-g['gamma_tap_deg'] * log_d + g['gamma_tap_c4'] * geo['lc4_i']).exp()
            mou = min(1., max(0., (38 - t) / 8.))
            if t < 38:
                w_n = 1. - g['rho_w'] * (1. - w_n)
            else:
                w_n = torch.ones_like(w_n)
            L_eff = Lr * w_n
            beta = g['beta'] * bscale
            x_base = u + p['eta_nag'] * v
            spin = torch.tanh((beta * x_base).clamp(-12., 12.))
            chk = torch.tanh((rchk[t] * beta * (x_base - g['gamma_cav'] * prev * inv_d)).clamp(-12., 12.))
            sr = gather(chk, 1.)
            product = product_of(sr)
            if full:
                h = (g['c_ext_qam'] * prev + g['c_ext_u'] * (u - g['c_ch'] * cscale * L_eff)).clamp(-18., 18.)
                lt = demap(L_eff, ell_rep, h, g['q_qam'])
                sch = torch.ones((bs, m), dtype=u.dtype, device=u.device)
                parity = product
                a_scale = g['alpha_loggap'].expand(bs, m)
            else:
                h = torch.zeros_like(L_eff).index_copy(1, geo['info'], (g['c_ext_qam'] * prev
                     + g['c_ext_u'] * (u - g['c_ch'] * cscale * L_eff[:, :k])).clamp(-18., 18.))
                h = h.index_copy(1, geo['par'], (g['alpha_loggap'] * product).clamp(-0.99995, 0.99995).atanh())
                lt = demap(L_eff, ell_rep, h, g['q_qam'])
                sch = torch.tanh((g['beta_par'] * (lt[:, k:] + mou * hp)).clamp(-14., 14.))
                parity = sch * product
                a_scale = g['alpha_loggap'] * sch
            lt_par = lt[:, k:]
            fm = 0.5 * (1. - parity)
            phi_row = gather(phi_prev).sum(-1) * inv_w
            mean_chi = (1. - sr.square()).sum(-1) * inv_w
            par_mag = (1. + g['k_par_lin'] * F.softplus(0.25 * (lt_par.abs() - 4.))).clamp(0.3, 4.) if not full else 1.
            arg = (g['k_cac'] * (1. - em) + g['k_cac_hp'] * (em - parity)
                   + (g['k_nb_sat'] * (1. - fm) + g['k_nb_unsat'] * fm) * phi_row
                   + (g['k_par_conf'] * (0.2 * lt_par.abs()).tanh() if not full else 0.)
                   + g['k_chi'] * (mean_chi - 0.5)
                   + g['k_iso'] * (fm - phi_row).clamp_min(0.))
            if mou:
                arg = arg + g['sig_chk_log'] * fm * zc[t]
            lam = lrow[None, :] * lscale * par_mag * arg.clamp(-2.5, 2.5).exp()
            a = (a_scale[:, :, None] * exclusive_dim(sr, 2)).clamp(-0.99998, 0.99998)
            at = 2. * torch.atanh(a)
            q1r, q2r = gather(q1), gather(q2)
            qs1, qs2 = sr * q1r, sr * q2r
            qs1_sum, qs2_sum = qs1.sum(-1), qs2.sum(-1)
            qs1_mean, q2_rms = qs1_sum * inv_w, q2r.square().sum(-1) * inv_w
            cof1, p1_1 = dual_excluding_with_full(sr, (1. - sr.square()) * q1r)
            cof2, p1_2 = dual_excluding_with_full(sr, (1. - sr.square()) * q2r)
            dpar1 = (sch * p1_1 / w_minus.sqrt()).clamp(-2.5, 2.5)
            dpar2 = (sch * p1_2 / w_minus.sqrt()).clamp(-2.5, 2.5)
            feat1 = torch.stack((c1, c2, parity, (em - 1.).clamp(-3., 3.), phi_row,
                                 lc4m.expand_as(parity), qs1_mean, q2_rms - 0.5), -1)
            feat2 = torch.stack((c2, c1, parity, (em - 1.).clamp(-3., 3.), phi_row,
                                 lc4m.expand_as(parity), qs1_mean, dpar1, dpar2, q2_rms - 0.5), -1)
            c1 = g['rho_c1'] * c1 + (1. - g['rho_c1']) * torch.tanh(
                torch.einsum('bmi,i->bm', feat1, cos3(p['M_c1'], t)) + cos3(p['b_c1'], t))
            c2 = g['rho_c2'] * c2 + (1. - g['rho_c2']) * torch.tanh(
                torch.einsum('bmi,i->bm', feat2, cos3(p['M_c2'], t)) + cos3(p['b_c2'], t))
            lam = lam * (p['w_olam1'] * c1 + p['w_olam2'] * c2).clamp(-0.7, 0.7).exp()
            lam_f = lam * (1. - g['omega'] * parity) / (1. + g['tau'] * parity)
            mf = g['log_mf'].exp()
            f_soft = mf * torch.tanh((lam_f[..., None] * at) / mf)
            chi_s = 1. - sr.square()
            rho = torch.where(a.abs() <= 1e-3, 2. + (2. / 3.) * a.square(),
                              (at.abs() / a.abs().clamp_min(1e-3)).clamp(2., 16.))
            denom = (1. - a.square()).clamp_min(0.02)
            gam_edge = (lam * a_scale)[..., None].square() / denom * dual_excluding(sr.square(), chi_s * rho)
            agg, gam, frust = scatter(f_soft, gam_edge, fm[..., None].expand_as(sr))
            phi = frust * inv_d
            tap = g['gamma_tap'] * bscale * rchk[t] * dts * gam * avg
            pre = (1. + g['c_pre_log'] * gam).clamp_min(1e-6).sqrt()
            ceff = (ds * agg - tap) / pre
            csfc = ceff + g['k_sfc'] * (ceff - ef)
            s2 = spin.square()
            kappa = torch.where(spin * csfc >= 0., g['kappa_gate'], g['kappa_opp'])
            check = (1. - kappa * s2) * csfc
            le = g['rho_ecac'] * le + (1. - g['rho_ecac']) * (g['alpha_ecac'] - s2)
            check = check * (g['k_ecac'] * le).clamp(-1.5, 1.5).exp()
            lt_i = lt[:, :nodes]
            oppose = ((lt_i * agg) < 0.).to(u.dtype) * phi
            e_ch = g['rho_ech'] * e_ch + (1. - g['rho_ech']) * (-g['k_ech'] * oppose).exp().clamp(0.2, 1.5)
            if t >= 38:
                e_ch = torch.ones_like(e_ch)
            c_ch_eff = g['c_ch'] * (1. + (p['c_ch_par'] - 1.) * is_par)
            channel = c_ch_eff * cscale * (1. - g['rho_ch'] * s2) * lt_i * e_ch
            force_1 = channel + g['eta_tr'] * spin * (1. - 0.99 * s2).clamp_min(0.).sqrt() + check - u
            # q update (gauge-odd, cosine-time 2x2 oscillator + pair coupling)
            ms1, ms2, mnb1, mcof1, mcof2 = scatter(
                a * c1[:, :, None], a * c2[:, :, None],
                a * ((qs1_sum[:, :, None] - qs1) / w_minus[None, :, None]),
                sch[:, :, None] * cof1 / w_minus.sqrt()[None, :, None],
                sch[:, :, None] * cof2 / w_minus.sqrt()[None, :, None])
            ms1, ms2, mnb1, mcof1, mcof2 = (x * inv_d for x in (ms1, ms2, mnb1, mcof1, mcof2))
            q1p = j_pair * q1.unflatten(1, (nodes // 2, 2)).flip(2).flatten(1, 2)
            q2p = j_pair * q2.unflatten(1, (nodes // 2, 2)).flip(2).flatten(1, 2)
            fq1 = torch.stack((q1, q2, ms1, mnb1, mcof1, q1p, torch.tanh(0.2 * u),
                               torch.tanh(0.2 * lt_i), torch.tanh(0.2 * ceff)), -1)
            fq2 = torch.stack((q2, q1, ms2, mcof2, q2p, torch.tanh(0.2 * u),
                               torch.tanh(0.2 * lt_i), torch.tanh(0.2 * ceff)), -1)
            q1n = g['rho_q1'] * q1 + (1. - g['rho_q1']) * torch.tanh(
                torch.einsum('bki,i->bk', fq1, cos3(p['M_q1'], t)) + cos3(p['w12'], t) * q2)
            q2n = g['rho_q2'] * q2 + (1. - g['rho_q2']) * torch.tanh(
                torch.einsum('bki,i->bk', fq2, cos3(p['M_q2'], t)) + cos3(p['w21'], t) * q1)
            force_1 = force_1 + (cos3(p['c_tq1'], t) * q1n + cos3(p['c_tq2'], t) * q2n
                                 + cos3(p['c_tms1'], t) * ms1 + cos3(p['c_tms2'], t) * ms2
                                 + cos3(p['c_tnb'], t) * mnb1 + cos3(p['c_tcof1'], t) * mcof1
                                 + cos3(p['c_tcof2'], t) * mcof2).clamp(-6., 6.)
            # exact non-backtracking second-order HVP
            node_scale = (ds / pre) * (1. - kappa * s2) * (1. + g['k_sfc'])
            direction = g['c_f'] * force_1 + g['c_v'] * v
            partner = direction.unflatten(1, (nodes // 2, 2)).flip(2).flatten(1, 2)
            s2_partner = s2.unflatten(1, (nodes // 2, 2)).flip(2).flatten(1, 2)
            direction = direction + g['c_qam_hvp'] * j_pair * (1. - s2_partner) * partner
            dir_row = gather(direction) - g['gamma_nb'] * g['c_f'] * gather(node_scale) * f_soft
            fac_row = gather((1. - chk.square()) + g['eps_hvp']) * (rchk[t] * beta)[:, :, None]
            coeff_nb = dual_excluding(sr, fac_row * 8. * torch.tanh(dir_row / 8.))
            jvp, = scatter((2. * lam_f * a_scale)[..., None] / denom.clamp_min(0.04) * coeff_nb)
            cav = (ds * jvp - g['gamma_hvp_echo'] * gam * chk) / pre
            force_2 = force_1 + g['eta_hvp'] * cav.clamp(-24., 24.)
            # predictor-dSB hard-spin tunneling on the virtual trial state
            u_pred = u + g['c_pred_f'] * force_2 + g['c_pred_v'] * v
            s_pred = torch.tanh((g['beta_hard'] * u_pred).clamp(-12., 12.))
            if full:
                w_dsb = 1.0
            else:
                w_dsb = lt_par / (1. + g['c_dsb_sat'] * lt_par.abs())
            f_dsb, = scatter((g['lam_dsb'] * lrow[None, :] * lscale * w_dsb)[..., None]
                             * exclusive_dim(gather(s_pred, 1.), 2))
            force = force_2 + (ds * f_dsb / pre).clamp(-24., 24.)
            if mou:
                gate = mou * g['g_low'] * (1. - torch.tanh(p['kappa_ch'] * lt_i.abs()).square())
                rnd = rms * zn[t]
                ni = mou * (g['rho_ou'] * ni + g['sig_ou'] * phi * rnd)
                hp = mou * g['rho_hp'] * hp
                force = force - channel * gate + g['c_ou'] * mou * ni
                force = force + (g['sig_base_log'] + g['sig_frust_log'] * phi
                                 + g['sig_unc_log'] * (1. - s2)) * rnd
            else:
                ni, hp = torch.zeros_like(ni), torch.zeros_like(hp)
            g2 = g['rho_rms'] * g2 + (1. - g['rho_rms']) * force.square()
            dt = g['dt'] * dt_len * (1. + (p['dt_par'] - 1.) * is_par)
            v = g['mu'] * v + dt * force / (1. + g['c_rms_log'] * g2).clamp_min(1e-6).sqrt()
            u = u + v
            return (u, v, g['ema'] * avg + (1. - g['ema']) * chk,
                    g['rho_sfc'] * ef + (1. - g['rho_sfc']) * ceff, g2, check,
                    g['rho_cac'] * em + (1. - g['rho_cac']) * parity, phi, ni, hp, le,
                    q1n, q2n, e_ch, c1, c2, w_n)

        trace = []
        if training:
            def chunk_fn(t0, t1, *st):
                for tt in range(t0, t1):
                    st = step(tt, *st)
                return st
            for t0, t1 in zip(CKPT_CUTS[:-1], CKPT_CUTS[1:]):
                state = recompute(chunk_fn, t0, t1, *state, use_reentrant=False, preserve_rng_state=False)
                if (t1 - 1) in collect:
                    trace.append(state[0].reshape(b, TRACKS, nodes))
        else:
            for t in range(STEPS):
                state = step(t, *state)
                if t in collect:
                    trace.append(state[0].reshape(b, TRACKS, nodes))
        return state[0].reshape(b, TRACKS, nodes), trace

    # ------------------------------------------------------------------ Arm 2
    def _arm2(self, L, ell, delta, geo, draws, collect, training):
        p = self.p
        b, n = L.shape
        k, m = geo['k'], geo['m']
        bs = b * TRACKS
        rep = lambda x: x.repeat_interleave(TRACKS, 0)
        Lr, delta, ell_rep = rep(L), rep(delta), rep(ell)
        l0, l1, l2, l3 = ell_rep.unbind(-1)
        rms = (Lr.square().mean(1, keepdim=True) + 1e-6).sqrt()
        z_w, z_scale, zu4, zv4, ze, zh, zp, zn, zc, _, _ = draws
        scale = torch.exp(p['a_div'] * z_scale).reshape(bs, 1)
        conf = torch.tanh(p['kappa0'] * Lr.abs())
        low = p['pert_floor'] + (1. - p['pert_floor']) * (1. - conf.square())
        w_n = torch.exp((p['sigma_w0'] * scale * low * z_w).clamp(-2., 2.))
        L_eff = Lr * w_n
        U = p['c0'] * L_eff[:, :k, None] + (p['sigma_u0'] * scale * rms * low[:, :k])[..., None] * torch.where(zu4 < 0, -1., 1.)
        V = (p['sigma_v0'] * scale * rms)[..., None] * zv4
        G2 = torch.zeros_like(U)
        em = (p['sigma_em0'] * scale * ze).exp().clamp(0.2, 8.)
        hp = p['sigma_hp0'] * scale * (p['pert_floor'] + (1. - p['pert_floor'])
                                       * (1. - torch.tanh(p['kappa0'] * Lr[:, k:].abs()).square())) * zp
        C = torch.zeros((bs, m, 4), dtype=L.dtype, device=L.device)
        idx, flat, width = geo['rows'], geo['rows'].flatten(), geo['rows'].shape[1]
        inv_w = (idx < k).sum(-1).clamp_min(1).reciprocal()
        w_minus = ((idx < k).sum(-1).float() - 1.).clamp_min(1.)
        inv_d, log_d = geo['degree'].clamp_min(1).reciprocal(), geo['degree'].clamp_min(1).log()
        rchk = p['delta_chk'].exp()
        bscale = (p['beta_snr'] * delta + p['c_len_beta'] * geo['log_n']).exp()
        lscale = (p['lam_snr'] * delta + p['c_len_lam'] * geo['log_n']).exp()
        cscale = (p['ch_snr'] * delta + p['c_len_ch'] * geo['log_n']).exp()
        dt_len = (p['c_len_dt'] * geo['log_n']).exp()
        j_pair = torch.tanh(0.25 * (l0 - l1 - l2 + l3))[:, :k // 2].repeat_interleave(2, 1)
        lc4m = geo['lc4_m'][None, :, None]
        state = (U, V, G2, torch.zeros_like(U), torch.zeros_like(U[..., 0]), em, hp,
                 torch.zeros_like(U[..., 0]), C, torch.zeros_like(U[..., 0]), w_n)

        def gather1(x, fill=0.):
            return F.pad(x, (0, 1), value=fill).index_select(1, flat).reshape(bs, m, width)

        def gather4(x, fill=0.):
            return F.pad(x, (0, 0, 0, 1), value=fill).index_select(1, flat).reshape(bs, m, width, 4)

        def scatter1(x):
            return x.new_zeros((bs, k + 1)).index_add_(1, flat, x.reshape(bs, -1))[:, :k]

        def scatter3(x):
            xt = x.reshape(bs, -1, 3).transpose(1, 2).contiguous()
            return x.new_zeros((bs, 3, k + 1)).index_add_(2, flat, xt)[..., :k].transpose(1, 2)

        def scatter4(x):
            xt = x.reshape(bs, -1, 4).transpose(1, 2).contiguous()
            return x.new_zeros((bs, 4, k + 1)).index_add_(2, flat, xt)[..., :k].transpose(1, 2)

        def step(t, U, V, G2, avg4, prev0, em, hp, phi_prev, C, ni, w_n):
            g = {key: p[key][t] for key in CURVES}
            lrow = g['lambda0'] * (g['eta_rw'] * (geo['weights'] - 7.) - g['gamma_c4'] * geo['lc4_m']).exp()
            ds = (-g['gamma_deg'] * log_d).exp()
            mou = min(1., max(0., (38 - t) / 8.))
            if t < 38:
                w_n = 1. - g['rho_w'] * (1. - w_n)
            else:
                w_n = torch.ones_like(w_n)
            L_eff = Lr * w_n
            beta = g['beta'] * bscale
            X_base = U + p['eta_nag4'][None, None, :] * V
            S_orb = torch.tanh((p['beta_orb'][None, None, :] * beta[..., None] * X_base).clamp(-12., 12.))
            SR = gather4(S_orb, 1.)
            prod4 = SR[:, :, 0]
            for j in range(1, width):
                prod4 = prod4 * SR[:, :, j]
            h_info = (g['c_ext_qam'] * prev0 + g['c_ext_u'] * (U[..., 0]
                      - g['c_ch'] * cscale * L_eff[:, :k])).clamp(-18., 18.)
            h = torch.zeros_like(L_eff).index_copy(1, geo['info'], h_info)
            h = h.index_copy(1, geo['par'], (g['alpha_loggap'] * prod4[..., 0]).clamp(-0.99995, 0.99995).atanh())
            lt = demap(L_eff, ell_rep, h, g['q_qam'])
            lt_par = lt[:, k:]
            sch4 = torch.tanh((p['beta_par_d'][None, None, :] * (lt_par[..., None] + mou * hp[..., None])).clamp(-14., 14.))
            parity4 = sch4 * prod4
            fm4 = 0.5 * (1. - parity4)
            fm = fm4.mean(-1)
            phi_row = gather1(phi_prev).sum(-1) * inv_w
            mean_chi = (1. - SR[..., 0].square()).sum(-1) * inv_w
            mixC = (F.linear(C, cos3m(p['W_C'], t))
                    + F.linear(parity4, cos3m(p['W_Cp'], t))
                    + (em - 1.).clamp(-3., 3.)[..., None] * cos3v(p['e_c'], t)
                    + phi_row[..., None] * cos3v(p['f_c'], t)
                    + lc4m * cos3v(p['c4_c'], t) + cos3v(p['b_C'], t))
            C = g['rho_c1'] * C + (1. - g['rho_c1']) * torch.tanh(mixC)
            arg4 = (g['k_cac'] * (1. - em[..., None]) + g['k_cac_hp'] * (em[..., None] - parity4)
                    + (g['k_nb_sat'] * (1. - fm) + g['k_nb_unsat'] * fm)[..., None] * phi_row[..., None]
                    + g['k_chi'] * (mean_chi - 0.5)[..., None] + C)
            lam4 = (lrow[None, :] * lscale)[..., None] * arg4.clamp(-2.5, 2.5).exp()
            a4 = (p['alpha_4'][None, None, None, :] * sch4[:, :, None, :] * exclusive_dim(SR, 2)).clamp(-0.99998, 0.99998)
            at4 = 2. * torch.atanh(a4)
            f4 = p['mf_4'][None, None, None, :] * torch.tanh(
                lam4[:, :, None, :] * at4 / p['mf_4'][None, None, None, :])
            chi4 = 1. - SR.square()
            rho4 = torch.where(a4.abs() <= 1e-3, 2. + (2. / 3.) * a4.square(),
                               (at4.abs() / a4.abs().clamp_min(1e-3)).clamp(2., 16.))
            den4 = (1. - a4.square()).clamp_min(0.02)
            # Vectorized TAP susceptibility across all 4 orbitals simultaneously!
            sr2_4 = SR.square().permute(3, 0, 1, 2)
            cr_4 = (chi4 * rho4).permute(3, 0, 1, 2)
            q4 = dual_excluding(sr2_4, cr_4).permute(1, 2, 3, 0)
            gam_e4 = (lam4 * p['alpha_4'][None, None, :] * sch4)[:, :, None, :].square() / den4 * q4
            agg4 = scatter4(f4)
            gam4 = scatter4(gam_e4)
            tap4 = g['gamma_tap'] * bscale[..., None] * p['beta_orb'][None, None, :] * gam4 * avg4
            pre4 = (1. + g['c_pre_log'] * gam4).clamp_min(1e-6).sqrt()
            ceff4 = (agg4 * ds[None, :, None] - tap4) / pre4
            sr0 = SR[..., 0]
            chi0 = 1. - sr0.square()
            ys = chi0.unsqueeze(0) * SR[..., 1:].permute(3, 0, 1, 2)
            cof, _ = dual_excluding_with_full(sr0.unsqueeze(0).expand_as(ys), ys)
            mcof3 = scatter3((sch4[..., 0][..., None, None] * cof.permute(1, 2, 3, 0)
                              / w_minus.sqrt()[None, :, None, None])) * inv_d[None, :, None]
            ms4 = scatter4(a4[..., 0:1] * C[:, :, None, :]) * inv_d[None, :, None]
            cof4 = F.pad(mcof3, (0, 1))
            U_partner = U.unflatten(1, (k // 2, 2)).flip(2).flatten(1, 2)
            force4 = (mix4(p['M_agg'], ceff4, t) + mix4(p['M_cof'], cof4, t)
                      + mix4(p['M_ms'], ms4, t) + mix4(p['M_U'], U, t)
                      + mix4(p['M_tU'], torch.tanh(0.2 * U), t)
                      + (lt[:, :k] * cscale)[..., None] * cos3v(p['w_l'], t)
                      + mix4(p['M_pair'], j_pair[..., None] * U_partner, t)
                      + mix4(p['M_sat'], S_orb * (1. - 0.99 * S_orb.square()).clamp_min(0.).sqrt(), t)
                      + mix4(p['M_prev'], prev0[..., None].expand(-1, -1, 4), t))
            u0_pred = U[..., 0] + g['c_pred_f'] * force4[..., 0] + g['c_pred_v'] * V[..., 0]
            s_pred = torch.tanh((g['beta_hard'] * u0_pred).clamp(-12., 12.))
            w_dsb = lt_par / (1. + g['c_dsb_sat'] * lt_par.abs())
            f_dsb = scatter1((g['lam_dsb'] * lrow[None, :] * lscale * w_dsb)[..., None]
                             * exclusive_dim(gather1(s_pred, 1.), 2))
            force4 = torch.cat((force4[..., :1] + (ds * f_dsb).clamp(-24., 24.)[..., None],
                                force4[..., 1:]), -1)
            phi = scatter1(fm[..., None].expand(bs, m, width)) * inv_d
            if mou:
                rnd = rms * zn[t]
                ni = mou * (g['rho_ou'] * ni + g['sig_ou'] * phi * rnd)
                hp = mou * g['rho_hp'] * hp
                noise0 = ((g['sig_base_log'] + g['sig_frust_log'] * phi
                           + g['sig_unc_log'] * (1. - S_orb[..., 0].square())) * rnd
                          + g['c_ou'] * mou * ni)
                force4 = torch.cat((force4[..., :1] + noise0[..., None], force4[..., 1:]), -1)
            else:
                ni, hp = torch.zeros_like(ni), torch.zeros_like(hp)
            G2 = g['rho_rms'] * G2 + (1. - g['rho_rms']) * force4.square()
            dt = g['dt'] * dt_len
            V = g['mu'] * V + dt * force4 / (1. + g['c_rms_log'] * G2).clamp_min(1e-6).sqrt()
            U = U + V
            prev0 = ceff4[..., 0]
            avg4 = g['ema'] * avg4 + (1. - g['ema']) * S_orb
            em = g['rho_cac'] * em + (1. - g['rho_cac']) * parity4[..., 0]
            return U, V, G2, avg4, prev0, em, hp, phi, C, ni, w_n

        trace = []
        if training:
            def chunk_fn(t0, t1, *st):
                for tt in range(t0, t1):
                    st = step(tt, *st)
                return st
            for t0, t1 in zip(CKPT_CUTS[:-1], CKPT_CUTS[1:]):
                state = recompute(chunk_fn, t0, t1, *state, use_reentrant=False, preserve_rng_state=False)
                if (t1 - 1) in collect:
                    trace.append(state[0][..., 0].reshape(b, TRACKS, k))
        else:
            for t in range(STEPS):
                state = step(t, *state)
                if t in collect:
                    trace.append(state[0][..., 0].reshape(b, TRACKS, k))
        return state[0][..., 0].reshape(b, TRACKS, k), trace


# ------------------------------------------------------------------ cases
def capture_with_warm(fn, pool=None):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    return t31.capture(fn, pool=pool)


def make_rows(n, k, rw, seed):
    m = n - k
    degree = (rw - 1) * m // k
    assert degree * k == (rw - 1) * m
    return low_cycle(m, k, degree, rw - 1, np.random.default_rng(seed), candidates=1)


def make_geometry(rows, n, k, rw, full, device):
    m = n - k
    weights = torch.full((m,), float(rw), dtype=torch.float32)
    if full:
        idx = np.concatenate((rows, k + np.arange(m)[:, None]), axis=1)
        degree = np.bincount(idx.ravel(), minlength=n).astype(np.float32)
        lc4_m, lc4_i = cycles(rows, k)
        lc4_i = np.concatenate((lc4_i, np.zeros(m, np.float32)))
        is_par = np.concatenate((np.zeros(k, np.float32), np.ones(m, np.float32)))
        idx_t = torch.as_tensor(idx, dtype=torch.int64, device=device)
        info = torch.arange(k, device=device)
        par = torch.arange(k, n, device=device)
    else:
        idx_t = torch.as_tensor(rows, dtype=torch.int64, device=device)
        degree = np.bincount(rows.ravel(), minlength=k).astype(np.float32)
        lc4_m, lc4_i = cycles(rows, k)
        is_par = np.zeros(k, np.float32)
        info = torch.arange(k, device=device)
        par = torch.arange(k, n, device=device)
    return dict(rows=torch.as_tensor(rows, dtype=torch.int64, device=device),
                idx_full=idx_t, weights=weights.to(device),
                degree=torch.as_tensor(degree, device=device),
                lc4_m=torch.as_tensor(lc4_m, device=device),
                lc4_i=torch.as_tensor(lc4_i, device=device),
                is_par=torch.as_tensor(is_par, device=device),
                info=info, par=par, k=k, m=m, n=n,
                log_n=math.log(n / 1296.))


def make_case(n, k, rw, snr, seed, frames, device=torch.device('cuda:0')):
    rows, c4 = make_rows(n, k, rw, seed)
    m = n - k
    P = np.zeros((m, k), np.uint8)
    P[np.repeat(np.arange(m), rows.shape[1]), rows.ravel()] = 1
    rng = np.random.default_rng(seed + 10007)
    info = rng.integers(0, 2, size=(frames, k), dtype=np.uint8)
    truth = sd.encode_systematic(info, P)
    llr = sd.modulate_awgn_llr_16qam(truth, snr, rng).astype(np.float32)
    L = torch.as_tensor(llr, device=device)
    ell = v4.channel_terms(L, snr)
    delta = torch.full((frames, 1), min(max((snr - 6.75) * 0.5, -2.), 2.), device=device)
    return dict(name=f'{n}x{k}', n=n, k=k, rw=rw, snr=snr, seed=seed, frames=frames,
                rows=torch.as_tensor(rows, dtype=torch.int64, device=device),
                truth=torch.as_tensor(truth, device=device),
                info=torch.as_tensor(info, device=device),
                L=L, ell=ell, delta=delta, c4=c4,
                geo=make_geometry(rows, n, k, rw, False, device))


def case_geo(case, arm, device):
    if arm != 'NSym_DualQAIA':
        return case['geo']
    if 'geo_full' not in case:
        case['geo_full'] = make_geometry(case['rows'].cpu().numpy(), case['n'], case['k'], case['rw'], True, device)
    return case['geo_full']


def make_draws(L, nodes, m, seed, arm, dtype=torch.float32):
    gen = torch.Generator(device=L.device).manual_seed(int(seed) & 0x7FFFFFFF)
    bs = len(L) * TRACKS
    def draw(shape):
        return torch.rand(shape, device=L.device, generator=gen, dtype=torch.float32).to(dtype) * 2. - 1.
    def irwin(shape):
        a, b, c = draw((*shape, 3)).unbind(-1)
        return (a + b) + c
    z_w = draw((bs, L.shape[1]))
    z_scale = draw((bs,))
    if arm == 'MultiSpin_D4_QAIA':
        zu, zv = draw((bs, nodes, 4)), draw((bs, nodes, 4))
    else:
        zu, zv = draw((bs, nodes)), draw((bs, nodes))
    return (z_w, z_scale, zu, zv, draw((bs, m)), draw((bs, nodes)), draw((bs, m)),
            irwin((38, bs, nodes)), irwin((38, bs, m)), draw((bs, nodes)), draw((bs, nodes)))


def select_draws(draws, tracks):
    return tuple(x.index_select(1 if x.shape[0] == 38 else 0, tracks) for x in draws)


def flip_draws(draws, sig, sp):
    z_w, z_scale, zu, zv, ze, zh, zp, zn, zc, zq1, zq2 = draws
    if zu.ndim == 3:
        zu, zv = zu * sig[:, :, None], zv * sig[:, :, None]
    else:
        zu, zv = zu * sig, zv * sig
    return (z_w, z_scale, zu, zv, ze, zh * sig, zp * sp, zn * sig[None], zc, zq1 * sig, zq2 * sig)


# ------------------------------------------------------------------ readout / eval
def readout(u_info, ell, rows, tracks=TRACKS):
    bits = (u_info < 0).long()
    ll = exact_ll(bits, ell, rows)
    gap = ll.amax(1, keepdim=True) - ll
    w25 = (-0.25 * gap).softmax(1).to(u_info.dtype)[..., None]
    w50 = (-0.5 * gap).softmax(1).to(u_info.dtype)[..., None]
    cons = torch.stack((u_info.sum(1), (u_info * w25).sum(1), (u_info * w50).sum(1),
                        ((0.5 * u_info).tanh() * w50).sum(1)), 1)
    cand = torch.cat((bits, (cons < 0).long()), 1)
    score = torch.cat((ll, exact_ll(cand[:, tracks:], ell, rows)), 1)
    pick = score.argmax(1)
    return cand[torch.arange(len(u_info), device=u_info.device), pick], score.amax(1)


@torch.no_grad()
def eval_model(model, cases, device, chunk=50):
    out = []
    for case in cases:
        geo = case_geo(case, model.arm, device)
        nodes = case['n'] if model.arm == 'NSym_DualQAIA' else case['k']
        errors = 0
        for start in range(0, case['frames'], chunk):
            stop = min(start + chunk, case['frames'])
            L, ell, delta = case['L'][start:stop], case['ell'][start:stop], case['delta'][start:stop]
            draws = make_draws(L, nodes, case['m'] if 'm' in case else case['n'] - case['k'],
                               case['seed'] + 7919 + start, model.arm)
            u, _ = model(L, ell, delta, geo, draws)
            pred, _ = readout(u[..., :case['k']], ell, case['rows'])
            errors += int((pred != case['info'][start:stop]).sum())
        ber = errors / float(case['frames'] * case['k'])
        out.append(dict(name=case['name'], score=-10. * math.log10(max(ber, 1e-10)),
                        errors=errors, frames=case['frames'], k=case['k']))
    return out


# ------------------------------------------------------------------ training
def train(arm, steps, out_path, device):
    torch.manual_seed(3701 + ARMS.index(arm))
    model = QAIA(arm).to(device)
    lr_t = torch.tensor(3e-3, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr_t, weight_decay=0.0, capturable=True, fused=True)
    tops = []
    for i, (n, rw) in enumerate(TRAIN_TOPOLOGIES):
        rows, c4 = make_rows(n, n // 2, rw, 37000 + i)
        tops.append((n, n // 2, rw, rows, make_geometry(rows, n, n // 2, rw, arm == 'NSym_DualQAIA', device)))
    cases = []
    for name, n, k, rw, snr, seed, v16 in CASES:
        case = make_case(n, k, rw, snr, seed, 500, device)
        case['name'] = name
        case['m'] = n - k
        case['v16'] = v16
        cases.append(case)
    nodes_of = lambda n, k: n if arm == 'NSym_DualQAIA' else k
    best = (-1e9, None, None)
    last = time.perf_counter()

    def save(metrics, update):
        nonlocal best
        mean = sum(x['score'] for x in metrics) / len(metrics)
        if mean > best[0]:
            best = (mean, update, metrics)
            doc = dict(arm=arm, updates=update, mean_score=mean, metrics=metrics,
                       state={k: v.detach().cpu().tolist() for k, v in model.state_dict().items()})
            out_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = out_path.with_suffix(out_path.suffix + '.tmp')
            tmp.write_text(json.dumps(doc, allow_nan=False, separators=(',', ':')), encoding='utf-8')
            os.replace(tmp, out_path)
        print(f'EVAL {arm} {update:4d} mean={mean:.4f} ' +
              ' '.join(f"{x['name']}={x['score']:.2f}" for x in metrics), flush=True)

    # Per-topology CUDA graphs sharing ONE memory pool (~10x faster, ~2 GB VRAM!)
    static_w = torch.tensor(W0, device=device, dtype=torch.float32)
    static_buf = {}
    train_graphs = {}
    graph_pool = torch.cuda.graphs.graph_pool_handle()

    def make_step_fn(slot):
        L_s, ell_s, delta_s, truth_s, draws_s, valid_s = static_buf[slot]
        geo = tops[slot][4]
        k_cur = geo['k']
        def step_fn():
            opt.zero_grad(set_to_none=False)
            _, traces = model(L_s, ell_s, delta_s, geo, draws_s, collect=SUP_STEPS, training=True)
            total = 0.
            for idx_w, tr in enumerate(traces):
                ber = hybrid(tr[..., :k_cur], truth_s)
                best_of = TAU_S * (math.log(TRACKS) - torch.logsumexp(-ber / TAU_S, dim=1))
                total = total + static_w[idx_w] * best_of
            last_u = traces[-1][..., :k_cur]
            ber_last = hybrid(last_u, truth_s)
            with torch.no_grad():
                hard = (last_u < 0).long()
                ll = exact_ll(hard, ell_s, geo['rows'])
                w_ml = torch.softmax(0.25 * (ll - ll.max(1, keepdim=True).values), 1)
            ml_aligned = (ber_last * w_ml).sum(1)
            loss = torch.log(1e-4 + ((total + 0.15 * ml_aligned) * valid_s).sum() / valid_s.sum().clamp_min(1))
            loss.backward()
            clip_grad_safe(model.parameters(), 2.0)
            opt.step()
            model.project()
            return loss.detach()
        return step_fn

    def mine_batch(slot, step_i):
        n, k, rw, rows_np, geo = tops[slot]
        L, ell, delta, truth, _ = t35channel(n, k, rows_np, POOL, 37000 + step_i * 13, device)
        draws = make_draws(L, nodes_of(n, k), n - k, 37000 + step_i * 17, arm)
        vals = []
        chunk = 24
        with torch.no_grad():
            for at in range(0, POOL, chunk):
                stop = min(POOL, at + chunk)
                tr_idx = torch.arange(at * TRACKS, stop * TRACKS, device=device)
                u_c, _ = model(L[at:stop], ell[at:stop], delta[at:stop], geo, select_draws(draws, tr_idx))
                vals.append(u_c[..., :k])
            u_all = torch.cat(vals, 0)
            pick, valid, _ = t35_mining(u_all, truth, ell, geo['rows'], BATCH)
        if int(valid.sum()) == 0:
            valid = torch.ones_like(valid)
        tracks = (pick[:, None] * TRACKS + torch.arange(TRACKS, device=device)).flatten()
        batch_t = (L[pick], ell[pick], delta[pick], truth[pick], select_draws(draws, tracks), valid)
        if slot not in static_buf:
            static_buf[slot] = (
                batch_t[0].clone(), batch_t[1].clone(), batch_t[2].clone(),
                batch_t[3].clone(), tuple(x.clone() for x in batch_t[4]), batch_t[5].clone(),
            )
        else:
            sb = static_buf[slot]
            for j in (0, 1, 2, 3, 5):
                sb[j].copy_(batch_t[j])
            for dst, src in zip(sb[4], batch_t[4]):
                dst.copy_(src)

    slot = 0
    for i in range(steps):
        if i % 4 == 0:
            slot = (i // 4) % len(tops)
            mine_batch(slot, i)
        lr_val = 1.5e-4 + 0.5 * (3e-3 - 1.5e-4) * (1. + math.cos(math.pi * i / max(1, steps - 1)))
        lr_t.fill_(lr_val)
        frac = i / max(1, steps - 1)
        f = 0.5 * (1. - math.cos(math.pi * min(1., max(0., frac))))
        static_w.copy_(torch.tensor([a + (b - a) * f for a, b in zip(W0, W1)], device=device))
        if slot not in train_graphs:
            train_graphs[slot] = capture_with_warm(make_step_fn(slot), pool=graph_pool)
        graph, loss_t = train_graphs[slot]
        graph.replay()
        if (i + 1) % 25 == 0:
            print(f'TRAIN {arm} {i+1:4d} loss={float(loss_t):.5f} {time.perf_counter()-last:.1f}s', flush=True)
            last = time.perf_counter()
        if (i + 1) % 300 == 0 or i + 1 == steps:
            save(eval_model(model, cases, device), i + 1)
    if best[1] is None:
        save(eval_model(model, cases, device), steps)
    print(f'DONE {arm} best={best[0]:.4f} at {best[1]} -> {out_path}', flush=True)


def t35channel(n, k, rows, frames, seed, device):
    import probe_t35 as t35
    t35.GPU = device
    return t35.channel(n, k, 5.8, 7.2, torch.as_tensor(rows, device=device), frames, seed)


def t35_mining(*args):
    import probe_t35 as t35
    return t35.mining(*args)


# ------------------------------------------------------------------ self-check
def _geo_dtype(geo, dtype):
    return {k: (v.to(dtype) if torch.is_tensor(v) and v.is_floating_point() else v)
            for k, v in geo.items()}


def gauge_check(arm, device, dtype):
    case = make_case(648, 324, 7, 6.0, 99000, 4, device)
    geo = case_geo(case, arm, device)
    m = case['n'] - case['k']
    full = arm == 'NSym_DualQAIA'
    nodes = case['n'] if full else case['k']
    c_info, c_full = case['info'], case['truth']
    sigma = torch.where(c_info > 0, -1., 1.).to(dtype)
    s_full = torch.where(c_full > 0, -1., 1.).to(dtype)
    pair = c_full.long().reshape(len(c_full), case['n'] // 2, 2)
    mask = 2 * pair[..., 0] + pair[..., 1]
    level = (torch.arange(4, device=device)[None, None, :] ^ mask[..., None]).long()
    e_flip = torch.gather(case['ell'].to(dtype), 2, level)
    model = QAIA(arm).to(device)
    with torch.no_grad():
        for value in model.p.values():
            value.add_(torch.randn_like(value) * 0.02)
        model.project()
    model = model.to(dtype)
    L = case['L'].to(dtype)
    ell = case['ell'].to(dtype)
    delta = case['delta'].to(dtype)
    geo = _geo_dtype(geo, dtype)
    draws = make_draws(case['L'], nodes, m, 12345, arm, dtype)
    si = (s_full if full else sigma).repeat_interleave(TRACKS, 0)
    sp = s_full[:, case['k']:].repeat_interleave(TRACKS, 0)
    u1, _ = model(L, ell, delta, geo, draws)
    u2, _ = model(s_full * L, e_flip, delta, geo, flip_draws(draws, si, sp))
    ref = (s_full if full else sigma)[:, None, :] * u1
    return float((u2 - ref).detach().abs().max())


@torch.no_grad()
def health_check(model, case, device):
    geo = case_geo(case, model.arm, device)
    nodes = case['n'] if model.arm == 'NSym_DualQAIA' else case['k']
    draws = make_draws(case['L'], nodes, case['n'] - case['k'], 4242, model.arm)
    u, _ = model(case['L'], case['ell'], case['delta'], geo, draws)
    ui = u[..., :case['k']]
    ber = float(((ui < 0) != case['info'][:, None, :]).to(torch.float32).mean())
    return dict(finite=bool(torch.isfinite(u).all()), ber=ber,
                mean_abs=float(ui.abs().mean()), mean_norm=float(ui.norm(dim=-1).mean()))


def check():
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device('cuda:0')
    print(f'GPU {torch.cuda.get_device_name(0)}  torch {torch.__version__}', flush=True)
    small = make_case(648, 324, 7, 6.0, 99000, 64, device)
    big = make_case(3888, 1944, 7, 6.0, 99009, BATCH, device)
    for arm in ARMS:
        model = QAIA(arm).to(device)
        g32 = gauge_check(arm, device, torch.float32)
        g64 = gauge_check(arm, device, torch.float64)
        health = health_check(model, small, device)
        opt = torch.optim.AdamW(model.parameters(), lr=torch.tensor(1e-3, device=device), capturable=True, fused=True)
        geo = case_geo(big, arm, device)
        nodes = big['n'] if arm == 'NSym_DualQAIA' else big['k']
        draws = make_draws(big['L'], nodes, big['n'] - big['k'], 5151, arm)
        def one():
            opt.zero_grad(set_to_none=False)
            u, _ = model(big['L'], big['ell'], big['delta'], geo, draws, collect=SUP_STEPS, training=True)
            loss = hybrid(u[..., :big['k']], big['info']).mean()
            loss.backward()
            clip_grad_safe(model.parameters(), 2.0)
            opt.step()
            model.project()
            return loss.detach()
        torch.cuda.reset_peak_memory_stats()
        g_cap, _ = capture_with_warm(one)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(4):
            g_cap.replay()
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 250.
        peak = torch.cuda.max_memory_allocated() / 1e9
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        finite = all(bool(torch.isfinite(g).all()) for g in grads)
        nonzero = any(float(g.abs().max()) > 0. for g in grads)
        print(f'CHECK {arm:18s} gauge32={g32:.2e} gauge64={g64:.2e} '
              f'finite={health["finite"]} ber={health["ber"]:.4f} '
              f'|u|={health["mean_abs"]:.2f} norm={health["mean_norm"]:.2f} '
              f'grad_finite={finite} grad_nonzero={nonzero} cg_ms={ms:.1f} peak={peak:.2f}GB', flush=True)
        assert g64 < 1e-9, f'{arm}: gauge64 check failed ({g64})'
        assert health['finite'] and 0.005 <= health['ber'] <= 0.30, f'{arm}: unhealthy initial dynamics'
        assert 0.5 <= health['mean_abs'] <= 60., f'{arm}: initial u magnitude out of range'
        assert finite and nonzero, f'{arm}: bad gradients'
        assert peak < 4.5, f'{arm}: peak VRAM {peak:.2f} GB'
        del g_cap, model, opt
        torch.cuda.empty_cache()
    print('CHECK PASS', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm', choices=ARMS)
    parser.add_argument('--steps', type=int, default=1600)
    parser.add_argument('--out', default='')
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--eval-v16', action='store_true', dest='eval_v16')
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    if args.check:
        check()
        return
    if args.eval_v16:
        print('Frozen V16 baseline from the brief:')
        for name, n, k, rw, snr, seed, v16 in CASES:
            print(f'{name:4s} n={n} k={k} rw={rw} snr={snr}  V16={v16:.2f}')
        return
    if not args.arm:
        parser.error('--arm is required unless --check or --eval-v16 is used')
    out = Path(args.out) if args.out else Path('weights') / f'v10_{args.arm}.json'
    train(args.arm, args.steps, out, torch.device('cuda:0'))


if __name__ == '__main__':
    main()

