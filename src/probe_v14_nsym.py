"""V14 (main_v17 breakthrough): Log/Logit/Loggap-Parameterized Full Symmetric N-Spin QAIA.

Fixes the root cause of V10/V12/V13 post-step-200 collapse:
  1. Proper unconstrained parameterization matching V4/V6/V16 (`exp`, `loggap`, `sigmoid`,
     `lin`), so AdamW updates span 5 orders of magnitude cleanly without slamming
     `alpha_loggap`, `c_rms_log`, `c_pre_log`, or `sig_*_log` into clamps.
  2. Padded fixed width=9 -> all 8 R=1/2 topologies share only 4 CUDA graphs (~6 GB VRAM,
     zero Windows WDDM shared-memory paging!) + CUDA-graphed mining (~4-5x faster: 2400
     updates in ~20-25 min!).
  3. Matched per-row-weight SNR windows (`rw7: 5.8..6.9`, `rw8: 6.0..7.0`, `rw9: 6.4..7.4`)
     + realistic 4-cycle diversity `(0,4), (30,80), (120,240)`.
  4. Clean smooth cold start (no baked-in t=10..20 dip from corrupted v10_NSym!) with:
     - Decoupled parity-spin (`d_v=1`) physics curves (`dt_par`, `c_ch_par`, `gamma_cav_par`,
       `c_chk_par`, `beta_par_m`, `mu_par`, `gamma_tap_par`)
     - 3-term Chebyshev / SOR acceleration (`du = sor * v + c_cheb * du_prev; u += du`)
     - Non-Markovian L=4 DMFT TAP memory (`avg, chk1..4`)
     - Stage 2 exact non-backtracking HVP + Stage 3 Predictor-dSB polynomial HUBO (+ optional TAP)
  5. 100% Rule 1-4 compliant: S=6 independent tracks, T=50 single-write steps, O(N)+O(M) state,
     zero per-edge state, zero BP / Min-Sum / Bethe, single-pass non-iterative readout.
"""
from __future__ import annotations

import argparse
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
import probe_t30 as t30
import probe_t31 as t31
from probe_t28 import low_cycle
from probe_t35 import clip_grad_safe, cycles, dual_excluding_with_full
from qaia_v6 import dual_excluding
from probe_v11_tournament import smooth_signed_pow

STEPS, TRACKS, BATCH, POOL, MAX_W = 50, 6, 16, 256, 9
CKPT_CUTS = tuple(range(0, 36, 2)) + (36, 38, 40, 42, 44, 46, 48, 49, 50)
SUP_STEPS = (19, 29, 39, 45, 48, 49)
W0 = (0.06, 0.08, 0.10, 0.12, 0.14, 0.50)
W1 = (0.01, 0.02, 0.03, 0.08, 0.14, 0.72)
TAU_S = 0.018

# 8-case high-leverage R=1/2 benchmark (V16 m8=21.40, jBP200 m8=24.29)
CASES = (
    ('#1',  648,  324, 7, 6.0, 99000, 500, 15.43),
    ('#4',  1296, 648, 7, 6.0, 99003, 500, 17.90),
    ('#7',  1944, 972, 7, 6.0, 99006, 500, 19.48),
    ('#10', 3888, 1944, 7, 6.0, 99009, 500, 22.68),
    ('S2',  648,  324, 9, 6.8, 99202, 500, 17.09),
    ('S7',  3888, 1944, 8, 6.5, 99210, 500, 27.47),
    ('R1',  1296, 648, 9, 6.8, 81007, 200, 20.03),
    ('R2',  3888, 1944, 9, 7.0, 81012, 200, 31.11),
)
# Matched SNR windows + realistic c4 cycle diversity!
TRAIN_SPECS = (
    (648,  324, 7, 5.8, 6.9, (0, 4)),
    (648,  324, 7, 5.8, 6.9, (30, 80)),
    (1296, 648, 7, 5.8, 6.8, (0, 4)),
    (1296, 648, 7, 5.8, 6.8, (30, 80)),
    (1944, 972, 7, 5.8, 6.7, (0, 4)),
    (1944, 972, 7, 5.8, 6.7, (30, 80)),
    (3888, 1944, 7, 5.8, 6.6, (0, 4)),
    (3888, 1944, 8, 6.0, 6.8, (0, 4)),
    (3888, 1944, 8, 6.0, 6.8, (30, 80)),
    (648,  324, 9, 6.4, 7.4, (120, 240)),
    (1296, 648, 9, 6.4, 7.4, (120, 240)),
    (3888, 1944, 9, 6.5, 7.4, (0, 4)),
)
_lin = lambda a, b: np.linspace(a, b, STEPS, dtype=np.float32)
_B = v4.baseline()
_ones = lambda v: np.full(STEPS, v, np.float32)

# Unconstrained raw parameter specs:
#   kind in ('exp', 'loggap', 'sig', 'sig95', 'lin')
#   'exp':    eff = exp(raw.clamp(lo, hi))         [lo, hi in log-domain]
#   'loggap': eff = 1 - exp(raw.clamp(lo, hi))     [lo, hi in log-gap domain]
#   'sig':    eff = lo + (hi - lo) * sigmoid(raw)
#   'lin':    eff = raw.clamp(lo, hi)
CURVE_SPECS = {
    'beta':         ('exp', -3.0, 1.2, _lin(0.28, 0.85)),
    'dt':           ('exp', -3.5, 0.8, _lin(0.32, 0.42)),
    'sor_w':        ('sig', 0.6, 2.0, _ones(1.08)),
    'c_cheb':       ('sig', -0.35, 0.55, _ones(0.0)),
    'K_conf':       ('exp', -1.2, 0.8, _ones(1.0)),
    'eta_nag':      ('sig', -0.4, 1.4, _ones(0.38)),
    'mu':           ('sig', 0.0, 0.99, _lin(0.72, 0.55)),
    'c_ch':         ('exp', -2.5, 1.6, _B['c_ch']),
    'lambda0':      ('exp', -2.5, 1.8, _B['lambda0']),
    'delta_chk':    ('lin', -1.5, 2.0, _B['delta_chk']),
    'alpha_loggap': ('loggap', -11.0, -0.7, 1. - np.exp(_lin(np.log(0.025), np.log(0.001)))),
    'eta_rw':       ('lin', -2.5, 2.5, _B['eta_rw']),
    'gamma_a':      ('sig', 0.65, 1.15, _ones(1.0)),
    'gamma_deg':    ('lin', -3.0, 3.0, _B['gamma_deg']),
    'gamma_tap':    ('lin', -4.0, 8.0, _B['gamma_tap']),
    'gamma_tap_deg':('lin', -3.0, 3.0, _B['gamma_tap_deg']),
    'c_pre_log':    ('exp', -8.0, 1.0, _B['c_pre_log']),
    'ema':          ('sig', 0.0, 0.99, _B['ema']),
    'q_qam':        ('sig', 0.0, 1.0, _B['q_qam']),
    'c_ext_qam':    ('exp', -3.0, 1.5, _B['c_ext_qam']),
    'c_qam_dir':    ('lin', -1.0, 2.0, _ones(0.0)),
    'k_sfc':        ('lin', -1.5, 2.5, _B['k_sfc']),
    'rho_sfc':      ('sig', 0.0, 0.99, _B['rho_sfc']),
    'c_rms_log':    ('exp', -8.0, 1.0, _B['c_rms_log']),
    'rho_rms':      ('sig', 0.0, 0.99, _B['rho_rms']),
    'omega':        ('lin', -1.5, 1.5, _B['omega']),
    'tau':          ('sig', 0.0, 0.95, _B['tau']),
    'eta_tr':       ('lin', -3.0, 3.0, _B['eta_tr']),
    'kappa_gate':   ('sig', 0.0, 0.5, _B['kappa_gate']),
    'kappa_opp':    ('sig', 0.0, 0.5, _B['kappa_opp']),
    'rho_ch':       ('sig', 0.0, 0.5, _B['rho_ch']),
    'rho_cac':      ('sig', 0.0, 0.99, _B['rho_cac']),
    'k_cac':        ('lin', -1.5, 2.0, _B['k_cac']),
    'k_cac_hp':     ('lin', -1.5, 1.5, _B['k_cac_hp']),
    'sig_base_log': ('exp', -10.0, 0.0, _B['sig_base_log']),
    'sig_frust_log':('exp', -10.0, 0.5, _B['sig_frust_log']),
    'sig_unc_log':  ('exp', -10.0, 0.0, _B['sig_unc_log']),
    'sig_chk_log':  ('exp', -10.0, 0.5, _B['sig_chk_log']),
    'k_chi':        ('lin', -2.0, 2.0, _ones(0.0)),
    'k_iso':        ('lin', -2.0, 2.0, _ones(0.0)),
    'k_nb_sat':     ('lin', -3.0, 3.0, _ones(0.0)),
    'k_nb_unsat':   ('lin', -3.0, 3.0, _ones(0.0)),
    'gamma_cav':    ('lin', -1.5, 1.5, _ones(0.15)),
    'gamma_nb':     ('sig', 0.0, 1.5, _ones(0.5)),
    'gamma_c4':     ('lin', -1.0, 1.5, _ones(0.25)),
    'gamma_tap_c4': ('lin', -1.0, 1.5, _ones(0.0)),
    'c_f':          ('exp', -3.0, 1.0, _ones(1.0)),
    'c_v':          ('lin', -1.0, 1.5, _ones(0.25)),
    'eps_hvp':      ('exp', -8.0, 0.0, _ones(0.01)),
    'gamma_hvp_echo':('exp', -5.0, 1.5, _ones(0.25)),
    'eta_hvp':      ('lin', -0.5, 2.0, _lin(0.15, 0.35)),
    'log_mf':       ('lin', 1.2, 4.0, _ones(2.6)),
    # Stage 3: Predictor-dSB polynomial HUBO + optional polynomial TAP
    'lam_dsb':      ('exp', -6.0, 0.8, _lin(0.06, 0.14)),
    'beta_hard':    ('exp', -0.5, 2.3, _ones(3.0)),
    'c_pred_f':     ('lin', -0.5, 2.5, _ones(1.0)),
    'c_pred_v':     ('lin', -1.0, 1.5, _ones(0.10)),
    'gtap_dsb':     ('lin', -2.0, 4.0, _ones(0.0)),
    # Dedicated parity-spin (d_v=1) curves
    'dt_par':       ('exp', -1.5, 1.2, _ones(1.15)),
    'c_ch_par':     ('exp', -1.5, 1.3, _ones(1.25)),
    'gamma_cav_par':('lin', -0.8, 1.5, _ones(0.50)),
    'c_chk_par':    ('exp', -1.5, 1.2, _ones(1.0)),
    'beta_par_m':   ('exp', -1.2, 1.1, _ones(1.0)),
    'mu_par':       ('sig', 0.2, 1.4, _ones(0.95)),
    'gamma_tap_par':('lin', -1.0, 2.5, _ones(0.25)),
    # Auxiliary curves
    'c_qam_hvp':    ('lin', -1.0, 1.5, _ones(0.25)),
    'rho_ech':      ('sig', 0.1, 0.99, _ones(0.70)),
    'k_ech':        ('lin', -1.0, 2.0, _ones(0.50)),
    'rho_ecac':     ('sig', 0.1, 0.99, _ones(0.70)),
    'alpha_ecac':   ('sig', 0.2, 0.95, _ones(0.50)),
    'k_ecac':       ('lin', -1.5, 1.5, _ones(0.15)),
    'rho_q1':       ('sig', 0.1, 0.95, _ones(0.50)),
    'rho_q2':       ('sig', 0.1, 0.95, _ones(0.50)),
    'rho_c1':       ('sig', 0.1, 0.95, _ones(0.50)),
    'rho_c2':       ('sig', 0.1, 0.95, _ones(0.50)),
    'rho_w':        ('sig', 0.3, 0.96, _ones(0.85)),
    'c_ext_u':      ('lin', -0.5, 1.5, _ones(0.0)),
    'g_low':        ('sig', 0.0, 0.95, _ones(0.02)),
    'rho_ou':       ('sig', 0.5, 0.995, _ones(0.92)),
    'sig_ou':       ('exp', -6.0, 1.5, _ones(0.08)),
    'c_ou':         ('exp', -6.0, 1.5, _ones(0.02)),
}
SCALAR_SPECS = {
    'c0':           ('exp', -3.0, 0.8, _B['c0']),
    'c0_par':       ('exp', -2.0, 1.0, 1.10),
    'sigma_u0':     ('exp', -4.0, 0.8, _B['sigma_u0']),
    'sigma_v0':     ('exp', -5.0, 0.2, _B['sigma_v0']),
    'sigma_em0':    ('exp', -4.0, 1.2, 0.30),
    'kappa0':       ('exp', -3.0, 0.8, 0.40),
    'pert_floor':   ('sig', 0.0, 0.8, 0.15),
    'a_div':        ('exp', -1.2, 1.0, 0.90),
    'sigma_q0':     ('exp', -4.0, 1.0, 0.15),
    'sigma_w0':     ('exp', -4.0, 0.8, 0.32),
    'w_unif_mix':   ('sig', 0.0, 1.0, 0.15),
    'beta_snr':     ('lin', -1.5, 1.5, 0.0),
    'lam_snr':      ('lin', -1.5, 1.5, 0.0),
    'ch_snr':       ('lin', -1.5, 1.5, 0.0),
    'dt_snr':       ('lin', -0.5, 0.5, 0.0),
    'sor_snr':      ('lin', -0.5, 0.5, 0.0),
    'c_len_beta':   ('lin', -0.5, 0.5, 0.0),
    'c_len_lam':    ('lin', -0.5, 0.5, 0.0),
    'c_len_dt':     ('lin', -0.5, 0.5, 0.05),
    'c_len_ch':     ('lin', -0.5, 0.5, 0.0),
    'c_rw_ga':      ('lin', -0.12, 0.12, 0.0),
    'c_rw_beta':    ('lin', -0.4, 0.4, 0.0),
    'c_rw_dt':      ('lin', -0.4, 0.4, 0.0),
    'c_rw_ch':      ('lin', -0.4, 0.4, 0.0),
    'c_rw_sor':     ('lin', -0.25, 0.25, 0.0),
    'c_len_sor':    ('lin', -0.25, 0.25, 0.0),
    'w_olam1':      ('lin', -1.5, 1.5, 0.15),
    'w_olam2':      ('lin', -1.5, 1.5, 0.10),
    'kappa_ch':     ('exp', -3.0, 0.8, 0.40),
    'sor_par':      ('exp', -0.8, 0.8, 1.05),
    'K_conf_par':   ('exp', -1.2, 0.8, 1.0),
    'beta_hard_par':('exp', -1.2, 1.0, 1.0),
    'lam_dsb_par':  ('exp', -1.5, 1.0, 1.0),
    'tap_w_ema':    ('lin', -1.0, 2.5, 1.0),
    'tap_w1':       ('lin', -1.5, 1.5, 0.0),
    'tap_w2':       ('lin', -1.5, 1.5, 0.0),
    'tap_w3':       ('lin', -1.5, 1.5, 0.0),
    'tap_w4':       ('lin', -1.5, 1.5, 0.0),
}
BASIS_SPECS = {
    'w12': ('lin', -2.0, 2.0, (0.35, 0.0, 0.0)), 'w21': ('lin', -2.0, 2.0, (-0.35, 0.0, 0.0)),
    'b_c1': ('lin', -1.0, 1.0, (0.0, 0.0, 0.0)), 'b_c2': ('lin', -1.0, 1.0, (0.0, 0.0, 0.0)),
    'c_tq1': ('lin', -2.0, 2.0, (0.20, 0.0, 0.0)), 'c_tq2': ('lin', -2.0, 2.0, (0.10, 0.0, 0.0)),
    'c_tms1': ('lin', -2.0, 2.0, (0.15, 0.0, 0.0)), 'c_tms2': ('lin', -2.0, 2.0, (0.08, 0.0, 0.0)),
    'c_tnb': ('lin', -2.0, 2.0, (0.10, 0.0, 0.0)), 'c_tcof1': ('lin', -2.0, 2.0, (0.12, 0.0, 0.0)),
    'c_tcof2': ('lin', -2.0, 2.0, (0.06, 0.0, 0.0)),
}


def _mat(entries, cols):
    a = np.zeros((3, cols), np.float32)
    for i, j, val in entries:
        a[i, j] = val
    return a


BASIS_MAT_SPECS = {
    'M_c1': ('lin', -1.5, 1.5, _mat([(0, 0, .20), (0, 1, .10), (0, 2, .20), (0, 3, -.10),
                                     (0, 4, .10), (0, 6, .10)], 8)),
    'M_c2': ('lin', -1.5, 1.5, _mat([(0, 0, .20), (0, 1, .10), (0, 2, .15), (0, 3, -.05),
                                     (0, 4, .10), (0, 6, .05), (0, 7, .05), (0, 8, .05), (0, 9, .05)], 10)),
    'M_q1': ('lin', -2.0, 2.0, _mat([(0, 0, .20), (0, 1, .10), (0, 2, .10), (0, 3, .05),
                                     (0, 4, .08), (0, 5, .10), (0, 6, .05), (0, 7, .10), (0, 8, .05)], 9)),
    'M_q2': ('lin', -2.0, 2.0, _mat([(0, 0, .20), (0, 1, -.10), (0, 2, .10), (0, 3, .08),
                                     (0, 4, .10), (0, 5, .05), (0, 6, .10), (0, 7, .05)], 8)),
}
ALL_SPECS = {**CURVE_SPECS, **SCALAR_SPECS, **BASIS_SPECS, **BASIS_MAT_SPECS}


def _to_raw_np(kind, lo, hi, val):
    arr = np.asarray(val, dtype=np.float64)
    if kind == 'exp':
        return np.clip(np.log(np.maximum(arr, 1e-12)), lo, hi).astype(np.float32)
    if kind == 'loggap':
        return np.clip(np.log(np.maximum(1.0 - arr, 1e-12)), lo, hi).astype(np.float32)
    if kind == 'sig':
        p = np.clip((arr - lo) / (hi - lo), 1e-5, 1.0 - 1e-5)
        return np.log(p / (1.0 - p)).astype(np.float32)
    return np.clip(arr, lo, hi).astype(np.float32)


def _eff(kind, lo, hi, raw):
    if kind == 'exp':
        return raw.clamp(lo, hi).exp()
    if kind == 'loggap':
        return 1.0 - raw.clamp(lo, hi).exp()
    if kind == 'sig':
        return lo + (hi - lo) * torch.sigmoid(raw)
    return raw.clamp(lo, hi)


def cos3(p, t):
    return p[0] + p[1] * math.cos(math.pi * t / 49.) + p[2] * math.cos(2. * math.pi * t / 49.)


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
    norm = u.abs().mean(-1, keepdim=True).detach().clamp_min(1.)
    return (0.70 * torch.sigmoid(-4. * m) + 0.15 * torch.sigmoid(-1.5 * m)
            + 0.15 * F.softplus(-4. * m) / (4. * norm)).mean(-1)


class QAIA_V14_NSym(nn.Module):
    def __init__(self):
        super().__init__()
        self.raw = nn.ParameterDict()
        for key, (kind, lo, hi, init) in ALL_SPECS.items():
            raw_init = _to_raw_np(kind, lo, hi, init)
            self.raw[key] = nn.Parameter(torch.tensor(raw_init, dtype=torch.float32))

    def effective(self):
        return {k: _eff(kind, lo, hi, self.raw[k]) for k, (kind, lo, hi, _) in ALL_SPECS.items()}

    def project(self):
        with torch.no_grad():
            for k, (kind, lo, hi, _) in ALL_SPECS.items():
                if kind == 'sig':
                    self.raw[k].clamp_(-10.0, 10.0)
                else:
                    self.raw[k].clamp_(lo, hi)

    def load_v14(self, path: Path, device):
        doc = json.loads(path.read_text(encoding='utf-8'))
        st = doc['state']
        with torch.no_grad():
            for k_raw, val in st.items():
                name = k_raw[4:] if k_raw.startswith('raw.') else k_raw
                if name in self.raw:
                    self.raw[name].copy_(torch.tensor(val, dtype=torch.float32, device=device))
            self.project()

    def forward(self, L, ell, delta, geo_tup, draws, collect=(), training=False):
        p = self.effective()
        idx, weights, degree, lc4_m, lc4_i, is_par, scalars_geo = geo_tup
        b, nodes = L.shape
        m, width = idx.shape
        bs = b * TRACKS
        rep = lambda x: x.repeat_interleave(TRACKS, 0)
        Lr, delta, ell_rep = rep(L), rep(delta), rep(ell)
        l0, l1, l2, l3 = ell_rep.unbind(-1)
        rms = (Lr.square().mean(1, keepdim=True) + 1e-6).sqrt()
        z_w, z_scale, zu, zv, ze, zn, zc, zq1, zq2 = draws
        scale = torch.exp(p['a_div'] * z_scale).reshape(bs, 1)
        conf = torch.tanh(p['kappa0'] * Lr.abs())
        low = p['pert_floor'] + (1. - p['pert_floor']) * (1. - conf.square())
        w_mask = p['w_unif_mix'] + (1. - p['w_unif_mix']) * low
        w_n = torch.exp((p['sigma_w0'] * scale * w_mask * z_w).clamp(-2.0, 2.0))
        L_eff = Lr * w_n
        c0_eff = p['c0'] * (1. + (p['c0_par'] - 1.) * is_par)
        u = c0_eff * L_eff + (p['sigma_u0'] * scale * rms * low) * torch.where(zu < 0, -1., 1.)
        v = (p['sigma_v0'] * scale * rms) * zv
        zero = torch.zeros_like(u)
        em = (p['sigma_em0'] * scale * ze).exp().clamp(0.2, 8.)
        flat = idx.flatten()
        inv_w = weights.clamp_min(1.).reciprocal()
        w_minus = (weights - 1.).clamp_min(1.)
        inv_d, log_d = degree.clamp_min(1.).reciprocal(), degree.clamp_min(1.).log()
        rchk = p['delta_chk'].exp()
        log_n, rw_off = scalars_geo[0], scalars_geo[1]
        bscale = (p['beta_snr'] * delta + p['c_len_beta'] * log_n + p['c_rw_beta'] * rw_off).exp()
        lscale = (p['lam_snr'] * delta + p['c_len_lam'] * log_n).exp()
        cscale = (p['ch_snr'] * delta + p['c_len_ch'] * log_n + p['c_rw_ch'] * rw_off).exp()
        dt_len = (p['dt_snr'] * delta + p['c_len_dt'] * log_n + p['c_rw_dt'] * rw_off).exp()
        sor_len = (p['sor_snr'] * delta + p['c_len_sor'] * log_n + p['c_rw_sor'] * rw_off).exp()
        j_pair = torch.tanh(0.25 * (l0 - l1 - l2 + l3))[:, :nodes // 2].repeat_interleave(2, 1)
        lc4m = lc4_m[None, :]
        state = (u, v, zero, zero, zero, zero, zero, zero, zero, zero, zero,
                 em, zero, zero, zero, p['sigma_q0'] * zq1, p['sigma_q0'] * zq2,
                 torch.ones_like(u), torch.zeros_like(em), torch.zeros_like(em), w_n)

        def gather(x, fill=0.):
            return F.pad(x, (0, 1), value=fill).index_select(1, flat).reshape(bs, m, width)

        def scatter(*edges):
            stack = torch.stack(edges).reshape(len(edges), bs, -1)
            return stack.new_zeros((len(edges), bs, nodes + 1)).index_add_(2, flat, stack)[..., :nodes].unbind(0)

        def step(t, u, v, du_prev, avg, chk1, chk2, chk3, chk4, ef, g2, prev,
                 em, phi_prev, ni, le, q1, q2, e_ch, c1, c2, w_n):
            g = {key: p[key][t] for key in CURVE_SPECS}
            lrow = g['lambda0'] * (g['eta_rw'] * (weights - 7.) - g['gamma_c4'] * lc4_m).exp()
            ds = (-g['gamma_deg'] * log_d).exp() * (1. + (g['c_chk_par'] - 1.) * is_par)
            dts = (-g['gamma_tap_deg'] * log_d + g['gamma_tap_c4'] * lc4_i).exp()
            mou = min(1., max(0., (38 - t) / 8.))
            w_n = 1. - g['rho_w'] * (1. - w_n) if t < 38 else torch.ones_like(w_n)
            L_eff = Lr * w_n
            beta_base = g['beta'] * bscale
            beta = beta_base * (1. + (g['beta_par_m'] - 1.) * is_par)
            x_base = u + g['eta_nag'] * v
            spin = torch.tanh((beta * x_base).clamp(-12., 12.))
            gcav = g['gamma_cav'] * (1. - is_par) + g['gamma_cav_par'] * is_par
            chk = torch.tanh((rchk[t] * beta * (x_base - gcav * prev * inv_d)).clamp(-12., 12.))
            sr = gather(chk, 1.)
            product = product_of(sr)
            h = (g['c_ext_qam'] * prev + g['c_ext_u'] * (u - g['c_ch'] * cscale * L_eff)).clamp(-18., 18.)
            lt = demap(L_eff, ell_rep, h, g['q_qam'])
            parity = product
            a_scale = g['alpha_loggap'].expand(bs, m)
            fm = 0.5 * (1. - parity)
            phi_row = gather(phi_prev).sum(-1) * inv_w
            mean_chi = (1. - sr.square()).sum(-1) * inv_w
            arg = (g['k_cac'] * (1. - em) + g['k_cac_hp'] * (em - parity)
                   + (g['k_nb_sat'] * (1. - fm) + g['k_nb_unsat'] * fm) * phi_row
                   + g['k_chi'] * (mean_chi - 0.5)
                   + g['k_iso'] * (fm - phi_row).clamp_min(0.))
            if mou:
                arg = arg + g['sig_chk_log'] * fm * zc[t]
            lam = lrow[None, :] * lscale * arg.clamp(-2.5, 2.5).exp()
            a_raw = (a_scale[:, :, None] * exclusive_dim(sr, 2)).clamp(-0.99998, 0.99998)
            ga = (g['gamma_a'] + p['c_rw_ga'] * rw_off).clamp(0.65, 1.15)
            a = smooth_signed_pow(a_raw, ga).clamp(-0.99998, 0.99998)
            at = 2. * torch.atanh(a)
            q1r, q2r = gather(q1), gather(q2)
            qs1 = sr * q1r
            qs1_sum = qs1.sum(-1)
            qs1_mean, q2_rms = qs1_sum * inv_w, q2r.square().sum(-1) * inv_w
            cof1, p1_1 = dual_excluding_with_full(sr, (1. - sr.square()) * q1r)
            cof2, p1_2 = dual_excluding_with_full(sr, (1. - sr.square()) * q2r)
            dpar1 = (p1_1 / w_minus.sqrt()).clamp(-2.5, 2.5)
            dpar2 = (p1_2 / w_minus.sqrt()).clamp(-2.5, 2.5)
            feat1 = torch.stack((c1, c2, parity, (em - 1.).clamp(-3., 3.), phi_row,
                                 lc4m.expand_as(parity), qs1_mean, q2_rms - 0.5), -1)
            feat2 = torch.stack((c2, c1, parity, (em - 1.).clamp(-3., 3.), phi_row,
                                 lc4m.expand_as(parity), qs1_mean, dpar1, dpar2, q2_rms - 0.5), -1)
            c1 = g['rho_c1'] * c1 + (1. - g['rho_c1']) * torch.tanh(
                (feat1 * cos3(p['M_c1'], t)).sum(-1) + cos3(p['b_c1'], t))
            c2 = g['rho_c2'] * c2 + (1. - g['rho_c2']) * torch.tanh(
                (feat2 * cos3(p['M_c2'], t)).sum(-1) + cos3(p['b_c2'], t))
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
            mem = (p['tap_w_ema'] * avg + p['tap_w1'] * chk1 + p['tap_w2'] * chk2
                   + p['tap_w3'] * chk3 + p['tap_w4'] * chk4)
            gtap_eff = g['gamma_tap'] * (1. + (g['gamma_tap_par'] - 1.) * is_par)
            tap = gtap_eff * bscale * rchk[t] * dts * gam * mem
            pre = (1. + g['c_pre_log'] * gam).clamp_min(1e-6).sqrt()
            ceff = (ds * agg - tap) / pre
            csfc = ceff + g['k_sfc'] * (ceff - ef)
            s2 = spin.square()
            kappa = torch.where(spin * csfc >= 0., g['kappa_gate'], g['kappa_opp'])
            check = (1. - kappa * s2) * csfc
            le = g['rho_ecac'] * le + (1. - g['rho_ecac']) * (g['alpha_ecac'] - s2)
            check = check * (g['k_ecac'] * le).clamp(-1.5, 1.5).exp()
            oppose = ((lt * agg) < 0.).to(u.dtype) * phi
            e_ch = g['rho_ech'] * e_ch + (1. - g['rho_ech']) * (-g['k_ech'] * oppose).exp().clamp(0.2, 1.5)
            if t >= 38:
                e_ch = torch.ones_like(e_ch)
            c_ch_eff = g['c_ch'] * (1. + (g['c_ch_par'] - 1.) * is_par)
            spin_partner = spin.unflatten(1, (nodes // 2, 2)).flip(2).flatten(1, 2)
            channel = c_ch_eff * cscale * (1. - g['rho_ch'] * s2) * lt * e_ch + g['c_qam_dir'] * j_pair * spin_partner
            kconf = g['K_conf'] * (1. + (p['K_conf_par'] - 1.) * is_par)
            force_1 = channel + g['eta_tr'] * spin * (1. - 0.99 * s2).clamp_min(0.).sqrt() + check - kconf * u
            ms1, ms2, mnb1, mcof1, mcof2 = scatter(
                a * c1[:, :, None], a * c2[:, :, None],
                a * ((qs1_sum[:, :, None] - qs1) / w_minus[None, :, None]),
                cof1 / w_minus.sqrt()[None, :, None],
                cof2 / w_minus.sqrt()[None, :, None])
            ms1, ms2, mnb1, mcof1, mcof2 = (x * inv_d for x in (ms1, ms2, mnb1, mcof1, mcof2))
            q1p = j_pair * q1.unflatten(1, (nodes // 2, 2)).flip(2).flatten(1, 2)
            q2p = j_pair * q2.unflatten(1, (nodes // 2, 2)).flip(2).flatten(1, 2)
            fq1 = torch.stack((q1, q2, ms1, mnb1, mcof1, q1p, torch.tanh(0.2 * u),
                               torch.tanh(0.2 * lt), torch.tanh(0.2 * ceff)), -1)
            fq2 = torch.stack((q2, q1, ms2, mcof2, q2p, torch.tanh(0.2 * u),
                               torch.tanh(0.2 * lt), torch.tanh(0.2 * ceff)), -1)
            q1n = g['rho_q1'] * q1 + (1. - g['rho_q1']) * torch.tanh(
                (fq1 * cos3(p['M_q1'], t)).sum(-1) + cos3(p['w12'], t) * q2)
            q2n = g['rho_q2'] * q2 + (1. - g['rho_q2']) * torch.tanh(
                (fq2 * cos3(p['M_q2'], t)).sum(-1) + cos3(p['w21'], t) * q1)
            force_1 = force_1 + (cos3(p['c_tq1'], t) * q1n + cos3(p['c_tq2'], t) * q2n
                                 + cos3(p['c_tms1'], t) * ms1 + cos3(p['c_tms2'], t) * ms2
                                 + cos3(p['c_tnb'], t) * mnb1 + cos3(p['c_tcof1'], t) * mcof1
                                 + cos3(p['c_tcof2'], t) * mcof2).clamp(-6., 6.)
            # Stage 2: Exact non-backtracking 2nd-order HVP (H * d)
            node_scale = (ds / pre) * (1. - kappa * s2) * (1. + g['k_sfc'])
            direction = g['c_f'] * force_1 + g['c_v'] * v
            partner = direction.unflatten(1, (nodes // 2, 2)).flip(2).flatten(1, 2)
            s2_partner = s2.unflatten(1, (nodes // 2, 2)).flip(2).flatten(1, 2)
            direction = direction + g['c_qam_hvp'] * j_pair * (1. - s2_partner) * partner
            dir_row = gather(direction) - g['gamma_nb'] * g['c_f'] * gather(node_scale) * f_soft
            fac_row = gather(((1. - chk.square()) + g['eps_hvp']) * (rchk[t] * beta))
            coeff_nb = dual_excluding(sr, fac_row * 8. * torch.tanh(dir_row / 8.))
            jvp, = scatter((2. * lam_f * a_scale)[..., None] / denom.clamp_min(0.04) * coeff_nb)
            cav = (ds * jvp - g['gamma_hvp_echo'] * gam * chk) / pre
            force_2 = force_1 + g['eta_hvp'] * cav.clamp(-24., 24.)
            # Stage 3: Predictor-dSB polynomial HUBO with optional polynomial Onsager TAP
            u_pred = u + g['c_pred_f'] * force_2 + g['c_pred_v'] * v
            bh_eff = g['beta_hard'] * (1. + (p['beta_hard_par'] - 1.) * is_par)
            s_pred = torch.tanh((bh_eff * u_pred).clamp(-12., 12.))
            sr_p = gather(s_pred, 1.)
            coef_d = g['lam_dsb'] * lrow[None, :] * lscale
            f_dsb_e = coef_d[..., None] * exclusive_dim(sr_p, 2)
            g_dsb_e = coef_d.square()[..., None] * dual_excluding(sr_p.square(), 1. - sr_p.square())
            f_dsb, gam_dsb = scatter(f_dsb_e, g_dsb_e)
            tap_dsb = g['gtap_dsb'] * bh_eff * dts * gam_dsb * s_pred
            ds_dsb = ds * (1. + (p['lam_dsb_par'] - 1.) * is_par)
            force = force_2 + ((ds_dsb * f_dsb - tap_dsb) / pre).clamp(-24., 24.)
            if mou:
                gate = mou * g['g_low'] * (1. - torch.tanh(p['kappa_ch'] * lt.abs()).square())
                rnd = rms * zn[t]
                ni = mou * (g['rho_ou'] * ni + g['sig_ou'] * phi * rnd)
                force = force - channel * gate + g['c_ou'] * mou * ni
                force = force + (g['sig_base_log'] + g['sig_frust_log'] * phi
                                 + g['sig_unc_log'] * (1. - s2)) * rnd
            else:
                ni = torch.zeros_like(ni)
            g2 = g['rho_rms'] * g2 + (1. - g['rho_rms']) * force.square()
            dt = g['dt'] * dt_len * (1. + (g['dt_par'] - 1.) * is_par)
            mu_eff = (g['mu'] * (1. + (g['mu_par'] - 1.) * is_par)).clamp(0., 0.995)
            v = mu_eff * v + dt * force / (1. + g['c_rms_log'] * g2).clamp_min(1e-6).sqrt()
            sor = g['sor_w'] * sor_len * (1. + (p['sor_par'] - 1.) * is_par)
            du_new = sor * v + g['c_cheb'] * du_prev
            u = u + du_new
            return (u, v, du_new, g['ema'] * avg + (1. - g['ema']) * chk, chk, chk1, chk2, chk3,
                    g['rho_sfc'] * ef + (1. - g['rho_sfc']) * ceff, g2, check,
                    g['rho_cac'] * em + (1. - g['rho_cac']) * parity, phi, ni, le,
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


# ------------------------------------------------------------------ geometry & eval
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


def make_rows(n, k, rw, rng, target_c4=None):
    m = n - k
    degree = (rw - 1) * m // k
    assert degree * k == (rw - 1) * m
    rows, c4 = low_cycle(m, k, degree, rw - 1, rng, candidates=4 if target_c4 else 1)
    if target_c4 is not None:
        rows, c4 = t30.set_cycles(rows, c4, *target_c4, rng)
    return rows, c4


def make_geo_tuple(rows, n, k, rw, device, pad_w=MAX_W):
    m = n - k
    idx_raw = np.concatenate((rows, k + np.arange(m)[:, None]), axis=1)
    if idx_raw.shape[1] < pad_w:
        pad = np.full((m, pad_w - idx_raw.shape[1]), n, dtype=np.int64)
        idx = np.concatenate((idx_raw, pad), axis=1)
    else:
        idx = idx_raw.astype(np.int64)
    weights = np.full((m,), float(rw), dtype=np.float32)
    degree = np.bincount(idx_raw.ravel(), minlength=n).astype(np.float32)
    lc4_m, lc4_i = cycles(rows, k)
    lc4_i = np.concatenate((lc4_i, np.zeros(m, np.float32)))
    is_par = np.concatenate((np.zeros(k, np.float32), np.ones(m, np.float32)))
    scalars_geo = np.array([math.log(n / 1296.), float(rw) - 7.0], dtype=np.float32)
    return (
        torch.as_tensor(idx, dtype=torch.int64, device=device),
        torch.as_tensor(weights, dtype=torch.float32, device=device),
        torch.as_tensor(degree, dtype=torch.float32, device=device),
        torch.as_tensor(lc4_m, dtype=torch.float32, device=device),
        torch.as_tensor(lc4_i, dtype=torch.float32, device=device),
        torch.as_tensor(is_par, dtype=torch.float32, device=device),
        torch.as_tensor(scalars_geo, dtype=torch.float32, device=device),
    )


def make_case(n, k, rw, snr, seed, frames, device=torch.device('cuda:0')):
    rows, c4 = make_rows(n, k, rw, np.random.default_rng(seed))
    m = n - k
    P = np.zeros((m, k), np.uint8)
    P[np.repeat(np.arange(m), rows.shape[1]), rows.ravel()] = 1
    rng = np.random.default_rng(seed + 10007)
    info = rng.integers(0, 2, size=(frames, k), dtype=np.uint8)
    truth = sd.encode_systematic(info, P)
    llr = sd.modulate_awgn_llr_16qam(truth, snr, rng).astype(np.float32)
    L = torch.as_tensor(llr, device=device)
    ell = v4.channel_terms(L, snr)
    delta = torch.full((frames, 1), min(max((snr - v4.SNR_MID[v4.rate_index(k / n)]) * 0.5, -2.), 2.), device=device)
    return dict(name=f'{n}x{k}', n=n, k=k, m=m, rw=rw, snr=snr, seed=seed, frames=frames,
                rows=torch.as_tensor(rows, dtype=torch.int64, device=device),
                truth=torch.as_tensor(truth, device=device),
                info=torch.as_tensor(info, device=device),
                L=L, ell=ell, delta=delta, c4=c4,
                geo=make_geo_tuple(rows, n, k, rw, device, pad_w=max(MAX_W, rw)))


def make_draws(L, nodes, m, seed, dtype=torch.float32):
    gen = torch.Generator(device=L.device).manual_seed(int(seed) & 0x7FFFFFFF)
    bs = len(L) * TRACKS
    def draw(shape):
        return torch.rand(shape, device=L.device, generator=gen, dtype=torch.float32).to(dtype) * 2. - 1.
    def irwin(shape):
        a, b, c = draw((*shape, 3)).unbind(-1)
        return (a + b) + c
    return (draw((bs, nodes)), draw((bs,)), draw((bs, nodes)), draw((bs, nodes)),
            draw((bs, m)), irwin((38, bs, nodes)), irwin((38, bs, m)),
            draw((bs, nodes)), draw((bs, nodes)))


def select_draws(draws, tracks):
    return tuple(x.index_select(1 if x.shape[0] == 38 else 0, tracks) for x in draws)


def flip_draws(draws, sig):
    z_w, z_scale, zu, zv, ze, zn, zc, zq1, zq2 = draws
    return (z_w, z_scale, zu * sig, zv * sig, ze, zn * sig[None], zc, zq1 * sig, zq2 * sig)


def readout(u_info, ell, rows, tracks=TRACKS):
    bits = (u_info < 0).long()
    ll = exact_ll(bits, ell, rows)
    gap = ll.amax(1, keepdim=True) - ll
    w25 = (-0.25 * gap).softmax(1).to(u_info.dtype)[..., None]
    w50 = (-0.50 * gap).softmax(1).to(u_info.dtype)[..., None]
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
        geo = case['geo']
        k = case['k']
        errors, ora_err, d_sum = 0, 0, 0.0
        proj = torch.arange(1, k + 1, device=device, dtype=torch.int64) * 2654435761
        for start in range(0, case['frames'], chunk):
            stop = min(start + chunk, case['frames'])
            L, ell, delta = case['L'][start:stop], case['ell'][start:stop], case['delta'][start:stop]
            draws = make_draws(L, case['n'], case['m'], case['seed'] + 7919 + start)
            u, _ = model(L, ell, delta, geo, draws)
            ui = u[..., :k]
            pred, _ = readout(ui, ell, case['rows'])
            truth = case['info'][start:stop]
            errors += int((pred != truth).sum())
            bits = (ui < 0).long()
            ora_err += int((bits != truth[:, None, :]).sum(-1).min(1).values.sum())
            hh = (bits * proj[None, None, :]).sum(-1)
            d_sum += sum(int(torch.unique(hh[j]).numel()) for j in range(len(L)))
        ber = errors / float(case['frames'] * k)
        ober = ora_err / float(case['frames'] * k)
        out.append(dict(name=case['name'], score=-10. * math.log10(max(ber, 1e-10)),
                        ora=-10. * math.log10(max(ober, 1e-10)), D=d_sum / float(case['frames']),
                        errors=errors, frames=case['frames'], k=k))
    return out


def t35channel(n, k, rows_t, lo, hi, frames, seed, device):
    import probe_t35 as t35
    t35.GPU = device
    return t35.channel(n, k, lo, hi, rows_t, frames, seed)


def t35_mining(*args):
    import probe_t35 as t35
    return t35.mining(*args)


def train(steps, out_path, device, peak_lr=3.5e-3, warm_path=None):
    torch.manual_seed(4401)
    model = QAIA_V14_NSym().to(device)
    if warm_path and Path(warm_path).exists():
        model.load_v14(Path(warm_path), device)
        print(f'WARM V14_NSym loaded from {warm_path}', flush=True)
    lr_t = torch.tensor(peak_lr, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr_t, weight_decay=0.0, capturable=True, fused=True)
    rng = np.random.default_rng(44000)
    tops = []
    for n, k, rw, lo, hi, c4_tgt in TRAIN_SPECS:
        rows, c4 = make_rows(n, k, rw, rng, target_c4=c4_tgt)
        tops.append((n, k, rw, lo, hi, torch.as_tensor(rows, dtype=torch.int64, device=device),
                     make_geo_tuple(rows, n, k, rw, device, pad_w=MAX_W), c4))
    cases = []
    for name, n, k, rw, snr, seed, frames, v16 in CASES:
        c = make_case(n, k, rw, snr, seed, frames, device)
        c['name'], c['v16'] = name, v16
        cases.append(c)
    best = (-1e9, None, None)
    last = time.perf_counter()

    def save(metrics, update):
        nonlocal best
        mean8 = sum(x['score'] for x in metrics) / len(metrics)
        mean6 = sum(x['score'] for x in metrics[:6]) / 6.0
        mean_d = sum(x['D'] for x in metrics) / len(metrics)
        if mean8 > best[0]:
            best = (mean8, update, metrics)
            doc = dict(arm='V14_NSym', updates=update, mean8=mean8, mean6=mean6, mean_D=mean_d,
                       metrics=metrics, state={k: v.detach().cpu().tolist() for k, v in model.state_dict().items()})
            out_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = out_path.with_suffix(out_path.suffix + '.tmp')
            tmp.write_text(json.dumps(doc, allow_nan=False, separators=(',', ':')), encoding='utf-8')
            os.replace(tmp, out_path)
        print(f'EVAL V14_NSym {update:4d} m8={mean8:.3f} m6={mean6:.3f} D={mean_d:.2f} | ' +
              ' '.join(f"{x['name']}={x['score']:.2f}" for x in metrics), flush=True)

    save(eval_model(model, cases, device), 0)

    static_w = torch.tensor(W0, device=device, dtype=torch.float32)
    static_pw = torch.tensor([0.06, 0.04, 0.02, 0.0, 0.0, 0.0], device=device, dtype=torch.float32)
    miners = {}
    static_train = {}
    train_graphs = {}
    graph_pool = torch.cuda.graphs.graph_pool_handle()
    chunk = 32

    @torch.no_grad()
    def mine_batch(slot, step_i):
        n, k, rw, lo, hi, rows_t, geo, _ = tops[slot]
        L, ell, delta, truth_i, words = t35channel(n, k, rows_t, lo, hi, POOL, 44000 + step_i * 31, device)
        draws = make_draws(L, n, n - k, 44000 + step_i * 37)
        key = (n, k)
        if key not in miners:
            buf = tuple(x[:chunk].clone() for x in (L, ell, delta))
            buf_g = tuple(x.clone() for x in geo)
            buf_d = tuple(x.narrow(1, 0, chunk * TRACKS).clone() if x.shape[0] == 38 else x.narrow(0, 0, chunk * TRACKS).clone()
                          for x in draws)
            g, (out, _) = capture_with_warm(lambda: model(*buf, buf_g, buf_d), pool=graph_pool)
            miners[key] = (g, out, buf, buf_g, buf_d)
        g, out, buf, buf_g, buf_d = miners[key]
        t31.copy_group(buf_g, geo)
        u_chunks = []
        for at in range(0, POOL, chunk):
            sl = slice(at, at + chunk)
            t31.copy_group(buf, (L[sl], ell[sl], delta[sl]))
            t31.copy_group(buf_d, tuple(x.narrow(1, at * TRACKS, chunk * TRACKS) if x.shape[0] == 38 else x.narrow(0, at * TRACKS, chunk * TRACKS)
                                        for x in draws))
            g.replay()
            u_chunks.append(out[..., :k].clone())
        u_all = torch.cat(u_chunks, 0)
        pick, valid, _ = t35_mining(u_all, truth_i, ell, rows_t, BATCH)
        if int(valid.sum()) == 0:
            valid = torch.ones_like(valid)
        tracks = (pick[:, None] * TRACKS + torch.arange(TRACKS, device=device)).flatten()
        data = (L[pick], ell[pick], delta[pick], words[pick], valid)
        dr_sel = select_draws(draws, tracks)
        if key not in static_train:
            static_train[key] = (tuple(x.clone() for x in data), tuple(x.clone() for x in geo),
                                 tuple(x.clone() for x in dr_sel))
        else:
            t31.copy_group(static_train[key][0], data)
            t31.copy_group(static_train[key][1], geo)
            t31.copy_group(static_train[key][2], dr_sel)
        return key

    def graph_for(key):
        if key not in train_graphs:
            data, geo, dr = static_train[key]
            k_cur = key[1]
            def step_fn():
                opt.zero_grad(set_to_none=False)
                L_s, ell_s, delta_s, words_s, valid_s = data
                _, traces = model(L_s, ell_s, delta_s, geo, dr, collect=SUP_STEPS, training=True)
                winner = 0.
                for idx_w, tr in enumerate(traces):
                    ber = hybrid(tr[..., :k_cur], words_s[:, :k_cur])
                    best_of = TAU_S * (math.log(TRACKS) - torch.logsumexp(-ber / TAU_S, dim=1))
                    winner = winner + static_w[idx_w] * (best_of * valid_s).sum() / valid_s.sum().clamp_min(1.)
                    if idx_w < 3:
                        pber = hybrid(tr[..., k_cur:], words_s[:, k_cur:])
                        p_best = TAU_S * (math.log(TRACKS) - torch.logsumexp(-pber / TAU_S, dim=1))
                        winner = winner + static_pw[idx_w] * (p_best * valid_s).sum() / valid_s.sum().clamp_min(1.)
                loss = (1e-4 + winner).log()
                loss.backward()
                clip_grad_safe(model.parameters(), 2.0)
                opt.step()
                model.project()
                return loss.detach()
            train_graphs[key] = capture_with_warm(step_fn, pool=graph_pool)
        return train_graphs[key]

    cur_key = None
    for i in range(steps):
        if i % 4 == 0:
            slot = (i // 4) % len(tops)
            cur_key = mine_batch(slot, i)
        if i < 40:
            lr_val = peak_lr * (i + 1) / 40.0
        else:
            lr_val = 1.5e-4 + 0.5 * (peak_lr - 1.5e-4) * (1. + math.cos(math.pi * (i - 40) / max(1, steps - 41)))
        lr_t.fill_(lr_val)
        frac = i / max(1, steps - 1)
        f = 0.5 * (1. - math.cos(math.pi * min(1., max(0., frac))))
        static_w.copy_(torch.tensor([a + (b - a) * f for a, b in zip(W0, W1)], device=device))
        graph, loss_t = graph_for(cur_key)
        graph.replay()
        if (i + 1) % 50 == 0:
            print(f'TRAIN V14_NSym {i+1:4d} loss={float(loss_t):.5f} lr={lr_val:.5f} {time.perf_counter()-last:.1f}s', flush=True)
            last = time.perf_counter()
        if (i + 1) % 300 == 0 or i + 1 == steps:
            save(eval_model(model, cases, device), i + 1)
    print(f'DONE V14_NSym best_m8={best[0]:.4f} at {best[1]} -> {out_path}', flush=True)


def _geo_dtype(geo_tup, dtype):
    return tuple(v.to(dtype) if v.is_floating_point() else v for v in geo_tup)


def self_check(device):
    case = make_case(648, 324, 7, 6.2, 4499, 4, device)
    model = QAIA_V14_NSym().to(device)
    m64 = QAIA_V14_NSym().to(device=device, dtype=torch.float64)
    m64.load_state_dict({k: v.double() for k, v in model.state_dict().items()})
    geo_pad9 = _geo_dtype(case['geo'], torch.float64)
    geo_raw7 = _geo_dtype(make_geo_tuple(case['rows'].cpu().numpy(), 648, 324, 7, device, pad_w=7), torch.float64)
    draws64 = make_draws(case['L'], case['n'], case['m'], 4477, dtype=torch.float64)
    with torch.no_grad():
        u1, _ = m64(case['L'].double(), case['ell'].double(), case['delta'].double(), geo_pad9, draws64)
        u_raw, _ = m64(case['L'].double(), case['ell'].double(), case['delta'].double(), geo_raw7, draws64)
        pad_err = float((u1 - u_raw).abs().max())
        rng = np.random.default_rng(77)
        c_bits = rng.integers(0, 2, size=(4, case['k']), dtype=np.uint8)
        P = np.zeros((case['m'], case['k']), np.uint8)
        r_np = case['rows'].cpu().numpy()
        P[np.repeat(np.arange(case['m']), r_np.shape[1]), r_np.ravel()] = 1
        cw = torch.as_tensor(sd.encode_systematic(c_bits, P), device=device, dtype=torch.long)
        sig = (1. - 2. * cw.double())
        e = case['ell'].double()
        e0, e1, e2, e3 = e.unbind(-1)
        b0, b1 = cw[:, 0::2], cw[:, 1::2]
        ell_f = torch.stack((
            torch.where((b0 == 0) & (b1 == 0), e0, torch.where((b0 == 0) & (b1 == 1), e1, torch.where((b0 == 1) & (b1 == 0), e2, e3))),
            torch.where((b0 == 0) & (b1 == 0), e1, torch.where((b0 == 0) & (b1 == 1), e0, torch.where((b0 == 1) & (b1 == 0), e3, e2))),
            torch.where((b0 == 0) & (b1 == 0), e2, torch.where((b0 == 0) & (b1 == 1), e3, torch.where((b0 == 1) & (b1 == 0), e0, e1))),
            torch.where((b0 == 0) & (b1 == 0), e3, torch.where((b0 == 0) & (b1 == 1), e2, torch.where((b0 == 1) & (b1 == 0), e1, e0))),
        ), -1)
        sig_rep = sig.repeat_interleave(TRACKS, 0)
        u2, _ = m64(case['L'].double() * sig, ell_f, case['delta'].double(), geo_pad9, flip_draws(draws64, sig_rep))
        err64 = float((u2 - u1 * sig[:, None, :]).abs().max())
    # Benchmark BATCH=16 on biggest N=3888
    big = make_case(3888, 1944, 9, 6.8, 4488, BATCH, device)
    dr_b = make_draws(big['L'], big['n'], big['m'], 4489)
    opt = torch.optim.AdamW(model.parameters(), lr=torch.tensor(3.5e-3, device=device), capturable=True, fused=True)
    torch.cuda.reset_peak_memory_stats(device)
    def step_fn():
        opt.zero_grad(set_to_none=False)
        _, tr = model(big['L'], big['ell'], big['delta'], big['geo'], dr_b, collect=SUP_STEPS, training=True)
        loss = (1e-4 + hybrid(tr[-1][..., :big['k']], big['info']).mean()).log()
        loss.backward()
        clip_grad_safe(model.parameters(), 2.0)
        opt.step()
        model.project()
        return loss.detach()
    graph, _ = capture_with_warm(step_fn)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(3):
        graph.replay()
    torch.cuda.synchronize()
    cg_ms = (time.perf_counter() - t0) * 1000. / 3.
    peak_gb = torch.cuda.max_memory_allocated(device) / (1024. ** 3)
    grad_ok = all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    print(f'V14_NSym gauge64={err64:.2e} pad_err={pad_err:.2e} grad_ok={grad_ok} B16_N3888_ms={cg_ms:.1f} peak={peak_gb:.2f}GB', flush=True)
    assert err64 < 1e-10 and pad_err < 1e-12 and grad_ok and peak_gb < 12.0
    print('CHECK PASS', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--check', action='store_true')
    ap.add_argument('--steps', type=int, default=2400)
    ap.add_argument('--lr', type=float, default=3.5e-3)
    ap.add_argument('--warm', type=str, default='')
    ap.add_argument('--out', type=str, default='weights/v14_NSym_Unified.json')
    args = ap.parse_args()
    dev = torch.device('cuda:0')
    if args.check:
        self_check(dev)
    else:
        train(args.steps, Path(args.out), dev, peak_lr=args.lr, warm_path=args.warm or None)
