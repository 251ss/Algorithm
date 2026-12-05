"""V17_AlgHop (main_v18): Dual algebraic-manifold non-backtracking hop + 5 distinct stages.

100% Rule 1-4 compliant continuation of `QAIA_V14_NSym`:
  - Rule 1: S=6 independent trajectories, zero cross-track interaction; identical formulas
            and hyperparameter tables (only initial states and per-step random draws differ).
            Standard independent random `z_scale` (no stratification).
  - Rule 2: T=50 single-write steps; five mathematically distinct operator stages per step:
              Stage 1: soft LQA 2*atanh + L=4 DMFT TAP + q1/q2/c1/c2 oscillators (V14 verbatim)
              Stage 2: exact non-backtracking 2nd-order atanh-HVP (V14 verbatim)
              Stage 3: algebraic bSB inverse barrier  z = s/sqrt(1-s^2)  + algebraic Onsager TAP
                       + fresh mid-step 16-QAM re-demap (zero tanh/atanh/exp/ln)
              Stage 4: exact 2nd-order non-backtracking HVP on the same soft algebraic spin
                       (zero tanh/atanh/exp/ln; only rsqrt)
              Stage 5: V14_NSym predictor-dSB polynomial HUBO (verbatim, fed by force_4)
  - Rule 3: strictly O(N) node + O(M) check state (one extra O(N) `prev_alg`), ZERO O(E)
            state, non-Bethe fixed point, zero BP / Min-Sum.
  - Rule 4: V17_std 10-candidate single-pass exact_ll readout, zero iterative post-processing.

New parameters (20 curves + 1 scalar) start at small non-zero values so the new manifolds are
active from step 1 (no dead-stage warm start).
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
import synth_data as sd
import probe_t31 as t31
import probe_v14_nsym as v14
from probe_t35 import clip_grad_safe, cycles, dual_excluding_with_full
from qaia_v6 import dual_excluding
from probe_v11_tournament import smooth_signed_pow

STEPS, TRACKS, BATCH, POOL, MAX_W = 50, 6, 12, 192, 9
CHUNK = 24
CKPT_CUTS = v14.CKPT_CUTS
SUP_STEPS = v14.SUP_STEPS
W0_SPEC = (0.02, 0.04, 0.08, 0.14, 0.22, 0.50)
W1_SPEC = (0.005, 0.01, 0.025, 0.07, 0.15, 0.74)

_ones = lambda v: np.full(STEPS, v, np.float32)

# 20 new curves + 1 scalar.  All curves are per-step so the manifold adapts over T=50.
NEW_SPECS = {
    # Stage 3 soft algebraic bSB inverse barrier
    'beta_alg':       ('exp', -3.0, 1.2, _ones(0.45)),
    'beta_alg_par':   ('exp', -1.2, 1.1, _ones(1.0)),
    'c_mid_f':        ('lin', -0.5, 2.5, _ones(0.35)),
    'c_mid_v':        ('lin', -1.0, 1.5, _ones(0.15)),
    'gamma_cav_a':    ('lin', -1.0, 1.5, _ones(0.15)),
    'gamma_cav_a_par':('lin', -1.0, 1.5, _ones(0.35)),
    'alpha_alg':      ('loggap', -6.5, -0.7, _ones(0.97)),
    'lam_alg':        ('exp', -6.0, 1.2, _ones(0.06)),
    'log_mfa':        ('lin', 1.2, 4.0, _ones(2.6)),
    'gtap_alg':       ('lin', -2.0, 4.0, _ones(0.25)),
    # Stage 4 algebraic non-backtracking HVP
    'ca_f':           ('exp', -3.0, 1.0, _ones(1.0)),
    'ca_v':           ('lin', -1.0, 1.5, _ones(0.20)),
    'c_qam_hvpa':     ('lin', -1.0, 1.5, _ones(0.20)),
    'gamma_nba':      ('sig', 0.0, 1.5, _ones(0.50)),
    'eps_hvpa':       ('exp', -8.0, 0.0, _ones(0.015)),
    'gamma_hvpa_echo':('exp', -5.0, 1.5, _ones(0.20)),
    'eta_hvpa':       ('lin', -0.5, 2.0, _ones(0.04)),
    # Mid-step fresh 16-QAM re-demap
    'q_qam_a':        ('sig', 0.0, 1.0, _ones(0.75)),
    'c_ext_a':        ('exp', -3.0, 1.5, _ones(0.65)),
    'c_ch_a':         ('lin', -1.0, 1.5, _ones(0.02)),
}
NEW_SCALARS = {
    'lam_alg_par':    ('exp', -1.5, 1.0, 1.0),
}
ALL_SPECS = {**v14.ALL_SPECS, **NEW_SPECS, **NEW_SCALARS}
CURVE_KEYS = tuple(v14.CURVE_SPECS) + tuple(NEW_SPECS)


class QAIA_V17_AlgHop(nn.Module):
    def __init__(self):
        super().__init__()
        self.raw = nn.ParameterDict()
        for key, (kind, lo, hi, init) in ALL_SPECS.items():
            raw_init = v14._to_raw_np(kind, lo, hi, init)
            self.raw[key] = nn.Parameter(torch.tensor(raw_init, dtype=torch.float32))

    def effective(self):
        return {k: v14._eff(kind, lo, hi, self.raw[k]) for k, (kind, lo, hi, _) in ALL_SPECS.items()}

    def project(self):
        with torch.no_grad():
            for k, (kind, lo, hi, _) in ALL_SPECS.items():
                if kind == 'sig':
                    self.raw[k].clamp_(-10.0, 10.0)
                else:
                    self.raw[k].clamp_(lo, hi)

    def load_any(self, path, device):
        """Loads V14_NSym unified or any V17 bucket checkpoint; missing new params stay at init."""
        doc = json.loads(Path(path).read_text(encoding='utf-8'))
        st = doc['state']
        loaded = 0
        with torch.no_grad():
            for k_raw, val in st.items():
                name = k_raw[4:] if k_raw.startswith('raw.') else k_raw
                if name in self.raw:
                    self.raw[name].copy_(torch.tensor(val, dtype=torch.float32, device=device))
                    loaded += 1
            self.project()
        return loaded

    def forward(self, L, ell, delta, geo_tup, draws, collect=(), training=False,
                steps=None, tcap=None):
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
                 torch.ones_like(u), torch.zeros_like(em), torch.zeros_like(em), w_n, zero)

        def gather(x, fill=0.):
            return F.pad(x, (0, 1), value=fill).index_select(1, flat).reshape(bs, m, width)

        def scatter(*edges):
            stack = torch.stack(edges).reshape(len(edges), bs, -1)
            return stack.new_zeros((len(edges), bs, nodes + 1)).index_add_(2, flat, stack)[..., :nodes].unbind(0)

        def step(t, u, v, du_prev, avg, chk1, chk2, chk3, chk4, ef, g2, prev,
                 em, phi_prev, ni, le, q1, q2, e_ch, c1, c2, w_n, prev_alg):
            # T>50 extrapolation: the first STEPS use their own curve params, steps beyond that
            # freeze at `tcap` (used only by the offline T50->T100 convergence diagnostic).
            tc = t if (tcap is None or t < STEPS) else tcap
            g = {key: p[key][tc] for key in CURVE_KEYS}
            lrow = g['lambda0'] * (g['eta_rw'] * (weights - 7.) - g['gamma_c4'] * lc4_m).exp()
            ds = (-g['gamma_deg'] * log_d).exp() * (1. + (g['c_chk_par'] - 1.) * is_par)
            dts = (-g['gamma_tap_deg'] * log_d + g['gamma_tap_c4'] * lc4_i).exp()
            mou = min(1., max(0., (38 - tc) / 8.))
            w_n = 1. - g['rho_w'] * (1. - w_n) if tc < 38 else torch.ones_like(w_n)
            L_eff = Lr * w_n
            beta_base = g['beta'] * bscale
            beta = beta_base * (1. + (g['beta_par_m'] - 1.) * is_par)
            x_base = u + g['eta_nag'] * v
            spin = torch.tanh((beta * x_base).clamp(-12., 12.))
            gcav = g['gamma_cav'] * (1. - is_par) + g['gamma_cav_par'] * is_par
            chk = torch.tanh((rchk[tc] * beta * (x_base - gcav * prev * inv_d)).clamp(-12., 12.))
            sr = gather(chk, 1.)
            product = v14.product_of(sr)
            h = (g['c_ext_qam'] * prev + g['c_ext_u'] * (u - g['c_ch'] * cscale * L_eff)).clamp(-18., 18.)
            lt = v14.demap(L_eff, ell_rep, h, g['q_qam'])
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
                arg = arg + g['sig_chk_log'] * fm * zc[tc]
            lam = lrow[None, :] * lscale * arg.clamp(-2.5, 2.5).exp()
            a_raw = (a_scale[:, :, None] * v14.exclusive_dim(sr, 2)).clamp(-0.99998, 0.99998)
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
                (feat1 * v14.cos3(p['M_c1'], tc)).sum(-1) + v14.cos3(p['b_c1'], tc))
            c2 = g['rho_c2'] * c2 + (1. - g['rho_c2']) * torch.tanh(
                (feat2 * v14.cos3(p['M_c2'], tc)).sum(-1) + v14.cos3(p['b_c2'], tc))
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
            tap = gtap_eff * bscale * rchk[tc] * dts * gam * mem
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
            if tc >= 38:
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
                (fq1 * v14.cos3(p['M_q1'], tc)).sum(-1) + v14.cos3(p['w12'], tc) * q2)
            q2n = g['rho_q2'] * q2 + (1. - g['rho_q2']) * torch.tanh(
                (fq2 * v14.cos3(p['M_q2'], tc)).sum(-1) + v14.cos3(p['w21'], tc) * q1)
            force_1 = force_1 + (v14.cos3(p['c_tq1'], tc) * q1n + v14.cos3(p['c_tq2'], tc) * q2n
                                 + v14.cos3(p['c_tms1'], tc) * ms1 + v14.cos3(p['c_tms2'], tc) * ms2
                                 + v14.cos3(p['c_tnb'], tc) * mnb1 + v14.cos3(p['c_tcof1'], tc) * mcof1
                                 + v14.cos3(p['c_tcof2'], tc) * mcof2).clamp(-6., 6.)
            # Stage 2: Exact non-backtracking 2nd-order HVP (V14 verbatim)
            node_scale = (ds / pre) * (1. - kappa * s2) * (1. + g['k_sfc'])
            direction = g['c_f'] * force_1 + g['c_v'] * v
            partner = direction.unflatten(1, (nodes // 2, 2)).flip(2).flatten(1, 2)
            s2_partner = s2.unflatten(1, (nodes // 2, 2)).flip(2).flatten(1, 2)
            direction = direction + g['c_qam_hvp'] * j_pair * (1. - s2_partner) * partner
            dir_row = gather(direction) - g['gamma_nb'] * g['c_f'] * gather(node_scale) * f_soft
            fac_row = gather(((1. - chk.square()) + g['eps_hvp']) * (rchk[tc] * beta))
            coeff_nb = dual_excluding(sr, fac_row * 8. * torch.tanh(dir_row / 8.))
            jvp, = scatter((2. * lam_f * a_scale)[..., None] / denom.clamp_min(0.04) * coeff_nb)
            cav = (ds * jvp - g['gamma_hvp_echo'] * gam * chk) / pre
            force_2 = force_1 + g['eta_hvp'] * cav.clamp(-24., 24.)
            # Stage 3 (NEW): soft algebraic bSB inverse barrier + algebraic Onsager TAP
            gcav_a = g['gamma_cav_a'] * (1. - is_par) + g['gamma_cav_a_par'] * is_par
            u_mid = u + g['c_mid_f'] * force_2 + g['c_mid_v'] * v - gcav_a * prev_alg * inv_d
            ba_eff = g['beta_alg'] * bscale * (1. + (g['beta_alg_par'] - 1.) * is_par)
            za = (ba_eff * u_mid).clamp(-20., 20.)
            ra = torch.rsqrt(1. + za.square())
            sa = za * ra                       # s = z / sqrt(1 + z^2)
            chia = ra * ra * ra                # ds/dz = (1 - s^2)^(3/2)
            sr_a = gather(sa, 1.)
            chia_r = gather(chia, 0.)          # fill 0.0 -> exact padding invariance
            ex_a = v14.exclusive_dim(sr_a, 2)
            aa = (g['alpha_alg'] * ex_a).clamp(-0.998, 0.998)
            inv_sq_a = torch.rsqrt((1. - aa.square()).clamp_min(0.004))
            inv_cu_a = (inv_sq_a * inv_sq_a * inv_sq_a).clamp_max(64.)
            coef_a = g['lam_alg'] * lrow[None, :] * lscale
            raw_fa = coef_a[..., None] * (aa * inv_sq_a)
            mf_a = g['log_mfa'].exp()
            f_alg_e = raw_fa * torch.rsqrt(1. + (raw_fa / mf_a).square())   # zero tanh
            coef_a_tap = coef_a * g['alpha_alg']
            gam_alg_e = coef_a_tap.square()[..., None] * inv_cu_a * dual_excluding(sr_a.square(), chia_r)
            agg_a, gam_a = scatter(f_alg_e, gam_alg_e)
            tap_a = g['gtap_alg'] * ba_eff * dts * gam_a * sa
            ds_a = ds * (1. + (p['lam_alg_par'] - 1.) * is_par)
            f_stage3 = ((ds_a * agg_a - tap_a) / pre).clamp(-24., 24.)
            h_a = (g['c_ext_a'] * (u_mid - c_ch_eff * cscale * L_eff)).clamp(-18., 18.)
            lt_a = v14.demap(L_eff, ell_rep, h_a, g['q_qam_a'])
            f_qam_a = (g['c_ch_a'] * cscale * (lt_a - lt)).clamp(-12., 12.)
            force_3 = force_2 + f_stage3 + f_qam_a
            # Stage 4 (NEW): soft algebraic 2nd-order non-backtracking HVP (zero tanh/atanh/exp/ln)
            dir_a = g['ca_f'] * force_3 + g['ca_v'] * v
            dir_ap = dir_a.unflatten(1, (nodes // 2, 2)).flip(2).flatten(1, 2)
            chia_p = chia.unflatten(1, (nodes // 2, 2)).flip(2).flatten(1, 2)
            dir_a = dir_a + g['c_qam_hvpa'] * j_pair * chia_p * dir_ap
            node_scale_a = ds_a / pre
            dir_a_row = gather(dir_a) - g['gamma_nba'] * g['ca_f'] * gather(node_scale_a) * f_alg_e
            dir_a_sat = dir_a_row * torch.rsqrt(1. + (dir_a_row / 8.).square())
            fac_a_row = gather((chia + g['eps_hvpa']) * ba_eff)
            coeff_a = dual_excluding(sr_a, fac_a_row * dir_a_sat)
            jvp_a, = scatter(coef_a_tap[..., None] * inv_cu_a * coeff_a)
            cav_a = (ds_a * jvp_a - g['gamma_hvpa_echo'] * gam_a * sa) / pre
            force_4 = force_3 + g['eta_hvpa'] * cav_a.clamp(-24., 24.)
            # Stage 5: V14_NSym predictor-dSB polynomial HUBO (fed by force_4)
            u_pred = u + g['c_pred_f'] * force_4 + g['c_pred_v'] * v
            bh_eff = g['beta_hard'] * (1. + (p['beta_hard_par'] - 1.) * is_par)
            s_pred = torch.tanh((bh_eff * u_pred).clamp(-12., 12.))
            sr_p = gather(s_pred, 1.)
            coef_d = g['lam_dsb'] * lrow[None, :] * lscale
            f_dsb_e = coef_d[..., None] * v14.exclusive_dim(sr_p, 2)
            g_dsb_e = coef_d.square()[..., None] * dual_excluding(sr_p.square(), 1. - sr_p.square())
            f_dsb, gam_dsb = scatter(f_dsb_e, g_dsb_e)
            tap_dsb = g['gtap_dsb'] * bh_eff * dts * gam_dsb * s_pred
            ds_dsb = ds * (1. + (p['lam_dsb_par'] - 1.) * is_par)
            force = force_4 + ((ds_dsb * f_dsb - tap_dsb) / pre).clamp(-24., 24.)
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
                    q1n, q2n, e_ch, c1, c2, w_n, f_stage3)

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
            for t in range(STEPS if steps is None else steps):
                state = step(t, *state)
                if t in collect:
                    trace.append(state[0].reshape(b, TRACKS, nodes))
        return state[0].reshape(b, TRACKS, nodes), trace


def soft_syndrome_loss(u_full, idx):
    b, s, nodes = u_full.shape
    m, width = idx.shape
    flat = idx.flatten()
    sh = torch.tanh((2.5 * u_full.reshape(b * s, nodes)).clamp(-10., 10.))
    sr = F.pad(sh, (0, 1), value=1.0).index_select(1, flat).reshape(b, s, m, width)
    prod = v14.product_of(sr)
    return (0.5 * (1.0 - prod)).mean(-1)


# ------------------------------------------------------------------ geometry & eval
def make_irreg_geo(n, k, rw, rng, device):
    """Irregular parity matrix with rows in [5..9] packed to MAX_W=9 (same as V17 trainer)."""
    m = n - k
    rate = k / n
    d_info = max(2, round((rw - 1) * m / k))
    P, _, _ = sd.generate_ldpc_code(n, rate, rng, d_info=d_info, irregular=True)
    idx_info = np.full((m, MAX_W - 1), n, dtype=np.int64)
    idx_full = np.full((m, MAX_W), n, dtype=np.int64)
    weights = np.zeros(m, dtype=np.float32)
    deg = np.zeros(n, dtype=np.float32)
    for r in range(m):
        cols = np.flatnonzero(P[r])
        w = len(cols)
        idx_info[r, :w] = cols
        idx_full[r, :w] = cols
        idx_full[r, w] = k + r
        weights[r] = float(w + 1)
        deg[cols] += 1.0
        deg[k + r] = 1.0
    lc4_m, lc4_i = cycles(idx_info, k)
    lc4_i = np.concatenate((lc4_i, np.zeros(m, np.float32)))
    is_par = np.concatenate((np.zeros(k, np.float32), np.ones(m, np.float32)))
    scalars_geo = np.array([math.log(n / 1296.), float(weights.mean()) - 7.0], dtype=np.float32)
    geo = (
        torch.as_tensor(idx_full, dtype=torch.int64, device=device),
        torch.as_tensor(weights, dtype=torch.float32, device=device),
        torch.as_tensor(deg, dtype=torch.float32, device=device),
        torch.as_tensor(lc4_m, dtype=torch.float32, device=device),
        torch.as_tensor(lc4_i, dtype=torch.float32, device=device),
        torch.as_tensor(is_par, dtype=torch.float32, device=device),
        torch.as_tensor(scalars_geo, dtype=torch.float32, device=device),
    )
    return torch.as_tensor(idx_info, dtype=torch.int64, device=device), geo


def build_tops(lengths, rw, lo, hi, c4_list, seed, device):
    rng = np.random.default_rng(seed)
    tops = []
    for n in lengths:
        k = n // 2
        for c4_tgt in c4_list:
            rows, _ = v14.make_rows(n, k, rw, rng, target_c4=c4_tgt)
            tops.append((n, k, rw, lo, hi,
                         torch.as_tensor(rows, dtype=torch.int64, device=device),
                         v14.make_geo_tuple(rows, n, k, rw, device, pad_w=MAX_W)))
        rows_ir, geo_ir = make_irreg_geo(n, k, rw, rng, device)
        tops.append((n, k, rw, lo, hi, rows_ir, geo_ir))
    return tops


@torch.no_grad()
def eval_model(model, cases, device, chunk=50, steps=None, tcap=None):
    out = []
    for case in cases:
        geo = case['geo']
        k = case['k']
        errors, ora_err, d_sum = 0, 0, 0.0
        proj = torch.arange(1, k + 1, device=device, dtype=torch.int64) * 2654435761
        for start in range(0, case['frames'], chunk):
            stop = min(start + chunk, case['frames'])
            L, ell, delta = case['L'][start:stop], case['ell'][start:stop], case['delta'][start:stop]
            draws = v14.make_draws(L, case['n'], case['m'], case['seed'] + 7919 + start)
            u, _ = model(L, ell, delta, geo, draws, steps=steps, tcap=tcap)
            ui = u[..., :k]
            pred, _ = v14.readout(ui, ell, case['rows'])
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


# ------------------------------------------------------------------ pilots
PILOTS = {
    'R12_rw7_L': dict(
        warm='weights/v17_buckets/R12_rw7_L.json', lengths=(1944, 3888), rw=7,
        lo=5.5, hi=7.2, c4_list=((0, 4), (30, 80)), steps=800, peak_lr=8e-4, seed=71007,
        vals=(('#7', 1944, 972, 7, 6.0, 99006, 500), ('#10', 3888, 1944, 7, 6.0, 99009, 500)),
    ),
    'R12_rw9_S': dict(
        warm='weights/v17_buckets/R12_rw9_S.json', lengths=(648, 1296), rw=9,
        lo=5.9, hi=7.8, c4_list=((120, 240), (30, 80)), steps=800, peak_lr=8e-4, seed=71009,
        vals=(('S2', 648, 324, 9, 6.8, 99202, 500), ('R1', 1296, 648, 9, 6.8, 81007, 200),
              ('648_rw9_6.1', 648, 324, 9, 6.1, 81299, 300)),
    ),
}


def build_cases(specs, device):
    cases = []
    for label, n, k, rw, snr, seed, frames in specs:
        c = v14.make_case(n, k, rw, snr, seed, frames, device)
        c['name'] = label
        cases.append(c)
    return cases


def fmt(metrics):
    return ' '.join(f"{x['name']}={x['score']:.2f}" for x in metrics)


def reference_rows(cfg, cases, device):
    """Pure V17 (v14 model) vs V17_AlgHop at init (new params at their non-zero init)."""
    m17 = v14.QAIA_V14_NSym().to(device)
    m17.load_v14(Path(cfg['warm']), device)
    pure = v14.eval_model(m17, cases, device)
    del m17
    torch.cuda.empty_cache()
    mnew = QAIA_V17_AlgHop().to(device)
    n_loaded = mnew.load_any(cfg['warm'], device)
    init = eval_model(mnew, cases, device)
    print(f'REF pure V17      : ' + fmt(pure), flush=True)
    print(f'REF V17_AlgHop init: ' + fmt(init) + f' (loaded {n_loaded} tensors)', flush=True)
    del mnew
    torch.cuda.empty_cache()
    return pure, init


def train_pilot(name, device):
    cfg = PILOTS[name]
    out_path = Path(f'weights/pilot_v17_{name}.json')
    torch.manual_seed(73000 + list(PILOTS).index(name))
    model = QAIA_V17_AlgHop().to(device)
    n_loaded = model.load_any(cfg['warm'], device)
    print(f'\n=== PILOT {name} steps={cfg["steps"]} freeze=60 lr_old=4e-4 lr_new=2e-3 warm={cfg["warm"]} loaded={n_loaded} ===', flush=True)
    v14_keys = set(v14.ALL_SPECS.keys())
    old_params = [q for n_p, q in model.named_parameters() if (n_p[4:] if n_p.startswith('raw.') else n_p) in v14_keys]
    new_params = [q for n_p, q in model.named_parameters() if (n_p[4:] if n_p.startswith('raw.') else n_p) not in v14_keys]
    lr_old = torch.tensor(0.0, device=device)
    lr_new = torch.tensor(0.0, device=device)
    opt = torch.optim.AdamW([{'params': old_params, 'lr': lr_old},
                             {'params': new_params, 'lr': lr_new}],
                            weight_decay=0.0, capturable=True, fused=True)

    tops = build_tops(cfg['lengths'], cfg['rw'], cfg['lo'], cfg['hi'], cfg['c4_list'], cfg['seed'], device)
    cases = build_cases(cfg['vals'], device)

    best = (-1e9, None, None, None)
    last = time.perf_counter()
    ema = None

    def save(metrics, update, src):
        nonlocal best
        mean_sc = sum(x['score'] for x in metrics) / len(metrics)
        mean_d = sum(x['D'] for x in metrics) / len(metrics)
        if mean_sc > best[0]:
            best = (mean_sc, update, metrics, src)
            state = ({k: v.detach().cpu().tolist() for k, v in ema.items()} if src == 'ema'
                     else {k: v.detach().cpu().tolist() for k, v in model.state_dict().items()})
            doc = dict(pilot=name, updates=update, source=src, mean=mean_sc, mean_D=mean_d,
                       metrics=metrics, state=state)
            tmp = out_path.with_suffix('.json.tmp')
            tmp.write_text(json.dumps(doc, allow_nan=False, separators=(',', ':')), encoding='utf-8')
            os.replace(tmp, out_path)
        print(f'EVAL {name:10s} {update:4d} {src:3s} mean={mean_sc:.3f} D={mean_d:.2f} | ' + fmt(metrics), flush=True)

    def eval_ema():
        backup = {n: q.detach().clone() for n, q in model.named_parameters()}
        with torch.no_grad():
            for n, q in model.named_parameters():
                q.copy_(ema[n])
        try:
            return eval_model(model, cases, device)
        finally:
            with torch.no_grad():
                for n, q in model.named_parameters():
                    q.copy_(backup[n])

    save(eval_model(model, cases, device), 0, 'raw')

    static_w = torch.tensor(W0_SPEC, device=device, dtype=torch.float32)
    static_pw = torch.tensor([0.04, 0.03, 0.015, 0.0, 0.0, 0.0], device=device, dtype=torch.float32)
    static_tau = torch.tensor(0.016, device=device, dtype=torch.float32)
    static_wsyn = torch.tensor(0.03, device=device, dtype=torch.float32)
    miners, static_train, train_graphs = {}, {}, {}
    graph_pool = torch.cuda.graphs.graph_pool_handle()
    chunk = CHUNK
    base_seed = cfg['seed'] + 100000

    @torch.no_grad()
    def mine_batch(slot, step_i):
        n, k, rw, lo_s, hi_s, rows_t, geo = tops[slot]
        L, ell, delta, truth_i, words = v14.t35channel(n, k, rows_t, lo_s, hi_s, POOL, base_seed + step_i * 31, device)
        draws = v14.make_draws(L, n, n - k, base_seed + step_i * 37)
        key = (n, k)
        if key not in miners:
            buf = tuple(x[:chunk].clone() for x in (L, ell, delta))
            buf_g = tuple(x.clone() for x in geo)
            buf_d = tuple(x.narrow(1, 0, chunk * TRACKS).clone() if x.shape[0] == 38 else x.narrow(0, 0, chunk * TRACKS).clone()
                          for x in draws)
            g, (out, _) = v14.capture_with_warm(lambda: model(*buf, buf_g, buf_d), pool=graph_pool)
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
        pick, valid, _ = v14.t35_mining(u_all, truth_i, ell, rows_t, BATCH)
        if int(valid.sum()) == 0:
            valid = torch.ones_like(valid)
        tracks = (pick[:, None] * TRACKS + torch.arange(TRACKS, device=device)).flatten()
        data = (L[pick], ell[pick], delta[pick], words[pick], valid)
        dr_sel = v14.select_draws(draws, tracks)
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
                v_sum = valid_s.sum().clamp_min(1.)
                for idx_w, tr in enumerate(traces):
                    ber = v14.hybrid(tr[..., :k_cur], words_s[:, :k_cur])
                    best_of = static_tau * (math.log(TRACKS) - torch.logsumexp(-ber / static_tau, dim=1))
                    winner = winner + static_w[idx_w] * (best_of * valid_s).sum() / v_sum
                    if idx_w < 3:
                        pber = v14.hybrid(tr[..., k_cur:], words_s[:, k_cur:])
                        p_best = static_tau * (math.log(TRACKS) - torch.logsumexp(-pber / static_tau, dim=1))
                        winner = winner + static_pw[idx_w] * (p_best * valid_s).sum() / v_sum
                    if idx_w >= 3:
                        p_win = torch.softmax(-ber.detach() / static_tau, dim=1)
                        syn_l = (p_win * soft_syndrome_loss(tr, geo[0])).sum(1)
                        winner = winner + static_wsyn * static_w[idx_w] * (syn_l * valid_s).sum() / v_sum
                loss = (1e-4 + winner).log()
                loss.backward()
                clip_grad_safe(model.parameters(), 2.0)
                opt.step()
                model.project()
                return loss.detach()
            train_graphs[key] = v14.capture_with_warm(step_fn, pool=graph_pool)
        return train_graphs[key]

    cur_key = None
    steps = cfg['steps']
    freeze = 60
    for i in range(steps):
        if i % 4 == 0:
            slot = (i // 4) % len(tops)
            cur_key = mine_batch(slot, i)
        if i < freeze:
            # Phase 1: backbone frozen, only the 21 new branch params warm up.
            lr_o_val = 0.0
            lr_n_val = 2.5e-3 * (i + 1) / float(freeze)
        else:
            q = (i - freeze) / max(1, steps - freeze - 1)
            lr_o_val = 4.0e-5 + 0.5 * (4.0e-4 - 4.0e-5) * (1. + math.cos(math.pi * q))
            lr_n_val = 1.5e-4 + 0.5 * (2.0e-3 - 1.5e-4) * (1. + math.cos(math.pi * q))
        lr_old.fill_(lr_o_val)
        lr_new.fill_(lr_n_val)
        frac = i / max(1, steps - 1)
        f = 0.5 * (1. - math.cos(math.pi * min(1., max(0., frac))))
        static_w.copy_(torch.tensor([a + (b - a) * f for a, b in zip(W0_SPEC, W1_SPEC)], device=device))
        static_tau.fill_(0.016 - 0.008 * f)
        graph, loss_t = graph_for(cur_key)
        graph.replay()
        if i == freeze:
            ema = {n: q.detach().clone() for n, q in model.named_parameters()}
        elif i > freeze:
            with torch.no_grad():
                for n, q in model.named_parameters():
                    ema[n].mul_(0.985).add_(q.detach(), alpha=0.015)
        if (i + 1) % 100 == 0:
            print(f'TRAIN {name:10s} {i+1:4d}/{steps} loss={float(loss_t):.4f} '
                  f'lr_old={lr_o_val:.5f} lr_new={lr_n_val:.5f} {time.perf_counter()-last:.1f}s', flush=True)
            last = time.perf_counter()
        if (i + 1) % 100 == 0 or i + 1 == steps:
            save(eval_model(model, cases, device), i + 1, 'raw')
            if ema is not None:
                save(eval_ema(), i + 1, 'ema')
    print(f'DONE {name:10s} best={best[0]:.3f} at {best[1]} ({best[3]}) -> {out_path}', flush=True)
    del miners, train_graphs, static_train, opt, model, tops, cases
    torch.cuda.empty_cache()
    return json.loads(out_path.read_text(encoding='utf-8'))


# ------------------------------------------------------------------ self check
def _geo_dtype(geo_tup, dtype):
    return tuple(v.to(dtype) if v.is_floating_point() else v for v in geo_tup)


def self_check(device):
    case = v14.make_case(648, 324, 7, 6.2, 4499, 4, device)
    model = QAIA_V17_AlgHop().to(device)
    with torch.no_grad():
        model.raw['lam_alg'].fill_(v14._to_raw_np('exp', -6.0, 1.2, 0.30))
        model.raw['eta_hvpa'].fill_(0.25)
        model.raw['c_ch_a'].fill_(0.20)
    m64 = QAIA_V17_AlgHop().to(device=device, dtype=torch.float64)
    m64.load_state_dict({k: v.double() for k, v in model.state_dict().items()})
    geo_pad9 = _geo_dtype(case['geo'], torch.float64)
    geo_raw7 = _geo_dtype(v14.make_geo_tuple(case['rows'].cpu().numpy(), 648, 324, 7, device, pad_w=7), torch.float64)
    draws64 = v14.make_draws(case['L'], case['n'], case['m'], 4477, dtype=torch.float64)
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
        u2, _ = m64(case['L'].double() * sig, ell_f, case['delta'].double(), geo_pad9,
                    v14.flip_draws(draws64, sig_rep))
        gauge = float((u2 - u1 * sig[:, None, :]).abs().max())
    big = v14.make_case(3888, 1944, 9, 6.8, 4488, BATCH, device)
    dr_b = v14.make_draws(big['L'], big['n'], big['m'], 4489)
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    u_b, traces = model(big['L'], big['ell'], big['delta'], big['geo'], dr_b, collect=SUP_STEPS, training=True)
    loss = sum(v14.hybrid(tr[..., :big['k']], big['info']).mean() for tr in traces) \
        + 0.03 * soft_syndrome_loss(traces[-1], big['geo'][0]).mean()
    loss.backward()
    torch.cuda.synchronize()
    ms = 1000. * (time.perf_counter() - t0)
    peak_gb = torch.cuda.max_memory_allocated(device) / (1024. ** 3)
    grad_ok = all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    print(f'CHECK V17_AlgHop gauge64={gauge:.3e} pad_err={pad_err:.3e} grad_ok={grad_ok} '
          f'B{BATCH}_N3888_ms={ms:.1f} peak={peak_gb:.2f}GB', flush=True)
    assert gauge < 1e-10 and pad_err < 1e-10 and grad_ok
    print('CHECK PASS', flush=True)


@torch.no_grad()
def diag_t50_t100(path, device):
    """T=50 vs T=100 (extra 50 steps frozen at t=42) on 200 frames of #7/#10."""
    cases = build_cases((('#7', 1944, 972, 7, 6.0, 99006, 200),
                         ('#10', 3888, 1944, 7, 6.0, 99009, 200)), device)
    model = QAIA_V17_AlgHop().to(device)
    loaded = model.load_any(path, device)
    m50 = eval_model(model, cases, device)
    m100 = eval_model(model, cases, device, steps=100, tcap=42)
    print(f'DIAG T50  ({Path(path).name}, loaded={loaded}): ' + fmt(m50), flush=True)
    print(f'DIAG T100 (extra 50 steps frozen at t=42): ' + fmt(m100), flush=True)
    for a, b in zip(m50, m100):
        print(f'DIAG {a["name"]}: T50={a["score"]:.3f} T100={b["score"]:.3f} delta={b["score"]-a["score"]:+.3f}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--check', action='store_true')
    ap.add_argument('--pilot', choices=tuple(PILOTS), default='')
    ap.add_argument('--diag', type=str, default='')
    ap.add_argument('--batch', type=int, default=0)
    args = ap.parse_args()
    if args.batch:
        global BATCH, POOL, CHUNK
        BATCH, POOL, CHUNK = args.batch, args.batch * 16, args.batch * 2
    dev = torch.device('cuda:0')
    if args.check:
        self_check(dev)
        return
    if args.diag:
        diag_t50_t100(args.diag, dev)
        return
    todo = [args.pilot] if args.pilot else list(PILOTS)
    for name in todo:
        cfg = PILOTS[name]
        cases = build_cases(cfg['vals'], dev)
        reference_rows(cfg, cases, dev)
        del cases
        train_pilot(name, dev)


if __name__ == '__main__':
    main()
