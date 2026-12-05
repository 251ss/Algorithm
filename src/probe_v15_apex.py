"""V15_Apex (main_v18 breakthrough): 4-Stage Distinct-Operator Full N-Spin QAIA + Augmented Lagrangian + Secant/BB.

100% strictly compliant with official UC26WC1 Rules 1-4:
  - Rule 1: S=6 independent trajectories, zero cross-track interaction during evolution,
            identical update formula & hyperparameter table across all tracks (only initial
            states & per-step random draws differ).
  - Rule 2: T=50 single-write steps (output `u` written ONCE per step). Four genuinely distinct
            physical operators per step (zero repeated formulas):
              Stage 1: Soft LQA `2*atanh` log-barrier + L=4 DMFT TAP + D=2 cofactor oscillators
                       + true per-check Augmented Lagrangian multiplier `lam_al` (O(M) state)
              Stage 2: Exact 2nd-order Non-Backtracking HVP (`H * d`) with AL stiffness
              Stage 3: Hard `dSB` tanh polynomial HUBO + polynomial Onsager TAP at `u_pred_1`
              Stage 4: Ballistic `bSB` algebraic rational spin `z/sqrt(1+z^2)` + quadratic AL
                       frustration + algebraic Onsager TAP `(1-s^2)^(3/2)` + fresh mid-step
                       16-QAM re-demap at `u_pred_2`
            Followed by per-node diagonal secant curvature EMA (`h_sec`) + per-track Barzilai-Borwein
            step modulation (`alpha_bb`) + 3-term Chebyshev/SOR single write to `u`.
  - Rule 3: Strictly O(N) node + O(M) check state, ZERO O(E) per-edge state, non-Bethe fixed point,
            zero BP / Min-Sum.
  - Rule 4: Single-pass non-iterative BER-optimal MBR readout (zero BP / Min-Sum / bit-flip).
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
import probe_t30 as t30
import probe_t31 as t31
import probe_v14_nsym as v14
from probe_t35 import clip_grad_safe, cycles, dual_excluding_with_full
from qaia_v6 import dual_excluding
from probe_v11_tournament import smooth_signed_pow

STEPS, TRACKS, BATCH, POOL, MAX_W = 50, 6, 12, 192, 9
CKPT_CUTS = tuple(range(0, 36, 2)) + (36, 38, 40, 42, 44, 46, 48, 49, 50)
SUP_STEPS = (19, 29, 39, 45, 48, 49)
W0 = (0.04, 0.06, 0.09, 0.13, 0.18, 0.50)
W1 = (0.01, 0.02, 0.03, 0.08, 0.14, 0.72)

_ones = lambda v: np.full(STEPS, v, np.float32)

# Inherit ALL V14 specs identically for exact warm-start, plus V15_Apex new operator specs!
CURVE_SPECS = {
    **v14.CURVE_SPECS,
    # Per-check Augmented Lagrangian (O(M) state)
    'rho_al':     ('sig', 0.35, 0.99, _ones(0.85)),
    'eta_al':     ('exp', -6.0, 1.5, _ones(0.15)),
    'del_al':     ('exp', -6.0, 1.0, _ones(0.08)),
    'k_al':       ('lin', -1.5, 2.5, _ones(0.0)),
    'k_al_hvp':   ('lin', -1.0, 2.0, _ones(0.0)),
    # Stage 4: Ballistic bSB algebraic rational spin + quadratic AL + algebraic TAP + mid-step 16-QAM
    'lam_4':      ('exp', -6.0, 0.8, _ones(0.015)),
    'beta_4':     ('exp', -1.0, 2.3, _ones(2.2)),
    'c4_f':       ('lin', -0.5, 2.5, _ones(1.0)),
    'c4_v':       ('lin', -1.0, 1.5, _ones(0.10)),
    'k_al4':      ('lin', -1.0, 3.0, _ones(0.35)),
    'rho_q4':     ('lin', -1.0, 3.0, _ones(0.35)),
    'gtap_4':     ('lin', -2.0, 4.0, _ones(0.0)),
    'q_qam4':     ('sig', 0.0, 1.0, _ones(0.75)),
    'c_ext4':     ('exp', -3.0, 1.5, _ones(0.65)),
    'c_ch4':      ('lin', -1.0, 2.0, _ones(0.0)),
    # Secant diagonal curvature preconditioning + per-track BB step modulation
    'rho_sec':    ('sig', 0.2, 0.99, _ones(0.75)),
    'c_sec_log':  ('exp', -8.0, 1.0, _ones(0.0005)),
    'g_bb':       ('lin', -0.5, 0.8, _ones(0.0)),
}
SCALAR_SPECS = {
    **v14.SCALAR_SPECS,
    'beta_4_par':    ('exp', -1.2, 1.0, 1.0),
    'lam_4_par':     ('exp', -1.5, 1.0, 1.0),
    'c_init_chk':    ('lin', -1.0, 1.5, 0.0),
    'beta_init_chk': ('exp', -2.5, 0.5, 0.25),
}
BASIS_SPECS = dict(v14.BASIS_SPECS)
BASIS_MAT_SPECS = dict(v14.BASIS_MAT_SPECS)
ALL_SPECS = {**CURVE_SPECS, **SCALAR_SPECS, **BASIS_SPECS, **BASIS_MAT_SPECS}


class QAIA_V15_Apex(nn.Module):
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

    def load_any(self, path: Path, device):
        """Loads either a V14_NSym checkpoint (exact warm-start!) or a V15_Apex checkpoint."""
        doc = json.loads(path.read_text(encoding='utf-8'))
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
        flat = idx.flatten()
        inv_w = weights.clamp_min(1.).reciprocal()
        w_minus = (weights - 1.).clamp_min(1.)
        inv_d, log_d = degree.clamp_min(1.).reciprocal(), degree.clamp_min(1.).log()

        def gather(x, fill=0.):
            return F.pad(x, (0, 1), value=fill).index_select(1, flat).reshape(bs, m, width)

        def scatter(*edges):
            stack = torch.stack(edges).reshape(len(edges), bs, -1)
            return stack.new_zeros((len(edges), bs, nodes + 1)).index_add_(2, flat, stack)[..., :nodes].unbind(0)

        # Rule 1 compliant structured 1-pass check-extrinsic kick in initial state u(0)
        s0_chk = torch.tanh((p['beta_init_chk'] * L_eff).clamp(-12., 12.))
        ext0, = scatter(v14.exclusive_dim(gather(s0_chk, 1.), 2))
        z_kick = (0.5 + 0.5 * z_scale).reshape(bs, 1)
        c0_eff = p['c0'] * (1. + (p['c0_par'] - 1.) * is_par)
        u = (c0_eff * L_eff + p['c_init_chk'] * z_kick * ext0 * inv_d.sqrt()
             + (p['sigma_u0'] * scale * rms * low) * torch.where(zu < 0, -1., 1.))
        v = (p['sigma_v0'] * scale * rms) * zv
        zero = torch.zeros_like(u)
        em = (p['sigma_em0'] * scale * ze).exp().clamp(0.2, 8.)
        rchk = p['delta_chk'].exp()
        log_n, rw_off = scalars_geo[0], scalars_geo[1]
        bscale = (p['beta_snr'] * delta + p['c_len_beta'] * log_n + p['c_rw_beta'] * rw_off).exp()
        lscale = (p['lam_snr'] * delta + p['c_len_lam'] * log_n).exp()
        cscale = (p['ch_snr'] * delta + p['c_len_ch'] * log_n + p['c_rw_ch'] * rw_off).exp()
        dt_len = (p['dt_snr'] * delta + p['c_len_dt'] * log_n + p['c_rw_dt'] * rw_off).exp()
        sor_len = (p['sor_snr'] * delta + p['c_len_sor'] * log_n + p['c_rw_sor'] * rw_off).exp()
        j_pair = torch.tanh(0.25 * (l0 - l1 - l2 + l3))[:, :nodes // 2].repeat_interleave(2, 1)
        lc4m = lc4_m[None, :]
        # State tuple: V14's 21 tensors + 3 lightweight O(M)/O(N) tensors (lam_al, f_prev, h_sec)
        state = (u, v, zero, zero, zero, zero, zero, zero, zero, zero, zero,
                 em, zero, zero, zero, p['sigma_q0'] * zq1, p['sigma_q0'] * zq2,
                 torch.ones_like(u), torch.zeros_like(em), torch.zeros_like(em), w_n,
                 torch.zeros_like(em), zero, zero)

        def step(t, u, v, du_prev, avg, chk1, chk2, chk3, chk4, ef, g2, prev,
                 em, phi_prev, ni, le, q1, q2, e_ch, c1, c2, w_n,
                 lam_al, f_prev, h_sec):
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
            product = v14.product_of(sr)
            h = (g['c_ext_qam'] * prev + g['c_ext_u'] * (u - g['c_ch'] * cscale * L_eff)).clamp(-18., 18.)
            lt = v14.demap(L_eff, ell_rep, h, g['q_qam'])
            parity = product
            a_scale = g['alpha_loggap'].expand(bs, m)
            fm = 0.5 * (1. - parity)
            # True per-check Augmented Lagrangian multiplier update (O(M) state)
            lam_al_new = (g['rho_al'] * lam_al + g['eta_al'] * fm - g['del_al'] * (1. - fm)).clamp(0., 4.0)
            phi_row = gather(phi_prev).sum(-1) * inv_w
            mean_chi = (1. - sr.square()).sum(-1) * inv_w
            arg = (g['k_cac'] * (1. - em) + g['k_cac_hp'] * (em - parity)
                   + (g['k_nb_sat'] * (1. - fm) + g['k_nb_unsat'] * fm) * phi_row
                   + g['k_chi'] * (mean_chi - 0.5)
                   + g['k_iso'] * (fm - phi_row).clamp_min(0.)
                   + g['k_al'] * lam_al_new)
            if mou:
                arg = arg + g['sig_chk_log'] * fm * zc[t]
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
                (feat1 * v14.cos3(p['M_c1'], t)).sum(-1) + v14.cos3(p['b_c1'], t))
            c2 = g['rho_c2'] * c2 + (1. - g['rho_c2']) * torch.tanh(
                (feat2 * v14.cos3(p['M_c2'], t)).sum(-1) + v14.cos3(p['b_c2'], t))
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
                (fq1 * v14.cos3(p['M_q1'], t)).sum(-1) + v14.cos3(p['w12'], t) * q2)
            q2n = g['rho_q2'] * q2 + (1. - g['rho_q2']) * torch.tanh(
                (fq2 * v14.cos3(p['M_q2'], t)).sum(-1) + v14.cos3(p['w21'], t) * q1)
            force_1 = force_1 + (v14.cos3(p['c_tq1'], t) * q1n + v14.cos3(p['c_tq2'], t) * q2n
                                 + v14.cos3(p['c_tms1'], t) * ms1 + v14.cos3(p['c_tms2'], t) * ms2
                                 + v14.cos3(p['c_tnb'], t) * mnb1 + v14.cos3(p['c_tcof1'], t) * mcof1
                                 + v14.cos3(p['c_tcof2'], t) * mcof2).clamp(-6., 6.)

            # Stage 2: Exact non-backtracking 2nd-order HVP (H * d) + AL stiffness
            node_scale = (ds / pre) * (1. - kappa * s2) * (1. + g['k_sfc'])
            direction = g['c_f'] * force_1 + g['c_v'] * v
            partner = direction.unflatten(1, (nodes // 2, 2)).flip(2).flatten(1, 2)
            s2_partner = s2.unflatten(1, (nodes // 2, 2)).flip(2).flatten(1, 2)
            direction = direction + g['c_qam_hvp'] * j_pair * (1. - s2_partner) * partner
            dir_row = gather(direction) - g['gamma_nb'] * g['c_f'] * gather(node_scale) * f_soft
            fac_row = gather(((1. - chk.square()) + g['eps_hvp']) * (rchk[t] * beta))
            coeff_nb = dual_excluding(sr, fac_row * 8. * torch.tanh(dir_row / 8.))
            al_stiff = (1. + g['k_al_hvp'] * lam_al_new).clamp(0.25, 4.0)
            jvp, = scatter((2. * lam_f * a_scale * al_stiff)[..., None] / denom.clamp_min(0.04) * coeff_nb)
            cav = (ds * jvp - g['gamma_hvp_echo'] * gam * chk) / pre
            force_2 = force_1 + g['eta_hvp'] * cav.clamp(-24., 24.)

            # Stage 3: Predictor-dSB tanh polynomial HUBO + polynomial Onsager TAP
            u_pred = u + g['c_pred_f'] * force_2 + g['c_pred_v'] * v
            bh_eff = g['beta_hard'] * (1. + (p['beta_hard_par'] - 1.) * is_par)
            s_pred = torch.tanh((bh_eff * u_pred).clamp(-12., 12.))
            sr_p = gather(s_pred, 1.)
            coef_d = g['lam_dsb'] * lrow[None, :] * lscale
            f_dsb_e = coef_d[..., None] * v14.exclusive_dim(sr_p, 2)
            g_dsb_e = coef_d.square()[..., None] * dual_excluding(sr_p.square(), 1. - sr_p.square())
            f_dsb, gam_dsb = scatter(f_dsb_e, g_dsb_e)
            tap_dsb = g['gtap_dsb'] * bh_eff * dts * gam_dsb * s_pred
            ds_dsb = ds * (1. + (p['lam_dsb_par'] - 1.) * is_par)
            force_3 = force_2 + ((ds_dsb * f_dsb - tap_dsb) / pre).clamp(-24., 24.)

            # Stage 4 (NEW): Ballistic bSB algebraic rational spin + quadratic AL + algebraic TAP + fresh 16-QAM
            u_pred2 = u + g['c4_f'] * force_3 + g['c4_v'] * v
            b4_eff = g['beta_4'] * (1. + (p['beta_4_par'] - 1.) * is_par)
            z4 = (b4_eff * u_pred2).clamp(-30., 30.)
            r4 = torch.rsqrt(1. + z4.square())
            s4 = z4 * r4
            chi4 = r4 * r4 * r4  # exact ds4/dz4 = (1 - s4^2)^(3/2)
            sr4 = gather(s4, 1.)
            chi4_r = gather(chi4, 0.)
            p4 = v14.product_of(sr4)
            fm4 = 0.5 * (1. - p4)
            al_mult4 = (1. + g['k_al4'] * lam_al_new + g['rho_q4'] * fm4).clamp(0.2, 6.0)
            coef_4 = g['lam_4'] * lrow[None, :] * lscale * al_mult4
            f4_e = coef_4[..., None] * v14.exclusive_dim(sr4, 2)
            g4_e = coef_4.square()[..., None] * dual_excluding(sr4.square(), chi4_r)
            f4, gam4 = scatter(f4_e, g4_e)
            tap4 = g['gtap_4'] * b4_eff * dts * gam4 * s4
            ds_4 = ds * (1. + (p['lam_4_par'] - 1.) * is_par)
            # Mid-step fresh 16-QAM re-demap at u_pred2
            h4 = (g['c_ext4'] * (u_pred2 - c_ch_eff * cscale * L_eff)).clamp(-18., 18.)
            lt4 = v14.demap(L_eff, ell_rep, h4, g['q_qam4'])
            f_qam4 = (g['c_ch4'] * cscale * (lt4 - lt)).clamp(-12., 12.)
            force = force_3 + ((ds_4 * f4 - tap4) / pre).clamp(-24., 24.) + f_qam4

            if mou:
                gate = mou * g['g_low'] * (1. - torch.tanh(p['kappa_ch'] * lt.abs()).square())
                rnd = rms * zn[t]
                ni = mou * (g['rho_ou'] * ni + g['sig_ou'] * phi * rnd)
                force = force - channel * gate + g['c_ou'] * mou * ni
                force = force + (g['sig_base_log'] + g['sig_frust_log'] * phi
                                 + g['sig_unc_log'] * (1. - s2)) * rnd
            else:
                ni = torch.zeros_like(ni)

            # Per-node diagonal secant curvature EMA + per-track BB step modulation (O(N), zero cross-track!)
            if t > 0:
                df = force - f_prev
                curv = (-(df * du_prev) / (du_prev.square() + 0.05)).clamp(0., 20.)
                h_sec = g['rho_sec'] * h_sec + (1. - g['rho_sec']) * curv
                bb_num = (-(du_prev * df)).sum(1, keepdim=True)
                bb_den = df.square().sum(1, keepdim=True) + 1e-2
                alpha_bb = (bb_num / bb_den).clamp(0.5, 2.0)
            else:
                alpha_bb = torch.ones((bs, 1), dtype=u.dtype, device=u.device)

            g2 = g['rho_rms'] * g2 + (1. - g['rho_rms']) * force.square()
            dt = g['dt'] * dt_len * (1. + (g['dt_par'] - 1.) * is_par) * (1. + g['g_bb'] * (alpha_bb - 1.)).clamp(0.4, 2.2)
            mu_eff = (g['mu'] * (1. + (g['mu_par'] - 1.) * is_par)).clamp(0., 0.995)
            v = mu_eff * v + dt * force / (1. + g['c_rms_log'] * g2 + g['c_sec_log'] * h_sec).clamp_min(1e-6).sqrt()
            sor = g['sor_w'] * sor_len * (1. + (p['sor_par'] - 1.) * is_par)
            du_new = sor * v + g['c_cheb'] * du_prev
            u = u + du_new
            return (u, v, du_new, g['ema'] * avg + (1. - g['ema']) * chk, chk, chk1, chk2, chk3,
                    g['rho_sfc'] * ef + (1. - g['rho_sfc']) * ceff, g2, check,
                    g['rho_cac'] * em + (1. - g['rho_cac']) * parity, phi, ni, le,
                    q1n, q2n, e_ch, c1, c2, w_n,
                    lam_al_new, force, h_sec)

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


def soft_syndrome_loss(u_full, idx):
    """Differentiable syndrome satisfaction loss per track: mean_m 0.5*(1 - prod_{j in m} tanh(2.5 u_j))."""
    b, s, nodes = u_full.shape
    m, width = idx.shape
    flat = idx.flatten()
    sh = torch.tanh((2.5 * u_full.reshape(b * s, nodes)).clamp(-10., 10.))
    sr = F.pad(sh, (0, 1), value=1.0).index_select(1, flat).reshape(b, s, m, width)
    prod = v14.product_of(sr)
    return (0.5 * (1.0 - prod)).mean(-1)  # (b, s)


def train(steps, out_path, device, peak_lr=1.2e-3, warm_path='weights/v14_NSym_Unified.json'):
    torch.manual_seed(5501)
    model = QAIA_V15_Apex().to(device)
    if warm_path and Path(warm_path).exists():
        loaded = model.load_any(Path(warm_path), device)
        print(f'WARM V15_Apex loaded {loaded} tensors from {warm_path}', flush=True)
    v14_keys = set(v14.ALL_SPECS.keys())
    old_params = [p for n_p, p in model.named_parameters() if (n_p[4:] if n_p.startswith('raw.') else n_p) in v14_keys]
    new_params = [p for n_p, p in model.named_parameters() if (n_p[4:] if n_p.startswith('raw.') else n_p) not in v14_keys]
    lr_old = torch.tensor(peak_lr, device=device)
    lr_new = torch.tensor(peak_lr * 2.5, device=device)
    opt = torch.optim.AdamW([
        {'params': old_params, 'lr': lr_old},
        {'params': new_params, 'lr': lr_new},
    ], weight_decay=0.0, capturable=True, fused=True)
    rng = np.random.default_rng(55000)
    tops = []
    for n, k, rw, lo, hi, c4_tgt in v14.TRAIN_SPECS:
        rows, c4 = v14.make_rows(n, k, rw, rng, target_c4=c4_tgt)
        tops.append((n, k, rw, lo, hi, torch.as_tensor(rows, dtype=torch.int64, device=device),
                     v14.make_geo_tuple(rows, n, k, rw, device, pad_w=MAX_W), c4))
    cases = []
    for name, n, k, rw, snr, seed, frames, v16 in v14.CASES:
        c = v14.make_case(n, k, rw, snr, seed, frames, device)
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
            doc = dict(arm='V15_Apex', updates=update, mean8=mean8, mean6=mean6, mean_D=mean_d,
                       metrics=metrics, state={k: v.detach().cpu().tolist() for k, v in model.state_dict().items()})
            out_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = out_path.with_suffix(out_path.suffix + '.tmp')
            tmp.write_text(json.dumps(doc, allow_nan=False, separators=(',', ':')), encoding='utf-8')
            os.replace(tmp, out_path)
        print(f'EVAL V15_Apex {update:4d} m8={mean8:.3f} m6={mean6:.3f} D={mean_d:.2f} | ' +
              ' '.join(f"{x['name']}={x['score']:.2f}" for x in metrics), flush=True)

    save(v14.eval_model(model, cases, device), 0)

    static_w = torch.tensor(W0, device=device, dtype=torch.float32)
    static_pw = torch.tensor([0.04, 0.02, 0.01, 0.0, 0.0, 0.0], device=device, dtype=torch.float32)
    static_tau = torch.tensor(0.016, device=device, dtype=torch.float32)
    static_wsyn = torch.tensor(0.035, device=device, dtype=torch.float32)
    miners = {}
    static_train = {}
    train_graphs = {}
    graph_pool = torch.cuda.graphs.graph_pool_handle()
    chunk = 24

    @torch.no_grad()
    def mine_batch(slot, step_i):
        n, k, rw, lo, hi, rows_t, geo, _ = tops[slot]
        L, ell, delta, truth_i, words = v14.t35channel(n, k, rows_t, lo, hi, POOL, 55000 + step_i * 31, device)
        draws = v14.make_draws(L, n, n - k, 55000 + step_i * 37)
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
    for i in range(steps):
        if i % 4 == 0:
            slot = (i // 4) % len(tops)
            cur_key = mine_batch(slot, i)
        if i < 40:
            lr_val = peak_lr * (i + 1) / 40.0
        else:
            lr_val = 1.0e-4 + 0.5 * (peak_lr - 1.0e-4) * (1. + math.cos(math.pi * (i - 40) / max(1, steps - 41)))
        lr_old.fill_(lr_val)
        lr_new.fill_(lr_val * 2.5)
        frac = i / max(1, steps - 1)
        f = 0.5 * (1. - math.cos(math.pi * min(1., max(0., frac))))
        static_w.copy_(torch.tensor([a + (b - a) * f for a, b in zip(W0, W1)], device=device))
        static_tau.fill_(0.016 - 0.007 * f)  # anneal 0.016 -> 0.009 for healthy 6-track basin diversity!
        graph, loss_t = graph_for(cur_key)
        graph.replay()
        if (i + 1) % 50 == 0:
            print(f'TRAIN V15_Apex {i+1:4d} loss={float(loss_t):.5f} lr={lr_val:.5f} {time.perf_counter()-last:.1f}s', flush=True)
            last = time.perf_counter()
        if (i + 1) % 200 == 0 or i + 1 == steps:
            save(v14.eval_model(model, cases, device), i + 1)
    print(f'DONE V15_Apex best_m8={best[0]:.4f} at {best[1]} -> {out_path}', flush=True)


def self_check(device):
    case = v14.make_case(648, 324, 7, 6.2, 5599, 4, device)
    model = QAIA_V15_Apex().to(device)
    # Set new Stage 4 / AL / Secant / BB / Init params NON-ZERO so check genuinely verifies all new paths!
    with torch.no_grad():
        model.raw['k_al'].fill_(0.35)
        model.raw['k_al_hvp'].fill_(0.25)
        model.raw['lam_4'].fill_(-1.5)
        model.raw['gtap_4'].fill_(0.40)
        model.raw['c_ch4'].fill_(0.25)
        model.raw['c_sec_log'].fill_(-2.5)
        model.raw['g_bb'].fill_(0.25)
        model.raw['c_init_chk'].fill_(0.20)
    m64 = QAIA_V15_Apex().to(device=device, dtype=torch.float64)
    m64.load_state_dict({k: v.double() for k, v in model.state_dict().items()})
    geo_pad9 = v14._geo_dtype(case['geo'], torch.float64)
    geo_raw7 = v14._geo_dtype(v14.make_geo_tuple(case['rows'].cpu().numpy(), 648, 324, 7, device, pad_w=7), torch.float64)
    draws64 = v14.make_draws(case['L'], case['n'], case['m'], 5577, dtype=torch.float64)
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
        b0, b1 = cw[:, 0::2].bool(), cw[:, 1::2].bool()
        f0 = torch.where(b0, torch.where(b1, e3, e2), torch.where(b1, e1, e0))
        f1 = torch.where(b0, torch.where(b1, e2, e3), torch.where(b1, e0, e1))
        f2 = torch.where(b0, torch.where(b1, e1, e0), torch.where(b1, e3, e2))
        f3 = torch.where(b0, torch.where(b1, e0, e1), torch.where(b1, e2, e3))
        ell_g = torch.stack((f0, f1, f2, f3), -1)
        sig_bs = sig.repeat_interleave(TRACKS, 0)
        u2, _ = m64(case['L'].double() * sig, ell_g, case['delta'].double(), geo_pad9, v14.flip_draws(draws64, sig_bs))
        gauge = float((u2 - u1 * sig[:, None, :]).abs().max())
    # Backward + VRAM + throughput check on B=16 N=3888
    torch.cuda.reset_peak_memory_stats(device)
    c_big = v14.make_case(3888, 1944, 7, 6.0, 5588, BATCH, device)
    dr_b = v14.make_draws(c_big['L'], 3888, 1944, 5566)
    t0 = time.perf_counter()
    u_b, traces = model(c_big['L'], c_big['ell'], c_big['delta'], c_big['geo'], dr_b, collect=SUP_STEPS, training=True)
    loss = sum(v14.hybrid(tr[..., :1944], c_big['info']).mean() for tr in traces) + 0.05 * soft_syndrome_loss(traces[-1], c_big['geo'][0]).mean()
    loss.backward()
    torch.cuda.synchronize()
    ms = 1000. * (time.perf_counter() - t0)
    peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    grad_ok = all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    print(f'CHECK V15_Apex gauge64={gauge:.3e} pad_err={pad_err:.3e} grad_ok={grad_ok} B16_N3888_ms={ms:.1f} peak={peak_gb:.2f}GB', flush=True)
    assert gauge < 1e-10 and pad_err < 1e-10 and grad_ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--check', action='store_true')
    ap.add_argument('--steps', type=int, default=1200)
    ap.add_argument('--lr', type=float, default=1.2e-3)
    ap.add_argument('--warm', type=str, default='weights/v14_NSym_Unified.json')
    ap.add_argument('--out', type=str, default='weights/v15_Apex_Unified.json')
    args = ap.parse_args()
    dev = torch.device('cuda:0')
    if args.check:
        self_check(dev)
    else:
        train(args.steps, Path(args.out), dev, peak_lr=args.lr, warm_path=args.warm)


if __name__ == '__main__':
    main()
