"""V19 Phase 1 / Task 40 -- zero-training four-way probe.

P1  readout variants on 11 synthetic cases (Base / P1a / P1b)
P2  late balanced algebraic bSB corrector (1A_late) + same-family second sub-step
    attribution (Ref3_late), on #7/#10/S7/S2
P3  R=3/4 trajectory-collapse break-in test (initial-diversity multiplier)
P4  early cooling window `t_cool` (A1 sigmoid envelope) + soft potential wall `u_max`

Strictly zero-training: V17 bucket weights are loaded read-only.  The V17 step body is
copied verbatim from `weights/task39_grid.json`'s validated probe (== v14.eval_model).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))
import qaia_v4 as v4
import probe_v14_nsym as v14
from qaia_v6 import dual_excluding

STEPS, TRACKS = 50, 6

# (label, n, k, rw, snr, seed, bucket)
CASES_P1 = (
    ('#1', 648, 324, 7, 6.0, 99000, 'R12_rw7_S'),
    ('#4', 1296, 648, 7, 6.0, 99003, 'R12_rw7_S'),
    ('#7', 1944, 972, 7, 6.0, 99006, 'R12_rw7_L'),
    ('#10', 3888, 1944, 7, 6.0, 99009, 'R12_rw7_L'),
    ('S2', 648, 324, 9, 6.8, 99202, 'R12_rw9_S'),
    ('S7', 3888, 1944, 8, 6.5, 99210, 'R12_rw8_L'),
    ('R1', 1296, 648, 9, 6.8, 81007, 'R12_rw9_S'),
    ('R2', 3888, 1944, 9, 7.0, 81012, 'R12_rw9_L'),
    ('R23_1944_9.1', 1944, 1296, 7, 9.1, 81501, 'R23_rw7_L'),
    ('R34_1944_10.5', 1944, 1458, 7, 10.5, 81502, 'R34_rw7_L'),
    ('R34_3888_10.5', 3888, 2916, 7, 10.5, 81503, 'R34_rw7_L'),
)
CASES_P2 = ('#7', '#10', 'S7', 'S2')
CASES_P3 = ('R34_1944_10.5', 'R34_3888_10.5')
CASES_P4 = ('#7', '#10', 'S7', 'S2')


def load_model(device):
    cache = {}
    for path in sorted(Path('weights/v17_buckets').glob('*.json')):
        m = v14.QAIA_V14_NSym().to(device)
        m.load_v14(path, device)
        cache[path.stem] = m
    return cache


def make_cases(names, frames, device):
    out = {}
    for label, n, k, rw, snr, seed, bucket in CASES_P1:
        if names and label not in names:
            continue
        c = v14.make_case(n, k, rw, snr, seed, frames, device)
        c['name'] = label
        c['bucket'] = bucket
        out[label] = c
    return out


# ------------------------------------------------------------------ V17 step body
@torch.no_grad()
def run_model(m, L, ell, delta, geo_tup, draws, cfg=None, steps=STEPS, tcap=None,
              snaps=(), avg_from=0, unsat_from=-1):
    """Returns (u (B,S,N), snapshot dict {t: (B,S,N)}, u_avg times avg_from..steps-1,
    ever_zero (B,) any-track full-N parity satisfied at t>=unsat_from)."""
    cfg = cfg or {}
    mode = cfg.get('mode', 'v17')
    tcool = cfg.get('t_cool')           # None -> V17 hard envelope (38, width 8)
    u_max = cfg.get('u_max')            # None -> no wall
    mult = cfg.get('mult', 1.0)
    pmin = cfg.get('pert_floor_min')
    t_on = cfg.get('t_on', 10 ** 6)
    dt_scale = cfg.get('dt_scale', 0.0)

    p = m.effective()
    idx, weights, degree, lc4_m, lc4_i, is_par, scalars_geo = geo_tup
    b, nodes = L.shape
    mrows, width = idx.shape
    bs = b * TRACKS
    rep = lambda x: x.repeat_interleave(TRACKS, 0)
    Lr, delta_r, ell_rep = rep(L), rep(delta), rep(ell)
    l0, l1, l2, l3 = ell_rep.unbind(-1)
    rms = (Lr.square().mean(1, keepdim=True) + 1e-6).sqrt()
    z_w, z_scale, zu, zv, ze, zn, zc, zq1, zq2 = draws
    scale = torch.exp(p['a_div'] * z_scale).reshape(bs, 1)
    conf = torch.tanh(p['kappa0'] * Lr.abs())
    pert_floor = p['pert_floor']
    if pmin is not None:
        pert_floor = torch.clamp(pert_floor, min=pmin)
    low = pert_floor + (1. - pert_floor) * (1. - conf.square())
    w_mask = p['w_unif_mix'] + (1. - p['w_unif_mix']) * low
    sw0 = p['sigma_w0'] * mult
    w_n = torch.exp((sw0 * scale * w_mask * z_w).clamp(-2.0, 2.0))
    L_eff0 = Lr * w_n
    c0_eff = p['c0'] * (1. + (p['c0_par'] - 1.) * is_par)
    u = c0_eff * L_eff0 + (p['sigma_u0'] * mult * scale * rms * low) * torch.where(zu < 0, -1., 1.)
    v = (p['sigma_v0'] * scale * rms) * zv
    zero = torch.zeros_like(u)
    em = (p['sigma_em0'] * mult * scale * ze).exp().clamp(0.2, 8.)
    flat = idx.flatten()
    inv_w = weights.clamp_min(1.).reciprocal()
    w_minus = (weights - 1.).clamp_min(1.)
    inv_d, log_d = degree.clamp_min(1.).reciprocal(), degree.clamp_min(1.).log()
    rchk = p['delta_chk'].exp()
    log_n, rw_off = scalars_geo[0], scalars_geo[1]
    bscale = (p['beta_snr'] * delta_r + p['c_len_beta'] * log_n + p['c_rw_beta'] * rw_off).exp()
    lscale = (p['lam_snr'] * delta_r + p['c_len_lam'] * log_n).exp()
    cscale = (p['ch_snr'] * delta_r + p['c_len_ch'] * log_n + p['c_rw_ch'] * rw_off).exp()
    dt_len = (p['dt_snr'] * delta_r + p['c_len_dt'] * log_n + p['c_rw_dt'] * rw_off).exp()
    sor_len = (p['sor_snr'] * delta_r + p['c_len_sor'] * log_n + p['c_rw_sor'] * rw_off).exp()
    j_pair = torch.tanh(0.25 * (l0 - l1 - l2 + l3))[:, :nodes // 2].repeat_interleave(2, 1)
    lc4m = lc4_m[None, :]
    state = (u, v, zero, zero, zero, zero, zero, zero, zero, zero, zero,
             em, zero, zero, zero, p['sigma_q0'] * zq1, p['sigma_q0'] * zq2,
             torch.ones_like(u), torch.zeros_like(em), torch.zeros_like(em), w_n)
    prev_alg = torch.zeros_like(u)

    def gather(x, fill=0.):
        return F.pad(x, (0, 1), value=fill).index_select(1, flat).reshape(bs, mrows, width)

    def scatter(*edges):
        stack = torch.stack(edges).reshape(len(edges), bs, -1)
        return stack.new_zeros((len(edges), bs, nodes + 1)).index_add_(2, flat, stack)[..., :nodes].unbind(0)

    def envelope(tc):
        if tcool is None:
            return min(1., max(0., (38 - tc) / 8.))
        return float(torch.sigmoid(torch.tensor((tcool - tc) / 2.5)))

    def one_step(tc, st, no_noise=False):
        (u, v, du_prev, avg, chk1, chk2, chk3, chk4, ef, g2, prev,
         em, phi_prev, ni, le, q1, q2, e_ch, c1, c2, w_n) = st
        g = {key: p[key][tc] for key in v14.CURVE_SPECS}
        lrow = g['lambda0'] * (g['eta_rw'] * (weights - 7.) - g['gamma_c4'] * lc4_m).exp()
        ds = (-g['gamma_deg'] * log_d).exp() * (1. + (g['c_chk_par'] - 1.) * is_par)
        dts = (-g['gamma_tap_deg'] * log_d + g['gamma_tap_c4'] * lc4_i).exp()
        mou = envelope(tc)
        if no_noise:
            mou = 0.
        if tcool is None:
            w_n = 1. - g['rho_w'] * (1. - w_n) if tc < 38 else torch.ones_like(w_n)
        else:
            w_n = 1. - g['rho_w'] * mou * (1. - w_n)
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
        a_scale = g['alpha_loggap'].expand(bs, mrows)
        fm = 0.5 * (1. - parity)
        phi_row = gather(phi_prev).sum(-1) * inv_w
        mean_chi = (1. - sr.square()).sum(-1) * inv_w
        arg = (g['k_cac'] * (1. - em) + g['k_cac_hp'] * (em - parity)
               + (g['k_nb_sat'] * (1. - fm) + g['k_nb_unsat'] * fm) * phi_row
               + g['k_chi'] * (mean_chi - 0.5)
               + g['k_iso'] * (fm - phi_row).clamp_min(0.))
        if mou > 0:
            arg = arg + g['sig_chk_log'] * fm * zc[tc % zc.shape[0]]
        lam = lrow[None, :] * lscale * arg.clamp(-2.5, 2.5).exp()
        a_raw = (a_scale[:, :, None] * v14.exclusive_dim(sr, 2)).clamp(-0.99998, 0.99998)
        ga = (g['gamma_a'] + p['c_rw_ga'] * rw_off).clamp(0.65, 1.15)
        a = v14.smooth_signed_pow(a_raw, ga).clamp(-0.99998, 0.99998)
        at = 2. * torch.atanh(a)
        q1r, q2r = gather(q1), gather(q2)
        qs1 = sr * q1r
        qs1_sum = qs1.sum(-1)
        qs1_mean, q2_rms = qs1_sum * inv_w, q2r.square().sum(-1) * inv_w
        cof1, p1_1 = v14.dual_excluding_with_full(sr, (1. - sr.square()) * q1r)
        cof2, p1_2 = v14.dual_excluding_with_full(sr, (1. - sr.square()) * q2r)
        dpar1 = (p1_1 / w_minus.sqrt()).clamp(-2.5, 2.5)
        dpar2 = (p1_2 / w_minus.sqrt()).clamp(-2.5, 2.5)
        feat1 = torch.stack((c1, c2, parity, (em - 1.).clamp(-3., 3.), phi_row,
                             lc4m.expand_as(parity), qs1_mean, q2_rms - 0.5), -1)
        feat2 = torch.stack((c2, c1, parity, (em - 1.).clamp(-3., 3.), phi_row,
                             lc4m.expand_as(parity), qs1_mean, dpar1, dpar2, q2_rms - 0.5), -1)
        c1n = g['rho_c1'] * c1 + (1. - g['rho_c1']) * torch.tanh(
            (feat1 * v14.cos3(p['M_c1'], tc)).sum(-1) + v14.cos3(p['b_c1'], tc))
        c2n = g['rho_c2'] * c2 + (1. - g['rho_c2']) * torch.tanh(
            (feat2 * v14.cos3(p['M_c2'], tc)).sum(-1) + v14.cos3(p['b_c2'], tc))
        lam = lam * (p['w_olam1'] * c1n + p['w_olam2'] * c2n).clamp(-0.7, 0.7).exp()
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
        le_raw = g['rho_ecac'] * le + (1. - g['rho_ecac']) * (g['alpha_ecac'] - s2)
        le = le_raw
        check = check * (g['k_ecac'] * le).clamp(-1.5, 1.5).exp()
        oppose = ((lt * agg) < 0.).to(u.dtype) * phi
        e_ch_raw = g['rho_ech'] * e_ch + (1. - g['rho_ech']) * (-g['k_ech'] * oppose).exp().clamp(0.2, 1.5)
        if tcool is None:
            e_ch = e_ch_raw if tc < 38 else torch.ones_like(e_ch_raw)
        else:
            e_ch = 1. - mou * (1. - e_ch_raw)
        c_ch_eff = g['c_ch'] * (1. + (g['c_ch_par'] - 1.) * is_par)
        spin_partner = spin.unflatten(1, (nodes // 2, 2)).flip(2).flatten(1, 2)
        channel = c_ch_eff * cscale * (1. - g['rho_ch'] * s2) * lt * e_ch + g['c_qam_dir'] * j_pair * spin_partner
        kconf = g['K_conf'] * (1. + (p['K_conf_par'] - 1.) * is_par)
        force_1 = channel + g['eta_tr'] * spin * (1. - 0.99 * s2).clamp_min(0.).sqrt() + check - kconf * u
        ms1, ms2, mnb1, mcof1, mcof2 = scatter(
            a * c1n[:, :, None], a * c2n[:, :, None],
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
        force = force_2 + ((ds_dsb * f_dsb - tap_dsb) / pre).clamp(-24., 24.)
        if mou > 0:
            gate = mou * g['g_low'] * (1. - torch.tanh(p['kappa_ch'] * lt.abs()).square())
            rnd = rms * zn[tc % zn.shape[0]]
            ni = mou * (g['rho_ou'] * ni + g['sig_ou'] * phi * rnd)
            force = force - channel * gate + g['c_ou'] * mou * ni
            namp = 1. if tcool is None else mou
            force = force + namp * (g['sig_base_log'] + g['sig_frust_log'] * phi
                                    + g['sig_unc_log'] * (1. - s2)) * rnd
        else:
            ni = torch.zeros_like(ni)
        g2 = g['rho_rms'] * g2 + (1. - g['rho_rms']) * force.square()
        dt = g['dt'] * dt_len * (1. + (g['dt_par'] - 1.) * is_par)
        mu_eff = (g['mu'] * (1. + (g['mu_par'] - 1.) * is_par)).clamp(0., 0.995)
        v_new = mu_eff * v + dt * force / (1. + g['c_rms_log'] * g2).clamp_min(1e-6).sqrt()
        sor = g['sor_w'] * sor_len * (1. + (p['sor_par'] - 1.) * is_par)
        du_new = sor * v_new + g['c_cheb'] * du_prev
        u_new = u + du_new
        tcool_eff = 38 if tcool is None else tcool
        if u_max is not None and tc < tcool_eff:
            u_new = u_max * torch.tanh(u_new / u_max)
        new_st = (u_new, v_new, du_new, g['ema'] * avg + (1. - g['ema']) * chk, chk, chk1, chk2, chk3,
                  g['rho_sfc'] * ef + (1. - g['rho_sfc']) * ceff, g2, check,
                  g['rho_cac'] * em + (1. - g['rho_cac']) * parity, phi, ni, le,
                  q1n, q2n, e_ch, c1n, c2n, w_n)
        aux = dict(lt=lt, j_pair=j_pair, c_ch_eff=c_ch_eff, cscale=cscale, e_ch=e_ch,
                   kconf=kconf, lrow=lrow, lscale=lscale, ds=ds, pre=pre, beta=beta,
                   dts=dts, a_scale=a_scale, inv_d=inv_d, dt=dt, mu=mu_eff, g=g,
                   le=le, lam_f=lam_f, scale_a=(g['lam_dsb'] * lrow[None, :] * lscale), v=v_new)
        return new_st, du_new, aux

    def alg_force(u_hat, v_hat, prev_B, aux):
        """Fully balanced algebraic bSB corrector force (O(N)+O(M), zero tanh/exp in row loop)."""
        g = aux['g']
        xb = u_hat + g['eta_nag'] * v_hat
        gcav = g['gamma_cav'] * (1. - is_par) + g['gamma_cav_par'] * is_par
        za = (aux['beta'] * (xb - gcav * prev_B * aux['inv_d'])).clamp(-20., 20.)
        ra = torch.rsqrt(1. + za.square())
        sa = za * ra
        chia = ra * ra * ra
        sr_a = gather(sa, 1.)
        chia_r = gather(chia, 0.)
        aa = (aux['a_scale'][:, :, None] * v14.exclusive_dim(sr_a, 2)).clamp(-0.998, 0.998)
        inv_sq = torch.rsqrt((1. - aa.square()).clamp_min(0.004))
        inv_cu = (inv_sq * inv_sq * inv_sq).clamp_max(64.)
        coef = aux['lam_f']            # full in-step CAC + oscillator + omega/tau modulation
        raw_f = coef[..., None] * (aa * inv_sq)
        mf = g['log_mf'].exp()
        f_e = raw_f * torch.rsqrt(1. + (raw_f / mf).square())
        coef_tap = coef * aux['a_scale']
        gam_e = coef_tap.square()[..., None] * inv_cu * dual_excluding(sr_a.square(), chia_r)
        agg, gam = scatter(f_e, gam_e)
        tap = g['gtap_dsb'] * aux['beta'] * aux['dts'] * gam * sa
        chk_raw = (aux['ds'] * agg - tap) / aux['pre']
        kappa_a = torch.where(sa * chk_raw >= 0., g['kappa_gate'], g['kappa_opp'])
        chk_B = (1. - kappa_a * sa.square()) * chk_raw * (g['k_ecac'] * aux['le']).clamp(-1.5, 1.5).exp()
        sa_partner = sa.unflatten(1, (nodes // 2, 2)).flip(2).flatten(1, 2)
        ch_B = (aux['c_ch_eff'] * aux['cscale'] * (1. - g['rho_ch'] * sa.square()) * aux['lt'] * aux['e_ch']
                + g['c_qam_dir'] * aux['j_pair'] * sa_partner)
        F_B1 = ch_B + chk_B - aux['kconf'] * u_hat
        dir_a = F_B1 + g['c_v'] * v_hat
        dir_p = dir_a.unflatten(1, (nodes // 2, 2)).flip(2).flatten(1, 2)
        chia_p = chia.unflatten(1, (nodes // 2, 2)).flip(2).flatten(1, 2)
        dir_a = dir_a + g['c_qam_hvp'] * aux['j_pair'] * chia_p * dir_p
        node_scale = aux['ds'] / aux['pre']
        dir_row = gather(dir_a) - g['gamma_nb'] * gather(node_scale) * f_e
        dir_sat = dir_row * torch.rsqrt(1. + (dir_row / 8.).square())
        fac_row = gather((chia + g['eps_hvp']) * aux['beta'])
        coeff = dual_excluding(sr_a, fac_row * dir_sat)
        jvp, = scatter(coef_tap[..., None] * inv_cu * coeff)
        cav = (aux['ds'] * jvp - g['gamma_hvp_echo'] * gam * sa) / aux['pre']
        F_B = F_B1 + g['eta_hvp'] * cav.clamp(-24., 24.)
        return F_B, chk_B

    snaps_out = {}
    u_sum = None
    u_cnt = 0
    ever_zero = torch.zeros(b, dtype=torch.bool, device=L.device)
    for t in range(steps):
        tc = t if (tcap is None or t < STEPS) else tcap
        st, du, aux = one_step(tc, state)
        u_hat, v_hat, du_A = st[0], st[1], st[2]
        if mode == 'ref3' and t >= t_on:
            st2_in = (u_hat, v_hat, du_A) + st[3:]
            st2, du_B, _ = one_step(tc, st2_in, no_noise=True)
            st = st2
        elif mode == 'pc' and t >= t_on:
            F_B, chk_B = alg_force(u_hat, v_hat, prev_alg, aux)
            du_B = dt_scale * aux['dt'] * F_B / (1. + 0.25 * F_B.abs())
            st = (u_hat + du_B, v_hat, du_A + du_B) + st[3:]
            prev_alg = chk_B
        state = st
        if t in snaps:
            snaps_out[t] = state[0].reshape(b, TRACKS, nodes)
        if avg_from > 0 and t >= avg_from:
            us = state[0].reshape(b, TRACKS, nodes)
            u_sum = us if u_sum is None else u_sum + us
            u_cnt += 1
        if unsat_from >= 0 and t >= unsat_from:
            sh = torch.where(state[0] < 0, -1., 1.)
            sr_full = gather(sh, 1.)
            prod = v14.product_of(sr_full)
            z = (prod > 0.5).all(-1).reshape(b, TRACKS).any(-1)
            ever_zero = ever_zero | z
    u_avg = (u_sum / max(1, u_cnt)) if u_sum is not None else None
    return state[0].reshape(b, TRACKS, nodes), snaps_out, u_avg, ever_zero


# ------------------------------------------------------------------ readouts
def _bits(u):
    return (u < 0).long()


def ell_score(b, ell, rows):
    """Exact codeword LL for a (B,k) candidate (v14.exact_ll needs a track dim)."""
    return v14.exact_ll(b.unsqueeze(1), ell, rows)[:, 0]


def pick_best(cand, ell, rows):
    """cand: list of (B,k) bit tensors.  Single-pass exact-LL scoring, argmax."""
    score = torch.stack([ell_score(c, ell, rows) for c in cand], 1)
    pick = score.argmax(1)
    stack = torch.stack(cand, 1)
    ar = torch.arange(stack.shape[0], device=stack.device)
    return stack[ar, pick]


def readout_p1a(u6, ell, rows, k):
    ui = u6[..., :k]
    bits6 = [_bits(ui[:, s]) for s in range(TRACKS)]
    ll6 = torch.stack([ell_score(b, ell, rows) for b in bits6], 1)
    gap = ll6.amax(1, keepdim=True) - ll6
    cand = list(bits6)
    cand.append(_bits(ui.sum(1)))
    ws = {}
    for tau in (0.5, 1.2, 2.5, 5.0):
        w = (-gap / tau).softmax(1).to(ui.dtype)[..., None]
        ws[tau] = w
        cand.append(_bits((ui * w).sum(1)))
    cand.append(_bits(((0.5 * ui).tanh() * ws[5.0]).sum(1)))
    for topn in (2, 3):
        idx = ll6.topk(topn, 1).indices
        sub = torch.gather(ui, 1, idx[..., None].expand(-1, -1, k))
        cand.append(_bits(sub.mean(1)))
    cand.append(_bits(torch.sign(ui).sum(1)))
    return pick_best(cand, ell, rows)


def readout_p1b(u6, snaps, u_avg, ell, rows, k):
    ui = u6[..., :k]
    bits6 = [_bits(ui[:, s]) for s in range(TRACKS)]
    ll6 = torch.stack([ell_score(b, ell, rows) for b in bits6], 1)
    gap = ll6.amax(1, keepdim=True) - ll6
    cand = list(bits6)
    cand.append(_bits(ui.sum(1)))
    ws = {}
    for tau in (0.5, 1.2, 2.5, 5.0):
        w = (-gap / tau).softmax(1).to(ui.dtype)[..., None]
        ws[tau] = w
        cand.append(_bits((ui * w).sum(1)))
    cand.append(_bits(((0.5 * ui).tanh() * ws[5.0]).sum(1)))
    for topn in (2, 3):
        idx = ll6.topk(topn, 1).indices
        sub = torch.gather(ui, 1, idx[..., None].expand(-1, -1, k))
        cand.append(_bits(sub.mean(1)))
    cand.append(_bits(torch.sign(ui).sum(1)))
    for t in sorted(snaps):
        su = snaps[t][..., :k]
        for s in range(TRACKS):
            cand.append(_bits(su[:, s]))
    ua = u_avg[..., :k]
    for s in range(TRACKS):
        cand.append(_bits(ua[:, s]))
    cand.append(_bits(ua.sum(1)))
    for tau in (0.5, 1.2, 2.5, 5.0):
        w = (-gap / tau).softmax(1).to(ua.dtype)[..., None]
        cand.append(_bits((ua * w).sum(1)))
    return pick_best(cand, ell, rows)


def score(m, case, cfg, readout, chunk=50, steps=STEPS, tcap=None):
    device = case['L'].device
    k = case['k']
    errors = 0
    hist = {'ever': 0, 'fail': 0, 'fail_ever': 0}
    for start in range(0, case['frames'], chunk):
        stop = min(start + chunk, case['frames'])
        L, ell, delta = case['L'][start:stop], case['ell'][start:stop], case['delta'][start:stop]
        draws = v14.make_draws(L, case['n'], case['m'], case['seed'] + 7919 + start)
        snaps = (34, 38, 42, 45, 47) if readout == 'p1b' else ()
        u, sn, uavg, ever = run_model(m, L, ell, delta, case['geo'], draws, cfg=cfg,
                                      steps=steps, tcap=tcap, snaps=snaps,
                                      avg_from=40 if readout == 'p1b' else 0,
                                      unsat_from=34 if readout == 'p1b' else -1)
        ui = u[..., :k]
        if readout == 'base':
            pred, _ = v14.readout(ui, ell, case['rows'])
        elif readout == 'p1a':
            pred = readout_p1a(u, ell, case['rows'], k)
        else:
            pred = readout_p1b(u, sn, uavg, ell, case['rows'], k)
        truth = case['info'][start:stop]
        err = pred != truth
        errors += int(err.sum())
        if readout == 'p1b':
            ev = ever.cpu()
            bad = err.any(1).cpu()
            hist['ever'] += int(ev.sum())
            hist['fail'] += int(bad.sum())
            hist['fail_ever'] += int((bad & ev).sum())
    ber = errors / float(case['frames'] * k)
    return -10. * math.log10(max(ber, 1e-10)), hist


def fmt(res):
    return ' '.join(f"{n}={v:.3f}" for n, v in res.items())


# ------------------------------------------------------------------ probes
def probe_p1(models, cases, device):
    out = {}
    print('\n=== P1 readout variants (zero training) ===', flush=True)
    for tag in ('base', 'p1a', 'p1b'):
        res, t0 = {}, time.perf_counter()
        h_ever = h_fail = h_fe = 0
        for name, c in cases.items():
            sc, hist = score(models[c['bucket']], c, {}, tag)
            res[name] = sc
            if tag == 'p1b':
                h_ever += hist['ever']; h_fail += hist['fail']; h_fe += hist['fail_ever']
        out[tag] = res
        mean = sum(res.values()) / len(res)
        print(f'P1 {tag:4s} mean={mean:.3f} ({time.perf_counter()-t0:.0f}s) | {fmt(res)}', flush=True)
        if tag == 'p1b':
            print(f'P1b late-trajectory oracle: frames hitting full-N unsat=0 in [34..49] = {h_ever}, '
                  f'failed frames = {h_fail}, failed-but-valid-at-some-late-t = {h_fe}', flush=True)
    print('\nP1 per-case delta vs Base:', flush=True)
    for name in cases:
        b = out['base'][name]
        print(f'  {name:16s} Base={b:6.2f} P1a={out["p1a"][name]-b:+6.2f} P1b={out["p1b"][name]-b:+6.2f}', flush=True)
    ma = sum(out['p1a'].values()) / len(out['p1a'])
    mb = sum(out['p1b'].values()) / len(out['p1b'])
    m0 = sum(out['base'].values()) / len(out['base'])
    print(f'P1 SUMMARY Base={m0:.3f} P1a={ma:.3f}({ma-m0:+.3f}) P1b={mb:.3f}({mb-m0:+.3f})', flush=True)
    which = 'p1b' if mb - ma >= 0.08 else 'p1a'
    print(f'P1 SELECT (rule: p1b if >=+0.08 over p1a) -> {which}', flush=True)
    return out, which


def probe_p2(models, cases, device):
    out = {}
    names = [n for n in CASES_P2 if n in cases]
    print('\n=== P2 late algebraic corrector attribution ===', flush=True)
    base = {n: score(models[cases[n]['bucket']], cases[n], {}, 'base')[0] for n in names}
    print(f'P2 Ref0 (V17 T=50) : {fmt(base)}', flush=True)
    r1 = {n: score(models[cases[n]['bucket']], cases[n], {}, 'base', steps=100, tcap=42)[0] for n in names}
    print(f'P2 Ref1 (T=100)    : {fmt(r1)}', flush=True)
    rows = []
    for t_on in (26, 32, 38):
        cfg = dict(mode='ref3', t_on=t_on)
        vals = {n: score(models[cases[n]['bucket']], cases[n], cfg, 'base')[0] for n in names}
        rows.append(('ref3', t_on, 0.0, vals))
        print(f'P2 Ref3_late t_on={t_on:2d}: {fmt(vals)}', flush=True)
    for t_on in (24, 30, 36):
        for dts in (0.20, 0.35, 0.55):
            cfg = dict(mode='pc', t_on=t_on, dt_scale=dts)
            vals = {n: score(models[cases[n]['bucket']], cases[n], cfg, 'base')[0] for n in names}
            rows.append(('pc', t_on, dts, vals))
            d71 = (vals.get('#7', 0) - base.get('#7', 0) + vals.get('#10', 0) - base.get('#10', 0)) / 2.
            print(f'P2 1A_late t_on={t_on:2d} dt={dts:.2f}: d710={d71:+.3f} | {fmt(vals)}', flush=True)
    best = None
    for kind, t_on, dts, vals in rows:
        if kind != 'pc':
            continue
        d710 = (vals.get('#7', 0) - base.get('#7', 0) + vals.get('#10', 0) - base.get('#10', 0)) / 2.
        ds7 = vals.get('S7', 0) - base.get('S7', 0)
        ok = d710 >= 0.20 and ds7 >= -0.10
        if ok and (best is None or d710 > best[0]):
            best = (d710, t_on, dts, vals)
    if best:
        print(f'P2 SELECT 1A_late t_on={best[1]} dt={best[2]:.2f} d710={best[0]:+.3f} -> MERGE', flush=True)
    else:
        print('P2 SELECT 1A_late -> REJECT (no config meets +0.20 dB on #7/#10 with S7 >= -0.10)', flush=True)
    out = dict(base=base, ref1=r1, rows=[dict(kind=k, t_on=t, dt=d, vals=v) for k, t, d, v in rows],
               select=(None if not best else dict(t_on=best[1], dt=best[2])))
    return out


def probe_p3(models, cases, device):
    out = {}
    names = [n for n in CASES_P3 if n in cases]
    if not names:
        return out
    print('\n=== P3 R=3/4 trajectory-collapse break-in ===', flush=True)
    base = {n: score(models[cases[n]['bucket']], cases[n], {}, 'base')[0] for n in names}
    print(f'P3 mult=1.0 : {fmt(base)}', flush=True)
    rows = [dict(mult=1.0, vals=base)]
    for mult in (1.8, 2.8, 4.0):
        cfg = dict(mult=mult, pert_floor_min=0.25)
        vals = {n: score(models[cases[n]['bucket']], cases[n], cfg, 'base')[0] for n in names}
        rows.append(dict(mult=mult, vals=vals))
        print(f'P3 mult={mult:.1f} : {fmt(vals)}', flush=True)
    best = max(rows, key=lambda r: sum(r['vals'].values()) / len(r['vals']))
    print(f'P3 SELECT mult={best["mult"]}', flush=True)
    out['rows'] = rows
    out['select'] = best['mult']
    return out


def probe_p4(models, cases, device):
    names = [n for n in CASES_P4 if n in cases]
    print('\n=== P4 cooling window t_cool + soft potential wall u_max ===', flush=True)
    base = {n: score(models[cases[n]['bucket']], cases[n], {}, 'base')[0] for n in names}
    print(f'P4 V17 hard (38)  : {fmt(base)}  mean={sum(base.values())/len(base):.3f}', flush=True)
    rows = []
    for tcool in (26, 30, 34, 38):
        for umax in (6.0, 10.0, 16.0, None):
            cfg = dict(t_cool=float(tcool), u_max=umax)
            vals = {n: score(models[cases[n]['bucket']], cases[n], cfg, 'base')[0] for n in names}
            mean = sum(vals.values()) / len(vals)
            rows.append(dict(t_cool=tcool, u_max=umax, vals=vals, mean=mean))
            tag = 'off' if umax is None else f'{umax:.0f}'
            print(f'P4 t_cool={tcool} u_max={tag:3s}: mean={mean:.3f} | {fmt(vals)}', flush=True)
    best = max(rows, key=lambda r: r['mean'])
    print(f'P4 SELECT t_cool={best["t_cool"]} u_max={best["u_max"]} mean={best["mean"]:.3f}', flush=True)
    return dict(base=base, rows=rows, select=best)


def validate(models, device):
    c = v14.make_case(1944, 972, 7, 6.0, 99006, 8, device)
    c['name'] = '#7'
    m = models['R12_rw7_L']
    mine = score(m, c, {}, 'base')[0]
    ref = v14.eval_model(m, [c], device)[0]['score']
    print(f'VALIDATE #7 8f: copy={mine:.6f} v14={ref:.6f} delta={mine-ref:+.2e}', flush=True)
    assert abs(mine - ref) < 1e-9
    print('VALIDATE PASS', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--frames', type=int, default=200)
    ap.add_argument('--cases', type=str, default='')
    ap.add_argument('--validate', action='store_true')
    ap.add_argument('--p1', action='store_true')
    ap.add_argument('--p2', action='store_true')
    ap.add_argument('--p3', action='store_true')
    ap.add_argument('--p4', action='store_true')
    ap.add_argument('--all', action='store_true')
    args = ap.parse_args()
    dev = torch.device('cuda:0')
    models = load_model(dev)
    if args.validate:
        validate(models, dev)
        return
    want = [x.strip() for x in args.cases.split(',') if x.strip()]
    cases = make_cases(set(want) if want else None, args.frames, dev)
    res = {}
    if args.p1 or args.all:
        res['P1'], res['P1_select'] = probe_p1(models, cases, dev)
    sub = {k: v for k, v in cases.items() if k in CASES_P2}
    if (args.p2 or args.all) and sub:
        res['P2'] = probe_p2(models, sub, dev)
    sub = {k: v for k, v in cases.items() if k in CASES_P3}
    if (args.p3 or args.all) and sub:
        res['P3'] = probe_p3(models, sub, dev)
    sub = {k: v for k, v in cases.items() if k in CASES_P4}
    if (args.p4 or args.all) and sub:
        res['P4'] = probe_p4(models, sub, dev)
    Path('weights/task40_phase1.json').write_text(
        json.dumps(res, indent=1, default=str), encoding='utf-8')


if __name__ == '__main__':
    main()
