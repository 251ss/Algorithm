"""Gate PC-0 zero-training probe: heterogeneous balanced predictor-corrector.

Step 1A: per step, run the exact V17 predictor (preconditioned midpoint u_hat, u not written),
then apply a fully balanced algebraic bSB corrector force F_B(u_hat) and an L1 algebraic-damped
displacement du_B, writing u only once: u <- u + du_A + du_B.

Step 1B: causal attribution of the T=50 -> T=100 gain
  Ref0 standard V17 T=50
  Ref1 standard V17 T=100 (extra 50 steps frozen at t=42)
  Ref2 standard V17 T=50 with dt scaled by 1.3 / 1.6
  Ref3 same-family hyperbolic second sub-step at u_hat (min-state / full-state updates)

Diagnostic only; not a submission candidate.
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

CASES = (
    ('#7', 1944, 972, 7, 6.0, 99006),
    ('#10', 3888, 1944, 7, 6.0, 99009),
    ('S7', 3888, 1944, 8, 6.5, 99210),
    ('S2', 648, 324, 9, 6.8, 99202),
)
BUCKET_BY_RW = {7: 'R12_rw7_L', 8: 'R12_rw8_L', 9: 'R12_rw9_S'}
CASE_BUCKET = {'#7': 'R12_rw7_L', '#10': 'R12_rw7_L', 'S7': 'R12_rw8_L', 'S2': 'R12_rw9_S'}

# 12 zero-training configurations: (beta_scale, lam_scale, dt_scale, v_mode)
GRID = (
    (0.7, 0.5, 0.50, 'keep'), (0.7, 1.0, 0.50, 'keep'), (0.7, 1.5, 0.50, 'keep'),
    (1.0, 0.5, 0.50, 'keep'), (1.0, 1.0, 0.50, 'keep'), (1.0, 1.5, 0.50, 'keep'),
    (1.3, 0.5, 0.50, 'keep'), (1.3, 1.0, 0.50, 'keep'), (1.3, 1.5, 0.50, 'keep'),
    (1.0, 1.0, 0.25, 'keep'), (1.0, 1.0, 0.85, 'keep'), (1.0, 1.0, 0.50, 'update'),
)


def load_models(device):
    models = {}
    for name in ('R12_rw7_L', 'R12_rw8_L', 'R12_rw9_S'):
        m = v14.QAIA_V14_NSym().to(device)
        m.load_v14(Path(f'weights/v17_buckets/{name}.json'), device)
        models[name] = m
    return models


@torch.no_grad()
def run_model(m, L, ell, delta, geo_tup, draws, mode='v17', cfg=None,
              steps=STEPS, tcap=None, dt_mult=1.0):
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
    low = p['pert_floor'] + (1. - p['pert_floor']) * (1. - conf.square())
    w_mask = p['w_unif_mix'] + (1. - p['w_unif_mix']) * low
    w_n = torch.exp((p['sigma_w0'] * scale * w_mask * z_w).clamp(-2.0, 2.0))
    L_eff0 = Lr * w_n
    c0_eff = p['c0'] * (1. + (p['c0_par'] - 1.) * is_par)
    u = c0_eff * L_eff0 + (p['sigma_u0'] * scale * rms * low) * torch.where(zu < 0, -1., 1.)
    v = (p['sigma_v0'] * scale * rms) * zv
    zero = torch.zeros_like(u)
    em = (p['sigma_em0'] * scale * ze).exp().clamp(0.2, 8.)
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
    prev_B = torch.zeros_like(u)

    def gather(x, fill=0.):
        return F.pad(x, (0, 1), value=fill).index_select(1, flat).reshape(bs, mrows, width)

    def scatter(*edges):
        stack = torch.stack(edges).reshape(len(edges), bs, -1)
        return stack.new_zeros((len(edges), bs, nodes + 1)).index_add_(2, flat, stack)[..., :nodes].unbind(0)

    def one_step(tc, st):
        (u, v, du_prev, avg, chk1, chk2, chk3, chk4, ef, g2, prev,
         em, phi_prev, ni, le, q1, q2, e_ch, c1, c2, w_n) = st
        g = {key: p[key][tc] for key in v14.CURVE_SPECS}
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
        a_scale = g['alpha_loggap'].expand(bs, mrows)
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
        if mou:
            gate = mou * g['g_low'] * (1. - torch.tanh(p['kappa_ch'] * lt.abs()).square())
            rnd = rms * zn[tc]
            ni = mou * (g['rho_ou'] * ni + g['sig_ou'] * phi * rnd)
            force = force - channel * gate + g['c_ou'] * mou * ni
            force = force + (g['sig_base_log'] + g['sig_frust_log'] * phi
                             + g['sig_unc_log'] * (1. - s2)) * rnd
        else:
            ni = torch.zeros_like(ni)
        g2 = g['rho_rms'] * g2 + (1. - g['rho_rms']) * force.square()
        dt = g['dt'] * dt_len * (1. + (g['dt_par'] - 1.) * is_par) * dt_mult
        mu_eff = (g['mu'] * (1. + (g['mu_par'] - 1.) * is_par)).clamp(0., 0.995)
        v_new = mu_eff * v + dt * force / (1. + g['c_rms_log'] * g2).clamp_min(1e-6).sqrt()
        sor = g['sor_w'] * sor_len * (1. + (p['sor_par'] - 1.) * is_par)
        du_new = sor * v_new + g['c_cheb'] * du_prev
        u_new = u + du_new
        new_st = (u_new, v_new, du_new, g['ema'] * avg + (1. - g['ema']) * chk, chk, chk1, chk2, chk3,
                  g['rho_sfc'] * ef + (1. - g['rho_sfc']) * ceff, g2, check,
                  g['rho_cac'] * em + (1. - g['rho_cac']) * parity, phi, ni, le,
                  q1n, q2n, e_ch, c1, c2, w_n)
        aux = dict(lt=lt, j_pair=j_pair, c_ch_eff=c_ch_eff, cscale=cscale, e_ch=e_ch,
                   kconf=kconf, lrow=lrow, lscale=lscale, ds=ds, pre=pre, beta=beta,
                   dts=dts, a_scale=a_scale, inv_d=inv_d, dt=dt, mu=mu_eff, g=g,
                   g2=g2, v=v_new)
        return new_st, du_new, aux

    def alg_force(u_hat, v_hat, prev_B, aux, cfg):
        g = aux['g']
        xb = u_hat + g['eta_nag'] * v_hat
        gcav = g['gamma_cav'] * (1. - is_par) + g['gamma_cav_par'] * is_par
        za = (cfg['beta_scale'] * aux['beta'] * (xb - gcav * prev_B * aux['inv_d'])).clamp(-20., 20.)
        ra = torch.rsqrt(1. + za.square())
        sa = za * ra
        chia = ra * ra * ra
        sr_a = gather(sa, 1.)
        chia_r = gather(chia, 0.)
        aa = (aux['a_scale'][:, :, None] * v14.exclusive_dim(sr_a, 2)).clamp(-0.998, 0.998)
        inv_sq = torch.rsqrt((1. - aa.square()).clamp_min(0.004))
        inv_cu = (inv_sq * inv_sq * inv_sq).clamp_max(64.)
        coef = cfg['lam_scale'] * aux['lrow'][None, :] * aux['lscale']
        raw_f = coef[..., None] * (aa * inv_sq)
        mf = g['log_mf'].exp()
        f_e = raw_f * torch.rsqrt(1. + (raw_f / mf).square())
        coef_tap = coef * aux['a_scale']
        gam_e = coef_tap.square()[..., None] * inv_cu * dual_excluding(sr_a.square(), chia_r)
        agg, gam = scatter(f_e, gam_e)
        tap = g['gtap_dsb'] * aux['beta'] * aux['dts'] * gam * sa
        chk_B = (aux['ds'] * agg - tap) / aux['pre']
        sa_partner = sa.unflatten(1, (nodes // 2, 2)).flip(2).flatten(1, 2)
        ch_B = (aux['c_ch_eff'] * aux['cscale'] * (1. - g['rho_ch'] * sa.square()) * aux['lt'] * aux['e_ch']
                + g['c_qam_dir'] * aux['j_pair'] * sa_partner)
        F_B1 = ch_B + chk_B - aux['kconf'] * u_hat
        dir_a = F_B1 + 0.2 * v_hat
        dir_p = dir_a.unflatten(1, (nodes // 2, 2)).flip(2).flatten(1, 2)
        chia_p = chia.unflatten(1, (nodes // 2, 2)).flip(2).flatten(1, 2)
        dir_a = dir_a + 0.2 * aux['j_pair'] * chia_p * dir_p
        node_scale = aux['ds'] / aux['pre']
        dir_row = gather(dir_a) - 0.5 * gather(node_scale) * f_e
        dir_sat = dir_row * torch.rsqrt(1. + (dir_row / 8.).square())
        fac_row = gather((chia + 0.015) * aux['beta'])
        coeff = dual_excluding(sr_a, fac_row * dir_sat)
        jvp, = scatter(coef_tap[..., None] * inv_cu * coeff)
        cav = (aux['ds'] * jvp - 0.2 * gam * sa) / aux['pre']
        F_B = F_B1 + g['eta_hvp'] * cav.clamp(-24., 24.)
        return F_B, chk_B

    for t in range(steps):
        tc = t if (tcap is None or t < STEPS) else tcap
        st, du, aux = one_step(tc, state, )
        u_hat, v_hat, du_A = st[0], st[1], st[2]
        if mode == 'pc':
            F_B, chk_B = alg_force(u_hat, v_hat, prev_B, aux, cfg)
            du_B = cfg['dt_scale'] * aux['dt'] * F_B / (1. + 0.25 * F_B.abs())
            if cfg['v_mode'] == 'update':
                v_new = aux['mu'] * v_hat + cfg['dt_scale'] * aux['dt'] * F_B / (1. + 0.25 * F_B.abs())
            else:
                v_new = v_hat
            st = (u_hat + du_B, v_new, du_A + du_B) + st[3:]
            prev_B = chk_B
        elif mode == 'ref3':
            st2_in = (u_hat, v_hat, zero) + st[3:]
            st2, du_B, _ = one_step(tc, st2_in)
            if cfg['ref3_full']:
                st = st2
            else:
                st = (st2[0], st2[1], st2[2]) + st[3:]
        state = st
    return state[0].reshape(b, TRACKS, nodes)


@torch.no_grad()
def score(m, case, mode='v17', cfg=None, steps=STEPS, tcap=None, dt_mult=1.0, chunk=50):
    device = case['L'].device
    k = case['k']
    errors = 0
    for start in range(0, case['frames'], chunk):
        stop = min(start + chunk, case['frames'])
        L, ell, delta = case['L'][start:stop], case['ell'][start:stop], case['delta'][start:stop]
        draws = v14.make_draws(L, case['n'], case['m'], case['seed'] + 7919 + start)
        u = run_model(m, L, ell, delta, case['geo'], draws, mode=mode, cfg=cfg,
                      steps=steps, tcap=tcap, dt_mult=dt_mult)
        ui = u[..., :k]
        pred, _ = v14.readout(ui, ell, case['rows'])
        errors += int((pred != case['info'][start:stop]).sum())
    ber = errors / float(case['frames'] * k)
    return -10. * math.log10(max(ber, 1e-10))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--frames', type=int, default=200)
    ap.add_argument('--cases', type=str, default='')
    ap.add_argument('--validate', action='store_true')
    ap.add_argument('--ref', action='store_true')
    ap.add_argument('--grid', action='store_true')
    ap.add_argument('--grid-cases', type=str, default='#7,#10,S7,S2')
    args = ap.parse_args()
    dev = torch.device('cuda:0')
    models = load_models(dev)
    want = [x.strip() for x in args.cases.split(',') if x.strip()]
    cases = {}
    for name, n, kk, rw, snr, seed in CASES:
        if want and name not in want:
            continue
        c = v14.make_case(n, kk, rw, snr, seed, args.frames, dev)
        c['name'] = name
        cases[name] = c

    if args.validate:
        case = cases.get('#7') or v14.make_case(1944, 972, 7, 6.0, 99006, 8, dev)
        m = models['R12_rw7_L']
        mine = score(m, case, mode='v17')
        ref = v14.eval_model(m, [case], dev)[0]['score']
        print(f'VALIDATE #7 {case["frames"]}f: copy={mine:.6f} v14={ref:.6f} delta={mine-ref:+.2e}', flush=True)
        return

    if args.grid:
        names = [x.strip() for x in args.grid_cases.split(',') if x.strip()]
        t0 = time.perf_counter()
        base = {nm: score(models[CASE_BUCKET[nm]], cases[nm], mode='v17') for nm in names}
        print('REF0 ' + ' '.join(f'{nm}={base[nm]:.3f}' for nm in names), flush=True)
        rows = []
        for gi, cfg in enumerate(GRID):
            c = dict(beta_scale=cfg[0], lam_scale=cfg[1], dt_scale=cfg[2], v_mode=cfg[3])
            vals = {}
            for nm in names:
                vals[nm] = score(models[CASE_BUCKET[nm]], cases[nm], mode='pc', cfg=c)
            d710 = (vals.get('#7', 0) - base.get('#7', 0) + vals.get('#10', 0) - base.get('#10', 0)) / 2.
            row = dict(cfg=cfg, vals=vals, d710=d710)
            rows.append(row)
            ds = ' '.join(f'{nm}={vals[nm]:.3f}({vals[nm]-base[nm]:+.3f})' for nm in names)
            print(f'GRID {gi:02d} b={cfg[0]} l={cfg[1]} dt={cfg[2]} {cfg[3]:6s} d710={d710:+.3f} | {ds}', flush=True)
        print(f'GRID DONE {time.perf_counter()-t0:.0f}s', flush=True)
        best = max(rows, key=lambda r: r['d710'])
        print(f'GRID BEST cfg={best["cfg"]} d710={best["d710"]:+.3f}', flush=True)
        Path('weights/task39_grid.json').write_text(json.dumps(
            [{'cfg': r['cfg'], 'vals': r['vals'], 'd710': r['d710']} for r in rows]), encoding='utf-8')
        return

    if args.ref:
        refcases = [cases[nm] for nm in ('#7', '#10') if nm in cases]
        m = models['R12_rw7_L']
        t0 = time.perf_counter()
        r0 = [score(m, c, mode='v17') for c in refcases]
        r1 = [score(m, c, mode='v17', steps=100, tcap=42) for c in refcases]
        r2a = [score(m, c, mode='v17', dt_mult=1.3) for c in refcases]
        r2b = [score(m, c, mode='v17', dt_mult=1.6) for c in refcases]
        r3m = [score(m, c, mode='ref3', cfg=dict(ref3_full=False, beta_scale=1, lam_scale=1, dt_scale=0, v_mode='keep')) for c in refcases]
        r3f = [score(m, c, mode='ref3', cfg=dict(ref3_full=True, beta_scale=1, lam_scale=1, dt_scale=0, v_mode='keep')) for c in refcases]
        def show(tag, vals):
            print(f'{tag:6s} ' + ' '.join(f'{c["name"]}={v:.3f}' for c, v in zip(refcases, vals))
                  + f' mean={sum(vals)/len(vals):.3f}', flush=True)
        show('REF0', r0); show('REF1', r1); show('REF2a', r2a); show('REF2b', r2b)
        show('REF3m', r3m); show('REF3f', r3f)
        print(f'REF DONE {time.perf_counter()-t0:.0f}s', flush=True)
        return

    print('nothing to do: pass --validate/--grid/--ref', flush=True)


if __name__ == '__main__':
    main()
