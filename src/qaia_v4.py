"""Task 24 v13: DU-QAIA-V4.

Six trajectories per frame run the same node-state dynamics (u, v, s_bar, e_f, g2,
chk_prev) with a check-level CIM-CAC error state e_m. Every step draws a random
two-block Gauss-Seidel split: half A updates u[i] for i in A_t, half B for i in
B_t, so each u[i] moves exactly once per step. All diversity comes from each
trajectory's own xorshift64 stream (initial state, temperature jitter, block
bits, frustration noise); no lane carries its own hyperparameter.

Training uses native CUDA math and the Rust kernel native f32 math; neither
mirrors the other bit for bit, so agreement is judged on decoded words. Every
bucket is stored as 33 int8 curves with binary16 endpoints plus 10 binary16
scalars (1802 B).
"""
from __future__ import annotations

import base64
import json
import math
import os
import pathlib
import sys

from typing import Mapping

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import qaia_infer as qi
import synth_data as sd

ROOT = pathlib.Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / 'weights'
STEPS, STATES = 50, 6
LENGTHS, RATES, BANDS, BAND_LIMITS = qi.LENGTHS, qi.RATES, qi.BANDS, qi.BAND_LIMITS
SEGS = ('low', 'mid', 'high')
SEG_EDGES = ((6.40, 7.25), (9.40, 10.25), (10.90, 11.75))   # upper edge of low / mid for each rate
SNR_MID = (6.75, 9.75, 11.25)
GEOMS = tuple((n, round(n * r), band) for n in LENGTHS for r, bands in zip(RATES, BANDS) for band in bands)
KEYS = tuple((*g, seg) for g in GEOMS for seg in SEGS)
SCHEMA = (15, 'DUQaiaV4', STEPS, STATES, 'int8')
SCHEMA_FIELDS = qi.SCHEMA_FIELDS
SEED = 0x9E3779B97F4A7C15
_LN10_OVER_10 = 0.23025850929940458

# ------------------------------------------------------------------ parameters
# Curve name -> (kind, raw clamp, initial effective value). Stored domain: 'log' curves keep
# ln(value), 'loggap' keeps ln(1 - value), the others keep the effective value.
_lin = np.linspace
SPEC = {
    'beta': ('exp', -3., 2., _lin(.25, .70, STEPS)),
    'delta_chk': ('lin', -1., 2.4, 0.),
    'eta_nag': ('sig', None, None, .35),
    'mu': ('sig', None, None, .70),
    'dt': ('exp', -3.5, 1.2, .28),
    'c_ch': ('exp', -2.5, 2., .95),
    'alpha_loggap': ('loggap', -11., -.7, 1. - np.exp(_lin(np.log(.03), np.log(.001), STEPS))),
    'lambda0': ('exp', -2.5, 2., .88),
    'eta_rw': ('lin', -2., 2., 0.),
    'gamma_deg': ('lin', -3., 3., .12),
    'gamma_tap': ('lin', -4., 8., .45),
    'gamma_tap_deg': ('lin', -3., 3., 0.),
    'c_pre_log': ('log', -7., 2., .02),
    'ema': ('sig', None, None, .48),
    'q_qam': ('sig', None, None, _lin(.30, .92, STEPS)),
    'c_ext_qam': ('exp', -3., 2., .50),
    'k_sfc': ('lin', -1.5, 2.5, -.15),
    'rho_sfc': ('sig', None, None, .65),
    'c_rms_log': ('log', -7., 2., .01),
    'rho_rms': ('sig', None, None, .80),
    'omega': ('lin', -1.5, 1.5, .10),
    'tau': ('sig95', None, None, .07),
    'eta_tr': ('lin', -3., 3., 0.),
    'kappa_gate': ('sig95', None, None, .045),
    'kappa_opp': ('sig95', None, None, .045),
    'rho_ch': ('sig95', None, None, .045),
    'rho_cac': ('sig', None, None, .75),
    'k_cac': ('lin', -1.5, 2., .05),
    'k_cac_hp': ('lin', -1.5, 1.5, 0.),
    'sig_base_log': ('log', -8., 1., _lin(.04, .001, STEPS)),
    'sig_frust_log': ('log', -8., 2., _lin(.40, .010, STEPS)),
    'sig_unc_log': ('log', -8., 1., _lin(.08, .002, STEPS)),
    'sig_chk_log': ('log', -8., 1., _lin(.22, .008, STEPS)),
}
CURVES = tuple(SPEC)
SCALAR_SPEC = {'c0': ('exp', .20), 'sigma_u0': ('exp', .35), 'sigma_v0': ('exp', .05), 'kappa0': ('exp', .40),
               'pert_floor': ('half', .10), 'sig_traj_b': ('exp', .12),
               'beta_snr': ('lin', 0.), 'lam_snr': ('lin', 0.), 'tap_snr': ('lin', 0.), 'ch_snr': ('lin', 0.)}
SCALARS = tuple(SCALAR_SPEC)
BUCKET_BYTES = len(CURVES) * (STEPS + 4) + 2 * len(SCALARS)
LOG_DOMAIN = ('c_pre_log', 'c_rms_log', 'sig_base_log', 'sig_frust_log', 'sig_unc_log', 'sig_chk_log')


def rate_index(rate: float) -> int:
    return min(range(len(RATES)), key=lambda i: abs(RATES[i] - rate))


def choose_config(n: int, k: int, mean_rw: float, snr: float | None = None) -> tuple[int, int, str, str]:
    """Bucket key: nearest length and rate, row-weight band, SNR segment (mid when SNR is unusable)."""
    ri = rate_index(k / n)
    length = min(LENGTHS, key=lambda size: abs(size - n))
    band = BANDS[ri][sum(mean_rw > edge for edge in BAND_LIMITS[ri])]
    snr32 = float(np.float32(snr)) if snr is not None else math.nan
    seg = 'mid'
    if math.isfinite(snr32):
        seg = 'low' if snr32 <= SEG_EDGES[ri][0] else 'mid' if snr32 <= SEG_EDGES[ri][1] else 'high'
    return length, round(length * RATES[ri]), band, seg


def seg_range(rate: float, seg: str) -> tuple[float, float]:
    lo, hi = sd.SNR_RANGES[rate]
    edges = SEG_EDGES[rate_index(rate)]
    return {'low': (lo, edges[0]), 'mid': (edges[0], edges[1]), 'high': (edges[1], hi)}[seg]


def _logit(p):
    p = min(max(float(p), 1e-6), 1. - 1e-6)
    return math.log(p / (1. - p))


def _logit_np(x):
    x = np.clip(np.asarray(x, np.float64), 1e-6, 1. - 1e-6)
    return np.log(x / (1. - x)).astype(np.float32)


def baseline(**over) -> dict:
    """Cold-start schedule in the store domain (effective values for every curve and scalar)."""
    p = {name: np.asarray(init, np.float32) if not np.isscalar(init) else np.full(STEPS, init, np.float32)
         for name, (_, _, _, init) in SPEC.items()}
    p.update({name: float(init) for name, (_, init) in SCALAR_SPEC.items()})
    return dict(p, **over)


def _to_raw(name: str, value):
    """Store domain -> unconstrained raw parameter (numpy); scalars keep their 0-d shape."""
    if name in SCALAR_SPEC:
        kind = SCALAR_SPEC[name][0]
        if kind == 'exp':
            return np.float32(math.log(float(value)))
        if kind == 'half':
            return _logit_np(np.float64(value) / .5)
        return np.float32(value)
    kind, lo, hi, _ = SPEC[name]
    if kind in ('exp', 'log'):
        return np.log(np.asarray(value, np.float64)).astype(np.float32)
    if kind == 'loggap':
        return np.log1p(-np.asarray(value, np.float64)).astype(np.float32)
    if kind in ('sig', 'sig95'):
        return _logit_np(np.asarray(value, np.float64) / (.95 if kind == 'sig95' else 1.))
    return np.asarray(value, np.float32)


def _to_store(name: str, value: np.ndarray) -> np.ndarray:
    kind = SPEC[name][0]
    if kind == 'log':
        return np.log(value)
    if kind == 'loggap':
        return np.log1p(-value)
    return value


def _from_store(name: str, value: np.ndarray) -> np.ndarray:
    """Store domain -> effective value inside the valid range (numpy), as the Rust decoder does."""
    kind, lo, hi, _ = SPEC[name]
    if kind == 'log':
        return np.exp(np.clip(value, lo, hi)).astype(np.float32)
    if kind == 'loggap':
        return np.clip(1. - np.exp(np.clip(value, lo, hi)), .5, .999985).astype(np.float32)
    if kind == 'exp':
        return np.clip(value, math.exp(lo), math.exp(hi)).astype(np.float32)
    if kind == 'lin':
        return np.clip(value, lo, hi).astype(np.float32)
    return np.clip(value, 0., .95 if kind == 'sig95' else 1.).astype(np.float32)


def _curve_effective(name: str, raw: torch.Tensor) -> torch.Tensor:
    kind, lo, hi, _ = SPEC[name]
    if kind in ('exp', 'log'):
        return torch.exp(raw.clamp(lo, hi))
    if kind == 'loggap':
        return 1. - torch.exp(raw.clamp(lo, hi))
    if kind == 'lin':
        return raw.clamp(lo, hi)
    if kind == 'sig':
        return torch.sigmoid(raw)
    return .95 * torch.sigmoid(raw)


def _scalar_effective(name: str, raw: torch.Tensor) -> torch.Tensor:
    kind, _ = SCALAR_SPEC[name]
    if kind == 'exp':
        return torch.exp(raw.clamp(-7., 2.))
    if kind == 'half':
        return .5 * torch.sigmoid(raw)
    return raw.clamp(-1.5, 1.5)


class DUQaiaV4(nn.Module):
    """Raw parameters of one bucket; effective() gives the values the dynamics use."""

    def __init__(self, params: Mapping | None = None) -> None:
        super().__init__()
        p = baseline() if params is None else params
        for name in CURVES:
            setattr(self, name, nn.Parameter(torch.from_numpy(_to_raw(name, p[name]))))
        for name in SCALARS:
            setattr(self, name, nn.Parameter(torch.tensor(np.asarray(_to_raw(name, p[name]), np.float32).reshape(-1)[0], dtype=torch.float32)))

    def effective(self) -> dict[str, torch.Tensor]:
        e = {name: _curve_effective(name, getattr(self, name)) for name in CURVES}
        e.update({name: _scalar_effective(name, getattr(self, name)) for name in SCALARS})
        return e


@torch.no_grad()
def warm(params: Mapping, device=torch.device('cpu')) -> DUQaiaV4:
    return DUQaiaV4(params).to(device)


def params_from_model(model: DUQaiaV4) -> dict:
    """Effective values (numpy float32 curves, float scalars) in the store-domain names."""
    with torch.no_grad():
        e = model.effective()
        p = {name: e[name].detach().float().cpu().numpy().astype(np.float32).reshape(-1) for name in CURVES}
        p.update({name: float(e[name].reshape(-1)[0]) for name in SCALARS})
    return p


def effective_values(params: Mapping, device) -> dict[str, torch.Tensor]:
    return {name: torch.as_tensor(np.asarray(params[name], np.float32), device=device) for name in CURVES} | \
           {name: torch.as_tensor(np.float32(params[name]), device=device) for name in SCALARS}


# ------------------------------------------------------------------ int8 storage
def _f16_le(x: float) -> np.float16:
    a = np.float16(x)
    return np.nextafter(a, np.float16(-np.inf)) if float(a) > x else a


def _f16_ge(x: float) -> np.float16:
    a = np.float16(x)
    return np.nextafter(a, np.float16(np.inf)) if float(a) < x else a


def encode_bucket(params: Mapping) -> bytes:
    """1802 B: per curve 50 int8 samples between binary16 endpoints (exact in binary16), then the scalars."""
    out = bytearray()
    for name in CURVES:
        v = _to_store(name, np.asarray(params[name], np.float64))
        lo, hi = _f16_le(float(v.min())), _f16_ge(float(v.max()))
        scale = np.float16((np.float32(hi) - np.float32(lo)) / 255.)
        # A constant curve (scale 0) is stored as all-zero bytes and decodes to lo.
        byte = np.where(scale > 0, np.rint((v - np.float32(lo)) / np.float32(scale)), 0.) if scale > 0 else np.zeros(STEPS)
        out += np.clip(byte, 0., 255.).astype(np.uint8).tobytes() + lo.tobytes() + scale.tobytes()
    for name in SCALARS:
        out += np.float16(np.float32(params[name])).tobytes()
    assert len(out) == BUCKET_BYTES
    return bytes(out)


def decode_bucket(data: bytes) -> dict:
    """Effective values of one encoded bucket (same arithmetic as the Rust decoder)."""
    params, off = {}, 0
    for name in CURVES:
        byte = np.frombuffer(data, np.uint8, STEPS, off)
        lo = np.float32(np.frombuffer(data, np.float16, 1, off + STEPS)[0])
        scale = np.float32(np.frombuffer(data, np.float16, 1, off + STEPS + 2)[0])
        off += STEPS + 4
        params[name] = _from_store(name, lo + scale * byte.astype(np.float32))
    for name in SCALARS:
        params[name] = float(np.frombuffer(data, np.float16, 1, off)[0])
        off += 2
    kind = SCALAR_SPEC['pert_floor'][0]
    params['pert_floor'] = float(np.clip(params['pert_floor'], 0., .5))
    for name in SCALARS[6:]:
        params[name] = float(np.clip(params[name], -1.5, 1.5))
    return params


def quantize(params: Mapping) -> dict:
    return decode_bucket(encode_bucket(params))


# ------------------------------------------------------------------ channel and geometry
def channel_terms(llr: torch.Tensor, snr) -> torch.Tensor | None:
    """ell[sigma_0, sigma_1] (B, N/2, 4) of one Gray 16-QAM axis recovered from LLR pairs.
    snr is a Python float (reference; None when unusable) or a per-frame (B, 1) tensor."""
    _, n = llr.shape
    if n % 2 or snr is None:
        return None
    per_frame = torch.is_tensor(snr)
    if per_frame:
        snr = snr.to(torch.float64).reshape(-1, 1)
    else:
        if not math.isfinite(snr):
            return None
        snr = torch.full((1, 1), float(np.float32(snr)), dtype=torch.float64, device=llr.device)
    var = .5 * (torch.expm1(-_LN10_OVER_10 * snr) + 1.)
    if not per_frame and not bool((var > 0.).all() and torch.isfinite(var).all()):
        return None
    l = llr.to(torch.float64)
    y = (l[:, 1::2] + .4 / var).clamp(-30., 30.)
    z = .5 * (torch.expm1(y) + 4.).clamp_min(4.).sqrt()
    u = torch.where(l[:, 0::2] >= 0., 1., -1.) * torch.log(z + (z * z - 1.).sqrt())
    b = -.2 / var
    ell = torch.stack((3. * u + b, u - b, -3. * u + b, -u - b), -1).to(torch.float32)
    return ell if per_frame or bool(torch.isfinite(ell).all()) else None


def eliminate(H: np.ndarray):
    """Rows that each own exactly one degree-1 column: H=[P|I] up to a column permutation.
    Returns (P rows mapped to information-node indices, padded with K; information positions;
    parity column per row), or None when the N-spin path is required."""
    m, n = H.shape
    degree = H.sum(axis=0)
    parity = np.empty(m, dtype=np.int64)
    for r in range(m):
        cols = np.flatnonzero(H[r])
        single = cols[degree[cols] == 1]
        if len(single) != 1:
            return None
        parity[r] = single[0]
    info = np.setdiff1d(np.arange(n), parity)
    spin = np.full(n, -1, dtype=np.int64)
    spin[info] = np.arange(len(info))
    rows = [spin[np.flatnonzero(H[r] & (np.arange(n) != parity[r]))] for r in range(m)]
    width = max(1, max(map(len, rows), default=0))
    packed = np.full((m, width), len(info), dtype=np.int64)
    for r, row in enumerate(rows):
        packed[r, :len(row)] = row
    return packed, info, parity


def geometry(H: np.ndarray) -> dict:
    """K-spin geometry of a detected systematic code, else the N-spin fallback on the full H."""
    m, n = H.shape
    system = eliminate(H)
    if system is None:
        rows = [np.flatnonzero(H[r]) for r in range(m)]
        packed = np.full((m, max(1, max(map(len, rows), default=0))), n, dtype=np.int64)
        for r, row in enumerate(rows):
            packed[r, :len(row)] = row
        geo = dict(p_rows=packed, info=np.arange(n), par=None, k=n)
    else:
        packed, info, parity = system
        geo = dict(p_rows=packed, info=info, par=parity, k=len(info))
    geo['w'] = (geo['p_rows'] < geo['k']).sum(axis=1) + (1 if geo['par'] is not None else 0)
    geo['d'] = np.bincount(geo['p_rows'][geo['p_rows'] < geo['k']], minlength=geo['k']).astype(np.float32)
    return geo


def graph_of(geo: dict) -> dict:
    return dict(k=geo['k'], m=geo['p_rows'].shape[0], degree=geo['p_rows'].shape[1],
                rowcols=torch.as_tensor(geo['p_rows'].ravel(), dtype=torch.int64),
                d=torch.as_tensor(geo['d']))


def systematic_words(info_bits: torch.Tensor, geo: dict, H: np.ndarray) -> torch.Tensor:
    """Complete codewords of hard information decisions: c = [u | u P^T mod 2]."""
    sb, k = info_bits.shape
    dense = np.zeros((H.shape[0], k), dtype=np.int64)
    for r, row in enumerate(geo['p_rows']):
        dense[r, row[row < k]] = 1
    parity = (info_bits.reshape(sb, k).long() @ torch.as_tensor(dense.T)) % 2
    words = torch.zeros((sb, H.shape[1]), dtype=torch.bool)
    words[:, geo['info']] = info_bits.bool()
    words[:, geo['par']] = parity.bool()
    return words


# ------------------------------------------------------------------ dynamics
def _edges(sr: torch.Tensor, asch, lam_f, num, degree: int):
    """Rows with several nodes: exclusive products E_k from prefixes/suffixes, and Q_k, the X^1
    coefficient of prod_{l != k}(a_l + b_l X), from forward recurrences over the row and its reverse.
    sr (BS, M, D) check spins; asch, lam_f, num (BS, M). Returns f and G, both (BS, M, D)."""
    BS, M, _ = sr.shape
    ones = torch.ones((BS, M), dtype=sr.dtype, device=sr.device)
    pre, suf = [ones], [ones]
    for j in range(1, degree):
        pre.append(pre[j - 1] * sr[:, :, j - 1])
        suf.append(suf[j - 1] * sr[:, :, degree - j])
    e = torch.stack(pre, 2) * torch.stack(suf[::-1], 2)
    a = (asch[:, :, None] * e).clamp(-.99999, .99999)
    at = torch.atanh(a)
    f = lam_f[:, :, None] * (2. * at)
    a2 = sr * sr
    ratio = ((2. * at).abs() / a.abs().clamp_min(1e-3)).clamp(2., 16.)
    rho = torch.where(a.abs() <= 1e-3, 2. + (2. / 3.) * a * a, ratio)
    b = (1. - a2) * rho
    x2, xb = torch.cat((a2, a2.flip(2)), 1), torch.cat((b, b.flip(2)), 1)
    p0, p1 = [torch.ones((BS, 2 * M), dtype=sr.dtype, device=sr.device)], [torch.zeros((BS, 2 * M), dtype=sr.dtype, device=sr.device)]
    for j in range(1, degree):
        p0.append(p0[j - 1] * x2[:, :, j - 1])
        p1.append(p1[j - 1] * x2[:, :, j - 1] + p0[j - 1] * xb[:, :, j - 1])
    p0, p1 = torch.stack(p0, 2), torch.stack(p1, 2)
    q = p1[:, :M] * p0[:, M:].flip(2) + p0[:, :M] * p1[:, M:].flip(2)
    return f, num[:, :, None] / (1. - a * a).clamp_min(.02) * q


def schedule(e: dict, delta: torch.Tensor, z_tb: torch.Tensor, w_m: torch.Tensor, log_d: torch.Tensor) -> dict:
    """Per-trajectory modulations and per-step row/node factors.
    delta (BS, 1) is the clamped half SNR offset of every frame, z_tb (BS,) the trajectory jitter;
    w_m (M,) are full row weights minus 7 and log_d (K,) the log column degrees."""
    s = {name: e[name] for name in CURVES}
    s['r_chk'] = torch.exp(e['delta_chk'])
    s['bscale'] = torch.exp(e['beta_snr'] * delta + e['sig_traj_b'] * z_tb[:, None])
    s['lscale'] = torch.exp(e['lam_snr'] * delta)
    s['tscale'] = torch.exp(e['tap_snr'] * delta)
    s['cscale'] = torch.exp(e['ch_snr'] * delta)
    s['lam_row'] = e['lambda0'][:, None] * torch.exp(e['eta_rw'][:, None] * w_m[None, :])
    s['dscale'] = torch.exp(-e['gamma_deg'][:, None] * log_d[None, :])
    s['d_tap'] = torch.exp(-e['gamma_tap_deg'][:, None] * log_d[None, :])
    return s


def initial(frame: dict, e: dict, U0: torch.Tensor, V0: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """u = c0*L + sigma_u0*rms*low*U0, v = sigma_v0*rms*V0; the same formula for every trajectory."""
    L, rms = frame['Linfo'], frame['rms']
    conf = torch.tanh(e['kappa0'] * L.abs())
    low = e['pert_floor'] + (1. - e['pert_floor']) * (1. - conf * conf)
    return e['c0'] * L + (e['sigma_u0'] * rms) * low * U0, (e['sigma_v0'] * rms) * V0


def run_dynamics(frame: dict, graph: dict, sch: dict, init, noise=None, *, collect: int = 0, steps=None,
                 checkpoint: bool = False):
    """STEPS two-block Gauss-Seidel updates. Returns the terminal u (BS, K) and, with collect > 0,
    the last `collect` states (collect, BS, K).

    frame: L (BS, N), ell (list of four (BS, N/2) or None), info/par column indices (par None on the
    N-spin path), Linfo (BS, K), rms (BS, 1). noise: (bits (T, BS, K) bool, z_node (T, BS, K),
    z_chk (T, BS, M)) shared by the two half steps of each step; drawn with torch.rand when None."""
    L, ell, info, par = frame['L'], frame['ell'], frame['info'], frame['par']
    k, degree, m, rowcols, d = graph['k'], graph['degree'], graph['m'], graph['rowcols'], graph['d']
    BS, n = L.shape
    total = STEPS if steps is None else steps
    dtype, device = L.dtype, L.device
    has_ell = ell is not None
    if noise is None:
        bits = torch.rand((total, BS, k), dtype=dtype, device=device) < .5
        z_node = (torch.rand((3, total, BS, k), dtype=dtype, device=device) * 2. - 1.).sum(0)
        z_chk = (torch.rand((3, total, BS, m), dtype=dtype, device=device) * 2. - 1.).sum(0)
    else:
        bits, z_node, z_chk = noise
    phi_d = d.clamp_min(1.)
    ones_m = torch.ones((BS, m), dtype=dtype, device=device)
    Linfo, rms = frame['Linfo'], frame['rms']
    # Node arrays carry a scratch column K: zero for u/v and the accumulators, spin 1 for padded row slots.
    tail, one = torch.zeros((BS, 1), dtype=dtype, device=device), torch.ones((BS, 1), dtype=dtype, device=device)
    state = (torch.cat((init[0], tail), 1), torch.cat((init[1], tail), 1),
             *(torch.zeros((BS, k + 1), dtype=dtype, device=device) for _ in range(4)), ones_m)

    def half(t, u, v, s_bar, e_f, g2, chk_prev, e_m, active, zn, zc, update_em):
        g = {name: sch[name][t] for name in CURVES}
        g['r_chk'] = sch['r_chk'][t]
        beta = g['beta'] * sch['bscale']
        x = u + g['eta_nag'] * v
        s_tap = torch.cat((torch.tanh((beta * x[:, :k]).clamp(-12., 12.)), one), 1)
        s_chk = torch.cat((torch.tanh((beta * g['r_chk'] * x[:, :k]).clamp(-12., 12.)), one), 1)
        srow = s_chk.index_select(1, rowcols).view(BS, m, degree)
        E = srow[:, :, 0]
        for j in range(1, degree):
            E = E * srow[:, :, j]
        alpha = g['alpha_loggap']
        Lt = L
        if has_ell:
            h = torch.zeros((BS, n), dtype=dtype, device=device).index_copy(1, info, (g['c_ext_qam'] * chk_prev[:, :k]).clamp(-18., 18.))
            if par is not None:
                h = h.index_copy(1, par, torch.atanh((alpha * E).clamp(-.99995, .99995)).clamp(-12., 12.))
            h0, h1 = h[:, 0::2], h[:, 1::2]
            e0, e1, e2, e3 = ell
            lq0 = torch.logaddexp(e0 + h1, e1 - h1) - torch.logaddexp(e2 + h1, e3 - h1)
            lq1 = torch.logaddexp(e0 + h0, e2 - h0) - torch.logaddexp(e1 + h0, e3 - h0)
            q = g['q_qam']
            Lt = (1. - q) * L + q * torch.stack((lq0, lq1), -1).view(BS, n)
        Lt_k = Lt.index_select(1, info)
        s_ch = torch.tanh((.5 * Lt.index_select(1, par)).clamp(-14., 14.)) if par is not None else ones_m
        asch = alpha * s_ch
        P = s_ch * E
        f_m = .5 * (1. - P)
        w_cac = torch.exp((g['k_cac'] * (1. - e_m) + g['k_cac_hp'] * (e_m - P) + g['sig_chk_log'] * f_m * zc).clamp(-1.8, 1.8))
        lam_base = sch['lam_row'][t] * sch['lscale'] * w_cac
        lam_f = lam_base * (1. - g['omega'] * P) / (1. + g['tau'] * P)
        f, G = _edges(srow, asch, lam_f, (lam_base * asch) ** 2, degree)
        # Only the active half of the nodes receives forces: masked edges add zero to the rest.
        act_edge = torch.cat((active.to(dtype), tail), 1).index_select(1, rowcols).view(BS, m, degree)
        scatter = lambda values: torch.zeros((BS, k + 1), dtype=dtype, device=device).index_add_(1, rowcols, values.view(BS, -1))[:, :k]
        agg, gam = scatter(f * act_edge), scatter(G * act_edge)
        frust = scatter(f_m[:, :, None] * act_edge) / phi_d
        gtap = g['gamma_tap'] * sch['tscale'] * sch['bscale'] * g['r_chk'] * sch['d_tap'][t]
        ceff = (sch['dscale'][t] * agg - gtap * gam * s_bar[:, :k]) / (1. + g['c_pre_log'] * gam).clamp_min(1e-6).sqrt()
        csfc = ceff + g['k_sfc'] * (ceff - e_f[:, :k])
        e_f_n = g['rho_sfc'] * e_f[:, :k] + (1. - g['rho_sfc']) * ceff
        s2 = s_tap[:, :k] * s_tap[:, :k]
        kappa = torch.where(s_tap[:, :k] * csfc >= 0., g['kappa_gate'], g['kappa_opp'])
        chk = (1. - kappa * s2) * csfc
        channel = g['c_ch'] * sch['cscale'] * (1. - g['rho_ch'] * s2) * Lt_k
        transverse = g['eta_tr'] * s_tap[:, :k] * (1. - .99 * s2).sqrt()
        pert = (g['sig_base_log'] + g['sig_frust_log'] * frust + g['sig_unc_log'] * (1. - s2)) * rms * zn
        force = channel + transverse + chk - u[:, :k] + pert
        g2_n = g['rho_rms'] * g2[:, :k] + (1. - g['rho_rms']) * force * force
        v_n = g['mu'] * v[:, :k] + g['dt'] * force / (1. + g['c_rms_log'] * g2_n).clamp_min(1e-6).sqrt()
        s_bar_n = g['ema'] * s_bar[:, :k] + (1. - g['ema']) * s_chk[:, :k]
        e_m = g['rho_cac'] * e_m + (1. - g['rho_cac']) * P if update_em else e_m
        # Inactive nodes keep every state; the scratch column stays zero.
        keep = lambda new, old: torch.cat((torch.where(active, new, old[:, :k]), tail), 1)
        return (keep(u[:, :k] + v_n, u), keep(v_n, v), keep(s_bar_n, s_bar), keep(e_f_n, e_f),
                keep(g2_n, g2), keep(chk, chk_prev), e_m)

    def step_fn(t, *state):
        active = bits[t]
        out = half(t, *state, active, z_node[t], z_chk[t], False)
        out = half(t, *out, ~active, z_node[t], z_chk[t], True)
        return (*out, out[0])

    traj = []
    for t in range(total):
        if checkpoint:
            out = torch.utils.checkpoint.checkpoint(step_fn, t, *state, use_reentrant=False, preserve_rng_state=False)
        else:
            out = step_fn(t, *state)
        state, current = out[:-1], out[-1][:, :k]
        if collect and t >= total - collect:
            traj.append(current)
    return state[0][:, :k], (torch.stack(traj) if collect else None)


# ------------------------------------------------------------------ ensemble loss
def parity_of(bits: torch.Tensor, idx: torch.Tensor, n: int, k: int) -> torch.Tensor:
    """Parity bits of hard decisions: bits (..., K) long -> (..., M) long; idx (M, W) packed H=[P|I] rows."""
    padded = F.pad(bits, (0, n - k + 1))
    return padded[..., torch.where(idx < k, idx, n)].sum(-1) & 1


def pair_metric(words: torch.Tensor, ell: torch.Tensor) -> torch.Tensor:
    """Sum of the exact pair log-likelihoods of complete words (..., N); ell is (B, N/2, 4)."""
    index = 2 * words[..., 0::2] + words[..., 1::2]
    b = index.shape[0]
    return ell.unsqueeze(1).expand(b, *index.shape[1:-1], -1, -1).gather(-1, index.unsqueeze(-1)).squeeze(-1).sum(-1)


def ensemble_loss(traj: torch.Tensor, info: torch.Tensor, ell: torch.Tensor, idx: torch.Tensor, strata: torch.Tensor,
                  seg: str, k: int) -> torch.Tensor:
    """Bounded S=6 ensemble loss. traj (T, B, S, K); info (B, K); ell (B, N/2, 4); idx (M, W);
    strata (B,) the SNR stratum of every frame. loss_win: 4-stratified log-BER weighted over the
    supervised steps by the trajectory's exact-ML weight; loss_min: soft minimum over trajectories."""
    T, b, S, _ = traj.shape
    margin = traj * (1. - 2 * info)[None, :, None, :]
    ber = (.75 * torch.sigmoid(-4. * margin) + .25 * torch.sigmoid(-1.5 * margin)).mean(-1)   # (T, B, S)
    with torch.no_grad():
        bits = traj[-1] < 0.
        m_ml = pair_metric(torch.cat((bits.long(), parity_of(bits.long(), idx, ell.shape[1] * 2, k)), -1), ell)   # (B, S)
        w_ml = torch.softmax(.5 * (m_ml - m_ml.max(-1, keepdim=True).values), -1)
    ber_w = (ber * w_ml[None]).sum(-1)   # (T, B)
    counts = (strata.view(-1, 1) == torch.arange(4, device=strata.device)).to(ber_w.dtype).sum(0).clamp_min(1.)   # (4,)
    strat = torch.zeros((T, 4), dtype=ber_w.dtype, device=ber_w.device).index_add_(1, strata, ber_w) / counts
    sw = torch.linspace(.15, .60, T, device=traj.device)
    sw[-1] += 2.
    sw = sw / sw.sum()
    floor_v = .50 if seg == 'low' else .15
    loss_win = (sw * torch.log(floor_v / k + strat).mean(1)).sum()
    x = torch.log(floor_v / k + ber[-1])   # (B, S)
    loss_min = (-.25 * torch.logsumexp(-4. * x, dim=1) + .25 * math.log(6.)).mean()
    return .65 * loss_win + .35 * loss_min


# ------------------------------------------------------------------ reference decoder (CPU)
def _xorshift(x: np.ndarray) -> np.ndarray:
    x = x ^ (x << np.uint64(13))
    x = x ^ (x >> np.uint64(7))
    return x ^ (x << np.uint64(17))


def _uniform(raw: np.ndarray) -> np.ndarray:
    return (raw >> np.uint64(40)).astype(np.float32) * np.float32(1. / 8388608.) - np.float32(1.)


def trajectory_noise(frame: int, s: int, k: int, m: int, steps: int) -> tuple:
    """Random draws of one trajectory in the Rust consumption order: temperature jitter, U0 (K),
    V0 (K), then per step the block bits (K), node noise (3K) and check noise (3M)."""
    per_step = k + 3 * k + 3 * m
    x = SEED ^ ((frame * STATES + s) * SEED + 0xBF58476D1CE4E5B9) % (1 << 64)
    x = 0x94D049BB133111EB if x == 0 else x
    state = _xorshift(_xorshift(np.uint64(x)))
    raw = np.empty(1 + 2 * k + steps * per_step, dtype=np.uint64)
    for i in range(len(raw)):
        state = _xorshift(state)
        raw[i] = state
    z_tb, off = _uniform(raw[0]), 1
    U0, off = _uniform(raw[off:off + k]), off + k
    V0, off = _uniform(raw[off:off + k]), off + k
    bits, zn, zc = [], [], []
    for t in range(steps):
        bits.append(((raw[off:off + k] >> np.uint64(39)) & np.uint64(1)).astype(bool))
        off += k
        u = _uniform(raw[off:off + 3 * k]).reshape(k, 3)
        zn.append((u[:, 0] + u[:, 1]) + u[:, 2])   # (u1 + u2) + u3: the Rust association
        off += 3 * k
        u = _uniform(raw[off:off + 3 * m]).reshape(m, 3)
        zc.append((u[:, 0] + u[:, 1]) + u[:, 2])
        off += 3 * m
    return z_tb, U0, V0, np.stack(bits), np.stack(zn), np.stack(zc)


def _energy(words: torch.Tensor, geo: dict, H: np.ndarray, ell, L: torch.Tensor) -> torch.Tensor:
    """Smaller is better: -metric for systematic codes (U = 0 by re-encoding), else 200*U - metric.
    words (C, B, N) bool; ell (B, N/2, 4) or None; L (B, N)."""
    if ell is not None:
        index = 2 * words[..., 0::2].long() + words[..., 1::2]   # (C, B, N/2)
        metric = ell.unsqueeze(0).expand(words.shape[0], -1, -1, -1).gather(-1, index.unsqueeze(-1)).squeeze(-1).sum(-1)
    else:
        metric = (L.unsqueeze(0) * (1. - 2 * words.float())).sum(-1)
    if geo['par'] is not None:
        return -metric
    unsat = ((words.long() @ torch.as_tensor(H.T.astype(np.int64))) % 2).sum(-1)
    return 200. * unsat.float() - metric


def decode_reference(H: np.ndarray, llr: torch.Tensor, snr: float | None, params: Mapping, *, frames: int = 16) -> dict:
    """CPU reference: six independent trajectories with the same schedule, consensus readout over
    nine candidates. Returns the decoded words (B, N) uint8, the chosen candidate and the terminals."""
    geo = geometry(H)
    graph = graph_of(geo)
    L = llr.float()
    B, n = L.shape
    k, m = geo['k'], graph['m']
    ell = channel_terms(L, snr)
    rms = (L * L).mean(-1, keepdim=True).add(1e-6).sqrt()
    rate = (n - H.shape[0]) / n
    delta = min(max((float(np.float32(snr)) - SNR_MID[rate_index(rate)]) * .5, -2.), 2.) \
        if snr is not None and math.isfinite(snr) else 0.
    frame = dict(L=L, ell=None if ell is None else [ell[..., i].contiguous() for i in range(4)],
                 info=torch.as_tensor(geo['info']), par=None if geo['par'] is None else torch.as_tensor(geo['par']),
                 Linfo=L.index_select(1, torch.as_tensor(geo['info'])), rms=rms)
    e = effective_values(params, L.device)
    terminals = torch.empty((STATES, B, k))
    for a in range(0, B, frames):
        sl = slice(a, min(B, a + frames))
        part = dict(frame, L=frame['L'][sl], Linfo=frame['Linfo'][sl], rms=frame['rms'][sl],
                    ell=None if ell is None else [x[sl] for x in frame['ell']])
        b = part['L'].shape[0]
        for s in range(STATES):
            noise = [trajectory_noise(a + i, s, k, m, STEPS) for i in range(b)]
            sch = schedule(e, torch.full((b, 1), delta), torch.as_tensor(np.stack([x[0] for x in noise])),
                           torch.as_tensor(geo['w'] - 7, dtype=torch.float32), torch.as_tensor(np.log(geo['d'].clip(1)), dtype=torch.float32))
            init = initial(part, e, torch.as_tensor(np.stack([x[1] for x in noise])), torch.as_tensor(np.stack([x[2] for x in noise])))
            draws = tuple(torch.from_numpy(np.stack([x[j] for x in noise])).transpose(0, 1).contiguous() for j in (3, 4, 5))
            terminals[s, sl] = run_dynamics(part, graph, sch, init, draws)[0]

    def words_of(bits: torch.Tensor) -> torch.Tensor:
        """(C, B, K) hard decisions -> (C, B, N) complete words (parity re-encoded when systematic)."""
        if geo['par'] is None:
            return bits
        return systematic_words(bits.reshape(-1, k), geo, H).reshape(*bits.shape[:-1], n)

    energy6 = _energy(words_of(terminals < 0.), geo, H, ell, L)   # (S, B)
    w = torch.softmax(-.5 * (energy6 - energy6.min(0, keepdim=True).values), 0)
    consensus = torch.stack((terminals.sum(0), (w[..., None] * terminals).sum(0),
                             (w[..., None] * torch.tanh(.5 * terminals)).sum(0)))
    candidates = torch.cat((terminals, consensus))   # (9, B, K): six trajectories, then sum / wsum / tanh
    words = words_of(candidates < 0.)
    winner = _energy(words, geo, H, ell, L).argmin(0)   # first index on ties
    return dict(bits=words[winner, torch.arange(B)].to(torch.uint8), winner=winner, terminal=terminals)


def load_bucket(weights_path, n: int, k: int, mean_rw: float, snr: float | None) -> dict:
    doc = json.loads(pathlib.Path(weights_path).read_text(encoding='utf-8'))
    if tuple(doc.get(name) for name in SCHEMA_FIELDS) != SCHEMA:
        raise ValueError('unsupported parameter file')
    key = choose_config(n, k, mean_rw, snr)
    match = [c for c in doc['configs'] if (c['N'], c['K'], c['band'], c['snr_band']) == key]
    if len(match) != 1:
        raise ValueError(f'expected one schedule for {key}; found {len(match)}')
    return decode_bucket(base64.b64decode(match[0]['encoded']))


def reference_main(weights_path=WEIGHTS / 'params_v13.json') -> None:
    """Standalone CPU counterpart of the Rust executable: same input format, same output."""
    torch.set_num_threads(min(16, os.cpu_count() or 1))
    stream = sys.stdin.buffer
    fields = stream.readline().split()
    n, k, b = (int(x) for x in fields[:3])
    snr = None if len(fields) < 4 else float(np.float32(fields[3].decode()))
    m = n - k
    H = (np.stack([np.fromstring(stream.readline(), dtype=np.uint8, sep=' ') for _ in range(m)])
         if m else np.zeros((0, n), dtype=np.uint8))
    llr = np.stack([np.fromstring(stream.readline(), dtype=np.float32, sep=' ') for _ in range(b)])
    while stream.read(1 << 16):
        pass
    if H.shape != (m, n) or llr.shape != (b, n):
        raise ValueError(f'input shapes {H.shape}, {llr.shape} do not match the header')
    mean_rw = float(H.sum() / m) if m else 0.
    result = decode_reference(H, torch.from_numpy(llr), snr, load_bucket(weights_path, n, k, mean_rw, snr))
    sys.stdout.write(''.join(' '.join(map(str, row.tolist())) + '\n' for row in result['bits'].numpy()))


# ------------------------------------------------------------------ files
def document(configs: list[dict]) -> str:
    return qi.dumps_compact(dict(zip(SCHEMA_FIELDS, SCHEMA, strict=True), configs=configs)) + '\n'


def render(weights_path=WEIGHTS / 'params_v13.json') -> bytes:
    """Standalone Rust source: the kernel followed by the int8 banks of all 96 buckets."""
    doc = json.loads(pathlib.Path(weights_path).read_text(encoding='utf-8'))
    if tuple(doc.get(name) for name in SCHEMA_FIELDS) != SCHEMA:
        raise ValueError('unsupported parameter file')
    seen = set()
    table = [f'static CONFIGS: [Config; {len(KEYS)}] = [']
    for config in doc['configs']:
        key = (config['N'], config['K'], config['band'], config['snr_band'])
        if key not in KEYS or key in seen or config['R'] != key[1] / key[0]:
            raise ValueError(f'unexpected, duplicate or inconsistent schedule: {key}')
        seen.add(key)
        encoded = config['encoded']
        if len(base64.b64decode(encoded)) != BUCKET_BYTES:
            raise ValueError(f'bucket {key} has the wrong size')
        table.append(f'    Config {{ n: {key[0]}, k: {key[1]}, band: "{key[2]}", seg: {SEGS.index(key[3])}, '
                     f'encoded: "{"\\\n".join(_wrap(encoded, 128))}" }},')
    if seen != set(KEYS):
        raise ValueError(f'missing schedules: {sorted(set(KEYS) - seen)}')
    table.append('];')
    source = (ROOT / 'src' / 'qaia_v4_decoder.rs').read_text(encoding='utf-8').rstrip()
    return (f'// Generated by src/qaia_v4.py; edit src/qaia_v4_decoder.rs instead.\n\n{source}\n\n'
            + '\n'.join(table) + '\n').encode('utf-8')


def _wrap(text: str, width: int) -> list[str]:
    return [text[i:i + width] for i in range(0, len(text), width)]


if __name__ == '__main__':
    if sys.argv[1:2] == ['--main']:
        reference_main(sys.argv[2] if len(sys.argv) > 2 else WEIGHTS / 'params_v13.json')
    elif sys.argv[1:2] == ['--render']:
        source = render()
        if len(source) >= 524_288:
            raise ValueError(f'generated source exceeds the submission limit: {len(source)} bytes')
        target = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / 'submission/main_v13.rs'
        target.write_bytes(source)
        print(f'{target}: {len(source)} bytes; {len(KEYS)} buckets')
    else:
        raise SystemExit('usage: qaia_v4.py --main [params.json] | --render [main_v13.rs]')
