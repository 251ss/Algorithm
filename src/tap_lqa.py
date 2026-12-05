"""Task 21 v12: node-state DU-TAP-LQA.

Per-node state is (u, v, s_bar). A check acts on node i through 2*atanh of the
exclusive spin product; its Secant-TAP coefficient is the X^1 coefficient of a
prefix/suffix polynomial product. Systematic codes drop the parity nodes (G
elimination) and re-encode them at readout.

The node update carries four optional terms from the v10 lineage: a check-force
gate (kappa_gate / kappa_opp), a row decoupling factor (omega / tau), a static
channel reliability gate (theta_q) and a transverse field with a channel gate
(eta_tr / rho_ch). All start at zero, i.e. no effect; the trained values only
scale per-step, per-row or per-node factors, never add state.

The CPU reference evaluates every transcendental function with pure-arithmetic
kernels that src/tap_lqa_decoder.rs mirrors operation by operation, so terminal
states are bit-identical. CUDA training uses the native functions and equivalent
associations (cumprod, logaddexp) because it only supplies gradients.
"""
from __future__ import annotations

import base64
import json
import math
import os
import pathlib
import sys
import textwrap
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import qaia_infer as qi
import qaia_models as qm

ROOT = pathlib.Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / 'weights'
STEPS, STATES = 50, 6
HISTORY = 20   # offline trace window: the last HISTORY node states a panel may dump for diagnostics
LENGTHS, RATES, BANDS, BAND_LIMITS = qi.LENGTHS, qi.RATES, qi.BANDS, qi.BAND_LIMITS
BASE_CONFIG_KEYS, CONFIG_KEYS = qi.BASE_CONFIG_KEYS, qi.CONFIG_KEYS
SCHEMA_FIELDS = qi.SCHEMA_FIELDS
SCHEMA = (14, 'DUTaplqaV2', STEPS, STATES, 'float16')
STEP_FIELDS = ('beta', 'eta_nag', 'mu', 'dt', 'c_ch', 'alpha', 'lambda0', 'eta_rw',
               'gamma_deg', 'gamma_tap', 'c_pre', 'ema', 'zeta', 'q_qam',
               'kappa_gate', 'kappa_opp', 'omega', 'tau', 'eta_tr', 'rho_ch',
               'delta_chk', 'gamma_tap_deg', 'k_sfc', 'rho_sfc', 'c_rms', 'rho_rms', 'c_ext_qam')
SCALARS = ('c0', 'sigma_u0', 'sigma_v0', 'kappa0', 'pert_floor', 'beta_snr', 'lam_snr',
           'k_blocks', 'ensemble_mode', 'theta_q', 'sfc_spread')
STEP_WORDS = STEPS * len(STEP_FIELDS)
WORDS = STEP_WORDS + len(SCALARS)
# (temperature, TAP) bracket of the six lanes: beta * (1 + spread * o), gamma_tap * (1 - spread * o).
LANE_OFFSET = np.array((0., -.10, .10, -.15, .15, 0.), dtype=np.float32)
_LN10_OVER_10 = 0.23025850929940458

# ------------------------------------------------------------------ exact arithmetic
_F32, _F64 = torch.float32, torch.float64
# Cody-Waite constants; Taylor coefficients 1/k!.
_EXP = {_F32: (1.4426950408889634, 0.693359375, -2.12194440e-4, 23, 127, [1. / math.factorial(k) for k in range(1, 9)]),
        _F64: (1.4426950408889634074, 6.93147180369123816490e-01, 1.90821492927058770002e-10, 52, 1023,
               [1. / math.factorial(k) for k in range(1, 17)])}
_LOG = {_F32: (0.693145751953125, 1.428606765330187e-06, 23, 127, [1. / k for k in range(1, 10, 2)]),
        _F64: (6.93147180369123816490e-01, 1.90821492927058770002e-10, 52, 1023,
               [1. / k for k in range(1, 26, 2)])}
_ATANH = [1. / k for k in range(1, 14, 2)]
_CONST: dict = {}


def _c(value: float, like: torch.Tensor) -> torch.Tensor:
    """0-d constant of the tensor's dtype, rounded once like a Rust literal."""
    key = (float(value), like.dtype, like.device)
    if key not in _CONST:
        dtype = np.float32 if like.dtype == _F32 else np.float64
        _CONST[key] = torch.tensor(np.array(value, dtype=dtype), dtype=like.dtype, device=like.device)
    return _CONST[key]


def _exp_parts(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """exp(r) - 1 for the Cody-Waite remainder and the exact power 2^n."""
    inv, hi, lo, _, _, coef = _EXP[x.dtype]
    n = (x * _c(inv, x) + _c(.5, x)).floor()
    r = (x - n * _c(hi, x)) - n * _c(lo, x)
    p = _c(coef[-1], x)
    for c in reversed(coef[:-1]):
        p = _c(c, x) + r * p
    if x.dtype == _F32:
        scale = ((n.to(torch.int32) + 127) << 23).view(_F32)
    else:
        scale = ((n.to(torch.int64) + 1023) << 52).view(_F64)
    return r * p, scale


def expm1(x: torch.Tensor) -> torch.Tensor:
    """exp(x) - 1 for |x| < 80."""
    e, scale = _exp_parts(x)
    return e * scale + (scale - _c(1., x))


def exp(x: torch.Tensor) -> torch.Tensor:
    """exp(x) for |x| < 80: (exp(r) - 1 + 1) * 2^n keeps small results accurate."""
    e, scale = _exp_parts(x)
    return (e + _c(1., x)) * scale


def log(x: torch.Tensor) -> torch.Tensor:
    """Natural logarithm of a positive normal float."""
    hi, lo, mant, bias, coef = _LOG[x.dtype]
    x = x.contiguous()
    bits = x.view(torch.int64 if x.dtype == _F64 else torch.int32)
    e = ((bits >> mant) & (2 * bias + 1)) - bias
    m = ((bits & ((1 << mant) - 1)) | (bias << mant)).view(x.dtype)
    big = m > _c(2. ** .5, x)
    m = torch.where(big, m * _c(.5, x), m)
    e = torch.where(big, e + 1, e).to(x.dtype)
    t = (m - _c(1., x)) / (m + _c(1., x))
    t2 = t * t
    p = _c(coef[-1], x)
    for c in reversed(coef[:-1]):
        p = _c(c, x) + t2 * p
    return e * _c(hi, x) + (_c(2., x) * t * p + e * _c(lo, x))


def atanh(a: torch.Tensor) -> torch.Tensor:
    """atanh for |a| < 1: odd series below 1/4, 0.5*log((1+a)/(1-a)) above."""
    a2 = a * a
    p = _c(_ATANH[-1], a)
    for c in reversed(_ATANH[:-1]):
        p = _c(c, a) + a2 * p
    large = _c(.5, a) * log((_c(1., a) + a) / (_c(1., a) - a))
    return torch.where(a.abs() <= _c(.25, a), a * p, large)


def tanh(x: torch.Tensor) -> torch.Tensor:
    e = expm1(_c(-2., x) * x.abs())
    return torch.copysign(e / (e + _c(2., x)), x)


def lse(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """log(exp(a) + exp(b))."""
    m = torch.maximum(a, b)
    d = (torch.minimum(a, b) - m).clamp(-80., 0.)
    return m + log(expm1(d) + _c(2., a))


EXACT = dict(exp=exp, tanh=tanh, atanh=atanh, lse=lse)
NATIVE = dict(exp=torch.exp, tanh=torch.tanh, atanh=torch.atanh, lse=torch.logaddexp)


def tree_sum(x: torch.Tensor) -> torch.Tensor:
    """Sum over the last axis by repeated halving, zero-padded to a power of two.

    Each level is one exact elementwise add, so tap_lqa_decoder.rs reproduces the
    same association (and therefore the same rounding) with a recursive fold."""
    n = x.shape[-1]
    if n > 1:
        x = torch.cat((x, x.new_zeros(*x.shape[:-1], (1 << (n - 1).bit_length()) - n)), -1)
        while x.shape[-1] > 1:
            half = x.shape[-1] // 2
            x = x[..., :half] + x[..., half:]
    return x[..., 0]


def channel_terms(llr: torch.Tensor, snr) -> torch.Tensor | None:
    """ell[sigma_0, sigma_1] (B, N/2, 4) of one Gray 16-QAM axis, recovered from LLR pairs.

    Levels are +-3/sqrt(10), +-1/sqrt(10); the pair LLRs give cosh(x) up to a
    known factor, and the pair log-likelihood is u*(2*s0 + s0*s1) + b*s1.
    `snr` is a float for the reference (None when unusable) or a per-frame
    (B, 1) tensor for training (no host synchronization).
    """
    _, n = llr.shape
    if n % 2 or snr is None:
        return None
    per_frame = torch.is_tensor(snr)
    if per_frame:
        snr = snr.to(_F64).reshape(-1, 1)
    else:
        if not math.isfinite(snr):
            return None
        snr = torch.full((1, 1), float(np.float32(snr)), dtype=_F64, device=llr.device)
    var = _c(.5, snr) * (expm1(_c(-_LN10_OVER_10, snr) * snr) + _c(1., snr))
    if not per_frame and not bool((var > 0.).all() and torch.isfinite(var).all()):
        return None
    l = llr.to(_F64)
    y = (l[:, 1::2] + _c(.4, snr) / var).clamp(-30., 30.)
    z = _c(.5, snr) * (expm1(y) + _c(4., snr)).clamp_min(_c(4., snr)).sqrt()
    u = torch.where(l[:, 0::2] >= 0., 1., -1.) * log(z + (z * z - _c(1., snr)).sqrt())
    b = _c(-.2, snr) / var
    ell = torch.stack((3. * u + b, u - b, -3. * u + b, -u - b), -1).to(_F32)
    return ell if per_frame or torch.isfinite(ell).all() else None


# ------------------------------------------------------------------ geometry and plans
def eliminate(H: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Rows that each own exactly one degree-1 column: H=[P|I] up to a column permutation.

    Returns (P rows mapped to information-node indices and padded with K,
    information positions, parity column per row); None when a row has no such
    column and the N-spin path is required.
    """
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


def build_plan(p_rows: np.ndarray, k: int, k_blocks: int, lane: int = 0, *, fast: bool = True) -> dict:
    """Column coloring of the P graph: blocks in visit order, active edges in (row, slot) order.

    fast separates rows with a single active node (Rust BlockRow::Single) and
    adds the per-node edge ranks of the sequential reference accumulation.
    k_blocks=0 is one block, i.e. synchronous Jacobi.
    """
    m, degree = p_rows.shape
    colors = qm.column_colors(p_rows, k, k_blocks, lane_id=lane)
    slot = np.append(colors, -1)[p_rows]
    order = (qm.shuffle_indices(k_blocks, qm.color_seed(lane) ^ 0x94D049BB133111EB) + [k_blocks]
             if lane and k_blocks else list(range(k_blocks + 1)))
    blocks = []
    for b in order:
        nodes = np.flatnonzero(colors == b)
        active = slot == b
        count = active.sum(axis=1)
        multi = np.flatnonzero(count >= (2 if fast else 1))
        single = np.flatnonzero(count == 1) if fast else np.zeros(0, dtype=np.int64)
        midx = np.flatnonzero(active[multi].ravel())
        own = active[single].argmax(axis=1)
        keys = np.r_[(multi[:, None] * degree + np.arange(degree)).ravel()[midx], single * degree + own]
        source = np.argsort(keys, kind='stable')
        block = dict(nodes=nodes, mrow=multi, mcol=p_rows[multi], midx=midx, srow=single,
                     sown=p_rows[single, own], edge_src=np.r_[np.arange(len(midx)), len(midx) + np.arange(len(single))][source],
                     edge_dst=np.r_[p_rows[multi].ravel()[midx], p_rows[single, own]][source])
        edge_dst = block['edge_dst']
        rank = np.full((max(1, len(nodes)), max(1, np.bincount(edge_dst, minlength=k).max(initial=1))), len(edge_dst))
        nth = np.zeros(max(1, len(nodes)), dtype=np.int64)
        for e, a in enumerate(np.searchsorted(nodes, edge_dst)):
            rank[a, nth[a]] = e
            nth[a] += 1
        block['rank'] = rank
        if fast:
            others = np.full((len(single), max(1, degree - 1)), k, dtype=np.int64)
            for a, (r, p) in enumerate(zip(single, own)):
                others[a, :p] = p_rows[r, :p]
                others[a, p:degree - 1] = p_rows[r, p + 1:]
            block['sother'] = others
        blocks.append(block)
    return dict(k=k, m=m, degree=degree, blocks=blocks, refresh=k_blocks > 0, p_rows=p_rows)


BANK_KEYS = ('nodes', 'nodes_g', 'mrow4', 'mcol', 'src2', 'dest2')


def bank_block(plan: dict, block: dict) -> dict[str, np.ndarray]:
    """Device-side arrays of one block (unpadded): the scratch node K receives every padded entry.

    nodes_g are the reaction accumulator positions (nodes + K + 1); mrow4 holds four
    row segments [asch, lam, num, den] for the same rows; src2/dest2 interleave the
    (force, reaction) pair of each edge in (row, slot) order."""
    k, rows = plan['k'], plan['m'] + 1
    # edge_src ranks the active edges; midx maps a rank to its (row, slot) position.
    dest, src = block['edge_dst'], block['midx'][block['edge_src']]
    return dict(nodes=block['nodes'], nodes_g=block['nodes'] + k + 1,
                mrow4=np.stack([block['mrow'] + q * rows for q in range(4)]),
                mcol=block['mcol'].ravel(), src2=np.stack((2 * src, 2 * src + 1), -1).ravel(),
                dest2=np.stack((dest, dest + k + 1), -1).ravel())


def pack_bank(plans: list[dict]) -> tuple[np.ndarray, list[dict[str, slice]]]:
    """Concatenate the padded block arrays of plans with different block sizes into one int64 array per plan.

    Row segments of mrow4 are padded one by one (dummy row M) so that every segment
    keeps its own offset; the other arrays are padded at the end."""
    count = len(plans[0]['blocks'])
    banked = [[bank_block(p, b) for b in p['blocks']] for p in plans]
    k, m = plans[0]['k'], plans[0]['m']
    pads = dict(nodes=k, nodes_g=k, mcol=k, src2=0, dest2=k)
    cuts, chunks, offset = [], [[] for _ in plans], 0
    for j in range(count):
        cuts.append({})
        for key in BANK_KEYS:
            values = [b[j][key] for b in banked]
            if key == 'mrow4':
                width = max(len(v) for v in values)
                rows = max(v.shape[1] for v in values)
                for i, v in enumerate(values):
                    chunks[i].append(np.pad(v, ((0, 0), (0, rows - v.shape[1])), constant_values=m).ravel())
                cuts[-1][key] = (slice(offset, offset + 4 * rows), rows)
                offset += 4 * rows
                continue
            width = max(len(v) for v in values)
            for i, v in enumerate(values):
                chunks[i].append(np.pad(v, (0, width - len(v)), constant_values=pads[key]))
            cuts[-1][key] = slice(offset, offset + width)
            offset += width
    return np.stack([np.concatenate(c) for c in chunks]), cuts


# ------------------------------------------------------------------ parameters
SOFTPLUS = ('beta', 'dt', 'c_ch', 'lambda0', 'c_pre', 'c_rms', 'c_ext_qam')
SIGMOID = ('mu', 'alpha', 'ema', 'q_qam', 'rho_sfc', 'rho_rms')
# Check-force gate, row decoupling, transverse field and channel gate start at 0 (no effect).
GATED = {'kappa_gate': (0., .95), 'kappa_opp': (0., .95), 'tau': (0., .95), 'rho_ch': (0., .99),
         'delta_chk': (-.8, 1.2), 'gamma_tap_deg': (-8., 8.), 'k_sfc': (-1.5, 2.5)}
SCALAR_NAMES = ('c0', 'sigma_u0', 'sigma_v0', 'kappa0', 'pert_floor', 'beta_snr', 'lam_snr', 'theta_q')
SCALAR_SOFTPLUS = ('c0', 'sigma_u0', 'sigma_v0', 'kappa0')


def _logit(p):
    p = min(max(float(p), 1e-6), 1. - 1e-6)
    return math.log(p / (1. - p))


def baseline(k_blocks: int = 0, **over) -> dict[str, Any]:
    """Hand-set schedule in LLR units: u settles near c_ch*L plus the check sum."""
    t = np.arange(STEPS, dtype=np.float32)
    full = lambda v: np.full(STEPS, v, dtype=np.float32)
    p = dict(beta=np.linspace(.12, .6, STEPS).astype(np.float32), eta_nag=full(.3), mu=full(.8), dt=full(.35),
             c_ch=full(1.), alpha=full(.95), lambda0=full(.5), eta_rw=full(0.), gamma_deg=full(.3),
             gamma_tap=full(.5), c_pre=full(.02), ema=full(.7), zeta=full(0.),
             q_qam=(1. / (1. + np.exp(-.25 * (t - 30.)))).astype(np.float32),
             kappa_gate=full(0.), kappa_opp=full(0.), omega=full(0.), tau=full(0.), eta_tr=full(0.), rho_ch=full(0.),
             delta_chk=full(0.), gamma_tap_deg=full(0.), k_sfc=full(0.), rho_sfc=full(.7),
             c_rms=full(.005), rho_rms=full(.8), c_ext_qam=full(.5),
             c0=.15, sigma_u0=.25, sigma_v0=.05, kappa0=.3, pert_floor=0., beta_snr=0., lam_snr=0., theta_q=0.,
             k_blocks=float(k_blocks), ensemble_mode=0., sfc_spread=0.)
    return dict(p, **over)


def _to_raw(name: str, value: torch.Tensor) -> torch.Tensor:
    if name in SOFTPLUS or name in SCALAR_SOFTPLUS:
        value = value.clamp_min(1e-6)
        return value + torch.log(-torch.expm1(-value))
    if name in SIGMOID or name == 'zeta':
        return torch.logit((value if name in SIGMOID else value / .85).clamp(1e-6, 1. - 1e-6))
    return value


class DUTaplqa(nn.Module):
    """Layer parameters of one bucket; effective() gives the inference values."""

    def __init__(self, params: Mapping[str, Any] | None = None) -> None:
        super().__init__()
        p = baseline() if params is None else params
        self.k_blocks = int(p['k_blocks'])
        self.ensemble_mode = int(p['ensemble_mode'])
        self.sfc_spread = float(p['sfc_spread'])
        for name in (*STEP_FIELDS, *SCALAR_SOFTPLUS):
            value = torch.as_tensor(np.asarray(p[name], dtype=np.float32))
            setattr(self, name + '_raw', nn.Parameter(_to_raw(name, value)))
        for name in ('pert_floor', 'beta_snr', 'lam_snr', 'theta_q'):
            setattr(self, name, nn.Parameter(torch.tensor(float(p[name]))))

    def effective(self) -> dict[str, torch.Tensor]:
        g = getattr
        e = {name: F.softplus(g(self, name + '_raw')) for name in (*SOFTPLUS, *SCALAR_SOFTPLUS)}
        e.update({name: torch.sigmoid(g(self, name + '_raw')) for name in SIGMOID})
        e['zeta'] = .85 * torch.sigmoid(self.zeta_raw)
        e['eta_nag'] = self.eta_nag_raw.clamp(0., 1.)
        e['eta_rw'] = self.eta_rw_raw
        e['gamma_deg'] = self.gamma_deg_raw
        e['gamma_tap'] = self.gamma_tap_raw.clamp(-8., 8.)
        e.update({name: g(self, name + '_raw').clamp(lo, hi) for name, (lo, hi) in GATED.items()})
        e['omega'] = self.omega_raw
        e['eta_tr'] = self.eta_tr_raw
        e['pert_floor'] = self.pert_floor.clamp(0., .5)
        e['theta_q'] = self.theta_q.clamp(0., 1.)
        e['sfc_spread'] = self.sfc_spread
        e['beta_snr'] = self.beta_snr
        e['lam_snr'] = self.lam_snr
        return e


@torch.no_grad()
def warm(params: Mapping[str, Any], device: torch.device | str = 'cpu') -> DUTaplqa:
    model = DUTaplqa(params)
    return model.to(device)


def params_from_model(model: DUTaplqa) -> dict[str, Any]:
    with torch.no_grad():
        e = model.effective()
        p = {name: e[name].detach().cpu().numpy().astype(np.float32).reshape(-1) for name in STEP_FIELDS}
        p.update({name: e[name].detach().cpu().numpy().astype(np.float32).reshape(()) for name in SCALAR_NAMES})
        p.update(k_blocks=np.float32(model.k_blocks), ensemble_mode=np.float32(model.ensemble_mode),
                 sfc_spread=np.float32(model.sfc_spread))
    validate_params(p)
    return p


def validate_params(params: Mapping[str, Any]) -> None:
    for name in STEP_FIELDS:
        arr = np.asarray(params[name], dtype=np.float32)
        if arr.shape != (STEPS,) or not np.isfinite(arr).all():
            raise ValueError(f'{name} must be {STEPS} finite float32 values')
    for name in ('mu', 'alpha', 'ema', 'rho_sfc', 'rho_rms'):
        arr = np.asarray(params[name], dtype=np.float32)
        if np.any((arr <= 0.) | (arr >= 1.)):
            raise ValueError(f'{name} must be in (0, 1)')
    arr = np.asarray(params['q_qam'], dtype=np.float32)
    if np.any((arr < 0.) | (arr >= 1.)):
        raise ValueError('q_qam must be in [0, 1)')
    for name, low, high in (('beta', 0., math.inf), ('dt', 0., math.inf), ('c_ch', 0., math.inf),
                            ('lambda0', 0., math.inf), ('c_pre', 0., math.inf), ('zeta', 0., .85),
                            ('eta_nag', 0., 1.), ('gamma_tap', -8., 8.)):
        arr = np.asarray(params[name], dtype=np.float32)
        if np.any((arr < low) | (arr > high)):
            raise ValueError(f'{name} must be in [{low}, {high}]')
    for name, (low, high) in GATED.items():
        arr = np.asarray(params[name], dtype=np.float32)
        if np.any((arr < low) | (arr > high)):
            raise ValueError(f'{name} must be in [{low}, {high}]')
    if not 0. <= float(params['theta_q']) <= 1.:
        raise ValueError('theta_q must be in [0, 1]')
    if not 0. <= float(params['sfc_spread']) <= 4.:
        raise ValueError('sfc_spread must be in [0, 4]')
    for name in ('c_rms', 'c_ext_qam'):
        if np.any(np.asarray(params[name], dtype=np.float32) <= 0.):
            raise ValueError(f'{name} must be positive')
    for name in SCALAR_NAMES:
        value, = np.asarray(params[name], dtype=np.float32).reshape(-1)
        if not math.isfinite(value):
            raise ValueError(f'non-finite scalar {name}')
    for name in SCALAR_SOFTPLUS:
        if float(params[name]) < 0.:
            raise ValueError(f'{name} must be nonnegative')
    if not 0. <= float(params['pert_floor']) <= .5:
        raise ValueError('pert_floor must be in [0, 0.5]')
    if float(params['k_blocks']) not in (0., 4., 5., 6., 7., 8.) or float(params['ensemble_mode']) not in (0., 1., 2., 3., 4.):
        raise ValueError('invalid block count or lane binding')


def _fp16_bounds(lo: float, hi: float) -> tuple[np.float32, np.float32]:
    """Nearest binary16 values inside [lo, hi]: rounding a value clamped at a bound can land
    just outside it (f32 0.95 -> f16 0.9502), which would fail validation."""
    a, b = np.float16(lo), np.float16(hi)
    # Compare in float64: NumPy would otherwise cast the bound to float16 first.
    if float(a) < lo:
        a = np.nextafter(a, np.float16(np.inf))
    if float(b) > hi:
        b = np.nextafter(b, np.float16(-np.inf))
    return np.float32(a), np.float32(b)


# Step fields with a clamp in effective(); their binary16 range is re-imposed after rounding.
CLAMPED = {**GATED, 'gamma_tap': (-8., 8.), 'eta_nag': (0., 1.), 'zeta': (0., .85)}
FP16_BOUNDS = {name: _fp16_bounds(lo, hi) for name, (lo, hi) in CLAMPED.items()}


def quantize_params(values: Mapping[str, Any]) -> dict[str, Any]:
    """Round every stored value to binary16, the precision the Rust kernel reads (scalars as floats)."""
    params = dict(values)
    validate_params(params)
    for name in STEP_FIELDS:
        params[name] = np.asarray(params[name], dtype=np.float32).astype(np.float16).astype(np.float32)
    for name, (lo, hi) in FP16_BOUNDS.items():
        params[name] = np.clip(params[name], lo, hi)
    for name in SCALAR_NAMES:
        params[name] = float(np.asarray(params[name], dtype=np.float32).astype(np.float16))
    for name in ('k_blocks', 'ensemble_mode', 'sfc_spread'):
        params[name] = float(params[name])
    validate_params(params)
    return params


def raw_words(params: Mapping[str, Any]) -> np.ndarray:
    """Field-major float32 words of the Rust bank: step fields, then scalars."""
    values = np.concatenate([np.ravel(np.asarray(params[name], np.float32)) for name in (*STEP_FIELDS, *SCALARS)])
    if values.size != WORDS:
        raise ValueError(f'expected {WORDS} values, found {values.size}')
    return values


# ------------------------------------------------------------------ dynamics
def plan_tensors(plan: dict, device: torch.device) -> dict:
    """Reference (unpadded) index tensors of a plan."""
    out = dict(k=plan['k'], m=plan['m'], m1=plan['m'] + 1, degree=plan['degree'], refresh=plan['refresh'],
               blocks=[])
    out['rowcols'] = torch.as_tensor(plan['p_rows'].ravel(), dtype=torch.int64, device=device)
    for b in plan['blocks']:
        out['blocks'].append({key: torch.as_tensor(np.ravel(b[key]), dtype=torch.int64, device=device)
                              for key in ('nodes', 'mrow', 'mcol', 'midx', 'srow', 'sother', 'sown', 'edge_src', 'rank')
                              if key in b})
    return out


def frame_tensors(L: torch.Tensor, ell, info: np.ndarray, parity: np.ndarray | None, rms: torch.Tensor) -> dict:
    """Per-frame channel constants: raw LLR, pair terms, information/parity positions."""
    device, dtype = L.device, L.dtype
    frame = dict(L=L, ell=None if ell is None else [ell[..., i].contiguous() for i in range(4)],
                 info=torch.as_tensor(info, dtype=torch.int64, device=device), rms=rms,
                 Linfo=L.index_select(1, torch.as_tensor(info, dtype=torch.int64, device=device)))
    if parity is not None:
        frame['par'] = torch.as_tensor(parity, dtype=torch.int64, device=device)
    return frame


def initial(frame: dict, p: Mapping[str, torch.Tensor], lane: int, noise, ops: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """Lane 0 starts at u=c0*L, v=0; lanes 1..5 add the ladder-scaled low-confidence perturbation."""
    L, rms = frame['Linfo'], frame['rms']
    u = p['c0'] * L
    if lane == 0:
        return u, torch.zeros_like(u)
    conf = ops['tanh'](p['kappa0'] * L.abs())
    low = p['pert_floor'] + (1. - p['pert_floor']) * (1. - conf * conf)
    eps, eta = noise
    ladder = _c(qm.LADDER[lane - 1], L)
    return u + (p['sigma_u0'] * rms) * low * (eps * ladder), (p['sigma_v0'] * rms) * (eta * ladder)


_LADDER: dict = {}


def initial_mixed(frame: dict, p: Mapping[str, torch.Tensor], lanes: torch.Tensor, noise, ops: dict):
    """Training initial states: every frame draws one of the six lane roles.

    Lane 0 is deterministic; lanes 1..5 add the ladder-scaled low-confidence
    perturbation, so one batch covers the S=6 distribution the decoder runs."""
    L, rms = frame['Linfo'], frame['rms']
    eps, eta = noise
    key = (lanes.device, lanes.dtype)
    if key not in _LADDER:
        _LADDER[key] = torch.as_tensor(qm.LADDER, device=lanes.device)
    ladder = torch.where(lanes == 0, 0., _LADDER[key][(lanes - 1).clamp_min(0)]).unsqueeze(1)
    conf = ops['tanh'](p['kappa0'] * L.abs())
    low = p['pert_floor'] + (1. - p['pert_floor']) * (1. - conf * conf)
    return (p['c0'] * L + (p['sigma_u0'] * rms) * low * (eps * ladder),
            (p['sigma_v0'] * rms) * (eta * ladder))


def lane_bracket(lanes, spread: float, device) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-lane (B, 1) multipliers 1+spread*o (temperature) and 1-spread*o (TAP)."""
    lanes = np.asarray(lanes).reshape(-1)
    temp = torch.as_tensor(np.float32(1.) + np.float32(spread) * LANE_OFFSET[lanes], dtype=_F32, device=device)[:, None]
    tap = torch.as_tensor(np.float32(1.) - np.float32(spread) * LANE_OFFSET[lanes], dtype=_F32, device=device)[:, None]
    return temp, tap


def schedule(p: Mapping[str, torch.Tensor], delta, temp, tap, w_m, log_d, ops: dict, sfc=None) -> dict:
    """Step values plus the frame modulation exp(beta_snr*delta)*temp and exp(lam_snr*delta).

    w_m (row weights minus 7, dummy row last) and log_d (log column degrees, scratch
    node last) may be numpy arrays or per-topology tensors selected on the device."""
    m1, k1 = (w_m.shape[-1], log_d.shape[-1])
    sch = {name: p[name] for name in STEP_FIELDS}
    device = p['beta'].device

    def resident(x):
        # Tensors already on the device are used as they are (no host copy inside a CUDA graph).
        if torch.is_tensor(x) and x.device == device and x.dtype == _F32:
            return x
        return torch.as_tensor(np.asarray(x) if not torch.is_tensor(x) else x.cpu(), dtype=_F32, device=device)

    delta = resident(delta).reshape(-1, 1)
    sch['bscale'] = ops['exp'](p['beta_snr'] * delta) * temp
    sch['lscale'] = ops['exp'](p['lam_snr'] * delta)
    sch['tscale'] = tap
    sch['sscale'] = (torch.ones_like(tap) if sfc is None else resident(sfc).reshape(-1, 1))
    sch['theta_q'], sch['kappa0'] = p['theta_q'], p['kappa0']
    rw = resident(w_m).reshape(-1, m1)
    ld = resident(log_d).reshape(-1, k1)
    sch['lam_row'] = p['lambda0'].reshape(STEPS, 1) * ops['exp'](p['eta_rw'].reshape(STEPS, 1) * rw)
    sch['dscale'] = ops['exp'](-(p['gamma_deg'].reshape(STEPS, 1) * ld))
    sch['d_tap'] = ops['exp'](-(p['gamma_tap_deg'].reshape(STEPS, 1) * ld))
    sch['r_chk'] = ops['exp'](p['delta_chk'].clamp(-.8, 1.2))
    return sch


def run_dynamics(frame: dict, plan: dict, sch: dict, init, *, exact: bool = False, collect: int = 0, steps: int | None = None,
                 checkpoint: bool = False):
    """STEPS node updates. Every block reads the current spins, updates its nodes once
    and refreshes their spins. Returns the terminal u (B, K) and, with collect>0,
    the last `collect` states (collect, B, K)."""
    L, info, par = frame['L'], frame['info'], frame.get('par')
    B, n = L.shape
    k, degree, m1 = plan['k'], plan['degree'], plan['m1']
    ops = EXACT if exact else NATIVE
    dtype, device = L.dtype, L.device
    ones = torch.ones((B, 1), dtype=dtype, device=device)
    tail = torch.zeros((B, 1), dtype=dtype, device=device)
    u, v = (torch.cat((x, tail), 1) for x in init)
    s_bar, e_f, g2, ch_prev = (torch.zeros_like(u) for _ in range(4))
    ch_prev[:, :k] = sch['c_ch'][0] * frame['Linfo']
    ones_m1 = torch.ones((B, m1), dtype=dtype, device=device)
    has_ell = frame['ell'] is not None
    # A single-lane reference carries one frame modulation; expand it over the batch.
    bscale, lscale, tscale = (sch[name].expand(B, -1) for name in ('bscale', 'lscale', 'tscale'))
    sscale = sch['sscale'].expand(B, -1)
    # Static channel reliability gate of the check force: 1 - theta_q * tanh(kappa0 * |L|); scratch column 1.
    reliab = torch.cat((1. - sch['theta_q'] * ops['tanh'](sch['kappa0'] * frame['Linfo'].abs()), ones), 1)
    traj = []

    def step_fn(t, u, v, s_bar, e_f, g2, ch_prev):
        g = {name: sch[name][t] for name in STEP_FIELDS}
        g['r_chk'] = sch['r_chk'][t]
        beta = g['beta'] * bscale
        ksfc = g['k_sfc'] * sscale
        # u, v carry a scratch column K; the scratch spins stay 1 for padded row slots.
        x = u[:, :k] + g['eta_nag'] * v[:, :k]
        s_tap = torch.cat((ops['tanh']((beta * x).clamp(-12., 12.)), ones), 1)
        s_chk = torch.cat((ops['tanh']((beta * g['r_chk'] * x).clamp(-12., 12.)), ones), 1)
        srow = s_chk.index_select(1, plan['rowcols']).view(B, m1 - 1, degree)
        # Sequential row product in the Rust order (cumprod has no capturable backward).
        E = srow[:, :, 0]
        for j in range(1, degree):
            E = E * srow[:, :, j]
        alpha = g['alpha']
        q = g['q_qam']
        # The 16-QAM cavity field uses the channel term actually applied in the previous step.
        h_i = (g['c_ext_qam'] * (u[:, :k] - ch_prev[:, :k])).clamp(-18., 18.)
        h = torch.zeros((B, n), dtype=dtype, device=device).index_copy(1, info, h_i)
        if par is None:
            s_ch = ones_m1
        else:
            h = h.index_copy(1, par, ops['atanh']((alpha * E).clamp(-.999, .999)).clamp(-9., 9.))
        if has_ell and (not exact or q != 0.):
            h0, h1 = h[:, 0::2], h[:, 1::2]
            e_pp, e_pm, e_mp, e_mm = frame['ell']
            lq0 = ops['lse'](e_pp + h1, e_pm - h1) - ops['lse'](e_mp + h1, e_mm - h1)
            lq1 = ops['lse'](e_pp + h0, e_mp - h0) - ops['lse'](e_pm + h0, e_mm - h0)
            Lt = (1. - q) * L + q * torch.stack((lq0, lq1), -1).view(B, n)
        else:
            Lt = L
        Lt_k = torch.cat((Lt.index_select(1, info), tail), 1)
        if par is not None:
            s_ch = torch.cat((ops['tanh']((.5 * Lt.index_select(1, par)).clamp(-12., 12.)), ones), 1)
        asch = alpha * s_ch
        row_p = s_ch * torch.cat((E, ones), 1)
        den_row = (1. - g['zeta'] * row_p).clamp_min(.10)
        lam = sch['lam_row'][t] * lscale
        # Check forces use lam decoupled by the full row product; the TAP coefficient keeps lam.
        lam_f = lam * ((1. - g['omega'] * row_p) / (1. + g['tau'] * row_p))
        rowq = torch.cat((asch, lam_f, (lam * lam) * (asch * asch), den_row), 1).view(B, 4, m1)
        gtap = g['gamma_tap'] * tscale
        for blk in plan['blocks']:
            nodes = blk['nodes']
            nb = nodes.numel()
            # Colored blocks: R rows (padded to the bank's row capacity, dummy row M) and degree slots.
            R = blk['mcol'].numel() // degree
            if not nb:
                continue
            if R:
                sr = s_chk.index_select(1, blk['mcol']).view(B, R, degree)
                rows = rowq.index_select(2, blk['mrow']) if exact else rowq.reshape(B, 4 * m1).index_select(1, blk['mrow4']).view(B, 4, R)
                f, G = _edges(sr, *rows.unbind(1), degree, ops, exact)
            if exact:
                parts = [torch.stack((f, G), -1).view(B, R * degree, 2).index_select(1, blk['midx'])] if R else []
                S = blk['srow'].numel()
                if S:
                    fs, Gs = _single_exact(s_chk, blk, rowq.index_select(2, blk['srow']), degree, ops)
                    parts.append(torch.stack((fs, Gs), -1))
                # Multi edges first, then singles; edge_src restores the (row, slot) order of Rust.
                merged = (torch.cat(parts, 1).index_select(1, blk['edge_src']) if parts
                          else torch.zeros((B, 0, 2), dtype=dtype, device=device))
                ranked = torch.cat((merged, torch.zeros((B, 1, 2), dtype=dtype, device=device)), 1)
                ranked = ranked.index_select(1, blk['rank']).view(B, nb, -1, 2)
                acc = torch.zeros((B, nb, 2), dtype=dtype, device=device)
                for r in range(ranked.shape[2]):
                    acc = acc + ranked[:, :, r]
                agg, gam = acc[..., 0], acc[..., 1]
            else:
                sel = torch.stack((f, G), -1).reshape(B, 2 * R * degree).index_select(1, blk['src2'])
                acc = torch.zeros((B, 2 * (k + 1)), dtype=dtype, device=device).index_add_(1, blk['dest2'], sel)
                agg, gam = acc.index_select(1, nodes), acc.index_select(1, blk['nodes_g'])
            ds = sch['dscale'][t].index_select(0, nodes)
            d_tap = sch['d_tap'][t].index_select(0, nodes)
            u_n, v_n, sb_n = (x.index_select(1, nodes) for x in (u, v, s_bar))
            ef_n, g2_n = e_f.index_select(1, nodes), g2.index_select(1, nodes)
            # Real nodes have Gamma >= 0, so the bound only protects the padded scratch
            # column of the training bank (whose accumulator collects every padded edge).
            reaction = (gtap * d_tap) * gam
            ceff = (ds * agg - reaction * sb_n) / (1. + g['c_pre'] * gam).clamp_min(1e-6).sqrt()
            # CIM-SFC high-pass feedback of the synaptic field.
            csfc = ceff + ksfc * (ceff - ef_n)
            e_f = e_f.index_copy(1, nodes, g['rho_sfc'] * ef_n + (1. - g['rho_sfc']) * ceff)
            # Gate the check force when it reinforces a saturated spin; gate the channel by saturation.
            st_n = s_tap.index_select(1, nodes)
            s2 = st_n * st_n
            gain = (1. - torch.where(st_n * csfc >= 0., g['kappa_gate'], g['kappa_opp']) * s2) * reliab.index_select(1, nodes)
            channel = g['c_ch'] * (1. - g['rho_ch'] * s2) * Lt_k.index_select(1, nodes)
            transverse = g['eta_tr'] * (st_n * (1. - .99 * s2).sqrt())
            force = channel + transverse + gain * csfc - u_n
            # LQA-RMSProp per-node second-moment preconditioning.
            g2 = g2.index_copy(1, nodes, g['rho_rms'] * g2_n + (1. - g['rho_rms']) * force * force)
            f_tilde = force / (1. + g['c_rms'] * g2.index_select(1, nodes)).clamp_min(1e-6).sqrt()
            ch_prev = ch_prev.index_copy(1, nodes, channel)
            v_n = g['mu'] * v_n + g['dt'] * f_tilde
            u_n = u_n + v_n
            u, v = u.index_copy(1, nodes, u_n), v.index_copy(1, nodes, v_n)
            s_bar = s_bar.index_copy(1, nodes, g['ema'] * sb_n + (1. - g['ema']) * st_n)
            if plan['refresh']:
                ref = ops['tanh']((beta * g['r_chk'] * (u.index_select(1, nodes) + g['eta_nag'] * v.index_select(1, nodes))).clamp(-12., 12.))
                s_chk = s_chk.index_copy(1, nodes, ref)
                ref = ops['tanh']((beta * (u.index_select(1, nodes) + g['eta_nag'] * v.index_select(1, nodes))).clamp(-12., 12.))
                s_tap = s_tap.index_copy(1, nodes, ref)
        return u, v, s_bar, e_f, g2, ch_prev, u[:, :k]

    state = (u, v, s_bar, e_f, g2, ch_prev)
    for t in range(STEPS if steps is None else steps):
        if checkpoint:
            # Recompute the step during backward: memory no longer scales with the trajectory length.
            out = torch.utils.checkpoint.checkpoint(step_fn, t, *state, use_reentrant=False, preserve_rng_state=False)
        else:
            out = step_fn(t, *state)
        state, current = out[:6], out[6]
        if collect and t >= (STEPS if steps is None else steps) - collect:
            traj.append(current)
    return state[0][:, :k], (torch.stack(traj) if collect else None)


def _edges(sr: torch.Tensor, asch, lam, num, den_r, degree: int, ops: dict, exact: bool):
    """Rows with several active nodes: exclusive products E_k from left-to-right prefixes and
    right-to-left suffixes; Q_k is the X^1 coefficient of prod_{l!=k}(a_l + b_l X), obtained by
    the forward recurrences p0'=p0*a, p1'=p1*a+p0*b over the row and over its reverse."""
    B, R, _ = sr.shape
    ones = torch.ones((B, R, 1), dtype=sr.dtype, device=sr.device)
    # Left-to-right prefixes and right-to-left suffixes as separate multiplies:
    # the same association as the Rust kernel, and no cumprod (its backward is
    # not capturable in a CUDA graph).
    pre, suf = [ones[:, :, 0]], [ones[:, :, 0]]
    for j in range(1, degree):
        pre.append(pre[j - 1] * sr[:, :, j - 1])
        suf.append(suf[j - 1] * sr[:, :, degree - j])
    e = torch.stack(pre, 2) * torch.stack(suf[::-1], 2)
    a = (asch[:, :, None] * e).clamp(-.9999, .9999)
    at = ops['atanh'](a)
    f = lam[:, :, None] * (2. * at)
    a2 = sr * sr
    if exact:
        rho = torch.where(a.abs() <= 1e-3, 2. + (2. / 3.) * (a * a), ((2. * at) / a).abs().clamp(2., 12.))
    else:
        # Same value up to O(a^2) below 1e-3, without a NaN in the unselected branch.
        rho = ((2. * at).abs() / a.abs().clamp_min(1e-3)).clamp(2., 12.)
    b = (1. - a2) * rho
    x2, xb = torch.cat((a2, a2.flip(2)), 1), torch.cat((b, b.flip(2)), 1)
    p0, p1 = [torch.ones((B, 2 * R), dtype=sr.dtype, device=sr.device)], [torch.zeros((B, 2 * R), dtype=sr.dtype, device=sr.device)]
    for j in range(1, degree):
        p0.append(p0[j - 1] * x2[:, :, j - 1])
        p1.append(p1[j - 1] * x2[:, :, j - 1] + p0[j - 1] * xb[:, :, j - 1])
    p0, p1 = torch.stack(p0, 2), torch.stack(p1, 2)
    # Entry k of the reversed half is the suffix that starts at D-1-k.
    q = p1[:, :R] * p0[:, R:].flip(2) + p0[:, :R] * p1[:, R:].flip(2)
    return f, (num[:, :, None] / ((1. - a * a).clamp_min(.05) * den_r[:, :, None])) * q


def _single_exact(s: torch.Tensor, blk: dict, rows, degree: int, ops: dict):
    """Rows whose block has one active node: sequential exclusive product and Q_own in register order.
    a_{m,j} = alpha*s_ch*E_{m\\j} keeps the own spin, so E_{m\\j} = s_own * prod_{l != own, j} s_l."""
    asch, lam, num, den = rows.unbind(1)
    B, S = asch.shape
    if degree == 1:
        excl, q = torch.ones_like(asch), torch.zeros_like(asch)
    else:
        so = s.index_select(1, blk['sother']).view(B, S, degree - 1)
        pre, suf = [torch.ones_like(so[:, :, 0])], [torch.ones_like(so[:, :, 0])]
        for j in range(1, degree - 1):
            pre.append(pre[j - 1] * so[:, :, j - 1])
            suf.append(suf[j - 1] * so[:, :, degree - 1 - j])
        suf = suf[::-1]
        e = torch.stack(pre, 2) * torch.stack(suf, 2)
        excl = pre[-1] * so[:, :, -1]
        asch_own = asch * s.index_select(1, blk['sown'])
        a = (asch_own[:, :, None] * e).clamp(-.9999, .9999)
        at = ops['atanh'](a)
        rho = torch.where(a.abs() <= _c(1e-3, a), _c(2., a) + _c(2. / 3., a) * (a * a),
                          ((_c(2., a) * at) / a).abs().clamp(2., 12.))
        b = (_c(1., a) - so * so) * rho
        e2 = e * e
        q = torch.zeros_like(asch)
        for j in range(degree - 1):
            q = q + b[:, :, j] * e2[:, :, j]
    a = (asch * excl).clamp(-.9999, .9999)
    at = ops['atanh'](a)
    f = lam * (_c(2., a) * at)
    g = (num / ((_c(1., a) - a * a).clamp_min(.05) * den)) * q
    return f, g


# ------------------------------------------------------------------ readout
def ml_metric(bits: torch.Tensor, ell, L: torch.Tensor) -> torch.Tensor:
    """Sum of the pair log-likelihoods of a complete word (B, N); the raw channel sum without 16-QAM terms."""
    if ell is None:
        return tree_sum((1. - 2. * bits.to(L.dtype)) * L)
    index = (2 * bits[:, 0::2] + bits[:, 1::2]).long().unsqueeze(-1)
    return tree_sum(torch.gather(ell, 2, index).squeeze(-1))


def select_winner(metric: torch.Tensor, unsat: torch.Tensor | None) -> torch.Tensor:
    """One whole trajectory per frame: largest metric (smallest 200*U - metric), lowest lane on ties."""
    energy = -metric if unsat is None else 200. * unsat - metric
    return torch.argmin(energy, dim=1)


# ------------------------------------------------------------------ reference decoder
def geometry(H: np.ndarray) -> dict:
    """K-spin geometry for a detected systematic code; otherwise the N-spin fallback on the full H."""
    m, n = H.shape
    system = eliminate(H)
    if system is None:
        rows = [np.flatnonzero(H[r]) for r in range(m)]
        packed = np.full((m, max(1, max(map(len, rows), default=0))), n, dtype=np.int64)
        for r, row in enumerate(rows):
            packed[r, :len(row)] = row
        return dict(p_rows=packed, info=np.arange(n), par=None, k=n, w=np.array([len(r) for r in rows], dtype=np.int64))
    p_rows, info, parity = system
    return dict(p_rows=p_rows, info=info, par=parity, k=len(info), w=(p_rows < len(info)).sum(axis=1) + 1)


def graph_scales(H: np.ndarray, geo: dict, snr: float | None) -> tuple[float, np.ndarray, np.ndarray]:
    """Clamped delta-SNR offset, full row weights minus 7, and log column degrees (f32 of the f64 log)."""
    n = H.shape[1]
    finite = snr is not None and math.isfinite(snr)
    delta = float(np.clip((np.float32(snr) - np.float32(qm.snr_reference((n - H.shape[0]) / n))) * np.float32(.5), -2., 2.)) if finite else 0.
    w7 = np.r_[(geo['w'] - 7).astype(np.float32), np.float32(0.)]
    col = np.bincount(geo['p_rows'][geo['p_rows'] < geo['k']], minlength=geo['k'])
    log_d = np.r_[np.asarray([log(torch.tensor(float(max(int(d), 1)), dtype=_F64)).item() for d in col], dtype=np.float32),
                  np.float32(0.)]
    return delta, w7, log_d


def systematic_words(info_bits: torch.Tensor, geo: dict, H: np.ndarray) -> torch.Tensor:
    """Complete codewords of hard information decisions: c = [u | u P^T mod 2]."""
    sb, k = info_bits.shape
    dense = np.zeros((H.shape[0], k), dtype=np.int64)
    for r, row in enumerate(geo['p_rows']):
        dense[r, row[row < k]] = 1
    parity = (info_bits.reshape(sb, k).long() @ torch.as_tensor(dense.T)) % 2
    words = torch.zeros((sb, H.shape[1]), dtype=torch.bool)
    words[:, geo['info']] = info_bits
    words[:, geo['par']] = parity.bool()
    return words


def decode_reference(H: np.ndarray, llr: torch.Tensor, snr: float | None, bank: list[Mapping[str, Any]],
                     spread: float = 1., *, frames: int = 16) -> dict:
    """CPU reference: six independent trajectories initialized once, each run for STEPS updates.

    A systematic code re-encodes every trajectory (U=0) and picks the largest pair
    log-likelihood; otherwise the full-H syndrome and 200*U - metric decide.
    """
    geo = geometry(H)
    B, n = llr.shape
    k = geo['k']
    ell = channel_terms(llr, snr)
    rms = (tree_sum(llr * llr) / n + 1e-6).sqrt()[:, None]
    noise = qm.xorshift64_noise(B, STATES, k)
    delta, w7, log_d = graph_scales(H, geo, snr)
    terminals = torch.empty((STATES, B, k))
    for lane, values in enumerate(bank):
        p = {name: torch.as_tensor(np.asarray(values[name], np.float32))
             for name in (*STEP_FIELDS, *SCALARS)}
        plan = plan_tensors(build_plan(geo['p_rows'], k, int(values['k_blocks']), lane), llr.device)
        sfc = torch.as_tensor(np.float32(1.) + np.float32(values['sfc_spread']) * LANE_OFFSET[lane], device=llr.device).reshape(1, 1)
        sch = schedule(p, delta, *lane_bracket([lane], spread, llr.device), w7, log_d, EXACT, sfc=sfc)
        for a in range(0, B, frames):
            part = slice(a, min(B, a + frames))
            frame = frame_tensors(llr[part], None if ell is None else ell[part], geo['info'], geo['par'], rms[part])
            init = initial(frame, p, lane, None if lane == 0 else (noise[0][part, lane - 1], noise[1][part, lane - 1]), EXACT)
            terminals[lane, part] = run_dynamics(frame, plan, sch, init, exact=True)[0]
    info_bits = terminals < 0.
    if geo['par'] is None:
        words = info_bits
        channel = ml_metric(words.reshape(STATES * B, n), None if ell is None else ell.repeat(STATES, 1, 1), llr.repeat(STATES, 1))
        unsat = ((words.long() @ torch.as_tensor(H.T.astype(np.int64))) % 2).sum(-1)
        winner = select_winner(channel.view(STATES, B).T, unsat.T.to(channel.dtype))
    else:
        words = systematic_words(info_bits.reshape(STATES * B, k), geo, H)
        channel = ml_metric(words, None if ell is None else ell.repeat(STATES, 1, 1), llr.repeat(STATES, 1))
        winner = select_winner(channel.view(STATES, B).T, None)
        words = words.view(STATES, B, n)
    return dict(bits=words[winner, torch.arange(B)].to(torch.uint8), winner=winner, terminal=terminals)


def reference_main(weights_path) -> None:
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
    high, low = load_config(weights_path, n, k, mean_rw, snr)
    result = decode_reference(H, torch.from_numpy(llr), snr, paired_bank(high, low))
    sys.stdout.write(''.join(' '.join(map(str, row.tolist())) + '\n' for row in result['bits'].numpy()))


# ------------------------------------------------------------------ files
def paired_bank(primary: Mapping[str, Any], paired: Mapping[str, Any] | None) -> list[Mapping[str, Any]]:
    """One independent schedule per lane; the last `ensemble_mode` lanes use the paired band."""
    count = int(primary['ensemble_mode']) if paired is not None else 0
    return [paired if lane >= STATES - count else primary for lane in range(STATES)]


def load_config(path, N: int, K: int, mean_rw: float, snr: float | None) -> tuple[dict, dict | None]:
    """Quantized schedule of the bucket chosen by geometry and SNR, plus its paired low schedule."""
    doc = json.loads(pathlib.Path(path).read_text(encoding='utf-8'))
    if tuple(doc.get(name) for name in SCHEMA_FIELDS) != SCHEMA:
        raise ValueError('unsupported parameter file')

    def find(key):
        match = [c for c in doc['configs'] if (c['N'], c['K'], c['band'], c['snr_band']) == key]
        if len(match) != 1:
            raise ValueError(f'expected one schedule for {key}; found {len(match)}')
        return quantize_params(match[0]['params'])

    key = qi.choose_config(N, K, mean_rw, snr)
    params = find(key)
    paired = find((*key[:3], 'high' if key[3] == 'low' else 'low')) if params['ensemble_mode'] else None
    return params, paired


def document(configs: list[dict]) -> str:
    return qi.dumps_compact(dict(zip(SCHEMA_FIELDS, SCHEMA, strict=True), configs=configs)) + '\n'


def render(weights_path=WEIGHTS / 'params_v12.json') -> bytes:
    """Standalone Rust source: the kernel followed by the binary16 banks of all buckets."""
    doc = json.loads(pathlib.Path(weights_path).read_text(encoding='utf-8'))
    if tuple(doc.get(name) for name in SCHEMA_FIELDS) != SCHEMA:
        raise ValueError('unsupported parameter file')
    table = [f'const STEP_WORDS: usize = {STEP_WORDS};',
             f'const WORDS: usize = {WORDS};',
             f'const LENGTHS: [usize; {len(LENGTHS)}] = [{", ".join(map(str, LENGTHS))}];',
             f'const RATES: [f64; {len(RATES)}] = [{", ".join(map(repr, RATES))}];',
             f'static CONFIGS: [Config; {len(CONFIG_KEYS)}] = [']
    seen = set()
    for config in doc['configs']:
        key = (config['N'], config['K'], config['band'], config['snr_band'])
        if key not in CONFIG_KEYS or key in seen or config['R'] != key[1] / key[0]:
            raise ValueError(f'unexpected, duplicate or inconsistent schedule: {key}')
        seen.add(key)
        params = quantize_params(config['params'])
        if params['ensemble_mode'] not in (0., 1., 2., 3., 4.):
            raise ValueError('invalid lane binding')
        encoded = base64.b64encode(raw_words(params).astype('<f2').tobytes()).decode('ascii')
        table.append(f'    Config {{ n: {key[0]}, k: {key[1]}, band: "{key[2]}", high: {str(key[3] == "high").lower()}, '
                     f'encoded: "{"\\\n".join(textwrap.wrap(encoded, 128))}" }},')
    if seen != set(CONFIG_KEYS):
        raise ValueError(f'missing schedules: {sorted(set(CONFIG_KEYS) - seen)}')
    table.append('];')
    source = (ROOT / 'src' / 'tap_lqa_decoder.rs').read_text(encoding='utf-8').rstrip()
    return (f'// Generated by src/tap_lqa.py; edit src/tap_lqa_decoder.rs instead.\n\n{source}\n\n'
            + '\n'.join(table) + '\n').encode('utf-8')


if __name__ == '__main__':
    if sys.argv[1:2] == ['--main']:
        reference_main(sys.argv[2] if len(sys.argv) > 2 else WEIGHTS / 'params_v12.json')
    elif sys.argv[1:2] == ['--render']:
        source = render()
        if len(source) >= 524_288:
            raise ValueError(f'generated source exceeds the submission limit: {len(source)} bytes')
        target = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / 'submission/main_v12.rs'
        target.write_bytes(source)
        print(f'{target}: {len(source)} bytes; {len(CONFIG_KEYS)} buckets')
    else:
        raise SystemExit('usage: tap_lqa.py --main [params.json] | --render [main_v12.rs]')
