"""Synthetic-only Task 25 diagnosis and QAIA architecture probes."""
from __future__ import annotations

import argparse
import copy
import ctypes as ct
import json
import math
import pathlib
import sys
import tempfile
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as checkpoint_fn

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'
WEIGHTS = ROOT / 'weights'
sys.path.insert(0, str(SRC))

import qaia_v4 as v4
import qaia_infer as qi
import synth_data as sd
import task21 as t21
import task23 as t23
from task10 import LowFour, topology

SEED_A = 20261202
SEED_B = 20261203
SEED_TRAIN = 20261204
BATCH_EVAL = 500
STATES = 6


def diagnostic_specs() -> list[dict]:
    points = []
    for n, rw, snrs in ((648, 9, (6.5, 7.2, 8.0)),
                        (1296, 9, (5.8, 6.5, 7.2, 8.0)),
                        (3888, 9, (6.5, 7.2, 8.0))):
        points.extend({'N': n, 'R': 0.5, 'rw': rw, 'snr': snr} for snr in snrs)
    points.extend(({'N': 1296, 'R': 0.5, 'rw': 6, 'snr': 5.8},
                   {'N': 1296, 'R': 0.5, 'rw': 7, 'snr': 6.5}))
    for rw in (5, 7, 9):
        points.extend({'N': 1296, 'R': 2.0 / 3.0, 'rw': rw, 'snr': snr} for snr in (9.0, 9.8, 11.0))
    points.extend({'N': 1296, 'R': 0.75, 'rw': 7, 'snr': snr} for snr in (10.5, 11.3, 12.5))
    return points


def core_specs() -> list[dict]:
    return [
        {'N': 1296, 'R': 0.5, 'rw': 9, 'snr': 6.5},
        {'N': 1296, 'R': 0.5, 'rw': 9, 'snr': 7.2},
        {'N': 1296, 'R': 0.5, 'rw': 9, 'snr': 8.0},
        {'N': 648, 'R': 0.5, 'rw': 9, 'snr': 6.5},
        {'N': 648, 'R': 0.5, 'rw': 9, 'snr': 7.2},
        {'N': 648, 'R': 0.5, 'rw': 9, 'snr': 8.0},
        {'N': 1296, 'R': 0.5, 'rw': 8, 'snr': 6.82},
    ]


def eq8_score(errors: int, frames: int, information_bits: int) -> float:
    ber = errors / float(frames * information_bits)
    return -10.0 * math.log10(max(ber, 1e-10))


def ml_pair_energy(words: np.ndarray, ell: np.ndarray) -> np.ndarray:
    """Exact negative pair log-likelihood; bit-pair index is 2*b0+b1."""
    words = np.asarray(words, dtype=np.uint8)
    ell = np.asarray(ell)
    pair_index = 2 * words[..., 0::2] + words[..., 1::2]
    if words.ndim == 2:
        table = ell
    elif words.ndim == 3 and ell.shape[0] == words.shape[0]:
        table = np.broadcast_to(ell[:, None, ...], words.shape[:-1] + ell.shape[1:])
    elif words.ndim == 3 and ell.shape[0] == words.shape[1]:
        table = np.broadcast_to(ell[None, ...], (words.shape[0],) + ell.shape)
    else:
        raise ValueError(f'incompatible word and likelihood shapes: {words.shape}, {ell.shape}')
    selected = np.take_along_axis(table, pair_index[..., None], axis=-1)[..., 0]
    return -selected.sum(axis=-1)


def full_words(info: np.ndarray, case) -> np.ndarray:
    idx, _, _, _, _, _, _ = case
    k = info.shape[-1]
    padded = np.pad(info.astype(np.uint8), [(0, 0)] * (info.ndim - 1) + [(0, 1)])
    cols = np.where(idx < k, idx, k)
    parity = (np.take(padded, cols, axis=-1).sum(axis=-1) & 1).astype(np.uint8)
    return np.concatenate((info.astype(np.uint8), parity), axis=-1)


def make_case(point: dict, seed: int, builder: LowFour, frames: int = BATCH_EVAL) -> dict:
    n, rate, rw = point['N'], point['R'], point['rw']
    k = round(n * rate)
    geom = (n, k, f'rw{rw}')
    graph_seed, word_seed = np.random.SeedSequence([seed, n, round(rate * 1_000_000), rw,
                                                   round(point['snr'] * 100)]).spawn(2)
    idx, row_w, deg, cycles = topology(geom, np.random.default_rng(graph_seed), builder, False)
    rng = np.random.default_rng(word_seed)
    info = rng.integers(0, 2, size=(frames, k), dtype=np.uint8)
    case_data = (idx, row_w, deg, cycles, float(point['snr']), None, info)
    truth = full_words(info, case_data)
    llr = sd.modulate_awgn_llr_16qam(truth, point['snr'], rng).astype(np.float32)
    return {'point': dict(point), 'data': (idx, row_w, deg, cycles, float(point['snr']), llr, info), 'truth': truth}


def prediction_metrics(pred: np.ndarray, case: dict, ell: np.ndarray) -> dict:
    data, truth = case['data'], case['data'][6]
    errors_by_frame = np.count_nonzero(pred != truth, axis=1)
    errors = int(errors_by_frame.sum())
    e_dec = ml_pair_energy(full_words(pred, data), ell)
    e_true = ml_pair_energy(case['truth'], ell)
    wrong = errors_by_frame > 0
    suboptimal = wrong & (e_dec > e_true)
    ml_noise = wrong & ~suboptimal
    noise_errors = int(errors_by_frame[ml_noise].sum())
    k = truth.shape[1]
    return {
        'errors': errors,
        'score': eq8_score(errors, truth.shape[0], k),
        'frames': int(truth.shape[0]),
        'information_bits': int(truth.size),
        'suboptimal_frames': int(suboptimal.sum()),
        'ml_noise_frames': int(ml_noise.sum()),
        'suboptimal_share_of_error_frames': float(suboptimal.sum() / max(1, wrong.sum())),
        'ml_noise_errors': noise_errors,
        'ml_upper_score': eq8_score(noise_errors, truth.shape[0], k),
    }


class V13TracePanel:
    """Temporary instrumented copy of the existing Rust panel; never writes repo sources."""
    def __init__(self, directory: pathlib.Path, synchronous: bool = False):
        import subprocess
        source = (SRC / 'qaia_v4_decoder.rs').read_text(encoding='utf-8')
        if synchronous:
            begin = '            // Block bits, then the node and check noise both half steps share.\n'
            end_marker = '            self.half_update(code, step, has_ell, true);\n'
            start = source.index(begin)
            end = source.index(end_marker, start) + len(end_marker)
            sync_step = (
                '            // Full-vector Jacobi step: all fields use the same pre-update state.\n'
                '            for i in 0..k {\n'
                '                self.active[i] = array::from_fn(|l| if l < lanes { 1.0 } else { 0.0 });\n'
                '            }\n'
                '            for z in &mut self.z_node {\n'
                '                *z = array::from_fn(|l| if l < lanes { irwin(&mut st[l]) } else { 0.0 });\n'
                '            }\n'
                '            for z in &mut self.z_chk {\n'
                '                *z = array::from_fn(|l| if l < lanes { irwin(&mut st[l]) } else { 0.0 });\n'
                '            }\n'
                '            let beta = lscaled(step.beta, self.bscale);\n'
                '            let beta_chk = lscaled(step.r_chk, beta);\n'
                '            self.refresh(k, step.eta_nag, beta, beta_chk, false);\n'
                '            self.half_update(code, step, has_ell, true);\n'
            )
            source = source[:start] + sync_step + source[end:]
        signature = '    out: *mut u32,\n) {\n    use std::slice::{from_raw_parts, from_raw_parts_mut};'
        changed = ('    out: *mut u32,\n    track: *mut u8,\n    decoded: *mut u8,\n    terminal: *mut f32,\n) {\n'
                   '    use std::slice::{from_raw_parts, from_raw_parts_mut};')
        if source.count(signature) != 1:
            raise RuntimeError('could not locate v13 panel signature for temporary trace export')
        source = source.replace(signature, changed, 1)
        source = source.replace('use std::sync::atomic::{AtomicU32, Ordering};',
                                'use std::sync::atomic::{AtomicU32, AtomicU8, Ordering};', 1)
        needle = '    let totals: Vec<AtomicU32> = (0..=STATES).map(|_| AtomicU32::new(0)).collect();'
        source = source.replace(needle, needle + '\n    let selected: Vec<AtomicU8> = (0..b * k).map(|_| AtomicU8::new(0)).collect();', 1)
        needle = '            work.word_of(code, lane, term, best, &mut word);\n            let mut e = 0;'
        changed = ('            work.word_of(code, lane, term, best, &mut word);\n'
                   '            for i in 0..k {\n'
                   '                selected[(tile * WIDTH + lane) * k + i].store(u8::from(word[code.col_of_spin[i]]), Ordering::Relaxed);\n'
                   '            }\n            let mut e = 0;')
        if source.count(needle) != 1:
            raise RuntimeError('could not locate v13 selected-word readout for temporary trace export')
        source = source.replace(needle, changed, 1)
        needle = '    });\n    for (dst, src) in out.iter_mut().zip(&totals) {'
        changed = ('    });\n'
                   '    let track = unsafe { from_raw_parts_mut(track, b * STATES * k) };\n'
                   '    let terminal = unsafe { from_raw_parts_mut(terminal, b * STATES * k) };\n'
                   '    for frame in 0..b {\n'
                   '        let tile = frame / WIDTH;\n        let lane = frame % WIDTH;\n'
                   '        for s in 0..STATES {\n            for i in 0..k {\n'
                   '                let value = terminals[(tile * STATES + s) * k + i][lane];\n'
                   '                track[(frame * STATES + s) * k + i] = u8::from(value < 0.0);\n'
                   '                terminal[(frame * STATES + s) * k + i] = value;\n'
                   '            }\n        }\n    }\n'
                   '    let decoded = unsafe { from_raw_parts_mut(decoded, b * k) };\n'
                   '    for (dst, src) in decoded.iter_mut().zip(&selected) { *dst = src.load(Ordering::Relaxed); }\n'
                   '    for (dst, src) in out.iter_mut().zip(&totals) {')
        if source.count(needle) != 1:
            raise RuntimeError('could not locate v13 panel return for temporary trace export')
        source = source.replace(needle, changed, 1)
        path = directory / 'v13_trace.rs'
        path.write_text(source.rstrip() + '\nstatic CONFIGS:[Config;0]=[];\n', encoding='utf-8')
        dll = directory / 'v13_trace.dll'
        subprocess.run(['rustc', '--edition=2024', '--crate-type=cdylib', '-O', '-Dwarnings', '-A', 'dead_code',
                        '-A', 'linker_messages', str(path), '-o', str(dll)], check=True)
        self.lib = ct.CDLL(str(dll))
        self.run = self.lib.qaia_v4_panel
        self.run.argtypes = [ct.c_size_t] * 4 + [ct.c_float, ct.c_void_p, ct.c_size_t] + [ct.c_void_p] * 7
        self.run.restype = None

    def evaluate(self, case: dict, encoded: bytes) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        import task24
        n, k, b, stride, snr, packed, llr, truth = task24.V4Panel.pack(case['data'])
        enc = np.frombuffer(encoded, dtype=np.uint8)
        out = np.zeros(STATES + 1, dtype=np.uint32)
        tracks = np.zeros((b, STATES, k), dtype=np.uint8)
        decoded = np.zeros((b, k), dtype=np.uint8)
        terminal = np.zeros((b, STATES, k), dtype=np.float32)
        ptr = lambda a: a.ctypes.data_as(ct.c_void_p)
        self.run(n, k, b, stride, snr, ptr(enc), len(enc), ptr(packed), ptr(llr), ptr(truth), ptr(out),
                 ptr(tracks), ptr(decoded), ptr(terminal))
        return out, tracks.transpose(1, 0, 2).copy(), decoded, terminal.transpose(1, 0, 2).copy()


class TapTracePanel:
    """Temporary v12 panel with selected information bits added to its offline bridge."""
    def __init__(self, directory: pathlib.Path):
        import subprocess
        import tap_lqa as tl
        source = (SRC / 'tap_lqa_decoder.rs').read_text(encoding='utf-8')
        signature = '    winners: *mut u8,\n    trace: *mut f32,\n) {'
        changed = '    winners: *mut u8,\n    trace: *mut f32,\n    decoded: *mut u8,\n) {'
        if source.count(signature) != 1:
            raise RuntimeError('could not locate v12 panel signature for temporary trace export')
        source = source.replace(signature, changed, 1)
        source = source.replace('    let wins = Wins(winners);', '    let wins = Wins(winners);\n    let outputs = Wins(decoded);', 1)
        source = source.replace('                    let winners = wins.ptr();',
                                '                    let winners = wins.ptr();\n                    let decoded = outputs.ptr();', 1)
        needle = ('                            work.word_of(code, l, best, &mut word);\n'
                  '                            // SAFETY: the caller owns b bytes and threads write disjoint frames.')
        changed = ('                            work.word_of(code, l, best, &mut word);\n'
                   '                            if !decoded.is_null() {\n                                unsafe {\n'
                   '                                    for i in 0..k {\n'
                   '                                        *decoded.add((c * words_per_chunk + tile * WIDTH + l) * k + i) = u8::from(word[i]);\n'
                   '                                    }\n                                }\n                            }\n'
                   '                            // SAFETY: the caller owns b bytes and threads write disjoint frames.')
        if source.count(needle) != 1:
            raise RuntimeError('could not locate v12 selected-word readout for temporary trace export')
        source = source.replace(needle, changed, 1)
        consts = (f'\nconst STEP_WORDS:usize={tl.STEP_WORDS};const WORDS:usize={tl.WORDS};'
                  'const LENGTHS:[usize;4]=[648,1296,1944,3888];const RATES:[f64;3]=[0.5,0.6666666666666666,0.75];'
                  'static CONFIGS:[Config;0]=[];\n')
        path = directory / 'v12_trace.rs'
        path.write_text(source.rstrip() + consts, encoding='utf-8')
        dll = directory / 'v12_trace.dll'
        subprocess.run(['rustc', '--edition=2024', '--crate-type=cdylib', '-O', '-Dwarnings', '-A', 'dead_code',
                        '-A', 'linker_messages', str(path), '-o', str(dll)], check=True)
        self.lib = ct.CDLL(str(dll))
        self.run = self.lib.tap_panel
        self.run.argtypes = [ct.c_size_t] * 4 + [ct.c_float, ct.c_uint8, ct.c_float] + [ct.c_void_p] * 10
        self.run.restype = None

    def evaluate(self, case: dict, params, paired, mode: int, spread: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n, k, b, stride, snr, packed, llr, truth = t21.TapPanel.pack(case['data'])
        high = t21.TapPanel.raw(params)
        low = None if paired is None else t21.TapPanel.raw(paired)
        out = np.zeros(STATES + 1, dtype=np.uint32)
        terminal = np.zeros((b, STATES, k), dtype=np.float32)
        winners = np.zeros(b, dtype=np.uint8)
        decoded = np.zeros((b, k), dtype=np.uint8)
        ptr = lambda a: a.ctypes.data_as(ct.c_void_p)
        null = ct.c_void_p()
        self.run(n, k, b, stride, snr, mode, spread, ptr(packed), ptr(llr), ptr(truth), ptr(high),
                 null if low is None else ptr(low), ptr(out), ptr(terminal), ptr(winners), null, ptr(decoded))
        return out, terminal.transpose(1, 0, 2) < 0.0, decoded


def joint_bp(case: dict, iterations: int, damping: float, device: torch.device) -> tuple[np.ndarray, float]:
    """Joint QAM/check sum-product BP, isolated as a diagnostic ceiling only."""
    idx, _, _, _, snr, llr_np, info = case['data']
    b, n = llr_np.shape
    k, (m, width) = info.shape[1], idx.shape
    valid = idx < n
    cols = torch.as_tensor(np.where(valid, idx, 0), dtype=torch.long, device=device)
    mask = torch.as_tensor(valid, dtype=torch.float32, device=device).unsqueeze(0)
    flat = cols.reshape(-1)
    ell = v4.channel_terms(torch.as_tensor(llr_np, device=device), snr)
    if ell is None:
        raise ValueError('joint QAM BP requires a finite-SNR exact pair likelihood')
    ell = ell.float()
    messages = torch.zeros((b, m, width), dtype=torch.float32, device=device)
    ones = torch.ones((b, m, 1), dtype=torch.float32, device=device)

    def qam_messages(check_total):
        h0, h1 = check_total[:, 0::2] * .5, check_total[:, 1::2] * .5
        e0, e1, e2, e3 = (ell[..., i] for i in range(4))
        l0 = torch.logaddexp(e0 + h1, e1 - h1) - torch.logaddexp(e2 + h1, e3 - h1)
        l1 = torch.logaddexp(e0 + h0, e2 - h0) - torch.logaddexp(e1 + h0, e3 - h0)
        return torch.stack((l0, l1), -1).reshape(b, n)

    started = time.perf_counter()
    for _ in range(iterations):
        check_total = torch.zeros((b, n), dtype=torch.float32, device=device)
        check_total.scatter_add_(1, flat.unsqueeze(0).expand(b, -1), (messages * mask).reshape(b, -1))
        qam = qam_messages(check_total)
        total_at_edge = check_total.index_select(1, flat).view(b, m, width)
        v2c = (qam.index_select(1, flat).view(b, m, width) + total_at_edge - messages) * mask
        tanh = torch.where(mask.bool(), torch.tanh(v2c * .5), torch.ones_like(v2c))
        prefix = torch.cat((ones, torch.cumprod(tanh, dim=-1)[..., :-1]), dim=-1)
        suffix_all = torch.flip(torch.cumprod(torch.flip(tanh, dims=(-1,)), dim=-1), dims=(-1,))
        suffix = torch.cat((suffix_all[..., 1:], torch.ones_like(suffix_all[..., :1])), dim=-1)
        product = (prefix * suffix).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
        updated = 2.0 * torch.atanh(product) * mask
        messages = damping * messages + (1.0 - damping) * updated
    check_total = torch.zeros((b, n), dtype=torch.float32, device=device)
    check_total.scatter_add_(1, flat.unsqueeze(0).expand(b, -1), (messages * mask).reshape(b, -1))
    pred = ((qam_messages(check_total) + check_total) < 0.0).to(torch.uint8)[:, :k].cpu().numpy()
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    return pred, time.perf_counter() - started


def run_sync(frame, graph, sch, init, noise=None, *, collect: int = 0, steps=None, checkpoint: bool = False,
             variant: str = 'S0', extras: dict | None = None, em_init: torch.Tensor | None = None):
    """DU-QAIA-V4 state update with one full-vector Jacobi update per step."""
    L, ell, info, par = frame['L'], frame['ell'], frame['info'], frame['par']
    k, degree, m, rowcols, d = graph['k'], graph['degree'], graph['m'], graph['rowcols'], graph['d']
    batch, n = L.shape
    row_mask = (rowcols < k).view(m, degree)
    total = v4.STEPS if steps is None else steps
    dtype, device = L.dtype, L.device
    has_ell = ell is not None
    if noise is None:
        block = torch.ones((total, batch, k), dtype=torch.bool, device=device)
        z_node = (torch.rand((3, total, batch, k), dtype=dtype, device=device) * 2. - 1.).sum(0)
        z_chk = (torch.rand((3, total, batch, m), dtype=dtype, device=device) * 2. - 1.).sum(0)
    else:
        _, z_node, z_chk = noise
        block = None
    phi_d = d.clamp_min(1.)
    ones_m = torch.ones((batch, m), dtype=dtype, device=device)
    Linfo, rms = frame['Linfo'], frame['rms']
    tail = torch.zeros((batch, 1), dtype=dtype, device=device)
    one = torch.ones((batch, 1), dtype=dtype, device=device)
    state = (torch.cat((init[0], tail), 1), torch.cat((init[1], tail), 1),
             *(torch.zeros((batch, k + 1), dtype=dtype, device=device) for _ in range(4)),
             ones_m if em_init is None else em_init,
             torch.ones((batch, k), dtype=dtype, device=device),
             torch.zeros((batch, k), dtype=dtype, device=device),
             torch.zeros((batch, k), dtype=dtype, device=device))

    def full_step(t, u, v, s_bar, e_f, g2, chk_prev, e_m, e_i, gam_prev, s_prev, zn, zc):
        g = {name: sch[name][t] for name in v4.CURVES}
        g['r_chk'] = sch['r_chk'][t]
        is_p1 = variant == 'P1'
        is_p2 = variant == 'P2'
        is_legacy_residual = variant in ('M2', 'M3')
        beta = g['beta'] * sch['bscale']
        if variant in ('M3', 'P2') and extras is not None and 'pulse' in extras:
            beta = (beta + .10 * torch.tanh(extras['pulse'][t])).clamp_min(.02)
        x = u + g['eta_nag'] * v
        s_tap = torch.cat((torch.tanh((beta * x[:, :k]).clamp(-12., 12.)), one), 1)
        s_chk = torch.cat((torch.tanh((beta * g['r_chk'] * x[:, :k]).clamp(-12., 12.)), one), 1)
        srow = s_chk.index_select(1, rowcols).view(batch, m, degree)
        E = srow[:, :, 0]
        for j in range(1, degree):
            E = E * srow[:, :, j]
        alpha = g['alpha_loggap']
        Lt = L
        if has_ell:
            h = torch.zeros((batch, n), dtype=dtype, device=device).index_copy(
                1, info, (g['c_ext_qam'] * chk_prev[:, :k]).clamp(-18., 18.))
            if par is not None:
                h = h.index_copy(1, par, torch.atanh((alpha * E).clamp(-.99995, .99995)).clamp(-12., 12.))
            h0, h1 = h[:, 0::2], h[:, 1::2]
            e0, e1, e2, e3 = ell
            lq0 = torch.logaddexp(e0 + h1, e1 - h1) - torch.logaddexp(e2 + h1, e3 - h1)
            lq1 = torch.logaddexp(e0 + h0, e2 - h0) - torch.logaddexp(e1 + h0, e3 - h0)
            q = g['q_qam']
            Lt = (1. - q) * L + q * torch.stack((lq0, lq1), -1).view(batch, n)
        Lt_k = Lt.index_select(1, info)
        s_ch = torch.tanh((.5 * Lt.index_select(1, par)).clamp(-14., 14.)) if par is not None else ones_m
        asch = alpha * s_ch
        P = s_ch * E
        f_m = .5 * (1. - P)
        if variant == 'M3':
            w_cac = torch.exp((g['sig_chk_log'] * f_m * zc).clamp(-1.8, 1.8))
        else:
            w_cac = torch.exp((g['k_cac'] * (1. - e_m) + g['k_cac_hp'] * (e_m - P) +
                               g['sig_chk_log'] * f_m * zc).clamp(-1.8, 1.8))
        lam_base = sch['lam_row'][t] * sch['lscale'] * w_cac
        if variant == 'M3':
            lam_base = lam_base * e_m
        if is_p2 and extras is not None:
            lam_base = lam_base * e_m.pow(extras['alpha_em'][t])
        tau = g['tau']
        if is_p1 and extras is not None:
            tau = (tau + (.992 - tau) * extras['tau_residual'][t]).clamp(0., .992)
        lam_f = lam_base * (1. - g['omega'] * P) / (1. + tau * P)
        f, G = v4._edges(srow, asch, lam_f, (lam_base * asch) ** 2, degree)
        active = torch.ones((batch, k), dtype=torch.bool, device=device)
        act_edge = torch.cat((active.to(dtype), tail), 1).index_select(1, rowcols).view(batch, m, degree)
        scatter = lambda values: torch.zeros((batch, k + 1), dtype=dtype, device=device).index_add_(
            1, rowcols, values.reshape(batch, -1))[:, :k]
        agg, gam = scatter(f * act_edge), scatter(G * act_edge)
        frust = scatter(f_m[:, :, None] * act_edge) / phi_d
        if is_p1 and extras is not None:
            left = torch.cat((torch.ones_like(srow[..., :1]), torch.cumprod(srow, dim=-1)[..., :-1]), -1)
            reverse = torch.flip(srow, dims=(-1,))
            suffix = torch.flip(torch.cumprod(reverse, dim=-1), dims=(-1,))
            right = torch.cat((suffix[..., 1:], torch.ones_like(suffix[..., :1])), -1)
            exclude = left * right
            lp = Lt.index_select(1, par)
            power_arg = (alpha * s_ch)[:, :, None] * torch.sign(exclude) * (
                exclude.abs() + 1e-5).pow(extras['gamma_p'][t])
            f_pow = extras['lambda2'][t] * 2. * torch.atanh(power_arg.clamp(-.99995, .99995))
            agg = agg + scatter(f_pow * row_mask[None] * act_edge)
        gtap = g['gamma_tap'] * sch['tscale'] * sch['bscale'] * g['r_chk'] * sch['d_tap'][t]
        if is_p1 and extras is not None:
            tap = gtap * (gam * s_bar[:, :k] + extras['tap1'][t] * gam_prev * s_prev)
        elif variant in ('M2', 'M3') and extras is not None:
            g1, g2tap = extras['tap1'][t], extras['tap2'][t]
            tap = g1 * gam_prev * s_prev + g2tap * gam * s_bar[:, :k]
        else:
            tap = gtap * gam * s_bar[:, :k]
        ceff = (sch['dscale'][t] * agg - tap) / (1. + g['c_pre_log'] * gam).clamp_min(1e-6).sqrt()
        csfc = ceff + g['k_sfc'] * (ceff - e_f[:, :k])
        e_f_n = g['rho_sfc'] * e_f[:, :k] + (1. - g['rho_sfc']) * ceff
        s2 = s_tap[:, :k] * s_tap[:, :k]
        kappa = torch.where(s_tap[:, :k] * csfc >= 0., g['kappa_gate'], g['kappa_opp'])
        chk = (1. - kappa * s2) * csfc
        channel = g['c_ch'] * sch['cscale'] * (1. - g['rho_ch'] * s2) * Lt_k
        transverse = g['eta_tr'] * s_tap[:, :k] * (1. - .99 * s2).sqrt()
        pert = (g['sig_base_log'] + g['sig_frust_log'] * frust + g['sig_unc_log'] * (1. - s2)) * rms * zn
        restoring = u[:, :k]
        if is_p2 and extras is not None:
            restoring = (1. + extras['k_melt'][t] * frust) * restoring
        force = channel + transverse + chk - restoring + pert
        if variant in ('M3', 'P2') and extras is not None and 'e_i_scale' in extras:
            force = force * e_i
        g2_n = g['rho_rms'] * g2[:, :k] + (1. - g['rho_rms']) * force * force
        damping = g['mu']
        if is_p2 and extras is not None:
            damping = damping * (1. - extras['d_melt'][t] * frust).clamp(.25, 1.)
        v_n = damping * v[:, :k] + g['dt'] * force / (1. + g['c_rms_log'] * g2_n).clamp_min(1e-6).sqrt()
        s_bar_n = g['ema'] * s_bar[:, :k] + (1. - g['ema']) * s_chk[:, :k]
        if variant in ('M3', 'P2') and extras is not None and 'eta_m' in extras:
            e_m_n = (e_m * torch.exp(extras['eta_m'][t] * (f_m - extras['target_m'][t]))).clamp(.2, 10.)
            if 'eta_i' in extras:
                e_i_n = (e_i * torch.exp(extras['eta_i'][t] * (frust - extras['target_i'][t]))).clamp(.2, 8.)
            else:
                e_i_n = e_i
        else:
            e_m_n = g['rho_cac'] * e_m + (1. - g['rho_cac']) * P
            e_i_n = e_i
        return (torch.cat((u[:, :k] + v_n, tail), 1), torch.cat((v_n, tail), 1),
                torch.cat((s_bar_n, tail), 1), torch.cat((e_f_n, tail), 1),
                torch.cat((g2_n, tail), 1), torch.cat((chk, tail), 1), e_m_n, e_i_n, gam, s_chk[:, :k])

    traj = []
    for t in range(total):
        zn, zc = z_node[t], z_chk[t]
        def step_fn(step_index, *args):
            updated = full_step(step_index, *args, z_node[step_index], z_chk[step_index])
            return (*updated, updated[0])
        if checkpoint:
            out = checkpoint_fn(step_fn, t, *state, use_reentrant=False, preserve_rng_state=False)
        else:
            out = step_fn(t, *state)
        state, current = out[:-1], out[-1][:, :k]
        if collect and t >= total - collect:
            traj.append(current)
    return state[0][:, :k], (torch.stack(traj) if collect else None)


def _case_graph(case: dict, device: torch.device):
    idx, _, _, _, _, llr, _ = case['data']
    n, m = llr.shape[1], idx.shape[0]
    H = np.zeros((m, n), dtype=np.uint8)
    for r, row in enumerate(idx):
        H[r, row[row < n]] = 1
    geo = v4.geometry(H)
    graph = v4.graph_of(geo)
    graph = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in graph.items()}
    return H, geo, graph


@torch.inference_mode()
def decode_sync(case: dict, params: dict, device: torch.device, frame_chunk: int = 16,
                *, variant: str = 'S0', extras: dict | None = None,
                structured_initial: bool = False, seed: int = SEED_B) -> dict:
    """Six same-table independent trajectories; only initialization/noise differ."""
    point, data = case['point'], case['data']
    H, geo, graph = _case_graph(case, device)
    llr_np, b = data[5], data[5].shape[0]
    n, k, m = llr_np.shape[1], geo['k'], geo['p_rows'].shape[0]
    llr = torch.as_tensor(llr_np, dtype=torch.float32, device=device)
    ell0 = v4.channel_terms(llr, point['snr'])
    ell = None if ell0 is None else [ell0[..., i].contiguous() for i in range(4)]
    rms = (llr * llr).mean(-1, keepdim=True).add(1e-6).sqrt()
    info = torch.as_tensor(geo['info'], dtype=torch.long, device=device)
    par = None if geo['par'] is None else torch.as_tensor(geo['par'], dtype=torch.long, device=device)
    rate = k / n
    delta = min(max((float(np.float32(point['snr'])) - v4.SNR_MID[v4.rate_index(rate)]) * .5, -2.), 2.)
    e = v4.effective_values(params, device)
    e['sig_traj_b'] = torch.zeros_like(e['sig_traj_b'])
    if extras is not None and isinstance(extras, torch.nn.Module):
        extras = extras.effective()
    terminals = np.empty((STATES, b, k), dtype=np.float32)
    incumbents = np.full((b,), np.inf, dtype=np.float64) if variant in ('P2', 'M3') else None
    em_generator = torch.Generator(device=device).manual_seed(seed + 431)
    noise_generator = torch.Generator(device=device).manual_seed(seed)
    started = time.perf_counter()
    for start in range(0, b, frame_chunk):
        stop = min(b, start + frame_chunk)
        count = stop - start
        bs = count * STATES
        # Vectorized draws keep independent trajectory streams without per-frame Python RNG loops.
        U0 = 2. * torch.rand((bs, k), device=device, generator=noise_generator) - 1.
        V0 = 2. * torch.rand((bs, k), device=device, generator=noise_generator) - 1.
        z_node = (2. * torch.rand((3, v4.STEPS, bs, k), device=device, generator=noise_generator) - 1.).sum(0)
        z_chk = (2. * torch.rand((3, v4.STEPS, bs, m), device=device, generator=noise_generator) - 1.).sum(0)
        rep = torch.arange(start, stop, device=device).repeat_interleave(STATES)
        part_llr = llr.index_select(0, rep)
        part_ell = None if ell is None else [v.index_select(0, rep) for v in ell]
        frame = dict(L=part_llr, ell=part_ell, info=info, par=par,
                     Linfo=part_llr.index_select(1, info), rms=rms.index_select(0, rep))
        deltas = torch.full((count * STATES, 1), delta, dtype=torch.float32, device=device)
        sch = v4.schedule(e, deltas, torch.zeros(count * STATES, device=device),
                          torch.as_tensor(geo['w'] - 7, dtype=torch.float32, device=device),
                          torch.as_tensor(np.log(geo['d'].clip(1)), dtype=torch.float32, device=device))
        init = v4.initial(frame, e, U0, V0)
        if structured_initial:
            conf = torch.tanh(e['kappa0'] * frame['Linfo'].abs())
            low = e['pert_floor'] + (1. - e['pert_floor']) * (1. - conf.square())
            if variant == 'P2':
                flip = torch.where(
                    torch.rand(U0.shape, device=device, generator=noise_generator) < .18,
                    -torch.ones_like(U0), torch.ones_like(U0))
                heavy = (0.15 + 2.50 * (1. - conf)) * torch.sign(U0) * flip
            else:
                heavy = (0.35 + 1.65 * (1. - conf)) * torch.sign(U0)
            init = (e['c0'] * frame['Linfo'] + e['sigma_u0'] * frame['rms'] * low * heavy,
                    e['sigma_v0'] * frame['rms'] * V0)
        em_init = None
        if extras is not None and 'sigma_em0' in extras:
            sigma_em0 = extras['sigma_em0']
            em_init = torch.exp(sigma_em0 * torch.randn((count * STATES, m), device=device,
                                                        generator=em_generator)).clamp(.2, 8.)
        noise = (None, z_node, z_chk)
        collect = v4.STEPS if variant in ('P2', 'M3') else 0
        terminal, trace = run_sync(frame, graph, sch, init, noise, steps=v4.STEPS, collect=collect,
                                  variant=variant, extras=extras, em_init=em_init)
        terminals[:, start:stop] = terminal.reshape(count, STATES, k).transpose(0, 1).cpu().numpy()
        if incumbents is not None:
            trace_np = trace.reshape(v4.STEPS, count, STATES, k).cpu().numpy()
            part_ell_np = ell0[start:stop].cpu().numpy()
            part_info = data[6][start:stop]
            part_data = tuple(data[:6]) + (part_info,)
            local_min = np.full((count,), np.inf, dtype=np.float64)
            for t in range(v4.STEPS):
                hard = (trace_np[t] < 0.).astype(np.uint8).transpose(1, 0, 2)
                energy = ml_pair_energy(full_words(hard, part_data), part_ell_np)
                local_min = np.minimum(local_min, energy.min(0))
            incumbents[start:stop] = local_min
    tracks = (terminals < 0.0).astype(np.uint8)
    words = np.stack([full_words(tracks[s], data) for s in range(STATES)])
    energies = ml_pair_energy(words, ell0.cpu().numpy())
    winner = energies.argmin(0)
    pred = tracks.transpose(1, 0, 2)[np.arange(b), winner]
    metrics = prediction_metrics(pred, case, ell0.cpu().numpy())
    metrics['seconds'] = time.perf_counter() - started
    metrics['trajectory_errors'] = [int(np.count_nonzero(tracks[s] != data[6])) for s in range(STATES)]
    metrics['diversity'] = diversity_metrics(tracks, data[6], pred)
    result = {'pred': pred, 'tracks': tracks, 'terminal': terminals, 'metrics': metrics,
              'seconds': time.perf_counter() - started, 'winner': winner}
    if incumbents is not None:
        terminal_min = energies.min(0)
        result['incumbent'] = {
            'mean_terminal_minus_incumbent': float((terminal_min - incumbents).mean()),
            'p90_terminal_minus_incumbent': float(np.quantile(terminal_min - incumbents, .9)),
            'incumbent_better_frames': int(np.count_nonzero(incumbents < terminal_min)),
        }
    return result


def _inverse_softplus(value: torch.Tensor) -> torch.Tensor:
    return torch.log(torch.expm1(value))


def _inverse_sigmoid(value: torch.Tensor) -> torch.Tensor:
    return torch.logit(value.clamp(1e-4, 1. - 1e-4))


class KSpinUnfold(torch.nn.Module):
    """Trainable synchronous K-spin unfolding on exact 16-QAM plus H=[P|I] HUBO."""
    def __init__(self, variant: str, steps: int = 50):
        super().__init__()
        self.variant, self.steps = variant, steps
        device = torch.device('cpu')
        ramp = torch.linspace(0., 1., steps, device=device)
        pulse = .45 + .10 * torch.sin(torch.linspace(0., 4. * math.pi, steps, device=device))
        beta0 = .35 + 1.05 * ramp + (pulse - .5) * .25 if variant == 'M3' else .35 + 1.05 * ramp
        self.beta_raw = torch.nn.Parameter(_inverse_softplus(beta0))
        self.lambda_raw = torch.nn.Parameter(_inverse_softplus(torch.full((steps,), 2.0)))
        self.step_raw = torch.nn.Parameter(_inverse_softplus(torch.full((steps,), .035)))
        self.inertia_raw = torch.nn.Parameter(_inverse_sigmoid(torch.full((steps,), .72)))
        self.noise_raw = torch.nn.Parameter(_inverse_softplus(.012 * (1. - ramp) + .001))
        if variant in ('M2', 'M4a_bSB', 'M4a_dSB'):
            self.lambda2_raw = torch.nn.Parameter(_inverse_softplus(torch.full((steps,), .55)))
            self.gamma_raw = torch.nn.Parameter(_inverse_sigmoid(torch.full((steps,), .55)))
            self.nu_raw = torch.nn.Parameter(_inverse_softplus(torch.full((steps,), .7)))
        if variant == 'M2':
            self.tap1_raw = torch.nn.Parameter(torch.full((steps,), .08))
            self.tap2_raw = torch.nn.Parameter(torch.full((steps,), .03))
        if variant in ('M3', 'M4a_bSB', 'M4a_dSB'):
            self.chaos_m_raw = torch.nn.Parameter(torch.full((steps,), .10))
            self.chaos_i_raw = torch.nn.Parameter(torch.full((steps,), .04))
        if variant in ('M4a_bSB', 'M4a_dSB', 'M4b_LQA'):
            self.pump_raw = torch.nn.Parameter(_inverse_sigmoid(.08 + .90 * ramp))
            self.delta_raw = torch.nn.Parameter(_inverse_softplus(torch.tensor(1.5)))

    @property
    def uses_chaos(self) -> bool:
        return self.variant in ('M3', 'M4a_bSB', 'M4a_dSB')

    def _spin(self, x: torch.Tensor, t: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self.variant == 'M4a_bSB':
            spin = x.clamp(-.999, .999)
            return spin, ((x.abs() < .999).to(x.dtype))
        if self.variant == 'M4a_dSB':
            return torch.sign(x), torch.ones_like(x)
        if self.variant == 'M4b_LQA':
            w = torch.tanh(x)
            angle = .5 * math.pi * w
            derivative = .5 * math.pi * (1. - w.square()) * torch.cos(angle)
            return torch.sin(angle), derivative
        beta = F.softplus(self.beta_raw[t]) + .10
        spin = torch.tanh(beta * x)
        return spin, beta * (1. - spin.square())

    def _step(self, t: int, state: tuple[torch.Tensor, ...], noise: torch.Tensor,
              llr: torch.Tensor, ell: torch.Tensor, row_vars: torch.Tensor,
              row_mask: torch.Tensor, k: int, node_degree: torch.Tensor) -> tuple[torch.Tensor, ...]:
        x, momentum, e_m, e_i, spin_prev, spin_prev2, gain_prev = state
        batch = llr.shape[0]
        beta = F.softplus(self.beta_raw[t]) + .10
        spin, gain = self._spin(x, t)
        if self.variant in ('M4a_bSB', 'M4a_dSB', 'M4b_LQA'):
            lambda_t = F.softplus(self.lambda_raw[t]) + .05
        else:
            lambda_t = F.softplus(self.lambda_raw[t]) + .05
        power_gamma = torch.sigmoid(self.gamma_raw[t]) if self.variant in ('M2', 'M4a_bSB', 'M4a_dSB') else None
        power_lambda = F.softplus(self.lambda2_raw[t]) if power_gamma is not None else None
        power_nu = F.softplus(self.nu_raw[t]) if power_gamma is not None else None
        force, check_prod = hub_force(
            spin, gain, ell, llr, row_vars, row_mask, k, lambda_t,
            row_weight=e_m if self.uses_chaos else None,
            power_gamma=power_gamma,
            beta_p=beta,
            power_lambda=power_lambda,
            power_nu=power_nu,
        )
        if self.variant == 'M2':
            tap1, tap2 = .25 * torch.tanh(self.tap1_raw[t]), .25 * torch.tanh(self.tap2_raw[t])
            force = force - tap1 * gain_prev * spin_prev - tap2 * gain * spin_prev2
        if self.uses_chaos:
            force = force * e_i

        step = F.softplus(self.step_raw[t]) + .002
        inertia = torch.sigmoid(self.inertia_raw[t])
        noise_scale = F.softplus(self.noise_raw[t])
        if self.variant in ('M4a_bSB', 'M4a_dSB', 'M4b_LQA'):
            pump = torch.sigmoid(self.pump_raw[t])
            delta = F.softplus(self.delta_raw) + .05
            if self.variant in ('M4a_bSB', 'M4a_dSB'):
                field = force - (delta - pump) * x
                momentum = momentum + step * field + noise_scale * noise
                raw = x + step * (1. - x.square()).clamp_min(0.) * momentum
                hit = raw.abs() > 1.
                x = raw.clamp(-1., 1.)
                momentum = torch.where(hit, torch.zeros_like(momentum), momentum)
            else:
                force = beta * force
                w = torch.tanh(x)
                angle = .5 * math.pi * w
                transverse = -(1. - pump) * torch.sin(angle) * (.5 * math.pi) * (1. - w.square())
                momentum = inertia * momentum + step * (force + transverse) + noise_scale * noise
                x = (x + momentum).clamp(-8., 8.)
        else:
            momentum = inertia * momentum + step * force + noise_scale * noise
            x = (x + momentum).clamp(-8., 8.)

        if self.uses_chaos:
            violation = (.5 * (1. - check_prod)).clamp(0., 1.)
            flat = row_vars.reshape(-1)
            node_frust = torch.zeros_like(x).index_add_(
                1, flat, (violation[..., None] * row_mask[None]).reshape(x.shape[0], -1))
            node_frust = node_frust / node_degree[None]
            eta_m = F.softplus(self.chaos_m_raw[t])
            eta_i = F.softplus(self.chaos_i_raw[t])
            e_m = (e_m * torch.exp(eta_m * (violation - .18))).clamp(.25, 4.)
            e_i = (e_i * torch.exp(eta_i * (node_frust - .12))).clamp(.5, 2.)
        return x, momentum, e_m, e_i, spin, spin_prev, gain

    def forward(self, llr: torch.Tensor, ell: torch.Tensor, info: torch.Tensor, idx: torch.Tensor,
                *, generator: torch.Generator, active_steps: int | None = None,
                checkpoint: bool = False, collect: bool = False, initial: torch.Tensor | None = None):
        batch, n = llr.shape
        k, m, width = info.shape[-1], idx.shape[0], idx.shape[1]
        steps = self.steps if active_steps is None else active_steps
        row_mask = idx < n
        row_vars = torch.where(row_mask, idx, torch.zeros_like(idx))
        row_degree = row_mask.sum(-1).clamp_min(1).to(llr.dtype)
        node_degree = torch.zeros(n, dtype=llr.dtype, device=llr.device).index_add_(
            0, row_vars.reshape(-1), row_mask.reshape(-1).to(llr.dtype)).clamp_min(1.)
        bs = batch * STATES
        llr_rep = llr.repeat_interleave(STATES, 0)
        if initial is None:
            z = torch.randn((bs, n), dtype=llr.dtype, device=llr.device, generator=generator)
            if self.variant == 'M1':
                confidence = torch.tanh(llr_rep.abs())
                scale = .10 + .45 * (1. - confidence)
                structured = torch.sign(z) * (1. + .9 * (1. - confidence))
                x = .12 * llr_rep + scale * structured
            else:
                x = .10 * llr_rep + .24 * z
        else:
            x = initial.reshape(bs, n)
        momentum = torch.zeros_like(x)
        e_m = torch.ones((bs, m), dtype=llr.dtype, device=llr.device)
        e_i = torch.ones_like(x)
        spin_prev = torch.zeros_like(x)
        spin_prev2 = torch.zeros_like(x)
        gain_prev = torch.zeros_like(x)
        state = (x, momentum, e_m, e_i, spin_prev, spin_prev2, gain_prev)
        history = []
        from torch.utils.checkpoint import checkpoint as checkpoint_fn
        for t in range(steps):
            step_noise = torch.randn((bs, n), dtype=llr.dtype, device=llr.device, generator=generator)
            fn = lambda *args, step=t, z=step_noise: self._step(
                step, args, z, llr, ell, row_vars, row_mask, k, node_degree)
            if checkpoint and torch.is_grad_enabled():
                state = checkpoint_fn(fn, *state, use_reentrant=False)
            else:
                state = fn(*state)
            if collect:
                history.append(state[0].reshape(batch, STATES, n).detach())
        terminal = state[0].reshape(batch, STATES, n)
        return terminal, history


def hub_force(spin: torch.Tensor, dspin_dx: torch.Tensor, ell: torch.Tensor, llr: torch.Tensor,
              row_vars: torch.Tensor, row_mask: torch.Tensor, k: int, penalty: torch.Tensor,
              row_weight: torch.Tensor | None = None, power_gamma: torch.Tensor | None = None,
              beta_p: torch.Tensor | None = None, power_lambda: torch.Tensor | None = None,
              power_nu: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact pair-likelihood force plus distinct smooth and power-normalized H-HUBO terms."""
    bs, n = spin.shape
    tracks = bs // llr.shape[0]
    ell_rep = ell.repeat_interleave(tracks, dim=0)
    llr_rep = llr.repeat_interleave(tracks, dim=0)
    e0, e1, e2, e3 = (ell_rep[..., i] for i in range(4))
    a0 = .25 * (e0 + e1 - e2 - e3)
    a1 = .25 * (e0 - e1 + e2 - e3)
    a01 = .25 * (e0 - e1 - e2 + e3)
    grad = torch.zeros_like(spin)
    grad[:, 0::2] = -(a0 + a01 * spin[:, 1::2])
    grad[:, 1::2] = -(a1 + a01 * spin[:, 0::2])
    row_spin = torch.where(row_mask[None], spin[:, row_vars], torch.ones((bs, *row_vars.shape), device=spin.device))
    left = torch.cat((torch.ones_like(row_spin[..., :1]), torch.cumprod(row_spin, dim=-1)[..., :-1]), -1)
    reverse = torch.flip(row_spin, dims=(-1,))
    suffix = torch.flip(torch.cumprod(reverse, dim=-1), dims=(-1,))
    right = torch.cat((suffix[..., 1:], torch.ones_like(suffix[..., :1])), -1)
    product_except = left * right * row_mask[None]
    product_all = row_spin.prod(-1)
    row_scale = 1. if row_weight is None else row_weight[..., None]
    flat = row_vars.reshape(-1)
    smooth_force = .5 * penalty * row_scale * product_except
    force = -grad * dspin_dx
    force = force.index_add(1, flat, smooth_force.reshape(bs, -1) * dspin_dx[:, flat])
    if power_gamma is not None:
        log_abs = torch.log(row_spin.abs().clamp_min(1e-6)) * row_mask[None]
        reliability = torch.exp(power_gamma * (log_abs.sum(-1, keepdim=True) - log_abs).clamp(max=0.))
        parity_llr = llr_rep[:, k:]
        lp = parity_llr[:, :row_vars.shape[0]].abs()
        sigma = torch.sign(parity_llr[:, :row_vars.shape[0]])[..., None] * torch.sign(product_except)
        if beta_p is None:
            gate = torch.ones_like(lp)
        else:
            gate = torch.tanh(beta_p * lp)
        amp = (penalty if power_lambda is None else power_lambda) * lp.clamp_min(1e-5).pow(
            .7 if power_nu is None else power_nu)
        power_edge = amp[..., None] * sigma * reliability * gate[..., None] * row_mask[None]
        force = force.index_add(1, flat, power_edge.reshape(bs, -1) * dspin_dx[:, flat])
    return force, product_all


def hard_ml_energy(bits: torch.Tensor, ell: torch.Tensor) -> torch.Tensor:
    pair = 2 * bits[:, 0::2].long() + bits[:, 1::2].long()
    return -ell.gather(-1, pair.unsqueeze(-1)).squeeze(-1).sum(-1)


def make_training_batch(idx: torch.Tensor, k: int, n: int, b: int, segment: str,
                        device: torch.device, generator: torch.Generator,
                        bounds: tuple[float, float] | None = None):
    lo, hi = bounds or ((6.40, 7.25) if segment == 'mid' else (7.25, 8.00))
    snr = lo + (hi - lo) * torch.rand((b, 1), device=device, generator=generator)
    info = torch.randint(2, (b, k), dtype=torch.long, device=device, generator=generator)
    parity = v4.parity_of(info, idx, n, k)
    code = torch.cat((info, parity), dim=1).reshape(b, n // 4, 4)
    levels = torch.as_tensor(sd._PAM4_LEVELS, dtype=torch.float32, device=device)
    groups = tuple(torch.as_tensor(getattr(sd, f'_PAM4_B{j}_{bit}'), device=device)
                   for j in range(2) for bit in ('ZERO', 'ONE'))
    symbol_idx_i = (code[..., 0] << 1) | code[..., 1]
    symbol_idx_q = (code[..., 2] << 1) | code[..., 3]
    symbol_i, symbol_q = levels[symbol_idx_i], levels[symbol_idx_q]
    variance = .5 * torch.pow(10., -snr / 10.)
    sigma = variance.sqrt().unsqueeze(-1)
    received = torch.stack((symbol_i + sigma[..., 0] * torch.randn(symbol_i.shape, device=device, generator=generator),
                            symbol_q + sigma[..., 0] * torch.randn(symbol_q.shape, device=device, generator=generator)), dim=-1)
    metric = -(received[..., None] - levels).square() / (2. * variance[:, None, :, None])
    i_metric, q_metric = metric[..., 0, :], metric[..., 1, :]
    llr = torch.stack(tuple(
        torch.logsumexp(axis.index_select(-1, groups[2 * j]), -1)
        - torch.logsumexp(axis.index_select(-1, groups[2 * j + 1]), -1)
        for axis in (i_metric, q_metric) for j in range(2)), -1).reshape(b, n)
    ell = v4.channel_terms(llr, snr)
    return llr, ell, info, snr


def _m1_screen(model: KSpinUnfold, llr: torch.Tensor, ell: torch.Tensor, info: torch.Tensor,
               idx: torch.Tensor, generator: torch.Generator, take: int) -> tuple[torch.Tensor, dict]:
    with torch.no_grad():
        terminal, _ = model(llr, ell, info, idx, generator=generator, checkpoint=False)
        bits = (terminal[..., :info.shape[-1]] < 0).long()
        errors = (bits != info[:, None, :]).sum(-1)
        err_min, best_track = errors.min(-1)
        b, states, k = bits.shape
        n = ell.shape[1] * 2
        parity = v4.parity_of(bits.reshape(b * states, k), idx, n, k).reshape(b, states, -1)
        words = torch.cat((bits, parity), -1)
        energy = hard_ml_energy(words.reshape(b * states, n), ell.repeat_interleave(states, 0)).reshape(b, states)
        true_word = torch.cat((info, v4.parity_of(info, idx, n, k)), -1)
        true_energy = hard_ml_energy(true_word, ell)
        gap = energy.min(-1).values - true_energy
        margin = (terminal[..., :k] * (1. - 2. * info[:, None, :])).abs()
        best_margin = margin[torch.arange(b, device=llr.device), best_track].amin(-1)
        suboptimal = (err_min > 0) & (gap > 0.)
        irreducible = (err_min > 0) & (gap <= 0.)
        easy = err_min == 0
        sub_ids = torch.nonzero(suboptimal, as_tuple=False).flatten()
        if sub_ids.numel():
            order = torch.argsort(gap[sub_ids])
            sub_ids = sub_ids[order[:take]]
        chosen = sub_ids
        if chosen.numel() < take:
            zero_ids = torch.nonzero(easy, as_tuple=False).flatten()
            if zero_ids.numel():
                zero_ids = zero_ids[torch.argsort(best_margin[zero_ids])]
                chosen = torch.cat((chosen, zero_ids[:take - chosen.numel()]))
        return chosen, {
            'pool_frames': int(b), 'selected_frames': int(chosen.numel()),
            'suboptimal_pool': int(suboptimal.sum()), 'suboptimal_selected': int(min(suboptimal.sum().item(), take)),
            'zero_error_edge_fill': int(max(0, chosen.numel() - min(suboptimal.sum().item(), take))),
            'strictly_excluded_ml_noise': int(irreducible.sum()),
            'eligible_pool': int((suboptimal | easy).sum()),
            'mean_positive_gap': float(gap[suboptimal].mean().item()) if bool(suboptimal.any()) else None,
        }


def _unfold_loss(terminal: torch.Tensor, info: torch.Tensor, m1: bool) -> torch.Tensor:
    k = info.shape[-1]
    margin = terminal[..., :k] * (1. - 2. * info[:, None, :])
    ber = (.75 * torch.sigmoid(-4. * margin) + .25 * torch.sigmoid(-1.5 * margin)).mean(-1)
    if m1:
        tau = .08
        winner = -tau * torch.logsumexp(-ber / tau, dim=1) + tau * math.log(STATES)
        return torch.log(1e-4 + winner.mean())
    return torch.log(1e-4 + ber.mean())


def train_kspin(variant: str, idx: torch.Tensor, *, steps: int, device: torch.device) -> tuple[KSpinUnfold, dict]:
    n, k = 1296, 648
    model = KSpinUnfold(variant).to(device).train()
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-3, fused=(device.type == 'cuda'))
    data_gen = torch.Generator(device=device).manual_seed(SEED_TRAIN)
    state_gen = torch.Generator(device=device).manual_seed(SEED_TRAIN + 1009)
    started, losses, mining, optimizer_steps = time.perf_counter(), [], [], 0
    b_train = 32
    for step in range(steps):
        segment = 'mid' if step % 2 == 0 else 'high'
        active_steps = (15 if step < steps // 3 else 30 if step < 2 * steps // 3 else 50) if variant == 'M3' else 50
        if variant == 'M1':
            pool_size = 256 if segment == 'mid' else 512
            for attempt in range(8):
                pool = make_training_batch(idx, k, n, pool_size, segment, device, data_gen)
                chosen, receipt = _m1_screen(model.eval(), *pool[:3], idx, state_gen, b_train)
                receipt['attempt'] = attempt + 1
                mining.append(receipt)
                if chosen.numel():
                    break
            model.train()
            if chosen.numel() == 0:
                continue
            llr, ell, info = (tensor.index_select(0, chosen) for tensor in pool[:3])
        else:
            llr, ell, info, _ = make_training_batch(idx, k, n, b_train, segment, device, data_gen)
        optimizer.zero_grad(set_to_none=True)
        terminal, _ = model(llr, ell, info, idx, generator=state_gen, active_steps=active_steps, checkpoint=True)
        loss = _unfold_loss(terminal, info, variant == 'M1')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()
        optimizer_steps += 1
        losses.append(float(loss.detach().item()))
        if step == 0 or (step + 1) % 25 == 0 or step + 1 == steps:
            print(f'{variant} train {step + 1}/{steps} T={active_steps} loss={losses[-1]:.4f}', flush=True)
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    model.eval()
    receipt = {
        'requested_updates': steps, 'optimizer_updates': optimizer_steps, 'training_batch': b_train,
        'training_snr_segments': {'mid_db': [6.40, 7.25], 'high_db': [7.25, 8.00]},
        'curriculum': [15, 30, 50] if variant == 'M3' else [50],
        'seconds': time.perf_counter() - started,
        'first_loss': losses[0] if losses else None, 'last_loss': losses[-1] if losses else None,
        'loss_samples': losses[::max(1, len(losses) // 10)] if losses else [],
    }
    if variant == 'M1':
        receipt['ohfm'] = {
            'pool_by_segment': {'mid': 256, 'high': 512}, 'selected_batch': b_train,
            'suboptimal_selected_total': sum(x['suboptimal_selected'] for x in mining),
            'zero_error_edge_fill_total': sum(x['zero_error_edge_fill'] for x in mining),
            'strictly_excluded_ml_noise_total': sum(x['strictly_excluded_ml_noise'] for x in mining),
            'eligible_pool_total': sum(x['eligible_pool'] for x in mining),
            'screen_attempts': len(mining),
        }
    return model, receipt


@torch.inference_mode()
def decode_kspin(model: KSpinUnfold, case: dict, device: torch.device, seed: int) -> dict:
    data, point = case['data'], case['point']
    idx_np, _, _, _, snr, llr_np, info_np = data
    n, k = llr_np.shape[1], info_np.shape[1]
    llr = torch.as_tensor(llr_np, dtype=torch.float32, device=device)
    ell = v4.channel_terms(llr, snr)
    info = torch.as_tensor(info_np, dtype=torch.long, device=device)
    idx = torch.as_tensor(idx_np, dtype=torch.long, device=device)
    generator = torch.Generator(device=device).manual_seed(seed)
    started = time.perf_counter()
    terminal, history = model(llr, ell, info, idx, generator=generator, collect=(model.variant == 'M3'))
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    seconds = time.perf_counter() - started
    bits = (terminal[..., :k] < 0.).to(torch.uint8).cpu().numpy()
    tracks = bits.transpose(1, 0, 2).copy()
    words = full_words(tracks, data)
    energies = ml_pair_energy(words, ell.cpu().numpy())
    winner = energies.argmin(0)
    pred = tracks.transpose(1, 0, 2)[np.arange(len(info_np)), winner]
    metrics = prediction_metrics(pred, case, ell.cpu().numpy())
    metrics['seconds'] = seconds
    metrics['trajectory_errors'] = [int(np.count_nonzero(tracks[s] != info_np)) for s in range(STATES)]
    metrics['diversity'] = diversity_metrics(tracks, info_np, pred)
    result = {'metrics': metrics, 'terminal': terminal[..., :k].transpose(0, 1).cpu().numpy(),
              'tracks': tracks, 'pred': pred}
    if model.variant == 'M3':
        true_energy = ml_pair_energy(case['truth'], ell.cpu().numpy())
        incumbent = np.full((len(info_np),), np.inf, dtype=np.float64)
        for state in history:
            hist_bits = (state[..., :k].cpu().numpy() < 0).astype(np.uint8).transpose(1, 0, 2)
            hist_energy = ml_pair_energy(full_words(hist_bits, data), ell.cpu().numpy())
            incumbent = np.minimum(incumbent, hist_energy.min(0))
        terminal_best = energies.min(0)
        result['incumbent'] = {
            'mean_terminal_minus_incumbent': float(np.mean(terminal_best - incumbent)),
            'p90_terminal_minus_incumbent': float(np.quantile(terminal_best - incumbent, .9)),
            'incumbent_better_frames': int(np.count_nonzero(incumbent < terminal_best)),
        }
    return result


class SyncProbeExtras(torch.nn.Module):
    def __init__(self, variant: str):
        super().__init__()
        self.variant = variant
        sigma0 = .45 if variant == 'P2' else .25
        self.sigma_em_raw = torch.nn.Parameter(_inverse_softplus(torch.tensor(sigma0)))
        if variant in ('P1', 'P2', 'M2', 'M3'):
            # P1/P2 residuals start at zero so the warm-start dynamics are preserved.
            lambda0 = torch.zeros(v4.STEPS) if variant in ('P1', 'P2') else torch.full((v4.STEPS,), .18)
            self.lambda2_raw = torch.nn.Parameter(lambda0)
            self.gamma_raw = torch.nn.Parameter(_inverse_sigmoid(torch.full((v4.STEPS,), .35)))
            tap0 = torch.zeros(v4.STEPS) if variant == 'P1' else torch.full((v4.STEPS,), .10)
            self.tap1_raw = torch.nn.Parameter(tap0)
            self.tap2_raw = torch.nn.Parameter(torch.full((v4.STEPS,), .06))
        if variant == 'P1':
            self.tau_residual_raw = torch.nn.Parameter(torch.zeros(v4.STEPS))
        if variant in ('P2', 'M3'):
            ramp = torch.linspace(0., 4. * math.pi, v4.STEPS)
            self.pulse = torch.nn.Parameter(torch.zeros(v4.STEPS) if variant == 'P2'
                                            else .20 * torch.sin(ramp))
            self.k_melt_raw = torch.nn.Parameter(_inverse_softplus(torch.full((v4.STEPS,), .02))) if variant == 'P2' else None
            self.d_melt_raw = torch.nn.Parameter(_inverse_softplus(torch.full((v4.STEPS,), .10))) if variant == 'P2' else None
            self.eta_m_raw = torch.nn.Parameter(_inverse_softplus(torch.full((v4.STEPS,), .10)))
            self.target_m_raw = torch.nn.Parameter(_inverse_sigmoid(torch.full((v4.STEPS,), .18)))
            if variant == 'M3':
                self.eta_i_raw = torch.nn.Parameter(_inverse_softplus(torch.full((v4.STEPS,), .025)))
                self.target_i_raw = torch.nn.Parameter(_inverse_sigmoid(torch.full((v4.STEPS,), .10)))
            if variant == 'P2':
                self.alpha_em_raw = torch.nn.Parameter(torch.zeros(v4.STEPS))

    def effective(self) -> dict[str, torch.Tensor]:
        out = {'sigma_em0': F.softplus(self.sigma_em_raw)}
        if self.variant in ('P1', 'P2', 'M2', 'M3'):
            lambda2 = .5 * torch.tanh(self.lambda2_raw) if self.variant in ('P1', 'P2') else F.softplus(self.lambda2_raw)
            tap1 = .25 * torch.tanh(self.tap1_raw)
            out.update(lambda2=lambda2, gamma_p=torch.sigmoid(self.gamma_raw),
                       tap1=tap1, tap2=.25 * torch.tanh(self.tap2_raw))
        if self.variant == 'P1':
            out['tau_residual'] = .5 * torch.tanh(self.tau_residual_raw)
        if self.variant in ('P2', 'M3'):
            out.update(pulse=self.pulse, eta_m=F.softplus(self.eta_m_raw),
                       target_m=torch.sigmoid(self.target_m_raw))
            if self.variant == 'P2':
                out.update(k_melt=F.softplus(self.k_melt_raw),
                           d_melt=.25 * torch.sigmoid(self.d_melt_raw),
                           alpha_em=.05 * torch.tanh(self.alpha_em_raw))
            else:
                out.update(eta_i=F.softplus(self.eta_i_raw),
                           target_i=torch.sigmoid(self.target_i_raw),
                           e_i_scale=torch.ones_like(self.eta_i_raw))
        return out


def _training_geometry(builder: LowFour, device: torch.device) -> dict:
    import task24
    geo = task24.geometry_bank((1296, 648, 'rw9'), 25, builder, device)
    geo['batch'] = 24
    return geo


def _sync_batch(model, extras, variant: str, data, idx, rowcols, w_m, log_d, d,
                *, collect: int, checkpoint: bool, generator: torch.Generator,
                structured: bool):
    llr, ell, info, snr = data
    batch, n = llr.shape
    k, m = info.shape[-1], idx.shape[0]
    rep = lambda x: x.repeat_interleave(STATES, 0)
    info_pos, par_pos = torch.arange(k, device=llr.device), torch.arange(k, n, device=llr.device)
    rms = (llr.square().mean(-1, keepdim=True) + 1e-6).sqrt()
    frame = dict(L=rep(llr), ell=[rep(ell[..., i]) for i in range(4)], info=info_pos, par=par_pos,
                 Linfo=rep(llr[:, :k]), rms=rep(rms))
    mid = v4.SNR_MID[v4.rate_index(k / n)]
    delta = ((snr - mid) * .5).clamp(-2., 2.)
    e = model.effective()
    e['sig_traj_b'] = torch.zeros_like(e['sig_traj_b'])
    sch = v4.schedule(e, rep(delta), torch.zeros(batch * STATES, device=llr.device), w_m, log_d)
    bs = batch * STATES
    U0 = torch.rand((bs, k), device=llr.device, generator=generator) * 2. - 1.
    V0 = torch.rand((bs, k), device=llr.device, generator=generator) * 2. - 1.
    init = v4.initial(frame, e, U0, V0)
    if structured:
        conf = torch.tanh(e['kappa0'] * frame['Linfo'].abs())
        low = e['pert_floor'] + (1. - e['pert_floor']) * (1. - conf.square())
        if variant == 'P2':
            flip = torch.where(
                torch.rand(U0.shape, device=llr.device, generator=generator) < .18,
                -torch.ones_like(U0), torch.ones_like(U0))
            heavy = (0.15 + 2.50 * (1. - conf)) * torch.sign(U0) * flip
        else:
            heavy = (0.35 + 1.65 * (1. - conf)) * torch.sign(U0)
        init = (e['c0'] * frame['Linfo'] + e['sigma_u0'] * frame['rms'] * low * heavy,
                e['sigma_v0'] * frame['rms'] * V0)
    extras_eff = None if extras is None else extras.effective()
    em_init = None
    if extras_eff is not None:
        em_init = torch.exp(extras_eff['sigma_em0'] * torch.randn(
            (bs, m), device=llr.device, generator=generator)).clamp(.2, 8.)
    z_node = (2. * torch.rand((3, v4.STEPS, bs, k), device=llr.device, generator=generator) - 1.).sum(0)
    z_chk = (2. * torch.rand((3, v4.STEPS, bs, m), device=llr.device, generator=generator) - 1.).sum(0)
    graph = dict(k=k, m=m, degree=idx.shape[1], rowcols=rowcols, d=d)
    noise = (None, z_node, z_chk)
    terminal, trace = run_sync(frame, graph, sch, init, noise, steps=v4.STEPS, collect=collect,
                               checkpoint=checkpoint, variant=variant, extras=extras_eff, em_init=em_init)
    return terminal.reshape(batch, STATES, k), None if trace is None else trace.view(collect, batch, STATES, k)


def _m1_sync_loss(traj: torch.Tensor, info: torch.Tensor) -> torch.Tensor:
    margin = traj * (1. - 2. * info[None, :, None, :])
    ber = (.75 * torch.sigmoid(-4. * margin) + .25 * torch.sigmoid(-1.5 * margin)).mean(-1)
    tau = .08
    winner = -tau * torch.logsumexp(-ber / tau, dim=2) + tau * math.log(STATES)
    weights = torch.tensor((.04, .07, .14, .75), dtype=ber.dtype, device=ber.device)
    weights = weights[-traj.shape[0]:]
    weights = weights / weights.sum()
    return torch.log(1e-4 + (winner * weights[:, None]).sum(0).mean())


def _screen_m1(model, extras, variant: str, data, idx, rowcols, w_m, log_d, d,
               generator: torch.Generator, take: int) -> tuple[torch.Tensor, dict]:
    with torch.no_grad():
        terminal, _ = _sync_batch(model, extras, variant, data, idx, rowcols, w_m, log_d, d,
                                  collect=0, checkpoint=False, generator=generator, structured=True)
        info = data[2]
        batch, states, k = terminal.shape
        n = data[0].shape[1]
        bits = (terminal < 0.).long()
        errors = (bits != info[:, None, :]).sum(-1)
        err_min, best_track = errors.min(-1)
        parity = v4.parity_of(bits.reshape(batch * states, k), idx, n, k).reshape(batch, states, -1)
        words = torch.cat((bits, parity), -1)
        energy = -v4.pair_metric(words, data[1]).reshape(batch, states)
        true_word = torch.cat((info, v4.parity_of(info, idx, n, k)), -1)
        true_energy = -v4.pair_metric(true_word[:, None, :], data[1]).squeeze(1)
        gap = energy.min(-1).values - true_energy
        margin = (terminal * (1. - 2. * info[:, None, :])).abs()
        min_margin = margin[torch.arange(batch, device=terminal.device), best_track].amin(-1)
        suboptimal = (err_min > 0) & (gap > 0.)
        noise = (err_min > 0) & (gap <= 0.)
        sub_ids = torch.nonzero(suboptimal, as_tuple=False).flatten()
        if sub_ids.numel():
            sub_ids = sub_ids[torch.argsort(gap[sub_ids])[:take]]
        chosen = sub_ids
        if chosen.numel() < take:
            zero_ids = torch.nonzero(err_min == 0, as_tuple=False).flatten()
            zero_ids = zero_ids[torch.argsort(min_margin[zero_ids])]
            chosen = torch.cat((chosen, zero_ids[:take - chosen.numel()]))
        return chosen, {
            'pool_frames': int(batch), 'selected_frames': int(chosen.numel()),
            'suboptimal_pool': int(suboptimal.sum()), 'suboptimal_selected': int(min(suboptimal.sum().item(), take)),
            'zero_error_edge_fill': int(max(0, chosen.numel() - min(suboptimal.sum().item(), take))),
            'strictly_excluded_ml_noise': int(noise.sum()), 'eligible_pool': int((suboptimal | (err_min == 0)).sum()),
        }


def train_sync_variant(variant: str, geo: dict, *, steps: int, device: torch.device,
                       warm_start: tuple[torch.nn.Module, torch.nn.Module] | None = None,
                       return_model: bool = False):
    point = {'N': 1296, 'R': .5, 'rw': 9, 'snr': 7.0}
    if warm_start is None:
        params = load_v13_params(point)
        model = v4.warm(params, device).train()
    else:
        model = copy.deepcopy(warm_start[0]).to(device).train()
    with torch.no_grad():
        model.sig_traj_b.fill_(math.log(1e-12))
    extras = None if variant == 'S0' else SyncProbeExtras(variant).to(device)
    if variant == 'P1' and extras is not None and warm_start is not None and warm_start[1] is not None:
        with torch.no_grad():
            extras.sigma_em_raw.copy_(warm_start[1].sigma_em_raw)
    params_all = list(model.parameters()) + ([] if extras is None else list(extras.parameters()))
    optimizer = torch.optim.Adam(params_all, lr=3e-4, fused=(device.type == 'cuda'), weight_decay=0.)
    data_gen = torch.Generator(device=device).manual_seed(SEED_TRAIN + 17)
    init_gen = torch.Generator(device=device).manual_seed(SEED_TRAIN + 31)
    losses, mining, started = [], [], time.perf_counter()
    b_train = 24
    for step in range(steps):
        segment = 'mid' if step % 2 == 0 else 'high'
        bounds = (6.2, 7.25) if segment == 'mid' else (7.25, 7.6)
        pick = int(torch.randint(len(geo['idx']), (), device=device, generator=data_gen).item())
        idx, rowcols, w_m, log_d, d = (geo[name][pick] for name in ('idx', 'rowcols', 'w_m', 'log_d', 'd'))
        if variant in ('M1', 'P1', 'P2', 'M2', 'M3'):
            pool_n = 192 if segment == 'mid' else 256
            for attempt in range(8):
                pool = make_training_batch(idx, geo['k'], geo['n'], pool_n, segment, device, data_gen, bounds)
                chosen, receipt = _screen_m1(model, extras, variant, pool, idx, rowcols, w_m, log_d, d,
                                             init_gen, b_train)
                receipt['attempt'] = attempt + 1
                mining.append(receipt)
                if chosen.numel():
                    break
            if not chosen.numel():
                continue
            data = tuple(t.index_select(0, chosen) for t in pool)
        else:
            data = make_training_batch(idx, geo['k'], geo['n'], b_train, segment, device, data_gen, bounds)
        collect = 10 if variant == 'S0' else 4
        optimizer.zero_grad(set_to_none=True)
        terminal, trace = _sync_batch(model, extras, variant, data, idx, rowcols, w_m, log_d, d,
                                      collect=collect, checkpoint=True, generator=init_gen,
                                      structured=variant in ('M1', 'P1', 'P2', 'M2', 'M3'))
        if variant == 'S0':
            lo, hi = bounds
            strata = (((data[3][:, 0] - lo) / (hi - lo) * 4).long()).clamp(0, 3)
            loss = v4.ensemble_loss(trace, data[2], data[1], idx, strata, segment, geo['k'])
        else:
            loss = _m1_sync_loss(trace, data[2])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params_all, 5.)
        optimizer.step()
        losses.append(float(loss.detach().item()))
        if step == 0 or (step + 1) % 25 == 0 or step + 1 == steps:
            print(f'{variant} train {step + 1}/{steps} loss={losses[-1]:.4f}', flush=True)
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    trained = v4.params_from_model(model.eval())
    trained['sig_traj_b'] = 0.
    receipt = {'requested_updates': steps, 'optimizer_updates': len(losses), 'training_batch': b_train,
               'training_snr_db': [6.2, 7.6], 'seconds': time.perf_counter() - started,
               'first_loss': losses[0] if losses else None, 'last_loss': losses[-1] if losses else None,
               'loss_samples': losses[::max(1, len(losses) // 10)] if losses else []}
    if mining:
        receipt['ohfm'] = {
            'pool_mid': 192, 'pool_high': 256, 'selected_batch': b_train,
            'suboptimal_selected_total': sum(x['suboptimal_selected'] for x in mining),
            'zero_error_edge_fill_total': sum(x['zero_error_edge_fill'] for x in mining),
            'strictly_excluded_ml_noise_total': sum(x['strictly_excluded_ml_noise'] for x in mining),
            'screen_attempts': len(mining),
        }
    if variant == 'S0':
        return (trained, None, receipt, model.eval()) if return_model else (trained, None, receipt)
    return ((trained, extras.eval(), receipt, model.eval()) if return_model
            else (trained, extras.eval(), receipt))


class KInfoHUBO(torch.nn.Module):
    """K-dimensional exact 16-QAM HUBO unfolding; parity spins are eliminated, not iterated."""
    def __init__(self, variant: str, steps: int = 50):
        super().__init__()
        self.variant, self.steps = variant, steps
        ramp = torch.linspace(0., 1., steps)
        self.step_raw = torch.nn.Parameter(_inverse_softplus(torch.full((steps,), .025)))
        self.lambda_raw = torch.nn.Parameter(_inverse_softplus(torch.full((steps,), .30)))
        self.gamma_raw = torch.nn.Parameter(_inverse_sigmoid(torch.full((steps,), .4)))
        self.noise_raw = torch.nn.Parameter(_inverse_softplus(.01 * (1. - ramp) + .001))
        self.inertia_raw = torch.nn.Parameter(_inverse_sigmoid(torch.full((steps,), .7)))
        self.pump_raw = torch.nn.Parameter(_inverse_sigmoid(.1 + .88 * ramp))
        self.delta_raw = torch.nn.Parameter(_inverse_softplus(torch.tensor(1.2)))
        self.chaos_raw = torch.nn.Parameter(_inverse_softplus(torch.full((steps,), .06)))

    def force(self, spin, ell, idx, e_m, t):
        b, states, k = spin.shape
        n = ell.shape[1] * 2
        bs = b * states
        z = spin.reshape(bs, k)
        m, width = idx.shape
        mask = idx < k
        rowvars = torch.where(mask, idx, torch.full_like(idx, k))
        padded = torch.cat((z, torch.ones((bs, 1), device=z.device, dtype=z.dtype)), -1)
        row = padded[:, rowvars]
        row = torch.where(mask[None], row, torch.ones_like(row))
        parity = row.prod(-1)
        full = torch.cat((z, parity), -1)
        ell_rep = ell.repeat_interleave(states, 0)
        e0, e1, e2, e3 = (ell_rep[..., i] for i in range(4))
        a0, a1 = .25 * (e0 + e1 - e2 - e3), .25 * (e0 - e1 + e2 - e3)
        a01 = .25 * (e0 - e1 - e2 + e3)
        gfull = torch.empty_like(full)
        gfull[:, 0::2] = -(a0 + a01 * full[:, 1::2])
        gfull[:, 1::2] = -(a1 + a01 * full[:, 0::2])
        left = torch.cat((torch.ones_like(row[..., :1]), torch.cumprod(row, -1)[..., :-1]), -1)
        rev = torch.flip(row, (-1,))
        suff = torch.flip(torch.cumprod(rev, -1), (-1,))
        right = torch.cat((suff[..., 1:], torch.ones_like(suff[..., :1])), -1)
        exclude = left * right * mask[None]
        gpar = gfull[:, k:].reshape(b, states, m)
        weights = e_m.reshape(b * states, m)
        edge_grad = gpar.reshape(bs, m, 1) * weights[..., None] * exclude
        flat = rowvars.reshape(-1)
        grad_info = gfull[:, :k].new_zeros((bs, k + 1)).index_add(
            1, flat, edge_grad.reshape(bs, -1))[:, :k]
        gamma = torch.sigmoid(self.gamma_raw[t])
        power_edge = (F.softplus(self.lambda_raw[t]) * gpar.reshape(bs, m, 1) * weights[..., None]
                      * torch.sign(exclude) * (exclude.abs() + 1e-5).pow(gamma) * mask[None])
        grad_power = gfull[:, :k].new_zeros((bs, k + 1)).index_add(
            1, flat, power_edge.reshape(bs, -1))[:, :k]
        force = -(gfull[:, :k] + grad_info + grad_power).reshape(b, states, k)
        frustration = (.5 * (1. + torch.tanh(gpar * parity.reshape(b, states, m)))).clamp(0., 1.)
        return force, frustration

    def forward(self, llr, ell, info, idx, *, generator, checkpoint=False, collect=False):
        b, n = llr.shape
        k, states = info.shape[-1], STATES
        x = (.08 * llr[:, None, :k] + .25 * torch.randn((b, states, k), device=llr.device,
                                                       generator=generator))
        if self.variant in ('M4a_bSB', 'M4a_dSB'):
            x = x.clamp(-.9, .9)
        momentum = torch.zeros_like(x)
        e_m = torch.ones((b, states, idx.shape[0]), device=llr.device)
        history = []
        for t in range(self.steps):
            noise = torch.randn(x.shape, device=llr.device, generator=generator)
            fn = lambda a, v, em, z, step=t: self._step(step, a, v, em, z, ell, idx)
            if checkpoint and torch.is_grad_enabled():
                x, momentum, e_m = checkpoint_fn(fn, x, momentum, e_m, noise, use_reentrant=False)
            else:
                x, momentum, e_m = self._step(t, x, momentum, e_m, noise, ell, idx)
            if collect:
                history.append(x)
        return x, history

    def _step(self, t, x, momentum, e_m, noise, ell, idx):
        if self.variant == 'M4a_dSB':
            spin, derivative = x + (torch.sign(x) - x).detach(), torch.ones_like(x)
        elif self.variant == 'M4a_bSB':
            spin, derivative = x.clamp(-.999, .999), torch.ones_like(x)
        else:
            w = torch.tanh(x)
            angle = .5 * math.pi * w
            spin = torch.sin(angle)
            derivative = .5 * math.pi * (1. - w.square()) * torch.cos(angle)
        force, frustration = self.force(spin, ell, idx, e_m, t)
        force = force * derivative
        step, pump = F.softplus(self.step_raw[t]) + .002, torch.sigmoid(self.pump_raw[t])
        if self.variant in ('M4a_bSB', 'M4a_dSB'):
            delta = F.softplus(self.delta_raw) + .05
            momentum = momentum + step * (force - (delta - pump) * x) + F.softplus(self.noise_raw[t]) * noise
            raw = x + step * (1. - x.square()).clamp_min(0.) * momentum
            hit = raw.abs() > 1.
            x = raw.clamp(-1., 1.)
            momentum = torch.where(hit, torch.zeros_like(momentum), momentum)
        else:
            w = torch.tanh(x)
            angle = .5 * math.pi * w
            transverse = -(1. - pump) * torch.sin(angle) * (.5 * math.pi) * (1. - w.square())
            momentum = torch.sigmoid(self.inertia_raw[t]) * momentum + step * (force + transverse)
            momentum = momentum + F.softplus(self.noise_raw[t]) * noise
            x = (x + momentum).clamp(-8., 8.)
        eta = F.softplus(self.chaos_raw[t])
        e_m = (e_m * torch.exp(eta * (frustration - .18))).clamp(.2, 8.)
        return x, momentum, e_m


def train_khubo(variant: str, idx: torch.Tensor, *, steps: int, device: torch.device):
    model = KInfoHUBO(variant).to(device).train()
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-3, fused=(device.type == 'cuda'))
    data_gen = torch.Generator(device=device).manual_seed(SEED_TRAIN + 59)
    state_gen = torch.Generator(device=device).manual_seed(SEED_TRAIN + 61)
    losses, started = [], time.perf_counter()
    for step in range(steps):
        segment = 'mid' if step % 2 == 0 else 'high'
        bounds = (6.2, 7.25) if segment == 'mid' else (7.25, 7.6)
        llr, ell, info, _ = make_training_batch(idx, 648, 1296, 24, segment, device, data_gen, bounds)
        optimizer.zero_grad(set_to_none=True)
        terminal, _ = model(llr, ell, info, idx, generator=state_gen, checkpoint=True)
        margin = terminal * (1. - 2. * info[:, None, :])
        ber = (.75 * torch.sigmoid(-4. * margin) + .25 * torch.sigmoid(-1.5 * margin)).mean(-1)
        tau = .08
        soft_winner = -tau * torch.logsumexp(-ber / tau, dim=1) + tau * math.log(STATES)
        loss = torch.log(1e-4 + soft_winner.mean())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
        optimizer.step()
        losses.append(float(loss.detach().item()))
        if step == 0 or (step + 1) % 25 == 0 or step + 1 == steps:
            print(f'{variant} train {step + 1}/{steps} loss={losses[-1]:.4f}', flush=True)
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    model.eval()
    return model, {'requested_updates': steps, 'optimizer_updates': len(losses), 'training_batch': 24,
                   'training_snr_db': [6.2, 7.6], 'seconds': time.perf_counter() - started,
                   'first_loss': losses[0], 'last_loss': losses[-1],
                   'loss_samples': losses[::max(1, len(losses) // 10)]}


@torch.no_grad()
def decode_khubo(model: KInfoHUBO, case: dict, device: torch.device, seed: int) -> dict:
    data, point = case['data'], case['point']
    idx_np, _, _, _, snr, llr_np, info_np = data
    n, k = llr_np.shape[1], info_np.shape[1]
    llr = torch.as_tensor(llr_np, dtype=torch.float32, device=device)
    ell = v4.channel_terms(llr, snr)
    info = torch.as_tensor(info_np, dtype=torch.long, device=device)
    idx = torch.as_tensor(idx_np, dtype=torch.long, device=device)
    generator = torch.Generator(device=device).manual_seed(seed)
    started = time.perf_counter()
    terminal, history = model(llr, ell, info, idx, generator=generator, collect=True)
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    seconds = time.perf_counter() - started
    tracks = (terminal < 0.).to(torch.uint8).cpu().numpy().transpose(1, 0, 2)
    words = full_words(tracks, data)
    energies = ml_pair_energy(words, ell.cpu().numpy())
    winner = energies.argmin(0)
    pred = tracks.transpose(1, 0, 2)[np.arange(len(info_np)), winner]
    metrics = prediction_metrics(pred, case, ell.cpu().numpy())
    metrics['seconds'] = seconds
    metrics['trajectory_errors'] = [int(np.count_nonzero(tracks[s] != info_np)) for s in range(STATES)]
    metrics['diversity'] = diversity_metrics(tracks, info_np, pred)
    incumbent = np.full((len(info_np),), np.inf, dtype=np.float64)
    for state in history:
        hard = (state < 0.).to(torch.uint8).cpu().numpy()
        words_t = full_words(hard.transpose(1, 0, 2), data)
        energy_t = ml_pair_energy(words_t, ell.cpu().numpy())
        incumbent = np.minimum(incumbent, energy_t.min(0))
    terminal_min = energies.min(0)
    metrics['incumbent'] = {
        'mean_terminal_minus_incumbent': float((terminal_min - incumbent).mean()),
        'p90_terminal_minus_incumbent': float(np.quantile(terminal_min - incumbent, .9)),
        'incumbent_better_frames': int(np.count_nonzero(incumbent < terminal_min)),
    }
    return {'metrics': metrics, 'terminal': terminal.cpu().numpy().transpose(1, 0, 2),
            'tracks': tracks, 'pred': pred, 'incumbent': metrics['incumbent']}


def continuous_info_gradient(fused: np.ndarray, case: dict, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    """One exact differentiable 16-QAM energy gradient through systematic parity products."""
    data = case['data']
    idx, _, _, _, snr, llr_np, _ = data
    b, k = fused.shape
    n, m, width = llr_np.shape[1], idx.shape[0], idx.shape[1]
    llr = torch.as_tensor(llr_np, dtype=torch.float32, device=device)
    ell = v4.channel_terms(llr, snr)
    rows = torch.as_tensor(np.where(idx < k, idx, 0), dtype=torch.long, device=device)
    mask = torch.as_tensor(idx < k, dtype=torch.bool, device=device)
    x = torch.as_tensor(fused, dtype=torch.float32, device=device).requires_grad_(True)
    spin = torch.tanh(x)
    row_spin = torch.where(mask[None], spin[:, rows], torch.ones((b, m, width), device=device))
    parity_spin = row_spin.prod(-1)
    full = torch.cat((spin, parity_spin), -1)
    e0, e1, e2, e3 = (ell[..., i] for i in range(4))
    a0 = .25 * (e0 + e1 - e2 - e3)
    a1 = .25 * (e0 - e1 + e2 - e3)
    a01 = .25 * (e0 - e1 - e2 + e3)
    s0, s1 = full[:, 0::2], full[:, 1::2]
    energy = -(a0 * s0 + a1 * s1 + a01 * s0 * s1).sum(-1)
    grad = torch.autograd.grad(energy.sum(), x, create_graph=False)[0]
    return grad.detach().cpu().numpy(), energy.detach().cpu().numpy()


def run_m5(case: dict, terminals: np.ndarray, tracks: np.ndarray, device: torch.device) -> dict:
    """Independent terminal fusion plus exactly one continuous-gradient update."""
    started = time.perf_counter()
    data = case['data']
    b, k = data[6].shape
    analog = terminals.transpose(1, 0, 2) if terminals.shape[0] == STATES else terminals
    hard_tracks = tracks.transpose(1, 0, 2) if tracks.shape[0] == STATES else tracks
    exact_words = full_words(hard_tracks, data)
    ell = v4.channel_terms(torch.as_tensor(data[5]), case['point']['snr']).numpy()
    energy = ml_pair_energy(exact_words, ell)
    candidates = {f'track_{s}': analog[:, s, :] for s in range(STATES)}
    weights = {}
    for tau in (.25, .5, 1.0):
        shifted = -(energy - energy.min(axis=1, keepdims=True)) / tau
        w = np.exp(shifted - shifted.max(axis=1, keepdims=True))
        w /= w.sum(axis=1, keepdims=True)
        weights[str(tau)] = w
        candidates[f'wsum_tau_{tau}'] = np.einsum('bs,bsk->bk', w, analog)
    candidates['u_sum'] = analog.sum(axis=1)
    candidates['wtanh'] = np.einsum('bs,bsk->bk', weights['0.5'], np.tanh(.5 * analog))
    candidates['sign_weighted'] = np.einsum(
        'bs,bsk->bk', weights['0.5'], np.sign(analog) * np.abs(analog).clip(max=1.0))
    candidates['median'] = np.median(analog, axis=1)
    majority_bits = (hard_tracks.mean(axis=1) >= .5).astype(np.uint8)
    candidates['majority'] = 1.0 - 2.0 * majority_bits.astype(np.float32)
    fused = candidates['wsum_tau_0.5']
    grad, _ = continuous_info_gradient(fused, case, device)
    for eta in (.04, .08, .16):
        step = eta / (np.mean(np.abs(grad), axis=1, keepdims=True) + 1e-6)
        candidates[f'post_once_eta_{eta}'] = fused - step * grad
    scored = {}
    pred_by_name = {}
    for name, analog_candidate in candidates.items():
        bits = (analog_candidate < 0.).astype(np.uint8)
        e = ml_pair_energy(full_words(bits, data), ell)
        errors = np.count_nonzero(bits != data[6], axis=1).sum()
        scored[name] = {'errors': int(errors), 'score': eq8_score(int(errors), b, k), 'seconds': 0.0}
        pred_by_name[name] = bits
    names = list(scored)
    energy_candidates = np.stack([ml_pair_energy(full_words(pred_by_name[name], data), ell) for name in names], axis=1)
    winner = energy_candidates.argmin(axis=1)
    selected = np.stack([pred_by_name[name] for name in names], axis=1)[np.arange(b), winner]
    final_errors = int(np.count_nonzero(selected != data[6]))
    selected_metrics = prediction_metrics(selected, case, ell)
    scored['best_candidate'] = {'errors': final_errors, 'score': eq8_score(final_errors, b, k),
                                'ml_upper_score': selected_metrics['ml_upper_score'],
                                'suboptimal_frames': selected_metrics['suboptimal_frames'],
                                'suboptimal_share_of_error_frames': selected_metrics['suboptimal_share_of_error_frames'],
                                'seconds': 0.0,
                                'choice_counts': {name: int(np.count_nonzero(np.array(names)[winner] == name)) for name in names}}
    elapsed = time.perf_counter() - started
    for row in scored.values():
        row['seconds'] = elapsed
    return {'candidates': scored, 'one_update_only': True, 'seconds': elapsed,
            'post_gradient_mean_abs': float(np.abs(grad).mean())}


def load_v13_params(point: dict) -> dict:
    n, k = point['N'], round(point['N'] * point['R'])
    return v4.load_bucket(WEIGHTS / 'params_v13.json', n, k, point['rw'], point['snr'])


def eval_rust_baselines(case: dict, v12_panel: TapTracePanel, v13_panel: V13TracePanel,
                        v12_selection: dict) -> dict:
    point = case['point']
    route = qi.choose_config(point['N'], round(point['N'] * point['R']), point['rw'], point['snr'])
    p12, paired, mode, spread = t23.bank_of(v12_selection, route)
    started = time.perf_counter()
    out12, tracks12, pred12 = v12_panel.evaluate(case, p12, paired, mode, spread)
    seconds12 = time.perf_counter() - started
    p13 = load_v13_params(point)
    started = time.perf_counter()
    out13, tracks13, pred13, terminal13 = v13_panel.evaluate(case, v4.encode_bucket(p13))
    seconds13 = time.perf_counter() - started
    llr = torch.as_tensor(case['data'][5])
    ell = v4.channel_terms(llr, point['snr']).numpy()
    result = {}
    for name, pred, tracks, out, seconds in (
        ('v12', pred12, tracks12, out12, seconds12),
        ('v13', pred13, tracks13, out13, seconds13),
    ):
        metrics = prediction_metrics(pred, case, ell)
        if metrics['errors'] != int(out[0]):
            raise RuntimeError(f"{name} panel error count disagrees with decoded word on {point}")
        metrics['seconds'] = seconds
        metrics['trajectory_errors'] = [int(x) for x in out[1:1 + STATES]]
        metrics['_tracks'] = tracks
        metrics['_decoded'] = pred
        result[name] = metrics
    result['_terminal_v13'] = terminal13
    result['_params_v13'] = p13
    return result


def diversity_metrics(tracks: np.ndarray, truth: np.ndarray, decoded: np.ndarray) -> dict:
    track_by_frame = tracks.transpose(1, 0, 2)
    packed = np.packbits(track_by_frame, axis=-1)
    unique = np.fromiter((np.unique(row, axis=0).shape[0] for row in packed), dtype=np.int64, count=len(packed))
    any_track_success = np.any(np.all(track_by_frame == truth[:, None, :], axis=-1), axis=1)
    decoded_success = np.all(decoded == truth, axis=1)
    return {
        'distinct_codewords_mean': float(unique.mean()),
        'single_track_success_frames': int(any_track_success.sum()),
        'single_track_success_but_ensemble_failed_frames': int(np.count_nonzero(any_track_success & ~decoded_success)),
    }


def write_json(path: pathlib.Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def run_part_a(specs: list[dict], root: pathlib.Path, skip_bp: bool, result: dict) -> list[dict]:
    rows = []
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    selection = t23.v12_selection()
    with tempfile.TemporaryDirectory(prefix='task25-probe-', ignore_cleanup_errors=True) as temp:
        tmp = pathlib.Path(temp)
        builder = LowFour(tmp)
        (tmp / 'v12').mkdir()
        (tmp / 'v13').mkdir()
        v12_panel = TapTracePanel(tmp / 'v12')
        v13_panel = V13TracePanel(tmp / 'v13')
        for index, point in enumerate(specs):
            case = make_case(point, SEED_A, builder)
            base = eval_rust_baselines(case, v12_panel, v13_panel, selection)
            row = {'point': point, 'v12': {k: v for k, v in base['v12'].items() if not k.startswith('_')},
                   'v13': {k: v for k, v in base['v13'].items() if not k.startswith('_')}}
            llr = torch.as_tensor(case['data'][5], device=device)
            ell = v4.channel_terms(llr, point['snr']).cpu().numpy()
            if not skip_bp:
                for name, iterations, damping in (('jBP50', 50, 0.0), ('djBP500', 500, 0.5)):
                    pred, seconds = joint_bp(case, iterations, damping, device)
                    row[name] = prediction_metrics(pred, case, ell)
                    row[name]['seconds'] = seconds
            if point['R'] == 0.5 and point['rw'] == 9 and (
                (point['N'] == 1296 and point['snr'] in (6.5, 7.2, 8.0)) or
                (point['N'] == 648 and point['snr'] == 8.0)
            ):
                tracks = base['v13']['_tracks']
                row['v13_diversity'] = diversity_metrics(tracks, case['data'][6], base['v13']['_decoded'])
                terminal = base['_terminal_v13']
                beta = float(np.asarray(base['_params_v13']['beta'])[-1])
                row['v13_state_diagnostics'] = {
                    'terminal_abs_mean': float(np.abs(terminal).mean()),
                    'tanh_saturation_fraction_gt_0p99': float((np.abs(np.tanh(beta * terminal)) > .99).mean()),
                    'beta_step49': beta,
                    'sig_traj_b': float(base['_params_v13']['sig_traj_b']),
                }
            rows.append(row)
            result['part_a'] = rows
            write_json(root / 'task25_probe.json', result)
            print(f"A {index + 1}/{len(specs)} N={point['N']} R={point['R']:.4g} rw{point['rw']} "
                  f"{point['snr']:.2f} dB: v12={row['v12']['errors']} v13={row['v13']['errors']} "
                  f"jBP={row.get('jBP50', {}).get('errors', '-')} djBP={row.get('djBP500', {}).get('errors', '-')}",
                  flush=True)
            del case, base, llr, ell
            if device.type == 'cuda':
                torch.cuda.empty_cache()
    return rows


def _public_metrics(metrics: dict) -> dict:
    return {key: value for key, value in metrics.items() if not key.startswith('_')}


def _single_core_estimates(models: dict[str, KSpinUnfold], builder: LowFour, device: torch.device) -> dict:
    point = {'N': 3888, 'R': .5, 'rw': 9, 'snr': 7.2}
    case = make_case(point, SEED_B + 99, builder, frames=8)
    result = {'method': 'single-thread PyTorch B=8 timing linearly scaled to B=500; not a Rust-port measurement',
              'sample_frames': 8, 'target_frames': 500, 'point': point, 'models': {}}
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        for name, model in models.items():
            cpu_model = KSpinUnfold(name)
            cpu_model.load_state_dict(model.state_dict())
            cpu_model.eval()
            measured = decode_kspin(cpu_model, case, torch.device('cpu'), SEED_B + 100)
            seconds = measured['metrics']['seconds']
            result['models'][name] = {
                'measured_seconds_B8': seconds,
                'linear_estimate_seconds_B500': seconds * 500. / 8.,
            }
            del cpu_model, measured
    finally:
        torch.set_num_threads(previous_threads)
    return result


def _runtime_estimate(sync_models: dict[str, tuple[dict, torch.nn.Module | None]],
                      builder: LowFour) -> dict:
    """Calibrate a one-core local estimate against the recorded v12/v13 multipliers."""
    point = {'N': 3888, 'R': .5, 'rw': 9, 'snr': 7.2}
    case = make_case(point, SEED_B + 99, builder, frames=8)
    v12_local, v12_online = 1.14, 23.8
    v13_local, v13_online = 2.91, 69.5
    result = {
        'method': 'single-core PyTorch B=8 measurement, B=500 linear scaling, calibrated by recorded v12/v13 local-to-online multipliers; not a Rust benchmark',
        'point': point, 'sample_frames': 8, 'target_frames': 500,
        'reference_multipliers': {
            'v12': {'local_seconds': v12_local, 'online_seconds': v12_online,
                    'ratio': v12_online / v12_local},
            'v13': {'local_seconds': v13_local, 'online_seconds': v13_online,
                    'ratio': v13_online / v13_local},
        },
        'models': {}, 'target_online_seconds': 50.0,
    }
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        for name, (params, extras) in sync_models.items():
            cpu_extras = None if extras is None else copy.deepcopy(extras).cpu().eval()
            measured = decode_sync(case, params, torch.device('cpu'), frame_chunk=8,
                                   variant=name, extras=cpu_extras,
                                   structured_initial=name in ('M1', 'P1', 'P2'),
                                   seed=SEED_B + 100)
            local_b8 = measured['metrics']['seconds']
            local_b500 = local_b8 * 500. / 8.
            online_v12 = local_b500 / v12_local * v12_online
            online_v13 = local_b500 / v13_local * v13_online
            result['models'][name] = {
                'measured_seconds_B8': local_b8,
                'local_estimate_seconds_B500': local_b500,
                'online_estimate_v12_calibration_seconds': online_v12,
                'online_estimate_v13_calibration_seconds': online_v13,
                'online_peak_estimate_seconds': max(online_v12, online_v13),
                'under_50s_target': max(online_v12, online_v13) < 50.0,
            }
            del cpu_extras, measured
    finally:
        torch.set_num_threads(old_threads)
    result['winner_by_online_peak'] = min(
        result['models'], key=lambda name: result['models'][name]['online_peak_estimate_seconds'])
    return result


def legacy_run_part_b(args, payload: dict) -> dict:
    specs = core_specs()
    steps = int(args.training_steps)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    variants = ('S0', 'M1', 'M2', 'M3', 'M4a_bSB', 'M4a_dSB', 'M4b_LQA')
    payload['status'] = 'part_b_running'
    payload['panel_scope']['part_b_points'] = len(specs)
    payload['panel_scope']['part_b_note'] = (
        'Nine unseen synthetic points, B=500, seed 20261203. Every learned architecture is trained on '
        'N=1296 rw9 mid and high SNR data with the same Adam update budget.'
    )
    prior = payload.get('part_b', {})
    prior_points = prior.get('points', []) if isinstance(prior, dict) else []
    points_match = len(prior_points) == len(specs) and all(
        prior_points[i].get('point') == point for i, point in enumerate(specs))
    payload['part_b'] = {
        'status': 'running', 'training_steps_per_variant': steps, 'training_batch': 32,
        'variants': list(variants), 'training': prior.get('training', {}) if isinstance(prior, dict) else {},
        'points': prior_points if points_match else [],
        'constraints': {
            'synchronous_full_vector_updates': True, 'iterations': 50, 'independent_trajectories': 6,
            'shared_formula_and_parameter_tables': True, 'per_edge_state': False,
            'bp_or_min_sum_in_architectures': False, 'synthetic_only': True,
        },
    }
    with tempfile.TemporaryDirectory(prefix='task25-part-b-', ignore_cleanup_errors=True) as temp:
        tmp = pathlib.Path(temp)
        builder = LowFour(tmp)
        (tmp / 'v12').mkdir()
        (tmp / 'v13').mkdir()
        v12_panel, v13_panel = TapTracePanel(tmp / 'v12'), V13TracePanel(tmp / 'v13')
        selection = t23.v12_selection()
        cases = []
        for i, point in enumerate(specs):
            case = make_case(point, SEED_B, builder)
            cases.append(case)
            if points_match:
                print(f"B baseline {i + 1}/{len(specs)} reused from persisted synthetic panel", flush=True)
                continue
            baseline = eval_rust_baselines(case, v12_panel, v13_panel, selection)
            llr = torch.as_tensor(case['data'][5], dtype=torch.float32, device=device)
            ell = v4.channel_terms(llr, point['snr'])
            jbp, jbp_seconds = joint_bp(case, 50, 0., device)
            jbp_metrics = prediction_metrics(jbp, case, ell.cpu().numpy())
            jbp_metrics['seconds'] = jbp_seconds
            payload['part_b']['points'].append({
                'point': point,
                'baselines': {
                    'v12': _public_metrics(baseline['v12']),
                    'v13': _public_metrics(baseline['v13']),
                    'jBP50': jbp_metrics,
                },
                'models': {},
            })
            print(f"B baseline {i + 1}/{len(specs)} N={point['N']} rw{point['rw']} {point['snr']:.2f} dB",
                  flush=True)
            write_json(WEIGHTS / 'task25_probe.json', payload)
            del baseline, llr, ell, jbp
            if device.type == 'cuda':
                torch.cuda.empty_cache()

        train_rng = np.random.default_rng(SEED_TRAIN)
        train_idx_np, _, _, _ = topology((1296, 648, 'rw9'), train_rng, builder, False)
        train_idx = torch.as_tensor(train_idx_np, dtype=torch.long, device=device)
        best_errors, best_name, best_outputs = None, None, None
        cpu_models: dict[str, KSpinUnfold] = {}
        for variant in variants:
            print(f"B training {variant}: {steps} Adam updates", flush=True)
            model, receipt = train_kspin(variant, train_idx, steps=steps, device=device)
            payload['part_b']['training'][variant] = receipt
            cpu_models[variant] = model
            write_json(WEIGHTS / 'task25_probe.json', payload)
            outputs = []
            aggregate_errors = 0
            for i, (case, row) in enumerate(zip(cases, payload['part_b']['points'], strict=True)):
                evaluated = decode_kspin(model, case, device, SEED_B + i * 7919)
                metrics = evaluated['metrics']
                baselines = row['baselines']
                evaluated_row = {
                    key: value for key, value in metrics.items()
                }
                evaluated_row['score_delta_vs'] = {
                    name: metrics['score'] - baselines[name]['score'] for name in ('v12', 'v13', 'jBP50')
                }
                evaluated_row['error_delta_vs'] = {
                    name: metrics['errors'] - baselines[name]['errors'] for name in ('v12', 'v13', 'jBP50')
                }
                if 'incumbent' in evaluated:
                    evaluated_row['incumbent'] = evaluated['incumbent']
                row['models'][variant] = evaluated_row
                outputs.append({'terminal': evaluated['terminal'], 'tracks': evaluated['tracks']})
                aggregate_errors += metrics['errors']
                print(f"B {variant} point {i + 1}/{len(specs)} errors={metrics['errors']} "
                      f"score={metrics['score']:.3f} elapsed={metrics['seconds']:.2f}s", flush=True)
                write_json(WEIGHTS / 'task25_probe.json', payload)
                del evaluated
                if device.type == 'cuda':
                    torch.cuda.empty_cache()
            if best_errors is None or aggregate_errors < best_errors:
                best_errors, best_name, best_outputs = aggregate_errors, variant, outputs
            payload['part_b']['best_by_total_errors'] = {'variant': best_name, 'errors': best_errors}
            write_json(WEIGHTS / 'task25_probe.json', payload)
            del model
            if device.type == 'cuda':
                torch.cuda.empty_cache()

        print(f'B M5 single-update evaluation using {best_name}', flush=True)
        for i, (case, row, output) in enumerate(zip(cases, payload['part_b']['points'], best_outputs, strict=True)):
            m5 = run_m5(case, output['terminal'], output['tracks'], device)
            row['M5'] = m5
            row['M5']['best_model'] = best_name
            row['M5']['score_delta_vs_best_model'] = (
                m5['candidates']['best_candidate']['score'] - row['models'][best_name]['score'])
            write_json(WEIGHTS / 'task25_probe.json', payload)
            print(f"B M5 {i + 1}/{len(specs)} best-candidate-errors="
                  f"{m5['candidates']['best_candidate']['errors']}", flush=True)

        payload['part_b']['cpu_single_core_equivalent'] = _single_core_estimates(cpu_models, builder, device)
        payload['part_b']['best_by_total_errors'] = {
            'variant': best_name, 'errors': best_errors,
            'error_rate': best_errors / sum(x['point']['N'] * x['point']['R'] * BATCH_EVAL
                                             for x in payload['part_b']['points']),
        }
        payload['part_b']['status'] = 'complete'
        write_json(WEIGHTS / 'task25_probe.json', payload)
    payload['status'] = 'part_b_complete'
    write_json(WEIGHTS / 'task25_probe.json', payload)
    return payload['part_b']


def legacy_corrected_run_part_b(args, payload: dict) -> dict:
    specs = core_specs()
    steps = int(args.training_steps)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    variants = ('S0', 'M1', 'M2', 'M3', 'M4a_bSB', 'M4a_dSB', 'M4b_LQA')
    old = payload.get('part_b', {})
    old_points = old.get('points', []) if isinstance(old, dict) else []
    old_gate = old.get('pretraining_gate', {}) if isinstance(old, dict) else {}
    old_by_key = {
        (r['point']['N'], round(r['point']['R'], 8), r['point']['rw'], round(r['point']['snr'], 3)): r
        for r in old_points
    }
    payload['status'] = 'part_b_running'
    payload['panel_scope']['part_b_points'] = len(specs)
    payload['panel_scope']['part_b_note'] = (
        'Seven in-distribution synthetic points, B=500, seed 20261203. S0-M3 use the K-spin '
        'synchronous run_sync trunk; M4 uses an independent K-dimensional exact 16-QAM HUBO.'
    )
    part_b = {
        'status': 'baselines_running', 'training_steps_per_variant': steps, 'training_batch': 24,
        'variants': list(variants), 'training': {}, 'points': [],
        'constraints': {
            'synchronous_full_vector_updates': True, 'iterations': 50, 'independent_trajectories': 6,
            'shared_formula_and_parameter_tables': True, 'per_edge_state': False,
            'bp_or_min_sum_in_architectures': False, 'synthetic_only': True,
            's0_m1_m2_m3_state_dimension': 'K information spins after H=[P|I] elimination',
            'm4_state_dimension': 'K information spins with exact parity products in the HUBO energy',
        },
        'pretraining_gate': {},
    }
    payload['part_b'] = part_b
    with tempfile.TemporaryDirectory(prefix='task25-corrected-b-', ignore_cleanup_errors=True) as temp:
        tmp = pathlib.Path(temp)
        builder = LowFour(tmp)
        missing_rust = any((p['N'], round(p['R'], 8), p['rw'], round(p['snr'], 3)) not in old_by_key
                           for p in specs)
        if missing_rust:
            (tmp / 'v12').mkdir()
            (tmp / 'v13').mkdir()
            v12_panel, v13_panel = TapTracePanel(tmp / 'v12'), V13TracePanel(tmp / 'v13')
            selection = t23.v12_selection()
        else:
            v12_panel = v13_panel = selection = None
        cases = []
        for i, point in enumerate(specs):
            case = make_case(point, SEED_B, builder)
            cases.append(case)
            key = (point['N'], round(point['R'], 8), point['rw'], round(point['snr'], 3))
            previous = old_by_key.get(key)
            if previous is None:
                rust = eval_rust_baselines(case, v12_panel, v13_panel, selection)
                base = {'v12': _public_metrics(rust['v12']), 'v13': _public_metrics(rust['v13'])}
            else:
                base = {'v12': previous['baselines']['v12'], 'v13': previous['baselines']['v13']}
            llr = torch.as_tensor(case['data'][5], dtype=torch.float32, device=device)
            ell = v4.channel_terms(llr, point['snr'])
            if previous is not None and all(name in previous['baselines'] for name in ('jBP50', 'djBP500')):
                bp_rows = {name: previous['baselines'][name] for name in ('jBP50', 'djBP500')}
            else:
                bp_rows = {}
                for name, iterations, damping in (('jBP50', 50, 0.), ('djBP500', 500, .5)):
                    pred, seconds = joint_bp(case, iterations, damping, device)
                    metric = prediction_metrics(pred, case, ell.cpu().numpy())
                    metric['seconds'] = seconds
                    bp_rows[name] = metric
            point_row = {'point': point, 'baselines': {**base, **bp_rows}, 'models': {}}
            part_b['points'].append(point_row)
            print(f"B baselines {i + 1}/{len(specs)} N={point['N']} rw{point['rw']} {point['snr']:.2f} "
                  f"v12={base['v12']['errors']} v13={base['v13']['errors']} "
                  f"jBP={bp_rows['jBP50']['errors']} djBP={bp_rows['djBP500']['errors']}", flush=True)
            write_json(WEIGHTS / 'task25_probe.json', payload)
            del llr, ell
            if device.type == 'cuda':
                torch.cuda.empty_cache()

        # The frozen synchronous gate is checked before any training work is spent.
        reusable_gate = bool(old_gate.get('passed')) and all(
            key in old_by_key and 'S0_frozen' in old_by_key[key]
            for key in ((p['N'], round(p['R'], 8), p['rw'], round(p['snr'], 3)) for p in specs))
        if reusable_gate:
            for i, point in enumerate(specs):
                key = (point['N'], round(point['R'], 8), point['rw'], round(point['snr'], 3))
                part_b['points'][i]['S0_frozen'] = old_by_key[key]['S0_frozen']
            checks = old_gate
            print('B S0 frozen gate reused from persisted same-seed panel', flush=True)
        else:
            frozen_params = load_v13_params({'N': 1296, 'R': .5, 'rw': 9, 'snr': 7.0})
            frozen_params['sig_traj_b'] = 0.
            for i, case in enumerate(cases):
                out = decode_sync(case, frozen_params, device, seed=SEED_B + i * 7919)
                metrics = out['metrics']
                part_b['points'][i]['S0_frozen'] = metrics
                print(f"B S0 frozen {i + 1}/{len(cases)} score={metrics['score']:.3f}", flush=True)
            checks = {
                'N1296_rw9_7p2_score': part_b['points'][1]['S0_frozen']['score'],
                'N1296_rw9_8p0_score': part_b['points'][2]['S0_frozen']['score'],
            }
            checks['passed'] = checks['N1296_rw9_7p2_score'] >= 22. and checks['N1296_rw9_8p0_score'] >= 40.
            checks['thresholds'] = {'N1296_rw9_7p2_min': 22., 'N1296_rw9_8p0_min': 40.}
        part_b['pretraining_gate'] = checks
        if not checks['passed']:
            part_b['status'] = 'blocked_sync_gate'
            part_b['stop_reason'] = 'Frozen synchronous run_sync did not meet the pre-training S0 score gate.'
            write_json(WEIGHTS / 'task25_probe.json', payload)
            return part_b

        geo = _training_geometry(builder, device)
        trained_sync: dict[str, tuple[dict, SyncProbeExtras | None]] = {}
        trained_khubo: dict[str, KInfoHUBO] = {}
        outputs_by_variant = {}
        aggregate_errors = {}
        high_index = next(i for i, p in enumerate(specs) if p['N'] == 1296 and p['rw'] == 9 and p['snr'] == 8.0)
        eval_order = [high_index] + [i for i in range(len(specs)) if i != high_index]
        part_b['status'] = 'training'
        write_json(WEIGHTS / 'task25_probe.json', payload)
        for variant in variants:
            print(f'B training {variant}: {steps} Adam updates', flush=True)
            if variant in ('S0', 'M1', 'M2', 'M3'):
                params, extras, receipt = train_sync_variant(variant, geo, steps=steps, device=device)
                trained_sync[variant] = (params, extras)
            else:
                training_rng = np.random.default_rng(np.random.SeedSequence([SEED_TRAIN, 3888, 9]))
                hub_idx_np, _, _, _ = topology((1296, 648, 'rw9'), training_rng, builder, False)
                hub_idx = torch.as_tensor(hub_idx_np, dtype=torch.long, device=device)
                model, receipt = train_khubo(variant, hub_idx, steps=steps, device=device)
                trained_khubo[variant] = model
            part_b['training'][variant] = receipt
            write_json(WEIGHTS / 'task25_probe.json', payload)
            variant_outputs, errs = {}, 0
            failed_gate = None
            for point_index in eval_order:
                case = cases[point_index]
                seed = SEED_B + point_index * 7919
                if variant in trained_sync:
                    params, extras = trained_sync[variant]
                    out = decode_sync(case, params, device, variant=variant, extras=extras,
                                      structured_initial=variant in ('M1', 'M2', 'M3'), seed=seed)
                else:
                    out = decode_khubo(trained_khubo[variant], case, device, seed)
                metrics = out['metrics']
                baseline = part_b['points'][point_index]['baselines']
                metrics['score_delta_vs'] = {name: metrics['score'] - baseline[name]['score']
                                             for name in ('v12', 'v13', 'jBP50')}
                metrics['error_delta_vs'] = {name: metrics['errors'] - baseline[name]['errors']
                                             for name in ('v12', 'v13', 'jBP50')}
                metrics['score_delta_vs_ml_upper'] = metrics['score'] - metrics['ml_upper_score']
                if 'incumbent' in out:
                    metrics['incumbent'] = out['incumbent']
                part_b['points'][point_index]['models'][variant] = metrics
                variant_outputs[point_index] = {'terminal': out['terminal'], 'tracks': out['tracks']}
                errs += metrics['errors']
                print(f"B {variant} N={case['point']['N']} {case['point']['snr']:.2f} "
                      f"score={metrics['score']:.3f} errors={metrics['errors']}", flush=True)
                if point_index == high_index:
                    minimum = 40. if variant == 'S0' else 20.
                    if metrics['score'] < minimum:
                        failed_gate = {'variant': variant, 'score': metrics['score'], 'minimum': minimum,
                                       'point': case['point']}
                        break
                write_json(WEIGHTS / 'task25_probe.json', payload)
            outputs_by_variant[variant] = variant_outputs
            aggregate_errors[variant] = errs
            if failed_gate is not None:
                part_b['status'] = 'blocked_formula_gate'
                part_b['stop_reason'] = 'High-SNR formula gate failed; remaining architectures were not run.'
                part_b['failed_gate'] = failed_gate
                write_json(WEIGHTS / 'task25_probe.json', payload)
                return part_b
            if variant == 'S0':
                score72 = part_b['points'][1]['models']['S0']['score']
                score80 = part_b['points'][2]['models']['S0']['score']
                part_b['posttraining_s0_gate'] = {
                    'N1296_rw9_7p2_score': score72, 'N1296_rw9_8p0_score': score80,
                    'passed': score72 >= 22. and score80 >= 40.,
                }
                if not part_b['posttraining_s0_gate']['passed']:
                    part_b['status'] = 'blocked_formula_gate'
                    part_b['stop_reason'] = 'Trained S0 failed one of the required 7.2/8.0 dB thresholds.'
                    write_json(WEIGHTS / 'task25_probe.json', payload)
                    return part_b
            write_json(WEIGHTS / 'task25_probe.json', payload)

        best_name = min(aggregate_errors, key=aggregate_errors.get)
        best_outputs = outputs_by_variant[best_name]
        part_b['best_by_total_errors'] = {'variant': best_name, 'errors': aggregate_errors[best_name]}
        part_b['status'] = 'postprocessing'
        for i, (case, row) in enumerate(zip(cases, part_b['points'], strict=True)):
            output = best_outputs[i]
            m5 = run_m5(case, output['terminal'], output['tracks'], device)
            row['M5'] = m5
            row['M5']['best_model'] = best_name
            row['M5']['score_delta_vs_best_model'] = (
                m5['candidates']['best_candidate']['score'] - row['models'][best_name]['score'])
            row['M5']['score_delta_vs'] = {
                name: m5['candidates']['best_candidate']['score'] - row['baselines'][name]['score']
                for name in ('v12', 'v13', 'jBP50')
            }
            write_json(WEIGHTS / 'task25_probe.json', payload)

        max_case = make_case({'N': 3888, 'R': .5, 'rw': 9, 'snr': 6.5}, SEED_B + 99, builder, frames=8)
        cpu = {'method': 'one-thread PyTorch B=8 measured and linearly scaled to B=500; not native Rust',
               'point': max_case['point'], 'sample_frames': 8, 'target_frames': 500, 'models': {}}
        old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            for name in variants:
                if name in trained_sync:
                    params, extras = trained_sync[name]
                    cpu_extras = None if extras is None else copy.deepcopy(extras).cpu().eval()
                    measured = decode_sync(max_case, params, torch.device('cpu'), frame_chunk=8,
                                           variant=name, extras=cpu_extras,
                                           structured_initial=name in ('M1', 'M2', 'M3'), seed=SEED_B + 100)
                    seconds = measured['metrics']['seconds']
                else:
                    cpu_model = copy.deepcopy(trained_khubo[name]).cpu().eval()
                    measured = decode_khubo(cpu_model, max_case, torch.device('cpu'), SEED_B + 100)
                    seconds = measured['metrics']['seconds']
                cpu['models'][name] = {'measured_seconds_B8': seconds,
                                       'linear_estimate_seconds_B500': seconds * 500. / 8.}
            part_b['cpu_single_core_equivalent'] = cpu
        finally:
            torch.set_num_threads(old_threads)
        part_b['best_by_total_errors'] = {
            'variant': best_name, 'errors': aggregate_errors[best_name],
            'error_rate': aggregate_errors[best_name] / sum(
                round(p['N'] * p['R']) * BATCH_EVAL for p in specs),
        }
        part_b['status'] = 'complete'
        write_json(WEIGHTS / 'task25_probe.json', payload)
    payload['status'] = 'part_b_complete'
    write_json(WEIGHTS / 'task25_probe.json', payload)
    return part_b


def run_part_b(args, payload: dict) -> dict:
    """Run only the new P1-P4 probes while reusing the persisted comparison panel."""
    specs = core_specs()
    steps = int(args.training_steps)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    old = payload.get('part_b', {})
    old_points = old.get('points', []) if isinstance(old, dict) else []
    old_by_key = {
        (r['point']['N'], round(r['point']['R'], 8), r['point']['rw'], round(r['point']['snr'], 3)): r
        for r in old_points
    }
    required = ('v12', 'v13', 'jBP50', 'djBP500')
    for point in specs:
        key = (point['N'], round(point['R'], 8), point['rw'], round(point['snr'], 3))
        if key not in old_by_key:
            raise RuntimeError(f'missing persisted Part B baseline for {point}')
        row = old_by_key[key]
        if any(name not in row.get('baselines', {}) for name in required):
            raise RuntimeError(f'incomplete persisted baseline row for {point}')
        if any(name not in row.get('models', {}) for name in ('S0', 'M1')):
            raise RuntimeError(f'missing persisted S0/M1 row for {point}')

    part_b = copy.deepcopy(old)
    part_b.update({
        'status': 'p1_p4_running',
        'training_steps_per_variant': steps,
        'training_batch': 24,
        'variants': ['S0', 'M1', 'P1', 'P2', 'M4a_bSB', 'M4a_dSB', 'M4b_LQA'],
        'constraints': {
            'synchronous_full_vector_updates': True, 'iterations': 50,
            'independent_trajectories': 6, 'shared_formula_and_parameter_tables': True,
            'per_edge_state': False, 'bp_or_min_sum_in_architectures': False,
            'synthetic_only': True, 'p1_p2_state': 'M1 synchronous K-state plus zero/near-zero residuals',
            'p3_state': 'K information spins with exact parity products in the HUBO energy',
            'p4_postprocessing': 'one continuous ML-energy update only',
        },
        'points': [copy.deepcopy(old_by_key[(p['N'], round(p['R'], 8), p['rw'], round(p['snr'], 3))])
                   for p in specs],
        'training': copy.deepcopy(old.get('training', {})) if isinstance(old, dict) else {},
        'probe_scope': {
            'reused_persisted_baselines': True,
            'reused_points': 7,
            'reused_part_a': True,
            'new_probes': ['P1', 'P2', 'M4a_bSB', 'M4a_dSB', 'M4b_LQA', 'M5', 'runtime_estimate'],
        },
    })
    for row in part_b['points']:
        row.setdefault('models', {})
        row['ML'] = {'score': row['models']['M1']['ml_upper_score'],
                     'source': 'exact ML-noise upper bound already persisted'}
    payload['part_b'] = part_b
    payload['status'] = 'part_b_running'
    write_json(WEIGHTS / 'task25_probe.json', payload)

    with tempfile.TemporaryDirectory(prefix='task25-phase05-', ignore_cleanup_errors=True) as temp:
        builder = LowFour(pathlib.Path(temp))
        geo = _training_geometry(builder, device)
        sync_outputs: dict[str, dict[int, dict]] = {}
        sync_models: dict[str, tuple[dict, torch.nn.Module | None]] = {}

        print(f'P1/P2 warm-start reconstruction on {device}', flush=True)
        m1_params, m1_extras, m1_receipt, m1_model = train_sync_variant(
            'M1', geo, steps=steps, device=device, return_model=True)
        part_b['training']['M1_warm_start_rebuild'] = {
            **m1_receipt, 'purpose': 'internal warm start only; persisted M1 scores were not overwritten'}
        sync_models['M1'] = (m1_params, m1_extras)
        write_json(WEIGHTS / 'task25_probe.json', payload)

        # Confirm the P1 residuals are exactly zero at initialization on the required gate points.
        p1_initial_extras = SyncProbeExtras('P1').to(device).eval()
        with torch.no_grad():
            p1_initial_extras.sigma_em_raw.copy_(m1_extras.sigma_em_raw)
        gate_rows = {}
        for gate_index in (1, 2):
            case = make_case(specs[gate_index], SEED_B, builder)
            m1_gate = decode_sync(case, m1_params, device, variant='M1', extras=m1_extras,
                                  structured_initial=True, seed=SEED_B + gate_index * 7919)
            p1_gate = decode_sync(case, m1_params, device, variant='P1', extras=p1_initial_extras,
                                  structured_initial=True, seed=SEED_B + gate_index * 7919)
            gate_rows[str(specs[gate_index]['snr'])] = {
                'M1_score': m1_gate['metrics']['score'], 'P1_step0_score': p1_gate['metrics']['score'],
                'score_difference': p1_gate['metrics']['score'] - m1_gate['metrics']['score'],
                'exact_error_match': p1_gate['metrics']['errors'] == m1_gate['metrics']['errors'],
            }
        part_b['p1_step0_gate'] = {
            'points': gate_rows,
            'passed': all(abs(v['score_difference']) < 1e-8 and v['exact_error_match']
                          for v in gate_rows.values()),
        }
        del p1_initial_extras
        write_json(WEIGHTS / 'task25_probe.json', payload)

        for variant in ('P1', 'P2'):
            print(f'P1/P2 training {variant}: {steps} Adam updates', flush=True)
            params, extras, receipt, _ = train_sync_variant(
                variant, geo, steps=steps, device=device,
                warm_start=(m1_model, m1_extras), return_model=True)
            sync_models[variant] = (params, extras)
            part_b['training'][variant] = receipt
            sync_outputs[variant] = {}
            write_json(WEIGHTS / 'task25_probe.json', payload)
            for i, point in enumerate(specs):
                case = make_case(point, SEED_B, builder)
                out = decode_sync(case, params, device, variant=variant, extras=extras,
                                  structured_initial=True, seed=SEED_B + i * 7919)
                metrics = out['metrics']
                baseline = part_b['points'][i]['baselines']
                metrics['score_delta_vs'] = {name: metrics['score'] - baseline[name]['score']
                                             for name in (*required,)}
                metrics['error_delta_vs'] = {name: metrics['errors'] - baseline[name]['errors']
                                             for name in (*required,)}
                metrics['score_delta_vs_ml_upper'] = metrics['score'] - metrics['ml_upper_score']
                part_b['points'][i]['models'][variant] = metrics
                if variant == 'P2':
                    part_b['points'][i]['P2_incumbent'] = out['incumbent']
                sync_outputs[variant][i] = {'terminal': out['terminal'], 'tracks': out['tracks']}
                print(f'{variant} point {i + 1}/{len(specs)} errors={metrics["errors"]} '
                      f'score={metrics["score"]:.3f}', flush=True)
                write_json(WEIGHTS / 'task25_probe.json', payload)
                del case, out
                if device.type == 'cuda':
                    torch.cuda.empty_cache()

        # Keep M1 as a selectable P4 candidate without changing its persisted baseline metrics.
        sync_outputs['M1'] = {}
        for i, point in enumerate(specs):
            case = make_case(point, SEED_B, builder)
            out = decode_sync(case, m1_params, device, variant='M1', extras=m1_extras,
                              structured_initial=True, seed=SEED_B + i * 7919)
            sync_outputs['M1'][i] = {'terminal': out['terminal'], 'tracks': out['tracks']}
            del case, out

        p3_models = {}
        hub_rng = np.random.default_rng(np.random.SeedSequence([SEED_TRAIN, 3888, 9]))
        hub_idx_np, _, _, _ = topology((1296, 648, 'rw9'), hub_rng, builder, False)
        hub_idx = torch.as_tensor(hub_idx_np, dtype=torch.long, device=device)
        for variant in ('M4a_bSB', 'M4a_dSB', 'M4b_LQA'):
            print(f'P3 training {variant}: {steps} Adam updates', flush=True)
            model, receipt = train_khubo(variant, hub_idx, steps=steps, device=device)
            p3_models[variant] = model
            part_b['training'][variant] = receipt
            for i, point in enumerate(specs):
                case = make_case(point, SEED_B, builder)
                out = decode_khubo(model, case, device, SEED_B + i * 7919)
                metrics = out['metrics']
                baseline = part_b['points'][i]['baselines']
                metrics['score_delta_vs'] = {name: metrics['score'] - baseline[name]['score']
                                             for name in required}
                metrics['error_delta_vs'] = {name: metrics['errors'] - baseline[name]['errors']
                                             for name in required}
                metrics['score_delta_vs_ml_upper'] = metrics['score'] - metrics['ml_upper_score']
                part_b['points'][i]['models'][variant] = metrics
                print(f'{variant} point {i + 1}/{len(specs)} errors={metrics["errors"]} '
                      f'score={metrics["score"]:.3f}', flush=True)
                write_json(WEIGHTS / 'task25_probe.json', payload)
                del case, out
                if device.type == 'cuda':
                    torch.cuda.empty_cache()

        aggregate = {}
        for name in ('M1', 'P1', 'P2', 'M4a_bSB', 'M4a_dSB', 'M4b_LQA'):
            if name in ('M1',):
                aggregate[name] = sum(row['models'][name]['errors'] for row in part_b['points'])
            else:
                aggregate[name] = sum(row['models'][name]['errors'] for row in part_b['points'])
        best_sync = min(('M1', 'P1', 'P2'), key=lambda name: aggregate[name])
        part_b['best_sync_by_total_errors'] = {'variant': best_sync, 'errors': aggregate[best_sync]}
        part_b['best_by_total_errors'] = {
            'variant': min(aggregate, key=aggregate.get), 'errors': min(aggregate.values()),
            'scope': 'P1/P2/P3 plus persisted M1 comparison; M5 is reported separately',
        }

        part_b['status'] = 'postprocessing'
        for i, row in enumerate(part_b['points']):
            case = make_case(specs[i], SEED_B, builder)
            output = sync_outputs[best_sync][i]
            m5 = run_m5(case, output['terminal'], output['tracks'], device)
            row['M5'] = m5
            row['M5']['best_model'] = best_sync
            row['M5']['score_delta_vs_best_model'] = (
                m5['candidates']['best_candidate']['score'] - row['models'][best_sync]['score'])
            row['M5']['score_delta_vs'] = {
                name: m5['candidates']['best_candidate']['score'] - row['baselines'][name]['score']
                for name in required}
            write_json(WEIGHTS / 'task25_probe.json', payload)
            del case

        part_b['runtime_estimate'] = _runtime_estimate(sync_models, builder)
        part_b['cpu_single_core_equivalent'] = part_b['runtime_estimate']
        part_b['aggregate_errors'] = aggregate
        part_b['status'] = 'complete'
        payload['status'] = 'part_b_complete'
        write_json(WEIGHTS / 'task25_probe.json', payload)
    return part_b


def legacy_write_report(payload: dict, path: pathlib.Path) -> None:
    def cell(row, key):
        return row.get(key, {}).get('errors', '-')

    lines = [
        '# Task 25 Phase 0 Probe Report', '',
        f"Status: `{payload.get('status')}`. Synthetic-only; no public37 or publish artifacts were read.",
        f"Seeds: Part A `{payload['seeds']['part_a']}`, Part B `{payload['seeds']['part_b']}`, "
        f"training `{payload['seeds']['training']}`. Evaluation uses `{payload['frames_per_point']}` frames/point.", '',
        '## Part A: 24-Point Synthetic Ceiling Diagnosis', '',
        '| N | R | rw | SNR dB | v12 errors / score | v13 errors / score | jBP50 errors / score | djBP500 errors / score | ML upper score (v13) | v13 suboptimal share |',
        '|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for row in payload.get('part_a', []):
        point = row['point']
        lines.append(
            f"| {point['N']} | {point['R']:.4f} | {point['rw']} | {point['snr']:.2f} | "
            f"{row['v12']['errors']} / {row['v12']['score']:.3f} | "
            f"{row['v13']['errors']} / {row['v13']['score']:.3f} | "
            f"{cell(row, 'jBP50')} / {row.get('jBP50', {}).get('score', float('nan')):.3f} | "
            f"{cell(row, 'djBP500')} / {row.get('djBP500', {}).get('score', float('nan')):.3f} | "
            f"{row['v13']['ml_upper_score']:.3f} | {row['v13']['suboptimal_share_of_error_frames']:.3f} |"
        )
    lines += ['', 'The ML upper score counts only errors whose decoded valid codeword has exact 16-QAM likelihood energy no greater than the transmitted word. The suboptimal share is over v13 failed frames; these are finite-panel diagnostic ceilings, not proof of global decodability.', '']
    target = next((r for r in payload.get('part_a', []) if r['point'] == {'N': 648, 'R': .5, 'rw': 9, 'snr': 8.0}), None)
    lines += ['### 648 / rw9 / 8.0 dB Diagnostic', '']
    if target:
        d = target.get('v13_state_diagnostics', {})
        diversity = target.get('v13_diversity', {})
        lines.append(
            f"This fresh synthetic panel produced v12 `{target['v12']['errors']}` errors and v13 "
            f"`{target['v13']['errors']}` (not the historical held-out 3→46 comparison). v13 terminal "
            f"`|tanh(beta*x)|>0.99` saturation was `{d.get('tanh_saturation_fraction_gt_0p99', float('nan')):.6f}`, "
            f"terminal mean absolute state `{d.get('terminal_abs_mean', float('nan')):.3f}`, and mean distinct "
            f"trajectory codewords `{diversity.get('distinct_codewords_mean', float('nan')):.3f}`. "
            'These data show near-total activation saturation; the panel does not isolate saturation as the sole causal mechanism.'
        )
    else:
        lines.append('The requested point was not present in the saved Part A panel.')
    lines += ['', '### Joint BP Control', '']
    bp_rows = [r for r in payload.get('part_a', []) if 'jBP50' in r and 'djBP500' in r]
    if bp_rows:
        lines.append(
            f"The implemented joint-QAM BP diagnostic has more errors than v13 at "
            f"{sum(r['jBP50']['errors'] > r['v13']['errors'] for r in bp_rows)}/{len(bp_rows)} points; "
            'this indicates that the current BP control is not a reliable decoder ceiling. It is reported as requested but must not be used to infer the QAIA-to-BP convergence gap.'
        )

    part_b = payload.get('part_b', {})
    if isinstance(part_b, dict) and part_b.get('points'):
        lines += ['', '## Part B: Trained Synchronous HUBO Comparisons', '',
                  'All architecture variants use 50 synchronous full-vector updates, six independent trajectories, exact 16-QAM pair energy, and full H=[P|I] codeword spins. Training uses synthetic N=1296/rw9 mid and high SNR data. Each variant receives the same requested Adam-update budget; M1 uses 256/512-frame detached mining pools and a 32-frame backward subset.', '',
                  '| Variant | Adam updates | Actual updates | Train seconds | First → last loss |',
                  '|---|---:|---:|---:|---:|']
        for name, receipt in part_b.get('training', {}).items():
            lines.append(f"| {name} | {receipt['requested_updates']} | {receipt['optimizer_updates']} | {receipt['seconds']:.1f} | {receipt['first_loss']} → {receipt['last_loss']} |")
        mining = part_b.get('training', {}).get('M1', {}).get('ohfm')
        if mining:
            lines += ['', f"M1 OHFM receipts: selected {mining['suboptimal_selected_total']} suboptimal failures and {mining['zero_error_edge_fill_total']} zero-error low-margin frames; strictly excluded {mining['strictly_excluded_ml_noise_total']} ML-noise frames across {mining['screen_attempts']} pools.", '']
        names = part_b.get('variants', [])
        lines += ['', '| Point | Baseline v12 | Baseline v13 | jBP50 | ' + ' | '.join(names) + ' | M5 best |',
                  '|---|---:|---:|---:|' + '---:|' * (len(names) + 1)]
        for row in part_b['points']:
            point = row['point']
            label = f"N{point['N']} rw{point['rw']} {point['R']:.3f} @{point['snr']:.2f}"
            vals = [str(row['baselines'][name]['errors']) for name in ('v12', 'v13', 'jBP50')]
            vals.extend(str(row['models'].get(name, {}).get('errors', '-')) for name in names)
            vals.append(str(row.get('M5', {}).get('candidates', {}).get('best_candidate', {}).get('errors', '-')))
            lines.append('| ' + ' | '.join([label, *vals]) + ' |')
        lines += ['', 'Score/error differences versus each same-frame baseline are retained per point in the JSON (`score_delta_vs`, `error_delta_vs`). The table emphasizes raw bit errors for auditability; Eq. (8) score is computed per point and is 100 for zero errors.', '']
        cpu = part_b.get('cpu_single_core_equivalent', {})
        if cpu:
            lines += ['### CPU Single-Core Cost Estimate', '',
                      f"{cpu.get('method')} on {cpu.get('point')}:", '',
                      '| Variant | Measured B=8 seconds | Linear B=500 estimate |', '|---|---:|---:|']
            for name, values in cpu.get('models', {}).items():
                lines.append(f"| {name} | {values['measured_seconds_B8']:.3f} | {values['linear_estimate_seconds_B500']:.1f} |")
            lines += ['', 'These are Python/Torch operation estimates, not a native Rust-port benchmark. The <3.5 s target for N=3888/rw9/B=500 is therefore unverified; no candidate is eligible for a runtime claim until a native implementation is measured.', '']

        lines += ['## Recommendation', '']
        best = part_b.get('best_by_total_errors', {})
        lines.append(
            f"Best trained candidate on this finite panel: `{best.get('variant', 'none')}` with "
            f"`{best.get('errors', 'n/a')}` total errors across the nine points. This identifies the next architecture to investigate, not a certified Task 25 winner."
        )
        lines.append(
            'The recommended Phase 1 candidate is the best measured trained variant only if it reduces aggregate errors against both v12 and v13 without losing high-SNR points; otherwise retain S0 as the compliance reference and reject the experimental variants for deployment. The synthetic panel cannot support an online score-point projection, so certified online gain remains unestimated.'
        )
        lines.append(
            'Discard the current joint BP control as a ceiling, and do not claim the <3.5 s Rust budget from these GPU/Python measurements. M3 incumbent gaps and M5 one-update fusion are diagnostics; M5 performs exactly one continuous update and does not iterate.'
        )
    else:
        lines += ['', '## Part B', '', 'Not yet run; Part A is persisted and complete.', '']
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def refresh_part_a_bp(payload: dict) -> None:
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    rows = payload['part_a']
    payload['part_a_bp_refresh'] = {'status': 'running', 'points_total': len(rows), 'points_completed': 0}
    write_json(WEIGHTS / 'task25_probe.json', payload)
    with tempfile.TemporaryDirectory(prefix='task25-bp-refresh-', ignore_cleanup_errors=True) as temp:
        builder = LowFour(pathlib.Path(temp))
        for index, row in enumerate(rows):
            case = make_case(row['point'], SEED_A, builder)
            llr = torch.as_tensor(case['data'][5], dtype=torch.float32, device=device)
            ell = v4.channel_terms(llr, row['point']['snr'])
            for name, iterations, damping in (('jBP50', 50, 0.), ('djBP500', 500, .5)):
                pred, seconds = joint_bp(case, iterations, damping, device)
                row[name] = prediction_metrics(pred, case, ell.cpu().numpy())
                row[name]['seconds'] = seconds
            payload['part_a_bp_refresh']['points_completed'] = index + 1
            payload['part_a'] = rows
            write_json(WEIGHTS / 'task25_probe.json', payload)
            print(f"BP refresh A {index + 1}/{len(rows)} {row['point']} "
                  f"jBP50={row['jBP50']['errors']} djBP500={row['djBP500']['errors']}", flush=True)
            del case, llr, ell
            if device.type == 'cuda':
                torch.cuda.empty_cache()
    payload['part_a_bp_refresh']['status'] = 'complete'
    write_json(WEIGHTS / 'task25_probe.json', payload)


def legacy_write_report(payload: dict, path: pathlib.Path) -> None:
    lines = [
        '# Task 25 Phase 0 Probe Report', '',
        f"Status: `{payload.get('status')}`. Synthetic data only; no public37 or publish inputs were read.",
        f"Part A: seed `{payload['seeds']['part_a']}`, 24 points x 500 frames. Part B: seed `{payload['seeds']['part_b']}`, 7 points x 500 frames. Training seed `{payload['seeds']['training']}`.", '',
        '## Part A: Corrected BP and ML Diagnosis', '',
        '| N | R | rw | SNR | v12 e/score | v13 e/score | jBP50 e/score | djBP500 e/score | ML upper | v13 suboptimal share |',
        '|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for row in payload.get('part_a', []):
        p = row['point']
        lines.append(f"| {p['N']} | {p['R']:.4f} | {p['rw']} | {p['snr']:.2f} | "
                     f"{row['v12']['errors']} / {row['v12']['score']:.2f} | "
                     f"{row['v13']['errors']} / {row['v13']['score']:.2f} | "
                     f"{row.get('jBP50', {}).get('errors', '-')} / {row.get('jBP50', {}).get('score', float('nan')):.2f} | "
                     f"{row.get('djBP500', {}).get('errors', '-')} / {row.get('djBP500', {}).get('score', float('nan')):.2f} | "
                     f"{row['v13']['ml_upper_score']:.2f} | {row['v13']['suboptimal_share_of_error_frames']:.3f} |")
    target = next((r for r in payload.get('part_a', []) if r['point']['N'] == 648 and r['point']['rw'] == 9 and r['point']['snr'] == 8.0), None)
    lines += ['', 'The ML upper score counts only errors on frames where the decoder-selected valid codeword has energy no better than the transmitted word. The suboptimal share is the v13 failed-frame fraction whose exact 16-QAM energy is strictly worse than truth.', '', '### High-SNR Saturation Point', '']
    if target:
        d, div = target.get('v13_state_diagnostics', {}), target.get('v13_diversity', {})
        lines.append(f"At 648/rw9/8.0 dB on this fresh synthetic set, v12 had `{target['v12']['errors']}` errors and v13 `{target['v13']['errors']}` (the historical held-out 3→46 comparison is a different set). Terminal activation saturation `|tanh(beta*x)|>0.99` was `{d.get('tanh_saturation_fraction_gt_0p99', float('nan')):.6f}`, mean `|x|` `{d.get('terminal_abs_mean', float('nan')):.2f}`, and distinct codewords across six tracks `{div.get('distinct_codewords_mean', float('nan')):.3f}`. This supports saturation as a measured symptom, but not as a uniquely isolated cause.")
    else:
        lines.append('The requested 648/rw9/8.0 point was not present.')

    pb = payload.get('part_b', {})
    lines += ['', '## Part B: Correct K-Dimensional Synchronous Comparisons', '']
    gate = pb.get('pretraining_gate', {}) if isinstance(pb, dict) else {}
    if gate:
        lines.append(f"Frozen S0 gate before training: 1296/rw9/7.2=`{gate.get('N1296_rw9_7p2_score')}` (min 22), 8.0=`{gate.get('N1296_rw9_8p0_score')}` (min 40), passed=`{gate.get('passed')}`.")
    if isinstance(pb, dict) and pb.get('points'):
        lines += ['', 'S0/M1/M2/M3 use the K-dimensional synchronous `run_sync` state. M4a/b use K information spins with parity products eliminated into the exact 16-QAM HUBO energy. All evaluated candidates run T=50 full-vector updates and six independent trajectories with a shared parameter table. M1/M2/M3 use OHFM pools P=192 (6.2–7.25 dB) / 256 (7.25–7.6 dB), selecting 24 frames for gradients; failed ML-noise frames are excluded.', '',
                  '| Point | v12 | v13 | jBP50 | djBP500 | ML | S0 | M1 | M2 | M3 | M4a-bSB | M4a-dSB | M4b-LQA | M5 |',
                  '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for row in pb['points']:
            p = row['point']
            label = f"N{p['N']} rw{p['rw']} @{p['snr']:.2f}"
            base = row['baselines']
            ml = base['v13']['ml_upper_score']
            values = [f"{base[n]['score']:.2f}" for n in ('v12', 'v13', 'jBP50', 'djBP500')]
            values.append(f'{ml:.2f}')
            for name in pb.get('variants', []):
                metric = row['models'].get(name)
                if metric is None:
                    values.append('-')
                else:
                    delta = metric['score_delta_vs']
                    dml = metric['score_delta_vs_ml_upper']
                    values.append(f"{metric['score']:.2f} ({delta['v12']:+.1f}/{delta['v13']:+.1f}/{delta['jBP50']:+.1f}/{dml:+.1f})")
            m5 = row.get('M5', {}).get('candidates', {}).get('best_candidate')
            values.append('-' if m5 is None else f"{m5['score']:.2f} ({m5['score']-base['v13']['score']:+.1f}/{m5['score']-ml:+.1f})")
            lines.append('| ' + ' | '.join([label, *values]) + ' |')
        lines += ['', 'For each learned model, the score cell gives `score (Δv12 / Δv13 / ΔjBP50 / ΔML-upper)`; M5 shows `score (Δv13 / ΔML-upper)`. Raw errors, exact ML-noise ceilings, trajectory diversity, and per-point delta objects are in the JSON.', '', '| Variant | Adam updates requested/actual | Training seconds | First → last loss |', '|---|---:|---:|---:|']
        for name, receipt in pb.get('training', {}).items():
            lines.append(f"| {name} | {receipt['requested_updates']}/{receipt['optimizer_updates']} | {receipt['seconds']:.1f} | {receipt['first_loss']} → {receipt['last_loss']} |")
        ohfm = pb.get('training', {}).get('M1', {}).get('ohfm')
        if ohfm:
            lines += ['', f"OHFM selected {ohfm['suboptimal_selected_total']} suboptimal failures plus {ohfm['zero_error_edge_fill_total']} zero-error low-margin cases, while excluding {ohfm['strictly_excluded_ml_noise_total']} ML-noise failures across {ohfm['screen_attempts']} screens."]
        cpu = pb.get('cpu_single_core_equivalent', {})
        if cpu:
            lines += ['', '### CPU Single-Core Estimate', '', f"{cpu['method']} at `{cpu['point']}`:", '', '| Variant | B=8 measured seconds | B=500 linear estimate |', '|---|---:|---:|']
            for name, value in cpu['models'].items():
                lines.append(f"| {name} | {value['measured_seconds_B8']:.3f} | {value['linear_estimate_seconds_B500']:.1f} |")
            lines.append('These are not native Rust timings; the requested 3.5 s target remains unverified unless the scaled estimate is followed by a Rust implementation benchmark.')
        else:
            lines += ['', '### CPU Single-Core Estimate', '',
                      'Not measured: the probe was stopped after M2 showed a severe waterfall regression. The 3.5 s native Rust target is unverified; no runtime claim is made.']
        if pb.get('status') != 'complete':
            lines += ['', f"Part B stopped at `{pb.get('status')}`: {pb.get('stop_reason', pb.get('failed_gate', 'incomplete run'))}"]
        best = pb.get('best_by_total_errors', {})
        lines += ['', '### Recommendation', '']
        if best:
            lines.append(f"Best finite-panel candidate: `{best.get('variant')}` with `{best.get('errors')}` total bit errors. Recommend it only as the next Task 25 candidate if it improves aggregate score over both v12/v13 without a high-SNR regression; otherwise retain S0 as the compliance baseline.")
        elif pb.get('candidate_triage'):
            triage = pb['candidate_triage']
            lines.append(f"Recommend `{triage.get('provisional_candidate')}` only for the next bounded probe: it improved the selected rw9/rw8 waterfall points while preserving the 8.0 dB S0 score. Reject `{triage.get('rejected_candidate')}`: 1296/rw9/7.2 fell from `{triage.get('m2_7p2_score'):.2f}` S0 to `{triage.get('m2_7p2_score_after'):.2f}`. This is not a deployment recommendation; M3/M4/M5 were not run.")
        else:
            lines.append('No architecture recommendation is justified until the S0/high-SNR gate and complete panel pass.')
        lines.append('No online point gain is projected from these synthetic panels. The measured score gap to ML is finite-panel potential, not an online-score forecast. The M5 one-update method was not run in this stopped probe.')
    else:
        lines.append(f"Part B status: `{pb.get('status', 'not run')}`. {pb.get('stop_reason', '')}")
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def write_report(payload: dict, path: pathlib.Path) -> None:
    def score(row, name):
        if name == 'ML':
            return row.get('ML', {}).get('score', row['baselines']['v13']['ml_upper_score'])
        if name == 'M5':
            return row.get('M5', {}).get('candidates', {}).get('best_candidate', {}).get('score')
        return row.get('models', {}).get(name, row.get('baselines', {}).get(name, {})).get('score')

    def cell(row, name):
        value = score(row, name)
        if value is None:
            return '-'
        if name in ('S0', 'M1', 'P1', 'P2', 'M4a_bSB', 'M4a_dSB', 'M4b_LQA'):
            diversity = row.get('models', {}).get(name, {}).get('diversity', {}).get('distinct_codewords_mean')
            return f'{value:.2f} / D={diversity:.2f}' if diversity is not None else f'{value:.2f}'
        return f'{value:.2f}'

    lines = [
        '# Task 25 Phase 0.5 Probe Report', '',
        f"Status: `{payload.get('status')}`. Synthetic-only; no public37 or publish artifacts were read.",
        'Persisted Part A (24 points) and Part B baselines (v12/v13/jBP50/djBP500/ML/S0/M1) were reused; this run added P1-P4 only.', '',
        '## Part A: 24-Point Ceiling Diagnosis', '',
        '| N | R | rw | SNR | v12 e/score | v13 e/score | jBP50 e/score | djBP500 e/score | ML upper | v13 suboptimal share |',
        '|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for row in payload.get('part_a', []):
        p = row['point']
        lines.append(
            f"| {p['N']} | {p['R']:.4f} | {p['rw']} | {p['snr']:.2f} | "
            f"{row['v12']['errors']} / {row['v12']['score']:.2f} | "
            f"{row['v13']['errors']} / {row['v13']['score']:.2f} | "
            f"{row['jBP50']['errors']} / {row['jBP50']['score']:.2f} | "
            f"{row['djBP500']['errors']} / {row['djBP500']['score']:.2f} | "
            f"{row['v13']['ml_upper_score']:.2f} | {row['v13']['suboptimal_share_of_error_frames']:.3f} |")
    target = next((r for r in payload.get('part_a', [])
                   if r['point']['N'] == 648 and r['point']['rw'] == 9 and r['point']['snr'] == 8.0), None)
    if target:
        diag = target.get('v13_state_diagnostics', {})
        div = target.get('v13_diversity', {})
        lines += ['', 'At `648/rw9/8.0 dB`, the persisted diagnostic measured '
                  f"`|u| mean={diag.get('terminal_abs_mean', float('nan')):.2f}`, "
                  f"tanh saturation={diag.get('tanh_saturation_fraction_gt_0p99', float('nan')):.6f}, "
                  f"distinct_codewords_mean={div.get('distinct_codewords_mean', float('nan')):.3f}`. "
                  'This is evidence of saturation and trajectory collapse, not a claim that saturation is the only cause.', '']

    pb = payload.get('part_b', {})
    lines += ['## Part B: P1-P4 Unified Seven-Point Comparison', '',
              'Each learned cell is `Eq.(8) score / distinct_codewords_mean`; all learned candidates use six independent trajectories, one shared formula/table, and 50 synchronous full-vector updates.', '',
              '| Point | v12 | v13 | jBP50 | djBP500 | ML | S0 | M1 | P1 | P2 | P2 incumbent | M4a_bSB | M4a_dSB | M4b_LQA | M5 |',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for row in pb.get('points', []):
        p = row['point']
        inc = row.get('P2_incumbent', {})
        incumbent = '-' if not inc else f"{inc.get('incumbent_better_frames', 0)}f / Δ={inc.get('mean_terminal_minus_incumbent', 0.0):+.3f}"
        m5 = row.get('M5', {}).get('candidates', {}).get('best_candidate')
        m5_cell = '-' if m5 is None else f"{m5['score']:.2f}"
        lines.append('| ' + ' | '.join([
            f"N{p['N']} rw{p['rw']} @{p['snr']:.2f}",
            cell(row, 'v12'), cell(row, 'v13'), cell(row, 'jBP50'), cell(row, 'djBP500'), cell(row, 'ML'),
            cell(row, 'S0'), cell(row, 'M1'), cell(row, 'P1'), cell(row, 'P2'), incumbent,
            cell(row, 'M4a_bSB'), cell(row, 'M4a_dSB'), cell(row, 'M4b_LQA'), m5_cell,
        ]) + ' |')

    lines += ['', '### P1 Step-0 Gate',
              f"`passed={pb.get('p1_step0_gate', {}).get('passed')}`; P1 zero residuals were compared against the reconstructed M1 warm start at 7.2 and 8.0 dB before P1 training.", '',
              '### Training Receipts',
              '| Variant | Updates | Seconds | First loss | Last loss |',
              '|---|---:|---:|---:|---:|']
    for name in ('M1_warm_start_rebuild', 'P1', 'P2', 'M4a_bSB', 'M4a_dSB', 'M4b_LQA'):
        receipt = pb.get('training', {}).get(name)
        if receipt:
            lines.append(f"| {name} | {receipt.get('requested_updates')}/{receipt.get('optimizer_updates')} | "
                         f"{receipt.get('seconds', float('nan')):.1f} | {receipt.get('first_loss')} | {receipt.get('last_loss')} |")

    runtime = pb.get('runtime_estimate', {})
    if runtime:
        lines += ['', '### P4 Runtime Estimate',
                  f"Calibration uses recorded v12 `1.14 s -> 23.8 s` and v13 `2.91 s -> 69.5 s` local-to-online multipliers; this is an estimate, not a native Rust benchmark. Target is online `< {runtime.get('target_online_seconds', 50.0):.0f} s` on `3888/rw9/B=500`.", '',
                  '| Variant | CPU B=8 | CPU B=500 | Online peak estimate | <50 s |',
                  '|---|---:|---:|---:|---:|']
        for name, value in runtime.get('models', {}).items():
            lines.append(f"| {name} | {value['measured_seconds_B8']:.3f} | {value['local_estimate_seconds_B500']:.1f} | "
                         f"{value['online_peak_estimate_seconds']:.1f} | {value['under_50s_target']} |")

    aggregate = pb.get('aggregate_errors', {})
    best_sync = pb.get('best_sync_by_total_errors', {})
    lines += ['', '## Recommendation', '']
    if best_sync:
        lines.append(f"Recommend `{best_sync['variant']}` as the Task 25 synchronous main architecture on this finite synthetic panel (`{best_sync['errors']}` aggregate information-bit errors across seven points).")
    else:
        lines.append('No synchronous recommendation was produced.')
    lines.append('P1 is the conservative residual candidate; P2 is retained only when its waterfall gain and incumbent diagnostics outweigh its stronger initialization and melt dynamics. P3 is a research branch, not the default online architecture, unless its aggregate score and runtime both win.')
    if runtime:
        lines.append(f"P4 selects `{pb.get('best_sync_by_total_errors', {}).get('variant', '-')}` before one non-iterative ML-energy update; the measured estimate winner is `{runtime.get('winner_by_online_peak', '-')}` with no online target claim beyond the calibration model.")
    lines.append('All score gaps are finite synthetic-panel evidence. They do not establish global optimality, online leaderboard gain, or generalization to public inputs.')
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--training-steps', type=int, default=150)
    args = parser.parse_args()
    specs = diagnostic_specs()
    results_path = WEIGHTS / 'task25_probe.json'
    report_path = WEIGHTS / 'TASK25_PROBE_REPORT.md'
    if results_path.exists():
        payload = json.loads(results_path.read_text(encoding='utf-8'))
        if len(payload.get('part_a', [])) != len(specs):
            raise RuntimeError('Saved Part A does not contain the complete 24-point panel.')
    else:
        payload = {
            'schema_version': 1, 'status': 'running',
            'seeds': {'part_a': SEED_A, 'part_b': SEED_B, 'training': SEED_TRAIN},
            'frames_per_point': BATCH_EVAL,
            'panel_scope': {'part_a_points': len(specs), 'part_a_note': 'Stratified synthetic panel; not a full Cartesian product.',
                            'part_b_points': len(core_specs()), 'synthetic_only': True},
            'part_a': [], 'part_b': [],
        }
        write_json(results_path, payload)
        run_part_a(specs, WEIGHTS, False, payload)
    print(f"Task 25 Phase 0 corrected run | {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}",
          flush=True)
    refresh = payload.get('part_a_bp_refresh', {})
    if refresh.get('status') != 'complete' or refresh.get('points_completed') != len(payload.get('part_a', [])):
        raise RuntimeError('Persisted Part A BP refresh is incomplete; refusing to rerun baseline panels in Phase 0.5.')
    print('Reusing persisted Part A and Part B baselines; no baseline rerun.', flush=True)
    run_part_b(args, payload)
    payload['status'] = 'complete'
    write_json(results_path, payload)
    write_report(payload, report_path)
    print(f"wrote {results_path.name} and {report_path.name}", flush=True)


if __name__ == '__main__':
    main()
