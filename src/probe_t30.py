"""Task 30 Phase 0: synthetic-only 50-step architecture probe."""
from __future__ import annotations

import argparse
import _ctypes
import base64
import ctypes as ct
import gc
import json
import math
import os
import subprocess
import tempfile
import time
from pathlib import Path
from collections import Counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import qaia_v6 as v6
from probe_t25 import eq8_score, make_case
from probe_t26 import codewords, graph_of, params_tensor, qam, tensors
from probe_t28 import low_cycle

v4 = v6.v4
GPU = torch.device('cuda:0')
STATE = v6.WEIGHTS / 'task30_probe.json'
REPORT = v6.WEIGHTS / 'TASK30_PROBE_REPORT.md'
TRAIN, SELECT, EVAL = 30261201, 30261202, 30261203
B, TRACKS, STEPS = 500, 6, 50
XRAY = (1, 10, 20, 30, 40, 50)
PANEL = {
    'W1': (1944, 972, 8, 6.80), 'W2': (1296, 648, 7, 6.20),
    'W3': (3888, 1944, 8, 6.20), 'W4': (648, 324, 8, 7.50),
    'G1': (648, 324, 9, 6.80), 'G2': (1296, 648, 9, 6.80),
    'H1': (1296, 864, 9, 9.10), 'H2': (1944, 1458, 7, 10.60),
}


def log(*args):
    print(*args, flush=True)


def save(doc):
    tmp = STATE.with_suffix('.tmp')
    tmp.write_text(json.dumps(doc, allow_nan=False), encoding='utf-8')
    tmp.replace(STATE)


def load():
    return json.loads(STATE.read_text(encoding='utf-8')) if STATE.exists() else {
        'frames': B, 'seeds': {'train': TRAIN, 'select': SELECT, 'eval': EVAL},
        'points': PANEL, 'panel': {}, 'metrics': {}, 'xray': {}, 'training': {}, 'timing': {},
    }


GIRTH = {'G1': (180, 220, 3), 'G2': (180, 240, 2), 'H1': (5, 15, 8), 'H2': (2, 6, 8)}


def set_cycles(rows, cycles, lower, upper, rng):
    """Degree-preserving switches to reach a predeclared topology-only c4 interval."""
    def keys(row):
        return [tuple(sorted((a, b))) for j, a in enumerate(row) for b in row[j+1:]]

    counts = Counter(key for row in rows for key in keys(row))
    for _ in range(10000):
        if lower <= cycles <= upper:
            return rows, cycles
        r, s = rng.choice(len(rows), 2, replace=False)
        i, j = rng.integers(rows.shape[1], size=2)
        a, b = rows[r, i], rows[s, j]
        if a in rows[s] or b in rows[r]:
            continue
        left, right = rows[r].copy(), rows[s].copy()
        left[i], right[j] = b, a
        delta = Counter(keys(left) + keys(right))
        delta.subtract(keys(rows[r]) + keys(rows[s]))
        change = sum(q * (2*counts[key] + q - 1)//2 for key, q in delta.items())
        if cycles < lower and 0 < change <= upper-cycles or cycles > upper and lower-cycles <= change < 0:
            rows[r], rows[s] = np.sort(left), np.sort(right)
            counts.update(delta)
            cycles += change
    raise RuntimeError('c4 calibration did not reach its predeclared interval')


def case_at(point, seed, frames, candidates=None):
    n, k, rw, snr = point
    name = next((p for p, config in PANEL.items() if config == point), None)
    girth = GIRTH.get(name) if seed == EVAL else None
    budget = girth[2] if girth else (8 if candidates is None else candidates)

    def builder(m, k, degree, width, rng):
        rows, cycles = low_cycle(m, k, degree, width, rng, budget)
        return (rows, cycles) if girth is None else set_cycles(rows, cycles, *girth[:2], rng)

    return make_case(dict(N=n, R=k/n, rw=rw, snr=snr), seed, builder, frames)

def bank():
    return {(p['N'], p['K'], p['band'], p['snr_band']): p['encoded']
            for p in v6.loads(v6.WEIGHTS / 'params_v15.json')['configs']}


def frozen(raw, case, device):
    return params_tensor(v6.decode_bucket(base64.b64decode(raw[v4.choose_config(*case)])), device)


# Read-only taps on a temporary copy of the frozen native recurrence and readout.
NATIVE = r'''
thread_local! { static TRACE: std::cell::Cell<*mut f32> = const { std::cell::Cell::new(std::ptr::null_mut()) }; }
#[unsafe(no_mangle)]
pub unsafe extern "C" fn probe(n: usize, k: usize, b: usize, stride: usize, snr: f32,
    enc: *const u8, packed: *const i64, llr: *const f32, output: *mut u8, states: *mut f32, steps: usize) {
    use std::slice::{from_raw_parts, from_raw_parts_mut};
    let input = unsafe { from_raw_parts(llr, b * n) };
    let output = unsafe { from_raw_parts_mut(output, b * n) };
    let rows = unsafe { from_raw_parts(packed, (n-k)*stride) }.chunks_exact(stride)
        .map(|row| row.iter().take_while(|&&c| c < n as i64).map(|&c| c as usize).collect()).collect();
    let code = eliminate(&Graph::from_rows(rows, n));
    let sched = Schedule::new(&decode_bytes(unsafe { from_raw_parts(enc, BUCKET_BYTES) }), &code.graph, snr_offset(n,n-k,snr));
    let next = std::sync::atomic::AtomicUsize::new(0);
    let out_addr = output.as_mut_ptr() as usize;
    let states_addr = states as usize;
    thread::scope(|scope| {
        let run = || {
            let mut work = Workspace::new(&code);
            let mut readout = Readout::new(&code);
            loop {
                let first = next.fetch_add(WIDTH, std::sync::atomic::Ordering::Relaxed);
                if first >= b { break; }
                let lanes = WIDTH.min(b-first);
                let input = &input[first*n..(first+lanes)*n];
                let has_ell = work.prepare(&code, input, true, snr);
                for s in 0..STATES {
                    let dst = states_addr as *mut f32;
                    TRACE.with(|p| p.set(if steps == 6 { dst } else { std::ptr::null_mut() }));
                    work.run(&code, &sched, first, s, lanes, has_ell);
                    if steps == 1 {
                        for l in 0..lanes { for i in 0..k {
                            unsafe { *dst.add(((first+l)*STATES+s)*k+i) = work.u[i][l]; }
                        }}
                    }
                }
                let out = unsafe { from_raw_parts_mut((out_addr as *mut u8).add(first*n), lanes*n) };
                readout.finalize(&work, &code, &work.terminal, has_ell, out);
            }
        };
        for _ in 1..12 { scope.spawn(run); }
        run();
    });
}
'''


class Native:
    def __init__(self, directory):
        src = (v6.ROOT / 'submission/main_v15.rs').read_text(encoding='utf-8')
        src = src.replace('for step in &sched.steps {', 'for (t, step) in sched.steps.iter().enumerate() {')
        marker = 'self.full_step(code, step, has_ell, sched.kappa_ch, beta_chk);'
        src = src.replace(marker, marker + r'''
            if let Some(j) = [1, 10, 20, 30, 40, 50].iter().position(|&at| at == t+1) {
                TRACE.with(|p| {
                    let dst = p.get();
                    if !dst.is_null() {
                        for l in 0..lanes { for i in 0..k {
                            unsafe { *dst.add((((first+l)*6+j)*STATES+s)*k+i) = self.u[i][l]; }
                        }}
                    }
                });
            }
        ''')
        source, dll = (Path(directory) / x for x in ('frozen.rs', 'frozen.dll'))
        source.write_text(src + NATIVE, encoding='utf-8')
        subprocess.run(['rustc', '--edition=2024', '--crate-type=cdylib', '-O', '-Adead_code', '-Alinker_messages', str(source), '-o', str(dll)], check=True)
        self.lib = ct.CDLL(str(dll))
        self.run = self.lib.probe
        self.run.argtypes = [ct.c_size_t]*4 + [ct.c_float] + [ct.c_void_p]*5 + [ct.c_size_t]
        self.run.restype = None

    def decode(self, case, blob, xray):
        rows, _, _, _, snr, L, info = case['data']
        b, n = L.shape
        k = info.shape[1]
        output = np.empty((b, n), np.uint8)
        u = np.empty((b, len(XRAY) if xray else 1, TRACKS, k), np.float32)
        enc = np.frombuffer(base64.b64decode(blob), np.uint8)
        ptrs = (a.ctypes.data for a in (enc, rows, L, output, u))
        self.run(n, k, b, rows.shape[1], snr, *ptrs, u.shape[1])
        return torch.as_tensor(output[:, :k], device=GPU), torch.as_tensor(u, device=GPU)


def evidence(case, device=GPU):
    L, ell, _, geo = tensors(case, device)
    info = torch.as_tensor(case['data'][-1], device=device)
    return L, ell, geo[0], info


def pair_score(bits, ell, rows):
    return v4.pair_metric(codewords(bits.long(), rows), ell.double())


def diversity(u):
    bits = u < 0
    return 1 + sum((~(bits[:, :i] == bits[:, i:i+1]).all(-1).any(-1)).long() for i in range(1, TRACKS))


def metrics(pred, ll, info, distinct=None):
    err = (pred != info).sum(-1)
    total = int(err.sum())
    return dict(score=eq8_score(total, len(info), info.shape[1]), errors=total,
                catastrophic=int((err > 20).sum()), failed=int((err > 0).sum()),
                D=None if distinct is None else float(distinct.float().mean()),
                frame_errors=err.tolist(), likelihood=ll.tolist())


def xray_row(u, info, failed):
    # Frame weighting is equal. Six track errors are averaged before aggregating frames.
    u = u[failed]
    err = ((u < 0) != info[failed, None, None]).sum(-1).float()
    return {str(t): dict(errors=float(err[:, i].mean()), best_errors=float(err[:, i].amin(-1).mean()),
                         mean_abs_u=float(u[:, i].abs().mean())) for i, t in enumerate(XRAY)}


def qam_coeff(ell):
    a, b, c, d = ell.unbind(-1)
    return torch.stack((a+b-c-d, a-b+c-d), -1).flatten(1) * .25, .25 * (a-b-c+d)


def partner(x):
    return x.unflatten(-1, (-1, 2)).flip(-1).flatten(-2)


def direct(s, fields, coupling):
    return fields + coupling * partner(s)


def candidates(u, ell, rows):
    hard = u < 0
    ll = pair_score(hard, ell, rows)
    gap = ll.amax(1, keepdim=True) - ll
    w25, w50 = [(-a * gap).softmax(1).float()[..., None] for a in (.25, .5)]
    cons = torch.stack((u.sum(1), (u*w25).sum(1), (u*w50).sum(1), ((.5*u).tanh()*w50).sum(1)), 1)
    return torch.cat((hard, cons < 0), 1), torch.cat((ll, pair_score(cons < 0, ell, rows)), 1)


def post_once(u, ell, rows):
    # Consensus weights favor agreement between track sign and ensemble sign at uncertain nodes.
    s = (.5*u).tanh()
    majority = s.mean(1, keepdim=True).sign()
    agree = (s * majority).mean(-1).softmax(1)
    fused = (u * agree[..., None]).sum(1)
    with torch.enable_grad():
        x = fused.detach().requires_grad_(True)
        spin = x.tanh()
        parity = spin[:, rows].prod(-1)
        full = torch.cat((spin, parity), -1)
        fields, coupling = qam_coeff(ell)
        loglik = (fields * full).sum() + (coupling * full[:, ::2] * full[:, 1::2]).sum()
        grad, = torch.autograd.grad(loglik, x)
    return fused + .25 * grad / (1. + grad.abs().mean(-1, keepdim=True))


def readout(u, ell, rows, post=False, native=None):
    if native is None:
        bits, ll = candidates(u, ell, rows)
        index = torch.arange(len(u), device=u.device)
        native = bits[index, ll.argmax(1)]
        base_ll = ll.amax(1)
    else:
        base_ll = pair_score(native[:, None], ell, rows)[:, 0]
    if not post:
        return native, base_ll
    polished = post_once(u, ell, rows) < 0
    polish_ll = pair_score(polished[:, None], ell, rows)[:, 0]
    return torch.where((polish_ll > base_ll)[:, None], polished, native), torch.maximum(polish_ll, base_ll)


@torch.no_grad()
def joint_bp(case, L, ell, niter=200):
    # Synthetic benchmark only. Retain iterations 50 and 200 from the same damped run.
    idx = torch.as_tensor(case['data'][0][:, :-1], device=L.device)
    b, n = L.shape
    k = case['data'][-1].shape[1]
    flat = idx.flatten()
    msg = torch.zeros((b, *idx.shape), device=L.device)
    out = {}
    for t in range(1, niter + 1):
        total = torch.zeros_like(L).index_add_(1, flat, msg.flatten(1))
        channel = qam(L, ell, .5*total, 1.)
        spin = (.5*((channel + total)[:, idx] - msg)).tanh()
        out_msg = 2.*v6.exclusive(spin).clamp(-.999999, .999999).atanh()
        msg = .5*(msg + out_msg)
        if t in (50, 200):
            total = torch.zeros_like(L).index_add_(1, flat, msg.flatten(1))
            out[t] = (qam(L, ell, .5*total, 1.) + total)[:, :k] < 0
    return out


def baselines(doc, cases):
    raw = bank()
    with tempfile.TemporaryDirectory(prefix='qaia_t30_') as path:
        native = Native(path)
        for name, case in cases.items():
            point = doc['metrics'].setdefault(name, {})
            if 'V6_Post1' in point:
                continue
            start = time.perf_counter()
            L, ell, rows, info = evidence(case)
            blob = raw[v4.choose_config(*PANEL[name])]
            take_trace = name == 'W1' and 'V6' not in doc['xray']
            pred, u = native.decode(case, blob, take_trace)
            distinct = diversity(u[:, -1])
            native_ll = pair_score(pred[:, None], ell, rows)[:, 0]
            post, post_ll = readout(u[:, -1], ell, rows, True, pred)
            if 'V6' not in point:
                point['V6'] = metrics(pred, native_ll, info, distinct)
            point['V6_Post1'] = metrics(post, post_ll, info, distinct)
            if take_trace:
                failed = (pred != info).any(-1)
                doc['xray'].update(failed=int(failed.sum()), V6=xray_row(u, info, failed))
            if 'jBP200' not in point:
                for t, p in joint_bp(case, L, ell).items():
                    point[f'jBP{t}'] = metrics(p, pair_score(p[:, None], ell, rows)[:, 0], info)
            if name not in doc['panel']:
                truth_ll = pair_score(info[:, None], ell, rows)[:, 0].tolist()
                doc['panel'][name] = dict(c4=case['data'][3], true_likelihood=truth_ll)
            save(doc)
            log(name, 'baselines', {m: round(x['score'], 4) for m, x in point.items()}, f'{time.perf_counter()-start:.1f}s')
        if os.name == 'nt':
            _ctypes.FreeLibrary(native.lib._handle)


def init():
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    doc = load()
    cases = {name: case_at(point, EVAL, B) for name, point in PANEL.items()}
    return doc, cases



REGIME = {p: p[0] if p[0] != 'H' else p for p in PANEL}
TRAIN_SPECS = {
    'W': [(n, n//2, rw, (6., 7.6)) for n in (648, 1296) for rw in (7, 8)],
    'G': [(n, n//2, 9, (6.1, 7.6)) for n in (648, 1296)],
    'H1': [(1296, 864, 9, (8.5, 9.7))], 'H2': [(1944, 1458, 7, (10., 11.2))],
}
CUTS = (400, 800, 1200)
SUPERVISE = (20, 30, 40, 47, 48, 49, 50)
SUP_WEIGHTS = (.03, .05, .08, .04, .06, .10, .64)
ARMS = ('A', 'B', 'C')


class Geometry:
    def __init__(self, rows, n, k, arm, device, size=None):
        m, width = rows.shape
        N, K, W = (n, k, width) if size is None else size
        M = N - K
        nodes = N if arm == 'C' else K
        physical = np.full((M, W), nodes, dtype=np.int64)
        physical[:m, :width] = rows
        if arm == 'C':
            physical = np.column_stack((physical, np.r_[np.arange(k, n), np.full(M-m, nodes)]))
        degree = np.bincount(physical.ravel(), minlength=nodes+1)[:nodes].clip(1)
        self.n, self.k, self.nodes = N, K, nodes
        self.data = tuple(torch.as_tensor(x, device=device) for x in (
            physical, np.float32(1./degree), np.r_[np.arange(k), np.full(K-k, N)],
            np.r_[np.arange(k, n), np.full(M-m, N)], np.float32(np.arange(M) < m),
            np.float32(np.arange(K) < k)))


class Decoder(nn.Module):
    """Shared schedule knots and the node/check controllers required by each arm."""
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        self.knots = nn.Parameter(torch.zeros(6, 12))
        if arm == 'A':
            self.row_cell = self.cell(7, 12, 4)
            self.node_cell = self.cell(12, 16, 8)
        if arm == 'B':
            self.oscillator = self.cell(16, 16, 9)

    @staticmethod
    def cell(size, width, count):
        cell = nn.Sequential(nn.Linear(size, width), nn.Tanh(), nn.Linear(width, count))
        nn.init.zeros_(cell[-1].weight)
        nn.init.zeros_(cell[-1].bias)
        return cell

    def coeff(self):
        phase = torch.arange(STEPS, device=self.knots.device, dtype=self.knots.dtype) * (5./49.)
        i = phase.long().clamp(max=4)
        return (.8 * torch.lerp(self.knots[i], self.knots[i+1], (phase-i)[:, None]).tanh()).exp().unbind(0)

    def forward(self, L, ell, geo, draws, collect=()):
        arm, n, k, nodes = self.arm, geo.n, geo.k, geo.nodes
        rows, inv_d, info, par, active, _ = geo.data
        b = len(L)
        noise_u, noise_v, noise_e, z_scale, noise = draws
        L = L.repeat_interleave(TRACKS, 0)
        ell = ell.repeat_interleave(TRACKS, 0)
        fields, J = qam_coeff(ell)
        J2 = J.repeat_interleave(2, dim=-1)
        inv_w = (rows < nodes).sum(-1).clamp_min(1).reciprocal()
        flat = rows.flatten()
        Lpar = F.pad(L, (0, 1))[:, par] if arm != 'C' else None
        prior = L if arm == 'C' else F.pad(L, (0, 1))[:, info]
        u = 1.25 * (prior / 3.).tanh() + .45 * noise_u * (1. - (.3 * prior).tanh().square())
        v = .10 * noise_v
        w = z = prev = torch.zeros_like(u)
        cavity_gain = beta_gain = 1.
        e = (.25 * noise_e + .2 * z_scale).tanh()
        slow = torch.zeros_like(e)
        trace = []

        def gather(x, pad=0.):
            return F.pad(x, (0, 1), value=pad).index_select(1, flat).reshape(len(x), *rows.shape)

        def sum_nodes(*values):
            values = torch.stack(values).flatten(-2)
            return values.new_zeros(len(values), len(u), nodes+1).index_add_(2, flat, values)[..., :nodes].unbind()

        def lift(x, hpar):
            return L.new_zeros(len(L), n+1).index_add_(1, info, x).index_add_(1, par, hpar)[:, :n]

        for t, c in enumerate(self.coeff()):
            s_time = t/49.
            b0, b1, lam, lam_sh, cav, beta_hvp, dt, mu, eta, noise_c, ch, step_lam = c.unbind()
            phi_prior, = sum_nodes((.5*(1-e)*active)[..., None].expand(-1, -1, rows.shape[-1]))
            phi_prior = phi_prior * inv_d
            if arm == 'B':
                soft = ((.75 + .32*s_time)*b0*(u + .15*v + .08*z + .08*phi_prior*u)).tanh()
                sharp = ((1.35 + .45*s_time)*b1*(u - .55*cav*w*inv_d + .12*v)).tanh()
                tangent = (.10*prior + v - .18*w).tanh()
            else:
                raw = u + .18*v - .60*cav*cavity_gain*(1.+.35*phi_prior)*prev*inv_d
                sharp = ((1.3 + .45*s_time)*b1*beta_gain*raw/(1.+.19*raw.abs())).tanh()
                soft = ((.86 + .26*s_time)*b0*beta_gain*raw/(1.+.13*raw.abs())).tanh()
                tangent = (.16*prior + v - .15*prev).tanh()
            # Contiguous row workspace is ephemeral. Each product and directional derivative
            # is evaluated once and each force uses the same pre-update node/check state.
            s0, s1 = gather(soft, 1.), gather(sharp, 1.)
            y = s0 + torch.where(s0 >= 0, .0001, -.0001)
            if arm == 'A':
                power = 1. - .65 * torch.sigmoid(2.8 - 4.5*s_time + (step_lam-1.))
                s1 = s1 * ((s1.square() + .0001).log()*(.5*(power-1.))).exp()
            s1_div = s1 + torch.where(s1 >= 0, .0001, -.0001)
            p0, p1 = y[..., 0], s1_div[..., 0]
            for j in range(1, rows.shape[-1]):
                p0, p1 = p0*y[..., j], p1*s1_div[..., j]
            x0, x1 = p0[..., None]/y, p1[..., None]/s1_div
            if arm == 'C':
                channel = direct(soft, fields, J2)
                parity_channel = torch.ones_like(p0)
            else:
                # Current parity product and node field give the two extrinsic priors.
                prior_h = lift((.38*(u-.30*prior) + .32*prev).clamp(-5., 5.),
                               (.87*p0).clamp(-.98,.98).atanh()*active)
                sharp_full = lift(sharp, p1*active)
                effective = qam(L, ell, prior_h, .76)
                channel = (.5*effective + .20*J2*partner(sharp_full))
                parity_channel = (.5*F.pad(effective, (0, 1))[:, par]).tanh()
                channel = F.pad(channel, (0, 1))[:, info]
            parity = (p0*parity_channel).clamp(-1., 1.)
            frustration = .5*(1-parity)
            pf = (frustration*active)[..., None].expand_as(s0)
            check_control = node_control = None
            if arm == 'A':
                row_feat = torch.stack((parity, e, (.2*Lpar.abs()).tanh(),
                                        (1-s0.square()).sum(-1)*inv_w, p1.abs(),
                                        gather(phi_prior).sum(-1)*inv_w, torch.full_like(e,s_time)), -1)
                check_control = (.6*self.row_cell(row_feat).tanh()).exp().unbind(-1)
            lambda_mul, alpha_mul, fe_mul, hvp_mul = check_control or (1., 1., 1., 1.)
            alpha = .46 * alpha_mul
            denominator = (1. + alpha*parity).clamp_min(.20)
            lambda_m = lam*lambda_mul*(.35*(1-e)+.12*slow+.12*z_scale).exp()*active
            force0 = (lambda_m*parity_channel/denominator)[..., None]*x0
            force1 = (.63*lam_sh*fe_mul*lambda_m*parity_channel)[..., None]*x1
            touch = (1. - soft.square() + .22)*tangent
            if arm == 'A':
                touch = touch * ((.86+.26*s_time)*b0*beta_gain) / (1.+.13*raw.abs()).square()
            dual = gather(touch)/y
            hvp = (.15*beta_hvp*hvp_mul*lambda_m*parity_channel/denominator)[..., None]*x0*(dual.sum(-1, keepdim=True)-dual)
            susceptibility = force0.square() * (1.-alpha.square()[..., None] if torch.is_tensor(alpha) else 1.-alpha**2)
            f0, f1, fh, tap, phi = sum_nodes(force0, force1, hvp, susceptibility, pf)
            phi = phi*inv_d
            row_phi = gather(phi).sum(-1)*inv_w*active
            phi_nbr, = sum_nodes(row_phi[..., None].expand_as(s0))
            contrast = phi - phi_nbr*inv_d
            rnd = noise[t]
            check = (f0 + f1)*inv_d.sqrt()
            if arm == 'A':
                feat = torch.stack((u.abs()*.2, 1-soft.square(), prior.abs()*.15, (prior*soft*.25).tanh(),
                                    check*soft, (prior*check.tanh()*.25).tanh(), phi, contrast, v.abs(),
                                    (.5*((1-e)*active).sum(-1, keepdim=True)/active.sum()).expand_as(u),
                                    torch.full_like(u, s_time),
                                    z_scale.expand_as(u)), -1)
                node_control = (.6*self.node_cell(feat).tanh()).exp().unbind(-1)
            xi, gt, gc, cc, bn, et, dtn, mun = node_control or (1.,)*8
            drive = .66*ch*cc*channel + xi*check + fh*inv_d
            drive = drive - .15*gt*tap*inv_d*soft - .43*gc*prev*inv_d
            drive = drive + eta*et*(.25+.55*s_time)*soft - bn*u
            if arm == 'B':
                feat = torch.stack((u, v, w, z, (.25*prior).tanh(), phi, contrast, soft, sharp,
                                    f0*inv_d, f1*inv_d, fh*inv_d, (channel*.25).tanh(),
                                    torch.full_like(u,s_time), rnd, z_scale.expand_as(u)), -1)
                gu, gv, gw, gz, ge, gs, gx, gn, gch = (.65*self.oscillator(feat).tanh()).exp().unbind(-1)
                node_fast, node_slow = gather(ge).sum(-1)*inv_w, gather(gs).sum(-1)*inv_w
                v = (.47*mu*gv).clamp(max=.9)*v + .46*dt*gu*(gx*drive + .18*(gch-1)*channel + .12*z - .08*gn*w).tanh()
                w = (.87*w + .13*gw*check).clamp(-4., 4.)
                prev = w
                z = (.84*z + .16*gz*(v*(check-u)).tanh()).clamp(-2., 2.)
                e = e + (.22*node_fast).clamp(max=.5)*(parity-e)
                slow = slow + (.045*node_slow).clamp(max=.2)*(frustration-slow)
            else:
                drive = drive + .15*noise_c*(1-s_time)*phi*rnd
                v = (.47*mu*mun).clamp(max=.92)*v + .46*dt*dtn*drive.tanh()
                e = .78*e + .22*parity
                slow = .95*slow + .05*frustration
                prev = check
                if arm == 'A':
                    cavity_gain, beta_gain = gc, bn
            u = (u + v).clamp(-5., 5.)
            if t+1 in collect:
                output = F.pad(u, (0, 1))[:, info] if arm == 'C' else u
                trace.append(output.reshape(b, TRACKS, k))
        output = F.pad(u, (0, 1))[:, info] if arm == 'C' else u
        return output.reshape(b, TRACKS, k), trace


def noise(L, geo, gen):
    b = len(L)*TRACKS
    m = geo.n-geo.k
    def draw(*shape):
        return torch.rand(shape, generator=gen, device=L.device)*2.-1.
    return draw(b, geo.nodes), draw(b, geo.nodes), draw(b, m), draw(b, 1), draw(STEPS, b, geo.nodes)


def geometry(case, arm, device):
    n = case['point']['N']
    rows, _, _, _, _, _, info = case['data']
    k = info.shape[-1]
    return Geometry(rows[:, :-2], n, k, arm, device)


def bits_to_state(model):
    return {key: val.detach().cpu().tolist() for key, val in model.state_dict().items()}


def from_state(arm, state, device):
    model = Decoder(arm).to(device)
    model.load_state_dict({key: torch.tensor(val, device=device) for key, val in state.items()})
    return model.eval()


def train_graphs(arm, regime):
    specs = TRAIN_SPECS[regime]
    N = max(s[0] for s in specs)
    K = max(s[1] for s in specs)
    W = max(s[2]-1 for s in specs)
    rng = np.random.default_rng(np.random.SeedSequence([TRAIN, list(TRAIN_SPECS).index(regime)]))
    pool = []
    for j in range(4):
        for n, k, rw, bounds in specs:
            m = n-k
            count = 1 if j % 2 else 8
            rows, c4 = low_cycle(m, k, (rw-1)*m//k, rw-1, rng, count)
            geo = Geometry(rows, n, k, arm, GPU, (N, K, W))
            edge = torch.as_tensor(rows, device=GPU)
            pool.append((n, k, bounds, geo, edge, c4, count))
    return pool


def training_batch(spec, frames, gen):
    n, k, (lo, hi), geo, rows, _, _ = spec
    true = torch.randint(2, (frames, k), device=GPU, generator=gen)
    bits = codewords(true, rows)
    levels = torch.tensor((3., 1., -3., -1.), device=GPU)/math.sqrt(10.)
    snr = lo + (hi-lo)*torch.rand((frames,1), device=GPU, generator=gen)
    var = .5*torch.exp(-math.log(10.)/10.*snr)
    rx = levels[2*bits[:,::2]+bits[:,1::2]] + var.sqrt()*torch.randn((frames,n//2), device=GPU, generator=gen)
    table = -(rx[...,None]-levels).square()/(2*var[...,None])
    a,b,c,d = table.unbind(-1)
    L = torch.stack((torch.logaddexp(a,b)-torch.logaddexp(c,d), torch.logaddexp(a,c)-torch.logaddexp(b,d)), -1).flatten(1)
    return F.pad(L,(0,geo.n-n)), F.pad(table,(0,0,0,(geo.n-n)//2)), F.pad(true,(0,geo.k-k)), geo


def gather_draws(draws, pick):
    index = (pick[:,None]*TRACKS+torch.arange(TRACKS,device=pick.device)).flatten()
    return tuple(x.index_select(0 if x.ndim == 2 else 1,index) for x in draws)


def train(arm, regime, record, persist):
    gen = torch.Generator(device=GPU).manual_seed(TRAIN + 137*list(TRAIN_SPECS).index(regime))
    torch.manual_seed(TRAIN+11*list(TRAIN_SPECS).index(regime))
    model = Decoder(arm).to(GPU)
    lr = torch.tensor(.001, device=GPU)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.0001, fused=True, capturable=True)
    start_at = max(map(int,record.get('snapshots', {})), default=0)
    if start_at == CUTS[-1]:
        record['updates'] = start_at
        persist()
        return
    if start_at:
        snap = record['snapshots'][str(start_at)]
        model.load_state_dict({key: torch.tensor(val, device=GPU) for key,val in snap['state'].items()})
        for p, old in zip(model.parameters(), snap['adam'], strict=True):
            opt.state[p] = {key: torch.tensor(val, device=GPU) for key,val in old.items()}
        gen.set_state(torch.tensor(snap['rng'], dtype=torch.uint8))
    pool = train_graphs(arm,regime)
    batch, large, refresh = 4, 16, 20
    record['settings'] = dict(batch=batch, pool_frames=large, refresh=refresh, tau=.015,
                              graph_pool=[dict(n=s[0], k=s[1], rw=s[4].shape[-1]+1, bounds=s[2], c4=s[5], candidates=s[6]) for s in pool])
    stats = torch.zeros(4,dtype=torch.long,device=GPU)
    infer = None

    @torch.no_grad()
    def replenish(step):
        nonlocal infer
        spec = pool[(step//refresh)%len(pool)]
        L, ell, target, geo = training_batch(spec,large,gen)
        dr = noise(L,geo,gen)
        if infer is None:
            igo = Geometry.__new__(Geometry)
            igo.n, igo.k, igo.nodes = geo.n, geo.k, geo.nodes
            igo.data = tuple(x.clone() for x in geo.data)
            il, ie, ind = L.clone(), ell.clone(), tuple(x.clone() for x in dr)
            # Parameters are shared with the optimizer and read afresh on every replay.
            warm = torch.cuda.Stream()
            warm.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(warm):
                model(il,ie,igo,ind)
            torch.cuda.current_stream().wait_stream(warm)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                terminal,_ = model(il,ie,igo,ind)
            infer = graph, terminal, il, ie, igo, ind
        graph, terminal, il, ie, igo, ind = infer
        for dst, src in zip((il,ie,*igo.data,*ind),(L,ell,*geo.data,*dr),strict=True):
            dst.copy_(src)
        graph.replay()
        k,n,rows = spec[1],spec[0],spec[4]
        hard = terminal[:,:,:k] < 0
        true = target[:,:k]
        err = (hard != true[:,None]).sum(-1)
        best, track = err.min(1)
        true_ll = pair_score(true[:,None],ell[:,:n//2],rows)[:,0]
        gap = true_ll-pair_score(hard,ell[:,:n//2],rows).amax(1)
        trap = (best>0)&(gap>0)
        easy = (best==0)&(gap>=0)
        margin = terminal[torch.arange(large,device=GPU),track,:k].abs().amin(1)
        rank = torch.where(trap,1.+1./(1.+gap.clamp_min(0)),torch.where(easy,.5/(1.+margin),-1.))
        pick = rank.topk(batch).indices
        valid = (trap|easy)[pick]
        stats.add_(torch.stack((trap[pick].sum(),easy[pick].sum(),(gap<0).sum(),(~valid).sum())))
        return (L[pick],ell[pick],target[pick],valid),geo,gather_draws(dr,pick)

    data, geo, dr = replenish(start_at)
    sgeo = Geometry.__new__(Geometry)
    sgeo.n, sgeo.k, sgeo.nodes = geo.n, geo.k, geo.nodes
    sgeo.data = tuple(x.clone() for x in geo.data)

    def update():
        opt.zero_grad(set_to_none=False)
        L,ell,target,valid = data
        _, traces = model(L,ell,sgeo,dr,SUPERVISE)
        signed = 1.-2.*target[:,None]
        mask = sgeo.data[-1]
        losses = []
        for u in traces:
            x = signed*u
            ber = ((.75*(-4.*x).sigmoid()+.25*(-1.5*x).sigmoid())*mask).sum(-1)/mask.sum()
            losses.append(.015*(math.log(TRACKS)-torch.logsumexp(-ber/.015,dim=1)))
        win = sum(w*x for w,x in zip(SUP_WEIGHTS,losses,strict=True))
        loss = (1e-4+(valid*win).sum()/valid.sum().clamp_min(1)).log()
        loss.backward()
        grads = [p.grad for p in model.parameters()]
        norm = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g) for g in grads]))
        torch._foreach_mul_(grads,(2./(norm+1e-6)).clamp(max=1.))
        opt.step()
        return loss.detach()

    started = last_saved = time.perf_counter()
    lr.fill_(.00015+.00085*.5*(1.+math.cos(math.pi*start_at/(CUTS[-1]-1))))
    warm = torch.cuda.Stream()
    warm.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warm):
        first = update()
    torch.cuda.current_stream().wait_stream(warm)
    if not start_at:
        record['first_loss'] = float(first)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        loss = update()
    log('TRAIN',arm,regime,'captured',f'{time.perf_counter()-started:.1f}s', 'resume',start_at)
    for i in range(start_at+1,CUTS[-1]):
        if i % refresh == 0:
            new,g,d = replenish(i)
            for dst,src in zip((*data,*sgeo.data,*dr),(*new,*g.data,*d),strict=True):
                dst.copy_(src)
        lr.fill_(.00015+.00085*.5*(1.+math.cos(math.pi*i/(CUTS[-1]-1))))
        graph.replay()
        if (i+1) in CUTS:
            end = float(loss)
            counter = int(next(iter(opt.state.values()))['step'])
            snap = dict(state=bits_to_state(model), loss=end, updates=counter,
                        adam=[{key: val.detach().cpu().tolist() for key,val in opt.state[p].items()} for p in model.parameters()],
                        rng=gen.get_state().tolist())
            record.setdefault('snapshots', {})[str(i+1)] = snap
            count_names = ('positive_gap_failures', 'low_margin_correct', 'negative_gap_excluded', 'masked_slots')
            totals = record.setdefault('ohfm', {})
            for label, count in zip(count_names, stats.tolist(), strict=True):
                totals[label] = totals.get(label, 0) + count
            stats.zero_()
            now = time.perf_counter()
            record['seconds'] = record.get('seconds', 0.) + now - last_saved
            record['updates'] = counter
            last_saved = now
            log(arm, regime, i+1, f'loss={end:.6f}', f'{now-started:.1f}s')
            persist()
    del graph, infer


@torch.no_grad()
def decode(model, case, seed, collect=(), chunk=24):
    L, ell, rows, _ = evidence(case)
    geo = geometry(case, model.arm, GPU)
    gen = torch.Generator(device=GPU).manual_seed(seed)
    parts, traces = [], []
    for l, e in zip(L.split(chunk), ell.split(chunk), strict=True):
        u, trace = model(l, e, geo, noise(l, geo, gen), collect)
        parts.append(u)
        if trace:
            traces.append(torch.stack(trace,1))
    return torch.cat(parts), torch.cat(traces) if traces else None


def select(arm, regime, record):
    specs = TRAIN_SPECS[regime]
    cases = [case_at((n,k,rw,lo+(hi-lo)*((i+.5)/len(specs))),SELECT,96,8 if i%2==0 else 1)
             for i,(n,k,rw,(lo,hi)) in enumerate(specs)]
    score = {}
    for tag,snap in record['snapshots'].items():
        model = from_state(arm,snap['state'],GPU)
        scores = []
        for case in cases:
            _,ell,rows,info = evidence(case)
            u,_ = decode(model,case,SELECT+101)
            pred,_ = readout(u,ell,rows)
            scores.append(eq8_score(int((pred!=info).sum()),len(info),info.shape[1]))
        score[tag] = scores
    record['selection'] = score
    record['selected'] = max(score,key=lambda key: sum(score[key]))
    log('SELECT',arm,regime,record['selected'],[round(x,4) for x in score[record['selected']]])


def arms(doc, cases, labels=ARMS):
    for arm in labels:
        for regime in TRAIN_SPECS:
            rec = doc['training'].setdefault(f'{arm}_{regime}',{})
            if rec.get('updates',0) != CUTS[-1]:
                train(arm,regime,rec,lambda: save(doc))
                gc.collect()
                torch.cuda.empty_cache()
            if 'selected' not in rec:
                select(arm,regime,rec)
                save(doc)
            model = from_state(arm,rec['snapshots'][rec['selected']]['state'],GPU)
            for p,case in cases.items():
                if REGIME[p] != regime or arm+'_Post1' in doc['metrics'][p]:
                    continue
                _,ell,rows,info = evidence(case)
                take_trace = p == 'W1' and arm not in doc['xray']
                u,trace = decode(model,case,EVAL+173,XRAY if take_trace else ())
                pred,ll = readout(u,ell,rows)
                post,pll = readout(u,ell,rows,True,pred)
                D = diversity(u)
                doc['metrics'][p][arm] = metrics(pred,ll,info,D)
                doc['metrics'][p][arm+'_Post1'] = metrics(post,pll,info,D)
                if trace is not None:
                    failed = torch.as_tensor(doc['metrics'][p]['V6']['frame_errors'],device=GPU)>0
                    doc['xray'][arm] = xray_row(trace,info,failed)
                save(doc)
                log('EVAL',p,arm,round(doc['metrics'][p][arm]['score'],4),
                    'Post1',round(doc['metrics'][p][arm+'_Post1']['score'],4))



MODELS = ('V6', 'jBP50', 'jBP200', 'ML_upper', 'A', 'B', 'C', 'C_Post1')
VARIANTS = ('A', 'B', 'C', 'A_Post1', 'B_Post1', 'C_Post1', 'V6_Post1')
GROUPS = ('W', 'G', 'H')


def oracle(doc):
    for name, point in doc['metrics'].items():
        truth = np.asarray(doc['panel'][name]['true_likelihood'])
        best = truth.copy()
        errors = np.zeros(len(truth), dtype=np.int64)
        wins = {}
        for label,row in point.items():
            if label == 'ML_upper':
                continue
            ll = np.asarray(row['likelihood'])
            hit = ll > best + 1e-9
            best[hit] = ll[hit]
            errors[hit] = np.asarray(row['frame_errors'])[hit]
        for label,row in point.items():
            if label != 'ML_upper':
                wins[label] = int(((np.asarray(row['likelihood']) == best)&(best > truth + 1e-9)).sum())
        point['ML_upper'] = dict(score=eq8_score(int(errors.sum()), len(truth), PANEL[name][1]),
                                 errors=int(errors.sum()), catastrophic=int((errors>20).sum()), failed=int((errors>0).sum()),
                                 D=None, frame_errors=errors.tolist(), likelihood=best.tolist(), tied_winner_counts=wins)
    save(doc)


@torch.no_grad()
def timing(doc, case):
    from statistics import median

    raw = bank()
    frames = 8
    baseline_count = sum(np.size(t) for t in v6.decode_bucket(base64.b64decode(next(iter(raw.values())))).values())
    doc['parameters'] = {'V6': dict(selected_scalars=baseline_count, total_scalars=baseline_count*len(raw),
                                  bytes=len(raw)*v6.BUCKET_BYTES, entries=len(raw), format='f16/int8')}
    for arm in ARMS:
        rec = doc['training'][f'{arm}_W']
        model = from_state(arm,rec['snapshots'][rec['selected']]['state'],'cpu')
        count = sum(p.numel() for p in model.parameters())
        doc['parameters'][arm] = dict(selected_scalars=count, total_scalars=count*4, bytes=count*4*4,
                                     entries=4, format='float32')
    for device in (torch.device('cpu'),GPU):
        L,ell,delta,old_geo = tensors(case,device)
        L,ell,delta = L[:frames],ell[:frames],delta[:frames]
        old = frozen(raw,PANEL['W3'],device)
        gen = torch.Generator(device=device).manual_seed(EVAL+173)
        old_draws = v6.random_draws(L,len(old_geo[3]),len(old_geo[4]),gen)
        runs = {'V6': lambda: v6.dynamics(L,ell,delta,*old_geo,old,old_draws)}
        for arm in ARMS:
            rec = doc['training'][f'{arm}_W']
            model = from_state(arm,rec['snapshots'][rec['selected']]['state'],device)
            geo = geometry(case,arm,device)
            draws = noise(L,geo,gen)
            runs[arm] = lambda model=model,geo=geo,draws=draws: model(L,ell,geo,draws)
        times = {}
        for label,run in runs.items():
            run()
            durations = []
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    result = run()
                graph.replay()
                for _ in range(5):
                    before,after = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                    before.record()
                    for _ in range(3):
                        graph.replay()
                    after.record()
                    after.synchronize()
                    durations.append(before.elapsed_time(after)/3)
                del result,graph
            else:
                for _ in range(5):
                    before = time.perf_counter()
                    run()
                    durations.append(1000.*(time.perf_counter()-before))
            times[label] = dict(ms_per_step=median(durations)/STEPS, trial_ms=durations)
        base = times['V6']['ms_per_step']
        for row in times.values():
            row['ratio'] = row['ms_per_step']/base
            row['projected_seconds'] = 59.2*row['ratio']
        doc['timing'][device.type] = dict(rows=times, frames=frames, tracks=TRACKS, steps=STEPS,
                                         method='CUDA event graph replay' if device.type=='cuda' else 'single-thread PyTorch eager')
        save(doc)
        log('TIMING',device.type,{label: round(row['ratio'],4) for label,row in times.items()})


def decide(doc):
    decision = {}
    for name in VARIANTS:
        delta = {p: values[name]['score']-values['V6']['score'] for p,values in doc['metrics'].items()}
        gain = dict(all=sum(delta.values())/len(delta))
        gain.update({g: sum(v for p,v in delta.items() if p[0]==g)/sum(p[0]==g for p in delta) for g in GROUPS})
        parent = name.split('_')[0]
        ts = doc['timing']['cpu']['rows'][parent]['projected_seconds']
        size = doc['parameters'][parent]['bytes']
        checks = dict(all=gain['all']>=2., waterfall=gain['W']>=2.5,
                      other=all(v>=0. for p,v in delta.items() if p[0] in 'GH'),
                      runtime=ts<95., footprint=size<512*1024)
        decision[name] = dict(delta=delta, mean=gain, criteria=checks, go=all(checks.values()),
                              W_local=gain['W']>=4., H_local=gain['H']>=1.5)
    doc['decision'] = decision
    save(doc)


def table(headers, data):
    return ['| '+' | '.join(headers)+' |', '| '+' | '.join(['---']*len(headers))+' |',
            *['| '+' | '.join(map(str,row))+' |' for row in data], '']


def report(doc):
    p = doc['metrics']
    d = doc['decision']
    lines = ['# Task 30 Phase 0 — QAIA architecture probe', '',
             '**'+('GO' if any(x['go'] for x in d.values()) else 'NO-GO')+'** against the preregistered synthetic gate.', '',
             'Every graph has the requested regular degrees. W graphs use low_cycle with eight candidates. G and H use degree-preserving switches to reach the specified c4 ranges. Each evaluation point uses 500 frames. Training, checkpoint selection and evaluation use seeds 30261201, 30261202 and 30261203. Each arm uses four parameter sets. H1 and H2 were trained separately. W1 and W3 have lengths unseen during training. Frozen V6 uses the v15 native recurrence, parameters and ten-candidate readout.', '',
             'A uses the smooth cold-start HyperCavity schedule. The W1 inversion trace motivated the cold start. The optional V6 warm start was outside this run. B is clean-slate VecQAIA. C is full N-spin QAIA with parity-check dynamics and exact symmetric pair coefficients (2u, b, u). Post1 adds one candidate after the six terminal trajectories. The finite-candidate `ML_upper` chooses by exact pair likelihood among the truth word and evaluated decoder outputs. Lower BER and higher likelihood can rank words differently.', '',
             '## Eq. (8) scores in points/H', '']
    lines += table(['Point','N/K/rw/SNR','c4',*MODELS], [
        [name, '/'.join(map(str,PANEL[name])), doc['panel'][name]['c4'],
         *(f"{p[name][m]['score']:.4f}" for m in MODELS)] for name in PANEL])
    lines += ['## Gains over frozen V6', '']
    lines += table(['Variant', *PANEL, 'All', 'W mean','G mean','H mean','Gate'], [
        [name, *(f"{x['delta'][point]:+.4f}" for point in PANEL),
         *(f"{x['mean'][g]:+.4f}" for g in ('all',*GROUPS)), 'GO' if x['go'] else 'NO-GO'] for name,x in d.items()])
    lines += ['The gate requires ≥+2.0 overall, ≥+2.5 across W, non-negative deltas at each G and H point, single-thread projection <95 s and parameters <512 KiB.', '',
              '## Errors, catastrophic frames and diversity', '',
              'Each cell gives total information-bit errors / frames with >20 errors / mean distinct terminal trajectories. The dash denotes an inapplicable diversity metric.', '']
    def cell(row):
        return f"{row['errors']} / {row['catastrophic']} / " + ('—' if row['D'] is None else f"{row['D']:.3f}")
    lines += table(['Point', *MODELS], [[name, *(cell(p[name][m]) for m in MODELS)] for name in PANEL])
    lines += table(['Point', 'V6 + Post1', 'A + Post1','B + Post1'], [[name, *(cell(p[name][m]) for m in ('V6_Post1','A_Post1','B_Post1'))] for name in PANEL])
    lines += ['## W1 X-ray', '',
              f"The cohort contains {doc['xray']['failed']} frames where frozen V6 returned an incorrect word. Each cell is mean information-bit errors across all six trajectories / mean |u| on information spins. The JSON also stores the mean per-frame best-track error count.", '']
    lines += table(['Completed step','V6','A','B','C'], [[str(t), *(
        f"{doc['xray'][m][str(t)]['errors']:.3f} / {doc['xray'][m][str(t)]['mean_abs_u']:.3f}" for m in ('V6',*ARMS))] for t in XRAY])
    lines += ['## W3 runtime and parameter projection', '',
              'Median of five trials, eight frames × six tracks × 50 steps. GPU uses CUDA events and graph replay. CPU uses eager PyTorch with one thread. The #10 projection multiplies the relative recurrence cost by 59.2 s. Post1 shares its parent recurrence. Its separate final update and runtime-port effects are outside the extrapolation.', '']
    ct_, gt_ = [doc['timing'][x]['rows'] for x in ('cpu','cuda')]
    lines += table(['Decoder','GPU ms/step','GPU ratio','CPU ms/step','CPU ratio','Projected #10 s','All params','KiB'], [
        [m,f"{gt_[m]['ms_per_step']:.5f}",f"{gt_[m]['ratio']:.4f}",f"{ct_[m]['ms_per_step']:.5f}",
         f"{ct_[m]['ratio']:.4f}",f"{ct_[m]['projected_seconds']:.2f}",doc['parameters'][m]['total_scalars'],
         f"{doc['parameters'][m]['bytes']/1024.:.3f}"] for m in ('V6',*ARMS)])
    lines += ['## Training and rule audit', '',
              'AdamW used 1,200 updates per fit, a 2.0 gradient clip, 0.015 smooth winner temperature and seven supervised checkpoints. Online hard-frame mining used positive exact-likelihood-gap failures and low-margin correct fill after each refresh. Checkpoints at updates 400, 800 and 1,200 were ranked on separate synthetic graphs.', '']
    lines += table(['Arm/regime','Updates','Selected','Selection mean','Mined failures','Fit s'], [
        [k,r['updates'],r['selected'],f"{np.mean(r['selection'][r['selected']]):.4f}",
         r['ohfm']['positive_gap_failures'],f"{r['seconds']:.1f}"] for k,r in doc['training'].items()])
    lines += [
        '- Six independent trajectories use the same update and schedule. Track-specific random numbers enter only their own forward state.',
        '- The recurrence performs one synchronous state write per variable per step. A and B operate on K variable nodes. C operates on N variable nodes with symmetric pair coupling and explicit parity spins.',
        '- Persistent dynamic storage is node- or check-sized. The static graph and per-step row tensors are edge-sized. The BP benchmark has its own isolated message storage.',
        '- Post1 forms a cross-track agreement weighted terminal consensus of the analog trajectory states, takes one normalized gradient step through systematic parity products, and ranks its re-encoded word with exact pair likelihood.',
        '', '## Diagnosis', '']
    best = max(ARMS,key=lambda label:d[label]['mean']['all'])
    strongest = max(((label,point,delta) for label in VARIANTS for point,delta in d[label]['delta'].items()),key=lambda x:x[2])
    lines += [f"**{best}** led the three base arms with {d[best]['mean']['all']:+.4f} points/H overall and {d[best]['mean']['W']:+.4f} on W1–W4.", '',
              f"The largest pointwise delta among the tested variants was **{strongest[2]:+.4f}** for {strongest[0]} at {strongest[1]}. The group thresholds for fusing a mechanism are +4.0 on W or +1.5 on H.", '']
    for arm in ARMS:
        arr = doc['xray'][arm]
        r10,r20,r50 = [arr[str(i)] for i in (10,20,50)]
        lines += [f"- **{arm}** moved from {r10['errors']:.3f} to {r20['errors']:.3f} errors at steps 10 and 20. Its terminal error count was {r50['errors']:.3f} at |u|={r50['mean_abs_u']:.3f}. Group gains were {d[arm]['mean']['W']:+.4f} on W, {d[arm]['mean']['G']:+.4f} on G and {d[arm]['mean']['H']:+.4f} on H."]
    local = [f"{name} ({'W' if x['W_local'] else 'H'})" for name, x in d.items() if x['W_local'] or x['H_local']]
    signal = ', '.join(local) if local else 'None'
    lines += ['', f'Variants meeting a regime-level mechanism threshold — {signal}.', '', 'The JSON stores paired frame errors, likelihoods, training snapshots and timing trials.', '', '## Post1 ablation', '']
    post_rows = []
    for parent in ('V6', *ARMS):
        label = parent+'_Post1'
        gains = [p[x][label]['score']-p[x][parent]['score'] for x in PANEL]
        raised = [sum(a>b+1e-9 for a,b in zip(p[x][label]['likelihood'], p[x][parent]['likelihood'])) for x in PANEL]
        post_rows.append([parent, f'{np.mean(gains):+.4f}', f'{min(gains):+.4f}', f'{max(gains):+.4f}', sum(raised)])
    lines += table(['Parent', 'Mean gain', 'Min gain', 'Max gain', 'Frames with higher likelihood'], post_rows)
    REPORT.write_text('\n'.join(lines), encoding='utf-8')
    log('REPORT', REPORT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('all','baselines','arms','timing','report'), default='all')
    stage = parser.parse_args().stage
    doc,cases = init()
    if stage in ('all','baselines'):
        baselines(doc,cases)
    if stage in ('all','arms'):
        arms(doc,cases)
        oracle(doc)
    if stage in ('all','timing'):
        timing(doc,cases['W3'])
    if stage in ('all','report'):
        decide(doc)
        report(doc)


if __name__ == '__main__':
    main()
