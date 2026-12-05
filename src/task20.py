"""Task 20: prespecified half-rate panel; use Rust endpoints, no training or public inputs."""
import ctypes as ct
import itertools
import json
import math
import os
from pathlib import Path
from statistics import fmean
import subprocess
import tempfile
import time

import numpy as np

from task15 import ROOT, replace_once
from task18 import Panel, RWS, EVAL_SNR
from task19 import assess, dump, metrics, ptr, rust_source as task19_source

OUT = ROOT / 'weights/task20_per_h.json'
STRENGTHS = (0.25, 0.50, 1.00)
FITTING = 200501
DEVELOPMENT = 200511
BLIND = (200521, 200522)
MODES = {'V11-H': 0, 'V4-H': 1, 'W': 2, 'X': 3}
WORKERS = 8


def v4_source():
    text = (ROOT/'submission/main_v4.rs').read_text(encoding='utf-8')
    body, archive_main = text.split('\nfn main() -> io::Result<()> {', 1)
    # Share the original H with the readout; the archive's offline input parser is unused.
    body = body[:body.index('fn bad_input(')] + body[body.index('struct NodeStep {'):]
    body = body[:body.index('        // Reference sigma uses x >= 0,')]+'''\
        for (l, word) in ends.chunks_exact_mut(n).enumerate() {
            for (bit, x) in word.iter_mut().zip(&self.x) { *bit = u8::from(!(x[l] >= 0.0)); }
        }
    }
}

'''+body[body.index('#[inline]\nfn accumulate('):]

    def patch(before, after):
        nonlocal body
        body = replace_once(body, before, after)

    patch('    signs: Vec<[u8; 2]>,\n', '')
    patch('            signs: vec![[0; 2]; n],\n', '')
    patch('graph.row_w.iter().copied().max().unwrap_or(0)', '16')  # prefix only
    patch('    fn decode(\n', '    fn evolve<const MODE: u8>(\n')
    patch('        out: &mut [u8],\n', '''\
        ends: &mut [u8],
        plan: Option<&PairPlan>,
        a: f32,
''')
    original = '''\
        for step in &schedule.steps {
'''
    patch(original, '''\
        for (t, step) in schedule.steps.iter().enumerate() {
            let rho = if MODE == 1 { 0.0 } else { a * (1.0 - t as f32 / (STEPS - 1) as f32) };
''')
    patch('''\
            for (row, &lam_tau) in graph.rows().zip(&step.lam_tau) {
                accumulate(
                    row,
                    &self.spins,
                    &mut self.agg,
                    &mut self.prefix,
                    lam_tau,
                    step.tau,
                    step.omega,
                );
            }
''', '''\
            let active = if rho != 0.0 { plan } else { None };
            for (h, (row, &lam_tau)) in graph.rows().zip(&step.lam_tau).enumerate() {
                let xor = active.and_then(|p| p.xor_rows.get(p.replaced[h]));
                if let Some(xor) = xor {
                    accumulate::<1>(row, &self.spins, &mut self.agg, &mut self.prefix,
                                    lam_tau, step.tau, step.omega, rho);
                    if MODE == 3 {
                        accumulate::<2>(xor.cols(), &self.spins, &mut self.agg, &mut self.prefix,
                                        lam_tau, step.tau, step.omega, rho);
                    }
                } else {
                    accumulate::<0>(row, &self.spins, &mut self.agg, &mut self.prefix,
                                    lam_tau, step.tau, step.omega, 0.0);
                }
            }
''')
    patch('fn accumulate(\n', 'fn accumulate<const CHANGE: u8>(\n')
    patch('    omega: f32,\n) {', '    omega: f32,\n    rho: f32,\n) {')
    patch('    let factor: Lanes = full.map(|p| lam_tau * (1.0 - omega * p) / (1.0 + tau * p));', '''\
    let mut factor: Lanes = full.map(|p| lam_tau * (1.0 - omega * p) / (1.0 + tau * p));
    if CHANGE != 0 {
        let scale = if CHANGE == 1 { 1.0-rho } else { rho };
        for v in &mut factor[3..STATES] { *v *= scale; }
    }''')
    patch('        *a = array::from_fn(|s| a[s] + p[s]);', '''\
        *a = array::from_fn(|s| {
            if CHANGE == 2 && !(3..STATES).contains(&s) { a[s] } else { a[s] + p[s] }
        });''')
    return body + '\n' + archive_main[archive_main.index('const LENGTHS:'):]


def rust_source():
    # Reuse the exact route, channel fields and hard readout of Task 19, not its A/B paths.
    full = task19_source()
    v11, panel = full.split('// Task 19 experiment driver;', 1)
    topology = panel[panel.index('    fn topology('):panel.index('    fn initialize<')]
    readout = panel[panel.index('    fn readout('):panel.index('    // Mode 0:')]
    helpers = panel[panel.index('\nfn archived_route('):]
    task20 = (ROOT/'src/task20_panel.rs').read_text(encoding='utf-8')
    return v11 + topology + readout + helpers + replace_once(task20, '    // @V4_ARCHIVE@', v4_source())


class RustPanel:
    case = Panel.case

    def __init__(self, source):
        exe = source.with_name('task20.dll')
        compile_rust(source, ['--crate-type=cdylib'], exe)
        self._lib = lib = ct.CDLL(str(exe))
        self.run = lib.t20_decode
        self.run.argtypes = [ct.c_size_t]*4+[ct.c_float, ct.c_uint8, ct.c_float]+[ct.c_void_p]*6
        self.run.restype = None
        self.build = lib.qaia_low_four
        self.build.argtypes = [ct.c_size_t]*4+[ct.c_uint64, ct.c_void_p]
        self.build.restype = ct.c_int32

    def decode(self, case, method, a):
        q, packed, llr, truth = case
        b, n = llr.shape
        ends, bits = np.empty((b,6,n),np.uint8), np.empty((b,n),np.uint8)
        ids, hist = np.empty(b,np.uint8), np.zeros((b,27),np.uint16)
        start = time.perf_counter()
        self.run(n, b, packed.shape[1], WORKERS, q['snr'], MODES[method], a,
                 *map(ptr, (packed,llr,ends,bits,ids,hist)))
        seconds = time.perf_counter() - start
        stats = metrics(truth, ids, ends, bits, (), seconds)
        info_errors = np.count_nonzero(ends[:,:,:q['k']] != truth[:,None,:], axis=-1)
        sums = hist.sum(axis=0)
        orig, xor = sums[17:], sums[:17]
        assert (hist[:,:17].sum(axis=1) <= (n//2)//8).all()
        assert int(orig.sum()) == int(xor.sum())
        stats.update(mean_pairs_per_frame=int(xor.sum())/b,
                     replaced_row_lengths={i:int(v) for i,v in enumerate(orig) if v},
                     planned_xor_lengths={i:int(v) for i,v in enumerate(xor) if v},
                     added_xor_lengths={i:int(v) for i,v in enumerate(xor) if v and method=='X'},
                     oracle_score=-10*math.log10(max(stats['oracle_errors']/truth.size,1e-10)),
                     slot_errors=info_errors.sum(axis=0).tolist())
        return stats, info_errors.min(axis=1)


def compile_rust(source, args, dest):
    subprocess.run(['rustc', '--edition=2024', '-O', '-C', 'target-cpu=native', '-Dwarnings',
                    '-A', 'dead_code', '-A', 'unused_imports', '-A', 'linker_messages',
                    *args, str(source), '-o', str(dest)], check=True)


def grouped_mean(rows, method, field='score'):
    return fmean(fmean(r[method][field] for r in rows if r['rw']==rw) for rw in RWS)


def evaluate(panel, seed, lengths, snrs, b, methods):
    rows = []
    for n,rw,(ordinal,snr),perturb in itertools.product(lengths,RWS,enumerate(snrs),(False,True)):
        case = panel.case(seed,ordinal,n,rw,snr,perturb,b)
        row = case[0]
        for label, method, a in methods:
            row[label], oracle = panel.decode(case,method,a)
            if method == 'V4-H':
                v4_oracle = oracle
            if method in ('X','W'):
                row[label]['oracle_frames_vs_v4'] = dict(better=int((oracle<v4_oracle).sum()),
                                                        worse=int((oracle>v4_oracle).sum()),
                                                        tied=int((oracle==v4_oracle).sum()))
        if 'W' in row:
            for field in ('mean_pairs_per_frame', 'replaced_row_lengths', 'planned_xor_lengths'):
                assert row['W'][field] == row['X'][field]
        rows.append(row)
        print(row['id'], {m:(row[m]['errors'], row[m]['oracle_errors'],round(row[m]['seconds'],3))
                          for m,_,_ in methods}, flush=True)
    return rows


def totals(rows, method):
    return {f:sum(r[method][f] for r in rows) for f in ('errors','oracle_errors','selection_excess','seconds')}


def gate(rows, threshold):
    out = assess(rows, 'X', threshold)
    out['delta_vs_w'] = grouped_mean(rows,'X') - grouped_mean(rows,'W')
    out['oracle_saved_vs_v4'] = totals(rows,'V4-H')['oracle_errors'] - totals(rows,'X')['oracle_errors']
    out['checks'].update(positive_vs_w=out['delta_vs_w']>0, improved_oracle=out['oracle_saved_vs_v4']>0)
    out['passed'] = all(out['checks'].values())
    return out


def run(panel):
    base = [('V4-H','V4-H',0.0), ('V11-H','V11-H',0.0)]
    grid = [(f'X@{a:.2f}', 'X', a) for a in STRENGTHS]
    rows = evaluate(panel,FITTING,(1296,),(6.50,7.75),256,base+grid)
    scores = {label:grouped_mean(rows,label) for label,_,_ in grid}
    selected, _, a = max(grid, key=lambda candidate:(scores[candidate[0]],-candidate[2]))
    actual_gain = scores[selected]-grouped_mean(rows,'V4-H')
    oracle_saved = totals(rows,'V4-H')['oracle_errors']-totals(rows,selected)['oracle_errors']
    fit = dict(seed=FITTING, rows=rows, scores=scores, selected=selected, a=a,
               actual_delta_vs_v4=actual_gain, oracle_saved_vs_v4=oracle_saved,
               checks=dict(positive_actual=actual_gain>0, improved_oracle=oracle_saved>0))
    fit['passed'] = all(fit['checks'].values())
    data = dict(workers=WORKERS, slots=6, updates=50, fitting=fit,
                decision='stopped_at_fitting' if not fit['passed'] else 'development_authorized')
    dump(OUT,data)
    print('FIT GATE', {k:v for k,v in fit.items() if k!='rows'}, flush=True)
    if not fit['passed']:
        return
    # W is an attribution control at the selected common a, never independently tuned.
    methods = base+[('W','W',a),('X','X',a)]
    rows = evaluate(panel,DEVELOPMENT,(1296,),EVAL_SNR,500,methods)
    dev_gate = gate(rows,.25)
    data.update(development=dict(seed=DEVELOPMENT, rows=rows, gate=dev_gate),
                decision='blind_authorized' if dev_gate['passed'] else 'stopped_at_development')
    dump(OUT,data)
    print('DEVELOPMENT GATE',dev_gate,flush=True)
    if not dev_gate['passed']:
        return
    data['blind'] = []
    for seed in BLIND:
        rows = evaluate(panel,seed,(1296,1944),EVAL_SNR,500,methods)
        blind_gate = gate(rows,.50)
        data['blind'].append(dict(seed=seed,rows=rows,gate=blind_gate))
        dump(OUT,data)
        print('BLIND GATE',seed,blind_gate,flush=True)
    data['decision'] = 'consider_expansion' if all(x['gate']['passed'] for x in data['blind']) else 'stopped_at_blind'
    dump(OUT,data)


def main():
    if OUT.exists():
        raise SystemExit(f'Existing Task 20 result; refusing to replay or overwrite {OUT}')
    if (os.cpu_count() or 0) < WORKERS:
        raise SystemExit(f'Expected at least {WORKERS} logical CPUs for the fixed comparison')
    # Release the DLL explicitly before TemporaryDirectory cleanup on Windows.
    with tempfile.TemporaryDirectory(prefix='qaia-task20-') as tmp:
        source = Path(tmp)/'panel.rs'
        source.write_text(rust_source(), encoding='utf-8')
        test = source.with_name('invariants.exe')
        compile_rust(source, ['--test'], test)
        subprocess.run([str(test), '--exact', 'v4::one_frame_invariants'], check=True)
        panel = RustPanel(source)
        try:
            run(panel)
        finally:
            if os.name == 'nt':
                import _ctypes
                _ctypes.FreeLibrary(panel._lib._handle)


if __name__ == '__main__':
    main()
