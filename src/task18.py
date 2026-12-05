"""Task 18: isolated half-rate, paired SPSA on the archived six-trajectory readout."""
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
import json
import math
from statistics import fmean
import subprocess
import time

import numpy as np

import synth_data as sd
from task15 import ROOT, compile_decoder, decode, input_bytes, replace_once

WEIGHTS = ROOT / 'weights'
BUILD = ROOT / '.task18'
V10 = ROOT / 'submission/main_v10.rs'
V11 = ROOT / 'submission/main_v11_candidate.rs'
TRAIN, DEV, BLIND = 180501, 180511, (180521, 180522)
TRAIN_SNR = (5.5, 6., 6.5, 7., 7.5, 8.)
EVAL_SNR = (5.75, 6.50, 7.00, 7.75)
RWS = (6, 7, 8, 9)
NAMES = ('eta24_rw6', 'eta24_rw9', 'eta49_rw6', 'eta49_rw9', 'h0', 'h49')
LOW = np.array([0., 0., 0., 0., -.12, -.12])
HIGH = np.array([.6, .6, .6, .6, .12, .12])
START = np.array([.25*24/49, .25*24/49, .25, .25, 0., 0.])
ARMS = {'C0': 1, 'J64': 2, 'C64': 3}


def experimental_source(original):
    source, _, main = original.partition('\nfn main() -> io::Result<()> {')
    routing = main[main.index('    let m = graph.row_w.len();'):main.index('    let mut decoded =')]

    def patch(before, after):
        nonlocal source
        source = replace_once(source, before, after)

    patch('    eps_raw: Vec<Lanes>,', '''    eps_raw: Vec<Lanes>,
    task18_m: Vec<Lanes>,
    task18_bias: Lanes,
    task18_valid: [bool; WIDTH],''')
    anchor = '            eps_raw: vec![[0.0; WIDTH]; n],'
    patch(anchor, anchor + '''
            task18_m: vec![[0.0; WIDTH]; n],
            task18_bias: [0.0; WIDTH],
            task18_valid: [false; WIDTH],''')
    patch('llr: &[f32], qam_var: Option<f64>) -> (usize, Lanes, [bool; WIDTH])',
          'llr: &[f32], qam_var: Option<f64>, iv: &Intervention) -> (usize, Lanes, [bool; WIDTH])')
    anchor = '        self.qam_u.fill([0.0; WIDTH]);'
    patch(anchor, anchor + '\n        self.task18_valid.fill(false);\n        self.task18_bias.fill(0.0);')
    anchor = '            for (r, &v) in self.r.iter_mut().zip(word) { r[lane] = v / rms; }'
    patch(anchor, anchor + '''
            if iv.physics.is_some() && iv.centered {
                for (m, &v) in self.task18_m.iter_mut().zip(word) { m[lane] = (v * 0.5).tanh(); }
            }''')
    patch('''            if let Some(var) = qam_var {
                bias[lane] = (-0.2 / var) as f32 / rms;
                qam_valid[lane] = bias[lane].is_finite();
                if qam_valid[lane] {''', '''            if let Some(var) = qam_var.or(iv.physics) {
                let physical_bias = (-0.2 / var) as f32 / rms;
                let valid = physical_bias.is_finite();
                if qam_var.is_some() {
                    bias[lane] = physical_bias;
                    qam_valid[lane] = valid;
                }
                self.task18_valid[lane] = valid && iv.physics.is_some();
                self.task18_bias[lane] = physical_bias;
                if valid {''')
    for old in ('bias, field_valid); }', 'bias, field_valid);\n            }', 'bias, field_valid);\n            // Swap',
                'qam_valid: [bool; WIDTH]) {\n        self.trajectory', 'bias, qam_valid);',
                'qam_valid: [bool; WIDTH]) {\n        let (schedule, blocks)'):
        new = old.replace('field_valid)', 'field_valid, iv)').replace('bias, qam_valid)', 'bias, qam_valid, iv)')
        new = new.replace('qam_valid: [bool; WIDTH])', 'qam_valid: [bool; WIDTH], iv: &Intervention)')
        patch(old, new)
    anchor = '            let tilt = if s == 0 { 0.0 } else { schedule.sigma_r * (remaining * remaining) };'
    patch(anchor, anchor + '''
            let (eta18, chi18) = if iv.physics.is_some() { (iv.eta[t], iv.chi[t]) } else { (0.0, 1.0) };''')
    anchor = '                    } else { r_eff };'
    patch(anchor, anchor + '''
                    let field = if eta18 == 0.0 { field } else {
                        let other = self.spins[i ^ 1];
                        let u = self.qam_u[i / 2];
                        let m = self.task18_m[i ^ 1];
                        array::from_fn(|l| {
                            if !self.task18_valid[l] { return field[l]; }
                            let target = if iv.centered { r_eff[l] + 2.0 * u[l] * (other[l] - m[l]) }
                                else if i & 1 == 0 { 2.0 * (2.0 + other[l]) * u[l] }
                                else { 2.0 * (u[l] * other[l] + self.task18_bias[l]) };
                            field[l] + eta18 * (target - field[l])
                        })
                    };''')
    anchor = '                        let check = (xi_eff[lane] * (1.0 - gate * s2)) * check_eff;'
    patch(anchor, anchor + '''
                        let check = if self.task18_valid[lane] { chi18 * check } else { check };''')
    patch('qam_sel: f32, alpha: f32) {', 'qam_sel: f32, alpha: f32, iv: &Intervention) {')
    patch('llr, qam_var);', 'llr, qam_var, iv);')
    bridge = (ROOT / 'src/task18_panel.rs').read_text(encoding='utf-8-sig')
    low_four = (ROOT / 'src/low_four.rs').as_posix()
    return source + main[main.index('\nconst CLASS_WORDS:'):] + '\n' + bridge.replace('    // ARCHIVED_ROUTING\n', routing) + f'\n#[path = "{low_four}"] mod low_four;\n'


class Panel:
    def __init__(self):
        src, dll = BUILD / 'panel.rs', BUILD / 'task18.dll'
        src.write_text(experimental_source(V11.read_text(encoding='utf-8')), encoding='utf-8')
        subprocess.run(['rustc', '--edition=2024', '--crate-type=cdylib', '-O', '-Dwarnings',
                        '-A', 'dead_code', '-A', 'unused_imports', '-A', 'linker_messages',
                        str(src), '-o', str(dll)], check=True)
        lib = ct.CDLL(str(dll))
        self.measure = lib.task18_panel
        self.measure.argtypes = [ct.c_size_t]*4 + [ct.c_float, ct.c_uint8, ct.c_uint8] + [ct.c_void_p]*5
        self.measure.restype = None
        self.build = lib.qaia_low_four
        self.build.argtypes = [ct.c_size_t]*4 + [ct.c_uint64, ct.c_void_p]
        self.build.restype = ct.c_int32

    def __call__(self, case, arm, theta, detail=0):
        (q, packed, llr, truth) = case
        n, k, b = (q[x] for x in ('n', 'k', 'b'))
        out = np.empty((1, b, b*n)[detail], dtype=np.uint32)
        a = np.ascontiguousarray(theta, dtype=np.float32)
        start = time.perf_counter()
        self.measure(n, k, b, packed.shape[1], q['snr'], arm, detail, packed.ctypes.data,
                     llr.ctypes.data, truth.ctypes.data, a.ctypes.data, out.ctypes.data)
        return out, time.perf_counter() - start

    def case(self, seed, ordinal, n, rw, snr, perturb, b):
        graph_rng, word_rng = map(np.random.default_rng, np.random.SeedSequence([seed,n,rw,ordinal,int(perturb)]).spawn(2))
        k = n//2
        if perturb:
            # At rw9 move the mean inward; at rw6 the existing [5,9] bounds permit genuine variation.
            row_deg, col_deg = sd._make_degree_profiles(k, k, .5, graph_rng, rw-1, True, -.20 if rw == 9 else 0.)
            _, rows = sd.generate_sparse_p(k, k, row_deg, col_deg, graph_rng)
            # Count 4-cycles, each repeated unordered pair of info columns contributes choose(count,2).
            pairs = [np.asarray([int(a)*k+int(c) for j,a in enumerate(row) for c in row[j+1:]]) for row in rows]
            _, counts = np.unique(np.concatenate(pairs), return_counts=True)
            cycles = int(np.sum(counts*(counts-1)//2))
        else:
            rows = np.empty((k, rw-1), dtype=np.int32)
            cycles = self.build(k, k, rw-1, rw-1, int(graph_rng.bit_generator.random_raw()), rows.ctypes.data)
            if cycles < 0:
                raise RuntimeError(f'low-four builder could not construct {n=} {rw=} {seed=} {ordinal=}')
            row_deg = col_deg = np.full(k, rw-1)
        assert row_deg.min() >= 4 and row_deg.max() <= 8
        assert (row_deg.min() < row_deg.max()) == perturb
        assert all(len(row) == d and np.all(row[:-1] < row[1:]) for row,d in zip(rows,row_deg,strict=True))
        assert np.array_equal(np.bincount(np.concatenate(rows), minlength=k), col_deg)
        packed = np.full((k, 9), n, dtype=np.int32)
        packed[np.arange(9) < row_deg[:, None]] = np.concatenate(rows)
        packed[np.arange(k), row_deg] = np.arange(k, n)
        truth = word_rng.integers(0, 2, (b, k), dtype=np.uint8)
        parity = np.stack([np.bitwise_xor.reduce(truth[:, row], axis=1) for row in rows], axis=1)
        llr = sd.modulate_awgn_llr_16qam(np.concatenate((truth, parity), axis=1), snr, word_rng).astype(np.float32)
        meta = dict(id=f'{seed}-N{n}-rw{rw}-{snr:.2f}-{"P" if perturb else "R"}', seed=seed,
                    n=n, k=k, b=b, rw=rw, snr=snr, perturb=perturb, ordinal=ordinal,
                    row_mean=float(row_deg.mean()+1), row_hist=np.bincount(row_deg+1, minlength=10)[5:].tolist(),
                    info_degree_min=int(col_deg.min()), info_degree_max=int(col_deg.max()), four_cycles=cycles)
        return meta, packed, np.ascontiguousarray(llr), truth


def archive_input(case):
    q, packed, llr, _ = case
    n, k = q['n'], q['k']
    h = np.zeros((k, n+1), dtype=np.uint8)
    h[np.arange(k)[:,None], packed] = 1
    return input_bytes(dict(N=n, K=k, B=q['b'], snr=q['snr'], H=h[:,:n], P=h[:,:k], llr=llr))


def train(panel, exe, pool):
    # Training inputs and SPSA directions use separate seed namespaces.
    rng = np.random.default_rng(np.random.SeedSequence([TRAIN, 0]))
    centers = np.tile((START-LOW)/(HIGH-LOW), (2,1))
    m, v = np.zeros_like(centers), np.zeros_like(centers)
    receipt, sweep = [], np.zeros(2)
    elapsed = 0.
    align = None
    for step in range(64):
        begin = time.perf_counter()
        n = (648,1296)[step % 2]
        cases = [panel.case(TRAIN, step, n, rw, TRAIN_SNR[(step//4+step%4+rw-6) % len(TRAIN_SNR)],
                            bool((step//2+rw)%2), 192) for rw in RWS]
        if step == 0:
            t0 = time.perf_counter()
            case = cases[0]
            baseline, _ = decode(exe, archive_input(case), (192,n))
            neutral, _ = panel(case, ARMS['C64'], np.zeros(6), 2)
            mismatch = int(np.count_nonzero(neutral != baseline.ravel()))
            assert mismatch == 0, f'neutral experimental v11 differs on {mismatch} bits'
            align = dict(case=case[0], bits=int(baseline.size), mismatches=mismatch, seconds=time.perf_counter()-t0)
            begin += align['seconds']
            print('neutral alignment:', align, flush=True)
        radius = .12 + (.05-.12)*step/63
        delta = rng.choice((-1.,1.), 6)
        centers = np.clip(centers, radius, 1.-radius)
        perturbed = centers[:,None,:] + np.array([1.,-1.])[None,:,None]*radius*delta
        assert np.all((perturbed >= 0.) & (perturbed <= 1.))
        assert np.allclose(perturbed[:,0]-perturbed[:,1], 2*radius*delta, rtol=0, atol=1e-15)
        points = LOW + (HIGH-LOW)*perturbed
        jobs = [pool.submit(panel, case, arm, points[a,s])
                for a,arm in enumerate((2,3)) for s in range(2) for case in cases]
        results = [job.result() for job in jobs]
        errors = np.array([int(e[0]) for e,_ in results]).reshape(2,2,4)
        sweep += np.array([sec for _,sec in results]).reshape(2,8).sum(axis=1)
        losses = np.log((errors+.5)/(192*(n//2))).mean(axis=-1)
        g = ((losses[:,0]-losses[:,1])/(2*radius))[:,None]*delta
        m = .9*m + .1*g
        v = .999*v + .001*g*g
        t = step+1
        centers = np.clip(centers - .03*(m/(1-.9**t))/(np.sqrt(v/(1-.999**t))+1e-8), 0., 1.)
        elapsed += time.perf_counter()-begin
        receipt.append(dict(update=t, cases=[c[0] for c in cases], radius=radius,
                            direction=delta.astype(int).tolist(), errors=errors.tolist(), loss=losses.tolist()))
        print(f'train {t:02}/64 ({elapsed:.1f}s) J±={losses[0]} C±={losses[1]}', flush=True)
    params = dict(zip(('J64','C64'), (LOW+(HIGH-LOW)*centers).astype(np.float32).tolist(), strict=True))
    return params, dict(updates_per_arm=len(receipt), function_evals_per_arm=2*len(receipt),
                        h_evals_per_arm=8*len(receipt), seconds=elapsed, decoder_call_seconds=dict(zip(params,sweep.tolist())),
                        alignment=align, steps=receipt)


def metrics(errors, k, seconds):
    total = int(errors.sum())
    ktop = math.ceil(len(errors)*.02)
    top = int(np.partition(errors, -ktop)[-ktop:].sum())
    # errors/K > .08, with an exact strict integer comparison.
    severe = errors*100 > k*8
    tail = int(errors[severe].sum())
    return dict(errors=total, score=-10.*math.log10(max(total/(len(errors)*k),1e-10)), seconds=seconds,
                wrong_frames=int(np.count_nonzero(errors)), top2_frames=ktop, top2_errors=top,
                top2_error_share=top/total if total else None, frames_over_8pc=int(severe.sum()),
                errors_over_8pc=tail, over8_error_share=tail/total if total else None)


def evaluate(panel, exes, pool, seed, lengths, params):
    rows = []
    for n in lengths:
        for rw in RWS:
            for j,snr in enumerate(EVAL_SNR):
                for perturb in (False,True):
                    case = panel.case(seed,j,n,rw,snr,perturb,500)
                    q, _, _, truth = case
                    raw = archive_input(case)
                    archives = [(name,pool.submit(decode, exe, raw, (q['b'],n))) for name,exe in exes.items()]
                    trials = [(name,pool.submit(panel, case, ARMS[name], a, 1)) for name,a in params.items()]
                    for name,job in archives:
                        bits, sec = job.result()
                        q[name] = metrics(np.count_nonzero(bits[:,:q['k']] != truth, axis=1),q['k'],sec)
                    for name,job in trials:
                        e, sec = job.result()
                        q[name] = metrics(e,q['k'],sec)
                    q['paired'] = {name: {base: q[name]['score']-q[base]['score']
                                         for base in ('v10','v11','C0') if base != name}
                                   for name in ('v11',*params)}
                    if 'C64' in q and 'J64' in q:
                        q['paired']['C64']['J64'] = q['C64']['score']-q['J64']['score']
                    rows.append(q)
                    print(f'eval {q["id"]}', {v:q[v]['errors'] for v in (*exes,*params)}, flush=True)
    return rows


def contrast(rows, method, base):
    def diff(row):
        return row[method]['score'] - row[base]['score']

    def rw_means(subset):
        groups = {rw:[diff(x) for x in subset if x['rw'] == rw] for rw in RWS}
        return {rw:fmean(group) for rw,group in groups.items() if group}

    rws = rw_means(rows)
    counts = {rw:sum(r['rw'] == rw for r in rows) for rw in RWS}
    peak = max(rows, key=lambda r:diff(r)/(4*counts[r['rw']]))
    drop = [r for r in rows if r is not peak] if diff(peak)>0 else rows
    switches = [r['id'] for r in rows if (r[method]['errors']==0) != (r[base]['errors']==0)]
    nonswitch = rw_means([r for r in rows if r['id'] not in switches])
    return dict(delta=fmean(rws.values()), rw=rws, positive_rw=sum(x>0 for x in rws.values()),
                without_peak=fmean(rw_means(drop).values()), peak=peak['id'] if drop is not rows else None,
                peak_delta=diff(peak) if drop is not rows else None,
                without_zero_switch=fmean(nonswitch.values()) if nonswitch else None,
                without_zero_switch_rw_count=len(nonswitch), zero_switch_ids=switches)


def gate(c, threshold):
    return c['delta'] >= threshold and c['positive_rw'] >= 3 and c['without_peak'] > 0.


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def main():
    param_path = WEIGHTS / 'task18_params.json'
    result_path = WEIGHTS / 'task18_cases.json'
    if param_path.exists() or result_path.exists():
        raise RuntimeError('Task 18 results already exist; refusing to overwrite or reopen evaluation.')
    BUILD.mkdir(exist_ok=True)
    panel = Panel()
    exes = {label:compile_decoder(BUILD, f'task18_{label}', path=path)
            for label,path in (('v10',V10),('v11',V11))}
    with ThreadPoolExecutor(max_workers=4) as pool:
        params, training = train(panel, exes['v11'], pool)
        param_doc = dict(order=NAMES, initial=START.tolist(), trained=params, training=training, frozen=None)
        dump(param_path, param_doc)
        eval_params = {'C0': START.tolist()} | params
        dev = evaluate(panel, exes, pool, DEV, (1296,), eval_params)
        assert len(dev) == 32
        comparisons = (('v11','v10'),*(('C0',x) for x in ('v10','v11')),
                       *((p,x) for p in params for x in ('v10','v11','C0')),('C64','J64'))
        summary = lambda rows: {f'{m}-{b}':contrast(rows,m,b) for m,b in comparisons}
        dev_c = summary(dev)
        eligible = [p for p in ('J64','C64') if gate(dev_c[f'{p}-v11'], .25)]
        both_below_c0 = all(dev_c[f'{p}-C0']['delta'] < 0. for p in params)
        frozen = max(eligible, key=lambda p:dev_c[f'{p}-v11']['delta']) if eligible and not both_below_c0 else None
        document = dict(development=dict(seed=DEV, cases=dev, comparisons=dev_c, eligible=eligible,
                                         both_below_c0=both_below_c0), frozen=frozen, blind=[], expand=False)
        dump(result_path, document)
        print('development:', {p:dev_c[f'{p}-v11'] for p in eval_params}, f'{frozen=}', flush=True)
        if not frozen:
            return
        # Seal the selection and both fixed read-only arms in a local receipt before opening either blind seed.
        param_doc['frozen'] = dict(winner=frozen, read_only_blind_controls=eval_params, rule='two independent panels')
        dump(param_path, param_doc)
        for seed in BLIND:
            blind = evaluate(panel, exes, pool, seed, (1296,1944), eval_params)
            assert len(blind) == 64
            c = summary(blind)
            document['blind'].append(dict(seed=seed, cases=blind, comparisons=c, passed=gate(c[f'{frozen}-v11'], .50)))
            dump(result_path, document)
        document['expand'] = all(x['passed'] for x in document['blind'])
        dump(result_path, document)


if __name__ == '__main__':
    main()
