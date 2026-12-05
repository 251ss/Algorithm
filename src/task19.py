"""Task 19: paired, isolated half-rate trials. No contest files are modified."""
import argparse
import ctypes as ct
import itertools
import json
import math
from statistics import fmean
import subprocess
import time

import numpy as np

from task15 import ROOT
from task18 import Panel, RWS, EVAL_SNR, V11

BUILD = ROOT / '.task19'
WEIGHTS = ROOT / 'weights'
TRAIN, DEV, BLIND = 191501, 191511, (191521, 191522)
METHODS = ('V11-H', 'A', 'B')
DESIGN = tuple(itertools.product(RWS, enumerate(EVAL_SNR), (False, True)))


def rust_source():
    source, main = V11.read_text(encoding='utf-8').split('\nfn main() -> io::Result<()> {')
    routing = main[main.index('    let m = graph.row_w.len();'):main.index('    let mut decoded =')]
    routing = routing.replace('    let plans = make_plans(&graph, &raw, low.as_ref(), snr, mode, qam_var);\n', '')
    # Keep the archive's route and readout fields verbatim in the candidate selector.
    fields = source[source.index('        let lanes = llr.len() / n;'):source.index('        #[cfg(target_arch = "x86_64")]\n        let avx')]
    fields = fields.replace('self.', 'work.')
    config = main[main.index('const CLASS_WORDS:'):]
    offline_graph = (ROOT/'src/low_four.rs').read_text(encoding='utf-8').replace('//! Offline', '// Offline', 1)
    panel = (ROOT/'src/task19_panel.rs').read_text(encoding='utf-8')
    return (source + '\n' + config + '\n' + offline_graph + '\n' + panel + '''
fn archived_route(graph: &Graph, n: usize, k: usize, snr: f32)
    -> ([f32; WORDS], Option<[f32; WORDS]>, u8, Option<f64>, f32, f32) {
''' + routing + '''    (raw, low, mode, qam_var, qam_sel, alpha)
}
fn archived_fields(work: &mut Workspace, n: usize, llr: &[f32], qam_var: Option<f64>) -> (Lanes, [bool; WIDTH]) {
''' + fields + '''    let _ = lanes;
    (bias, qam_valid)
}
''')


def ptr(a):
    return None if a is None else a.ctypes.data


class RustPanel:
    case = Panel.case  # Task 18 graph and channel generator without its experimental decoder.

    def __init__(self):
        BUILD.mkdir(exist_ok=True)
        source, dll = BUILD/'panel.rs', BUILD/'task19.dll'
        text = rust_source()
        if not dll.exists() or not source.exists() or source.read_text(encoding='utf-8') != text:
            source.write_text(text, encoding='utf-8')
            subprocess.run(['rustc', '--edition=2024', '--crate-type=cdylib', '-O', '-Dwarnings',
                            '-A', 'dead_code', '-A', 'unused_imports', '-A', 'linker_messages',
                            str(source), '-o', str(dll)], check=True)
        lib = ct.CDLL(str(dll))
        self.run = lib.t19_decode
        self.run.argtypes = [ct.c_size_t]*3+[ct.c_float,ct.c_uint8]+[ct.c_void_p]*9
        self.run.restype = None
        self.init = lib.t19_init
        self.init.argtypes = [ct.c_size_t]*2+[ct.c_void_p]*3
        self.init.restype = None
        self.build = lib.qaia_low_four
        self.build.argtypes = [ct.c_size_t]*4+[ct.c_uint64,ct.c_void_p]
        self.build.restype = ct.c_int32

    def initial(self, llr):
        b,n = llr.shape
        r = np.empty_like(llr)
        x = np.empty((b,6,n), np.float32)
        self.init(n,b,ptr(llr),ptr(r),ptr(x))
        return r,x

    def decode(self, case, table=None, supplied=None, audit=False):
        q, packed, llr, _ = case
        b,n = llr.shape
        ids = np.empty(b,np.uint8)
        # Zero-length, non-null buffers for unused Rust slices.
        ends = np.empty((b,6,n) if supplied is None else 0,np.uint8)
        bits = np.empty((b,n) if supplied is None else 0,np.uint8)
        old = np.zeros(b if table is None and supplied is None else 0,np.uint8)
        count = np.zeros((b,7+6*n) if audit else 0,np.uint8)
        mode = 2 if supplied is not None else 0 if table is None else 3 if audit else 1
        start = time.perf_counter()
        self.run(n,b,packed.shape[1],q['snr'],mode, *map(ptr,(packed,llr,table,supplied,ends,ids,bits,old,count)))
        return ids, ends, bits, old, count, time.perf_counter()-start


def dump(path, obj):
    new = path.with_suffix('.tmp')
    new.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    new.replace(path)


def metrics(truth, ids, ends, bits, old, seconds):
    b,k = truth.shape
    assert (ids < 6).all() and np.array_equal(ends[np.arange(b),ids],bits)
    actual = np.count_nonzero(bits[:,:k] != truth,axis=-1)
    oracle = np.count_nonzero(ends[:,:,:k] != truth[:,None,:],axis=-1).min(axis=1)
    total = int(actual.sum())
    ber = total/(b*k)
    counts = dict(errors=total, oracle_errors=int(oracle.sum()), selection_excess=int((actual-oracle).sum()),
                  ber=ber, score=-10*math.log10(max(ber,1e-10)), seconds=seconds,
                  nonoracle_frames=int((actual>oracle).sum()), winner_hist=np.bincount(ids,minlength=6).tolist())
    assert counts['oracle_errors'] + counts['selection_excess'] == total
    if len(old):
        counts['legacy_outside_frames'] = int(old.sum())
    return counts


def assess(rows, arm, threshold, base='V11-H'):
    def delta(r):
        return r[arm]['score']-r[base]['score']
    def means(rs):
        return {rw:fmean(delta(r) for r in rs if r['rw']==rw) for rw in RWS}
    rw = means(rows)
    n_rw = {w:sum(r['rw']==w for r in rows) for w in RWS}
    peak = max(rows,key=lambda r:delta(r)/(len(RWS)*n_rw[r['rw']]))
    removed = [r for r in rows if r is not peak] if delta(peak)>0 else rows
    mean = fmean(rw.values())
    snr = fmean(means([r for r in rows if r['snr']==7.75]).values())
    without = fmean(means(removed).values())
    checks = dict(threshold=mean>=threshold, positive_rw=sum(v>0 for v in rw.values())>=3,
                  without_peak=without>0, rw9=rw[9]>=-.05, snr775=snr>=-.05)
    return dict(delta=mean, rw=rw, snr775=snr, without_peak=without,
                removed_id=peak['id'] if removed is not rows else None, checks=checks, passed=all(checks.values()))


def evaluate(panel, seed, lengths, arms, params):
    path = BUILD/f'{seed}-{arms[0]}.json'
    rows = json.loads(path.read_text(encoding='utf-8')) if path.exists() else []
    design = list(itertools.product(lengths,DESIGN))
    assert len(rows) <= len(design)
    for n,(rw,(ordinal,snr),perturb) in design[len(rows):]:
        case = panel.case(seed,ordinal,n,rw,snr,perturb,500)
        q,_,_,truth = case
        for arm in arms:
            table = None if arm=='V11-H' else np.asarray(params[arm]['table'],dtype=np.float32)
            ids,ends,bits,old,_,sec = panel.decode(case,table)
            q[arm] = metrics(truth,ids,ends,bits,old,sec)
        rows.append(q)
        dump(path,rows)
        print(q['id'],{arm:(q[arm]['errors'],round(q[arm]['seconds'],3)) for arm in arms},flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage',choices=['baseline','train','develop','blind'])
    args = parser.parse_args()
    panel = RustPanel()
    result_path = WEIGHTS/'task19_per_h.json'
    params_path = WEIGHTS/'task19_params.json'
    if args.stage=='baseline':
        evaluate(panel,DEV,(1296,),['V11-H'],{})
        return
    if args.stage=='train':
        from task19_train import train
        if params_path.exists():
            raise SystemExit('Fixed training results already exist; no retraining.')
        train(panel,params_path)
        return
    params = json.loads(params_path.read_text(encoding='utf-8'))['arms']
    if args.stage=='develop':
        baseline = json.loads((BUILD/f'{DEV}-V11-H.json').read_text(encoding='utf-8'))
        assert len(baseline)==32
        candidates = evaluate(panel,DEV,(1296,),['A','B'],params)
        for r,base in zip(candidates,baseline,strict=True):
            assert r['id']==base['id']
            r['V11-H'] = base['V11-H']
        gates = {arm:assess(candidates,arm,.25) for arm in ('A','B')}
        winner = max((arm for arm in ('A','B') if gates[arm]['passed']),key=lambda arm:gates[arm]['delta'],default=None)
        contrast = assess(candidates,'B',0,'A')
        for key in ('checks','passed'):
            del contrast[key]  # Descriptive comparison, not an advance gate.
        data = dict(development=candidates, development_gates=gates, B_minus_A=contrast, frozen=winner)
        assert not result_path.exists(), 'Do not overwrite a previously frozen decision.'
        dump(result_path,data)
        print(gates,'frozen:',winner,flush=True)
        return
    data = json.loads(result_path.read_text(encoding='utf-8'))
    winner = data['frozen']
    if winner is None:
        raise SystemExit('No arm passed development. Blind seeds remain unopened.')
    arms = ['V11-H',winner]+(['A'] if winner=='B' else [])
    for seed in BLIND:
        key = f'blind_{seed}'
        if key not in data:
            rows = evaluate(panel,seed,(1296,1944),arms,params)
            data[key] = dict(rows=rows,gate=assess(rows,winner,.50))
            dump(result_path,data)
    data['recommend_expand'] = all(data[f'blind_{s}']['gate']['passed'] for s in BLIND)
    dump(result_path,data)


if __name__=='__main__':
    main()
