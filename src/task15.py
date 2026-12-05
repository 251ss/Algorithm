"""Task 15 synthetic-only replay; original v10/v11 compile from their archives."""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np

import eval as ev
import synth_data as sd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'weights/task15_cases.json'
ARCHIVE = ROOT / 'submission/main_v10.rs'
B = 500
GEOMETRIES = (('1/2', .5, 8, 7), ('2/3', 2/3, 5, 2), ('3/4', .75, 7, 2))
DIAG, DEV, BLIND = 150319, 150320, (150321, 150322)


def cases(seed, lengths, geometries=GEOMETRIES):
    for n in lengths:
        for ri, (rate, r, rw, d) in enumerate(geometries):
            lo, hi = sd.SNR_RANGES[r]
            for si, fraction in enumerate((.25, .5, .75)):
                for perturb in (False, True):
                    # At the lower endpoint (rw5), bounded rows cannot vary at fixed mean.
                    delta = .20 if rw == 5 and perturb else 0.
                    rng = np.random.default_rng(np.random.SeedSequence([seed, n, ri, si, int(perturb)]))
                    batch = sd.sample_batch(n, r, B, lo + fraction*(hi-lo), rng, d, perturb, delta)
                    sizes = np.count_nonzero(batch['H'], axis=1)
                    degrees = np.count_nonzero(batch['P'], axis=0)
                    assert np.all((5 <= sizes) & (sizes <= 9))
                    assert (int(sizes.min()) < int(sizes.max())) if perturb else np.all(sizes == rw)
                    meta = dict(n=n, k=batch['K'], b=B, rate=rate, rw=rw, snr=batch['snr'],
                                perturb=perturb, row_mean=float(sizes.mean()),
                                row_hist=np.bincount(sizes, minlength=10)[5:].tolist(),
                                info_degree_min=int(degrees.min()), info_degree_max=int(degrees.max()))
                    yield meta, batch


def dense_bits(bits):
    rows = np.empty((len(bits), 2*bits.shape[1]), dtype=np.uint8)
    rows[:, ::2] = bits + ord('0')
    rows[:, 1::2] = ord(' ')
    rows[:, -1] = ord('\n')
    return rows.tobytes()


def input_bytes(batch):
    n, k, b, snr = (batch[x] for x in ('N', 'K', 'B', 'snr'))
    llr = io.BytesIO()
    np.savetxt(llr, batch['llr'].astype(np.float32), fmt='%.9g')
    g = np.concatenate((np.eye(k, dtype=np.uint8), batch['P'].T), axis=1)
    return f'{n} {k} {b} {snr}\n'.encode() + dense_bits(batch['H']) + llr.getvalue() + dense_bits(g)


def compile_decoder(directory, name, *, path=None, source=None):
    if source is not None:
        path = directory / f'{name}.rs'
        path.write_text(source, encoding='utf-8')
    exe = directory / f'{name}.exe'
    subprocess.run(['rustc', '--edition=2024', '-O', '-Dwarnings', '-A', 'linker_messages',
                    str(path), '-o', str(exe)], check=True)
    return exe


def replace_once(source, before, after):
    if source.count(before) != 1:
        raise ValueError(f'Expected exactly one archived-source anchor: {before!r}')
    return source.replace(before, after, 1)


def probe_source(source):
    def patch(before, after):
        nonlocal source
        source = replace_once(source, before, after)

    patch('output: &mut [u8], qam_var', 'output: &mut [u8], probe: &mut [u8], qam_var')
    anchor = '        for (lane, word) in out.chunks_exact_mut(n).enumerate() {'
    patch(anchor, anchor + '''
            let frame = tile*WIDTH + lane;
            for (s, plane) in probe[frame*STATES*n..(frame+1)*STATES*n].chunks_exact_mut(n).enumerate() {
                for (i, bit) in plane.iter_mut().enumerate() { *bit = work.bit(i, lane, s, None); }
            }''')
    anchor = '    let mut decoded = vec![0u8; size];'
    patch(anchor, anchor + '\n    let mut probe = vec![0u8; size*STATES];')
    patch('for (chunk, (input, output)) in llr.chunks(chunk_size).zip(decoded.chunks_mut(chunk_size)).enumerate()',
          'for (chunk, ((input, output), trace)) in llr.chunks(chunk_size).zip(decoded.chunks_mut(chunk_size))\n'
          '            .zip(probe.chunks_mut(chunk_size*STATES)).enumerate()')
    patch('input, output, qam_var, qam_sel, alpha)', 'input, output, trace, qam_var, qam_sel, alpha)')
    begin = '    let mut line = vec![b\' \'; 2 * n];'
    end = '    writer.flush()'
    start = source.index(begin)
    stop = source.index(end, start)
    return source[:start] + '    writer.write_all(&decoded)?;\n    writer.write_all(&probe)?;\n' + source[stop:]


def decode(exe, raw, shape, *, trace=False, trace_states=6):
    t0 = time.perf_counter()
    proc = subprocess.run([str(exe)], input=raw, capture_output=True, check=True, timeout=120)
    elapsed = time.perf_counter()-t0
    if proc.stderr:
        raise RuntimeError(proc.stderr.decode(errors='replace'))
    if trace:
        b, n = shape
        bits = np.frombuffer(proc.stdout, dtype=np.uint8).reshape(b*n*(1+trace_states))
        assert bits.max() <= 1
    else:
        bits = ev.parse_bits_text(proc.stdout.decode('ascii'), *shape)
    return bits, elapsed


def score(pred, truth, k, secs):
    _, points, errors = ev.compute_ber_and_score(pred, truth, k)
    return dict(errors=errors, score=points, seconds=secs)


def measure_oracles(trace, truth, k):
    wrong = trace[:, :, :k] != truth[:, None, :k]
    best = int(wrong.sum(axis=2).min(axis=1).sum())
    common = int(wrong.all(axis=1).sum())
    assert 0 <= common <= best
    return dict(E_best6=best, E_common=common)


def diagnostic(exes, directory):
    rows = []
    spec = {'v10': ARCHIVE, 'v11': ROOT / 'submission/main_v11_candidate.rs'}
    probes = {v: compile_decoder(directory, f'probe_{v}', source=probe_source(path.read_text(encoding='utf-8')))
              for v, path in spec.items()}
    for meta, batch in cases(DIAG, (1296,)):
        raw, truth = input_bytes(batch), batch['codewords']
        b, n, k = (meta[x] for x in ('b', 'n', 'k'))
        for v, exe in exes.items():
            original, secs = decode(exe, raw, (b, n))
            stream, dt = decode(probes[v], raw, (b, n), trace=True)
            recorded = stream[:b*n].reshape(b, n)
            trace = stream[b*n:].reshape(b, 6, n)
            mismatches = int(np.count_nonzero(original != recorded))
            assert not mismatches, (v, meta, mismatches)
            meta[v] = score(original, truth, k, secs) | measure_oracles(trace, truth, k) | dict(
                mismatches=mismatches, compared=b*n, probe_seconds=dt)
        rows.append(meta)
        print('diag', n, meta['rate'], meta['snr'], meta['perturb'],
              *((v, meta[v]['errors'], meta[v]['E_best6'], meta[v]['E_common']) for v in exes), flush=True)
    return rows


def save(doc):
    tmp = DATA.with_suffix('.tmp')
    tmp.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    tmp.replace(DATA)


def gaps(rows, version='v10'):
    out = {}
    for rate, *_ in GEOMETRIES:
        subset = [r[version] for r in rows if r['rate'] == rate]
        e, best, common = (sum(r[x] for r in subset) for x in ('errors', 'E_best6', 'E_common'))
        out[rate] = dict(E_out=e, E_best6=best, E_common=common, g=(e-best)/max(1, e))
    return out


def split_source(source, gain):
    def patch(before, after):
        nonlocal source
        source = replace_once(source, before, after)

    # All hooks are in a temporary derivative of the archived original, not in submission/.
    patch('    col_deg: Vec<usize>,', '    col_deg: Vec<usize>,\n    split: Option<Box<SplitGraph>>,')
    patch('            col_deg: vec![0; n],', '            col_deg: vec![0; n],\n            split: None,')
    patch('    let graph = Graph::read(&mut scan, n, n - k)?;',
          '    let mut graph = Graph::read(&mut scan, n, n - k)?;')
    anchor = '    let plans = make_plans(&graph, &raw, low.as_ref(), snr, mode, qam_var);'
    patch(anchor, '    if AUX_GAIN > 0.0 { graph.split = Some(Box::new(SplitGraph::new(&graph))); }\n' + anchor)

    # Compute the original color/order before mapping the split factors onto those blocks.
    anchor = '        let mut nodes = vec![Vec::new(); k + 1];'
    patch(anchor, '        let graph = graph.dynamics();\n        colors.resize(graph.col_deg.len(), k);\n' + anchor)
    patch('let degree_logs: Vec<_> = graph\n', 'let dynamics = graph.dynamics();\n    let degree_logs: Vec<_> = dynamics\n')
    patch('let nodes = graph\n', 'let nodes = dynamics\n')
    patch('.zip(&degree_logs)\n                .map(|(&degree, &log_degree)| {',
          '.zip(&degree_logs)\n                .enumerate().map(|(i, (&degree, &log_degree))| {')
    patch('xi_deg: by_class(2, ct) * exp_f32(-gamma * log_degree + xi_offset),',
          'xi_deg: (by_class(2, ct) * exp_f32(-gamma * log_degree + xi_offset))\n'
          '                            * if i < graph.col_deg.len() { 1.0 } else { AUX_GAIN },')
    # Each child keeps the original row's scheduled strength, not one rerouted by smaller arity.
    anchor = '            let lam_tau = graph\n'
    patch(anchor, anchor.replace('let lam_tau =', 'let lam_tau: Vec<_> ='))
    anchor = '            Step { nodes, lam_tau, tau, omega, qam_lsb: shared(9), qam_msb: shared(10) }'
    patch(anchor, '            let lam_tau = if let Some(lift) = &graph.split {\n'
          '                lift.parent.iter().map(|&r| lam_tau[r]).collect()\n'
          '            } else { lam_tau };\n' + anchor)

    anchor = '    fn new(graph: &Graph) -> Self {\n        let n = graph.col_deg.len();'
    patch(anchor, anchor + '\n        let dn = graph.dynamics().col_deg.len();')
    for field in ('x', 'y', 'spins', 'agg', 'curv', 's_bar', 'confidence'):
        width = 'WIDTH' if field == 'confidence' else '8'
        anchor = f'            {field}: vec![[0.0; {width}]; n],'
        patch(anchor, anchor.replace('; n]', '; dn]'))
    patch('terminal: array::from_fn(|_| vec![[0.0; WIDTH]; n])',
          'terminal: array::from_fn(|_| vec![[0.0; WIDTH]; dn])')
    patch('prefix: vec![[0.0; 8]; graph.row_w.iter()', 'prefix: vec![[0.0; 8]; graph.dynamics().row_w.iter()')
    patch('            for y in &mut self.y {', '            for y in &mut self.y[..self.r.len()] {')
    anchor = '        let qam_field = schedule.qam_field && qam_valid.iter().any(|&v| v);'
    patch(anchor, '        self.init_aux(graph, schedule, lanes);\n        let graph = graph.dynamics();\n' + anchor)
    patch('                    let field = if use_qam_field { self.channel_field[i] } else { self.r[i] };',
          '                    let field = if i >= self.r.len() { [0.0; WIDTH] }\n'
          '                        else if use_qam_field { self.channel_field[i] } else { self.r[i] };')
    fragment = (ROOT / 'src/task15_split.rs').read_text(encoding='utf-8-sig')
    return f'{source}\nconst AUX_GAIN: f32 = {gain};\n{fragment}'


def evaluated(seed, lengths, exes):
    for meta, batch in cases(seed, lengths):
        raw, truth = input_bytes(batch), batch['codewords']
        b, n, k = (meta[x] for x in ('b', 'n', 'k'))
        for v, exe in exes.items():
            pred, sec = decode(exe, raw, (b, n))
            if v == 'v10':
                baseline = pred
            elif v == 'unsplit':
                mismatches = int(np.count_nonzero(pred != baseline))
                assert not mismatches, (seed, meta, mismatches)
                meta['unsplit_mismatches_to_v10'] = mismatches
            meta[v] = score(pred, truth, k, sec)
        print(seed, n, meta['rate'], meta['snr'], meta['perturb'],
              {v: meta[v]['errors'] for v in exes}, flush=True)
        yield meta


def mean_delta(rows, v, baseline, rate=None):
    if rate is None:
        return sum(mean_delta(rows, v, baseline, r) for r, *_ in GEOMETRIES)/len(GEOMETRIES)
    d = [row[v]['score'] - row[baseline]['score'] for row in rows if row['rate'] == rate]
    return sum(d)/len(d)


def diagnose(directory, exes):
    if DATA.exists():
        raise FileExistsError(DATA)
    t0 = time.perf_counter()
    rows = diagnostic(exes, directory)
    gs = {v: gaps(rows, v) for v in ('v10', 'v11')}
    route = 'soft_readout' if all(gs['v10'][r]['g'] >= .20 for r in ('2/3', '3/4')) else 'split'
    save(dict(state='diagnosed', route=route, diagnosis=dict(seed=DIAG, rows=rows, by_rate=gs,
                                                             seconds=time.perf_counter()-t0)))
    print('route:', route, json.dumps(gs), flush=True)


def split_experiment(directory, exes, doc):
    start = time.perf_counter()
    source = ARCHIVE.read_text(encoding='utf-8')
    gains = {'gain_0.5': .5, 'gain_1': 1., 'gain_2': 2.}
    unsplit = compile_decoder(directory, 'unsplit', source=split_source(source, 0.0))
    gains_exes = {key: compile_decoder(directory, f'split_{ix}', source=split_source(source, gain))
                  for ix, (key, gain) in enumerate(gains.items())}
    development = {'v10': exes['v10'], 'unsplit': unsplit} | gains_exes
    print('development: tune only the shared auxiliary-node check gain', gains, flush=True)
    rows = list(evaluated(DEV, (1296,), development))
    deltas = {v: mean_delta(rows, v, 'unsplit') for v in gains}
    chosen = max(gains, key=lambda v: (deltas[v], v == 'gain_1'))
    doc.update(state='frozen', development=dict(seed=DEV, rows=rows, seconds=time.perf_counter()-start,
                                              gains=gains, deltas=deltas, chosen=chosen),
               frozen=dict(aux_gain=gains[chosen], blind_seeds=BLIND, lengths=(1296, 1944),
                           selection='maximum equal-rate mean Eq8 delta on development; tie favors gain 1',
                           thresholds=dict(equal_rate_delta=.5, high_rate_delta=0., unsplit_delta_strict=0.)),
               blind=[])
    save(doc)
    print('FROZEN', doc['frozen'], 'development', deltas, flush=True)
    blind_exes = exes | {'unsplit': unsplit, 'split': gains_exes[chosen]}
    for seed in BLIND:
        start = time.perf_counter()
        group = dict(seed=seed, rows=[], seconds=None)
        doc['blind'].append(group)
        doc['state'] = 'blind_started'
        save(doc)
        for row in evaluated(seed, (1296, 1944), blind_exes):
            group['rows'].append(row)
            save(doc)
        group['seconds'] = time.perf_counter()-start
        save(doc)
    doc['state'] = 'complete'
    save(doc)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('diagnose', 'split'))
    args = parser.parse_args()
    if args.stage == 'diagnose' and DATA.exists():
        raise FileExistsError(DATA)
    if args.stage == 'split':
        doc = json.loads(DATA.read_text(encoding='utf-8'))
        if (doc['state'], doc['route']) != ('diagnosed', 'split'):
            raise ValueError('Split requires its diagnosis gate and must not reopen a frozen run')
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        exes = {v: compile_decoder(directory, v, path=path) for v, path in
                [('v10', ARCHIVE), ('v11', ROOT / 'submission/main_v11_candidate.rs')]}
        if args.stage == 'diagnose':
            diagnose(directory, exes)
        else:
            split_experiment(directory, exes, doc)


if __name__ == '__main__':
    main()
