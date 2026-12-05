"""Task 17: compare only A (all step 50) and B (slot 4/5 at step 32/40)."""
from __future__ import annotations

import json
from pathlib import Path
from statistics import fmean
import tempfile
import time

import numpy as np

from probe_component_readout import encode, prepare_graph, readout, symbol_scores, tags
from task15 import ARCHIVE, ROOT, cases, compile_decoder, decode, input_bytes, probe_source, replace_once, score
from task16 import GEOMETRIES, HIGH, case_id, rows_by_geometry

DATA = ROOT / 'weights/task17_cases.json'
DEV, BLIND = 170401, (170411, 170412)
GEOMETRIES = tuple(g for g in GEOMETRIES if (g[0], g[2]) in HIGH)
ALIGNMENT = (1296, '2/3', 5, 9.125, False)
SNAPSHOTS = {'A': (50, 50, 50, 50, 50, 50), 'B': (50, 50, 50, 50, 32, 40)}


def tapped_probe(source):
    def patch(before, after):
        nonlocal source
        source = replace_once(source, before, after)

    patch('    terminal: [Vec<Lanes>; STATES],',
          '    terminal: [Vec<Lanes>; STATES],\n    task17_taps: [Vec<Lanes>; 2],')
    patch('            terminal: array::from_fn(|_| vec![[0.0; WIDTH]; n]),',
          '            terminal: array::from_fn(|_| vec![[0.0; WIDTH]; n]),\n'
          '            task17_taps: array::from_fn(|_| vec![[0.0; WIDTH]; n]),')
    patch('        for step in &schedule.steps {', '        for (t, step) in schedule.steps.iter().enumerate() {')
    anchor = '        }\n\n    }\n\n    fn winner('
    patch(anchor, '''            // Completed all node updates for this step; copy only, never feed back.
            if (s == 4 && t+1 == 32) || (s == 5 && t+1 == 40) {
                self.task17_taps[s-4].copy_from_slice(&self.x);
            }
''' + anchor)
    source = probe_source(source)
    patch('probe[frame*STATES*n..(frame+1)*STATES*n]', 'probe[frame*(STATES+2)*n..(frame+1)*(STATES+2)*n]')
    patch('for (i, bit) in plane.iter_mut().enumerate() { *bit = work.bit(i, lane, s, None); }',
          '''for (i, bit) in plane.iter_mut().enumerate() {
                    *bit = if s < STATES { work.bit(i, lane, s, None) }
                        else { u8::from(!(work.task17_taps[s-STATES][i][lane] >= 0.0)) };
                }''')
    patch('vec![0u8; size*STATES]', 'vec![0u8; size*(STATES+2)]')
    patch('probe.chunks_mut(chunk_size*STATES)', 'probe.chunks_mut(chunk_size*(STATES+2))')
    return source


def read_states(exe, raw, b, n, tapped):
    states = 8 if tapped else 6
    data, seconds = decode(exe, raw, (b, n), trace=True, trace_states=states)
    return data[:b*n].reshape(b, n), data[b*n:].reshape(b, states, n), seconds


def read_schedule(states, packed, axes, scores):
    b, _, k = states.shape
    whole, local = np.empty((b, k), np.uint8), np.empty((b, k), np.uint8)
    counts, ratios, rel = [], [], np.zeros(b)
    for i, u in enumerate(states):
        whole[i], local[i], groups, rel[i] = readout(u, packed, axes, scores[i])
        counts.append(len(groups))
        if groups:
            ratios.append(max(groups)/sum(groups))
    spliced = int(np.count_nonzero(~(states == local[:, None, :]).all(axis=-1).any(axis=1)))
    return encode(whole, packed), encode(local, packed), counts, ratios, rel, spliced


def integrity(h, full_h, states, packed, scores, base, whole, local, relative):
    check = lambda code: np.stack([np.bitwise_xor.reduce(code[:, cols], axis=1) for cols in full_h], axis=1)
    whole_unsat, local_unsat = int(check(whole).sum()), int(check(local).sum())
    assert whole_unsat == local_unsat == 0
    # Compare the directly scored full encoded outputs to the local delta plus a common constant.
    frame_idx = np.arange(len(base))[:, None]
    symbol_idx = np.arange(h.shape[1]//2)
    total = lambda code: scores[frame_idx, tags(code), symbol_idx].sum(axis=1)
    const = total(encode(states[:, 0], packed))
    full = total(local)
    residual = float(np.max(np.abs(full - (const + relative))))
    assert residual <= 1e-8 and np.all(full >= total(whole)-1e-8)
    return dict(whole_syndrome_violations=whole_unsat, local_syndrome_violations=local_unsat,
                v10_syndrome_violations=int(check(base).sum()), max_score_additivity_residual=residual)


def measure(out, base_wrong, target, common):
    wrong = out[:, :target.shape[1]] != target
    new = int((wrong & ~base_wrong).sum())
    rescued = int((~wrong & base_wrong).sum())
    c_rescued = int((~wrong & common).sum())
    assert new - rescued == int(wrong.sum()) - int(base_wrong.sum())
    return dict(new_wrong=new, rescued=rescued, common_rescued=c_rescued)


def composition(counts, ratios, spliced):
    return dict(frames=len(counts), components=int(sum(counts)), mean_components=fmean(counts),
                no_disagreement=counts.count(0), multi_component=sum(c > 1 for c in counts),
                median_max_component_share=float(np.median(ratios)) if ratios else None,
                spliced_not_whole=spliced)


def save(doc):
    tmp = DATA.with_suffix('.tmp')
    tmp.write_text(json.dumps(doc, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
    tmp.replace(DATA)


def evaluate(exe, stock, result, doc, lengths, schedules):
    has_taps = 'B' in schedules
    start = time.perf_counter()
    pool = {(g, s): ([], [], []) for g in HIGH for s in schedules}
    for row, batch in cases(result['seed'], lengths, GEOMETRIES):
        b, n, k = (row[x] for x in ('b', 'n', 'k'))
        raw = input_bytes(batch)
        base, trace, sec = read_states(exe, raw, b, n, has_taps)
        align = stock is not None and case_id(row) == ALIGNMENT
        if align:
            official, _ = decode(stock, raw, (b, n))
            mismatch = int(np.count_nonzero(official != base))
            assert mismatch == 0
            row['alignment'] = dict(stock_bits=official.size, stock_mismatches=mismatch)
        t0 = time.perf_counter()
        h = batch['H']
        assert np.array_equal(h[:, k:], np.eye(n-k, dtype=np.uint8))
        packed, axes = prepare_graph([r[:-1] for r in batch['h_row_adj']], k)
        scores = symbol_scores(batch['llr'].astype(np.float32), row['snr'])
        row['likelihood_setup_seconds'] = time.perf_counter()-t0
        truth = batch['codewords']
        target = truth[:, :k]
        wrong = base[:, :k] != target
        common = (trace[:, :6, :k] != target[:, None, :]).all(axis=1)
        row['common50'] = int(common.sum())
        row['v10'] = score(base, truth, k, sec)
        row['schedules'] = {}
        for s in schedules:
            states = trace[:, :6, :k]
            if s == 'B':
                states = states.copy()
                states[:, 4:] = trace[:, 6:8, :k]  # no second proposal from either tapped slot
            t0 = time.perf_counter()
            whole, local, counts, ratios, relative, spliced = read_schedule(states, packed, axes, scores)
            seconds = time.perf_counter()-t0
            d = dict(seconds=seconds, composition=composition(counts, ratios, spliced),
                     common50_option_found=int((common & (states == target[:, None, :]).any(axis=1)).sum()))
            for name, bits in (('whole', whole), ('local', local)):
                d[name] = score(bits, truth, k, 0.) | measure(bits, wrong, target, common)
                del d[name]['seconds']  # shared selection/output timing in the schedule receipt
                d[name]['delta_vs_v10'] = d[name]['score'] - row['v10']['score']
                assert d[name]['common_rescued'] <= d['common50_option_found']
            if align:
                full_h = [np.flatnonzero(row_h) for row_h in h]
                row['alignment'][s] = integrity(h, full_h, states, packed, scores, base, whole, local, relative)
            d['local_minus_whole'] = d['local']['score'] - d['whole']['score']
            row['schedules'][s] = d
            cp, rp, sp = pool[((row['rate'], row['rw']), s)]
            cp.extend(counts)
            rp.extend(ratios)
            sp.append(spliced)
        if len(schedules) == 2:
            row['B_local_minus_A_local'] = scores_of(row, 'B_local') - scores_of(row, 'A_local')
        result['rows'].append(row)
        save(doc)
        print(result['seed'], case_id(row), row['v10']['errors'],
              {s: [a['whole']['errors'], a['local']['errors'], a['local']['common_rescued']]
               for s, a in row['schedules'].items()}, flush=True)
    assert len({case_id(r) for r in result['rows']}) == len(result['rows']) == 18*len(lengths)
    if stock is not None:
        assert sum('alignment' in r for r in result['rows']) == 1
    result['composition'] = {}
    for s in schedules:
        p = [pool[(g, s)] for g in HIGH]
        result['composition'][s] = dict(
            overall=composition([x for c, _, _ in p for x in c], [x for _, r, _ in p for x in r],
                                sum(sum(y) for _, _, y in p)),
            geometry={f'{g[0]}_rw{g[1]}': composition(c, r, sum(ys)) for g, (c, r, ys) in zip(HIGH, p)})
    result['seconds'] = time.perf_counter()-start


def scores_of(row, name):
    if name == 'v10':
        return row[name]['score']
    s, read = name.split('_')
    return row['schedules'][s][read]['score']


def differences(rows, a, b):
    diffs = [fmean(scores_of(r, a)-scores_of(r, b) for r in rows_by_geometry(rows, g)) for g in HIGH]
    return dict(zip(('2/3_rw5', '2/3_rw7', '3/4'), diffs)) | {
        '2/3': fmean(diffs[:2]), 'equal': sum(w*d for w, d in zip(HIGH.values(), diffs))}


def leave_out(rows, s):
    a = f'{s}_local'
    deltas = lambda r: scores_of(r, a)-scores_of(r, 'v10')
    counts = {g: len(rows_by_geometry(rows, g)) for g in HIGH}
    weight = lambda r: deltas(r)*HIGH[r['rate'], r['rw']]/counts[r['rate'], r['rw']]
    best = max(rows, key=weight)
    if weight(best) <= 0:
        return dict(case=None, remaining_equal=differences(rows, a, 'v10')['equal'])
    return dict(case=case_id(best), case_delta=deltas(best), weighted_contribution=weight(best),
                remaining_equal=differences([r for r in rows if r is not best], a, 'v10')['equal'])


def comparison(rows, s):
    return dict(whole_vs_v10=differences(rows, f'{s}_whole', 'v10'),
                local_vs_v10=differences(rows, f'{s}_local', 'v10'),
                local_vs_whole=differences(rows, f'{s}_local', f'{s}_whole'))


def run(directory):
    source = ARCHIVE.read_text(encoding='utf-8')
    stock = compile_decoder(directory, 'v10', path=ARCHIVE)
    taps = compile_decoder(directory, 'v10_taps', source=tapped_probe(source))
    dev = dict(seed=DEV, rows=[])
    doc = dict(state='developing', snapshots=SNAPSHOTS, development=dev, frozen=None, blind=[])
    save(doc)
    evaluate(taps, stock, dev, doc, (1296,), tuple(SNAPSHOTS))
    dev['comparisons'] = {s: comparison(dev['rows'], s) for s in SNAPSHOTS}
    dev['B_local_vs_A_local'] = differences(dev['rows'], 'B_local', 'A_local')
    def passes(d):
        return (d['local_vs_v10']['2/3'] > 0 and d['local_vs_v10']['3/4'] > 0
                and d['local_vs_whole']['equal'] > 0 and d['local_vs_v10']['equal'] >= .20)
    dev['eligible'] = eligible = [s for s, d in dev['comparisons'].items() if passes(d)]
    if not eligible:
        doc['state'] = 'stopped_development'
        save(doc)
        print('STOP', dev['comparisons'], flush=True)
        return
    chosen = max(eligible, key=lambda s: (dev['comparisons'][s]['local_vs_v10']['equal'], s == 'A'))
    doc.update(state='frozen', frozen=dict(schedule=chosen, completed_steps=SNAPSHOTS[chosen], seeds=BLIND))
    save(doc)
    print('FROZEN', doc['frozen'], flush=True)
    exe = taps if chosen == 'B' else compile_decoder(directory, 'v10_probe50', source=probe_source(source))
    for seed in BLIND:
        group = dict(seed=seed, rows=[])
        doc['blind'].append(group)
        doc['state'] = 'blind_running'
        save(doc)
        evaluate(exe, None, group, doc, (1296, 1944), (chosen,))
        group['comparison'] = c = comparison(group['rows'], chosen)
        group['leave_out'] = l = leave_out(group['rows'], chosen)
        d = c['local_vs_v10']
        group['pass'] = (d['equal'] >= .50 and d['2/3'] > 0 and d['3/4'] > 0
                         and c['local_vs_whole']['equal'] > 0 and l['remaining_equal'] > 0)
        save(doc)
    doc['state'] = 'passed' if all(g['pass'] for g in doc['blind']) else 'stopped_blind'
    save(doc)
    print(doc['state'], [(g['seed'], g['comparison'], g['leave_out']) for g in doc['blind']], flush=True)


if __name__ == '__main__':
    if DATA.exists():
        raise FileExistsError(f'{DATA} already exists; do not reopen the experiment')
    with tempfile.TemporaryDirectory() as tmp:
        run(Path(tmp))
