"""Task 16: frozen v10 readout, 4 original slots + 2 hard-sign dSB slots."""
from __future__ import annotations

import json
from pathlib import Path
from statistics import fmean
import tempfile
import time

import numpy as np

from task15 import (ARCHIVE, GEOMETRIES, ROOT, cases, compile_decoder, decode, input_bytes,
                    probe_source, replace_once, score)

DATA = ROOT / 'weights/task16_cases.json'
DEV, BLIND = 160401, (160411, 160412)
GEOMETRIES = GEOMETRIES + (('2/3', 2/3, 7, 3),)
HIGH = {('2/3', 5): .25, ('2/3', 7): .25, ('3/4', 7): .5}
GRID = {f'dt{dt:g}_lambda{lam:g}': (dt, lam) for dt in (.2, .4) for lam in (.25, .5, 1.)}
ALIGNMENT = (1296, '2/3', 5, 9.125, False)


def hybrid_source(source, dt, lam):
    anchor = '        let qam_field = schedule.qam_field && qam_valid.iter().any(|&v| v);'
    source = replace_once(source, anchor, '''        let m = graph.row_w.len();
        let n = graph.col_deg.len();
        if s >= 4 && (3*m == n || 4*m == n) {
            self.task16_dsb(graph);
            return;
        }
''' + anchor)
    fragment = (ROOT / 'src/task16_dsb.rs').read_text(encoding='utf-8-sig')
    return probe_source(source + f'\nconst DSB_DT: f32 = {dt};\nconst DSB_LAMBDA: f32 = {lam};\n' + fragment)


def probe(exe, raw, shape):
    b, n = shape
    stream, seconds = decode(exe, raw, shape, trace=True)
    return stream[:b*n].reshape(b, n), stream[b*n:].reshape(b, 6, n), seconds


def events(before, after, common, dsb_has_right):
    # Arguments are offline boolean error masks, except the candidate discovery mask.
    count = lambda mask: int(np.count_nonzero(mask))
    new = count(~before & after)
    recovered = count(before & ~after)
    c_rescued = count(common & ~after)
    c_found = count(common & dsb_has_right)
    c_found_unrealized = count(common & dsb_has_right & after)
    assert new - recovered == count(after) - count(before)
    assert c_found == c_rescued + c_found_unrealized
    return dict(new_wrong=new, recovered=recovered, common_rescued=c_rescued,
                common_dsb_found=c_found, common_found_but_wrong=c_found_unrealized)


def case_id(row):
    return tuple(row[k] for k in ('n', 'rate', 'rw', 'snr', 'perturb'))


def panel(seed, lengths, exes, variants, result, doc, *, align=False):
    start = time.perf_counter()
    for row, batch in cases(seed, lengths, GEOMETRIES):
        raw, truth = input_bytes(batch), batch['codewords']
        shape = (row['b'], row['n'])
        k = row['k']
        if row['rate'] == '1/2':
            for v in ('v10', 'v11'):
                pred, secs = decode(exes[v], raw, shape)
                row[v] = score(pred, truth, k, secs)
        else:
            original, trace, secs = probe(exes['probe_v10'], raw, shape)
            row['v10'] = score(original, truth, k, secs)
            target = truth[:, :k]
            before = original[:, :k] != target
            common = (trace[:, :, :k] != target[:, None, :]).all(axis=1)
            row['common'] = int(common.sum())
            assert not (common & ~before).any(), case_id(row)
            alignment = align and case_id(row) == ALIGNMENT
            if alignment:
                stock, _ = decode(exes['v10'], raw, shape)
                mismatches = int(np.count_nonzero(stock != original))
                assert mismatches == 0
                row['alignment'] = dict(official_bits=stock.size, official_mismatches=mismatches,
                                        retained_bits_per_trial=trace[:, :4, :].size, trial_mismatches={})
            row['trials'] = {}
            for name in variants:
                pred, hybrid, dt = probe(exes[name], raw, shape)
                if alignment:
                    mismatches = int(np.count_nonzero(trace[:, :4, :] != hybrid[:, :4, :]))
                    assert mismatches == 0, (name, mismatches)
                    row['alignment']['trial_mismatches'][name] = mismatches
                correct = (hybrid[:, 4:, :k] == target[:, None, :]).any(axis=1)
                counts = events(before, pred[:, :k] != target, common, correct)
                row['trials'][name] = score(pred, truth, k, dt) | counts
        result['rows'].append(row)
        save(doc)
        print(seed, case_id(row), 'base', row['v10']['errors'],
              [(key, r['errors'], r['common_rescued'], r['new_wrong']) for key, r in row.get('trials', {}).items()],
              flush=True)
    expected = len(lengths) * len(GEOMETRIES) * 6
    assert len({case_id(r) for r in result['rows']}) == len(result['rows']) == expected
    if align:
        assert sum('alignment' in row for row in result['rows']) == 1
    result['seconds'] = time.perf_counter() - start


def rows_by_geometry(rows, geometry):
    return [r for r in rows if (r['rate'], r['rw']) == geometry]


def delta(row, name):
    return row['trials'][name]['score'] - row['v10']['score']


def high_means(rows, name):
    d = [fmean(delta(r, name) for r in rows_by_geometry(rows, g)) for g in HIGH]
    return {'2/3_rw5': d[0], '2/3_rw7': d[1], '2/3': fmean(d[:2]), '3/4': d[2],
            'equal': sum(w*x for w, x in zip(HIGH.values(), d))}


def without_best(rows, name):
    hi = [r for r in rows if (r['rate'], r['rw']) in HIGH]
    counts = {g: len(rows_by_geometry(hi, g)) for g in HIGH}
    contribution = lambda row: delta(row, name) * HIGH[row['rate'], row['rw']] / counts[row['rate'], row['rw']]
    best = max(hi, key=contribution)
    if contribution(best) <= 0.0:
        return dict(case=None, case_delta=None, remaining_equal=high_means(hi, name)['equal'])
    return dict(case=case_id(best), case_delta=delta(best, name),
                remaining_equal=high_means([r for r in hi if r is not best], name)['equal'])


def save(doc):
    tmp = DATA.with_suffix('.tmp')
    tmp.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    tmp.replace(DATA)


def run(directory):
    original = ARCHIVE.read_text(encoding='utf-8')
    exes = {'v10': compile_decoder(directory, 'v10', path=ARCHIVE),
            'v11': compile_decoder(directory, 'v11', path=ROOT / 'submission/main_v11_candidate.rs'),
            'probe_v10': compile_decoder(directory, 'probe_v10', source=probe_source(original))}
    for i, (name, (dt, lam)) in enumerate(GRID.items()):
        exes[name] = compile_decoder(directory, f'hybrid_{i}', source=hybrid_source(original, dt, lam))
    dev = dict(seed=DEV, rows=[])
    doc = dict(state='developing', development=dev, grid=GRID, frozen=None, blind=[])
    save(doc)
    panel(DEV, (1296,), exes, GRID, dev, doc, align=True)
    dev['deltas'] = {name: high_means(dev['rows'], name) for name in GRID}
    eligible = [name for name, d in dev['deltas'].items() if d['2/3'] > 0 and d['3/4'] > 0]
    rank = lambda name: (dev['deltas'][name]['equal'], *(-v for v in GRID[name]))
    dev['best_by_equal'] = max(GRID, key=rank)
    dev['eligible'] = eligible
    if not eligible:
        doc['state'] = 'stopped_development'
        save(doc)
        print('STOP: no development combination improved both high rates', dev['deltas'], flush=True)
        return

    chosen = max(eligible, key=rank)
    doc.update(state='frozen', frozen=dict(name=chosen, dt=GRID[chosen][0], lam=GRID[chosen][1],
                                           mu=.9, blind_seeds=BLIND))
    save(doc)
    print('FROZEN', doc['frozen'], flush=True)
    for seed in BLIND:
        group = dict(seed=seed, rows=[])
        doc['state'] = 'blind_running'
        doc['blind'].append(group)
        save(doc)
        panel(seed, (1296, 1944), exes, (chosen,), group, doc)
        group['deltas'] = d = high_means(group['rows'], chosen)
        group['without_best'] = leave = without_best(group['rows'], chosen)
        group['pass'] = d['equal'] >= .5 and d['2/3'] > 0 and d['3/4'] > 0 and leave['remaining_equal'] > 0
        save(doc)
    doc['state'] = 'passed' if all(g['pass'] for g in doc['blind']) else 'stopped_blind'
    save(doc)
    print(doc['state'], [(g['seed'], g['deltas'], g['without_best']) for g in doc['blind']], flush=True)


if __name__ == '__main__':
    if DATA.exists():
        raise FileExistsError(f'{DATA} already exists; do not reopen the experiment')
    with tempfile.TemporaryDirectory() as tmp:
        run(Path(tmp))
