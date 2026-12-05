"""Gate V19-P evaluator (Task 40 / Phase 2).  Reads the four pilot + reference JSONs."""
from __future__ import annotations

import json
from pathlib import Path

BUCKETS = ('R12_rw7_L', 'R12_rw8_L', 'R12_rw9_S', 'R34_rw7_L')


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def main():
    rows = {}
    for b in BUCKETS:
        pilot = load(f'weights/v19_pilot_{b}.json')
        ref = load(f'weights/v19_ref_{b}.json')
        pure = {m['name']: m['score'] for m in ref['pure']}
        v19 = {m['name']: m['score'] for m in pilot['metrics']}
        init = {m['name']: m['score'] for m in ref['init']}
        rows[b] = dict(pure=pure, init=init, v19=v19, src=pilot['source'], step=pilot['updates'],
                       D={m['name']: m['D'] for m in pilot['metrics']})
    print(f'{"bucket":10s} {"step":>4s} {"src":>4s}  pure -> v19   delta    per-case')
    gains = {}
    for b, r in rows.items():
        names = list(r['pure'])
        pm = sum(r['pure'].values()) / len(names)
        vm = sum(r['v19'].values()) / len(names)
        gains[b] = vm - pm
        per = ' '.join(f'{n}:{r["pure"][n]:.2f}->{r["v19"][n]:.2f}({r["v19"][n]-r["pure"][n]:+.2f})'
                       for n in names)
        print(f'{b:10s} {r["step"]:4d} {r["src"]:>4s}  {pm:6.2f} -> {vm:6.2f}  {vm-pm:+.3f}  {per}')
    print()
    ok = True
    mean_gain = sum(gains.values()) / len(gains)
    no_reg = all(g >= -1e-9 for g in gains.values())
    print(f'[1] 4-bucket mean gain = {mean_gain:+.3f} (need >= +0.65), no regression = {no_reg}')
    ok &= mean_gain >= 0.65 and no_reg
    r = rows['R12_rw7_L']
    m = sum(r['v19'].values()) / len(r['v19'])
    print(f'[2] R12_rw7_L mean = {m:.3f} (need >= 22.15)  '
          f'{"PASS" if m >= 22.15 else "FAIL"}')
    ok &= m >= 22.15
    r = rows['R12_rw8_L']
    g61 = r['v19']['3888_rw8_6.1'] - r['pure']['3888_rw8_6.1']
    s7 = r['v19']['S7']
    print(f'[3] R12_rw8_L 3888_rw8_6.1 gain = {g61:+.3f} (need >= +1.0), S7 = {s7:.3f} (need >= 27.8)  '
          f'{"PASS" if g61 >= 1.0 and s7 >= 27.8 else "FAIL"}')
    ok &= g61 >= 1.0 and s7 >= 27.8
    r = rows['R12_rw9_S']
    m = sum(r['v19'].values()) / len(r['v19'])
    g = m - sum(r['pure'].values()) / len(r['pure'])
    print(f'[4] R12_rw9_S mean = {m:.3f} (need >= 17.26), gain = {g:+.3f} (need >= +0.90)  '
          f'{"PASS" if m >= 17.26 and g >= 0.90 else "FAIL"}')
    ok &= m >= 17.26 and g >= 0.90
    print()
    print('GATE V19-P:', 'PASS -> Phase 3' if ok else 'FAIL -> stop, write report')
    print('\nDiversity D:')
    for b, r in rows.items():
        print(' ', b, ' '.join(f'{n}:{d:.2f}' for n, d in r['D'].items()))
    json.dump(dict(rows=rows, gains=gains, pass_=bool(ok)), open('weights/task40_gate.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
