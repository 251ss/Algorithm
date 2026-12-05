"""Run the predeclared post-freeze confirmatory contrast. Synthetic inputs only."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import qaia_infer as qi
import qaia_models as qm
import train_full as train

files = {mode: ROOT / 'weights' / filename for mode, filename in
         (('v1', 'params_v1.json'), ('v2', 'params.json'))}
hashes = {mode: hashlib.sha256(path.read_bytes()).hexdigest() for mode, path in files.items()}
assert hashes['v2'] == json.loads((HERE / 'weights/validation_results.json').read_text())['weights_sha256']
schedules = {}
for mode, path in files.items():
    options = {}
    for c in qi.loads_params(path.read_text(encoding='utf-8'))['configs']:
        params = dict(c['params'])
        if mode == 'v1':
            params.update({name: np.zeros(50, dtype=np.float32) for name in qm.ADAPTIVE_FIELDS}, snr_c0=0.0)
        options[c['N'], c['R']] = qi.normalize_config({'params': params})
    schedules[mode] = options

seeds = (2026112811, 2026112812, 2026112813, 2026112814)
prior_h = {row['h_sha256'] for path in ('validation_results.json', 'verification_seed_2026112806.json')
           for row in json.loads((HERE / 'weights' / path).read_text(encoding='utf-8'))['rows']}
seen = set(prior_h)
rows = []
diffs = []
for seed in seeds:
    validation = train.build_validation_set(150, torch.device('cuda'), seed)
    current = []
    for (n, rate), points in sorted(validation.items()):
        for p in points:
            assert p.h_sha256 not in seen
            seen.add(p.h_sha256)
            row = {'N': n, 'R': rate, 'd_info': p.d_info, 'irregular': p.irregular, 'snr': p.snr,
                   'row_weight_range': p.row_weight_range, 'h_sha256': p.h_sha256,
                   'seed': seed, 'bits': p.K * len(p.codewords)}
            for mode in files:
                pred = qi.decode(p.llr, p.graph, schedules[mode][n,rate], S=6, snr=p.snr).cpu().numpy()
                err = train.count_errors(pred, p)
                row[mode] = {'errors': err, 'score': train.score(err/row['bits'])}
            rows.append(row)
            current.append(row['v2']['score'] - row['v1']['score'])
    print(f'Confirmatory seed={seed} H={len(current)} score-delta={sum(current):+.6f}', flush=True)
    diffs.append(current)

x = np.asarray(diffs).T
assert x.shape == (72, 4)
idx = np.random.default_rng(500119).integers(0, 4, size=(20_000, 72, 4))
ci = np.quantile(x[np.arange(72)[None, :, None],idx].sum(axis=(1,2))/4, [0.025,0.975]).tolist()
results = {mode: {key: sum(row[mode][key] for row in rows) for key in ('errors','score')} for mode in files}
summary = dict(seeds=seeds, counts=len(rows), bits=sum(r['bits'] for r in rows), weight_sha256=hashes,
               modes=results, raw_score_delta=float(x.sum()), equivalent_72_delta=float(x.sum()/4), ci95_equivalent_72=ci)
assert len(seen) == len(prior_h) + 288
assert all(hashes[mode] == hashlib.sha256(path.read_bytes()).hexdigest() for mode,path in files.items())
(HERE/'confirmatory.json').write_text(json.dumps({**summary, 'rows':rows},ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(summary,indent=2),flush=True)
