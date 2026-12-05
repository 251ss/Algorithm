"""Export `weights/params_v16.json` (or a realistic `--dummy`) into main_v16.rs.

The 96 int8 buckets are concatenated in canonical routing order, replaced by
adjacent-bucket byte deltas, compressed with raw DEFLATE (RFC 1951) and written as
one Base85 string.  `src/qaia_v8_decoder.rs` contains the matching pure-std
inflater, delta reconstruction and FNV-1a integrity check.

    python src/export_v16.py --dummy --out .task36/main_v16_dryrun.rs
    python src/export_v16.py --out submission/main_v16.rs

`--dummy` builds real 4,166-byte buckets from `weights/params_v15.json` (the 51 V6
curves/scalars) plus the trained `Apex_Q1_Cof` W/H1/H2 state in
`weights/task35_probe.json` (the 25 active Apex curves, 2 Apex scalars and 16 Q1
weights), with the new-curve int8 codes drifting by (-1, 0, +1) LSB across buckets.
That keeps the dry-run payload size and compression ratio representative.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import pathlib
import sys

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'
TEMPLATE = SRC / 'qaia_v8_decoder.rs'
BEGIN = '// @@EMBED-BEGIN@@'
END = '// @@EMBED-END@@'
LENGTHS = (648, 1296, 1944, 3888)
FAMILIES = (
    ('1/2', ('rw6', 'rw7', 'rw8', 'rw9')),
    ('2/3', ('rw5', 'rw7', 'rw9')),
    ('3/4', ('rw7',)),
)
SEGMENTS = ('low', 'mid', 'high')
STEPS, CURVES, SCALARS, Q1_WEIGHTS = 50, 76, 15, 16
BUCKET_BYTES = CURVES * (STEPS + 4) + 2 * (SCALARS + Q1_WEIGHTS)
B85 = '0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ.-:+=^!/*?&<>()[]{}@%$#'
V6_CURVES = (
    'beta', 'delta_chk', 'eta_nag', 'mu', 'dt', 'c_ch', 'alpha_loggap', 'lambda0',
    'eta_rw', 'gamma_deg', 'gamma_tap', 'gamma_tap_deg', 'c_pre_log', 'ema', 'q_qam',
    'c_ext_qam', 'k_sfc', 'rho_sfc', 'c_rms_log', 'rho_rms', 'omega', 'tau', 'eta_tr',
    'kappa_gate', 'kappa_opp', 'rho_ch', 'rho_cac', 'k_cac', 'k_cac_hp', 'sig_base_log',
    'sig_frust_log', 'sig_unc_log', 'sig_chk_log', 'k_nb_sat', 'k_nb_unsat', 'g_low',
    'rho_ou', 'sig_ou', 'c_ou', 'rho_hp', 'eta_hvp', 'c_f', 'c_v', 'eps_hvp',
    'gamma_hvp_echo', 'inv_ucap', 'w_fe', 'eps_fe', 'p_chi', 'g_nl', 'c_nl',
)
APEX_ACTIVE = (
    'gamma_a', 'gamma_nb', 'gamma_c4', 'gamma_tap_c4', 'lam_dsb', 'beta_hard', 'p_hvp',
    'gamma_cav', 'c_ext_u', 'log_mf', 'beta_par', 'k_par_conf', 'k_chi', 'rho_ecac',
    'alpha_ecac', 'k_ecac', 'c_qam_hvp', 'rho_q', 'rho_c', 'c_tq', 'c_tms', 'c_tnb',
    'c_tcof', 'w_olam', 'w_oga',
)
Q1_WEIGHT_NAMES = (
    'w_cc', 'w_cq', 'w_cd', 'w_cp', 'w_ce', 'w_cf', 'w_c4', 'b_c',
    'w_qq', 'w_qs', 'w_qn', 'w_qc', 'w_qp', 'w_qu', 'w_ql', 'w_qf',
)
assert len(V6_CURVES) == 51 and len(APEX_ACTIVE) == 25 and BUCKET_BYTES == 4166


def canonical_keys():
    out = []
    for n in LENGTHS:
        for rate, bands in FAMILIES:
            num, den = (int(x) for x in rate.split('/'))
            k = n * num // den
            for band in bands:
                for seg in SEGMENTS:
                    out.append((n, k, band, seg))
    return out


KEYS = canonical_keys()


def quantize_curve(values):
    """int8 codes + float16 lo/scale; identical to probe_t35.quantize_curve."""
    v = np.asarray(values, np.float32).reshape(-1)
    if v.size != STEPS:
        raise ValueError(f'curve needs {STEPS} values, got {v.size}')
    lo = np.float16(v.min())
    hi = np.float16(v.max())
    span = float(hi) - float(lo)
    scale = np.float16(span / 255.0 if span > 0.0 else 1.0)
    codes = np.clip(np.rint((v - float(lo)) / float(scale)), 0, 255).astype(np.uint8)
    return codes, lo, scale


def encode_curve(values, drift=0):
    codes, lo, scale = quantize_curve(values)
    if drift:
        codes = (codes.astype(np.int16) + int(drift)).clip(0, 255).astype(np.uint8)
    return codes.tobytes() + lo.tobytes() + scale.tobytes()


def read_params(path):
    doc = json.loads(path.read_text(encoding='utf-8'))
    if doc.get('use_post'):
        raise ValueError('v16 must be exported with USE_POST=false')
    bank = {}
    for config in doc['configs']:
        key = (int(config['N']), int(config['K']), config['band'], config['snr_band'])
        if key in bank:
            raise ValueError(f'duplicate bucket {key}')
        data = base64.b64decode(config['encoded'])
        if len(data) != BUCKET_BYTES:
            raise ValueError(f'{key}: bucket is {len(data)} bytes, expected {BUCKET_BYTES}')
        bank[key] = data
    missing = sorted(set(KEYS) - set(bank))
    extra = sorted(set(bank) - set(KEYS))
    if missing or extra:
        raise ValueError(f'bucket grid mismatch: missing={missing[:4]} extra={extra[:4]}')
    return [bank[key] for key in KEYS]


def v15_bank(path):
    doc = json.loads(path.read_text(encoding='utf-8'))
    bank = {}
    for config in doc['configs']:
        key = (int(config['N']), int(config['K']), config['band'], config['snr_band'])
        bank[key] = config['encoded']
    missing = sorted(set(KEYS) - set(bank))
    if missing:
        raise ValueError(f'params_v15 is missing {len(missing)} buckets, e.g. {missing[:4]}')
    return bank


def apex_state(path):
    """Trained Apex_Q1_Cof W/H1/H2 values, without instantiating torch."""
    doc = json.loads(path.read_text(encoding='utf-8'))
    import probe_t35 as t35
    regimes = {'1/2': 'Apex_Q1_Cof_W', '2/3': 'Apex_Q1_Cof_H1', '3/4': 'Apex_Q1_Cof_H2'}
    out = {}
    for rate, name in regimes.items():
        record = doc['training'][name]
        state = record['snapshots'][record['selected']]['state']
        curves = {}
        for key in APEX_ACTIVE:
            values = np.asarray(state['extra.' + key], np.float32).reshape(-1)
            lo, hi = t35.APEX_CURVES[key]
            curves[key] = np.clip(values, lo, hi)
        scalars = {
            'a_div': float(np.clip(state['scal.a_div'], 0.0, 1.4)),
            'sigma_q0': float(np.clip(state['scal.sigma_q0'], 0.0, 2.5)),
        }
        weights = {}
        for key in Q1_WEIGHT_NAMES:
            bound = 4.0 if key.startswith('c_t') else 3.0
            weights[key] = float(np.clip(state['qw.' + key], -bound, bound))
        out[rate] = dict(curves=curves, scalars=scalars, weights=weights)
    return out


def dummy_bank(v15_path, task35_path):
    sys.path.insert(0, str(SRC))
    import qaia_v6 as v6
    base = v15_bank(v15_path)
    apex = apex_state(task35_path)
    raw = []
    for index, key in enumerate(KEYS):
        n, k, band, seg = key
        decoded = v6.decode_bucket(base64.b64decode(base[key]))
        rate = '1/2' if 2 * k == n else '2/3' if 3 * k == 2 * n else '3/4'
        a = apex[rate]
        payload = bytearray()
        for name in V6_CURVES:
            payload += encode_curve(decoded[name])
        drift = (index % 3) - 1
        for name in APEX_ACTIVE:
            payload += encode_curve(a['curves'][name], drift=drift)
        tail = [float(decoded[name]) for name in (
            'c0', 'sigma_u0', 'sigma_v0', 'kappa0', 'pert_floor', 'beta_snr', 'lam_snr',
            'tap_snr', 'ch_snr', 'sigma_em0', 'sigma_h0', 'sigma_hp0', 'kappa_ch')]
        tail += [a['scalars']['a_div'], a['scalars']['sigma_q0']]
        tail += [a['weights'][name] for name in Q1_WEIGHT_NAMES]
        payload += b''.join(np.float16(value).tobytes() for value in tail)
        if len(payload) != BUCKET_BYTES:
            raise ValueError(f'dummy {key}: {len(payload)} bytes')
        raw.append(bytes(payload))
    return raw


def delta_encode(buckets):
    raw = b''.join(buckets)
    out = bytearray(raw)
    size = len(buckets[0])
    for index in range(len(buckets) - 1, 0, -1):
        cur = raw[index * size:(index + 1) * size]
        prev = raw[(index - 1) * size:index * size]
        out[index * size:(index + 1) * size] = bytes((a - b) & 0xFF for a, b in zip(cur, prev))
    return bytes(out)


def compress(raw):
    import zlib
    compressor = zlib.compressobj(9, zlib.DEFLATED, -15)
    return compressor.compress(raw) + compressor.flush()


def base85(data):
    pad = (-len(data)) % 4
    data = data + b'\0' * pad
    chars = []
    for at in range(0, len(data), 4):
        value = int.from_bytes(data[at:at + 4], 'big')
        block = ['0'] * 5
        for index in range(4, -1, -1):
            block[index] = B85[value % 85]
            value //= 85
        chars.append(''.join(block))
    return ''.join(chars)


def fnv1a(data):
    digest = 0xCBF29CE484222325
    for byte in data:
        digest ^= byte
        digest = (digest * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return digest


def order_buckets(buckets):
    """Greedy nearest-neighbour order minimising the adjacent delta.

    The routing table stores the payload index, so this reordering is invisible to
    `choose_config`; it only makes the shared payload smaller.
    """
    count = len(buckets)
    if count < 3:
        return list(range(count))
    table = np.frombuffer(b''.join(buckets), np.uint8).reshape(count, -1).astype(np.int16)
    order = [0]
    left = set(range(1, count))
    current = 0
    while left:
        best = min(left, key=lambda j: int(np.abs(table[j] - table[current]).sum()))
        order.append(best)
        left.remove(best)
        current = best
    return order


def embedded_configs(order):
    position = {source: index for index, source in enumerate(order)}
    lines = [f'static CONFIGS: [Config; {len(KEYS)}] = [']
    for index, (n, k, band, seg) in enumerate(KEYS):
        lines.append(f'    Config {{ n: {n}, k: {k}, band: "{band}", seg: {SEGMENTS.index(seg)}, bucket: {position[index]} }},')
    lines.append('];')
    return '\n'.join(lines)


def render(buckets, template_text):
    order = order_buckets(buckets)
    ordered = [buckets[index] for index in order]
    raw = b''.join(ordered)
    compressed = compress(delta_encode(ordered))
    payload = base85(compressed)
    body = '\\\n'.join(payload[i:i + 116] for i in range(0, len(payload), 116))
    embed = '\n'.join([
        embedded_configs(order),
        'static PAYLOAD: &str = "\\\n' + body + '";',
        f'const PAYLOAD_COMPRESSED: usize = {len(compressed)};',
        f'const PAYLOAD_CHECK: u64 = 0x{fnv1a(raw):016x};',
    ])
    if BEGIN not in template_text or END not in template_text:
        raise ValueError('template markers missing')
    head, rest = template_text.split(BEGIN)
    _, tail = rest.split(END)
    return head + BEGIN + '\n' + embed + '\n' + END + tail, raw, payload, len(compressed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=pathlib.Path, default=ROOT / 'weights/params_v16.json')
    parser.add_argument('--out', type=pathlib.Path, default=ROOT / 'submission/main_v16.rs')
    parser.add_argument('--dummy', action='store_true', help='synthesize a realistic dry-run bank')
    parser.add_argument('--v15', type=pathlib.Path, default=ROOT / 'weights/params_v15.json')
    parser.add_argument('--task35', type=pathlib.Path, default=ROOT / 'weights/task35_probe.json')
    args = parser.parse_args()
    if args.dummy:
        buckets = dummy_bank(args.v15, args.task35)
    else:
        if not args.weights.exists():
            raise SystemExit(f'{args.weights} not found; use --dummy for a dry run')
        buckets = read_params(args.weights)
    source, raw, payload, compressed_len = render(buckets, TEMPLATE.read_text(encoding='utf-8'))
    encoded = source.encode('utf-8')
    if len(encoded) >= 524_288:
        raise SystemExit(f'generated source is {len(encoded)} bytes (hard limit 524288)')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(encoded)
    print(f'{args.out}: {len(encoded)} bytes ({len(encoded) / 1024:.1f} KiB); '
          f'raw {len(raw)} B; deflate {compressed_len} B; '
          f'base85 {len(payload)} B; buckets {len(buckets)}')


if __name__ == '__main__':
    main()
