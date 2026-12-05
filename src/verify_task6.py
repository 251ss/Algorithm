"""Windows Python/Rust alignment and pipe benchmarks on independent synthetic H only."""
from __future__ import annotations

import argparse
import ctypes
import json
import pathlib
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from ctypes import wintypes

import numpy as np
import torch

import eval as ev
from task6 import DESIGN, SNRS, encode_h_llr
from test_export_rust import SAMPLE, SAMPLE_ANS
import qaia_infer as qi
import qaia_models as qm
import synth_data as sd

ROOT = pathlib.Path(__file__).resolve().parents[1]
ALIGN_SEED = 620261130
MAX = (3888, 1/2, 500, 6.7, ALIGN_SEED + len(qi.CONFIG_KEYS), False, 8, 0.)


class ProcessMemoryCounters(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
        (name, ctypes.c_size_t) for name in (
            "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage",
            "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage",
        )
    ]


def peak_working_set(proc: subprocess.Popen | None = None) -> int:
    counters = ProcessMemoryCounters()
    counters.cb = ctypes.sizeof(counters)
    get_memory = ctypes.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
    get_memory.argtypes = (wintypes.HANDLE, ctypes.POINTER(ProcessMemoryCounters), wintypes.DWORD)
    get_memory.restype = wintypes.BOOL
    # -1 is the GetCurrentProcess pseudo-handle; Popen retains its own process handle after wait.
    handle = -1 if proc is None else int(proc._handle)
    if not get_memory(handle, ctypes.byref(counters), counters.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    return counters.PeakWorkingSetSize


def run_rust(exe: pathlib.Path, raw: bytes) -> tuple[bytes, float, int]:
    def feed(pipe) -> int:
        with pipe:
            return pipe.write(raw)

    t0 = time.perf_counter()
    with subprocess.Popen([exe], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
        with ThreadPoolExecutor(max_workers=1) as writer:
            fed = writer.submit(feed, proc.stdin)
            # communicate(input=...) can hide BrokenPipeError. Keep the stdin
            # producer separate and require the full write to complete.
            proc.stdin = None
            try:
                out, err = proc.communicate(timeout=120)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.communicate()
                raise
            elapsed = time.perf_counter() - t0
            assert proc.returncode == 0 and not err, (proc.returncode, err)
            assert fed.result() == len(raw), "short stdin write"
            return out, elapsed, peak_working_set(proc)

def check_case(case: tuple, exe: pathlib.Path, weights_path: pathlib.Path, performance: bool) -> dict:
    n, rate, b, snr, seed, irregular, d_info, delta = case
    data = sd.sample_batch(n, rate, b, snr, np.random.default_rng(seed),
                           d_info=d_info, irregular=irregular, row_mean_delta=delta)
    k, m = data['K'], data['M']
    H, truth = data['H'], data['codewords']
    llr = np.asarray(data['llr'], dtype=np.float32)
    # Serialize binary32 round-trip decimals. Include dense G in the measured end-to-end pipe.
    raw = encode_h_llr(n, k, snr, H, llr)
    with tempfile.TemporaryFile(mode='w+b') as f:
        np.savetxt(f, np.concatenate([np.eye(k, dtype=np.uint8), data['P'].T], axis=1), fmt='%d')
        f.seek(0)
        raw += f.read()
    mean_rw = np.count_nonzero(H) / m
    config = qi.choose_config(n, k, mean_rw)

    print(f"N={n} K={k} B={b} R={rate:.6g} SNR={snr} seed={seed} irregular={irregular}", flush=True)
    first = None
    runs = []
    for run in range(1, (3 if performance else 1) + 1):
        out, elapsed, peak = run_rust(exe, raw)
        if performance:
            print(f"  pipe run {run}: wall={elapsed:.6f}s peak_working_set={peak} B ({peak/2**20:.3f} MiB)"
                  f" stdin={len(raw)} B stdout={len(out)} B", flush=True)
        runs.append({"wall_seconds": elapsed, "peak_working_set_bytes": peak})
        if first is None:
            first = out
        else:
            assert out == first, "Rust repeated runs differ"
    pred = ev.parse_bits_text(first.decode(), b, n)
    graph = qm.SparseParityGraph.from_H(H, torch.device("cpu"))
    weights = qi.load_config(weights_path, n, k, mean_rw)
    python = qi.decode(torch.from_numpy(llr), graph, weights, S=6, snr=snr).numpy()
    mismatches = int(np.count_nonzero(python != pred))
    row_weights = H.sum(axis=1)
    c_python = ev.compute_ber_and_score(python, truth, k)
    c_rust = ev.compute_ber_and_score(pred, truth, k)
    print(f"  H row weights={int(row_weights.min())}..{int(row_weights.max())}; mismatches={mismatches}/{b*n}"
          f"; agreement={100*(1-mismatches/(b*n)):.9f}%", flush=True)
    print(f"  Python/Rust errors={c_python[2]}/{c_rust[2]}; BER={c_python[0]:.12g}/{c_rust[0]:.12g}"
          f" delta={c_rust[0]-c_python[0]:+.12g}; Eq(8)={c_python[1]:.12f}/{c_rust[1]:.12f}"
          f" delta={c_rust[1]-c_python[1]:+.12g}", flush=True)
    return {"N": n, "K": k, "M": m, "B": b, "snr": snr, "seed": seed,
            "d_info": d_info, "irregular": irregular, "performance": performance,
            "mean_rw": mean_rw, "config": config,
            "row_weight_range": [int(row_weights.min()), int(row_weights.max())],
            "mismatches": mismatches, "bits": b*n, "python": c_python, "rust": c_rust,
            "stdin_bytes": len(raw), "stdout_bytes": len(first), "runs": runs}


def check_sample(exe, weights_path):
    n, k, b, snr, H, llr, _ = ev.parse_input_text(SAMPLE.decode())
    graph = qm.SparseParityGraph.from_H(H, torch.device('cpu'))
    mean_rw = np.count_nonzero(H) / len(H)
    p = qi.load_config(weights_path, n, k, mean_rw)
    out, elapsed, peak = run_rust(exe, SAMPLE)
    crlf, _, _ = run_rust(exe, SAMPLE.replace(b'\n', b'\r\n'))
    truth = ev.parse_bits_text(SAMPLE_ANS.decode(), b, n)
    python = qi.decode(torch.as_tensor(llr, dtype=torch.float32), graph, p, S=6, snr=snr).numpy()
    rust = ev.parse_bits_text(out.decode(), b, n)
    np.testing.assert_array_equal(python, truth)
    np.testing.assert_array_equal(rust, truth)
    if out != crlf:
        raise RuntimeError('Sample 1 output differs between LF and CRLF')
    print('Sample 1:', out.decode().strip(), flush=True)
    return {'N': n, 'K': k, 'B': b, 'config': qi.choose_config(n,k,mean_rw), 'mean_rw': mean_rw,
            'mismatches': 0, 'bits': b*n, 'output': out.decode().strip(),
            'python': ev.compute_ber_and_score(python, truth, k), 'rust': ev.compute_ber_and_score(rust, truth, k),
            'runs': [{"wall_seconds": elapsed, "peak_working_set_bytes": peak}], 'sample': True}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--only', choices=('small', 'max', 'sample'))
    parser.add_argument('--exe', type=pathlib.Path, default=ROOT / 'submission/main.exe')
    parser.add_argument('--weights', type=pathlib.Path, default=ROOT / 'weights/params.json')
    parser.add_argument('--receipt', type=pathlib.Path)
    args = parser.parse_args()
    if sys.platform != 'win32':
        parser.error('the peak working set benchmark requires Windows')
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    cpu_kernel = torch.backends.cpu.get_cpu_capability()
    print(f'PyTorch={torch.__version__} CPU={cpu_kernel} threads={torch.get_num_threads()} deterministic=True', flush=True)
    rows = []
    if args.only in (None, 'small'):
        for i, key in enumerate(qi.CONFIG_KEYS):
            n, k, band = key
            rr = k/n
            d, irregular, delta, lane = DESIGN[rr, band][i % 4]
            case = (n, rr, 96, SNRS[rr][lane], ALIGN_SEED+i, irregular, d, delta)
            row = check_case(case, args.exe, args.weights, performance=False)
            if row['config'] != key:
                raise RuntimeError(f'alignment did not exercise intended config: {key}')
            rows.append(row)
    if args.only in (None, 'sample'):
        rows.append(check_sample(args.exe, args.weights))
    if args.only in (None, 'max'):
        rows.append(check_case(MAX, args.exe, args.weights, performance=True))
    mismatches = sum(row['mismatches'] for row in rows)
    bits = sum(row['bits'] for row in rows)
    scores = [sum(row[mode][1] for row in rows) for mode in ('python', 'rust')]
    print(f'Total mismatches={mismatches}/{bits}; Eq(8) Python/Rust={scores[0]:.12f}/{scores[1]:.12f}', flush=True)
    if args.receipt:
        args.receipt.write_text(json.dumps({'cpu_kernel': cpu_kernel, 'torch': torch.__version__,
                                            'mismatches': mismatches, 'bits': bits, 'scores': scores,
                                            'rows': rows}, indent=2), encoding='utf-8')
    for row in rows:
        assert row['mismatches'] == 0 and row['python'] == row['rust'], row
        for run in row['runs']:
            assert run['wall_seconds'] < 5 and run['peak_working_set_bytes'] < 64 * 2**20, row


if __name__ == '__main__':
    main()
