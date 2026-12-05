from __future__ import annotations

import argparse
import math
import pathlib
import subprocess
import time
import zipfile
from typing import Iterator

import numpy as np

DEFAULT_PUBLIC_DIR = pathlib.Path(__file__).resolve().parent.parent


def parse_input_text(text: str, load_G: bool = False) -> tuple[int, int, int, float, np.ndarray, np.ndarray, np.ndarray | None]:
    tokens = text.split()
    N = int(tokens[0])
    K = int(tokens[1])
    B = int(tokens[2])
    snr = float(tokens[3])
    M = N - K

    arr = np.asarray(tokens[4:], dtype=np.float64)
    h_len = M * N
    r_len = B * N
    g_len = K * N
    if arr.size != h_len + r_len + g_len:
        raise ValueError(f"Expected {h_len + r_len + g_len} body tokens, got {arr.size}")

    H = arr[:h_len].reshape(M, N).astype(np.uint8)
    llr = arr[h_len : h_len + r_len].reshape(B, N)
    G = arr[h_len + r_len :].reshape(K, N).astype(np.uint8) if load_G else None
    return N, K, B, snr, H, llr, G


def parse_bits_text(text: str, B: int, N: int) -> np.ndarray:
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if len(lines) != B:
        raise ValueError(f"Expected {B} output lines, got {len(lines)}")
    rows = []
    for idx, ln in enumerate(lines):
        vals = ln.split()
        if len(vals) != N:
            raise ValueError(f"Line {idx} expected {N} columns, got {len(vals)}")
        rows.append(vals)
    bits = np.asarray(rows, dtype=np.int64)
    if not np.all((bits == 0) | (bits == 1)):
        raise ValueError("Output contains values outside {0, 1}")
    return bits.astype(np.uint8)


def compute_ber_and_score(pred_bits: np.ndarray, ans_bits: np.ndarray, K: int) -> tuple[float, float, int]:
    if pred_bits.shape != ans_bits.shape:
        raise ValueError(f"Shape mismatch: pred {pred_bits.shape} vs ans {ans_bits.shape}")
    B = pred_bits.shape[0]
    err_count = int(np.count_nonzero(pred_bits[:, :K] != ans_bits[:, :K]))
    ber = err_count / float(B * K)
    score = -10.0 * math.log10(max(ber, 1e-10))
    return ber, score, err_count


def iter_public37(
    data_dir: pathlib.Path = DEFAULT_PUBLIC_DIR,
    load_G: bool = False,
) -> Iterator[tuple[str, bytes, tuple[int, int, int, float, np.ndarray, np.ndarray, np.ndarray | None], np.ndarray]]:
    zip_path = data_dir / "publish_20261125.zip"
    with zipfile.ZipFile(zip_path, "r") as zf:
        for i in range(1, 37):
            in_name = f"{i:02d}.in"
            ans_name = f"{i:02d}.a"
            raw_in = zf.read(in_name)
            raw_ans = zf.read(ans_name).decode("utf-8")
            parsed = parse_input_text(raw_in.decode("utf-8"), load_G=load_G)
            _, _, B, _, _, _, _ = parsed
            N = parsed[0]
            ans_bits = parse_bits_text(raw_ans, B, N)
            yield f"{i:02d}", raw_in, parsed, ans_bits

    raw_pub_in = (data_dir / "publish.in").read_bytes()
    raw_pub_ans = (data_dir / "publish.ans").read_text(encoding="utf-8")
    parsed_pub = parse_input_text(raw_pub_in.decode("utf-8"), load_G=load_G)
    ans_pub = parse_bits_text(raw_pub_ans, parsed_pub[2], parsed_pub[0])
    yield "publish", raw_pub_in, parsed_pub, ans_pub


def run_decoder_cmd(cmd: str, raw_in: bytes, B: int, N: int, timeout: float = 120.0) -> tuple[np.ndarray, float]:
    t0 = time.perf_counter()
    executable = pathlib.Path(cmd)
    direct = executable.is_file()
    proc = subprocess.run(
        [str(executable.resolve())] if direct else cmd,
        input=raw_in,
        capture_output=True,
        shell=not direct,
        timeout=timeout,
    )
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0:
        stderr = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"Command failed ({proc.returncode}): {stderr}")
    pred = parse_bits_text(proc.stdout.decode("utf-8"), B, N)
    return pred, elapsed


def main() -> None:
    parser = argparse.ArgumentParser(description="LDPC-QAIA evaluator")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--baseline", choices=["hard"], help="Run built-in baseline")
    mode.add_argument("--cmd", type=str, help="Decoder command reading stdin and writing stdout")
    parser.add_argument("--dataset", choices=["public37"], help="Evaluate all 37 public instances")
    parser.add_argument("--input", type=pathlib.Path, help="Single .in file path")
    parser.add_argument("--ans", type=pathlib.Path, help="Single .ans/.a file path")
    parser.add_argument("--data-dir", type=pathlib.Path, default=DEFAULT_PUBLIC_DIR)
    parser.add_argument("--timeout", type=float, default=120.0)
    args = parser.parse_args()

    if args.dataset == "public37":
        cases = iter_public37(args.data_dir)
    elif args.input and args.ans:
        raw_in = args.input.read_bytes()
        parsed = parse_input_text(raw_in.decode("utf-8"))
        ans_bits = parse_bits_text(args.ans.read_text(encoding="utf-8"), parsed[2], parsed[0])
        cases = iter([(args.input.stem, raw_in, parsed, ans_bits)])
    else:
        parser.error("Specify --dataset public37 or both --input and --ans")

    total_score = 0.0
    zip36_score = 0.0
    print(f"{'Case':<8} {'N':>4} {'K':>4} {'B':>3} {'SNR':>5} {'BER':>12} {'Score':>8} {'Time(s)':>9} {'<120s':>6}")
    print("-" * 68)

    for name, raw_in, parsed, ans_bits in cases:
        N, K, B, snr, _, llr, _ = parsed
        if args.baseline == "hard":
            t0 = time.perf_counter()
            pred = (llr < 0).astype(np.uint8)
            elapsed = time.perf_counter() - t0
        else:
            pred, elapsed = run_decoder_cmd(args.cmd, raw_in, B, N, timeout=args.timeout)

        ber, score, _ = compute_ber_and_score(pred, ans_bits, K)
        total_score += score
        if name != "publish":
            zip36_score += score
        ok_time = "YES" if elapsed < 120.0 else "NO"
        print(f"{name:<8} {N:>4} {K:>4} {B:>3} {snr:>5.1f} {ber:>12.6e} {score:>8.4f} {elapsed:>9.4f} {ok_time:>6}")

    print("-" * 68)
    if args.dataset == "public37":
        print(f"Zip 36 total score: {zip36_score:.4f}")
    print(f"All cases total score: {total_score:.4f}")


if __name__ == "__main__":
    main()
