from __future__ import annotations

import argparse
import math
import pathlib
from typing import Iterable

import numpy as np

VALID_N = (648, 1296, 1944, 3888)
VALID_R = (0.5, 2.0 / 3.0, 0.75)

SNR_RANGES: dict[float, tuple[float, float]] = {
    0.5: (5.5, 8.0),
    2.0 / 3.0: (8.5, 11.0),
    0.75: (10.0, 12.5),
}

D_INFO_CHOICES: dict[float, tuple[int, ...]] = {
    0.5: (4, 5, 6, 7, 8),
    2.0 / 3.0: (2, 3, 4),
    0.75: (2,),
}

_PAM4_LEVELS = np.array([3.0, 1.0, -3.0, -1.0], dtype=np.float64) / math.sqrt(10.0)
# Index 0..3 corresponds to (b0, b1) in {(0,0), (0,1), (1,0), (1,1)}:
# (0,0)->+3, (0,1)->+1, (1,0)->-3, (1,1)->-1
_PAM4_B0_ZERO = np.array([0, 1], dtype=np.int64)
_PAM4_B0_ONE = np.array([2, 3], dtype=np.int64)
_PAM4_B1_ZERO = np.array([0, 2], dtype=np.int64)
_PAM4_B1_ONE = np.array([1, 3], dtype=np.int64)


def rate_key(R: float) -> float:
    for r in VALID_R:
        if abs(R - r) < 1e-6:
            return r
    raise ValueError(f"Unsupported code rate R={R}; expected one of {VALID_R}")


def _make_degree_profiles(
    M: int,
    K: int,
    R: float,
    rng: np.random.Generator,
    d_info: int | None = None,
    irregular: bool = False,
    row_mean_delta: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    rk = rate_key(R)
    if d_info is None:
        d_info = int(rng.choice(D_INFO_CHOICES[rk]))

    p_row_weight = round(K * d_info / M)
    col_deg = np.full(K, d_info, dtype=np.int64)
    row_deg = np.full(M, p_row_weight, dtype=np.int64)

    # A genuine endpoint perturbation must change the socket count: a fixed
    # mean of 5 or 9 cannot be irregular with every H row in [5, 9].
    delta = round(M * row_mean_delta)
    if delta:
        step = 1 if delta > 0 else -1
        if abs(delta) >= min(K, M) or not 4 <= p_row_weight + step <= 8 or d_info + step <= 1:
            raise ValueError("row mean offset exceeds row/column degree bounds")
        row_deg[rng.permutation(M)[:abs(delta)]] += step
        col_deg[rng.permutation(K)[:abs(delta)]] += step

    if irregular:
        # Disjoint pairs preserve the socket count, with total H row weights 5..9.
        # With mean 7, two transfers per selected pair expose both endpoints,
        # including at R=3/4. At an endpoint only the column profile can vary.
        row_pairs = rng.permutation(M)[:(M // 2) * 2].reshape(-1, 2)
        shift = min(2, 8 - int(row_deg.max()), int(row_deg.min()) - 4)
        if shift > 0:
            pairs = row_pairs[:max(1, len(row_pairs) // 2)]
            row_deg[pairs[:, 0]] += shift
            row_deg[pairs[:, 1]] -= shift
        if col_deg.min() > 2 and col_deg.max() < 9:
            n_col_perturb = min(K // 2, max(1, K // 6))
            cols = rng.permutation(K)[:2 * n_col_perturb].reshape(-1, 2)
            col_deg[cols[:, 0]] += 1
            col_deg[cols[:, 1]] -= 1

    return row_deg, col_deg


def generate_sparse_p(
    M: int,
    K: int,
    row_deg: np.ndarray,
    col_deg: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Generate simple (no parallel edges) sparse binary matrix P of shape (M, K)."""
    row_stubs = np.repeat(np.arange(M, dtype=np.int32), row_deg)
    col_stubs = np.repeat(np.arange(K, dtype=np.int32), col_deg)
    rng.shuffle(col_stubs)

    E = row_stubs.size
    keys = row_stubs.astype(np.int64) * K + col_stubs.astype(np.int64)

    # Resolve any duplicate (row, col) pairs via local random edge swaps
    for _ in range(200):
        order = np.argsort(keys, kind="mergesort")
        sorted_keys = keys[order]
        dup_mask = sorted_keys[1:] == sorted_keys[:-1]
        if not np.any(dup_mask):
            break
        dup_indices = order[1:][dup_mask]
        P_set = set(keys.tolist())
        for idx in dup_indices:
            r_i = int(row_stubs[idx])
            c_i = int(col_stubs[idx])
            for _ in range(32):
                j = int(rng.integers(0, E))
                r_j = int(row_stubs[j])
                c_j = int(col_stubs[j])
                if r_i == r_j or c_i == c_j:
                    continue
                k1 = r_i * K + c_j
                k2 = r_j * K + c_i
                if k1 not in P_set and k2 not in P_set:
                    P_set.add(k1)
                    P_set.add(k2)
                    col_stubs[idx], col_stubs[j] = c_j, c_i
                    keys[idx], keys[j] = k1, k2
                    break
    else:
        # Rare fallback: reshuffle cleanly
        return generate_sparse_p(M, K, row_deg, col_deg, rng)

    P = np.zeros((M, K), dtype=np.uint8)
    P[row_stubs, col_stubs] = 1

    # The last pass established that order sorts every (row, column) key.
    p_row_adj = np.split(col_stubs[order], np.cumsum(row_deg)[:-1])
    return P, p_row_adj


def generate_ldpc_code(
    N: int,
    R: float,
    rng: np.random.Generator | None = None,
    d_info: int | None = None,
    irregular: bool = False,
    row_mean_delta: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """Generate systematic LDPC parity matrix P (M,K), H=[P|I_M] (M,N), and H row adjacency list."""
    if rng is None:
        rng = np.random.default_rng()
    rk = rate_key(R)
    K = round(N * rk)
    M = N - K
    row_deg, col_deg = _make_degree_profiles(M, K, rk, rng, d_info=d_info, irregular=irregular, row_mean_delta=row_mean_delta)
    P, p_row_adj = generate_sparse_p(M, K, row_deg, col_deg, rng)
    H = np.concatenate([P, np.eye(M, dtype=np.uint8)], axis=1)
    h_row_adj = [np.append(p_row_adj[m], np.int32(K + m)) for m in range(M)]
    return P, H, h_row_adj


def encode_systematic(u: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Encode info bits u (B, K) into systematic codeword c = [u | p] (B, N)."""
    p = ((u.astype(np.int32) @ P.T.astype(np.int32)) & 1).astype(np.uint8)
    return np.concatenate([u.astype(np.uint8), p], axis=1)


def _logsumexp(a: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(a, axis=axis, keepdims=True)
    return np.squeeze(m, axis=axis) + np.log(np.sum(np.exp(a - m), axis=axis))


def modulate_awgn_llr_16qam(
    codewords: np.ndarray,
    snr_db: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Gray 16-QAM modulation (Es=1) + complex AWGN + exact log-sum-exp LLR."""
    B, N = codewords.shape
    if N % 4 != 0:
        raise ValueError(f"N={N} must be divisible by 4 for 16-QAM")
    S = N // 4
    bits = codewords.reshape(B, S, 4)

    idx_i = (bits[:, :, 0].astype(np.int64) << 1) | bits[:, :, 1].astype(np.int64)
    idx_q = (bits[:, :, 2].astype(np.int64) << 1) | bits[:, :, 3].astype(np.int64)
    sym_i = _PAM4_LEVELS[idx_i]
    sym_q = _PAM4_LEVELS[idx_q]

    sigma2 = 0.5 * (10.0 ** (-snr_db / 10.0))
    sigma = math.sqrt(sigma2)
    y_i = sym_i + rng.normal(0.0, sigma, size=(B, S))
    y_q = sym_q + rng.normal(0.0, sigma, size=(B, S))

    inv_2sig2 = 1.0 / (2.0 * sigma2)
    # Orthogonal I/Q channels factor identically in 2D 16-QAM likelihood sums
    lp_i = -((y_i[:, :, None] - _PAM4_LEVELS[None, None, :]) ** 2) * inv_2sig2
    lp_q = -((y_q[:, :, None] - _PAM4_LEVELS[None, None, :]) ** 2) * inv_2sig2

    llr = np.empty((B, S, 4), dtype=np.float64)
    llr[:, :, 0] = _logsumexp(lp_i[:, :, _PAM4_B0_ZERO]) - _logsumexp(lp_i[:, :, _PAM4_B0_ONE])
    llr[:, :, 1] = _logsumexp(lp_i[:, :, _PAM4_B1_ZERO]) - _logsumexp(lp_i[:, :, _PAM4_B1_ONE])
    llr[:, :, 2] = _logsumexp(lp_q[:, :, _PAM4_B0_ZERO]) - _logsumexp(lp_q[:, :, _PAM4_B0_ONE])
    llr[:, :, 3] = _logsumexp(lp_q[:, :, _PAM4_B1_ZERO]) - _logsumexp(lp_q[:, :, _PAM4_B1_ONE])
    return llr.reshape(B, N)


def sample_batch(
    N: int,
    R: float,
    B: int,
    snr_db: float | None = None,
    rng: np.random.Generator | None = None,
    d_info: int | None = None,
    irregular: bool = False,
    row_mean_delta: float = 0.0,
) -> dict[str, object]:
    """Generate a synthetic LDPC + 16-QAM + AWGN batch with random H."""
    if rng is None:
        rng = np.random.default_rng()
    rk = rate_key(R)
    if snr_db is None:
        lo, hi = SNR_RANGES[rk]
        snr_db = float(rng.uniform(lo, hi))
    P, H, h_row_adj = generate_ldpc_code(N, rk, rng=rng, d_info=d_info, irregular=irregular, row_mean_delta=row_mean_delta)
    K = P.shape[1]
    u = rng.integers(0, 2, size=(B, K), dtype=np.uint8)
    # Use the same sparse H to encode, avoiding a dense B×K×M product.
    parity = np.empty((B, N - K), dtype=np.uint8)
    for row, cols in enumerate(h_row_adj):
        parity[:, row] = np.bitwise_xor.reduce(u[:, cols[:-1]], axis=1)
    c = np.concatenate((u, parity), axis=1)
    llr = modulate_awgn_llr_16qam(c, snr_db, rng)
    return {
        "N": N,
        "K": K,
        "M": N - K,
        "B": B,
        "R": rk,
        "snr": snr_db,
        "P": P,
        "H": H,
        "h_row_adj": h_row_adj,
        "codewords": c,
        "llr": llr,
    }


def write_instance_files(
    out_in: pathlib.Path,
    out_ans: pathlib.Path,
    N: int,
    R: float,
    B: int,
    snr_db: float,
    seed: int = 42,
    irregular: bool = False,
) -> None:
    rng = np.random.default_rng(seed)
    batch = sample_batch(N, R, B, snr_db=snr_db, rng=rng, irregular=irregular)
    P: np.ndarray = batch["P"]  # type: ignore[assignment]
    H: np.ndarray = batch["H"]  # type: ignore[assignment]
    K: int = batch["K"]  # type: ignore[assignment]
    llr: np.ndarray = batch["llr"]  # type: ignore[assignment]
    c: np.ndarray = batch["codewords"]  # type: ignore[assignment]
    G = np.concatenate([np.eye(K, dtype=np.uint8), P.T], axis=1)

    out_in.parent.mkdir(parents=True, exist_ok=True)
    out_ans.parent.mkdir(parents=True, exist_ok=True)

    with out_in.open("w", encoding="utf-8") as f:
        f.write(f"{N} {K} {B} {snr_db:.6g}\n")
        np.savetxt(f, H, fmt="%d")
        np.savetxt(f, llr, fmt="%.6f")
        np.savetxt(f, G, fmt="%d")

    np.savetxt(out_ans, c, fmt="%d")


def _load_public_in_only(public_dir: pathlib.Path, target_cases: tuple[str, ...]) -> list[tuple[str, int, int, float, np.ndarray]]:
    import zipfile
    from eval import parse_input_text

    out = []
    zip_path = public_dir / "publish_20261125.zip"
    with zipfile.ZipFile(zip_path, "r") as zf:
        for name in target_cases:
            if name == "publish":
                raw = (public_dir / "publish.in").read_text(encoding="utf-8")
            else:
                raw = zf.read(f"{name}.in").decode("utf-8")
            N, K, _, snr, _, llr, _ = parse_input_text(raw, load_G=False)
            out.append((name, N, K, snr, llr))
    return out


def _self_test(public_dir: pathlib.Path) -> None:
    rng = np.random.default_rng(12345)
    print("=== 1. Parity Check & 12 (N, R) Matrix Validation ===")
    for N in VALID_N:
        for R in VALID_R:
            for irr in (False, True):
                batch = sample_batch(N, R, B=16, rng=rng, irregular=irr)
                H = batch["H"]
                c = batch["codewords"]
                adj = batch["h_row_adj"]
                syndrome = (c.astype(np.int32) @ H.T.astype(np.int32)) & 1
                assert np.all(syndrome == 0), f"Non-zero syndrome for N={N}, R={R}"
                row_weights = [len(row) for row in adj]
                assert min(row_weights) >= 5 and max(row_weights) <= 9, (
                    f"Unexpected row weight range {min(row_weights)}..{max(row_weights)} for N={N}, R={R}"
                )
    print("All 12 (N, R) combinations (regular + irregular) passed (c H^T) mod 2 == 0 and Nm in [5, 9].")

    # Verify 1D I/Q factored LLR equals full 2D 16-QAM LLR
    test_bits = rng.integers(0, 2, size=(32, 64), dtype=np.uint8)
    snr_test = 8.5
    sigma2 = 0.5 * (10.0 ** (-snr_test / 10.0))
    b4 = test_bits.reshape(32, 16, 4)
    sym_i = _PAM4_LEVELS[(b4[:, :, 0] << 1) | b4[:, :, 1]]
    sym_q = _PAM4_LEVELS[(b4[:, :, 2] << 1) | b4[:, :, 3]]
    rng_a = np.random.default_rng(99)
    rng_b = np.random.default_rng(99)
    llr_1d = modulate_awgn_llr_16qam(test_bits, snr_test, rng_a)
    noise_i = rng_b.normal(0.0, math.sqrt(sigma2), size=(32, 16))
    noise_q = rng_b.normal(0.0, math.sqrt(sigma2), size=(32, 16))
    yi = sym_i + noise_i
    yq = sym_q + noise_q
    # Build 16 constellation points
    pts = []
    for bb0 in (0, 1):
        for bb1 in (0, 1):
            for bb2 in (0, 1):
                for bb3 in (0, 1):
                    pts.append((bb0, bb1, bb2, bb3, _PAM4_LEVELS[(bb0 << 1) | bb1], _PAM4_LEVELS[(bb2 << 1) | bb3]))
    pt_i = np.array([p[4] for p in pts])
    pt_q = np.array([p[5] for p in pts])
    lp2d = -(((yi[:, :, None] - pt_i[None, None, :]) ** 2) + ((yq[:, :, None] - pt_q[None, None, :]) ** 2)) / (2.0 * sigma2)
    for k in range(4):
        idx0 = [m for m, p in enumerate(pts) if p[k] == 0]
        idx1 = [m for m, p in enumerate(pts) if p[k] == 1]
        llr_k = _logsumexp(lp2d[:, :, idx0]) - _logsumexp(lp2d[:, :, idx1])
        assert np.allclose(llr_1d.reshape(32, 16, 4)[:, :, k], llr_k, atol=1e-12)
    print("Exact 2D 16-QAM vs factored 1D LLR matched within 1e-12.")

    print("\n=== 2. Public Input vs Synthetic LLR Distribution Comparison (read-only .in only) ===")
    pub_cases = _load_public_in_only(public_dir, ("01", "publish"))
    for name, N, K, snr, pub_llr in pub_cases:
        R = K / N
        syn = sample_batch(N, R, B=1000, snr_db=snr, rng=rng)
        syn_llr: np.ndarray = syn["llr"]  # type: ignore[assignment]
        syn_c: np.ndarray = syn["codewords"]  # type: ignore[assignment]
        syn_hard_ber = float(np.mean((syn_llr[:, :K] < 0).astype(np.uint8) != syn_c[:, :K]))
        print(f"Case {name} (N={N}, R={R:.4f}, SNR={snr:.1f} dB), syn hard BER={syn_hard_ber:.5f}:")
        for mod in range(4):
            p_abs = np.abs(pub_llr[:, mod::4])
            s_abs = np.abs(syn_llr[:, mod::4])
            print(
                f"  i%4=={mod}: pub mean={p_abs.mean():.3f} med={np.median(p_abs):.3f} | "
                f"syn mean={s_abs.mean():.3f} med={np.median(s_abs):.3f}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthetic LDPC 16-QAM data generator")
    parser.add_argument("--self-test", action="store_true", help="Run self-check and distribution comparison")
    parser.add_argument("--N", type=int, choices=VALID_N)
    parser.add_argument("--R", type=float, choices=VALID_R)
    parser.add_argument("--B", type=int, default=100)
    parser.add_argument("--snr", type=float)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--irregular", action="store_true")
    parser.add_argument("--out-in", type=pathlib.Path)
    parser.add_argument("--out-ans", type=pathlib.Path)
    parser.add_argument(
        "--public-dir",
        type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parent.parent,
    )
    args = parser.parse_args()

    if args.self_test:
        _self_test(args.public_dir)
        return

    if args.N is None or args.R is None or args.out_in is None or args.out_ans is None:
        parser.error("Provide --self-test or all of --N, --R, --out-in, --out-ans")

    rk = rate_key(args.R)
    snr = args.snr if args.snr is not None else sum(SNR_RANGES[rk]) * 0.5
    write_instance_files(
        args.out_in,
        args.out_ans,
        args.N,
        rk,
        args.B,
        snr,
        seed=args.seed,
        irregular=args.irregular,
    )
    print(f"Wrote {args.out_in} and {args.out_ans}")


if __name__ == "__main__":
    main()
