from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def phi_pade(u: torch.Tensor) -> torch.Tensor:
    """C^1 rational Pade tanh approximation: phi(+-3)=+-1, phi'(+-3)=0."""
    z = u.clamp(-3.0, 3.0)
    z2 = z * z
    return z * (27.0 + z2) / (27.0 + 9.0 * z2)


def _inv_softplus(y: float) -> float:
    return math.log(math.expm1(max(y, 1e-6)))


def _logit(p: float) -> float:
    p = min(max(p, 1e-6), 1.0 - 1e-6)
    return math.log(p / (1.0 - p))


def _xorshift64_step_np(x: np.ndarray) -> np.ndarray:
    x = x ^ (x << np.uint64(13))
    x = x ^ (x >> np.uint64(7))
    x = x ^ (x << np.uint64(17))
    return x


def xorshift64_noise(
    B: int,
    S: int,
    N: int,
    seed: int = 0x9E3779B97F4A7C15,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic xorshift64 PRNG producing float32 noise in [-1, 1) of shape (B, S-1, N)."""
    if S <= 1:
        empty = torch.empty((B, 0, N), dtype=torch.float32, device=device)
        return empty, empty

    k_streams = B * (S - 1)
    idx = np.arange(k_streams, dtype=np.uint64)
    state = np.uint64(seed) ^ (idx * np.uint64(0x9E3779B97F4A7C15) + np.uint64(0xBF58476D1CE4E5B9))
    state = np.where(state == 0, np.uint64(0x94D049BB133111EB), state)
    state = _xorshift64_step_np(state)
    state = _xorshift64_step_np(state)

    scale = np.float32(1.0 / 8388608.0)  # 2^-23
    one = np.float32(1.0)
    eps = np.empty((k_streams, N), dtype=np.float32)
    eta = np.empty((k_streams, N), dtype=np.float32)

    for i in range(N):
        state = _xorshift64_step_np(state)
        eps[:, i] = (state >> np.uint64(40)).astype(np.float32) * scale - one
    for i in range(N):
        state = _xorshift64_step_np(state)
        eta[:, i] = (state >> np.uint64(40)).astype(np.float32) * scale - one

    eps_t = torch.from_numpy(eps.reshape(B, S - 1, N)).to(device=device)
    eta_t = torch.from_numpy(eta.reshape(B, S - 1, N)).to(device=device)
    return eps_t, eta_t


@dataclass
class SparseParityGraph:
    """Padded row-sparse representation of parity-check matrix H (M x N) for GPU QAIA."""

    N: int
    M: int
    D_max: int
    row_idx: torch.Tensor      # (M, D_max) int64; dummy slots point to N
    flat_idx: torch.Tensor     # (M * D_max,) int64
    row_weights: torch.Tensor  # (M,) float32
    col_deg: torch.Tensor      # (N,) float32
    col_type: torch.Tensor     # (N,) int64: 0 for d_i <= 1, 1 for d_i > 1

    @classmethod
    def from_row_adj(
        cls,
        h_row_adj: list[np.ndarray],
        N: int,
        device: torch.device,
    ) -> "SparseParityGraph":
        M = len(h_row_adj)
        row_w = np.array([len(r) for r in h_row_adj], dtype=np.int64)
        D_max = max(1, int(row_w.max(initial=0)))
        row_idx_np = np.full((M, D_max), N, dtype=np.int64)
        col_deg_np = np.zeros(N, dtype=np.int64)
        for m, cols in enumerate(h_row_adj):
            w = len(cols)
            row_idx_np[m, :w] = cols
            col_deg_np[cols] += 1

        row_idx = torch.from_numpy(row_idx_np).to(device=device, dtype=torch.long)
        col_deg_f = torch.from_numpy(np.maximum(col_deg_np, 1).astype(np.float32)).to(device=device)
        col_type = torch.from_numpy((col_deg_np > 1).astype(np.int64)).to(device=device)
        row_weights = torch.from_numpy(row_w.astype(np.float32)).to(device=device)
        return cls(
            N=N,
            M=M,
            D_max=D_max,
            row_idx=row_idx,
            flat_idx=row_idx.reshape(-1),
            row_weights=row_weights,
            col_deg=col_deg_f,
            col_type=col_type,
        )

    @classmethod
    def from_H(cls, H: np.ndarray, device: torch.device) -> "SparseParityGraph":
        M, N = H.shape
        h_row_adj = [np.flatnonzero(H[m]).astype(np.int32) for m in range(M)]
        return cls.from_row_adj(h_row_adj, N, device)

    def check_products(
        self,
        s: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute exclusive row products E_{m\\i} (BS, M, D_max) and full row products P_m (BS, M)."""
        return ordered_products(torch.cat((s, torch.ones_like(s[:, :1])), dim=1), self.row_idx)

    def scatter_checks(self, contrib: torch.Tensor) -> torch.Tensor:
        """Aggregate per-(m, slot) check contributions (BS, M, D_max) back to N variable nodes."""
        BS = contrib.shape[0]
        agg = torch.zeros((BS, self.N + 1), dtype=contrib.dtype, device=contrib.device)
        idx = self.flat_idx.unsqueeze(0).expand(BS, -1)
        agg.scatter_add_(1, idx, contrib.reshape(BS, -1))
        return agg[:, : self.N]

    def count_unsat(self, x: torch.Tensor) -> torch.Tensor:
        """Exact count of unsatisfied parity checks U^{(s)} for bits c_hat = (x < 0)."""
        BS = x.shape[0]
        c_hat = (x < 0.0).to(torch.int64)
        c_pad = torch.cat([c_hat, torch.zeros((BS, 1), dtype=torch.int64, device=x.device)], dim=1)
        parity = c_pad[:, self.row_idx].sum(dim=-1) & 1
        return parity.sum(dim=-1).to(torch.float32)


def product_parts(cols):
    ones = torch.ones_like(cols[0])
    prefix, suffix = [ones], [ones]
    for left, right in zip(cols[:-1], reversed(cols[1:]), strict=True):
        prefix.append(prefix[-1] * left)
        suffix.append(suffix[-1] * right)
    return prefix, suffix[::-1], prefix[-1] * cols[-1]


def ordered_products(spins, row_cols):
    """Left prefix/right suffix, both in sorted H-column order."""
    cols = spins.index_select(1, row_cols.flatten()).view(spins.shape[0], *row_cols.shape).unbind(-1)
    prefix, suffix, full = product_parts(cols)
    return torch.stack(prefix, -1) * torch.stack(suffix, -1), full


def active_products_cpu(spins, row_cols, slots):
    # Slot-major gathers keep each product over contiguous rows. Select only the
    # requested prefix/suffix pairs, but keep the original row-major scatter order.
    cols = spins.index_select(1, row_cols.flatten()).view(spins.shape[0], *row_cols.shape).unbind(1)
    prefix, suffix, full = product_parts(cols)
    left = torch.stack(prefix, 1).flatten(1).index_select(1, slots)
    right = torch.stack(suffix, 1).flatten(1).index_select(1, slots)
    return left * right, full


def shuffle_indices(length: int, seed: int) -> list[int]:
    mask = (1 << 64) - 1
    order = list(range(length))
    for i in range(length - 1, 0, -1):
        seed ^= (seed << 13) & mask
        seed ^= seed >> 7
        seed ^= (seed << 17) & mask
        j = seed % (i + 1)
        order[i], order[j] = order[j], order[i]
    return order


def color_seed(lane_id):
    return 0x9E3779B97F4A7C15 ^ ((lane_id * 0xD1B54A32D192ED03) & ((1 << 64) - 1))


def column_colors(row_idx: np.ndarray, n: int, k_blocks: int, *, lane_id=0) -> np.ndarray:
    colors = np.zeros(n, dtype=np.int64)
    if not k_blocks:
        return colors
    rows_of = [[] for _ in range(n)]
    for r, cols in enumerate(row_idx.tolist()):
        for c in cols:
            if c < n:
                rows_of[c].append(r)
    counts = [[0] * k_blocks for _ in row_idx]
    sizes = [0] * k_blocks
    for c in shuffle_indices(n, color_seed(lane_id)) if lane_id else range(n):
        rows = rows_of[c]
        if len(rows) <= 1:
            colors[c] = k_blocks
            continue
        b = min(range(k_blocks), key=lambda b: 10000 * sum(counts[r][b] for r in rows) + sizes[b])
        colors[c] = b
        sizes[b] += 1
        for r in rows:
            counts[r][b] += 1
    return colors


def block_layout(row_idx, n, k_blocks, *, fast=False, lane_id=0):
    """CPU layout, with active rows/slots in row order for f32 accumulation."""
    node_colors = column_colors(row_idx, n, k_blocks, lane_id=lane_id)
    colors = np.append(node_colors, -1)[row_idx]
    blocks = []
    order = (shuffle_indices(k_blocks, color_seed(lane_id) ^ 0x94D049BB133111EB) + [k_blocks]
             if lane_id and k_blocks else range(k_blocks + 1))
    for b in order:
        cols = np.flatnonzero(node_colors == b)
        active = colors == b
        count = active.sum(axis=1)
        rows = np.flatnonzero(count >= (2 if fast else 1))
        slots = np.flatnonzero(active[rows])
        if fast:
            single = np.flatnonzero(count == 1)
            own = np.nonzero(active[single])[1]
            blocks.append((cols, rows, slots, single, own, np.arange(len(slots) + len(single))))
        else:
            blocks.append((cols, rows, slots))
    return blocks


def pack_layout(row_idx, n, layout, capacities=None):
    """Pack block gathers; reduction padding is routed to a dummy destination."""
    if capacities is None:
        capacities = [tuple(map(len, block)) for block in layout]
    inverse = np.empty(n + 1, dtype=np.int64)
    offset = 0
    for (cols, *_), (width, *_) in zip(layout, capacities, strict=True):
        inverse[cols] = offset + np.arange(len(cols))
        offset += width
    inverse[n] = offset
    degree = row_idx.shape[1]
    packed = []
    offset = 0
    for (cols, rows, slots, *single), (width, nr, ns, *sizes) in zip(layout, capacities, strict=True):
        dest = inverse[row_idx[rows].ravel()[slots]] - offset
        block = (np.pad(cols, (0, width-len(cols)), constant_values=n-1),
                 np.pad(rows, (0, nr-len(rows))),
                 np.pad(inverse[row_idx[rows]], ((0, nr-len(rows)), (0, 0)), constant_values=inverse[n]),
                 np.pad(slots, (0, ns-len(slots))))
        if single:
            sr, own, _ = single
            cap = sizes[0]
            self_col = inverse[row_idx[sr, own]]
            others = (np.arange(degree)[None, :] != own[:, None])
            other_cols = inverse[row_idx[sr][others]].reshape(len(sr), degree-1).T
            # Merge before scatter to keep the original row/slot order, including CPU rounding.
            order = np.argsort(np.r_[rows[slots // degree] * degree + slots % degree,
                                     sr * degree + own])
            merge = np.r_[np.arange(len(slots)), ns + np.arange(len(sr))][order]
            dest = np.r_[dest, self_col-offset][order]
            # The destination width is fixed across layouts, even when one group is empty.
            tail = ns + cap - len(merge)
            block += (np.pad(dest, (0, tail), constant_values=width),
                      np.pad(sr, (0, cap-len(sr))),
                      np.pad(self_col, (0, cap-len(sr)), constant_values=inverse[n]),
                      np.pad(other_cols, ((0, 0), (0, cap-len(sr))), constant_values=inverse[n]),
                      np.pad(merge, (0, tail)))
        else:
            block += (np.pad(dest, (0, ns-len(dest)), constant_values=width),)
        packed.append(block)
        offset += width
    return inverse[:n], tuple(packed)


def single_slot_products(spins, other_cols, self_col):
    own = spins.index_select(1, self_col)
    others = spins.index_select(1, other_cols.flatten()).view(len(spins), *other_cols.shape).unbind(1)
    excl = torch.ones_like(own) if not others else others[0]
    for value in others[1:]:
        excl = excl * value
    return excl, excl * own


def qam_channel(r, rms, snr, S):
    """Recover normalized Gray PAM-4 Ising terms; invalid headers disable interpolation."""
    B, n = r.shape
    if n % 2 or snr is None or (not isinstance(snr, torch.Tensor) and not math.isfinite(snr)):
        return None
    snr = torch.as_tensor(snr, dtype=torch.float64, device=r.device).reshape(-1, 1)
    var = .5 * torch.exp((-math.log(10.) / 10.) * snr)
    bias = -.2 / var
    valid = torch.isfinite(snr) & (var > 0) & torch.isfinite(var) & torch.isfinite(bias.float())
    # Substitute a harmless variance before the arithmetic, not only after it.
    var = torch.where(valid, var, 1.)
    z = .5 * (torch.exp((r[:, 1::2].double() + .4 / var).clamp(-30., 30.)) + 3.).clamp_min(4.).sqrt()
    u = torch.where(r[:, ::2] >= 0., z.acosh(), -z.acosh()).float() / rms
    bias = (-.2 / var).float() / rms
    valid = valid & torch.isfinite(bias)
    def repeat(v):
        return v[:, None].expand(B, S, v.shape[-1]).reshape(B * S, v.shape[-1])
    return tuple(map(repeat, (u, bias, valid)))


def qam_field(r, spins, qam, msb, lsb):
    if qam is None:
        return r
    u, bias, valid = qam
    even = (1. - msb) * r[:, ::2] + msb * (2. * (2. + spins[:, 1::2]) * u)
    odd = (1. - lsb) * r[:, 1::2] + lsb * (2. * (u * spins[:, ::2] + bias))
    return torch.where(valid, torch.stack((even, odd), -1).flatten(1), r)


def annealed_channel(r, noise, t):
    if noise is None or t == 49:
        return r
    sigma, low_conf, eps_raw = noise
    remaining = np.float32((49 - t) / 49.)
    return r + ((sigma * float(remaining * remaining)) * low_conf) * eps_raw


def make_block_plan(graph, k_blocks, *, fast=False, lane_id=0):
    idx = graph.row_idx.cpu().numpy()
    inverse, blocks = pack_layout(idx, graph.N, block_layout(idx, graph.N, k_blocks, fast=fast, lane_id=lane_id))
    device = graph.row_idx.device
    return (torch.as_tensor(inverse, device=device),
            tuple(tuple(torch.as_tensor(a, device=device) for a in block) for block in blocks))


def colored_dynamics(x, y, r, plan, *, beta, eta_nag, dt, mu, nu, alpha, rho, neg_gamma,
                     xi, gate, c_curv, c_pre, ema, lam, tau, omega, trajectory=False,
                     gate_opp=None, qam=None, qam_msb=None, qam_lsb=None, channel_noise=None):
    """One node-state update per step. Only spin is refreshed between blocks."""
    inverse, blocks = plan
    cpu = x.device.type == "cpu"
    packed = []
    radio = []
    gate_opp = gate if gate_opp is None else gate_opp
    offset = 0
    # xi is [T,B,N], the other node schedules are [T,N].
    for cols, rows, row_cols, slots, dest, *single in blocks:
        width = len(cols)
        if width == 0:
            continue
        schedules = tuple(v.index_select(-1, cols) for v in
                          (beta, eta_nag, dt, mu, nu, alpha, rho, neg_gamma, xi, gate, gate_opp, c_curv, c_pre, ema))
        xb, yb = x.index_select(1, cols), y.index_select(1, cols)
        if cpu:
            nr, degree = row_cols.shape
            slot_rows = slots // degree
            row_cols = row_cols.T.contiguous()
            slots = (slots % degree) * nr + slot_rows
        else:
            slot_rows = None
        if single:
            single_rows, own, others, merge = single
            single = (lam.index_select(1, single_rows), own, others, merge)
        packed.append((offset, width, row_cols, slots, dest, r.index_select(1, cols), lam.index_select(1, rows),
                       schedules, xb, yb, torch.zeros_like(xb), slot_rows, cols, single))
        if qam is None:
            radio.append(None)
        else:
            u, bias, valid = qam
            radio.append((inverse.index_select(0, cols ^ 1), (cols & 1).bool(),
                          u.index_select(1, cols // 2), bias, valid))
        offset += width
    traj = []
    for t in range(len(tau)):
        start_spins = [phi_pade(p[7][0][t] * (p[8] + p[7][1][t] * p[9])) for p in packed]
        spins = torch.cat((*start_spins, torch.ones_like(x[:, :1])), dim=1)
        r_eff = annealed_channel(r, channel_noise, t)
        for b, (start, width, row_cols, slots, dest, rb, lam_b, schedule, xb, yb, sb, slot_rows, cols, single) in enumerate(packed):
            bt, en, d, m, v, a, rh, ng, xi_t, kg, ko, cv, cp, g = (p[t] for p in schedule)
            s = start_spins[b]
            if slots.numel():
                excl, full = (active_products_cpu(spins, row_cols, slots) if cpu else ordered_products(spins, row_cols))
                factor = (lam_b[t] * tau[t]) * (1.0 - omega[t] * full) / (1.0 + tau[t] * full)
                contrib = (excl * factor.index_select(1, slot_rows) if cpu else
                           (excl * factor.unsqueeze(-1)).flatten(1).index_select(1, slots))
            else:
                contrib = xb[:, :0]
            if single:
                lam_s, own, others, merge = single
                excl, full = single_slot_products(spins, others, own)
                one = excl * ((lam_s[t] * tau[t]) * (1.0 - omega[t] * full) / (1.0 + tau[t] * full))
                contrib = (torch.cat((contrib, one), dim=1).index_select(1, merge) if slots.numel() else one)
            # scatter_add in slot order; the extra column discards CUDA graph padding.
            index = dest.expand(len(xb), -1)
            zero = xb.new_zeros((len(xb), width + 1))
            agg = zero.scatter_add(1, index, contrib)[:, :width]
            curv = zero.scatter_add(1, index, contrib * contrib)[:, :width]
            eff = (agg - cv * curv * sb) * (1.0 / torch.sqrt(1.0 + cp * curv))
            sb = g * sb + (1.0 - g) * s
            s2 = s * s
            transverse = ng * s * torch.sqrt(1.0 - .99 * s2)
            field = rb if r_eff is r else r_eff.index_select(1, cols)
            if radio[b] is not None:
                partner, odd, u, bias, valid = radio[b]
                other_spin = spins.index_select(1, partner)
                msb, lsb = qam_msb[t], qam_lsb[t]
                even_field = (1. - msb) * field + msb * (2. * (2. + other_spin) * u)
                odd_field = (1. - lsb) * field + lsb * (2. * (u * other_spin + bias))
                field = torch.where(valid, torch.where(odd, odd_field, even_field), field)
            channel = a * (1.0 - rh * s2) * field
            gain = (1.0 - torch.where(s * eff >= 0., kg, ko) * s2).view(len(xi_t), -1, width)
            check = (xi_t[:, None, :] * gain).view_as(xb) * eff
            yb = m * yb + d * (transverse + channel + check)
            xb = v * xb + yb
            packed[b] = (start, width, row_cols, slots, dest, rb, lam_b, schedule, xb, yb, sb, slot_rows, cols, single)
            refreshed = phi_pade(bt * (xb + en * yb))
            # The row gathers save indices, not the base spin tensor, for backward.
            spins[:, start:start + width] = refreshed
        if trajectory and t >= len(tau) // 2:
            traj.append(torch.cat([p[8] for p in packed], dim=1).index_select(1, inverse))
    return torch.stack(traj) if trajectory else torch.cat([p[8] for p in packed], dim=1).index_select(1, inverse)


LADDER = (0.45, 0.75, 1.05, 1.45, 2.00)


def initial_noise(r, S, eps, eta, use_ladder):
    if use_ladder:
        ladder = r.new_tensor(LADDER[:S-1])[None, :, None]
        return eps * ladder, eta * ladder
    return eps, eta


def curved_checks(graph, contrib, s, s_bar, c_curv, c_pre, gamma_ema):
    check_agg = graph.scatter_checks(contrib)
    curv = graph.scatter_checks(contrib * contrib)
    scale = 1.0 / torch.sqrt(1.0 + c_pre * curv)
    check_eff = (check_agg - c_curv * curv * s_bar) * scale
    return check_eff, gamma_ema * s_bar + (1.0 - gamma_ema) * s


class BaseQAIADecoder(nn.Module):
    def __init__(
        self,
        n_steps: int = 50,
        c0_init: float = 0.25,
        sigma_x0: float = 0.90,
        sigma_y0: float = 0.35,
        kappa0: float = 0.60,
        *, learn_initial: bool = False,
    ) -> None:
        super().__init__()
        self.n_steps = n_steps
        self.c0 = nn.Parameter(torch.tensor(float(c0_init), dtype=torch.float32))
        initial = (sigma_x0, sigma_y0, kappa0)
        if learn_initial:
            self.initial_raw = nn.Parameter(torch.tensor([_inv_softplus(v) for v in initial], dtype=torch.float32))
        else:
            self.register_buffer("initial_fixed", torch.tensor(initial, dtype=torch.float32), persistent=False)

    def initial_perturbation(self) -> tuple[torch.Tensor, ...]:
        if hasattr(self, "initial_raw"):
            return F.softplus(self.initial_raw).clamp(0.02, 3.5).unbind()
        return self.initial_fixed.unbind()

    @torch.no_grad()
    def set_initial_perturbation(self, sigma_x0: float, sigma_y0: float, kappa0: float) -> None:
        values = (sigma_x0, sigma_y0, kappa0)
        if hasattr(self, "initial_raw"):
            self.initial_raw.copy_(self.initial_raw.new_tensor([_inv_softplus(v) for v in values]))
        else:
            self.initial_fixed.copy_(self.initial_fixed.new_tensor(values))

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def _normalize_llr(self, r: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt(torch.mean(r * r, dim=-1, keepdim=True) + 1e-6)
        return r / rms

    def _init_states(
        self,
        r_tilde: torch.Tensor,
        S: int,
        clip_init: bool,
        seed: int,
        c0_eff: torch.Tensor | None = None,
        *, randomize: bool = False, use_ladder: bool = False,
        noise: tuple[torch.Tensor, torch.Tensor] | None = None, pert_floor: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, N = r_tilde.shape
        x0 = (self.c0 if c0_eff is None else c0_eff) * r_tilde
        if clip_init:
            x0_det = x0.clamp(-1.0, 1.0)
        else:
            x0_det = x0

        if S == 1:
            return x0_det, torch.zeros_like(x0_det)

        if randomize:
            if noise is None:
                eps = r_tilde.new_empty((B, S - 1, N)).uniform_(-1.0, 1.0)
                eta = torch.empty_like(eps).uniform_(-1.0, 1.0)
            else:
                eps, eta = noise
        else:
            eps, eta = xorshift64_noise(B, S, N, seed=seed, device=r_tilde.device)
        eps, eta = initial_noise(r_tilde, S, eps, eta, use_ladder)
        sigma_x0, sigma_y0, kappa0 = self.initial_perturbation()
        s_conf = phi_pade(kappa0 * r_tilde).unsqueeze(1)
        low_conf = pert_floor + (1.0 - pert_floor) * (1.0 - s_conf * s_conf)
        x_pert = x0.unsqueeze(1) + sigma_x0 * low_conf * eps
        if clip_init:
            x_pert = x_pert.clamp(-1.0, 1.0)

        x = torch.cat([x0_det.unsqueeze(1), x_pert], dim=1).reshape(B * S, N)
        y0 = torch.zeros((B, 1, N), dtype=r_tilde.dtype, device=r_tilde.device)
        y_pert = sigma_y0 * eta
        y = torch.cat([y0, y_pert], dim=1).reshape(B * S, N)
        return x, y

    def _select_best(
        self,
        x: torch.Tensor,
        r_tilde: torch.Tensor,
        graph: SparseParityGraph,
        B: int,
        S: int,
    ) -> torch.Tensor:
        if S == 1:
            return (x < 0.0).to(torch.uint8)

        N = graph.N
        sigma = torch.where(x >= 0.0, torch.ones_like(x), -torch.ones_like(x))
        unsat = graph.count_unsat(x)
        r_rep = r_tilde.unsqueeze(1).expand(B, S, N).reshape(B * S, N)
        energy = -(r_rep * sigma).sum(dim=-1) + 200.0 * unsat
        best_s = energy.view(B, S).argmin(dim=1)
        sigma_best = sigma.view(B, S, N)[torch.arange(B, device=x.device), best_s]
        return (sigma_best < 0.0).to(torch.uint8)


class DUSBPoly(BaseQAIADecoder):
    """Route A: Deep-Unfolded Simulated Bifurcation + Multi-body Product HUBO."""

    def __init__(
        self,
        n_steps: int = 50,
        sigma_x0: float = 0.35,
        sigma_y0: float = 0.10,
        kappa0: float = 0.80,
    ) -> None:
        super().__init__(n_steps=n_steps, c0_init=0.25, sigma_x0=sigma_x0, sigma_y0=sigma_y0, kappa0=kappa0)
        T = n_steps
        self.dt_raw = nn.Parameter(torch.full((T, 2), _inv_softplus(0.5), dtype=torch.float32))
        p_sched = torch.linspace(0.0, 1.1, T, dtype=torch.float32).unsqueeze(1).repeat(1, 2)
        self.p = nn.Parameter(p_sched)
        self.alpha_raw = nn.Parameter(torch.full((T, 2), _inv_softplus(0.5), dtype=torch.float32))
        self.xi_raw = nn.Parameter(torch.full((T, 2), _inv_softplus(0.5), dtype=torch.float32))
        self.mu_raw = nn.Parameter(torch.full((T, 2), _logit(0.85), dtype=torch.float32))

        self.gamma = nn.Parameter(torch.full((T,), 0.5, dtype=torch.float32))
        self.lambda0_raw = nn.Parameter(torch.full((T,), _inv_softplus(1.0), dtype=torch.float32))
        self.eta = nn.Parameter(torch.zeros((T,), dtype=torch.float32))
        beta_sched = torch.tensor([_inv_softplus(v) for v in torch.linspace(1.0, 3.5, T)], dtype=torch.float32)
        self.beta_raw = nn.Parameter(beta_sched)

    def forward(
        self,
        r: torch.Tensor,
        graph: SparseParityGraph,
        S: int = 1,
        return_traj: bool = False,
        seed: int = 0x9E3779B97F4A7C15,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        B, _ = r.shape
        r_tilde = self._normalize_llr(r)
        r_rep = r_tilde if S == 1 else r_tilde.unsqueeze(1).expand(B, S, graph.N).reshape(B * S, graph.N)
        x, y = self._init_states(r_tilde, S=S, clip_init=True, seed=seed)

        ct = graph.col_type
        dt_mat = F.softplus(self.dt_raw)[:, ct]
        p_mat = self.p[:, ct]
        alpha_mat = F.softplus(self.alpha_raw)[:, ct]
        xi_mat = F.softplus(self.xi_raw)[:, ct]
        mu_mat = torch.sigmoid(self.mu_raw)[:, ct]
        deg_scale_mat = torch.exp(-self.gamma.unsqueeze(1) * torch.log(graph.col_deg).unsqueeze(0))
        lam_mat = F.softplus(self.lambda0_raw).unsqueeze(1) * torch.exp(
            self.eta.unsqueeze(1) * (graph.row_weights.unsqueeze(0) - 7.0)
        )
        beta_vec = F.softplus(self.beta_raw)

        traj: list[torch.Tensor] = []
        half = self.n_steps // 2
        for t in range(self.n_steps):
            s = phi_pade(beta_vec[t] * x)
            e_excl, _ = graph.check_products(s)
            contrib = e_excl * lam_mat[t].view(1, graph.M, 1)
            check_agg = graph.scatter_checks(contrib)

            force = alpha_mat[t] * r_rep + xi_mat[t] * deg_scale_mat[t] * check_agg
            dt_t = dt_mat[t]
            y = mu_mat[t] * y + dt_t * (-(1.0 - p_mat[t]) * x + force)
            x_next = x + dt_t * y

            over = x_next.abs() > 1.0
            y = torch.where(over, torch.zeros_like(y), y)
            if self.training:
                x = x_next + (x_next.clamp(-1.0, 1.0) - x_next).detach()
            else:
                x = x_next.clamp(-1.0, 1.0)

            if return_traj and t >= half:
                traj.append(x)

        if return_traj:
            return torch.stack(traj, dim=0), r_tilde
        return self._select_best(x, r_tilde, graph, B, S)


class DUSBLogBarrier(BaseQAIADecoder):
    """Route B1: Deep-Unfolded Simulated Bifurcation + Log-Barrier HUBO."""

    def __init__(
        self,
        n_steps: int = 50,
        sigma_x0: float = 0.35,
        sigma_y0: float = 0.10,
        kappa0: float = 0.80,
    ) -> None:
        super().__init__(n_steps=n_steps, c0_init=0.25, sigma_x0=sigma_x0, sigma_y0=sigma_y0, kappa0=kappa0)
        T = n_steps
        self.dt_raw = nn.Parameter(torch.full((T, 2), _inv_softplus(0.5), dtype=torch.float32))
        p_sched = torch.linspace(0.0, 1.1, T, dtype=torch.float32).unsqueeze(1).repeat(1, 2)
        self.p = nn.Parameter(p_sched)
        self.alpha_raw = nn.Parameter(torch.full((T, 2), _inv_softplus(0.5), dtype=torch.float32))
        self.xi_raw = nn.Parameter(torch.full((T, 2), _inv_softplus(0.5), dtype=torch.float32))
        self.mu_raw = nn.Parameter(torch.full((T, 2), _logit(0.85), dtype=torch.float32))

        self.gamma = nn.Parameter(torch.full((T,), 0.5, dtype=torch.float32))
        self.lambda0_raw = nn.Parameter(torch.full((T,), _inv_softplus(0.6), dtype=torch.float32))
        self.eta = nn.Parameter(torch.zeros((T,), dtype=torch.float32))
        beta_sched = torch.tensor([_inv_softplus(v) for v in torch.linspace(1.0, 3.5, T)], dtype=torch.float32)
        self.beta_raw = nn.Parameter(beta_sched)
        self.tau_raw = nn.Parameter(torch.linspace(0.8, 2.2, T, dtype=torch.float32))

    def forward(
        self,
        r: torch.Tensor,
        graph: SparseParityGraph,
        S: int = 1,
        return_traj: bool = False,
        seed: int = 0x9E3779B97F4A7C15,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        B, _ = r.shape
        r_tilde = self._normalize_llr(r)
        r_rep = r_tilde if S == 1 else r_tilde.unsqueeze(1).expand(B, S, graph.N).reshape(B * S, graph.N)
        x, y = self._init_states(r_tilde, S=S, clip_init=True, seed=seed)

        ct = graph.col_type
        dt_mat = F.softplus(self.dt_raw)[:, ct]
        p_mat = self.p[:, ct]
        alpha_mat = F.softplus(self.alpha_raw)[:, ct]
        xi_mat = F.softplus(self.xi_raw)[:, ct]
        mu_mat = torch.sigmoid(self.mu_raw)[:, ct]
        deg_scale_mat = torch.exp(-self.gamma.unsqueeze(1) * torch.log(graph.col_deg).unsqueeze(0))
        lam_mat = F.softplus(self.lambda0_raw).unsqueeze(1) * torch.exp(
            self.eta.unsqueeze(1) * (graph.row_weights.unsqueeze(0) - 7.0)
        )
        beta_vec = F.softplus(self.beta_raw)
        tau_vec = 0.98 * torch.sigmoid(self.tau_raw)

        traj: list[torch.Tensor] = []
        half = self.n_steps // 2
        for t in range(self.n_steps):
            s = phi_pade(beta_vec[t] * x)
            e_excl, p_full = graph.check_products(s)
            tau_t = tau_vec[t]
            row_factor = (lam_mat[t].unsqueeze(0) * tau_t) / (1.0 + tau_t * p_full)
            contrib = e_excl * row_factor.unsqueeze(-1)
            check_agg = graph.scatter_checks(contrib)

            force = alpha_mat[t] * r_rep + xi_mat[t] * deg_scale_mat[t] * check_agg
            dt_t = dt_mat[t]
            y = mu_mat[t] * y + dt_t * (-(1.0 - p_mat[t]) * x + force)
            x_next = x + dt_t * y

            over = x_next.abs() > 1.0
            y = torch.where(over, torch.zeros_like(y), y)
            if self.training:
                x = x_next + (x_next.clamp(-1.0, 1.0) - x_next).detach()
            else:
                x = x_next.clamp(-1.0, 1.0)

            if return_traj and t >= half:
                traj.append(x)

        if return_traj:
            return torch.stack(traj, dim=0), r_tilde
        return self._select_best(x, r_tilde, graph, B, S)



ADAPTIVE_FIELDS = ("zeta_beta", "snr_beta", "snr_alpha", "zeta_xi")


def snr_reference(rate: float) -> float:
    centers = {0.5: 6.75, 2.0 / 3.0: 9.75, 0.75: 11.25}
    if rate in centers:
        return centers[rate]
    return float(np.float32(3.75) + np.float32(10.0) * np.float32(rate))


def snr_offset(snr: float | None, reference: float) -> float:
    if snr is None or not math.isfinite(snr):
        return 0.0
    return max(-2.0, min(2.0, (snr - reference) * 0.5))


def schedule_exp(x: torch.Tensor) -> torch.Tensor:
    # CPU and standalone Rust round transcendental schedules from f64 to f32.
    # Their native f32 exp kernels can differ by an ulp, enough to flip a
    # nearly tied trajectory after unrolling. Keep CUDA training in f32.
    return x.double().exp().to(x.dtype) if x.device.type == "cpu" else x.exp()


def adaptive_schedule(
    graph: SparseParityGraph, delta_snr: torch.Tensor, *, beta: torch.Tensor,
    alpha: torch.Tensor, xi: torch.Tensor, gamma: torch.Tensor, c0: torch.Tensor,
    zeta_beta: torch.Tensor, snr_beta: torch.Tensor, snr_alpha: torch.Tensor,
    zeta_xi: torch.Tensor, snr_c0: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fold graph and SNR effects into the coefficients before dynamics."""
    delta_rw = (graph.row_weights.mean() - 7.0).clamp(-4.0, 4.0) if graph.M else beta.new_zeros(())
    ct = graph.col_type
    col_deg = graph.col_deg
    degree_logs = col_deg.double().log().to(col_deg.dtype) if col_deg.device.type == "cpu" else col_deg.log()
    if delta_snr.ndim == 0:
        beta_eff = beta[:, ct] * schedule_exp(zeta_beta * delta_rw + snr_beta * delta_snr).unsqueeze(1)
        alpha_eff = alpha[:, ct] * schedule_exp(snr_alpha * delta_snr).unsqueeze(1)
    else:
        beta_eff = beta[:, None, ct] * schedule_exp(
            zeta_beta[:, None] * delta_rw + snr_beta[:, None] * delta_snr).unsqueeze(-1)
        alpha_eff = alpha[:, None, ct] * schedule_exp(snr_alpha[:, None] * delta_snr).unsqueeze(-1)
    xi_deg = xi[:, ct] * schedule_exp(
        -gamma.unsqueeze(1) * degree_logs.unsqueeze(0) + (zeta_xi * delta_rw).unsqueeze(1)
    )
    c0_eff = c0 * schedule_exp(snr_c0 * delta_snr)
    return beta_eff, alpha_eff, xi_deg, c0_eff.unsqueeze(-1) if delta_snr.ndim else c0_eff

class DULQALogBarrier(BaseQAIADecoder):
    """Deep-unfolded Hessian-damped LQA with log-barrier parity checks."""

    def __init__(
        self,
        n_steps: int = 50,
        sigma_x0: float = 1.60,
        sigma_y0: float = 0.60,
        kappa0: float = 0.40,
    ) -> None:
        super().__init__(n_steps=n_steps, c0_init=0.30, sigma_x0=sigma_x0, sigma_y0=sigma_y0,
                         kappa0=kappa0, learn_initial=True)
        T = n_steps
        self.use_ladder = False
        self.n_info_blocks = 0
        self.pert_floor = 0.0
        self.c_curv = nn.Parameter(torch.zeros(T, 2))
        self.c_pre_raw = nn.Parameter(torch.full((T, 2), -6.0))
        self.gamma_ema_raw = nn.Parameter(torch.zeros(T, 2))
        self.dt_raw = nn.Parameter(torch.full((T, 2), _inv_softplus(0.3), dtype=torch.float32))
        self.alpha_raw = nn.Parameter(torch.full((T, 2), _inv_softplus(0.5), dtype=torch.float32))
        self.xi_raw = nn.Parameter(torch.full((T, 2), _inv_softplus(0.5), dtype=torch.float32))
        self.mu_raw = nn.Parameter(torch.full((T, 2), _logit(0.80), dtype=torch.float32))
        self.nu = nn.Parameter(torch.full((T, 2), 0.98, dtype=torch.float32))

        self.gamma = nn.Parameter(torch.full((T,), 0.5, dtype=torch.float32))
        self.lambda0_raw = nn.Parameter(torch.full((T,), _inv_softplus(0.6), dtype=torch.float32))
        self.eta = nn.Parameter(torch.zeros((T,), dtype=torch.float32))
        beta_sched = torch.tensor([_inv_softplus(v) for v in torch.linspace(1.0, 2.5, T)], dtype=torch.float32)
        self.beta_raw = nn.Parameter(beta_sched[:, None].repeat(1, 2))
        self.tau_raw = nn.Parameter(torch.linspace(0.8, 2.2, T, dtype=torch.float32))
        self.omega = nn.Parameter(torch.full((T,), 0.99 / (1.0 + math.exp(4.5)), dtype=torch.float32))
        self.theta_q = nn.Parameter(torch.zeros((T, 2), dtype=torch.float32))
        self.eta_nag = nn.Parameter(torch.zeros((T, 2), dtype=torch.float32))
        self.kappa_q_raw = nn.Parameter(torch.tensor(_inv_softplus(0.6), dtype=torch.float32))
        self.Gamma = nn.Parameter(torch.linspace(0.5, 0.0, T, dtype=torch.float32)[:, None].repeat(1, 2))
        self.rho_raw = nn.Parameter(torch.full((T, 2), _logit(0.85), dtype=torch.float32))
        self.kappa_gate_raw = nn.Parameter(torch.full((T, 2), _logit(0.75 / 0.95), dtype=torch.float32))
        self.kappa_opp_raw = nn.Parameter(self.kappa_gate_raw.detach().clone())
        for name in ADAPTIVE_FIELDS:
            setattr(self, name, nn.Parameter(torch.zeros(T, dtype=torch.float32)))
        self.snr_c0 = nn.Parameter(torch.zeros((), dtype=torch.float32))
        self.qam_lsb_raw = nn.Parameter(torch.full((T,), -2.8, dtype=torch.float32))
        self.qam_msb_raw = nn.Parameter(torch.full((T,), -3.5, dtype=torch.float32))

    def forward(
        self,
        r: torch.Tensor,
        graph: SparseParityGraph,
        S: int = 1,
        return_traj: bool = False,
        seed: int = 0x9E3779B97F4A7C15,
        *, delta_snr: float | torch.Tensor = 0.0,
        noise: tuple[torch.Tensor, torch.Tensor] | None = None, block_plan=None, snr=None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        B, _ = r.shape
        rms = torch.sqrt(torch.mean(r * r, dim=-1, keepdim=True) + 1e-6)
        r_tilde = r / rms
        qam = qam_channel(r, rms, snr, S)
        qam_msb = .35 * self.qam_msb_raw.sigmoid()
        qam_lsb = self.qam_lsb_raw.sigmoid()
        r_rep = r_tilde if S == 1 else r_tilde.unsqueeze(1).expand(B, S, graph.N).reshape(B * S, graph.N)
        beta_vec, alpha_mat, xi_deg, c0_eff = adaptive_schedule(
            graph, torch.as_tensor(delta_snr, dtype=r.dtype, device=r.device),
            beta=F.softplus(self.beta_raw), alpha=F.softplus(self.alpha_raw),
            xi=F.softplus(self.xi_raw), gamma=self.gamma, c0=self.c0,
            zeta_beta=self.zeta_beta, snr_beta=self.snr_beta, snr_alpha=self.snr_alpha,
            zeta_xi=self.zeta_xi, snr_c0=self.snr_c0,
        )
        x, y = self._init_states(r_tilde, S=S, clip_init=False, seed=seed, c0_eff=c0_eff,
                                 randomize=self.training, noise=noise, use_ladder=self.use_ladder, pert_floor=self.pert_floor)
        q = phi_pade(F.softplus(self.kappa_q_raw) * r_tilde.abs())

        ct = graph.col_type
        dt_mat = F.softplus(self.dt_raw)[:, ct]
        mu_mat = torch.sigmoid(self.mu_raw)[:, ct]
        nu_mat = self.nu[:, ct]
        lam_mat = F.softplus(self.lambda0_raw).unsqueeze(1) * schedule_exp(
            self.eta.unsqueeze(1) * (graph.row_weights.unsqueeze(0) - 7.0)
        )
        tau_vec = 0.99 * torch.sigmoid(self.tau_raw)
        c_curv = self.c_curv[:, ct]
        c_pre = F.softplus(self.c_pre_raw)[:, ct]
        gamma_ema = self.gamma_ema_raw.sigmoid()[:, ct]
        s_bar = torch.zeros_like(x)
        theta_q = self.theta_q[:, ct]
        eta_nag = self.eta_nag[:, ct]
        xi_static = xi_deg[:, None, :] * (1.0 - theta_q[:, None, :] * q)
        neg_gamma_field = -self.Gamma[:, ct]
        rho_mat = torch.sigmoid(self.rho_raw)[:, ct]
        kappa_gate = (0.95 * torch.sigmoid(self.kappa_gate_raw))[:, ct]
        kappa_opp = (0.95 * torch.sigmoid(self.kappa_opp_raw))[:, ct]

        if self.n_info_blocks:
            if block_plan is None:
                block_plan = make_block_plan(graph, self.n_info_blocks, fast=qam is not None)
            result = colored_dynamics(x, y, r_rep, block_plan, beta=beta_vec, eta_nag=eta_nag, dt=dt_mat,
                                      mu=mu_mat, nu=nu_mat, alpha=alpha_mat, rho=rho_mat, neg_gamma=neg_gamma_field,
                                      xi=xi_static, gate=kappa_gate, gate_opp=kappa_opp, c_curv=c_curv, c_pre=c_pre, ema=gamma_ema,
                                      lam=lam_mat, tau=tau_vec, omega=self.omega, trajectory=return_traj,
                                      qam=qam, qam_msb=qam_msb, qam_lsb=qam_lsb)
            return (result, r_tilde) if return_traj else self._select_best(result, r_tilde, graph, B, S)

        traj: list[torch.Tensor] = []
        half = self.n_steps // 2
        for t in range(self.n_steps):
            s = phi_pade(beta_vec[t] * (x + eta_nag[t] * y))
            s2 = s * s
            e_excl, p_full = graph.check_products(s)
            tau_t = tau_vec[t]
            lam_tau = lam_mat[t].unsqueeze(0) * tau_t
            row_factor = lam_tau * (1.0 - self.omega[t] * p_full) / (1.0 + tau_t * p_full)
            contrib = e_excl * row_factor.unsqueeze(-1)
            check_eff, s_bar = curved_checks(graph, contrib, s, s_bar, c_curv[t], c_pre[t], gamma_ema[t])

            transverse = neg_gamma_field[t] * s * torch.sqrt(1.0 - 0.99 * s2)
            channel = alpha_mat[t] * (1.0 - rho_mat[t] * s2) * qam_field(r_rep, s, qam, qam_msb[t], qam_lsb[t])
            check_gain = 1.0 - torch.where(s * check_eff >= 0., kappa_gate[t], kappa_opp[t]) * s2
            check_term = (xi_static[t, :, None, :] * check_gain.view(B, S, graph.N)).view_as(x) * check_eff
            force = transverse + channel + check_term

            y = mu_mat[t] * y + dt_mat[t] * force
            x = nu_mat[t] * x + y

            if return_traj and t >= half:
                traj.append(x)

        if return_traj:
            return torch.stack(traj, dim=0), r_tilde
        return self._select_best(x, r_tilde, graph, B, S)


MODEL_REGISTRY: dict[str, type[BaseQAIADecoder]] = {
    "DU-SB-Poly": DUSBPoly,
    "DU-SB-LogBarrier": DUSBLogBarrier,
    "DU-LQA-LogBarrier": DULQALogBarrier,
}
