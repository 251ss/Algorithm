"""Offline Gray 4-PAM likelihood readout for frozen system-code QAIA proposals."""
import numpy as np


def symbol_scores(llr, snr):
    """Invert the received sign-bit LLR for t=y/(sqrt(10)*var), batch or one frame."""
    var = .5 * 10**(-snr/10)
    l = np.asarray(llr, np.float64)[..., ::2]
    a = np.array([3., 1., -3., -1.])
    c = -a*a/(20*var)
    target = np.abs(l)
    lo, hi = np.zeros_like(l), target/2+1
    for _ in range(32):
        mid = (hi+lo)/2
        val = np.logaddexp(3*mid+c[0], mid+c[1])-np.logaddexp(-3*mid+c[2], -mid+c[3])
        left = val < target
        lo, hi = np.where(left, mid, lo), np.where(left, hi, mid)
    vals = np.copysign((lo+hi)/2, l)[..., None]*a + c
    return np.swapaxes(vals, -1, -2)


def prepare_graph(P, k):
    """Pad sparse system-code rows with a zero-bit sentinel; build axis incidence."""
    packed = np.full((len(P), max(map(len, P))), k, dtype=np.intp)
    axes = [{i//2} for i in range(k)]
    for j, row in enumerate(P):
        packed[j, :len(row)] = row
        for i in row:
            axes[i].add((k+j)//2)
    return packed, tuple(tuple(sorted(x)) for x in axes)


def encode(u, packed):
    zero = np.zeros((*u.shape[:-1], 1), dtype=u.dtype)
    padded = np.concatenate((u, zero), axis=-1)
    par = np.bitwise_xor.reduce(padded[..., packed], axis=-1)
    return np.concatenate((u, par), axis=-1)


def tags(c):
    return 2*c[..., ::2]+c[..., 1::2]


def readout(u, packed, axes_of, scores):
    """Choose whole and component strings; no labels and no new local proposals."""
    diff = np.flatnonzero((u != u[:1]).any(axis=0))
    merged = u[0].copy()
    if not len(diff):
        return u[0], merged, [], 0.
    values = scores[tags(encode(u, packed)), np.arange(scores.shape[-1])]
    values -= values[0].copy()
    totals = values.sum(axis=1)
    best = totals.argmax()  # first maximum = lowest slot
    parent = list(range(len(diff)))
    first = {}

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for j, i in enumerate(diff):
        for axis in axes_of[i]:
            if axis in first:
                parent[root(j)] = root(first[axis])
            else:
                first[axis] = j
    groups, axes = {}, {}
    for j, i in enumerate(diff):
        groups.setdefault(root(j), []).append(i)
    for axis, j in first.items():
        axes.setdefault(root(j), []).append(axis)
    local_score = 0.
    for g, idx in groups.items():
        sums = values[:, sorted(axes[g])].sum(axis=1)
        winner = sums.argmax()
        merged[idx] = u[winner, idx]
        local_score += sums[winner]
    return u[best], merged, list(map(len, groups.values())), local_score
