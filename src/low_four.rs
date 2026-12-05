//! Offline topology builder. Greedy columns, exact residual row capacities.
struct Rng(u64);
impl Rng {
    fn pick(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % n as u64) as usize
    }
}

fn repair(rows: &mut [Vec<usize>], cols: &mut [usize], d: usize, rng: &mut Rng) -> Option<u32> {
    let k = cols.len() / d;
    let neighbors = |c: usize| c * d..(c + 1) * d;
    let mut overlaps = vec![0u8; k];
    for c in 0..k {
        loop {
            overlaps.fill(0);
            let mut conflict = None;
            for (slot, &r) in cols[neighbors(c)].iter().enumerate() {
                for &old in &rows[r] {
                    if old >= c {
                        continue;
                    }
                    overlaps[old] += 1;
                    if overlaps[old] > 2 {
                        conflict = Some((slot, r));
                    }
                }
            }
            let Some((slot, r)) = conflict else {
                break;
            };
            let before_r = rows[r].iter().position(|&v| v == c).unwrap();
            let increment = |col, from, to: usize, ignore| -> Option<u32> {
                for &old in &rows[to] {
                    if old == ignore {
                        continue;
                    }
                    let overlap = cols[neighbors(col)]
                        .iter()
                        .filter(|&&row| row != from && cols[neighbors(old)].contains(&row))
                        .count();
                    if overlap >= 2 {
                        return None;
                    }
                }
                Some(0)
            };
            let mut best: Option<(u32, usize, usize, usize)> = None;
            for _ in 0..2048 {
                let target = rng.pick(rows.len());
                if cols[neighbors(c)].contains(&target) {
                    continue;
                }
                let pos = rng.pick(rows[target].len());
                let other = rows[target][pos];
                if cols[neighbors(other)].contains(&r) {
                    continue;
                }
                let Some(a) = increment(c, r, target, other) else {
                    continue;
                };
                let Some(b) = increment(other, target, r, c) else {
                    continue;
                };
                let cost = a + b;
                if best.is_none_or(|(old, ..)| cost < old) {
                    best = Some((cost, target, pos, other));
                }
                if cost == 0 {
                    break;
                }
            }
            let (_, target, pos, other) = best?;
            let other_slot = neighbors(other).find(|&i| cols[i] == target).unwrap();
            cols[other_slot] = r;
            cols[c * d + slot] = target;
            rows[r][before_r] = other;
            rows[target][pos] = c;
        }
    }
    let mut cycles = 0;
    for c in 0..k {
        overlaps.fill(0);
        for &r in &cols[neighbors(c)] {
            for &old in &rows[r] {
                if old >= c {
                    continue;
                }
                cycles += u32::from(overlaps[old]);
                overlaps[old] += 1;
                if overlaps[old] > 2 {
                    return None;
                }
            }
        }
    }
    Some(cycles)
}

fn build(m: usize, k: usize, d: usize, rw: usize, rng: &mut Rng, out: &mut [i32]) -> Option<u32> {
    let mut rows = vec![Vec::<usize>::with_capacity(rw); m];
    let mut cols = vec![usize::MAX; k * d];
    let mut active: Vec<_> = (0..m).collect();
    let mut seen = vec![0u8; k];
    let mut penalty = vec![0u32; m];
    let mut chosen = Vec::with_capacity(d);
    const BLOCK: u32 = 1024;
    for col in 0..k {
        chosen.clear();
        seen.fill(0);
        penalty.fill(0);
        let left = k - col;
        // Rows with residual capacity equal to the number of columns left are mandatory.
        for _ in 0..d {
            let mut best = None;
            if left <= rw {
                for (pos, &r) in active.iter().enumerate() {
                    if !chosen.contains(&r) && rw - rows[r].len() == left {
                        best = Some((penalty[r], pos));
                        break;
                    }
                }
            }
            if best.is_none() {
                for _ in 0..24 {
                    let pos = rng.pick(active.len());
                    let r = active[pos];
                    let cost = penalty[r];
                    if chosen.contains(&r) || cost >= BLOCK {
                        continue;
                    }
                    if best.is_none_or(|(v, _)| cost < v) {
                        best = Some((cost, pos));
                    }
                    if cost == 0 {
                        break;
                    }
                }
            }
            if best.is_none() {
                best = active
                    .iter()
                    .enumerate()
                    .filter(|&(_, &r)| !chosen.contains(&r))
                    .map(|(pos, &r)| (penalty[r], pos))
                    .min();
            }
            let (_, pos) = best?;
            let r = active[pos];
            chosen.push(r);
            for &old in &rows[r] {
                seen[old] += 1;
                let inc = if seen[old] < 2 {
                    0
                } else {
                    BLOCK + u32::from(seen[old])
                };
                for &other in &cols[old * d..(old + 1) * d] {
                    penalty[other] += inc;
                }
            }
        }
        for (i, &r) in chosen.iter().enumerate() {
            cols[col * d + i] = r;
            rows[r].push(col);
        }
        // Keep the active pool dense. The final few selections use a full scan if needed.
        for &r in &chosen {
            if rows[r].len() == rw {
                let pos = active.iter().position(|&a| a == r).unwrap();
                active.swap_remove(pos);
            }
        }
    }
    let cycles = repair(&mut rows, &mut cols, d, rng)?;
    for (target, mut row) in out.chunks_exact_mut(rw).zip(rows) {
        row.sort_unstable();
        for (slot, col) in target.iter_mut().zip(row) {
            *slot = col as i32;
        }
    }
    Some(cycles)
}

// Safety: the caller supplies a writable m*rw buffer and valid regular degrees.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qaia_low_four(
    m: usize,
    k: usize,
    d: usize,
    rw: usize,
    seed: u64,
    out: *mut i32,
) -> i32 {
    let out = unsafe { std::slice::from_raw_parts_mut(out, m * rw) };
    let mut rng = Rng(seed | 1);
    for _ in 0..128 {
        if let Some(cycles) = build(m, k, d, rw, &mut rng, out) {
            return cycles as i32;
        }
    }
    -1
}
