//! Task 21 v12: node-state DU-TAP-LQA.
//!
//! Per-node state is (u, v, s_bar). A check acts on node i through 2*atanh of
//! the exclusive spin product; its Secant-TAP coefficient is the X^1 coefficient
//! of a prefix/suffix polynomial product. Systematic codes drop the parity nodes
//! (G elimination) and re-encode them at readout.
//!
//! The node update carries four optional terms from the v10 lineage: a
//! check-force gate (kappa_gate / kappa_opp), a row decoupling factor
//! (omega / tau), a static channel reliability gate (theta_q) and a transverse
//! field with a channel gate (eta_tr / rho_ch). All start at zero, i.e. no
//! effect; they only scale per-step, per-row or per-node factors, never add state.
//!
//! Every floating-point operation, including the pure-arithmetic transcendental
//! kernels, is mirrored by src/tap_lqa.py so that its CPU reference reproduces
//! the terminal states bit for bit. Do not enable fast-math or reassociation.

use std::array;
use std::io::{self, BufRead, BufReader, BufWriter, Read, Write};
use std::str::FromStr;
use std::sync::Arc;
use std::thread;

const STEPS: usize = 50;
const STATES: usize = 6;
const WIDTH: usize = 8;
// Offline diagnostic window: a panel may dump the last HISTORY node states of every trajectory.
const HISTORY: usize = 20;
type Lanes = [f32; WIDTH];
const ONE: Lanes = [1.0; WIDTH];
const ZERO: Lanes = [0.0; WIDTH];
const LADDER: [f32; STATES - 1] = [0.45, 0.75, 1.05, 1.45, 2.00];
// (temperature, TAP) bracket of the six lanes.
const LANE_OFFSET: [f32; STATES] = [0.0, -0.10, 0.10, -0.15, 0.15, 0.0];
const SEED: u64 = 0x9E3779B97F4A7C15;
const LN10_OVER_10: f64 = 0.23025850929940458;

struct Config {
    n: usize,
    k: usize,
    band: &'static str,
    high: bool,
    encoded: &'static str,
}

fn choose_config(n: usize, k: usize, mean_rw: f64, snr: f32) -> &'static Config {
    let rate = k as f64 / n as f64;
    let mut ri = 0;
    for i in 1..RATES.len() {
        if (rate - RATES[i]).abs() < (rate - RATES[ri]).abs() {
            ri = i;
        }
    }
    let length = *LENGTHS.iter().min_by_key(|&&size| n.abs_diff(size)).unwrap();
    let (k, band) = match ri {
        0 => (length / 2, if mean_rw <= 6.5 { "rw6" } else if mean_rw <= 7.5 { "rw7" }
              else if mean_rw <= 8.5 { "rw8" } else { "rw9" }),
        1 => (length * 2 / 3, if mean_rw <= 6.0 { "rw5" } else if mean_rw <= 8.0 { "rw7" }
              else { "rw9" }),
        _ => (length * 3 / 4, "rw7"),
    };
    let high = snr.is_finite() && snr > [6.75, 9.75, 11.25][ri];
    CONFIGS.iter().find(|c| (c.n, c.k, c.band, c.high) == (length, k, band, high)).expect("embedded schedule")
}

// Convert every binary16 bit pattern without floating-point arithmetic (including NaN payloads).
fn half_to_f32(word: u16) -> f32 {
    let sign = u32::from(word & 0x8000) << 16;
    let exp = u32::from((word >> 10) & 31);
    let frac = u32::from(word & 1023);
    let bits = match exp {
        0 if frac == 0 => 0,
        0 => {
            let shift = frac.leading_zeros() - 21;
            ((113 - shift) << 23) | (((frac << shift) & 1023) << 13)
        }
        31 => 0x7f80_0000 | (frac << 13),
        _ => ((exp + 112) << 23) | (frac << 13),
    };
    f32::from_bits(sign | bits)
}

// Only the selected bank is decoded: Base64 of little-endian binary16.
fn decode_weights(encoded: &str) -> [f32; WORDS] {
    let mut bytes = [0u8; WORDS * 2];
    let (mut acc, mut bits, mut index) = (0u32, 0, 0);
    for b in encoded.trim_end_matches('=').bytes() {
        let digit = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => panic!("invalid embedded Base64"),
        };
        acc = (acc << 6) | u32::from(digit);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            bytes[index] = (acc >> bits) as u8;
            index += 1;
        }
    }
    assert_eq!(index, bytes.len());
    array::from_fn(|i| half_to_f32(u16::from_le_bytes([bytes[2*i], bytes[2*i+1]])))
}

// ------------------------------------------------------------ exact arithmetic
#[inline(always)]
fn lmul(a: Lanes, b: Lanes) -> Lanes {
    array::from_fn(|l| a[l] * b[l])
}

#[inline(always)]
fn ladd(a: Lanes, b: Lanes) -> Lanes {
    array::from_fn(|l| a[l] + b[l])
}

#[inline(always)]
fn lsub(a: Lanes, b: Lanes) -> Lanes {
    array::from_fn(|l| a[l] - b[l])
}

#[inline(always)]
fn ldiv(a: Lanes, b: Lanes) -> Lanes {
    array::from_fn(|l| a[l] / b[l])
}

#[inline(always)]
fn lscaled(a: f32, b: Lanes) -> Lanes {
    b.map(|v| a * v)
}

// exp(r) - 1 for the Cody-Waite remainder and the exact power 2^n (|x| < 80).
#[inline]
fn exp_parts(x: f32) -> (f32, f32) {
    let n = (x * 1.4426950408889634_f32 + 0.5).floor();
    let r = (x - n * 0.693359375_f32) - n * -2.12194440e-4_f32;
    let mut p = 1.0_f32 / 40320.0;
    p = 1.0 / 5040.0 + r * p;
    p = 1.0 / 720.0 + r * p;
    p = 1.0 / 120.0 + r * p;
    p = 1.0 / 24.0 + r * p;
    p = 1.0 / 6.0 + r * p;
    p = 0.5 + r * p;
    p = 1.0 + r * p;
    (r * p, f32::from_bits(((n as i32 + 127) << 23) as u32))
}

#[inline]
fn expm1k(x: f32) -> f32 {
    let (e, scale) = exp_parts(x);
    e * scale + (scale - 1.0)
}

#[inline]
fn expk(x: f32) -> f32 {
    let (e, scale) = exp_parts(x);
    (e + 1.0) * scale
}

// Natural logarithm of a positive normal float.
#[inline]
fn logk(x: f32) -> f32 {
    let bits = x.to_bits();
    let e = ((bits >> 23) & 255) as i32 - 127;
    let m = f32::from_bits((bits & 0x007F_FFFF) | 0x3F80_0000);
    let big = m > 1.4142135623730951_f32;
    let m = if big { m * 0.5 } else { m };
    let e = (if big { e + 1 } else { e }) as f32;
    let t = (m - 1.0) / (m + 1.0);
    let t2 = t * t;
    let mut p = 1.0_f32 / 9.0;
    p = 1.0 / 7.0 + t2 * p;
    p = 1.0 / 5.0 + t2 * p;
    p = 1.0 / 3.0 + t2 * p;
    p = 1.0 + t2 * p;
    e * 0.693145751953125_f32 + ((2.0 * t) * p + e * 1.428606765330187e-06_f32)
}

// atanh for |a| < 1: odd series below 1/4, 0.5*log((1+a)/(1-a)) above.
#[inline]
fn atanhk(a: f32) -> f32 {
    let a2 = a * a;
    let mut p = 1.0_f32 / 13.0;
    p = 1.0 / 11.0 + a2 * p;
    p = 1.0 / 9.0 + a2 * p;
    p = 1.0 / 7.0 + a2 * p;
    p = 1.0 / 5.0 + a2 * p;
    p = 1.0 / 3.0 + a2 * p;
    p = 1.0 + a2 * p;
    let small = a * p;
    let large = 0.5 * logk((1.0 + a) / (1.0 - a));
    if a.abs() <= 0.25 { small } else { large }
}

#[inline]
fn tanhk(x: f32) -> f32 {
    let e = expm1k(-2.0 * x.abs());
    let s = e / (e + 2.0);
    s.copysign(x)
}

// log(exp(a) + exp(b)).
#[inline]
fn lsek(a: f32, b: f32) -> f32 {
    let m = a.max(b);
    let d = (a.min(b) - m).clamp(-80.0, 0.0);
    m + logk(expm1k(d) + 2.0)
}

#[inline(always)]
fn tanh_l(x: Lanes) -> Lanes {
    array::from_fn(|l| tanhk(x[l]))
}

#[inline(always)]
fn clamp_l(x: Lanes, lo: f32, hi: f32) -> Lanes {
    array::from_fn(|l| x[l].clamp(lo, hi))
}

#[inline]
fn expm1k64(x: f64) -> f64 {
    let n = (x * 1.4426950408889634074_f64 + 0.5).floor();
    let r = (x - n * 6.93147180369123816490e-01_f64) - n * 1.90821492927058770002e-10_f64;
    const COEF: [f64; 16] = [1.0, 1.0 / 2.0, 1.0 / 6.0, 1.0 / 24.0, 1.0 / 120.0, 1.0 / 720.0, 1.0 / 5040.0,
                             1.0 / 40320.0, 1.0 / 362880.0, 1.0 / 3628800.0, 1.0 / 39916800.0, 1.0 / 479001600.0,
                             1.0 / 6227020800.0, 1.0 / 87178291200.0, 1.0 / 1307674368000.0, 1.0 / 20922789888000.0];
    let mut p = COEF[15];
    for c in COEF[..15].iter().rev() {
        p = c + r * p;
    }
    let scale = f64::from_bits(((n as i64 + 1023) << 52) as u64);
    (r * p) * scale + (scale - 1.0)
}

#[inline]
fn logk64(x: f64) -> f64 {
    let bits = x.to_bits();
    let e = ((bits >> 52) & 2047) as i64 - 1023;
    let mut m = f64::from_bits((bits & 0x000F_FFFF_FFFF_FFFF) | 0x3FF0_0000_0000_0000);
    let big = m > 1.4142135623730951_f64;
    if big {
        m = m * 0.5;
    }
    let e = (if big { e + 1 } else { e }) as f64;
    let t = (m - 1.0) / (m + 1.0);
    let t2 = t * t;
    let mut p = 1.0_f64 / 25.0;
    for k in (1..24).rev().step_by(2) {
        p = 1.0 / k as f64 + t2 * p;
    }
    e * 6.93147180369123816490e-01_f64 + ((2.0 * t) * p + e * 1.90821492927058770002e-10_f64)
}

fn bad_input(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

fn parse<T: FromStr>(token: &[u8]) -> io::Result<T> {
    std::str::from_utf8(token)
        .ok()
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| bad_input("invalid input number"))
}

struct Scanner<R> {
    reader: R,
    spill: Vec<u8>,
}

impl<R: BufRead> Scanner<R> {
    fn skip_whitespace(&mut self) -> io::Result<()> {
        loop {
            let buf = self.reader.fill_buf()?;
            if buf.is_empty() {
                return Err(io::ErrorKind::UnexpectedEof.into());
            }
            if let Some(n) = buf.iter().position(|b| !b.is_ascii_whitespace()) {
                self.reader.consume(n);
                return Ok(());
            }
            let n = buf.len();
            self.reader.consume(n);
        }
    }

    fn number<T: FromStr>(&mut self) -> io::Result<T> {
        self.skip_whitespace()?;
        self.spill.clear();
        loop {
            let buf = self.reader.fill_buf()?;
            if buf.is_empty() {
                return parse(&self.spill);
            }
            if let Some(n) = buf.iter().position(u8::is_ascii_whitespace) {
                let value = if self.spill.is_empty() {
                    parse(&buf[..n])
                } else {
                    self.spill.extend_from_slice(&buf[..n]);
                    parse(&self.spill)
                };
                self.reader.consume(n + 1);
                return value;
            }
            let n = buf.len();
            self.spill.extend_from_slice(buf);
            self.reader.consume(n);
        }
    }

    fn bit(&mut self) -> io::Result<bool> {
        self.skip_whitespace()?;
        let bit = self.reader.fill_buf()?[0];
        self.reader.consume(1);
        match bit {
            b'0' => Ok(false),
            b'1' => Ok(true),
            _ => Err(bad_input("expected binary matrix")),
        }
    }
}

#[derive(Clone)]
struct Graph {
    row_ptr: Vec<usize>,
    row_cols: Vec<usize>,
    // Weight of the full parity-check row, used by the row-weight schedule.
    row_w: Vec<usize>,
    col_deg: Vec<usize>,
}

impl Graph {
    fn from_rows(rows: Vec<Vec<usize>>, n: usize) -> Self {
        let mut graph = Self { row_ptr: Vec::with_capacity(rows.len() + 1), row_cols: Vec::new(),
                               row_w: Vec::with_capacity(rows.len()), col_deg: vec![0; n] };
        graph.row_ptr.push(0);
        for row in rows {
            graph.row_cols.extend_from_slice(&row);
            graph.row_ptr.push(graph.row_cols.len());
            graph.row_w.push(row.len());
            for &c in &row {
                graph.col_deg[c] += 1;
            }
        }
        graph
    }

    fn rows(&self) -> impl Iterator<Item = &[usize]> {
        self.row_ptr.windows(2).map(|p| &self.row_cols[p[0]..p[1]])
    }
}

// G elimination: every row owns exactly one degree-1 column (H=[P|I] up to a
// column permutation). The remaining K columns are the information nodes.
struct Code {
    n: usize,
    k: usize,
    graph: Graph,
    col_of_spin: Vec<usize>,
    // Codeword position of the parity column of each row; None on the N-spin path.
    parity: Option<Vec<usize>>,
}

fn eliminate(full: &Graph) -> Code {
    let n = full.col_deg.len();
    let mut parity = Vec::with_capacity(full.row_w.len());
    for row in full.rows() {
        let single: Vec<usize> = row.iter().copied().filter(|&c| full.col_deg[c] == 1).collect();
        if single.len() != 1 {
            return Code { n, k: n, graph: full.clone(), col_of_spin: (0..n).collect(), parity: None };
        }
        parity.push(single[0]);
    }
    let mut is_parity = vec![false; n];
    for &c in &parity {
        is_parity[c] = true;
    }
    let mut spin_of = vec![usize::MAX; n];
    let mut col_of_spin = Vec::with_capacity(n - parity.len());
    for c in 0..n {
        if !is_parity[c] {
            spin_of[c] = col_of_spin.len();
            col_of_spin.push(c);
        }
    }
    let rows: Vec<Vec<usize>> = full.rows().zip(&parity)
        .map(|(row, &p)| row.iter().copied().filter(|&c| c != p).map(|c| spin_of[c]).collect())
        .collect();
    let mut graph = Graph::from_rows(rows, col_of_spin.len());
    // The row-weight schedule uses the full parity-check weight, parity column included.
    graph.row_w = full.row_w.clone();
    Code { n, k: col_of_spin.len(), graph, col_of_spin, parity: Some(parity) }
}

fn snr_mid(n: usize, m: usize) -> f32 {
    if 2 * m == n { 6.75 }
    else if 3 * m == n { 9.75 }
    else if 4 * m == n { 11.25 }
    else { 3.75 + 10.0 * ((n - m) as f32 / n as f32) }
}

fn next_state(x: &mut u64) {
    *x ^= *x << 13;
    *x ^= *x >> 7;
    *x ^= *x << 17;
}

fn shuffle_indices(len: usize, mut state: u64) -> Vec<usize> {
    let mut order: Vec<_> = (0..len).collect();
    for i in (1..len).rev() {
        next_state(&mut state);
        order.swap(i, (state % (i + 1) as u64) as usize);
    }
    order
}

fn stream_state(seed: u64, stream_id: usize) -> u64 {
    let mut x = seed
        ^ (stream_id as u64)
            .wrapping_mul(SEED)
            .wrapping_add(0xBF58476D1CE4E5B9);
    if x == 0 {
        x = 0x94D049BB133111EB;
    }
    next_state(&mut x);
    next_state(&mut x);
    x
}

fn noise(x: &mut u64) -> f32 {
    next_state(x);
    (*x >> 40) as f32 * (1.0 / 8388608.0) - 1.0
}

// ------------------------------------------------------------ conflict-free coloring
enum BlockRow {
    Single { row: usize, own: usize, others: std::ops::Range<usize> },
    Multi { row: usize, mask: u16 },
}

struct Blocks {
    colors: Vec<usize>,
    nodes: Vec<Vec<usize>>,
    // Per block: the rows touching it, in row order; inside a row, slots in column order.
    rows: Vec<Vec<BlockRow>>,
    other_cols: Vec<usize>,
    order: Vec<usize>,
}

impl Blocks {
    fn new(graph: &Graph, k: usize, lane: usize) -> Self {
        let n = graph.col_deg.len();
        let seed = SEED ^ (lane as u64).wrapping_mul(0xD1B54A32D192ED03);
        let mut colors = vec![0; n];
        if k != 0 {
            let mut rows_of = vec![Vec::new(); n];
            for (r, row) in graph.rows().enumerate() {
                for &c in row {
                    rows_of[c].push(r);
                }
            }
            let mut counts = vec![[0usize; 8]; graph.row_w.len()];
            let mut sizes = [0usize; 8];
            for c in if lane == 0 { (0..n).collect() } else { shuffle_indices(n, seed) } {
                let rows = &rows_of[c];
                if rows.len() <= 1 {
                    colors[c] = k;
                    continue;
                }
                let b = (0..k).min_by_key(|&b| {
                    10_000 * rows.iter().map(|&r| counts[r][b]).sum::<usize>() + sizes[b]
                }).unwrap();
                colors[c] = b;
                sizes[b] += 1;
                for &r in rows {
                    counts[r][b] += 1;
                }
            }
        }
        let mut nodes = vec![Vec::new(); k + 1];
        let mut rows: Vec<_> = (0..=k).map(|_| Vec::new()).collect();
        let mut other_cols = Vec::new();
        for (i, &b) in colors.iter().enumerate() {
            nodes[b].push(i);
        }
        for (r, row) in graph.rows().enumerate() {
            let mut masks = [0u16; 9];
            for (pos, &i) in row.iter().enumerate() {
                // Wide user-supplied rows use the per-column colors instead of a u16 shift.
                masks[colors[i]] |= if row.len() > 16 { u16::MAX } else { 1 << pos };
            }
            for (b, &mask) in masks[..=k].iter().enumerate() {
                if mask == 0 {
                    continue;
                }
                // A row with a single active node in this block takes the register path.
                let own = if mask.count_ones() == 1 {
                    Some(row[mask.trailing_zeros() as usize])
                } else if row.len() > 16 {
                    let mut active = row.iter().copied().filter(|&i| colors[i] == b);
                    active.next().filter(|_| active.next().is_none())
                } else { None };
                let entry = if let Some(own) = own {
                    let start = other_cols.len();
                    other_cols.extend(row.iter().copied().filter(|&i| i != own));
                    BlockRow::Single { row: r, own, others: start..other_cols.len() }
                } else {
                    BlockRow::Multi { row: r, mask }
                };
                rows[b].push(entry);
            }
        }
        let mut order = if k == 0 || lane == 0 { (0..k).collect() }
                        else { shuffle_indices(k, seed ^ 0x94D049BB133111EB) };
        order.push(k);
        Self { colors, nodes, rows, other_cols, order }
    }
}

// ------------------------------------------------------------ schedule
struct Step {
    beta: f32,
    eta_nag: f32,
    mu: f32,
    dt: f32,
    c_ch: f32,
    alpha: f32,
    gamma_tap: f32,
    c_pre: f32,
    ema: f32,
    zeta: f32,
    q: f32,
    kappa_gate: f32,
    kappa_opp: f32,
    omega: f32,
    tau: f32,
    eta_tr: f32,
    rho: f32,
    r_chk: f32,
    k_sfc: f32,
    rho_sfc: f32,
    c_rms: f32,
    rho_rms: f32,
    c_ext_qam: f32,
    // lambda0 * exp(eta_rw * (w_m - 7)) and d^(-gamma_deg) for every row and node.
    lam: Vec<f32>,
    dscale: Vec<f32>,
    d_tap: Vec<f32>,
}

struct Schedule {
    steps: Vec<Step>,
    c0: f32,
    sigma_u0: f32,
    sigma_v0: f32,
    kappa0: f32,
    pert_floor: f32,
    k_blocks: usize,
    theta_q: f32,
    // Per-lane CIM-SFC high-pass multiplier: 1+sfc_spread*LANE_OFFSET[lane].
    sscale: Lanes,
    // Per-lane modulations exp(beta_snr*delta)*(1+spread*o), exp(lam_snr*delta), 1-spread*o.
    bscale: Lanes,
    lscale: Lanes,
    tscale: Lanes,
}

fn schedule(raw: &[f32; WORDS], graph: &Graph, delta: Lanes, spread: f32, lane: usize) -> Schedule {
    // Field-major flattening in tap_lqa.STEP_FIELDS + SCALARS order.
    let (step_params, init) = raw.split_at(STEP_WORDS);
    let field = |f: usize, t: usize| step_params[f * STEPS + t];
    let w7: Vec<f32> = graph.row_w.iter().map(|&w| w as f32 - 7.0).collect();
    let log_d: Vec<f32> = graph.col_deg.iter().map(|&d| logk64(d.max(1) as f64) as f32).collect();
    let steps = (0..STEPS)
        .map(|t| Step {
            beta: field(0, t),
            eta_nag: field(1, t),
            mu: field(2, t),
            dt: field(3, t),
            c_ch: field(4, t),
            alpha: field(5, t),
            lam: w7.iter().map(|&w| field(6, t) * expk(field(7, t) * w)).collect(),
            dscale: log_d.iter().map(|&l| expk(-(field(8, t) * l))).collect(),
            gamma_tap: field(9, t),
            c_pre: field(10, t),
            ema: field(11, t),
            zeta: field(12, t),
            q: field(13, t),
            kappa_gate: field(14, t),
            kappa_opp: field(15, t),
            omega: field(16, t),
            tau: field(17, t),
            eta_tr: field(18, t),
            rho: field(19, t),
            r_chk: expk(field(20, t).clamp(-0.8, 1.2)),
            k_sfc: field(22, t),
            rho_sfc: field(23, t),
            c_rms: field(24, t),
            rho_rms: field(25, t),
            c_ext_qam: field(26, t),
            d_tap: log_d.iter().map(|&l| expk(-(field(21, t) * l))).collect(),
        })
        .collect();
    Schedule {
        steps,
        c0: init[0],
        sigma_u0: init[1],
        sigma_v0: init[2],
        kappa0: init[3],
        pert_floor: init[4],
        k_blocks: init[7] as usize,
        theta_q: init[9],
        sscale: [1.0 + init[10] * LANE_OFFSET[lane]; WIDTH],
        bscale: array::from_fn(|l| expk(init[5] * delta[l]) * (1.0 + spread * LANE_OFFSET[lane])),
        lscale: array::from_fn(|l| expk(init[6] * delta[l])),
        tscale: [1.0 - spread * LANE_OFFSET[lane]; WIDTH],
    }
}

struct TrajectoryPlan {
    schedule: Arc<Schedule>,
    blocks: Arc<Blocks>,
}

fn make_plans(graph: &Graph, raw: &[f32; WORDS], low: Option<&[f32; WORDS]>, delta: Lanes, spread: f32,
              mode: u8) -> [TrajectoryPlan; STATES] {
    // Every lane has its own coloring order and (temperature, TAP) bracket;
    // the last `mode` lanes run the paired SNR-band schedule (mode 2 keeps two lanes).
    array::from_fn(|s| {
        let paired = mode > 0 && s + usize::from(mode) >= STATES;
        let bank = if paired { low.expect("paired schedule") } else { raw };
        TrajectoryPlan {
            schedule: Arc::new(schedule(bank, graph, delta, spread, s)),
            blocks: Arc::new(Blocks::new(graph, bank[STEP_WORDS + 7] as usize, s)),
        }
    })
}

// Sum by folding in half: element i meets element i + half at every level, over
// a range zero-padded to a power of two. The same association as
// tap_lqa.tree_sum, so both round identically.
fn tree_sum(n: usize, value: &impl Fn(usize) -> f32) -> f32 {
    let mut v: Vec<f32> = (0..n.max(1).next_power_of_two()).map(|i| if i < n { value(i) } else { 0.0 }).collect();
    while v.len() > 1 {
        let half = v.len() / 2;
        for i in 0..half {
            v[i] = v[i] + v[i + half];
        }
        v.truncate(half);
    }
    v[0]
}

// rho_sec(a) = clip(|2 atanh(a) / a|, 2, 12); 2 + 2a^2/3 below 1e-3.
#[inline(always)]
fn secant(a: f32, at: f32) -> f32 {
    // Both arms are evaluated; the select keeps the lanes vectorizable.
    let series = 2.0 + (2.0 / 3.0) * (a * a);
    let ratio = ((2.0 * at) / a).abs().clamp(2.0, 12.0);
    if a.abs() <= 1e-3 { series } else { ratio }
}

// The complete codeword of one node state: information decisions, parity re-encoded.
fn word_from(code: &Code, lane: usize, u: &[Lanes], word: &mut [bool]) {
    for i in 0..code.k {
        word[code.col_of_spin[i]] = u[i][lane] < 0.0;
    }
    if let Some(parity) = &code.parity {
        for (m, row) in code.graph.rows().enumerate() {
            let mut p = false;
            for &c in row {
                p ^= u[c][lane] < 0.0;
            }
            word[parity[m]] = p;
        }
    }
}

// Per-row temporaries, overwritten by every row: not a cross-step state.
struct Scratch {
    pre: Vec<Lanes>,
    suf: Vec<Lanes>,
    a: Vec<Lanes>,
    f: Vec<Lanes>,
    a2: Vec<Lanes>,
    b: Vec<Lanes>,
    p0: Vec<Lanes>,
    p1: Vec<Lanes>,
    s0: Vec<Lanes>,
    s1: Vec<Lanes>,
}

struct Workspace {
    // Cross-step node state, the only arrays carried between steps.
    u: Vec<Lanes>,
    v: Vec<Lanes>,
    s_bar: Vec<Lanes>,
    e_f: Vec<Lanes>,
    g2: Vec<Lanes>,
    ch_prev: Vec<Lanes>,
    // Within a step: check/TAP spins, per-node force sums, channel and pair terms.
    s: Vec<Lanes>,
    s_tap: Vec<Lanes>,
    agg: Vec<Lanes>,
    gam: Vec<Lanes>,
    eps: Vec<Lanes>,
    eta: Vec<Lanes>,
    // Static channel reliability gate of the check force, fixed over the trajectory.
    reliab: Vec<Lanes>,
    h: Vec<Lanes>,
    lt: Vec<Lanes>,
    llr: Vec<Lanes>,
    ell: [Vec<Lanes>; 4],
    rms: Lanes,
    row_e: Vec<Lanes>,
    s_ch: Vec<Lanes>,
    asch: Vec<Lanes>,
    den_row: Vec<Lanes>,
    lam: Vec<Lanes>,
    num: Vec<Lanes>,
    scratch: Scratch,
    terminal: [Vec<Lanes>; STATES],
    // Optional offline dump of the last HISTORY node states; empty in the submission.
    trace: Vec<Lanes>,
    trace_on: bool,
}

impl Workspace {
    fn new(code: &Code) -> Self {
        let (k, n, m) = (code.k, code.n, code.graph.row_w.len());
        let width = code.graph.row_w.iter().copied().max().unwrap_or(0) + 2;
        let rows = vec![ZERO; m];
        Self {
            u: vec![ZERO; k],
            v: vec![ZERO; k],
            s_bar: vec![ZERO; k],
            e_f: vec![ZERO; k],
            g2: vec![ZERO; k],
            ch_prev: vec![ZERO; k],
            s: vec![ONE; k],
            s_tap: vec![ONE; k],
            agg: vec![ZERO; k],
            gam: vec![ZERO; k],
            eps: vec![ZERO; k],
            eta: vec![ZERO; k],
            reliab: vec![ONE; k],
            h: vec![ZERO; n],
            lt: vec![ZERO; n],
            llr: vec![ZERO; n],
            ell: array::from_fn(|_| vec![ZERO; n / 2]),
            rms: ZERO,
            row_e: rows.clone(),
            s_ch: vec![ONE; m],
            asch: rows.clone(),
            den_row: rows.clone(),
            lam: rows.clone(),
            num: rows,
            scratch: Scratch {
                pre: vec![ZERO; width], suf: vec![ZERO; width], a: vec![ZERO; width], f: vec![ZERO; width],
                a2: vec![ZERO; width], b: vec![ZERO; width], p0: vec![ZERO; width], p1: vec![ZERO; width],
                s0: vec![ZERO; width], s1: vec![ZERO; width],
            },
            terminal: array::from_fn(|_| vec![ZERO; k]),
            trace: Vec::new(),
            trace_on: false,
        }
    }

    // Channel constants of one 8-frame tile: raw LLR, rms_L and the four pair terms.
    // Returns whether the pair terms are usable for every lane of the tile.
    fn prepare(&mut self, code: &Code, llr: &[f32], qam: bool, snr: f32) -> bool {
        let n = code.n;
        self.llr.fill(ZERO);
        self.ell.iter_mut().for_each(|e| e.fill(ZERO));
        for (lane, word) in llr.chunks_exact(n).enumerate() {
            self.rms[lane] = (tree_sum(n, &|i| word[i] * word[i]) / n as f32 + 1e-6).sqrt();
            for (r, &v) in self.llr.iter_mut().zip(word) {
                r[lane] = v;
            }
        }
        if !qam {
            return false;
        }
        let var = 0.5 * (expm1k64(-LN10_OVER_10 * f64::from(snr)) + 1.0);
        if !(var > 0.0 && var.is_finite()) {
            return false;
        }
        let mut finite = true;
        for (lane, word) in llr.chunks_exact(n).enumerate() {
            for (j, pair) in word.chunks_exact(2).enumerate() {
                let (l0, l1) = (f64::from(pair[0]), f64::from(pair[1]));
                let y = (l1 + 0.4 / var).clamp(-30.0, 30.0);
                let z = 0.5 * (expm1k64(y) + 4.0).max(4.0).sqrt();
                let u = (if l0 >= 0.0 { 1.0 } else { -1.0 }) * logk64(z + (z * z - 1.0).sqrt());
                let b = -0.2 / var;
                let values = [3.0 * u + b, u - b, -3.0 * u + b, -u - b];
                for (e, value) in self.ell.iter_mut().zip(values) {
                    e[j][lane] = value as f32;
                    finite &= e[j][lane].is_finite();
                }
            }
        }
        finite
    }

    #[inline(always)]
    fn trajectory(&mut self, code: &Code, plan: &TrajectoryPlan, first: usize, s: usize, lanes: usize, has_ell: bool) {
        let (schedule, blocks) = (&plan.schedule, &plan.blocks);
        let k = code.k;
        let mut state: [u64; WIDTH] = array::from_fn(|l| stream_state(SEED, (first + l) * (STATES - 1) + s.saturating_sub(1)));
        let ladder = if s != 0 { LADDER[s - 1] } else { 1.0 };
        self.s_bar.fill(ZERO);
        self.e_f.fill(ZERO);
        self.g2.fill(ZERO);
        // Slot 0: u = c0*L, v = 0. Slots 1..5 add the ladder-scaled low-confidence perturbation.
        if s == 0 {
            self.eps.fill(ZERO);
            self.eta.fill(ZERO);
        } else {
            // Position noise for every node first, then momentum noise.
            for e in &mut self.eps {
                *e = array::from_fn(|l| if l < lanes { noise(&mut state[l]) } else { 0.0 });
            }
            for y in &mut self.eta {
                *y = array::from_fn(|l| if l < lanes { noise(&mut state[l]) } else { 0.0 });
            }
        }
        for i in 0..k {
            let r = self.llr[code.col_of_spin[i]];
            let rms = self.rms;
            let x0 = lscaled(schedule.c0, r);
            self.ch_prev[i] = lscaled(schedule.steps[0].c_ch, r);
            self.reliab[i] = array::from_fn(|l| 1.0 - schedule.theta_q * tanhk(schedule.kappa0 * r[l].abs()));
            if s == 0 {
                self.u[i] = x0;
                self.v[i] = ZERO;
                continue;
            }
            let conf: Lanes = array::from_fn(|l| tanhk(schedule.kappa0 * r[l].abs()));
            let low = lscaled(1.0 - schedule.pert_floor, lsub(ONE, lmul(conf, conf)));
            let low: Lanes = array::from_fn(|l| schedule.pert_floor + low[l]);
            self.u[i] = ladd(x0, lmul(lmul(lscaled(schedule.sigma_u0, rms), low), lscaled(ladder, self.eps[i])));
            self.v[i] = lmul(lscaled(schedule.sigma_v0, rms), lscaled(ladder, self.eta[i]));
        }

        for (t, step) in schedule.steps.iter().enumerate() {
            let beta = lscaled(step.beta, schedule.bscale);
            let beta_chk = lscaled(step.r_chk, beta);
            let eta_nag = step.eta_nag;
            let ksfc = lscaled(step.k_sfc, schedule.sscale);
            for i in 0..k {
                let x = ladd(self.u[i], lscaled(eta_nag, self.v[i]));
                self.s_tap[i] = tanh_l(clamp_l(lmul(beta, x), -12.0, 12.0));
                self.s[i] = tanh_l(clamp_l(lmul(beta_chk, x), -12.0, 12.0));
            }
            for (m, row) in code.graph.rows().enumerate() {
                let mut e = ONE;
                for &c in row {
                    e = lmul(e, self.s[c]);
                }
                self.row_e[m] = e;
                if let Some(parity) = &code.parity {
                    { let a = clamp_l(lscaled(step.alpha, e), -0.999, 0.999); self.h[parity[m]] = clamp_l(array::from_fn(|l| atanhk(a[l])), -9.0, 9.0); }
                }
            }
            for i in 0..k {
                let c = code.col_of_spin[i];
                self.h[c] = lscaled(step.c_ext_qam, clamp_l(lsub(self.u[i], self.ch_prev[i]), -18.0, 18.0));
            }
            for j in 0..code.n / 2 {
                let (c0, c1) = (2 * j, 2 * j + 1);
                // With q_t = 0 the mixed LLR is exactly the raw LLR.
                if !has_ell || step.q == 0.0 {
                    self.lt[c0] = self.llr[c0];
                    self.lt[c1] = self.llr[c1];
                    continue;
                }
                let (h0, h1) = (self.h[c0], self.h[c1]);
                let (e0, e1, e2, e3) = (self.ell[0][j], self.ell[1][j], self.ell[2][j], self.ell[3][j]);
                let lq0: Lanes = array::from_fn(|l| lsek(e0[l] + h1[l], e1[l] - h1[l]) - lsek(e2[l] + h1[l], e3[l] - h1[l]));
                let lq1: Lanes = array::from_fn(|l| lsek(e0[l] + h0[l], e2[l] - h0[l]) - lsek(e1[l] + h0[l], e3[l] - h0[l]));
                self.lt[c0] = ladd(lscaled(1.0 - step.q, self.llr[c0]), lscaled(step.q, lq0));
                self.lt[c1] = ladd(lscaled(1.0 - step.q, self.llr[c1]), lscaled(step.q, lq1));
            }
            for m in 0..code.graph.row_w.len() {
                let sch = match &code.parity {
                    Some(parity) => tanh_l(clamp_l(lscaled(0.5, self.lt[parity[m]]), -12.0, 12.0)),
                    None => ONE,
                };
                self.s_ch[m] = sch;
                self.asch[m] = lscaled(step.alpha, sch);
                let row_p = lmul(sch, self.row_e[m]);
                self.den_row[m] = lsub(ONE, lscaled(step.zeta, row_p)).map(|v| v.max(0.10));
                let lam = lscaled(step.lam[m], schedule.lscale);
                self.num[m] = lmul(lmul(lam, lam), lmul(self.asch[m], self.asch[m]));
                // Check forces use lam decoupled by the full row product; the TAP coefficient keeps lam.
                let factor = ldiv(lsub(ONE, lscaled(step.omega, row_p)), ladd(ONE, lscaled(step.tau, row_p)));
                self.lam[m] = lmul(lam, factor);
            }
            let gtap = lscaled(step.gamma_tap, schedule.tscale);
            for &b in &blocks.order {
                let (nodes, rows) = (&blocks.nodes[b], &blocks.rows[b]);
                for &i in nodes {
                    self.agg[i] = ZERO;
                    self.gam[i] = ZERO;
                }
                for entry in rows {
                    let row = match *entry {
                        BlockRow::Single { row, .. } => row,
                        BlockRow::Multi { row, .. } => row,
                    };
                    let (asch, lam, num, den) = (self.asch[row], self.lam[row], self.num[row], self.den_row[row]);
                    match *entry {
                        BlockRow::Single { row: _, own, ref others } => {
                            self.single(own, &blocks.other_cols[others.clone()], asch, lam, num, den)
                        }
                        BlockRow::Multi { mask, .. } => {
                            let cols = &code.graph.row_cols[code.graph.row_ptr[row]..code.graph.row_ptr[row + 1]];
                            self.multi(cols, mask, b, &blocks.colors, asch, lam, num, den)
                        }
                    }
                }
                let refresh = schedule.k_blocks > 0;
                for &i in nodes {
                    let agg = self.agg[i];
                    let gam = self.gam[i];
                    let top = lsub(lscaled(step.dscale[i], agg),
                                   lmul(lmul(lscaled(step.d_tap[i], gtap), gam), self.s_bar[i]));
                    let check_eff = ldiv(top, ladd(ONE, lscaled(step.c_pre, gam)).map(|v| v.max(1e-6).sqrt()));
                    // CIM-SFC high-pass feedback; e_f is carried to the next step.
                    let c_sfc = ladd(check_eff, lmul(ksfc, lsub(check_eff, self.e_f[i])));
                    self.e_f[i] = ladd(lscaled(step.rho_sfc, self.e_f[i]), lscaled(1.0 - step.rho_sfc, check_eff));
                    // Gate the check force when it reinforces a saturated spin; gate the channel by saturation.
                    let s2 = lmul(self.s_tap[i], self.s_tap[i]);
                    let kappa = array::from_fn(|l| if self.s_tap[i][l] * c_sfc[l] >= 0.0 { step.kappa_gate } else { step.kappa_opp });
                    let gated = lmul(lmul(lsub(ONE, lmul(kappa, s2)), self.reliab[i]), c_sfc);
                    let channel = lmul(lscaled(step.c_ch, lsub(ONE, lscaled(step.rho, s2))), self.lt[code.col_of_spin[i]]);
                    let transverse: Lanes = array::from_fn(|l| step.eta_tr * (self.s_tap[i][l] * (1.0 - 0.99 * s2[l]).sqrt()));
                    let drive = ladd(ladd(channel, transverse), gated);
                    let force = lsub(drive, self.u[i]);
                    // LQA-RMSProp second-moment preconditioning; g2 is carried to the next step.
                    self.g2[i] = ladd(lscaled(step.rho_rms, self.g2[i]), lmul(lscaled(1.0 - step.rho_rms, force), force));
                    let denom = ladd(ONE, lscaled(step.c_rms, self.g2[i])).map(|v| v.max(1e-6).sqrt());
                    self.ch_prev[i] = channel;
                    let v = ladd(lscaled(step.mu, self.v[i]), lscaled(step.dt, ldiv(force, denom)));
                    self.u[i] = ladd(self.u[i], v);
                    self.v[i] = v;
                    self.s_bar[i] = ladd(lscaled(step.ema, self.s_bar[i]), lscaled(1.0 - step.ema, self.s_tap[i]));
                }
                // A block observes its partners' pre-block spins, including same-block pairs.
                if refresh {
                    for &i in nodes {
                        let x = ladd(self.u[i], lscaled(eta_nag, self.v[i]));
                        self.s[i] = tanh_l(clamp_l(lmul(beta_chk, x), -12.0, 12.0));
                        self.s_tap[i] = tanh_l(clamp_l(lmul(beta, x), -12.0, 12.0));
                    }
                }
            }
            // Offline diagnostic trace of the last HISTORY steps: no node state changes here.
            if self.trace_on && t + HISTORY >= STEPS {
                for i in 0..k {
                    self.trace[(t + HISTORY - STEPS) * k + i] = self.u[i];
                }
            }
        }
        self.terminal[s].clone_from(&self.u);
    }

    // A row with one active node in its block: sequential exclusive product over
    // the other columns and Q_own accumulated in column order, all in registers.
    #[inline(always)]
    fn single(&mut self, own: usize, others: &[usize], asch: Lanes, lam: Lanes, num: Lanes, den: Lanes) {
        let n = others.len();
        let mut q = ZERO;
        let excl = if n == 0 {
            ONE
        } else {
            let scratch = &mut self.scratch;
            let mut acc = ONE;
            for j in 0..n {
                scratch.pre[j] = acc;
                acc = lmul(acc, self.s[others[j]]);
            }
            let mut acc = ONE;
            for j in (0..n).rev() {
                scratch.suf[j] = acc;
                acc = lmul(acc, self.s[others[j]]);
            }
            // a_{m,j} = alpha*s_ch*E_{m\j} keeps the own spin: E_{m\j} = s_own * prod_{l != own, j} s_l.
            let asch_own = lmul(asch, self.s[own]);
            for j in 0..n {
                let o = self.s[others[j]];
                let e = lmul(scratch.pre[j], scratch.suf[j]);
                let a = clamp_l(lmul(asch_own, e), -0.9999, 0.9999);
                let at: Lanes = array::from_fn(|l| atanhk(a[l]));
                let rho: Lanes = array::from_fn(|l| secant(a[l], at[l]));
                let b = lmul(lsub(ONE, lmul(o, o)), rho);
                q = ladd(q, lmul(b, lmul(e, e)));
            }
            lmul(scratch.pre[n - 1], self.s[others[n - 1]])
        };
        let a = clamp_l(lmul(asch, excl), -0.9999, 0.9999);
        let at: Lanes = array::from_fn(|l| atanhk(a[l]));
        let f = lmul(lam, lscaled(2.0, at));
        let g = lmul(ldiv(num, lmul(lsub(ONE, lmul(a, a)).map(|v| v.max(0.05)), den)), q);
        self.agg[own] = ladd(self.agg[own], f);
        self.gam[own] = ladd(self.gam[own], g);
    }

    // A row with several active nodes: exclusive products from left-to-right
    // prefixes and right-to-left suffixes; the X^1 coefficient of
    // prod_{l != k}(a_l + b_l X) from forward recurrences over the row and its reverse.
    #[inline(always)]
    fn multi(&mut self, cols: &[usize], mask: u16, block: usize, colors: &[usize], asch: Lanes, lam: Lanes, num: Lanes, den: Lanes) {
        let d = cols.len();
        let scratch = &mut self.scratch;
        // The forward and backward product chains are independent; interleave them.
        let (mut acc, mut rev) = (ONE, ONE);
        for k in 0..d {
            scratch.pre[k] = acc;
            scratch.suf[d - 1 - k] = rev;
            acc = lmul(acc, self.s[cols[k]]);
            rev = lmul(rev, self.s[cols[d - 1 - k]]);
        }
        for k in 0..d {
            let sp = self.s[cols[k]];
            let a = clamp_l(lmul(asch, lmul(scratch.pre[k], scratch.suf[k])), -0.9999, 0.9999);
            let at: Lanes = array::from_fn(|l| atanhk(a[l]));
            scratch.a[k] = a;
            scratch.f[k] = lmul(lam, lscaled(2.0, at));
            let a2 = lmul(sp, sp);
            scratch.a2[k] = a2;
            let rho: Lanes = array::from_fn(|l| secant(a[l], at[l]));
            scratch.b[k] = lmul(lsub(ONE, a2), rho);
        }
        // p0[k], p1[k]: constant and X^1 coefficients of prod_{l < k}(a_l + b_l X);
        // s0[k], s1[k]: the same for prod_{l >= k}(a_l + b_l X), so s0[k + 1] is the
        // exclusive suffix of k and index d is the empty product. Both chains run together.
        let (mut q0, mut q1, mut r0, mut r1) = (ONE, ZERO, ONE, ZERO);
        scratch.s0[d] = ONE;
        scratch.s1[d] = ZERO;
        for k in 0..d {
            scratch.p0[k] = q0;
            scratch.p1[k] = q1;
            let i = d - 1 - k;
            let n0 = lmul(q0, scratch.a2[k]);
            let n1 = ladd(lmul(q1, scratch.a2[k]), lmul(q0, scratch.b[k]));
            let m0 = lmul(r0, scratch.a2[i]);
            let m1 = ladd(lmul(r1, scratch.a2[i]), lmul(r0, scratch.b[i]));
            scratch.s0[i] = m0;
            scratch.s1[i] = m1;
            q0 = n0;
            q1 = n1;
            r0 = m0;
            r1 = m1;
        }
        for (k, &node) in cols.iter().enumerate() {
            let active = if d <= 16 { (mask >> k) & 1 != 0 } else { colors[node] == block };
            if !active {
                continue;
            }
            let a = scratch.a[k];
            let q = ladd(lmul(scratch.p1[k], scratch.s0[k + 1]), lmul(scratch.p0[k], scratch.s1[k + 1]));
            let g = lmul(ldiv(num, lmul(lsub(ONE, lmul(a, a)).map(|v| v.max(0.05)), den)), q);
            self.agg[node] = ladd(self.agg[node], scratch.f[k]);
            self.gam[node] = ladd(self.gam[node], g);
        }
    }

    // ------------------------------------------------------------ readout
    fn word_of(&self, code: &Code, lane: usize, s: usize, word: &mut [bool]) {
        word_from(code, lane, &self.terminal[s], word);
    }

    // Sum of the exact pair log-likelihoods (raw channel sum without 16-QAM terms).
    fn metric(&self, lane: usize, word: &[bool], has_ell: bool) -> f32 {
        let n = word.len();
        if has_ell {
            tree_sum(n / 2, &|j| self.ell[2 * usize::from(word[2 * j]) + usize::from(word[2 * j + 1])][j][lane])
        } else {
            tree_sum(n, &|i| self.llr[i][lane] * if word[i] { -1.0 } else { 1.0 })
        }
    }

    fn unsat(&self, code: &Code, word: &[bool]) -> u32 {
        code.graph.rows()
            .map(|row| row.iter().fold(false, |p, &c| p ^ word[code.col_of_spin[c]]) as u32)
            .sum()
    }

    // One whole trajectory per frame: systematic codes take the largest pair
    // log-likelihood (U=0); the N-spin path minimizes 200*U - metric. Lowest lane on ties.
    fn winner(&self, code: &Code, lane: usize, has_ell: bool, word: &mut [bool]) -> usize {
        let mut best = 0;
        let mut best_energy = f32::INFINITY;
        for s in 0..STATES {
            self.word_of(code, lane, s, word);
            let metric = self.metric(lane, word, has_ell);
            let energy = if code.parity.is_some() { -metric } else { 200.0 * self.unsat(code, word) as f32 - metric };
            if energy.is_nan() {
                return s;
            }
            if energy < best_energy {
                best = s;
                best_energy = energy;
            }
        }
        best
    }

    // The hot path is instantiated once more under AVX2 so the eight lanes vectorize.
    // SAFETY: the caller checks AVX2 support (which includes OS support for YMM registers).
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn trajectory_avx(&mut self, code: &Code, plan: &TrajectoryPlan, first: usize, s: usize, lanes: usize, has_ell: bool) {
        self.trajectory(code, plan, first, s, lanes, has_ell);
    }

    fn run(&mut self, code: &Code, plan: &TrajectoryPlan, first: usize, s: usize, lanes: usize, has_ell: bool) {
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: runtime detection includes OS support for YMM registers.
            unsafe { self.trajectory_avx(code, plan, first, s, lanes, has_ell) };
            return;
        }
        self.trajectory(code, plan, first, s, lanes, has_ell);
    }

    fn run_chunk(&mut self, code: &Code, plans: &[TrajectoryPlan; STATES], first: usize, llr: &[f32], qam: bool, snr: f32) -> bool {
        let lanes = llr.len() / code.n;
        let has_ell = self.prepare(code, llr, qam, snr);
        for (s, plan) in plans.iter().enumerate() {
            self.run(code, plan, first, s, lanes, has_ell);
        }
        has_ell
    }
}

fn read_graph<R: BufRead>(scan: &mut Scanner<R>, n: usize, m: usize) -> io::Result<Graph> {
    let mut rows = Vec::with_capacity(m);
    for _ in 0..m {
        let mut row = Vec::new();
        for i in 0..n {
            if scan.bit()? {
                row.push(i);
            }
        }
        rows.push(row);
    }
    Ok(Graph::from_rows(rows, n))
}

#[inline(always)]
fn run_worker(code: &Code, plans: &[TrajectoryPlan; STATES], first: usize, input: &[f32],
              output: &mut [u8], qam: bool, snr: f32) {
    let n = code.n;
    let mut work = Workspace::new(code);
    let mut word = vec![false; n];
    for (tile, (llr, out)) in input.chunks(n * WIDTH).zip(output.chunks_mut(n * WIDTH)).enumerate() {
        let has_ell = work.run_chunk(code, plans, first + tile * WIDTH, llr, qam, snr);
        for (lane, frame) in out.chunks_exact_mut(n).enumerate() {
            let best = work.winner(code, lane, has_ell, &mut word);
            work.word_of(code, lane, best, &mut word);
            for (bit, &b) in frame.iter_mut().zip(&word) {
                *bit = b as u8;
            }
        }
    }
}

fn main() -> io::Result<()> {
    let stdin = io::stdin();
    let mut reader = BufReader::with_capacity(1 << 16, stdin.lock());
    // Parse the header as one line so a missing optional SNR cannot consume
    // the first bit of H. The bulk token scanner still handles the body.
    let mut header = String::new();
    reader.read_line(&mut header)?;
    let mut fields = header.split_ascii_whitespace();
    let mut required = || fields.next().ok_or_else(|| bad_input("missing N, K or B"));
    let n: usize = parse(required()?.as_bytes())?;
    let k: usize = parse(required()?.as_bytes())?;
    let b: usize = parse(required()?.as_bytes())?;
    let snr: f32 = fields.next().map(|s| parse(s.as_bytes())).transpose()?.unwrap_or(f32::NAN);
    let mut scan = Scanner { reader, spill: Vec::new() };
    if n == 0 || k > n {
        return Err(bad_input("expected 0 <= K <= N and N > 0"));
    }
    let full = read_graph(&mut scan, n, n - k)?;
    let size = b
        .checked_mul(n)
        .ok_or_else(|| bad_input("batch size overflow"))?;
    let mut llr = Vec::with_capacity(size);
    for _ in 0..size {
        llr.push(scan.number::<f32>()?);
    }
    // Always read the entire tail (usually dense G), including buffered bytes.
    // Otherwise a writer feeding a pipe can get BrokenPipe before its write finishes.
    let mut tail = [0u8; 1 << 16];
    while scan.reader.read(&mut tail)? > 0 {}
    if b == 0 {
        return Ok(());
    }
    let m = full.row_w.len();
    let mean_rw = if m == 0 { 0.0 } else { full.row_cols.len() as f64 / m as f64 };
    let cfg = choose_config(n, k, mean_rw, snr);
    let raw = decode_weights(cfg.encoded);
    let mode = if raw[STEP_WORDS + 8] != 0.0 && !snr.is_finite() { 0 } else { raw[STEP_WORDS + 8] as u8 };
    let low = (mode != 0).then(|| decode_weights(CONFIGS.iter()
        .find(|c| (c.n, c.k, c.band, c.high) == (cfg.n, cfg.k, cfg.band, !cfg.high)).expect("paired config").encoded));
    let code = eliminate(&full);
    let delta = if snr.is_finite() { [((snr - snr_mid(n, n - k)) * 0.5).clamp(-2.0, 2.0); WIDTH] } else { [0.0; WIDTH] };
    let qam = n % 2 == 0 && snr.is_finite();
    let plans = make_plans(&code.graph, &raw, low.as_ref(), delta, 1.0, mode);
    let mut decoded = vec![0u8; size];
    let workers = thread::available_parallelism().map_or(1, usize::from).min(16);
    // Tile-aligned work boundaries: all workers except the last get full 8-word SIMD tiles.
    let words_per_chunk = b.div_ceil(WIDTH).div_ceil(workers) * WIDTH;
    let chunk_size = words_per_chunk * n;
    let (code, plans) = (&code, &plans);
    thread::scope(|scope| {
        for (chunk, (input, output)) in llr.chunks(chunk_size).zip(decoded.chunks_mut(chunk_size)).enumerate() {
            scope.spawn(move || run_worker(code, plans, chunk * words_per_chunk, input, output, qam, snr));
        }
    });

    let stdout = io::stdout();
    let mut writer = BufWriter::with_capacity(1 << 16, stdout.lock());
    let mut line = vec![b' '; 2 * n];
    line[2 * n - 1] = b'\n';
    for word in decoded.chunks_exact(n) {
        for (c, &bit) in line.iter_mut().step_by(2).zip(word) {
            *c = b'0' + bit;
        }
        writer.write_all(&line)?;
    }
    writer.flush()
}

// Offline synthetic-panel bridge to the submission kernel; used by cdylib builds only.
// Caller-owned terminal dump; each thread writes a disjoint frame range.
#[derive(Clone, Copy)]
struct Dump(*mut f32);
#[derive(Clone, Copy)]
struct Wins(*mut u8);
unsafe impl Send for Dump {}
unsafe impl Send for Wins {}
impl Dump {
    fn ptr(self) -> *mut f32 {
        self.0
    }
}
impl Wins {
    fn ptr(self) -> *mut u8 {
        self.0
    }
}

// out[0]: errors of the selected word, out[1..=6]: errors of each trajectory alone;
// `winners` (optional) receives the selected trajectory index of every frame.
// `packed` holds n-k rows and `truth` b*k bits. A non-systematic H runs the N-spin path on
// all n columns, so the terminal dump then holds b*STATES*n floats while errors and
// `winners` still count the k truth columns.
// `trace` (optional, single thread) receives the last HISTORY node states of every frame and
// trajectory: b*STATES*HISTORY*k floats, oldest step first.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tap_panel(
    n: usize,
    k: usize,
    b: usize,
    stride: usize,
    snr: f32,
    mode: u8,
    spread: f32,
    packed: *const i64,
    llr: *const f32,
    truth: *const u8,
    high: *const f32,
    low: *const f32,
    out: *mut u32,
    terminal: *mut f32,
    winners: *mut u8,
    trace: *mut f32,
) {
    use std::slice::{from_raw_parts, from_raw_parts_mut};
    // SAFETY: the offline caller supplies contiguous typed buffers of these sizes.
    let (packed, llr, truth, out) = unsafe {
        (from_raw_parts(packed, (n - k) * stride), from_raw_parts(llr, b * n),
         from_raw_parts(truth, b * k), from_raw_parts_mut(out, STATES + 1))
    };
    let raw: [f32; WORDS] = array::from_fn(|i| unsafe { *high.add(i) });
    let low: Option<[f32; WORDS]> = if low.is_null() {
        None
    } else {
        Some(array::from_fn(|i| unsafe { *low.add(i) }))
    };
    let rows: Vec<Vec<usize>> = packed.chunks_exact(stride)
        .map(|row| row.iter().take_while(|&&c| c < n as i64).map(|&c| c as usize).collect())
        .collect();
    let code = eliminate(&Graph::from_rows(rows, n));
    let delta = if snr.is_finite() { [((snr - snr_mid(n, n - k)) * 0.5).clamp(-2.0, 2.0); WIDTH] } else { [0.0; WIDTH] };
    let plans = make_plans(&code.graph, &raw, low.as_ref(), delta, spread, mode);
    let qam = n % 2 == 0 && snr.is_finite();
    let dump = !terminal.is_null() || !trace.is_null();
    let mut terminal = if terminal.is_null() { None } else { Some(unsafe { from_raw_parts_mut(terminal, b * STATES * code.k) }) };
    let (code, plans) = (&code, &plans);
    // Frame-aligned work boundaries; a dump runs on one thread.
    let workers = if dump { 1 } else { thread::available_parallelism().map_or(1, usize::from).min(16) };
    let words_per_chunk = b.div_ceil(WIDTH).div_ceil(workers) * WIDTH;
    let terms = Dump(terminal.as_mut().map_or(std::ptr::null_mut(), |t| t.as_mut_ptr()));
    let wins = Wins(winners);
    let traces = Dump(trace);
    let totals = thread::scope(|scope| {
        let jobs: Vec<_> = llr.chunks(n * words_per_chunk).zip(truth.chunks(k * words_per_chunk)).enumerate()
            .map(|(c, (input, target))| {
                scope.spawn(move || {
                    let terms = terms.ptr();
                    let winners = wins.ptr();
                    let traces = traces.ptr();
                    let mut work = Workspace::new(code);
                    work.trace_on = !traces.is_null();
                    if work.trace_on {
                        work.trace.resize(HISTORY * code.k, ZERO);
                    }
                    let mut errors = [0u32; STATES + 1];
                    let mut word = vec![false; n];
                    for (tile, (r, info)) in input.chunks(n * WIDTH).zip(target.chunks(k * WIDTH)).enumerate() {
                        let first = c * words_per_chunk + tile * WIDTH;
                        let lanes = r.len() / n;
                        let has_ell = work.prepare(code, r, qam, snr);
                        for (s, plan) in plans.iter().enumerate() {
                            work.run(code, plan, first, s, lanes, has_ell);
                            // SAFETY: the caller owns the trace buffer and this is the only thread.
                            if !traces.is_null() {
                                unsafe {
                                    for l in 0..lanes {
                                        for h in 0..HISTORY {
                                            for i in 0..code.k {
                                                *traces.add(((first + l) * STATES + s) * HISTORY * code.k + h * code.k + i) =
                                                    work.trace[h * code.k + i][l];
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        for (l, frame) in info.chunks_exact(k).enumerate() {
                            for s in 0..STATES {
                                let mut e = 0;
                                for (i, &bit) in frame.iter().enumerate() {
                                    e += u32::from((work.terminal[s][i][l] < 0.0) != (bit != 0));
                                }
                                errors[1 + s] += e;
                            }
                            let best = work.winner(code, l, has_ell, &mut word);
                            work.word_of(code, l, best, &mut word);
                            // SAFETY: the caller owns b bytes and threads write disjoint frames.
                            if !winners.is_null() {
                                unsafe { *winners.add(c * words_per_chunk + tile * WIDTH + l) = best as u8 };
                            }
                            let mut e = 0;
                            for (i, &bit) in frame.iter().enumerate() {
                                e += u32::from(word[i] != (bit != 0));
                            }
                            errors[0] += e;
                            // SAFETY: the caller owns the terminal dump and this is the only thread.
                            if !terms.is_null() {
                                unsafe {
                                    let base = (c * words_per_chunk + tile * WIDTH + l) * STATES * code.k;
                                    for s in 0..STATES {
                                        for i in 0..code.k {
                                            *terms.add(base + s * code.k + i) = work.terminal[s][i][l];
                                        }
                                    }
                                }
                            }
                        }
                    }
                    errors
                })
            })
            .collect();
        jobs.into_iter().fold([0u32; STATES + 1], |acc, job| {
            let errors = job.join().unwrap();
            array::from_fn(|i| acc[i] + errors[i])
        })
    });
    drop(terminal);
    out.copy_from_slice(&totals);
}
