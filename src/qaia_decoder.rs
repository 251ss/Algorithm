use std::array;
use std::io::{self, BufRead, BufReader, BufWriter, Read, Write};
use std::str::FromStr;
use std::sync::Arc;
use std::thread;

const STEPS: usize = 50;
const STATES: usize = 6;
const WIDTH: usize = 8;
type Lanes = [f32; 8];
const LADDER: [f32; STATES - 1] = [0.45, 0.75, 1.05, 1.45, 2.00];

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

fn bad_input(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

struct Scanner<R> {
    reader: R,
    spill: Vec<u8>,
}

fn parse<T: FromStr>(token: &[u8]) -> io::Result<T> {
    std::str::from_utf8(token)
        .ok()
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| bad_input("invalid input number"))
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

struct Graph {
    row_ptr: Vec<usize>,
    row_cols: Vec<usize>,
    row_w: Vec<usize>,
    col_deg: Vec<usize>,
}

impl Graph {
    fn read<R: BufRead>(scan: &mut Scanner<R>, n: usize, m: usize) -> io::Result<Self> {
        let mut graph = Self {
            row_ptr: Vec::with_capacity(m + 1),
            row_cols: Vec::new(),
            row_w: Vec::with_capacity(m),
            col_deg: vec![0; n],
        };
        graph.row_ptr.push(0);
        for _ in 0..m {
            let start = graph.row_cols.len();
            for (i, degree) in graph.col_deg.iter_mut().enumerate() {
                if scan.bit()? {
                    graph.row_cols.push(i);
                    *degree += 1;
                }
            }
            let end = graph.row_cols.len();
            graph.row_ptr.push(end);
            graph.row_w.push(end - start);
        }
        Ok(graph)
    }

    fn rows(&self) -> impl Iterator<Item = &[usize]> {
        self.row_ptr.windows(2).map(|p| &self.row_cols[p[0]..p[1]])
    }
}

enum BlockRow {
    Single { row: usize, own: usize, others: std::ops::Range<usize> },
    Multi { row: usize, mask: u16 },
}

struct Blocks {
    colors: Vec<usize>,
    nodes: Vec<Vec<usize>>,
    rows: Vec<Vec<BlockRow>>,
    other_cols: Vec<usize>,
    order: Vec<usize>,
}

impl Blocks {
    fn new(graph: &Graph, k: usize, fast: bool, lane: usize) -> Self {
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
                let own = if fast && k != 0 {
                    if mask.count_ones() == 1 {
                        Some(row[mask.trailing_zeros() as usize])
                    } else if row.len() > 16 {
                        let mut active = row.iter().copied().filter(|&i| colors[i] == b);
                        active.next().filter(|_| active.next().is_none())
                    } else { None }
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

struct ClassStep {
    dt: f32,
    alpha: f32,
    mu: f32,
    nu: f32,
    beta: f32,
    neg_gamma_field: f32,
    rho: f32,
    kappa_gate: f32,
    kappa_opp: f32,
    theta_q: f32,
    eta_nag: f32,
    c_curv: f32,
    c_pre: f32,
    gamma_ema: f32,
}

struct Step {
    classes: [ClassStep; 2],
    xi_deg: Vec<f32>,
    lam_tau_by_weight: Vec<f32>,
    tau: f32,
    omega: f32,
    qam_lsb: f32,
    qam_msb: f32,
}

struct Schedule {
    steps: Vec<Step>,
    c0: f32,
    sigma_x0: f32,
    sigma_y0: f32,
    kappa0: f32,
    kappa_q: f32,
    use_ladder: bool,
    pert_floor: f32,
    qam_field: bool,
    sigma_r: f32,
}

// Match the reference CPU schedule's rounding. Dynamics remain all-f32.
fn exp_f32(x: f32) -> f32 {
    (x as f64).exp() as f32
}

fn snr_mid(graph: &Graph) -> f32 {
    let n = graph.col_deg.len();
    let m = graph.row_w.len();
    if 2 * m == n { 6.75 }
    else if 3 * m == n { 9.75 }
    else if 4 * m == n { 11.25 }
    else { 3.75 + 10.0 * ((n - m) as f32 / n as f32) }
}

fn temperature(mode: u8, lane: usize, snr: f32, mid: f32) -> f32 {
    let raw = if snr.is_finite() { (snr - mid) * 0.5 } else { 0.0 };
    if mode == 2 && lane == 5 { return raw.clamp(-2.0, 0.10); }
    let shift = match mode {
        1 => [0.0, -0.12, 0.12, -0.24, 0.24, 0.0][lane],
        2 => [0.0, -0.15, 0.15, -0.25, 0.25, 0.0][lane],
        _ => 0.0,
    };
    (raw.clamp(-2.0, 2.0) + shift).clamp(-2.0, 2.0)
}

fn qam_variance(n: usize, snr: f32) -> Option<f64> {
    let variance = 0.5 * ((-10.0_f64.ln() / 10.0) * f64::from(snr)).exp();
    (n % 2 == 0 && snr.is_finite() && variance > 0.0 && variance.is_finite()
        && ((-0.2 / variance) as f32).is_finite()).then_some(variance)
}

fn schedule(raw: &[f32; WORDS], graph: &Graph, delta_snr: f32, qam_field: bool) -> Schedule {
    let m = graph.row_w.len();
    let delta_rw = if m == 0 { 0.0 } else {
        (graph.row_cols.len() as f32 / m as f32 - 7.0).clamp(-4.0, 4.0)
    };
    // Field-major flattening in qaia_infer.PARAM_FIELDS + SCALAR_FIELDS order.
    let (class_params, shared) = raw.split_at(CLASS_WORDS);
    let (shared_params, init) = shared.split_at(SHARED_WORDS);
    let degree_logs: Vec<_> = graph
        .col_deg
        .iter()
        .map(|&d| (d.max(1) as f64).ln() as f32)
        .collect();
    let max_weight = graph.row_w.iter().copied().max().unwrap_or(0);
    let steps = (0..STEPS)
        .map(|t| {
            let by_class = |field, class| class_params[field * STEPS * 2 + t * 2 + class];
            let shared = |field| shared_params[field * STEPS + t];
            let gamma = shared(0);
            let lambda0 = shared(1);
            let eta = shared(2);
            let tau = shared(3);
            let omega = shared(4);
            let beta_scale = exp_f32(shared(5) * delta_rw + shared(6) * delta_snr);
            let alpha_scale = exp_f32(shared(7) * delta_snr);
            let xi_offset = shared(8) * delta_rw;
            let classes = array::from_fn(|ct| ClassStep {
                dt: by_class(0, ct),
                alpha: by_class(1, ct) * alpha_scale,
                mu: by_class(3, ct),
                nu: by_class(4, ct),
                beta: by_class(5, ct) * beta_scale,
                neg_gamma_field: -by_class(6, ct),
                rho: by_class(7, ct),
                kappa_gate: by_class(8, ct),
                kappa_opp: by_class(14, ct),
                theta_q: by_class(9, ct),
                eta_nag: by_class(10, ct),
                c_curv: by_class(11, ct),
                c_pre: by_class(12, ct),
                gamma_ema: by_class(13, ct),
            });
            // d^(-gamma) in the reference's f32 exp/log order.
            let xi_deg = graph.col_deg.iter().zip(&degree_logs)
                .map(|(&d, &log_d)| by_class(2, usize::from(d > 1)) * exp_f32(-gamma * log_d + xi_offset))
                .collect();
            let lam_tau_by_weight = (0..=max_weight)
                .map(|w| (lambda0 * exp_f32(eta * (w as f32 - 7.0))) * tau)
                .collect();
            Step { classes, xi_deg, lam_tau_by_weight, tau, omega, qam_lsb: shared(9), qam_msb: shared(10) }
        })
        .collect();
    Schedule {
        steps,
        c0: init[0] * exp_f32(init[4] * delta_snr),
        sigma_x0: init[1],
        sigma_y0: init[2],
        kappa0: init[3],
        kappa_q: init[5],
        use_ladder: init[6] > 0.5,
        qam_field,
        pert_floor: init[8],
        // Binary16 stores the option; use its specified physical value in f32.
        sigma_r: if init[12] > 0.0 { 0.12 } else { 0.0 },
    }
}

struct TrajectoryPlan {
    schedule: Arc<Schedule>,
    blocks: Arc<Blocks>,
}

fn make_plans(graph: &Graph, raw: &[f32; WORDS], low: Option<&[f32; WORDS]>, snr: f32,
              mode: u8, qam_var: Option<f64>) -> [TrajectoryPlan; STATES] {
    let mid = snr_mid(graph);
    let mut shared = None::<(Arc<Schedule>, Arc<Blocks>)>;
    array::from_fn(|s| {
        if let Some((schedule, blocks)) = &shared {
            return TrajectoryPlan { schedule: schedule.clone(), blocks: blocks.clone() };
        }
        let bank = if mode == 2 && s == 5 { low.expect("paired low schedule") } else { raw };
        let init = &bank[CLASS_WORDS + SHARED_WORDS..];
        let qam = qam_var.is_some() && (init[9] > 0.0 || bank[CLASS_WORDS + 9*STEPS..CLASS_WORDS+SHARED_WORDS]
            .iter().any(|&v| v != 0.0));
        let schedule = Arc::new(schedule(bank, graph, temperature(mode, s, snr, mid), qam));
        let blocks = Arc::new(Blocks::new(graph, init[7] as usize, qam, if mode == 0 { 0 } else { s }));
        if mode == 0 { shared = Some((schedule.clone(), blocks.clone())); }
        TrajectoryPlan { schedule, blocks }
    })
}

#[inline]
fn phi(u: f32) -> f32 {
    let z = u.clamp(-3.0, 3.0);
    let z2 = z * z;
    z * (27.0 + z2) / (27.0 + 9.0 * z2)
}

const SEED: u64 = 0x9E3779B97F4A7C15;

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

// Match the contiguous-row CPU float32 reduction: eight vertical lanes,
// four interleaved accumulators, a base-2^power cascade and a scalar tail.
// Do not use fast-math/reassociation for either this or the update.
fn sum_f32(n: usize, value: impl Fn(usize) -> f32) -> f32 {
    fn row<const WIDTH: usize>(n: usize, value: impl Fn(usize) -> f32) -> [f32; WIDTH] {
        let groups = n / (4 * WIDTH);
        let size = n / WIDTH;
        let ceil_log2 = usize::BITS - groups.saturating_sub(1).leading_zeros();
        let power = (ceil_log2 / 4).max(4) as usize;
        let mask = (1usize << power) - 1;
        let mut acc = [[[0.0; WIDTH]; 4]; 4];
        let mut i = 0;
        while i < groups {
            let end = (i + mask + 1).min(groups);
            while i < end {
                for (j, a) in acc[0].iter_mut().enumerate() {
                    for (lane, v) in a.iter_mut().enumerate() {
                        *v += value((i * 4 + j) * WIDTH + lane);
                    }
                }
                i += 1;
            }
            if i & mask == 0 {
                for level in 1..4 {
                    for j in 0..4 {
                        for lane in 0..WIDTH {
                            acc[level][j][lane] += acc[level - 1][j][lane];
                        }
                    }
                    acc[level - 1] = [[0.0; WIDTH]; 4];
                    if i & (mask << (level * power)) != 0 {
                        break;
                    }
                }
            }
        }
        for level in 1..4 {
            for j in 0..4 {
                for lane in 0..WIDTH {
                    acc[0][j][lane] += acc[level][j][lane];
                }
            }
        }
        for j in 0..size % 4 {
            for lane in 0..WIDTH {
                acc[0][0][lane] += value((groups * 4 + j) * WIDTH + lane);
            }
        }
        for j in 1..4 {
            for lane in 0..WIDTH {
                acc[0][0][lane] += acc[0][j][lane];
            }
        }
        acc[0][0]
    }

    if n < 8 {
        return row::<1>(n, value)[0];
    }
    let lanes = row::<8>(n, &value);
    let mut tail = 0.0;
    for i in n / 8 * 8..n {
        tail += value(i);
    }
    for lane in lanes {
        tail += lane;
    }
    tail
}

struct Workspace {
    x: Vec<Lanes>,
    y: Vec<Lanes>,
    spins: Vec<Lanes>,
    agg: Vec<Lanes>,
    curv: Vec<Lanes>,
    s_bar: Vec<Lanes>,
    prefix: Vec<Lanes>,
    r: Vec<Lanes>,
    confidence: Vec<Lanes>,
    qam_u: Vec<Lanes>,
    terminal: [Vec<Lanes>; STATES],
    unsat: [[u32; WIDTH]; STATES],
    eps_raw: Vec<Lanes>,
}

impl Workspace {
    fn new(graph: &Graph) -> Self {
        let n = graph.col_deg.len();
        Self {
            x: vec![[0.0; 8]; n],
            y: vec![[0.0; 8]; n],
            spins: vec![[0.0; 8]; n],
            agg: vec![[0.0; 8]; n],
            curv: vec![[0.0; 8]; n],
            s_bar: vec![[0.0; 8]; n],
            prefix: vec![[0.0; 8]; graph.row_w.iter().copied().max().unwrap_or(0)],
            r: vec![[0.0; WIDTH]; n],
            confidence: vec![[0.0; WIDTH]; n],
            qam_u: vec![[0.0; WIDTH]; n / 2],
            terminal: array::from_fn(|_| vec![[0.0; WIDTH]; n]),
            unsat: [[0; WIDTH]; STATES],
            eps_raw: vec![[0.0; WIDTH]; n],
        }
    }

    fn run_chunk(&mut self, graph: &Graph, plans: &[TrajectoryPlan; STATES], b: usize,
                 llr: &[f32], qam_var: Option<f64>) -> (usize, Lanes, [bool; WIDTH]) {
        let n = graph.col_deg.len();
        let lanes = llr.len() / n;
        let mut bias = [0.0; WIDTH];
        let mut qam_valid = [false; WIDTH];
        self.r.fill([0.0; WIDTH]);
        self.qam_u.fill([0.0; WIDTH]);
        for (lane, word) in llr.chunks_exact(n).enumerate() {
            let rms = (sum_f32(n, |i| word[i] * word[i]) / n as f32 + 1e-6).sqrt();
            for (r, &v) in self.r.iter_mut().zip(word) { r[lane] = v / rms; }
            if let Some(var) = qam_var {
                bias[lane] = (-0.2 / var) as f32 / rms;
                qam_valid[lane] = bias[lane].is_finite();
                if qam_valid[lane] {
                    for (u, pair) in self.qam_u.iter_mut().zip(word.chunks_exact(2)) {
                        let z = 0.5 * ((f64::from(pair[1]) + 0.4 / var).clamp(-30.0, 30.0).exp() + 3.0).max(4.0).sqrt();
                        let signed = if pair[0] >= 0.0 { z.acosh() } else { -z.acosh() };
                        u[lane] = signed as f32 / rms;
                    }
                }
            }
        }
        #[cfg(target_arch = "x86_64")]
        let avx = std::is_x86_feature_detected!("avx");
        let mut field_valid = qam_valid;
        field_valid[lanes..].fill(true); // zero-filled tails remain zero in the field
        for (s, plan) in plans.iter().enumerate() {
            #[cfg(target_arch = "x86_64")]
            if avx {
                // SAFETY: runtime detection includes OS support for YMM registers.
                unsafe { self.trajectory_avx(graph, plan, b, s, lanes, bias, field_valid); }
            } else {
                self.trajectory(graph, plan, b, s, lanes, bias, field_valid);
            }
            #[cfg(not(target_arch = "x86_64"))]
            self.trajectory(graph, plan, b, s, lanes, bias, field_valid);
            // Swap buffers; trajectories never consume one another's terminal states.
            std::mem::swap(&mut self.x, &mut self.terminal[s]);
            let x = &self.terminal[s];
            let mut unsat = [0; WIDTH];
            for row in graph.rows() {
                for lane in 0..lanes {
                    let parity = row.iter().fold(false, |p, &i| p ^ (x[i][lane] < 0.0));
                    unsat[lane] += u32::from(parity);
                }
            }
            self.unsat[s] = unsat;
        }
        (lanes, bias, qam_valid)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx")]
    unsafe fn trajectory_avx(&mut self, graph: &Graph, plan: &TrajectoryPlan, b: usize, s: usize, lanes: usize,
                             bias: Lanes, qam_valid: [bool; WIDTH]) {
        self.trajectory(graph, plan, b, s, lanes, bias, qam_valid);
    }

    #[inline(always)]
    fn trajectory(&mut self, graph: &Graph, plan: &TrajectoryPlan, b: usize, s: usize, lanes: usize,
                  bias: Lanes, qam_valid: [bool; WIDTH]) {
        let (schedule, blocks) = (&plan.schedule, &plan.blocks);
        let mut state: [u64; WIDTH] = array::from_fn(|l| stream_state(SEED, (b+l) * (STATES - 1) + s.saturating_sub(1)));
        let ladder = if s != 0 && schedule.use_ladder { LADDER[s-1] } else { 1.0 };
        self.s_bar.fill([0.0; WIDTH]);
        for (((r, q), x), eps) in self.r.iter().zip(&mut self.confidence).zip(&mut self.x).zip(&mut self.eps_raw) {
            *q = r.map(|v| phi(schedule.kappa_q * v.abs()));
            if s != 0 {
                *eps = array::from_fn(|l| if l < lanes { noise(&mut state[l]) } else { 0.0 });
            }
            *x = array::from_fn(|lane| {
                if lane >= lanes { return 0.0; }
                let x0 = schedule.c0 * r[lane];
                if s == 0 { return x0; }
                let conf = phi(schedule.kappa0 * r[lane]);
                let low_conf = schedule.pert_floor + (1.0 - schedule.pert_floor) * (1.0 - conf * conf);
                x0 + (schedule.sigma_x0 * low_conf) * (eps[lane] * ladder)
            });
        }
        if s == 0 {
            self.y.fill([0.0; WIDTH]);
        } else {
            for y in &mut self.y {
                *y = array::from_fn(|lane| if lane < lanes { schedule.sigma_y0 * (noise(&mut state[lane]) * ladder) } else { 0.0 });
            }
        }
        let qam_field = schedule.qam_field && qam_valid.iter().any(|&v| v);
        let all_qam = qam_valid.iter().all(|&v| v);

        for (t, step) in schedule.steps.iter().enumerate() {
            for (i, ((spins, x), y)) in self.spins.iter_mut().zip(&self.x).zip(&self.y).enumerate() {
                let p = &step.classes[usize::from(graph.col_deg[i] > 1)];
                *spins = array::from_fn(|lane| phi(p.beta * (x[lane] + p.eta_nag * y[lane])));
            }
            let use_qam_field = qam_field && (step.qam_msb != 0.0 || step.qam_lsb != 0.0);
            let remaining = (STEPS - 1 - t) as f32 / (STEPS - 1) as f32;
            let tilt = if s == 0 { 0.0 } else { schedule.sigma_r * (remaining * remaining) };
            for &b in &blocks.order {
                let (nodes, rows) = (&blocks.nodes[b], &blocks.rows[b]);
                for &i in nodes {
                    self.agg[i] = [0.0; 8];
                    self.curv[i] = [0.0; 8];
                }
                for entry in rows {
                    match entry {
                        BlockRow::Single { row, own, others } => {
                            let own = *own;
                            let mut excl = [1.0; 8];
                            for &c in &blocks.other_cols[others.clone()] {
                                excl = array::from_fn(|s| excl[s] * self.spins[c][s]);
                            }
                            let lam_tau = step.lam_tau_by_weight[graph.row_w[*row]];
                            let contrib: Lanes = array::from_fn(|s| {
                                let full = excl[s] * self.spins[own][s];
                                let factor = lam_tau * (1.0 - step.omega * full) / (1.0 + step.tau * full);
                                excl[s] * factor
                            });
                            let a = &mut self.agg[own];
                            let cv = &mut self.curv[own];
                            *a = array::from_fn(|s| a[s] + contrib[s]);
                            *cv = array::from_fn(|s| cv[s] + contrib[s] * contrib[s]);
                        }
                        BlockRow::Multi { row: r, mask } => {
                            let row = &graph.row_cols[graph.row_ptr[*r]..graph.row_ptr[*r + 1]];
                            accumulate(row, &self.spins, &mut self.agg, &mut self.curv, &mut self.prefix,
                                       step.lam_tau_by_weight[row.len()], step.tau, step.omega, *mask, b, &blocks.colors);
                        }
                    }
                }
                for &i in nodes {
                    let (x, y, s_bar) = (&mut self.x[i], &mut self.y[i], &mut self.s_bar[i]);
                    let (s, agg, curv) = (self.spins[i], self.agg[i], self.curv[i]);
                    let (q, p) = (self.confidence[i], &step.classes[usize::from(graph.col_deg[i] > 1)]);
                    let r = self.r[i];
                    let r_eff = if tilt == 0.0 { r } else {
                        let eps = self.eps_raw[i];
                        array::from_fn(|l| r[l] + (tilt * (1.0 - q[l] * q[l])) * eps[l])
                    };
                    let field = if use_qam_field {
                        let other = self.spins[i ^ 1];
                        let u = self.qam_u[i / 2];
                        if i & 1 == 0 {
                            array::from_fn(|l| if all_qam || qam_valid[l] {
                                (1.0 - step.qam_msb) * r_eff[l] + step.qam_msb * (2.0 * (2.0 + other[l]) * u[l])
                            } else { r_eff[l] })
                        } else {
                            array::from_fn(|l| if all_qam || qam_valid[l] {
                                (1.0 - step.qam_lsb) * r_eff[l] + step.qam_lsb * (2.0 * (u[l] * other[l] + bias[l]))
                            } else { r_eff[l] })
                        }
                    } else { r_eff };
                    let xi_eff = q.map(|q| step.xi_deg[i] * (1.0 - p.theta_q * q));
                    *y = array::from_fn(|lane| {
                        let s2 = s[lane] * s[lane];
                        let transverse = (p.neg_gamma_field * s[lane]) * (1.0 - 0.99 * s2).sqrt();
                        let channel = (p.alpha * (1.0 - p.rho * s2)) * field[lane];
                        let scale = 1.0 / (1.0 + p.c_pre * curv[lane]).sqrt();
                        let check_eff = (agg[lane] - (p.c_curv * curv[lane]) * s_bar[lane]) * scale;
                        s_bar[lane] = p.gamma_ema * s_bar[lane] + (1.0 - p.gamma_ema) * s[lane];
                        let gate = if s[lane] * check_eff >= 0.0 { p.kappa_gate } else { p.kappa_opp };
                        let check = (xi_eff[lane] * (1.0 - gate * s2)) * check_eff;
                        p.mu * y[lane] + p.dt * ((transverse + channel) + check)
                    });
                    *x = array::from_fn(|lane| p.nu * x[lane] + y[lane]);
                }
                // A block observes its partners' pre-block spins, including same-block pairs.
                if blocks.nodes.len() > 1 {
                    for &i in nodes {
                        let p = &step.classes[usize::from(graph.col_deg[i] > 1)];
                        let (x, y) = (self.x[i], self.y[i]);
                        self.spins[i] = array::from_fn(|l| phi(p.beta * (x[l] + p.eta_nag * y[l])));
                    }
                }
            }
        }

    }

    fn winner(&self, n: usize, lane: usize, qam_sel: f32, bias: f32, valid: bool) -> usize {
        let mut best = 0;
        let mut best_energy = f32::INFINITY;
        for s in 0..STATES {
            let x = &self.terminal[s];
            let sign = |i: usize| if x[i][lane] >= 0.0 { 1.0 } else { -1.0 };
            let channel = sum_f32(n, |i| self.r[i][lane] * sign(i));
            let channel = if valid && qam_sel > 0.0 {
                let joint = sum_f32(n / 2, |j| {
                    let (even, odd, u) = (sign(2*j), sign(2*j+1), self.qam_u[j][lane]);
                    2.0 * ((2.0 * u * even + bias * odd) + u * even * odd)
                });
                (1.0 - qam_sel) * channel + qam_sel * joint
            } else { channel };
            let energy = -channel + 200.0 * self.unsat[s][lane] as f32;
            if energy.is_nan() { return s; }
            if energy < best_energy { best = s; best_energy = energy; }
        }
        best
    }

    fn weights(&self, lane: usize, alpha: f32) -> Option<[f32; STATES]> {
        let min = self.unsat.iter().map(|u| u[lane]).min().unwrap();
        (alpha > 0.0 && min > 0).then(|| array::from_fn(|s| exp_f32(-alpha * (self.unsat[s][lane] - min) as f32)))
    }

    fn bit(&self, i: usize, lane: usize, best: usize, weights: Option<&[f32; STATES]>) -> u8 {
        let x = if let Some(w) = weights {
            let mut acc = 0.0;
            for (s, &weight) in w.iter().enumerate() {
                acc += weight * phi(2.0 * self.terminal[s][i][lane]);
            }
            acc
        } else { self.terminal[best][i][lane] };
        u8::from(!(x >= 0.0))
    }
}

#[inline(always)]
fn run_worker(graph: &Graph, plans: &[TrajectoryPlan; STATES], first: usize, input: &[f32],
              output: &mut [u8], qam_var: Option<f64>, qam_sel: f32, alpha: f32) {
    let n = graph.col_deg.len();
    let mut work = Workspace::new(graph);
    for (tile, (llr, out)) in input.chunks(n*WIDTH).zip(output.chunks_mut(n*WIDTH)).enumerate() {
        let (_, bias, valid) = work.run_chunk(graph, plans, first + tile*WIDTH, llr, qam_var);
        for (lane, word) in out.chunks_exact_mut(n).enumerate() {
            let weights = work.weights(lane, alpha);
            let best = if weights.is_some() { 0 } else { work.winner(n, lane, qam_sel, bias[lane], valid[lane]) };
            for (i, bit) in word.iter_mut().enumerate() { *bit = work.bit(i, lane, best, weights.as_ref()); }
        }
    }
}

#[inline(always)]
fn accumulate(
    row: &[usize],
    spins: &[Lanes],
    agg: &mut [Lanes],
    curv: &mut [Lanes],
    prefix: &mut [Lanes],
    lam_tau: f32,
    tau: f32,
    omega: f32,
    mask: u16,
    block: usize,
    colors: &[usize],
) {
    let prefix = &mut prefix[..row.len()];
    let mut full = [1.0; 8];
    for (&i, p) in row.iter().zip(prefix.iter_mut()) {
        *p = full;
        full = array::from_fn(|s| full[s] * spins[i][s]);
    }
    let factor: Lanes = full.map(|p| lam_tau * (1.0 - omega * p) / (1.0 + tau * p));
    let mut suffix = [1.0; 8];
    // Form right-associated suffixes, then scatter in row/column order.
    for (&i, p) in row.iter().zip(prefix.iter_mut()).rev() {
        *p = array::from_fn(|s| (p[s] * suffix[s]) * factor[s]);
        suffix = array::from_fn(|s| suffix[s] * spins[i][s]);
    }
    for (pos, (&i, p)) in row.iter().zip(prefix).enumerate() {
        let active = if row.len() <= 16 { (mask >> pos) & 1 != 0 } else { colors[i] == block };
        if !active {
            continue;
        }
        let a = &mut agg[i];
        let cv = &mut curv[i];
        *a = array::from_fn(|s| a[s] + p[s]);
        *cv = array::from_fn(|s| cv[s] + p[s] * p[s]);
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
    let graph = Graph::read(&mut scan, n, n - k)?;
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
    let m = graph.row_w.len();
    let mean_rw = if m == 0 { 0.0 } else { graph.row_cols.len() as f64 / m as f64 };
    let cfg = choose_config(n, k, mean_rw, snr);
    let raw = decode_weights(cfg.encoded);
    let init = &raw[CLASS_WORDS + SHARED_WORDS..];
    let mode = if init[10] == 2.0 && (!cfg.high || !snr.is_finite()) { 0 } else { init[10] as u8 };
    let low = (mode == 2).then(|| decode_weights(CONFIGS.iter()
        .find(|c| (c.n, c.k, c.band, c.high) == (cfg.n, cfg.k, cfg.band, false)).expect("paired low config").encoded));
    let wants_qam = |bank: &[f32; WORDS]| bank[CLASS_WORDS + SHARED_WORDS + 9] > 0.0
        || bank[CLASS_WORDS + 9*STEPS..CLASS_WORDS+SHARED_WORDS].iter().any(|&v| v != 0.0);
    let qam_var = if wants_qam(&raw) || low.as_ref().is_some_and(wants_qam) { qam_variance(n, snr) } else { None };
    let plans = make_plans(&graph, &raw, low.as_ref(), snr, mode, qam_var);
    let (qam_sel, alpha) = (init[9], init[11]);
    let mut decoded = vec![0u8; size];
    let workers = thread::available_parallelism().map_or(1, usize::from).min(8);
    // Tile-aligned work boundaries: all workers except the last get full 8-word SIMD tiles.
    let words_per_chunk = b.div_ceil(WIDTH).div_ceil(workers) * WIDTH;
    let chunk_size = words_per_chunk * n;
    let (graph, plans) = (&graph, &plans);
    thread::scope(|scope| {
        for (chunk, (input, output)) in llr.chunks(chunk_size).zip(decoded.chunks_mut(chunk_size)).enumerate() {
            scope.spawn(move || run_worker(graph, plans, chunk*words_per_chunk, input, output, qam_var, qam_sel, alpha));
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
