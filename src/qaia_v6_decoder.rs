//! DU-QAIA-V6: six independent trajectories with one synchronous node update in each
//! of 50 steps. Only node and check state survives a step; CSR edges carry topology only.
//! The final codeword is chosen by pair likelihood after re-encoding candidates.

use std::array;
use std::io::{self, BufRead, BufReader, BufWriter, Read, Write};
use std::str::FromStr;
use std::thread;

const STEPS: usize = 50;
const STATES: usize = 6;
const WIDTH: usize = 8;
const CURVES: usize = 51;
const USE_POST: bool = false;
const _: () = assert!(!USE_POST);
const BUCKET_BYTES: usize = CURVES * (STEPS + 4) + 2 * 13;
type Lanes = [f32; WIDTH];
const ONE: Lanes = [1.0; WIDTH];
const ZERO: Lanes = [0.0; WIDTH];
const SEED: u64 = 0x9E3779B97F4A7C15;
const LN10_OVER_10: f64 = 0.23025850929940458;
const LENGTHS: [usize; 4] = [648, 1296, 1944, 3888];
const RATES: [f64; 3] = [0.5, 2.0 / 3.0, 0.75];
// Upper SNR edge of the low / mid segment for each rate; an unusable SNR routes to mid.
const SEG_EDGES: [[f32; 2]; 3] = [[6.40, 7.25], [9.40, 10.25], [10.90, 11.75]];
const SNR_MID: [f32; 3] = [6.75, 9.75, 11.25];

struct Config {
    n: usize,
    k: usize,
    band: &'static str,
    seg: u8,
    encoded: &'static str,
}

fn rate_index(rate: f64) -> usize {
    (1..RATES.len()).fold(0, |best, i| if (rate - RATES[i]).abs() < (rate - RATES[best]).abs() { i } else { best })
}

fn choose_config(n: usize, k: usize, mean_rw: f64, snr: f32) -> &'static Config {
    let ri = rate_index(k as f64 / n as f64);
    let length = *LENGTHS.iter().min_by_key(|&&size| n.abs_diff(size)).unwrap();
    let (k, band) = match ri {
        0 => (length / 2, if mean_rw <= 6.5 { "rw6" } else if mean_rw <= 7.5 { "rw7" }
              else if mean_rw <= 8.5 { "rw8" } else { "rw9" }),
        1 => (length * 2 / 3, if mean_rw <= 6.0 { "rw5" } else if mean_rw <= 8.0 { "rw7" } else { "rw9" }),
        _ => (length * 3 / 4, "rw7"),
    };
    let seg = if !snr.is_finite() {
        1
    } else if snr <= SEG_EDGES[ri][0] {
        0
    } else if snr <= SEG_EDGES[ri][1] {
        1
    } else {
        2
    };
    CONFIGS.iter().find(|c| (c.n, c.k, c.band, c.seg) == (length, k, band, seg)).expect("embedded schedule")
}

// ------------------------------------------------------------------ int8 bank
#[derive(Clone, Copy)]
enum Kind {
    Exp,
    Log,
    LogGap,
    Lin,
    Sig,
    Sig95,
}

struct Spec {
    kind: Kind,
    lo: f32,
    hi: f32,
}

// Curve order of qaia_v6.CURVES; lo / hi bound the stored domain.
const SPECS: [Spec; CURVES] = [
    Spec { kind: Kind::Exp, lo: -3.0, hi: 2.0 },        // beta
    Spec { kind: Kind::Lin, lo: -1.0, hi: 2.4 },        // delta_chk
    Spec { kind: Kind::Sig, lo: 0.0, hi: 1.0 },         // eta_nag
    Spec { kind: Kind::Sig, lo: 0.0, hi: 1.0 },         // mu
    Spec { kind: Kind::Exp, lo: -3.5, hi: 1.2 },        // dt
    Spec { kind: Kind::Exp, lo: -2.5, hi: 2.0 },        // c_ch
    Spec { kind: Kind::LogGap, lo: -11.0, hi: -0.7 },   // alpha_loggap
    Spec { kind: Kind::Exp, lo: -2.5, hi: 2.0 },        // lambda0
    Spec { kind: Kind::Lin, lo: -2.0, hi: 2.0 },        // eta_rw
    Spec { kind: Kind::Lin, lo: -3.0, hi: 3.0 },        // gamma_deg
    Spec { kind: Kind::Lin, lo: -4.0, hi: 8.0 },        // gamma_tap
    Spec { kind: Kind::Lin, lo: -3.0, hi: 3.0 },        // gamma_tap_deg
    Spec { kind: Kind::Log, lo: -7.0, hi: 2.0 },        // c_pre_log
    Spec { kind: Kind::Sig, lo: 0.0, hi: 1.0 },         // ema
    Spec { kind: Kind::Sig, lo: 0.0, hi: 1.0 },         // q_qam
    Spec { kind: Kind::Exp, lo: -3.0, hi: 2.0 },        // c_ext_qam
    Spec { kind: Kind::Lin, lo: -1.5, hi: 2.5 },        // k_sfc
    Spec { kind: Kind::Sig, lo: 0.0, hi: 1.0 },         // rho_sfc
    Spec { kind: Kind::Log, lo: -7.0, hi: 2.0 },        // c_rms_log
    Spec { kind: Kind::Sig, lo: 0.0, hi: 1.0 },         // rho_rms
    Spec { kind: Kind::Lin, lo: -1.5, hi: 1.5 },        // omega
    Spec { kind: Kind::Sig95, lo: 0.0, hi: 0.95 },      // tau
    Spec { kind: Kind::Lin, lo: -3.0, hi: 3.0 },        // eta_tr
    Spec { kind: Kind::Sig95, lo: 0.0, hi: 0.95 },      // kappa_gate
    Spec { kind: Kind::Sig95, lo: 0.0, hi: 0.95 },      // kappa_opp
    Spec { kind: Kind::Sig95, lo: 0.0, hi: 0.95 },      // rho_ch
    Spec { kind: Kind::Sig, lo: 0.0, hi: 1.0 },         // rho_cac
    Spec { kind: Kind::Lin, lo: -1.5, hi: 2.0 },        // k_cac
    Spec { kind: Kind::Lin, lo: -1.5, hi: 1.5 },        // k_cac_hp
    Spec { kind: Kind::Log, lo: -8.0, hi: 1.0 },        // sig_base_log
    Spec { kind: Kind::Log, lo: -8.0, hi: 2.0 },        // sig_frust_log
    Spec { kind: Kind::Log, lo: -8.0, hi: 1.0 },        // sig_unc_log
    Spec { kind: Kind::Log, lo: -8.0, hi: 1.0 },        // sig_chk_log
    Spec { kind: Kind::Lin, lo: -3.0, hi: 3.0 },  // k_nb_sat
    Spec { kind: Kind::Lin, lo: -3.0, hi: 3.0 },  // k_nb_unsat
    Spec { kind: Kind::Lin, lo: 0.0, hi: 0.95 },  // g_low
    Spec { kind: Kind::Lin, lo: 0.5, hi: 0.995 },  // rho_ou
    Spec { kind: Kind::Lin, lo: 0.0, hi: 4.0 },  // sig_ou
    Spec { kind: Kind::Lin, lo: 0.0, hi: 4.0 },  // c_ou
    Spec { kind: Kind::Lin, lo: 0.5, hi: 0.995 },  // rho_hp
    Spec { kind: Kind::Lin, lo: -0.5, hi: 1.5 },  // eta_hvp
    Spec { kind: Kind::Lin, lo: 0.0, hi: 2.0 },  // c_f
    Spec { kind: Kind::Lin, lo: -1.0, hi: 1.0 },  // c_v
    Spec { kind: Kind::Lin, lo: 0.0, hi: 0.1 },  // eps_hvp
    Spec { kind: Kind::Lin, lo: 0.0, hi: 4.0 },  // gamma_hvp_echo
    Spec { kind: Kind::Lin, lo: 0.0, hi: 0.35 },  // inv_ucap
    Spec { kind: Kind::Lin, lo: 0.0, hi: 0.8 },  // w_fe
    Spec { kind: Kind::Lin, lo: 0.05, hi: 0.5 },  // eps_fe
    Spec { kind: Kind::Lin, lo: 0.25, hi: 1.5 },  // p_chi
    Spec { kind: Kind::Lin, lo: 0.0, hi: 2.0 },  // g_nl
    Spec { kind: Kind::Lin, lo: 0.0, hi: 4.0 },  // c_nl
];
const BETA: usize = 0;
const DELTA_CHK: usize = 1;
const ETA_NAG: usize = 2;
const MU: usize = 3;
const DT: usize = 4;
const C_CH: usize = 5;
const ALPHA: usize = 6;
const LAMBDA0: usize = 7;
const ETA_RW: usize = 8;
const GAMMA_DEG: usize = 9;
const GAMMA_TAP: usize = 10;
const GAMMA_TAP_DEG: usize = 11;
const C_PRE: usize = 12;
const EMA: usize = 13;
const Q_QAM: usize = 14;
const C_EXT_QAM: usize = 15;
const K_SFC: usize = 16;
const RHO_SFC: usize = 17;
const C_RMS: usize = 18;
const RHO_RMS: usize = 19;
const OMEGA: usize = 20;
const TAU: usize = 21;
const ETA_TR: usize = 22;
const KAPPA_GATE: usize = 23;
const KAPPA_OPP: usize = 24;
const RHO_CH: usize = 25;
const RHO_CAC: usize = 26;
const K_CAC: usize = 27;
const K_CAC_HP: usize = 28;
const SIG_BASE: usize = 29;
const SIG_FRUST: usize = 30;
const SIG_UNC: usize = 31;
const SIG_CHK: usize = 32;
const K_NB_SAT: usize = 33;
const K_NB_UNSAT: usize = 34;
const G_LOW: usize = 35;
const RHO_OU: usize = 36;
const SIG_OU: usize = 37;
const C_OU: usize = 38;
const RHO_HP: usize = 39;
const ETA_HVP: usize = 40;
const C_F: usize = 41;
const C_V: usize = 42;
const EPS_HVP: usize = 43;
const GAMMA_HVP_ECHO: usize = 44;
const INV_UCAP: usize = 45;
const W_FE: usize = 46;
const EPS_FE: usize = 47;
const P_CHI: usize = 48;
const G_NL: usize = 49;
const C_NL: usize = 50;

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

fn b64_bytes(encoded: &str, out: &mut [u8]) {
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
            out[index] = (acc >> bits) as u8;
            index += 1;
        }
    }
    assert_eq!(index, out.len());
}

struct Bucket {
    c: [[f32; STEPS]; CURVES],
    s: [f32; 13],
}

// Store domain -> effective value inside the valid range, as qaia_v6.decode_bucket.
fn from_store(spec: &Spec, v: f32) -> f32 {
    match spec.kind {
        Kind::Log => v.clamp(spec.lo, spec.hi).exp(),
        Kind::LogGap => (1.0 - v.clamp(spec.lo, spec.hi).exp()).clamp(0.5, 0.999985),
        Kind::Exp => v.clamp(spec.lo.exp(), spec.hi.exp()),
        Kind::Lin => v.clamp(spec.lo, spec.hi),
        Kind::Sig => v.clamp(0.0, 1.0),
        Kind::Sig95 => v.clamp(0.0, 0.95),
    }
}

// One bucket: 51 curves of 50 int8 samples with binary16 origin and scale, then 13 binary16 scalars.
fn decode_bytes(bytes: &[u8]) -> Bucket {
    assert_eq!(bytes.len(), BUCKET_BYTES);
    let half = |at: usize| half_to_f32(u16::from_le_bytes([bytes[at], bytes[at + 1]]));
    let mut b = Bucket { c: [[0.0; STEPS]; CURVES], s: [0.0; 13] };
    let mut off = 0;
    for (i, spec) in SPECS.iter().enumerate() {
        let (lo, scale) = (half(off + STEPS), half(off + STEPS + 2));
        for t in 0..STEPS {
            b.c[i][t] = from_store(spec, lo + scale * bytes[off + t] as f32);
        }
        off += STEPS + 4;
    }
    for value in &mut b.s {
        *value = half(off);
        off += 2;
    }
    b
}

fn decode_bucket(encoded: &str) -> Bucket {
    let mut bytes = [0u8; BUCKET_BYTES];
    b64_bytes(encoded, &mut bytes);
    decode_bytes(&bytes)
}

// ------------------------------------------------------------------ lanes arithmetic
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

#[inline(always)]
fn clamp_l(x: Lanes, lo: f32, hi: f32) -> Lanes {
    array::from_fn(|l| x[l].clamp(lo, hi))
}

// tanh(x) through the native exp_m1: -exp_m1(-2|x|) / (exp_m1(-2|x|) + 2), sign of x.
#[inline(always)]
fn tanh1(x: f32) -> f32 {
    let e = (-2.0 * x.abs()).exp_m1();
    (e / (e + 2.0)).copysign(x)
}

#[inline(always)]
fn tanh_l(x: Lanes) -> Lanes {
    x.map(tanh1)
}

// atanh(a) for |a| < 1 through the native logarithm: 0.5 ln((1 + a) / (1 - a)).
#[inline(always)]
fn atanh_l(x: Lanes) -> Lanes {
    array::from_fn(|l| 0.5 * ((1.0 + x[l]) / (1.0 - x[l])).ln())
}

#[inline(always)]
fn exp_l(x: Lanes) -> Lanes {
    array::from_fn(|l| x[l].exp())
}

// log(e^a0 + e^a1) - log(e^b0 + e^b1): one logarithm serves both pair sums.
#[inline(always)]
fn lse2(a0: f32, a1: f32, b0: f32, b1: f32) -> f32 {
    let (ma, mb) = (a0.max(a1), b0.max(b1));
    (ma - mb) + ((1.0 + (a0.min(a1) - ma).exp()) / (1.0 + (b0.min(b1) - mb).exp())).ln()
}

// rho_sec(a) = clip(|2 atanh(a) / a|, 2, 16); 2 + 2a^2/3 below 1e-3.
#[inline(always)]
fn secant(a: f32, at: f32) -> f32 {
    let series = 2.0 + (2.0 / 3.0) * (a * a);
    let ratio = ((2.0 * at) / a).abs().clamp(2.0, 16.0);
    if a.abs() <= 1e-3 { series } else { ratio }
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

// ------------------------------------------------------------------ geometry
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
    // max(column degree, 1) of every node: the frustration normalizer.
    d_max: Vec<f32>,
}

fn eliminate(full: &Graph) -> Code {
    let n = full.col_deg.len();
    let mut parity = Vec::with_capacity(full.row_w.len());
    for row in full.rows() {
        let single: Vec<usize> = row.iter().copied().filter(|&c| full.col_deg[c] == 1).collect();
        if single.len() != 1 {
            let d_max = full.col_deg.iter().map(|&d| d.max(1) as f32).collect();
            return Code { n, k: n, graph: full.clone(), col_of_spin: (0..n).collect(), parity: None, d_max };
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
    let d_max = graph.col_deg.iter().map(|&d| d.max(1) as f32).collect();
    Code { n, k: col_of_spin.len(), graph, col_of_spin, parity: Some(parity), d_max }
}

// ------------------------------------------------------------------ random streams
#[inline(always)]
fn next_state(x: &mut u64) -> u64 {
    *x ^= *x << 13;
    *x ^= *x >> 7;
    *x ^= *x << 17;
    *x
}

// High 24 bits of one xorshift64 step mapped to [-1, 1).
#[inline(always)]
fn uniform(x: &mut u64) -> f32 {
    (next_state(x) >> 40) as f32 * (1.0 / 8388608.0) - 1.0
}

// Bounded Gaussian-like noise: three independent uniforms, zero mean, unit variance, |Z| <= 3.
#[inline(always)]
fn irwin(x: &mut u64) -> f32 {
    (uniform(x) + uniform(x)) + uniform(x)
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

// ------------------------------------------------------------------ schedule
struct Step {
    beta: f32,
    r_chk: f32,
    eta_nag: f32,
    mu: f32,
    dt: f32,
    c_ch: f32,
    alpha: f32,
    gamma_tap: f32,
    c_pre: f32,
    ema: f32,
    q: f32,
    c_ext_qam: f32,
    k_sfc: f32,
    rho_sfc: f32,
    c_rms: f32,
    rho_rms: f32,
    omega: f32,
    tau: f32,
    eta_tr: f32,
    kappa_gate: f32,
    kappa_opp: f32,
    rho_ch: f32,
    rho_cac: f32,
    k_cac: f32,
    k_cac_hp: f32,
    sig_base: f32,
    sig_frust: f32,
    sig_unc: f32,
    sig_chk: f32,
    k_nb_sat: f32,
    k_nb_unsat: f32,
    g_low: f32,
    rho_ou: f32,
    sig_ou: f32,
    c_ou: f32,
    rho_hp: f32,
    eta_hvp: f32,
    c_f: f32,
    c_v: f32,
    eps_hvp: f32,
    gamma_hvp_echo: f32,
    inv_ucap: f32,
    w_fe: f32,
    eps_fe: f32,
    p_chi: f32,
    g_nl: f32,
    c_nl: f32,
    mou: f32,
    // lambda0 * exp(eta_rw * (w_m - 7)) per row; d^(-gamma_deg) and d^(-gamma_tap_deg) per node.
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
    beta_snr: f32,
    lam_snr: f32,
    tap_snr: f32,
    ch_snr: f32,
    sigma_em0: f32,
    sigma_h0: f32,
    sigma_hp0: f32,
    kappa_ch: f32,
    // Clamped half SNR offset of the batch, the same for every lane.
    delta: Lanes,
}

impl Schedule {
    fn new(b: &Bucket, graph: &Graph, delta: Lanes) -> Self {
        let w7: Vec<f32> = graph.row_w.iter().map(|&w| w as f32 - 7.0).collect();
        let log_d: Vec<f32> = graph.col_deg.iter().map(|&d| (d.max(1) as f64).ln() as f32).collect();
        let steps = (0..STEPS)
            .map(|t| {
                let c = |i: usize| b.c[i][t];
                Step {
                    beta: c(BETA),
                    r_chk: c(DELTA_CHK).exp(),
                    eta_nag: c(ETA_NAG),
                    mu: c(MU),
                    dt: c(DT),
                    c_ch: c(C_CH),
                    alpha: c(ALPHA),
                    lam: w7.iter().map(|&w| c(LAMBDA0) * (c(ETA_RW) * w).exp()).collect(),
                    dscale: log_d.iter().map(|&l| (-(c(GAMMA_DEG) * l)).exp()).collect(),
                    d_tap: log_d.iter().map(|&l| (-(c(GAMMA_TAP_DEG) * l)).exp()).collect(),
                    gamma_tap: c(GAMMA_TAP),
                    c_pre: c(C_PRE),
                    ema: c(EMA),
                    q: c(Q_QAM),
                    c_ext_qam: c(C_EXT_QAM),
                    k_sfc: c(K_SFC),
                    rho_sfc: c(RHO_SFC),
                    c_rms: c(C_RMS),
                    rho_rms: c(RHO_RMS),
                    omega: c(OMEGA),
                    tau: c(TAU),
                    eta_tr: c(ETA_TR),
                    kappa_gate: c(KAPPA_GATE),
                    kappa_opp: c(KAPPA_OPP),
                    rho_ch: c(RHO_CH),
                    rho_cac: c(RHO_CAC),
                    k_cac: c(K_CAC),
                    k_cac_hp: c(K_CAC_HP),
                    sig_base: c(SIG_BASE),
                    sig_frust: c(SIG_FRUST),
                    sig_unc: c(SIG_UNC),
                    sig_chk: c(SIG_CHK),
                    k_nb_sat: c(K_NB_SAT),
                    k_nb_unsat: c(K_NB_UNSAT),
                    g_low: c(G_LOW),
                    rho_ou: c(RHO_OU),
                    sig_ou: c(SIG_OU),
                    c_ou: c(C_OU),
                    rho_hp: c(RHO_HP),
                    eta_hvp: c(ETA_HVP),
                    c_f: c(C_F),
                    c_v: c(C_V),
                    eps_hvp: c(EPS_HVP),
                    gamma_hvp_echo: c(GAMMA_HVP_ECHO),
                    inv_ucap: c(INV_UCAP),
                    w_fe: c(W_FE),
                    eps_fe: c(EPS_FE),
                    p_chi: c(P_CHI),
                    g_nl: c(G_NL),
                    c_nl: c(C_NL),
                    mou: ((38.0 - t as f32) / 8.0).clamp(0.0, 1.0),
                }
            })
            .collect();
        let [c0, sigma_u0, sigma_v0, kappa0, pert_floor, beta_snr, lam_snr, tap_snr, ch_snr, sigma_em0, sigma_h0, sigma_hp0, kappa_ch] = b.s;
        Schedule {
            steps,
            c0,
            sigma_u0,
            sigma_v0,
            kappa0,
            pert_floor: pert_floor.clamp(0.0, 0.5),
            beta_snr: beta_snr.clamp(-1.5, 1.5),
            lam_snr: lam_snr.clamp(-1.5, 1.5),
            tap_snr: tap_snr.clamp(-1.5, 1.5),
            ch_snr: ch_snr.clamp(-1.5, 1.5),
            sigma_em0: sigma_em0.clamp(0.0, 3.0),
            sigma_h0: sigma_h0.clamp(0.0, 4.0),
            sigma_hp0: sigma_hp0.clamp(0.0, 4.0),
            kappa_ch: kappa_ch.clamp(0.05, 2.0),
            delta,
        }
    }
}

// ------------------------------------------------------------------ workspace
// Normal sparse rows fit entirely on the worker stack. A dense input can use
// one larger row buffer, reserved in Workspace::new before running the trajectories.
const SHORT_ROW: usize = 16;

#[derive(Clone, Copy)]
struct RowSlot {
    x: Lanes,
    y: Lanes,
    p0: Lanes,
    p1: Lanes,
    denom: Lanes,
}

const EMPTY_SLOT: RowSlot = RowSlot { x: ZERO, y: ZERO, p0: ZERO, p1: ZERO, denom: ZERO };

// Left coefficients for the dual-number product. The caller walks the right coefficients
// in reverse, excluding the current column. The X^1 term is well-defined at zero spins.
#[inline(always)]
fn dual_prefix(row: &mut [RowSlot]) {
    let (mut p0, mut p1) = (ONE, ZERO);
    for edge in row {
        (edge.p0, edge.p1) = (p0, p1);
        p1 = ladd(lmul(p1, edge.x), lmul(p0, edge.y));
        p0 = lmul(p0, edge.x);
    }
}

#[inline(always)]
fn dual_term(edge: &RowSlot, r0: Lanes, r1: Lanes) -> Lanes {
    ladd(lmul(edge.p1, r0), lmul(edge.p0, r1))
}

struct Workspace {
    // Cross-step node state, the only node arrays carried between steps.
    u: Vec<Lanes>,
    v: Vec<Lanes>,
    s_bar: Vec<Lanes>,
    e_f: Vec<Lanes>,
    g2: Vec<Lanes>,
    chk_prev: Vec<Lanes>,
    phi_prev: Vec<Lanes>,
    ni: Vec<Lanes>,
    hp: Vec<Lanes>,
    // Cross-step check state: the CIM-CAC error average of every row.
    e_m: Vec<Lanes>,
    // Intra-step spins, noise and sums.
    s_tap: Vec<Lanes>,
    s_chk: Vec<Lanes>,
    z_node: Vec<Lanes>,
    agg: Vec<Lanes>,
    gam: Vec<Lanes>,
    frust: Vec<Lanes>,
    // Row products and neighborhood averages needed across the QAM pair mixing pass.
    row_e: Vec<Lanes>,
    phi_row: Vec<Lanes>,
    z_chk: Vec<Lanes>,
    // Trajectory-level modulations.
    bscale: Lanes,
    lscale: Lanes,
    tscale: Lanes,
    cscale: Lanes,
    // Channel constants, initial perturbation and pair terms.
    h: Vec<Lanes>,
    lt: Vec<Lanes>,
    llr: Vec<Lanes>,
    ell: [Vec<Lanes>; 4],
    rms: Lanes,
    short_row: [RowSlot; SHORT_ROW],
    long_row: Vec<RowSlot>,
    cap: Vec<Lanes>,
    tangent: Vec<Lanes>,
    force: Vec<Lanes>,
    channel: Vec<Lanes>,
    pre: Vec<Lanes>,
    jvp: Vec<Lanes>,
    row_a: Vec<Lanes>,
    row_factor: Vec<Lanes>,
    // Terminal u of every trajectory, [s][i] flattened (STATES * K lanes).
    terminal: Vec<Lanes>,
}

impl Workspace {
    fn new(code: &Code) -> Self {
        let (k, n, m) = (code.k, code.n, code.graph.row_w.len());
        let width = code.graph.row_w.iter().copied().max().unwrap_or(0) + 2;
        Self {
            u: vec![ZERO; k],
            v: vec![ZERO; k],
            s_bar: vec![ZERO; k],
            e_f: vec![ZERO; k],
            g2: vec![ZERO; k],
            chk_prev: vec![ZERO; k],
            e_m: vec![ZERO; m],
            phi_prev: vec![ZERO; k],
            ni: vec![ZERO; k],
            hp: vec![ZERO; m],
            s_tap: vec![ONE; k],
            s_chk: vec![ONE; k],
            z_node: vec![ZERO; k],
            agg: vec![ZERO; k],
            gam: vec![ZERO; k],
            frust: vec![ZERO; k],
            row_e: vec![ZERO; m],
            phi_row: vec![ZERO; m],
            z_chk: vec![ZERO; m],
            bscale: ONE,
            lscale: ONE,
            tscale: ONE,
            cscale: ONE,
            h: vec![ZERO; n],
            lt: vec![ZERO; n],
            llr: vec![ZERO; n],
            ell: array::from_fn(|_| vec![ZERO; n / 2]),
            rms: ZERO,
            short_row: [EMPTY_SLOT; SHORT_ROW],
            long_row: if width > SHORT_ROW { vec![EMPTY_SLOT; width] } else { Vec::new() },
            cap: vec![ONE; k],
            tangent: vec![ZERO; k],
            force: vec![ZERO; k],
            channel: vec![ZERO; k],
            pre: vec![ZERO; k],
            jvp: vec![ZERO; k],
            row_a: vec![ZERO; m],
            row_factor: vec![ZERO; m],
            terminal: vec![ZERO; STATES * k],
        }
    }

    // Channel constants of one 8-frame tile: raw LLR, rms_L and the four pair terms.
    // Returns whether the pair terms are usable for every lane of the tile.
    fn prepare(&mut self, code: &Code, llr: &[f32], qam: bool, snr: f32) -> bool {
        let n = code.n;
        self.llr.fill(ZERO);
        self.ell.iter_mut().for_each(|e| e.fill(ZERO));
        for (lane, word) in llr.chunks_exact(n).enumerate() {
            let mut sum = 0.0f32;
            for &v in word {
                sum += v * v;
            }
            self.rms[lane] = (sum / n as f32 + 1e-6).sqrt();
            for (r, &v) in self.llr.iter_mut().zip(word) {
                r[lane] = v;
            }
        }
        if !qam {
            return false;
        }
        let var = 0.5 * ((-LN10_OVER_10 * f64::from(snr)).exp_m1() + 1.0);
        if !(var > 0.0 && var.is_finite()) {
            return false;
        }
        let mut finite = true;
        for (lane, word) in llr.chunks_exact(n).enumerate() {
            for (j, pair) in word.chunks_exact(2).enumerate() {
                let (l0, l1) = (f64::from(pair[0]), f64::from(pair[1]));
                let y = (l1 + 0.4 / var).clamp(-30.0, 30.0);
                let z = 0.5 * (y.exp_m1() + 4.0).max(4.0).sqrt();
                let u = (if l0 >= 0.0 { 1.0 } else { -1.0 }) * (z + (z * z - 1.0).sqrt()).ln();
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

    // Freeze the look-ahead spins and the slope of their soft cap for this step.
    #[inline(always)]
    fn refresh<const CAPPED: bool>(&mut self, k: usize, step: &Step, beta: Lanes, beta_chk: Lanes) {
        for i in 0..k {
            let x = ladd(self.u[i], lscaled(step.eta_nag, self.v[i]));
            self.s_tap[i] = tanh_l(clamp_l(lmul(beta, x), -12.0, 12.0));
            let xc = lmul(beta_chk, x);
            self.s_chk[i] = if CAPPED {
                let cap = ladd(ONE, lscaled(step.inv_ucap, xc.map(f32::abs)));
                self.cap[i] = lmul(cap, cap);
                tanh_l(clamp_l(ldiv(xc, cap), -12.0, 12.0))
            } else {
                self.cap[i] = ONE;
                tanh_l(clamp_l(xc, -12.0, 12.0))
            };
        }
    }

    #[inline(always)]
    fn row_edges(&mut self, cols: &[usize], a_scale: Lanes, lam: Lanes, lam_f: Lanes,
                 parity: Lanes, f_m: Lanes, step: &Step) {
        let d = cols.len();
        let row = if d <= SHORT_ROW { &mut self.short_row[..d] } else { &mut self.long_row[..d] };
        let mut pre = ONE;
        for (edge, &i) in row.iter_mut().zip(cols) {
            edge.x = self.s_chk[i];
            edge.p0 = pre;
            pre = lmul(pre, edge.x);
        }
        let weight = step.w_fe;
        let (lam_f2, fe_scale) = if weight != 0.0 {
            let fe_denom = ladd(ONE, parity).map(|p| p.max(step.eps_fe));
            (lscaled(2.0 * (1.0 - weight), lam_f), ldiv(lscaled(2.0 * weight, lam), fe_denom))
        } else {
            (ZERO, ZERO)
        };
        let power = step.p_chi - 1.0;
        let mut suffix = ONE;
        for (edge, &i) in row.iter_mut().zip(cols).rev() {
            let s = edge.x;
            let a = clamp_l(lmul(a_scale, lmul(edge.p0, suffix)), -0.99999, 0.99999);
            suffix = lmul(suffix, s);
            let at = atanh_l(a);
            let force = if weight != 0.0 {
                ladd(lmul(lam_f2, at), lmul(fe_scale, a))
            } else {
                lmul(lam_f, lscaled(2.0, at))
            };
            edge.x = lmul(s, s);
            let mut chi = lsub(ONE, edge.x);
            if power != 0.0 {
                chi = lmul(chi, chi.map(|x| x.max(1e-12).powf(power)));
            }
            edge.y = lmul(chi, array::from_fn(|l| secant(a[l], at[l])));
            edge.denom = lsub(ONE, lmul(a, a));
            self.agg[i] = ladd(self.agg[i], force);
            self.frust[i] = ladd(self.frust[i], f_m);
        }
        dual_prefix(row);
        let num = lmul(lam, a_scale);
        let num = lmul(num, num);
        let (mut r0, mut r1) = (ONE, ZERO);
        for (edge, &i) in row.iter().zip(cols).rev() {
            let q = dual_term(edge, r0, r1);
            r1 = ladd(lmul(r1, edge.x), lmul(r0, edge.y));
            r0 = lmul(r0, edge.x);
            let g = lmul(ldiv(num, edge.denom.map(|d| d.max(0.02))), q);
            self.gam[i] = ladd(self.gam[i], g);
        }
    }

    // Analytic directional derivative of the exclusion products. One row-local dual
    // scan produces all edge coefficients. Only the node sum survives this pass.
    #[inline(always)]
    fn hvp(&mut self, graph: &Graph) {
        self.jvp.fill(ZERO);
        for (r, cols) in graph.rows().enumerate() {
            let d = cols.len();
            let row = if d <= SHORT_ROW { &mut self.short_row[..d] } else { &mut self.long_row[..d] };
            for (edge, &i) in row.iter_mut().zip(cols) {
                edge.x = self.s_chk[i];
                edge.y = self.tangent[i];
            }
            dual_prefix(row);
            let (mut r0, mut r1) = (ONE, ZERO);
            let (a_scale, factor) = (self.row_a[r], self.row_factor[r]);
            for (edge, &i) in row.iter().zip(cols).rev() {
                let a = clamp_l(lmul(a_scale, lmul(edge.p0, r0)), -0.99999, 0.99999);
                let denom = lsub(ONE, lmul(a, a)).map(|d| d.max(0.04));
                let j = lmul(ldiv(factor, denom), dual_term(edge, r0, r1));
                self.jvp[i] = ladd(self.jvp[i], j);
                r1 = ladd(lmul(r1, edge.x), lmul(r0, edge.y));
                r0 = lmul(r0, edge.x);
            }
        }
    }

    #[inline(always)]
    fn full_step(&mut self, code: &Code, step: &Step, has_ell: bool, kappa_ch: f32, beta_chk: Lanes) {
        let k = code.k;
        let mou = step.mou;
        let use_hvp = step.eta_hvp != 0.0;
        // Fuse the old neighborhood frustration and the row product in one pass.
        for (r, row) in code.graph.rows().enumerate() {
            let (mut e, mut phi) = (ONE, ZERO);
            for &c in row {
                e = lmul(e, self.s_chk[c]);
                phi = ladd(phi, self.phi_prev[c]);
            }
            self.row_e[r] = e;
            self.phi_row[r] = lscaled(1.0 / row.len().max(1) as f32, phi);
            if has_ell && let Some(parity) = &code.parity {
                self.h[parity[r]] = atanh_l(clamp_l(lscaled(step.alpha, e), -0.99995, 0.99995));
            }
        }
        // Information cavity field: the pure check force of the previous step (no channel echo).
        for i in 0..k {
            self.h[code.col_of_spin[i]] = clamp_l(lscaled(step.c_ext_qam, self.chk_prev[i]), -18.0, 18.0);
        }
        if code.n % 2 != 0 { self.lt[code.n - 1] = self.llr[code.n - 1]; }
        // Exact 16-QAM pair likelihoods turn the cavity fields into mixed LLRs.
        for j in 0..code.n / 2 {
            let (c0, c1) = (2 * j, 2 * j + 1);
            if !has_ell {
                self.lt[c0] = self.llr[c0];
                self.lt[c1] = self.llr[c1];
                continue;
            }
            let (h0, h1) = (self.h[c0], self.h[c1]);
            let (e0, e1, e2, e3) = (self.ell[0][j], self.ell[1][j], self.ell[2][j], self.ell[3][j]);
            let lq0: Lanes = array::from_fn(|l| lse2(e0[l] + h1[l], e1[l] - h1[l], e2[l] + h1[l], e3[l] - h1[l]));
            let lq1: Lanes = array::from_fn(|l| lse2(e0[l] + h0[l], e2[l] - h0[l], e1[l] + h0[l], e3[l] - h0[l]));
            self.lt[c0] = ladd(lscaled(1.0 - step.q, self.llr[c0]), lscaled(step.q, lq0));
            self.lt[c1] = ladd(lscaled(1.0 - step.q, self.llr[c1]), lscaled(step.q, lq1));
        }
        self.agg.fill(ZERO);
        self.gam.fill(ZERO);
        self.frust.fill(ZERO);
        for (r, row) in code.graph.rows().enumerate() {
            let sch = match &code.parity {
                Some(parity) => {
                    let lp = ladd(self.lt[parity[r]], lscaled(mou, self.hp[r]));
                    tanh_l(clamp_l(lscaled(0.5, lp), -14.0, 14.0))
                }
                None => ONE,
            };
            let p = lmul(sch, self.row_e[r]);
            let f = lscaled(0.5, lsub(ONE, p));
            let e = self.e_m[r];
            let nb = lmul(ladd(lscaled(step.k_nb_sat, lsub(ONE, f)), lscaled(step.k_nb_unsat, f)), self.phi_row[r]);
            let mut arg = ladd(ladd(lscaled(step.k_cac, lsub(ONE, e)), lscaled(step.k_cac_hp, lsub(e, p))), nb);
            if mou > 0.0 {
                arg = ladd(arg, lmul(lscaled(step.sig_chk, f), self.z_chk[r]));
            }
            let lam = lmul(lscaled(step.lam[r], self.lscale), exp_l(clamp_l(arg, -2.2, 2.2)));
            let lam_f = ldiv(lmul(lam, lsub(ONE, lscaled(step.omega, p))), ladd(ONE, lscaled(step.tau, p)));
            let a = lscaled(step.alpha, sch);
            self.row_edges(row, a, lam, lam_f, p, f, step);
            if use_hvp {
                self.row_a[r] = a;
                self.row_factor[r] = lmul(lscaled(2.0, lam_f), a);
            }
            self.e_m[r] = ladd(lscaled(step.rho_cac, e), lscaled(1.0 - step.rho_cac, p));
            self.hp[r] = lscaled(mou * step.rho_hp, self.hp[r]);
        }
        // All forces now depend only on the frozen old node state. Commit one full update.
        match (use_hvp, step.g_nl != 0.0) {
            (false, false) => self.node_pass::<false, false>(code, step, kappa_ch, beta_chk),
            (false, true) => self.node_pass::<false, true>(code, step, kappa_ch, beta_chk),
            (true, false) => self.node_pass::<true, false>(code, step, kappa_ch, beta_chk),
            (true, true) => self.node_pass::<true, true>(code, step, kappa_ch, beta_chk),
        }
        if use_hvp {
            self.hvp(&code.graph);
            for i in 0..k {
                let echo = lmul(lscaled(step.gamma_hvp_echo, self.gam[i]), self.s_chk[i]);
                let cav = ldiv(lsub(lscaled(step.dscale[i], self.jvp[i]), echo), self.pre[i]);
                let force = ladd(self.force[i], lscaled(step.eta_hvp, clamp_l(cav, -18.0, 18.0)));
                self.integrate(i, step, kappa_ch, self.lt[code.col_of_spin[i]], self.channel[i],
                               force, lmul(self.s_tap[i], self.s_tap[i]), self.phi_prev[i]);
            }
        }
    }

    #[inline(always)]
    fn node_pass<const HVP: bool, const NONLINEAR: bool>(
        &mut self, code: &Code, step: &Step, kappa_ch: f32, beta_chk: Lanes,
    ) {
        let tap_gain = lscaled(step.r_chk, lmul(lscaled(step.gamma_tap, self.tscale), self.bscale));
        let channel_gain = lscaled(step.c_ch, self.cscale);
        for i in 0..code.k {
            let agg = self.agg[i];
            let gam = self.gam[i];
            let phi = ldiv(self.frust[i], [code.d_max[i]; WIDTH]);
            let gtap = lscaled(step.d_tap[i], tap_gain);
            let top = lsub(lscaled(step.dscale[i], agg), lmul(lmul(gtap, gam), self.s_bar[i]));
            let pre = ladd(ONE, lscaled(step.c_pre, gam)).map(|v| v.max(1e-6).sqrt());
            let mut ceff = ldiv(top, pre);
            if NONLINEAR {
                ceff = lsub(ceff, lmul(lscaled(step.g_nl, agg), tanh_l(lscaled(step.c_nl, gam))));
            }
            // CIM-SFC high-pass feedback; e_f is carried to the next step.
            let csfc = ladd(ceff, lscaled(step.k_sfc, lsub(ceff, self.e_f[i])));
            let e_f_n = ladd(lscaled(step.rho_sfc, self.e_f[i]), lscaled(1.0 - step.rho_sfc, ceff));
            // Gate the check force when it reinforces a saturated spin; gate the channel by saturation.
            let st = self.s_tap[i];
            let s2 = lmul(st, st);
            let agree = lmul(st, csfc);
            let kappa: Lanes = array::from_fn(|l| if agree[l] >= 0.0 { step.kappa_gate } else { step.kappa_opp });
            let chk = lmul(lsub(ONE, lmul(kappa, s2)), csfc);
            let lt = self.lt[code.col_of_spin[i]];
            let channel = lmul(lmul(channel_gain, lsub(ONE, lscaled(step.rho_ch, s2))), lt);
            let transverse: Lanes = array::from_fn(|l| (step.eta_tr * st[l]) * (1.0 - 0.99 * s2[l]).sqrt());
            let force = lsub(ladd(ladd(channel, transverse), chk), self.u[i]);
            let s_chk = self.s_chk[i];
            self.s_bar[i] = ladd(lscaled(step.ema, self.s_bar[i]), lscaled(1.0 - step.ema, s_chk));
            self.e_f[i] = e_f_n;
            self.chk_prev[i] = chk;
            self.phi_prev[i] = phi;
            if !HVP {
                self.integrate(i, step, kappa_ch, lt, channel, force, s2, phi);
            } else {
                let direction = ladd(lscaled(step.c_f, force), lscaled(step.c_v, self.v[i]));
                let chi = ladd(lsub(ONE, lmul(s_chk, s_chk)), [step.eps_hvp; WIDTH]);
                let tangent = lscaled(8.0, lmul(lmul(beta_chk, chi), tanh_l(lscaled(0.125, direction))));
                self.tangent[i] = ldiv(tangent, self.cap[i]);
                self.force[i] = force;
                self.pre[i] = pre;
                self.channel[i] = channel;
            }
        }
    }

    #[inline(always)]
    fn integrate(&mut self, i: usize, step: &Step, kappa_ch: f32, lt: Lanes, channel: Lanes,
                 mut force: Lanes, s2: Lanes, phi: Lanes) {
        let mou = step.mou;
        if mou > 0.0 {
            let gate = lt.map(|x| {
                let c = tanh1(kappa_ch * x.abs());
                mou * step.g_low * (1.0 - c * c)
            });
            let rnd = lmul(self.rms, self.z_node[i]);
            self.ni[i] = lscaled(mou, ladd(lscaled(step.rho_ou, self.ni[i]), lmul(lscaled(step.sig_ou, phi), rnd)));
            force = ladd(lsub(force, lmul(channel, gate)), lscaled(step.c_ou * mou, self.ni[i]));
            let level = ladd(ladd([step.sig_base; WIDTH], lscaled(step.sig_frust, phi)), lscaled(step.sig_unc, lsub(ONE, s2)));
            force = ladd(force, lmul(level, rnd));
        } else {
            self.ni[i] = ZERO;
        }
        let g2 = ladd(lscaled(step.rho_rms, self.g2[i]), lmul(lscaled(1.0 - step.rho_rms, force), force));
        let v = ladd(lscaled(step.mu, self.v[i]),
                     ldiv(lscaled(step.dt, force), ladd(ONE, lscaled(step.c_rms, g2)).map(|v| v.max(1e-6).sqrt())));
        self.u[i] = ladd(self.u[i], v);
        self.v[i] = v;
        self.g2[i] = g2;
    }

    #[inline(always)]
    fn trajectory(&mut self, code: &Code, sched: &Schedule, first: usize, s: usize, lanes: usize, has_ell: bool) {
        let k = code.k;
        // Seed is part of the initial condition; subsequent samples use its autonomous PRNG.
        let mut st: [u64; WIDTH] = array::from_fn(|l| stream_state(SEED, (first + l) * STATES + s));
        let d = sched.delta;
        self.bscale = d.map(|dx| (sched.beta_snr * dx).exp());
        self.lscale = d.map(|dx| (sched.lam_snr * dx).exp());
        self.tscale = d.map(|dx| (sched.tap_snr * dx).exp());
        self.cscale = d.map(|dx| (sched.ch_snr * dx).exp());
        let low = |conf: f32| sched.pert_floor + (1.0 - sched.pert_floor) * (1.0 - conf * conf);
        for i in 0..k {
            let r = self.llr[code.col_of_spin[i]];
            self.u[i] = array::from_fn(|l| {
                let eps = if uniform(&mut st[l]) < 0.0 { -1.0 } else { 1.0 };
                let conf = tanh1(sched.kappa0 * r[l].abs());
                sched.c0 * r[l] + sched.sigma_u0 * self.rms[l] * low(conf) * (0.35 + 1.65 * (1.0 - conf)) * eps
            });
        }
        for vel in &mut self.v {
            *vel = array::from_fn(|l| sched.sigma_v0 * self.rms[l] * uniform(&mut st[l]));
        }
        for val in &mut self.e_m {
            *val = array::from_fn(|l| (sched.sigma_em0 * irwin(&mut st[l])).exp().clamp(0.2, 8.0));
        }
        for i in 0..k {
            let r = self.llr[code.col_of_spin[i]];
            self.ni[i] = array::from_fn(|l| sched.sigma_h0 * low(tanh1(sched.kappa0 * r[l].abs())) * irwin(&mut st[l]));
        }
        for r in 0..self.hp.len() {
            let noise: Lanes = array::from_fn(|l| irwin(&mut st[l]));
            self.hp[r] = match &code.parity {
                Some(par) => array::from_fn(|l| {
                    sched.sigma_hp0 * low(tanh1(sched.kappa0 * self.llr[par[r]][l].abs())) * noise[l]
                }),
                None => ZERO,
            };
        }
        self.s_bar.fill(ZERO);
        self.e_f.fill(ZERO);
        self.g2.fill(ZERO);
        self.chk_prev.fill(ZERO);
        self.phi_prev.fill(ZERO);
        for step in &sched.steps {
            if step.mou > 0.0 {
                for z in &mut self.z_node {
                    *z = array::from_fn(|l| if l < lanes { irwin(&mut st[l]) } else { 0.0 });
                }
                for z in &mut self.z_chk {
                    *z = array::from_fn(|l| if l < lanes { irwin(&mut st[l]) } else { 0.0 });
                }
            }
            let beta = lscaled(step.beta, self.bscale);
            let beta_chk = lscaled(step.r_chk, beta);
            if step.inv_ucap == 0.0 {
                self.refresh::<false>(k, step, beta, beta_chk);
            } else {
                self.refresh::<true>(k, step, beta, beta_chk);
            }
            self.full_step(code, step, has_ell, sched.kappa_ch, beta_chk);
        }
        self.terminal[s * k..(s + 1) * k].clone_from_slice(&self.u);
    }

    // The hot path is instantiated once more under AVX2: every inline(always) stage of the
    // trajectory is compiled there with ymm registers (a plain call would stay at the baseline ISA).
    // SAFETY: the caller checks AVX2 support (which includes OS support for YMM registers).
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn trajectory_avx(&mut self, code: &Code, sched: &Schedule, first: usize, s: usize, lanes: usize, has_ell: bool) {
        self.trajectory(code, sched, first, s, lanes, has_ell);
    }

    fn run(&mut self, code: &Code, sched: &Schedule, first: usize, s: usize, lanes: usize, has_ell: bool) {
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: runtime detection includes OS support for YMM registers.
            unsafe { self.trajectory_avx(code, sched, first, s, lanes, has_ell) };
            return;
        }
        self.trajectory(code, sched, first, s, lanes, has_ell);
    }

    // ------------------------------------------------------------ readout
    // Sum of the exact pair log-likelihoods (raw channel sum without 16-QAM terms).
    fn metric(&self, lane: usize, word: &[bool], has_ell: bool) -> f32 {
        let n = word.len();
        if has_ell {
            let mut sum = 0.0f32;
            for j in 0..n / 2 {
                let idx = 2 * usize::from(word[2 * j]) + usize::from(word[2 * j + 1]);
                sum += self.ell[idx][j][lane];
            }
            sum
        } else {
            let mut sum = 0.0f32;
            for i in 0..n {
                sum += self.llr[i][lane] * if word[i] { -1.0 } else { 1.0 };
            }
            sum
        }
    }

    fn unsat(&self, code: &Code, word: &[bool]) -> u32 {
        code.graph.rows()
            .map(|row| row.iter().fold(false, |p, &c| p ^ word[code.col_of_spin[c]]) as u32)
            .sum()
    }

    // Smaller is better: -metric for systematic codes (U = 0 by re-encoding), else 200*U - metric.
    fn energy(&self, code: &Code, lane: usize, word: &[bool], has_ell: bool) -> f32 {
        let metric = self.metric(lane, word, has_ell);
        if code.parity.is_some() { -metric } else { 200.0 * self.unsat(code, word) as f32 - metric }
    }

    // Six hard trajectories and four fixed consensus candidates.
    fn winner(&self, code: &Code, lane: usize, terms: &[Lanes], has_ell: bool, word: &mut [bool], cons: &mut [Vec<Lanes>; 4]) {
        let k = code.k;
        let mut energies = [0.0f32; STATES];
        for (s, e) in energies.iter_mut().enumerate() {
            word_from(code, lane, &terms[s * k..(s + 1) * k], word);
            *e = self.energy(code, lane, word, has_ell);
        }
        let min = energies.iter().copied().fold(f32::INFINITY, f32::min);
        let w25 = energies.map(|e| (-0.25 * (e - min)).exp());
        let w50 = energies.map(|e| (-0.5 * (e - min)).exp());
        let norm = w50.iter().sum::<f32>();
        for i in 0..k {
            let mut acc = [0.0f32; 4];
            for s in 0..STATES {
                let u = terms[s * k + i][lane];
                acc[0] += u;
                acc[1] += w25[s] * u;
                acc[2] += w50[s] * u;
                acc[3] += w50[s] * tanh1(0.5 * u);
            }
            acc[2] /= norm;
            for (c, v) in cons.iter_mut().zip(acc) {
                c[i][lane] = v;
            }
        }
        let mut best = &terms[..k];
        let mut best_e = energies[0];
        for (s, e) in energies.into_iter().enumerate().skip(1) {
            if e < best_e {
                best = &terms[s * k..(s + 1) * k];
                best_e = e;
            }
        }
        for u in cons {
            word_from(code, lane, u, word);
            let e = self.energy(code, lane, word, has_ell);
            if e < best_e {
                best = u;
                best_e = e;
            }
        }
        word_from(code, lane, best, word);
    }
}

struct Readout {
    cons: [Vec<Lanes>; 4],
    word: Vec<bool>,
}

impl Readout {
    fn new(code: &Code) -> Self {
        Self { cons: array::from_fn(|_| vec![ZERO; code.k]), word: vec![false; code.n] }
    }

    fn finalize(&mut self, work: &Workspace, code: &Code, term: &[Lanes], has_ell: bool, out: &mut [u8]) {
        for (lane, frame) in out.chunks_exact_mut(code.n).enumerate() {
            work.winner(code, lane, term, has_ell, &mut self.word, &mut self.cons);
            for (dst, &bit) in frame.iter_mut().zip(&self.word) {
                *dst = u8::from(bit);
            }
        }
    }
}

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

fn snr_offset(n: usize, m: usize, snr: f32) -> Lanes {
    if snr.is_finite() {
        [((snr - SNR_MID[rate_index((n - m) as f64 / n as f64)]) * 0.5).clamp(-2.0, 2.0); WIDTH]
    } else {
        ZERO
    }
}

// A shared counter assigns (tile, trajectory) jobs. The last trajectory of each
// tile consumes its published terminal states and owns that tile's output.
fn run_jobs(code: &Code, sched: &Schedule, input: &[f32], qam: bool, snr: f32, workers: usize, decoded: &mut [u8]) {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let (n, k) = (code.n, code.k);
    let tile_len = n * WIDTH;
    let tiles = input.len().div_ceil(tile_len);
    let jobs = tiles * STATES;
    let mut terminals = vec![ZERO; jobs * k];
    let completed: Vec<AtomicUsize> = (0..tiles).map(|_| AtomicUsize::new(0)).collect();
    let term_base = terminals.as_mut_ptr() as usize;
    let out_base = decoded.as_mut_ptr() as usize;
    let next = AtomicUsize::new(0);
    thread::scope(|scope| {
        let run = || {
            let mut work = Workspace::new(code);
            let mut readout = Readout::new(code);
            let mut prepared = None;
            loop {
                let job = next.fetch_add(1, Ordering::Relaxed);
                if job >= jobs {
                    break;
                }
                let (tile, s) = (job / STATES, job % STATES);
                let start = tile * tile_len;
                let end = input.len().min(start + tile_len);
                let lanes = (end - start) / n;
                let has_ell = match prepared {
                    Some((t, h)) if t == tile => h,
                    _ => {
                        let h = work.prepare(code, &input[start..end], qam, snr);
                        prepared = Some((tile, h));
                        h
                    }
                };
                work.run(code, sched, tile * WIDTH, s, lanes, has_ell);
                // SAFETY: only this job writes its (tile, s) block of terminals.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        work.terminal.as_ptr().add(s * k), (term_base as *mut Lanes).add(job * k), k,
                    );
                }
                // AcqRel publishes each terminal to the tile's final worker.
                if completed[tile].fetch_add(1, Ordering::AcqRel) + 1 == STATES {
                    // SAFETY: all terminal writes for this tile are complete, and this
                    // worker exclusively writes decoded[start..end]. Other tiles are disjoint.
                    let (term, out) = unsafe {
                        (std::slice::from_raw_parts((term_base as *const Lanes).add(tile * STATES * k), STATES * k),
                         std::slice::from_raw_parts_mut((out_base as *mut u8).add(start), end - start))
                    };
                    readout.finalize(&work, code, term, has_ell, out);
                }
            }
        };
        for _ in 1..workers {
            scope.spawn(run);
        }
        run();
    });
}

fn decode(code: &Code, sched: &Schedule, input: &[f32], snr: f32, decoded: &mut [u8]) {
    if input.is_empty() {
        return;
    }
    let n = code.n;
    let tile = n * WIDTH;
    let qam = n % 2 == 0 && snr.is_finite();
    let jobs = input.len().div_ceil(tile) * STATES;
    let workers = std::env::var("QAIA_THREADS").ok().and_then(|s| s.parse::<usize>().ok())
        .unwrap_or_else(|| thread::available_parallelism().map_or(1, usize::from))
        .clamp(1, 32).min(jobs);
    if workers == 1 {
        let mut work = Workspace::new(code);
        let mut readout = Readout::new(code);
        for (i, (llr, out)) in input.chunks(tile).zip(decoded.chunks_mut(tile)).enumerate() {
            let has_ell = work.prepare(code, llr, qam, snr);
            for s in 0..STATES {
                work.run(code, sched, i * WIDTH, s, llr.len() / n, has_ell);
            }
            readout.finalize(&work, code, &work.terminal, has_ell, out);
        }
    } else {
        run_jobs(code, sched, input, qam, snr, workers, decoded);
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
    let code = eliminate(&full);
    let sched = Schedule::new(&decode_bucket(cfg.encoded), &code.graph, snr_offset(n, m, snr));
    let mut decoded = vec![0u8; size];
    decode(&code, &sched, &llr, snr, &mut decoded);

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

// Offline synthetic-panel bridge (omitted from the submitted binary source).
static CONFIGS: [Config; 0] = [];

/// # Safety
/// The caller must supply contiguous buffers of the declared lengths.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qaia_v6_panel(
    n: usize, k: usize, b: usize, stride: usize, snr: f32,
    enc: *const u8, packed: *const i64, llr: *const f32, decoded: *mut u8,
) {
    use std::slice::{from_raw_parts, from_raw_parts_mut};
    let (enc, packed, llr, decoded) = unsafe {
        (from_raw_parts(enc, BUCKET_BYTES), from_raw_parts(packed, (n - k) * stride),
         from_raw_parts(llr, b * n), from_raw_parts_mut(decoded, b * n))
    };
    let rows = packed.chunks_exact(stride)
        .map(|row| row.iter().take_while(|&&c| c < n as i64).map(|&c| c as usize).collect()).collect();
    let code = eliminate(&Graph::from_rows(rows, n));
    let sched = Schedule::new(&decode_bytes(enc), &code.graph, snr_offset(n, n - k, snr));
    decode(&code, &sched, llr, snr, decoded);
}
