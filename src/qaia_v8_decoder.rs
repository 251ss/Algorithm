//! DU-QAIA-V8 (`Apex_Q1_Cof`): six independent trajectories, one synchronous node
//! update in each of 50 steps. Only node and check state survives a step; CSR edges
//! carry topology only. The final codeword is chosen by pair likelihood after
//! re-encoding candidates.  Pure std: runtime AVX2/FMA with a scalar fallback.

use std::array;
use std::io::{self, BufRead, BufReader, BufWriter, Read, Write};
use std::str::FromStr;
use std::thread;

const STEPS: usize = 50;
const STATES: usize = 6;
const WIDTH: usize = 8;
const CURVES: usize = 76;
const SCALARS: usize = 15;
const Q1_WEIGHTS: usize = 16;
const USE_POST: bool = false;
const _: () = assert!(!USE_POST);
const BUCKET_BYTES: usize = CURVES * (STEPS + 4) + 2 * (SCALARS + Q1_WEIGHTS);
const _: () = assert!(BUCKET_BYTES == 4166);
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
    // Index of this schedule in the decompressed 96-bucket bank.
    bucket: usize,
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
// Curve order of train_v16.CURVES (= v6.CURVES + the 25 active Apex curves).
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
const GAMMA_A: usize = 51;
const GAMMA_NB: usize = 52;
const GAMMA_C4: usize = 53;
const GAMMA_TAP_C4: usize = 54;
const LAM_DSB: usize = 55;
const BETA_HARD: usize = 56;
const P_HVP: usize = 57;
const GAMMA_CAV: usize = 58;
const C_EXT_U: usize = 59;
const LOG_MF: usize = 60;
const BETA_PAR: usize = 61;
const K_PAR_CONF: usize = 62;
const K_CHI: usize = 63;
const RHO_ECAC: usize = 64;
const ALPHA_ECAC: usize = 65;
const K_ECAC: usize = 66;
const C_QAM_HVP: usize = 67;
const RHO_Q: usize = 68;
const RHO_C: usize = 69;
const C_TQ: usize = 70;
const C_TMS: usize = 71;
const C_TNB: usize = 72;
const C_TCOF: usize = 73;
const W_OLAM: usize = 74;
const W_OGA: usize = 75;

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

struct Bucket {
    c: [[f32; STEPS]; CURVES],
    s: [f32; SCALARS],
    w: [f32; Q1_WEIGHTS],
}

// One bucket: 76 curves of 50 int8 samples with binary16 origin and scale, then
// 13 V6 scalars, 2 Apex scalars and 16 Q1_Cof weights as binary16 values.
fn decode_bytes(bytes: &[u8]) -> Bucket {
    assert_eq!(bytes.len(), BUCKET_BYTES);
    let half = |at: usize| half_to_f32(u16::from_le_bytes([bytes[at], bytes[at + 1]]));
    let mut b = Bucket { c: [[0.0; STEPS]; CURVES], s: [0.0; SCALARS], w: [0.0; Q1_WEIGHTS] };
    let mut off = 0;
    for curve in &mut b.c {
        let (lo, scale) = (half(off + STEPS), half(off + STEPS + 2));
        for (t, value) in curve.iter_mut().enumerate() {
            *value = lo + scale * bytes[off + t] as f32;
        }
        off += STEPS + 4;
    }
    for value in &mut b.s {
        *value = half(off);
        off += 2;
    }
    for value in &mut b.w {
        *value = half(off);
        off += 2;
    }
    b
}

// ------------------------------------------------------------------ embedded payload
const B85_ALPHABET: &[u8; 85] = b"0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ.-:+=^!/*?&<>()[]{}@%$#";

fn b85_digit(byte: u8) -> u32 {
    B85_ALPHABET.iter().position(|&c| c == byte).expect("invalid embedded Base85") as u32
}

// Decode the padded Base85 text into `out` (four bytes per five characters).
fn b85_bytes(encoded: &str, out: &mut Vec<u8>) {
    let raw = encoded.as_bytes();
    let mut index = 0;
    while index < raw.len() {
        let mut value = 0u64;
        for &byte in &raw[index..index + 5] {
            value = value * 85 + u64::from(b85_digit(byte));
        }
        out.extend_from_slice(&(value as u32).to_be_bytes());
        index += 5;
    }
}

// Minimal RFC 1951 raw-DEFLATE inflater (stored, fixed and dynamic blocks).
struct Bits<'a> {
    data: &'a [u8],
    pos: usize,
    bit: u32,
}

impl Bits<'_> {
    fn take(&mut self, n: u32) -> u32 {
        let mut value = 0u32;
        for i in 0..n {
            let byte = self.data.get(self.pos).copied().expect("truncated deflate stream");
            value |= u32::from((byte >> self.bit) & 1) << i;
            self.bit += 1;
            if self.bit == 8 {
                self.bit = 0;
                self.pos += 1;
            }
        }
        value
    }

    fn align(&mut self) {
        if self.bit != 0 {
            self.bit = 0;
            self.pos += 1;
        }
    }

    fn u16(&mut self) -> usize {
        let lo = self.data.get(self.pos).copied().expect("truncated deflate length") as usize;
        let hi = self.data.get(self.pos + 1).copied().expect("truncated deflate length") as usize;
        self.pos += 2;
        lo | hi << 8
    }
}

// Canonical Huffman decoder: `counts[len]` codes of that length, symbols ordered
// by (length, symbol), exactly the layout produced by the canonical construction.
struct Huff {
    counts: [u16; 16],
    symbols: Vec<u16>,
}

impl Huff {
    fn new(lengths: &[u8]) -> Self {
        let mut counts = [0u16; 16];
        for &len in lengths {
            if len > 0 {
                counts[len as usize] += 1;
            }
        }
        let mut offsets = [0u16; 16];
        for len in 1..15 {
            offsets[len + 1] = offsets[len] + counts[len];
        }
        let mut symbols = vec![0u16; offsets[15] as usize + counts[15] as usize];
        let mut cursor = offsets;
        for (symbol, &len) in lengths.iter().enumerate() {
            if len > 0 {
                symbols[cursor[len as usize] as usize] = symbol as u16;
                cursor[len as usize] += 1;
            }
        }
        Self { counts, symbols }
    }

    fn decode(&self, bits: &mut Bits<'_>) -> u16 {
        let mut code = 0i32;
        let mut first = 0i32;
        let mut index = 0i32;
        for len in 1..16 {
            code |= bits.take(1) as i32;
            let count = i32::from(self.counts[len]);
            if code - first < count {
                return self.symbols[(index + code - first) as usize];
            }
            index += count;
            first = (first + count) << 1;
            code <<= 1;
        }
        panic!("invalid deflate Huffman code")
    }
}

const LEN_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99,
    115, 131, 163, 195, 227, 258,
];
const LEN_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025,
    1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11,
    12, 12, 13, 13,
];

fn inflate(data: &[u8], out: &mut Vec<u8>) -> Result<(), &'static str> {
    let mut bits = Bits { data, pos: 0, bit: 0 };
    loop {
        let last = bits.take(1);
        match bits.take(2) {
            0 => {
                bits.align();
                let len = bits.u16();
                let check = bits.u16();
                if len != (!check & 0xffff) {
                    return Err("bad deflate stored length");
                }
                let start = bits.pos;
                let end = start.checked_add(len).ok_or("deflate stored overflow")?;
                out.extend_from_slice(data.get(start..end).ok_or("truncated deflate stored block")?);
                bits.pos = end;
            }
            1 => {
                let mut lengths = [0u8; 288];
                lengths[..144].fill(8);
                lengths[144..256].fill(9);
                lengths[256..280].fill(7);
                lengths[280..].fill(8);
                let lit = Huff::new(&lengths);
                let dist = Huff::new(&[5u8; 32]);
                inflate_codes(&mut bits, &lit, &dist, out)?;
            }
            2 => {
                let nlit = bits.take(5) as usize + 257;
                let ndist = bits.take(5) as usize + 1;
                let ncode = bits.take(4) as usize + 4;
                let order = [16usize, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];
                let mut code_lengths = [0u8; 19];
                for &slot in order.iter().take(ncode) {
                    code_lengths[slot] = bits.take(3) as u8;
                }
                let code_huff = Huff::new(&code_lengths);
                let mut lengths = vec![0u8; nlit + ndist];
                let mut index = 0;
                while index < lengths.len() {
                    match code_huff.decode(&mut bits) {
                        value @ 0..=15 => {
                            lengths[index] = value as u8;
                            index += 1;
                        }
                        16 => {
                            let previous = *lengths.get(index.wrapping_sub(1)).ok_or("repeat without history")?;
                            let repeat = 3 + bits.take(2) as usize;
                            for _ in 0..repeat {
                                lengths[index] = previous;
                                index += 1;
                            }
                        }
                        17 => {
                            index += 3 + bits.take(3) as usize;
                        }
                        18 => {
                            index += 11 + bits.take(7) as usize;
                        }
                        _ => return Err("bad code length symbol"),
                    }
                    if index > lengths.len() {
                        return Err("code length overrun");
                    }
                }
                let lit = Huff::new(&lengths[..nlit]);
                let dist = Huff::new(&lengths[nlit..]);
                inflate_codes(&mut bits, &lit, &dist, out)?;
            }
            _ => return Err("invalid deflate block type"),
        }
        if last == 1 {
            break;
        }
    }
    Ok(())
}

fn inflate_codes(bits: &mut Bits<'_>, lit: &Huff, dist: &Huff, out: &mut Vec<u8>) -> Result<(), &'static str> {
    loop {
        let symbol = lit.decode(bits);
        match symbol {
            0..=255 => out.push(symbol as u8),
            256 => return Ok(()),
            257..=285 => {
                let slot = (symbol - 257) as usize;
                let length = usize::from(LEN_BASE[slot]) + bits.take(u32::from(LEN_EXTRA[slot])) as usize;
                let dslot = dist.decode(bits) as usize;
                if dslot >= 30 {
                    return Err("bad deflate distance symbol");
                }
                let distance = usize::from(DIST_BASE[dslot]) + bits.take(u32::from(DIST_EXTRA[dslot])) as usize;
                if distance > out.len() {
                    return Err("deflate distance before start");
                }
                for _ in 0..length {
                    out.push(out[out.len() - distance]);
                }
            }
            _ => return Err("bad deflate literal symbol"),
        }
    }
}

fn fnv1a(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for &byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

// Decode the shared payload: Base85 -> raw DEFLATE -> adjacent-bucket byte delta.
fn embedded_bank() -> Vec<u8> {
    assert!(!CONFIGS.is_empty() && !PAYLOAD.is_empty(), "embedded schedule bank is empty");
    let mut packed = Vec::with_capacity(PAYLOAD.len() / 5 * 4);
    b85_bytes(PAYLOAD, &mut packed);
    packed.truncate(PAYLOAD_COMPRESSED);
    let total = CONFIGS.len() * BUCKET_BYTES;
    let mut raw = Vec::with_capacity(total);
    inflate(&packed, &mut raw).expect("embedded payload inflate");
    assert_eq!(raw.len(), total, "embedded payload length");
    for bucket in 1..CONFIGS.len() {
        for index in 0..BUCKET_BYTES {
            let at = bucket * BUCKET_BYTES + index;
            raw[at] = raw[at].wrapping_add(raw[at - BUCKET_BYTES]);
        }
    }
    assert_eq!(fnv1a(&raw), PAYLOAD_CHECK, "embedded payload checksum");
    raw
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
    fn from_rows(rows: &[Vec<usize>], n: usize) -> Self {
        let mut graph = Self { row_ptr: Vec::with_capacity(rows.len() + 1), row_cols: Vec::new(),
                               row_w: Vec::with_capacity(rows.len()), col_deg: vec![0; n] };
        graph.row_ptr.push(0);
        for row in rows {
            graph.row_cols.extend_from_slice(row);
            graph.row_ptr.push(graph.row_cols.len());
            graph.row_w.push(row.len());
            for &c in row {
                graph.col_deg[c] += 1;
            }
        }
        graph
    }

    fn rows(&self) -> impl Iterator<Item = &[usize]> {
        self.row_ptr.windows(2).map(|p| &self.row_cols[p[0]..p[1]])
    }
}

// G elimination: prefer an explicit systematic tail [P | I_M], then any column
// permutation with one unique degree-1 column per row, else fall back to N spins.
struct Code {
    n: usize,
    k: usize,
    graph: Graph,
    col_of_spin: Vec<usize>,
    // Codeword position of the parity column of each row; None on the N-spin path.
    parity: Option<Vec<usize>>,
}

fn systematic(full: &Graph, parity: Vec<usize>) -> Code {
    let n = full.col_deg.len();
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
    let mut graph = Graph::from_rows(&rows, col_of_spin.len());
    // The row-weight schedule uses the full parity-check weight, parity column included.
    graph.row_w = full.row_w.clone();
    Code { n, k: col_of_spin.len(), graph, col_of_spin, parity: Some(parity) }
}

fn eliminate(full: &Graph) -> Code {
    let n = full.col_deg.len();
    let m = full.row_w.len();
    let mut parity = Vec::with_capacity(m);
    // 1. Fast systematic tail: the last M columns form I_M, even if some information
    // column also happens to have column degree one.
    if m < n {
        let k = n - m;
        let tail_ok = (k..n).all(|c| full.col_deg[c] == 1)
            && full.rows().all(|row| row.iter().filter(|&&c| c >= k).count() == 1);
        if tail_ok {
            for row in full.rows() {
                parity.push(row.iter().copied().find(|&c| c >= k).expect("tail column"));
            }
        }
    }
    // 2. General column-permuted [P | I_M]: assign the highest available degree-1
    // column of each row, requiring all choices to be distinct.
    if parity.is_empty() && m > 0 {
        let mut used = vec![false; n];
        let mut chosen = Vec::with_capacity(m);
        for row in full.rows() {
            let candidate = row.iter().copied().filter(|&c| full.col_deg[c] == 1 && !used[c]).max();
            match candidate {
                Some(c) => {
                    used[c] = true;
                    chosen.push(c);
                }
                None => break,
            }
        }
        if chosen.len() == m {
            parity = chosen;
        }
    }
    if parity.len() == m && m > 0 {
        systematic(full, parity)
    } else {
        // 3. No independent degree-1 parity columns: all N nodes are spins.
        Code { n, k: n, graph: full.clone(), col_of_spin: (0..n).collect(), parity: None }
    }
}

// Exact probe_t34.cycles() log-features from a sparse graph, O(M * rw^2) time and
// O(M + K + E) memory; never constructs a dense M x K matrix.
fn cycles(graph: &Graph) -> (Vec<f32>, Vec<f32>) {
    let m = graph.row_w.len();
    let k = graph.col_deg.len();
    let mut col_rows: Vec<Vec<usize>> = vec![Vec::new(); k];
    for (r, row) in graph.rows().enumerate() {
        for &c in row {
            col_rows[c].push(r);
        }
    }
    // c4_check[r]: sum over other rows s of C(|row_r & row_s|, 2).
    let mut c4_check = vec![0u64; m];
    let mut counts = vec![0u32; m];
    let mut touched = Vec::new();
    for (r, row) in graph.rows().enumerate() {
        for &c in row {
            for &s in &col_rows[c] {
                if s != r {
                    if counts[s] == 0 {
                        touched.push(s);
                    }
                    counts[s] += 1;
                }
            }
        }
        for &s in &touched {
            let common = u64::from(counts[s]);
            c4_check[r] += common * (common - 1) / 2;
            counts[s] = 0;
        }
        touched.clear();
    }
    // c4_node[c]: 0.5 * sum over ordered row pairs containing c of (common - 1).
    let mut c4_node = vec![0u64; k];
    for (c, rows) in col_rows.iter().enumerate() {
        let d = rows.len();
        if d < 2 {
            continue;
        }
        let mut sum = 0u64;
        for i in 0..d {
            for j in 0..d {
                if i != j {
                    sum += common_rows(graph, rows[i], rows[j]) as u64 - 1;
                }
            }
        }
        c4_node[c] = sum / 2;
    }
    let log_m = c4_check.into_iter()
        .map(|count| ((1.0 + count as f64).ln() / 3.0) as f32)
        .collect();
    let log_i = c4_node.into_iter()
        .map(|count| ((1.0 + count as f64).ln() / 4.0) as f32)
        .collect();
    (log_m, log_i)
}

fn common_rows(graph: &Graph, a: usize, b: usize) -> usize {
    let (mut x, mut y) = (graph.row_ptr[a], graph.row_ptr[b]);
    let (x_end, y_end) = (graph.row_ptr[a + 1], graph.row_ptr[b + 1]);
    let mut common = 0;
    while x < x_end && y < y_end {
        match graph.row_cols[x].cmp(&graph.row_cols[y]) {
            std::cmp::Ordering::Less => x += 1,
            std::cmp::Ordering::Greater => y += 1,
            std::cmp::Ordering::Equal => {
                common += 1;
                x += 1;
                y += 1;
            }
        }
    }
    common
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
    Ok(Graph::from_rows(&rows, n))
}

fn snr_offset(n: usize, m: usize, snr: f32) -> Lanes {
    if snr.is_finite() {
        [((snr - SNR_MID[rate_index((n - m) as f64 / n as f64)]) * 0.5).clamp(-2.0, 2.0); WIDTH]
    } else {
        ZERO
    }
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

#[inline(always)]
fn tanh_scalar(x: f32) -> f32 {
    x.tanh()
}

// tanh(x) through the native exp_m1: -exp_m1(-2|x|) / (exp_m1(-2|x|) + 2), sign of x.
#[inline(always)]
fn tanh1(x: f32) -> f32 {
    let e = (-2.0 * x.abs()).exp_m1();
    (e / (e + 2.0)).copysign(x)
}

#[cfg(target_arch = "x86_64")]
mod simd {
    // Every function here is `unsafe fn` guarded by the runtime AVX2/FMA check in
    // `Workspace::run`; the intrinsic calls inherit that caller contract.
    #![allow(unsafe_op_in_unsafe_fn)]
    use super::{Lanes, WIDTH};

    #[inline(always)]
    unsafe fn pade(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
        use std::arch::x86_64::*;
        let x2 = _mm256_mul_ps(x, x);
        let p = _mm256_fmadd_ps(
            _mm256_fmadd_ps(_mm256_fmadd_ps(x2, _mm256_set1_ps(1.0), _mm256_set1_ps(378.0)), x2, _mm256_set1_ps(17325.0)),
            x2, _mm256_set1_ps(135135.0));
        let q = _mm256_fmadd_ps(
            _mm256_fmadd_ps(_mm256_fmadd_ps(x2, _mm256_set1_ps(4.0), _mm256_set1_ps(450.0)), x2, _mm256_set1_ps(8910.0)),
            x2, _mm256_set1_ps(19305.0));
        _mm256_mul_ps(_mm256_div_ps(_mm256_mul_ps(x, p), q), _mm256_set1_ps(1.0 / 7.0))
    }

    #[inline(always)]
    pub(super) unsafe fn tanh8(x: Lanes) -> Lanes {
        use std::arch::x86_64::*;
        let mut v = _mm256_loadu_ps(x.as_ptr());
        let hi = _mm256_set1_ps(12.0);
        v = _mm256_min_ps(_mm256_max_ps(v, _mm256_sub_ps(_mm256_setzero_ps(), hi)), hi);
        v = _mm256_mul_ps(v, _mm256_set1_ps(0.125));
        let mut t = pade(v);
        for _ in 0..3 {
            let t2 = _mm256_mul_ps(t, t);
            t = _mm256_div_ps(_mm256_add_ps(t, t), _mm256_add_ps(_mm256_set1_ps(1.0), t2));
        }
        let mut out = [0.0f32; WIDTH];
        _mm256_storeu_ps(out.as_mut_ptr(), t);
        out
    }

    #[inline(always)]
    pub(super) unsafe fn exp8(x: Lanes) -> Lanes {
        use std::arch::x86_64::*;
        let mut v = _mm256_loadu_ps(x.as_ptr());
        v = _mm256_min_ps(_mm256_max_ps(v, _mm256_set1_ps(-30.0)), _mm256_set1_ps(30.0));
        let n = _mm256_round_ps(_mm256_mul_ps(v, _mm256_set1_ps(1.4426950408889634)), 0x08);
        let mut r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693145751953125), v);
        r = _mm256_fnmadd_ps(n, _mm256_set1_ps(1.428606765330187e-6), r);
        let mut p = _mm256_set1_ps(1.0 / 5040.0);
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0 / 720.0));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0 / 120.0));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0 / 24.0));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0 / 6.0));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0));
        let ni = _mm256_cvtps_epi32(n);
        let bits = _mm256_slli_epi32(_mm256_add_epi32(ni, _mm256_set1_epi32(127)), 23);
        let outv = _mm256_mul_ps(p, _mm256_castsi256_ps(bits));
        let mut out = [0.0f32; WIDTH];
        _mm256_storeu_ps(out.as_mut_ptr(), outv);
        out
    }

    #[inline(always)]
    pub(super) unsafe fn ln8(x: Lanes) -> Lanes {
        use std::arch::x86_64::*;
        let v = _mm256_max_ps(_mm256_loadu_ps(x.as_ptr()), _mm256_set1_ps(1e-30));
        let bits = _mm256_castps_si256(v);
        let mut e = _mm256_sub_epi32(_mm256_srli_epi32(bits, 23), _mm256_set1_epi32(127));
        let mut m = _mm256_castsi256_ps(_mm256_or_si256(
            _mm256_and_si256(bits, _mm256_set1_epi32(0x007FFFFF)), _mm256_set1_epi32(0x3F800000)));
        let gt = _mm256_cmp_ps(m, _mm256_set1_ps(1.4142135), _CMP_GT_OQ);
        m = _mm256_blendv_ps(m, _mm256_mul_ps(m, _mm256_set1_ps(0.5)), gt);
        e = _mm256_add_epi32(e, _mm256_and_si256(_mm256_castps_si256(gt), _mm256_set1_epi32(1)));
        let z = _mm256_div_ps(_mm256_sub_ps(m, _mm256_set1_ps(1.0)), _mm256_add_ps(m, _mm256_set1_ps(1.0)));
        let z2 = _mm256_mul_ps(z, z);
        let mut p = _mm256_set1_ps(1.0 / 11.0);
        p = _mm256_fmadd_ps(p, z2, _mm256_set1_ps(1.0 / 9.0));
        p = _mm256_fmadd_ps(p, z2, _mm256_set1_ps(1.0 / 7.0));
        p = _mm256_fmadd_ps(p, z2, _mm256_set1_ps(1.0 / 5.0));
        p = _mm256_fmadd_ps(p, z2, _mm256_set1_ps(1.0 / 3.0));
        p = _mm256_fmadd_ps(p, z2, _mm256_set1_ps(1.0));
        let lnm = _mm256_mul_ps(_mm256_mul_ps(z, p), _mm256_set1_ps(2.0));
        let ef = _mm256_cvtepi32_ps(e);
        let outv = _mm256_fmadd_ps(ef, _mm256_set1_ps(0.693145751953125),
            _mm256_fmadd_ps(ef, _mm256_set1_ps(1.428606765330187e-6), lnm));
        let mut out = [0.0f32; WIDTH];
        _mm256_storeu_ps(out.as_mut_ptr(), outv);
        out
    }

    #[inline(always)]
    pub(super) fn atanh8(x: Lanes) -> Lanes {
        let v = super::clamp_l(x, -0.999999, 0.999999);
        let ratio = super::ldiv(super::ladd(ONE, v), super::ladd(ONE, v.map(|a| -a)));
        super::lscaled(0.5, unsafe { ln8(ratio) })
    }

    use super::ONE;
}

trait Math: Copy {
    fn tanh(x: Lanes) -> Lanes;
    fn exp(x: Lanes) -> Lanes;
    fn ln(x: Lanes) -> Lanes;
    fn atanh(x: Lanes) -> Lanes {
        let v = clamp_l(x, -0.999999, 0.999999);
        lscaled(0.5, Self::ln(ldiv(ladd(ONE, v), ladd(ONE, v.map(|a| -a)))))
    }
    // Must be `inline(always)`: this default body calls `Self::exp`/`Self::ln`, which for
    // `AvxMath` are AVX2/FMA intrinsics.  Left out of line it is codegen'd without the
    // caller's target features, turning every vector transcendental into an outlined call.
    #[inline(always)]
    fn lse2(a0: Lanes, a1: Lanes, b0: Lanes, b1: Lanes) -> Lanes {
        let ma = array::from_fn(|i| a0[i].max(a1[i]));
        let mb = array::from_fn(|i| b0[i].max(b1[i]));
        let x = array::from_fn(|i| a0[i].min(a1[i]) - ma[i]);
        let y = array::from_fn(|i| b0[i].min(b1[i]) - mb[i]);
        let num = ladd(ONE, Self::exp(x));
        let den = ladd(ONE, Self::exp(y));
        ladd(lsub(ma, mb), Self::ln(ldiv(num, den)))
    }
}

#[derive(Clone, Copy)]
struct ScalarMath;

impl Math for ScalarMath {
    #[inline(always)]
    fn tanh(x: Lanes) -> Lanes {
        x.map(tanh_scalar)
    }
    #[inline(always)]
    fn exp(x: Lanes) -> Lanes {
        x.map(f32::exp)
    }
    #[inline(always)]
    fn ln(x: Lanes) -> Lanes {
        x.map(f32::ln)
    }
}

#[derive(Clone, Copy)]
struct AvxMath;

impl Math for AvxMath {
    #[inline(always)]
    fn tanh(x: Lanes) -> Lanes {
        #[cfg(target_arch = "x86_64")]
        {
            unsafe { simd::tanh8(x) }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            x.map(tanh_scalar)
        }
    }
    #[inline(always)]
    fn exp(x: Lanes) -> Lanes {
        #[cfg(target_arch = "x86_64")]
        {
            unsafe { simd::exp8(x) }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            x.map(f32::exp)
        }
    }
    #[inline(always)]
    fn ln(x: Lanes) -> Lanes {
        #[cfg(target_arch = "x86_64")]
        {
            unsafe { simd::ln8(x) }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            x.map(f32::ln)
        }
    }
    #[inline(always)]
    fn atanh(x: Lanes) -> Lanes {
        #[cfg(target_arch = "x86_64")]
        {
            simd::atanh8(x)
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let v = clamp_l(x, -0.999999, 0.999999);
            lscaled(0.5, Self::ln(ldiv(ladd(ONE, v), ladd(ONE, v.map(|a| -a)))))
        }
    }
}

// ------------------------------------------------------------------ decoder
struct Step {
    beta: f32,
    delta_chk: f32,
    eta_nag: f32,
    mu: f32,
    dt: f32,
    c_ch: f32,
    alpha: f32,
    lambda0: f32,
    eta_rw: f32,
    gamma_deg: f32,
    gamma_tap: f32,
    gamma_tap_deg: f32,
    c_pre: f32,
    ema: f32,
    q_qam: f32,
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
    gamma_a: f32,
    gamma_nb: f32,
    gamma_c4: f32,
    gamma_tap_c4: f32,
    lam_dsb: f32,
    beta_hard: f32,
    p_hvp: f32,
    gamma_cav: f32,
    c_ext_u: f32,
    log_mf: f32,
    beta_par: f32,
    k_par_conf: f32,
    k_chi: f32,
    rho_ecac: f32,
    alpha_ecac: f32,
    k_ecac: f32,
    c_qam_hvp: f32,
    rho_q: f32,
    rho_c: f32,
    c_tq: f32,
    c_tms: f32,
    c_tnb: f32,
    c_tcof: f32,
    w_olam: f32,
    w_oga: f32,
    mou: f32,
}

impl Step {
    fn new(b: &Bucket, t: usize) -> Self {
        let c = |i: usize| b.c[i][t];
        Self {
            beta: c(BETA), delta_chk: c(DELTA_CHK), eta_nag: c(ETA_NAG), mu: c(MU), dt: c(DT),
            c_ch: c(C_CH), alpha: c(ALPHA), lambda0: c(LAMBDA0), eta_rw: c(ETA_RW),
            gamma_deg: c(GAMMA_DEG), gamma_tap: c(GAMMA_TAP), gamma_tap_deg: c(GAMMA_TAP_DEG),
            c_pre: c(C_PRE), ema: c(EMA), q_qam: c(Q_QAM), c_ext_qam: c(C_EXT_QAM),
            k_sfc: c(K_SFC), rho_sfc: c(RHO_SFC), c_rms: c(C_RMS), rho_rms: c(RHO_RMS),
            omega: c(OMEGA), tau: c(TAU), eta_tr: c(ETA_TR), kappa_gate: c(KAPPA_GATE),
            kappa_opp: c(KAPPA_OPP), rho_ch: c(RHO_CH), rho_cac: c(RHO_CAC), k_cac: c(K_CAC),
            k_cac_hp: c(K_CAC_HP), sig_base: c(SIG_BASE), sig_frust: c(SIG_FRUST),
            sig_unc: c(SIG_UNC), sig_chk: c(SIG_CHK), k_nb_sat: c(K_NB_SAT),
            k_nb_unsat: c(K_NB_UNSAT), g_low: c(G_LOW), rho_ou: c(RHO_OU), sig_ou: c(SIG_OU),
            c_ou: c(C_OU), rho_hp: c(RHO_HP), eta_hvp: c(ETA_HVP), c_f: c(C_F), c_v: c(C_V),
            eps_hvp: c(EPS_HVP), gamma_hvp_echo: c(GAMMA_HVP_ECHO), inv_ucap: c(INV_UCAP),
            w_fe: c(W_FE), eps_fe: c(EPS_FE), p_chi: c(P_CHI), g_nl: c(G_NL), c_nl: c(C_NL),
            gamma_a: c(GAMMA_A), gamma_nb: c(GAMMA_NB), gamma_c4: c(GAMMA_C4),
            gamma_tap_c4: c(GAMMA_TAP_C4), lam_dsb: c(LAM_DSB), beta_hard: c(BETA_HARD),
            p_hvp: c(P_HVP), gamma_cav: c(GAMMA_CAV), c_ext_u: c(C_EXT_U), log_mf: c(LOG_MF),
            beta_par: c(BETA_PAR), k_par_conf: c(K_PAR_CONF), k_chi: c(K_CHI),
            rho_ecac: c(RHO_ECAC), alpha_ecac: c(ALPHA_ECAC), k_ecac: c(K_ECAC),
            c_qam_hvp: c(C_QAM_HVP), rho_q: c(RHO_Q), rho_c: c(RHO_C), c_tq: c(C_TQ),
            c_tms: c(C_TMS), c_tnb: c(C_TNB), c_tcof: c(C_TCOF), w_olam: c(W_OLAM),
            w_oga: c(W_OGA),
            mou: ((38.0 - t as f32) / 8.0).clamp(0.0, 1.0),
        }
    }
}

struct Weights {
    w_cc: f32, w_cq: f32, w_cd: f32, w_cp: f32, w_ce: f32, w_cf: f32, w_c4: f32, b_c: f32,
    w_qq: f32, w_qs: f32, w_qn: f32, w_qc: f32, w_qp: f32, w_qu: f32, w_ql: f32, w_qf: f32,
}

struct Schedule {
    steps: Vec<Step>,
    lam0: Vec<f32>,
    lc4_m: Vec<f32>,
    ds: Vec<f32>,
    dts: Vec<f32>,
    rchk: [f32; STEPS],
    mf: [f32; STEPS],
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
    a_div: f32,
    sigma_q0: f32,
    qw: Weights,
    delta: Lanes,
}

impl Schedule {
    fn new(b: &Bucket, code: &Code, lc4_m: &[f32], lc4_i: &[f32], delta: Lanes) -> Self {
        let m = code.graph.row_w.len();
        let k = code.k;
        let steps: Vec<Step> = (0..STEPS).map(|t| Step::new(b, t)).collect();
        let log_d: Vec<f32> = code.graph.col_deg.iter()
            .map(|&d| (d.max(1) as f64).ln() as f32)
            .collect();
        let mut lam0 = vec![0.0f32; STEPS * m];
        let mut ds = vec![0.0f32; STEPS * k];
        let mut dts = vec![0.0f32; STEPS * k];
        let mut rchk = [0.0f32; STEPS];
        let mut mf = [0.0f32; STEPS];
        for (t, step) in steps.iter().enumerate() {
            rchk[t] = step.delta_chk.exp();
            mf[t] = step.log_mf.exp();
            for r in 0..m {
                let w = code.graph.row_w[r] as f32 - 7.0;
                lam0[t * m + r] = step.lambda0 * (step.eta_rw * w - step.gamma_c4 * lc4_m[r]).exp();
            }
            for i in 0..k {
                ds[t * k + i] = (-step.gamma_deg * log_d[i]).exp();
                dts[t * k + i] = (-step.gamma_tap_deg * log_d[i] + step.gamma_tap_c4 * lc4_i[i]).exp();
            }
        }
        let s = &b.s;
        let w = &b.w;
        Self {
            steps, lam0, lc4_m: lc4_m.to_vec(), ds, dts, rchk, mf,
            c0: s[0], sigma_u0: s[1], sigma_v0: s[2], kappa0: s[3], pert_floor: s[4],
            beta_snr: s[5], lam_snr: s[6], tap_snr: s[7], ch_snr: s[8], sigma_em0: s[9],
            sigma_h0: s[10], sigma_hp0: s[11], kappa_ch: s[12], a_div: s[13], sigma_q0: s[14],
            qw: Weights {
                w_cc: w[0], w_cq: w[1], w_cd: w[2], w_cp: w[3], w_ce: w[4], w_cf: w[5],
                w_c4: w[6], b_c: w[7], w_qq: w[8], w_qs: w[9], w_qn: w[10], w_qc: w[11],
                w_qp: w[12], w_qu: w[13], w_ql: w[14], w_qf: w[15],
            },
            delta,
        }
    }
}

// Row-local dual-number scratch. The hot interpreter allocates one of these per
// worker; it is O(max row weight), never O(E).
struct RowScratch {
    x: Vec<Lanes>,
    y: Vec<Lanes>,
    out: Vec<Lanes>,
    f: Vec<Lanes>,
    cof: Vec<Lanes>,
    aa: Vec<Lanes>,
    den: Vec<Lanes>,
    hard: Vec<Lanes>,
    p0: Vec<Lanes>,
    p1: Vec<Lanes>,
    s0: Vec<Lanes>,
    s1: Vec<Lanes>,
}

impl RowScratch {
    fn new(width: usize) -> Self {
        let span = width + 1;
        Self {
            x: vec![ZERO; width], y: vec![ZERO; width], out: vec![ZERO; width],
            f: vec![ZERO; width], cof: vec![ZERO; width], aa: vec![ZERO; width],
            den: vec![ZERO; width], hard: vec![ZERO; width],
            p0: vec![ONE; span], p1: vec![ZERO; span], s0: vec![ONE; span], s1: vec![ZERO; span],
        }
    }

    // dual_excluding_with_full over the first `w` lanes: out[i] and the full product.
    #[inline(always)]
    fn dual(&mut self, w: usize) -> Lanes {
        self.p0[0] = ONE;
        self.p1[0] = ZERO;
        for j in 0..w {
            let (p0, p1) = (self.p0[j], self.p1[j]);
            self.p1[j + 1] = ladd(lmul(p1, self.x[j]), lmul(p0, self.y[j]));
            self.p0[j + 1] = lmul(p0, self.x[j]);
        }
        self.s0[w] = ONE;
        self.s1[w] = ZERO;
        for j in (0..w).rev() {
            let (s0, s1) = (self.s0[j + 1], self.s1[j + 1]);
            self.s1[j] = ladd(lmul(s1, self.x[j]), lmul(s0, self.y[j]));
            self.s0[j] = lmul(s0, self.x[j]);
        }
        for i in 0..w {
            self.out[i] = ladd(lmul(self.p1[i], self.s0[i + 1]), lmul(self.p0[i], self.s1[i + 1]));
        }
        self.p1[w]
    }

    // out[i] = product of hard[j] for j != i, with no division (zeros are safe).
    #[inline(always)]
    fn exclusive_hard(&mut self, w: usize) {
        self.p0[0] = ONE;
        for j in 0..w {
            let previous = self.p0[j];
            self.p0[j + 1] = lmul(previous, self.hard[j]);
        }
        self.s0[w] = ONE;
        for j in (0..w).rev() {
            let next = self.s0[j + 1];
            self.s0[j] = lmul(next, self.hard[j]);
        }
        for i in 0..w {
            self.out[i] = lmul(self.p0[i], self.s0[i + 1]);
        }
    }
}

struct Workspace {
    // Cross-step node state.
    u: Vec<Lanes>,
    v: Vec<Lanes>,
    avg: Vec<Lanes>,
    ef: Vec<Lanes>,
    g2: Vec<Lanes>,
    prev: Vec<Lanes>,
    phi_prev: Vec<Lanes>,
    ni: Vec<Lanes>,
    le: Vec<Lanes>,
    q: Vec<Lanes>,
    qprev: Vec<Lanes>,
    // Cross-step check state.
    em: Vec<Lanes>,
    hp: Vec<Lanes>,
    c: Vec<Lanes>,
    // Intra-step node scratch.
    spin: Vec<Lanes>,
    chk: Vec<Lanes>,
    cap2: Vec<Lanes>,
    xh: Vec<Lanes>,
    tangent: Vec<Lanes>,
    force: Vec<Lanes>,
    channel: Vec<Lanes>,
    pre: Vec<Lanes>,
    node_scale: Vec<Lanes>,
    dir: Vec<Lanes>,
    dirbase: Vec<Lanes>,
    ms: Vec<Lanes>,
    mn: Vec<Lanes>,
    mc: Vec<Lanes>,
    agg: Vec<Lanes>,
    gam: Vec<Lanes>,
    frust: Vec<Lanes>,
    z_node: Vec<Lanes>,
    // Row-level scalars of the current step, O(M), used by the HVP row rescan.
    row_lam: Vec<Lanes>,
    row_lamf: Vec<Lanes>,
    row_ascale: Vec<Lanes>,
    row_ga: Vec<Lanes>,
    row_parity: Vec<Lanes>,
    row_sch: Vec<Lanes>,
    // Channel constants of one 8-frame tile.
    h: Vec<Lanes>,
    lt: Vec<Lanes>,
    llr: Vec<Lanes>,
    ell: [Vec<Lanes>; 4],
    jpair: Vec<Lanes>,
    rms: Lanes,
    bscale: Lanes,
    lscale: Lanes,
    tscale: Lanes,
    cscale: Lanes,
    z_chk: Vec<Lanes>,
    jvp: Vec<Lanes>,
    scratch: RowScratch,
    terminal: Vec<Lanes>,
}

impl Workspace {
    fn new(code: &Code) -> Self {
        let (k, n, m) = (code.k, code.n, code.graph.row_w.len());
        let width = code.graph.row_w.iter().copied().max().unwrap_or(0).max(1);
        Self {
            u: vec![ZERO; k], v: vec![ZERO; k], avg: vec![ZERO; k], ef: vec![ZERO; k],
            g2: vec![ZERO; k], prev: vec![ZERO; k], phi_prev: vec![ZERO; k], ni: vec![ZERO; k],
            le: vec![ZERO; k], q: vec![ZERO; k], qprev: vec![ZERO; k],
            em: vec![ZERO; m], hp: vec![ZERO; m], c: vec![ZERO; m],
            spin: vec![ZERO; k], chk: vec![ZERO; k], cap2: vec![ONE; k], xh: vec![ZERO; k],
            tangent: vec![ZERO; k], force: vec![ZERO; k], channel: vec![ZERO; k],
            pre: vec![ONE; k], node_scale: vec![ZERO; k], dir: vec![ZERO; k],
            dirbase: vec![ZERO; k], ms: vec![ZERO; k], mn: vec![ZERO; k], mc: vec![ZERO; k],
            agg: vec![ZERO; k], gam: vec![ZERO; k], frust: vec![ZERO; k], z_node: vec![ZERO; k],
            row_lam: vec![ZERO; m], row_lamf: vec![ZERO; m], row_ascale: vec![ZERO; m],
            row_ga: vec![ONE; m], row_parity: vec![ZERO; m], row_sch: vec![ONE; m],
            h: vec![ZERO; n], lt: vec![ZERO; n], llr: vec![ZERO; n],
            ell: array::from_fn(|_| vec![ZERO; n / 2]),
            jpair: vec![ZERO; k], rms: ZERO,
            bscale: ONE, lscale: ONE, tscale: ONE, cscale: ONE,
            z_chk: vec![ZERO; m], jvp: vec![ZERO; k],
            scratch: RowScratch::new(width),
            terminal: vec![ZERO; STATES * k],
        }
    }

    // Channel constants of one 8-frame tile plus the fixed QAM partner tangents.
    fn prepare(&mut self, code: &Code, llr: &[f32], qam: bool, snr: f32) -> bool {
        let n = code.n;
        self.llr.fill(ZERO);
        self.ell.iter_mut().for_each(|e| e.fill(ZERO));
        self.jpair.fill(ZERO);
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
        for i in 0..code.k {
            let pair = i / 2;
            for lane in 0..WIDTH {
                let (a, b, c, d) = (self.ell[0][pair][lane], self.ell[1][pair][lane],
                                    self.ell[2][pair][lane], self.ell[3][pair][lane]);
                self.jpair[i][lane] = tanh_scalar(0.25 * ((a - b) - c + d));
            }
        }
        finite
    }

    fn init(&mut self, code: &Code, sched: &Schedule, lanes: usize, st: &mut [u64; WIDTH]) {
        let _ = lanes;
        let k = code.k;
        let d = sched.delta;
        self.bscale = d.map(|dx| (sched.beta_snr * dx).exp());
        self.lscale = d.map(|dx| (sched.lam_snr * dx).exp());
        self.tscale = d.map(|dx| (sched.tap_snr * dx).exp());
        self.cscale = d.map(|dx| (sched.ch_snr * dx).exp());
        let mut u_scale = [0.0f32; WIDTH];
        for lane in 0..WIDTH {
            u_scale[lane] = (sched.a_div * uniform(&mut st[lane])).exp();
        }
        for i in 0..k {
            let r = self.llr[code.col_of_spin[i]];
            for lane in 0..WIDTH {
                let conf = tanh_scalar(sched.kappa0 * r[lane].abs());
                let low = sched.pert_floor + (1.0 - sched.pert_floor) * (1.0 - conf * conf);
                let eps = if uniform(&mut st[lane]) < 0.0 { -1.0 } else { 1.0 };
                self.u[i][lane] = sched.c0 * r[lane]
                    + sched.sigma_u0 * u_scale[lane] * self.rms[lane] * low
                        * (0.35 + 1.65 * (1.0 - conf)) * eps;
                self.q[i][lane] = sched.sigma_q0 * uniform(&mut st[lane]);
            }
        }
        for i in 0..k {
            for lane in 0..WIDTH {
                self.v[i][lane] = sched.sigma_v0 * self.rms[lane] * uniform(&mut st[lane]);
            }
        }
        for r in 0..self.em.len() {
            for lane in 0..WIDTH {
                self.em[r][lane] = (sched.sigma_em0 * u_scale[lane] * irwin(&mut st[lane]))
                    .exp().clamp(0.2, 8.0);
            }
        }
        for i in 0..k {
            let r = self.llr[code.col_of_spin[i]];
            for lane in 0..WIDTH {
                let conf = tanh_scalar(sched.kappa0 * r[lane].abs());
                let low = sched.pert_floor + (1.0 - sched.pert_floor) * (1.0 - conf * conf);
                self.ni[i][lane] = sched.sigma_h0 * low * irwin(&mut st[lane]);
            }
        }
        for r in 0..self.hp.len() {
            match &code.parity {
                Some(parity) => {
                    let lp = self.llr[parity[r]];
                    for lane in 0..WIDTH {
                        let conf = tanh_scalar(sched.kappa0 * lp[lane].abs());
                        let low = sched.pert_floor + (1.0 - sched.pert_floor) * (1.0 - conf * conf);
                        self.hp[r][lane] = sched.sigma_hp0 * u_scale[lane] * low * irwin(&mut st[lane]);
                    }
                }
                None => {
                    for lane in 0..WIDTH {
                        irwin(&mut st[lane]);
                    }
                    self.hp[r] = ZERO;
                }
            }
        }
        self.avg.fill(ZERO);
        self.ef.fill(ZERO);
        self.g2.fill(ZERO);
        self.prev.fill(ZERO);
        self.phi_prev.fill(ZERO);
        self.le.fill(ZERO);
        self.c.fill(ZERO);
        self.qprev.fill(ZERO);
    }

    // One synchronous update. Every force below reads only the frozen old state.
    #[inline(always)]
    fn step<M: Math>(&mut self, code: &Code, sched: &Schedule, t: usize, has_ell: bool) {
        let step = &sched.steps[t];
        let (k, n) = (code.k, code.n);
        let m = code.graph.row_w.len();
        let mou = step.mou;
        let rchk = sched.rchk[t];
        let mf = sched.mf[t];
        let beta = lmul(self.bscale, [step.beta; WIDTH]);
        let beta_chk = lmul(beta, [rchk; WIDTH]);
        for i in 0..k {
            let u = self.u[i];
            let v = self.v[i];
            let inv_d = 1.0 / code.graph.col_deg[i].max(1) as f32;
            let xb = ladd(u, lscaled(step.eta_nag, v));
            let x = lmul(beta, xb);
            let xc = lmul(beta_chk, lsub(xb, lscaled(step.gamma_cav * inv_d, self.prev[i])));
            let capd = ladd(ONE, lmul([step.inv_ucap; WIDTH], xc.map(f32::abs)));
            let cap2 = lmul(capd, capd);
            self.cap2[i] = cap2;
            self.xh[i] = xc;
            self.spin[i] = M::tanh(clamp_l(x, -12.0, 12.0));
            self.chk[i] = M::tanh(clamp_l(ldiv(xc, capd), -12.0, 12.0));
        }
        for i in 0..k {
            let u = self.u[i];
            let li = self.llr[code.col_of_spin[i]];
            self.h[i] = clamp_l(ladd(
                lscaled(step.c_ext_qam, self.prev[i]),
                lscaled(step.c_ext_u, lsub(u, lmul(lscaled(step.c_ch, self.cscale), li))),
            ), -18.0, 18.0);
        }
        for (r, row) in code.graph.rows().enumerate() {
            let mut product = ONE;
            for &node in row {
                product = lmul(product, self.chk[node]);
            }
            if let Some(parity) = &code.parity {
                self.h[parity[r]] = M::atanh(clamp_l(lscaled(step.alpha, product), -0.99995, 0.99995));
            }
        }
        if has_ell {
            for j in 0..n / 2 {
                let (c0, c1) = (2 * j, 2 * j + 1);
                let (h0, h1) = (self.h[c0], self.h[c1]);
                let (e0, e1, e2, e3) = (self.ell[0][j], self.ell[1][j], self.ell[2][j], self.ell[3][j]);
                let lq0 = M::lse2(ladd(e0, h1), lsub(e1, h1), ladd(e2, h1), lsub(e3, h1));
                let lq1 = M::lse2(ladd(e0, h0), lsub(e2, h0), ladd(e1, h0), lsub(e3, h0));
                self.lt[c0] = ladd(lscaled(1.0 - step.q_qam, self.llr[c0]), lscaled(step.q_qam, lq0));
                self.lt[c1] = ladd(lscaled(1.0 - step.q_qam, self.llr[c1]), lscaled(step.q_qam, lq1));
            }
        } else {
            self.lt.copy_from_slice(&self.llr);
        }
        self.agg.fill(ZERO);
        self.gam.fill(ZERO);
        self.frust.fill(ZERO);
        self.ms.fill(ZERO);
        self.mn.fill(ZERO);
        self.mc.fill(ZERO);
        for (r, row) in code.graph.rows().enumerate() {
            let dcols = row.len();
            let inv_w = 1.0 / dcols.max(1) as f32;
            let mut product = ONE;
            let mut phi = ZERO;
            let mut mean_chi = ZERO;
            for e in 0..dcols {
                let node = row[e];
                let sr = self.chk[node];
                self.scratch.x[e] = sr;
                product = lmul(product, sr);
                phi = ladd(phi, self.phi_prev[node]);
                mean_chi = ladd(mean_chi, lsub(ONE, lmul(sr, sr)));
            }
            let phi_row = lscaled(inv_w, phi);
            let mean_chi = lscaled(inv_w, mean_chi);
            let (lt_par, sch) = match &code.parity {
                Some(parity) => {
                    let lt = self.lt[parity[r]];
                    (lt, M::tanh(clamp_l(lscaled(step.beta_par,
                        ladd(lt, lscaled(mou, self.hp[r]))), -14.0, 14.0)))
                }
                None => (ZERO, ONE),
            };
            let parity = lmul(sch, product);
            let f_m = lscaled(0.5, lsub(ONE, parity));
            let mut arg = ladd(
                ladd(lscaled(step.k_cac, lsub(ONE, self.em[r])),
                     lscaled(step.k_cac_hp, lsub(self.em[r], parity))),
                lmul(ladd(lscaled(step.k_nb_sat, lsub(ONE, f_m)),
                          lscaled(step.k_nb_unsat, f_m)), phi_row));
            arg = ladd(arg, lscaled(step.k_par_conf, M::tanh(lscaled(0.2, lt_par.map(f32::abs)))));
            arg = ladd(arg, lscaled(step.k_chi, lsub(mean_chi, [0.5; WIDTH])));
            if mou > 0.0 {
                arg = ladd(arg, lmul(lscaled(step.sig_chk, f_m), self.z_chk[r]));
            }
            let mut lam = lmul(lscaled(sched.lam0[t * m + r], self.lscale),
                               M::exp(clamp_l(arg, -2.2, 2.2)));
            let mut qs_sum = ZERO;
            if dcols > 0 {
                for e in 0..dcols {
                    let node = row[e];
                    let sr = self.scratch.x[e];
                    let qv = self.q[node];
                    qs_sum = ladd(qs_sum, lmul(sr, qv));
                    self.scratch.y[e] = lmul(lsub(ONE, lmul(sr, sr)), qv);
                }
                let pfull = self.scratch.dual(dcols);
                for e in 0..dcols {
                    self.scratch.cof[e] = self.scratch.out[e];
                }
                let w_minus = (dcols as f32 - 1.0).max(1.0);
                let w_minus_sqrt = w_minus.sqrt();
                let delta_par = clamp_l(ldiv(lmul(sch, pfull), [w_minus_sqrt; WIDTH]), -2.5, 2.5);
                let qs_mean = lscaled(inv_w, qs_sum);
                let carg = ladd(
                    ladd(lscaled(sched.qw.w_cc, self.c[r]), lscaled(sched.qw.w_cq, qs_mean)),
                    ladd(ladd(lscaled(sched.qw.w_cd, delta_par), lscaled(sched.qw.w_cp, parity)),
                         ladd(lscaled(sched.qw.w_ce, clamp_l(lsub(self.em[r], ONE), -3.0, 3.0)),
                              lscaled(sched.qw.w_cf, phi_row))));
                let carg = ladd(carg, [sched.qw.w_c4 * sched.lc4_m[r] + sched.qw.b_c; WIDTH]);
                let c_new = ladd(lscaled(step.rho_c, self.c[r]),
                                 lscaled(1.0 - step.rho_c, M::tanh(carg)));
                self.c[r] = c_new;
                lam = lmul(lam, M::exp(clamp_l(lscaled(step.w_olam, c_new), -0.6, 0.6)));
                let ga = clamp_l(lmul([step.gamma_a; WIDTH],
                    M::exp(clamp_l(lscaled(step.w_oga, c_new), -0.35, 0.35))), 0.15, 1.15);
                self.row_ga[r] = ga;
                self.row_lam[r] = lam;
                self.row_parity[r] = parity;
                self.row_sch[r] = sch;
                self.row_ascale[r] = lscaled(step.alpha, sch);
                self.row_lamf[r] = ldiv(lmul(lam, lsub(ONE, lscaled(step.omega, parity))),
                                        ladd(ONE, lscaled(step.tau, parity)));
                // Edge forces and susceptibility coefficients.
                let a_scale = self.row_ascale[r];
                let lam_f = self.row_lamf[r];
                let pw = lscaled(-0.5, lsub(ONE, ga));
                for e in 0..dcols {
                    let sr = self.scratch.x[e];
                    let excl = lmul(self.scratch.p0[e], self.scratch.s0[e + 1]);
                    let a = clamp_l(lmul(a_scale, excl), -0.99999, 0.99999);
                    let a_t = clamp_l(lmul(a, M::exp(lmul(pw,
                        M::ln(ladd(lmul(a, a), [1e-7; WIDTH]))))), -0.99999, 0.99999);
                    let at2 = lscaled(2.0, M::atanh(a_t));
                    let fe = ldiv(lscaled(2.0, a_t),
                                  clamp_l(ladd(ONE, parity), step.eps_fe, f32::INFINITY));
                    let fraw = ladd(lscaled(1.0 - step.w_fe, lmul(lam_f, at2)),
                                    lscaled(step.w_fe, lmul(lam, fe)));
                    self.scratch.f[e] = lscaled(mf, M::tanh(lscaled(1.0 / mf, fraw)));
                    let s2 = lmul(sr, sr);
                    let base = lsub(ONE, s2);
                    let chi = lmul(base, M::exp(lscaled(step.p_chi - 1.0,
                        M::ln(base.map(|v| v.max(1e-12))))));
                    let rho = array::from_fn(|lane| {
                        if a_t[lane].abs() <= 1e-3 {
                            2.0 + (2.0 / 3.0) * a_t[lane] * a_t[lane]
                        } else {
                            (at2[lane].abs() / a_t[lane].abs()).clamp(2.0, 16.0)
                        }
                    });
                    self.scratch.aa[e] = a_t;
                    self.scratch.den[e] = lsub(ONE, lmul(a_t, a_t));
                    self.scratch.y[e] = lmul(chi, rho);
                }
                for e in 0..dcols {
                    let sr = self.chk[row[e]];
                    self.scratch.x[e] = lmul(sr, sr);
                }
                self.scratch.dual(dcols);
                let num = lmul(lam, a_scale);
                let num = lmul(num, num);
                for e in 0..dcols {
                    let node = row[e];
                    let gain = ldiv(num, self.scratch.den[e].map(|v| v.max(0.02)));
                    let g = lmul(gain, self.scratch.out[e]);
                    self.gam[node] = ladd(self.gam[node], g);
                }
                if step.lam_dsb != 0.0 {
                    for e in 0..dcols {
                        let node = row[e];
                        self.scratch.hard[e] = M::tanh(clamp_l(
                            lscaled(step.beta_hard, self.xh[node]), -12.0, 12.0));
                    }
                    self.scratch.exclusive_hard(dcols);
                    let factor = lscaled(step.lam_dsb, lmul(lam, sch));
                    for e in 0..dcols {
                        self.scratch.f[e] = ladd(self.scratch.f[e],
                                                 lmul(factor, self.scratch.out[e]));
                    }
                }
                for e in 0..dcols {
                    let node = row[e];
                    let sr = self.chk[node];
                    let inv_d = 1.0 / code.graph.col_deg[node].max(1) as f32;
                    self.agg[node] = ladd(self.agg[node], self.scratch.f[e]);
                    self.frust[node] = ladd(self.frust[node], f_m);
                    self.ms[node] = ladd(self.ms[node],
                        lscaled(inv_d, lmul(self.scratch.aa[e], c_new)));
                    let nb = ldiv(lsub(qs_sum, lmul(sr, self.q[node])), [w_minus; WIDTH]);
                    self.mn[node] = ladd(self.mn[node],
                        lscaled(inv_d, lmul(self.scratch.aa[e], nb)));
                    self.mc[node] = ladd(self.mc[node],
                        lscaled(inv_d, ldiv(lmul(sch, self.scratch.cof[e]), [w_minus_sqrt; WIDTH])));
                }
            }
            self.em[r] = ladd(lscaled(step.rho_cac, self.em[r]), lscaled(1.0 - step.rho_cac, parity));
            self.hp[r] = lscaled(mou * step.rho_hp, self.hp[r]);
        }
        // All forces now depend only on the frozen old node state. Commit one update.
        self.qprev.copy_from_slice(&self.q);
        for i in 0..k {
            let inv_d = 1.0 / code.graph.col_deg[i].max(1) as f32;
            let phi = lscaled(inv_d, self.frust[i]);
            let tap_gain = lscaled(step.gamma_tap, lmul(self.tscale, self.bscale));
            let gtap = lmul([rchk; WIDTH], lmul([sched.dts[t * k + i]; WIDTH],
                lmul(self.gam[i], self.avg[i])));
            let tap = lmul(tap_gain, gtap);
            let pre = ladd(ONE, lscaled(step.c_pre, self.gam[i]))
                .map(|v| v.max(1e-6).sqrt());
            let mut ceff = ldiv(lsub(lscaled(sched.ds[t * k + i], self.agg[i]), tap), pre);
            if step.g_nl != 0.0 {
                ceff = lsub(ceff, lmul(lscaled(step.g_nl, self.agg[i]),
                    M::tanh(lscaled(step.c_nl, self.gam[i]))));
            }
            let csfc = ladd(ceff, lscaled(step.k_sfc, lsub(ceff, self.ef[i])));
            let s2 = lmul(self.spin[i], self.spin[i]);
            let kappa: Lanes = array::from_fn(|lane| {
                if self.spin[i][lane] * csfc[lane] >= 0.0 { step.kappa_gate } else { step.kappa_opp }
            });
            let mut check = lmul(lsub(ONE, lmul(kappa, s2)), csfc);
            self.le[i] = ladd(lscaled(step.rho_ecac, self.le[i]),
                lscaled(1.0 - step.rho_ecac, lsub([step.alpha_ecac; WIDTH], s2)));
            check = lmul(check, M::exp(clamp_l(lscaled(step.k_ecac, self.le[i]), -1.5, 1.5)));
            let lt_i = self.lt[code.col_of_spin[i]];
            let channel = lmul(lscaled(step.c_ch, self.cscale),
                lmul(lsub(ONE, lscaled(step.rho_ch, s2)), lt_i));
            let mut force = lsub(ladd(ladd(channel, lmul([step.eta_tr; WIDTH],
                lmul(self.spin[i], lsub(ONE, lscaled(0.99, s2)).map(|v| v.sqrt())))), check), self.u[i]);
            let mut direction = ladd(lscaled(step.c_f, force), lscaled(step.c_v, self.v[i]));
            let partner = if i ^ 1 < k { i ^ 1 } else { i };
            let q_qam = lmul(self.jpair[i], self.qprev[partner]);
            let qarg = ladd(
                ladd(ladd(lscaled(sched.qw.w_qq, self.qprev[i]), lscaled(sched.qw.w_qs, self.ms[i])),
                     ladd(lscaled(sched.qw.w_qn, self.mn[i]), lscaled(sched.qw.w_qc, self.mc[i]))),
                ladd(ladd(lscaled(sched.qw.w_qp, q_qam),
                          lscaled(sched.qw.w_qu, M::tanh(lscaled(0.2, self.u[i])))),
                     ladd(lscaled(sched.qw.w_ql, M::tanh(lscaled(0.2, lt_i))),
                          lscaled(sched.qw.w_qf, M::tanh(lscaled(0.2, ceff))))));
            let q_new = ladd(lscaled(step.rho_q, self.qprev[i]),
                             lscaled(1.0 - step.rho_q, M::tanh(qarg)));
            self.q[i] = q_new;
            force = ladd(force, clamp_l(lscaled(step.c_tq, q_new), -4.0, 4.0));
            force = ladd(force, clamp_l(lscaled(step.c_tms, self.ms[i]), -4.0, 4.0));
            force = ladd(force, clamp_l(lscaled(step.c_tnb, self.mn[i]), -4.0, 4.0));
            force = ladd(force, clamp_l(lscaled(step.c_tcof, self.mc[i]), -4.0, 4.0));
            self.node_scale[i] = lmul(ldiv(lscaled(sched.ds[t * k + i], ONE), pre),
                lmul(lsub(ONE, lmul(kappa, s2)), [1.0 + step.k_sfc; WIDTH]));
            self.avg[i] = ladd(lscaled(step.ema, self.avg[i]),
                               lscaled(1.0 - step.ema, self.chk[i]));
            self.ef[i] = ladd(lscaled(step.rho_sfc, self.ef[i]),
                              lscaled(1.0 - step.rho_sfc, ceff));
            let chi = lsub(ONE, lmul(self.chk[i], self.chk[i]));
            let bounded = chi.map(|v| v.max(1e-6));
            let generalized = if step.p_hvp == 1.0 { chi } else { bounded.map(|v| v.powf(step.p_hvp)) };
            self.tangent[i] = ldiv(lmul([rchk; WIDTH], lmul(beta,
                ladd(generalized, [step.eps_hvp; WIDTH]))), self.cap2[i]);
            let _ = &mut direction;
            self.force[i] = force;
            self.channel[i] = channel;
            self.pre[i] = pre;
            self.dirbase[i] = direction;
            self.prev[i] = check;
            self.phi_prev[i] = phi;
        }
        for i in 0..k {
            let partner = if i ^ 1 < k { i ^ 1 } else { i };
            let s2p = lmul(self.spin[partner], self.spin[partner]);
            self.dir[i] = ladd(self.dirbase[i],
                lmul(lmul([step.c_qam_hvp; WIDTH], self.jpair[i]),
                     lmul(lsub(ONE, s2p), self.dirbase[partner])));
        }
        // Directional derivative of the exclusion products (HVP), recomputed row-wise.
        self.jvp.fill(ZERO);
        for (r, row) in code.graph.rows().enumerate() {
            let dcols = row.len();
            if dcols == 0 {
                continue;
            }
            for e in 0..dcols {
                self.scratch.x[e] = self.chk[row[e]];
            }
            if step.gamma_nb == 0.0 {
                for e in 0..dcols {
                    let node = row[e];
                    self.scratch.hard[e] = lmul(self.tangent[node],
                        lmul(M::tanh(lscaled(0.125, self.dir[node])), [8.0; WIDTH]));
                }
                self.scratch.y[..dcols].copy_from_slice(&self.scratch.hard[..dcols]);
                self.scratch.dual(dcols);
                let a_scale = self.row_ascale[r];
                let pw = lscaled(-0.5, lsub(ONE, self.row_ga[r]));
                for e in 0..dcols {
                    let excl = lmul(self.scratch.p0[e], self.scratch.s0[e + 1]);
                    let a = clamp_l(lmul(a_scale, excl), -0.99999, 0.99999);
                    let a_t = clamp_l(lmul(a, M::exp(lmul(pw,
                        M::ln(ladd(lmul(a, a), [1e-7; WIDTH]))))), -0.99999, 0.99999);
                    self.scratch.den[e] = lsub(ONE, lmul(a_t, a_t));
                }
            } else {
                self.scratch.y[..dcols].fill(ZERO);
                self.scratch.dual(dcols);
                self.edge_forces::<M>(step, r, row);
                for e in 0..dcols {
                    let node = row[e];
                    let dir_e = lsub(self.dir[node], lscaled(step.gamma_nb * step.c_f,
                        lmul(self.node_scale[node], self.scratch.f[e])));
                    self.scratch.hard[e] = lmul(self.tangent[node],
                        lmul(M::tanh(lscaled(0.125, dir_e)), [8.0; WIDTH]));
                }
                self.scratch.y[..dcols].copy_from_slice(&self.scratch.hard[..dcols]);
                self.scratch.dual(dcols);
            }
            let fac = lscaled(2.0, lmul(self.row_lamf[r], self.row_ascale[r]));
            for e in 0..dcols {
                let node = row[e];
                let den = self.scratch.den[e].map(|v| v.max(0.04));
                self.jvp[node] = ladd(self.jvp[node], lmul(ldiv(fac, den), self.scratch.out[e]));
            }
        }
        self.step_commit::<M>(code, sched, step, t, k, mou);
    }

    // Recompute row edge forces and denominators from the stored row scalars. Used
    // only when gamma_nb != 0; keeps the persistent state free of O(E) arrays.
    #[inline(always)]
    fn edge_forces<M: Math>(&mut self, step: &Step, r: usize, row: &[usize]) {
        let dcols = row.len();
        let lam = self.row_lam[r];
        let lam_f = self.row_lamf[r];
        let a_scale = self.row_ascale[r];
        let ga = self.row_ga[r];
        let parity = self.row_parity[r];
        let sch = self.row_sch[r];
        let pw = lscaled(-0.5, lsub(ONE, ga));
        let mf = step.log_mf.exp();
        for e in 0..dcols {
            let excl = lmul(self.scratch.p0[e], self.scratch.s0[e + 1]);
            let a = clamp_l(lmul(a_scale, excl), -0.99999, 0.99999);
            let a_t = clamp_l(lmul(a, M::exp(lmul(pw,
                M::ln(ladd(lmul(a, a), [1e-7; WIDTH]))))), -0.99999, 0.99999);
            let at2 = lscaled(2.0, M::atanh(a_t));
            let fe = ldiv(lscaled(2.0, a_t),
                          clamp_l(ladd(ONE, parity), step.eps_fe, f32::INFINITY));
            let fraw = ladd(lscaled(1.0 - step.w_fe, lmul(lam_f, at2)),
                            lscaled(step.w_fe, lmul(lam, fe)));
            self.scratch.f[e] = lscaled(mf, M::tanh(lscaled(1.0 / mf, fraw)));
            self.scratch.den[e] = lsub(ONE, lmul(a_t, a_t));
        }
        if step.lam_dsb != 0.0 {
            for e in 0..dcols {
                self.scratch.hard[e] = M::tanh(clamp_l(
                    lscaled(step.beta_hard, self.xh[row[e]]), -12.0, 12.0));
            }
            self.scratch.exclusive_hard(dcols);
            let factor = lscaled(step.lam_dsb, lmul(lam, sch));
            for e in 0..dcols {
                self.scratch.f[e] = ladd(self.scratch.f[e], lmul(factor, self.scratch.out[e]));
            }
        }
    }

    fn step_commit<M: Math>(&mut self, code: &Code, sched: &Schedule, step: &Step, t: usize,
                            k: usize, mou: f32) {
        for i in 0..k {
            let ds = sched.ds[t * k + i];
            let cav = ldiv(lsub(lscaled(ds, self.jvp[i]),
                lmul(lscaled(step.gamma_hvp_echo, self.gam[i]), self.chk[i])), self.pre[i]);
            let mut force = ladd(self.force[i], lscaled(step.eta_hvp, clamp_l(cav, -18.0, 18.0)));
            if mou > 0.0 {
                let lt_i = self.lt[code.col_of_spin[i]];
                let gate_t = M::tanh(lscaled(sched.kappa_ch, lt_i.map(f32::abs)));
                let gate = lmul([mou * step.g_low; WIDTH], lsub(ONE, lmul(gate_t, gate_t)));
                let rnd = lmul(self.rms, self.z_node[i]);
                self.ni[i] = lscaled(mou, ladd(lscaled(step.rho_ou, self.ni[i]),
                    lmul(lscaled(step.sig_ou, self.phi_prev[i]), rnd)));
                force = lsub(force, lmul(self.channel[i], gate));
                force = ladd(force, lscaled(step.c_ou * mou, self.ni[i]));
                let level = ladd(ladd([step.sig_base; WIDTH],
                    lscaled(step.sig_frust, self.phi_prev[i])),
                    lscaled(step.sig_unc, lsub(ONE, lmul(self.spin[i], self.spin[i]))));
                force = ladd(force, lmul(level, rnd));
            } else {
                self.ni[i] = ZERO;
            }
            let g2 = ladd(lscaled(step.rho_rms, self.g2[i]),
                          lmul(lscaled(1.0 - step.rho_rms, force), force));
            let v = ladd(lscaled(step.mu, self.v[i]),
                ldiv(lscaled(step.dt, force),
                     ladd(ONE, lscaled(step.c_rms, g2)).map(|v| v.max(1e-6).sqrt())));
            self.u[i] = ladd(self.u[i], v);
            self.v[i] = v;
            self.g2[i] = g2;
        }
    }

    #[inline(always)]
    fn trajectory<M: Math>(&mut self, code: &Code, sched: &Schedule, first: usize, s: usize,
                           lanes: usize, has_ell: bool) {
        let k = code.k;
        let mut st: [u64; WIDTH] = array::from_fn(|l| stream_state(SEED, (first + l) * STATES + s));
        self.init(code, sched, lanes, &mut st);
        for t in 0..STEPS {
            let step = &sched.steps[t];
            if step.mou > 0.0 {
                for i in 0..k {
                    self.z_node[i] = array::from_fn(|l| if l < lanes { irwin(&mut st[l]) } else { 0.0 });
                }
                for r in 0..self.z_chk.len() {
                    self.z_chk[r] = array::from_fn(|l| if l < lanes { irwin(&mut st[l]) } else { 0.0 });
                }
            }
            self.step::<M>(code, sched, t, has_ell);
        }
        self.terminal[s * k..(s + 1) * k].copy_from_slice(&self.u);
    }

    fn run(&mut self, code: &Code, sched: &Schedule, first: usize, s: usize, lanes: usize,
           has_ell: bool) {
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: runtime detection includes OS support for YMM registers and FMA.
            unsafe { self.trajectory_avx(code, sched, first, s, lanes, has_ell) };
            return;
        }
        self.trajectory::<ScalarMath>(code, sched, first, s, lanes, has_ell);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2", enable = "fma")]
    unsafe fn trajectory_avx(&mut self, code: &Code, sched: &Schedule, first: usize, s: usize,
                             lanes: usize, has_ell: bool) {
        self.trajectory::<AvxMath>(code, sched, first, s, lanes, has_ell);
    }

    // ------------------------------------------------------------ readout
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

    fn energy(&self, code: &Code, lane: usize, word: &[bool], has_ell: bool) -> f32 {
        let metric = self.metric(lane, word, has_ell);
        if code.parity.is_some() { -metric } else { 200.0 * self.unsat(code, word) as f32 - metric }
    }

    fn winner(&self, code: &Code, lane: usize, terms: &[Lanes], has_ell: bool, word: &mut [bool],
              cons: &mut [Vec<Lanes>; 4]) {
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

#[inline(always)]
fn next_state(x: &mut u64) -> u64 {
    *x ^= *x << 13;
    *x ^= *x >> 7;
    *x ^= *x << 17;
    *x
}

#[inline(always)]
fn uniform(x: &mut u64) -> f32 {
    (next_state(x) >> 40) as f32 * (1.0 / 8388608.0) - 1.0
}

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

// ------------------------------------------------------------------ readout and I/O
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

// A shared counter assigns (tile, trajectory) jobs. The last trajectory of each
// tile consumes its published terminal states and owns that tile's output.
fn run_jobs(code: &Code, sched: &Schedule, input: &[f32], qam: bool, snr: f32, workers: usize,
            decoded: &mut [u8]) {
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
    let (lc4_m, lc4_i) = cycles(&code.graph);
    let bank = embedded_bank();
    let bucket = decode_bytes(&bank[cfg.bucket * BUCKET_BYTES..(cfg.bucket + 1) * BUCKET_BYTES]);
    let sched = Schedule::new(&bucket, &code, &lc4_m, &lc4_i, snr_offset(n, m, snr));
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

// ------------------------------------------------------------------ embedded bank
// @@EMBED-BEGIN@@
static CONFIGS: [Config; 0] = [];
static PAYLOAD: &str = "";
const PAYLOAD_COMPRESSED: usize = 0;
const PAYLOAD_CHECK: u64 = 0;
// @@EMBED-END@@
