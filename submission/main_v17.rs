//! DU-QAIA-V14 (`V17_NSym`): Full Symmetric N-Spin Pure QAIA.
//! 6 independent trajectories, 50 synchronous single-write steps (u written once/step),
//! strictly O(N)+O(M) state, zero per-edge state, zero BP / Min-Sum / Bethe, single-pass readout.
//! Buckets: R12_rw6_S@800, R12_rw6_L@800, R12_rw7_S@1000, R12_rw7_L@400, R12_rw8_S@200, R12_rw8_L@0, R12_rw9_S@400, R12_rw9_L@600, R23_rw5_S@600, R23_rw5_L@900, R23_rw7_S@800, R23_rw7_L@600, R23_rw9_S@1000, R23_rw9_L@600, R34_rw7_S@400, R34_rw7_L@900

use std::array;
use std::io::{self, BufRead, BufReader, BufWriter, Read, Write};
use std::str::FromStr;
use std::thread;

const STEPS: usize = 50;
const STATES: usize = 6;
const WIDTH: usize = 8;
const N_BUCKETS: usize = 16;
const N_CURVES: usize = 80;
const N_SCALARS: usize = 38;
const N_BASIS: usize = 11;
const BUCKET_BYTES: usize = 8352;
const PAYLOAD_COMPRESSED: usize = 105143;

type Lanes = [f32; WIDTH];
const ONE: Lanes = [1.0; WIDTH];
const ZERO: Lanes = [0.0; WIDTH];
const SEED: u64 = 0x9E3779B97F4A7C15;
const LN10_OVER_10: f64 = 0.23025850929940458;
const RATES: [f64; 3] = [0.5, 2.0 / 3.0, 0.75];
const SNR_MID: [f32; 3] = [6.75, 9.75, 11.25];

const C_BETA: usize = 0;
const C_DT: usize = 1;
const C_SOR_W: usize = 2;
const C_C_CHEB: usize = 3;
const C_K_CONF: usize = 4;
const C_ETA_NAG: usize = 5;
const C_MU: usize = 6;
const C_C_CH: usize = 7;
const C_LAMBDA0: usize = 8;
const C_DELTA_CHK: usize = 9;
const C_ALPHA_LOGGAP: usize = 10;
const C_ETA_RW: usize = 11;
const C_GAMMA_A: usize = 12;
const C_GAMMA_DEG: usize = 13;
const C_GAMMA_TAP: usize = 14;
const C_GAMMA_TAP_DEG: usize = 15;
const C_C_PRE_LOG: usize = 16;
const C_EMA: usize = 17;
const C_Q_QAM: usize = 18;
const C_C_EXT_QAM: usize = 19;
const C_C_QAM_DIR: usize = 20;
const C_K_SFC: usize = 21;
const C_RHO_SFC: usize = 22;
const C_C_RMS_LOG: usize = 23;
const C_RHO_RMS: usize = 24;
const C_OMEGA: usize = 25;
const C_TAU: usize = 26;
const C_ETA_TR: usize = 27;
const C_KAPPA_GATE: usize = 28;
const C_KAPPA_OPP: usize = 29;
const C_RHO_CH: usize = 30;
const C_RHO_CAC: usize = 31;
const C_K_CAC: usize = 32;
const C_K_CAC_HP: usize = 33;
const C_SIG_BASE_LOG: usize = 34;
const C_SIG_FRUST_LOG: usize = 35;
const C_SIG_UNC_LOG: usize = 36;
const C_SIG_CHK_LOG: usize = 37;
const C_K_CHI: usize = 38;
const C_K_ISO: usize = 39;
const C_K_NB_SAT: usize = 40;
const C_K_NB_UNSAT: usize = 41;
const C_GAMMA_CAV: usize = 42;
const C_GAMMA_NB: usize = 43;
const C_GAMMA_C4: usize = 44;
const C_GAMMA_TAP_C4: usize = 45;
const C_C_F: usize = 46;
const C_C_V: usize = 47;
const C_EPS_HVP: usize = 48;
const C_GAMMA_HVP_ECHO: usize = 49;
const C_ETA_HVP: usize = 50;
const C_LOG_MF: usize = 51;
const C_LAM_DSB: usize = 52;
const C_BETA_HARD: usize = 53;
const C_C_PRED_F: usize = 54;
const C_C_PRED_V: usize = 55;
const C_GTAP_DSB: usize = 56;
const C_DT_PAR: usize = 57;
const C_C_CH_PAR: usize = 58;
const C_GAMMA_CAV_PAR: usize = 59;
const C_C_CHK_PAR: usize = 60;
const C_BETA_PAR_M: usize = 61;
const C_MU_PAR: usize = 62;
const C_GAMMA_TAP_PAR: usize = 63;
const C_C_QAM_HVP: usize = 64;
const C_RHO_ECH: usize = 65;
const C_K_ECH: usize = 66;
const C_RHO_ECAC: usize = 67;
const C_ALPHA_ECAC: usize = 68;
const C_K_ECAC: usize = 69;
const C_RHO_Q1: usize = 70;
const C_RHO_Q2: usize = 71;
const C_RHO_C1: usize = 72;
const C_RHO_C2: usize = 73;
const C_RHO_W: usize = 74;
const C_C_EXT_U: usize = 75;
const C_G_LOW: usize = 76;
const C_RHO_OU: usize = 77;
const C_SIG_OU: usize = 78;
const C_C_OU: usize = 79;
const S_C0: usize = 0;
const S_C0_PAR: usize = 1;
const S_SIGMA_U0: usize = 2;
const S_SIGMA_V0: usize = 3;
const S_SIGMA_EM0: usize = 4;
const S_KAPPA0: usize = 5;
const S_PERT_FLOOR: usize = 6;
const S_A_DIV: usize = 7;
const S_SIGMA_Q0: usize = 8;
const S_SIGMA_W0: usize = 9;
const S_W_UNIF_MIX: usize = 10;
const S_BETA_SNR: usize = 11;
const S_LAM_SNR: usize = 12;
const S_CH_SNR: usize = 13;
const S_DT_SNR: usize = 14;
const S_SOR_SNR: usize = 15;
const S_C_LEN_BETA: usize = 16;
const S_C_LEN_LAM: usize = 17;
const S_C_LEN_DT: usize = 18;
const S_C_LEN_CH: usize = 19;
const S_C_RW_GA: usize = 20;
const S_C_RW_BETA: usize = 21;
const S_C_RW_DT: usize = 22;
const S_C_RW_CH: usize = 23;
const S_C_RW_SOR: usize = 24;
const S_C_LEN_SOR: usize = 25;
const S_W_OLAM1: usize = 26;
const S_W_OLAM2: usize = 27;
const S_KAPPA_CH: usize = 28;
const S_SOR_PAR: usize = 29;
const S_K_CONF_PAR: usize = 30;
const S_BETA_HARD_PAR: usize = 31;
const S_LAM_DSB_PAR: usize = 32;
const S_TAP_W_EMA: usize = 33;
const S_TAP_W1: usize = 34;
const S_TAP_W2: usize = 35;
const S_TAP_W3: usize = 36;
const S_TAP_W4: usize = 37;
const B_W12: usize = 0;
const B_W21: usize = 1;
const B_B_C1: usize = 2;
const B_B_C2: usize = 3;
const B_C_TQ1: usize = 4;
const B_C_TQ2: usize = 5;
const B_C_TMS1: usize = 6;
const B_C_TMS2: usize = 7;
const B_C_TNB: usize = 8;
const B_C_TCOF1: usize = 9;
const B_C_TCOF2: usize = 10;

const CURVE_SPECS: [(u8, f32, f32); N_CURVES] = [
    (0, -3.000000_f32, 1.200000_f32), // beta
    (0, -3.500000_f32, 0.800000_f32), // dt
    (2, 0.600000_f32, 2.000000_f32), // sor_w
    (2, -0.350000_f32, 0.550000_f32), // c_cheb
    (0, -1.200000_f32, 0.800000_f32), // K_conf
    (2, -0.400000_f32, 1.400000_f32), // eta_nag
    (2, 0.000000_f32, 0.990000_f32), // mu
    (0, -2.500000_f32, 1.600000_f32), // c_ch
    (0, -2.500000_f32, 1.800000_f32), // lambda0
    (3, -1.500000_f32, 2.000000_f32), // delta_chk
    (1, -11.000000_f32, -0.700000_f32), // alpha_loggap
    (3, -2.500000_f32, 2.500000_f32), // eta_rw
    (2, 0.650000_f32, 1.150000_f32), // gamma_a
    (3, -3.000000_f32, 3.000000_f32), // gamma_deg
    (3, -4.000000_f32, 8.000000_f32), // gamma_tap
    (3, -3.000000_f32, 3.000000_f32), // gamma_tap_deg
    (0, -8.000000_f32, 1.000000_f32), // c_pre_log
    (2, 0.000000_f32, 0.990000_f32), // ema
    (2, 0.000000_f32, 1.000000_f32), // q_qam
    (0, -3.000000_f32, 1.500000_f32), // c_ext_qam
    (3, -1.000000_f32, 2.000000_f32), // c_qam_dir
    (3, -1.500000_f32, 2.500000_f32), // k_sfc
    (2, 0.000000_f32, 0.990000_f32), // rho_sfc
    (0, -8.000000_f32, 1.000000_f32), // c_rms_log
    (2, 0.000000_f32, 0.990000_f32), // rho_rms
    (3, -1.500000_f32, 1.500000_f32), // omega
    (2, 0.000000_f32, 0.950000_f32), // tau
    (3, -3.000000_f32, 3.000000_f32), // eta_tr
    (2, 0.000000_f32, 0.500000_f32), // kappa_gate
    (2, 0.000000_f32, 0.500000_f32), // kappa_opp
    (2, 0.000000_f32, 0.500000_f32), // rho_ch
    (2, 0.000000_f32, 0.990000_f32), // rho_cac
    (3, -1.500000_f32, 2.000000_f32), // k_cac
    (3, -1.500000_f32, 1.500000_f32), // k_cac_hp
    (0, -10.000000_f32, 0.000000_f32), // sig_base_log
    (0, -10.000000_f32, 0.500000_f32), // sig_frust_log
    (0, -10.000000_f32, 0.000000_f32), // sig_unc_log
    (0, -10.000000_f32, 0.500000_f32), // sig_chk_log
    (3, -2.000000_f32, 2.000000_f32), // k_chi
    (3, -2.000000_f32, 2.000000_f32), // k_iso
    (3, -3.000000_f32, 3.000000_f32), // k_nb_sat
    (3, -3.000000_f32, 3.000000_f32), // k_nb_unsat
    (3, -1.500000_f32, 1.500000_f32), // gamma_cav
    (2, 0.000000_f32, 1.500000_f32), // gamma_nb
    (3, -1.000000_f32, 1.500000_f32), // gamma_c4
    (3, -1.000000_f32, 1.500000_f32), // gamma_tap_c4
    (0, -3.000000_f32, 1.000000_f32), // c_f
    (3, -1.000000_f32, 1.500000_f32), // c_v
    (0, -8.000000_f32, 0.000000_f32), // eps_hvp
    (0, -5.000000_f32, 1.500000_f32), // gamma_hvp_echo
    (3, -0.500000_f32, 2.000000_f32), // eta_hvp
    (3, 1.200000_f32, 4.000000_f32), // log_mf
    (0, -6.000000_f32, 0.800000_f32), // lam_dsb
    (0, -0.500000_f32, 2.300000_f32), // beta_hard
    (3, -0.500000_f32, 2.500000_f32), // c_pred_f
    (3, -1.000000_f32, 1.500000_f32), // c_pred_v
    (3, -2.000000_f32, 4.000000_f32), // gtap_dsb
    (0, -1.500000_f32, 1.200000_f32), // dt_par
    (0, -1.500000_f32, 1.300000_f32), // c_ch_par
    (3, -0.800000_f32, 1.500000_f32), // gamma_cav_par
    (0, -1.500000_f32, 1.200000_f32), // c_chk_par
    (0, -1.200000_f32, 1.100000_f32), // beta_par_m
    (2, 0.200000_f32, 1.400000_f32), // mu_par
    (3, -1.000000_f32, 2.500000_f32), // gamma_tap_par
    (3, -1.000000_f32, 1.500000_f32), // c_qam_hvp
    (2, 0.100000_f32, 0.990000_f32), // rho_ech
    (3, -1.000000_f32, 2.000000_f32), // k_ech
    (2, 0.100000_f32, 0.990000_f32), // rho_ecac
    (2, 0.200000_f32, 0.950000_f32), // alpha_ecac
    (3, -1.500000_f32, 1.500000_f32), // k_ecac
    (2, 0.100000_f32, 0.950000_f32), // rho_q1
    (2, 0.100000_f32, 0.950000_f32), // rho_q2
    (2, 0.100000_f32, 0.950000_f32), // rho_c1
    (2, 0.100000_f32, 0.950000_f32), // rho_c2
    (2, 0.300000_f32, 0.960000_f32), // rho_w
    (3, -0.500000_f32, 1.500000_f32), // c_ext_u
    (2, 0.000000_f32, 0.950000_f32), // g_low
    (2, 0.500000_f32, 0.995000_f32), // rho_ou
    (0, -6.000000_f32, 1.500000_f32), // sig_ou
    (0, -6.000000_f32, 1.500000_f32), // c_ou
];
const SCALAR_SPECS: [(u8, f32, f32); N_SCALARS] = [
    (0, -3.000000_f32, 0.800000_f32), // c0
    (0, -2.000000_f32, 1.000000_f32), // c0_par
    (0, -4.000000_f32, 0.800000_f32), // sigma_u0
    (0, -5.000000_f32, 0.200000_f32), // sigma_v0
    (0, -4.000000_f32, 1.200000_f32), // sigma_em0
    (0, -3.000000_f32, 0.800000_f32), // kappa0
    (2, 0.000000_f32, 0.800000_f32), // pert_floor
    (0, -1.200000_f32, 1.000000_f32), // a_div
    (0, -4.000000_f32, 1.000000_f32), // sigma_q0
    (0, -4.000000_f32, 0.800000_f32), // sigma_w0
    (2, 0.000000_f32, 1.000000_f32), // w_unif_mix
    (3, -1.500000_f32, 1.500000_f32), // beta_snr
    (3, -1.500000_f32, 1.500000_f32), // lam_snr
    (3, -1.500000_f32, 1.500000_f32), // ch_snr
    (3, -0.500000_f32, 0.500000_f32), // dt_snr
    (3, -0.500000_f32, 0.500000_f32), // sor_snr
    (3, -0.500000_f32, 0.500000_f32), // c_len_beta
    (3, -0.500000_f32, 0.500000_f32), // c_len_lam
    (3, -0.500000_f32, 0.500000_f32), // c_len_dt
    (3, -0.500000_f32, 0.500000_f32), // c_len_ch
    (3, -0.120000_f32, 0.120000_f32), // c_rw_ga
    (3, -0.400000_f32, 0.400000_f32), // c_rw_beta
    (3, -0.400000_f32, 0.400000_f32), // c_rw_dt
    (3, -0.400000_f32, 0.400000_f32), // c_rw_ch
    (3, -0.250000_f32, 0.250000_f32), // c_rw_sor
    (3, -0.250000_f32, 0.250000_f32), // c_len_sor
    (3, -1.500000_f32, 1.500000_f32), // w_olam1
    (3, -1.500000_f32, 1.500000_f32), // w_olam2
    (0, -3.000000_f32, 0.800000_f32), // kappa_ch
    (0, -0.800000_f32, 0.800000_f32), // sor_par
    (0, -1.200000_f32, 0.800000_f32), // K_conf_par
    (0, -1.200000_f32, 1.000000_f32), // beta_hard_par
    (0, -1.500000_f32, 1.000000_f32), // lam_dsb_par
    (3, -1.000000_f32, 2.500000_f32), // tap_w_ema
    (3, -1.500000_f32, 1.500000_f32), // tap_w1
    (3, -1.500000_f32, 1.500000_f32), // tap_w2
    (3, -1.500000_f32, 1.500000_f32), // tap_w3
    (3, -1.500000_f32, 1.500000_f32), // tap_w4
];
const BASIS_SPECS: [(u8, f32, f32); N_BASIS] = [
    (3, -2.000000_f32, 2.000000_f32), // w12
    (3, -2.000000_f32, 2.000000_f32), // w21
    (3, -1.000000_f32, 1.000000_f32), // b_c1
    (3, -1.000000_f32, 1.000000_f32), // b_c2
    (3, -2.000000_f32, 2.000000_f32), // c_tq1
    (3, -2.000000_f32, 2.000000_f32), // c_tq2
    (3, -2.000000_f32, 2.000000_f32), // c_tms1
    (3, -2.000000_f32, 2.000000_f32), // c_tms2
    (3, -2.000000_f32, 2.000000_f32), // c_tnb
    (3, -2.000000_f32, 2.000000_f32), // c_tcof1
    (3, -2.000000_f32, 2.000000_f32), // c_tcof2
];
const MAT_SPECS: [(u8, f32, f32); 4] = [
    (3, -1.500000_f32, 1.500000_f32), // M_c1
    (3, -1.500000_f32, 1.500000_f32), // M_c2
    (3, -2.000000_f32, 2.000000_f32), // M_q1
    (3, -2.000000_f32, 2.000000_f32), // M_q2
];
const MAT_COLS: [usize; 4] = [8, 10, 9, 8];

fn rate_index(rate: f64) -> usize {
    (1..RATES.len()).fold(0, |best, i| if (rate - RATES[i]).abs() < (rate - RATES[best]).abs() { i } else { best })
}

fn choose_bucket(n: usize, k: usize, mean_rw: f64) -> usize {
    let ri = rate_index(k as f64 / n as f64);
    let tier = usize::from(n > 1600);
    match ri {
        0 => {
            let b = if mean_rw <= 6.5 { 0 } else if mean_rw <= 7.5 { 1 } else if mean_rw <= 8.5 { 2 } else { 3 };
            b * 2 + tier
        }
        1 => {
            let b = if mean_rw <= 6.0 { 0 } else if mean_rw <= 8.0 { 1 } else { 2 };
            8 + b * 2 + tier
        }
        _ => 14 + tier,
    }
}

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

#[inline]
fn apply_spec(spec: (u8, f32, f32), raw: f32) -> f32 {
    let (kind, lo, hi) = spec;
    match kind {
        0 => raw.clamp(lo, hi).exp(),
        1 => 1.0 - raw.clamp(lo, hi).exp(),
        2 => lo + (hi - lo) / (1.0 + (-raw).exp()),
        _ => raw.clamp(lo, hi),
    }
}

struct Bucket {
    c: [[f32; STEPS]; N_CURVES],
    s: [f32; N_SCALARS],
    b: [[f32; 3]; N_BASIS],
    m_c1: [[f32; 8]; 3],
    m_c2: [[f32; 10]; 3],
    m_q1: [[f32; 9]; 3],
    m_q2: [[f32; 8]; 3],
}

fn decode_bucket(bytes: &[u8]) -> Bucket {
    assert_eq!(bytes.len(), BUCKET_BYTES);
    let mut off = 0usize;
    let mut next_f16 = || {
        let w = u16::from_le_bytes([bytes[off], bytes[off + 1]]);
        off += 2;
        half_to_f32(w)
    };
    let mut c = [[0.0f32; STEPS]; N_CURVES];
    for ci in 0..N_CURVES {
        let sp = CURVE_SPECS[ci];
        for t in 0..STEPS {
            c[ci][t] = apply_spec(sp, next_f16());
        }
    }
    let mut s = [0.0f32; N_SCALARS];
    for si in 0..N_SCALARS {
        s[si] = apply_spec(SCALAR_SPECS[si], next_f16());
    }
    let mut b = [[0.0f32; 3]; N_BASIS];
    for bi in 0..N_BASIS {
        let sp = BASIS_SPECS[bi];
        for k in 0..3 {
            b[bi][k] = apply_spec(sp, next_f16());
        }
    }
    let mut m_c1 = [[0.0f32; 8]; 3];
    for r in 0..3 { for j in 0..MAT_COLS[0] { m_c1[r][j] = apply_spec(MAT_SPECS[0], next_f16()); } }
    let mut m_c2 = [[0.0f32; 10]; 3];
    for r in 0..3 { for j in 0..MAT_COLS[1] { m_c2[r][j] = apply_spec(MAT_SPECS[1], next_f16()); } }
    let mut m_q1 = [[0.0f32; 9]; 3];
    for r in 0..3 { for j in 0..MAT_COLS[2] { m_q1[r][j] = apply_spec(MAT_SPECS[2], next_f16()); } }
    let mut m_q2 = [[0.0f32; 8]; 3];
    for r in 0..3 { for j in 0..MAT_COLS[3] { m_q2[r][j] = apply_spec(MAT_SPECS[3], next_f16()); } }
    assert_eq!(off, BUCKET_BYTES);
    Bucket { c, s, b, m_c1, m_c2, m_q1, m_q2 }
}

// ------------------------------------------------------------------ embedded payload
const B85_ALPHABET: &[u8; 85] = b"0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ.-:+=^!/*?&<>()[]{}@%$#";

fn b85_digit(byte: u8) -> u32 {
    B85_ALPHABET.iter().position(|&c| c == byte).expect("invalid Base85") as u32
}

fn b85_bytes(encoded: &str, out: &mut Vec<u8>) {
    let raw = encoded.as_bytes();
    let mut i = 0;
    while i < raw.len() {
        let mut v = 0u64;
        for &byte in &raw[i..i + 5] {
            v = v * 85 + u64::from(b85_digit(byte));
        }
        out.extend_from_slice(&(v as u32).to_be_bytes());
        i += 5;
    }
}

struct Bits<'a> { data: &'a [u8], pos: usize, bit: u32 }
impl Bits<'_> {
    fn take(&mut self, n: u32) -> u32 {
        let mut v = 0u32;
        for i in 0..n {
            let b = self.data[self.pos];
            v |= u32::from((b >> self.bit) & 1) << i;
            self.bit += 1;
            if self.bit == 8 { self.bit = 0; self.pos += 1; }
        }
        v
    }
    fn align(&mut self) { if self.bit != 0 { self.bit = 0; self.pos += 1; } }
    fn u16(&mut self) -> usize {
        let v = self.data[self.pos] as usize | ((self.data[self.pos + 1] as usize) << 8);
        self.pos += 2;
        v
    }
}

struct Huff { counts: [u16; 16], symbols: Vec<u16> }
impl Huff {
    fn new(lengths: &[u8]) -> Self {
        let mut counts = [0u16; 16];
        for &l in lengths { if l > 0 { counts[l as usize] += 1; } }
        let mut offsets = [0u16; 16];
        for l in 1..15 { offsets[l + 1] = offsets[l] + counts[l]; }
        let mut symbols = vec![0u16; offsets[15] as usize + counts[15] as usize];
        let mut cur = offsets;
        for (sym, &l) in lengths.iter().enumerate() {
            if l > 0 { symbols[cur[l as usize] as usize] = sym as u16; cur[l as usize] += 1; }
        }
        Self { counts, symbols }
    }
    fn decode(&self, bits: &mut Bits<'_>) -> u16 {
        let (mut code, mut first, mut idx) = (0i32, 0i32, 0i32);
        for l in 1..16 {
            code |= bits.take(1) as i32;
            let cnt = i32::from(self.counts[l]);
            if code - first < cnt { return self.symbols[(idx + code - first) as usize]; }
            idx += cnt;
            first = (first + cnt) << 1;
            code <<= 1;
        }
        panic!("invalid Huffman code")
    }
}

const LEN_BASE: [u16; 29] = [3,4,5,6,7,8,9,10,11,13,15,17,19,23,27,31,35,43,51,59,67,83,99,115,131,163,195,227,258];
const LEN_EXTRA: [u8; 29] = [0,0,0,0,0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3,4,4,4,4,5,5,5,5,0];
const DIST_BASE: [u16; 30] = [1,2,3,4,5,7,9,13,17,25,33,49,65,97,129,193,257,385,513,769,1025,1537,2049,3073,4097,6145,8193,12289,16385,24577];
const DIST_EXTRA: [u8; 30] = [0,0,0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13];

fn inflate_codes(bits: &mut Bits<'_>, lit: &Huff, dist: &Huff, out: &mut Vec<u8>) {
    loop {
        match lit.decode(bits) {
            s @ 0..=255 => out.push(s as u8),
            256 => return,
            s @ 257..=285 => {
                let sl = (s - 257) as usize;
                let len = usize::from(LEN_BASE[sl]) + bits.take(u32::from(LEN_EXTRA[sl])) as usize;
                let ds = dist.decode(bits) as usize;
                let d = usize::from(DIST_BASE[ds]) + bits.take(u32::from(DIST_EXTRA[ds])) as usize;
                for _ in 0..len { out.push(out[out.len() - d]); }
            }
            _ => panic!("bad deflate symbol"),
        }
    }
}

fn inflate(data: &[u8], out: &mut Vec<u8>) {
    let mut bits = Bits { data, pos: 0, bit: 0 };
    loop {
        let last = bits.take(1);
        match bits.take(2) {
            0 => {
                bits.align();
                let len = bits.u16();
                let _chk = bits.u16();
                out.extend_from_slice(&data[bits.pos..bits.pos + len]);
                bits.pos += len;
            }
            1 => {
                let mut lengths = [0u8; 288];
                lengths[..144].fill(8); lengths[144..256].fill(9);
                lengths[256..280].fill(7); lengths[280..].fill(8);
                inflate_codes(&mut bits, &Huff::new(&lengths), &Huff::new(&[5u8; 32]), out);
            }
            2 => {
                let nlit = bits.take(5) as usize + 257;
                let ndist = bits.take(5) as usize + 1;
                let ncode = bits.take(4) as usize + 4;
                let order = [16usize,17,18,0,8,7,9,6,10,5,11,4,12,3,13,2,14,1,15];
                let mut cl = [0u8; 19];
                for &sl in order.iter().take(ncode) { cl[sl] = bits.take(3) as u8; }
                let ch = Huff::new(&cl);
                let mut lengths = vec![0u8; nlit + ndist];
                let mut i = 0;
                while i < lengths.len() {
                    match ch.decode(&mut bits) {
                        v @ 0..=15 => { lengths[i] = v as u8; i += 1; }
                        16 => { let p = lengths[i - 1]; let r = 3 + bits.take(2) as usize; for _ in 0..r { lengths[i] = p; i += 1; } }
                        17 => { i += 3 + bits.take(3) as usize; }
                        18 => { i += 11 + bits.take(7) as usize; }
                        _ => panic!("bad code length"),
                    }
                }
                inflate_codes(&mut bits, &Huff::new(&lengths[..nlit]), &Huff::new(&lengths[nlit..]), out);
            }
            _ => panic!("invalid deflate block"),
        }
        if last == 1 { break; }
    }
}

fn load_bucket(index: usize) -> Bucket {
    let mut packed = Vec::with_capacity(PAYLOAD.len() / 5 * 4);
    b85_bytes(PAYLOAD, &mut packed);
    packed.truncate(PAYLOAD_COMPRESSED);
    let total = N_BUCKETS * BUCKET_BYTES;
    let mut raw = Vec::with_capacity(total);
    inflate(&packed, &mut raw);
    assert_eq!(raw.len(), total);
    for b in 1..N_BUCKETS {
        for i in 0..BUCKET_BYTES {
            let at = b * BUCKET_BYTES + i;
            raw[at] = raw[at].wrapping_add(raw[at - BUCKET_BYTES]);
        }
    }
    decode_bucket(&raw[index * BUCKET_BYTES..(index + 1) * BUCKET_BYTES])
}

// ------------------------------------------------------------------ geometry
#[derive(Clone)]
struct Graph {
    row_ptr: Vec<usize>,
    row_cols: Vec<usize>,
    row_w: Vec<usize>,
    col_deg: Vec<usize>,
}

impl Graph {
    fn from_rows(rows: &[Vec<usize>], n: usize) -> Self {
        let mut g = Self {
            row_ptr: Vec::with_capacity(rows.len() + 1),
            row_cols: Vec::new(),
            row_w: Vec::with_capacity(rows.len()),
            col_deg: vec![0; n],
        };
        g.row_ptr.push(0);
        for row in rows {
            g.row_cols.extend_from_slice(row);
            g.row_ptr.push(g.row_cols.len());
            g.row_w.push(row.len());
            for &c in row { g.col_deg[c] += 1; }
        }
        g
    }
    fn rows(&self) -> impl Iterator<Item = &[usize]> {
        self.row_ptr.windows(2).map(|p| &self.row_cols[p[0]..p[1]])
    }
}

struct Code {
    n: usize,
    k: usize,
    m: usize,
    full: Graph,
    info_graph: Graph,
    info_cols: Vec<usize>,
    parity_cols: Option<Vec<usize>>,
    is_par: Vec<bool>,
}

fn build_code(full: Graph) -> Code {
    let n = full.col_deg.len();
    let m = full.row_w.len();
    let mut parity = Vec::with_capacity(m);
    if m < n {
        let k = n - m;
        let tail_ok = (k..n).all(|c| full.col_deg[c] == 1)
            && full.rows().all(|row| row.iter().filter(|&&c| c >= k).count() == 1);
        if tail_ok {
            for row in full.rows() {
                parity.push(row.iter().copied().find(|&c| c >= k).unwrap());
            }
        }
    }
    if parity.is_empty() && m > 0 {
        let mut used = vec![false; n];
        let mut chosen = Vec::with_capacity(m);
        for row in full.rows() {
            if let Some(c) = row.iter().copied().filter(|&c| full.col_deg[c] == 1 && !used[c]).max() {
                used[c] = true;
                chosen.push(c);
            } else {
                break;
            }
        }
        if chosen.len() == m { parity = chosen; }
    }
    if parity.len() == m && m > 0 {
        let mut is_par = vec![false; n];
        for &c in &parity { is_par[c] = true; }
        let mut spin_of = vec![usize::MAX; n];
        let mut info_cols = Vec::with_capacity(n - m);
        for c in 0..n {
            if !is_par[c] {
                spin_of[c] = info_cols.len();
                info_cols.push(c);
            }
        }
        let info_rows: Vec<Vec<usize>> = full.rows().zip(&parity)
            .map(|(row, &p)| row.iter().copied().filter(|&c| c != p).map(|c| spin_of[c]).collect())
            .collect();
        let info_graph = Graph::from_rows(&info_rows, info_cols.len());
        Code { n, k: info_cols.len(), m, full, info_graph, info_cols, parity_cols: Some(parity), is_par }
    } else {
        Code {
            n, k: n, m, info_graph: full.clone(), full,
            info_cols: (0..n).collect(), parity_cols: None, is_par: vec![false; n],
        }
    }
}

fn common_rows(g: &Graph, a: usize, b: usize) -> usize {
    let (mut x, mut y) = (g.row_ptr[a], g.row_ptr[b]);
    let (xe, ye) = (g.row_ptr[a + 1], g.row_ptr[b + 1]);
    let mut c = 0;
    while x < xe && y < ye {
        match g.row_cols[x].cmp(&g.row_cols[y]) {
            std::cmp::Ordering::Less => x += 1,
            std::cmp::Ordering::Greater => y += 1,
            std::cmp::Ordering::Equal => { c += 1; x += 1; y += 1; }
        }
    }
    c
}

fn cycles_full(code: &Code) -> (Vec<f32>, Vec<f32>) {
    let g = &code.info_graph;
    let m = g.row_w.len();
    let k = g.col_deg.len();
    let mut col_rows: Vec<Vec<usize>> = vec![Vec::new(); k];
    for (r, row) in g.rows().enumerate() {
        for &c in row { col_rows[c].push(r); }
    }
    let mut c4_check = vec![0u64; m];
    let mut counts = vec![0u32; m];
    let mut touched = Vec::new();
    for (r, row) in g.rows().enumerate() {
        for &c in row {
            for &s in &col_rows[c] {
                if s != r {
                    if counts[s] == 0 { touched.push(s); }
                    counts[s] += 1;
                }
            }
        }
        for &s in &touched {
            let cm = u64::from(counts[s]);
            c4_check[r] += cm * (cm - 1) / 2;
            counts[s] = 0;
        }
        touched.clear();
    }
    let mut lc4_i = vec![0.0f32; code.n];
    for (ci, rows) in col_rows.iter().enumerate() {
        let d = rows.len();
        if d < 2 { continue; }
        let mut sum = 0u64;
        for i in 0..d {
            for j in 0..d {
                if i != j { sum += common_rows(g, rows[i], rows[j]) as u64 - 1; }
            }
        }
        lc4_i[code.info_cols[ci]] = ((1.0 + (sum / 2) as f64).ln() / 4.0) as f32;
    }
    let lc4_m = c4_check.into_iter().map(|c| ((1.0 + c as f64).ln() / 3.0) as f32).collect();
    (lc4_m, lc4_i)
}

// ------------------------------------------------------------------ scanner
fn bad_input(msg: &'static str) -> io::Error { io::Error::new(io::ErrorKind::InvalidData, msg) }
fn parse<T: FromStr>(tok: &[u8]) -> io::Result<T> {
    std::str::from_utf8(tok).ok().and_then(|s| s.parse().ok()).ok_or_else(|| bad_input("bad number"))
}
struct Scanner<R> { reader: R, spill: Vec<u8> }
impl<R: BufRead> Scanner<R> {
    fn skip_ws(&mut self) -> io::Result<()> {
        loop {
            let buf = self.reader.fill_buf()?;
            if buf.is_empty() { return Err(io::ErrorKind::UnexpectedEof.into()); }
            if let Some(n) = buf.iter().position(|b| !b.is_ascii_whitespace()) {
                self.reader.consume(n);
                return Ok(());
            }
            let n = buf.len();
            self.reader.consume(n);
        }
    }
    fn number<T: FromStr>(&mut self) -> io::Result<T> {
        self.skip_ws()?;
        self.spill.clear();
        loop {
            let buf = self.reader.fill_buf()?;
            if buf.is_empty() { return parse(&self.spill); }
            if let Some(n) = buf.iter().position(u8::is_ascii_whitespace) {
                let v = if self.spill.is_empty() { parse(&buf[..n]) } else {
                    self.spill.extend_from_slice(&buf[..n]);
                    parse(&self.spill)
                };
                self.reader.consume(n + 1);
                return v;
            }
            let n = buf.len();
            self.spill.extend_from_slice(buf);
            self.reader.consume(n);
        }
    }
    fn bit(&mut self) -> io::Result<bool> {
        self.skip_ws()?;
        let b = self.reader.fill_buf()?[0];
        self.reader.consume(1);
        match b { b'0' => Ok(false), b'1' => Ok(true), _ => Err(bad_input("expected bit")) }
    }
}

fn read_graph<R: BufRead>(scan: &mut Scanner<R>, n: usize, m: usize) -> io::Result<Graph> {
    let mut rows = Vec::with_capacity(m);
    for _ in 0..m {
        let mut row = Vec::new();
        for i in 0..n { if scan.bit()? { row.push(i); } }
        rows.push(row);
    }
    Ok(Graph::from_rows(&rows, n))
}

fn snr_offset(n: usize, m: usize, snr: f32) -> f32 {
    if snr.is_finite() { ((snr - SNR_MID[rate_index((n - m) as f64 / n as f64)]) * 0.5).clamp(-2.0, 2.0) } else { 0.0 }
}

// ------------------------------------------------------------------ SIMD lanes math
#[inline(always)] fn lmul(a: Lanes, b: Lanes) -> Lanes { array::from_fn(|l| a[l] * b[l]) }
#[inline(always)] fn ladd(a: Lanes, b: Lanes) -> Lanes { array::from_fn(|l| a[l] + b[l]) }
#[inline(always)] fn lsub(a: Lanes, b: Lanes) -> Lanes { array::from_fn(|l| a[l] - b[l]) }
#[inline(always)] fn ldiv(a: Lanes, b: Lanes) -> Lanes { array::from_fn(|l| a[l] / b[l]) }
#[inline(always)] fn lscaled(a: f32, b: Lanes) -> Lanes { b.map(|v| a * v) }
#[inline(always)] fn clamp_l(x: Lanes, lo: f32, hi: f32) -> Lanes { array::from_fn(|l| x[l].clamp(lo, hi)) }
#[inline(always)] fn tanh_scalar(x: f32) -> f32 { x.tanh() }
#[inline(always)] fn tanh1(x: f32) -> f32 { let e = (-2.0 * x.abs()).exp_m1(); (e / (e + 2.0)).copysign(x) }

#[cfg(target_arch = "x86_64")]
mod simd {
    #![allow(unsafe_op_in_unsafe_fn)]
    use super::{Lanes, ONE, WIDTH};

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
}

trait Math: Copy {
    fn tanh(x: Lanes) -> Lanes;
    fn exp(x: Lanes) -> Lanes;
    fn ln(x: Lanes) -> Lanes;
    fn atanh(x: Lanes) -> Lanes {
        let v = clamp_l(x, -0.999999, 0.999999);
        lscaled(0.5, Self::ln(ldiv(ladd(ONE, v), ladd(ONE, v.map(|a| -a)))))
    }
    #[inline(always)]
    fn lse2(a0: Lanes, a1: Lanes, b0: Lanes, b1: Lanes) -> Lanes {
        let ma = array::from_fn(|i| a0[i].max(a1[i]));
        let mb = array::from_fn(|i| b0[i].max(b1[i]));
        let x = array::from_fn(|i| a0[i].min(a1[i]) - ma[i]);
        let y = array::from_fn(|i| b0[i].min(b1[i]) - mb[i]);
        ladd(lsub(ma, mb), Self::ln(ldiv(ladd(ONE, Self::exp(x)), ladd(ONE, Self::exp(y)))))
    }
}

#[derive(Clone, Copy)]
struct ScalarMath;
impl Math for ScalarMath {
    #[inline(always)] fn tanh(x: Lanes) -> Lanes { x.map(tanh_scalar) }
    #[inline(always)] fn exp(x: Lanes) -> Lanes { x.map(f32::exp) }
    #[inline(always)] fn ln(x: Lanes) -> Lanes { x.map(f32::ln) }
}

#[derive(Clone, Copy)]
struct AvxMath;
impl Math for AvxMath {
    #[inline(always)] fn tanh(x: Lanes) -> Lanes {
        #[cfg(target_arch = "x86_64")] { unsafe { simd::tanh8(x) } }
        #[cfg(not(target_arch = "x86_64"))] { x.map(tanh_scalar) }
    }
    #[inline(always)] fn exp(x: Lanes) -> Lanes {
        #[cfg(target_arch = "x86_64")] { unsafe { simd::exp8(x) } }
        #[cfg(not(target_arch = "x86_64"))] { x.map(f32::exp) }
    }
    #[inline(always)] fn ln(x: Lanes) -> Lanes {
        #[cfg(target_arch = "x86_64")] { unsafe { simd::ln8(x) } }
        #[cfg(not(target_arch = "x86_64"))] { x.map(f32::ln) }
    }
    #[inline(always)] fn atanh(x: Lanes) -> Lanes {
        #[cfg(target_arch = "x86_64")] { simd::atanh8(x) }
        #[cfg(not(target_arch = "x86_64"))] {
            let v = clamp_l(x, -0.999999, 0.999999);
            lscaled(0.5, Self::ln(ldiv(ladd(ONE, v), ladd(ONE, v.map(|a| -a)))))
        }
    }
}

// ------------------------------------------------------------------ precomputed schedule
fn cos3_eval(p: [f32; 3], t: usize) -> f32 {
    let tf = t as f32 / 49.0;
    p[0] + p[1] * (std::f32::consts::PI * tf).cos() + p[2] * (2.0 * std::f32::consts::PI * tf).cos()
}

struct Step {
    beta_i: f32, beta_p: f32,
    rchk_bi: f32, rchk_bp: f32,
    gcav_i: f32, gcav_p: f32,
    eta_nag: f32,
    alpha: f32, ga: f32, ga_eps: f32,
    c_ext_qam: f32, c_ext_u: f32, c_ch_raw: f32,
    q_qam: f32,
    k_cac: f32, k_cac_hp: f32, k_nb_sat: f32, k_nb_unsat: f32, k_chi: f32, k_iso: f32,
    sig_chk: f32,
    omega: f32, tau: f32, mf: f32, inv_mf: f32,
    gtap_bi: f32, gtap_bp: f32,
    c_pre: f32, k_sfc: f32, rho_sfc: f32, ema: f32,
    kappa_gate: f32, kappa_opp: f32,
    rho_ecac: f32, alpha_ecac: f32, k_ecac: f32,
    rho_ech: f32, k_ech: f32,
    c_ch_i: f32, c_ch_p: f32, rho_ch: f32, c_qam_dir: f32,
    kconf_i: f32, kconf_p: f32, eta_tr: f32,
    rho_q1: f32, rho_q2: f32, rho_c1: f32, rho_c2: f32, rho_w: f32, rho_cac: f32,
    c_f: f32, c_v: f32, c_qam_hvp: f32, gamma_nb: f32, eps_hvp: f32,
    gamma_hvp_echo: f32, eta_hvp: f32,
    c_pred_f: f32, c_pred_v: f32,
    bh_i: f32, bh_p: f32, lam_dsb: f32, gtap_dsb: f32,
    g_low: f32, rho_ou: f32, sig_ou: f32, c_ou: f32,
    sig_base: f32, sig_frust: f32, sig_unc: f32,
    rho_rms: f32, c_rms: f32,
    dt_i: f32, dt_p: f32, mu_i: f32, mu_p: f32,
    sor_i: f32, sor_p: f32, c_cheb: f32,
    mou: f32,
    // Cosine-evaluated basis weights for this step
    w12: f32, w21: f32, b_c1: f32, b_c2: f32,
    c_tq1: f32, c_tq2: f32, c_tms1: f32, c_tms2: f32, c_tnb: f32, c_tcof1: f32, c_tcof2: f32,
    mc1: [f32; 8], mc2: [f32; 10], mq1: [f32; 9], mq2: [f32; 8],
}

struct Schedule {
    steps: Vec<Step>,
    lrow_ls: Vec<f32>,  // STEPS * m: lrow * lscale
    ds: Vec<f32>,       // STEPS * n: ds_eff (including c_chk_par on parity)
    ds_dsb: Vec<f32>,   // STEPS * n: ds_eff * (lam_dsb_par on parity)
    dts: Vec<f32>,      // STEPS * n
    lc4_m: Vec<f32>,
    inv_d: Vec<f32>,
    // Init & global scalars
    c0_i: f32, c0_p: f32,
    sigma_u0: f32, sigma_v0: f32, sigma_em0: f32, kappa0: f32, pert_floor: f32,
    a_div: f32, sigma_q0: f32, sigma_w0: f32, w_unif_mix: f32,
    w_olam1: f32, w_olam2: f32, kappa_ch: f32,
    tap_w_ema: f32, tap_w1: f32, tap_w2: f32, tap_w3: f32, tap_w4: f32,
}

impl Schedule {
    fn new(b: &Bucket, code: &Code, lc4_m: &[f32], lc4_i: &[f32], delta: f32) -> Self {
        let (n, m) = (code.n, code.m);
        let mean_rw = if m == 0 { 7.0 } else { code.full.row_cols.len() as f32 / m as f32 };
        let log_n = (n as f64 / 1296.0).ln() as f32;
        let rw_off = mean_rw - 7.0;
        let s = &b.s;
        let bscale = (s[S_BETA_SNR] * delta + s[S_C_LEN_BETA] * log_n + s[S_C_RW_BETA] * rw_off).exp();
        let lscale = (s[S_LAM_SNR] * delta + s[S_C_LEN_LAM] * log_n).exp();
        let cscale = (s[S_CH_SNR] * delta + s[S_C_LEN_CH] * log_n + s[S_C_RW_CH] * rw_off).exp();
        let dt_len = (s[S_DT_SNR] * delta + s[S_C_LEN_DT] * log_n + s[S_C_RW_DT] * rw_off).exp();
        let sor_len = (s[S_SOR_SNR] * delta + s[S_C_LEN_SOR] * log_n + s[S_C_RW_SOR] * rw_off).exp();
        let log_d: Vec<f32> = code.full.col_deg.iter().map(|&d| (d.max(1) as f64).ln() as f32).collect();
        let inv_d: Vec<f32> = code.full.col_deg.iter().map(|&d| 1.0 / d.max(1) as f32).collect();

        let mut steps = Vec::with_capacity(STEPS);
        let mut lrow_ls = vec![0.0f32; STEPS * m];
        let mut ds = vec![0.0f32; STEPS * n];
        let mut ds_dsb = vec![0.0f32; STEPS * n];
        let mut dts = vec![0.0f32; STEPS * n];

        for t in 0..STEPS {
            let c = |ci: usize| b.c[ci][t];
            let rchk = c(C_DELTA_CHK).exp();
            let beta_base = c(C_BETA) * bscale;
            let beta_i = beta_base;
            let beta_p = beta_base * c(C_BETA_PAR_M);
            let ga = (c(C_GAMMA_A) + s[S_C_RW_GA] * rw_off).clamp(0.65, 1.15);
            let mf = c(C_LOG_MF).exp();
            let c_chk_par = c(C_C_CHK_PAR);
            let lam_dsb_par = s[S_LAM_DSB_PAR];
            let g_deg = c(C_GAMMA_DEG);
            let g_tdeg = c(C_GAMMA_TAP_DEG);
            let g_tc4 = c(C_GAMMA_TAP_C4);
            let lam0 = c(C_LAMBDA0);
            let eta_rw = c(C_ETA_RW);
            let g_c4 = c(C_GAMMA_C4);
            for r in 0..m {
                let w = code.full.row_w[r] as f32 - 7.0;
                lrow_ls[t * m + r] = lam0 * (eta_rw * w - g_c4 * lc4_m[r]).exp() * lscale;
            }
            for i in 0..n {
                let base_ds = (-g_deg * log_d[i]).exp();
                let d_eff = if code.is_par[i] { base_ds * c_chk_par } else { base_ds };
                ds[t * n + i] = d_eff;
                ds_dsb[t * n + i] = if code.is_par[i] { d_eff * lam_dsb_par } else { d_eff };
                dts[t * n + i] = (-g_tdeg * log_d[i] + g_tc4 * lc4_i[i]).exp();
            }
            let eval_row = |mat: &[[f32; 8]; 3]| -> [f32; 8] {
                array::from_fn(|j| cos3_eval([mat[0][j], mat[1][j], mat[2][j]], t))
            };
            let mc1 = eval_row(&b.m_c1);
            let mc2: [f32; 10] = array::from_fn(|j| cos3_eval([b.m_c2[0][j], b.m_c2[1][j], b.m_c2[2][j]], t));
            let mq1: [f32; 9] = array::from_fn(|j| cos3_eval([b.m_q1[0][j], b.m_q1[1][j], b.m_q1[2][j]], t));
            let mq2 = eval_row(&b.m_q2);
            let gtap = c(C_GAMMA_TAP);
            let dt_base = c(C_DT) * dt_len;
            let mu_base = c(C_MU);
            let sor_base = c(C_SOR_W) * sor_len;
            steps.push(Step {
                beta_i, beta_p,
                rchk_bi: rchk * beta_i, rchk_bp: rchk * beta_p,
                gcav_i: c(C_GAMMA_CAV), gcav_p: c(C_GAMMA_CAV_PAR),
                eta_nag: c(C_ETA_NAG),
                alpha: c(C_ALPHA_LOGGAP), ga, ga_eps: (1e-6_f32).powf(ga),
                c_ext_qam: c(C_C_EXT_QAM), c_ext_u: c(C_C_EXT_U), c_ch_raw: c(C_C_CH) * cscale,
                q_qam: c(C_Q_QAM),
                k_cac: c(C_K_CAC), k_cac_hp: c(C_K_CAC_HP), k_nb_sat: c(C_K_NB_SAT),
                k_nb_unsat: c(C_K_NB_UNSAT), k_chi: c(C_K_CHI), k_iso: c(C_K_ISO),
                sig_chk: c(C_SIG_CHK_LOG),
                omega: c(C_OMEGA), tau: c(C_TAU), mf, inv_mf: 1.0 / mf,
                gtap_bi: gtap * bscale * rchk,
                gtap_bp: gtap * c(C_GAMMA_TAP_PAR) * bscale * rchk,
                c_pre: c(C_C_PRE_LOG), k_sfc: c(C_K_SFC), rho_sfc: c(C_RHO_SFC), ema: c(C_EMA),
                kappa_gate: c(C_KAPPA_GATE), kappa_opp: c(C_KAPPA_OPP),
                rho_ecac: c(C_RHO_ECAC), alpha_ecac: c(C_ALPHA_ECAC), k_ecac: c(C_K_ECAC),
                rho_ech: c(C_RHO_ECH), k_ech: c(C_K_ECH),
                c_ch_i: c(C_C_CH) * cscale, c_ch_p: c(C_C_CH) * c(C_C_CH_PAR) * cscale,
                rho_ch: c(C_RHO_CH), c_qam_dir: c(C_C_QAM_DIR),
                kconf_i: c(C_K_CONF), kconf_p: c(C_K_CONF) * s[S_K_CONF_PAR], eta_tr: c(C_ETA_TR),
                rho_q1: c(C_RHO_Q1), rho_q2: c(C_RHO_Q2), rho_c1: c(C_RHO_C1), rho_c2: c(C_RHO_C2),
                rho_w: c(C_RHO_W), rho_cac: c(C_RHO_CAC),
                c_f: c(C_C_F), c_v: c(C_C_V), c_qam_hvp: c(C_C_QAM_HVP),
                gamma_nb: c(C_GAMMA_NB), eps_hvp: c(C_EPS_HVP),
                gamma_hvp_echo: c(C_GAMMA_HVP_ECHO), eta_hvp: c(C_ETA_HVP),
                c_pred_f: c(C_C_PRED_F), c_pred_v: c(C_C_PRED_V),
                bh_i: c(C_BETA_HARD), bh_p: c(C_BETA_HARD) * s[S_BETA_HARD_PAR],
                lam_dsb: c(C_LAM_DSB), gtap_dsb: c(C_GTAP_DSB),
                g_low: c(C_G_LOW), rho_ou: c(C_RHO_OU), sig_ou: c(C_SIG_OU), c_ou: c(C_C_OU),
                sig_base: c(C_SIG_BASE_LOG), sig_frust: c(C_SIG_FRUST_LOG), sig_unc: c(C_SIG_UNC_LOG),
                rho_rms: c(C_RHO_RMS), c_rms: c(C_C_RMS_LOG),
                dt_i: dt_base, dt_p: dt_base * c(C_DT_PAR),
                mu_i: mu_base.clamp(0.0, 0.995), mu_p: (mu_base * c(C_MU_PAR)).clamp(0.0, 0.995),
                sor_i: sor_base, sor_p: sor_base * s[S_SOR_PAR], c_cheb: c(C_C_CHEB),
                mou: ((38.0 - t as f32) / 8.0).clamp(0.0, 1.0),
                w12: cos3_eval(b.b[B_W12], t), w21: cos3_eval(b.b[B_W21], t),
                b_c1: cos3_eval(b.b[B_B_C1], t), b_c2: cos3_eval(b.b[B_B_C2], t),
                c_tq1: cos3_eval(b.b[B_C_TQ1], t), c_tq2: cos3_eval(b.b[B_C_TQ2], t),
                c_tms1: cos3_eval(b.b[B_C_TMS1], t), c_tms2: cos3_eval(b.b[B_C_TMS2], t),
                c_tnb: cos3_eval(b.b[B_C_TNB], t),
                c_tcof1: cos3_eval(b.b[B_C_TCOF1], t), c_tcof2: cos3_eval(b.b[B_C_TCOF2], t),
                mc1, mc2, mq1, mq2,
            });
        }
        Self {
            steps, lrow_ls, ds, ds_dsb, dts, lc4_m: lc4_m.to_vec(), inv_d,
            c0_i: s[S_C0], c0_p: s[S_C0] * s[S_C0_PAR],
            sigma_u0: s[S_SIGMA_U0], sigma_v0: s[S_SIGMA_V0], sigma_em0: s[S_SIGMA_EM0],
            kappa0: s[S_KAPPA0], pert_floor: s[S_PERT_FLOOR],
            a_div: s[S_A_DIV], sigma_q0: s[S_SIGMA_Q0], sigma_w0: s[S_SIGMA_W0],
            w_unif_mix: s[S_W_UNIF_MIX],
            w_olam1: s[S_W_OLAM1], w_olam2: s[S_W_OLAM2], kappa_ch: s[S_KAPPA_CH],
            tap_w_ema: s[S_TAP_W_EMA], tap_w1: s[S_TAP_W1], tap_w2: s[S_TAP_W2],
            tap_w3: s[S_TAP_W3], tap_w4: s[S_TAP_W4],
        }
    }
}

// O(max row weight) row-local scratch (never O(E)).
struct RowScratch {
    x: Vec<Lanes>, y: Vec<Lanes>, out: Vec<Lanes>,
    f: Vec<Lanes>, cof1: Vec<Lanes>, cof2: Vec<Lanes>,
    aa: Vec<Lanes>, den: Vec<Lanes>, sp: Vec<Lanes>,
    p0: Vec<Lanes>, p1: Vec<Lanes>, s0: Vec<Lanes>, s1: Vec<Lanes>,
}
impl RowScratch {
    fn new(w: usize) -> Self {
        let sp = w + 1;
        Self {
            x: vec![ZERO; w], y: vec![ZERO; w], out: vec![ZERO; w],
            f: vec![ZERO; w], cof1: vec![ZERO; w], cof2: vec![ZERO; w],
            aa: vec![ZERO; w], den: vec![ZERO; w], sp: vec![ZERO; w],
            p0: vec![ONE; sp], p1: vec![ZERO; sp], s0: vec![ONE; sp], s1: vec![ZERO; sp],
        }
    }
    #[inline(always)]
    fn dual(&mut self, w: usize) -> Lanes {
        self.p0[0] = ONE; self.p1[0] = ZERO;
        for j in 0..w {
            let (p0, p1) = (self.p0[j], self.p1[j]);
            self.p1[j + 1] = ladd(lmul(p1, self.x[j]), lmul(p0, self.y[j]));
            self.p0[j + 1] = lmul(p0, self.x[j]);
        }
        self.s0[w] = ONE; self.s1[w] = ZERO;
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
    #[inline(always)]
    fn dual2(&mut self, w: usize, y2: &[Lanes]) -> (Lanes, Lanes) {
        self.p0[0] = ONE; self.p1[0] = ZERO;
        let mut q1_p = [ZERO; 16];
        let mut q1_s = [ZERO; 16];
        for j in 0..w {
            let (p0, p1, qp) = (self.p0[j], self.p1[j], q1_p[j]);
            self.p1[j + 1] = ladd(lmul(p1, self.x[j]), lmul(p0, self.y[j]));
            q1_p[j + 1] = ladd(lmul(qp, self.x[j]), lmul(p0, y2[j]));
            self.p0[j + 1] = lmul(p0, self.x[j]);
        }
        self.s0[w] = ONE; self.s1[w] = ZERO;
        q1_s[w] = ZERO;
        for j in (0..w).rev() {
            let (s0, s1, qs) = (self.s0[j + 1], self.s1[j + 1], q1_s[j + 1]);
            self.s1[j] = ladd(lmul(s1, self.x[j]), lmul(s0, self.y[j]));
            q1_s[j] = ladd(lmul(qs, self.x[j]), lmul(s0, y2[j]));
            self.s0[j] = lmul(s0, self.x[j]);
        }
        for i in 0..w {
            self.cof1[i] = ladd(lmul(self.p1[i], self.s0[i + 1]), lmul(self.p0[i], self.s1[i + 1]));
            self.cof2[i] = ladd(lmul(q1_p[i], self.s0[i + 1]), lmul(self.p0[i], q1_s[i + 1]));
        }
        (self.p1[w], q1_p[w])
    }
    #[inline(always)]
    fn exclusive_x(&mut self, w: usize) {
        self.p0[0] = ONE;
        for j in 0..w { self.p0[j + 1] = lmul(self.p0[j], self.x[j]); }
        self.s0[w] = ONE;
        for j in (0..w).rev() { self.s0[j] = lmul(self.s0[j + 1], self.x[j]); }
        for i in 0..w { self.out[i] = lmul(self.p0[i], self.s0[i + 1]); }
    }
}

struct Workspace {
    // Persistent O(N) node state
    u: Vec<Lanes>, v: Vec<Lanes>, du_prev: Vec<Lanes>,
    avg: Vec<Lanes>, chk1: Vec<Lanes>, chk2: Vec<Lanes>, chk3: Vec<Lanes>, chk4: Vec<Lanes>,
    ef: Vec<Lanes>, g2: Vec<Lanes>, prev: Vec<Lanes>, phi_prev: Vec<Lanes>,
    ni: Vec<Lanes>, le: Vec<Lanes>, q1: Vec<Lanes>, q2: Vec<Lanes>,
    e_ch: Vec<Lanes>, w_n: Vec<Lanes>,
    // Persistent O(M) check state
    em: Vec<Lanes>, c1: Vec<Lanes>, c2: Vec<Lanes>,
    // Intra-step O(N) scratch
    l_eff: Vec<Lanes>, h: Vec<Lanes>, lt: Vec<Lanes>,
    spin: Vec<Lanes>, chk: Vec<Lanes>,
    agg: Vec<Lanes>, gam: Vec<Lanes>, frust: Vec<Lanes>,
    ms1: Vec<Lanes>, ms2: Vec<Lanes>, mnb1: Vec<Lanes>, mcof1: Vec<Lanes>, mcof2: Vec<Lanes>,
    q1_old: Vec<Lanes>, q2_old: Vec<Lanes>,
    force1: Vec<Lanes>, force2: Vec<Lanes>, channel: Vec<Lanes>, pre: Vec<Lanes>,
    node_scale: Vec<Lanes>, dirbase: Vec<Lanes>, dir: Vec<Lanes>, tangent: Vec<Lanes>,
    jvp: Vec<Lanes>, s_pred: Vec<Lanes>, f_dsb: Vec<Lanes>, gam_dsb: Vec<Lanes>,
    z_node: Vec<Lanes>,
    // Intra-step O(M) row scalars
    row_lamf: Vec<Lanes>, z_chk: Vec<Lanes>,
    // Fixed per-tile channel data
    llr: Vec<Lanes>, ell: [Vec<Lanes>; 4], jpair: Vec<Lanes>, rms: Lanes,
    scratch: RowScratch,
    terminal: Vec<Lanes>,
}

impl Workspace {
    fn new(code: &Code) -> Self {
        let (n, m, k) = (code.n, code.m, code.k);
        let w = code.full.row_w.iter().copied().max().unwrap_or(1).max(1);
        Self {
            u: vec![ZERO; n], v: vec![ZERO; n], du_prev: vec![ZERO; n],
            avg: vec![ZERO; n], chk1: vec![ZERO; n], chk2: vec![ZERO; n], chk3: vec![ZERO; n], chk4: vec![ZERO; n],
            ef: vec![ZERO; n], g2: vec![ZERO; n], prev: vec![ZERO; n], phi_prev: vec![ZERO; n],
            ni: vec![ZERO; n], le: vec![ZERO; n], q1: vec![ZERO; n], q2: vec![ZERO; n],
            e_ch: vec![ONE; n], w_n: vec![ONE; n],
            em: vec![ONE; m], c1: vec![ZERO; m], c2: vec![ZERO; m],
            l_eff: vec![ZERO; n], h: vec![ZERO; n], lt: vec![ZERO; n],
            spin: vec![ZERO; n], chk: vec![ZERO; n],
            agg: vec![ZERO; n], gam: vec![ZERO; n], frust: vec![ZERO; n],
            ms1: vec![ZERO; n], ms2: vec![ZERO; n], mnb1: vec![ZERO; n], mcof1: vec![ZERO; n], mcof2: vec![ZERO; n],
            q1_old: vec![ZERO; n], q2_old: vec![ZERO; n],
            force1: vec![ZERO; n], force2: vec![ZERO; n], channel: vec![ZERO; n], pre: vec![ONE; n],
            node_scale: vec![ZERO; n], dirbase: vec![ZERO; n], dir: vec![ZERO; n], tangent: vec![ZERO; n],
            jvp: vec![ZERO; n], s_pred: vec![ZERO; n], f_dsb: vec![ZERO; n], gam_dsb: vec![ZERO; n],
            z_node: vec![ZERO; n],
            row_lamf: vec![ZERO; m], z_chk: vec![ZERO; m],
            llr: vec![ZERO; n], ell: array::from_fn(|_| vec![ZERO; n / 2]),
            jpair: vec![ZERO; n], rms: ZERO,
            scratch: RowScratch::new(w),
            terminal: vec![ZERO; STATES * k],
        }
    }

    fn prepare(&mut self, code: &Code, llr: &[f32], qam: bool, snr: f32) -> bool {
        let n = code.n;
        self.llr.fill(ZERO);
        self.ell.iter_mut().for_each(|e| e.fill(ZERO));
        self.jpair.fill(ZERO);
        for (lane, word) in llr.chunks_exact(n).enumerate() {
            let mut sum = 0.0f32;
            for &v in word { sum += v * v; }
            self.rms[lane] = (sum / n as f32 + 1e-6).sqrt();
            for (dst, &v) in self.llr.iter_mut().zip(word) { dst[lane] = v; }
        }
        if !qam { return false; }
        let var = 0.5 * ((-LN10_OVER_10 * f64::from(snr)).exp_m1() + 1.0);
        if !(var > 0.0 && var.is_finite()) { return false; }
        let mut finite = true;
        for (lane, word) in llr.chunks_exact(n).enumerate() {
            for (j, pair) in word.chunks_exact(2).enumerate() {
                let (l0, l1) = (f64::from(pair[0]), f64::from(pair[1]));
                let y = (l1 + 0.4 / var).clamp(-30.0, 30.0);
                let z = 0.5 * (y.exp_m1() + 4.0).max(4.0).sqrt();
                let u = (if l0 >= 0.0 { 1.0 } else { -1.0 }) * (z + (z * z - 1.0).sqrt()).ln();
                let b = -0.2 / var;
                let vals = [3.0 * u + b, u - b, -3.0 * u + b, -u - b];
                for (e, v) in self.ell.iter_mut().zip(vals) {
                    e[j][lane] = v as f32;
                    finite &= e[j][lane].is_finite();
                }
            }
        }
        for j in 0..n / 2 {
            for lane in 0..WIDTH {
                let (a, b, c, d) = (self.ell[0][j][lane], self.ell[1][j][lane],
                                    self.ell[2][j][lane], self.ell[3][j][lane]);
                let jp = tanh_scalar(0.25 * ((a - b) - c + d));
                self.jpair[2 * j][lane] = jp;
                self.jpair[2 * j + 1][lane] = jp;
            }
        }
        finite
    }

    fn init(&mut self, code: &Code, sched: &Schedule, st: &mut [u64; WIDTH]) {
        let (n, m) = (code.n, code.m);
        let scale: Lanes = array::from_fn(|l| (sched.a_div * uniform(&mut st[l])).exp());
        for i in 0..n {
            let r = self.llr[i];
            let c0 = if code.is_par[i] { sched.c0_p } else { sched.c0_i };
            for l in 0..WIDTH {
                let conf = tanh_scalar(sched.kappa0 * r[l].abs());
                let low = sched.pert_floor + (1.0 - sched.pert_floor) * (1.0 - conf * conf);
                let w_mask = sched.w_unif_mix + (1.0 - sched.w_unif_mix) * low;
                let wn = (sched.sigma_w0 * scale[l] * w_mask * uniform(&mut st[l])).clamp(-2.0, 2.0).exp();
                self.w_n[i][l] = wn;
                let leff = r[l] * wn;
                let eps = if uniform(&mut st[l]) < 0.0 { -1.0 } else { 1.0 };
                self.u[i][l] = c0 * leff + sched.sigma_u0 * scale[l] * self.rms[l] * low * eps;
                self.v[i][l] = sched.sigma_v0 * scale[l] * self.rms[l] * uniform(&mut st[l]);
                self.q1[i][l] = sched.sigma_q0 * uniform(&mut st[l]);
                self.q2[i][l] = sched.sigma_q0 * uniform(&mut st[l]);
            }
        }
        for r in 0..m {
            for l in 0..WIDTH {
                self.em[r][l] = (sched.sigma_em0 * scale[l] * uniform(&mut st[l])).exp().clamp(0.2, 8.0);
            }
        }
        self.du_prev.fill(ZERO); self.avg.fill(ZERO);
        self.chk1.fill(ZERO); self.chk2.fill(ZERO); self.chk3.fill(ZERO); self.chk4.fill(ZERO);
        self.ef.fill(ZERO); self.g2.fill(ZERO); self.prev.fill(ZERO); self.phi_prev.fill(ZERO);
        self.ni.fill(ZERO); self.le.fill(ZERO);
        self.e_ch.fill(ONE); self.c1.fill(ZERO); self.c2.fill(ZERO);
    }

    #[inline(always)]
    fn smooth_pow<M: Math>(a: Lanes, ga: f32, ga_eps: f32) -> Lanes {
        if (ga - 1.0).abs() < 1e-6 { return a; }
        let abs_a = a.map(f32::abs);
        let mag = lsub(M::exp(lscaled(ga, M::ln(ladd(abs_a, [1e-6; WIDTH])))), [ga_eps; WIDTH]);
        array::from_fn(|l| if a[l] >= 0.0 { mag[l] } else { -mag[l] })
    }

    #[inline(always)]
    fn step<M: Math>(&mut self, code: &Code, sched: &Schedule, t: usize, has_ell: bool) {
        let step = &sched.steps[t];
        let (n, m) = (code.n, code.m);
        let mou = step.mou;
        // 1. Node spins & QAM extrinsic h
        for i in 0..n {
            if t < 38 {
                self.w_n[i] = lsub(ONE, lscaled(step.rho_w, lsub(ONE, self.w_n[i])));
            } else {
                self.w_n[i] = ONE;
            }
            let leff = lmul(self.llr[i], self.w_n[i]);
            self.l_eff[i] = leff;
            let xb = ladd(self.u[i], lscaled(step.eta_nag, self.v[i]));
            let (bi, rbi, gcav) = if code.is_par[i] {
                (step.beta_p, step.rchk_bp, step.gcav_p)
            } else {
                (step.beta_i, step.rchk_bi, step.gcav_i)
            };
            self.spin[i] = M::tanh(clamp_l(lscaled(bi, xb), -12.0, 12.0));
            let xc = lscaled(rbi, lsub(xb, lscaled(gcav * sched.inv_d[i], self.prev[i])));
            self.chk[i] = M::tanh(clamp_l(xc, -12.0, 12.0));
            self.h[i] = clamp_l(ladd(
                lscaled(step.c_ext_qam, self.prev[i]),
                lscaled(step.c_ext_u, lsub(self.u[i], lscaled(step.c_ch_raw, leff))),
            ), -18.0, 18.0);
        }
        // 2. 16-QAM pair demap
        if has_ell {
            let q = step.q_qam;
            let omq = 1.0 - q;
            for j in 0..n / 2 {
                let (c0, c1) = (2 * j, 2 * j + 1);
                let (h0, h1) = (self.h[c0], self.h[c1]);
                let (e0, e1, e2, e3) = (self.ell[0][j], self.ell[1][j], self.ell[2][j], self.ell[3][j]);
                let q0 = M::lse2(ladd(e0, h1), lsub(e1, h1), ladd(e2, h1), lsub(e3, h1));
                let q1 = M::lse2(ladd(e0, h0), lsub(e2, h0), ladd(e1, h0), lsub(e3, h0));
                self.lt[c0] = ladd(lscaled(omq, self.l_eff[c0]), lscaled(q, q0));
                self.lt[c1] = ladd(lscaled(omq, self.l_eff[c1]), lscaled(q, q1));
            }
        } else {
            self.lt.copy_from_slice(&self.l_eff);
        }
        // 3. Stage 1 check-row pass
        self.agg.fill(ZERO); self.gam.fill(ZERO); self.frust.fill(ZERO);
        self.ms1.fill(ZERO); self.ms2.fill(ZERO); self.mnb1.fill(ZERO);
        self.mcof1.fill(ZERO); self.mcof2.fill(ZERO);
        for (r, row) in code.full.rows().enumerate() {
            let dcols = row.len();
            if dcols == 0 { continue; }
            let inv_w = 1.0 / dcols as f32;
            let w_minus = (dcols as f32 - 1.0).max(1.0);
            let inv_w_minus = 1.0 / w_minus;
            let inv_wm_sqrt = 1.0 / w_minus.sqrt();
            let mut product = ONE;
            let mut phi_sum = ZERO;
            let mut chi_sum = ZERO;
            let mut qs1_sum = ZERO;
            let mut q2_sq = ZERO;
            let mut y2_buf = [ZERO; 16];
            for e in 0..dcols {
                let node = row[e];
                let sr = self.chk[node];
                let chi = lsub(ONE, lmul(sr, sr));
                self.scratch.x[e] = sr;
                self.scratch.y[e] = lmul(chi, self.q1[node]);
                y2_buf[e] = lmul(chi, self.q2[node]);
                product = lmul(product, sr);
                phi_sum = ladd(phi_sum, self.phi_prev[node]);
                chi_sum = ladd(chi_sum, chi);
                qs1_sum = ladd(qs1_sum, lmul(sr, self.q1[node]));
                q2_sq = ladd(q2_sq, lmul(self.q2[node], self.q2[node]));
            }
            let (p1_1, p1_2) = if dcols < 16 {
                self.scratch.dual2(dcols, &y2_buf)
            } else {
                let a = self.scratch.dual(dcols);
                self.scratch.cof1[..dcols].copy_from_slice(&self.scratch.out[..dcols]);
                for e in 0..dcols {
                    let node = row[e];
                    let sr = self.scratch.x[e];
                    self.scratch.y[e] = lmul(lsub(ONE, lmul(sr, sr)), self.q2[node]);
                }
                let b = self.scratch.dual(dcols);
                self.scratch.cof2[..dcols].copy_from_slice(&self.scratch.out[..dcols]);
                (a, b)
            };
            let phi_row = lscaled(inv_w, phi_sum);
            let mean_chi = lscaled(inv_w, chi_sum);
            let qs1_mean = lscaled(inv_w, qs1_sum);
            let q2_rms_m = lsub(lscaled(inv_w, q2_sq), [0.5; WIDTH]);
            let parity = product;
            let fm = lscaled(0.5, lsub(ONE, parity));
            let em_r = self.em[r];
            let iso = lsub(fm, phi_row).map(|v| v.max(0.0));
            let mut arg = ladd(
                ladd(lscaled(step.k_cac, lsub(ONE, em_r)), lscaled(step.k_cac_hp, lsub(em_r, parity))),
                lmul(ladd(lscaled(step.k_nb_sat, lsub(ONE, fm)), lscaled(step.k_nb_unsat, fm)), phi_row));
            arg = ladd(arg, ladd(lscaled(step.k_chi, lsub(mean_chi, [0.5; WIDTH])), lscaled(step.k_iso, iso)));
            if mou > 0.0 {
                arg = ladd(arg, lmul(lscaled(step.sig_chk, fm), self.z_chk[r]));
            }
            let mut lam = lscaled(sched.lrow_ls[t * m + r], M::exp(clamp_l(arg, -2.5, 2.5)));
            let em_c = clamp_l(lsub(em_r, ONE), -3.0, 3.0);
            let lc4 = [sched.lc4_m[r]; WIDTH];
            let dpar1 = clamp_l(lscaled(inv_wm_sqrt, p1_1), -2.5, 2.5);
            let dpar2 = clamp_l(lscaled(inv_wm_sqrt, p1_2), -2.5, 2.5);
            let (c1_o, c2_o) = (self.c1[r], self.c2[r]);
            let m1 = &step.mc1;
            let z1 = ladd(
                ladd(ladd(lscaled(m1[0], c1_o), lscaled(m1[1], c2_o)),
                     ladd(lscaled(m1[2], parity), lscaled(m1[3], em_c))),
                ladd(ladd(lscaled(m1[4], phi_row), lscaled(m1[5], lc4)),
                     ladd(lscaled(m1[6], qs1_mean), ladd(lscaled(m1[7], q2_rms_m), [step.b_c1; WIDTH]))));
            let c1_n = ladd(lscaled(step.rho_c1, c1_o), lscaled(1.0 - step.rho_c1, M::tanh(z1)));
            let m2 = &step.mc2;
            let z2 = ladd(
                ladd(ladd(lscaled(m2[0], c2_o), lscaled(m2[1], c1_o)),
                     ladd(lscaled(m2[2], parity), lscaled(m2[3], em_c))),
                ladd(ladd(lscaled(m2[4], phi_row), lscaled(m2[5], lc4)),
                     ladd(ladd(lscaled(m2[6], qs1_mean), lscaled(m2[7], dpar1)),
                          ladd(lscaled(m2[8], dpar2), ladd(lscaled(m2[9], q2_rms_m), [step.b_c2; WIDTH])))));
            let c2_n = ladd(lscaled(step.rho_c2, c2_o), lscaled(1.0 - step.rho_c2, M::tanh(z2)));
            self.c1[r] = c1_n;
            self.c2[r] = c2_n;
            lam = lmul(lam, M::exp(clamp_l(ladd(lscaled(sched.w_olam1, c1_n), lscaled(sched.w_olam2, c2_n)), -0.7, 0.7)));
            let lam_f = ldiv(lmul(lam, lsub(ONE, lscaled(step.omega, parity))),
                             ladd(ONE, lscaled(step.tau, parity)));
            self.row_lamf[r] = lam_f;
            for e in 0..dcols {
                let sr = self.scratch.x[e];
                let excl = lmul(self.scratch.p0[e], self.scratch.s0[e + 1]);
                let a_raw = clamp_l(lscaled(step.alpha, excl), -0.99998, 0.99998);
                let a = clamp_l(Self::smooth_pow::<M>(a_raw, step.ga, step.ga_eps), -0.99998, 0.99998);
                let at = lscaled(2.0, M::atanh(a));
                self.scratch.f[e] = lscaled(step.mf, M::tanh(lscaled(step.inv_mf, lmul(lam_f, at))));
                self.scratch.aa[e] = a;
                self.scratch.den[e] = lsub(ONE, lmul(a, a)).map(|v| v.max(0.02));
                let rho: Lanes = array::from_fn(|l| {
                    let av = a[l].abs();
                    if av <= 1e-3 { 2.0 + (2.0 / 3.0) * av * av } else { (at[l].abs() / av).clamp(2.0, 16.0) }
                });
                self.scratch.y[e] = lmul(lsub(ONE, lmul(sr, sr)), rho);
            }
            for e in 0..dcols { let sr = self.scratch.x[e]; self.scratch.x[e] = lmul(sr, sr); }
            self.scratch.dual(dcols);
            let la = lscaled(step.alpha, lam);
            let la2 = lmul(la, la);
            for e in 0..dcols {
                let node = row[e];
                let sr = self.chk[node];
                let a = self.scratch.aa[e];
                self.agg[node] = ladd(self.agg[node], self.scratch.f[e]);
                self.gam[node] = ladd(self.gam[node], lmul(ldiv(la2, self.scratch.den[e]), self.scratch.out[e]));
                self.frust[node] = ladd(self.frust[node], fm);
                self.ms1[node] = ladd(self.ms1[node], lmul(a, c1_n));
                self.ms2[node] = ladd(self.ms2[node], lmul(a, c2_n));
                self.mnb1[node] = ladd(self.mnb1[node], lmul(a, lscaled(inv_w_minus, lsub(qs1_sum, lmul(sr, self.q1[node])))));
                self.mcof1[node] = ladd(self.mcof1[node], lscaled(inv_wm_sqrt, self.scratch.cof1[e]));
                self.mcof2[node] = ladd(self.mcof2[node], lscaled(inv_wm_sqrt, self.scratch.cof2[e]));
            }
            self.em[r] = ladd(lscaled(step.rho_cac, em_r), lscaled(1.0 - step.rho_cac, parity));
        }
        // 4. Stage 1 node pass + q1/q2 update
        self.q1_old.copy_from_slice(&self.q1);
        self.q2_old.copy_from_slice(&self.q2);
        for i in 0..n {
            let inv_d = sched.inv_d[i];
            let phi = lscaled(inv_d, self.frust[i]);
            let mem = ladd(
                ladd(lscaled(sched.tap_w_ema, self.avg[i]), lscaled(sched.tap_w1, self.chk1[i])),
                ladd(lscaled(sched.tap_w2, self.chk2[i]),
                     ladd(lscaled(sched.tap_w3, self.chk3[i]), lscaled(sched.tap_w4, self.chk4[i]))));
            let gtap_b = if code.is_par[i] { step.gtap_bp } else { step.gtap_bi };
            let tap = lscaled(gtap_b * sched.dts[t * n + i], lmul(self.gam[i], mem));
            let pre = ladd(ONE, lscaled(step.c_pre, self.gam[i])).map(|v| v.max(1e-6).sqrt());
            let ds_i = sched.ds[t * n + i];
            let ceff = ldiv(lsub(lscaled(ds_i, self.agg[i]), tap), pre);
            let csfc = ladd(ceff, lscaled(step.k_sfc, lsub(ceff, self.ef[i])));
            let s2 = lmul(self.spin[i], self.spin[i]);
            let kappa: Lanes = array::from_fn(|l| if self.spin[i][l] * csfc[l] >= 0.0 { step.kappa_gate } else { step.kappa_opp });
            let mut check = lmul(lsub(ONE, lmul(kappa, s2)), csfc);
            let le_n = ladd(lscaled(step.rho_ecac, self.le[i]), lscaled(1.0 - step.rho_ecac, lsub([step.alpha_ecac; WIDTH], s2)));
            self.le[i] = le_n;
            check = lmul(check, M::exp(clamp_l(lscaled(step.k_ecac, le_n), -1.5, 1.5)));
            let lti = self.lt[i];
            let opp: Lanes = array::from_fn(|l| if lti[l] * self.agg[i][l] < 0.0 { phi[l] } else { 0.0 });
            let ech = if t >= 38 { ONE } else {
                ladd(lscaled(step.rho_ech, self.e_ch[i]),
                     lscaled(1.0 - step.rho_ech, clamp_l(M::exp(lscaled(-step.k_ech, opp)), 0.2, 1.5)))
            };
            self.e_ch[i] = ech;
            let c_ch_e = if code.is_par[i] { step.c_ch_p } else { step.c_ch_i };
            let partner = if i ^ 1 < n { i ^ 1 } else { i };
            let channel = ladd(
                lmul(lscaled(c_ch_e, lsub(ONE, lscaled(step.rho_ch, s2))), lmul(lti, ech)),
                lmul(lscaled(step.c_qam_dir, self.jpair[i]), self.spin[partner]));
            let kconf = if code.is_par[i] { step.kconf_p } else { step.kconf_i };
            let mut f1 = lsub(ladd(ladd(channel, lmul([step.eta_tr; WIDTH],
                lmul(self.spin[i], lsub(ONE, lscaled(0.99, s2)).map(|v| v.max(0.0).sqrt())))), check),
                lscaled(kconf, self.u[i]));
            let (ms1, ms2, mnb1, mc1, mc2) = (
                lscaled(inv_d, self.ms1[i]), lscaled(inv_d, self.ms2[i]), lscaled(inv_d, self.mnb1[i]),
                lscaled(inv_d, self.mcof1[i]), lscaled(inv_d, self.mcof2[i]),
            );
            let (q1o, q2o) = (self.q1_old[i], self.q2_old[i]);
            let q1p = lmul(self.jpair[i], self.q1_old[partner]);
            let q2p = lmul(self.jpair[i], self.q2_old[partner]);
            let tu = M::tanh(lscaled(0.2, self.u[i]));
            let tl = M::tanh(lscaled(0.2, lti));
            let tc = M::tanh(lscaled(0.2, ceff));
            let w1 = &step.mq1;
            let a1 = ladd(
                ladd(ladd(lscaled(w1[0], q1o), lscaled(w1[1] + step.w12, q2o)),
                     ladd(lscaled(w1[2], ms1), lscaled(w1[3], mnb1))),
                ladd(ladd(lscaled(w1[4], mc1), lscaled(w1[5], q1p)),
                     ladd(lscaled(w1[6], tu), ladd(lscaled(w1[7], tl), lscaled(w1[8], tc)))));
            let q1n = ladd(lscaled(step.rho_q1, q1o), lscaled(1.0 - step.rho_q1, M::tanh(a1)));
            let w2 = &step.mq2;
            let a2 = ladd(
                ladd(ladd(lscaled(w2[0], q2o), lscaled(w2[1] + step.w21, q1o)),
                     ladd(lscaled(w2[2], ms2), lscaled(w2[3], mc2))),
                ladd(ladd(lscaled(w2[4], q2p), lscaled(w2[5], tu)),
                     ladd(lscaled(w2[6], tl), lscaled(w2[7], tc))));
            let q2n = ladd(lscaled(step.rho_q2, q2o), lscaled(1.0 - step.rho_q2, M::tanh(a2)));
            self.q1[i] = q1n;
            self.q2[i] = q2n;
            let qforce = ladd(
                ladd(ladd(lscaled(step.c_tq1, q1n), lscaled(step.c_tq2, q2n)),
                     ladd(lscaled(step.c_tms1, ms1), lscaled(step.c_tms2, ms2))),
                ladd(lscaled(step.c_tnb, mnb1), ladd(lscaled(step.c_tcof1, mc1), lscaled(step.c_tcof2, mc2))));
            f1 = ladd(f1, clamp_l(qforce, -6.0, 6.0));
            self.force1[i] = f1;
            self.channel[i] = channel;
            self.pre[i] = pre;
            self.node_scale[i] = lmul(ldiv([ds_i; WIDTH], pre), lmul(lsub(ONE, lmul(kappa, s2)), [1.0 + step.k_sfc; WIDTH]));
            self.dirbase[i] = ladd(lscaled(step.c_f, f1), lscaled(step.c_v, self.v[i]));
            let rbi = if code.is_par[i] { step.rchk_bp } else { step.rchk_bi };
            self.tangent[i] = lscaled(rbi, ladd(lsub(ONE, lmul(self.chk[i], self.chk[i])), [step.eps_hvp; WIDTH]));
            self.ef[i] = ladd(lscaled(step.rho_sfc, self.ef[i]), lscaled(1.0 - step.rho_sfc, ceff));
            self.prev[i] = check;
            self.phi_prev[i] = phi;
        }
        for i in 0..n {
            let partner = if i ^ 1 < n { i ^ 1 } else { i };
            let s2p = lmul(self.spin[partner], self.spin[partner]);
            self.dir[i] = ladd(self.dirbase[i],
                lmul(lscaled(step.c_qam_hvp, self.jpair[i]), lmul(lsub(ONE, s2p), self.dirbase[partner])));
        }
        // 5. Stage 2: Exact Non-Backtracking 2nd-Order HVP
        self.jvp.fill(ZERO);
        for (r, row) in code.full.rows().enumerate() {
            let dcols = row.len();
            if dcols == 0 { continue; }
            for e in 0..dcols { self.scratch.x[e] = self.chk[row[e]]; }
            self.scratch.exclusive_x(dcols);
            let lam_f = self.row_lamf[r];
            for e in 0..dcols {
                let node = row[e];
                let a_raw = clamp_l(lscaled(step.alpha, self.scratch.out[e]), -0.99998, 0.99998);
                let a = clamp_l(Self::smooth_pow::<M>(a_raw, step.ga, step.ga_eps), -0.99998, 0.99998);
                let at = lscaled(2.0, M::atanh(a));
                let f_e = lscaled(step.mf, M::tanh(lscaled(step.inv_mf, lmul(lam_f, at))));
                self.scratch.den[e] = lsub(ONE, lmul(a, a)).map(|v| v.max(0.04));
                let dir_e = lsub(self.dir[node], lscaled(step.gamma_nb * step.c_f, lmul(self.node_scale[node], f_e)));
                self.scratch.y[e] = lmul(self.tangent[node], lscaled(8.0, M::tanh(lscaled(0.125, dir_e))));
            }
            self.scratch.dual(dcols);
            let fac = lscaled(2.0 * step.alpha, lam_f);
            for e in 0..dcols {
                let node = row[e];
                self.jvp[node] = ladd(self.jvp[node], lmul(ldiv(fac, self.scratch.den[e]), self.scratch.out[e]));
            }
        }
        for i in 0..n {
            let ds_i = sched.ds[t * n + i];
            let cav = ldiv(lsub(lscaled(ds_i, self.jvp[i]),
                lmul(lscaled(step.gamma_hvp_echo, self.gam[i]), self.chk[i])), self.pre[i]);
            let f2 = ladd(self.force1[i], lscaled(step.eta_hvp, clamp_l(cav, -24.0, 24.0)));
            self.force2[i] = f2;
            let u_pred = ladd(self.u[i], ladd(lscaled(step.c_pred_f, f2), lscaled(step.c_pred_v, self.v[i])));
            let bh = if code.is_par[i] { step.bh_p } else { step.bh_i };
            self.s_pred[i] = M::tanh(clamp_l(lscaled(bh, u_pred), -12.0, 12.0));
        }
        // 6. Stage 3: Predictor-dSB polynomial HUBO + polynomial Onsager TAP
        self.f_dsb.fill(ZERO);
        self.gam_dsb.fill(ZERO);
        let need_tap = step.gtap_dsb.abs() > 1e-8;
        for (r, row) in code.full.rows().enumerate() {
            let dcols = row.len();
            if dcols == 0 { continue; }
            let coef_d = step.lam_dsb * sched.lrow_ls[t * m + r];
            for e in 0..dcols {
                let sp = self.s_pred[row[e]];
                self.scratch.x[e] = sp;
                self.scratch.sp[e] = sp;
            }
            self.scratch.exclusive_x(dcols);
            for e in 0..dcols {
                let node = row[e];
                self.f_dsb[node] = ladd(self.f_dsb[node], lscaled(coef_d, self.scratch.out[e]));
            }
            if need_tap {
                for e in 0..dcols {
                    let s2 = lmul(self.scratch.sp[e], self.scratch.sp[e]);
                    self.scratch.x[e] = s2;
                    self.scratch.y[e] = lsub(ONE, s2);
                }
                self.scratch.dual(dcols);
                let c2 = coef_d * coef_d;
                for e in 0..dcols {
                    let node = row[e];
                    self.gam_dsb[node] = ladd(self.gam_dsb[node], lscaled(c2, self.scratch.out[e]));
                }
            }
        }
        // 7. Single-Write Commit (u written ONCE per step!)
        for i in 0..n {
            let bh = if code.is_par[i] { step.bh_p } else { step.bh_i };
            let tap_d = lscaled(step.gtap_dsb * bh * sched.dts[t * n + i], lmul(self.gam_dsb[i], self.s_pred[i]));
            let f_stage3 = clamp_l(ldiv(lsub(lscaled(sched.ds_dsb[t * n + i], self.f_dsb[i]), tap_d), self.pre[i]), -24.0, 24.0);
            let mut force = ladd(self.force2[i], f_stage3);
            if mou > 0.0 {
                let gt = M::tanh(lscaled(sched.kappa_ch, self.lt[i].map(f32::abs)));
                let gate = lscaled(mou * step.g_low, lsub(ONE, lmul(gt, gt)));
                let rnd = lmul(self.rms, self.z_node[i]);
                let ni_n = lscaled(mou, ladd(lscaled(step.rho_ou, self.ni[i]), lmul(lscaled(step.sig_ou, self.phi_prev[i]), rnd)));
                self.ni[i] = ni_n;
                force = ladd(lsub(force, lmul(self.channel[i], gate)), lscaled(step.c_ou * mou, ni_n));
                let s2 = lmul(self.spin[i], self.spin[i]);
                let sig = ladd(ladd([step.sig_base; WIDTH], lscaled(step.sig_frust, self.phi_prev[i])),
                               lscaled(step.sig_unc, lsub(ONE, s2)));
                force = ladd(force, lmul(sig, rnd));
            } else {
                self.ni[i] = ZERO;
            }
            let g2 = ladd(lscaled(step.rho_rms, self.g2[i]), lmul(lscaled(1.0 - step.rho_rms, force), force));
            let (dt, mu, sor) = if code.is_par[i] {
                (step.dt_p, step.mu_p, step.sor_p)
            } else {
                (step.dt_i, step.mu_i, step.sor_i)
            };
            let v = ladd(lscaled(mu, self.v[i]),
                         ldiv(lscaled(dt, force), ladd(ONE, lscaled(step.c_rms, g2)).map(|v| v.max(1e-6).sqrt())));
            let du_new = ladd(lscaled(sor, v), lscaled(step.c_cheb, self.du_prev[i]));
            self.u[i] = ladd(self.u[i], du_new);
            self.v[i] = v;
            self.du_prev[i] = du_new;
            self.g2[i] = g2;
            self.avg[i] = ladd(lscaled(step.ema, self.avg[i]), lscaled(1.0 - step.ema, self.chk[i]));
            self.chk4[i] = self.chk3[i];
            self.chk3[i] = self.chk2[i];
            self.chk2[i] = self.chk1[i];
            self.chk1[i] = self.chk[i];
        }
    }

    #[inline(always)]
    fn trajectory<M: Math>(&mut self, code: &Code, sched: &Schedule, first: usize, s: usize, lanes: usize, has_ell: bool) {
        let mut st: [u64; WIDTH] = array::from_fn(|l| stream_state(SEED, (first + l) * STATES + s));
        self.init(code, sched, &mut st);
        for t in 0..STEPS {
            if sched.steps[t].mou > 0.0 {
                for i in 0..code.n {
                    self.z_node[i] = array::from_fn(|l| if l < lanes { irwin(&mut st[l]) } else { 0.0 });
                }
                for r in 0..code.m {
                    self.z_chk[r] = array::from_fn(|l| if l < lanes { irwin(&mut st[l]) } else { 0.0 });
                }
            }
            self.step::<M>(code, sched, t, has_ell);
        }
        let k = code.k;
        for i in 0..k {
            self.terminal[s * k + i] = self.u[code.info_cols[i]];
        }
    }

    fn run(&mut self, code: &Code, sched: &Schedule, first: usize, s: usize, lanes: usize, has_ell: bool) {
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            unsafe { self.trajectory_avx(code, sched, first, s, lanes, has_ell) };
            return;
        }
        self.trajectory::<ScalarMath>(code, sched, first, s, lanes, has_ell);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2", enable = "fma")]
    unsafe fn trajectory_avx(&mut self, code: &Code, sched: &Schedule, first: usize, s: usize, lanes: usize, has_ell: bool) {
        self.trajectory::<AvxMath>(code, sched, first, s, lanes, has_ell);
    }

    // ------------------------------------------------------------ single-pass readout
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
            for i in 0..n { sum += self.llr[i][lane] * if word[i] { -1.0 } else { 1.0 }; }
            sum
        }
    }

    fn unsat(&self, code: &Code, word: &[bool]) -> u32 {
        code.full.rows().map(|row| row.iter().fold(false, |p, &c| p ^ word[c]) as u32).sum()
    }

    fn energy(&self, code: &Code, lane: usize, word: &[bool], has_ell: bool) -> f32 {
        let metric = self.metric(lane, word, has_ell);
        if code.parity_cols.is_some() { -metric } else { 200.0 * self.unsat(code, word) as f32 - metric }
    }

    fn winner(&self, code: &Code, lane: usize, terms: &[Lanes], has_ell: bool, word: &mut [bool], cons: &mut [Vec<Lanes>; 4]) {
        let k = code.k;
        let mut energies = [0.0f32; STATES];
        for (s, e) in energies.iter_mut().enumerate() {
            word_from(code, lane, &terms[s * k..(s + 1) * k], word);
            *e = self.energy(code, lane, word, has_ell);
        }
        let min = energies.iter().copied().fold(f32::INFINITY, f32::min);
        let w25 = energies.map(|e| (-0.25 * (e - min)).exp());
        let w50 = energies.map(|e| (-0.50 * (e - min)).exp());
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
            for (c, v) in cons.iter_mut().zip(acc) { c[i][lane] = v; }
        }
        let mut best = &terms[..k];
        let mut best_e = energies[0];
        for (s, e) in energies.into_iter().enumerate().skip(1) {
            if e < best_e { best = &terms[s * k..(s + 1) * k]; best_e = e; }
        }
        for u in cons {
            word_from(code, lane, u, word);
            let e = self.energy(code, lane, word, has_ell);
            if e < best_e { best = u; best_e = e; }
        }
        word_from(code, lane, best, word);
    }
}

#[inline(always)] fn next_state(x: &mut u64) -> u64 { *x ^= *x << 13; *x ^= *x >> 7; *x ^= *x << 17; *x }
#[inline(always)] fn uniform(x: &mut u64) -> f32 { (next_state(x) >> 40) as f32 * (1.0 / 8388608.0) - 1.0 }
#[inline(always)] fn irwin(x: &mut u64) -> f32 { (uniform(x) + uniform(x)) + uniform(x) }
fn stream_state(seed: u64, stream_id: usize) -> u64 {
    let mut x = seed ^ (stream_id as u64).wrapping_mul(SEED).wrapping_add(0xBF58476D1CE4E5B9);
    if x == 0 { x = 0x94D049BB133111EB; }
    next_state(&mut x); next_state(&mut x);
    x
}

fn word_from(code: &Code, lane: usize, u_info: &[Lanes], word: &mut [bool]) {
    for i in 0..code.k { word[code.info_cols[i]] = u_info[i][lane] < 0.0; }
    if let Some(parity) = &code.parity_cols {
        for (r, row) in code.info_graph.rows().enumerate() {
            let mut p = false;
            for &c in row { p ^= u_info[c][lane] < 0.0; }
            word[parity[r]] = p;
        }
    }
}

struct Readout { cons: [Vec<Lanes>; 4], word: Vec<bool> }
impl Readout {
    fn new(code: &Code) -> Self { Self { cons: array::from_fn(|_| vec![ZERO; code.k]), word: vec![false; code.n] } }
    fn finalize(&mut self, work: &Workspace, code: &Code, term: &[Lanes], has_ell: bool, out: &mut [u8]) {
        for (lane, frame) in out.chunks_exact_mut(code.n).enumerate() {
            work.winner(code, lane, term, has_ell, &mut self.word, &mut self.cons);
            for (dst, &bit) in frame.iter_mut().zip(&self.word) { *dst = u8::from(bit); }
        }
    }
}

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
                if job >= jobs { break; }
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
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        work.terminal.as_ptr().add(s * k), (term_base as *mut Lanes).add(job * k), k);
                }
                if completed[tile].fetch_add(1, Ordering::AcqRel) + 1 == STATES {
                    let (term, out) = unsafe {
                        (std::slice::from_raw_parts((term_base as *const Lanes).add(tile * STATES * k), STATES * k),
                         std::slice::from_raw_parts_mut((out_base as *mut u8).add(start), end - start))
                    };
                    readout.finalize(&work, code, term, has_ell, out);
                }
            }
        };
        for _ in 1..workers { scope.spawn(run); }
        run();
    });
}

fn decode(code: &Code, sched: &Schedule, input: &[f32], snr: f32, decoded: &mut [u8]) {
    if input.is_empty() { return; }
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
            for s in 0..STATES { work.run(code, sched, i * WIDTH, s, llr.len() / n, has_ell); }
            readout.finalize(&work, code, &work.terminal, has_ell, out);
        }
    } else {
        run_jobs(code, sched, input, qam, snr, workers, decoded);
    }
}

fn main() -> io::Result<()> {
    let stdin = io::stdin();
    let mut reader = BufReader::with_capacity(1 << 16, stdin.lock());
    let mut header = String::new();
    reader.read_line(&mut header)?;
    let mut fields = header.split_ascii_whitespace();
    let mut required = || fields.next().ok_or_else(|| bad_input("missing N, K or B"));
    let n: usize = parse(required()?.as_bytes())?;
    let k: usize = parse(required()?.as_bytes())?;
    let b: usize = parse(required()?.as_bytes())?;
    let snr: f32 = fields.next().map(|s| parse(s.as_bytes())).transpose()?.unwrap_or(f32::NAN);
    let mut scan = Scanner { reader, spill: Vec::new() };
    if n == 0 || k > n { return Err(bad_input("expected 0 <= K <= N and N > 0")); }
    let full = read_graph(&mut scan, n, n - k)?;
    let size = b.checked_mul(n).ok_or_else(|| bad_input("batch overflow"))?;
    let mut llr = Vec::with_capacity(size);
    for _ in 0..size { llr.push(scan.number::<f32>()?); }
    let mut tail = [0u8; 1 << 16];
    while scan.reader.read(&mut tail)? > 0 {}
    if b == 0 { return Ok(()); }
    let m = full.row_w.len();
    let mean_rw = if m == 0 { 0.0 } else { full.row_cols.len() as f64 / m as f64 };
    let bucket_idx = choose_bucket(n, k, mean_rw);
    let code = build_code(full);
    let (lc4_m, lc4_i) = cycles_full(&code);
    let bucket = load_bucket(bucket_idx);
    let sched = Schedule::new(&bucket, &code, &lc4_m, &lc4_i, snr_offset(n, m, snr));
    let mut decoded = vec![0u8; size];
    decode(&code, &sched, &llr, snr, &mut decoded);

    let stdout = io::stdout();
    let mut writer = BufWriter::with_capacity(1 << 16, stdout.lock());
    let mut line = vec![b' '; 2 * n];
    line[2 * n - 1] = b'\n';
    for word in decoded.chunks_exact(n) {
        for (c, &bit) in line.iter_mut().step_by(2).zip(word) { *c = b'0' + bit; }
        writer.write_all(&line)?;
    }
    writer.flush()
}

const PAYLOAD: &str = concat!(
    "BxS/(8^y^.VQ}yfV}$$:2{DPCFf.H3z^vqq?qa^))^qWli1Wu1Fp[5K*GRjhQ3?uQnv4y$}Uf.@E$Rv]Oh&yKjOc^m?Do-Ul-)b+OVQQda8tUcgIX2i.Fmlr",
    "+Q}6e:Z]Ik<w+l<:VU}Cegiq5jlG1b!7*uK^uW=67rY?Ko()sqw/+J]xwNh%>m<qN/@<VO<c/mV-?yzy-@1Bc^<s32LHb?co#]zgT.z7fCrdxf=Y(ueMGp(-",
    "s=+O#*qHMD=NiT5?v>/eCv4BkfekydCwsoxxk=7Z?0wo{zGb3at*H58XUTM<Bl6)zA>DCI<VH(5Lg}c#C=<2cNpAMSXQ[7[-DoKI^H@5v//Wc::L{&su(T4g",
    "8iZ57=aYGriGS<oXMaWt7)yd{D1M>Y]F=u28+ZE+hNyV/KU+RWKhTs@FtE[qzEc]DVVF3hX5qE#B22pUI^D$oXO6YnXNWAlc/?kI2@$6#m@$cW!xkg*xptMO",
    "=5rU{gC3$ADu?&Tc#UF}Rpw%Vx4u8ts>YwcN.)qCeJmZATB43m}4JrGBl$#YinVMl<d8<lr[ueePzV:Xi@dDfHC^MCMMGYL<s!Os*}88^ozEw{%0msGXgsLT",
    "Shn<UxF5V$!fYwHCPETNRHczwzdWtdo+x!aLj&G{U+g4K/&Kr0KD&bq]sZs)b?kFoe=nbwsiLdFI1.qiRRC{#aB3-9NwufQ1j5I<t-[}>&=Th-&RfMy@stCG",
    "Rg8JmWN]UAunGG-/*BM*@fu>HL2BaDG(bupHd]V3wO8>N/}E8>Jnsat=G+M&sTxEDVGHJn>#N8{80+=Q!N3Sb2BqezhM0x1w.{dhTdtOij.g2(BL&pWmLx/z",
    "7Gg$5fNxOj5oQ0VvE$^QJb?TSrh(b)3v9AmkF8t!CKlYsHuf}:YEOtnMmj%v)vWV$[g/rH2-S7v5Sg3wn3)M9h7JHw@?B:KB@Kw!-ML{q@mb]ugtM6Q@4a+4",
    "?7AY68&bw6B8:VsSO%{#MekZ++YWT5I-:]<GCB.M.FUc]H*L<L^-DQ#B/9v/(eHTQQ8xU=mDWaK0#uVt^T7a&8qX$xoi[xN^TB(}yP?Hgyu8UD8IR>)fB*1#",
    "+.V@icWzq[iaLWjb9!!FfA4TAImfQ-jOrOYvqyo0KixhNrkJkfN&Myy?h@+SjecIO?6^tHx6mxY:-ATP>s8vG=Z0?w(TC10sZMoqgj2E?+cE[<oiWN&Y@sgQ",
    "fL%dZZWL6e?di8yL#5dwh1VtMj6pq6vqr0M<sFRk9$<zUh[SH(u-rprsy%)O]<3v8hovdU(?9g(B)3wOKiP.PA?!Eux<]:W8p4qWs>02Lgp^P7bYcdLX9f({",
    "Q5g=u^e4xdh7hcJq[w-(V!TI.jAB+DV#/5=!]qgt{hR^d4SH&TzGGFIz-T(DV!h:%:@ayrSw{$Yqqw6]pvUTH*#qnK*tWY[Uk04xPU%&7n$87$dlgxvtqz<Z",
    "u=!s>Gc.sb!%z:%)V[?BD2u.8s$9ixJ5YnN]SM4wqdX)NLMsW2}2/2e&=QBt:sL:pQXp0h0*!X[yrroO+abqJQ{-novF^9!=gN9I]BqIw>{WU^KS7H9!:F3G",
    "aTDX:^3hFCQvHh*Q3y0[BV&98G)(WMIB&:9c*0((168R>S&zxYO*)/gw45x:SjG1SrtewQM5>ja(qkXX!I#7^!H5*:!Jhj{L$}0qY<tLMz=8M)z=tm+t#}id",
    "i&LuAu-w/]ctnYUYKC!{W3)>XrVkLJjHQ.qsA01}7wviFoxSvATC-Q{X${^Y)Z6R2hvVS8U@u=dLD8A@T^bOu5WPEts?Y0xQ/b$%BEM8K[^@l<()bgp=64Hb",
    "}?M:F}Z6AgH6ve)]cl]CuKnIS=b8PZE9{gc@8LN:h*Jb7SvRakr6j5pI[kL!J&Gc+ULoAEp.UyR+Iz:mM>]?=E#kBYOn#erc:cG}diajj+0%Kxq8S0BScI1k",
    "[@6/JA&ObVb3sV4A!<jv&^<B%*]9[AZed0)J-0)&mePl87KNU*j8wcbbyJCE*W]!ttzf.DsrEr2<vnk7H<$6:Qt+8flU-j)Uz8URs*Pw}o2N*n!6a*6f1A}@",
    "cuTaLOAdMF*gOzjz?+Xh?f<E/P:=OClFr=oo=P.1pox@-uOZJ(/v!ab>woISAPPm>i^9J1XlTf=93le49wnBcOE[S4gSWV$3MROO2oppmVYl#8d#(WoRCucL",
    "JEIPYyAe9HN&M?@1Rdc}1ytfQ*0Q=6)1q8bAisxfBUnZ{Sh[nP!:H/):>&B=KABbBh5%%M!B?jQxBLM!g3r<}Nt-4&q:Xo1K}BhNo25@Yrr2o^S:hkSb=!s@",
    "q/X^tf]nugP[YRV)k*(-[6Z8aFW/tXD$nsLuw7.UZ#d+w=p=p{<GK{/>3t#i]kR}#<64wXUUJInW[yvFK7BVQW2$hP7B#TrDA/igsA.q=o4p=xHPntUd0l+]",
    "oS.hY--MXb(m+@&sDvT8Vdy&@vIvEbW2n=y?#n63Yk=fS*&q7?taf8dzKZx?m{rSfev^R?@C(y?EP$IAq++U1d@[Ne}@QTcua7DnyuH2<eZJzsiw2UgMRs/C",
    "Yn+^DB#!U^6(Sfg<[O1zf(n+ZhEA[.W3l#&s]%Tc+$v1SlNev)b$BFGBzZfZJe8cjW1Di5WkVMAN*WhBWEhlxT/[SN:VK!nm+AE1?8do:tA^S8=:t+GS=8i=",
    "MkpkN^keEN(!gn&AQ@{I:-j2N8lk]-Dn1U.[%e*z!^Y@K2H2xhzcDzP{vDE<8!sYhXS:AQB57wH&4(nt/AEzF*evIxQRVDpatGW.u-&BVYEXc%o)c6l?Lr=c",
    "HgQXNOh4Af-:#{j-+dFfz>}(H860/zv]7xI+mS+DlX3s:/tYI=5n6N*%e/vkZTF?8)tA2a6+/yTw<{/mhBlr9SJ1NN(7Q}g5KZoO}oY#JyJT1Sr-NAd-.<E$",
    "yT(xEo4cnOKnY:uf>KX.]L0dCqSPrba5dQOF)bp/79a1yj/QhZPq]P&DcCxqT$.>n@{4O*ou[6[?oF%Asi=haSNE+8:na6*-S50JifcecOTVgXpljx@=iISc",
    ">n<EJAnC!5B?R$OBey@difP<F>xk@h@qSzXV?6to^yF4T-Yq5(?}uoc=n=iUYt?zaiM2M<T<I2*Ty5P:)wd2QvQ3ni!X6noIjHt=QpD@4-.GJ{^0fsG{ku}!",
    "/+RgJC9fv#iZtpBtV2<!go]<@9B)Md>F&LiYI!b}=^A!hpTOk({LZL0n.7e%^]slnajUMcuZ^#==<*(=68<9:JYXt{lde3fk^3es6sIYFce@@gF8HBQ=.7=x",
    "M1474eb0BFnq1&dR2#Ar:^d.{QdW/{f!n?EIix]M/jp2beS%#0c./tyv4*]FHj>sS2[NrI4[}]x*C^=O*GSwJ/-=Mf@K}P/)td)rY@sfm)U/$b/NraG}1I#9",
    ".$IpEKl@l)*v0T.*DTx?)oYI.{hTx9)uN7tT+)1l)y?[z)lv7}@G:N+Y%Z8V?QZ0a.%?Aczt[/V!}zme*eM[pTHW6z-:E?8<g<n@i^{duX}Hu?)Xj2%>:H[:",
    "IB.@7hzPW37mn$S9{V#FF@yqYqaux%!$yTtf.}iPVAE<JfD4fC8B{p}+T5h[DrT{Czru2se/6kAMFEuhB?$J6WX*oYT/?5n&Lh?)XB3IqU{Fe#PQ<XJHITqk",
    "ytn0&vb1(t9ns7&YZqHD39u$dOV[9Z!WFa!q/cd3g^5k7W-S^vMs>o#NS3{F/-5pP/V@gr*8fX$*IJD(Z3M?^Q9ow?HYjNq+TVKChN&6b}+>3jkC^1aWRW]!",
    "}-]I9zgE4/u1YTxUvj5qtvt}km+HHVQKxO0Zhj8J}inN@@E}}&@H)I6BLC}?{Q1dwcap?!d+!ppQ]wi/eGK/QKg@tt}?c<x/GN%gz3Ev?il])]!!qcFwV@Gp",
    "*frlqv/d1{i[SfD3te5VW!Z&>+nu<QW+Xw3xYzOq0=iv=UC&5iR!X+o=A0Y%j.2<O4RVbYQbj:TLHQ:ORk*/=hTj>NzFC=uV.&=BT:kRCQ<xyKRtl}rS-MeU",
    "S^y!w!QD!uSVk2@t8Y6)SUO4Xsn!869jnjofz-glmzqZRidi2#tg#Edc.h/ZK/%BV.G2ZjR{2-V4i3[{pJwgWK=kJx6hsP-4)IUGd{J!BazUuQQqiPqY^p7Z",
    "iNTbtMY.DG8(qU(zbg5^hBCzO9/9B16qNei}Nz%D5$a=[+(i]wwFOY8C7L8z8<.lN/!K<O@pe09[Ntu&CcMd^W3*oK{[Dn<)z)=]W>^UJzih.)!5m.!4c]hY",
    "-5.F0Q*Eqi+f(6q4xyiuVnZzR&Zw6c>{IPZqyWahDDN5K{RE56uErbuj4kbH10aLs8ih?0j}s0#)-oO?9l0}tJ-%-yOunqaOr>mxn2-n^V.aN/Ba.%1jC}<d",
    "LYE*BXS6uo[>[f3W-benx6h5mj7K#w&:eO1W8DQ}@y=1kipYdmn9lCGX#Z?YK6f/>PuJ{}adkv4u{IMHG5cV73Wvy13*eonWSKkuKkDxw}Q?wNf2ho=JHjr{",
    "vQ0FH0.be?zM{4[Lm:]VYv5)?O]6mSP*={?Y=vfYRDIqWDZo8Fj<TbUE:F8l@[lZxBKe*sxKT&<QjbKX7O8$O<>@eU9rRhUI?R@Y7wQ1s9ub#+AIYH(s=Qrd",
    "SL:L1jQ^RqjM/T#HQjJE+k5I/K[j$ia$y/%-IXSVcg89h3GqCJ]sUFu1!HCsF![O13kTDdeGw3VzXA(Rzi23lKx}26@a@5+xw]h]U87RmhA^!C1OjgYhPd/k",
    "?v9K%VWG4QanX0zI>W{O8&ydOk8%6Ifb=?#i=v3X63fHAMfwW0=L3+4B*H!0yO4(7s8aiIajUkR?BFsCX[d^N=U3l8!>6-{tWIdTO!PetR6U3I9[EEn{=4kG",
    "!@]KOz923sHtbQ(wx&-@Lg#/(^$]&)BQ{m+RMv)OKRF+spN)PXp=}LglF+@.cFPjej[jKTf(.XNMai4kpHnXn+Htb>y.$5LIa<U]TXAY4}AcPsC1lOjrvYoO",
    "iKf{-:<Yc6cX=.nNjbV(%e3}fO>q2Ps$TE-((i]+Cc=&P0@f?T5W&ciAN9-vlprGOdd2G>>$=HZkx(8U>fQsvv}Jjhj6sXX}n)i+1=lfwHz.O<mX<[MDixkH",
    "UQxcbfF/#>XQMA=s(P80t66L-TK+G?VU31MsThi!+I5/!!)n!tyxrHjFV7)J-ibiM4[*O0cg$D+q5MFXK](H)l=w{E}Pnd%w<&kRzvgk75#JAUiAQh<D(pB5",
    "A.Oq:NLeJ]=x-rdc^.?kOr[le/*P)^Mm(@9kpANwxr+g(sj$&mKwV:mmz6}LekqAI=@c:&2I/WO5of[?e]Ev8Q+ymR4WKFHwam*6+?J=Sm:%Zr/RyQvrVil%",
    "MEFl/aET>MwwsTcj<^RqpQ<IipRF(XNNP}z]3iTPGT>lTN-O+u-7FA&WOSWynY^xp8do4H}5rs$KnkEkGXpa[vencO-L-Ue8p6hLM#i:Jo[8k@Mm]aE7dDH.",
    "+p[<vcdB:[D?E9{FTl83AH7r0HB@bweSF(BBUe)if044U]L(i)H%RdkcyuXvBN[$)Wix%hwyvGtjjlSthcTqKfm2l^+EiOtLd!-V:x-RQ)2elVYT:+s8O)F7",
    "[39LB(Qr-l*gGD8DRoz(zC2x1gt4I3OBeS2]VeR&ZA?FIKX4=v{SG0SjtdS{[GraBC+G{n*!C7tMlG?B@UzXgtRc@i=kb(mcjnT!7S%rZ7g=&[43v5LkA@)=",
    ")rXf{[y^[i(0)Qg2Oh::*d7ubmG9Zv*:)B&+)Cg3xamDLCtF&hl*=EseY2gcJJ^s?fr[zv6DV*V:Fa<sX8JxIh*2D{VXP<)EAsuz}&4Wb^>.f4=eG$0ThB[1",
    "a7MZkY99*UC1dCkxM!YR?DPDFY}mte@D0p6./2A(Y^M2@*MH/rii4yAXtF.6TE4:xa1Yagux!!g)p1R?]jgpEQ]pMv/#+b<qU-6yzMfnlI%IB:Momq+r>K*#",
    "eSkZsv4i3$1>nNRk?[hW4Wd$J50YLSCAjhkITb}QK>k@ewp3$&I%<c3IW!XAIR<Pd)ezI}:FlwqX1hADsdzvxT^}F$ByZ&p:n*aQPT.(6uWJk:hk4E$XFA-H",
    "zAG(7Dbs?e=N}VxcmyG=zG=Pcd]19{51LvI%fTwWq#u:9?EVQ>G8J-5>Hs(TE.2boT17>*@.z=oyJ0$[e6hZ)?-34urCUVrDdGrEsmNMpYrdZb?k>}*^elk@",
    "2Kqzan9.eX3AIFG?A0<n-5Y70xX^zj-QeQw=]JMyAnE}RzQ]]uT8+Aaj?4OTKbPK8y.+F?vu<va=b}rupVNKjE%ea:JEgXqK1hZvte.Q}olJdssZAke6KLFD",
    "+G[q@d{sB3]QN?g)zj*E>DI}+iNVDn4t[Z{TVP74m{.2d)J?lG%15THKbzWgCpWS2*@u&QAu<FeW%#<<cAZz8@Ky%e[O$Fhl-F#4nNaX?yfT!A)(jzCe]=K6",
    "6Njd$tWZ(SOh{1C?08tgXBPuM&:Q@V-EiMyIT88Md^?B:v22Xv.5UeD2%g0d^78IVDRV.kE}9?vosh%I{Qnym!FJ>axaj6[tEEh6UJ<?vS6#OX{FAD{y!FSw",
    "G@h...V6$v6N3?8zr2BFr9&g3l$7pzlTanQ5nM*9z8kjIu?>=K/a#37mP}:K%5I6PYhq]Pr+FCS(sN4R(q<uL(m^vHDwDsu}MjI9}I1jwylmdpeMbwvR(n=]",
    "mYAk0FX1kU(trLP(ENI@-.S{DY^4&f]S1o>f(pADvtAi@?n1i0=Z8k1X#/efMz(%ACDfn]:eXdH{Hp20]@9AKQorgz9?Ya54+i9#wZ<(IRllIfSp2Hm*/I@)",
    "6q{qg/g:Mv=#-q6Q8[STZngg(=q(2=a6lG@(s#t{Q)^)zE^d&up!-fmwAIE!t$I6*U1sYc/aA]+8&h}*V/n)J)#^*UqAc<*K%d?M:OqXG+s(T6:<8ftUbckN",
    "sD6+dw)SSZ-809K?7!B+V8k^cKIwXi-m8SrHD6@0aQpz<c0!?O3P&MI[--&XNMs:BT)&//u:wCItJ*ywt]M)A]G.3R@6rna!Q1e{-)I<WDQ&/2!0-5$HVTm}",
    "77yPu!tkP#IBH6CR@Qxa&MFS3SAP6&V}kTo94?4odWzzfWZ2MvV.Nv^TCXY%X5.b?YE%djJ*6G>i5N/V*GVTrg*P/SqVy1cWQnKFgWuvwba:R5om$X.dpoNX",
    "KIj.0:KUmniR!c-)9LhAz}K-0wVc=NE.55=bgt+[mt5K5c9tb*-a75x:W%)pH&hi9Qqa#b6!-BId=er$V+a[r(1FgT^uXgFwgFPx{MQP$RXA{v?Pd7=CGN9W",
    "]jjOSubv2bO9=}$eJlj(oakTOR#Wm0($w!K>WD}c(3q#YbVX}>ulO7tzJ#qMtpp<EHATbTw*6^C@hqD[CpMAS][WH.wtmy1upznZDAxfCHrv0id?$W}2I8y+",
    "n?&hrQ0/VK5P]pjrp&DK1<Cm{q85A([@Ub5XH-5B!wmJG[#lCu!jA7@{o%sDy{m-sjypcs@7>A5!xz(3M$EL{pQP!MyM8u!)@X<WfnA2!PoHaXM9g7.!DUD)",
    "50P*+)J8c$s2Z7<teeb(dr&7?>T2x$yU@]uRH/#.y/s*%@Qfs5X<X4YBTBj&h-SV?/hWqLeNl]Fi6/O>?y{cf]L]QY^T+@amBLq3LcnCMW7uB]R&Gde>^Eo$",
    "Pnq4](KGKadMK5/PI]B$(*()uoqVCCx4kv(+H&cNeJJpHyU=MMuDO#lu4#J2HUwov}x@4!{k(v+)wwy]L/]F:48hq&+a?M!}Ltx)OGo{&C#QvWE<]<{}Z0?X",
    "{7.>]uB5zFI}Hg[lB*A+fi=YDr1ten/(TU:tu?7(j$B^Q)7&[FY}PmjZkqe7IweyhoeZ5KmBBPTt3/odMvC5QHYR-F8]tkqY{c=JHE-R2*T(<RE-dNbAP^#f",
    "8!/u)aVh-#sjJGsIYUGJ+A>/c^GVRMd+vd[J2woVLq^bgRdK[5[%0xa9#CgeIopxDbQ$yCn{I)obSXbnt#SseQX>{r}CV]QU4IakO*o)WDl0>LOHXSR*}=2$",
    "*AZywHXMO.VFlDX2%mre&*TzRvT@Y/QjVX@*:B3<t[CXGEjqoyO*lJs&v<}4ZsE^lC.ML)xb/?R-(cns^[V.?lr3.g0Ay8?=y0g.&w5ip[-&Pzi&ZEW/j2}6",
    "Swa&Y9B>)1RKf*1h!d21!RZJ6uAZxb2gXOFu!4v}HOxn/D=CXSWnS5M@*BBuj]kiom-*{ijuFJ%Lwxmd6E@j]nwsD3<qYWW(=VfhK7ryW2B0?!+0ZI^!wb:8",
    "<ZQ.qtt)mJa^mbmPhwoYqSQ={t17TvfcvoGSq?u6me8O(8m7](z$HJqYR[m@UbAK&wPQTDxz1G?:/qD)v*[jU5TanUc3<@jrj0#:sJ]ber}OE1lg(Iml^gUQ",
    "&hCiYcZpQTf@&!yXW?<**yTrEX]a(c+1[Aqzb/s?nK.VkQFmr7Z0jx9aiM@y4F6*6XxhUr/Te&e:8]hF!]Y.c?6+7FoZsn]iAE+Hq.crRw0cp#{88*v<45co",
    "^>*QhOc1R*YWR5EW9vVG(syqTJw]8jUHk@9us%4H7WAdbNXh&%[tK/{{[zO3Q/I.s}O7T>U-FujQ3[FU2%oiPT5i4)Tcz.eZs0FSzc1:=ceUKr.!j=:x]P@k",
    "qP?zE2@wxV6^q2[L6e3D>?<nC.TUHG]Dv@iq$3ID+/BStfpA/7-W6bR}L0-/}R7ij3$1eCV.AzZJ3wj=]ElVPRTQXG-}Hmn}bZ4Ks^n>:a8n}QUq4)(B#d5O",
    "R<VoUT>A93.T9-BKBt%glu(5ZYZ#pP.?dPVCGJ?FDsULlYCZmmK:>@2?fai$U0}9]^VA?A/):@pwnr@vG2.DAB<VRb>%Z]hoStyMwqdE=[Vy]7[J#&>PTd^z",
    "]J1tB&KAiX@OgU}A8eC.Vpl>SB]43OvAAs$L6hj+T[qaURnxm9&:w%%M!HiFZ1HcN[48G=uZTjsEghqFEmb%=B=vqbW5#9<fR<FGZA=yvKBosEtn@->wE@yQ",
    "4c?c#NJZ5Err2$k+Y2W>D!sverrp]1*^#UXCkUkn)^c>8Y9%CXUkgIKMar91?KhNn>JPa<cO@FF7h1]18LZVfY}Yg!w}i5*V})N=t-jAInMjaomwEh)>*%v<",
    "^z19l(L=NaI11e?T.<@GSbFmZqY?x?Kub#QREbYOg#gm(}@@8zy&T&?F7x@@CqF#<kH5Rds%8GXrUjNktD8s!Pc?PNJQmLpaY:u^T75MUcDah=!X[[Lz5VYR",
    "}k[uB*BgTHXUrl68lDGWjKT2z{k=S1O@c*jbIZ.Sg&)da%lVvptA/][gWD.QOq!7A^Je+.NP7!=C./E8c#V]DI%LSTrb=]4N@*t6Spc*%wg(tjx?bF1<XlG4",
    "73Q>9-R4WFyXuAj>{7szb@a%f(}o5X9(RDGtXixfUH@Nnexcl&u-hql>]!nf=BcG0Bg!oMl/#:8>KdqRHcr5*Veq?jqnSZ=*M1z]W.TYpVdMtqVbMmOAMUMe",
    "ANTEeAO)Ely&?jGTIY5S%lTxlh{D0WsYu](hf[zBrK4LrJCZaWCpvYx)aQ7#V4DJ*v]Y!){:E}vE^yg(8N]4?e$?3?sw-)2z0#L8B}n9K-yvq<!q!nqgwp+9",
    "E2ncZV*x17@Q5}rPkp#NHIRcrReqN$Q<XZ}?KXzgwW*uJ)fkU#9+t>?2IpYZx5GnhQj#aJmjW=2($=0D)DKr]DZyFTmyzHZ%2eY^:2RS#A%sZMiu71L9g[lE",
    "9cSA{>^$Ja/R%4q.}(M+iN7ZQs)vz34[kHLMqgkN*{$Gz&K>8u]2ALki(:o]iD3$T%bv.KvYeycfiR]@+?k#cwnb8%+J-jwbz<=tVPB.6D+r>NF9fBTfcZdz",
    "WnaoYVvdzq@:gC7n=%WpNaMI}4608V9-*I(BlRX(oO$B08YLr^N-z42m2>2q3F(LEhT%e?PgwiqWuouwWN=:xl=eKy(+U$:E(ITpYXNO@]yq5Oc5Ev:P&MG)",
    "UUk(+*By{stgqMXJtj3Q)<H^}?5gN*z4-KYAOC)Vmh24jLu6&MRuwoA(>BtPu77jbh7{YLy!zZh]DRk2[KoCdXy6>x}2jmw<L4CRpHjs%=1FD?7-H=3=8E&f",
    "kHjLNW>8Gg]em+o^R?XYUTbys.!&nh-1e*K^$3}#Y54lpuc}nxy?k>Ti{sd=-+P}cixxO%A8]zNBA?D.WrcXsN#3Qd(LbMQNw6.pSk]Zhg(jb8BOLTqxhjJi",
    "jD@#3(b?/j1/iQ>Y!W]4O>e*G5IpO+WWJeb+G{/?k]AUrBA*pzpZTmW3#iP*X!rj$bZAhy.2Y#9[-gDxG<<D!y:S3qd3Y#Nb-#?P3aS&?&1[KEX@<:nhZ]<)",
    "5d62bkEt$HPN>ZRniPu/npRbM^TQgn(&HKc1Wn2osj1A#5lcHNOv]b=b&qc*nfWv<iRjURPEU&mm4X#C@spm6gy%N%I6>cg-T&uZALbN/3P#l60zB:43$AV+",
    ">((71<kelUg7=N:o1mL<.XRIDGk=/capc*<kg@Hk^w8$Z:v8+SYkSxp^*/u@}o*uYLu]D/npbU4MxnYw6+OUpLHhME}HFS*Qt{hIZU}bZ2e$K3t9aUY6#}69",
    "v<[2Y[W@=e6k>U<S!UVR1BQQNnDW[*E]Gi4.Xx3KPj@c$9J>L?v1sNj3HVsMKC&ceR/$B4Yv1h@Aw+QDY]v@bHI4j/g5RzfVc(q#E{9!{/}c3i(^h}rf[3$%",
    "T)wPZA?*YZ^19oM)-]eqHcc?HrxioBC+6OMAfEm%@ALXZ-n^V92LVqtY-f-(FFzYH[0Z<KBk51oe66S+qXkcQV{&V*VAxFA?ktG@D6:&aS0(#Hl7St[S.d$b",
    "Bp-UW@6<Fw5lNH.L7d:g:yunYFJH{RA)n?nZQ{V7(#rjl]2rwo84>]He81VE=vzwplnIdp-e{sc1VII6.Wr%S@!nVLL}I4r&!Kn=jGevQNbINfQ0KNfgV^MQ",
    "2gp1o1K+t8M$tthMTfdQWG[i(M5{@Q}q.&xlq82k}IBvZ3VKLcKy*=XqJHce+Y83pb)Y4!H)Iv01lO1sW3P@z[%d*pG{4!Bp<%!^wzhT6-5A*?MgZ0uA.Sx}",
    "+WXrqp8mWeYT^ZFo?Vt}apSaB<mRz)>8PY.SE}{+1TN159QZICr@JAR}JCk=uhn)>P3BfA?CWl}9J.Eq&{i$9umUR{A)2Mq/-JNwMIa!4fX@xV7xwkQUvie[",
    "8+cIADf.Qv.<BG<)S7miX48Qh!t5HGWC9KscCu}*T^vN^OzRY^y}pdk}iHAW*]]]Av!h5g@#@@@HxL7/JB-4FMEcD!E^S&BPg<v1&<E}yyiC@lQC8D21!PhO",
    "}*/*GC:1KIf6*8n=Q2rbz2V&o^VgbZLU}@gQ07jQpBD+gZ!q]yi}9P1Kb1UV?%[w(C!=&sb2c#u]^0Mb1nyzleskzNN!TA2Bl25Z]{.m#N>=9KGULy#*cztM",
    ">3?S=n0CRK2E#Eswyuj&+P>{uZ(m#CJv%obp.fYBTPsZVJb7op?=eK&C&:9LZS4$&1(-$KqLfJkeJ+G:{bw*hu6A><E+1EDK{>EcyGVF</@xskN%CHlfhk1l",
    "Z+d>oLM1ejN!QCAD)!@5us0Qk3RpME-f/d3(=AJ.Fq{=rU8(ev>}bFRg6$yL1FOs2X}[y<&0f9CmWPcIXK>$F<&w8&Q+-sgcd0NZrTh.32fb8dBr*+HZuH8y",
    "]mDq+J&B<0E>tNYX6{(T36*>JN!XC&wX<?D8!$]9Rb(Y]3$@qWL5cpJ*i-f{UdDQs[Na^9?Ip*]OCkxlJb[2ht25O.ZABE!P:8wq8[oJXhnf9IRQJR3t7>L=",
    "oGHR1[b^6#5T*a>ByFL*k3pUqL2H#W/*fi]R./Zy>(P}lT=OARrSNHr0j-B{X}$r#tAzn/UM&*BA8IB}ruJUKGmM>q4j3oIo-f0A9nP]IVe0z%*g^Qxs<d)>",
    "W}-s<Ei0{ae]Xv?/:lX3A<^KT)jo[[w-KGlG21jwGY#4YYve{ArPm3H!VUuX?x3Y*ZJF-4S]8P8i?85=ErKeqSMXfm4F+#cr)5mjPpc}e8Pc{%IM32gTuAo6",
    ".4O+T0q#K8[^]!LH]D?/e*4.rEsYDDzXmQh5jKrTL}RO1.lCGW8xN[x3w9M{5wGjSvJ2[WrtMOqte+[$NQz-iv>#kC[*l4T:ZD4bD)ppH5Kff^6pzRk>Ml5r",
    "wC>Ek=k(mG(^eQ(Cqbi<mi3Q#ffOqm*<{NstZ{:Baci9Wgw.NTM>2*kT%K<D+ub^dvqX8heX8Yn-2ntIp*v2xYRNYThYd(stX?{#J!nH@>#Ww%74:xcmGm.K",
    "t?P+Gl5GCbF?k#(c*l$p&6=G2k>C8gu>}BLZl[$F:-L@wm:ZJU53Lp?Yc8pW.w5C90{BT/mTVzgXE5CzzTbs)gjTU}9hRaHJKRexv.)#*ookpG<ofhxeq2-j",
    "Gz(rwNvdfX3O3[XDjf]l4kWE+X+[m<Te-OR2Z$]vbh.ankJZN-GE(%U{QOyHw?kVTB5[/MPjcmts(.uEILh7aV]leB@9ar$<i^M<ZRvq/OpaxW/jit-HtwVZ",
    "@c-]^[9WI{^-GdQtmF@AWQ7T$XS-TJbh>MlI(:<OX1lvRLdldS4:mIEdDP=O]2Jrr{-<(ao*}!C8oaDOD8XD&7%dBCyXOdRa<ppB74<mp4{D+}.v&flF)Q{^",
    "3<P1yM%NXXDY&shXbfcVy/y!ZbEQ]^Mtv>/[JR@%&Wez)R/i8x{K]#dpP%?:mJRIZ/n0=O?K}]iH}M[Mg7Fxce+cTioH^27@qhwI}HFg?.&U*8utS8n4uast",
    "[wo8U&6$9MF?MQ6buZ3!]+kVCxFFB(9Mh]Bm5/R%OD3L0+jblmjMuDC>eHh6Ndm[fObJQNu5E?Q.)#?OPOg)KcwW*.-dnM$PYHf(iM#fSxJQe/A0be1H9>ry",
    "V<$*okQ-#^k@^qn-f###.b0y12Oh+ijYh*x?Yb!TdyV3H4gl1#^tpKZt@w2BmYDa-upJisU-3oNYmn]R/fCu3)DF0Ie6aWCB=ruRsy>3Ae@^3c7d7ph&Oo!X",
    ":=KA@QEQZkfpx2n0Z-:+(?noEC&JPY[rpNKZX{NK@dfjK.fYvAIT.PmRwvKog:Z+-)f:u[T@?m@t{#Fkp[c$4UDMq>F-$d2FbAK[ZX{N7!w(LSzvIB%vbRyu",
    "0q2tWgkT5/D}EjzJ]z9/J7bKAAblA-fwjfS(^qj!:DYj2t)%!Wa7o?HcvHSzmV]jkHV)?H!fqf82B)dRH>4I$J>jW5yo*&slA!lRTvxsOrLDmiJ9E}ubenc>",
    "4}%^w+VdEhCt<C>yUTk!9huR!ME<a2JGHn)9!e>yN{*$Sw1xPMjK@^]G@/?QdNM3(<lw6#@bVEkrh]Mqm[(!?Ytc$[xBLGQD<4Znd]-}(XoZ{<<Sh01J6%zp",
    "uM=wqj.XztJ^.M-).+XU+c$hG!<]8R.-X9T3pJ}QzgBA1mVleR<Q.m5kS%%DOw8/D/mXxURt2.:H(?$k]/<Cj7O*X:r]B]GjNS-P<5/eXTQ9S+H39[OYwxp(",
    "1s(M5oj(QwM@KgJJzv0L/j.n<AAv>9Y^-*qhJxi>3g^)F]X@2Unn?(t=CrxDw6U0u*KFm{u=1@!K80Sgv+s8(f%m775XLWsI0VH:yC>Mkx*rE?k@t7OG3h9p",
    "aD?YwF1Ub*mV.a<h$7xFTeYlevp4y]0MPKQ{QH6225LA*b:UP04lfS>Q0/=0f0m.T)b!#ch0$@&+DdwYU-BU5?F}CCceBCtDSW&bWvI/-EfHgz9#^&cXNi7k",
    "Bdrc-OTCf%Nb9OMm&l>taFI2)b}1Gz+Y.O(-8hg(n9rb<]Mv$Se-Sy{H*OhY-*5c[J2j<eNq+R<qSfci3Vhqc>:L{k0@F<(5kg>/jQTRJEmwd?mo1HQ]vclu",
    "!KuW>n5OA[T{hzJ8xDMQ.3ky7xkNoDe5Y{pDoD!v7]}g51.Q$)dKV2c&L5IQ+ouY/xw9?J)2CofCR$PGkeym0aZ:.W17Y9]L(jKCts7k+HURHoush7E=Ocs{",
    "Rxf]0Ri]VX9qQ6k]:mFF7?WT+6/lg^fn2>aF>BJ&rHArol4P<QP+O7f<o$PDI#L!c8lQvTy:kj3({=j]l*Sn0KR#-%Zbb#6ohhNZu=[G4?:nHlJi(3itb7il",
    "KZN*O0!5#(I[U)!4GtJgBT$R<9z4yvFZ0RD%at8]]=mlat5%ET/<(}C.2m5Of(k%VQsl/x3Vm+:NCO6:zyl2f3g/?1&Q9qJIQ/)dCXhnrtG#UALyEmNrQy)g",
    "u<Oc?pci:wLRCWf}2h&r>NQWn038lT{?dbD(+U]@O(-ueDLI2yH1QR?<m05=M&L$*KD:zEUp*$*O?S@MyNtvQ:ueX2.hxvuW${IA(CkUrF?JV<6jrje.1AFn",
    ">-KsDFx(VhR(]%Ul1{U%x[qlSXP=IYi^k*.8!%UiNm98B]OI[JP@.n2}1Jt%[r&h5Z-bQ^5kR2v4YO:c}-HpMT#?[8wXro:t*RjCV@>DpUK6kl&{V0]^)I{o",
    "BUt+9yI<k)2>(6EvhJ}Ir&r1bCCa&?RXoap6uG7?@(K$/J:eF/j/51^VMB5H:dq.VpO782S65@Hf]U8/zV3LIGY1LlMV0&L-:gj#e7WFyN*9tsDvRqHqpE!9",
    "hET-?}Z^I9F^<?1Oz[>b9J]dzP8i>Zm{<<6E8dY55Q7?:M&=fVrspJ=z)bTa{T4V17[E[&g5)?(8VH=c{%6])]CP<)2wC:B:N5PP<$^s>fBQY^ZRkPbR8^PL",
    "x7v-C!jdyDB5Vt5^6(2Sb58{HdGL?mm#Q1X]8*R.uF]l^N2OWc8A2$Si7{f$3}e?ItaV8U1yjT+v1ffsxKJDGa#pu}-adW?Jim!1h}-pXXFGDcEk)j%=n#sg",
    "?qqSMj(QEJz?K)0pzW)#BCxiqOTpKURNVmQJBT?^FBoqnCPB[I2+R^+4e}U:wo#30O]KwINTTW4@cyhNUxvDGUWwt80xU(UL28(.wRc>Mc73ATNur9KJfv1T",
    "CLV.1T6S%do5sEO3?8*}!z*<X)l5d^y0Jd5eQ)g%&QRNvt)6%?1qy50t<*U7M0x5q8vd1!i>(gTXwM8O<2BJezL:+CTik8[r#wfZM:#JYgBTZg@naT/zeva@",
    "L1<^}Xj[!x:fez!?[vZR4)h#pXWbJN}H%<*Whix3oTkdSX*$r(J0*$xYE^xpdcjh>alC9k<36/1Opy^wd*[3$C5&<:Fe@Oq).z3mF[)Wn)ITo[aB=h?Q=A&&",
    ")Cvd?kDk%2SxQ&*?*3d3?DrW#6#^kb-Q>+O>JUqut8a6XZc{pQG-XD^:ulU*OHQ&JEmAuFn0:aj}r%4np>)IXJ%$Q[qsC3uWh{/X==BmVILzfq@%.:UPfDZT",
    "zH[rXJWOU03HGS&]ag+9F-<O9T:/tMyojV:jyXcnCFp#WoMsz>wt35Xgy-]CIzN+/E$*N%k32Xa/Rvs)yF6-d8E&@rn#<GizcRi@9pi#i-:C(df@gmN.&:#:",
    "l-+R:OEa&sEtg6msWXKVP6Lw@MG[[z&tZvq=OMOEKy3oCs-#4.<]1[&/Yzj7C1):XYE#W9?r(Q[:%AlOwiRMJ6r4>g<gRUc(I)<T]t$SI+r$vm*gX}.W80d4",
    "7X9nJe6%sJ:HySNN$NJcx[uYNjZpB5@zom*s1>Y(Wha7{60FA]7fs)XUzpf-QsVNc2?op88-az%yjR*#<{$AcuVq1ZqbG8[]=ldoG1n=w/fq+UENZxXf(>/)",
    "ut[mlzLxF(Z>*HWART<XKt.W6gZ#3=4sl.zBm?rl5Sx/9m#:+<B5mAG>NI]z1/F1l*iA[x&jLUGAvk=aaAwIN8o5Xqm^Up6^kdxl^$.Qv6v+T&HYZUYai.:I",
    "o:?WUKpGm#Lq0=:>YG%5{)TxiO7>?-!hdMq4KN&Ov]lfU<cR4O0V+8N=4ddwlO9QJ(Oqq4}txEZyc-ohXD#@O8&ysX[ptaUs8[YA&3bl/z&GrmOBFV)mA#=E",
    "cfa9kurK$)YplzM/n=7@hF1TS7u[Par9:4ENAL3{)QP>B79]H3Tt)O(Vz9.!BBO(2*/$[n(T8YQG6wv[D*uqon<OQ93AS/!)cr}u1Y3QG2ZhD.{EK/f:1c7e",
    "@@d%hwI$.l(D{+YgPtZc+s&3TfvBuxt#fgf:>p:XgLTa)}#2)NDMh3z?YBsO0}c(:ud<:^6i%Jr^Fmtq+=vJP))2l.emJ8*Sdo85veIAl2V)jE*=t!))i/V@",
    "9VX@siMqG59Qeg#ysm4d{Q[=y-sC+@wMM(z4v<C{vGH?0y0$1aKh{q[6!IMR7d@<n{@#[tH74xdDsX1NRN{on*y9d:ZhAhsG%3Y+oDH$PzyLel1#l].A?v?5",
    "2m[Tr)c>kcg==Me^Nd%N{&E>IpYc3eroInji7J#((V}*3-<ZJl>UKjcAe#Egft)=p2+EkmXrsEaR8$Eqiee3Q0xi(n?O/s}GZemXS&iyqf%YwOgkv[#dS.9K",
    "bDW8^e<Tu=F(5L714-%*!0<*NPjjXjH3Jm}@FO3MHm:iGEfYPY]?+{/UyGp<2wBeVuK&17t)Vhl<:7$M>O&*wom-g5{Fe1EEW-A^bTAbyHJdkb<zCkj}2l9c",
    "GN7)Si>ph0zv{$6Oi(XOiwY<!Vaodf!EuLR9oAIM87zm0SH&S6/60&/JJ89^unm=3Tj>cciu.^*)#yZEm.nMeTs}?z=ZlMwc8^=$k^(>Z(^{bCiSS<88}cgU",
    "v3.mArvkt6fPw?YjG*eZn1L:IFV4A)CX7ji@O5XFRosZCNz^M-7f(IY<o/{Mcd@.5<s:^rp%$1HR=EW])itC>4oq/Vj.id/]AM&9i>L1wjib:Nwd)KRla+35",
    "+!K}?IcD4fXDurPj(8d}j28{<0YhpRxFuR[-Efa(&w2d*ZK!Sfeeia{aSF@eSE?mP(u+]NW33[K}OCz3G@Z{}>X^mXSQoW7!/.2g>D2xf2grIXwfe9y)Shn?",
    "@yEEFIxhp#9nqL@^GYb+BuqUfaJI]hp}U:s&G$tI9L7>TODOa-38?L.Ru-I0sgwF5EDgQ0I*-c!N#m)E+J&0fMNDI.hpu1/Na]*gHAP[R&GlH[^Irv!jUcE9",
    "[{0JYhztH7Z!1q5XWKFq*:I*J8ArOsgl$[4/4rpHLHVD-y^#Ux1CNnCY!gHIwmyqiK}AHs9RHo8KJTw>>ZR)Nps$6FcSsyUNfh^k7*R{-q5!)!nVcN=>Wkl5",
    "YsMhHEY:NZ+.FCRDTOLiBq/oDX#]D7p(:yt4m/s@7XZeSN1nBpH06xH{5Vl?xu)jwMY]rz4>DNs[iAl$9j1^kg8]&B7myb?p6(h/bE@w][f{E*@^j{9:Xt((",
    "Wq#:)vDJUPQ=SabpDhdK<#csd0^H]<yz48eU.d<2uxdt59GeYk3j-e1^V$([/$Ux*:pG!tN7!ew+SaPHF>eze2<mZI{l8*]e>d-pYwQf53rCQyV[oJH(RGmC",
    "dr637Hb<FdY[d>U4@/S}O5?8wz[GBS4FOGT?[ZZq!stPZ=P*)Iu:9rGtYu)LPsU+oXZ:v$h2aDQ*y#Y5tF]*9{XlTU1uCGbo+?=vi#kn^Z)MLk(=OtJ^o?19",
    "z.P7P452t0ZSx[r.Za$Q/HRO/C51(BZrDQzj8!&j2gq>=H{<nq-*LRobMXYUyV[4kXAlak5di7>gjZcabFM(.=fmgjxq5!@r>8w#)%WW5Yt]gLYIC}@6f>tx",
    "spfz/o6FDaqxQd]+xP[(giX/p5^R(uAbR60wzV/[%1pc%5k5B[wy+J!dr?7ebWBkTs&<0Bw?()S/5T@C<s^TDnE8+HM1x(tY(>pZO5VVxT7<UY)riFFneBra",
    "DN3@eWyz!YsBQ##5B5f}c3Rz>2LDZ]X=UpeE!kIP=8}1CMWwgJ7xeGz^VEiyd=CNjrx/.-WD1-cX)O3E01#M+?YV&cg4M87!D7@Pg-/Q>7ETC1oGYrf6Yvn/",
    ">&K(lB](CHgOW9>t.-DmNeHm#t$yCv}/[E^vwOPD&pse!M>IHv6r-7U?%BR{AbR)mFrh=[SO+!WfxfNYHCqJ*?E?rbDOuG7y=WE}PElYJ9+a<2m6@j!kgSj^",
    "W)BV%1G*xKKi?ed6kw9}B@qaO8S[4lgP@99Ehgub2DhM}w7K+f/w=*W!Q&B^%9cs.X<Ad*<i<A)})RkJ9^M:<Fv=8ze=>-:Yeo%LLXA/XYyadi@0b4}iESS9",
    "/ZmRx^Q8O3R+tlZRD)gYU8b%JFZb1D6$.T]jk.2D/iEBRj?$yaeIZVVTW27:oW0F1838ilh![m%So3k5SSW1C0cM*/rb%&)vBUt:ERKOr)t2GQHh4N{Xg^^G",
    "s0}$7kCi!5Nb:*2NAS:dZr^)CZ7GC3(A[}KwdeU7Q667-aIsuTPQs(omh-4APqf#oZ6&s8rQoWN&u*3V7V]]-]X8m/nGM<iacxv:&^S&Z8C&/o-4^H$eXY>]",
    "BS-sGRWP-wa.<mSS(jS>m(&a:^F)Du]=nluS<-MaR0C{D9jm%#5}sD6M-9O+byiK/n9W@st8yzccc(Jdz6y%i2Hj4U>JJ9WD87U&}m*mN.bvm0htvxsxE7J>",
    "?AI8s[D{2g+)wc^R#[eH[@cCfE>2J}m]>U5}}F&!^#!A$rV{OAKH+oWl%aU5J[#[xe3CLbo5L]hHUFCsB)257@]^]<hekF<ubeOrdWd&Ma^ld!D3*%T?k6-F",
    "{EpqJYxGI?G1/$biZEvi0zuD<kC/b+jXfFt[3IhW*l^/)d(HFdlh9M-8/=tY@m{kY[YDa#?%Lz3X/)m@ag]]YsB6IWq-EkPyX20HwCslrZz!.N=Cu2BT9gXd",
    "f=^{M!+Z&WVQ}]d-6lV!.!c9-F]YHzkg.}d0^QSr1AS!L25/rI}(RKs)YLa7yx)DhZ[SMIZ07})02}tqwv35b8ioU*GLI4T.bM/./{I/Yq%lao?32LwWr-D}",
    "v)5J!C)e!nYJ4$E*:=-cWhv)1/Ie]Yq@4E>ng0nk1[84N($?D5]DPglmcEBrP:2v[>?yV!Amd@c@u[09]t%R><KZe4I[<Ky]+g81xlQw9Lr.69u=kh*(j0<2",
    "*QI!bQ9BAlcFfu.-x6iqxY})rQ-tytHuoSbI[&9+^<1bW]ykAT9zHrnD-V0Q^ao/a6WwGK=soSHmOC%lBuUx9F1u]^l-2{6D9W-oHK]*+L4.ca(?7p%/!8As",
    "Bm)D)cj)xlHpDP4(uLQ+oZtK{Y*SDv/xXBR>$3r{H<QN8C*enn]#pG&ejKlSq{aC)7tc.FFW]@=wfY/rPQsF!@:C1(ww4ws.J+Dt:03n!u4oeY0^qE+]UM9Z",
    "0S9]O[)I:/Pa$DYpR!QGX{z!OAbMYt+LbbT<Zotsq2#YSEH+wC^bB6gJ8]CUISm9ne:xIrSqkSAiM?>Q%h8{0PFBx(Y%or>eQp3wvlTKc2h1jY+l8Ap8Vl}l",
    "m{CZd>T%DFB2V%Ag$x8vXZGWW@]EZrTd5NY={O.&<DR$2>UmHzHWe}We.VP%}d{&s[yfc3tN?WZmLbE?v(uC0jiNVBdzS[Vm34tw&OqZ2[.uPTv)<GxA5b[-",
    "2C@JzbLWhLBgUrvd>}Ar^/=c3uCWN6Bj$^)Nu29A}Yn&Xa7Hy5k9ycx8>Omx7@:GAg618QHzFoSBo8o0Op>e)}xc4UrBY}9P=rjGItP6hgRXK%6il#-]jP&G",
    "?:AM/&IZgk=$^Jt2[+=c5$6}ymkZFL)G}JYoVd=(.AdS3icQ[U5C7jkh%OZsVwQAj}yfrAh%mPaEe0SYKeCNI*KBXoZj&2Uj>C(T1mtsM7FAU%a9h53]dqw8",
    "EAYl%+QAFYMdLqDU3w$f>bhqIK>AWaSRX>pMc0oRV}]^MCK<-D+Idu]xFo$9=}^G}M5&x0vF]5&xiR<#Y{=XCAMK%q<ref&aL[>*czNlU+3N*V!ztDVm-O<=",
    "pVRE{KkS>$fQDRrlydGq^P?o=co{kfCxaUTyHk[2V60[Wjx<-fa[}G*Jp<PADVOr7Vp:K:}oc{KPi34X(um[Fg(-l$Hd:d2Zt$dbSQr*tiJUYwzhfT*Lb.x)",
    "E-6Ep336W$PjZH)Ts*9={DK:r1]dr!rY+*4I=H#=s0Li+rU2c]3$5@::[Ka48Wp3<pPL@pfK&OU0!21#PI=kI7fDHkoG#O#hcn]r4f7j$]#3D*XY108cQ-W4",
    "?dmCDD$12=um4jgEgMI/55asSbm}7<ysS3%eLgn105Fj&jNzRo)x}UiDv2gaDqm=bZH/pnXn(>O/rc9N]>y}E88(xPgZDtZX^R{qh1]WvKX[N(7CzKtqr-[v",
    "skFVqXb%}tj1@#-t$8x1bhbMY^NF-OU+cV7sL5Bcf&b<PN)TWkoq&.5UNZmW9-.O$idY)J4!C%@VC7>Qu0gH][q>iphPA&TmW%f?IR<tFY*U9t58DY!i4(t{",
    "FpAdgJ)Q?eQ5cG752eoe}HLbi<&zOV:Tq$pjm^NqnBwb^3:(#q(Q%@@u+15f[upyX>JA5yk*zuuxKi$ew7NCy?838Q^/%+5G3-TIH!X[9.wg)Z=XM*gqwn[?",
    ":f+W}@zX:u6oU(N5*-FXe0n>p7@Z$Ub6@smRPs^vciBw(qDCwz2D1HOkj8%L>i-ddG4&>8x7>2Hrpp)ohICghwuysuUjD}@s0r^qXdY-Hk9oDwB*4I>nPKR{",
    ".r7DQ(QYMb2<2:$jnfGa7H&#CSb?w3(gzsp<F[4LrP7J$%npPzaYYgJwv&5)KBfqCT]TIU+#C[6+in1MCJEt:zI4U--g$(ewb{Sh{xMgOsw^{LIM3ED>EBtF",
    ")!I(T7*)t53G^HFXw%2}9xWT-t)dN5R{[5VAXlkbVFF*/OX[V:?I[ADNjzP3U>cR9ucTA?3i]<?amLP]N.q4GL{MFzKMQb:-C?v=.Z?/KHjp21!yWt4i7ERA",
    "lrlD0qWmwkm5e#SH-#fXKc?PQnL4{t.0{[R*Z@WzE<8Z9v%P}$viYP^!LuSUaO{G#I+QB}OG:g#wZ96[=*JLKvIyF?7ujo>E)wd]Ehs@cBAd%rk8e^DiAxOu",
    "hh$<@nLBmwy(7hd0et0^g>w06pSHt1iUW1L9G&YNq&%D4Z!)c7j7o}VadmTpQYNAlf!/f9l/3e@YOIjZ[CI.xFTbFS*Rp:p)>(/PQP0D2CmQ$hzpbnYA<55t",
    "dbnp.%is]YGiBS#ho2eOyw).*fl>A]P[*YzvSYrCzddQN1<^N6d!}qII9F.IP=&j<=6tN00b(rzHw+RIZ3YDsacCxP}$wC}SJEA/Q><wH6)@7VF+wQ(j(z{K",
    "1Ts?#H8&yOayKkjqv0d$J>K:CdN(T)Fgm1czc.EKn)%Dta-=b=<fbkHBp}-[Y#ptq!EfV^.haU%x=]M[8LF!GHGrS^R)81bFAaY>7w7I$Z0=gUSB6US4:zjk",
    "wZSR}j#Wi<bDlbIndW/afIq>x{x9a})o1jya.aKLvY0s0r3xN/kJP3n=NV2Bms>/DmSZJ!jI:E4%m%S)h$AHIP6qkYD1-/$=r2-BEe-ZRe/e#q@-8Wv*/KEe",
    "P&Q%RGxPCe&$S#-fh$^t^A.7c3^S:w{u2^:uQ)K.FAL.!BdVUEY%90@FR(:zX+=zhw3sZI[uwm>H5dV0QnY8TBr=bgz$]/P<a)<I1HyU&Pl*^Evc4cgE1p-(",
    "xzkyyFM/6a31Pvk/kOE(}4g*PXR4Kw@#UPP8dg}wEzbxBD/Czz*$-#q^C?s91=s3y6E&C.2.VOKF[{Id^bDVD3Or6F&U72#GG$YE[0TcSiNvrQ@Qw#wEZ@5r",
    "jU<tq*h1$1ND2=&(jDU}u@F4T[OnF)H>XA2<=S(3q$LaZ0fiqrXz^>6Pd^iMr4uH385yU1/b<U]oqu%tFk)Ve2/DdaTez5E@y&b&dTjk-iXuy8W[Q:AfR%Ny",
    "X6)s[-E!a7s{ZS^uzBvNNB$2NLf3vw3vOWC?:z=uTN<N<]Z:zP>QS?cq7(3}sj$^2BZnbTH17U}:.1V1B#$F[x{(J{agm@a:xNgkT:VYW/K]pB/}x!TMg^5a",
    "mt?->s4:Zo3n@UCB<Yh).l{Ps8Z/LLJGW^VP!8d2H5=}#0(4B^PfW:]QFFuU}fsdeJd]Uh8J8&AyPh#[]pRys(Nww78T1<pCt3#O*gKV*6PJVzz1tnHgy[CN",
    "hsP]FXi-w4&1FV!WuMn0V+/gLqXk>PB#2FdsmLNICW9lvNeXcwAs]bXp8?1ue#0hD.&99)A%Y[Iw]n[D*pW&fcldhK.YQOkj@}QnfSU<$0V$04OhP4UcxxY9",
    "HK?(0P&z1/Ccs-S2+mw6Rg5@vzF0$TQFm(>VTcK5LRi9URz]Lr2!>x*xp6O6j1bC>Z6k9MeRsQIdXRKwveybPd:s[sJTwm?0=ZWQd-uFtdn1&pZtSwyd8uh.",
    "Ssu3a(kwOtqom?}YK2mie9W{ifxD!{RD-tFYq4D%(l^3.gYE:jocQvVca(yphsBNf+qzg(oGMHc5vyju8Bpz!IbBrFDu-jT5Zz(^BUh*HLxq$]S%qPyOf[#T",
    "3j9$cxI*1NGFX4+:w&q7{E%Tcs9J(%D:FFik:NEfMT@ah11zplk}h1o:VX?/kdMrm6Ey51(vSQzpT1wK@ZE&T!?Z>Mhg=hgr[vKKt<TrA?V&KhI)++nwh6A%",
    "e:VUtU^58:0pvC}QN&/<<PO*B0Q?q[@z-ZR-D#[1}mOB@&q&u*ksz6s[uEWxP6e*PFqkQ0r*^%tX+EY[!{x&aFcUhN]:=]3j2]@{vgL3sBabJu4l+p1}o>RS",
    "&%G@lr6?aJQ4Z+L}-.]{@9SyF.iJqh<SeI+yyStjEg/PzP:P!d:V@/oyu#aQj]DF}Aksiglm&*j>9RvKxkxHm)8H/Jb!tdh!*}GwxEj>w))93!d3U-}7bk0<",
    "xXb1ow[/vf}iO/p}u)?0YU6fKnRE8-}IM(n9T}IUX6=mTeaRaK+M2oPee}PKW].@DP8ni&)*.ABd%^{a+mh67UxBMHg!:j&gL+7Pl?R.?NWu1yR0<>*RwFN6",
    "U2QYQhhQ94.Ub30I!!?K&{z(VaM3D%8[^w&hu?h(x*V^vo&kqk2Lxg)b%P11{%I&Nn[RYI7C{hDVxiy>Slzqay>ia51}JpKu1>HiMXHLvMg:^v4<M-U<AQc6",
    "%lq4:Ly^[*XsdJ)!#<xQds6O{UKroQmB#U%W[utJ9EQS$J&RCbZ&c[BXQ<VkQq83j{UbpJE4y2DA3p8j9*j]%UYT^A9&XpGlmkY&A#O<?}p6l)LxgG94c8K]",
    "66:4J!hZZTrB2pD>vNxkWNmf6u]$NlK5788(.y^UEM>NM?>TFvttB-xSd^C[&zPRIX{<c>]cJUu!iLpLHnTI!v)eP^d8881.xCk^dzu*I-Y^0$P%XlFS<G7u",
    "^H1jYO&#3V-J}C?CvaCvQL!):DsTZ}^:nc*Cp-89e.$2C+N0KfzP.ksJY)=*j517Ea4<2bscDMB7KNPTcUQlBg!SO)elE%*fyQ.JFU/P%*2c1iFMCIaLt)bH",
    "7Z67Sn*?NrJ+]1>OnLTm5g]TXzyh8.wR5:N[J.@[:7R7M]Gi8eEU*FYWcbPW8Z{99X2zJtVb{&f!kF!IQrj^M)sT=63jr^bZku}l{PIBYXR}^UQk3G.ovvaX",
    "Lj*([uNICt>C3j#A%?xyQeP!0Rrac}pAsO-=/Y5seaM&+<9aO0]S:De&88M+!&/tgDo8ldc)czOpOt2d&+3uh!*YLC{**Nvk-8eOqrtE5D]HCwlNgb}sf4z^",
    "9bNObTN(dYpl-Ux6.FB/dKwno(FmQ[WfUFAbA)#<Z08]e7xqk^XRY$J8Z/nT+V-jT<r[ck<h]v0/L*a2H]9zpsThIv<?J+w18t0JKC17D+W4>4(@HvrIlY?6",
    "/*SAgtfd7>t(R%gbSvOI+wU&k<qbl(e4]g%StuApo717AQ+94bpGdFyjUsYNo<jbzsF0xs}Px>=*9*rj/#=l1LhBua)BG:p2?-{@(j5=!P3bIqBQ7KV>9n&p",
    "8?o(IAY<ApwPDqrtF7s5LNECU3]A5bHL2245!DHKLAV3[:SKPzpvZEze!yKwD1v{i)gj(Xfe*3!7V<*xpwf8&=zY2Wvb]/4f%p9)fZpIH]Bo*w6}!k}md]fE",
    "/9IjE9(lZt=]:.)WdHL?ewrmtuLZdONy^Gnsxd0i!{R@h2a]W&[0Y6tkFYcl&DH*1H><wcP2?rhGm7<3Sto{QU2XRrjpNM.P:FM{w]-GH:UWagfNWJU>198a",
    "<[H4cLHV+d5Jltga?TDc5tp(^q.vA)W+g-Y(QNB86Ev=AdKk8c[8CBHLzKI/Ra:yu=&P]^I1I=G1*0c7tib[77E?VAGILAK!C/Pg+Gbcuqp0TUK8Ys)AqH?s",
    "[/uw):ZlSN*ulF-qK(+HAof]N0rkXWOjX?-}wL#>>FA3Sx[kd3TwO*140*&yJg8p<8(ksyYij6uOW/#/L-fX-Fo6$#k@sn-[^JLTsmuJn8]D$%F:oGtv}[J*",
    "p{mSEj]z/1+9Si%X!ucbLmBp*xyF%>KyS2X8ZP&!uCn22vr1JaW.5F4Cui?vr5QZa!]n!O<R36.4yFFzTWUCM0MP2uF>??.IBYkb(MXaO5<R6]db#q=RftVY",
    "++7?Bdd9oDg-(C>c/{J$>^+BR%4O]tr@S?X&V^ySq:!wY!$moOKA<ZfLJ(mcb#/T8rn><fkZ4f5s9JF5czAt+@q9uNBJlh.dM3ZiCnrjwoiKRWq:PmSGj/Z6",
    "Z8yvQ=?@uJYWTTB*cSWVx6Ik[)[PRyP[s:gjMxkBdd/{Il%m*o>([M@rm7UZTxTYFyU^59FJA21K$iM5j!c#0xt-s7h=L77E8kNAM+B*6w=WlI]!juOieXoq",
    "?:hUPl{m2f:w7etj+VI:x>}9$2phP]V=}j-&?t$SO4lih9XwCHOHqz9FNg#Oxj$sFj[*4sBl2k6@*C)>y[vfzt**d:}o=N{[=j8rr4P9uptfXix9O6V=PL!.",
    "[C0%FP=NcJ{I-:eIb{WXc@L}N})GKR.cqtKbg1UIM6AfREon^5-m&^sgts7qHn>TT1Ar%5O>rI+8r]tFxD0e%BRx/1:5nc>[OPkEM=RQ/>#IiRdgS9VOqBpd",
    "buZO#5<+W.bFGE7E42c0bTfI6niSEBecOWFv%wtW:$8b)wOD@w9.jnYknQeCxDE9xf3YJAd1odQ&lNr4z%f/m!I<.+c8$j=ZCdrWZC9w/D-eVVKejsbh*){Y",
    "PKiS@TOfDUMBI#WNz+ZZDtuxHNnl*83upG*r[6g7i<kuAW1Am%0AHT4QN>y6j!4[ZmkHNNbL.>-O#.E({gywxGKV^U[9p&.g1*l)}*+WkxUz}K<5-$eDi^KA",
    "@YJ6D]Dux>2<l$G4ZsKjKg7VMQ>8M7)UAxTCLeok><(2=F8:hF9MqPd1S5![]qX$8Qp@@oPVN:ve:n6[NK&>0[Pb@ifp8M)c5W1f}}AHt?<>&}yJuYFqV/81",
    ")gAoLQ5To5i?T$[X^61T4Y{.@2Jt52+XhL&KHzCaj#MQP[dxqByLWj^YA:ZW[<<WVUVuuI)ExueJc79+*7/)k!!Hhtj9XqosGOBlggdr&pE7yR1MLq[rZ6m(",
    "C}#ay9x=}O[/^H(wN6[i[FHGb5A<lY{z&)DSgF@?f4m2d=.>{#@s4^G:g70)5S37YP=uc(B.!sGlR:AJ{I}pt1?r-lCl(pc(0eHkfv:s{q#He0x#fjnc34!=",
    "SCN3T0/G+8(:H%kxf3s2Wu}4cK=ENVNGvP:n8%z4Y{saB4sAPk1wj1J-5>2J{gsFhrP]E{C?&[P^$Au+Xu2/%EN3LP(1-t{LnW[h2wHiNh*Dr8k?4]F7*{xv",
    "@&d+E1ZXj3Gv#UcreJrH8#f>8r9G=%Y}z1Bz$/a0Mgxy]9:v.G{%KdyaLzo]<XNc=u%#I)I5oy$Uj<JKFkUbPGk/7(>^-]P&/#RiK*cwcL2&z>snV}wE^^AV",
    "xoC5Edsz=R+CVR1dj}r-qKN}:nM!HXSh1e{Q)&/iwJ[w5sG9XxGE0EiRHIETI}&>!p<}QLQVz#WoAt0dggGSH>/&eD7IbMD<:.iK>nrb*be{Gs&a1U2X7FWU",
    "t?F[w/sEo)C<LAX[^0y/[2ZKJt8zZF{A82bc&r!p+K2bsdyMzLo3EEzUsvPipp&8m9^%mo(*8a.u*?:krvr46(RELzk:OOzcNIqd?S)tKkemun@CY-PD}15z",
    "}}jx7Y:J)+D$SIE@uhHsz2%^TQ6ahv0Y%YpiyWpurl+P<*emc2%8:zwk/c>7K.*{=O?!^ul=B!u?zO#Y[uM^obih5uVJ0cI>JwEKYg+MSWE^Z3VN4W:yzV%f",
    "*Ca2ipgC)agWOSawbHWpo9R}@Arf$11:%9zZVN7YF/Hbdyc45tpPiq>U>[IVsz[0]Xx^$#(-V@$.cL6o(is%WZj2My)qUo?=7(jwRXKJ%M)]yAG2bXsa^#vk",
    "6vh%59pq/%I0C@iu.u{ER>Tn)rPnWyYG<.yHRN!jV)NM#n=b@:LkqXz>XutN<!+nXn5%.bY<tPIUG{9^ztN[>(?bmzRfz-QGy-uBkV$]3qQ-/8DXL/)RY@Nv",
    "HB2:4CIr5!.j4tBnj)X:f3ZV1VI*[KREa#WSYFYm]*A&%[0PBs]lo*JWxjVsZ-ycZdhNaF!Fxjbbx.{.q0[R:v)^m6uxCWrtAe{mu)bb:@^^Y%^<Ix>W45gN",
    "-]GPoPV51?L260ruErU{FfOB[J$X)bu!kDzT/e<7j9^Y[3o)>uHD-{S]^erMbD0W[7c!01SW?k.098Y#PF#E5&8hN6Ynr5jMXQ6-eXkVicVntcdixaBydX/k",
    "Zwp#0BuI9*M1vB5c@3.Fb2ypf)/i9*[S$aBh!a-v.cgc&N8rCeuL]d^&HFl-!Ry7[gr@UTTC.x2kK]GYGicPPyt800S0*>DP*l)Wv6$Hyn$/TE}8GnV[C$k]",
    "1ygvzLZkwu+Izy/T{!wa1$Vh2gE[1-%nR#t+?*7NErER^uOj(e=ml?KUQwExw$i%0}xqn4+30I$jK=X!Alr$9B1X9)8qU-3@)X$KJ^!kGw}SLMP(e^{fmV}n",
    "Z(CQJh729(%5?G1pI8+50pCgMh8zqe@g9cac+bHCTk[oMxD>AB[G9fSpqnr353ouY[W?a<p6zelRa5a0Auwzd?>?W!OyBi)k%[]6TvJi8Dtlfr7>4iX*nv6Q",
    "4K44T%eSHcj3b?e[<mF+MQr<.NzDUG/zw}E]]3u%zmB=4rygpupvdK][xD@rhqkl-Y}Fd5A{v*&KY/eQO8s{IFs#rVa)tg$*Z{7ci+tza3h!j-jS@*Ra5MIv",
    "W<f[h1*nihxC3(/?p08e)0fVvJn(:Xl$[kadof&KY(VYSq6k:x<0gHat*(p4J+{o!qNSO6)>d0INVUCX6%{wtr8..:<)89Qomqi?Z{Zz)cJqCj+XX>.*f+{6",
    "fpBfX.D%e}O$w(O1Ag7snm8s*>.Lf.*<QQ#wFnJ>2gQ8PDVF%!U.Y2MqO1a7CjXIm]v+*vo)-^+axJX1Ffg5hflRqn+dE^Cej8iO9<1r9sJ<5>l)[V>.R&R@",
    ".2rnS8jAcko4:.>Do6TC5T&Y7}Vc#dMiK8n8P3UYq6NZqj#f.#ec/943NM^zT9piSpZ{^b9b>46U*Od{]o:cw6xT#L=bF6ROPM]mXF7E=0zR$Rdhpw%@fmpv",
    "LJ7V5sa}xO-]14>3&jG>52Dn-Eg-Z2ujHt@H6WF^)dQQR]iY1FbK+X0*@>X>8{Mo[rvhY.[tPC[66.[Ky3U$-[x&CV49HJ]boK!%uCGriFWVt>Pqn$MQTs=g",
    "eCI7AF)6+1DF{.2mt6d71.P#NMwY.4diCp[RM{DVp(UAJ(I$O8hviRsj9xMbU-PjPL=S!N3gJ[aH}gigPdB%zri%UW}e}cdIG4@W8kOq8AY$wstRSi)IyHh[",
    "jF%:PEoXA6qne(pV>NxQ4k)TL9t.zi(t.5#d$Ne.mD:eV?Ckv@S+Rj2h5GO(/LdIh@dtuw[]=Q=SC:[^!og8CS#(:yD1mxM!vf>LT-#p.*e%zcJ?WsPnP)Y8",
    "+vy#Vjtk*N!oX)uynU!FwzfS7=)0S94:KsL<0>7Bk}a7i!Dvwv?$prD&?bw?k&lxyPqQ4V=8xOj]KHQ5nHt)/2IsCMql2dvw-Ck^^<-T!*2pL/xWbacIcP@%",
    "sk2$6]>:vUn/C2zt!.!RSxR#3tXHKngdh]0DNQR6^jq?O8lGf9!<:%[y)k3kZNQF)@lL!FgRK:<{LC4SCHqoQc0(Oqbwt3p4MY>hpg$X)MaLf+E:uY.Iy}.:",
    "WmrvA4FMOB=wE6N2SkC$kb-J<@XO86!kfj0z?qse*hi#5qkW#X?*dEV*UDc^j]IvJ/$dY-Zx/hEU=m?M(#d%E6)s1((DgS5nw?Dpir#XWu.(DCvsp@tnbIU2",
    "{grX{pcS.>kM#N}=?^!h7^1}exvoP%=8)*-[xjVFP>W5d)lie6OOV6a<8+l^T2%6An&/e@SVpI(zS0OAMN:tIgKeuusTy&N:DJ0<r[:!+U6FyWVTx0>xCQCM",
    "cTbGhGAt!Uk}@IWR{f4S:Yd=7rw1bzRA^3}-kg^BjOzb)}^uR@OJEaguI6Yp)hTo<{+f-P]&D@GEK9h*Lr+^SwNqbZXeIwC(t3aVKBFPfqTZAVGI9z3z<NpP",
    "9aicX*0:.CA7>cBCJdq.{4Zwf{gr^>dT2jz6zB(MPHJW(BO0E$m%F/zoj]64j[+MSo}MC{s6Tf4x<!XrV13qzsw@(Gia2J^-F]A-R[/Y&2y09Nr7.-S!R9To",
    "^@TjCUo15[90wA53m@epZEh{WZ@#3/[}Ln4u{^}e.uPfwqzUrSfd#g:94V+/jijMO(QA+f*RVj**7[Z:]u!+Mql2bUh=ouOj=a{vn.8.M/D7M)>$8aV7Xmcf",
    "[BgfHpyT2-jp@eWkT3uWs0=9}*WfZay6h%9:i?gd44>T.==/-0^]b#PSp*(YO0^[{I*4UJ@?5XJs(KYVUz1ColuJhk@h3qV=[#c5h<fFF.$if]0K6$1>)aAB",
    "nv=LcISh2VU2b&}qujkip?MN@qQxLW1Yxu(4zcVszjhI[GPs!MAK27+MBVoHB]lHerCoR5V]HK>/c*9:8=vU9ZCL?eFvYzgB(erH=^ydDTRARy}OMyZB(fU$",
    "UuY<+b)FHxEH*QIMsHk:ku0-jOI@WR{$=$+X0WGcvl@3Nb@BI.vkzHoY33J2]]GSO(x9j!xy9.bwwnnxcewocsF:6>w5j]btM#W9e+J6FSg{:H]%rA2ASc]U",
    "dpd+G<FJ7mtB9Td[w:u%Pe)iLgZV<1bPU$0w%G+4Yi=(w750$%&2OTaX8VOr*)h6A)q/]z?:ykV8qy*q}P}=UmFit6J!80zn]HB5yJyMN-gu9T<s}YJgQ]Ih",
    "v6+FTc=AMQYCj6gpXm&)WlVSyGQavT^HT:c5XNe5Q>rrRk!1DiF60LVxQPpTd?ay0LN)vo[trkRX5qeO:QzD$1]U#e{rUx@RXnyS0NrgF7l>yrB5/wlE[Ix&",
    "HwL%nC<nNL:7y4Rd]?{iA0m-pCCjU4ISDCJX?5LfSK#@2eTGAfgjqJw(4f*qBr?y/-D3q^gI2NN{>ZT-T)TVMBkiklOsUo!MEwCz9vRl?2I>-:?clWbA4vh6",
    "oDB/qn&0$)]z95K*OZUlYHZpZ}kpHUgr1U&j3HN:GoL$yiODtDq2k[z(me)P[LOJ5P5=fz67WK<C2eyFYcm=q/a{(T%ck/>*xR5-xF-/MhNFc%uPecvh9!*#",
    "..[}SDJ2M?l*3B]/t[g4IjMXNaHNsG=vY!tibwU$bme</EaOxLGiCwv8TWRmME1GV4@]!}&8sK1-TQL{N:0s6Lz%qc[Xf+C[.%/[UF#Qg.-m[v2JC.8:WcpE",
    "[QAqB/bP}tsOcloYst#*c+>$qjRZez:?[BaA=hxXDfitYks7tKM:QqLE(NsRYA+]wAN)>E1<=Z]Uzm-3wq9C^mP({&ChH8ZBdfgJ}0-v%w1ZeafdRClNzTQL",
    "L40:m&2cdd]eKmReZ9/Nt$<XYtjqMn?cAp*[Z&OxLx&^oGVZqMNcXev{rAjU?3z.V6S%t{YGiI8Z?d{(4oXmF}KFA*jZJUB:r%&hPGF}$r9qL-J[&5YBpSj/",
    "l(s8lQJWsYyQRRbe#HMt^k$WE%b^Uepen#Apx/jcFJg*wj&8bQ>SREiRqUzp%4<6wAPCsT1Mm&9D<mqgOP}c{MXQ!}+$@#XI/eDWb59wZF(piQA=l+zPyJAR",
    "n7ZsSAn(sYMfMm[IR@!*4P?g-e>vw+z%^{9@/JI.4%NN&YQ1j?88Rs0Ziyk[d4vLL[eu:u2LmBAir*O}J[qWamw9l2<eisd{r[!mNED72)5/l4gD<2i5iGM7",
    "j2n8X/:kVS{GGSNZfcBzSzrdey)dN6}!aL^m+39tUP8Tl?jtUX<h3e*XkO1OiwFQRcD}8$G/N/I-[x4rh:5G(^OTi:efC-(6%?a@i9umx)0AbLX<a5HuEe=^",
    "OeHFUCRqfg4F[qkfV*PVCK!>yVTV())Wzeq9d9DZl.i[F*kkXB<U/nc7eiTkDFJayjJ6mpXur{:+7aHn&{qrkXq3IAD.1%SkEu/]]):+mzAfZtSJ.EfDm^.X",
    "cc:Imw?Y)n@1jBtR15EkZxl+y-ZXh%&zfl1*(+ciaH%WErg&L$X&ZWDv{nmG>w7QNj=IIjyLg-B/n1=!DuU*ZlaVU2dfDh5dpf63oN[:(@^=8cQjpVp]Z-9{",
    "1GJ(b6eN{TeJ14M+XJ=d:Lx7Jzei)4iV^9C?G6jWZZW<=j$]SYb!0{Efff8QZj>qp^{:vGj0Uet}Gp1BU3[k+P2/wfll+tfT:[Z0CSaN1oJZ:C]=wJ)1bg*j",
    "3Jeo/pTEbc&t(<-4Vcj1R:{gWQ0F[20?nKsE&N.o<HkoIjjMT3l){gxoj8pGd#vBh9x0YY8koIpdeP]:9<{ANYo+<={<!}/I=71WR)8Tg=ya<0%c0Gv=VdMk",
    "xSg$VgVXPnn]#*^IOWBF-as54wcqKNBG#>xQutfEzFl^od9kAWpQmtbHGN<AB26{=Z+AEEZbch>}%}r5E]$GcOcnnwwlbI%eU57ipbyj$n2rqmr)k@^:S6!q",
    "u4!%mw&Dg(k-{C8gccGVe0z0=@)B(jCAJkUBCPuxZpmvE}{l0<jJjwOU1^yvftkojHGB0Xy8BV.<)[[Uj5]!VvWei:!O326/3NsaIF{b&GeCNXgleweKZTCp",
    "@B?g<+31H>ELp2.?<AoxzS[/oViUDXP.j&@&7x9Abp&P$Gl[E[spxI@1TJJVsVIH.R+ya?y{LUmaMhP](c8>$@IouDh8]^ic}7?M[z&i]2av4#=Fq8]Q.E[X",
    "^i:e6i*L3j%m1W3yrL![6Yzh>h/T5bh2PuQO)HwDz-kj%Ylz+xsVG@A6%8FS*W{>umT+ZPY3FUvBS^u!kcKY+mwk3%p<(aK3Gl^hQivz)o}=IZ)Hb&Vl/AtQ",
    "/HHA)}1RKCe+}[vX$?v/hNDLe(24[HmE+CUQ/9&5GeMov=>k$(sB(DlKp*^ut3I-MeW8R/:[Jdzt>IgFEzn+y?iaaNA8q:G74Z*{S&<(Dm-WE^6sLok[6z#-",
    "&/0spWxw?0?Spocts-t>RUTx.L8($R=811%J*$^wX9laX0{HAKqD?P=2T5MA[y4h^yIcJGyM[CpF@.xJIs#Nku.x&zyr#X?C/r:*./LtrG7H61&PEe=qFd8w",
    "<V{06^V^=Si}/E*H!N4BvFm+>VYt##&b^RjBiZKd4natrZJm^bs<N5+0/Ar4q2u7aj*:8@fU)N#s9o=D=>--eO.sC[[U:j4.9M1Fa2^Z?Ao.j2=F2oxq1)iH",
    "X.L7m6re.$[VeNLy]qj4sir=6K$R#ln>}EIzB[XBOyFR6]PXZH.}B7+.Q!=CAFc@++?LThU>}q8oRu0%+h]4uM3dytQpN>>Sd0cv+lFuWpS+sTF9V..>JfVF",
    "!I}]!z)^g<XxG9l:jye{B!V]FWDfN!L(3Q?Q5]:Xu#PaV/tCmMQ7x*J/*O<F]!lsPyKXuUih]8yxBd>sFunr>zKkIA.a?M&!o&qE{srL<Ab?qD{tyzqFJ[Gg",
    "22Nvp*E+L7ru0]P4:dQYcXz#9pVu1B*sF=>}isY5UL&!qB3v[r/EZ:%yIKw6?Bm0/}K7:ErCwbn^O>%CeTi:!p?{mkbhI(:?2XO}m{nZ6FLA6tz$Y?&t%y-T",
    "6R/lgEGe8EuX0rrOsKE.JIUSMJ$WJeipqzjWlD:+2phwbZxJ4#f)&ekl>]Q^+:a:x(VtyXjcQl][=xUPsZmTqwN^KY3NSWFp?5(8Y:D>27S0vLSwG88?RVmU",
    "adVXU9ST4ki:2Hr@v6HyhY=RDRozXDkPWIhcRw/=OtTfq]l:Uv=<N1O@9WviSten265wVN[zxC/)//wbNP>sMDL]NKx*l.0lgyVT^7BN}w@BF0^^Q34R]#>0",
    "5an*O2%Qx?cLq}-sJIkHWmjyOGcM%G/{.0erVpE!4eqvNs9)FImm/@@j25?@+hGCA]tth:pjy[Ac&U!s)$A!--#<V:(}(UX=D7Zic-C&C@ad}%q4K:0!B9Nz",
    "(VfpgqYUNr5lyE(4XejrxH-HUql1d[PpOD=t.kp0yME@9zUi^z=$eKQKXXQQ7Pb7#DN(l4CjU?/r$P7Dm5i]?U2=J9uKk481Vn=lQ.]H3jK3CH/SWpF^*ydk",
    "*n^phDJOJ17RF@io{as&)Fy#Ab@LO$@E{Rr2$DwrD$D94r[LzhL?@SKRRQE{d=q1Exz*bP3j!&a)1gDti>M8j-K?W2e.Yq4(r6O1^hs65jAOe)A}aL@&RwyM",
    "4l>>kf3@fnyklM.D^sIm8-i$fqG.<psi@%A[Y{!gqMB/?t!^j7Z9G.zA!A%!yxK52-^66VRO9{GEa<[dn9Be.op6aW-9anPK<{V5}Crn=SfW859](8ts{q{)",
    "p+H$[aQvnbX4I72e#>y4dyi2ze*hNRC=l4nrU4ptO%T[753M$JI=Jg9D[Ei+7i[tO]5#vyLmCkwER*>8Vo$KW{bmNKZC9x$v$yEJRGGl&RiiqMtLUO%85C]*",
    "xs%b7ps>TA}FLPS6gdH$UOmonouj/@7+&-IO!QPp?64XD{CMJOCBuzgKNIj/VqNoTPc]:+(B)$%cyMO^SxvxyVq:>%[xD0uM@>fCBX^4l/:kSR0U6U!e^7Cd",
    "2]1rYRU}3FR{/x5*t84NKXAfUUdxDXYAZv:4v.^ct2kVC)Yr^vc1yvZl$RHG3CY/t3S>.<Nikcl7JJC>uiX@:8{3>M<^lbbE<SG(DwQ>Yi9pe?D]q29(u*Ef",
    "kCmyZ0u}edv(/h82EWBa&cwU]e8K0}/{be=YFQhQi$:D1sn}?II[a:wNN[PYL1qLUpTqX&D{vjg:%4O+xix)U^K:^23fvB4NCQ<??^I!pCr[FSRygeTpJeI)",
    "p7Jvjl>k/4Uo3Ye0>.V1)[aQq{F8ILcN(.Ih#5$!3Bfh=yMEq7q!t)@QQ(YlHScAX2k*@u!uoBclCp}gSbFo-t%v1s5p]NQNbk[o&a2n9HWJC?Fj%oq!Quu%",
    "qcYIk^umjr4Lr>1k=dGdtj$&Kd*3KQrISAN2%8}ot.oD-lvCTtfZ{8+]&neQsH5LTXglX3?@e&@R3DXQ:eQ!x=RJQp>FhiHI(U/}A4NuL@f0L>6751@(fNY}",
    "=zYG(o!V3qDLU]BIh1USfqp8>e=t1AYRzt3T-P^R]U0vv>P--J0cdNkmGCN(aO]70DyLS&ur39LpbFrr0+?.nB<:HF3P#f$p2L^i}3:f/V9GXEq8aRs!<tO4",
    "LlfaIJBjvh.9Y)w>8%aVL[JrpAjKmMx!2$2e86m+q{}G/(VnT6/csuEU0M=nHOJvlllyqm3c]oU2ao).PUH7{1Z1-!VNo9am$k$R>J581wPh*8eksy17H5>O",
    "(c3Qt^?e<+]f(^kyAMG3m2jjm]5+:5<8H4+jB{>ZbStmoHK[+4.tP*1jSJo1)w6jF7zShqc}^(H@kB1tlegD6RKECzZJ5WC&g92n(lVCMJY[rvSf3D58^GuW",
    "U^3xh]&<D+trW<5hI?Ue3!c?%A=L>ZNjs32CFFTn+0N3{B8!tJx$pR(Jh4m+R}6N.2t#mi&=c^VRjOmz3A3vfA@C:FfhBU>(2-&b}4raygCF8N[Ca>z+=zqN",
    "3Vf5XK(:l]+uHjrY>0z&[)pgF=R3/j?2M/El$yP^EnshVfZ&v%3f<0pbR0sy4]vnZPcU?W(/+H=P$hf]BQP9YJ*H<8ye-Kz=-SxVEE[Xtp$txuTw0E*Ag!Ox",
    "?1NU1wEc+>CKPp*RSVqsja>=qjZXq=}iHs#XAu6wT=f2Pyo4Yp?CMVtczNAg@oBeD+V@KSV{Cdt+:<MZufD@TbJ-ebgU}O[8Uo>BKrbH<:Sh83qlreX!.)96",
    "(S6FPd^Cc<VmP>xggnTv)JyL7N5!=EI@68f4FrX2LWq+<!HOvFX5d!On.Yt1T{:D=z[cw7KZz=Fu..RLQ+5mnA/NP7Mq[:=JJJX=%h1XrEp}W4JLm[bA.)m{",
    "tSA%)Dh+:>Z}nTjIW2}Jcx?ll(NbH]M3*jow%(dh!DAPhR[BrqgXzBWWlyFNP%$6!gAZh^hnoxZQa/OL(GDnHL1SOiyjE/)RjI8v?bO=bMuhu}]C^+@U5jg!",
    "B?}HPqYiuE9kTGTzFjE$?G%#r.Jf+{k1G?UC>F(3l(b4?X@a6Ikg:x24@y?J?)9q]Lq:%lQU&CuY@)ii{0:h$9Q}HfxW[[XucFfLgHuBeU-@J$+N4XafyT:h",
    "VpU4HWs08*SJ/xBgg0YawqFR]U=BpUHL{MckE$(+e#D]X3/47ca41[nyOt3Ss!0?s6yk.!&R<2m{9zU(*=z3gYt[[e9L(J!YAB8z:7ZFM+E+m{r9]]3G2.cV",
    "?0B.b[su>%[I*fR}t[mM(${Pu{gY:s.5kJ{XEb=3O%ws4bLGKzYVI9RcUH@H)2EY*?>s2m3oJ3])=h6{%06+A1+X<hyOw51^K39[jN/HIyrSlVY2f9ynpH{k",
    "K:#FP5FUSs]0W[er:zb0:V-MaxSWlK^o<ELdQ1!ixbkX-N#rFc?DKW(6HZX(&8*])u@(gC2tP6CG1DsTLE2+<jU+$#w^8XOVV*6ffv?t^^fnHOXp&je.#HO*",
    "<SFiW<!Gc(gtC:7H7ADjE<Wq$!-R(wGRC}I-XGMR{#Kk#s#silgc#Sqsio]kr.GVF}m#{u67sB<EY%<WdB9OCZJKp=m5[TJ9](?3(-5=rP4ra/rFSa+FM@bX",
    "F?{bboz$:XoGz=>T95w<&QIUB@@s26.Tk>{%9llP{n30efhG!yhnKsFlg*-Ue+)Sw2orint$iyp92MNvS{J(Uj4uYCSJ6>3vuRG^YYUV9}PuP0z:958(Z^se",
    "CTX:5tsHoeAa3Z+o6aoMOinkmP]%ZTht+[FB5$a!/ng%(N]}%S.?KyHq!{hx3ao6vgUJ}S4)xJj&7YQ>4%nGHaETyJX?(:)FW66A8T-jL5eTOb8gj3mO=>(D",
    "<du9#@t![#(VyFfUlc+<)3n6Uzfobwg8*EJlSG^==[:NcpI)1+X/A0oqN}O?]-A+0H{/xMx5gr2{SmA^da@q?9yWIyAWPd)MBI+SNHrwE9*xCO)c26tM4E!E",
    "ZEdD1RY>MpNR1b^n<s6CI@sd5b)=WV9VQ{<=o2:>ovlJ7W}ZqJ/1?EOA7J!f]Im?s.4h0Sd>6vufW3!Ez?>y{DWt@o87Pq!!t$mkGZlvpx%ruH5t#z=j#)c$",
    "p?@0[F0BL}IT/U?6pZ2=f9J{47vm>N([YC)r%zXV1)PXgWuH%IIN33uzsS:71xb.KVt-I1oBY&MHROn6Z>.96tB>)fEfn6k--Ux?O6D&iX5Y)@&7{oy1#q%w",
    "V9B-7t/28b]:BE?3y>G-1<b8?&%{toaf&T=.@l/OPIbg99Ox}3JVciY}kDMslE:YgzfRI>H!$UHx/#0dht59NV{60C94r=J/J2$o0H@B^h$e#pySYJyAzb*R",
    ")G86>Ic:uEY6/0:/xVFKUhltJ?-Fhhyd*LzX6C.w/aDP*2I/zg/4cQ$z4#o8(4lk5@joOZTzhT$m%RFb!%kd:L3Xzuok?NaqT-TtyQKv#zjDv@TFky46{CJF",
    ":-X$!lU8VrF6*.=o&!<xD<$gnNqWOv.RQ:{T398s(}IU*nv6UA9Yg[/S&rqur*PLKJ!9n8&d{P^IJI.Bo+^!LJfrc$H1&tC@cfd>F#@1pUDryOJ=K.B!Gzmu",
    "}aUQUC4N$tn{2&3]53J]10ojVI>+!doxmB<se0u8sM6vZQ(cvE}eX7Jaq.L]yMWXPp0fiXH>%#8L3aSPWV^+)9i%*hN>UJs3:XfnM!OI0g@zntPv#}Xe>MtC",
    "EVdR7=@8wXEh=xK{k!+z+hmTU]=A%y-I6}yC<9HtL^W0JnV22CCB+%gSpe/o9oQh)ceB}3{(@c.3*0Ay2L8*!xR8#iOyR$u[J9j%9XPD:UGyD]<Xr9]Ox0BS",
    "kK6TE?11TREAc?P<OEboR[R-eI^3m2j%EnJ7*zDzr[MI<Q9Y3v.-Q/@fK*#-1t3S+h5XQ9Y6^ZOeUCP{tM{c{y5Z0=Dtj{nFen6u/2YNy7m5l{^^]0c/g:FG",
    "P1^7NL<CFQ%lLYfbBP^Q1uDl[P6=3=s+&dI)FWzZSq&}jG^ceAeT#q5v0F)dC{dZZTGbHuD}8X=kWK}mX6=jc}ZmX5o%sM7N:CIHy!Z2:VEmDnhs(>Fs8d8k",
    "/ub&BHyR/Ywsi5DJ=enB9bHO5&bdN)=P/0E{+cZ.ajFfou}t<Q5a2oMw4xyVN&$2v0RqeGMOK7b.#FQ)dh-R)tPTMV8-sI>U=:HLXl1k5=K)Bd+pbc9XZlp5",
    ".sV{kztpf+[:!JG@@GU<mEGd6B8<WK11#M.NvZ6CvPG-3mn$soT(C.@/u811jf(jlw(-eMW(NC!NW0vdBF{93Ib-9c*@iLJFv6^PpXQQRi-:2TnVFJg4JUD{",
    "/P=R{uDMB7VT^M3OO4%+y69^yrNPk3}iWUwOIox5JRup]f/8]V>[Xig(AQ*?Co9izP>quuYK&kAi<!D9xW&FoNzHHuNr?YeD^9QzYCiPS5XVZeWsnJf[cDEm",
    ">5Nv#6xL}3MpF$^uf/doe5eHD(di+rs)+4k:k4OBV0lW!/E=D6(CfV6Rs&=TX(g(Z7$KW?PSUqYq=dEiAj{dX(/i1X/Y#:i=f-86^Bl-NoX*T!V&x8f5=s}(",
    "R?PeLV&t=FAsvDPM>+(tJo92{NY@p]Z!.f>-A@tqs*G95w0m]y7@gZ$V7nc=JRv*+c$.R[E2x^R>egKE]W1@HJDYm+X(&6ne[iUjXQ72IL}^x5*620XBmJq6",
    "{ZRnyjGjn27/%R7uhM%GLALNIVoB/+nr$#B7z&]k)NB*lLLQb>S.oG7)VW6hX}}:L:VT(ib1A7XcWRU{Xm^5wqz>ClD{!WZ+?Z-(ML/wAzFk*ky6*J}izI=}",
    "{PRDw><G/gnr]-Cs7RU.cS5[97@X#I}Woe-zQJ9nLO{=%3JI5GPR6$i0^KYw=jvTT0f?s(2@mQK[di3jaW&sWH.lWk6qBCSisJ[?1KV=*eTgX0GEtZqz@x8K",
    "^p[328Cq?GK?]Frn#RG4=XR5KKz.a:uYM6x}jH-L{OmacOO#H!(fj/5]sn5zzl{>HjAK!kNE$EUt!!/s0<#pU>rcvM}*2?ww{e4QN:3E}R!^rySjC)TpFEVX",
    "qF*=2UnaiPE+/Ankda%>?>}[uO-]@oULBBZNA9g<Vt?vr{mdmJ[@^jSS)>gF:vS!c+f{Ap*Y%pcuB{RCt3P@(ukxVd3gWKl{%YH@s4pTMmdrvJWWYUHK4dq)",
    "<6bzVLbez9ArZ5m}?[&9FIX3/at45xEydGA3u>1mHxBlQ&FLXpd+YvW&(%eLpSql+mD[Pb*Q/D8fS]y!keu).iK/*<)02s%BZ]$je?hSxgmiU@2]}>=+{FBl",
    "T=QZzL@iv3gu2(54-uM$YvP/(JzR-G9nkT?ivUB8KK4E=P^JG-qdI%g*%k&*l?)#<jo7+f&qXpSi0WllC01.e8r4$hx=A/ezM<S[H4cF4Loiq2-@B3(AZzIw",
    "AK8j.<fX)%Q->$Sje=0G4{9@McG17[O</fB?jf3D>[?E9)5[5VX##0)uGfY7S&9CPe=u{I1>Q?%r)Tzb-Z1f^W0bFu?@qn[gCF.^pcEQ9H&zgKxkf3#vp=V(",
    "W4Gz9dZ8Z#Apy=>x-xCRa7sW6+XlVS+fBZ]oyx#sg5Bp=A]#jyibNZQ?/WQuixlYDji@t9R<>tWpV@meQ$H:!KXwO6}6[tZ7UXmtzqTqIg84gNmk@P+AlJ.a",
    "6)Mjl]2-2=PkjY<(P+L]otaTUQaw*[N&y.3&h()QOM{yjvC1w@SEZmQ]PLVPYZ?i!uqVU*jjbS2/WZei>TCb-U^r872ZVG5^)(5/^){{B/+GN&+=cI:lUjo<",
    "o[)^]gfHS)e0INi:Z1V1<Go:&BT-0n+/KER>4&QGb2<)#wx/S=cCTxAlUhY!De!hl5Rr/}.f2?aQH]/R6T<c+6a&a:OMUoR=$jeCaLgQ/::t-ImPC#Sp+Ex]",
    "z>cT&.P]rdvgCvL:y:32T*vQhP)YcHrVjyC&[d<DmNU99[0)XHjKeoHaBCMN/38$)8yk/hg{f%Z83D!38sn2?jdc1]<k=+^&Avp8o?ffQY&2vTMDeKfroCbn",
    "B&-]iw?]8xq4]BJixH>vXLw[D4wTRkyONm]-pSMXjwtxqoB{TW{r7BR/K9Lf)<l>p^PHDuR%An%T)P>77rM*16rFaMZNSrP)cqjL:C:<5SpdnFDAA*Zb$(o@",
    "Kp<s9sa=&J6xVh?s[N4}UZwPn1X6H3ZSSJ6I][F[]I:Tfyu1Ey96A]{!Q<agnq*rpS)AZu!cSGS3PlbgG/Q/tZdZyupIMRH-(r*dLV6J3S!Pejub-<>D{XXv",
    "f}:PXC}>X[{d4[j@uI6ciD.UQmg{FHO..AbgQw/FEEzValc+sg}OV}m{=AKW:<8rLDUp{&<RLteV6Op=Q[^I58hUzBw2<LQEIVC0qQ}<r:oww0dDOx]E9LAQ",
    "qu7v?Rhm@DC2t]pkRDBx&YV8xkhLExL]@0sk0snt:]{iICD![L9ZJ>{?mvW^EJzP[LjG@W]SP]62Br&(Uq4&o]6hecfD49#p%a:{8npcZ=Dt($!?]zDaT*E{",
    "j^o#*Ow0Ujk:Md)L(ziTDK-.29[Uex&TjR:>D2G}.Uw)<T1VWUth{#U?cMb]A[D(oDZKn7@BI=Q&$vUJgu]I4*5xl5@<:KVQxW)!&8l$UWg7PxBJ<3@KaNHF",
    "*%w*COpgZem*E&d{oozd]E2de(P0UKUZ>s3k9f}i%3BdDSDNFA@aV0hWoHwc5ngTgjiEss>lpDsc*ccg(lYKmtj0.:iE%crw3k1rRp6U4q[0[*OA9@EfeSMy",
    "ZrBvZA{?m?OM%vTt/a@MQ)I3&wusPH&cN6/rnVAdCAioauZV7fkrnh3>w>T?.rSHeWWM2tJKIBz?TS1rK}^5=/1sPaTZP^3WoqWS>%h?{u9T3nAi-8t^HJ9D",
    "PC::F)S1Sq+3&k7F9M3wf/)cRn@6ytOA^^ltsA=zN{scT*()4XWzp&n+ELV]MvV>eMAG!4Sex-ckxSs=puNh@3e&v#+jO1UV=Y)wM.$8^/6f9!qQC9i9jt9M",
    "gIOI^b!CNc9}MNm/P!y6MowDiB(f0nt-G](-QwpO!75zPOW%>WQ:U#4I#45HyIFTSq<IC}CBz3I:-qJEh<utsa5WppUKf^}n1h5#Uv@[LP+]l^tE(3CwiVEL",
    "CzH12v5mOliPs)uX}P]xlB6D{hHv}Tlh@0W%5qz3g#XB&d!xt+E6A5&U/VAy4l5mZ-QXLVA$v]*lgTLax@gxY+fHg9l87u=jCNJ!=Or>ou*i[^mGXbA0-+u.",
    "Szv9^a=UR+S>IkzR$9o<-j+{+xIGxo[D@6euOk7?zj!3KG}7%KtUs%dj*AZ%ZX@itB$25*Sf7<UT[0F8d?vL:o5Alz:&=zNhKy/A[kGusB}dpWTfy{S]RHzU",
    "{r&<Sx=u.+4u>m1D-<t4cp{#nyDZXR./9uh1nWjGfw*&.ro?y$GqrnKn+m)k@UX$KQj7V^R4q&1:h#@sFv+1Yi).5r?)M-Yf(B0jm[8{a}8%qa4Fo?/gJFzh",
    "{HPVYrWVYp+>8eQ2J2$/9QHXdr?C8*z&5.3m1$psyrG0qu$&rUG>I9-ryZDEtd0GU}HHctc:^1JqU<0^SvckbIFw?oDZt8k+9nM9=<r#H7O)PKFq#dz3Uaw8",
    "=R1^]dwb-vxZbAbKWxWc6vAp!cZMoMgRNz91Ke:k+XQ2%tD*n%j7wFcE+]9CXm^lC?@C/v6w2$RoxRn#DjWp7ENvn<A?qgICilo>.ff&=@Po(zd4wt$X>fxb",
    "7)L9^NjLIE{@&2JwC2B#c*fzy?zF9#}o1MqcuDyDMXb-VA(Kws>3OHJ9spvvUMg(}!c8viZKZO(17KslF6.+jk@8wCs)Ct/m:@u7>M(45MgP$d.^V(TJ5Idf",
    "bRoh-1VtI-j0AKC/@bwqlP!4]L[*d3reTAW{!GQcY[]-:w</9zbF@BiHNvqH4Qb+>Qx9sNi%e<lxGBVpWs+*F2]MKeipEYiO8uzU:by!D-KyXeMH<}MkK1ZE",
    "G9nN1DXVm2-T%mt2kOCx=7kW*[.r8m82DxH[DwpOMDUeLD6jnmg8u7)w{ranAcb#g3>PH)bK*dpfY7P?PLTl#?OU/M^]b#H{).*x}XI(f1nz3+Kg{vH9I)/!",
    "sgKfdJn%B<8D}h6}yJT}pa2QrjK&ap]MI(PP>.}=tEVHDvL^:-W3[Kzf0L6C<@7C/XMZE[4zh(/]7X#L=X8bCB*vQl5Fo$hW@Ac8&)QncJNw0.Fo=g!A^vcu",
    "bM9w=FCQ4%c+iUs.e@YB^S!?QrA2.voDhF^hl)F:w)1qxT5T.x+2we[S&$O&)nN$EotxI)Cs03J)}DQC&GVXZx}.aQ]GEc=3Y[C8Z>ypg22L$ip7pprR35f4",
    "-PNe*[:7u5b%[jFE}#:9l%4-f>}0Kp).jq}}q2K+k1F*{VF7%)>PBkhXGGZl?Zg1-A-^KrEPL&-Nrij>sl@:z9Yl.J&8<ZqiP#gvM7K[^?BG(VsEz^[Tp.W@",
    "eWhI/dW!3g5Z^7i{m)aWf.ZXk@ls(SLUBOu@!yr8}N-h2kAeo*?N(LT<P}iyEN*)cV3JsG0@Zh&^Qocj.Hgc<Kie)II8$bMd4Z3nKjKgOTfR0%-%<}L<Q5-p",
    "R.TEESvMK&?[#z:9l^x*&BT@YAO%AUTCcsLQzZf1n%j%UlxylQD+/y*se!7k>56mWB<=CoP:wD[G3]E!+A5O@530EXq*(Q2(A&#Plhs=sJuu6aEl0r*+nM/}",
    "osM?h?D:p>ZsuNM[B)]IrF1U:V9n#a!p/j]DBGe+Z>/n1JDx$rYj&?p^G2JhOS+dXotagKSWcO3l1%4dR6puC2Yuq8X*0>&S/BT%6{qK5F-]{juHOT3Ut0vh",
    "Z^j:<5pv)T]eAWk)m$-%]vNtGm+[AqsYiPey4K0sT1Va60Q@hN@ud81@n+Ih?0:$]:nEW6Yl#r9v^7yXOse1dQ/U]+=..kBZ}Aj-nm%JK8dk/H}77:*S&{CC",
    "h#3Ds>aeV-rTHZ[Li(@3%j{oY)Uc$g:KNny@6V+giAqmUK]@bFn6cdD7ipDKbf+k3=^*24TWz[?MfnqA]A8z(jmm{#(&OL}8gE+{P(Mp(FT$aO+BwVo)fyz[",
    "k(1@]@zIn0b[QW^&J}WE2V2%%tVdAmDFtjT))c]0EC-=WUi02bY{zw^B5>K}[nJTja[TZ@gpXaz<urK/c*rEq4x)E>6qn1..4irhxn/3GG%B=zbLzu(&v1n!",
    "t&mRsu)t:&[$iGPwP<UF*er9?eeZBRetG/c5fw4inFdkrYf8%:p)T[T6TWfL(MMbp893wXiy5kX6935au6!/s0[IurZOdk[B}-!To#IO/L0UV0Q:#O4hkKsh",
    "JcP7]eD2}BT%Xseat<lR9b$QRy@<Nb(K2VGz?mLCrDo2!h5uBBK)*OFanASU5!Fi6.sxVUe.NrPQmr/XV7dYFVrgVy&{z@n^7KqiyHQe$xE-6eKBrurSrsqk",
    "%7?ZVE^7TCN33k}ihNF:xr#9c/!Y(QfGpr1j+K=Haa?.Jg2^*!<+b?wmvP}PkHp53&bx3RiZj7$XgG5BC^2!m5Dggo=J7PGlJ$GTo5yfco$0@DSvy?S6VFc0",
    "8ah!bo1@h>=66B(Fj3Z9V21f22uY+FWN.QP<f(pC@h=pG6N+N5i0->2Gt!4&m5^D%xzj&M?:v&]&p*$s>DJMiER&xLeuSu91N&ldqI<nKp}&^{q+%/5{4w(:",
    "!zrt])w5ZCO&%-jt>qWw}j3OVZr3yCrBF7^2CqN)@Hh1)&6bnP?2tjCJqBO[w<^rC?y>4&}Z(xwD2:71}vjo8r]hPYXR5zZkwmwI:eb9(ikikxu8q!xXA2l(",
    "<Kc{dr}3{Vy+B-cl-zW=R0B%gK/.]<VpwEC84{8&xm&wuQsM9O!IV-sNf:N5QWwQRcYN5Jn4tRX]=k9C.5Ym</?S]ZCsyAsp31sw3BQU[JMf0Fg2}$=BrrTD",
    "zu3eyQ%^/{9/H{}I#wphDx6eaLYAtR<5QIP:r2jfBFXLl=ixOt0nnY[e&-Lv/:pxe0[}ENunNEBpcKy@PxiU^i}DCd-&Z.bxO3hh%7G}^{2enMd}ivR}pxh:",
    "xo1tFZ4m-&TFjk>}O})pa+<{qaB*w3xidg/6)kSmq*E?ByQ&.YpIk+{byU<L{8Z%{6xpv>@v^P%173Y6tyh0KPIbgzsde>2e6n{J1nckvehgUB*%(OUkKF%G",
    "UCJ}V[5+hj*OIo2+lB}#2Vp[vN&uX8)2EIACUcg#S8./:lNSA)*M6D#q7/WNOx]ADPv]{*PJoA?PgS&WDN:BcyMTTz@jUXnv>qwytaVHg=huFF06MxE+u[o^",
    "3h1.+Qwy*ERqtk<ITS+e=M9H4CB-}jU:$.#oNyp}w-CyJo@1Lypv:V<I8Amfu!eul/Bobt<M{gq[9F5S!{fQRE]:X{Qq+ujG5]a=!93k9azpU99$W[]F1KV4",
    "2}U-M?P}4&Y.APA3fB/[mD7^Q5zWMHBR29D6ZPDOKOZSjLFL{[(M-Mo0n1*BTIF>(bp?.24v7F[bc!}#0@f}R5n4:rg!Nxv@}Y-Q@X1Md9rn(gB!fW#39rIi",
    "C*Yk8s=M/HT7?.+j^PYyr#V)uk7J4<%jxY^AXX9XiQngDPLmMo!i+%2Yx>E[HTPDP?Y{9yBdqyWnNXhsz8bjROMigic0Apf&Q[2QAFy6@?-Ep4gV5g5+0K&W",
    ")<RHjF8WJ?d-Dj5ornqM3EF6}T=p*uUuQ=8]YjeVC%:jFChNW1QZ30HdixX3MzDi%yUf{=fmc#O22%Ny{mF9oiCS@v+2@A8TfjBapfwaFadUi8ll?})yxw84",
    "FSzTXm.SlejJgHKSV<7#e/{m1DxbM]vkYi7MG>qVqSXo8Y<[gc6z5eejq94NB&Vo8^/2[K{j]>^Q^Q[n3!9R}ZQYJfO=j+m<po!FYG@fd}mrNrVupE-=Y$E8",
    "Ud<-RU>#+]/hgteIg-PRRNUyeAbHRV12.p?rb1+&D^&vdE.]9JC3suFH!NIHpv*ECXp44*[$fVSL]%kB4bdz-q}o4yEyZQZ!iLIXopOZbD:jX!h-OBMcrCm?",
    "/jpU@>-txdMU.*T&cO*dpbXJ^DblJ{Z-)!z2iwdfoHaT@vy3g2a.15V9c>o?.fT)UrdXHd860?K1xH/?hxz#K}^.E2Og01KkS5DF7}ZUoUNoGn-]z0Xe5ZJ?",
    "@0]v#+R3cgVws]K=}:JJH1+F:)?0-x[VD1{96@X%8{:qMm:&uYGIg?3ALdEPZ[lJB}<V@8ZQf^2!sF+Bau>:kjbd!1MaDPdy{:*%HMft{cZqj/o5CD9A7-Q>",
    "bXEo<9]b>uLT8q!-F.kbJIdjr-sSQtiPc:>PW)[LUz$%[J+pfdVv]&T!.0?cH)wt%-YNt(kEkbYQ0Y^QZz/kW6H4BSNfV/5{kjn1yYxhCGWH%D)l=Ww:k[OH",
    "YiCo1G/Ba.(.:uhD?Xt.G9habvJw0V)3m>v-RXI1WrX(nq?9!lTS<{!5^)IVJ.3!&2ZWZLkim-CoY-ZaN(H[/05Ngq!]vZV=nz)L=:sb7U42{.GlXAB/yuOm",
    "}AcBee<7MuhlA=#X@FC<e]AQ<Y?(4-B^o7T&O<5jxO+8otKMJ2Q/gLjHcq&NX!rkQ5C2uN9ZyhfK**sT=1+nkXgYq#@?%e4M4pI^B.^jMO*P0#CVxxO.GFbo",
    "Hrg>dd><r#45x)Mco>3-)OC0cw?]=XqD}lNJYG.6G^KM^nC9gb}yPh6f<)XuR5}Lkmki-/&XfX):ra0b6P^6moB=4):/yh%*}.mpBwVRl+<[I-*BZ^-?f<vq",
    "/Z4m1y9^kKvn+aN.i-^b<ZrHvmJSKk4+/}:6HkZ}-?2WdsXiWCrZgj4lHHdn&hv(xb%c6BFE-uhY6y(CnX/@kZddO]kr.iudu}$]9(CW^e@$t6pXu(?G0]+&",
    "-QW)RVUyVy9olVvkM92}lRQ{K9&=gi2jVPpS)kqXWYvyvnuLrgmT66w^bw-1kbZb9S{xz?:FsN$T*MHFCxui3.C%&+-/7-K1V[+Wh=XQ-A1^!pCp3s%hIa1w",
    "nguPpSCE^^X!]:xGDo4Gn/d3iAEOk(ATmc3Ff@R@v2}!jZrxKd+O(WsJ]59lNc5DV7aYYU@N/5Er58!B?^Kw[=HYZ-91l[iedMRg?^!n^CYPlds7fU]xf[#}",
    "175T/!2=K#cR]:j8nfYUhFT93U)nY4XUs<#kq1l6@yQ7F)cbK=}&x5+wSw*!1:8faLEmcQjTDg+{.u>AXs}:S<0ka[S+m(xj^Deu.-}8(YmqRmEH5)@8=w3c",
    "}uozH3IH=&>rTx{lZly$O53X]p%}C{=wTgy5Tp}H(^ctqrzYeSLNZl68pu*$*wNQPqWw>nJQZXEB2UVJE{ApqZ6o58lM6:(XaHgVQ([ld%5:YH5b-IZE.<vy",
    "b$p<0jGKJy8P02jp4-5d3h}dDO>@V$<[(pG6i{nsL9VXSuIQ8<PL:h)uV*^g-Y&r}>j]7jFRZk*(hP/hjl9a^NY&^*=DLz%>nU=gc%qcI8ak-wp+>O6Or*xg",
    "iP?UNk)di2KsQUYc]{Dg1^Vw2N}DS<D+e[g?@<4i@d9RRNs1*Osd.KKYsMchS(Hs#jLz/!7JT>X^S>0A{O/Py2i{vlS*X/LVOh+V^isJnEVitZs$kqUP.x+S",
    ">16@U>nYd/Zkq*{-s&@{!Kj*JqGIK[ammQbR1&<.*[5[Au%:sjQ){SQO.^Dp^WM314YO:I&Jxe/]LO2[}C<7[!b=Pfw]YSu(qR-hS)8x!U$TOhCGMY!>mEc^",
    "85D4M)#dI(CAh%2pve)Dl^wp>c^z6?NoAWvsvM[(k@uKF+9?8yfNE0S)a->ASRU[/L$G@!OMXl]eNQ*8*ard3AdSR@Ct2saziBoZ:?Wd+OdtGU^?$.mBWZnd",
    "^St(rZyH+M}gH?cO[Da*X/(cCZGA[eSoHP&}*Yh*!O5]9ZF[p/<jwuj>Q6loIDdqu6d8h8XUNUiCo2nC:V^uqECkSivhV&wchYZ{Rs?Bb**$LMcCcBzNI<?]",
    "235W#fduuQPX:=gH&<qyvFnK(-}uE3gYeSYNNLB%iW*t*g0A!OCLp}=.8Ea@l45X*D#T8%.e@<9xxf:U-tD[q!2[/$&Q]{V%4VyL4f6fh($59K>m6w?CO!k#",
    "hf4#d/{&x.U<aZQqKhqD>6zvqW-iSODNBa[NF=hSB&tHoLUq5ez&-gr+HC!-uPWwj{68m.ptwe(Ei*<J&U9V.((Ye?WN.Fjqr<.w1:<ONeMHpS?./PHo8LUH",
    "&D>cuGz$uPPZVWsYUz!&pu>Yv>t3ne8yxJ?fdb<Y17ln3^OY*@]1%ODKO+Rp6B?BWR*)XDYX6Na:TRvBgb>>$L=d6JVaHMWKS#:s)N<yL>6San]9:%>?iKE(",
    "!Tb[*uXQD<xkDE}qNR>A12Z]M3&n(&y#E5z0#/^)6TQkm:j+os&Q!3rj@X)V/!}7=J#&64!wLN-N*}ko9#i[b>&>{/}+]*tzybENLx8XyLqNeuv6e%>J31}d",
    "Y2?QRwu<H1QMZ([R*SvFi]mP*TzvcK<gQ6hBXGI<LsL0HUjW+w:oPlHwGdJ^KadLieJ57.Mgp*P&33vza^=IWE6$3&wP^?HMqN?+N{B{ewx[G%HEB5o=Y8ul",
    "JRA)eZ79uU/S72p>.gSAr*PJGBwjya8ne[MsP5r4Dy{VgM30eNbXIZI96M4%XBse}Q#4(2xJ5?-1Y+mWa2UF?Fl:b8W]hZ(4Tq+?aI/:y=B=xti+<vZN]./0",
    "O{Ar<K00vyLBT[2LGX>2f<j1qI?}$^+PSHd@)1[}VDT&f03$j9jU#Ea2e<aVDEx3yBh*C({meBh1=O]l2{iCDIC+hLcVulyor(c=QIbx=lhNGjXz[4um4m)1",
    "tdp4P0SNDNGtT<+@<kma<of=M11*o7quCTPMmO(L^IrbXd)g:{NJI]oOXI0S={BBHPcaCYW>IS@3Bt.V=#{!&l&*&bM6Pt6guEz{zWanWC0v#8<da/9/^CL6",
    "euWkfk{VG#YQAQ#ga9iAkqf8(0!8(8=4+fRCwPJK(<&}RM-UvxTMhm}@zf>&R%6XwZ(-Q4Azu6#eeY:W8j@WL)[Z&wPvmar->Pv--g>}GDTQZiM(mwG(4J^&",
    "eOm%#<I8Ge=pe^:-p.wNc^cqqeabXRc#nR.WuFKwT4-zbutKiEFqHCY]pvRRwo]#irHTtaWLDt}CU%VQ%dW+hMCIY(5}5%*}0*/J@XuW73^XpVEy4V<Dm2&X",
    "BGM87/}h]dkMwQ[Fv&8P}Pp<wpK:LH>=KBu6I)bHJ@%CHOEzw1E3c<t4bZe(V{WZLdbJ{$S(F5o!y+D^V.X4>AHg^}][JXlbx>y4}w![.d.$MwASNlBxsa@Q",
    "w>DcOe#Zv{Dj9es^!]3oy1rZ?i&j=SshVWt1ZH:Vjf)KuTx^k:js#aFf&m1+P)N7e{H(i>535lflc?WZ{Z*DSOUZ&RL/+:XE:[QzDW7Jehw.oA}pJS1QZC<l",
    "5hK%7{n<23{[Y!^Y{5Hou]]0gq6DIgz!sMS}.W#*1okuOu+<Z%Gei4sG3zBb!@zx2grZ32N!oY-FdBZv8Q%>?>iLTPH@Fv{Yy1!+fJ9l>7qG){z6i&bx1wHN",
    "xKU%Pzy%[H=8KeA*f00$*yMedoCIZ:V?8]kNTk8Z{w<9Q+}9}ROpHN:DJ-1g9qfaOg(OyW8a<ekOtek28/f4PCj%$Yz%mZmA9]vn1!D[U@:YKM=*%u*vx$W3",
    "mBcX^>rgD{kHU-!+pwBguG}nN=cRkjS/xhiG<E&OEMQ)t<sr8f+Q$)AQGO]jL+5%43D!asCKTM#v-gHt/!-4Qai@HFZbp?qRQU@]7EbobuFhzNEV=mkxk6IN",
    "V?v3piMc=OfsebkhY!z+W^$oqoz$I(bb=sB7e%?ehKh=b!jP:gNK3GV<X[.KgGUrsIAk^OAt-BN)ca}z1g7M7)cj[2L1qv!)6[WmFKcalHRNb.izjD/(Fb/@",
    "*/!/Gt5AKT.{N[&x]^v&!sTPZ[tsYoyknhOA$Y%r*/l5Im.k)f>fkXBr&MxylH07s!JlBFOs%*zCCS/!&YHk)2xQZdYlLK]pJ#/=6e]B6M]hPH}GAL!3ZQEq",
    "*K=+@Q(Rsljd9qTqF7CJmA=pbKMFw<)^36k/i:ETPXAsXOMBudN)8C4E[H)ao4=UJ[szgio:]%Kx:9o}O<Q}dCJC#FgQ9D%>$b$!cYQr.zC}.SF.M.9[e:6I",
    "SGMQ&O6YaieZ+vPY/{2&MCep$3lp}EmOv}ZR{J)tRrltIZ7+ZE?S+^J8@9><e{}6jUU(?z3}^N}&OgOI.)q2A0V?P&)1+5k/.zMGXogNi0eixtjSN34(<yQh",
    ">-sJ*JMZ/hLES&G&hb]=V?MFJlMENC[(4X2.gRJn:[(cK=Wu>4-YmVGhj4#abHowu[1QuN.t-Oo4zG.!P:=?#cQl6FAgxLGl&aWJ}<PCMpe^TM6{#E2jXbd4",
    "AwG-k^Z3CEDa)JX{NF0ktLGxENb51WE4&&xcnt9=S>(9Nd6olxX@kd[Ot6<ObV*TJ!Ax:Ej]9Tpdk+Ss6Xs[I&Qd=rD=c7/mIR37):!=e:G?*l^21z>Y]LLa",
    "l#EdsRQ*(v&g2]Rr<#98]CcOZq/S2{brJrc)r?tz(r892?0PICz+K45Nvsjt)<l2}7C.A3Dp)HU@Kqtej{]kh-%XP-3Z>?$tOAR=5WKJLhT>Ft:n{XN9pi86",
    "Jr50wcmmFHa1iNrVw6q>ARR8.3+bfwtO1tFl(5V7u4&E@yM^PI6/z.gY?rLs0YF.s!}m3RQaLp75U6lxCTSAFs.$Hu6Q#(hNCzjCxk]&TUgoz9?=wS(VL:Bd",
    "=[YW5/*IMX)yGEe83Blmms^0pj2R2W4)FyV2C%>rQ$uQ156rrUXd5l&EMwG}(7IWr>@oCf)G/)xHM9[S/*@C=hy!^WIh+#*z(XUgW{3?xk*oGfdGBm+4xMQ!",
    "{NdOqms8c6G/p*+ew#Xb3db>m/Y<M6py+2+8g58eAdaMB0]8zaRM1Ww0/ZI71$.IgkcCF@xfR/5iNyx$4ovZQ7t$=.Rh%z!w.fg2N2jTH/wuLE}.W.B1XHe[",
    "AV:++}fK)J^*dxtV4cyyJ)iQCVfZUk=3nNd2WVMW)+@v=[-*^SyTGy4aaoDywve+@42s&pur=au8OR&>}Jk>TJ)CUI7Lw{lpk7x6^{Z-IzeL4YAZ^=RoG5!<",
    "U>Pzs*?7.UZ>nqv-aCZ=1[)iK+PWOW(hen]>qCJfiy-T0Xt0zyck[MN)%QcM@dM<XYhT=f=3KYI:&Nxor^}feDLP5@CqkvBCR7U+RH]>abtLCUVN%appV)tl",
    "GIx/}s8BfKq^&Cuu6sXf6eK5L8]ZK1>v4:!sj1aFL:a%pQg%G(T3xu&>WY(crB2F3z)V?Sx4(587GkI4XH#GkktJtGo?JMrs<ui(MFXx7Ev:YSpK*I8Z^y2v",
    "7:eG.txf)JQh[GQsSM9!}fgkq9mmdLSP>EeAf{(XFNsVO}FoM8)dMiQj9/=-<BlBt-vF^wKlUMA9cWv@lb8CP!ze.E0^)2[u=(}]GQZ&InWTTp{Nc$WW^!4Y",
    "^o&DE1^Xd[8Mo<&e=7vcnm%uZ5!(TK&gWHFB#-r]R3u4n}I(Y!>^ZbZ^9?KY1DxheVgzT9^X@oURmZ26seac(cEz4[{RrmsBy9N:&+<ZTO^VaisenNviE59q",
    "IjPFyIZ9vPLL=:pQZDG16P)9chjwhrh0YL*1S1BruY]FBp1fkoGO(xN4qk[5&Sw=Of1}xFW2&l-9pCxV!leJ2SA6>3w9d2vPmH]fy3F:p!{t:.J/Yoy0E?Le",
    "yYO523U8y]u?1q6I-Sp:wa[N}ynZnDilhlQwllgpF$1b<ukFvb]a6!u7fXyiKyo3DC@]xfOLSrLreX{!S%koH?AZrAL>(vTA*MmURgD7BMPAlk}bU6)I!vTo",
    "zzX8)(.[:$ozB*g[*/$-ixl4iSLttP)6r5uH2{7([p:&pvuG%MR0nw<OYjy57juZ?NKvZ5h#E.hmRi+fLt>*u(7ER{heq^f3hsblPKW#OzuECui]4&R@b+>c",
    "C.YcYHnCDzV9Y%-C[H1npN#Q3*Vj@M2?*KJaY^ss73SZWgWx@%5=J{>{Nim^rHz3jDwG4I60D<Ea7/nLFYOUDD(Bs*Q>ms!izUaWIf-MMoY@XchxLp3WGvR.",
    "3BNR-8TYfHLRz-<lsiDuW<U*]Z<TD@iuNvGC%G6Xr-07^bZxk5[*y?NVP4>3?NyT>s4#DD1^Rp*MBpc#&Qn.Gs*m<F>.2uYkN#ELY#xG]ehSi{ljFa4pc++C",
    "7Z49u=(ALwu}@WIV4u>v41}jO>zO([MAmD1!LIW)x?WTr6eSB{POjiOsC&z}D%f57^Xtz]=L#mv]j3NoyU!0ADxdt>?@5x@]}cm)hrB@+%krJ:l@j=ErW!B1",
    "{<?V2>tWxFB7:dJqlW<&cwA5frub?-bMw5D+k=tz1YSYn:hNzAj*n8h2xio7MSFhz2:jZx}r*(0-viMhm-]87<j6$VD{<w+)C?+781-pRoB!5BjKzWd9/:N>",
    ":6Awkiyg-I>M2@7jg*mt+apf.ZRt92IpG{uf#?wjbP&Y?CaXmIjx%GgPg+KfHIC/$0)<-uO{KFa3i1#/<8$EWE)fCGHu?UKk8TBM*o)clZ}}Yr&d?3qR$s}*",
    "FOc<klgBU3XdGEKn)&w4B4{KwZTlZQci}xOv^fFK41DJ?{+CvCIsSk-@KAXzV.%{n)p%4iSD!?3Ikb1:tnt4)CN<8-Tygkv6ziLAE!yBTaS]{e0<%tBR-sJo",
    "Jjg[kFm@kgS4p%U@CQ:R6P5D++oBRTV9YLtZPfx>xiQq2gMfGa-u.5Pr7BGYtUw/Hh{yVPgs${Ykg=&z?duvqd5A{RO/e8mAA:DW^la2]&mmG#Z+)GLO5&Pm",
    "2KodeifyU)pNH-p&0[2Xn+LHl:i+}bAQ3s+^2h{=^:x34pz@FuHO{h{2JJ..C+t}RRxE.F@B<+%Lm[cYD<ku/Bh*x9hl$QI0?xcwwFGBE?{A*HvhWFMh{Hg!",
    "!m>@lS?m]*aji7U/fP}u4zO5spJ)09Hi!ozh!{MmiItixk%c3lV4:l>22I/S!.tAO!nk8)y7tOi4Y^mWseayGPzM.O>$cNOfz6ML+.wG5H.M8NQ&X/U&?#i}",
    "-pg2@1Nq$eL?<3D%i.0Xd$4%2YdRMDQfKD&xm^iYV3E.=wE=.7ea)]Yk(TnF*RQ1Z}(d#I.]S3IV<u1]Ar]Uu(}?M]Vr!={(6zj1ZN9Wj0[lx/zb#>0UtbvB",
    "nW(}-(IJn6cks@.!nOW!c@x&O*(<WaA:y9DM@yikve7T?}5X[]0LRHvS-M&)Je$)%=X*RTZ[%?OTdc]nimnDskvPp^AwpFmq+A}0PzszZai!/q^kmaW2g9&.",
    "Q%w!&(NL9u)Q%6!m(w[(}y)eMsSF?bdQQ3bE<tLkaiNyTb}p9Qj-*asj[>SU/jij*-Q8&rzbo)eTD/ZogCHIh[]tH)O(w[$zMk=X.Gft8qXQH-.%K{o*%+qc",
    ">jzG=m!uSh/gN6RAtZ-U0ix/+]XSvZCBNBVZYn/]-F^2MXw{hA<9S=VU@N(f8*w&aVXk---q!5N5x-tDJ@ko-k3PDy2w?bWg[ikQ:WM/gddqnxJ$417XW&aw",
    "C{oIX4y+XcHrfX<LF1o#4Gt/Hkm(AfF?RMt>X>*phJ#yMat#XG:WUiSu9ev-Hwf1iLo^^iKyf(c2hc0[=&hg&}*T3xnhQC}*v^Ao@r8$E9<mz$H4p8Op9TXV",
    "ZUR-@1uF!l@Z>wxXB5F+Y+xn)c9PkSj8XZ(hToiBd88M^kCt)r6vJsZoZjoX1Ck>Ianr*mS{EGXf]Qmw=%i3jN}cL!xtsB-wB1krQBg[$6v@DlTfp2M+*jqo",
    "K9w9d]!VkpfGnaxV{$7S<Iz.VrP#V[x(r8]b)9FJFa&/yJ^m!AsnBluOu^YLL-sCB7a}k:RkP6aue/I1K[.pCrLuKTjTo<vlmDS1-!0BEekM/dBx]Kfzo!nE",
    "q:Lhx:A3HJWsG%SBeuZ<yF(GbsDo]}fN<N.ff7:mQ(:6PY@^3G/y0H$c=qO++JV<Ipm?-2O^11kw6$(GKEh8:l?*olVW@9@k*srl(E8h5Cms5}nd@mEX1s1F",
    "iVx-Ddg-5a=WMn&M}wWS(<(HUpP)RAZ9D>t)&LdWaEx5<h=?6oftsb:g8fYx6Zf&M{b:jp*Uypq082#7)5mYMvtOux[S&6*>Orb<ow[9twdK{Xpakzb]Ad8j",
    "5M&G%jy{uswfDiPbG#u0[cs:bjR7ezjFKZVeXtWpEc.K2HDwp[DGKMde-$[{3u!p!+]9i{p@OGm?&a#@&tLtmmT6rpCMd$HCUy3Q@A1KrX-6Ehf4-[JpzXsM",
    "+<07iC:nYvLB<B/*6XyWnM%Fd@qZ]v2]fh-Bx3EAR[OKVCyQDU&t%(K4M]eF?0(>=&rYqCc?#:=CX5JBng(48e+)}F/@-6s1Ap&k!e!$81#8}?Es*]b[(ScB",
    "ARcIZ80EN1+6hsv9-8.s{Ugp29fwGVJ-v-juSC{:S{mSG8-0o4P&Y0>l6@l0(ho65lgYw/i.0-}otFpUQ/r])zOA%y)hRGGj*pI/YXw%Vu<W<-h1}pP7eD{t",
    "{Yt}2Wu{?&-J$j5Grli?z&[BSjm{!4SI!MAxLQb6J$oxa?K^$$C11QqRv}]y[K+b5Hl2)i{(bg@)Uw9^)DNC=kBiE>ufR:LqT-kL*x^S3.7J@b{7Z$inO.JD",
    "0s>3X*+edGzTzu4V1RPBV(s%n7NF62]>VK0WKM]{keGBi>:xssS3IdAQ!oOVE46vJCOvl%6&W?^M8Rv9S!S!q6?)r^me{Ox2Lhg3*4x[zlUY79-grC}@b%pC",
    ">iLi[r>65i{K)AKR}6IG:j4GsppE>6+})<:Ah?ScfM&-Ajv!#d3SG=>KAX6aKd%4g+7)9?afl%uU%r-a3lIx}Tlw!lRD#XesI@vY4M0l*pG&?Fh{<o@a:kAq",
    "jp&{l7d.eHmm$@nXme?:hiNN5Hsg(sQnv5gTE%?hjn-!ax[.<8^g$i7]DQ05O1r8A<6TJ]T1])J[KY.$rm]>WE>OE+^M%j@Ux$/@^J>$NP[aiw}TmfNyDX!N",
    "xtrT#a2()^q4]:{:2*SrBMs1z1p%C@I!AFjVZ4%B*{fInY^wp95n{avY^A=//)KKuY6K0?]<)Q^+X5#%{B}j]L!]U%z&SVnnu:/{z%Zd[H={Ikz.*txde]!V",
    "1Wm(Zh)B.(p6l@+(t/QkRV@Q/.G7hSXs(nt1(j.lv)9n0L>.5Jpst{x96P}GjgWYpAW{0:8DxJi(Il51JMx29MKVVQpM7^m6EhpwPc>Pb%a^=}gkqzf2#mMV",
    "v%?%b>q0+D3{C&jR91ZUR[48.4dAs17}XwSN:o^V}A25k(!NPbL@4.j}M%Dx*u{Pa}xW&cDot1QR*c(0uo9]Zk!dTnIK1I):{z{cL$6dRO5}@Gq0!ww4^1Yq",
    "hSi37V<{{qXxQZ?H@NN{Zqi/.g3i=]@SgT[1p.&7I^O8Z[Ha9VDB%2[-D{JCDQ:>rm!]e7NEIewOvW0D[pvp#T]rdhQQ(oc]hO+4?RZJ&Me!1AJk2iB^0d%j",
    ">=Q4@]-HGh]#>HN9+dyi5%0MR%k^ORBil]XB$!6AVTpAejw/:$ZL-1cTywHX&<DyAuB}qx1?27UT52ejgoLgdx{Gj7*c2k1)aENlYw8IPJkj/TwWe<>Uc>/F",
    "}$-I{PV(&f/+9TreUPE@1l?Qs9Bb^ehh9ZqeAl>OdYtHT+o)1Lcbt&4W1q!j3%eVl!slD46J(N&XVLYNc#lQ>Xa<>KlhI1TLw(:V9Y2!=OGv0cF^j15wiY4v",
    "YC}je6IrA-O-QTVnoft%R>U&n4eH+sPnzEHG+%LN)G8T>F:QWLOh*=0BPxcaJ7?*ynq}BI].riXmj+4*elGxXvp.imml&I>GAr4hT-b<BBD{ls3=t=@F%$Om",
    "VNY1]eiKo1K]Q0s0?O$>TQc(^VNuu3R:CFr>>+<ED(s$hlghT%xG1FWLv4ckTlFi+})%HD]H$nZGWz[v)>K<U11kz?op<mNrbW9A43^emq7[Sf?BS3zyuW{q",
    "4TWg}9@7UJBicV}ZN7JLF*WP[)PL7pJ!OTAAX4+X&z554Nd]ZK!qA3XRT4%)e8Ox+lg(gt&=>kI<&4)[L?&d{Zl-rk=mTvA!{mM=r6y3#][8g{oe*#mNHK%{",
    "MLG*Qd/Dp@E?1Pzb<Ao3V/MJ@)?0ahYvf:DRL^)zAEz.u-!@2aE/Qt0HZH}UN!^z7FbpKpHuECjgDNepj.DL[M]]m^Su#ng&Xb4<n>?:fQgA/{7-LLAXXl9%",
    "pbXqKISHZ^F6Vg^tG$A6<4*hP@L}@khS18mn<P0e-37D3NMZK4@+4&Z*2-S1s)!8#BY:&8{)f4/54cV(@QQNL3DG[/D^jf{+)nEA)L{WM=rLKhZ]O0m3r>75",
    "OisAH6f!ZRmpI#k=F-&5v0?4a//DVYCBm0#dV0lT>q[anDJcIS:vUe]dSY=knXX.8>B!3!!zg[)n)!TBzn#N6Vps?Vi){Qe&er:#oZZQ:u[)0NVT^5^XJ+u3",
    "xjergXi64>44*DqOODslMwqg5VqE5o/)5#%8$&L:MZCbI//vFGaXL8wU0@v7XGeI?TS6U^I)j8!Ji{dS+VLC&Pjzy><0zVN!/z]@)8y101.N5$^G*RW+#Lc:",
    "c]Zt%9%S2?G8PZGP4.NN]MR?.t+i?BtRHT)w5mrcvG5xzhf{}&i)}X7lR!&EnJxeM:RPt-Qgy<5}vUc&mjb6NurYNVv:wkPgB<eMsfOVRFy&T^l]9G?Cn2@L",
    "UVVQ%mV9W.?Wj>[(9X+uM$(fpz^%NtvY?4=-qyzjqF:&PC8&[$fie0%+]*OHrHk)NcfgRRtRFk6NCwE@:JltsWttxpu>12j]vA{h&/#65!S]@&mCAq*sl@a[",
    "KC%GuU+#sq:*^>S!}uP0j0(rJas/S)gs&ngcN7]egF+qrgR):mcjmfJb0JR6v0jiK*FH.OTfDN?V/PT.bC6hxXS<CFI}PVU6.CxTu@Gmp/tg{:Idp]nyFh6o",
    "9B@*HgryYwRk)0.w?BphzbvvWTMB[2-=tdH3s%/C^B7+KY>^0dC1=-vxQRjIF-qD47m}deF+RxnR1CiTc(3$G{OD1?56hHj<9ANvT=uM&9RZ8601d([dI-e8",
    "N^e}-{{+Vr*q<>vbmg.gXD}Nzi!uO[VGK=[LgbTY?Pgbko@<{e3D6EjB9<):tONQvOE#!.)CP14SX!BVS@d[1pxvSoW$3HGOnZgg7%W]BB(Lp$F2qOhNTHMx",
    "8]7}N@B^xw3:Y+nH31vTZXb(:1wD4Dk)YD8H1AE.Na:d(dE3xFbgZwIj8R%[wg7qG[V-^ZJTAU8p?lO#Dgxt:i.33ybPPs*7Q<1+NkiDp.L@]^UM493m4i/c",
    "9{.w2*1n<c{XbO#hO031swjV:LB]$-}N?M*}wX7K/t=FXD<)uz3c2El}(p]A]^u]k!KxTLQSNyN2Eyg+jio)l@4d@s:0qqYK!ma9+4Oz97(?WRr.Y{FxB/]n",
    "rH%f!yLs}MUqlL/y.{9fkizMpu1Rux^9<=VH34UGC{DMqQ5CLjzkp-tl?[XmlUAt==UV>bD.C2UISTU/x5Ch@[1FN7+0z}=J/{0tHPw)zNiYzy}ol%iqK*zo",
    "PZx2<Mvkg)RNCzsleOLuk<N)/EcH!OtGi-TqB11y5=I]C1NJ4<STC]Md=>)%mx6T8Sm9nibsZ-eCN.LTORfEx*+TYsT8NYMhGCU9X0?$z917GQ<yBl0OWIzm",
    "YaFL#[IIgeixQJQCJpUZJ^7sr]aaDrF1M*3{sbqb=re@=J2Wp4&xcF==R4MWcX3p#okJr4<(9)/9<>>#>u3#)WV!*bUN=iF2+JiBp1yWdoy5pe0HjgC*TJ4c",
    "]F=/}drFndR:G:Dh]JfltXBZJfM!ug/%]]rBr3wLpijtF/V-d:*.x4YkcjBCN0G@JD83k$p)Ca]@uS>YZLA!?X+!a-<)bi9BHVC^9q62l2[tp/h<^[5PO<3Q",
    "8%Uje>8[H}lhmo&NO6pKHr5*w(oBHP:pY$VPzy!jcR^t5x5*.#FX%u@/dtagu}6E[2q}dxYA-5%J4h$4fO<>UFm=$OO^ct2N!RdZ)<^nMz!QrbLi3lt6o%cn",
    "=VCUV+3i3#W$sjhKoJ0Xlv2]sFqp9}bvv2cPraxFqX[}cZn2N3M+gZ4<bo-I>hmy$eF/V=M0>^KMdoTLIm=x]Qis4U2Z[6g].nmPd$ag5(9MzzSaSWk6Z{pC",
    "ebuZXF9LQMhv=?#Qju15Dow#43n8pfF0L?huHF4xEY5KIBablighe:6yImU#W@!K(jG9CD64Gu5Lid$y3(I^&p5L)qT6yjIe?MnxEnGa&<S=^o>JX8rBp)Mu",
    "2rIm-(md78f6lZ#:]D((MBw}!b]uJC[pYaZa4tdtnlFT+b.CWPY.3UR{oX7Cr?%qSkcmcd:y.u+ey@]JnL%R(h)HoT[o)qD[6JHV9V[m5f}4/bAWa!Ne$KAb",
    "ad&Y^M7]@gJLH(9p*sfnF#<dfrgQK:<FH)H{yK]fWvJT((^$!!+-4&A9EK(T<Dzs$uzJemo8E#iXJf0pU#7Z/7jBc$3SzJ$-73ZQD^ZcyE:qJ:Pm:lZ]v]Kz",
    "wN>5y)0:nVJuMFj1VO.VH9aJIU}MmCPAHPn2.T}WZ#mBMizT6tN<AZi}4wFC}X#(r0U?nf4(FFwuFm}Mq@LI/M=lieLEp*bQobl#V?r:DFd6zHXI+j}JwWmq",
    "V]Xul@!AQB!*nZ@!XEtH0QSUeu/oE)S1T1u54PSR^26<0<U9nFC0RmZKw=0AyvLgA!esYHPk(0#FQmTRi:zcDlcd4H1t5>-I$Pg&6iyv&tm]DTwu@$$hOa]1",
    "onP)v.)n1Kn^NAcK}jVU4yCXe-/T-R*k@Cm&Kuj<oB*!J+A]M{jcdSz>cm!0P$2M:<)-w0gpbl1Ly*lS1T0jmw.#9h+p{Nc[yjif30=OGt-@-gQ9%uhIpXXV",
    "?*Xf%&DGXkO4Fx0*#4[og^1Om%6Jk}9@Z=Fi4=Lo5+F0i1fO6QKp1/0rK-V/R4&p+0{<X5CJ5q(0t9cyV@O3u(^yNRI-G9}[$l^1}N<SM4)@B+sE6XrbL1JS",
    "JCq&t}rnH9fjo2ON(DVbXGhr]ScJLv5GohoppwrPCrix=/^I0*y+4$aL[8ViV>H8+L1d8dVl$KID8k-HCY5BVYn(jH0ttwjz{Q$/BJnTv:Y7Ym&<)uuU>@FF",
    "y2h[oA@5PFS&0RsckQ!-.+@.VQJd2cjbgk!6-GSIRa=B0io-0^ObA9+}b=?Z9Y3(EvDhHQ^fB#E(imbiXw8}1h<huVivpwqrEQT0/U4-$z)jRV{a-+jWfWT.",
    "GwF>].7f#j+^76/:r%)uZLID)5.[pMX!MbCiCpF*{B3{<Tj/&66c28MC}%!deL-pz4M?66:ieT>OGz[SIpjYg5:dY.M![q7c.yxeN=k>+knQjhx?8>XAjy$u",
    "o=%ojKJV2NBq4UnHjBsI^eKM=bf6cPDz5>:jJ2^)1Yy7ENZxC4De3bT]3Xzai4q}7/>vQ)^H15Oe7w>(Ii&&A=s)wcUUgL&Ez8{X{MN$hj.3jb8]Y+xM8jCD",
    "FbrWe6#h{skV+tf:EYaBvWNaqsw]y!IcH[hkHFv6Sk1YQN9jz7UHjM*RGZ%7h$sG37D>%8P-)E6QhK[5MV<YWP3[#b&x+:]SqWWYh76/zyxNWS]2#hHgrWX)",
    "/oh<9H5sv0M=d6MO.kCwR))d{QvS7lFyV9$iQS6Uu6Tw1U?oO}Fm-:^Jq9AY)Jc1[*d<0Pv-^**@aPBj&aVQuY}6xO{Tu1l<o%^G[0nG/f@czTj-%6#6[+Wg",
    "=IZZQ&ja88R9a1wb=>&a<RSjQb04u41:NQdPmcAnhfvZnpDuBelMsJ>z=F{!wnhs6?augPitkseEBBx-AEE?GDt<j}e1k[bSQ@Jm[(k3b=1NS9wM9lOb2x%D",
    "}Ui6dLtt:nw[DIA+uL}@b@XT:L.?Vl{uj3A&<9MtZdF+U7hN&vDv<*Wgamssq14oP]j-eG.((kKNgEUqIq@iR):&gdIVkAu&PlD>pHP*SQ:<x/hTT&-zt>b9",
    "tBS)cOjJ?c)35tE37?71W)fw6Tu5#B*0&*1R0BF.oRc]uhbaA^pcs6:fu?QIgb(7S)Q!S:Kj/Lx&-fxqrCh!x&Fc$&Z7kRI?IK)&Wq1xb9YiayfPBL*mB?IN",
    "zB[Mn!EbH7AJf28xhfS10:ZmBDdYy1e3!fWfjtaoSw#W9heH(LCOfeC{H4qb]{2[*W/!nLba+[T/H!hdc86@!pO>ad{5DF.ypTUvqY=o*56MqK+->2)L>@*2",
    "C+s<02pzDIPi}fi%gDxosTMjX&5wC{0(jnzazuvbOc?mKb$vCP7#Evt9s+xAklxcz19VpaYU63&UeY{u!%bva{#CVkoh1jq/u!6bX<=f0?gfB8nGx0xwdWF6",
    "m4NKAysSV$uerRPjabb>WIA%x4GO43KNDZ8CV(ES::A.-9bIo4-YhSsp1D8pxQdJWX2DYIVWfv[WDobILnB1I^>!)M?OzjGVZO<QqWqqvEFw5Wj[10%?6Z3&",
    ">1Wm9uMJwYF4Q%r1DOWlS<[JCwSeBmz{[>@Q1.5LEGXnr+MhuI-&LPO:ULr-}o.1ESQGf+V:hGzvMlV4pC]T2w][O8mdnSXX[Fq0:-El.?lypB{5ZA#1ur]H",
    "(Cs:G<n4AAYki+M=[ubD8=6:U/NZy@x^Us1S(l6XwUR24sT{hH.K6T/Th.^NkmAri35n%yQ4Jp%[){LR/W?Rnd=%ectwHwOZEVFf{+?hTC[V)9%9)H+RB}-j",
    "UMx*A0OIa%1)Fbr&I6e>7Pr4hVP4zW>Bc=rH<Pp#](Bo3Ysj19hDtGj?:reBl>h${e#xY5MS}toY%4e1qk#7-0J@lL(:#Y]i9OF<^2ZNG:^$IuJ}YI6SY>{R",
    "5+6WZzs<YW<V*/XW.+M}geF[Nty40)Mn>({t5xv=kVm9%KTzN.>oStSWQ9tNf-vd>&aV@i]P#i2u8)coGbr)I1ysX9OvUqxVS.kr]Mb4Fa0RiXuD^uOJ^lDh",
    "/=+JIbGc)JsI7gE51CP.}-VBW</d4kN@VSNhnlJiHIV[<q}{>bTtoid>F)U5.yLar&ty[eA*)Q9VS]$GMBp*=[>gVP^0VN%u@(S*JqMcHqZ}.{}BT}0y^9Bs",
    ")-#+Jd=].[[Anl-JCqY$WrvOKn>#9fre}tK5GXeNWo^7V.eE@HM0G1JP!}3v>gfix)zQh{(lc)r8ht5pv}e1+*NtxkU=YhB{C}y6E$6rWlkNP*[=L1FEtCLK",
    "=04{e+<Yfc[hD0AdEj[CiQ[fd/d6Yt{=sRj}wsK*ig.vYj(bQmuK[Ba/0FbVNjhE0I5x6JsM1&ez^w5<hM(YZU4=hFb.gwcFLQEUwfe}z-H-4^uUZKZ@tR#s",
    "+NB8qz(-MJn%nq[%5sJPjxGR(N%s{n6p5=<vy#>dy]Q^}ozGX137ikAc!+1}saP]Wy+e9{[wZ8*bUI=edkV)1D?kBEC&{0RK#wHp<DkWSY7]a{.})6qsZYu^",
    "InsmQFJAlxmi&Ah3Jrjyje^(fi)=Ba^+=HN12Ku{xcymuB]Bvtl6W@p(4AP[+e4w9:h02$9Bwy$]J$lHWisbFoFjPAy{]&3peoWhtDY@odhOn2!wOovvEQLz",
    "^+X&i{YREN:n2mYJe6f!cA*<.1<(X5jv5w#dXrTeaULm=zo4Sn??+j2?skCYEM<F{&57uRqr#Q[W6$wf+FlV]<9uiref?m#9PVU]3!9a}!}7/QOd]9vc)E+J",
    "lkjWgCE%s8E^w3SbC6*YX>P(mB:NbaLWhb.^UjGa*c>AK=#U=D1fR/3:V49aR?.lE(}ai$U=OWq:?bvsVE/]1pbFLDFrtmBxgfOhU8)FTX@Qw4E*4yV2<StC",
    "Q2n4*C)rzidkn!Vge=tl^Tw737OzN]lE*1sgH$kL}y%IAIE/j:kWFYss>5mq.l$?l2MvWHwa*@8Au3LnZ@ecu)SuF%.ET-:f=]hB5h:E5EVbflXS*-<H4#$C",
    ">8XTcPn^OvNF8VmX3A?ByqV8E<q+$/uOPP9^o(9#q8x5<)}qh@Gvr2SumDse+gDa>j7Qr^UE[dtg$*ICMX<6pPk]a5}K4GB?u*A[n&fa?=HnPl+{)G$}ICWf",
    "gfvfS(iY7AGG=$mT)3I*.CV+d)qQ4#}y(&sCfL^qpZ}&rLtpQ:)QQ5uP>t)an7tG$ZdP0kj2ZMNo5ydIqw&noMR5Q[[c%z910b{6=sXRb]m@NcA.4o3>8L=7",
    "aYXD$wO:l)zcA%xl=*qRPiElgo]KiVQm3s(}:mj<S?X>3c?HUbuQ&HRFbG8bZ8hgQcC1uf4.X7$^S]Ua8oBbNeddC/l+uvELTh88]>NZ[s).b^Ru16[^w=hq",
    "pB%JUgHh5[!z<<x(l91XS<iBwN{iQ).-ST)nn^&Nx[@YNj&brli)3(4@xf+-Zz@l$lGTJVvoLf=xGqF09ZvNwr]S}oB36y]C{.]cY]#8&FGj$vd$42jY*O.T",
    "R%cudjsjNhIU#=tcE7G/pp0/=XcT.?6yA(4i0e}(f/OdYvwQOA&NK+he-+4.cjL)l:p4JGDeLgS2KR&%Sak4UkblMsB(yC(0ME2}O7hh2drgcj9n04{D+cRR",
    "qR&y[M(W92QIm89bdN}&&WXn24w([=0(]q0EX#<]@V1{qj<W15JX?kBnxRdA%e&RzC:!T*SQafT0]@#Hc<tw9HixHdt.[.aODCodPd=nq.^a++]-Pff?+dgl",
    "/!JfQoBn=xCy}z4^/&^G]=nsm2l%UETeMIenBbjcLt2jactVdWflwJ#Kn-rUK(Z7KGiw.l2nQoTD5%PJ@gU%]HlQ+$n#66RcD2LQL*N}Zc=RCTdBlsOlEpLD",
    "B]6O9uNd&B.{4*Kry)t/j8d?3F>S1RDUMEiIST4?wsy^7)aR6D*mAmTVoD%C=V*ya{$A.w-m$kaVo8=$C2iTb9cjqcKXv%.7F]rU.bc-/wd55eiNnNcO5XxK",
    "%9/D(ro0?b*tXqJyk9X?L:@yGjI>svkA@-tn7Bl6Pwu+dzQN!RZK4phA{gS<}&S<UX8cd8raCR#(n[::(<Gs.Hum$CR?$22}#m)8vl7Dkl/]9[N(ZA2V3Adu",
    "*%Mw#zmIZeoZ(JVRn+/9xmWhIkNz<wiY(I}Ejt-tEGwL{QBIa8jmySeE32]1x:G$JA!}(Y9#(G(Z]5YuSu4cE(?%kzv:8dWzX]VsiO*m?=(^q-1GjnOCh09J",
    "VVyCiI6(b)HQ!wOFkebBn1-}{=}>>cw:)?&r8PsoiLeTX*S6adWQO(8b>gd@+#c4MgWsyeo@*TR!E5jnSVGTb@ESr<E-hiWr#?R-PkBqXQ{!Y5Skd=S*$hQF",
    "ET.D$XloPnyUx$PUttBoPiA<y:G(.vPVSH[Dk7I0]18Fm?RW$.cwE.F((GgKYPHqot]2tx3@q$n!!?AC7R^9cM61^m<tAAj!+}AGXxhE1!#%X(SNmj.%0T/x",
    "h&Cz@U7-nZ{l>DI:[gHa:q:)T4FmO>iLy.cW1jclBlR^ZH3aIspF@<BRXv&]qJIcSrG3zs9A]O<B5<eoA.L9((sGPA)7n5Ms3AH+qG1-*ZxZTSur)?>zq}2$",
    "o=XEIcKixcd!#y^(T]MG)UJr-RX/dkSJv}i{tCan]CWB9FO5)Zx5IxWD:kjoE=IxV?!=jGOaX}FT>Yqc5Q5V/aV{G9Bc:+J)>BzMxF>h/+q42IPE47mype8J",
    "DpOfXw[@otpO1o7XwApY8Y{fuT1Ob{jLZ)1NDy3e55EoSRseW=E?2lC2!-nk>?8lZ]E2H0jYyc$!o39%Q=*Dg3{yDZpK7sfX#q5BHKp+Ov=lBh+aqz&cg$2U",
    "(:-ycodCg?AD90N@degN<gN?UPhddZr{v@3[71G1a#7W&](k1Fyof+1cWowfEx5t?{0+d5]j(-+ZIVHs]J{z]sN7@fmwS(v+Vs0B/Y^d)<YpE8Vs3N^zF&h$",
    "^kL2[4vg*TlR:V4x^C.JSj<uAW1LP.ibUP>Xemt1r&Mf{OEdCe-vpqWhmUe2mgWa=h/n(?EHKDehKS<BJCO3D[5sS#Rah5r&3V[fw-b}5[Mr)XmO?*lxX-A0",
    ">.+)P)&#!sdQS(H[itP+@Z?oY}>1Q5-W+Tyi<T*6:.1R/+]i)!/PZ1xKdUe&&T*E/f2Zp[NF2v!vSI8B)b#SZz6xJG.n+]iLGk6Qy&%Y:.[:G*f=IQFNwV]y",
    ")j)?KP5xP9[GYz$pjPCvZP+$%^s]=iOOZ6jD^&T[7l2qX.H6K/)>cu5Vl3&Kuo*3{QCX3MaVhx7Jpe]k2C6C2cSq$S&r+7^8aAJt+ur}2R6@*x=lkplbq&75",
    "<}j%@@uXB9O7)Ke{#nNl1<:+Z50LgonXZ#3i.CS}!SV&e@-%-$>dCZ%L<S$2IbFeyAr%Mb!VJKj^P[N<Ns#)sOgPf[}.$=}[FE:B=m*fu[Kb.h3bN/&aTp=W",
    "-qydufG+&DHNFrK<C:H<}A7/tmgB@fTW+)>h!HbO[uJ/+oi&ud=gC[wR-L6f(oiAp8(ads){>eI48p}Ves-wx:McK7:w3TDUJV9+<5+8]//YUyd)lwy-lK<=",
    "rFxp/Weof(=9)U{mY8W7E<P6&roQ?3D}?G0V3/Ue>hxp-m:SgPNC3Zdg}ASw/QVVYkn4!khjdHfre/%r8=71}}o8}rnX^Fet(gUFZMAndG8Z*HD2d0.Y{HeZ",
    "o]Loox^SoaiQNYpCks{!cs3Bat36Ig^]ef<t?V%8=WHjMj<HHe5BP8lO!yKjmZROzmK#=:WdzS/dpPOi7LIDAHO3rKo<VHzagtldXFc*M82FInq^Zx}n3ysS",
    "^{?>/u:d>VSwOqRxy)}623jNojJ)^&u$6]y0J>yXGyb>OxWXkvbop^!==/Jc:$64UeoMUpJu%YtKBt-Pt4vh@nM1i-PyV:V3^QItCeNlg7z)GP}hF/#Z$rSt",
    "Ae8mi:{&bs]=[K<)^mLm*HH*F<VSK)^{c!!:aYH[(h:Gsl!yjHqw->0mWf:$g)Il?Hspb+>nZT1OX(kwLM:7$!3)fsu%X(DB@KFf1$i!W7njEA*%RxXuQmE[",
    ".0xF1y$eLH6e<kH}bvpZD[3PeK^(h9))qw4S:9gU@6cPNVZzFfza7o/L}k@vmC%Bo>Q&J6]3t#!.>.tcdQhU{UEOFwxtz3.-HOX+m5H0D.{$?BL+#X5P55YX",
    "FU9B&pd$g2=}+M{cwq9uDNw-D(JuRgB2lZ@NJnOp7+5$T8f1=p><enKR]TayOm)g]tz1.!=aN/o.Kp*[x>i$39?/bFxLg8nWce2O!%:9(sYl<0)Ua9Z:D]P)",
    "?@^YjlmTNYo%m@QEMAheYU%zW.XC&5WC{(!H0/rsvS{saA89+?W)/t3Z)1Y8ME/L2yDgCQ]b^1-?@QC]Hw<p&XJQ>W{]$]!VpdHHzC^!!k#HYaz89[%(v]AT",
    "!G4cmQA8ysL0r{eC$4L&Q6+02wY*%2nOde5KGha:e#(vl{vHj+S^tVh6e+AKA!0u}t*64Mu]z3C]QIF4&)wwdjtg&6:qAcKq}8-{@55(}k4)H%cnmfMDFeK>",
    "PL}U@9P{s9NM/Xh69=5dL&3LDkCXJ>EMa+[/w&+]T2+Ry{/x]%wS-qJa$?8Xb=Sv+i:UtYcvV].?sFBavTrc7JpZ4c@5pCuGS4Er]#SuFXvp/xEzSr.=R>HE",
    ")!N0$??D5FF[KuPa.@]!f!wTUyc?tk33N=l{G0R&g7JVGeO}zP+/5(znADzkD->Y3cGH24OesFhpGrZeBwTwQo+!{x5*6iOR0tr]&Uf/BdKbX3qlPIM41)7P",
    "(en{CwXZyhIp{1MpvlYL[B-G$y@TNEbI@x+/4(J&uKCHYZM3I-9O-jh1t$vJu:*ap9Pv1V?+tSp0KJo3tD5t^3I}qx(h/a#PxNpL-bhD#qfa=7cd:acyTz6S",
    "6zDL.O!Cmg[6+7@D!u=Ik+=2^3ZX$.8on2UV}Tn$ig%e0n61dT]{$dr318P(>*=9(k9U%(Sra7qI)+%*UzpUZA-F53^*T[a1)C>G<rv=?8.g>K}E}*7&q)%[",
    "^Y6A>t-eqKm:Ilu+O}OY1n)#qv0qg(8]k:8[FlwvB9JCfi!Q.NI.iuDzx[QXBVFK:6{<1lS#s-M<en^ERZYg*L#K3PX5m/3<H4(/<<.&ht(L5ARxoE!)MtmB",
    "4@5w2m&Om)umpdXqCV>HB#?Vq:fX^%--s3Sd4%!jn)nc)JO<2tTNn.==*3PB?ev}S1GD!AX#U4Kc=*^k1{Z!ywXqkB=YTf26)+&58}-?Z(iB!T=D>LiWWmF>",
    "O83h#D+vRrMdJ5^5JxV5jwR^YuHi8l-xzXmh#i&odzJvcM]FC%EvQ5ya4*.$-NjP*1XSn:cV9%5iGa<PZ1Mg?zwNo+bZwq<[IEj)2j[K{!sX$]Eih6/pvx=>",
    "xwy!swqR4%9ia{V3/#$XNvu+#upTnLqI]CV0UFFObG.SMLa1v4Ct6LsC{F>gBcC%&D4RNO)cjKH&hUADYnR#lV:3Gi<H50QlHBko<wZ}{I.W)I2n-6zb?=@g",
    ">rL-)&3^&br9GMM41wakN1xRv9H>WS8VnE{aN:DWXic&z0bAH*n8Z^}.}]g*pISc1J^3i+.0+Ohbee=QN7-8EvQY#vNkGjdO+w3o&WPd?GLruRtC2bF2I77Q",
    "K+X0c>k.1Kn/cSLhFpreXQ@Z#00nGv}:]j?o}k6@/KnAMR4.n()qssJXWTFI=AbpDCNZ3ne>Rt&w{5]@V5c!^V>oW>)DI9DhS5uYER{wk?Dya.0d9#wO&st*",
    "f&2emH*jfI.9J#7Fx!)CWb1%gJrd%68nF:-0JeJ&0sF*E3jYkTF$}FCrrW/lH}yW4)&<r{Am6C8{>PFnNP]NU4:P34A.C8QrUaeOurTk@7P+QBVTxnj.lHK4",
    "):CsKB@5/OJasNo?0.3!C>qt9M0[g#&sxng1d1Zznx8WR^:%(L)BUw?k7/]O*iLky>R]DOI*hLMhQthn+>YnMwU]r-=.3#WAVH{s0DQxCmXDhf&sEYkiYorE",
    "kkPgzc@STO-0q7R88Rpw<<qBYp&xczfxR.msPZ+2Hm8^Sl)6(}tR>f$=[GQh+J0(OP-3e<MDw^q4DRCDX5SBq18kG#Ke3<bPT7}cal6byG]h.g?oUZxrzk5D",
    "9y=LuiW:Ph*8tn6j&&MBo2O#MLT7gl-L(}<S4{T?!oBPd>JWA[K[bGvc{M$#nEE]Ri*Wy9&kQo^?FlIf}sF3U=mG}.O3l2eMxGP!3V{Dd9):&z94D^fR5H5N",
    "?SWU8D8tUf{AptJVQX8uQc<BbpT[B%Z36KK&!BD$rb)l3Zxq/SD5)u@CHQ]pVE}0n>B/PgDu*n=EfHY/o&#4=<O7047<A%^5MhDV}(rJ&L=H.&glAv2/Wal!",
    "PzmVrR@L$HowIHtH%z^H^H8KovCSa06Fvhm@mbF=LugKP}<JL*mHlvJtNl]E7/]apEUcD(NnMKo=>7fpve=QkB6XSp/YIDqP#MxV^NW4nZ[[WNYFNq:LaQ}z",
    ">e!?yl{uYig1z#]^o7I#v%XICA&43:w9coBJpMAOZQ}&Vh@C]Q.s#ErMoo%pCOU=]yIt[N<-5}&]!q3QvG}k-d>ifBhP0?YY)}[.vm%$J1Ko.UR5?*.74#?!",
    "}Od*XxMT2yswgK7PV:tYtPy]z[F]#DRGu!pC!9Wm{WI6jckAFA-134*z}ddx4Emvzf0Gy97OEx#cS47v}+^.wXH!orZ4r2>]dUFpCo*HcMMLERdNp#gcfRP9",
    "!L<RHkizRnUF-nK@WWgDQ=sLSaH#K+wCp@U:LP*#LtcD]Vc)KdAnsA7>!(]NuWy<W9<dq!X%HyqBz*5-<UwG!3#QHTn=rf1t(<#)p2j+I%3ziTqwWf}RT=2K",
    "p4!oAjZOdl6zjqgXVede1d/6++/YrXnlHH*O+q>x6Abs(A($o%/e7^N}7L<#FJV.gOpp8B:2MJJlU:Mazg6h=IK6EOOo1Vx?Vr6d[d.tWhQ=a5K9W]EeEOu}",
    "h(tGy4/h}Y?JZ:@y7heJ4+k}lv{&u/I<VYd(iuTK67Oxy(RBf**Sg7ipBx*nzlOvx!:f&5usQZB=/qY1nwu!V!Pa$h<-0/vkxd5>Q:/h3iuYc)RSLK^BE2$0",
    "]d<we12AEi(H4qULP*:n.47Z[{y/:W{6E2QXo55ledu:/n6OND^4@&4-CmHWl9}SuD(Y{:J-]s$PO*<)yeejROuf?1FXeKd6H8aafsMi]+hA21%c8]>0(JeM",
    "6g<&&SE?IqHUMhRLhQo<@JVt>DpRE?Hljk5C31:oC[7]=z!tuW[l4?:Hq-rT[^z$T6enM=@$#}xPxC.S/M6&XnftbBFaaJT0:K06k3!V%s{u!2r12)0ueNsl",
    "Z(lJ$R=(v2ndK<Cb%Z&QU<l2I6kr&6?n52pxDu@.FmK:qfZE(F=G4I>:8MG&4@&?wRy#M0p(JTg]W9:FM-EY.W3stG(2^<4fwe:-Q[^f<vU9p.7{ji}?Wg=d",
    "-ayUTf+F5H]FrFOL-RzktL:/NTL?]M].30yLnNa<>ONO-[mh8qa:H2:iEy0o[8<zX2>bU98)F&U&9QaBqKc*2&5NV0nLGY-@(<LPk]3k>:kH}ZI[vi<n8E4M",
    "f[9-:YZWxwqL6d)d]n>.FDnoS38Zs&=QU(:F.B}m!48ipZYzN$Xx2Ay^ydw6UkuufM$%:YSph7=ding0eoI(6rweHOXiE#bL.Aw+Ct-p1L3}.r>TROjn2!(c",
    "hot?HD)ve*ZT0O3sSt}lIL>+hi<m4}[Szfh4D9>cFCmeK?{q/MS>{2NRW)ODcwqHO9)]3(/on(b0@]w?bC*LibD&.[ohKV#q{C>W{T)yKc^Sa>Z/ud.cT+=7",
    "nNZzn2b@}}565Y{hbIKm/:S1vcZ-$hsOJs/k[L1L>N.$GtuZxcPNaB8EY]vEE?+@pBaJF&67+xL)17[SQb5+S*Y@q&8k1+%%5A*io=3?xld5}y3v6d)>yuuH",
    "6NL3Jb=v?lEE]8WG5}w4o.@K9EaZpR:O-UasafI/&XPxJmFrJI)NIp<@#Ht2hUyuw)*WBSa??ZpwyR=V{]o<S^}0RD%h+Liyenc$FdnyYB1/RGBj=CzuteOH",
    "{)Sir!rSdDlLICRx!:=mP/KBK%3cj{4]rTTJ>MnC-<+i5j4=yPM7YCFcgqXP+O^}EBZEFNaLEmYsZ0+T>!EH8F.Hn!8{qoc4Y?e33^-*%ge%sf9Z0sGA4]U4",
    "v:&M%LOPCtjTR&NtqeR<wRyvAxzJ?s8i^5]c*4Hqr?1D]T<c=O=xC%xWQ^xR<&hSW&HNd8jJjH$yt%89*w?fa3HraNT0G{CpXQN3z^!a.-$+h#D<%WB+Bz-&",
    "+<2Jluxv)4^QUfnVOAnrlIN.Ya%%ksE%&5xwG#?4T<Y=#pt^B&d.0WGATQFcWhB&6LQE)AlK@s!(uIZ8CX@D7v0!Q}kC29TT]e66yz!o@8jho5rjM<!NR6MB",
    ".PlnlH{Ym)oFcHjK21$Ku<^eH:I%vJJ(J83V=MlR!j4sQ:ou&-<*8CeqQDPVi2BB]j9T1<O#ogL(92E9!ykLL2@^-tNm1dv9&YVa<1O^}@fquEP4G0{+Kv:v",
    "Xsd(1RZ!OHolw(lu5fNkamh+0cYp+8}t@WnR=oGYjF22!y9!w[4@<T2/ps%OZX8tYwiYJMkwVXMr7]GK8Ou.iO=w[Y:/ONQiW.h7B%zggz89R/QH7!^?BI3}",
    "XSz<1nepVjQ#dY3g(fwj>5MW(!%{/e4=o%di5j>kjX$T}nT$S:=hQI^xP(4/}[f3[N>S.mxk[&0*{fu8{dQ:$Q:WsX5#@&JERLl%ZonY)=%q9cEO-UV(8@(J",
    "u5Y7GR}<n^2V6$U)L)CTML8O:<Y?y0O{2.tN>tvO0-K0@@7imEpbOEoGBM)DVm8U1)cLQoX[Sk{1(oY.:@A1}E0){>IikFX{7^6}g#C6+g-M{r6iy)f*)UVy",
    "rMLNd}V6sF5(=BM9=AGI<LN:z+2gc2c9com+/=KOHbK[g*QPSX/{]#<{.mwGsXW!&MpHJ+YVU09?CyAkQN94rdViZx&oIF?+cB<E.4+?[@fj8FEYk0-{-8bX",
    ":QO7KUjdf)^<XMAnv5Y?z35wE7p^1<Z#+#[BTd{+E?U%3IVlEXQ{[JUI3Gj%2oypxHx8KMFc<d<dbT15k+$<33qrtW?q&6<<}Vmk[Pn1/Re0!@Jkh8^V>d4d",
    "98yi/4GjAozpSTiF)oz:Q6VepDN=j/+3R/Ho]WnaC<mTMl8Pv=(%S*8SWeWsE{C=y<U[sZ9nc8xi2GzE0=IgE9/4g=/g)ch46Lc-DGS2le4{5t>VL*rA7-mH",
    "4C&iP!Pe5+iB7CdFIypM.-d-cJumGKni8raqGGsv4I+/A>Y=CHcS9r^bZTg74^W3JK^gj2d!d&uU:RdWiZ#F0M:pO*d80>&A@5Deeyf@/{EA^RM/6qwuShBh",
    "B2wVHA9>GMSczs04]8rKy[JwWjg8>at+bi>3[0KeB:M?h+[Thsz)h2{AS&LBiPr8n!6uA^C>Mf[P:$/U][LG]2Wt-0M8uSbX=.dJh<bZ!Lh7W8=7=]58g7p)",
    "6BD@k1p9J7z0gig7U3D$z1JI=LFkOzdaM7gF1<1eRv>bW]H39[7mv%D<S/huCiI1x663S{IPw7rAPXpO(1Ohxa+v?IWpZI9Z.T8:tlDAaeZ5$CX{x8H.pJ@3",
    "Xvm41FZ8pERlWOxqDb/!jK8CWf(8Utj:em.<pMGoVDm(bD??f.)PethO]ZG?P7Lx7?QXWt*)dFa1qQ2Ax$JR8S6yb6!XZj4Hh/4cC3n)EgF)h#DN=ga+Wo{k",
    "74{u..!aC+^L]UnxQC1AnSwimX*^BKUZt#U]D5GNR.4/8BBs$H8f&tmkjmOC5ZD&frdAL@cqF5[F5ipU2(!8rrC#tBpV.wVYQZbGsmHX}]nnZ(<Ja1UY/W:c",
    "X=@[m>kHTfi>duCL}=A]25$@kOM?G3B3]R+uz[24]<xXy98lN6u+]J5HVI4W!:UuKAJ4dtQC%7!)8!rEB@:9aB9DrMhz:6J@ha6B..kMahgj#GD{:xqbwb!7",
    "sQT}{(j?Wy!4eoh&#a=71q>?j2cb-WX0$[bTX]z5Y)>p:PNpD[=ruH2rZ-N5}L=@5tygyogRE3aAwUOMZ{^6C[RrtCt-j]eJ%*sLY4ka/}Q-0>{[^nSa{fL{",
    "7}-^Q:+ucD6d>^wz#qFOR88.l[Yk8bgJrl[{*2(Ut$aB%3gwHFk4U}&^/$6HDW7#eZ<@itP.fUL<MwC#DTU&m2qSN8a7vd@RpTaWHd1+W9]h0:Dvk1B+h?@@",
    "KJ6j2McB!MrWQSX?65/4@gV/59C}KE7o6JD2Ft$=RoR(ZAdk$LyGHFpE*+Q}%2<3?jyltJ?W$0jjAw@JRN8j:5KOyeoHN}+ya4&#jE$3U^5TNJT}WaOp$8%G",
    "MloEhym[0(<m4J(&AL=5cW@%u[!W?X%mb^j[L@*W*CrHp?wW*BCxXlVp[UrjCm24wWZ:sA6HD+]7ao>E)Q0mmyQ8)!5&uinYl&XfBkDVqUw:ngN<JGa=Z(@:",
    "+>7g)NsT+@4Y!x6mmgVBka]pSgMDPF8gy1L]:[vaQ]o96bpXRVbgMqcjYv89w.P3cb4!vPZ27ZowUHS/AlJrYhQxRD^FbpJf*{X#}znq=IqjAaji)U)T0c)r",
    "E(uYX]11-=uu.u=/F8o&Ded]972Ft9ebK^^p*&<cCpIY/ut5G4MW{a.zT?GpGx!hMpRza)t(8.k3!u-A9omp?JmSDw+4t](d=XTu<bT.T=]SyJX2qaL5bCB#",
    "M[1p>]@v^cCevzTNn)J5?dg9!Is):^O*^gJf%U1*ozT&s&4Gs2pk-CMO.dXXwk((]O5Go^n4&q*/P-)u4=UO0o6kRu}oqt7I${WyU#3E1tOJWiSq@K=4F)Sa",
    "kyKw+vjOA/?GV*:G})[eVdcj4z1]yP83nc@(lVo=K2JmEPO(!3{HrFdm(=Q%u{tFsb#EVvrEp38VZ>99pKo}hh<C%*f$*FjBtFq@!a0Gt>G*OA+@cQF+HPR[",
    "F5SvJlAT]E!TO^uaHsS2M*o^{lFq!3*0gdYNj/nHE<+>C.xD}FQ4x98^qkz^)W&ndwA#:ft7I@B*Kcge*/O&n)V&[$YH{H1N#}MDfY>v^&!qTC[yBi5a:{Fe",
    "{$2iTO^6bU}pxz^[myaKF+tfQH@D7?-]pqQ)X?iTb8PH)Qv6OI5O#SPHPN:>?y6nk6*h$K:}]k3/Q6Su&w/XHmJz1Yq6iKjTUH%KcZGCV9lPx&FBPhrr@wss",
    "rLjaHQ7<U>}U1Y9BLR}d!h?sSW=K{gn5KB[*ZnGI=5gjvg%h#rX&bwD&1+QQfn}Gv<wJC.!&o5}VPQiTZQVX]&vPz{k$mRu@wkB=45<1Sj:C[j7)fhGRqG73",
    "E4CkmzxmAIgi(vj>R)(WIZR<0^9lh15{?2!5ubOvdo:c(/pv4:]!d%/YD2gq4v[3hA{SZD9*%ijiR<h$Zg6xm!NA&Mu?2JnVLGK+jHIYQz^jxvbJ6!D+]=og",
    "B5}QdPPXeg/-wV)hseO@Snq/b&a{3Ru0v/R7$#]]T1{BrVU>71>v>VL9B!cB1=]}6W1Hp5.-fMm-<di)MDo*G!.C{x?rVs*AxEC!SjMsU(&bSSA>K2Uw8%UC",
    "pR!n)7U!vOy5<E4kj@uj^aE@ubL8#K.Qnr$}QN/o45ZMaLidSh[$n8}silkrON6=fM>J)k(z*.b8j7XuB?K&AAHspus?QN>8&wb.>0uL2c5Wvo.}x/fFJSl5",
    "VWW[&>Q{uaNah]fisGv=rx$cWQNfopqYfcYAt<mz:jZ##kL%*J}u*z789nZR&C)lF193M/-v7jsUx9X*^41ZI-}-.!FeNcow*nKm6P-h*ns7074C>UGK^*lc",
    "eeVJiVyPPKx}Ikzn9xAw}]C%+?UDD9B&wFd*TrU-[<^pNmzU*)*sK*&qBg5:AoHNx8e$}6W4Omu!v1fnV{>g7ZD?1KM3ETXZWL(]QrpeG9IiXOhm*=&qDYLu",
    "v(B{5p(@#bhKKCP(DVTI}ro*+akbImB/%+iiS?euG7Id^:2(PKzoaIn.ou3OF:[qk?8Am1){n#l)mI=ulxzDru{kTdIQ=?^Gh&$u4q&pmD{[<(:WSx8n}N}b",
    "uMzufNTRd=&xBmtw2n/Y-BMz@B/)}D=R<A*IHqT?HtUf{Pn:-M9Y2F6R..mbP+Mzsm%Ct}:&Rnt3QOL<jZ/XCsNUvhF[Nn%KmrY8(kfb-m7y)Xo+wNMSw?5u",
    "Yx%P1]:#sOgQ2^-2>pD3C$%%-IoWEghOveOv?+#6{p7Z**bVUX&^u%OAq@Cm6ymTbs!9B(PSg$mIcYya7//EhnwjH3kdyai41ci-MD)(n5]bJ2r2DR]MfwMO",
    "GHI18/nL233KfOoA&=(fNdTYtMzu7jPJ$R.g=^uU?3{pzb]!lB?j9Sl>m{4[O-:]YthhXJ1%(I&L[[2mBj>6K6ysfit@9X?euDcSzqZEofqf7V.H4@QP{Kow",
    "lH-X^!6a^1D<%k&%amm!Sh@M<u<{C7=^{:zS-9D]n}Wfzf9czprLKadreN}D]:8LPxro2!L-aYF0J{EAN8D53{mg=dE&$5b%aibO7Q&&yS}M:<QDxsf6TmQ#",
    "Op.h=q(eB.%d?A28p#8jV-cNfDs-=[?:.D#471QC3BsqdGF({rzNg6v^ElE4!YZd!NGABf/9C&jTIvu/xuPT}ML<=I]eM6LA2Yx#rny?VDLCty5}78fd3-bV",
    "yc+2iEk8/l)&eIx7kp^+QAxHb8w:&SWU<6bJ!.3RrFxON8LhA>uk:m=5@&4#5R-m-l4o>(b/it?vR&7t*r[sxJ@g@mku5q*-5nhe6b6)n*.x=[ikw>B)6.{!",
    ")ZPY!/c*Ysw+hAUrTnyB(SU-9jOtJ}^27Cvi]EaiQh)Hr+9l<W0VK%oxq=q*2=L2{e(CaE>mV$y(][)*!L42)WFZBmnJJzGgAm=P2HA*HlPl6(ZQpL(Ny7=-",
    "l9)!=On1%ddsoo1mS[Cp?:SY>Vl=Kr!qhj/w<1jYi3V}2xlpzd6h$-K@7*:3mtc-rO&waRQ/-A[uD^JaK9JlPZ4TFh:7SELv44{BX3NA-AqicTk5U$VOC[nV",
    "rmp?H2Za5/WXZ}OnGQ?-oK0:5c:B==X6{Zuh]4SL5Gn++8V5AynspdL>(TN5Zv@t8kIGaQ8Y-Iu^O*25iTNx?}}u9[E<:hgYey$KUGVF.p-yrGtEwR}iS1Ss",
    "]/EZrTYmtbSHSH]A$K]4sk%1(2-6orbD(8S7o<BG+DM0U*58srqEUx:a2eXAzvSgy4YWR:[!%6Sh24kz.I)M@FE/U[a@!Hr6?]XBs(g3H5PA+BV/?q5@bjPH",
    "vHVN$QzXzGUUM]-@Kifrv**BP!8p]?j0!1HtYpc/FgPu[7tPr4gRpm<{I&B{pxv2>sB[ls&WE#W8r-q=V4=Rq8)EX@?!z&uu#[m<&^V$>uS(pnflC]sWWU6F",
    "t4sa^:$32}6*)Xs]2Lh9CfXYeYR*}=WyVL[.OgaUT#b.4o}]JxaUaI@mSQxjAm!Enw*r=uzu=bVeSoiGZ&0(8l1F$>&$Kz6E6QbY?B?dJCQ)kgXu=*K:FU=H",
    "TuD}%qq*4@OhXawifv=}52Hg/kR$6lE-*{k9b4k?MT<9Ebu8rmLhFmO{Jdf<irN6aP1Y[W:CaMyE.c+UI.*:A/L}Gd^x@n}vM<w9iC2%-pLRfP[3JT.@v/dk",
    "HWrikcw(h4tZsMk32fzTvotQrF%xL5LX1}3w$DxXqffpbuCE&j4#+Vz{-&DFqoT7+rg(^S1o6Ni8gK{:X=/YHQAc4P+XEceU2Wu&GG)S$+N/!)qfiB.:Pa@u",
    "/5syYz)HHaR7{Ejr[JZtuBa=ZnGqU@GMq?0%mRg&>ZkvR?vomksS3v]iQ7>U/k]+tpe#Jd^I.#/>(9b(/qSNVya(@]GB</:zAecNYtX9]4ovxzinbyEF@z{]",
    "ttWN@zi:}vLuzgl-:Ts!*}4m4+g%ezN=Ue^PCCa<o/vH$bIONshlejN/2mA{2:de[EUm]M9W*M<XQqApy*zW#6nicRpT3=+.ZH%A7z)+U<8>@HuC:aKqEqbU",
    "y06rE4mYwcsC-ghaq)Th5=PQY@SP:C6(o{/c}KR[wOf6&rf-K2p7=ZkN/t0gF+d9-xov%Lx])/fUcFBwf[YnBk3%v<XguD7cF@w#>!V^&BUUO)Y6TA@gAQ+w",
    "T706vG7@9N&sS4{vFs(}&1H#V>SDv<+Ow#jcDwv[Y>ZS#z[smUMbqdQ:GXd-KVP=vfKi.iPeezOTVGDA<K^s.hbB[e:k.0j6<?ZH/k/jyfx^oWSM:e.vo@2N",
    "!Z:mpBIQ}+TwQ.SrLs}LDy%Cfkhcq-+]rm$d4K}MX/bCn}.!tCj74N=]qJhGJ&GvrV%(kkHXo>EJ:]YtdQiik/O})*aK?f@>}d}TS8Go?!5sa:oRYxBDn1Os",
    "w#}?OMFRe}[<kM*4{HGLrf-EGJ1uF$p2paZs01<R1mW+u1hg9Kh:>7o7X{&9G(}iirt.z/Z.jw+B9H38lsr?iDGB@vZrkZJkf=7nkCeKg&yCwHD/a)z3OfAN",
    "!){n5BsF.v&ZW#/XuS6&a<nGzkxIMb(g&Z></mN/366UjBLw+.J#Wan-KY(IB]pPOF!v(gM#vp5i+Tg2J/P?Fd2+7bIG@*)9C!k09FT9FDeiJ[R18b=Qm->]",
    "c!8Ek4FxHziC2k2DPO}ZmAi1lma(hys+@:%VZ8(Wu=o+{AHg@$V}0o0onl0I4o}7c^0tr%@2nqC0<!P-Ky{5z^U=Dd^.vNlo*Ft[GAX*56lW2sb^jQSH@Wg?",
    "{hWs*s=C*[sTJDwxCSFEc#pfLx2W{ipxNW^XDfdWA[k%1OGaAb+#1FiM}:h:yK37Tf-}pqm[icM{7:QAdf2ex@/uXD@(JM=cUeTS9gJPk=4g}.*p?9:RvdRS",
    "4(hPiv29iyQLC^QfsQyoo!@!IrYJ}@izy0R?TRJ7tj&Oz6)3t!UOGzf2IX]VuF?3NO@x@aUWoL!pJ^+<4ddTwD6S8!S60=Z<wkFouGhfCKD3jMn4VTBOQeW[",
    "r&Ge+@(V.GU5a#{Prb^29-5VhW4^}3WX}Pi2}>J:k9isGT1eFTY6b/3B3bmMx<ZwA!5E)K?<+9&mGdyH.ENTl+a9=6DQ>!PizDRu?gr8<(-+.?:8YH*V.A=r",
    "q@uh+>OI{??p*0[Z0ic1/boR)D+]Dn4mcAp&YC36.H8h<]jg)v!h>4Lv}txX{!LG0Y:#$]zPZ3J{U!E/kyZgp.Yz&qYQJ%**SQYT7a^5jAC6onawEB{JUlD=",
    "OxIn48/@LtnDS3j)A*[vkNe&e^}xOdqYmZQ7Rb-oVV*^=6u1PSLNABD<5Wi^V/@jovmJ/1sB*2jOYF&><Rh!I/9&PukTP3k}{N$hNkNQ9hi0&Q<V7zVN=?I4",
    "dGH<WUZD^(v@A/&4vC!>K<Au//fF>f@aVTV!m0eM+ICw8O^0DtW#&/AVV}cF&r6KKoiEr(HHvYKq<+LP:08ZTWpxS&5P^EA9{1*H87io[!}<Zy1lb#==Umbj",
    "/ONU#Ld[{y/BSaih@khSStNQ?pUnpL-<R-^eX<i4Gc/82oPVm#Cac8gnpUP+qc0:><1JRwEU9]o6{lXcy%QqGxlSHIEz^bN=dC<H>1(ig70DlvY?]=2SXBA{",
    "v@efZ[NrYqo:jbih{^[ilT-PZb#x<V:O(:]ITJeY@lJ4UbJfZi..@G#X<qO4HEV3RWC9U+)QniEJs=VjvhmSTi(s=-+3rpk@a3:aKhCSq?B4-}guPWd=VbBB",
    "G^U({U2gW<X&U$Tj(sM>rD!@r^&pG[XlH4nlo5+sY0N+:u<Bu*qkuid]AyijW&{ZXlWY@$gMYZ]f<-Fv:I&e6fmH(xD(CBvEJ]w{:l=X.PDYTBuUi%^xGq6a",
    "iDuqu^}i{BJ5?!<&uQcUy.r>P3%M<MbyjYqXf**ja[#v!U}*WBV1+sIPDk}GRF@ug:)9?eEHutP?MBS{X<ocRWV2{d-Z^jcvXJZQc^u>/:eCGq.X!AoPOp]$",
    "EZQdkT&@u)c?*.Uam5HNVjrq@):b%Vkx=SOv)g9cNwod4]H<uvszW*{LauqEiA8H*6%J3S&EFJks??%}?{W9Q<8BIcYvXBTM.:Nd}X!pPZX{%<{SQm3t?sl@",
    "W.Y7aXP%G*U(]*fpy)L7g-piAVu1o!F{9wkyl/)<*3q#ZNBGA+^}[g.VwDkfcK8yG@-^P(JkO@}j!x7Hgm?oM3-U&5R<i7YI+wFIxvW)Q/GGsrL[iJVw!>k5",
    "6@mBI5183d&!QLDjbw5lprW?ih&-*}KwkQ0o!^3jins[RvUeVzmZYE?D8<ELP-2/6v0OWTjA]g:7Y^#fNXHj1vY0^@)cTcAO3nl:-)d7KQ6m9Yy+c2YiCX1r",
    "![PzK}<@Rp}z(rB8LJj&YTIYpbA7L&yQ}bGhJRGF4+*JxE>NML&SM5^sU*g5tsilvO8DVz-cC0z*C=mfiP?y+<i$mP}&ZNO^lW8*xLMQ-kKxrcNkIBZMcu]j",
    "A{RD.aanO(+0NvS&Xaf=X-f]m}zq07!F(@lxw3vZT[R1V>qnmLqNS[nP9I^k)Hob1<=cijJe/>cjeh0JL)L#uL)uC8Kc}^).XS2tsiZ3Cf[4z#yr&*rXh+zG",
    "&p(/DWE8d^)40Wx}6@CfTpJMzmDk^NCw<*@vI)W7UpbClJMp9OqKiE!YOmvO*tkjX9pDpMXfv@&0{QdR-w)=6DONHI>A@Ndiy.jeXPFX(]=#p6m&fZXtb^->",
    "SgD:lP7v)U&t]IDE78euNj>[J-#H<gBJ8b*+W*A6Knx<rfDiQZkLuF=vqPmsxuYBH@)V[WJ((?u>?R%Jyqe)IOU/sDjnYPWXODOLhs}n$U5?hd::r)9Joy+o",
    "@)b]xs-/ijr+p8i(>er{(L=4C(I/P7Ntd:5q>vR+G&b8XVRGH}6L4bMQs}H7t^Ksk+:#O+%co)&X&JyAP@Lbj9+ImFjG!.aH/zZ<rCgehZe^KkJfOHJpcdYN",
    "l*464]%n2Qqp]k*0Svi&JmVnX@H=tAP[Z!!y*vp{u!B3-ml*XmLR:]ixt0BO{QDb[D^z49HSbl[)uY4WRlLvih8iJYM?roCVM3hdxL8MBpMe-!6+P6BXQXwY",
    "4]T>mpC-0{}V=G9Usn>@q7p<2*X?TgreKFfz@$bq}Hdx=QQ.T14rDkd=:yJ?m7g)HiW%VVT]+2t=A[#Qj-$SI}gywh*R}9mQK[ym%6^o+TRFKDu*[tdR^f+0",
    "KUSa-lWJI$97.K}O*CHDzi1SD}OX04-S>YGh9+F*938VDz!W0.vhWqkR{ZR(s0T*}{x1bf3jpYYPb0W&VG9i*P4M#PQ(vLFi7%OvGJw<SD*JO=6gN6$ZI#rF",
    "=AGUiMHjV?*9N^^![5XQbh#UT)p97J>GFI8g@Xp#s>w5r>ufayiR3uXBHN>ot2uL3pF=zGuA!(QZ08yQL!U7+jPNb*FFKA<{819cTMRQ>BlFs}At&51dyNo(",
    "DE8i=w%2CWK3lKRMoN6s+.iKVKxp[UUgdDK)v(pAlND=<=}rBL@xXK/gU{.hW@Ryy{k)HXS@QVc>*C8FL(%?lzPV#dTK0UujTpbjt]YQn=>b{wEwTo7H>8R4",
    "aceXO3KV3%!l(Gxnfu+v(-lRU9HBOJ>!Z##Kl$SLam0i*pHKkW&{&$B7Lu@{UH@<e.6597[IyxP{]F#mS4kavwze?Jq9ZL4d^cQFD&jhvRck<q]#n?WHKrhi",
    "x7lS4v(9?KkdEh7b8&X@jSJG+edkfiqGVv^P2avi9d860r!Ob0lM=2.k>-I3}Q]{A3$n<O879d>vUW79}9*584O#R4x5^m6w]o*a=LNtg:L=pcrXqz3Vt{N=",
    "aBIktw62qow!c*&fW5V]rGGCX4P(w@>XU6cTfH)N@42w$wro4!o)oM>&SsH==8RsEx!RzS7xaYPHGARFVdb&P&PrQ%NE!I#oQ8vkrZ3!#h}6hI1+aD(BqPhy",
    "fJ%l]BoFPJGy6=:?Eqt]7*n4>Z#-W<DgrvVLzeaf9bJpe@Gm[b30[cHw&6gb-ANrp/AS7*d]&GI=ljeBIQDdx^E4eCC%jpVy<8Wn?cYH+QBgcqYZ&6+oI->$",
    "93ACxjc5k[fQW7Y0SnqK&tjQ87oq+=-^CaDd8>ySI!wjx3#t/WN4Zg.pcNJ]9m<@$CRktvA9!PujOM1D.eR^gjPb&GDWeKBJ/O]-p(ThS7sygK?bWV--ygq+",
    "l7Iy0J!k}(8L.oSeP%aG3^b&POE+$N-aOMKm>@WP-hZ]&VCJ:dut<aJTBp&NfY}/1J}KB!&Yd=p/M?)ma(0{vFf5:H/K#}3l*bHnIGrQCkG)p.F[e8#beUxL",
    "t)B)SgR8LGl^kzIu(e.}RIw1^!/jCK+vFAwstMYKjA79SEdR+{V>Bm3>gS{c*!yZyp=>q!gc$]rB(vVy8(IdEw4wvH)+PZ0@7:<v/8?sp@lBPZm]@bQ)%Mky",
    "v$xP!x$whwRk>TvSc*RHTT!b#@%VHjF!@=F0x@M9)Hl82d]/t%:$V[sGuyAxSjb*N7%b0-GSH7lA5/-DV}>hC!jK6VjDJnmcz}o0sbG&^IqBj0:*(b#=&p&E",
    "lFdavDGE16H0<@QAUYTNw<4g]7OV[SA0h).rhcb3yK02M7<wc7[Q43*&z0(3bw$-XfzHNWpDECJ?bMDKv{g?+]e5]*cX5gf*5h+%rbDR[XxI3jNz4M7bKXTv",
    ":kRE]T[ZhNUY0Q.7Vp80P%GhilWzKma(eZh8V&D7@}^[CiD*G&gYLmbJabKV!Xi^pC>qTeNvLbx+4$<hWD1j!=4=%yqAR1)qQ0G7U!Id3{Q^Wat}nbT6x*xW",
    "z?G<uuDw.K+nP.IJ^EZRd]=V9}YZs<!37v{<J?ZRQ=DM!SK?xB--Nf<vI({dVWWEljptL)iyk%ohUQS#b2yqZ..D+.q9Kbrad$lBm@M%ZB>5n=STS[g2}OD=",
    "S&#0>C:Jc*Vm?Ouy)zt@(kDo$Y=BDxp2xwz.i}2jO}-xUBtc$A[W3M*w.kdpJ={[KoRe.uvSG:2r%vv/Uv]sTM504xGL^mK^5Lr>{Oz9$+vV7$2b1]f(OS+{",
    "5lk7)ca>GrQG6^ezxu0XV!C<ys5y0=3*z>HS.d(nUbEAY*S-.#uSxtF/vs0{>Poj*=b9-P5cDSeS^U>M=>D(P.f?1esD&b+Ko/*6xrNG*iBK-:Xa7%85R1gO",
    "WU*w!fmd7WU7VttGQns>xY%2t^HR+X!?]]}2EYDFC4YGl95sW2+xr=NpMk3<k@e52:0#3*zda%H2>N1h4hfbOW+l=Evf}@rwG+6rmyvhScY.87m!1!*X(gR{",
    "t+Mm:o:aGq7luiF:eUCIH3&#6MaygF40e4in#G!PbgQO7sF1c9U.4:w0@zf7T)s)V@Lk-J=tkm*v}=yjfyu1W7si&Z-yFCs]eam{+?WshycL^x[A0XgJ:HMl",
    "/K}]OevHBkfJXJ.]tG7hLC0@mwXzXdz(e1K5+ER:P(Yg.x+uc4Uw1(6)fU-&i7+Kag5(=g-W7p1Vn4lJkUTsljAC.6n{5v^Oh.i3*oXTmm)4wICai/}A%J&o",
    "m-VoI!??v=eQii[J7e4jv(Y1>AoSMf]u{[vsK4jQc:CLo[lyPI[gS4-1W0fTs]VIkj(7lY-[FT:R@msoHGwgFCeu{^m{-M(EQDf2Fltw(?^DK5:MDpXYd.7}",
    "V<rL*qdY@?ivZOK6]ZZYSe/.ZtWZ%9VclD<>$Vk#w<)3mX=M08v@r>nJh^$pBb{3/CNZ*(z.%(RB=+r$Y(:n^-QIt#M3#xTqGg{0?iMu%V?fv$@cOabtugt(",
    "^FR<@{yX.k!$qJYMd?^R]+di3l1!ZB18jN5Ex2uj57&K)]60xMJQAkz)8JW.<qBR9q:6kkTG3$5>a8Zc{)QWpUg!x8(q(}4}C)p/5iI:aNs/[aZoJXkL]GP=",
    "F4xo.WNWc+-9g2V>eF)jpjYS^tgX51fwF}Wb0C6a<dS$fYu0x3xGLo2!)v:+bHn8<hP6jVll&EJ!?2DxkDxe*uwO<n7llJ:r:DRieYbI?DE82.CqJ$6JhiAa",
    "N%EqZM.3b?9yiTv=!HT67Nh*D}w(yGNI}93OXJk=lg]Z[R*:%yX%6EY)Y31Dj!Fi0ZUlOMx^kJaakz<?vv%M?K0!58w:*W7PZK[bo#Ze+m(EG+I%%t5R5=^$",
    "A*5Y<&xi>+JabhU.eQHC8+^I6ra7$&5N8IpB+GZnnMT^y!Wo{bx5#g&R.tTf?t^ae]4hYPKvMi7V9K0]<K4n#!e/DlZ4ODwl@t1z5Q!3j/Nv(9O[GgUbvw$X",
    "p</WX)Yud=)#PCMzjJ.*tVHP1Yc70@Zex7?QPZ&I%aL@2Ef9B2I=r$Xiy{[Hdwg(JKGIdr+sIk(qnnVZBB}&#R*38]>20&bRKGZ8h2+fU<ew$-]mSYla[TjQ",
    "e(BYkM^V%!^!9KR9kh9[wixOp6}XH6(08f}3vB.u)Ywo%LNn?rDOx+<RKT:E+3+$Um1cAlN]HJBuqfwQeuN/Q**ytL+:IY9+^DJzyrtXELH56P%6x73A4DWm",
    "vlyKwY]8vDc3iQ^Z2q$zTZS2XHg4k.<TZoaq:)YRbU7Yu@+dr7:)$wqoeFvAv%n?TmErbPyF.2>sG1]H2DOqB^J6>!=U2)4-g#iR(Oj2[i$lT?2Z?JY<Txot",
    "pn?Ywu[Dz*VDY2n>dC*k56(XG8aDs*fw)>Hy?DE?4vM<RY}@7}vQD5i]Q9^8d4/gH]G^7dVQ@E0+iX7xM9@f=J]Dy!^=8{so{?h*n8#Cq(:^a%[}<xtsphuR",
    "4gTb+dQVbcvPYcr[k)nuk]H<o(y9W%7/-(bKLQ26QtJiJysJ7VE%HN0W/zWNqhaXK(rWXKUn4g)}qjQT<YofinpRqJA+c+hD?J$ID}X9KSttx@pd&&PUz&R-",
    "m&$@nLDI0&R<i[amB!Pv+>B%G(G.-iDhdj(a!2*0UDA1OLjcjWs2$jc-J+3K/yJ3Qfz/D:[C&Jm.jQH{Ix%u!zn/.r8j}=iewxbvO}*>EvwCJN]bEn({Imi4",
    "7PsBoa$dKqW8#*5.<{./E{MSo7&8?c^x[LGA*Fh%s6dLUvaGTi!YPXRT%/t88rR=(0.c8%o}0xe=<(Yr{+pqe&PrW%7xYT})L5ruHWnMBew@]R.#8WmZ/TD7",
    "rd=u*IDO*4KKnWu[P$a[!N!$CJowE4A.B#T8pwd>w>%2#3p&[^E9iqL5J!zVjy{WoNOzX#9.o*98B#e53JCX[C3QF^(.1}p@9bbNU@Av7/U$a.Xf$tPGH+/{",
    "o3:@FvbV:U<cFat[5Kw?v1%!9]Es9?{MMtZRqaMY/w/F%Nh(UUg:NLP}c9Py]qro[.NV$FM4mWAlh]8kBDX&D}w(BK1d^A8ltv6bQ=@I#1=QDo)9Qf06)4=x",
    "[.{hslI=4ft028Q:{Y&zCo7jr6NKm{u]B4s=siiO8mEIbuBgrXfDrNhKjqy14LK+CxCNhqh-cBJ.6)$SUr:l<O0?YmqTYX$+ij^(TMa!@W-BF/07>fU]h1Nx",
    "y0@PY9XgV+i3pnsozg%}y.aN#irMIDXeptl76Q#xozn)6*Df@u)lg9eeXideOl]0H]XsN]Gcd6Oe5JY)]WRTv!B1}FoR:^kPcZ>MZ6(3Xg1BbI/AO}lX73)g",
    "T}U8Uj/(XWi*.d(6cy3U3t6GG0>#Il+^Nm1VnXDN+?-0uZO2t%m:(wh2}-a-9k]2P!{cih]SC>0Gw6B%VsBfoqCOYeW<6WOS^4#2Hfln6myG7k/PRuk5p329",
    "m{c7bAiW*z{x@(&J?lG4&GU{OE1<OFcg[3b=Dq)4S5J}GYi[Z[5h)]4uCR$gqHVEkq$57hc[kFApt$r&JOPZ]HiH74Z(Ud1wsgAn=H*U?.dUhvxDpviR.0NW",
    "r6cB3?Yzi&Jil#/F-rc[bE9l-N45lHM/^?m5}uckt)Cr<BmJ=:2FioKE24DwurSje9e!k+Pr+NC=oCX!n7b*cIA<+k7UEP%lTAQs)VzNze-n*KIyLDGAtO>M",
    "4Q5ksiI>?9Awjp:r9<+:*IzjR4hTnz.8*-l-#3:AQZ5}C6M8%+EAa[N1p&u3pY:B425Ip>UNtye6.-3EKnfT8?z0%kV(vYQ.B{{G}h2ytQ!/%nEgy:>>FC&(",
    "2j-ai^(ZB{W(F+EsbbObR[g0rTpaoxVz8Elhb^1.1mZ>zH>^j+n3+mMr:ot4X&5t<h)=9b4:9b$rLbpM(csx2Ydp7/KDY]!M)>dK?mv9]^K[tOz=/EYJ=b8D",
    "4r7OeiQh1hs&Ew2V)&O:?bS94{O+s:=7?o!/LEfI{#{[1K?C[?Rdbyd>u]T.r1HNCQ1xYxAu)bD]RL:=J1-Au<41aw07P]RJo%P2^ybrFTa!pmPu(B6<2y}<",
    "x63TXe(J?^O(F&n]KEvT0oZNiiOo8bVowsVBaogAdKM/N!M!?)D]F88UnrC:pPn^SS}eLv9:oW>NiCh@ilOd&/(zGk/yLi6}hmFfP/z}K8H]tg9&/axS]PEn",
    "Ns6#B?b?D$rI!.%Q+*:%<#E.fB9:v9cIr$/HP:Qq@vwWs>N@lg+8E{>QF^IfiDgs<StI*Mf]!IwsQ!V$V-iwaFXn>*g&&Yh<gNgs</s.Xfe!5(j25aY+w<^e",
    "ejN2{}6hII2h+FJ.JMYJyL[Q)>FO[zOb?DLRwNjxC-(MHfsGDjS8Ndq<ayO8htl7vf)aM&^JZoTVa2FgNQWO=2Ilg5d[[7V[e?24]1h%K]cmIrm:ajMFA3er",
    "Tw-7YT]vXU8h[YvD3l/vE9pVqj%kuV]dC$W(BUiz->fNAeln&WunXvT^KDZ)uUdpjZLM{og-R$n:)8wTfAHQ.X@pX3<:Bsu/+x)kkEl*=6DpEqYQ7zLi=pm}",
    "QPSS2(:iANsrCWQBi#(Np4ky=<E?dSXdAIy=g8{WzxTsxhJ)e+^}l2xXki2{:d^:[h/NjqodX2RSw7DAAE{mfOR^agoyu?5Gt{?Uc[Q.n(vx$ycK&Wm{>.1h",
    "3Dk>ZsK9$@O[0mEN9v9bH-O>^qnU}Z>TZ[H7nh/ul5{SO--D$zz8)p3V#l^O-pAoaUR$?x+SD(yuCY@dnn<Fj-TcD[=nT4}r}<@U*VrhRWviF:hFrNR=^hkh",
    "!mlji:O<tdJGSGwgn)ca1twt+4BDA$U%@UGTBMUy7O5srJ5uWWg^$n3hj3]6h{1M^3G<+@D!rVhK5L<FI=-NBQaGs^Vrr?@Qp>{:!Szc*}=1Gqy*0Yf6juBU",
    "R-QS^winD}UH2[g+fl>feeweyz29E$^M$83se%9K)flMtJ-Bdrs!ddFi[fsdm1iZqf1JHX-R1]0JfmT2*K2=onIkx^w3vNp<K!v8EqwQi3Tf7baOEOTu?6g#",
    "UyjH})#Fq[UjbZiiA.(x}u}GvXX(#Pi<^L(:05zN9%iVyAvEC3@#ukLv$S8k@#e<+WR2T[mX40(w9Efg}>Kqkx+T2!gQ0:jaUCCrp7Qf+LsjP4h.!uJLt9f^",
    "H[.Qs0lg*K:TS.SMSKyh)rS/Pxp0AtUn^^gE@=)FH8TIzjT0?KQ=DwS.pDn-V7Jv2rSccwjn^iuhWbk-Upb=gVLx%PEUu/HgqY%H][&20iA!xZ{a@0(vrRHf",
    "eV2K+maI87H2BpfFsC5B<8Uoi:W%+pWM>+%Z:sqX>xdQ3UmAKyYvWI.N>]2HiuE7oVIk@03WlWWsI:+IN#to}1K$&HXw<7>/rEjU=OlH7wa&kdcx*Hl=VhdK",
    ":7s$JzmY+%kXN3vGhv6G7&%$t9Y0M{.CY6GZqh>.4c8rp+Yn+P=o4L>}aXk0H4Zi?mL#8N/(dLrv[1&F*r7vR5r<z?.+YzQPhR)DDe0/d8tKdKYSH:hPEHBY",
    "khI4OP0%gprH<(NlSRaru{gO>@(vSKK2qtS=e<pbkE!LX*MzIO65dd5bxLKp*KBUAwU.}M?>p$kG<Z}64cxFB}#-x-Rd=KL=(KLz}iW]KOqLj5G}u/r?Pv6u",
    "3u3ye>H]uoyWzNR@>1yPDQ6h2-e7<Vr5G92Ixxf=@kqp+-vH=[hD0#G0.p{J1#d-{.3fF1%6wy[b5+W@?<0P9a]Gk:}VoIWOusg-8auTC8c?]k>P=w=SgD40",
    "X?WFATGi}@MvS!fXoRH5hk2JabkZ$5}t^2XuE+M6&<j3UC*@nDSYku6y4!jmu<Ova?omQR]31&@.frzYyrh#Ey1Vnb0ZC*}s*fO}NcUb%s&%G][T!0)kRq5Y",
    "Xo(YI:tzV@cpj.Tn2!Xm*L>S!&6+<e]N^N1xd4#U^Ig%]tHbnpDfGXeoQpUobK?G7X8V[tWly2N4%jbl)B[=Q:hk3:08}@K*(Auz5vqlzsMA9=xO>Gl&xjW&",
    "c%=ZE&:v=LDS^?q.-qJFGpeLSFW)L1X.>ez^W@x4eR6$RkC!6C8@)utPq-cC9s#ZG&sY%Z?[S=.jq1V=3/zBQ9x@mbyEFIkSbg$?=IVl3}<pC1J/h2v<Lwd3",
    "^f[SY:fVbrp-1k<dmUZwl[ZI2e0GKavrakgVvxjWGLLOv9vTE8/6siF0=b{UE1z:+2CR*<-T}<j{I+>6W$9)0uWvQ:Jafe0HvExbvbz!wYvn<2m+=DRR%BI)",
    "Fg=ltN7)9ZpRk$&rb({^iH:UcqR?DaOqV@1STO<V?>+c:ZL:/jdXr9?<QQB6S#bF#=G.4fDB&<{dDSnnGQl{vEIONKun]=J+Xcy0]3(Iqd$t3msw9RBQMZ6K",
    "20$unM@l1&Mxxw&<xI)tl)>4Qs4J(D-zBo5z*h=3>)>zR=*K*X++@8-{JhX36DK7VF#O(*.V9Qlrt%E[{Gr=)^Syw(rqA-3r9xt/s[$Gj[.1h?qVZo-<jrPn",
    "[0EPpQ:bCX?8GUzRV*a5j/UDDy[ykST+G5Ogf4+9[^*j@6L2J9jo!ri/b?UWY([-[5{VRt8CPp2S!kU^7PRwqt(2[A^0YMQg+O(aXVEr(vN7J=.E.9Bj<nrH",
    "syktqd](si:ypg9P5HHkz?d&:+A][:9w:EY[eIn)9Ngiu>Uw9Evj-^61Kb%!ZLamFfpX>=X#F/xO)vQ>!F8+chtf/h%lNA}6L=%lSWh]tF(/-(xeYK=*.>//",
    "jwS9i}Vy}U2dK3{>NQW$f!p2sjpqtCQjZ/%==gE$BeW/&}sIo6!Yk[2>po+3p4M&E-(Z4PX7j&U+(nY.P}s*V(Bdqy{#{]4^A:owYqxdd<@9Ea)[@!ngvLVJ",
    "!N#x:c.jii**mYfmy<G<EiD(i*NYQ^^eWWEhilL^4FVyx&07[>!c*Cc0K@uUSv1$7:<p.bH>*i#<r81C<4/p<pz4#><9+EA>bfBXoo!HdiG3TgiOmZzQiY5b",
    "A}&o[s[:RU^}FU-P2a&prv71Cthc0.Tvbbk>M+g2Tx+3Z{J(2$M(hfk&<+2Poa)VE^-O)b77@]xj59PpJi[&#o6(iFv1jU]:Y-7]LmClWkEi4oZ[s?>rKC-s",
    "UJ+n9o4.<$316$ODuJ-4)btq[D=%gf+FL:S8}P)5}4.lt1E{}*BiE)HI}K<eTJc}R1Ci(^:a(MF.59/JuxLIG!Honh^NPsIv{@{ilP+XXNvj11(/7V^9Z9%K",
    "ih#iTc:EO-Z#>nv*Upr>.G@7mpq!7>ld-yK!}hCt1aq3^kD%n8&5J*s3#=CBHCm@k(CgWoYP3%0>xv4tn7t}<t{IW-Dppi=2?#0p.2cc{&ChFy{zywW^)Yoo",
    "CI3^]0mA*QMAN(OhNkjdHjlT@EFa/PMRa&c(QQ7I<6-Y[Ty/?iZ5n?cP^GmFDt>3J<[3={p0wyH[&njuQ(Bvg*E*7hizD.xqXe..n3J^A^c<)15*4vxCZ+$G",
    "WoUFFEGl8xmVvm0P2a[}QAuhf{oGGaBuf(?gD=GLQ8Ls^lSLDE>[6Q{t@UafikQA$eP/d66B^il2EA:N}etCgcvX7BK-z5/++!cAkFtm%8(8trJ*/tM8Z.&e",
    "=81vy6wG?H/#y+*FCRf)Kj%%eO:SF4VnQfPDX?FXVN.7g.vM5Mv*-+rdqi3C)-7*z[FthtH<]L(PQ8V{8:=z$x$RN-:Vr?s2>%I@UNj(jfq%%.fz[DN)10fK",
    "V]#DXseTVd4WNj:@o0ncy!6lElR</V)KuI#j&aQN/M1D8TD9rAgr(6[VcZwSbVQc.W=[vlK-52[n$/>F8PGnZr0@/?A1JQf6HPS6hG@DB)O}J+pBm}7A7<)2",
    "Dep1-Of9uoST=8!4d^.8^%DA6vkFXa/ujznI(9BE1*Fj]MiQ&HTw3f#OH2pR+$$V2d$J?rWvyIkff)Bp.k[K9N-g%xWwz3EWPaadj{]a>K+kEGzVY^@(b@uB",
    "07L%Yy9^/vX(>wUQ2AGpm+e*DXlV1Zz.cNE{dh*:IYO&FAneQuAXtd2jq6A]{%z@#DFns]h?7iWphyE$joUgdGtz)<S6aC3Ie/m$}N(snuQ+rl<A9HdJ+gem",
    "S>gXGABk(uLH3#+-?#h[rvz-iH^2SF<8D7FhG)bVgpwNwmmRLQBFQEUr%:@at(q&ZHyxH>JIl.D<wZF1r[T0]!(>ck<+wO?X=dt>0v3(@fFx>FSmfKs]?6eC",
    "(FMI#T3(PWcNM])&4DeSMwsYGtfWW?@sv*]l@aF@H>zBWAX9X*pc?@Xlc&KlTfg}Egr<dD:3I1il^H5Bux-u]!%+$SrLO5>@xf}mU0-f)r3(&dRlPrg=Z%aD",
    "{4.Q>QDFy{WL5ASv[U=-?gY59GT!}>Bbx]T1+#oOZ*kgr2n>}Wv1CwpD>#.xEiG%@pv-aiOoIZ*C#O2:87PeowvfTXzbn1%:iS3/>t8{rdOPz4:bGX.RaTqp",
    "EuzZSTG+6lBbF7W{93S9aZnNfnw3LR>$YglnRL2hw.26==DbrWmS/N:Ly#rcN3zCQ++NGB=ScO3FS8?[A9R!PtP<tEf!d]!dmSe1>6OEmC0B[ki!M)D6z)=Y",
    "UiJJW[V9t-qY@4bTeWbX=TFsO+?eb-hSv?v(?H>bd6WaLxbp8Olxh]-4is%{4#8SbtJP8@7NRg*.)}m^.JOGYVd&xy[bKYGaUHL.CmRZ}w}YFa4+KNMl:?YK",
    "=i{=[L*xmOlIh8IeDf73Eu]t$.Hard[dCu]]{<PjMdF#NqrB&+BxcR?TBjgvxT+pcO>.8eyT}wo+3(CE-9AfTUHcXIMmT=#=o=:a}w-u^9kiTeB<ZHZ60h&D",
    "P5l=y((Px/Vbwm+kt!i5?r4Ttfe83PwL):5/=kf6=L1dmwxIYe5A$3y}#:&9uaMcEOhPJ+H<Wus&J[S%Vwv<)N@zPIPA}f]eG]:K^v0QxEBGo8Y.OeAU)&Ou",
    "L@zw+G-pEos1N5CL)cNmq5vWOR21e(Y5Xb<Lx&!y9RUaFY32]{3)iAiDxjtL*su4N6<IVcrF:Ggpfwh9.}yK-T{?OM@.nSil)CTOH^7gsp7lVsJ0B2X6B<It",
    "])<:FJny(Z(bnZ*4YmV$93q)zSvmfZfj[gISjPsVH+!XBS+bbq*LQdSVl&j@?X/6[&%Z@?I)bA4JPnWqm.ub8-lI7aXg)mTEti5>0L7T<FXQW/zO]gJ4JMJB",
    "rRDIw++uYQby.$9TIVP:G03]7(Bw*<a:/v5hiiTj:e?S{/-]R^trCG?A4p-X1II:)]AI]Z8.8dDbu[${yFHJq@mxM8:>>wnrG=y!qe/z-->I#v=M8Ebna5iU",
    "K6?B39e}mqjhhSw-3Pc*!kjFaT2DP={C{j9S:#$ot>AGmVM)9oLfgj$(0xu*ho}j/)?>mZ->j3#OV/u!+Y>9.4X[7TEleoKDaU<oN3G/%e%&t[jS%T5H&$M4",
    "7^vm}^PkJmJl8]2wWLy?C.!L?s.Ld.Tfq/O^HYhr+Tqu@M^={>>9$zvzJ3sI[OOvx&^hJSI/Fqhm)p<63ra(pYO}$f.PUR9vgOa?{Y<sr5if)p6x1q]GdB(y",
    "us=vLG>!9+B]3&{jF7%2eyiV4]!}Z(q+7BNuVlXBxsnDQrQ3&s*S#sUJ#iK}7[]lQtfzP*Krb7K1.=87Af-8QdGuI4UeH=[O#]A0mZ@Jh2xti-n2L}y+D?uR",
    ">?rr:8sNGCfr#^FZG7}L0JVv3)V@N2PW28Y^oUnLq^K4O}jF8cww$q[0L^L*SVD$I^f0[aHWRmjU6g[EhqbNfp=FpN6q#Hm3s%x6M3{yRVYVLfLEp97TI<<N",
    "I-{hX*FxDt^[Xbtw+(vsV7*&^HzicdsJ=eBQz06G!4<:t5arAokRg%6KRN<8Vc+hm>>YbjzUL!Qm)=pN[Ajz{C%XQf.P676QCoGsf%pDHd$>j=4cs/%=VK$w",
    "rQ*s?KN?vSD$i{E/e&=Bt/Sq^l^j3KkF4P=VYov9rOFaSR/Rvhr=eX1!DJzLD-OX}c{NrHrHI?GY??GMnla[%FzdnMO^L2JrSwngDroURqU#Je)U*T/T#Sbg",
    "2f4p[2I$qmre>SGZX@)9u<0G6lUcS2IPbu0Mo(nJQlNh?^%w9PGgdPI-#s+$uIuxl^{x*-i2)w-L9a^YY?x[$SrQRLU}ct%AuIDz*9rDJ!pcL9+3>i@44U^x",
    "YuY81{Wz</LzT^HD5QQ>q@XU)dujv8?i-*%Ws3L[GkU>/0!Y3/I%0K@t2ocMBm:u<kC1YonBpXoTLXupv>A&CJQW@!jguro)(9.3ZGB}jHW<IL:KBH=z?l]S",
    "1]dnUJg?{1{B(uv{QRAWS@mjm/pT8)vY09>]-Se5X&fjiP1Ps/G}7o5pXoh<^hQ][fe(<y+Ib^oiKmgF?MyRAZunw(l-ND:8[I)uroqWC9UoytDa48M/5SW}",
    "z1%fw<!*sEoW%)ziZs6j+gwq=*p5.q({F9lL:UD4/Va$crDfCem{i57/kQVzmS>8HMsBkv.&cI+@0ZhGg^94<q$T{tb-swg6[!t]>p0[Qux?OsIYu?tUfd)O",
    "E.TPA=N<(C[EBuZ=!jBqm0oXS!l{0$Emtp9-j^1bIT5Oxg)Piv54(kRTMFFA3e->-fPXfTDQzI8{4fiXmiKSqZjR8rlo/KDsI>FTA)bVVF97J5-4/<aRSfu1",
    "LO#k]koM*HB-%<eV>KgjY0J3]NQ.rQ>6emz0<wT:s/-s-<K{QJ/$z57eo3K:vF1{c2})$fEA5DRu96H.6bnyw{)b][3EvS.d:oF:M*%8:}]7{6se{2<)@jUt",
    "XNFMu:F?mwS1e4W}bq2knDCAV:niH5F2j)?*=9*S-OornfOyvGH40%I[5e-j0^1fL/?^+a^lNL(up2RXE!MEHh[Enep)4:V*WvC5%kKB^D9E=ZxG/+]6GR@+",
    "csppB<Cp&h)Wq}b8Pt@@1$M[.()]82J&BJ6NkJ/o3EFUQjz-7lB(ewZ}UC#AV1C7+jakrU?wOGo1)fVQP-}B-.MOj{zNhIP0#4Vp?S:XFF94BA@$P&PhRTqN",
    "swPzMv(rx!%mFlT(j>Zp=ZzomIZ?C[<sTYL{pWjFy)1K^1%74hC!P)]<zluryqYi/WEHbwKwM2{lj?)Th>BezKk+vZB?eilI[Oo*EU+QEwOczOiy>K:dZ2t{",
    "-Nw}}}y%>23CKx&+RxKqIR7>Aq&F4?r#jLLW.NRKt[c@}6@Ls2C39x^46W.iTL0+h+w&sITTh&vezHNg)scHz3.y6)k>5Y(.ZELCgWgYRarm<x(1{IV-JByj",
    "{?u)C{i(:P:rdofRSEf#P[^Ewnvt8ihH?1I+877Cgvf3Rw3*NA}HQPHS#jW)>A{o(/d&[=.XI}0H]iiO@UhQJ+v+3#fz4MQwD9A!NU[T.K/C2eIY9E*Sw+/Y",
    "B?xVS51mA{8)jfLpvP[AV%g@#erm]kwV=<&5k-#xw&&iL!<sq^-+Y]6pr4T-IpwaH}Tr%0IWjq%Ohi=le4d.=KQUK+IfNk{gt*(%XBOY}[R+sE[1d2@c!G7)",
    "p9hkQNzg2$6Z:VT<Y7n(jt3zkh6Q7aB&K%!Ay4l#z{ycR4kh^OR(7CcR0Uc((>!?@9v}yvJKPzi[n+?u*Hyv?8!?0qp.&*lTi(rbXpqq6U(GKkD-eVe5tH72",
    "G<0%(<75zs=SW}A{2sK2MFcuZM>bRe(aR.+J30:)YzNQ<9a.gDn?tRbC$90RmoWJ&*[)%vTQ#ZTqA(0i^<-HD:yi(4K[80FBMLt7@a!DXcT}>y:#SrK4T1Ql",
    "z$c#=LC-ynYM918*940A2ciGzcV]$oWX&44[l1A)=R7hz==3H<?!6hRE{2NlX3+{dXCJBskq4cCw8u=t<AmuFIO#SXR{PksIl?7j}d$i8J{XpJf&6-MxeSs{",
    "y>{rD02tBm*On!zG&W5U-D)RekiZbC8*j:GIF4F*zV8m#D9Qj[uGjPqB:f2hKePyE/<-:Tf3]rrq5/rD+e@+tAp#1qO)6*rKjBjKbeFYTxLY>{:Q)TwQWQk4",
    "i#G>r1QA+[<w{tu]Kse7)8lE8cyKpMU2I]:ue&3.YI^8PE4OUo(R>{(FVS:rs<%A5hPdh>=KwKI@#APz8v@!=g]0zhoJyyZi7AT@:-HGmRb?+neBMWE!NQp*",
    "c5nNPa>T{=0f$kwx@#24na3wQe0uP(sV*EjOhBHedvxqfuEhF(dL@nLCp{9pUpw/8GSm#57GIT7]GIFFDIs^t{GPb?ShrJ-cGw!}n3nt)k2q*JNv*TKBWK+R",
    "i7Mi1NkSU<Ejv4$kSD+OUbX(6q((bLVI5T>Xz9mKQ!>v&laNKn[gN007DLaYBNua[CSX:1IZoi*ryVj&kkc{DC-zJ?wNDEo<.Dl<7E0[aZbqt[HLUcdOw&e}",
    "?WThhfQ#T>qmF4lu&/U?2qv6MqegZ}dl3l$dOaux)jt3G5ji2VVz.xxcsm-+p2QQhwRH%58@}WBmc!!L=z1b7O9{jMK?WKWH!*wKW!dC-FAD{<u+eM:9j}&F",
    "}NMW(OKD?iQ]SvnU1AX>48#)p9%SVtZ4BO43V}xTU31+2*AfjP+a?(%qb@aD}N!Nf}lPtfyu>AvX#lWTEb4rUHRI?0w>]DZq18GbHC0z/H)+di(ala]{<0$.",
    "yVs!BY7-!<n!j$wrEaNsgb1KC=*WC&ARnEE)(Ry&+Uw!r%2^5}>c!?XQvi/kK#MGE<YN@PB^Ll1:j#Tt<eA9-v//T@{1[UV?g[+=zXauJ&}DnD?OJH59T]%C",
    "fPKhODv@#VsSJFZdQI7Ur1V--jLESli@]lK9(h)37HF}r48RbsIJsc=hgO/2Ik9h44yyX*x1WMYYPtfZj?ME5&2xzl1GRT>SrmJX]VvwG?3LfcpQ3^Az9!=N",
    "5zOx%sKiyB(6?tTNW8LxD=b4x.Yi%?yVonVXzg#o]LiPbsRG:#d/=S*M.+.IxrSamQhmPVvzyHj/K@F6zKXr*[$t)*CzY+ETxUr04fvF0VU>hB9QKGztjfp)",
    ")7VB<&w4Lb)+Yh<TxpPAB35d?kAf}zgMCR%Sd:P(j8]}0vbT1vt[<V^YjbpY<dG)5TI-C>5zIxgHYxKwYii/ugGfaifShtFMFE{?6+F^P9ggu6M*GAOU+I8F",
    "(7r=&Xr-T/R}.:uz*sJ4+-Nx&Vus*=1vNG&&oes06j$fS(KPJhuv2-:.Yb+Mp*Kn:O>[VDAN8L8!-E^x-1Wh4HV6}a:EwjQpb=b+]i-3?FUa7n[hy?AIA81e",
    "+J2=xk.OwFDqEh:t}9o9%g]VH=kr21?sl{6xm+C[3pygXGO=CuwH7Ykf=5NR+y[%$?OTfr-qp9ub{i)GVxyo^:(1[9G&qk:?=+#EsYeHmyWxm+C)c4yxj-sU",
    "OCmY1l<V]um>)lp.6vOCcq!?+>^K#%z/rYwK%[qFb)3j=v&AFA{$PW#rlS?jK.Ttyltq}/f)#Yv<:+Gkr<[Xz>GC-2lRNbdTdA/-j=7P)r(&+h-Tgm#JTFvm",
    "P&5@91DNS(}VQthVa8(dUEP6Z/u=V?BnSDIBF4RCU0O1C7&1qjhAcx?Ny1c*K<!Q3>%#7.0JS9@3sReS!=%g![Ws3TVG<GU4+?H=Xjm/SB:$v?ZdS#rAj#n[",
    "@+oU.jG?nHdU>^V3d-cM42cF?{olRBooj.k/-&urfl7*OFn$u1=RM!{Z2^RgDcEe=b9)r5{5G9FBiD^pl$9xq2RCdpdZ#GjT=(y>i[:6GW53i#qo<@h&UC2x",
    "uC4F2+f#v#--Lqz9+3sh^xy(Zw2wP+wF&%n.3&*b=2!(e(jFxA@9T->ZubtD>BOhjixkfb^P8rxqwV@V>2amU2?>o?.n06JT$-<PiN7[!i.$u<TG9A#cCs36",
    "]<%8Kv242SuHGn2=fK<!:z#PoiPUW}deTzafJ>uOOYJ^<dc4*UMI&+R]Z38q@1XzEx!UEukPQ[$UpcQ4=@gU8IsfvGEE3?ubv+{!51>x83=.n9QRwh98K}n=",
    "UO2])546rky=vISq6iJwjch(47)PqMuh<7Bn4xeOO8czE-.ieE>hpi6GbnIOmD4ZO-2eIYD]B!oLEG)C&kfH]4+6vaU)[ezI6bUecPYSsc&aVjeq%:u0V]b+",
    "5nPGz6y&eq:Yw>l@Pb0b!RrSvjRksbBbbt^kJ9:aodMAO:lu]5K2PG4.VkNb952b<v3-Qh75zhOkY-[Ol$c%k0Y^E*!F({/r[O.F)J}1Av(KL^lm(jrh5TB@",
    "=)<wOY[MLiUChPU:iN<QCRxg=^sD:>9+dg{OQ+Q/18w-hl)5Ws3$<cO9Tl7<@^m@j6glE*y>)^BGZQmL]*}!c-H!MQB%/K0E@ya]i2CBK^V0oS3DyK](Y#fJ",
    "y/bmpJ5clEPnT]FP4a:jv@*w=Q$<mA)JM]jLsM29=d2CXg4[GZUacqvQj7q)IMN$HKes])+<TM1pitPBheO{ta:MB$D&hQ2xIJ/=qt+02BK+D--.:j4w77Rm",
    "A+k&bfAgU$GX]Q4E3u&O1&}A@kK%zkx[azT{)Zr#lvv0ktAz>hh#qjIBzJi(v%NrSTCW%geI>BzW!zMma9b4J5940PM(qzc6<PtYKEU%=E^2[t**}Nq&Bj=d",
    "%7V<SSfatuTehvOSCf:(D/IRG6NP0>AMAbg:fq-tZ*Zs-{N&GL.[hC^Vlq-n:=FX@VW0KeIW()[-&[&Gc?Jx94R]VsGiyzqiDLE>LAgAquZKnk6RxUmH6$Fi",
    "9K$H4jLHtj7g[DQVkF$Sl]KN]IrKgLJ%x76no8sL?bvYMeVP4Q8Om!L9KIAM-tw&jPN/6cj}Or+?MS73THziJ>Qp@1WSZL#p@t@#V/-o#.9$yGNM7{&2ylq<",
    "n84WQRR2Q=7pe@DB$4+Aj#aE.{OObMK-O3NNknUGIi[(!2d7dG>g4g)vlr?N>9-DW-<p/FUVo)Om>#Woj?7=cNn(-pr-y8!r5Gk^UNjB7IuQ}6w&tv>yfBl}",
    "x/Ae?C-42+2=ga]7m3S[DD5*!bgH9X[lYJCp@zeJN9F!dFiP5@12?luPz?N./&Tf8}1<ysG{:QcjY]-6n9h=8+6w2)sazbm+9:tV:P7q/eYjx}NRpVWEy.}N",
    ".qi]N5h.jPYf=S53R)}:.WDRQ9Ya1^&o*ZO)OmZe5zRYD}%sgg?PtHO{S7LQ]tlY4^:N2+ovZ5I=E(jp2pm}kNDQp5hL-#JrF0i0N(HVFZh$tPIm+sWQXeQ2",
    "J^H)MACNLStx<NmU=}s&DN.HF*1@kLZ[Jq#KuD-Z}x}ZKQ7A/tQW.NqLLVhlGygw.kH9yyeTD}s5LN9O&]F.HW#GCNAkGEy&9Y&w/hphr:*qtUXdg%$eCZx<",
    "z3igN32wx6WE*ksC{p>obMy{nR37BZ4vTwSjEwF.[t#:S!}Gs>r^Ue$@0Y63cO4)7n7]mx.q!k6IWds]9m#9W=+ce)v.g}/%2D0B@5hS/-XpYG9S(<b[Me*i",
    "q)!w4sbkzOiR.wWINAzj!7H[6{WD)zRy8J6tzz4/uClw!fc=i?cx9YQ/I5t9Lo!gPoFB3ip%vy0.{<)zyT]-2bjugBYaxFYF$D}cuKP1S>95:1}ae+Z{nx9t",
    "<7B.P03PaM05>=$)Lc6]Jt]FQ[VA=Yru@/G!NcYv/Zhu2DC>.yf$Do+]ZR:(Cx-nSVu1ev9u?&uB>90$^tkOrge1-xN5>R.9mUI:<+iw$[v)Hb(jZxNvuzF3",
    ")===X>fU?h*ia#2R&7wg6znaSSP2NIFk&r3OkA8{RuUB5RYm}={z-2Hg:vgzvTt3I-R5&Gg+Vo}![:8$nXwAlQ-HJAo?7[Qwlm)SZ#Oy+an3a^i8$3WoI1!]",
    "]DfiXypKaeycX+T!FPRyj5PG-mHsiQAtu]ToD:Bj5gq>E*vz+UTy?!pn!]e110)=ZeS2y17sgF70(J&%0KT(</0>#pEgJ$AhfOJ$g$uj)>a=zR}Zg1/>v7Q/",
    "I?[LwR4[A{X:uwrB2EQktM:223($H%h:.Cf==bzwe+?AF<}>-lxp>aCvYy(45q.e}c(&EzO0{M.T/2e:)d#ubV-cVdU4NfB)XX/HY6!B>hoWH]!9/gVky&bn",
    "RE/LQ]XTJh1-ays:X[PiGNHZ#[=3%)L4#DWd&*3hg2?+aIn%(n8@pW7=0ZkguVY3.iC^)F7xi6F?Y))rR[#si(U)4bD>pXa6jL-aq#.wj:vBEHHct&WKE)C2",
    "?}Jh@-MIZyJ[B)5CcHppLan1)C}.iYl7p3414VohVNZ>Ir5DKZ.aEsdke>5*rn8cKNieUt0&dK2wAEt7[3d]Ex](LiE3Y@PnK4>Yr*$!XwT(2^dl0qCWe.Hg",
    ")*F$n.yjVYgZ!xnk-$XfDfHQeC#b63P7%K!oEzn/kD=o4]Sl2bZwW$3[]$K6-uK{qkQ-C=YXikC@1mqi^]vcwWr{)R6=P%#x-]Sd}mc4YZ5Be/:P{uYE=X25",
    "KQH.5{^[+tqZZ/zrd:LXo<bKLQ]iOq>DzRYf-qC5<ukR$X9#+RGC0am=bnOnW!&)%+/1%U1Qo2!>*AL3lF3.F3Y#W?d6yt[!N[?}}K5m?j4iKGgWcPo>I1Cb",
    "83&%5Z/=5!OS-[kXgX}O=7g3lWVnG}:W1-Yez(fLejP1MNjKCGI4M#?-/:JuA2O[*O5Grxxp<I01(h+}ogLN5Xaz8VdK#o-9Q>Pn%g3{{H6DbTFmsX[rR^[l",
    "<00tl(?bzi)B/X:Op#ssqbdIHU$4sk*2eaPu.(u>uujnr][ft/T8.5A[&+#^Vx?z/JLtvxO5dXxFK}}hL}xLtNK=ClIZ9xG9zF9B>9*Jons6>hT$WonVPGoa",
    "gXzi3le(9AW$DWZVpiop.Cj6/yvSq=[#}L+BgKC>!f8]pMGVUvFaN9jc#e]7D0.-STWWcuk]j5Drot@iz+&(b3Y.Nx)@ua)?:pXt&B(y5cv:HJoUeb]3oGr#",
    "KC^k&fHR8#.0gGY^=I1bD}I>=*hAQ=c%FHzOej<AHSIZ@b+2lT=Gz4jhltWo.rG&8q9Fho}V1>}4-A&>)^Syd+H%Fl!kOV$}hTFZSJBnD[K.[tUf3U89fWG4",
    "j-%:JSPY2atU^i@tBV:cPJ[hWZ}m)fuHNcKpTxJ)ljIF)[gM[90#[qoYNiXUp8&?7CEMCEB37a.]B1[g4$aK$^hoQi0mv$JUXL(wQyp#baz5P2]zDWKpD0Hu",
    "4>d$3MA6NOS]b*%&C0N/aBZtxCElAF*MPkT?S.vxsdnXYu(%WLixIsu=ocGNcV^UL:Az6t6i3=L-EfX)*B/iJ]Xr]AioA*#uJiYAQeQr8^VGo-])zYjpV?2[",
    "o&/BAU&BgZ0>%<[o+fvWO>{wjpnNRG@E#&Is4K7fvNU<a4}(OrcML{A0L(l^hN*d6Aqf[vmOR}]N}qJfGY9ntg49t*S0eU7tJYV:M{AN6BW[5S@H*%u2i5s}",
    ")82Ah+5NGzP/T6Ps+ky)gvSkTNpwfNB*<?F4W#DN5*5zw>n$.-w7het4c%BrIN*z5J%8KJLPlNj+A^?T)OX}?T8{Hqd!EswXVIv!r0-/xQAZmseG:^tAdSJM",
    "KrZ#WIv27JU[-G%57JIB*leC0fe:HtQS>hltEz}IBJFd(ZcoIKRDgpcNc]Ga-Oj0Scq[IYgHB@ZAW>qp.<>*<xUTevDmF!>3/jQ4OT!aoyr@AGYct0.pP6#=",
    "2*ICS3#OQ)?zGqr<RgG*6s1XJu%$Hbxdo.y:f*+h..d<quQ9FJYC(..{KH9V9Y/ZsV[*ftUFyA?B8[j*iY{9A&I}Pyi@Hib/{h3h}/@oR0@Ce7HiWi6q(8y%",
    "1t^YBf/dhIL3C]cGI#wGRe7t4zt.WUWLLTf}GeNt8u2luyVhg$H+lw[5-]>VvYACULPohwqQ==TyZ<uoz^qsb:{i?iLx7:-ITM}1@<FY:^@hP6sc#k^PXq>l",
    "o!:GKU.IC&^{}FZp3lL%:k*@0hQ%*s^m4G*P(bF[E%I(ceao48{QV=xKe?HhLYSEAVplFjKsq4[C(eu621l5Lpa9J4GIb(}Lga*b9PX{EnaTgce<Yf!%e/SO",
    "RGXloV/>AW[NmhjhlrdmQ(-0#?-i5o0oWMKz78ll^<Dj5etxrp:XL/buA2wI?DMX!HqtaexFAINx%FEO^Lo@fri>eOPsJCS8JlKQK98}$P$y?9K+YKIs6Q]R",
    "VoZ1p.$xPC!%><3@FTl=w)0i5TJ95]*%>l)u+?<QN=!j4Go/)#ENev>HDMabD$rbv+o=Jj1NVAz/{$PLuyJ:Oe.luBxm>NXz8zsl>8GgN2d?adq:HczUe@jM",
    "xj<)xK:iX+/V>1EMEvhk4R>e6kg%VVvY<Ktkas52*3blH*h^Yvzn&>0{?=:N^I[l}uJ&UNa:rrk)T{cQHbPz.tv@nTiIRXa?HEFqFjjaa.AO82@$).-?QXjg",
    "2Rj6mQX2BI)YlYV>h+NJ!lu%4hS-EABX.8h8rEaJlwoL%:mJz7blJuSBt*8(7+&3y]B]GAql>(uqE.>T7igO%9W[J=J<}4u0bpzDXl:UL8k=.RiGXef}jC/D",
    "P}[*xE#({+5Uw<RP3wVob:v[wcr)4ROldKx4ZrU!xB>mpEf3iUp9K%ih5?*y.Q-b:8v:WU?ex!Zs4g5L-Z$F8U=T5y<XJaNlui^Lr/W:l5UO>48roqAz[}nD",
    "S6/Ha/$*-p+q&fDkabdj2!S:%w2#f{exmM0w9DPYiG+rt(zX:&/s6dI9mcCZTKCe6v@9X7.TtyVv+voHCeaQ9fTx1wO2GU4O]s?!YMXCt}t{P]pVKvuH0<cd",
    "xWeb}D7D@P(x{):*P/.J=cuf5V/RYrZpdxpA[CosX1F#fiQM@+p5#n$o-5:B@p!=S?[SZH&go1KladbUkQhS1M6&IG!%#T[s:]4vMX[(p![cz2t!+HT>C658",
    "H](-5Fm]^ngUZO-(wJ4$:IR#w>zk#e-n<2VG/]*Hs2V+LzRo4uD*oylxi5oFc{EJg)TM4^-WZarTJFw:sHz8WG*q.ceSu!GC?A*lY*C!gYxJEK{/nggP9+uL",
    "+TQ+UqKQmfm@Ge:-^Gj@zOibtT^d7$bA)Yy?gLfJSAr)=QBq)48qTGqU:8+bK<yVRx#d<ipbVB%z*ma:La)>ihbtl)Usqc.+d{T+7.ux0>gG5kp$HnOJgXe<",
    "pk:88n3XXbe1.iLz=v=(4iq#WN!7!xdLSYu}:kOS:nsF/}P.Wj2p@HI6/D#n]FHD+d@Q!}ix<^Y6?ycyMQ%}L8($J(?^--XxmpzY--/WEhjf03[N{P5f^P<P",
    "1ic.Ft2d69*T8L3hK$&uO^Nnok(KTn33Mog/)q-V]#ANo:PXfPJi$FS?/rg3}lliZ(44<kyOdKnM/^<72B1%+-H.x747e}oe1C:e8{wuu+>BsUEp=Y:./bA$",
    "wHptehncahK}WLM5#ee3:}+3^pIEC8>DV$S3/S8PdylYr]3FT(Kvs)6}G7y(f!7i^[nfQ<M+RYw:2ok#U]=er(l.(d7@ZHRc?-=@C8U7DAs9?YXEh]Uwsa33",
    "lh#j&NOBcg[mG^oW]dar(26H7:mnNNn/7qwPwbB%)Np}RRz^U$gbwVOX/>bRB8&IknSr{w]gAx:YL<X$-5yXa^jc8V[$+=Z2XTy^6Y[V+m.LZ5q)@MfRgmA6",
    "A!Uvf0kpb1OS[JSPn*2zuw#A7T^q$bOk5:w02!a{rD*qkYYyDw&CIEin2hB1!yh%{f?{D6]F=/!fy=Popa(KlgSQnrgnklw^(Ha2DD<M{=)SqlNL=.ss4kbC",
    "u-L&mb)K3Z(N5B=EA<H}in[!EeNASA-QJ2.Gr!eP1B])>^%X3m*&KBI0JJ={J=3aN@u)^tLGpWFK&c%G)>*3QzXG+0xJCq3xx[FkL/{8?(kYiJhz?4)S%7+A",
    "?!whk7E8Ma[8#Q}Q98FjYsQ?+yFnR64*m%)7qG*vr.$%U^bh!roGSOB/mP[TLx29gP!Ppn9RVqXP.?Q-Q.n5Y{}r*RW(yH?FVy0h?y+=Oyp@5&6#56ez[4:+",
    "O6P0)AHAiN@d.![5Ym{LFg4fvZ$7AmG(uC4G#YCHD)ZY]r(giH.d9A4@NsF3+4M4[ib>GXv9-m@b]%=svU4/X5BT92b@3E63vBuw/7H<*i92aRRPV<YBfU/q",
    "Zlw$3]YG=?JrB24bJoG*MM<v)A^:y]<7KlpDWpu!=}0r34cq6m^k<Ipq}6op+Y$/kkUKzZAR{Cy)K:*EAD][}9-7m:NYrAGbP<}WZ*Jrc..JJxGv@ceK919s",
    "b3br9--(X<Gi.>$U.D}#ahru$m]J4aL4=>+0ahP]&7[NZc?<1:2yrxjzYm*zDP.in{2N$(LV*{w84n#l-[@(CQRs?B@NZa7*fESr+3Kw@(P{)fQ04JpCGOt<",
    "M.wwt=@#YmG&aw%)>0UOPD^7Rdo=6+q^K8/O2S{mws*)=sfhMz(2ad][&ha5zi+-UZ]r>PA-&pY>JA4![B8TlE1?O#aY{9<LE&I)<e])I=65rgs=J!!3c&)N",
    "S.aT&BJ>yD^T{}N4:Ey?Z?p0}=V)=vEKB*wrnoLCTxSHO]Nq#m:Xyp^g5Xwyp!%cDDqe=V!U73#0w03]gKRNdVn2{acG]@ehU=iXYpk%Mk@L.D*s5$wtpg(r",
    "g7Ij&5?QnNJT[B:C8:K.lr0<AGvIS7fTM(j2T4Dlu6OF?5BWwdc85x8Z^.jMGbJE!oZrmLgxK)R1Qpd]zr/h8.0SMPqPnX}4F?cZc]Q1ifm.ljy}-)<tq[jc",
    "83ahP6Th<sreI^Httc{EvkOMzv^nLeLmE8{mO{>2.pSY&SrpY13I0eTGXB75qXuUxmQDI/U]#a5c0?#Mzhc%HYT64sKy)zQ8sQmOY<HfiOHk53mQ=0MFVnqR",
    "43)g>xR2SNc$.8IrccuxirX6C)mh?rtLEm^@kSD@eTQ}0eqOd$6}mz3mH=h869/PindZ<dE6uWdBR!y]6??AOD:.H73y*8H?0Q!1!=evGWRIaq(Ob{/-z+mA",
    "stFr4}B/XXxfrLd62w/SGf#3&r#>f5RAKhtFLpix7XTzOSEc$HhOytUolad9F<<m<2VDl=492k7=@h@+{Kg3bP}=%$&Fm!x/*97@}p$7@uq8:f*F<TXv3.$*",
    "H}J]JZBeoB5Q9y+Y]{Y-uy<!zC3]@c1VD[fTx5/QRK*Q+9.>y]jzwjK9[V2OjnfxYwa002WoZX.sMfctl-({w3P^IbP#CCJG(EFMnIshT69BYtbRFXqDf:*s",
    "A@{j7S8)Zto{TgBzCbuwQ<Cf-J2[l19$6LpLm({jnV^z5.1#8<aai@-}QhZ3CGuaGwNDl4Q)ZzA?/Vef-N+=YGw^r(=:.Y&A?llf?HhIENRVR^98z!m.4STJ",
    "m@<h=sTS=^@J2]*RplMKGF*EHw(Y8.)j6$)/qUYkKL-[:EKOocT{?f?)?tHU(@N=hr!Hm$p=A{dcK1-w^<a*[QO8iz6y8O.TwPsD>K6rljfP=qrB3R7(Ce8D",
    "@5qp+f%C*KUb4RyLXOY@=Vb>]rf>eI*<uR91&o0Fomszu!>*q.unS23g8S5-lN.PA=]D/Q2}6-!BO>&#W3CpItEy%UvS%C-x+Qi#gw}K/uOshYIef#R)M:G-",
    "0<SVKY&#X2Mce3o2pU(61dCXTepDCLsfM5nu(rr>n[]FKXVg3*yY0^QG)#+8wHg6B}ePGT2UuyK!cT7&!V$gW>U{5lyWnR89X5AIj:kw>4!?c$w$YE{LIl7r",
    "!q[jS:a9-.53u6d[<{iuZFhT[fhJ+=]dDB/u]>BpbqCJ0H*p%gwzx{Ws*:]z36Q28>[z{JqzUrH[A?#:F][y1V{3^5D5y$Dwo@a+.8E.VZuA)F:-A[]C=BQQ",
    "!SNvkQ/$Km2^?#0>q}YxiG/y{5krV-njv=<b/@#]W/r7>1hsG2NSCEzQUHVzi@rx-q3VEupUX&$b#Yv&4quvnEgDndPdjl{WJGDQF[nrJcuGOAzA43FPaT]o",
    "2whwisP&1H0uI2!@*4!z.UnQ7OVaGsQ#ToLk2?Xai?HRndY?$^EfbpQOpdY[uTv^Whn%V8m]WlZ^Ej0<S3Lkr+XGt2!nXB4JN{-]sJsw@h5)d$y8GVOPRLVo",
    "uChQl.t?km-c$bWSfTJuHI/x^NH4z5bFRVmT}79RGt3Y]*O$bB/k}{QD@VaSGNP3tk(jnjp.[)F(WqB-0F^T8@uKF>T$eVmqA<su!s5.+S=5=uMAoTVqM8cC",
    "//cqpy=fY]](EBq?tT.tvMU6m}Vrd9pRD/kI0Y8CPtL]Sg@-ed:RA:K?)utEb2TZdzUpE3>!b*Nxk4zlvaff+FP7OuP90IHeKXWjz0)#ttih6ty=T#nQ[^h/",
    "]Jtz3J$(KqYugr/gUW7F+{@W>Y@X15Or@IicAem1xPF+QPvU^)Ra9*U.7Kok<[Z0=yu-ZEap2!ZM!uZ8af?y{>$=Un<PQ4BU=U]SL&LWW:ekPUq<)^Gyk=35",
    "QD5@gV->y{&g[FfV%lrN=Lr@E7P9{.F}5zAN9q7pp+PC@Z!y]WebXicTB0Y35m{]izt}tvfcNS-Jz=T1PN2yS+sp9hU^pX9:zDl??yo:(4pAg.dgpSx:N.)8",
    "&}sklz>uA96n8*$sNO=fc$b7AFIg#<c:/FV&=h0frcIW}wPgq>tk?XSL!#YtT!wwNnQN2ihdkh+Qoil7i=wX<>nnsK3rKI4R^Wk*yn$@(lSCLZf0J+WzD()v",
    "2Kpl<2Z)R>cs-&sCM![B95pYv+v@$$B>IuojJhd4quO]W3&Be0cPL2g0Mj*@jGfgVr=@TsRW[/fiTn{VOUO40/@YGCrYr{5^@GcP8qZ}taT*tQ23xYHZ#[Q+",
    "@.uMvlkMF:Chkf80ES)5yc?fhIeB?)>mo$JX![r2>Pfid>&HP-VClA*@UoOdLps0Kc!Z5fw5a%.^>#5R]{2go3w=NLx!lv04BmZg.QCd=r{tS+KT3Q3:]#ID",
    "hKyhO:+!q2u%bad=zP=][73{O8inTVF^=$boP<<{f#ANk)8gM1BWSs2ph[Siy8EUW@?9c+s3w(lAd=IWZr%^sjX@18fJU4ND]%6hEGhK/HdjSop-{DA1oaQ7",
    "Su]&1*q>dyZEftwn@hM?)^kDJy5AG?}tK9io6*G)r3*ki!P7q%?3miZXY{5yckUOPRDnwGNskMX]Cmw/c[K^m7@d}i2q%DZcYd9/1[hw)krArx/l]>ZLUJ)v",
    "7V57<Ret!&W9)/FZq^6X26]yPg@C-S8^^+lXczWg}!(&D/m)5+.!{yrPHVR7r0-IWpT2SL.-c<L}wX()CU[>bunD?]54}d$Wrkz-@*$9@[Wrv!=PVFEVk>bL",
    "WNkRBtXixr&A+Qlq{6Oc/c^SPGz@{!1E5B$2{e!<WQQsMG6O^xOER36TGzx@7f{L)f.M@-Xr.*p+Nepix7a{VeF(2HCyQtY%9oqb7!X:[/vjs.N.DxS/Xny-",
    "@0JEpi/aPW{F84fD1clqZR(7Kk!l1Q{NdnRCAR]O?PDhkrLMlv)U!S+MDRJ)f-sWf*55y1(%i^[tL$b<Xb(pQfwwuw{K0#=^Ay3O}0S0]PBrrN)mWytZuFcg",
    "X4e$D176xdP6GLEiCH:*AQY1*QMv)R+Im?<FUv<tw4[XZOS9=v1}Lr!cqu?9JWDq@s5tcJz$H%>lJOCSkrUlv9l$:j1UF^*mSm[@:shxpp<eDA4<XfI%dRPr",
    "Ou2KR?IBmu>8K*+7P0Qf.$=:v.T[AWe0x5y^2&=8IMuDi:UnC/>)U#@AT.[8EIF+Zs5*#1k$SQHCL1BaPw4L*(Ac#L>]:rjR(t/f/@p!ZnTQvnf?U=[T.kJ[",
    "p2g-d@{Mz6tVhU[Y)99ChZ)3e:[[&vBGm--y#+#(bK9xUq&HR}f)-gXT{ZnKHsR1K3<CIJMk^.2w48pkT*9i0Gl0g-w9#]N([O4Bx{WL:/:}<(T>qQbFk-kV",
    "M/=Xm+Yj)hg58@WDloXLY{)s!C}V8TX:V7={b@1}E5WvpxoL+.60VS]L!tvZBg$^?v]2R+CvG$[@x.m*y121Uf4G9!H{T{qa(J9vydSi[!CUA5myYI+ez(OF",
    "U)dLk3L40U5JtjT975Z/k!%vPPsnh}yHD[sP<1RmxuAQ6=6KCMtiB(q7#W#M-mK5^L(/w2bl9(b{kk^4})UgM6jlAkpVg!U7pQaCva4bArh.7U]m)S[2FBsT",
    "MO$7%J@)qjZ#Gr.f=9(}p@wBv9)o]?F=^&{@m)A{lXuUua6d]=jJ6=2F%kS1Px4u2ZB)(VWXP1+gj?B4Ltck]lp}x&>%Av124EcPiB##1jVpxxONdu59Z?LN",
    "n1l3K.>8i/o*5A?Yrwoh^RV=pVl@Rd2(/0Gsm*cK>GYEPfxDL}sBlUR[!QC=UiJf5:lgWX[=1i>1(^1gcInR6C25M*0*l:e^kobdxy?7nz>WGTk^#J-VA(vD",
    "/[STpJRSDeqYV*Byj*NV&:}WaY3ZAF!e^No0[8Tj/u?^jnUktmPBNsu]FFq}MidvER=Zx89P@ZR5*9B#@Z!{e(A&xvR@:@Te]-hg8k>Oa/^#%tQ>7xTWC%aw",
    "d%m:Q*>}YDzTLqUrbj9FzH]b#)@$zmC%7#.x(yIvVYkLRq=EhmQ}OBC?j[<jcP7/g9{PxwhnRPaCx9.Kz7smIK+QaaROI#CByez6iN/o>Q1Q>#6>.p3h0f]3",
    "x#eovcj!HhRFWo#fYnnKIF[Hw>p:$xC-)uY1?6q/P!o1>5}mgAdBaCWJ=$U*xq/w4?>W^aqyugh}CPtUM5h0NrjLqz?7-sWJuri@@U%0vc2IBXC0*[byVm%g",
    "*(JxEB7h7fd7By02EiCOZmVAIsH}xH!K9Rw=bHLrj%/&H<H#X}Xq[s>meJr<cc>No<893A<cG[6]Y^INfS:zs.@/KISS1NUA6tM&c!/rCJCmS]7-si}zRRxz",
    "IZl64B?r6b/1N}^TV%<4pe6S*)/@5{O#Fqku#K7021FLJhCO%H@9Dx<9D6H6br+RQjXlg:srMGQSWSA{Bila?5ITtoM}$QnJ@%q-W=:KLN5]WD&=$qJy[Ar1",
    "*6Tkiy:FLF=(.ybNAkQ<?mzGper[Z%C(v}L=dLjuhwJ!UFwlOd?s#aVxsX^WEe6Dyf!$w>im#H.HxoX]OrCN4!y0M4qU#I[H7bhhj7jh1d8>=K92YLMVx<w!",
    "Ax}W=wF*UjqTogQz%glh7Tx+x>r^j34VU=Pu41m)-z73ix)/WR@.*$9T7el#.c>K</jTOxs$VW){9SniLHHmfY:EDjarxK/vW8%Jq.w5XUv^V!6yzXTu]1{p",
    "[7CJaWO).6{8?^/J^}kA-7y-b!Q2mc7g3V}Uanf-B(b}$QFyrfk-+IC+NxN2YvK.Q[+*27p7d6VSQl9vE@EqfUo5Kz8+VXfMrwPvVBRFEyXh+q<13{u(yV)/",
    "zz3jd1qTdQ)GQ)zF^P^)^<XrW[)k7j4K!-)q2:+YOS<sqS6%>9^VnC)d:7*>e+&gY)HzZ#lgTOT[ySR.a3Wp#Pb8zDN8ishmXq*Y{Y-drG1.q&adLg8LKLD:",
    "@X.h(!t-g{0=Dy=?<lXv>$P@p}@o+S78=N/b71--XcVk@Ni2V={enTqX$Z>]E21Sgo)$T6tu[hhUzhXkk1OW^P)6]x[qh]:-G3OrTlX$zkKBzj>l)$WhVjJw",
    "/^y#tdyl0NyaA*v^Im45Nv9x<i6O$SCuF/UqcLv&WS?J^aA63XGGb5iYD/6.iU{QK3x1C.j*=bmTj@zaebye^A(6%/(?9Mw5jMg:<(/B*l]HkZyn^H#dBm=l",
    "Ku8HtU+pEnpXmhE9<>fi3>K!:?w<cL>&Z(v)HM*Rmlmu:]KJfU+:R+U]wo85W$P<TzTus&SpPrJN:^LP@6j>nrXu=lY{>j6id1TO+j)Y-xoQ?D6idGKKmRU4",
    "gf}sYlM5o@iFp1Cjz3nVYoU>X.jpjc+YeCB75s!}}DswNI=0s5Bw7)E(+#<38Wa]%4U18fZJOQFG@G/ZM%)NWFw6A3t4Gg@T8S}{^q*hbXcNLd0:qlWXAC=H",
    "lZq8$saOF1}5G*KdO3F(&/*5%fK?{M3o>Zzy0IJ4yjx7pSKX*PNYvKKkSXrMIV6HKP0Fh7OPxYXMb5qH8aJGNUnU<B:UmF7%bL&puY3wo*6vJ*KpTa^^$E3Z",
    "ukDWP+cojhYJlL:}<KU<mApX!{2+e/8nu0=L1/.E:uMq{+orrFb#!4uM@jzxL^<(NL1s<3wkSKc6{zWGlNh]2Tbb%[pWJ}nBF6e8(eXB3VT{9it1Rx@Y?3u+",
    "/8*n?BFzlF04./yOrmG0n4Wzo}3T0IZ#+zPFiiurNpE/9qC<aowpsZZPg8Q+aM{OfE=8nP2tJ4clv-zdwEzMadGcnY&VjU!F$e6au)%7lOpa%}ZqK0CEjTJ[",
    "^I{@E(&C{@b]O9LcVJLo[J.!LW:KQLgwSck@}^}w?s$cuj:Syvr+7{/XTZY7iGyxA?2$fb7IV2n]V[D6&1MMHjN(ys}P6em4d9=}@)N0V1tSco0w>:y(q9[i",
    "y}ey#Di)o$+)(poTuqWEv7?hqF?1*gdh{?@2rQ*h+bDZGi?/5LmGlIuK/6>]yIxRXDv*N2Hp(Ey(B{3NWSMi/uy4.0l@:-@8y}4IE<4RGhS7t#Oxn)<]<$Bc",
    "lMLr<P6XT{7vVp?akQ?-+AA+%gwEPI/]5Yd{x$DkXW.>aV2$un^*W+yDblQ)UU%e&[nqb@xXg>w-mA>*IxbuBug.Q{)-ML6Vhn0B9?QAO:kG%v<GUX?kSv!@",
    "T>jNu8]ntm)$-m=}*qZ3VgFOUh>vPO*(TpKW9khh^-46WrtG}Y2je0&<Ht:y<3qL1-<:DY{F*2f1?Q>KWrThT>pS&FmLk/fdn2i:z@wML.m050PMFJ[c21T>",
    "RY17WX[5Xziwxs7r1m($54l8}mvu+3K8nDq]rY:/B}//)6^LHf].91#8[ZFad!T2%>N7eYGye3N1acD^kijV{PNDIKm<a}0ow>4+z4ze{W.wrOwI&OTzQWHE",
    "@suu<%5As:Wb^$37]#)KViBu}.jEzfG+ut</USd>amiu-^<3B{!-d-Bs0rK4jAexnv!-]mAbHwPc1pha[eoW>^459IVHo<=4wW&E<}Dx!0iR/B3VWmyR&EuS",
    "*=og5*T1T^d&0Wi?P8WXvwhNR3Z<J{.qDAU8P:dXv1UB^KUrToKk^KPpR/4{0LUaZyV7VQC-?RwPoLBTr9!RG:mqqz-NLupLfLYK-HKOO8<HK.2YI$qCj>!G",
    "w)BzC2]%l!>oy$v(TyRd3oWDk!)&oXj$QL$/jpR9>D]jxIulT0.0jY[yzxT8HcgCF)#k?s<!Z+-E$ncB/7F0I-u*c?pjoUd-cYk9ZwVGAI+7-.[aYMOZ.-MG",
    "k(#CUx[:<QT[W+ETUS#xne7@!9&QaA*&qU:C2$g>Bw9^y/7rI54vF3Cy%19Jrcd4+MA3u4bkAjPPv5tPDWnO{PQh>+.)={X6{r1I=THDcvhCIjiATVpf=.zp",
    "-cxR!]:F6W}=rlR9i3<HY[%fg{6[Xl[JTCJ71!M?n#iU}<M]d6<[OKjZ<{HQ9VT8zsI[>>f43]k*!^$1wuqeEsi4MtgO(/S()17zXONwB[s/)IY<LQ5Ubhn9",
    "9gS/Y((h@x5+XviL)^2f9^?VqvO@!D(urUy[c4S(1:mHzoPu}TsJ>zsc3Khp}2yk-v:>TTo@5$P0m{+}!cS4fqJ%T&pX+qPNISrLn8>dpo!M3OPX#U@Pnv#Z",
    "bd4^IS%&]amC[37Dha9?YaqZv>Bag-v9Ij9BBlUF]TRtlZMp9F4yJ#%d-HTSqzzJXBB8R$h6YNF9NINjflFuUj8[c/ZsbC+}Q+59*=!WXEMNp7/w[}owt[-c",
    "+?8J*SdI47fav&=tB{uvLH1J6Cb$BuY083kBB0X$a2}U?KSdjCY#IcZ9I&a/s+CE1o7p6tc<Q-bKJM5nNJ16IpulfzF/8m0ak%b$VWwS*XqAx>fk>&^YZwkR",
    "hO9{1tA5mC]Ab^Z]LS-*Vb6<UQp$-vcF{3uD(k{5NImbg.?qYMycv])SLOiX[#Zg#^XhoeT==PV{bEb:65Bk%nX<?]vco}5*VQvpPl]ReIml(#mt!4PF1R-$",
    "I*bVdEkL$qjkXpUxu6O]=WroBdJ??9WAw95^QMJZ?0T2/dPNUl@Bjp5gfE]54+c7{9piA^=/DeiN{0&UK5THw}lo4<<MqJUHQMFwV>+:]+!I>#D$[kW!N^D<",
    "e#A?oY:<*rgpO0[[UW0>dlN1VVd?Se<VL]YQ9DkD!jrPb^-.UsQY{ep6fG^4wThp$Z*?Wqe$#kha)y5ovqJ&OZtUA6h9ZnLV&)?qC@-]:bFG&sSyQYwZJ@o:",
    "!hY}9o%A>{k/sP#IQR9ao5=E/0zObm:JPRQ^pcJ]q9mev:#bSx{&e))1-)r:s)h6H3CK9j!6OJA.kho&(muZ:M@yn9rI$ItpJVW@r^0(%B!3w5pBhK][xtCl",
    "Tg[@rc<(9kc78WqQ!TWtQ&68PgS5!?W2?%@1iBvejI)OxxoQA.0J?IE@6zG<0dAh/GiyJK]]oTS@oE)BzL5:Jb@#p49ErFuOo@9?S:05:A9&o}SZ[w8VFl=J",
    "Bzdb?v%#$)l{I/q7c*jx?^j<xQtFX/7-(dXOJ[MAwlnDH*0mtp4f*hrP&^/1fZZSxJgrA0)fO.oPlOlqT?9^zO/%WiYVR(Vs!3O-be/h^L*s<5Ex9eAs4UZi",
    "R8b6p@(J5)=}TnK[CEee-G6Hmp$&<EgFP{C@X9]M=l5qcT/5TVM-Pq19-<DS]Yl(KtxM-hsJdT[bSK0NNX.=q9dKS1-^=@ipotbg[2AFO1*7J[>c+J{kp2tp",
    "cV8*=x%<$y(o)?iDdZ%lo3nWa9Py0pb}<i}Je&hv09#kQCrM$Vv^B^6E28c<oBScK&/6g!j?1Bq=7i10{waLp}Y8c[x#6^*W?1qXy3>J^2yakq]uA4(IVH{s",
    "p^Z)#h]Kp06V(M(-p^lYPhiKF?OwkYJRxV(^{KWfFCbtee.mlH>FMF$ROV-N/!yX!V}&OMJf>oU]y@qf+oFB=G?@aFgZ@3C6<8rCHu<2CJ6<OE?u9Ap!M(tk",
    "NX(Wb@T8t}T32LIr8quL:*j>>Ae-:pVWy?ut:<}3?yyh/d{:Xg@HmsL=7TC0a:oR}Vx$oa49+N{*)0Y$q8u[VIh5R(}Qk0JRq)w6RI/ydpgp:[)7^qa^l.7!",
    "c-44X?]ig.VWzDEEQwSVR#&E/S7BC*=Vw4z8@PyxD&D5wM}eAbL.U564?REWv]S[/?Yf2$4]RBb^:zKwe%BbnHTg>p9]DDG-eHf{}Q.d0tUu/y{P^.n&I#pI",
    "JYlCVg1qG6<x.sNm!3X.bsubCeBiztLM?*%hnO/)V8esK9INy{)UY*:1aM[oo@P}r}CUNJf?oq*[B4<NT2YAbio0+fptrQ1kr}rd<0Hej9j<i8Xu6s2?Nd[4",
    "=$1MSL]9Tz<=KQ{r@ByJ<9KvQOEGkX577kgOZ}:QS/zqh&I1{7XV&r#g6aV0]U<]sEqt8iaZ&S.93@T#rBd#MuXf7Z[&g&4p!Th!@$t$+>ZLk7?C95Pt?0EE",
    ")!j-Qd+}-1iubQTu(6[S>-.mWks=(>=UomqI#r%!dv]?h=uzV{oX[KZz9&JJ:l+fCu}H8th6itr/0R[kUCR#U<2-8HrY6+fUHsO]U*X8A-8U$*nmq>=(8B&j",
    "-W(L&l=b52{eRev7+)H]<wPGJVl.w)tl#)l:{cW=<uI=1L&+OQo[8w%R$a^y/oLycLIUmt<%feSZDl3wn![(L7Nj66zC-O$sAm2:^]iUL1hjIgV**FsL$&)<",
    "g(CDHVX:0-Ock3no$#U.lN)(WJRKbMBCC5H?.TH<{^R*PW4]BZ?l0t>YlA7}@oYf65TbwuA(N.17]1)}op25?tN(a[bD#ZY^BZPsppi}{9s<KlVx$eX=Kuym",
    "8(jIKa{T<<Ab+1rm2js}PBrO2}yW><@.?Dux}cPaE=7jlsrgnb}6BR&P!^B*{k}g]HtYmF>Rz>n8KW+jE!:($6%pfuozy4pmZVsTZ/)5{0Oy:w)6)&**8RPE",
    "MI.I:8ZG{Pg1+R58TVwa!O4g$]e}3$SH^0?=gN3Sog!0UHI*rNuBOIs]:6hGqgz81<1b(ZcWIU<zfe]XqTX::^>{F6swkHyu+2{BR9h>&9.wraM}<CVHJ@GP",
    "Mqmi9X}nJIV5*og/Z#(ljH#Q[3%xs&q.DfmrEH13x#umlo&b0LpXDpLYNwOA9367D7BAM8kF1r*d$$Ia5<{/HPptAY]}O[L)^s0b5bbWaxZrEg@b?cZZtX(q",
    "awD%l]Jar76Mq![Dj1(D}&:H<q^zXkKH1xG8<lswXefl!SI[cl9HXjhBt5W85.6O430%jo5OoGE/M0i{91a(zo]2I=)u2N$r4^D.[B$ZqnQ=kN7+ViPK>j)/",
    "4Fr$GM]<1CuQ%36L{x9-L&8m(T%-K=os9A5Zj9nTp{d-ZdQHm.2p:tJ2DyWMmyEZA^BrH&K2>gp!PE*zpjbQ8R%vq^Uex&XFPEoa}3hB5<erLOHdTM}s9bzS",
    "INGTmQd.F>(BHhQ/f^Wh!R*bcg-@TGAYyt7>Co/e&*.3pteBotR&>2Qn8u/SbcDsV)isbzgU3f?cgM.>AQE.EN:-=iu{%zCMCcDN0Mpun((0T>PA60kFXEBq",
    "tOZhib^+]kg5S.d0v#C!jmprKxQ]57(ua@y?7mz{!htk+27a(1Gyo>3(Edv#0qMH}A2+P?Vw2HSUvpHj}<j}(*Z=VOx$ua[LNP[dkpxhGVHxE0l/lu)Mb3*o",
    "}-idfSJLW!>k<&3LPes3IQclaO?wF(4q(XQTQfbeO5YIuvbIg^Nzai1zS.7>60T1*5I1Z*dkc%KB9:%ky(RZ2e?x-UjK]cT}aOgwrki#B82$.4?i>oQ>MenS",
    "f01s780O0d>$!5nSJ+fK3fo.hBqK()Mr6lELiD?gG13m[oYfa7Gd>%IGLtcKr{{W<DM^H-4K?Ap=}r$iI>c1X72N$6xF@1)uG/KwbeDMkD+&y8roVIR{(gk[",
    "ZV:HnLQygMD(4[9tlMKbet]pBZ[OStAw#)bAA.[SS5x?Xi1GON}=*>:iEvPPW/Z?T[[[3c=ZfA:B2P$^amU4zcR[-/(U%x/1(jxGwyI)se*ZBXP*#(BLAJId",
    "lV**f<y-KSlj1W<]T{!Dk%J%9L8LZo!l^K=@}9*ab}QA!:MJtsZ8*i5[mx@z0c6vI:*#>(=+s=sty[VLm$5(Y<XblH>t6:c4@@/^8=5Rn6ka<Zm]:n>xc[wP",
    "huxdAbYgA^WSB10V-l0^p3SL1!vt<tg+C#kDMiyaol!<SVIWp(A&jUmahbN:vNMZkzpA==y<Qn1kf4p:Y?feZsW)Txy2%n-M]@{9:XytpF}AU}{*[ym+g<h)",
    "!T((s@u{z[dWNS9>y+Xz4jMQJ?STfyY+=}PB47IcyrLQ1<Vhs<</2DwA+TTgL=uNP[)dv&FLzWpS{@>@RmKc%ZOH-OMMe7hbTn$n+Sg6XV^qZL12$W3]*yW0",
    "^FuUggxaq@=S8A{YpVpC4V!x?1%%!zpspxBs)d.ad}DYQ6/o^/j9Kq]gji%3keIllN)+sM[s$M)wppyvT!p9D6:k9veE*+gM{?zJG1{h{7z1yKN/?]#F@Mp@",
    "QC?<OdG7yJ%fB5/Dr(o]a^N(Mw[{HoNuUI:&.7LCJYDHTvY.C-sGftixiI2Rj0aAliQJvcW@Om[CK!}BRJ:?2xp/Q[3qK4*IIwba^QeZ@PqdKOz1m*Pat]A$",
    "-gHLZ4[q=:z1&}RVyn{1o[d3KvTId$>8:9TKbxXDH<:#){PsNC?[WNP(}9zRFb:rLzd-U!>m+BE1nWNfbeQeUT6JHQS4(&vh[8gqg[t=%[>s2YJ:K}W5Y5Sk",
    "zG?p}k:Go]3Cp&&x934Vd9nEjE{R7FY#4l2F(YC>4S$UJx!IfK66vQCBi3[Y<tP7dJe!1byR^NSomf!BC>inJ3BUfi?LX/e1<DL*F9@8>3Jpt>[x{@n+)Y[M",
    "SY{pCD0tvHg=]3Q3z@bPr(k:h&c=Wo^nU][0F]*><Fj6P}P+dwWG38!IJi1K&x7mx1.&.Y499XQR==6wydXA6Gx6b.+27i#r3oNPzzpS%Y$^tZh?]QA9CoJb",
    "+2v/1z1FVNZ?:*i(r>4@XTf@mUoc^)U}%YotS3*bKJt:(.mD#sJGP7=2ALEZCu<Ej=cW0[&sz[i*qC:N/bHlb]NQU58QqFC2s*2orGX).MB+7?^Fimjr5F(R",
    "h-WnwE+C<QuIYCpoia.^L9Qz#=@lFCPxDRJtl%M.Ad?z$0@vhqX{dem&kw^zy8VwQ/NmMgx@Q9}5Tklpw86<K7XFgeO6l+XGZ)6o=w*4.7.pCaTuEo{2goEF",
    "Z-K*}j-}oi3IO)yEQnLK9*9tRHC]kY?ptswvbR*kt/A-i>!o8x@^i/%C:$Y8VTm/E[uA!Vu@W9e3q0X5-gM)zT1q#j{Ol-Dib&8{8ba4u7Uj@?y@J9hr0eCn",
    "0Lt<loW2s@Fsi6CoRboF)d>niZHYfPZE7#B2$cQkjeeU:J@)[fcq#qTeN(!j*HG[4BJN*bFJRB-=Ch@sVb#0yl7:>ALI6niX9$y:[B2OC-U-@![Q<Fj1MH}^",
    ":N3ruGuZxH7<{y8:]Q8J5e-&QgF/ju7Glm=3($CIpZ*^p%1Fbp?/}uqB8$T}Ob588lI5#!jRbt}9qUlDf{Zts7GSodRDd5wj{&wxWe0DX+!2U7ToeZRaykl!",
    "/v5J?I(grW4X@$dj#0-x}+uS?cvK<no$q$Eao[RtnrXMF?VxR!Anwf]rAr<)qne?H81*ZgduH&^RiDJ8N7H&M.mwgRYg+UY6G?:LSHAvJ}NfEBa<e3vXIxB>",
    "^HR=/irpL1kuRv?oN3rpZm&-b=#b&?mX9=mp79=5)NL>FNI1N135b^uj4WzUFFu10Of]+KRWT:jpi0NV5QC?PlI5OuxOB6#96u2ZE*rYHGbguF6D?n%m@@/U",
    "Jc-1Ro:pq/:w-J9Bx&Ft23Ybc3xhRl{@MV52HdS@fxU=WF$Ep(R)GRcB[.V+PZAo*4AK*2r)fyc4jH-Vo0nHq={nN4M-j(Jn$y[1ws?Lx.>t#u17yucTbW<]",
    "D&eBJcM.Ac!yoYukDg$^ypaJWAu<6jiQ.Vt()L/G8FXG0}x:D%qWo6Z@iv8mQ6GLquntv%/?Yqe)EU&>>UUfM.><)fKM*<5so0:63?[AdMQa#{MWUIYJ@[wM",
    "XYrEuR.Unw(mpyWWn&H5c]sNRc*8r/)dtAYb#iE:?Il@c)U[%Pg$rQp=Jq&gj@m4pme}!tu@!<(ha-i+R@@2le6Wrx--MLV{6)3}e6ABjO=ksM&:JmMIHAW&",
    "[4?Vxj3SLb=wCw0a2O4yf$25EnpCCbfe#ZMqzdcTqyG9P7!L7GIV9urj{NbVt0vdY)&0EMr]8&7OzWeHtQ/FEcvqG?B%JVzsXA6K52UQ4BG-.w9*0E#>t%35",
    "eI?*[StPUkV^0h]Iwqr>5}y*gp9oX[d/jWwiXgBrBeVjg[wiWQ[yP&}U#MrphDdG2c?ws3)rH*nELhy189Dkg8qfcdjGhardi{=?rD)L4W&&dyud7QCd^7?<",
    "dY[GqJROlHo)[[*WC0G2qmsOYUel(Ivq+qxQybzP[qgGh=HaXf^J&8#CZHtk(+caMDZ]I0HlHe.0=yGO%arJ[rwQk^Cnt5!Mdqjgo2DBpZ(ghD9-ib&pvE!m",
    "<U8!Un:<j).9DrFCEwZ3pu4)/3-((t36&tMGwDW?=}?j$/42L)[><>bKP%oLW>/${kGyeufZB0In<=98dC/{B*.UjtG{IiHsKw?3K&Jpb7R[]!+r8^>rS8>a",
    ")9k(Y+T.Il+*SQAqK2t{BV8y?3)ale!-^E*sK4n$>%dz4<G{yxB]tRXL)HV}UJ*6OB6{uB!M}A@oGr..ck^H@QiXzV@40$@[{zmlXw]WKUM2wmizaF$-T!G$",
    "CH&+uAFIt](oS9NKn?{IOn$v:+/J6NTY6Z1:dve[O7WbYzL9^J]^:/zpT6[BACPl2A..U1R6h4R)FZ)d.5M<-h9Fh(TJv7b492tl%jlu/ZCU$#+3VkR{+FO/",
    "0NrixR2V[5B%$NcW1HTkYqc!MJx=0Vdem&c:Xd1O.8PPrD0)eawt+ym=81iX-k<7Su:X>XA.4o}%3g#cow+&z)Jmo&5>Yc:p?m)a*uhAA%j@DUnw:kh1?7?1",
    "7d?x#zdS233fs9BITOUV:S:9Ra9)6*@c:jsC:PR}xVcGwhQsh?w[p+0?V?Y^aUNmq=+W9Yq5@]r2VL.W8Bh5guD?*MvV@/1i!Nso&zcj-cW1P$qun(p!](AK",
    "RO?tH?-#Kpn4C&a6%S8p[VAl$3lFJ=gW{9(9N5P}ukMyN8lz#=(>FVFqR$rcK!0[EqSaGrkKKV<zH:KmRZyI%jFhTMuJjzZz7tuLi)Q}^qSXa8<%@pfE#!6m",
    "lQBwA<-WK7ZosJwzU*Rv!u*}XqL<cyfJx>*=HT508-ZC@S^TeH.Dail:T8McXllQ8jjk=!HwN1ymn{C07YvXsMaRep3$$ZiMii3bbeH5oofC&9>ORSmy<MtB",
    "@%SYmLfo<XjCRL9n>:8PbLDJRW{kKCyaLOgKV&gk4R?W/)C^ro7{Qv]h2PZ/(Ku$JkC$kIWZ&vIU/bbNZBzKT}}q)jG$R:qzQGS%}3j0liM2Q0y/V[42e*eE",
    "3$y2D@-{.oi#%eow7O[MD!#LqI.RbG@z<dG/+k-8786$?}f@hY+i3STDR#@wkdyMILg{EYcD/LyR3aU8ZoDCE:x3.FhhsAIz&qNwM9E:}VsjJSeyO&tE)R%Q",
    "HBr1pP6]F!d>[lsV}2>[zJ<rX8]e}TRi<96nT8cy0QU6EgPfsUWQTqGxvbr8BwJ)Q.l*$bq#E7Fvm{F[h]u0NQ}#RPoVJ6Hm0MxC&=w=e6[0iuBM3f5?Qf=e",
    "M/@6sJ:^cm{MN[{w*Ugc(%v+2DsKMbYS([Ljq.B:j(@0^wfb+X=i2eGWybou8^#AKIUc@19Q)kxxi58I)/MI6:mN?M1-8-[Rzn-CV4zJIr]!NeUzPg#M1MPX",
    "X]amm0.2Q?pOP)sPl5QbQ7mG:c}6o7zF#krRT/7UK!ojx(2a<#+jf^g2U#zQRlANwap=$/V8)p#NIf{2sMtg?G&0-*WYe$Jia/f)C@-*.W>LCCE.m[)r(&S6",
    "K4.j(h<^r&Wu2!!.i<W+m/Rzp(erRus7iNh}!NRstym^9wV(C9%5ln/WMLS#hP9)vcWHM]@8pH:AI.f[pJ&n}M[w3{JcF#YavP<zACorxshF=rK{6J{[qR>Q",
    "v9RjA/X7#iA%L]=9?(IwJ@tnKyN:F:P#*(&zEQeUCW{EnGp1ERPg>1CJl%+CCTo(}2Y[:XI!z0k-V>}Jf9da&gDtVe+-hB:0=F)3aLaoGjxBCG.&0BMoEmyT",
    "v1a#J:S&OlXXEd)x[yZqEPvF:t<sk]1xKunhI74-0N=ZH2i@h!n$F=B2T66pEvyUwgViuy}4T-C3>nEf?Ujsk^T9D{Uxv.R4-yHeRPeM@jc.j{W>k>:O%WFZ",
    "dB5aUj4R*9PL91TB}}]4X]?1)8C-Zk=*9i6>#mWhHnd-IH4wGEpAe{z@ANag^rV81f<C!(Ob/d6p5UhnEXP?k!:Rsf}zNl8C9}UCTxY{L=mM)a1{h[xYow/]",
    "V#eHG*Jrc0cI7g/Rl#T^TpK6[n+3ZL:tyY71LwLWu(JS-hj(OQ4jisI}jz{wRR/j1EaAzmds)=fx8/$u*Pks&F]b)5mqR8RoY&z)egzg*N*3A!2MDxjpYz8R",
    "!bttywu&/^6uf4+>cM2lSO3nLt^FXVQ4O[?:W!oD^o>U1(Mg#f}e0G>:+zGu&RX+9H-}q4YRVe}N@mnu.8pVmOr<4GLEW]7AKYQw@m*(rnOH$vM%b+v{8E3!",
    "+!{ZUpziXsUk!kXQDyYv-B*tuz>e#^g+Fj9pZ:6HE?aXY6u]+QB(Kb$-t+q@4+!VwB#Eg]3sl{G2+v]eqNdE1!SD/RA:ckJdS=^!7I{76(Dei*mkX8g&4R7g",
    "NX-8r6JO&QJsn@m<-yPxRV8f[CUyhHjF}2^bL^7GAT4w@Gyga@sjzWaHK@hfr<#s.LF.D9AMU88dMXtOEJb$rkSHGIkKK5*g%$CV@c7ApN@ivf<w6^eiX]Tz",
    "/.PH-[ijT%b)=@jYdkihbU<jRK)AIdM+Hga^UV(K40:<zGd>m0!cQu)AxbD9A}AQzRj$m<R<jQoy4Zxe1!K.RMUPfLla{4-rNFQ.9f=Wulmon{1hOn6OWj38",
    "u<v)>}WOdA-dNeMP)=[GqJ0OYgeYwevxg9rfx@iqgQ@0mHnH}XgksY7->K@Mu.Q=vi}yDpf/.fuB-w^@MCkw(HG&gfub([r7vRK:JK8u5P+{%-V0AF=VDUsW",
    "X6]OKyDnu8KVAghG2Ycxn7m{yLI/8zXEOt&lWt]1)ryV5os$.&VZsXbjhN{Rc4(4#cPL-Hu.xotMBovo]ZCR6w^ebstZGe-C}eQzcWReX5rMZXt=lWw(-.Ns",
    "2f4B}Wf^3cZl-{g&gveqRTz@/Cy]8DQ!oLRf6q}cr5qY6HdTx-9^<?2mm*6:]^S7hzCSf%s96/t+Dsq9FkMdrALAz&K$cqDYoP8->1c)vaq5TIloboLFjjpt",
    "uEWx&(:Dz!pol+aRiva6GzmRLqOhNy(848Aq*1ghV1!#?H$Si(@z7@cfM9.ma*0>-V>zV#syqn4(-T@cp=8TxO7yOn4Tn+6[5cHM!TNVnHAD6&)M[)-/ebl=",
    "B8XbQ[zRjQtY5TaVy0pis3kKFOij6REGhQTaH!rTBXMMc^y#%^Ve+n?%0xaxNgNp0L2vt(N]28BFOxwddr*w})G-dU68<=)Cf{Q8z58jqK4&cJxQLl$xymj]",
    "PR2{PT/4P+8)ttG+iO<p-h*kDdbfAIc<#8hyr.lVrw9DI=olRAFajr?7Dj(2^h/^yl/CN.>Pj=(@yeX@mB5go+y#jHUcGXU^>c>q=C>C?D4lV+4y/CwGXx-?",
    "+4vijVKj*&22:auUyxx@WuUMa*54b&>hqQuHVVZr7YeyVew*ifeEh.t>nt(LLx6Mrw{K!ah<H.$*SW]g8*$DhP&XVIULy)lxOT*42la0Ul{lPPwpOlXSgq+p",
    "4>LMiqCx]6DNCcxT$hz(d$DUQRgd{@iRJat?$S!1Z#D^lti+YnZ73XhK.e7ngIvW@[KQxEA@l8EVh[%O4!4mQW1<T#WZyD*.43=cgV@Yl*n-)iQ0)k>vldjB",
    "r(ZY--I)Y+d-wisJMAL7*apU5e>Z$5Nld</ez0QaQGqiNxek}fhG]7rf&1}tX0w35nu:DUk7F+0/^WuaqJvx[::#4Eh8uqa>JiGF6o!#Fd$j}uEHPjhNrdH2",
    "D(%o77KiIb[5&W7U&=4}X6MSX!X48+?d6#gbSLqQ*w6?sD]q8]F?zuM4$5}Rgg}?Hv/gVzYpb4J-98Mz1$SJB<m@JQfQrrTH0OdO?pgr&*#i@Q2A#1i7SZRj",
    "S$o2>pD>C?u0C!ycb%hGo>E<-+Cx7SEnT0P)2YuI{.3D(hj.T1j&D56YKHs4M8i5@K@Jc%-II!bj6U@/uYTlrbD0JF7PzDVwyNgijuWXNl<AJ.4SZfOUv]S&",
    ">#KNmpj8?z?sA:XR3)RX[3E6)A$@NTe5OcQQXrc2GWeuP*g*XiK>u7krz&kp&28Y?F{YxHHlPHYio[M5-RIdB!VT6Wx8uj&OrE=Kuzc-n1oa>h1:4RZe+%r!",
    "^]rBA6p>fTDjadK(Ip(=8c@.(+wjV(J?cBvEK/*B1Y{mPODC[OR@r>c[3k8m%jf&oYZG&a)M:!JGfLdYa$4.xiQzhr4PT{/uHO@2M*g^H=oVxMU7c4J)alKJ",
    "c)}zx6hUU<MLlGp(CvD0M(CD.9r@G26XDUbYzJ8WZNLe2?%@SC3]y5=N}i87o=JS)Cn%8gZ&Ff1Pf9/KV%w<h9$DD$IHYB=%3<0[l[==xiurp$lb.T!-erZg",
    "jEU$MmG+}EZ}LhSO:IJ]B7)<^&$N<ryQt0hV4.Lbu-j:OC]Qq/t:=$Xvl9}::d3IpTec8>(BStlC?k^n(g-7xs@qdf7:Ki79@mt@9WSz)l{wG[r3cL?2gT4/",
    "h[w%GUq(LGE/KG*p.d*]v^X=ZsL.&GrH[XFQ>R4CGD-Fs?(:#n9&pZ.CwYEg+P(uOkzs*hnMBEd=NS(cjz0Sz?M]4F!m0R:VsXv7q5CZYLHu:a?iF-/>]pbg",
    "-#g>-S>?]}Mgg[}YPVz&1a2Xs^]2X-/u^+=}4P:*On6EN>{o5SvTekOt$fbI?J#Q8TPVxq6>R76RNCE}D!7g*f%?QX-AiP!9J+hVI{@dNm7)dvXA0(#T5z>]",
    "5GloZUsuF6:wjR)d/xIzPD-4*x4(GYCqA9g}bj@mO-*voL8xyn[LRX?9he[d2t}p&c{n.+f$MM^Q>SnKAZwC>F}wb}!(*T$VkWfjzXbZZSH3OC7qb}e^L20%",
    "uT/}&0K[cjBM*N^ViFI%TY>?NiuAu[0tY.f0H90VW/xSs3V%8I!zNu&KmQBCjv3KH6q]?%(nVw@4$KC!Hpq[v4w>8mFTrAb/NYyAPz9@TwtgAl<Oqc@iS[fL",
    "->mKd]Cq:ThekH+XIdrQDSy>K[N[pu+CWEAKtf>Zosu7(88kBO3JkE5Erx^msm=aekkdJqlu5pJph}{+c%Ao66EVzdyK(Eu2QcX(IKcU(qOoHNCxXlW5s-.(",
    "UadU&B[UX@=?C=a3S0xw*<r(aNkF^EgKB<*[hG<[I{KZ9S46G#enNAB%hXGq44QulZr]/{wtOvr-(FOP}W(1vXoptzBPucGmohLFD]/x{e}[CTrZ&V{s=z9T",
    "(hT^k2IQ)8kH^.LR!M=Z&fbX)S{Mc]gZ<V+7jK{TW.rMIkqRIg1*N0+90KTIQlnE[}0Xx/1kx#q=:8Nc4!ztDb]%eE!sl=Hn5EZF^FIC!*[6pLB&rs:<2GhG",
    "D)FxYwL:y6P.$r+X/mKi<6Mgih&GvNd?K:!8>z-/T=SY$/xEFRZ8bV<n$iR[q@<5zoc%@RK5TcBh[pMi&lXdI^GXa$idBlKTlSPQ}8AY)U2eMM16l^[]D}o@",
    "qiDUk.w[4Mn5[tD?m1Rx5Q#2=AKG[{!&#%dqh:/I&7:)x{O)<2)(:BME?j?)!nX>6uHUSiRP9:#rOuh$(*N3qWYoJeT#V!A<+1h-4C*YdmO&*<?BKL&jc9s$",
    "FK=32M&9jf:W=jI?hF}P2L7h=*Df>kf6zq>wy+WiUw=7HYBrRXdd^lPEANoc0.mk]9U%#quz@1$AcBgZaBNJW{+7qa0%-^.ke]Q:qS7-5Xg9AgbaGKxY<A.c",
    "4!ypD3!s4NqYikR89NI!p3BQFFu9<{z@+}2IWxGid?ff#NH!@PK5Zo?:.S.IBmI-bJq}4/K=cfGv5M-tVkqemwI%dxNxwa%mDPl#HSZOx[N*)l^N0rN}^.kD",
    "V[Is{i.dihvz}.%p)TvWZ.pM$sj2oRjGXWi[GAX8kdT{!wR4lNSEhGrt%JMv&GFT4fjhH}ZQfiu2aJ:RuerjEd=t]dTH$Ee@+.BEjV@YOq/w[q%dn3aLD.#b",
    "]3jtyYG>n3JMuO/xNAFv&zapcv+9R3{P+8-YJZArrK[fujP*BZ5tb^qEEqUA:{()[L%qD/ft+1oS2O6Xq0#psxTBiIF5NB</*8VWXvi#62->c3=tDnhQ<Mcy",
    "B(MR14>.a7nM4U6@aOi@id.9Mr!j@?rPJ^IKvN}@vEW7+2hmbTJPb8#)J2v70>n!L/4#$.Uyu6@KiC+ehOA>O8!OznbU(fOQ+:3Pu/E$SRNC*9%6(GX1*Nx+",
    "&C3u<mns@O{Xo7Q<8(f:A!YQ@e>1c*{<p=d[YUxyQ8R%X0Sp)Xp-{oJn{jcG&S5}#s[x*M!$OWXumvjNaLuh8Ka@jnFUQb4ZrzsEY:5ebs.(k?(E.%oS:@])",
    "uoA.m=LJ9dOq*lrL>ic@q-?*{al>!26I!stxeH[s>C0Mu?}rvK6HIt7L4jNwCxf0lNBP0%{pOk]D&L{eLm{i&62o}!XkaFpW<tWtPzRCod2#qeJ9puks$XBu",
    "](IbV!lv:h!!C9NNH$43XU2Wak-quRmh@:f[[xdW-L<cGT3}jx85)P#kg4yfpl5dz}W8{8OSJyQK9M<CE6^*wpZjd:9wQXNMF$:qt{HkTQ8-s<WOAV)^0c}/",
    "3TILR5XjoLnYQsscYCqeKRI!8D4f[2r{+qGTqUaCyqP^^J.ZHG8%3X>9An3K{LTy[Na#lpI*PG^o7$2vV+U4oC<9rda^t-#>y{L{AjSH!Wwi(?c&hafFo!:J",
    "F7NgIHr&VZUIX>5?u?J+xgkWpkT>TbDn)ws)j]QEpy>Ylsm@sP&=CzT7JS-<bNqG:u?OC2C&%ES&6bzBt?a7@Wmk1+25T^QM<SMBTzi:O@fdvX>T4Wu1Q=:4",
    "%6&[@Vzf!(ATwf-]}tK6L=OmgD1&W6c1)g5UQRl?ANVd?&TkmSXCh7pe^%}[1:<<Ows1X]lm.piTE{}*VM-AfnPCV9eIBv91)$qU7[)$+5hNGSLSUY%}LH6^",
    "1G>0eSxo9N1h%1.H/I]P.{r3m]..f$:p?%Q:<:t!nIEV}5mbuqAH%}vbb#fFm*)>9*c+zs<?f1FK(eu7^0S0G%fvCN{Q0Diw-hUUJ&5ZVMtfqNP3cD:TtMbA",
    ".fVY)@p39P6A$wEKRV8SiXBfcL#CtY+r%yjR</!qu/!fKTJ[hbrJ<sHBWw^61226iCe4k6>:]3cx^RrBHpTyrc*n++vqvWS]%[FD1.v/#z!y9)Jw-=fOwl4)",
    "amoH?gWol/p1wal!RZl^YOxAhGV*kOj/9H#*DDije[P-d4JKML>5flP3ON#nqm-xG7NJO=5oIKPkhPvTPF[3axoIIJFj$/2W^^X)F&0Ym<i{F%o0)A/c-Rp9",
    "y$+^dAAUH]1uuko?^Z$e[^n:r.1Vl0ihuH7Yssb*^P.=r+AZ3/i&Rplyu&}0*3g2]&u#nyS:)sN:*UJi{9T#Q{e{]ifyr@UwT^M.j]tXf-C4czjr%xz^tl]e",
    "&wlbJtwt/Eu{ulsdVHY6S9ae+WzK5ySiR*0^<6p2QJ}!(RcZ-4p-sXTO.#KCDn<&.W#-WNw>C.ddDn#6dxVdtmzbe/bc)e>/7cS!QEwNn@J7v}2+0[dCCX8n",
    "J8..T7cE3L?e!qv[+mec8OsC.(aVZybvfS=]mV2w4v)tMganBKJua>Ht0py$pE:^Qh8():o8t4yDIf6hUv3Oni]0FN7yifx/zk5+&/H9n9{p2yK<mT<NkmTc",
    "n7zT5<dZ.aQ1r$W>I&BS]Oj[DjcEkfEk#sGlV>k}^cKLF/hLWzWaZ4%]S)E3q<y->zW8J?*CA@?tefgx&7ZOgTXfSUOQHm[7XND<n25(CObtUi)j&f]rW[Dp",
    "5/b(qEn7.NiQR^kDSY53UtVFKfglSbaM0TW0c^3<]cQNechV3UuFp<G=H5*BK6IBxZTwXu<glNqLyws!=wF=RPjZMt=scz<?:E9Q!/ZH9LAi#+l.IKVAb6d^",
    "R^0!WV+&gjCjez*}2&+?<fQda:L0aZ^y+P+dMgSnv)8EAL3t69=X6ka[ZTM.s:?zDpK^kx/nhu2gNBDcUS0}Ki[Knsx7l5%=AS=ZOPTf7SO@y)KifAz:<x.W",
    "o&C}*8sC/]<?nx:se*isE:w22^GKJFfAbzuH$M*/{VmhK)<u8:<z=}UOA-GWAJ!0nSDf*gnh7(0S1y.ooA$<T!jTWLje&]JBV9>6Znd&ed?0%)lqCSljAS?I",
    "}X#I7tCXE^e0y9@DRu4-e)*cfPJ9SbFitl4?k[xvAm@td(}:#LDsK:n(?6*vr=EAebyn(yuDp4m2S?5nRsh!Xr$:a=/vrh<wvlLabqMvUb@i}Pr<*$.d+71U",
    "xovzvthUyzcWZ[dj*j>!S:8oTVx:s@UuWa!0H@xRjxYK+AiC:Y+/ba(O1WC8>ODpsF26T6mT&lrmUbh6<tAs59pOArW35bfmF=1n!}7U@L=9O:%cR:-vYs[D",
    "15wt>(W-&cGT-A2.hm&gY-7<){{:JW1Q.f<nlmk$iCv{K[w%v<4]6ltX3py7YrbZ?>p$PIxKBThrHg9]<2jFP1rrk5StZ:X&D^OV[6TN2Ss-tVDJi[p9cEY+",
    "i[1[-JhjI]){LIJI1qXUYOb(jC!->HhANU<6r4PW{%-E7oqc&^G!GbFOixg#fLuks.s8x/6ccr:xp3fDr?vX#yzV^kW]t)QV-UQ?Bsk:M()X}@v=oOu>g}9h",
    "!+TsGzd^#*s!/d6!}3o7LW]:3s:rDq=r9f9uyYI%uR[nDk%9+ywFU.T&5TV)Ul4G6hs/>m36xxOhV^]EaQv9AJPsI}35XTADaw^2R7LR3S+(!v2ga9/mQ$Kp",
    "kJ80wddlHX!UvZ)qnYg:)ST#Yt#.mAyy.a<C#Dx[f+w7Lba(=ucM]./0mdXJugrJ9+lzi*XY#LT&cSwq5y5arj0Q4(1-([6){)oyL)m2+j9YaSzE.LL/Xzm.",
    "^(Z^LPx3z[F&yXFL=y-4[JoBg}Cj)-S#RUPZP*LzZOrc(}X1jL=^ehkHMK@VUBVpP]-&V#zwR<(SPJXwg>fgn<MS3oWHN=M+AqqHiT@KHbKzNQurNOQ&ZT2#",
    "{Sx0!PHlOK>!P<?w76}n4#[oom#}V2?(Skn{rx?K0K.nho3/1z2txfd}we/*cb/nzS{i.6u6A!SD:>-{nrl=5kt.GN[E^YVItQS6!/gxJ}m1gPeauK6-[fnP",
    "kJ!wvG}*96Y?*Gih=Mt2:zlaB7Gq<UU23$#^@LlS5ugQV*Mxj5o7=6}swHDKLp>vqHqyQP={0qs{V${Bd5Oz9DIz&ASDv&#OBe6Wr2Vk<M^=QWH0=(5@(hQi",
    "B2}]$=h8jW:R5NT!cqp3ywk}8gPcWwprYuV{W9Q$3Ge1j}+jhF{U@<0ERNZEcyW4dkkmJHde?OI]1LfkhI$Cf&q{gD1WlZX]jwi^i.o8LT+nNIG2]{9o4(U:",
    ">{%1gUyKiM(oJa[6k7b0sJ60-!r1$S.g7D(6Wj5Z08iGyGWsEe6{*^?riC%8kC-yR!ExVeb!ZV](O1Ds/a)$o/isFSe}8afXW[lM6qZ&nB1Ltzux}{s!&>N%",
    ".s)dXpSqJ=Eh5sMosJ#2Te-[nd+RiPphnDXBZ08R]L.SAp>oE.cM5)Z(@lA/c^AUdEr28!Rn[@=K@9op@yJ=UF!o^UON!kRb[54Za5wErkv}??&zwce/LJVs",
    "GI+]G[zE%g2hL-5Xis8aRm9%2p9eH)YW!0qw-v%a1@4[/Kf<SBW6U>-g*QvnfvdV/Oqjbdpqns6yCe}fXH5^GOPGKlIlU?zT9yXB]fYaFhnoakr4pB)gaU#V",
    "PM}hBEs}#oQJWm:Gu-cEyUzJZo=Z/WNdQ#mWYDY!oH!nCh=@OE+F%&Q--gBobH(vx2/N8ph)}REni2a7rG6GQSo]97OFydaSOSVczKGeO^7Eyd1>g+k[!b0L",
    "r&A=CRC-5}2rQsP^W(wjHEiI.fJwwTRsuqvEV>f$@2i.n>=D?jrBI^7G4BJ:jJom@}6k0fR?h%exZt}5+g3*z.l(lkF5P@*Hvp/V?<:D=mw}G7LvuIWHrm1q",
    "F.=S=0i>&PAR7$N}I3&::Tmkt+-^=rMb&woYBbOJR(W/BD<a#?!v-tvG70S$6f:tPubDyFA--l>vLygxwr>@kANW}iRaT?&pnkfHHs*ylL3V(ki]7NM%a9^p",
    "St{l7@#*XID7dXl7dPD&[>x1Ge?:YgaK3/?we0>Oi2#0@vX*1j!35bH}Qiy@s^<:Q(L?akLpL&+[+PDVkn6#FP.bY@Yj[g#[IWXoTrd6W:?QQ#7GtD59?-u5",
    "mvtrE<U@dYsWZFZ@dApakLiK=L6(e{ht{@&Z@MyN@i#4kS&}p4u^F+O3(!!njn50->!zu@Aj-y@w+!DR)8A7)98t@2c5!R96znv+j&TW)i!CFvt{*-&17&.%",
    "r[CZK?ghBR[pw7h)n2:^k@-GAe(i&4Z90tSe=kQE[e7=TlV=kSlIZukmx&xDidBl=-][cTL%O-pERbH{CPj8<5q@&q0SidJ{LKdiF@nO-VvxPXQbXzA+9/*D",
    "Cvj{m:JmOiwP/kffZ>JrkPKEQ%fHY7<&M:m@#f5C6&<CapqdYNm:#Dt/l/:!.L@U]Pcy=/)Q-5<=@=<M<>iK>.!yn.kUi4zR(a-YUe$l]JOH-=>Dg1<!{&n5",
    "zJ96G&jtbY]sm7}T::q[yxuR#F9G4rYXqa:38%pRB)cB-*>TEbcSp=ke%x$NYhmj!@*6X&dhM$Ko<cpz3AcdqI^2vZgM87!/J1Z2:s1:C=FZtWzY9wv:cw9Q",
    "@MEE4ZWQ%/po@B}Mx^-0]4l9[}:BOI[SDUd^1a3g*!%rr/@a4X}cAEHE6RtNlx8w}+t>HsEK!jX/rQN+mT.a%TMF#j+u#+Civ2vCqh0xtpa=<yPtJKS8l)IE",
    "a$xv%r-jAE}S2P23NTTs=lg(YEd7k$Se:&IKWmPJ@2}omNkJaph*t[2(0IQ)IMMAZF!9}hkwmC-+Cqz]j(aQDm9r3J]aCb:PJm*a1yaHcbyPtW=?Uv=zG5E!",
    "-i5V4SjeXcW2)o{{tQL?75<gq=Q{}[&oww(Q]@!9P)Blw=nvHt4hT@9iwduDV+a<E(@9XknpjvU>kS[FwuU-t!Jr0aOFFUp+EQjVxUB7<i]A3ll8?udxVtP}",
    "J#{%X@D41t}pBw/SLg4q7%uH^n6bYGF4h4HdLKN+hU]doVP&>Uw.DG$e-VV}KsO)l!ZKJG?H&))JYV.ks#yhr]WuU@mJz}Ld*Eua@S-<XM6vBnIR}{{]I*cF",
    "F1P8jGo]evsWtR0nS*VxF0Rv+ov811Sv:CryD+h:[:#2uzYPxl/A^$FnI-t^Hn#9t=15S%ldwENRtc01MFVWPdY*LOS?b>LY^1tmfz^4q4YK7cQ<nv2thB)/",
    "H99$3EQ/ptx%-^Gvp&:d26bab[=!6bY#L^6!<E6Q(M!dm8-.%l[58D@ZOJqiB=6I/9&VP{=8uYt.%GLn+%1Ub]HtW93!nxwfU4vL{gJ@tARz>>yvuTXT>9xJ",
    "/UD.:Q?uNGOo0IV1A=yKf6xqgPVrn)CpCWidK3e=d%A3&^KD@+{$c/.!OK/:[vbbFQJ-Nzru0s(+=@UF!VD*JS*uXAvS+e%+o:@=@B@.nh%X=qOLI]yFia{5",
    "qD:m1X[YIv(DgpkRc)%xY?fjQ}C*vr^nFKVl+-=(p08OQ<8i*uL<2O?^}*5=N[2ah0uai+BQ@I3++]yWXJ7EJyylqGkk^$5KB<^P%i7qS?#MBE:z92bXVz<y",
    "TdjC0OBU2]jYRhOzgqZH7cG)s>)rAUF99RQwYLc:56KarrY^ZH.:)DpMxQj#7$Jq*+4<-#?F^Jet@]3:phX]A&mn>gt@ZiJSKn7cdH7S{?vp#<+i]:tkCyKL",
    "h:uFlcTd-0Ap:jU}zKs}1PlCHNGp5J2.7FpV2}O0.<LmXAN8&#{++n5JoDSk7w9Y%aTdW/<sQT2&jOe[r+>u}4SNApeBJoSB(%#m=E{1$7f?k-{9:&?4#]gL",
    ".57X*Lb=p]Rg1G>+xtOSp87=Z5J-)3bYz&5!e[1y{g*>.Ghc$-4Wy#{Y&s7]p}SG/7Kb!icH$B..Hw-O61C*-]T=T/R?m[XvUJ.imSQ4mt{=E5^<V$PH9[@-",
    "1VL}S!1LY>kXy8EaaX#R.}f+ED**0]9VhP+=A6Y3DUTWhL?$u1{VobV2LfuWi.zoDf(v#>wd>f?fegx(>Niv53WKeBIDy3!hV[LWF$BvN*3aD2!9G8nDy!-x",
    "Hf#zM{:[c*^Y0WL0mvC)>k7:DQO=JBTOJQq.wKomjhxG3&JzReN:4wVJL7HauBT>Z}oeoL4u.!B+y-%t-Kz/+6N7gI38sG9Feh5+T=W6?BI1F8>d-%5!ic>B",
    "+bYc%Bdf[/AikKoKHqR3<$n4Uo>Pz2W2AO}NYU=UdfmRcI!Dwr!h>]DDU0XUAsm/]lvP8auEA=4/uG3Z<!pKgmQ1dum7ePmrHN)l8SlKjO[ypGHmG}39cc5C",
    "=PhN0Db#xQ+7EJ?&)3+V4:}SshVY5C)TUlmeN]X>zfIa)(Z/b*}2LnowN?i*(!.T?]{gErrf!Oasm$20=oA=EPLPJbL!9Ew)UcpW29Yn:JG@4]*L&O$o7>yA",
    "dAx{4KBfuXQPW>)Q9*B*bmPyh]y.6Y@Wk8/u^#^Bjh6-$S]Pgu!zz>}[SD$=Tn51nOVQ/xefJ.PtW5OOM^/5iLra8F?SUt]+qmR@*3USgXSr}Jddmxp6M^]b",
    "ZV*JP!=aby}:8Jw-p%>Y@TFGPhzG8PNW43!-ZX5Zit4=oA9r9dU-YHa+t{yQi{A{pRsgf*a6B(a?M?t4PmXIulcS%?-X]%{M.dn}rNDp$7N2OwL)p>:KM)K5",
    "!&Abb{g8]7w^SxNT:cHpm#[..rF)E(&g5Qe6RPQCP0y$7(7Jrm7Ikb9]PAWfMWJf[VCQKNn<0j6i!-PAY{c]>XScmz8BMt2WHv[(X>j]u.Heueksg7^1nzUy",
    "F]>7zKIqB@eK8VDr+hGkIdD&fd[D6N2J.g(^W+M5q]#[Mt:%hx2>xEGkFK$smdzO@sKdq{T[R.b{1$!^<@ZQU4:C:jlW33/J4LWeM+6.y^e%6OXrUD=HM@c&",
    ".Zzbm!{jfHp#O{4QL4%P{-fq7ZiaPPk51%aE)mUEj<nx2V:.*M!di]v[e!09wVzu0u=(Fd!CviEFvuf.2y!KzQ]Hz>SJSq8@*/in+kWmDA*I$*?DP#tqBajE",
    "Pjl1t^=)=pfZjk^lJpIsVu>/fDnxZ5@D4*<1p6$FYf3Wuvj=7oX9y>^}81W&cRY-xZ9AGETHdf!5bH[xFWE]Qp}{h4T-Ey$]&c6OT*GbS8aN#.EF2:+XVR}k",
    ")<H]Zt?M{&yi!?9@{W{J]3*kxQGRz[dZarb+bM4g4sAKc7NlvEh0Bzz8X*tZq^R0@{/8?#!1vM2fn3h.uK(GRa7V*Ar5W.uID7OIg>q)PkfMX5!X[K]F5K8o",
    "e:8k[YXtPumOuI{vZkn7Pi&l6cuc3nqY?Z![a7M1xFcf[obxEtyx!.eY&tlsKtI.d:r3:VMZTBfU#3jRNw):h3EeykGWz{l8O4n.}w{:ils0kP4AH:.ZJ{yR",
    "3.NO#!+%2oB()FP:zZf%9([Dkm.RNT{:m=*n.+9Yi)m@9lH33OExv$2sjqkZmLcR3NTcE}UioJ]zw!)goq8$mS]z@@t{Jnm*8)q[*c(XskiF:2iXL=3F>Td@",
    "JGAr:!H)KS^H/>q1g.H((3}/^]B22q{1scEK!lS<IwTgPZ=aQD{!*e@i]lKUVkDIGg9qeFivI=<7H/(BAp=nGB{jVHvN@fg[[wC{fg+<Ab2/a#r4zc1DajY$",
    "(:d06oiT?X.]+RH>?g8vM4Kt<hrGyk4oQ.CuzL<{7Ox=*.1d3+X/G>(eyWyb^jn^(fRRD0eRbjkkS0?GT965HsP^G(FChVwP.G8RD1fm?:d/xnY&.KtA-t9i",
    "ct1Bph}8Vy?=4e@XaLW/q#WfRwN#Nxe4)=u:6D}?dh>T!B&^Fspm!9Bw6]H%c5GjJZOUd3=fT#mAqrBnPt[w<c6SzM[]L8Ih<-=pL9tV}ry7]uxxfnhlK^qH",
    "<*9uHjs3pk(+&YG@d8WgUwU)+m*boWq%vU6chEicH]2>rfyOasbMU}>=hd#K]xrAZ:ntz2Ct?(6EF):I6Kw=hxjwwivo6->:J%o^r^O-6z>LKW0roLHC0py>",
    "o&-+V<OvNe8Ni?pul&(P4U4qMm=d-}O@(Y]*Rb4TtRgZ7Av1J>@x!K1Yx+g0s]Sl]IZ-c5Vcf[NkxS6mc)FHL!^ktHWGbLFpJ6&RLG7sYr$j0nZRYXDC%1sR",
    "0Y(tu^Cy:InnYUZZ-Ty^T!SwO?>5#5x81cX)C7-6-)b&(8Z1W[0(2WVD(YP2?>1r]!)iw9ivhduT-X6J@x[f7UxJ/0(:qdFEw+9qIbu<Q}h<VNG#M]e7P6h[",
    "vm]<nR3CywrzjZIYSM?TUF9W-!GGuoui=g:i<9a#H3AE1&XrIP[K95na[>q/e+T(]JP&wy.WeBwWZp&nu(Lpw.t?stQIhd32yo*q.1)($p(ZbHJ]Kk?yCtz^",
    "L7g*dXH]ZChq0xU!Umv?@<h7hd{q*+2P4G6Qib:#V-TRrIuU}S@F3ZheFdc1(J$<qmx.&Zr6-AZ5GeV(!N5n(s%!%+lFrUDcBs2#nJ9cV=l<t!6w@r.2Fuft",
    "SV+}I/l0vzObfOTb:]m/eTa<1AeL=?(P5)13C}&*NF?Hxo&*HQs}pM-kZ!e2SQJ1$tDOXnZeJUs*2.]AJoP}-OvTVURT!*E*$=T-d-Fnz?4ZQF}E/]lXasRM",
    "eCxC/A4#3..JZW+<eywh1hnaK9m0mm@P5E@Ge=TgoQzOprd&!NIgrxv}g91NZ+kws3YJu{&bCsR^MLJ#R^AQ[4G.8a&GEkW/>&.F<]nDanhUg&li162DJtwO",
    "hm]Q3<MnHsM[N%1J2n+rtOM7oCbP*yThNx.S-u)Pu/s7X[Czz2we8eJOv%.]}5]b7hMQyB7<O=yw!g=@TJvG$:5as})C@VBUV<MTWpPLqah73y{%t6.Di#{@",
    "Q{TMdz%p5AiuG5<a#*!P>$QJN@]AO}&<nf?[H})4^t-.0Uo@eC2^X>}-q8O6k@P#*mO&IWNs6K@0@jFjWBgy-A532]*K-5ZMIN2:R(Mck8=@m.}O84vSxT9(",
    "+7S/I>*A$:}g1u(6<:4xmd:Y-eb5g4AG=O5}.AHeto&wk=.GSNqZU5MEFG(dXoDyHJt+nhSz.Wlq6C]Zk8XpIn3)6>uvJ<2HO8T&*]{FJ(x($ie6m]f{$/+:",
    "Ki*=^:tH{]L+l8xi&#fN=QZmSdv$osO6&ONoS)v@aR?Hy]IZw815kMQ2$:$/([RNPE0kvPJ:{w-ZX#-kqc*Venab$!qcatWIKxFCf4@Vib(>I9!MF23g!*G9",
    "oM:NRep7$>>ivJtPMY[/(/g7:k}^utUcsoYf.>yHrG=ph@RdC[>#q&q/%=LNmdSl:HNpN6M:/+Zw[LYycHN:*(8d+6<Eqi2-m!0SQ+L0LKmS9#>bw/<ntkQU",
    "{lh-b<kxMzPOrIQLA&S.y[SurEi#]9zD]$j&2UG!u8/umPNTm^fD%B5Qs=@+:{g4o2B$C(k96F$LrXpiv/yNVc}i]TOv7D]GbcI25TXwl*xkfT1//MMWnNz!",
    "{pmdNsCV*fLE(7?]Y58[>Y^d5Ev2#wB>A(@]*C-u)LMjDwV5hV657R&CSd2v?$dxgH/pdyd+hHXv9akLpa+APcD<bOD1i{IMx[<}/nw]vy27x82evUw.P#da",
    "2e5$UJ>bT<DXmu*{Q!2+sBhX.WgmK)=IE6iXI^T.fz%l../KBJO@pz08Cg$UB^p$qr+n#W@./SCq({IU2yn2J*TC)2P1+Oi4wd4OB[hMf]T58Ff15:}R/l0z",
    "X@XZ7WPuLaYrWohAzsW2ng>{/l>$tDejsMQ8i&YCSyemn*sZr%=i}cex6hdQ^ri#juAmXUL/24k(/qBA0Z$=KU:?BAOyps(JI7+14w3-.(iZsAieCa[1(uV{",
    "(lnX}r2i={uE.Qq(^0784yi1jEBaQo!8ePa3:We^}vSrPO:itn]EX8ToyQdK^6}t=q+8cRuafSe7Fbe1^aEeEhb%I^]!Pt&(zlPa0yBxACPR!vhUzTSBKWZr",
    "*XDLB1p%&(K>adg5newM(-[:ndbTfrBD$D/MCp?zr8pYfiA$n>S#2w]JA1}gDjgTf@g@7/*DQkm+V:r18[g$.+u!HDGrn6Iup30C4W(ww<O@(/vqc61eLN*d",
    "PZmPc:#NoJ.!Ck<fZ+o?yn?r<@q[:>}IiJa8M9.2CsH{jwV7?0MPEn2c&8iFqG[>UD}nqb&?di][LOM.7GTh#9O<}}H?&PiUqE)cjk9zQ!hW)fm]i:}h<9nK",
    "-z]O7<qcbrlPCe%*$rOgwc3oE28wMX1u5s?Ov{hu+P17:RMfrsVif1y6dn<+D7bHWDtXGZhu/I&@gvE-NlqL>Rz<e-DRtIvEnV)^G$o[urLF1i=WE1%-nTy1",
    "&JyQ2KlJ&}*X2PQT53{(I9Cg!wFMq(Px(x9F:P?qbub>h<It(>J]sj5d[]>rY3c^jhovd2c^Y!d@x4T!^#lxT@ZMm)-A%ksCFOG-::G&iDOA]+g-A0R.@0Bl",
    "nh]Sh&(1TV)2e$SahKOuhVN^vt2VRAFC0o==Yv5ZoS]5I?<HH=L}./-Z)DTo[[(/Ysh<8t@Jk>0rf:PvH{IvC:tD2W}]Hak}dYZ<@Fj1QF]ZAVZn-m5o1P.+",
    "Hp&ch?:K4BQQLSsK2.Lmr7i&KmnXE<K!NmCc%hSm9+cDy^Pc&/ahqE6:[rZ:4@{)JaeX1qKSI)=fV=z3cqz$9uvOd9k^tFx{vhfqCC&Ef8b?pj2d#b)sx([b",
    "N#5^0V5WmYdOmKRjRal%5Qw+dqU{73o[feVu[p&BfcvEMs{)WW]jB1VgR1XC3WtdQpUB1*XQ@U[!YS8gDFrd^E#L00*{gi%V06]]ckSyTDACI%bLkII(SO3r",
    "AUO}wJbHM4SJtwt?l.l>js>5!aT$NPp93oL&jPr.=T.j@i@M9g+Z?J/}U{74ie2AmdUKm<9l]G^R%xL&Ts(RYp{YcA1Nh^#dw@]^x]i<$l}8U)xq!5wA1bLl",
    "ZTER83c7v$?A)GIDTf=T[?+0YJn9&8BWkj0/%sTg{qiZ(:wssVyE&DUk)yLG>N(d?!7@MB>TmI9}v??w7Lff3APJ5p!uo=-OHv2oLh1JF]u.kPe48q&xe:9(",
    "BfH(1]b6$GK-/PT}4qeC.dJ2JRGNI57dBFuG7mlQTST%Z@Vg}hdY?+UrLSPag1MVDfRbwhtqdaP]Bf[jphPlMb+3%{{Val(]ga:Rn9XzLc>wK@pf*L1/@XQE",
    "qgn?NiHY%b*=kt=^PmS6S{lV8+oAGUPgAZjM7<ighT{Y.Vx+c8^8l/:OUK)zzs^dVFGUXbm+@gS-k}rDg1H5b)HZe5}BGJoy4kb{]+XViIMj:BS#@^*xs{uu",
    "Py3:H*AU(^e2VovVmovdA8ia.oatK6OXk6%{.m13LZL@L.3LM4PtdKJVI[!-7<v4>)Ws?*79.JP:W:/>dhL<?=5OX+^G$!NK.K#8Dwkhpi55ltYP-}T8i<aK",
    "gmqflxdAaAhrfNGkv&!qU^79F/w%>BLd!7D>KS.YYybDXjN+{PuW<o?eh}$Me)dc%Sr5(Y3.$#oJ/1Kej0)(j.o5.cRw>}u{rrFF53[4!WjU5!R.grCSQozK",
    "IzvF{Ge5^p/d+WI)7I6SPt]w!5w@KV(pPu[]]DuFM?Y[kSM]B9D+EC7.nV<54ro^q2(2j!F6)==53R5p<#}UOinllnb2m&lnJ+fS/:ec+5Q4a]sicsFSZCZM",
    "7>{NbXPq2p(JK:d4d=42ALyeR0W$/ZJRP}@8O)hY^q&@ieUS#Wd<UH70+ZYNZ$sa+:ddD#kMy$}WGh]0iyWA*81G7.z8!YXMla[-P5]}XqqXn#I{26&0Fu6k",
    "G}13Yh<a?#o%v8SYsA]J}]cXa@V{@aM+a}@F!}jByih+ESS8sAt#(1tR?@K}:O1DEe)fQDs@k^%9s3JYony$H@gdv=YW6dsiVUa?v)[9u6Ea#pkm=o3^Hk*?",
    "Bt?b+e.a%gOAQX*In)WNxTUpjt}:lZ+(-fmI!^KkJOCpQ@>RMJApb4^?4[h{PYA}Bw?*[4-K$vtgm+s0NHgD(X}7Y+?jQ4+!v/*EtN3Wj5pOUym6WWjR)/}o",
    "LvY()BsQsD3=g%sK3LR28^Wc]e5L6WDP]t]O.X(Iq[TAD6jT+uK-X8HPxQ%/hY9x-%l4ssJS<YFy<%>kpF?rafP>eP!BYv@Q!gv6z(%>ae9jL]a2isf>8B}Q",
    "G{Y&(5c4EkC{b+R*D#EfNCWknXa?P:z1dLe>SEr:NJ(Faf}LPTiAW9%.Pg%4V?%IlxbyCNAR:=Z2qp5RX0@:@R!:s6sNzf+WHTYH[uPQZV)Kzfbf]@)UcXjo",
    "@WgJY5:7]jX8O^b@ljH5smi37c@4]:t5b.WL&wDs5eu0S[n*qm8p?fTTx[=1Yrlp$yaqD{ewjE4rpM%%cgzt%:V^hhMdw2E7y#R}Ob[7/ah1[q++@>rL/=T^",
    "-hGkwVS461jrR/OQ-u$LjW*NRog[s+U=AF+rpoq}@S%*P5:dkfYqh@Pht):8?JJ3DZ0a5pvSrlRP+0:}jg[w7+sn!ShJ#Y>=+#?uRR=T3%jf<j&7PM.OmuB@",
    "bMb4!-)OY/Bm{8OhNX+<Bca/g>x[GtZQmle{S8IzKoP@}N#lYZLJgZ8Qujuk1.i&qFH%K@Lij^)<z4Lkq{?ZbF6y#zd9+?1iw&#WGG^fjZ+Q5ukak:bwxXKM",
    "2Gtuq>GdgF/a!EcpOngqx3Knv3uv>ezZIT9}aI0N<2WoT86npTkJQ(5==[SVR^-dQ?2=.C-5W:cMUE8#cJ*D{zednf^+eAon#ex9p<ap11Faw{(7Cwm%hPO]",
    "DF<fzC-UJ7Db/O8q:rfD]zMM:^MBvzX*3^:8AK[-V8@Qb:>>atC&lTP]SaA(rPDNl0*==-qB?*KExLA8bDq%lJx.uvQa322Eqf4}RvUQoSjcyBf]4!(:YS)y",
    "4rJ=UR/Yds]ee}MYweGLA$&MMq{89f@Ti>muX5IfR5Bjfhl3!YvXn7k2h4X=Ge>ss?8}{n65iSo3R-a2K=b=U7QCM=S(cbetNJ+//^pJ$ZRcGgW*td-D:kr@",
    "lk-wr!VVY[r?f1S<:saec>z?i7{?Ug^^f=wujqSYrTXNQzMf{mj6Kb-DR6FapIv!b!ONEfuS?-gU0HYkL3<(TMEcV7(2p^o{nTRYzl!J7qUUS2T2r$y?Q6B@",
    "fHDrwtj8{eqjy}Ssg<O}sGeKB-Q8%J=o+)I{9l>bQs7IEiqO1u1$&7HPf8vrq@H@2P5lU]rolEEsK3PZ(7]cfvKJC8ROvyoB)5q*3U(/g{$wn36KNE!vCGvt",
    "704B/{JeaZG<]>#1zoUfT()N?lgg/3saarJDf}p<OGCVET%pI@GMQmWm5[FQAk/GF0GVDP/T7U^@Txs2YUH4WjwY82ZQfqsZ]BC[LxO>:c<E8%sVu%GK+K={",
    "w/=VE)9$)n3:i!qh9p#YTDr6pKex<AIOe4@eQNmn^6OBrZJq-NzMU[?rM@WkE#@%k:)+RKH]<)Pp)T]0>+2=4@F#F/ok1t?1rQ=i}c)drGQP0qV?/hLFyqR3",
    "y7W[{gAwV/fs-.6]T%0nX}$[GK905b1&^5HuqL0)7J][L-dc$QDn?:*E}5&<-D4X5.Y.>5[D/wkfcwxdO$xO}<i1m&HY1f?i3msx@x:ok=?[v/9H}q2vy-ih",
    "qWG%M6[j6Xd6@PfOETik5Ee!z4^r>JVCVae=p.lM=JSXzVqnf-LK{c*go<?A7t@{nfTz4wFHS8$c-Jy*LT%Rc9Nf$zyGJ%O=+96!LOmSh+k!5Te=w70.kkdz",
    "9J5@!{xlc4JKVP8zuTTBrwU.Bj%a<g&jXJ(a?]e[51#I8e&p=(m2Q]&5xJKWw3$j*2uq-oR6Gj?dmiHfHIs@YjQr$yQcbp*^0[3Bahl!U2w&n-Ndqc*MtDhg",
    "Skj=+q$FehKFG.d@dU>AD[Kh@U1on7{MAOT{DnP*jPT#+QTOjRmu{nS[.!kcA9Kf@Bbk>1PrL6zBwsDTWB1/XMY)lCpe#/XLg=Iqq.#PP{WVy#@4k?(8Ym[<",
    "GioF!QZDQkePmzf*)/cLnNikD[KG9?kEsZ8tZ52l)mY{S7qbQX.58x/ahcSpt+k3*CCYKT9Vz#Si4WMxUgqRoLWy-BhXDMRdGY<yIFCkx/nhkIfYHwYupIoM",
    "e$DAb0JbM{pe.?G-JI%-Sgo-ytit<d[c}g!}2ZL+t)BYM=wB)(VX1N7(a=]e^Whz}(BW]&kL[b1}pv:{ole>(B^4>Y2d*R*JfOx8puOK2ct#jAu=&s&D&zSc",
    "H-zG!v5zlDRV[G]]r-+j@117ebqXw<P1{z)v@x.ZiTEDIc7+5Wmmk[[QH}>CR/tgs@>vE&7?Z(c!02$yAOC1f58*zC/d]JYo>k93OD&erLe0s1OyuY8atyjb",
    "SeX]bB(5oy]=!zU5NE+%Y/8pjOV0C*ONw0fGVeD.=**u%c7KL6yUqN-r+z(OkDUfVMPRHx*C(u1j(?76d0kZo6J+9P-l@rW:@T/gUMS)f<nCLE.*&BWk6kr=",
    "(g&+OrT:EhkA5&Wo{DZlkr[HKUmxP1]V2K6aZoELtEYF{q$(B5C749b2Iq$3flAob!41RuO7ndI4p0-qz]yJqYPF?V1@&axHSlC{p=z(/wlJQzjr-gLdlrvr",
    "HWs=ALJd(/C8-[n76?Ijd+}@k2CP&&9][1hGvvcj0@4M]*uE/QAl3}-ce)Qn{lS2sFNxq>x:lIntr}]?yl7JGe(yPSlfY(/EgPAKuZ8l/OXyD1i=1v33F6YF",
    "kufETgr>Pd{5FD7-AKMFYSz@*=8{izj5PCqiwHe2C]?g*Rnej=:rN?GN3r]bVj]Hb2}v$BmTk2JWfz.7X}CTDj/7LH./Yy:=+GR!p}Sv.)mui4qBJ1:7M(1P",
    "S(W5Bp3o$#fKH>{U#GsIRH6BE9MygC./Rg?hL]u#]>t4JQ.e?=pG:EI*1&szT58!C-FvN=T6KjYT#xo@s=jUJS(s<O4@k<y?A.yRQnkiM?KTU8g^(JwD?mp>",
    "*T*Dan<nUD/lGrTovlv%j77sxKZa1/qa2b.}xB&Lu3f>ZIlsZF]^Fb4E#>1{r2oXN{Ir09alPEpUL[${M+30dD&v&6ZCb[!qERWMNh@Ioq9RavXmD>X[&s>N",
    "]5$oUsxz]R+DYZ@=<QO4YzQWke!Y@3ztx466NcsDqDJQUI)Rm%rEhF<9=L&Z/w4rCjTm=?N{z8BIFQx^{>0lP(:Oy.w4S4srAO(zs%*CLePvG=C}?K.Dl>Dc",
    "ky1JG{zs!aPg>pTv<=jt=uieHj(zV:Z.ZiFj$n95if[sjMeQ:XXDeCDVY)$VQ5F=Ok<9/PBi{.xic^#q&d5i<{v[t3)G9QILd^<}-I}Q{fY?n<p{VBs6S{CV",
    "N7}#M+3FFw4}Dh)[F:glKYi95XQ]scbubsjMK4j3!yn8IE6+IG>js$FONxYS[h8o#<iyR]Vt@aLCT[iOSpdxs@Z68%l7*GsdK4*Tk2f65sxxov1TORS*l)t!",
    "R:fo+pqoDF@!9?O6N{+unbjD107<iI86ml<@7Nxg<!k?&F?CaDU!G<b!DxpK5gBri=wFKwt33J7^%$K3XxvjC8jSW:SCIstkz!}JX&yITW#!w42kEP?A}QQ1",
    "RX[nnEFvgEL*0SRY:tRR+V{tM&0yG4obQeCb)fkT2S#(aewpT/UtDbzi/^zAB#*BZ5*@:iSg*gfMT?>sfvhMK8-O{RB@Md{EM{UQ@T{b2^5Cq+T?/H/!4+F4",
    "BLHgPxmY4oFuIh^snSk@r/ETm[.Cg(3UTU?V802VKt[9=?zC-[.V!NkUTJi$cPrl@ax(M3f}hNhN49=8E?=}E&UYv:C^ra4VG0h#(bc)vJBkyyC{/}{U&Ibo",
    "i]mQCT#Gczz0y6hDf42@kXouoX^$4NjkJ:Pjr4M1}7z9s16@lKAzG(6A(pTJZO+4dXOiJJ.ik[3F2E$x(frSzzQ3/ee4%G4KBgtvQzSppJM:OYsmQ${&a>x&",
    "7y>kcpRy((NGSqC2:zIVs9L$n]Ab/>b{6#jiyXeJCXNuhUOMoDpUEtB]A*uwRh412DC^6sPS-*z<d@(^^jjm4}SyRGj[KLWQ&4{/qkLn#fSNRkpPx(W+ta<B",
    "yqd4Kr&s0t6yx/loXWCbTF#m?h/.?OF!^xxgG)#gcqCWV>*eWkt*(Rn&Gvi=ydScB)IIf=PqzRbF>!BceL#zQb7c}+!z.E7u?4Jnoq}Rs8gqbHfZ=1!<SyCc",
    "g^HL8!g@wG%5!s>KhUFEj@S:5=2{d9yukfig6*:5fjfqH:%vj4SDIy.dW[V%BTu^9CCEra^0*Eto4npYi(EiGytN05AP2*vor:(U[u+3RRA*:0w7r]q($ZyK",
    "RX*<QxxlcUV?GimUOWa:[{Itis-pK!JYmQIrnLNX33@K*/AI3!)u.a0kN$)+U?Tqc1&[)M(P)MQHy=aZ=#}C[>s/m1h$jwQpY<!.6KquHDo+VuF77ywNG#Z/",
    "*[f+16/::kyW--U<gcPDvRq.^Dx945rI5tLSLFW/qvRZ/!V?t98/tV(+WWM]x*p[ynO=UV=u1IDre)#}DwbqRcBLRn-V0fBDYB[#4ELa(s&3$:PXDMyj1A=}",
    "]-g[FFM5]7&CcICa#]K^kBInDJ{p&+bS*tHO:2vuoR1Md%i8Gy4CJ}4R-$P[i.8bFy=kW6LdU-->eX1x0}iZoX@n?(XDwz5.jg{K@0y#62RSj!u6b!A[.{/Q",
    "Ah>bygp}54&3ZG%t*PNjRnW71v5fNPZa!jxalsfsLOGSw6Wd}=SOnq9r}T(Tr@hRg4q@G[(-we4-90zMoVpmN?NvmadW}j.gsP?(j9wt9o=ZUN]nUjoJp%2z",
    "4[@Rw/#=T@ohr%f[=n9Ybjq]E5u9cGO8?pm/1V}@JQRlgC(DOjTk9U!u+lmeb!f]]UzJ&2Hx*3D&}YwXD)7*l<w[S3AM$bhy5+As6dn+eXS%dCr*p8na].#B",
    ":zxP{-L9lMbGbFA8$t9JHjhTe/^bCRHSX(z<i3T=V@4LxZ86Jxg&:B]LYOv6rHOV=k3Zo>J1$(6=^cWCv]VDwfY)&3(B[^zVBM.i2L9kHa6Lw}}X#WN0PcOL",
    "wTwTEUc*8wS/*TFf2CpDv6[ZeB-#8)JG^v:>KSPM(Qgy]h?<^L=BrAO=mU%^dMOjqFjEHz-}9C(PEi=[}ReW(DHvFaLNGWxEUAxMTKqRJhkkWT=We]24in?X",
    "{7Bsr!:QYZvv8k0yd*OWKm6vjBPhNC"
);
