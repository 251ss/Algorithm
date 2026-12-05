//! DU-QAIA-V14 (`V17_NSym`): Full Symmetric N-Spin Pure QAIA.
//! 6 independent trajectories, 50 synchronous single-write steps (u written once/step),
//! strictly O(N)+O(M) state, zero per-edge state, zero BP / Min-Sum / Bethe, single-pass readout.
//! Buckets: R12_rw6_S@?, R12_rw6_L@?, R12_rw7_S@?, R12_rw7_L@?, R12_rw8_S@?, R12_rw8_L@?, R12_rw9_S@?, R12_rw9_L@?, R23_rw5_S@?, R23_rw5_L@?, R23_rw7_S@?, R23_rw7_L@?, R23_rw9_S@?, R23_rw9_L@?, R34_rw7_S@?, R34_rw7_L@?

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
const PAYLOAD_COMPRESSED: usize = 7642;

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
            for e in 0..dcols {
                let node = row[e];
                let sr = self.chk[node];
                let chi = lsub(ONE, lmul(sr, sr));
                self.scratch.x[e] = sr;
                self.scratch.y[e] = lmul(chi, self.q1[node]);
                product = lmul(product, sr);
                phi_sum = ladd(phi_sum, self.phi_prev[node]);
                chi_sum = ladd(chi_sum, chi);
                qs1_sum = ladd(qs1_sum, lmul(sr, self.q1[node]));
                q2_sq = ladd(q2_sq, lmul(self.q2[node], self.q2[node]));
            }
            let p1_1 = self.scratch.dual(dcols);
            self.scratch.cof1[..dcols].copy_from_slice(&self.scratch.out[..dcols]);
            // Note p0 and s0 already hold prefix/suffix products of sr!
            for e in 0..dcols {
                let node = row[e];
                let sr = self.scratch.x[e];
                self.scratch.y[e] = lmul(lsub(ONE, lmul(sr, sr)), self.q2[node]);
            }
            let p1_2 = self.scratch.dual(dcols);
            self.scratch.cof2[..dcols].copy_from_slice(&self.scratch.out[..dcols]);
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
    ")BVS8!7jyIA5Jz7.vwvB^@)<X<SMZMZ4S{^Ur[T*Medf?86%W-FDc>p*MGiW-@N5dvhfb3LTp^H722$oP0d2x@}(V)%2YW{kf]7D)Vu^ZeNHU1%3P!Wl.:KO",
    "}SM]e{Vlm^:<DQtgOPDwW-Fdh@CXKM{U&m!rPEO#B66J#6w:^9HZTVbGM!O$[gn/GV[G]<!j7&09TO%^W/OI!jP/T3->Sao5Rn@Sao7d0zV+nJj#:^#PU8M7",
    "d.q<itx#.ejZ?{$+GdbhpwHY0Gq+KxvpR>6jk)vG5#!@Yehx8*ddP*/lIK0Bgiby/ek<mX/gm3&Wesy=7[[<pbtVjl<YrUj+CN+Fn4ae=&sB[l&s<7+^a&35",
    "Fp}blW:lNlq/D%sPZP81+e0k5c:U13bbx(}HgZ-D.v}P2&At8lau%*0XhFNV]Hutwavn%2Q0N9udDy?g362oG6kAo/33Tl@.DR-u.+YuVB&3ejF5&G=G*{-N",
    "1:^:P{*=uk!hv2<uLNKm!ww#q>$6<#!Yuzb{#{(77T.4c}oXzmE^/RbM*^/668+R#whER06E:y$P=I2GKs>]roH?:JEjudpOr8J-]3K:R=59p:j-YwQ+<C%Z",
    "{7bA*//J<m-/^nTr2ROT{O$zk/h]I&Eh9zJ(NQ3fr*n05ORT$#R&/p%L9?4Zr{R>Xdo*myW4*vWDnHAjlSK/3g&vDk)nA7FdsB<&MN($md&quh^SSj*wa)gK",
    "vS:5EgQ>^4ou88N7h[cO+cER}K?e-jz%RbWypWt2x$^IWlP{O.&&?DZ7rv1)&@s5i:(+/UO)IN-%53ijsl9fGZVm[@Gc:Vr.qA.VU=Bt-XLI7.T$R!^Yv]y0",
    "U*1(xC/jM5Kj3Ur1+T&HlJq<FR-h%NWO/MVx8w!cWT6mQtF-+vaxGfx:I)]Z]AXWUW#t9&RapIKRY!TMKyB#.FODoRb=zbJ1[!OKP)atkP>M<9Fiw#r93uIy",
    "8pw.6J>T9%]?L7k18tLvN)+Gpqo-IyTJYL^>zy5u59KFExZZAre1.<9&w^^aJ?&YLS&{hPw-v3HPuu0F?0xpiDgeleAmUxfcyqL!]9thC@9ov%lw@.(BT6:{",
    ">}.we+WU*!Te&]OkH8thiPXt6ixMpKjgH5b)KExlrhC0i=Bksmd&!1Z(t1lEAI6O5*r{%./>aD9)GIjd[8DENRG@{Ie7/ftKb/ThtzF/oP0G>sbh3BBRl76r",
    "sMw1bq4q0#qyl18<g5bJFXc6]lecC85ZuoplE[>nCLsC#^elRXa01wb>6Ob]Sfk<t(BQ{N+1[=a?0hz^f#?XcyS.ZEWEhXF]Jnxs{q2dy)z@-5u%:ZSl11uv",
    "7eHg]J^((xH-.WdQ=zr(x$R}!}C[HST^a62F(B5fM0dlESc*fys9ySrT7iXIrXyEUtV>6LXyasuSc?YIqtD%S?]ZWNNn{O]!(Oot7ffD@)xgFh@zvZi(s(KO",
    "}1(LMfg*p9sZa<v:iKSz9y)7tDPMFv<bY1M*h%XXqLww>BJ*mOt:Ox!:ss1[eBD($Ui{eH!V5jum&2xhZtkz-!)71l@FOmve3FDAX>?[l(&}SOn%$97Qo:L-",
    "!#vFm8K)(:-TIAov7ZoBy8QJ(w&:SAySXwGg:#9YoCp9NRz=Ur^}Wtnv([pRx]K8KoLNI5*?O&8Fz5k(w/dx!v(7J68KLj278784M<o8=Nd)94N^lvZ+Q^vT",
    "D6Xn]{AqF{<i/GUSg{vsirp0:48!4p*SH6xprunX&HjzVf}dv(8%P(C4AIqS1OFz&BO<M{yi0sqyovg.]<=l!y.iqQulGSha]ye#yW8)lcV#pEQhD%}QQ^9]",
    "qSK+m]L9p[!Sb8B?j[-Hn9.${3hO2cXFd^hR[X[tR1NSmqLf)/BzT6opTG@?GQLkKR!TNtX/7D1@uIojO>CYLF1N4[R(nC3xNf?BNX]oM]ELqqY[Kf]%3(fG",
    "lb0MmgukNtucqiIgXH{x(dXdw9=}Vpae)@4y$W%i({K&r-A}V0+=-&0iRI(4V16x+=+Z1NUfaFo7rPiW8&Byzzwl@]L]5me(.br3EY13B}ExxLJjh}W8Eh6&",
    "OwhzaP:-DMch0E9:=N^$K&fj3X5V?nugBMDhkHMFoyUalRCZ[gKY52SA@BHjl7A&v[OvV{CUt2*r9:k^!SM/Ish@>ize@oH@b4%-kzW{PUA{XvRpLhTX<z&m",
    "Y*ydc6{)9ljH&cb}Zk3Sm%#5Xo-t!(Ol9g/.}bg3[%{qY<js9xD:mImt?%/oEC:Up/<s1N@XqD$s&B>7fY%+YaZ-gLXK2UHsp7#)3W8z&?pbf84%TDo<iv><",
    "(D18>udY.15B+Dk2&*M3GIGl^j@WTUrpVWVn=bb*Gy$1lc&BjpImZ2=-6s9=.daz9*+x*TVky#l*hL-$Pzvi@.sDmHM8hm>z/:W6W4aZ#26O#!VdoPtM!6Bu",
    "4XV}uxf$I5in](Kj2f7FmF..)H2i4XGCGo$5KURB7.ccIVv?-)P?8{7uCo1-a/(g(Gptk5lU?wGK:=yZbphqAltY12X/WvMROZJd)/UGxNB0vH9Op#oljG4[",
    "b}^I+sdR^^?b/0AU5DrJtDDU@@{j]@*sQO]Wjxj&]R#Vl%e$x!>n3nehdM8}{4cyh(yP}GW)K12iG&jsDRO]md}z(F*#@24@&G<H}>RV&.=>*ThOBfAYd}Q5",
    "{c.ZxF?L!%P5l<+w*U9}:ynXYTff/fAf5]vYtdp.9*Nnb4l&(qVcKB(9fXM?}f99!l!o4}uNAmK*V4RtamPh)JKe8>DXwT6Tz+SDzs#)}]ke).E?yO(F7F[b",
    "8!S&Xr#ECB/bBF%]>qOENPTLI+P5tgg]eFAHf{tKA%Yg?g$16PE]Cl)}h5*7zOQUFpCu9l*+R[FS}m?9BKKc]wCd=Mp5ty!3)${9lOD]pw0MOWAG[<+n[Jg1",
    "<i/e^QQi?dboq$=n!0pt(alHRX*TXAILHO[S$ZWWnTDmcqD#maMQQe6BwqgymDgcBDcJBLoz+KvA{W}&e0S.+b:Qt<8y/({4anJ$Xu]BS)ic:bePVkuyuc}&",
    "(0?hk^DmyKKiA%mJ5+YrwSx}Lg5kBviN:dcf<sc08.CTB1G1Aj/4!6hdaZpm54w7r]SUcWtqE[e^Tmu-vsAcZzoMz4xptl7f*RXGD4&^tgEMCIEwjoHEYKr)",
    "g1vuisl}A:4Va)^IO4QnNPwYtH/UP.}xF5Zhpq>FITA*Jvi8-1^p.d6BEV%qT]TcEpMZHPqTt%u79erAaI3Yso?Y[3haZ.J8b#U}9On&1@u))Fyzfu#cb-=/",
    "?]dWKl-Z(n7sQn!I-3tq:6KP]U{XJI[XaY>YE0L4a6/Q2-u6@VVfFO-U$%vv[O^@]@cz7+bdy[[??<wN{8phnXM6I.9.Rv67752Zs0c2R@FYpsyh?t$ht<@Z",
    "uvJf>:N$x}<J(@j@{G+g@&]Y=fu5a$1o9cr7W6)Q[]K.&@Rw^%kTjVDE<1kRZ#qG?Wgd3z<3uGgwn(Ssd]Y:99nhBS3K^twI49]Df!QF:<(iOviBXDfoFds#",
    "4#t2Z8DFy3z&f0-ZXA/vpUZf3R)]2$c[VoRmupK@{Bv2e5qMak<*HPF{?bF<-QhVml%-5geq&Bk[W6nv-wl$+jHLHOw:#dn@YxUzM(jw>O@jYfbvT5&Ul%/L",
    "xO&<KMc2>^&U=->jD<5XtF%pwIlNzcyv3{tsZilW&/)LRJeL@w<+XSKiuGve5<3-3w7LknJY!8GI&D&jR]gGl[3RdOf*?DY9*QDJuHjKa74orp91]D#VWtTH",
    "1y{MV(bk^RS2AS&+hkT1)6n+J6u3O+@DJQnQf6UNk{1?*}sA:aot#o#X&rE.<lkWI=Rb8BT[/gY:sbmJ+qcAAjJMr}t.xpneTP^wF98D:!hh%Bx6%QpNEJ4t",
    "f+<jtgT{!Ik0En[x9HceN8R/sq]2+{x#/o*:bE9dVNJ>ntFD/}vTL7(m@q*+J]-Ujhu@5#Vfim+dECBEm>fkEQWB$DHt5)d/#5}*TGck4EL!U{!>Wq^pimHF",
    "z{S*p{7C^.+Fk-tz@{SZM^NA^U05P8!Juvp!-HuS*^wD=tn4%iel>NebUDA1sx6RT%cA1CTzCM-SLdEsgp?0e*7u[4H7NhoplV}L&Y-wo]r>Z#hsaQJkE7uc",
    "p5G?%:u&iZy^M%kbhO1>j^t^am8zZ6CPwKu/[=POj[]GgGRck@sNF@@%c[Qeu?9*wc42(uQ3e(XcW7MtBvo5Lz&9<qf3JOn(!8/YNXdGn:!dIjp8/FOmlKJ^",
    "C3Ivrwz:.2XQ0{ACt)3z-G[:o9DeKyXpn9H)I$M/+dUYj.=#iE[?/o5EjWizaAK6@^k+-YAY-$(v[dPouQZ)BhaO26KF*jl-4#AE[Rd(QOK5-Ozp[N3A#-lI",
    "lY1*}mQ^9za(zkx{}cZsR)6Mzs.1g@D}jc3mKZhUPrb&N&&*EmQ5ZWsr&ZzlsF$C=i:7k{V-^#MzMC7Rexv6tWd)E)l!!).Xu(0y=ypAST:WXxB:]SA9n+:d",
    "}^$4cDT.Gg>s%7v)amVkt6&AA/{W@.P61)sz^A9#THRf<ET1AxDb&8wEcjRMrJyoMpE?CO&y3:-JJ#yRthFZEC<YvAwsG/s>PbT4>H4Rq-N]uBcnKrBXl]Jc",
    "U&!:Sca2Rx4Qj@5bIDKF{bcn:?R4s9IO?$h@Ug[[xBc?E3A80O-a=>s!MNCb(7ZuczFWiD>wQTklPn31nIHL8(z.[S<m^cS!X6&{M^5J!BKr1@U23W&)QqCp",
    "GcDxjRgawbAGaN8DlCEN(QL-MH3U0*j}YatVya.i{uzo&X<uo.L%vCV}?o:[7?3!nojrKUbQ-/6.5YjPF)FdSc<}{sjpIz}Rnkv$BwJkL5n3R8lD=PiCOMxd",
    "ja?wss&.VrdKo=ElEh(gM(NT^To!d#-r6csTnK<LlXnzq*JU26hAl]=mS6G72=OP/xdzulPny)J?dQBMpaTp%!pC3RL2$B/d6V@ZE$ziN@3*GQ:rNB<}uS#p",
    "&shDJf}Xd(?IC6>CzN1$SZ$W:cz]+1/IpZ6+ct+Q)kaU/-nIX/V{(Um?xNiB8LM[O^6UGvRcn<ylAYl<Wfa/pCY*@i{ds0H}k:pqnaKyk-NAm<R4#9dDfh2t",
    "5r$@kOq6eg?7c=33WzT7l#O}:.f]i85iEmqK)M?+Cd0^PHAN$tI>0K2.%.7vgeeOULd<x.w@Piu/Nvwd})=J#Tc[bD[@9vE>9}Oxr}2#[Ee[oJL3yMPr=0}E",
    "Yq}GJU.M(=AS+1aZqXyPEj8WctP{.lfj=g6pY7TLG+*BZSq20&.CoKs6x$%uiDLNk54$k]K^03M}y]Tr:vvp2f.tGBmrDxu&)i-=+d(E.Ic4Rl(#NM^w*3/g",
    "i!g<tzm3%46]w4SvJB2wu7!s4d]R^hCHdBK3yJNuKV2&GQ?t&oxiZl(e[X*{RluZq<^E1ln2Z{#p3FI7QvL*UcVb0LWjNLodWjdaiEyTc=I@HAdRT=JMKVV3",
    "<Y}nur8.VJRC#cEYDQ.OCJ>6[nLk$LtFTr4IR:klS*D[[eik[[Km[z]JW=J#rocLRMfUgK^muo0U8nJm))Tcz<55g.<.cGZaVZ$Du9(Oqe$bRgT[SCFsZ^ka",
    "I$StVkrp=IT6vg$rO/sYT>T/od)B)(k-Tm^R5xjW(lqS^EN<o(7mFgPe--g>gRD*NMBGB=QI-$p^X?)P[QXuaEUj^ImuTr8qx@f.-8m^ID}SPlfr=+Pe#1f*",
    "n[)/LqB%RdZAKa^fldGiK@vb0T.U3l!]/MC!(yo4![{$HBtu#rst9=TsCH9tsUB1p+E:0OA/V^xZsF+7EPBQGtJYdosP8o#!OZvHMS>zi(SO1rRD!t)DDXCa",
    "}OWZ9}Q1Jnk9:C/)Yt?sXu!JEqw9C*+Bah*@3].8x2Shcs$@!)eTEMnkz[jlREASiUBGt8bJ?G}&=<ysQGrGPEPeviC^Jl[e[Xb!A!XctySSA0&VyW$vJC0&",
    "^wYT[9z5G^&+nj:8.jKPYp57XbJZrz4yqiDvzZkBq:md:C]{K7B#exW9)wGIeib{jz5QuCoPbr)Je5o.P1]CREL*C6&?^]-IB?t1f#2J5NobcEvuo@r[DSMv",
    "<4NufAX}v9G9Xsx=5un*gA1yvw!?U[g><[Eyuux8R8Z2$qY%Y/Nc9L>+T:LabRT?Hc:O@mzlvxSN0QT4OrV(9%itZw?d8f}j^!}K-VgkH{XBySRi#$#Q2{E*",
    "k&%u-FxoVHX]LG/LLm8Ki6r+0Qb]fNIbXXfbIfd&>?&%2(yZkWCL6eM@odb[4n7Y0r#66QZdl)c[@NgXk>d^19O&8sdvd2qO(z0KeM@y)R+6t/a>nA5zN.s=",
    "+VgYHa3F@*O4hm@SI$9P+(QUO4FIPNmFow>gRMDApRJK6JDpa&8Q!QsSJ1jmARw5Dr3aBX745cMBKB#5!PXe+AT%.>gt8c-<*(82g5qwwITZy<Sj-s3p0@#$",
    "T<$Fl?9Oru][Z>ayW$8M0-@aQiw}:7Z>OMYi#)oIb@OJ{4F=%Em:C<PHKmIoW39Ri}aOVnCBOF.Evdrf{5?@<=zX7h6ue<rti[f0uI$5k1X)z**e)G+<Fo!Z",
    "RA<O)c1P-hz%ihgbEimRaM^7HKY2hq^Mqa)gn0]8=l+ic6znA83w6RJv+(>:/(KKj^pCZgNX{01ISUK+}v5JS7PtU]>oxVFx#C457JLlInpi>#a!aP)>%/+Z",
    "SXg&kTFN@8tJ!3bjU0F7w3BzO4niX-}J?0xV{Z=/LGn*C0CR$HLpAp5(L5}G](1Mn?EJNHE}rGY[amBWMny}%MIme?!anIAwj7x(@TH!QuJ3=nXX]jXo)?Ow",
    "T]laqo{qC?-N1m=vIKDdF-jss?1PJ)4!yZ2j&s!y@6bM@hIUT@zG3cdiluCK5.w(28=ay/>z(@M+roI7*OO#^=sT!&P6+x5EYz#.{Njm<>6dzS!+H<sHQ&8@",
    "s#q!KRU%8O<[VB&ea3>ep/84p(:T#Lq/5}P*0nv:}#1W)y<!H<Z7jxa9)Ia^@>#G>j>bE0Ur30{f+rm0&<@D9[Xa4#AlJGi>c]SBwSpcIDqG5stKmQ{h^J:{",
    "=g%GIlRxmEXjCY{S%$AW}JMQvK{c7-!pr/dWtzCELC<MxmxApO=#mn./ED:5Ox]UL7H^A!KCJ(X)iJIVUC]Awu34BDM{ar>.5dnc!^yqe=lJ+sPnw)gyqZYd",
    "PxG5+&1v+}Se)+/:beM?wC6yTUdv3?:8kp=[Z&Jwo:9}m]GvUQsCi/)+>s{}?ltbkHu}y$aA(=}:o5@ZEb}533@7C#9&N$@uRe2epWdP(/6jcOhA^qUmTQ{]",
    "5jF#.-u}$bczW=4dO7}nHr#Yw([ypsOKWPCkslbME@3Ae57%qxlHE=AA&?wyyFHa7n+b/]4:{S$KcW]Z&=1+Lrbn)y*1$f:F0w+[@GE6{!Yz{?W8{?mg@]yz",
    "/V-0^/Q0E^lqe(?yVwe*udhob?XXj2o}Jr38O:?=(dW@}o?B{zS*b3ZBI#?P/W7D]jtFxWbn-2s^0jBp?:o=B-Ex6M5E*fpNmqL/mjs7NlA.3DH[pKD@@(XZ",
    "D*$fJP8o>zPTL!b(j61I!f.U/]t<xnmo#Rc+tj++!ApuAAYWM3%kh<}FI{mYpby+UkAUB9?$d9y))1]hf>Jfa<)^+q:$ZQ/&kQX3W{:>y=V4k<.mm}6!Pxb[",
    "M@U8b18+6icMsP2o2Beeh)X?6yP82xhxBY@PgmZf%h-N9WaR/4OGjjpoB-]^jQKv.TRlc&ujrXl@%:t.+-FgesNYH4pE2<:0XD^%3^THT.M}Kzv2%lnarHB$",
    "{=2AfM>myMcwIy7eKBJhHK{Ga46T(o4B<#5]V^3w&Nkm/)GE/(z+I.3tDt8{nVmyYJ$Juiy3695B5yhz-&U2%@N%E5=Wap7P{?yX815OOQXeQpyP(x=j)Pkw",
    "[Zm5d?2%Bc8]O8:c]q3iPB]Z%g>=>7FVBbHT/yblXSb<kWvsO8GlI-NEvm?3Ed#R3@bz7.xpuObu{4JMSU36^80jN4D)+.AS*)89fmv[&I?y%}q?K5A3e+V@",
    "}Co!6REe&s]dKPL4%yJ)S2zJhE/D.kQ5jPqUdkg#Urx}$4}[hmpHTH+)%GE?]]e)W:@*hP1gw6qU9s(*J&*QXUd6]Ug#F0D*KS22OiV#vFiYU*)#7)jGA5&k",
    "/eFxK>w#sA}/o8Kv#EMx&:pX<!(7mFCoZdca9L#rsju8+bK6=xf06+h&e+iWXOtwx{P%HOZ5W4-siK}T!B<cXUIFfP9G.^:xi=5F9P41]73w/77K)=g<.iZ[",
    "+N:i[]c:zM%h%X%o#?Zjay*S3b?E/k<r9W4)3)j@<)Qfj2U+<74XBy)Y65Mf>k[Zzr])i{7JD>XDZ5dhzHL2C+:WTWNyQS<Xr0V8]E1Rx)JrDTPl)DDzr-[#",
    "jj*3)<)g{e:SE?kBi&]NVm!vFXHVCW?78z*LWlwO.XC!n&2lGW(VX96trk>)Ng?cz+U366+m-06+v0$A+s6K5+G(HKMnoqCwSS:xcbGf0@kNKyqRgGuXX#eg",
    "YVqT)Ppm]A23r=/hD=[YNP]+CsgrOQksuulSVd:tTc#KL-*5N)yTpTj^:D@DD5B^T7&=PmhdKyk2l2}ccKNISXGvsLYL44Yi6(t-sg8ySooo+h9Lt.nn3hoC",
    "(Z<i.:(eWaNGk/[t{W!R1bEU)Jo)uoLP>91@WDX[yaw4#KbEU?}]5Wci-onFEF!u/v0(KkD+uEWu+dgfI/jC9Jl^HLI%(Gs-lVG8&*X@7[L!$5YD>iIZac&B",
    ")!E%:J?@lvGXo@o=3SW[N{$5-(6!}cR=Re(oqb{JmjVz>MsJTOjr>DYn{Pj/Mjt]=pmE+u+lQ+CmuHI0>tfnuolORGOx(lzsPiWB%mgU]JZ[6F@#zZgYDYp/",
    "%9JnU:uwuU{fmN2HEa.cXOsb-xVqm{Wez2.3!G7T6N98iG!ln&2IlIP*uek01UMmHh0rIP($VnA<4c*id*lw5{nyY/fdW66+}xLM/un07ktC+1K05t+=fQSu",
    "]hlr>M^W>Vi/}!nMf=Z:yXZ8c8R:g*SZ[vFO.7O6FCUjD5aA5g)uy=Ef#VR?r{0mFG6avZsOsvw<6wP2xZ.#Ww<!=W9G!LDI6OOG?L>yDREENE1bgWz:+Oie",
    "QfdN%(sqxmNejCs/bq0<W@=L{)nY#fzoQ71cB<RYjFsr]Rcx=rEKKTH9>Xl^+5nK{AG.aZ[ZSAmis&v3jiEK*roGoNhF2aZK^Z2!s@Bd?!?*tpPF{&0Wf:Gu",
    "}**>!hfA&*8ALm$40H<F(/AL/O:UQ]QB{SBmsPncA4/Q$VSd8c0000000000000000000000000000000000000000000000000000000000000000000000",
    "000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000",
    "000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000",
    "000000000000000000000000000000000000000000000000000000000000000000pW+K@@A91"
);
