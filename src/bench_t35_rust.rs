// Task 35 Phase 0: real compiled AVX2 single-thread benchmark for V9-Cofactor.
//
// The frozen `submission/main_v15.rs` kernel is called through
// `bench_v6_core.rs` as the V6 anchor.  `Apex_Q1_Cof` and `Apex_Q2_Cof` are
// lean ports of `src/probe_t35.py::dynamics` with 8-wide AVX2
// tanh/exp/ln/atanh, exact `dual_excluding_with_full` cofactor transport and
// 50-step coupling curves.
//
// Usage: bench_t35.exe <workdir> <out.json> [unit|acc <file> <level>]

mod v6 {
    include!("bench_v6_core.rs");

    pub(crate) mod bench {
        use super::*;
        use std::collections::HashMap;
        use std::fs;
        use std::time::Instant;

        type L = Lanes;

        const Z: L = [0.0; WIDTH];
        const ONE: L = [1.0; WIDTH];

        #[inline(always)]
        fn add(a: L, b: L) -> L { std::array::from_fn(|i| a[i] + b[i]) }
        #[inline(always)]
        fn sub(a: L, b: L) -> L { std::array::from_fn(|i| a[i] - b[i]) }
        #[inline(always)]
        fn mul(a: L, b: L) -> L { std::array::from_fn(|i| a[i] * b[i]) }
        #[inline(always)]
        fn div(a: L, b: L) -> L { std::array::from_fn(|i| a[i] / b[i]) }
        #[inline(always)]
        fn smul(s: f32, a: L) -> L { a.map(|x| s * x) }
        #[inline(always)]
        fn sc(s: f32, a: L) -> L { a.map(|x| s + x) }
        #[inline(always)]
        fn clamp(a: L, lo: f32, hi: f32) -> L { a.map(|x| x.clamp(lo, hi)) }
        #[inline(always)]
        fn abs_l(a: L) -> L { a.map(f32::abs) }
        fn cofactor(x: &[L], y: &[L], w: usize, p0: &mut [L], p1: &mut [L],
                    s0: &mut [L], s1: &mut [L], out: &mut [L], pfull: &mut L) {
            p0[0] = ONE; p1[0] = Z;
            for j in 0..w {
                p1[j + 1] = add(mul(p1[j], x[j]), mul(p0[j], y[j]));
                p0[j + 1] = mul(p0[j], x[j]);
            }
            s0[w] = ONE; s1[w] = Z;
            for j in (0..w).rev() {
                s1[j] = add(mul(s1[j + 1], x[j]), mul(s0[j + 1], y[j]));
                s0[j] = mul(s0[j + 1], x[j]);
            }
            for i in 0..w { out[i] = add(mul(p1[i], s0[i + 1]), mul(p0[i], s1[i + 1])); }
            *pfull = p1[w];
        }
        #[inline(always)]
        fn tanh1(x: f32) -> f32 { x.tanh() }
        #[inline(always)]
        fn sigmoid(x: f32) -> f32 { 1.0 / (1.0 + (-x).exp()) }

        #[cfg(target_arch = "x86_64")]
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

        #[cfg(target_arch = "x86_64")]
        #[inline(always)]
        unsafe fn tanh8(x: L) -> L {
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

        #[cfg(target_arch = "x86_64")]
        #[inline(always)]
        unsafe fn exp8(x: L) -> L {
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

        #[cfg(target_arch = "x86_64")]
        #[inline(always)]
        unsafe fn ln8(x: L) -> L {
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
        fn atanh8(x: L) -> L {
            let v = clamp(x, -0.999999, 0.999999);
            let ratio = div(sc(1.0, v), sc(1.0, v.map(|a| -a)));
            smul(0.5, unsafe { ln8(ratio) })
        }

        #[inline(always)]
        fn lse2(a0: L, a1: L, b0: L, b1: L) -> L {
            let ma = std::array::from_fn(|i| a0[i].max(a1[i]));
            let mb = std::array::from_fn(|i| b0[i].max(b1[i]));
            let x = std::array::from_fn(|i| a0[i].min(a1[i]) - ma[i]);
            let y = std::array::from_fn(|i| b0[i].min(b1[i]) - mb[i]);
            let num = add(ONE, unsafe { exp8(x) });
            let den = add(ONE, unsafe { exp8(y) });
            add(sub(ma, mb), unsafe { ln8(div(num, den)) })
        }

        macro_rules! tanh8l { ($x:expr) => { unsafe { tanh8($x) } } }
        macro_rules! exp8l { ($x:expr) => { unsafe { exp8($x) } } }
        macro_rules! ln8l { ($x:expr) => { unsafe { ln8($x) } } }

        struct Params {
            kind: String,
            curve: HashMap<String, Vec<f32>>,
            scalar: HashMap<String, f32>,
            weight: HashMap<String, f32>,
        }

        impl Params {
            fn load(path: &str) -> Self {
                let text = fs::read_to_string(path).expect("params file");
                let mut curve = HashMap::new();
                let mut scalar = HashMap::new();
                let mut weight = HashMap::new();
                let mut kind = String::new();
                for line in text.lines() {
                    let mut it = line.split_whitespace();
                    match it.next() {
                        Some("T34P") => { kind = it.next().unwrap().to_string(); }
                        Some("CURVE") => {
                            let name = it.next().unwrap().to_string();
                            let values: Vec<f32> = it.map(|x| x.parse().unwrap()).collect();
                            curve.insert(name, values);
                        }
                        Some("SCALAR") => {
                            let name = it.next().unwrap().to_string();
                            scalar.insert(name, it.next().unwrap().parse().unwrap());
                        }
                        Some("WEIGHT") => {
                            let name = it.next().unwrap().to_string();
                            weight.insert(name, it.next().unwrap().parse().unwrap());
                        }
                        _ => {}
                    }
                }
                Params { kind, curve, scalar, weight }
            }
            fn c(&self, name: &str, t: usize) -> f32 { self.curve[name][t] }
            fn s(&self, name: &str) -> f32 { self.scalar[name] }
            fn w(&self, name: &str) -> f32 { *self.weight.get(name).unwrap_or(&0.0) }
        }

        macro_rules! def_curves { ($($name:ident),* $(,)?) => {
            #[derive(Clone, Copy)]
            struct G { $($name: f32),* }
            impl G {
                fn new(p: &Params, t: usize) -> Self { Self { $($name: p.c(stringify!($name), t)),* } }
            }
        };}
        def_curves!(beta, delta_chk, eta_nag, mu, dt, c_ch, alpha_loggap, gamma_tap, c_pre_log,
                    ema, q_qam, c_ext_qam, c_ext_u, k_sfc, rho_sfc, c_rms_log, rho_rms, omega,
                    tau, eta_tr, kappa_gate, kappa_opp, rho_ch, rho_cac, k_cac, k_cac_hp,
                    sig_base_log, sig_frust_log, sig_unc_log, sig_chk_log, k_nb_sat, k_nb_unsat,
                    g_low, rho_ou, sig_ou, c_ou, rho_hp, eta_hvp, c_f, c_v, eps_hvp,
                    gamma_hvp_echo, inv_ucap, w_fe, eps_fe, p_chi, g_nl, c_nl, lambda0, eta_rw,
                    gamma_deg, gamma_tap_deg, gamma_c4, gamma_tap_c4, gamma_a, gamma_nb,
                    lam_dsb, beta_hard, p_hvp, gamma_cav, c_qam_hvp, log_mf, beta_par,
                    k_par_conf, k_chi, rho_ecac, alpha_ecac, k_ecac, rho_q, rho_c,
                    rho_q1, rho_q2, rho_c1, rho_c2, c_tq, c_tms, c_tnb, c_tcof,
                    c_tq1, c_tq2, c_tms1, c_tms2, w_olam, w_oga, w_olam1, w_olam2, w_oga1, w_oga2);

        struct Reader<'a> { data: &'a [u8], pos: usize }
        impl<'a> Reader<'a> {
            fn u32(&mut self) -> u32 {
                let v = u32::from_le_bytes(self.data[self.pos..self.pos + 4].try_into().unwrap());
                self.pos += 4; v
            }
            fn i64(&mut self) -> i64 {
                let v = i64::from_le_bytes(self.data[self.pos..self.pos + 8].try_into().unwrap());
                self.pos += 8; v
            }
            fn f32(&mut self) -> f32 {
                let v = f32::from_le_bytes(self.data[self.pos..self.pos + 4].try_into().unwrap());
                self.pos += 4; v
            }
            fn f32s(&mut self, n: usize) -> Vec<f32> {
                let mut out = Vec::with_capacity(n);
                for _ in 0..n { out.push(self.f32()); }
                out
            }
        }

        struct Topo {
            n: usize, k: usize, m: usize, width: usize,
            rows: Vec<Vec<usize>>, lc4m: Vec<f32>, lc4i: Vec<f32>,
            degree: Vec<f32>, weights: Vec<f32>,
        }

        impl Topo {
            fn new(n: usize, k: usize, width: usize, rows: Vec<Vec<usize>>, lc4m: Vec<f32>, lc4i: Vec<f32>) -> Self {
                let m = n - k;
                let mut degree = vec![0f32; k];
                let mut weights = vec![0f32; m];
                for (r, row) in rows.iter().enumerate() {
                    for &c in row { degree[c] += 1.0; }
                    weights[r] = row.len() as f32 + 1.0;
                }
                Topo { n, k, m, width, rows, lc4m, lc4i, degree, weights }
            }
        }

        struct Draws {
            zu: Vec<f32>, zv: Vec<f32>, ze: Vec<f32>, zh: Vec<f32>, zp: Vec<f32>,
            zn: Vec<f32>, zc: Vec<f32>, zs: Vec<f32>, q0: Vec<f32>, q0b: Vec<f32>,
        }

        struct Input {
            topo: Topo, frames: usize, l: Vec<f32>, ell: Vec<f32>, delta: Vec<f32>,
            draws: Option<Draws>, reference: Option<Vec<f32>>,
        }

        impl Input {
            fn load(path: &str) -> Self {
                let data = fs::read(path).expect("input file");
                let is_acc = &data[0..4] == b"T35A";
                assert!(is_acc || &data[0..4] == b"T35I", "input magic");
                let mut r = Reader { data: &data, pos: 4 };
                let n = r.u32() as usize;
                let k = r.u32() as usize;
                let m = r.u32() as usize;
                let frames = r.u32() as usize;
                let width = r.u32() as usize;
                let mut rows = Vec::with_capacity(m);
                for _ in 0..m {
                    let mut row = Vec::with_capacity(width);
                    for _ in 0..width {
                        let c = r.i64() as usize;
                        if c < k { row.push(c); }
                    }
                    rows.push(row);
                }
                let l = r.f32s(frames * n);
                let ell = r.f32s(frames * (n / 2) * 4);
                let delta = r.f32s(frames);
                let lc4m = r.f32s(m);
                let lc4i = r.f32s(k);
                let draws = if is_acc {
                    let bs = frames * STATES;
                    Some(Draws {
                        zu: r.f32s(bs * k), zv: r.f32s(bs * k), ze: r.f32s(bs * m),
                        zh: r.f32s(bs * k), zp: r.f32s(bs * m),
                        zn: r.f32s(38 * bs * k), zc: r.f32s(38 * bs * m),
                        zs: r.f32s(bs), q0: r.f32s(bs * k), q0b: r.f32s(bs * k),
                    })
                } else { None };
                let reference = if is_acc { Some(r.f32s(frames * STATES * k)) } else { None };
                Input { topo: Topo::new(n, k, width, rows, lc4m, lc4i), frames, l, ell, delta, draws, reference }
            }
        }

        struct Ws {
            u: Vec<L>, v: Vec<L>, avg: Vec<L>, ef: Vec<L>, g2: Vec<L>, prev: Vec<L>,
            em: Vec<L>, phi_prev: Vec<L>, ni: Vec<L>, hp: Vec<L>, le: Vec<L>, q: Vec<L>, c: Vec<L>,
            q2: Vec<L>, c2: Vec<L>, qs2: Vec<L>, cofr: Vec<L>, cofr2: Vec<L>, cof: Vec<L>, cof2: Vec<L>,
            spin: Vec<L>, chk: Vec<L>, cap2: Vec<L>, xh: Vec<L>, xf: Vec<L>,
            llr: Vec<L>, lt: Vec<L>, ellv: Vec<L>, h: Vec<L>,
            product: Vec<L>, phi_row: Vec<L>, agg: Vec<L>, gam: Vec<L>, frust: Vec<L>, viol: Vec<L>,
            jvp: Vec<L>, tangent: Vec<L>, force: Vec<L>, pre: Vec<L>, channel: Vec<L>, node_scale: Vec<L>,
            at: Vec<L>, fedge: Vec<L>, frow: Vec<L>, denrow: Vec<L>, gedge: Vec<L>, denom: Vec<L>,
            row_lamf: Vec<L>, row_ascale: Vec<L>, jpair: Vec<L>, mean_e: L, std_e: L, kappa_ch: f32,
            sr: Vec<L>, hard: Vec<L>, aa: Vec<L>, att: Vec<L>, fatt: Vec<L>, den: Vec<L>, yy: Vec<L>,
            p0: Vec<L>, p1: Vec<L>, s0: Vec<L>, s1: Vec<L>,
            p0b: Vec<L>, p1b: Vec<L>, s0b: Vec<L>, s1b: Vec<L>, pfull: L,
            qrow: Vec<L>, qrow2: Vec<L>, qs: Vec<L>, ms: Vec<L>, mn: Vec<L>, mc: Vec<L>,
            ms2: Vec<L>, mcf2: Vec<L>, dir: Vec<L>, dirbase: Vec<L>, qprev: Vec<L>, qprev2: Vec<L>,
            rms: L, bscale: L, lscale: L, tscale: L, cscale: L, delta: L, phim: L, phis: L,
            lanes: usize, first: usize, track: usize,
        }

        fn alloc(t: &Topo) -> Ws {
            let (k, m, w) = (t.k, t.m, t.width);
            Ws {
                u: vec![Z; k], v: vec![Z; k], avg: vec![Z; k], ef: vec![Z; k], g2: vec![Z; k],
                prev: vec![Z; k], phi_prev: vec![Z; k], ni: vec![Z; k], hp: vec![Z; m],
                em: vec![Z; m], le: vec![Z; k], q: vec![Z; k], c: vec![Z; m],
                q2: vec![Z; k], c2: vec![Z; m], qs2: vec![Z; w], cofr: vec![Z; w], cofr2: vec![Z; w], cof: vec![Z; w], cof2: vec![Z; w],
                spin: vec![Z; k], chk: vec![Z; k], cap2: vec![Z; k], xh: vec![Z; k], xf: vec![Z; k],
                llr: vec![Z; t.n], lt: vec![Z; t.n], ellv: vec![Z; 4 * (t.n / 2)], h: vec![Z; t.n],
                product: vec![Z; m], phi_row: vec![Z; m], agg: vec![Z; k], gam: vec![Z; k],
                frust: vec![Z; k], viol: vec![Z; k], jvp: vec![Z; k], tangent: vec![Z; k],
                force: vec![Z; k], pre: vec![Z; k], channel: vec![Z; k], node_scale: vec![Z; k],
                at: vec![Z; w], fedge: vec![Z; w], frow: vec![Z; m * w], denrow: vec![Z; m * w], gedge: vec![Z; w], denom: vec![Z; w],
                row_lamf: vec![Z; m], row_ascale: vec![Z; m], jpair: vec![Z; k], mean_e: Z, std_e: ONE,
                kappa_ch: 0.0, sr: vec![Z; w], hard: vec![Z; w], aa: vec![Z; w], att: vec![Z; w],
                fatt: vec![Z; w], den: vec![Z; w], yy: vec![Z; w], p0: vec![ONE; 2 * w + 1], p1: vec![Z; 2 * w + 1],
                s0: vec![ONE; w + 1], s1: vec![Z; w + 1],
                p0b: vec![ONE; w + 1], p1b: vec![Z; w + 1], s0b: vec![ONE; w + 1], s1b: vec![Z; w + 1],
                pfull: Z, qrow: vec![Z; w], qrow2: vec![Z; w], qs: vec![Z; w], ms: vec![Z; k],
                mn: vec![Z; k], mc: vec![Z; k], ms2: vec![Z; k], mcf2: vec![Z; k], dir: vec![Z; k], dirbase: vec![Z; k],
                qprev: vec![Z; k], qprev2: vec![Z; k],
                rms: Z, bscale: ONE, lscale: ONE, tscale: ONE, cscale: ONE, delta: Z, phim: Z, phis: ONE,
                lanes: 0, first: 0, track: 0,
            }
        }

        fn prepare(ws: &mut Ws, input: &Input, first: usize, lanes: usize, track: usize) {
            let n = input.topo.n;
            for lane in 0..WIDTH {
                for i in 0..n {
                    ws.llr[i][lane] = if lane < lanes { input.l[(first + lane) * n + i] } else { 0.0 };
                }
                ws.delta[lane] = if lane < lanes { input.delta[first + lane] } else { 0.0 };
            }
            for pair in 0..n / 2 {
                for j in 0..4 {
                    for lane in 0..WIDTH {
                        ws.ellv[pair * 4 + j][lane] = if lane < lanes {
                            input.ell[((first + lane) * (n / 2) + pair) * 4 + j]
                        } else { 0.0 };
                    }
                }
            }
            ws.first = first;
            ws.lanes = lanes;
            ws.track = track;
        }

        fn next_u64(x: &mut u64) -> u64 {
            *x ^= *x << 13; *x ^= *x >> 7; *x ^= *x << 17; *x
        }
        fn uni(x: &mut u64) -> f32 { (next_u64(x) >> 40) as f32 / 8388608.0 - 1.0 }
        fn irwin(x: &mut u64) -> f32 { uni(x) + uni(x) + uni(x) }
        fn make_draws(seed: u64, k: usize, m: usize, lanes: usize, input: Option<&Input>, first: usize, track: usize) -> Draws {
            if let Some(inp) = input {
                if let Some(src) = &inp.draws {
                    let bs = inp.frames * STATES;
                    let idx = |lane: usize| (first + lane) * STATES + track;
                    let mut grab = |src: &Vec<f32>, per: usize| {
                        let mut out = vec![0f32; lanes * per];
                        for lane in 0..lanes {
                            let g = idx(lane);
                            out[lane * per..(lane + 1) * per].copy_from_slice(&src[g * per..(g + 1) * per]);
                        }
                        out
                    };
                    let zu = grab(&src.zu, k); let zv = grab(&src.zv, k);
                    let ze = grab(&src.ze, m); let zh = grab(&src.zh, k); let zp = grab(&src.zp, m);
                    let mut zn = vec![0f32; 38 * lanes * k];
                    let mut zc = vec![0f32; 38 * lanes * m];
                    for t in 0..38 {
                        for lane in 0..lanes {
                            let g = idx(lane);
                            let sb = (t * bs + g) * k;
                            zn[(t * lanes + lane) * k..(t * lanes + lane + 1) * k].copy_from_slice(&src.zn[sb..sb + k]);
                            let scb = (t * bs + g) * m;
                            zc[(t * lanes + lane) * m..(t * lanes + lane + 1) * m].copy_from_slice(&src.zc[scb..scb + m]);
                        }
                    }
                    let zs = grab(&src.zs, 1).iter().map(|v| *v).collect();
                    let q0 = grab(&src.q0, k);
                    let q0b = grab(&src.q0b, k);
                    return Draws { zu, zv, ze, zh, zp, zn, zc, zs, q0, q0b };
                }
            }
            let mut x = seed.wrapping_mul(0x9E3779B97F4A7C15).wrapping_add(0xBF58476D1CE4E5B9) | 1;
            let mut zu = vec![0f32; lanes * k];
            let mut zv = vec![0f32; lanes * k];
            let mut ze = vec![0f32; lanes * m];
            let mut zh = vec![0f32; lanes * k];
            let mut zp = vec![0f32; lanes * m];
            for i in 0..lanes * k { zu[i] = uni(&mut x); zv[i] = uni(&mut x); zh[i] = irwin(&mut x); }
            for i in 0..lanes * m { ze[i] = irwin(&mut x); zp[i] = irwin(&mut x); }
            let mut zn = vec![0f32; 38 * lanes * k];
            let mut zc = vec![0f32; 38 * lanes * m];
            for v in &mut zn { *v = irwin(&mut x); }
            for v in &mut zc { *v = irwin(&mut x); }
            let mut zs = vec![0f32; lanes];
            for v in &mut zs { *v = uni(&mut x); }
            let mut q0 = vec![0f32; lanes * k];
            for v in &mut q0 { *v = uni(&mut x); }
            let mut q0b = vec![0f32; lanes * k];
            for v in &mut q0b { *v = uni(&mut x); }
            Draws { zu, zv, ze, zh, zp, zn, zc, zs, q0, q0b }
        }

        fn init(ws: &mut Ws, t: &Topo, p: &Params, draws: &Draws) {
            let (k, m, n, lanes) = (t.k, t.m, t.n, ws.lanes);
            for lane in 0..lanes {
                let mut sum = 0.0f32;
                for i in 0..n { let x = ws.llr[i][lane]; sum += x * x; }
                ws.rms[lane] = (sum / n as f32 + 1e-6).sqrt();
            }
            let (beta_snr, lam_snr, tap_snr, ch_snr) = (p.s("beta_snr"), p.s("lam_snr"), p.s("tap_snr"), p.s("ch_snr"));
            ws.bscale = ws.delta.map(|x| (beta_snr * x).exp());
            ws.lscale = ws.delta.map(|x| (lam_snr * x).exp());
            ws.tscale = ws.delta.map(|x| (tap_snr * x).exp());
            ws.cscale = ws.delta.map(|x| (ch_snr * x).exp());
            let (c0, su, sv, kappa0, pf, sem, sh, shp) =
                (p.s("c0"), p.s("sigma_u0"), p.s("sigma_v0"), p.s("kappa0"),
                 p.s("pert_floor"), p.s("sigma_em0"), p.s("sigma_h0"), p.s("sigma_hp0"));
            let sq = p.s("sigma_q0");
            for lane in 0..lanes {
                let rms = ws.rms[lane];
                let us = (p.s("a_div") * draws.zs[lane]).exp();
                for i in 0..k {
                    let r = ws.llr[i][lane];
                    let conf = tanh1(kappa0 * r.abs());
                    let low = pf + (1.0 - pf) * (1.0 - conf * conf);
                    let eps = if draws.zu[lane * k + i] < 0.0 { -1.0 } else { 1.0 };
                    ws.u[i][lane] = c0 * r + su * us * rms * low * (0.35 + 1.65 * (1.0 - conf)) * eps;
                    ws.v[i][lane] = sv * rms * draws.zv[lane * k + i];
                    ws.ni[i][lane] = sh * low * draws.zh[lane * k + i];
                    ws.q[i][lane] = sq * draws.q0[lane * k + i];
                    ws.q2[i][lane] = sq * draws.q0b[lane * k + i];
                    ws.le[i][lane] = 0.0;
                }
                for r in 0..m {
                    let lp = ws.llr[k + r][lane];
                    let cp = tanh1(kappa0 * lp.abs());
                    ws.hp[r][lane] = shp * us * (pf + (1.0 - pf) * (1.0 - cp * cp)) * draws.zp[lane * m + r];
                    ws.em[r][lane] = (sem * us * draws.ze[lane * m + r]).exp().clamp(0.2, 8.0);
                    ws.c[r][lane] = 0.0;
                    ws.c2[r][lane] = 0.0;
                }
            }
            ws.avg.fill(Z); ws.ef.fill(Z); ws.g2.fill(Z); ws.prev.fill(Z); ws.phi_prev.fill(Z);
            ws.kappa_ch = p.s("kappa_ch");
            for lane in 0..WIDTH {
                let mut pe = 0.0f32; let mut var = 1.0f32;
                for r in 0..m {
                    let q = sigmoid(-ws.llr[k + r][lane].abs());
                    pe += q; var += q * (1.0 - q);
                }
                ws.mean_e[lane] = pe;
                ws.std_e[lane] = var.sqrt();
            }
            for i in 0..k {
                let pair = i / 2;
                let (l0, l1, l2, l3) = (ws.ellv[pair * 4], ws.ellv[pair * 4 + 1],
                                         ws.ellv[pair * 4 + 2], ws.ellv[pair * 4 + 3]);
                ws.jpair[i] = smul(0.25, sub(sub(l0, l1), sub(l2, l3))).map(tanh1);
            }
        }

        #[target_feature(enable = "avx2,fma")]
        unsafe fn step(ws: &mut Ws, t: &Topo, p: &Params, g: &G, tidx: usize, mou: f32, draws: &Draws, level: u8) {
            let (k, m, n, w) = (t.k, t.m, t.n, t.width);
            let q2 = level == 4;
            let beta = mul(ws.bscale, [g.beta; WIDTH]);
            let rchk = g.delta_chk.exp();
            let beta_chk = mul(beta, [rchk; WIDTH]);
            for i in 0..k {
                let u = ws.u[i]; let v = ws.v[i]; let pv = ws.prev[i];
                let invd = t.degree[i].recip();
                let xb = add(u, smul(g.eta_nag, v));
                let x = mul(beta, xb);
                let xc = mul(beta_chk, sub(xb, smul(g.gamma_cav * invd, pv)));
                let cap = sc(1.0, mul(abs_l(xc), [g.inv_ucap; WIDTH]));
                ws.cap2[i] = mul(cap, cap);
                ws.xh[i] = xc;
                ws.xf[i] = x;
                ws.spin[i] = tanh8l!(clamp(x, -12.0, 12.0));
                ws.chk[i] = tanh8l!(clamp(div(xc, cap), -12.0, 12.0));
            }
            for (r, row) in t.rows.iter().enumerate() {
                let mut prod = ONE;
                for &c in row { prod = mul(prod, ws.chk[c]); }
                ws.product[r] = prod;
                let mut phi = Z;
                for &c in row { phi = add(phi, ws.phi_prev[c]); }
                ws.phi_row[r] = smul(1.0 / row.len().max(1) as f32, phi);
            }
            for i in 0..k {
                let u = ws.u[i]; let pv = ws.prev[i]; let li = ws.llr[i];
                ws.h[i] = clamp(add(smul(g.c_ext_qam, pv),
                                    smul(g.c_ext_u, sub(u, mul(smul(g.c_ch, ws.cscale), li)))), -18.0, 18.0);
            }
            for r in 0..m {
                ws.h[k + r] = atanh8(clamp(smul(g.alpha_loggap, ws.product[r]), -0.99995, 0.99995));
            }
            for pair in 0..n / 2 {
                let (c0, c1) = (2 * pair, 2 * pair + 1);
                let (h0, h1) = (ws.h[c0], ws.h[c1]);
                let (e0, e1, e2, e3) = (ws.ellv[pair * 4], ws.ellv[pair * 4 + 1],
                                         ws.ellv[pair * 4 + 2], ws.ellv[pair * 4 + 3]);
                let q0 = lse2(add(e0, h1), sub(e1, h1), add(e2, h1), sub(e3, h1));
                let q1v = lse2(add(e0, h0), sub(e2, h0), add(e1, h0), sub(e3, h0));
                ws.lt[c0] = add(smul(1.0 - g.q_qam, ws.llr[c0]), smul(g.q_qam, q0));
                ws.lt[c1] = add(smul(1.0 - g.q_qam, ws.llr[c1]), smul(g.q_qam, q1v));
            }
            ws.agg.fill(Z); ws.gam.fill(Z); ws.frust.fill(Z); ws.viol.fill(Z);
            ws.ms.fill(Z); ws.mn.fill(Z); ws.mc.fill(Z); ws.ms2.fill(Z); ws.mcf2.fill(Z);
            for (r, row) in t.rows.iter().enumerate() {
                let dcols = row.len();
                for e in 0..dcols { ws.sr[e] = ws.chk[row[e]]; }
                let sch = tanh8l!(clamp(smul(g.beta_par, add(ws.lt[k + r], smul(mou, ws.hp[r]))), -14.0, 14.0));
                let parity = mul(sch, ws.product[r]);
                let f_m = smul(0.5, sub(ONE, parity));
                let lam0 = g.lambda0 * (g.eta_rw * (t.weights[r] - 7.0) - g.gamma_c4 * t.lc4m[r]).exp();
                let mut arg = add(smul(g.k_cac, sub(ONE, ws.em[r])), smul(g.k_cac_hp, sub(ws.em[r], parity)));
                arg = add(arg, mul(smul(g.k_nb_sat, sub(ONE, f_m)), ws.phi_row[r]));
                arg = add(arg, mul(smul(g.k_nb_unsat, f_m), ws.phi_row[r]));
                let mut mean_chi = Z;
                for e in 0..dcols { mean_chi = add(mean_chi, sub(ONE, mul(ws.sr[e], ws.sr[e]))); }
                mean_chi = smul(1.0 / dcols.max(1) as f32, mean_chi);
                arg = add(arg, smul(g.k_par_conf, tanh8l!(smul(0.2, abs_l(ws.lt[k + r])))));
                arg = add(arg, smul(g.k_chi, sub(mean_chi, [0.5; WIDTH])));
                if mou > 0.0 {
                    let zc = ws.index_zc(draws, tidx, r, m);
                    arg = add(arg, mul(smul(g.sig_chk_log, f_m), zc));
                }
                let mut lam = mul(smul(lam0, ws.lscale), exp8l!(clamp(arg, -2.2, 2.2)));
                let mut ga = [g.gamma_a; WIDTH];
                let nm1 = (dcols as f32 - 1.0).max(1.0);
                let wm = nm1.sqrt();
                let mut qs_sum = Z;
                if level >= 3 {
                    for e in 0..dcols { ws.qrow[e] = ws.q[row[e]]; }
                    let mut qs = Z;
                    for e in 0..dcols { qs = add(qs, mul(ws.sr[e], ws.qrow[e])); }
                    qs_sum = qs;
                    let qsm = smul(1.0 / dcols.max(1) as f32, qs);
                    for e in 0..dcols {
                        let s2 = mul(ws.sr[e], ws.sr[e]);
                        ws.cofr[e] = mul(sub(ONE, s2), ws.qrow[e]);
                    }
                    cofactor(&ws.sr[..dcols], &ws.cofr[..dcols], dcols,
                             &mut ws.p0b, &mut ws.p1b, &mut ws.s0b, &mut ws.s1b, &mut ws.cof, &mut ws.pfull);
                    let dpq = clamp(div(mul(sch, ws.pfull), [wm; WIDTH]), -2.5, 2.5);
                    if q2 {
                        for e in 0..dcols { ws.qrow2[e] = ws.q2[row[e]]; }
                        let mut qs2 = Z;
                        for e in 0..dcols { qs2 = add(qs2, mul(ws.sr[e], ws.qrow2[e])); }
                        let qsm2 = smul(1.0 / dcols.max(1) as f32, qs2);
                        for e in 0..dcols {
                            let s2 = mul(ws.sr[e], ws.sr[e]);
                            ws.cofr2[e] = mul(sub(ONE, s2), ws.qrow2[e]);
                        }
                        cofactor(&ws.sr[..dcols], &ws.cofr2[..dcols], dcols,
                                 &mut ws.p0b, &mut ws.p1b, &mut ws.s0b, &mut ws.s1b, &mut ws.cof2, &mut ws.pfull);
                        let dpq2 = clamp(div(mul(sch, ws.pfull), [wm; WIDTH]), -2.5, 2.5);
                        let mut q2r = Z;
                        for e in 0..dcols { q2r = add(q2r, mul(ws.qrow2[e], ws.qrow2[e])); }
                        q2r = smul(1.0 / dcols.max(1) as f32, q2r);
                        let c1o = ws.c[r];
                        let c2o = ws.c2[r];
                        let mut carg1 = smul(p.w("w1_cc"), c1o);
                        carg1 = add(carg1, smul(p.w("w1_c2"), c2o));
                        carg1 = add(carg1, smul(p.w("w1_cq"), qsm));
                        carg1 = add(carg1, smul(p.w("w1_cp"), parity));
                        carg1 = add(carg1, smul(p.w("w1_ce"), clamp(sub(ws.em[r], [1.0; WIDTH]), -3.0, 3.0)));
                        carg1 = add(carg1, smul(p.w("w1_cf"), ws.phi_row[r]));
                        carg1 = add(carg1, [p.w("w1_c4") * t.lc4m[r] + p.w("b_c1"); WIDTH]);
                        let cv1 = add(smul(g.rho_c1, c1o), smul(1.0 - g.rho_c1, tanh8l!(carg1)));
                        ws.c[r] = cv1;
                        let mut carg2 = smul(p.w("w2_cc"), c2o);
                        carg2 = add(carg2, smul(p.w("w2_c1"), c1o));
                        carg2 = add(carg2, smul(p.w("w2_cd"), dpq2));
                        carg2 = add(carg2, smul(p.w("w2_ce2"), sub(q2r, [0.5; WIDTH])));
                        carg2 = add(carg2, smul(p.w("w2_cp"), parity));
                        carg2 = add(carg2, smul(p.w("w2_cf"), ws.phi_row[r]));
                        carg2 = add(carg2, [p.w("w2_c4") * t.lc4m[r] + p.w("b_c2"); WIDTH]);
                        let cv2 = add(smul(g.rho_c2, c2o), smul(1.0 - g.rho_c2, tanh8l!(carg2)));
                        ws.c2[r] = cv2;
                        let mut modl = smul(g.w_olam1, cv1);
                        modl = add(modl, smul(g.w_olam2, cv2));
                        lam = mul(lam, exp8l!(clamp(modl, -0.6, 0.6)));
                        let mut modg = smul(g.w_oga1, cv1);
                        modg = add(modg, smul(g.w_oga2, cv2));
                        ga = clamp(mul([g.gamma_a; WIDTH], exp8l!(clamp(modg, -0.35, 0.35))), 0.15, 1.15);
                        let _ = (dpq, qsm2);
                    } else {
                        let co = ws.c[r];
                        let mut carg = smul(p.w("w_cc"), co);
                        carg = add(carg, smul(p.w("w_cq"), qsm));
                        carg = add(carg, smul(p.w("w_cd"), dpq));
                        carg = add(carg, smul(p.w("w_cp"), parity));
                        carg = add(carg, smul(p.w("w_ce"), clamp(sub(ws.em[r], [1.0; WIDTH]), -3.0, 3.0)));
                        carg = add(carg, smul(p.w("w_cf"), ws.phi_row[r]));
                        carg = add(carg, [p.w("w_c4") * t.lc4m[r] + p.w("b_c"); WIDTH]);
                        let cv = add(smul(g.rho_c, co), smul(1.0 - g.rho_c, tanh8l!(carg)));
                        ws.c[r] = cv;
                        lam = mul(lam, exp8l!(clamp(smul(g.w_olam, cv), -0.6, 0.6)));
                        ga = clamp(mul([g.gamma_a; WIDTH], exp8l!(clamp(smul(g.w_oga, cv), -0.35, 0.35))), 0.15, 1.15);
                    }
                }
                let a_scale = mul([g.alpha_loggap; WIDTH], sch);
                let lam_f = div(mul(lam, sub(ONE, smul(g.omega, parity))), sc(1.0, smul(g.tau, parity)));
                ws.p0[0] = ONE; ws.s0[0] = ONE;
                for e in 0..dcols { ws.p0[e + 1] = mul(ws.p0[e], ws.sr[e]); }
                ws.s0[dcols] = ONE;
                for e in (0..dcols).rev() { ws.s0[e] = mul(ws.s0[e + 1], ws.sr[e]); }
                for e in 0..dcols {
                    let excl = mul(ws.p0[e], ws.s0[e + 1]);
                    let a = clamp(mul(a_scale, excl), -0.99999, 0.99999);
                    let pw = smul(-0.5, sub(ONE, ga));
                    let l = ln8l!(add(mul(a, a), [1e-7; WIDTH]));
                    let a_t = clamp(mul(a, exp8l!(mul(pw, l))), -0.99999, 0.99999);
                    let at2 = smul(2.0, atanh8(a_t));
                    let fe = div(smul(2.0, a_t), clamp(add(ONE, parity), g.eps_fe, f32::INFINITY));
                    let fraw = add(smul(1.0 - g.w_fe, mul(lam_f, at2)), smul(g.w_fe, mul(lam, fe)));
                    let mf = g.log_mf.exp();
                    let f = smul(mf, tanh8l!(div(fraw, [mf; WIDTH])));
                    let s2 = mul(ws.sr[e], ws.sr[e]);
                    let mut chi = sub(ONE, s2);
                    chi = mul(chi, exp8l!(smul(g.p_chi - 1.0, ln8l!(chi.map(|v| v.max(1e-12))))));
                    let rho = std::array::from_fn(|lane| {
                        if a_t[lane].abs() <= 1e-3 { 2.0 + (2.0 / 3.0) * a_t[lane] * a_t[lane] }
                        else { (at2[lane].abs() / a_t[lane].abs()).clamp(2.0, 16.0) }
                    });
                    ws.aa[e] = a_t; ws.att[e] = at2; ws.den[e] = sub(ONE, mul(a_t, a_t));
                    ws.yy[e] = mul(chi, rho); ws.fatt[e] = f;
                }
                let _ = &ws.hard;
                if g.lam_dsb != 0.0 {
                    for e in 0..dcols { ws.hard[e] = tanh8l!(clamp(smul(g.beta_hard, ws.xh[row[e]]), -12.0, 12.0)); }
                    ws.p1[0] = ONE; ws.s1[0] = ONE;
                    for e in 0..dcols { ws.p1[e + 1] = mul(ws.p1[e], ws.hard[e]); }
                    ws.s1[dcols] = ONE;
                    for e in (0..dcols).rev() { ws.s1[e] = mul(ws.s1[e + 1], ws.hard[e]); }
                    for e in 0..dcols { ws.hard[e] = mul(ws.p1[e], ws.s1[e + 1]); }
                } else {
                    for e in 0..dcols { ws.hard[e] = Z; }
                }
                for e in 0..dcols { ws.s1[e] = mul(ws.sr[e], ws.sr[e]); }
                cofactor(&ws.s1[..dcols], &ws.yy[..dcols], dcols, &mut ws.p0, &mut ws.p1,
                         &mut ws.p0b, &mut ws.p1b, &mut ws.att, &mut ws.pfull);
                let num = mul(lam, a_scale);
                let num = mul(num, num);
                for e in 0..dcols {
                    let coeff = ws.att[e];
                    let ge = mul(div(num, ws.den[e].map(|v| v.max(0.02))), coeff);
                    let mut f = ws.fatt[e];
                    if g.lam_dsb != 0.0 { f = add(f, mul(smul(g.lam_dsb, mul(lam, sch)), ws.hard[e])); }
                    ws.fedge[e] = f;
                    ws.frow[r * w + e] = f;
                    ws.denrow[r * w + e] = ws.den[e];
                    ws.gedge[e] = ge;
                }
                ws.row_lamf[r] = lam_f;
                ws.row_ascale[r] = a_scale;
                for e in 0..dcols {
                    let c = row[e];
                    let at_ = ws.aa[e];
                    let invd = t.degree[c].recip();
                    let a0 = ws.agg[c]; ws.agg[c] = add(a0, ws.fedge[e]);
                    let g0 = ws.gam[c]; ws.gam[c] = add(g0, ws.gedge[e]);
                    let fr = ws.frust[c]; ws.frust[c] = add(fr, f_m);
                    if level >= 3 {
                        let signed = mul(at_, ws.c[r]);
                        let nb = div(sub(qs_sum, mul(ws.sr[e], ws.qrow[e])), [nm1; WIDTH]);
                        let nbo = mul(at_, nb);
                        ws.ms[c] = add(ws.ms[c], smul(invd, signed));
                        ws.mn[c] = add(ws.mn[c], smul(invd, nbo));
                        let cofe = div(mul(sch, ws.cof[e]), [wm; WIDTH]);
                        ws.mc[c] = add(ws.mc[c], smul(invd, cofe));
                        if q2 {
                            ws.ms2[c] = add(ws.ms2[c], smul(invd, mul(at_, ws.c2[r])));
                            let cofe2 = div(mul(sch, ws.cof2[e]), [wm; WIDTH]);
                            ws.mcf2[c] = add(ws.mcf2[c], smul(invd, cofe2));
                        }
                    }
                }
                let spr = row.iter().fold(ONE, |acc, &c| {
                    mul(acc, std::array::from_fn(|lane| if ws.xf[c][lane] < 0.0 { -1.0 } else { 1.0 }))
                });
                let gp = std::array::from_fn(|lane| if ws.llr[k + r][lane] < 0.0 { -1.0 } else { 1.0 });
                let vv = smul(0.5, sub(ONE, mul(gp, spr)));
                for &c in row { let x = ws.viol[c]; ws.viol[c] = add(x, vv); }
                ws.em[r] = add(smul(g.rho_cac, ws.em[r]), smul(1.0 - g.rho_cac, parity));
                ws.hp[r] = smul(mou * g.rho_hp, ws.hp[r]);
            }
            for lane in 0..WIDTH {
                let mut sum = 0.0f32;
                for i in 0..k { sum += ws.frust[i][lane] * t.degree[i].recip(); }
                let mean = sum / k as f32;
                let mut sq = 0.0f32;
                for i in 0..k { let x = ws.frust[i][lane] * t.degree[i].recip() - mean; sq += x * x; }
                ws.phim[lane] = mean;
                ws.phis[lane] = (sq / k as f32).sqrt();
            }
            for i in 0..k { ws.qprev[i] = ws.q[i]; ws.qprev2[i] = ws.q2[i]; }
            for i in 0..k {
                let invd = t.degree[i].recip();
                let logd = t.degree[i].max(1.0).ln();
                let phi = smul(invd, ws.frust[i]);
                let ds = (-g.gamma_deg * logd).exp();
                let tap0 = mul(smul(g.gamma_tap, mul(ws.tscale, ws.bscale)),
                               mul([rchk * (-g.gamma_tap_deg * logd + g.gamma_tap_c4 * t.lc4i[i]).exp(); WIDTH],
                                   mul(ws.gam[i], ws.avg[i])));
                let pre = add(ONE, smul(g.c_pre_log, ws.gam[i])).map(|v| v.max(1e-6).sqrt());
                let mut ceff = div(sub(smul(ds, ws.agg[i]), tap0), pre);
                if g.g_nl != 0.0 { ceff = sub(ceff, mul(smul(g.g_nl, ws.agg[i]), tanh8l!(smul(g.c_nl, ws.gam[i])))); }
                let csfc = add(ceff, smul(g.k_sfc, sub(ceff, ws.ef[i])));
                let s2 = mul(ws.spin[i], ws.spin[i]);
                let kappa = std::array::from_fn(|lane| if ws.spin[i][lane] * csfc[lane] >= 0.0 { g.kappa_gate } else { g.kappa_opp });
                let mut check = mul(sub(ONE, mul(kappa, s2)), csfc);
                if level >= 3 {
                    for lane in 0..WIDTH {
                        ws.le[i][lane] = g.rho_ecac * ws.le[i][lane] + (1.0 - g.rho_ecac) * (g.alpha_ecac - s2[lane]);
                    }
                    check = mul(check, exp8l!(clamp(smul(g.k_ecac, ws.le[i]), -1.5, 1.5)));
                }
                ws.prev[i] = check;
                ws.phi_prev[i] = phi;
                let lt_i = ws.lt[i];
                let channel = mul(smul(g.c_ch, ws.cscale), mul(sub(ONE, smul(g.rho_ch, s2)), lt_i));
                let mut force = add(add(add(channel, mul([g.eta_tr; WIDTH],
                    mul(ws.spin[i], sub(ONE, smul(0.99, s2)).map(|v| v.sqrt())))), check), smul(-1.0, ws.u[i]));
                let direction = add(smul(g.c_f, force), smul(g.c_v, ws.v[i]));
                if level >= 3 {
                    let partner = i ^ 1;
                    if q2 {
                        let q_qam1 = mul(ws.jpair[i], ws.qprev[partner]);
                        let q_qam2 = mul(ws.jpair[i], ws.qprev2[partner]);
                        let mut q1arg = smul(p.w("w1_qq"), ws.qprev[i]);
                        q1arg = add(q1arg, smul(p.w("w_q12"), ws.qprev2[i]));
                        q1arg = add(q1arg, smul(p.w("w1_qs"), ws.ms[i]));
                        q1arg = add(q1arg, smul(p.w("w1_qn"), ws.mn[i]));
                        q1arg = add(q1arg, smul(p.w("w1_qp"), q_qam1));
                        q1arg = add(q1arg, smul(p.w("w1_qu"), tanh8l!(smul(0.2, ws.u[i]))));
                        q1arg = add(q1arg, smul(p.w("w1_ql"), tanh8l!(smul(0.2, lt_i))));
                        q1arg = add(q1arg, smul(p.w("w1_qf"), tanh8l!(smul(0.2, ceff))));
                        let q1n = add(smul(g.rho_q1, ws.qprev[i]), smul(1.0 - g.rho_q1, tanh8l!(q1arg)));
                        ws.q[i] = q1n;
                        let mut q2arg = smul(p.w("w2_qq"), ws.qprev2[i]);
                        q2arg = add(q2arg, smul(p.w("w_q21"), ws.qprev[i]));
                        q2arg = add(q2arg, smul(p.w("w2_qs"), ws.ms2[i]));
                        q2arg = add(q2arg, smul(p.w("w2_qc"), ws.mcf2[i]));
                        q2arg = add(q2arg, smul(p.w("w2_qp"), q_qam2));
                        q2arg = add(q2arg, smul(p.w("w2_qu"), tanh8l!(smul(0.2, ws.u[i]))));
                        q2arg = add(q2arg, smul(p.w("w2_ql"), tanh8l!(smul(0.2, lt_i))));
                        q2arg = add(q2arg, smul(p.w("w2_qf"), tanh8l!(smul(0.2, ceff))));
                        let q2n = add(smul(g.rho_q2, ws.qprev2[i]), smul(1.0 - g.rho_q2, tanh8l!(q2arg)));
                        ws.q2[i] = q2n;
                        let mut ftq = smul(g.c_tq1, q1n);
                        ftq = add(ftq, smul(g.c_tq2, q2n));
                        force = add(force, clamp(ftq, -4.0, 4.0));
                        let mut ftm = smul(g.c_tms1, ws.ms[i]);
                        ftm = add(ftm, smul(g.c_tms2, ws.ms2[i]));
                        force = add(force, clamp(ftm, -4.0, 4.0));
                        force = add(force, clamp(smul(g.c_tnb, ws.mn[i]), -4.0, 4.0));
                        force = add(force, clamp(smul(g.c_tcof, ws.mcf2[i]), -4.0, 4.0));
                    } else {
                        let q_qam = mul(ws.jpair[i], ws.qprev[partner]);
                        let mut qarg = smul(p.w("w_qq"), ws.qprev[i]);
                        qarg = add(qarg, smul(p.w("w_qs"), ws.ms[i]));
                        qarg = add(qarg, smul(p.w("w_qn"), ws.mn[i]));
                        qarg = add(qarg, smul(p.w("w_qc"), ws.mc[i]));
                        qarg = add(qarg, smul(p.w("w_qp"), q_qam));
                        qarg = add(qarg, smul(p.w("w_qu"), tanh8l!(smul(0.2, ws.u[i]))));
                        qarg = add(qarg, smul(p.w("w_ql"), tanh8l!(smul(0.2, lt_i))));
                        qarg = add(qarg, smul(p.w("w_qf"), tanh8l!(smul(0.2, ceff))));
                        let qn = add(smul(g.rho_q, ws.qprev[i]), smul(1.0 - g.rho_q, tanh8l!(qarg)));
                        ws.q[i] = qn;
                        force = add(force, clamp(smul(g.c_tq, qn), -4.0, 4.0));
                        force = add(force, clamp(smul(g.c_tms, ws.ms[i]), -4.0, 4.0));
                        force = add(force, clamp(smul(g.c_tnb, ws.mn[i]), -4.0, 4.0));
                        force = add(force, clamp(smul(g.c_tcof, ws.mc[i]), -4.0, 4.0));
                    }
                }
                ws.force[i] = force;
                ws.channel[i] = channel;
                ws.pre[i] = pre;
                ws.dir[i] = direction;
                ws.node_scale[i] = mul(div(smul(ds, ONE), pre), mul(sub(ONE, mul(kappa, s2)), [1.0 + g.k_sfc; WIDTH]));
                ws.avg[i] = add(smul(g.ema, ws.avg[i]), smul(1.0 - g.ema, ws.chk[i]));
                ws.ef[i] = add(smul(g.rho_sfc, ws.ef[i]), smul(1.0 - g.rho_sfc, ceff));
                let chi = sub(ONE, mul(ws.chk[i], ws.chk[i]));
                let bounded = chi.map(|v| v.max(1e-6));
                let generalized = if g.p_hvp == 1.0 { chi } else { bounded.map(|v| v.powf(g.p_hvp)) };
                ws.tangent[i] = div(mul(smul(rchk, beta), add(generalized, [g.eps_hvp; WIDTH])), ws.cap2[i]);
            }
            for i in 0..k { ws.dirbase[i] = ws.dir[i]; }
            for i in 0..k {
                let mut direction = ws.dirbase[i];
                if level >= 3 {
                    let partner = i ^ 1;
                    let s2p = mul(ws.spin[partner], ws.spin[partner]);
                    direction = add(direction, mul(mul([g.c_qam_hvp; WIDTH], ws.jpair[i]),
                                                   mul(sub(ONE, s2p), ws.dirbase[partner])));
                }
                ws.dir[i] = direction;
            }
            ws.jvp.fill(Z);
            for (r, row) in t.rows.iter().enumerate() {
                let dcols = row.len();
                for e in 0..dcols { ws.sr[e] = ws.chk[row[e]]; }
                for e in 0..dcols {
                    let c = row[e];
                    let dir_e = if g.gamma_nb == 0.0 {
                        ws.dir[c]
                    } else {
                        add(ws.dir[c], smul(-g.gamma_nb * g.c_f, mul(ws.node_scale[c], ws.frow[r * w + e])))
                    };
                    ws.hard[e] = mul(ws.tangent[c], mul(tanh8l!(smul(0.125, dir_e)), [8.0; WIDTH]));
                }
                cofactor(&ws.sr[..dcols], &ws.hard[..dcols], dcols, &mut ws.p0, &mut ws.p1,
                         &mut ws.s0b, &mut ws.s1b, &mut ws.s0, &mut ws.pfull);
                let fac = mul(smul(2.0, ws.row_lamf[r]), ws.row_ascale[r]);
                for e in 0..dcols {
                    let coeff = ws.s0[e];
                    let f = div(fac, ws.denrow[r * w + e].map(|v| v.max(0.04)));
                    let c = row[e];
                    let x = ws.jvp[c];
                    ws.jvp[c] = add(x, mul(f, coeff));
                }
            }
            for i in 0..k {
                let logd = t.degree[i].max(1.0).ln();
                let ds = (-g.gamma_deg * logd).exp();
                let cav = div(sub(smul(ds, ws.jvp[i]), mul(smul(g.gamma_hvp_echo, ws.gam[i]), ws.chk[i])), ws.pre[i]);
                let mut force = add(ws.force[i], smul(g.eta_hvp, clamp(cav, -18.0, 18.0)));
                if mou > 0.0 {
                    let kch = ws.kappa_ch;
                    let gate = mul([mou * g.g_low; WIDTH], sub(ONE, mul(tanh8l!(smul(kch, abs_l(ws.lt[i]))),
                                                                                 tanh8l!(smul(kch, abs_l(ws.lt[i]))))));
                    let z = ws.index_zn(draws, tidx, i, k, m);
                    let rnd = mul(ws.rms, z);
                    let ni = smul(mou, add(smul(g.rho_ou, ws.ni[i]), mul(smul(g.sig_ou, ws.phi_prev[i]), rnd)));
                    ws.ni[i] = ni;
                    force = sub(force, mul(ws.channel[i], gate));
                    force = add(force, smul(g.c_ou * mou, ni));
                    let level2 = add(add([g.sig_base_log; WIDTH], smul(g.sig_frust_log, ws.phi_prev[i])),
                                     smul(g.sig_unc_log, sub(ONE, mul(ws.spin[i], ws.spin[i]))));
                    force = add(force, mul(level2, rnd));
                } else {
                    ws.ni[i] = Z;
                }
                let g2 = add(smul(g.rho_rms, ws.g2[i]), mul(smul(1.0 - g.rho_rms, force), force));
                let v = add(mul([g.mu; WIDTH], ws.v[i]), div(mul([g.dt; WIDTH], force),
                    add(ONE, smul(g.c_rms_log, g2)).map(|v| v.max(1e-6).sqrt())));
                ws.u[i] = add(ws.u[i], v);
                ws.v[i] = v;
                ws.g2[i] = g2;
            }
        }

        impl Ws {
            fn index_zn(&self, d: &Draws, t: usize, i: usize, k: usize, _m: usize) -> L {
                let mut out = [0f32; WIDTH];
                for l in 0..WIDTH { out[l] = if l < self.lanes { d.zn[(t * self.lanes + l) * k + i] } else { 0.0 }; }
                out
            }
            fn index_zc(&self, d: &Draws, t: usize, r: usize, m: usize) -> L {
                let mut out = [0f32; WIDTH];
                for l in 0..WIDTH { out[l] = if l < self.lanes { d.zc[(t * self.lanes + l) * m + r] } else { 0.0 }; }
                out
            }
        }

        #[target_feature(enable = "avx2,fma")]
        unsafe fn run_trajectory(ws: &mut Ws, t: &Topo, p: &Params, draws: &Draws, level: u8, steps: usize) {
            for tidx in 0..steps {
                let g = G::new(p, tidx);
                let mou = ((38.0 - tidx as f32) / 8.0).clamp(0.0, 1.0);
                unsafe { step(ws, t, p, &g, tidx, mou, draws, level); }
            }
        }

        fn time_v6(input: &Input, frames: usize, rounds: usize) -> (f64, f64) {
            let t = &input.topo;
            let cfg = choose_config(t.n, t.k, 8.0, 6.2);
            let bucket = decode_bucket(cfg.encoded);
            let mut full = Vec::with_capacity(t.m);
            for (r, row) in t.rows.iter().enumerate() {
                let mut v = row.clone();
                v.push(t.k + r);
                full.push(v);
            }
            let code = eliminate(&Graph::from_rows(full, t.n));
            let sched = Schedule::new(&bucket, &code.graph, snr_offset(t.n, t.m, 6.2));
            let mut best = f64::INFINITY;
            let mut last = 0.0;
            for _ in 0..rounds {
                let mut work = Workspace::new(&code);
                let start = Instant::now();
                let mut tile = 0;
                for chunk in input.l.chunks(t.n * WIDTH) {
                    let first = tile * WIDTH;
                    let lanes = chunk.len() / t.n;
                    let has = work.prepare(&code, chunk, true, 6.2);
                    for s in 0..STATES { work.run(&code, &sched, first, s, lanes, has); }
                    tile += 1;
                    if first + lanes >= frames { break; }
                }
                last = start.elapsed().as_secs_f64();
                best = best.min(last);
            }
            (best, last)
        }

        #[target_feature(enable = "avx2,fma")]
        unsafe fn time_arm(p: &Params, input: &Input, frames: usize, rounds: usize, level: u8) -> (f64, f64) {
            let t = &input.topo;
            let mut best = f64::INFINITY;
            let mut last = 0.0;
            for _ in 0..rounds {
                let mut ws = alloc(t);
                let start = Instant::now();
                let mut first = 0usize;
                while first < frames {
                    let lanes = (frames - first).min(WIDTH);
                    for s in 0..STATES {
                        prepare(&mut ws, input, first, lanes, s);
                        let draws = make_draws((first * STATES + s) as u64 + 1, t.k, t.m, lanes, None, first, s);
                        init(&mut ws, t, p, &draws);
                        unsafe { run_trajectory(&mut ws, t, p, &draws, level, STEPS); }
                    }
                    first += lanes;
                }
                last = start.elapsed().as_secs_f64();
                best = best.min(last);
            }
            (best, last)
        }

        #[target_feature(enable = "avx2,fma")]
        unsafe fn accuracy(p: &Params, input: &Input, level: u8) -> f64 {
            let t = &input.topo;
            let mut ws = alloc(t);
            let mut out = vec![0f32; input.frames * STATES * t.k];
            let lanes = input.frames.min(WIDTH);
            for s in 0..STATES {
                prepare(&mut ws, input, 0, lanes, s);
                let draws = make_draws(1, t.k, t.m, lanes, Some(input), 0, s);
                init(&mut ws, t, p, &draws);
                unsafe { run_trajectory(&mut ws, t, p, &draws, level, 1); }
                for lane in 0..lanes {
                    for i in 0..t.k { out[(lane * STATES + s) * t.k + i] = ws.u[i][lane]; }
                }
            }
            let reference = input.reference.as_ref().unwrap();
            let mut diff = 0.0f32;
            for (a, b) in out.iter().zip(reference) { diff = diff.max((a - b).abs()); }
            diff as f64
        }

        fn unit_errors() -> (f64, f64, f64, f64) {
            let (mut et, mut ee, mut el, mut ea) = (0f64, 0f64, 0f64, 0f64);
            let (mut wy, mut wl, mut wa, mut wat) = (0f32, 0f32, 0f32, 0f32);
            for i in -3000..=3000 {
                let x = i as f32 / 250.0;
                let t = unsafe { tanh8([x; WIDTH])[0] };
                et = et.max((t - tanh1(x)).abs() as f64);
                let xx = i as f32 / 150.0;
                let e = unsafe { exp8([xx; WIDTH])[0] };
                ee = ee.max(((e as f64) - (xx as f64).exp()).abs() / (xx as f64).exp().max(1e-30));
                let y = 0.01 + (i as f32 + 3000.0) / 30.0;
                let l = unsafe { ln8([y; WIDTH])[0] };
                let err = ((l as f64) - (y as f64).ln()).abs();
                if err > el { el = err; wy = y; wl = l; }
                let a = i as f32 / 3000.0 * 0.9999;
                let at = atanh8([a; WIDTH])[0];
                let aerr = (at as f64 - (a as f64).atanh()).abs();
                if aerr > ea { ea = aerr; wa = a; wat = at; }
            }
            eprintln!("worst ln y={wy} got={wl} want={}", (wy as f64).ln());
            eprintln!("worst atanh x={wa} got={wat} want={}", (wa as f64).atanh());
            (et, ee, el, ea)
        }

        pub fn run() {
            let args: Vec<String> = std::env::args().collect();
            let work = &args[1];
            let out = &args[2];
            if args.get(3).map(|s| s == "unit").unwrap_or(false) {
                let (ue_t, ue_e, ue_l, ue_a) = unit_errors();
                println!("unit errors tanh {ue_t:.3e} exp {ue_e:.3e} ln {ue_l:.3e} atanh {ue_a:.3e}");
                return;
            }
            if args.get(3).map(|s| s == "acc").unwrap_or(false) {
                let file = args.get(4).map(|s| s.as_str()).unwrap_or("Apex_Q1_Cof.txt");
                let level: u8 = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(3);
                let accfile = args.get(6).map(|s| s.as_str()).unwrap_or("acc_Apex_Q1_Cof.bin");
                let p = Params::load(&format!("{work}/{file}"));
                let acc = Input::load(&format!("{work}/{accfile}"));
                let diff = unsafe { accuracy(&p, &acc, level) };
                println!("accuracy {file} {diff:.9e}");
                return;
            }
            let timing = Input::load(&format!("{work}/w3_input.bin"));
            let full_frames: usize = std::env::var("T35_FRAMES").ok().and_then(|s| s.parse().ok()).unwrap_or(500);
            let (v6_b64, _) = time_v6(&timing, 64, 3);
            let (v6_full, _) = time_v6(&timing, full_frames, 1);
            let mut lines: Vec<String> = Vec::new();
            lines.push(format!("\"V6\":{{\"b64_ms\":{:.3},\"scaled_500_s\":{:.4},\"full_500_s\":{:.4},\"ms_per_step\":{:.4},\"projected_online_s\":59.2}}",
                               v6_b64 * 1000.0, v6_b64 * 500.0 / 64.0, v6_full, v6_b64 * 1000.0 / STEPS as f64));
            let specs = [("Apex_Q1_Cof", "Apex_Q1_Cof.txt", 3u8), ("Apex_Q2_Cof", "Apex_Q2_Cof.txt", 4u8)];
            let mut acc_rows: Vec<(String, f64)> = Vec::new();
            for (name, file, level) in specs {
                let path = format!("{work}/{file}");
                if !std::path::Path::new(&path).exists() { continue; }
                let p = Params::load(&path);
                let (b64, _) = unsafe { time_arm(&p, &timing, 64, 3, level) };
                let (full, _) = unsafe { time_arm(&p, &timing, full_frames, 1, level) };
                let projected = 59.2 * full / v6_full;
                lines.push(format!("\"{name}\":{{\"b64_ms\":{:.3},\"scaled_500_s\":{:.4},\"full_500_s\":{:.4},\"ms_per_step\":{:.4},\"projected_online_s\":{:.4}}}",
                                   b64 * 1000.0, b64 * 500.0 / 64.0, full, b64 * 1000.0 / STEPS as f64, projected));
                let acc = Input::load(&format!("{work}/acc_{name}.bin"));
                let d = unsafe { accuracy(&p, &acc, level) };
                eprintln!("accuracy {name} {d:.6e}");
                acc_rows.push((name.to_string(), d));
            }
            let (ue_t, ue_e, ue_l, ue_a) = unit_errors();
            eprintln!("unit errors tanh {ue_t:.3e} exp {ue_e:.3e} ln {ue_l:.3e} atanh {ue_a:.3e}");
            let acc_json = acc_rows.iter().map(|(n, d)| format!("\"{n}\":{d:.6e}")).collect::<Vec<_>>().join(",");
            let acc_pass = acc_rows.iter().all(|(_, d)| *d < 1e-3);
            let json = format!("{{\"config\":{{\"threads\":1,\"steps\":{STEPS},\"states\":{STATES},\"frames\":{full_frames}}},\"arms\":{{{}}},\"unit_errors\":{{\"tanh\":{ue_t:.6e},\"exp\":{ue_e:.6e},\"ln\":{ue_l:.6e},\"atanh\":{ue_a:.6e}}},\"accuracy\":{{{acc_json}}},\"accuracy_threshold\":1e-3,\"accuracy_passed\":{acc_pass}}}\n",
                               lines.join(","));
            fs::write(out, &json).expect("write json");
            println!("{}", json);
        }
    }
}

fn main() { v6::bench::run(); }
