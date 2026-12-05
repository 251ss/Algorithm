// Task 33 Phase 0: real compiled AVX2 single-thread benchmark.
//
// V6 timing calls the exact frozen `submission/main_v15.rs` kernel, included through
// `bench_v6_core.rs` (the identical file with only its crate-level `//!` doc lines
// turned into `//`).  The GE-MM arms are a lean port of `src/probe_t33.py::dynamics`
// with an 8-wide AVX2 Padé [7/6] tanh kernel (three halvings plus doublings, max
// error < 5e-7 on |x| <= 12).
//
// Usage: bench_t33.exe <workdir> <out.json>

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
        fn sc(a: f32, b: L) -> L { std::array::from_fn(|i| a + b[i]) }
        #[inline(always)]
        fn clamp(a: L, lo: f32, hi: f32) -> L { a.map(|x| x.clamp(lo, hi)) }
        #[inline(always)]
        fn tanh1(x: f32) -> f32 { x.tanh() }
        #[inline(always)]
        fn sigmoid(x: f32) -> f32 { 1.0 / (1.0 + (-x).exp()) }
        #[inline(always)]
        fn atanh1(x: f32) -> f32 { x.atanh() }
        #[inline(always)]
        fn atanh_l(a: L) -> L { a.map(atanh1) }
        #[inline(always)]
        fn exp_l(a: L) -> L { a.map(f32::exp) }
        #[inline(always)]
        fn log_l(a: L) -> L { a.map(f32::ln) }
        #[inline(always)]
        fn tanh_l(a: L) -> L { a.map(tanh1) }
        #[inline(always)]
        fn abs_l(a: L) -> L { a.map(f32::abs) }
        #[inline(always)]
        fn sig_l(a: L) -> L { a.map(sigmoid) }
        #[inline(always)]
        fn lse2(a0: f32, a1: f32, b0: f32, b1: f32) -> f32 {
            let (ma, mb) = (a0.max(a1), b0.max(b1));
            (ma - mb) + ((1.0 + (a0.min(a1) - ma).exp()) / (1.0 + (b0.min(b1) - mb).exp())).ln()
        }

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

        macro_rules! tanh8l { ($x:expr) => { unsafe { tanh8($x) } } }

        struct Net { fi: usize, fo: usize, w: Vec<f32>, b: Vec<f32> }

        struct Nets<'a> { check_net: &'a Net, check_head: &'a Net, even_head: &'a Net,
                         odd_net: &'a Net, force_head: &'a Net }

        struct Params {
            d: usize,
            curve: HashMap<String, Vec<f32>>,
            scalar: HashMap<String, f32>,
            net: HashMap<String, Net>,
        }

        impl Params {
            fn load(path: &str) -> Self {
                let text = fs::read_to_string(path).expect("params file");
                let mut curve = HashMap::new();
                let mut scalar = HashMap::new();
                let mut net = HashMap::new();
                let mut d = 0usize;
                for line in text.lines() {
                    let mut it = line.split_whitespace();
                    match it.next() {
                        Some("T33P") => { d = it.next().unwrap().parse().unwrap(); }
                        Some("CURVE") => {
                            let name = it.next().unwrap().to_string();
                            let values: Vec<f32> = it.map(|x| x.parse().unwrap()).collect();
                            curve.insert(name, values);
                        }
                        Some("SCALAR") => {
                            let name = it.next().unwrap().to_string();
                            scalar.insert(name, it.next().unwrap().parse().unwrap());
                        }
                        Some("NET") => {
                            let name = it.next().unwrap().to_string();
                            let fi = it.next().unwrap().parse().unwrap();
                            let fo = it.next().unwrap().parse().unwrap();
                            let bias: usize = it.next().unwrap().parse().unwrap();
                            let mut values: Vec<f32> = it.map(|x| x.parse().unwrap()).collect();
                            let b = if bias == 1 { values.split_off(fi * fo) } else { Vec::new() };
                            net.insert(name, Net { fi, fo, w: values, b });
                        }
                        _ => {}
                    }
                }
                Params { d, curve, scalar, net }
            }
            fn c(&self, name: &str, t: usize) -> f32 { self.curve[name][t] }
            fn s(&self, name: &str) -> f32 { self.scalar[name] }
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
                    gamma_deg, gamma_tap_deg, gamma_c4, gamma_tap_c4, gamma_nb, p_hvp, gamma_cav,
                    rho_z, rho_a, gamma_a, lam_dsb, beta_hard, c_trans, rho_q, rho_c);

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
            zn: Vec<f32>, zc: Vec<f32>, q0: Vec<f32>,
        }

        struct Input {
            topo: Topo, frames: usize, l: Vec<f32>, ell: Vec<f32>, delta: Vec<f32>,
            draws: Option<Draws>, reference: Option<Vec<f32>>,
        }

        impl Input {
            fn load(path: &str, d: usize) -> Self {
                let data = fs::read(path).expect("input file");
                let is_acc = &data[0..4] == b"T33A";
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
                        q0: r.f32s(bs * k * d),
                    })
                } else { None };
                let reference = if is_acc { Some(r.f32s(frames * STATES * k)) } else { None };
                Input { topo: Topo::new(n, k, width, rows, lc4m, lc4i), frames, l, ell, delta, draws, reference }
            }
        }

        struct Ws {
            u: Vec<L>, v: Vec<L>, avg: Vec<L>, ef: Vec<L>, g2: Vec<L>, prev: Vec<L>,
            phi_prev: Vec<L>, ni: Vec<L>, hp: Vec<L>, z: Vec<L>, a_mem: Vec<L>, em: Vec<L>,
            q: Vec<L>, c: Vec<L>, ms: Vec<L>, mn: Vec<L>, me: Vec<L>,
            spin: Vec<L>, chk: Vec<L>, cap2: Vec<L>, xh: Vec<L>, xf: Vec<L>,
            llr: Vec<L>, lt: Vec<L>, ellv: Vec<L>, h: Vec<L>,
            product: Vec<L>, phi_row: Vec<L>, agg: Vec<L>, gam: Vec<L>, frust: Vec<L>, viol: Vec<L>,
            jvp: Vec<L>, tangent: Vec<L>, force: Vec<L>, pre: Vec<L>, channel: Vec<L>, node_scale: Vec<L>,
            qrow: Vec<L>, qss: Vec<L>, at: Vec<L>, fedge: Vec<L>, gedge: Vec<L>, denom: Vec<L>,
            row_lamf: Vec<f32>, row_ascale: Vec<f32>, jpair: Vec<L>, mean_e: L, std_e: L, kappa_ch: f32, mu_node: Vec<L>, dt_node: Vec<L>, hex: Vec<L>,
            sr: Vec<L>, hard: Vec<L>, aa: Vec<L>, att: Vec<L>, fatt: Vec<L>, den: Vec<L>, yy: Vec<L>,
            p0: Vec<L>, p1: Vec<L>, s0: Vec<L>, s1: Vec<L>,
            ev: Vec<L>, od: Vec<L>, ch: Vec<L>, raw: Vec<L>, out: [L; 32],
            rms: L, bscale: L, lscale: L, tscale: L, cscale: L, delta: L, phim: L, phis: L,
            lanes: usize, first: usize, track: usize,
        }

        fn alloc(t: &Topo, d: usize) -> Ws {
            let (k, m, w) = (t.k, t.m, t.width);
            Ws {
                u: vec![Z; k], v: vec![Z; k], avg: vec![Z; k], ef: vec![Z; k], g2: vec![Z; k],
                prev: vec![Z; k], phi_prev: vec![Z; k], ni: vec![Z; k], hp: vec![Z; m],
                z: vec![Z; k], a_mem: vec![Z; k], em: vec![Z; m],
                q: vec![Z; k * d], c: vec![Z; m * d], ms: vec![Z; k * d], mn: vec![Z; k * d], me: vec![Z; k * d],
                spin: vec![Z; k], chk: vec![Z; k], cap2: vec![Z; k], xh: vec![Z; k], xf: vec![Z; k],
                llr: vec![Z; t.n], lt: vec![Z; t.n], ellv: vec![Z; 4 * (t.n / 2)], h: vec![Z; t.n],
                product: vec![Z; m], phi_row: vec![Z; m], agg: vec![Z; k], gam: vec![Z; k],
                frust: vec![Z; k], viol: vec![Z; k], jvp: vec![Z; k], tangent: vec![Z; k],
                force: vec![Z; k], pre: vec![Z; k], channel: vec![Z; k], node_scale: vec![Z; k],
                qrow: vec![Z; w * d], qss: vec![Z; d], at: vec![Z; w], fedge: vec![Z; w],
                gedge: vec![Z; w], denom: vec![Z; w], row_lamf: vec![0.0; m], row_ascale: vec![0.0; m], jpair: vec![Z; k], mean_e: Z, std_e: ONE, kappa_ch: 0.0, mu_node: vec![Z; k], dt_node: vec![Z; k], hex: vec![Z; w],
                sr: vec![Z; w], hard: vec![Z; w], aa: vec![Z; w], att: vec![Z; w], fatt: vec![Z; w],
                den: vec![Z; w], yy: vec![Z; w],
                p0: vec![ONE; w + 1], p1: vec![Z; w + 1], s0: vec![ONE; w + 1], s1: vec![Z; w + 1],
                ev: vec![Z; 3 * d + 13], od: vec![Z; 4 * d + 4], ch: vec![Z; 2 * d + 8],
                raw: vec![Z; d + 7], out: [Z; 32],
                rms: Z, bscale: ONE, lscale: ONE, tscale: ONE, cscale: ONE, delta: Z, phim: Z, phis: ONE,
                lanes: 0, first: 0, track: 0,
            }
        }

        #[inline(always)]
        fn linear(feats: &[L], net: &Net, out: &mut [L]) {
            #[cfg(target_arch = "x86_64")]
            unsafe {
                use std::arch::x86_64::*;
                for o in 0..net.fo {
                    let mut acc = _mm256_setzero_ps();
                    let row = &net.w[o * net.fi..(o + 1) * net.fi];
                    for f in 0..net.fi {
                        acc = _mm256_fmadd_ps(_mm256_set1_ps(row[f]), _mm256_loadu_ps(feats[f].as_ptr()), acc);
                    }
                    if !net.b.is_empty() { acc = _mm256_add_ps(acc, _mm256_set1_ps(net.b[o])); }
                    _mm256_storeu_ps(out[o].as_mut_ptr(), acc);
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            for o in 0..net.fo {
                let mut acc = Z;
                for f in 0..net.fi { acc = add(acc, smul(net.w[o * net.fi + f], feats[f])); }
                if !net.b.is_empty() { acc = sc(net.b[o], acc); }
                out[o] = acc;
            }
        }

        fn prepare(ws: &mut Ws, input: &Input, first: usize, lanes: usize, track: usize) {
            let (n, d) = (input.topo.n, 0);
            let _ = d;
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
        fn make_draws(seed: u64, k: usize, m: usize, d: usize, lanes: usize, input: Option<&Input>, first: usize, track: usize) -> Draws {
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
                    let q0 = grab(&src.q0, k * d);
                    return Draws { zu, zv, ze, zh, zp, zn, zc, q0 };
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
            let mut q0 = vec![0f32; lanes * k * d];
            for v in &mut q0 { *v = uni(&mut x); }
            Draws { zu, zv, ze, zh, zp, zn, zc, q0 }
        }

        fn init(ws: &mut Ws, t: &Topo, p: &Params, draws: &Draws) {
            let (k, m, n, d, lanes) = (t.k, t.m, t.n, p.d, ws.lanes);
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
                for i in 0..k {
                    let r = ws.llr[i][lane];
                    let conf = tanh1(kappa0 * r.abs());
                    let low = pf + (1.0 - pf) * (1.0 - conf * conf);
                    let eps = if draws.zu[lane * k + i] < 0.0 { -1.0 } else { 1.0 };
                    ws.u[i][lane] = c0 * r + su * rms * low * (0.35 + 1.65 * (1.0 - conf)) * eps;
                    ws.v[i][lane] = sv * rms * draws.zv[lane * k + i];
                    ws.ni[i][lane] = sh * low * draws.zh[lane * k + i];
                }
                for r in 0..m {
                    let lp = ws.llr[k + r][lane];
                    let cp = tanh1(kappa0 * lp.abs());
                    ws.hp[r][lane] = shp * (pf + (1.0 - pf) * (1.0 - cp * cp)) * draws.zp[lane * m + r];
                    ws.em[r][lane] = (sem * draws.ze[lane * m + r]).exp().clamp(0.2, 8.0);
                    ws.z[r][lane] = 0.0;
                }
                for i in 0..k * d { ws.q[i][lane] = sq * draws.q0[lane * k * d + i]; }
            }
            for v in [&mut ws.u, &mut ws.v, &mut ws.avg, &mut ws.ef, &mut ws.g2, &mut ws.prev,
                      &mut ws.phi_prev, &mut ws.ni, &mut ws.a_mem, &mut ws.agg, &mut ws.gam,
                      &mut ws.frust, &mut ws.viol, &mut ws.jvp, &mut ws.tangent, &mut ws.force,
                      &mut ws.pre, &mut ws.channel] {
                let _ = v;
            }
            ws.avg.fill(Z); ws.ef.fill(Z); ws.g2.fill(Z); ws.prev.fill(Z); ws.phi_prev.fill(Z);
            ws.a_mem.fill(Z); ws.c.fill(Z);
            ws.kappa_ch = p.s("kappa_ch");
            for lane in 0..WIDTH {
                let mut pe = 0.0f32; let mut var = 1.0f32;
                for r in 0..m {
                    let p = sigmoid(-ws.llr[k + r][lane].abs());
                    pe += p; var += p * (1.0 - p);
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
        unsafe fn step(ws: &mut Ws, t: &Topo, p: &Params, nets: &Nets, g: &G, tidx: usize, mou: f32, draws: &Draws, hvp: bool) {
            let (k, m, n, d, w) = (t.k, t.m, t.n, p.d, t.width);
            let _ = w;
            let beta = mul(ws.bscale, [g.beta; WIDTH]);
            let rchk = g.delta_chk.exp();
            let beta_chk = mul(beta, [rchk; WIDTH]);
            let timec = 2.0 * tidx as f32 / (STEPS - 1) as f32 - 1.0;
            // frozen spins
            for i in 0..k {
                let u = ws.u[i]; let v = ws.v[i]; let pv = ws.prev[i];
                let invd = t.degree[i].recip();
                let xb = add(u, smul(g.eta_nag, v));
                let x = mul(beta, xb);
                let xc = mul(beta_chk, sub(xb, smul(g.gamma_cav * invd, pv)));
                let cap = sc(1.0, mul(abs_l(xc), [g.inv_ucap; WIDTH]));
                ws.cap2[i] = mul(cap, cap);
                ws.xf[i] = xb;
                ws.xh[i] = xc;
                ws.spin[i] = tanh8l!(clamp(x, -12.0, 12.0));
                ws.chk[i] = tanh8l!(clamp(div(xc, cap), -12.0, 12.0));
                if std::env::var("T33_DEBUG").is_ok() && tidx == 0 && i == 0 {
                    println!("dbg spin x0 {} beta0 {} bscale0 {} u0 {} v0 {} spin0 {}", x[0], beta[0], ws.bscale[0], ws.u[0][0], ws.v[0][0], ws.spin[0][0]);
                }
            }
            // row products and mean frustration
            for (r, row) in t.rows.iter().enumerate() {
                let mut prod = ONE;
                for &c in row { prod = mul(prod, ws.chk[c]); }
                ws.product[r] = prod;
                let mut phi = Z;
                for &c in row { phi = add(phi, ws.phi_prev[c]); }
                ws.phi_row[r] = smul(1.0 / row.len().max(1) as f32, phi);
            }
            // cavity and mixed LLR
            for i in 0..k {
                let u = ws.u[i]; let pv = ws.prev[i]; let li = ws.llr[i];
                let cscale = ws.cscale;
                ws.h[i] = clamp(add(smul(g.c_ext_qam, pv),
                                    smul(g.c_ext_u, sub(u, mul(smul(g.c_ch, cscale), li)))), -18.0, 18.0);
            }
            for r in 0..m {
                ws.h[k + r] = atanh_l(clamp(smul(g.alpha_loggap, ws.product[r]), -0.99995, 0.99995));
            }
            for pair in 0..n / 2 {
                let (c0, c1) = (2 * pair, 2 * pair + 1);
                let (h0, h1) = (ws.h[c0], ws.h[c1]);
                let (e0, e1, e2, e3) = (ws.ellv[pair * 4], ws.ellv[pair * 4 + 1],
                                         ws.ellv[pair * 4 + 2], ws.ellv[pair * 4 + 3]);
                let q0: L = std::array::from_fn(|l| lse2(e0[l] + h1[l], e1[l] - h1[l], e2[l] + h1[l], e3[l] - h1[l]));
                let q1: L = std::array::from_fn(|l| lse2(e0[l] + h0[l], e2[l] - h0[l], e1[l] + h0[l], e3[l] - h0[l]));
                ws.lt[c0] = add(smul(1.0 - g.q_qam, ws.llr[c0]), smul(g.q_qam, q0));
                ws.lt[c1] = add(smul(1.0 - g.q_qam, ws.llr[c1]), smul(g.q_qam, q1));
            }
            ws.agg.fill(Z); ws.gam.fill(Z); ws.frust.fill(Z); ws.viol.fill(Z);
            ws.ms.fill(Z); ws.mn.fill(Z); ws.me.fill(Z);
            let mut row_sig = vec![0f32; m];
            let _ = &mut row_sig;
            for (r, row) in t.rows.iter().enumerate() {
                let dcols = row.len();
                for e in 0..dcols { ws.sr[e] = ws.chk[row[e]]; }
                let sch = tanh8l!(clamp(smul(0.5, add(ws.lt[k + r], smul(mou, ws.hp[r]))), -14.0, 14.0));
                let parity = mul(sch, ws.product[r]);
                let f_m = smul(0.5, sub(ONE, parity));
                let lam0 = g.lambda0 * (g.eta_rw * (t.weights[r] - 7.0) - g.gamma_c4 * t.lc4m[r]).exp();
                let mut arg = add(smul(g.k_cac, sub(ONE, ws.em[r])), smul(g.k_cac_hp, sub(ws.em[r], parity)));
                arg = add(arg, mul(smul(g.k_nb_sat, sub(ONE, f_m)), ws.phi_row[r]));
                arg = add(arg, mul(smul(g.k_nb_unsat, f_m), ws.phi_row[r]));
                if mou > 0.0 {
                    let zc = ws.index_zc(draws, tidx, r, m);
                    arg = add(arg, mul(smul(g.sig_chk_log, f_m), zc));
                }
                let lam = mul(smul(lam0, ws.lscale), exp_l(clamp(arg, -2.2, 2.2)));
                let ltp = ws.lt[k + r];
                let mut zval = Z;
                for l in 0..WIDTH {
                    zval[l] = g.rho_z * ws.z[r][l] + (1.0 - g.rho_z) * (f_m[l] - sigmoid(-ltp[l].abs()));
                }
                ws.z[r] = zval;
                // check-side transverse gather
                for e in 0..dcols {
                    let c = row[e];
                    for dd in 0..d {
                        ws.qrow[e * d + dd] = ws.q[c * d + dd];
                    }
                }
                for dd in 0..d {
                    let mut sum = Z;
                    for e in 0..dcols { sum = add(sum, mul(ws.sr[e], ws.qrow[e * d + dd])); }
                    ws.qss[dd] = sum;
                }
                let inv_w = 1.0 / dcols.max(1) as f32;
                let mut mean_chi = Z;
                for e in 0..dcols { mean_chi = add(mean_chi, sub(ONE, mul(ws.sr[e], ws.sr[e]))); }
                mean_chi = smul(inv_w, mean_chi);
                for dd in 0..d { ws.ch[dd] = ws.c[r * d + dd]; }
                for dd in 0..d { ws.ch[d + dd] = smul(inv_w, ws.qss[dd]); }
                ws.ch[2 * d] = parity;
                ws.ch[2 * d + 1] = clamp(sub(ws.em[r], [1.0; WIDTH]), -3.0, 3.0);
                ws.ch[2 * d + 2] = clamp(zval, -2.0, 2.0);
                ws.ch[2 * d + 3] = tanh8l!(smul(0.2, abs_l(ltp)));
                ws.ch[2 * d + 4] = mean_chi;
                ws.ch[2 * d + 5] = ws.phi_row[r];
                ws.ch[2 * d + 6] = [t.lc4m[r]; WIDTH];
                ws.ch[2 * d + 7] = [timec; WIDTH];
                {
                    let net = nets.check_net;
                    linear(&ws.ch, net, &mut ws.out[..net.fo]);
                }
                for dd in 0..d {
                    let old = ws.c[r * d + dd];
                    ws.c[r * d + dd] = add(smul(g.rho_c, old), smul(1.0 - g.rho_c, tanh8l!(ws.out[dd])));
                }
                {
                    let net = nets.check_head;
                    linear(&ws.c[r * d..(r + 1) * d], net, &mut ws.out[..net.fo]);
                }
                let o_lam = tanh8l!(ws.out[0]);
                let o_fe = tanh8l!(ws.out[1]);
                let o_alpha = tanh8l!(ws.out[2]);
                let o_ga = tanh8l!(ws.out[3]);
                let lam = mul(lam, exp_l(smul(0.55, o_lam)));
                let asym = sc(1.0, smul(0.35, mul(o_fe, parity)));
                let alpha_m = clamp(sc(g.alpha_loggap, smul(0.08 * (1.0 - g.alpha_loggap), o_alpha)), 0.5, 0.99998);
                let ga = clamp(mul([g.gamma_a; WIDTH], exp_l(smul(0.35, o_ga))), 0.30, 1.15);
                let a_scale = mul(alpha_m, sch);
                let lam_f = div(mul(lam, sub(ONE, smul(g.omega, parity))), sc(1.0, smul(g.tau, parity)));
                let num = mul(lam, a_scale);
                let num = mul(num, num);
                // exclusive products
                ws.p0[0] = ONE; ws.s0[0] = ONE;
                for e in 0..dcols { ws.p0[e + 1] = mul(ws.p0[e], ws.sr[e]); }
                ws.s0[dcols] = ONE;
                for e in (0..dcols).rev() { ws.s0[e] = mul(ws.s0[e + 1], ws.sr[e]); }
                if g.lam_dsb != 0.0 {
                    for e in 0..dcols { ws.hard[e] = tanh8l!(clamp(smul(g.beta_hard, ws.xh[row[e]]), -12.0, 12.0)); }
                    ws.p1[0] = ONE; ws.s1[0] = ONE;
                    for e in 0..dcols { ws.p1[e + 1] = mul(ws.p1[e], ws.hard[e]); }
                    ws.s1[dcols] = ONE;
                    for e in (0..dcols).rev() { ws.s1[e] = mul(ws.s1[e + 1], ws.hard[e]); }
                    for e in 0..dcols { ws.hex[e] = mul(ws.p1[e], ws.s1[e + 1]); }
                }
                for e in 0..dcols {
                    let excl = mul(ws.p0[e], ws.s0[e + 1]);
                    let a = clamp(mul(a_scale, excl), -0.99999, 0.99999);
                    let pw = smul(0.5, sub(ONE, ga));
                    let powed = exp_l(mul(pw, log_l(add(mul(a, a), [1e-7; WIDTH]))));
                    let at_ = clamp(div(a, powed), -0.99999, 0.99999);
                    let at2 = at_.map(|v| 2.0 * atanh1(v));
                    let fe = div(smul(2.0, at_), clamp(add(ONE, parity), g.eps_fe, f32::INFINITY));
                    let f = add(smul(1.0 - g.w_fe, mul(lam_f, at2)), smul(g.w_fe, mul(lam, fe)));
                    let s2 = mul(ws.sr[e], ws.sr[e]);
                    let mut chi = sub(ONE, s2);
                    if g.p_chi != 1.0 { chi = mul(chi, exp_l(smul(g.p_chi - 1.0, log_l(chi.map(|v| v.max(1e-12)))))); }
                    let rho = std::array::from_fn(|l| {
                        if at_[l].abs() <= 1e-3 { 2.0 + (2.0 / 3.0) * at_[l] * at_[l] }
                        else { (2.0 * at2[l].abs() / at_[l].abs()).clamp(2.0, 16.0) }
                    });
                    ws.aa[e] = at_; ws.att[e] = at2; ws.den[e] = sub(ONE, mul(at_, at_));
                    ws.yy[e] = mul(chi, rho); ws.fatt[e] = f;
                }
                // dual coefficient
                ws.p0[0] = ONE; ws.p1[0] = Z;
                for e in 0..dcols {
                    let x = mul(ws.sr[e], ws.sr[e]);
                    ws.p1[e + 1] = add(mul(ws.p1[e], x), mul(ws.p0[e], ws.yy[e]));
                    ws.p0[e + 1] = mul(ws.p0[e], x);
                }
                ws.s0[dcols] = ONE; ws.s1[dcols] = Z;
                for e in (0..dcols).rev() {
                    let x = mul(ws.sr[e], ws.sr[e]);
                    ws.s1[e] = add(mul(ws.s1[e + 1], x), mul(ws.s0[e + 1], ws.yy[e]));
                    ws.s0[e] = mul(ws.s0[e + 1], x);
                }
                for e in 0..dcols {
                    let coeff = add(mul(ws.p1[e], ws.s0[e + 1]), mul(ws.p0[e], ws.s1[e + 1]));
                    let ge = mul(div(num, ws.den[e].map(|v| v.max(0.02))), coeff);
                    let mut f = ws.fatt[e];
                    if g.lam_dsb != 0.0 {
                        f = add(f, mul(smul(g.lam_dsb, mul(lam, sch)), ws.hex[e]));
                    }
                    ws.fedge[e] = div(f, asym);
                    ws.gedge[e] = ge;
                }
                ws.row_lamf[r] = lam_f[0];
                ws.row_ascale[r] = a_scale[0];
                let nm1 = (dcols as f32 - 1.0).max(1.0);
                for e in 0..dcols {
                    let c = row[e];
                    let at_ = ws.aa[e];
                    let invd = t.degree[c].recip();
                    {
                        let a0 = ws.agg[c]; ws.agg[c] = add(a0, ws.fedge[e]);
                        let g0 = ws.gam[c]; ws.gam[c] = add(g0, ws.gedge[e]);
                        let fr = ws.frust[c]; ws.frust[c] = add(fr, f_m);
                    }
                    for dd in 0..d {
                        let signed = mul(at_, ws.c[r * d + dd]);
                        let nb_even = div(sub(ws.qss[dd], mul(ws.sr[e], ws.qrow[e * d + dd])), [nm1; WIDTH]);
                        let nb_odd = mul(at_, nb_even);
                        let s0 = ws.ms[c * d + dd]; ws.ms[c * d + dd] = add(s0, smul(invd, signed));
                        let m0 = ws.mn[c * d + dd]; ws.mn[c * d + dd] = add(m0, smul(invd, nb_odd));
                        let e0 = ws.me[c * d + dd]; ws.me[c * d + dd] = add(e0, smul(invd, nb_even));
                    }
                }
                let spr = row.iter().fold(ONE, |acc, &c| {
                    mul(acc, std::array::from_fn(|l| if ws.xf[c][l] < 0.0 { -1.0 } else { 1.0 }))
                });
                let gp = std::array::from_fn(|l| if ws.lt[k + r][l] < 0.0 { -1.0 } else { 1.0 });
                let vv = smul(0.5, sub(ONE, mul(gp, spr)));
                for &c in row { let x = ws.viol[c]; ws.viol[c] = add(x, vv); }
                ws.em[r] = add(smul(g.rho_cac, ws.em[r]), smul(1.0 - g.rho_cac, parity));
                ws.hp[r] = smul(mou * g.rho_hp, ws.hp[r]);
            }
            // phi statistics
            for l in 0..WIDTH {
                let mut sum = 0.0f32;
                for i in 0..k { sum += ws.frust[i][l] * t.degree[i].recip(); }
                let mean = sum / k as f32;
                let mut sq = 0.0f32;
                for i in 0..k { let x = ws.frust[i][l] * t.degree[i].recip() - mean; sq += x * x; }
                ws.phim[l] = mean;
                ws.phis[l] = (sq / k as f32).sqrt();
            }
            // node pass
            for i in 0..k {
                let invd = t.degree[i].recip();
                let logd = t.degree[i].max(1.0).ln();
                let phi = smul(invd, ws.frust[i]);
                let ds = (-g.gamma_deg * logd).exp();
                let dts = (-g.gamma_tap_deg * logd + g.gamma_tap_c4 * t.lc4i[i]).exp();
                let tap0 = mul(smul(g.gamma_tap, mul(ws.tscale, ws.bscale)),
                               mul([rchk * dts; WIDTH], mul(ws.gam[i], ws.avg[i])));
                let pre = add(ONE, smul(g.c_pre_log, ws.gam[i])).map(|v| v.max(1e-6).sqrt());
                let mut ceff = div(sub(smul(ds, ws.agg[i]), tap0), pre);
                if g.g_nl != 0.0 { ceff = sub(ceff, mul(smul(g.g_nl, ws.agg[i]), tanh8l!(smul(g.c_nl, ws.gam[i])))); }
                let csfc = add(ceff, smul(g.k_sfc, sub(ceff, ws.ef[i])));
                let s2 = mul(ws.spin[i], ws.spin[i]);
                let kappa = std::array::from_fn(|l| if ws.spin[i][l] * csfc[l] >= 0.0 { g.kappa_gate } else { g.kappa_opp });
                let check = mul(sub(ONE, mul(kappa, s2)), csfc);
                ws.prev[i] = check;
                ws.phi_prev[i] = phi;
                let lt_i = ws.lt[i];
                let channel = mul(smul(g.c_ch, ws.cscale), mul(sub(ONE, smul(g.rho_ch, s2)), lt_i));
                let zf = div(sub(ws.viol[i], ws.mean_e), ws.std_e);
                let zphi = clamp(div(sub(phi, ws.phim), add(ws.phis, [0.05; WIDTH])), -4.0, 4.0).map(|v| 0.25 * v);
                let us = tanh8l!(ws.u[i]);
                for dd in 0..d {
                    ws.ev[dd] = mul(ws.spin[i], ws.q[i * d + dd]);
                    ws.ev[d + dd] = mul(ws.spin[i], ws.ms[i * d + dd]);
                    ws.ev[2 * d + dd] = ws.me[i * d + dd];
                }
                ws.ev[3 * d] = tanh8l!(smul(0.12, abs_l(ws.u[i])));
                ws.ev[3 * d + 1] = sub(ONE, s2);
                ws.ev[3 * d + 2] = tanh8l!(smul(0.20, abs_l(lt_i)));
                ws.ev[3 * d + 3] = tanh8l!(smul(0.20, mul(lt_i, us)));
                ws.ev[3 * d + 4] = tanh8l!(smul(0.15, mul(ceff, us)));
                ws.ev[3 * d + 5] = phi;
                ws.ev[3 * d + 6] = zphi;
                ws.ev[3 * d + 7] = ws.a_mem[i];
                ws.ev[3 * d + 8] = tanh8l!(smul(0.25, abs_l(ws.v[i])));
                ws.ev[3 * d + 9] = tanh8l!(smul(0.30, zf));
                ws.ev[3 * d + 10] = [timec; WIDTH];
                ws.ev[3 * d + 11] = [t.lc4i[i]; WIDTH];
                ws.ev[3 * d + 12] = [0.5 * logd; WIDTH];
                {
                    let net = nets.even_head;
                    linear(&ws.ev, net, &mut ws.out[..net.fo]);
                }
                for o in 0..d + 7 { ws.raw[o] = tanh8l!(ws.out[o]); }
                let o_tap = ws.raw[d]; let o_xi = ws.raw[d + 1]; let o_ch = ws.raw[d + 2];
                let o_hvp = ws.raw[d + 3]; let o_tr = ws.raw[d + 4]; let o_dt = ws.raw[d + 5];
                let o_mu = ws.raw[d + 6];
                let tap = mul(tap0, exp_l(smul(0.55, o_tap)));
                let mut ceff2 = div(sub(smul(ds, ws.agg[i]), tap), pre);
                if g.g_nl != 0.0 { ceff2 = sub(ceff2, mul(smul(g.g_nl, ws.agg[i]), tanh8l!(smul(g.c_nl, ws.gam[i])))); }
                let csfc2 = add(ceff2, smul(g.k_sfc, sub(ceff2, ws.ef[i])));
                let kappa2 = std::array::from_fn(|l| if ws.spin[i][l] * csfc2[l] >= 0.0 { g.kappa_gate } else { g.kappa_opp });
                let xi = exp_l(smul(0.55, o_xi));
                let check2 = mul(mul(sub(ONE, mul(kappa2, s2)), csfc2), xi);
                let channel2 = mul(channel, exp_l(smul(0.55, o_ch)));
                let eta = smul(g.eta_hvp, exp_l(smul(0.55, o_hvp)));
                let trans = add([g.eta_tr; WIDTH], smul(0.8, o_tr));
                let dtv = mul([g.dt; WIDTH], exp_l(smul(0.5, o_dt)));
                let odds = exp_l(smul(0.8, o_mu)).map(|v| v - 1.0);
                let mu_new: L = std::array::from_fn(|l| g.mu + g.mu * (1.0 - g.mu) * odds[l] / (1.0 + g.mu * odds[l]));
                ws.mu_node[i] = mu_new;
                ws.dt_node[i] = dtv;
                // odd features
                let jp = ws.jpair[i];
                for dd in 0..d {
                    ws.od[dd] = ws.q[i * d + dd];
                    ws.od[d + dd] = ws.ms[i * d + dd];
                    ws.od[2 * d + dd] = ws.mn[i * d + dd];
                    ws.od[3 * d + dd] = mul(jp, ws.q[(i ^ 1) * d + dd]);
                }
                ws.od[4 * d] = tanh8l!(smul(0.20, ws.u[i]));
                ws.od[4 * d + 1] = tanh8l!(smul(0.20, lt_i));
                ws.od[4 * d + 2] = tanh8l!(smul(0.20, ceff2));
                ws.od[4 * d + 3] = tanh8l!(smul(0.25, ws.v[i]));
                {
                    let net = nets.odd_net;
                    linear(&ws.od, net, &mut ws.out[..net.fo]);
                }
                for dd in 0..d {
                    let gq = smul(0.6, ws.raw[dd]).map(|v| v.exp());
                    let t = tanh8l!(mul(gq, ws.out[dd]));
                    let q0 = ws.q[i * d + dd];
                    ws.q[i * d + dd] = add(smul(g.rho_q, q0), smul(1.0 - g.rho_q, t));
                }
                for dd in 0..d {
                    ws.ev[dd] = ws.q[i * d + dd];
                    ws.ev[d + dd] = ws.ms[i * d + dd];
                    ws.ev[2 * d + dd] = ws.mn[i * d + dd];
                }
                {
                    let net = nets.force_head;
                    linear(&ws.ev[..3 * d], net, &mut ws.out[..net.fo]);
                }
                let of = tanh8l!(ws.out[0]);
                let base = add(add(add(channel2, mul(trans, mul(ws.spin[i], sub(ONE, smul(0.99, s2)).map(|v| v.sqrt())))),
                                   check2), smul(-1.0, ws.u[i]));
                let mut force = add(base, smul(g.c_trans * 6.0, of));
                if std::env::var("T33_DEBUG").is_ok() && tidx == 0 && i == 0 {
                    println!("dbg i0 force0 {} base0 {} ch0 {} check0 {} u0 {} s2 {} phi0 {} pre0 {} mu0 {} dt0 {}",
                             force[0], base[0], channel2[0], check2[0], ws.u[0][0], s2[0], phi[0], pre[0], mu_new[0], dtv[0]);
                }
                ws.avg[i] = add(smul(g.ema, ws.avg[i]), smul(1.0 - g.ema, ws.chk[i]));
                ws.ef[i] = add(smul(g.rho_sfc, ws.ef[i]), smul(1.0 - g.rho_sfc, ceff2));
                ws.a_mem[i] = add(smul(g.rho_a, ws.a_mem[i]), smul(1.0 - g.rho_a, phi));
                if hvp {
                    let direction = add(smul(g.c_f, base), smul(g.c_v, ws.v[i]));
                    let chi = sub(ONE, mul(ws.chk[i], ws.chk[i]));
                    let bounded = chi.map(|v| v.max(1e-6));
                    let generalized = if g.p_hvp == 1.0 { chi } else { bounded.map(|v| v.powf(g.p_hvp)) };
                    let bchi = mul([rchk; WIDTH], mul(beta, add(generalized, [g.eps_hvp; WIDTH])));
                    ws.tangent[i] = div(mul(mul(bchi, tanh8l!(smul(0.125, direction))), [8.0; WIDTH]), ws.cap2[i]);
                    ws.force[i] = force;
                    ws.pre[i] = pre;
                    ws.channel[i] = channel2;
                    ws.node_scale[i] = mul(mul(div(smul(ds, ONE), pre), mul(sub(ONE, mul(kappa2, s2)), [1.0 + g.k_sfc; WIDTH])), xi);
                    let _ = eta;
                } else {
                    integrate(ws, i, g, mou, ws.rms, draws, tidx, k, m, force, channel2, s2, phi, lt_i, mu_new, dtv);
                }
            }
            if hvp {
                ws.jvp.fill(Z);
                for (r, row) in t.rows.iter().enumerate() {
                    let dcols = row.len();
                    for e in 0..dcols { ws.sr[e] = ws.chk[row[e]]; ws.hard[e] = ws.tangent[row[e]]; }
                    ws.p0[0] = ONE; ws.p1[0] = Z;
                    for e in 0..dcols {
                        ws.p1[e + 1] = add(mul(ws.p1[e], ws.sr[e]), mul(ws.p0[e], ws.hard[e]));
                        ws.p0[e + 1] = mul(ws.p0[e], ws.sr[e]);
                    }
                    ws.s0[dcols] = ONE; ws.s1[dcols] = Z;
                    for e in (0..dcols).rev() {
                        ws.s1[e] = add(mul(ws.s1[e + 1], ws.sr[e]), mul(ws.s0[e + 1], ws.hard[e]));
                        ws.s0[e] = mul(ws.s0[e + 1], ws.sr[e]);
                    }
                    let fac = 2.0 * ws.row_lamf[r] * ws.row_ascale[r];
                    for e in 0..dcols {
                        let coeff = add(mul(ws.p1[e], ws.s0[e + 1]), mul(ws.p0[e], ws.s1[e + 1]));
                        let f = fac / ws.den[e][0].max(0.04);
                        let c = row[e];
                        let x = ws.jvp[c];
                        ws.jvp[c] = add(x, smul(f, coeff));
                    }
                }
                for i in 0..k {
                    let logd = t.degree[i].max(1.0).ln();
                    let ds = (-g.gamma_deg * logd).exp();
                    let dts = (-g.gamma_tap_deg * logd + g.gamma_tap_c4 * t.lc4i[i]).exp();
                    let _ = dts;
                    let cav = div(sub(smul(ds, ws.jvp[i]), mul(smul(g.gamma_hvp_echo, ws.gam[i]), ws.chk[i])), ws.pre[i]);
                    let force = add(ws.force[i], smul(g.eta_hvp, clamp(cav, -18.0, 18.0)));
                    let s2 = mul(ws.spin[i], ws.spin[i]);
                    let phi = smul(t.degree[i].recip(), ws.frust[i]);
                    let lt_i = ws.lt[i];
                    let mu_new = ws.mu_node[i];
                    let dtv = ws.dt_node[i];
                    let channel = ws.channel[i];
                    integrate(ws, i, g, mou, ws.rms, draws, tidx, k, m, force, channel, s2, phi, lt_i, mu_new, dtv);
                }
            }
        }

        #[allow(clippy::too_many_arguments)]
        fn integrate(ws: &mut Ws, i: usize, g: &G, mou: f32, rms: L, draws: &Draws, tidx: usize,
                     k: usize, m: usize, mut force: L, channel: L, s2: L, phi: L, lt_i: L,
                     mu_new: L, dtv: L) {
            if mou > 0.0 {
                let kch = ws.kappa_ch;
                let gate = mul([mou * g.g_low; WIDTH], sub(ONE, mul(tanh8l!(smul(kch, abs_l(lt_i))), tanh8l!(smul(kch, abs_l(lt_i))))));
                let z = ws.index_zn(draws, tidx, i, k, m);
                let rnd = mul(rms, z);
                let ni = smul(mou, add(smul(g.rho_ou, ws.ni[i]), mul(smul(g.sig_ou, phi), rnd)));
                ws.ni[i] = ni;
                force = sub(force, mul(channel, gate));
                force = add(force, smul(g.c_ou * mou, ni));
                let level = add(add([g.sig_base_log; WIDTH], smul(g.sig_frust_log, phi)), smul(g.sig_unc_log, sub(ONE, s2)));
                force = add(force, mul(level, rnd));
            } else {
                ws.ni[i] = Z;
            }
            let g2 = add(smul(g.rho_rms, ws.g2[i]), mul(smul(1.0 - g.rho_rms, force), force));
            let v = add(mul(mu_new, ws.v[i]), div(mul(dtv, force), add(ONE, smul(g.c_rms_log, g2)).map(|v| v.max(1e-6).sqrt())));
            ws.u[i] = add(ws.u[i], v);
            ws.v[i] = v;
            ws.g2[i] = g2;
        }

        impl Ws {
            fn index_zn(&self, d: &Draws, t: usize, i: usize, _k: usize, _m: usize) -> L {
                let mut out = [0f32; WIDTH];
                for l in 0..WIDTH { out[l] = if l < self.lanes { d.zn[(t * self.lanes + l) * _k + i] } else { 0.0 }; }
                out
            }
            fn index_zc(&self, d: &Draws, t: usize, r: usize, _m: usize) -> L {
                let mut out = [0f32; WIDTH];
                for l in 0..WIDTH { out[l] = if l < self.lanes { d.zc[(t * self.lanes + l) * _m + r] } else { 0.0 }; }
                out
            }
        }

        #[target_feature(enable = "avx2,fma")]
        unsafe fn run_trajectory(ws: &mut Ws, t: &Topo, p: &Params, nets: &Nets, draws: &Draws, hvp: bool, steps: usize) {
            for tidx in 0..steps {
                let g = G::new(p, tidx);
                let mou = ((38.0 - tidx as f32) / 8.0).clamp(0.0, 1.0);
                unsafe { step(ws, t, p, nets, &g, tidx, mou, draws, hvp); }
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
        unsafe fn time_gemm(p: &Params, input: &Input, frames: usize, rounds: usize, hvp: bool) -> (f64, f64) {
            let t = &input.topo;
            let nets = Nets { check_net: &p.net["check_net"], check_head: &p.net["check_head"], even_head: &p.net["even_head"], odd_net: &p.net["odd_net"], force_head: &p.net["force_head"] };
            let mut best = f64::INFINITY;
            let mut last = 0.0;
            for _ in 0..rounds {
                let mut ws = alloc(t, p.d);
                let start = Instant::now();
                let mut first = 0usize;
                while first < frames {
                    let lanes = (frames - first).min(WIDTH);
                    for s in 0..STATES {
                        prepare(&mut ws, input, first, lanes, s);
                        let draws = make_draws((first * STATES + s) as u64 + 1, t.k, t.m, p.d, lanes, None, first, s);
                        init(&mut ws, t, p, &draws);
                        unsafe { run_trajectory(&mut ws, t, p, &nets, &draws, hvp, STEPS); }
                    }
                    first += lanes;
                }
                last = start.elapsed().as_secs_f64();
                best = best.min(last);
            }
            (best, last)
        }

        #[target_feature(enable = "avx2,fma")]
        unsafe fn accuracy(p: &Params, input: &Input) -> f64 {
            let t = &input.topo;
            let nets = Nets { check_net: &p.net["check_net"], check_head: &p.net["check_head"], even_head: &p.net["even_head"], odd_net: &p.net["odd_net"], force_head: &p.net["force_head"] };
            let mut ws = alloc(t, p.d);
            let mut out = vec![0f32; input.frames * STATES * t.k];
            let lanes = input.frames.min(WIDTH);
            for s in 0..STATES {
                prepare(&mut ws, input, 0, lanes, s);
                let draws = make_draws(1, t.k, t.m, p.d, lanes, Some(input), 0, s);
                init(&mut ws, t, p, &draws);
                unsafe { run_trajectory(&mut ws, t, p, &nets, &draws, false, 1); }
                for lane in 0..lanes {
                    for i in 0..t.k { out[(lane * STATES + s) * t.k + i] = ws.u[i][lane]; }
                }
            }
            let reference = input.reference.as_ref().unwrap();
            let mut diff = 0.0f32;
            for (a, b) in out.iter().zip(reference) { diff = diff.max((a - b).abs()); }
            diff as f64
        }

        fn unit_errors() -> (f64, f64, f64) {
            let (mut et, mut ee, mut el) = (0f64, 0f64, 0f64);
            for i in -3000..=3000 {
                let x = i as f32 / 250.0;
                let t = unsafe { tanh8([x; WIDTH])[0] };
                et = et.max((t - tanh1(x)).abs() as f64);
                let x = i as f32 / 100.0;
                let e = exp_l([x; WIDTH])[0];
                ee = ee.max(((e as f64) - (x as f64).exp()).abs() / (x as f64).exp().max(1e-30));
                let y = 1.0 + (i as f32 + 3000.0) / 30.0;
                let l = log_l([y; WIDTH])[0];
                el = el.max(((l as f64) - (y as f64).ln()).abs());
            }
            (et, ee, el)
        }

        pub fn run() {
            let args: Vec<String> = std::env::args().collect();
            let work = &args[1];
            let out = &args[2];
            if args.get(3).map(|s| s == "acc").unwrap_or(false) {
                let p = Params::load(&format!("{work}/GEMM4_Fast.txt"));
                let acc = Input::load(&format!("{work}/acc_input.bin"), p.d);
                let diff = unsafe { accuracy(&p, &acc) };
                println!("accuracy max_abs_diff {diff:.6e}");
                return;
            }
            let timing = Input::load(&format!("{work}/w3_input.bin"), 0);
            let full_frames: usize = std::env::var("T33_FRAMES").ok().and_then(|s| s.parse().ok()).unwrap_or(500);
            let (v6_b64, _) = time_v6(&timing, 64, 3);
            let (v6_full, _) = time_v6(&timing, full_frames, 1);
            let arms = ["GEMM4_Fast", "GEMM4_HVP"];
            let mut lines: Vec<String> = Vec::new();
            lines.push(format!("\"V6\":{{\"b64_ms\":{:.3},\"scaled_500_s\":{:.4},\"full_500_s\":{:.4},\"ms_per_step\":{:.4},\"projected_online_s\":59.2}}",
                               v6_b64 * 1000.0, v6_b64 * 500.0 / 64.0, v6_full, v6_b64 * 1000.0 / STEPS as f64));
            let mut fast_params = None;
            for arm in arms {
                let p = Params::load(&format!("{work}/{arm}.txt"));
                let hvp = arm == "GEMM4_HVP";
                let (b64, _) = unsafe { time_gemm(&p, &timing, 64, 3, hvp) };
                let (full, _) = unsafe { time_gemm(&p, &timing, full_frames, 1, hvp) };
                let scaled = b64 * 500.0 / 64.0;
                let projected = 59.2 * full / v6_full;
                lines.push(format!("\"{arm}\":{{\"b64_ms\":{:.3},\"scaled_500_s\":{:.4},\"full_500_s\":{:.4},\"ms_per_step\":{:.4},\"projected_online_s\":{:.4}}}",
                                   b64 * 1000.0, scaled, full, b64 * 1000.0 / STEPS as f64, projected));
                if arm == "GEMM4_Fast" { fast_params = Some(p); }
            }
            let (ue_t, ue_e, ue_l) = unit_errors();
            eprintln!("unit errors tanh {ue_t:.3e} exp {ue_e:.3e} ln {ue_l:.3e}");
            let acc = Input::load(&format!("{work}/acc_input.bin"), 4);
            let diff = unsafe { accuracy(fast_params.as_ref().unwrap(), &acc) };
            let diff32 = diff;
            let json = format!("{{\"config\":{{\"threads\":1,\"steps\":{STEPS},\"states\":{STATES},\"frames\":500}},\"arms\":{{{}}},\"accuracy\":{{\"arm\":\"GEMM4_Fast\",\"frames\":8,\"max_abs_diff\":{diff32:.6e},\"threshold\":1e-3,\"passed\":{}}}}}\n",
                               lines.join(","), diff32 < 1e-3);
            fs::write(out, &json).expect("write json");
            println!("{}", json);
        }
    }
}

fn main() { v6::bench::run(); }























