// Task 19 experiment driver; compiled after the unchanged v11 decoder definitions.
mod task19 {
    use super::*;
    use std::slice::{from_raw_parts, from_raw_parts_mut};
    const AMP: [f32; 6] = [0., 0.15, 0.30, 0.45, 0.60, 0.75];
    const HALF_PI: f32 = std::f32::consts::FRAC_PI_2;

    fn topology(n: usize, packed: &[i32], stride: usize) -> Graph {
        let mut g = Graph { row_ptr: vec![0], row_cols: vec![], row_w: vec![], col_deg: vec![0; n] };
        for row in packed.chunks_exact(stride) {
            for &i in row.iter().take_while(|&&i| (i as usize) < n) {
                g.row_cols.push(i as usize);
                g.col_deg[i as usize] += 1;
            }
            g.row_w.push(g.row_cols.len() - g.row_ptr.last().unwrap());
            g.row_ptr.push(g.row_cols.len());
        }
        g
    }

    fn initialize<const AUDIT: bool>(frame: usize, r: &[f32], x: &mut [f32], audit: &mut [u8]) {
        let n = r.len();
        for (l, lane) in x.chunks_exact_mut(n).enumerate() {
            let mut state = stream_state(SEED, frame * STATES + l);
            for (v, &ri) in lane.iter_mut().zip(r) {
                *v = 0.3 * ri + if l == 0 { 0.0 } else { AMP[l] * noise(&mut state) };
            }
            if AUDIT { audit[l] += 1; }
        }
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn t19_init(n: usize, b: usize, llr: *const f32, r: *mut f32, x: *mut f32) {
        let (llr, r, x) = unsafe { (from_raw_parts(llr, b*n), from_raw_parts_mut(r, b*n), from_raw_parts_mut(x, b*STATES*n)) };
        for frame in 0..b {
            let word = &llr[frame*n..][..n];
            let dst = &mut r[frame*n..][..n];
            let rms = (sum_f32(n, |i| word[i]*word[i])/n as f32 + 1e-6).sqrt();
            for (v, &li) in dst.iter_mut().zip(word) { *v = li/rms; }
            initialize::<false>(frame, dst, &mut x[frame*STATES*n..][..STATES*n], &mut []);
        }
    }

    struct Scratch { s: Vec<f32>, c: Vec<f32>, w: Vec<f32>, sum: Vec<f32>, prefix: Vec<f32> }
    impl Scratch {
        fn new(n: usize, width: usize) -> Self {
            Self { s: vec![0.;n], c: vec![0.;n], w: vec![0.;n], sum: vec![0.;n], prefix: vec![0.;width] }
        }
        fn run<const AUDIT: bool>(&mut self, g: &Graph, r: &[f32], coords: &mut [f32], table: &[f32], audit: &mut [u8]) {
            let n = r.len();
            for (l, x) in coords.chunks_exact_mut(n).enumerate() {
                for (t, p) in table.chunks_exact(8).enumerate() {
                    let q = (t+1) as f32 / STEPS as f32;
                    let kt = p[6]*0.5;
                    let gt = (1.0-q)*p[7];
                    for (i,&xi) in x.iter().enumerate() {
                        let u = xi.tanh();
                        (self.s[i], self.c[i]) = (HALF_PI*u).sin_cos();
                        self.w[i] = HALF_PI * (1.0-u*u);
                    }
                    self.sum.fill(0.0);
                    for row in g.rows() {
                        let mut prod = 1.0;
                        for (j,&i) in row.iter().enumerate() { self.prefix[j] = prod; prod *= self.s[i]; }
                        let mut suffix = 1.0;
                        for (j,&i) in row.iter().enumerate().rev() {
                            self.sum[i] += self.prefix[j]*suffix;
                            suffix *= self.s[i];
                        }
                    }
                    for i in 0..n {
                        let force = self.w[i] * (q*self.c[i]*(r[i]+kt*self.sum[i]) - gt*self.s[i]);
                        x[i] += p[l]*force;
                        if AUDIT { audit[STATES+1+l*n+i] += 1; }
                    }
                }
            }
        }
    }

    fn readout(work: &mut Workspace, g: &Graph, lane: usize, words: &[u8], bias: f32,
               valid: bool, qam_sel: f32) -> usize {
        let n = g.col_deg.len();
        for (l, bits) in words.chunks_exact(n).enumerate() {
            for (v, &bit) in work.terminal[l].iter_mut().zip(bits) { v[lane] = if bit == 0 { 1. } else { -1. }; }
            work.unsat[l][lane] = g.rows().map(|row| row.iter().fold(0, |p,&i| p ^ bits[i]) as u32).sum();
        }
        work.winner(n, lane, qam_sel, bias, valid)
    }

    // Mode 0: V11-H and archived readout audit; 1: one new arm; 2: readout only for offline training;
    // 3: same as mode 1 with measured counts. No labels are accepted by this driver.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn t19_decode(n: usize, b: usize, stride: usize, snr: f32, mode: u8,
            packed: *const i32, llr: *const f32, table: *const f32, supplied: *const u8,
            endpoints: *mut u8, selected: *mut u8, output: *mut u8, old_outside: *mut u8, audit: *mut u8) {
        let g = topology(n, unsafe { from_raw_parts(packed, (n/2)*stride) }, stride);
        let k = n/2;
        let llr = unsafe { from_raw_parts(llr, b*n) };
        let winners = unsafe { from_raw_parts_mut(selected, b) };
        let table = if mode == 1 || mode == 3 { unsafe { from_raw_parts(table, STEPS*8) } } else { &[] };
        let supplied = if mode == 2 { unsafe { from_raw_parts(supplied, b*STATES*n) } } else { &[] };
        let terminals = unsafe { from_raw_parts_mut(endpoints, if mode == 2 { 0 } else { b*STATES*n }) };
        let out = unsafe { from_raw_parts_mut(output, if mode == 2 { 0 } else { b*n }) };
        let old = unsafe { from_raw_parts_mut(old_outside, if mode == 0 { b } else { 0 }) };
        let audit_stride = STATES+1+STATES*n;
        let audit = unsafe { from_raw_parts_mut(audit, if mode == 3 { b*audit_stride } else { 0 }) };
        let graph = &g;
        let (raw, low, branch, qam_var, qam_sel, alpha) = archived_route(graph, n, k, snr);
        let plans = (mode == 0).then(|| make_plans(graph, &raw, low.as_ref(), snr, branch, qam_var));
        let plans = &plans;
        let limit = if mode == 0 { 8 } else if mode == 2 { 4 } else { 24 };
        let workers = thread::available_parallelism().map_or(1, usize::from).min(limit);
        let chunk_frames = if mode == 2 { b.div_ceil(workers) } else { b.div_ceil(WIDTH).div_ceil(workers)*WIDTH };
        thread::scope(|scope| {
            let (mut endpoints, mut out, mut old, mut audit) = (terminals, out, old, audit);
            for (chunk, ids) in winners.chunks_mut(chunk_frames).enumerate() {
                let first = chunk*chunk_frames;
                let len = ids.len();
                let input = &llr[first*n..][..len*n];
                let source = if mode == 2 { &supplied[first*STATES*n..][..len*STATES*n] } else { &[] };
                let (ends, rest) = endpoints.split_at_mut(if mode == 2 { 0 } else { len*STATES*n }); endpoints = rest;
                let (out_bits, rest) = out.split_at_mut(if mode == 2 { 0 } else { len*n }); out = rest;
                let (old_flags, rest) = old.split_at_mut(if mode == 0 { len } else { 0 }); old = rest;
                let (counts, rest) = audit.split_at_mut(if mode == 3 { len*audit_stride } else { 0 }); audit = rest;
                scope.spawn(move || {
                    let mut w = Workspace::new(graph);
                    let mut coords = vec![0.; if mode == 1 || mode == 3 { STATES*n } else { 0 }];
                    let mut r = vec![0.; coords.len().min(n)];
                    let mut scratch = Scratch::new(r.len(), graph.row_w.iter().copied().max().unwrap_or(0));
                    for tile in (0..len).step_by(WIDTH) {
                        let lanes = WIDTH.min(len-tile);
                        let part = &input[tile*n..][..lanes*n];
                        let (bias, valid) = if let Some(plans) = plans {
                            let (_, bias, valid) = w.run_chunk(graph, plans, first+tile, part, qam_var);
                            (bias, valid)
                        } else { archived_fields(&mut w, n, part, qam_var) };
                        for lane in 0..lanes {
                            let j = tile+lane;
                            if mode == 2 {
                                ids[j] = readout(&mut w,graph,lane,&source[j*STATES*n..][..STATES*n],bias[lane],valid[lane],qam_sel) as u8;
                                continue;
                            }
                            let words = &mut ends[j*STATES*n..][..STATES*n];
                            let best = if mode == 0 {
                                for (l, word) in words.chunks_exact_mut(n).enumerate() {
                                    for (i,v) in word.iter_mut().enumerate() { *v = w.bit(i,lane,l,None); }
                                }
                                let best = w.winner(n,lane,qam_sel,bias[lane],valid[lane]);
                                // Legacy branch exists solely to audit the historical output, never to select V11-H.
                                if let Some(weights) = w.weights(lane,alpha) {
                                    old_flags[j] = u8::from(!words.chunks_exact(n).any(|word|
                                        word.iter().enumerate().all(|(i,&v)| v == w.bit(i,lane,0,Some(&weights)))));
                                }
                                best
                            } else {
                                for (i,v) in r.iter_mut().enumerate() { *v = w.r[i][lane]; }
                                if mode == 3 {
                                    let count = &mut counts[j*audit_stride..][..audit_stride];
                                    initialize::<true>(first+j,&r,&mut coords,count);
                                    scratch.run::<true>(graph,&r,&mut coords,table,count);
                                    count[STATES] += 1;
                                } else {
                                    initialize::<false>(first+j,&r,&mut coords,&mut []);
                                    scratch.run::<false>(graph,&r,&mut coords,table,&mut []);
                                }
                                for (v,&x) in words.iter_mut().zip(&coords) { *v = u8::from(x < 0.0); }
                                readout(&mut w,graph,lane,words,bias[lane],valid[lane],qam_sel)
                            };
                            ids[j] = best as u8;
                            out_bits[j*n..][..n].copy_from_slice(&words[best*n..][..n]);
                        }
                    }
                });
            }
        });
    }
}
