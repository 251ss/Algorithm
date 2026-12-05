// Task 20 only. The driver expands the archive inside this module in a temporary build.
mod v4 {
    // @V4_ARCHIVE@

    use super::{Graph, HIST};

    fn row(graph: &Graph, h: usize) -> &[usize] {
        &graph.row_cols[graph.row_ptr[h]..graph.row_ptr[h + 1]]
    }

    struct PairIndex {
        incident: Vec<Vec<usize>>,
        pairs: Vec<Vec<[usize; 2]>>,
    }
    impl PairIndex {
        fn new(graph: &Graph) -> Self {
            let k = graph.col_deg.len() - graph.row_w.len();
            let mut incident = vec![vec![]; k];
            for (h, cols) in graph.rows().enumerate() {
                for &p in cols.iter().filter(|&&p| p < k) {
                    incident[p].push(h);
                }
            }
            let mut pairs = vec![vec![]; k];
            for (p, hs) in incident.iter().enumerate() {
                for (j, &a) in hs.iter().enumerate() {
                    for &b in &hs[j+1..] {
                        if row(graph, a).iter().all(|&i| i == p || !row(graph, b).contains(&i)) {
                            pairs[p].push([a, b]);
                        }
                    }
                }
            }
            Self { incident, pairs }
        }
    }

    struct XorRow { cols: [usize; 16], len: usize }
    impl XorRow {
        fn cols(&self) -> &[usize] { &self.cols[..self.len] }
    }

    struct PairPlan {
        reliability: Vec<f64>,
        order: Vec<usize>,
        quality: Vec<f64>,
        used: Vec<bool>,
        replaced: Vec<usize>,
        xor_rows: Vec<XorRow>,
    }
    impl PairPlan {
        fn new(graph: &Graph) -> Self {
            let n = graph.col_deg.len();
            let m = graph.row_w.len();
            Self { reliability: vec![0.; n], order: (0..n-m).collect(), quality: vec![0.; m],
                   used: vec![false; m], replaced: vec![usize::MAX; m], xor_rows: Vec::with_capacity(m/8) }
        }
        fn prepare(&mut self, graph: &Graph, index: &PairIndex, llr: &[f32]) {
            self.used.fill(false);
            self.replaced.fill(usize::MAX);
            self.xor_rows.clear();
            let cap = graph.row_w.len()/8;
            let r = &mut self.reliability;
            for (dst, &li) in r.iter_mut().zip(llr) { *dst = (0.5*f64::from(li)).tanh().abs(); }
            self.order.sort_unstable_by(|&p, &q| r[p].total_cmp(&r[q]).then(p.cmp(&q)));
            for &p in &self.order {
                if self.xor_rows.len() == cap { break; }
                if index.pairs[p].is_empty() { continue; }
                for &h in &index.incident[p] {
                    if !self.used[h] {
                        self.quality[h] = row(graph, h).iter().filter(|&&i| i != p).map(|&i| r[i]).product();
                    }
                }
                let u = &self.quality;
                let mut best = None;
                for &[i, j] in &index.pairs[p] {
                    if self.used[i] || self.used[j] { continue; }
                    // i < j, so equal reliability keeps the smaller row as a.
                    let (a, b) = if u[i] >= u[j] { (i, j) } else { (j, i) };
                    if u[a] <= r[p] { continue; }
                    if best.is_none_or(|(c, d)| {
                        u[a].total_cmp(&u[c]).then(u[b].total_cmp(&u[d])).then((c,d).cmp(&(a,b))).is_gt()
                    }) { best = Some((a, b)); }
                }
                if let Some((a,b)) = best {
                    self.used[a] = true;
                    self.used[b] = true;
                    self.replaced[b] = self.xor_rows.len();
                    let mut cols = [0;16];
                    let mut len = 0;
                    for &i in row(graph, a).iter().chain(row(graph, b)).filter(|&&i| i != p) {
                        cols[len] = i;
                        len += 1;
                    }
                    cols[..len].sort_unstable();
                    self.xor_rows.push(XorRow { cols, len });
                }
            }
        }
    }

    pub(super) struct Engine {
        schedule: Schedule,
        index: Option<PairIndex>,
        mode: u8,
    }
    pub(super) struct Frame {
        work: Workspace,
        plan: Option<PairPlan>,
    }
    impl Engine {
        pub(super) fn new(graph: &Graph, snr: f32, mode: u8) -> Self {
            let n = graph.col_deg.len();
            let m = graph.row_w.len();
            let mean = graph.row_cols.len() as f64 / m as f64;
            let schedule = schedule(choose_config(n, n-m, mean), graph, snr);
            Self { schedule, index: (mode != 1).then(|| PairIndex::new(graph)), mode }
        }
        pub(super) fn frame(&self, graph: &Graph) -> Frame {
            Frame { work: Workspace::new(graph), plan: self.index.as_ref().map(|_| PairPlan::new(graph)) }
        }
        pub(super) fn terminals(&self, graph: &Graph, frame: &mut Frame, b: usize,
                                llr: &[f32], a: f32, ends: &mut [u8], hist: &mut [u16; HIST]) {
            let plan = frame.plan.as_mut();
            if let Some((plan, index)) = plan.zip(self.index.as_ref()) {
                plan.prepare(graph, index, llr);
                for (h, &x) in plan.replaced.iter().enumerate().filter(|&(_, &x)| x != usize::MAX) {
                    hist[plan.xor_rows[x].len] += 1;
                    hist[17+graph.row_w[h]] += 1;
                }
            }
            let plan = frame.plan.as_ref();
            match self.mode {
                1 => frame.work.evolve::<1>(graph, &self.schedule, b, llr, ends, plan, a),
                2 => frame.work.evolve::<2>(graph, &self.schedule, b, llr, ends, plan, a),
                3 => frame.work.evolve::<3>(graph, &self.schedule, b, llr, ends, plan, a),
                _ => unreachable!(),
            }
        }
    }

    #[cfg(test)]
    #[test]
    fn one_frame_invariants() {
        use super::{topology, archived_route, archived_fields, select_word};
        // Eight parity rows allow one replacement. The weakest pivot picks rows 0 and 1.
        let packed = [0, 1, 8, 0, 2, 9, 3, 10, 16, 3, 11, 16,
                      4, 12, 16, 4, 13, 16, 5, 14, 16, 5, 15, 16];
        let graph = topology(16, &packed, 3);
        let mut llr = [4.0; 16];
        llr[0] = 0.0;
        llr[2] = 1.0;  // row 0 is retained, row 1 is replaced
        let index = PairIndex::new(&graph);
        let mut plan = PairPlan::new(&graph);
        plan.prepare(&graph, &index, &llr);
        assert_eq!(plan.xor_rows.len(), 1);
        assert_eq!(plan.replaced[1], 0);
        let xor = plan.xor_rows[0].cols();
        assert_eq!(xor, &[1, 2, 8, 9]);

        // Zero spin in the XOR row: its own product-of-others need not vanish.
        let mut s = [[0.5; 8]; 16];
        s[8] = [0.0; 8];
        s[9] = [-0.25; 8];
        let mut agg = [[0.0; 8]; 16];
        accumulate::<2>(xor, &s, &mut agg, &mut [[0.; 8]; 16], 2., 0.3, 0.8, 0.5);
        assert_eq!(agg[8], [0., 0., 0., -0.0625, -0.0625, -0.0625, 0., 0.]);
        assert!(agg.iter().enumerate().all(|(i, &a)| i == 8 || a == [0.; 8]));

        let evolve = |mode, a| {
            let engine = Engine::new(&graph, 6.5, mode);
            let mut state = engine.frame(&graph);
            let mut row_hist = [0; HIST];
            let mut endpoints = [0; 6*16];
            engine.terminals(&graph, &mut state, 7, &llr, a, &mut endpoints, &mut row_hist);
            (endpoints, row_hist)
        };
        let v4_h = evolve(1, 0.0);
        let x_zero = evolve(3, 0.0);
        assert_eq!(v4_h.0, x_zero.0);
        assert_eq!(x_zero.1[4], 1); // exercise the X path with a populated plan
        let (x, _) = evolve(3, 0.5);
        for l in 0..3 { assert_eq!(&v4_h.0[l*16..][..16], &x[l*16..][..16]); }
        let (_, _, _, qam_var, qam_sel, _) = archived_route(&graph, 16, 8, 6.5);
        let mut w = super::Workspace::new(&graph);
        let (bias, valid) = archived_fields(&mut w, 16, &llr, qam_var);
        let mut output = [0; 16];
        let id = select_word(&mut w, &graph, 0, &x, bias[0], valid[0], qam_sel, &mut output);
        assert!(id < 6);
        assert_eq!(output, x[id*16..][..16]);
    }
}


const HIST: usize = 17 + 10; // XOR lengths 0..16, then replaced original lengths 0..9

fn select_word(w: &mut Workspace, g: &Graph, lane: usize, words: &[u8], bias: f32,
               valid: bool, qam_sel: f32, out: &mut [u8]) -> usize {
    let n = out.len();
    let id = readout(w, g, lane, words, bias, valid, qam_sel);
    out.copy_from_slice(&words[id*n..][..n]);
    id
}

// All calls use the same number of workers, 8-frame tiles and the original H.
// Mode 0 = V11-H, 1 = V4-H, 2 = W, 3 = X. No truth is passed to Rust.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t20_decode(n: usize, b: usize, stride: usize, workers: usize,
        snr: f32, mode: u8, a: f32, packed: *const i32, llr: *const f32,
        endpoints: *mut u8, output: *mut u8, ids: *mut u8, hist: *mut [u16; HIST]) {
    use std::slice::{from_raw_parts, from_raw_parts_mut};
    let g = &topology(n, unsafe { from_raw_parts(packed, (n/2)*stride) }, stride);
    let (llr, endpoints, output, ids, hist) = unsafe {
        (from_raw_parts(llr, b*n), from_raw_parts_mut(endpoints, b*STATES*n),
         from_raw_parts_mut(output, b*n), from_raw_parts_mut(ids, b), from_raw_parts_mut(hist, b))
    };
    let (raw, low, branch, qam_var, qam_sel, _) = archived_route(g, n, n/2, snr);
    let plans = (mode == 0).then(|| make_plans(g, &raw, low.as_ref(), snr, branch, qam_var));
    let v4 = (mode != 0).then(|| v4::Engine::new(g, snr, mode));
    let chunk = b.div_ceil(WIDTH).div_ceil(workers)*WIDTH;
    thread::scope(|scope| {
        for (c, ((((input, ends), out), ids), hist)) in llr.chunks(n*chunk)
            .zip(endpoints.chunks_mut(STATES*n*chunk)).zip(output.chunks_mut(n*chunk))
            .zip(ids.chunks_mut(chunk)).zip(hist.chunks_mut(chunk)).enumerate() {
            let plans = plans.as_ref();
            let v4 = v4.as_ref();
            scope.spawn(move || {
                let mut w = Workspace::new(g);
                let mut v4_frame = v4.map(|engine| engine.frame(g));
                for (tile, part) in input.chunks(n*WIDTH).enumerate() {
                    let first = tile*WIDTH;
                    let (bias, valid) = if let Some(plans) = plans {
                        let (_, bias, valid) = w.run_chunk(g, plans, c*chunk+first, part, qam_var);
                        (bias, valid)
                    } else {
                        archived_fields(&mut w, n, part, qam_var)
                    };
                    for lane in 0..part.len()/n {
                        let j = first+lane;
                        let words = &mut ends[j*STATES*n..][..STATES*n];
                        let out = &mut out[j*n..][..n];
                        ids[j] = if let Some((engine, frame)) = v4.zip(v4_frame.as_mut()) {
                            engine.terminals(g, frame, c*chunk+j, &input[j*n..][..n], a, words, &mut hist[j]);
                            select_word(&mut w, g, lane, words, bias[lane], valid[lane], qam_sel, out) as u8
                        } else {
                            for (l, word) in words.chunks_exact_mut(n).enumerate() {
                                for (i, v) in word.iter_mut().enumerate() { *v = w.bit(i, lane, l, None); }
                            }
                            // V11's original H syndrome is already in w.unsat.
                            let id = w.winner(n, lane, qam_sel, bias[lane], valid[lane]);
                            out.copy_from_slice(&words[id*n..][..n]);
                            id as u8
                        };
                    }
                }
            });
        }
    });
}
