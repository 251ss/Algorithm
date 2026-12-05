// Offline synthetic-panel bridge to the submission's eager single-slot kernel.
// Included only when building the local cdylib, never in submission/main.rs.
// The schedule and Workspace own the v11 gate, block-QAM and annealed tilt;
// the bridge keeps the same ABI for the archived v10 score floor.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qaia_panel(
    n: usize, k: usize, b: usize, stride: usize, snr: f32, mode: u8, variants: bool,
    packed: *const i64, llr: *const f32, truth: *const u8,
    high: *const [f32; WORDS], low: *const [f32; WORDS], out: *mut [u32; 4],
) {
    // SAFETY: the offline caller supplies contiguous typed buffers of these sizes.
    let (packed, llr, truth, raw, low, out) = unsafe {
        (std::slice::from_raw_parts(packed, (n-k)*stride), std::slice::from_raw_parts(llr, b*n),
         std::slice::from_raw_parts(truth, b*k), &*high, low.as_ref(), &mut *out)
    };
    let mut graph = Graph { row_ptr: vec![0], row_cols: Vec::new(), row_w: Vec::new(), col_deg: vec![0; n] };
    for row in packed.chunks_exact(stride) {
        let start = graph.row_cols.len();
        for &c in row.iter().take_while(|&&c| c < n as i64) {
            graph.row_cols.push(c as usize);
            graph.col_deg[c as usize] += 1;
        }
        graph.row_ptr.push(graph.row_cols.len());
        graph.row_w.push(graph.row_cols.len()-start);
    }
    let init = &raw[CLASS_WORDS + SHARED_WORDS..];
    let qam_var = qam_variance(n, snr);
    let plans = make_plans(&graph, raw, low, snr, mode, qam_var);
    let (graph, plans) = (&graph, &plans);
    let words_per_chunk = b.div_ceil(WIDTH).div_ceil(6) * WIDTH;
    *out = thread::scope(|scope| {
        let jobs = llr.chunks(n*words_per_chunk).zip(truth.chunks(k*words_per_chunk)).enumerate().map(|(c, (input, target))| {
            scope.spawn(move || {
                let mut errors = [0;4];
                let mut work = Workspace::new(graph);
                for (tile, (r, info)) in input.chunks(n*WIDTH).zip(target.chunks(k*WIDTH)).enumerate() {
                    let (_, bias, valid) = work.run_chunk(graph, plans, c*words_per_chunk + tile*WIDTH, r, qam_var);
                    for (l, word) in info.chunks_exact(k).enumerate() {
                        let sels = if variants { [0.0,1.0] } else { [init[9],0.0] };
                        let a = if variants { 0.25 } else { init[11] };
                        let weights = work.weights(l, a);
                        let q_count = if variants { 2 } else { 1 };
                        for (q, &sel) in sels[..q_count].iter().enumerate() {
                            let best = work.winner(n, l, sel, bias[l], valid[l]);
                            for (i, &bit) in word.iter().enumerate() {
                                errors[q] += u32::from(work.bit(i,l,best,if variants { None } else { weights.as_ref() }) != bit);
                                if variants && weights.is_none() { errors[q+2] += u32::from(work.bit(i,l,best,None) != bit); }
                            }
                        }
                        if variants && weights.is_some() {
                            let e: u32 = word.iter().enumerate().map(|(i,&bit)| u32::from(work.bit(i,l,0,weights.as_ref()) != bit)).sum();
                            errors[2] += e;
                            errors[3] += e;
                        }
                    }
                }
                errors
            })
        }).collect::<Vec<_>>();
        jobs.into_iter().fold([0;4], |acc, job| {
            let errors = job.join().unwrap();
            array::from_fn(|i| acc[i]+errors[i])
        })
    });
}
