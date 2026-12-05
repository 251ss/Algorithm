// Offline bridge appended to the experimental copy of archived v11 only.
struct Intervention {
    centered: bool,
    physics: Option<f64>,
    eta: [f32; STEPS],
    chi: [f32; STEPS],
}

impl Intervention {
    fn new(arm: u8, a: &[f32; 6], mean_rw: f64, variance: Option<f64>) -> Self {
        let w = ((mean_rw - 6.0) / 3.0).clamp(0.0, 1.0) as f32;
        let lerp = |x: f32, y: f32, f: f32| x + f * (y - x);
        let mid = lerp(a[0], a[1], w);
        let end = lerp(a[2], a[3], w);
        let eta = array::from_fn(|t| match arm {
            0 => 0.0,
            1 => 0.25 * (t as f32 / 49.0),
            _ if t <= 24 => mid * (t as f32 / 24.0),
            _ => lerp(mid, end, (t - 24) as f32 / 25.0),
        });
        let chi = array::from_fn(|t| {
            let f = t as f32 / 49.0;
            if arm < 2 { 1.0 } else { exp_f32((1.0 - f) * a[4] + f * a[5]) }
        });
        let active = eta.iter().any(|&x| x != 0.0) || chi.iter().any(|&x| x != 1.0);
        Self { centered: arm != 2, physics: if active { variance } else { None }, eta, chi }
    }
}

// The generator inserts the original archive's main() routing at the marker.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn task18_panel(
    n: usize, k: usize, b: usize, stride: usize, snr: f32, arm: u8, detail: u8,
    packed: *const i32, llr: *const f32, truth: *const u8, theta: *const [f32; 6], out: *mut u32,
) {
    // Caller provides contiguous synthetic data with the sizes specified here.
    let (packed, llr, theta) = unsafe {
        (std::slice::from_raw_parts(packed, (n-k)*stride), std::slice::from_raw_parts(llr, b*n), &*theta)
    };
    let mut graph = Graph { row_ptr: vec![0], row_cols: vec![], row_w: vec![], col_deg: vec![0; n] };
    for row in packed.chunks_exact(stride) {
        let start = graph.row_cols.len();
        for &c in row.iter().take_while(|&&c| c < n as i32) {
            graph.row_cols.push(c as usize);
            graph.col_deg[c as usize] += 1;
        }
        graph.row_w.push(graph.row_cols.len() - start);
        graph.row_ptr.push(graph.row_cols.len());
    }
    // ARCHIVED_ROUTING
    let intervention = Intervention::new(arm, theta, mean_rw, qam_variance(n, snr));
    let mut decoded = vec![0u8; b*n];
    let words_per_chunk = b.div_ceil(WIDTH).div_ceil(6) * WIDTH;
    let chunk_size = words_per_chunk * n;
    let (graph, plans, intervention) = (&graph, &plans, &intervention);
    thread::scope(|scope| {
        for (chunk, (input, output)) in llr.chunks(chunk_size).zip(decoded.chunks_mut(chunk_size)).enumerate() {
            scope.spawn(move || run_worker(graph, plans, chunk*words_per_chunk, input, output, qam_var, qam_sel, alpha, intervention));
        }
    });
    if detail == 2 {
        let out = unsafe { std::slice::from_raw_parts_mut(out, b*n) };
        for (v, bit) in out.iter_mut().zip(decoded) { *v = u32::from(bit); }
        return;
    }
    // Truth is first read here, after the unchanged final readout, never in dynamics.
    let truth = unsafe { std::slice::from_raw_parts(truth, b*k) };
    let errors = decoded.chunks_exact(n).zip(truth.chunks_exact(k)).map(|(word, target)| {
        word[..k].iter().zip(target).map(|(a, b)| u32::from(a != b)).sum::<u32>()
    });
    if detail == 0 {
        unsafe { *out = errors.sum(); }
    } else {
        let out = unsafe { std::slice::from_raw_parts_mut(out, b) };
        for (v, e) in out.iter_mut().zip(errors) { *v = e; }
    }
}
