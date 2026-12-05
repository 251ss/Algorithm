// Task 15 only. Original Graph, N/K, and row weights still own routing and readout.
struct SplitGraph {
    graph: Graph,
    parent: Vec<usize>,
    // Original column list, with the deterministic split point at len/2.
    aux_rows: Vec<usize>,
}

impl SplitGraph {
    fn new(base: &Graph) -> Self {
        let mut graph = Graph {
            row_ptr: vec![0], row_cols: Vec::new(), row_w: Vec::new(),
            col_deg: base.col_deg.clone(), split: None,
        };
        let mut parent = Vec::new();
        let mut aux_rows = Vec::new();
        let mut add = |r, cols: &[usize], aux: Option<usize>| {
            graph.row_cols.extend_from_slice(cols);
            graph.row_cols.extend(aux);
            graph.row_w.push(cols.len() + usize::from(aux.is_some()));
            graph.row_ptr.push(graph.row_cols.len());
            parent.push(r);
        };
        for (r, row) in base.rows().enumerate() {
            if row.len() >= 5 {
                let (a, b) = row.split_at(row.len()/2);
                let z = base.col_deg.len() + aux_rows.len();
                add(r, a, Some(z));
                add(r, b, Some(z));
                aux_rows.push(r);
            } else {
                add(r, row, None);
            }
        }
        graph.col_deg.resize(base.col_deg.len() + aux_rows.len(), 2);
        Self { graph, parent, aux_rows }
    }
}

impl Graph {
    fn dynamics(&self) -> &Graph {
        self.split.as_ref().map_or(self, |lift| &lift.graph)
    }
}

impl Workspace {
    fn init_aux(&mut self, graph: &Graph, schedule: &Schedule, lanes: usize) {
        if let Some(lift) = &graph.split {
            let n = graph.col_deg.len();
            for (j, &r) in lift.aux_rows.iter().enumerate() {
                let row = &graph.row_cols[graph.row_ptr[r]..graph.row_ptr[r+1]];
                let (a, b) = row.split_at(row.len()/2);
                self.x[n+j] = array::from_fn(|l| {
                    if l >= lanes { return 0.0; }
                    let prod = |cols: &[usize]| cols.iter().map(|&i| phi(schedule.c0*self.r[i][l])).product::<f32>();
                    (prod(a) + prod(b)) * 0.5
                });
                self.y[n+j] = [0.0; WIDTH];
            }
        }
    }
}
