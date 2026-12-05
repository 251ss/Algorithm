// Task 16 only. Called after the original v10 slot initialization, before LQA.
impl Workspace {
    #[inline(always)]
    fn task16_dsb(&mut self, graph: &Graph) {
        for x in &mut self.x {
            *x = x.map(|v| v.clamp(-1.0, 1.0));
        }
        for t in 0..STEPS {
            // Freeze a step-start sign snapshot before accumulating any forces.
            for (h, x) in self.spins.iter_mut().zip(&self.x) {
                *h = x.map(|v| if v >= 0.0 { 1.0 } else { -1.0 });
            }
            self.agg.fill([0.0; WIDTH]);
            for row in graph.rows() {
                let mut product = [1.0; WIDTH];
                for &i in row {
                    product = array::from_fn(|l| product[l] * self.spins[i][l]);
                }
                for &i in row {
                    let a = &mut self.agg[i];
                    // h_i^2 = 1, so full product times h_i excludes i.
                    *a = array::from_fn(|l| a[l] + product[l] * self.spins[i][l]);
                }
            }
            let pump = t as f32 / (STEPS - 1) as f32 - 1.0;
            for (((x, y), r), a) in self.x.iter_mut().zip(&mut self.y).zip(&self.r).zip(&self.agg) {
                for l in 0..WIDTH {
                    let force = r[l] + DSB_LAMBDA * a[l];
                    let next_y = 0.9 * y[l] + DSB_DT * (pump * x[l] + force);
                    let next_x = x[l] + DSB_DT * next_y;
                    if next_x.abs() > 1.0 {
                        x[l] = if next_x >= 0.0 { 1.0 } else { -1.0 };
                        y[l] = 0.0;
                    } else {
                        x[l] = next_x;
                        y[l] = next_y;
                    }
                }
            }
        }
    }
}
