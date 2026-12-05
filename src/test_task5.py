from __future__ import annotations

import math
import unittest

import numpy as np
import torch

import qaia_infer as qi
import qaia_models as qm
import synth_data as sd
import train_full as train


class Task5Tests(unittest.TestCase):
    def test_static_graph_accepts_twelve_columns(self):
        rows = [np.arange(12), np.arange(5)]
        graph = train.make_static_graph(13, rows, torch.device('cpu'))
        self.assertEqual(graph.D_max, 12)
        self.assertEqual(graph.row_weights.tolist(), [12.0, 5.0])

    def test_effective_schedule_and_missing_snr(self):
        graph = qm.SparseParityGraph.from_row_adj([np.arange(9), np.arange(8)], 10, torch.device('cpu'))
        model = qm.DULQALogBarrier()
        with torch.no_grad():
            model.beta_raw[:, 0].sub_(0.3)
            model.zeta_beta.fill_(0.3)
            model.snr_beta.fill_(-0.4)
            model.snr_alpha.fill_(0.2)
            model.zeta_xi.fill_(0.1)
            model.snr_c0.fill_(0.25)
        p = {k: torch.as_tensor(v) for k, v in qi.params_from_model(model).items()}
        delta = qm.snr_offset(20.0, 6.75)
        self.assertEqual(delta, 2.0)
        for invalid in (None, float('nan'), float('inf')):
            self.assertEqual(qm.snr_offset(invalid, 6.75), 0.0)
        beta, alpha, xi, c0 = qm.adaptive_schedule(graph, torch.tensor(delta), **{
            k: p[k] for k in ('beta','alpha','xi','gamma','c0','zeta_beta','snr_beta','snr_alpha','zeta_xi','snr_c0')
        })
        torch.testing.assert_close(beta, p['beta'][:, graph.col_type] * np.exp(0.3*1.5 - 0.4*2))
        torch.testing.assert_close(alpha[:, 0], p['alpha'][:, 1] * np.exp(0.2*2))
        torch.testing.assert_close(xi[:, 0], p['xi'][:, 1] * torch.exp(-p['gamma']*math.log(2) + 0.1*1.5))
        torch.testing.assert_close(c0, p['c0'] * np.exp(0.25*2))

    def test_sparse_synthesis_matches_dense_encoder(self):
        rng = np.random.default_rng(49)
        for r in sd.VALID_R:
            for d in sd.D_INFO_CHOICES[r]:
                batch = sd.sample_batch(648, r, 10, rng=rng, d_info=d, irregular=True)
                np.testing.assert_array_equal(batch['codewords'], sd.encode_systematic(batch['codewords'][:, :batch['K']], batch['P']))
