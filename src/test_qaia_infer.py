from __future__ import annotations

import pathlib
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import qaia_infer as qi
import qaia_models as qm
import synth_data as sd


class InferenceExportTests(unittest.TestCase):
    def test_h_identity_gates_and_linear_omega(self) -> None:
        model = qm.DULQALogBarrier(sigma_x0=0.8, sigma_y0=0.3, kappa0=0.7)
        params = qi.params_from_model(model)
        self.assertEqual(qi.SCHEMA[0], 11)
        np.testing.assert_array_equal(params['c_curv'], np.zeros((50, 2)))
        np.testing.assert_allclose(params['c_pre'], np.log1p(np.exp(-6)), rtol=1e-6)
        np.testing.assert_array_equal(params['gamma_ema'], np.full((50, 2), .5))
        self.assertEqual(params['use_ladder'], 0.)
        np.testing.assert_array_equal(params["theta_q"], np.zeros((50, 2)))
        np.testing.assert_array_equal(params["eta_nag"], np.zeros((50, 2)))
        self.assertAlmostEqual(params["kappa_q"], 0.6, places=6)
        model.omega.sum().backward()
        torch.testing.assert_close(model.omega.grad, torch.ones(50))
        scales = model.initial_perturbation()
        torch.stack(scales).sum().backward()
        self.assertTrue(torch.all(model.initial_raw.grad > 0.0))

    def test_v10_order_temperature_and_all_fail_consensus(self):
        self.assertEqual(qm.shuffle_indices(8, 0x4F82338BAED89116), [5, 3, 2, 1, 0, 6, 7, 4])
        self.assertEqual(qi.lane_temperature(2, 5, 15., 6.75), np.float32(.10))
        self.assertEqual(qi.lane_temperature(1, 4, 15., 6.75), np.float32(2.))
        self.assertEqual(qi.lane_temperature(1, 1, 15., 6.75), np.float32(1.88))
        x = torch.tensor([[[1., -1.], [-1., 1.], [-1., 1.]], [[1., -1.], [-1., 1.], [-1., 1.]]])
        u = torch.tensor([[1., 2., 2.], [0., 2., 2.]])
        zeros = torch.zeros_like(u)
        actual = qi.select_ensemble(x, u, zeros, zeros, 0., .25)
        torch.testing.assert_close(actual, torch.tensor([[1, 0], [0, 1]], dtype=torch.uint8))

    def test_color_ties_and_degree_one_partition(self):
        rows = np.array([[0, 1, 2, 4], [0, 1, 3, 5], [2, 3, 6, 8]])
        self.assertEqual(qm.column_colors(rows, 8, 4).tolist(), [0, 1, 2, 3, 4, 4, 4, 4])
        self.assertEqual(qm.column_colors(rows, 8, 0).tolist(), [0] * 8)

    def test_single_slot_products_use_sorted_f32_chain(self):
        spins = torch.tensor([[.3765645, -.1353243, .458026, -.975433, 1.]], dtype=torch.float32)
        other = torch.tensor([[0], [2], [3]])
        own = torch.tensor([1])
        excl, full = qm.single_slot_products(spins, other, own)
        ref = (spins[:, [0]] * spins[:, [2]]) * spins[:, [3]]
        self.assertTrue(torch.equal(excl, ref))
        self.assertTrue(torch.equal(full, ref * spins[:, own]))
        excl, full = qm.single_slot_products(spins, other[:0], own)
        self.assertTrue(torch.equal(excl, torch.ones_like(excl)))
        self.assertTrue(torch.equal(full, spins[:, own]))

    def test_qam_ising_recovers_joint_likelihood(self):
        snr = 9.0
        var = .5 * 10 ** (-snr / 10.)
        received = torch.tensor([-.81, .12, .65, 1.21], dtype=torch.float64)
        levels = received.new_tensor(sd._PAM4_LEVELS)
        metric = -(received[:, None] - levels).square() / (2 * var)
        llr = torch.stack((metric[:, :2].logsumexp(1) - metric[:, 2:].logsumexp(1),
                           metric[:, ::2].logsumexp(1) - metric[:, 1::2].logsumexp(1)), -1).reshape(1, -1).float()
        u, bias, valid = qm.qam_channel(llr, torch.ones(1, 1), snr, 1)
        self.assertTrue(valid.item())
        signs = torch.tensor([1., 1., -1., -1.])
        magnitudes = torch.tensor([1., -1., 1., -1.])
        joint = (2 * u.T * signs + bias * magnitudes + u.T * signs * magnitudes)
        torch.testing.assert_close((joint - joint[:, :1]).double(), metric - metric[:, :1], rtol=1e-6, atol=2e-6)
        self.assertIsNone(qm.qam_channel(llr, torch.ones(1, 1), float('nan'), 1))
        self.assertIsNone(qm.qam_channel(llr[:, :-1], torch.ones(1, 1), snr, 1))

    def test_snr_routes_at_binary32_boundaries(self):
        self.assertEqual(len(qi.CONFIG_KEYS), 64)
        for k, mid in ((324, 6.75), (432, 9.75), (486, 11.25)):
            for snr in (None, np.nan, np.inf, -np.inf, mid, mid + 1e-9):
                self.assertEqual(qi.choose_config(648, k, 7., snr)[3], 'low')
            self.assertEqual(qi.choose_config(648, k, 7., mid + .001)[3], 'high')

    def test_export_round_trip_matches_model_bits(self) -> None:
        torch.manual_seed(17)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        rng = np.random.default_rng(19)
        batch = sd.sample_batch(648, 0.5, 8, snr_db=6.5, rng=rng, irregular=True)
        graph = qm.SparseParityGraph.from_row_adj(batch["h_row_adj"], 648, device)
        model = qm.DULQALogBarrier(sigma_x0=0.8, sigma_y0=0.3, kappa0=0.7).to(device).eval()
        model.use_ladder = True
        with torch.no_grad():
            model.eta.fill_(0.5)
            model.c_curv.fill_(0.18)
            model.omega.fill_(0.16)
            model.theta_q[:, 0].fill_(0.22)
            model.theta_q[:, 1].fill_(-0.12)
            model.eta_nag.fill_(0.18)
            model.zeta_beta.fill_(0.2)
            model.zeta_xi.fill_(-0.2)
            model.snr_alpha.fill_(0.4)
            model.snr_beta.fill_(-0.3)
            model.snr_c0.fill_(-0.2)
        params = qi.params_from_model(model)
        llr = torch.as_tensor(batch["llr"], dtype=torch.float32, device=device)
        reloaded = qi.normalize_config(qi.loads_params(qi.dumps_compact({"params": params})))
        with torch.inference_mode():
            for S in (1, 6):
                original = model(llr, graph, S=S, seed=1234, delta_snr=qm.snr_offset(6.5, 6.75))
                exported = qi.decode(llr, graph, reloaded, S=S, seed=1234, snr=6.5)
                self.assertTrue(torch.equal(original, exported))
        for S in (0, 7):
            with self.assertRaises(ValueError):
                qi.decode(llr, graph, reloaded, S=S)

    def test_json_encoding_round_trips_float32_bits(self) -> None:
        values = np.array([0.1, -3.1415927, 1e-20, -0.0, 1e-45, np.finfo(np.float32).max], dtype=np.float32)
        encoded = qi.dumps_compact({"x": values})
        decoded = qi.loads_params(encoded)["x"]
        np.testing.assert_array_equal(np.asarray(decoded, dtype=np.float32).view(np.uint32), values.view(np.uint32))


    def test_xorshift64_scalar_reference(self) -> None:
        # Independent scalar port of the u64 operations; checks stream order and f32 mapping.
        mask = (1 << 64) - 1
        B, S, N = 2, 6, 5
        seeds = (0x9E3779B97F4A7C15, 0xBF58476D1CE4E5B9)
        for seed in seeds:
            expected = np.empty((B, S - 1, 2 * N), dtype=np.float32)
            for word in range(B):
                for s in range(S - 1):
                    stream_id = word * (S - 1) + s
                    state = seed ^ ((stream_id * 0x9E3779B97F4A7C15 + 0xBF58476D1CE4E5B9) & mask)
                    state = state or 0x94D049BB133111EB
                    for i in range(2 * N + 2):
                        state ^= (state << 13) & mask
                        state ^= state >> 7
                        state ^= (state << 17) & mask
                        if i >= 2:
                            expected[word, s, i - 2] = ((state >> 40) / (1 << 23)) - 1.0
            x, y = qm.xorshift64_noise(B, S, N, seed=seed, device=torch.device("cpu"))
            actual = np.concatenate((x.numpy(), y.numpy()), axis=-1)
            np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))


if __name__ == "__main__":
    unittest.main()


