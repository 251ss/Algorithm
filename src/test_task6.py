import unittest

import numpy as np
import torch

import qaia_infer as qi
import qaia_models as qm
import synth_data as sd
from task6 import LEGACY_KEYS, legacy_band, make_panel


class V3Tests(unittest.TestCase):
    def test_saturated_check_channel_stays_open(self):
        model = qm.DULQALogBarrier()
        p = qi.params_from_model(model)
        for name in ('beta', 'Gamma', 'rho', 'kappa_gate'):
            self.assertEqual(p[name].shape, (50, 2))
        s = qm.phi_pade(torch.tensor([-4., 4.])).numpy()
        np.testing.assert_array_equal(s, [-1., 1.])
        pword = float(np.prod(s))
        np.testing.assert_allclose(1. - p['kappa_gate'] * s**2, 0.25)
        # A violated row pulls both spins toward the opposite sign even at saturation.
        pull = (1. - p['kappa_gate'][0] * s**2) * s[::-1] * p['tau'][0] / (1. + p['tau'][0] * pword)
        self.assertTrue(np.all(pull * s < 0))

    def test_routing_boundaries_and_unknown_size(self):
        for rate, bands, limits in zip(qi.RATES, qi.BANDS, qi.BAND_LIMITS, strict=True):
            k = round(648 * rate)
            for edge, lower, upper in zip(limits, bands, bands[1:]):
                self.assertEqual(qi.choose_config(648, k, edge), (648, k, lower))
                self.assertEqual(qi.choose_config(648, k, edge + 1e-5), (648, k, upper))
        self.assertEqual(qi.choose_config(14, 7, 7.), (648, 324, 'rw7'))
        self.assertEqual(len(qi.CONFIG_KEYS), 32)

    def test_synthetic_panels_are_distinct_and_cover_buckets(self):
        hashes = set()
        regular_weights = set()
        for seed in (110771, 110772):
            for n, k, band in LEGACY_KEYS:
                points = list(make_panel((n, k, band), seed, 2, torch.device('cpu')))
                self.assertEqual(len(points), 4)
                self.assertEqual(len({p.snr for p in points}), 3)
                for p in points:
                    self.assertNotIn(p.h_sha256, hashes)
                    hashes.add(p.h_sha256)
                    # Reversing both index orders does not alter the input-statistics route.
                    H = p.h[::-1, ::-1]
                    self.assertEqual(legacy_band(k/n, np.count_nonzero(H) / len(H)), band)
                    if not p.irregular:
                        regular_weights.add(p.mean_rw)
        self.assertEqual(regular_weights, {5, 6, 7, 8, 9})

    def test_endpoint_perturbation_changes_mean_and_stays_in_bucket(self):
        for d, delta, name in ((2, 0.4, 'low'), (4, -0.4, 'high')):
            batch = sd.sample_batch(648, 2/3, 4, rng=np.random.default_rng(8),
                                    d_info=d, irregular=True, row_mean_delta=delta)
            w = batch['H'].sum(axis=1)
            self.assertGreater(np.ptp(w), 0)
            self.assertTrue(np.all((w >= 5) & (w <= 9)))
            self.assertEqual(legacy_band(2/3, w.mean()), name)
            np.testing.assert_array_equal(batch['codewords'], sd.encode_systematic(
                batch['codewords'][:, :batch['K']], batch['P']))
