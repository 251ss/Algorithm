"""Small regression checks for v11 dynamics and the training objective."""
import unittest

import numpy as np
import torch

import qaia_infer as qi
import qaia_models as qm


class Task14Tests(unittest.TestCase):
    def test_migration(self):
        self.assertEqual(qi.SCHEMA[0], 11)
        p = qi.params_from_model(qm.DULQALogBarrier())
        np.testing.assert_array_equal(p['kappa_gate'], p['kappa_opp'])
        p.pop('kappa_opp')
        p.pop('sigma_r')
        migrated = qi.quantize_params(qi.migrate_v10(p))
        np.testing.assert_array_equal(migrated['kappa_gate'], migrated['kappa_opp'])
        self.assertEqual(migrated['sigma_r'], 0.)
        with self.assertRaisesRegex(ValueError, 'sigma_r'):
            qi.quantize_params(dict(migrated, sigma_r=.13))

    def test_color_block_partner_snapshot(self):
        x = torch.tensor([[.1, .2, .3, .4]])
        y = torch.zeros_like(x)
        r = torch.zeros_like(x)
        one, zero = torch.ones(1, 4), torch.zeros(1, 4)
        qam = (torch.ones(1, 2), torch.zeros(1, 1), torch.ones(1, 1, dtype=torch.bool))
        empty = torch.empty(0, dtype=torch.long)
        def block(cols):
            return (torch.tensor(cols), empty, empty.reshape(0, 1), empty, empty)
        inverse = torch.tensor([0, 3, 1, 2])
        result = qm.colored_dynamics(
            x, y, r, (inverse, (block([0, 2, 3]), block([1]))),
            beta=one, eta_nag=zero, dt=one, mu=zero, nu=one, alpha=one,
            rho=zero, neg_gamma=zero, xi=zero[:, None], gate=zero, gate_opp=zero,
            c_curv=zero, c_pre=zero, ema=zero, lam=zero[:, :0], tau=zero[:, 0],
            omega=zero[:, 0], qam=qam, qam_msb=one[:, 0], qam_lsb=one[:, 0])
        s = qm.phi_pade(x)
        expected = x + qm.qam_field(r, s, qam, 1., 1.)
        expected[0, 1] = x[0, 1] + 2. * qm.phi_pade(expected[0, 0])
        torch.testing.assert_close(result, expected, rtol=0, atol=0)

    def test_directional_gate_on_both_signs(self):
        x = torch.tensor([[.45, .65, -.55, .35]])
        y = torch.zeros_like(x)
        cols = torch.arange(4)
        plan = cols, ((cols, torch.arange(2), cols.reshape(2, 2), cols, cols),)
        one, zero = torch.ones(1, 4), torch.zeros(1, 4)
        result = qm.colored_dynamics(
            x, y, y, plan, beta=one, eta_nag=zero, dt=one, mu=zero, nu=one, alpha=zero,
            rho=zero, neg_gamma=zero, xi=one[:, None], gate=.8*one, gate_opp=.1*one,
            c_curv=zero, c_pre=zero, ema=zero, lam=one[:, :2], tau=.5*one[:, 0], omega=zero[:, 0])
        s = qm.phi_pade(x)
        partner = s[:, [1, 0, 3, 2]]
        eff = partner * (.5 / (1. + .5 * s * partner))
        expected = x + (1. - torch.tensor([[.8, .8, .1, .1]]) * (s*s)) * eff
        torch.testing.assert_close(result, expected, rtol=0, atol=0)

    def test_degree_two_information_columns_survive_irregular_graph(self):
        from task10 import topology
        for key in ((648, 432, 'rw5'), (648, 486, 'rw7')):
            n, k, _ = key
            idx, rw, deg, _ = topology(key, np.random.default_rng(447), None, True)
            np.testing.assert_array_equal(np.bincount(idx[idx < n], minlength=n), deg)
            self.assertTrue((deg[:k] == 2).all())
            self.assertGreater(rw.max(), rw.min())

    def test_annealing(self):
        r = torch.tensor([[1., -2.]])
        conf = torch.tensor([[.75, .25]])
        eps = torch.tensor([[-.5, .75]])
        noise = (torch.tensor(.12), conf, eps)
        for t, d in ((0, 1.), (24, np.float32(25/49) ** np.float32(2)), (49, 0.)):
            torch.testing.assert_close(qm.annealed_channel(r, noise, t), r + ((.12*d)*conf)*eps)

    def test_four_strata_log_floor(self):
        from task14 import stratified_loss
        import torch.nn.functional as F
        m = torch.tensor([[[0., 0.], [0., 0.], [1., 1.], [100., 100.],
                           [100., 100.], [100., 100.], [-1., -1.], [-1., -1.]]])
        ber = torch.sigmoid(-12.*m).mean(-1).clamp_max(.08)[0]
        want = torch.stack([(ber[i:i+2].mean()+.125).log() for i in range(0, 8, 2)]).mean()
        want += .1 * F.softplus(-4.*m).mean()
        torch.testing.assert_close(stratified_loss(m, torch.ones(1), 'high'), want)


if __name__ == '__main__':
    unittest.main()
