# -*- coding: utf-8 -*-
"""
Tests that the min_lag, tb and alpha_freq parameters of the analysis
functions are either used or rejected, never silently ignored.
"""
import unittest
import numpy as np
import tdlm


class TestParameters(unittest.TestCase):

    def setUp(self):
        rng = np.random.default_rng(0)
        self.tf = tdlm.seq2tf('ABCDE')
        proba = rng.random(600)
        self.probas = np.stack([np.roll(proba, i * 3) for i in range(5)], axis=1)
        self.probas += rng.random(self.probas.shape) * 0.1

    # ==================== min_lag ====================

    def test_compute_1step_min_lag(self):
        sf, sb = tdlm.compute_1step(self.probas, self.tf, n_shuf=5,
                                    min_lag=4, max_lag=10, rng=0)
        sf0, sb0 = tdlm.compute_1step(self.probas, self.tf, n_shuf=5,
                                      min_lag=0, max_lag=10, rng=0)
        self.assertEqual(sf.shape, (5, 11))
        assert np.isnan(sf[:, :4]).all() and np.isnan(sb[:, :4]).all()
        np.testing.assert_array_equal(sf[:, 4:], sf0[:, 4:])
        np.testing.assert_array_equal(sb[:, 4:], sb0[:, 4:])

    def test_compute_2step_min_lag(self):
        sf, sb = tdlm.compute_2step(self.probas, self.tf, n_shuf=3,
                                    min_lag=3, max_lag=6, rng=0)
        sf0, sb0 = tdlm.compute_2step(self.probas, self.tf, n_shuf=3,
                                      min_lag=0, max_lag=6, rng=0)
        assert np.isnan(sf[:, :3]).all() and np.isnan(sb[:, :3]).all()
        np.testing.assert_array_equal(sf[:, 3:], sf0[:, 3:])
        np.testing.assert_array_equal(sb[:, 3:], sb0[:, 3:])

    def test_invalid_min_lag(self):
        for func in [tdlm.compute_1step, tdlm.compute_2step]:
            for min_lag, max_lag in [(-1, 10), (11, 10)]:
                with self.assertRaises(ValueError):
                    func(self.probas, self.tf, n_shuf=2,
                         min_lag=min_lag, max_lag=max_lag)

    # ==================== tb in compute_2step ====================

    def test_compute_2step_tb_transpose_is_default(self):
        """tb=tf.T gives the same result as the default tb=None"""
        sf0, sb0 = tdlm.compute_2step(self.probas, self.tf, n_shuf=3,
                                      max_lag=6, rng=0)
        sf, sb = tdlm.compute_2step(self.probas, self.tf, tb=self.tf.T,
                                    n_shuf=3, max_lag=6, rng=0)
        np.testing.assert_allclose(sf, sf0)
        np.testing.assert_allclose(sb, sb0)

    def test_compute_2step_tb_is_used(self):
        """a different tb changes the backward but not the forward result"""
        tb = tdlm.seq2tf('ACEBD').T
        sf0, sb0 = tdlm.compute_2step(self.probas, self.tf, n_shuf=3,
                                      max_lag=6, rng=0)
        sf, sb = tdlm.compute_2step(self.probas, self.tf, tb=tb,
                                    n_shuf=3, max_lag=6, rng=0)
        np.testing.assert_array_equal(sf, sf0)
        assert not np.allclose(sb[:, 1:], sb0[:, 1:])

    # ==================== alpha_freq ====================

    def test_alpha_freq_not_implemented(self):
        with self.assertRaises(NotImplementedError):
            tdlm.compute_2step(self.probas, self.tf, n_shuf=2, max_lag=5,
                               alpha_freq=10)
        with self.assertRaises(NotImplementedError):
            tdlm.sequenceness_crosscorr(self.probas, self.tf, n_shuf=2,
                                        max_lag=5, alpha_freq=10)


if __name__ == '__main__':
    unittest.main()
