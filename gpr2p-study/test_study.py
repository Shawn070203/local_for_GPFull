"""Deterministic checks on generated arrays. No archived data or simulator required."""
import unittest

import numpy as np
from threadpoolctl import threadpool_limits

from study import decision, features, gp, replay, stratified_draws, subtree


class StudyTests(unittest.TestCase):
    def setUp(self):
        self.x = np.linspace(-1, 1, 17)
        self.counts = np.arange(1, len(self.x) + 1)
        self.grid = np.linspace(-1, 1, 129)

    def test_paired_bootstrap_keeps_start_groups(self):
        draws = stratified_draws(5)
        self.assertEqual(draws.shape, (10000, 72))
        self.assertTrue((draws[:, :40] < 40).all())
        self.assertTrue((draws[:, 40:] >= 40).all())

    def test_gp_is_equivariant_to_a_common_shift(self):
        for model in ("rbf", "matern"):
            y = np.cos(3 * self.x)
            values = gp.predict(self.x, np.column_stack([y, y + 5]), self.counts,
                                self.grid, model)
            np.testing.assert_allclose(values[:, 1] - values[:, 0], 5)

    def test_replay_matches_observed_when_the_continuation_is_fixed(self):
        x = np.linspace(-1, 1, 48)
        means = np.sin(x)
        counts = np.full((32, 48), 5)
        order = np.tile(np.arange(12), (32, 4, 5))
        returns = np.tile(means.reshape(1, 4, 12), (32, 1, 5))
        labels = np.tile(means, (3, 32, 1))
        rollout = np.tile(means, (2, 1))
        rows = list(replay.analyze(x, counts, labels, rollout, order, returns))
        self.assertEqual(len(rows), 3)
        for row in rows:
            self.assertAlmostEqual(row["S2_rms"], 0)
            self.assertAlmostEqual(row["H2_rms"], 0)
            self.assertAlmostEqual(row["mse"], row["B2_rms"])

    def test_reference_refit_reduces_centered_error(self):
        truth = np.sin(4 * self.grid)
        for model in ("rbf", "matern"):
            args = self.x, np.sin(4 * self.x), self.counts, self.grid, model
            before = gp.predict(*args)
            after = gp.predict(*args, params=gp.refit(*args, truth))
            self.assertLess((after - truth).var(), (before - truth).var())

    def test_lower_error_can_increase_regret(self):
        ref = np.tile([10., 9.], (3, 1))
        mse, regret = decision.metrics(np.array([[10., 5.], [8., 9.], [9., 9.]]), ref)
        self.assertLess(mse[1], mse[0])
        np.testing.assert_allclose(regret, [0, 1, .5])

    def test_subtree_entropy_and_residual_update(self):
        returns = np.array([[1., 2., 3.], [1., 2., 3.]])
        actions = np.array([[2., .1, .1], [2., .1, -.1]])
        stats = features.branch(returns, actions, np.ones_like(returns))
        x = features.pack(np.zeros((1, 2)), np.array([20]), np.array([[-1., 1.]]),
                          np.array([[2., 2.]]), np.array([[3, 3]]), stats)
        np.testing.assert_allclose(x[:, features.FEATURES.index("entropy")], [0, np.log(2)])
        np.testing.assert_allclose(subtree.update(x, np.array([2., -2.])), [3., 1.])

    def test_residual_training_and_inference(self):
        rng = np.random.default_rng(7)
        x = rng.normal(size=(400, len(features.FEATURES)))
        future = x[:, subtree.LOCAL] + np.sign(x[:, -1])
        with threadpool_limits(limits=1):
            fit = subtree.train(x, future, "full")
            estimated = fit.predict(x)
        self.assertLess(np.mean((future - x[:, subtree.LOCAL] - estimated)**2), .05)
        tree = np.array([[[0, 0, 1, 2, 0], [0, 0, 0, 0, -1], [0, 0, 0, 0, 1]]])
        np.testing.assert_allclose(subtree.residual(self.x[:, None], tree, .5),
                                   np.where(self.x <= 0, -.5, 1.5))


if __name__ == "__main__":
    unittest.main()
