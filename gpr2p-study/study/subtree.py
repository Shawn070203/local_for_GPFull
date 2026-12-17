"""Evaluate residual predictors and compare fresh closed-loop episodes."""
import numpy as np
import pandas as pd
from . import DATA, OUT, stratified_draws
from .features import pack, FEATURES

Q, LOCAL = FEATURES.index("q"), FEATURES.index("local_q")


def train(features, future, method):
    """Fit on separate training trajectories with next-block labels only."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    width = {"root": 15, "full": len(FEATURES)}[method]
    estimator = HistGradientBoostingRegressor(
        max_iter=100, learning_rate=.08, max_leaf_nodes=15, min_samples_leaf=80,
        l2_regularization=5., early_stopping=False, random_state=123)
    return estimator.fit(features[:, :width], future - features[:, LOCAL])


def residual(x, trees, offset):
    """Evaluate numerical threshold trees without deserializing Python objects."""
    total = np.full(len(x), float(offset))
    for tree in trees:
        stack = [(0, np.arange(len(x)))]
        while stack:
            i, rows = stack.pop()
            feature, threshold, left, right, value = tree[i]
            if left == right:
                total[rows] += value
            else:
                below = x[rows, int(feature)] <= threshold
                stack.extend([(int(left), rows[below]), (int(right), rows[~below])])
    return total


def update(x, delta):
    """Estimate the combined mean after another equally sized visit block."""
    future = np.clip(x[:, LOCAL] + delta, -21, 100)
    return (x[:, Q] + future) / 2


def forecast(b, models, draws):
    with np.load(DATA / f"edges_{b}.npz", allow_pickle=False) as z:
        # Six forests per trajectory, two for each of three recorded states.
        state = np.repeat(z["state"], 2, axis=0)
        h = np.repeat(z["remaining"], 2)
        prefix = z["prefix"].transpose(1, 2, 3, 0).reshape(len(state), -1, 23)
        a, q, counts = prefix[:, :, :3].transpose(2, 0, 1)
        x = pack(state, h, a, q, counts, prefix[:, :, 3:].reshape(-1, 20))
        target = (q.ravel() + z["future"].ravel()) / 2
        if len(np.unique(z["seed"])) != 72:
            raise ValueError("Expected 72 independent trajectories")

    predictions = {"keep": q.ravel()}
    for name in ("root", "full"):
        delta = residual(x, models[name + "_nodes"], models[name + "_offset"])
        predictions[name] = update(x, delta)
    errors = {k: ((v - target)**2).reshape(72, -1).mean(1) for k, v in predictions.items()}

    def gain(root, full):
        return 100 * (1 - np.sqrt(full / root))

    boot = gain(errors["root"][draws].mean(1), errors["full"][draws].mean(1))
    low, high = np.quantile(boot, [.025, .975])
    return dict(b=b, ge10=(counts >= 10).mean(),
                **{k + "_rmse": np.sqrt(v.mean()) for k, v in errors.items()},
                gain_pct=gain(errors["root"].mean(), errors["full"].mean()),
                gain_low=low, gain_high=high)


def control(episodes, draws):
    rewards = episodes.pivot(index="seed", columns="method", values="reward")
    delta = (rewards.full - rewards.keep).to_numpy()
    low, high = np.quantile(delta[draws].mean(1), [.025, .975])
    return dict(keep_reward=rewards.keep.mean(), full_reward=rewards.full.mean(),
                reward_change=delta.mean(), reward_low=low, reward_high=high,
                **episodes.groupby("method").success.mean().add_suffix("_success").to_dict(),
                **episodes.groupby("method").cost.mean().add_suffix("_cost").to_dict())


def run():
    episodes = pd.read_csv(DATA / "control.csv")
    forecast_draws = stratified_draws([2026121704, 12])
    control_draws = stratified_draws([2026121715, 70])
    rows = []
    with np.load(DATA / "residuals.npz", allow_pickle=False) as models:
        for b, group in episodes.groupby("b"):
            rows.append({**forecast(b, models, forecast_draws),
                         **control(group, control_draws)})
    pd.DataFrame(rows).to_csv(OUT / "subtree.csv", index=False)
