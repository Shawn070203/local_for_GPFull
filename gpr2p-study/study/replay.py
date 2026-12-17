"""Decompose predicted action contrasts relative to a fixed rollout policy."""
import numpy as np
import pandas as pd
from . import DATA, OUT, gp

LEFT, RIGHT = np.triu_indices(48, 1)


def pairs(x):
    return x[..., LEFT] - x[..., RIGHT]


def split_product(values):
    # Independent halves remove the Monte Carlo noise floor of squared means.
    first, second = np.split(values, 2)
    return (first.mean(0) * second.mean(0)).mean()


def visit_terms(order, returns, counts, ref):
    """Split replay minus rollout by visit number at each edge."""
    order = order.astype(int)
    repeat, tree, _ = np.indices(order.shape)
    indices = (repeat, tree, order)
    rank = np.zeros_like(order)
    for slot in range(12):
        hit = order == slot
        rank[hit] = hit.cumsum(-1)[hit]
    shift = returns - ref.reshape(-1, 4, 12)[indices]
    for mask in [rank == 1, (rank >= 2) & (rank <= 9), rank >= 10]:
        sums = np.zeros_like(ref).reshape(-1, 4, 12)
        np.add.at(sums, indices, shift * mask)
        yield sums.reshape(ref.shape) / counts


def analyze(action, counts, labels, rollout, order, replay_returns):
    observed, replay1, replay2 = labels
    replay = (replay1 + replay2) / 2
    ref = np.repeat(rollout, 16, axis=0)
    terms = list(visit_terms(order, replay_returns, counts, ref))
    np.testing.assert_allclose(sum(terms), replay - ref, atol=1e-10)
    matrix = np.stack([observed, replay, ref, *terms], axis=-1)
    target = pairs(rollout)
    for model, kind, gate in [("paper_all", "rbf", 1), ("paper", "rbf", 5),
                              ("frozen", "matern", 1)]:
        fitted = []
        for n, y in zip(counts, matrix):
            keep = n >= gate
            fitted.append(gp.predict(action[keep], y[keep], n[keep], action, kind))
        pred, forced, ideal, first, early, late = pairs(np.array(fitted).transpose(2, 0, 1))
        if gate == 1:
            base = ideal
        # The thresholded RBF has an additional filtering term, ideal - base.
        smoothing = base - pairs(ref)
        selection = pred - forced
        growth = forced - ideal
        np.testing.assert_allclose(first + early + late, growth, atol=1e-10)
        variance = pred.var(0, ddof=1).mean()
        mse = ((pred - target[0]) * (pred - target[1])).mean()
        yield dict(model=model, B2_rms=split_product(smoothing),
                   S2_rms=split_product(selection), H2_rms=split_product(growth),
                   mse=mse, off_diagonal_bias2=mse-variance, variance=variance,
                   gate_rms=split_product(ideal-base), early_rms=split_product(early),
                   late_rms=split_product(late), reused=(counts >= 10).mean(),
                   rollout_rms=(target[0] * target[1]).mean())


def run():
    records = []
    with np.load(DATA / "replay.npz", allow_pickle=False) as archive:
        fields = ["action", "counts", "labels", "rollout", "order", "replay_returns"]
        for seed, *args in zip(archive["seed"], *(archive[k] for k in fields)):
            records.extend(dict(seed=seed, **row) for row in analyze(*args))
    draws = np.random.default_rng(2026121603).integers(32, size=(2000, 32))
    rows = []
    for model, part in pd.DataFrame(records).groupby("model"):
        for metric, values in part.groupby("seed").mean(numeric_only=True).items():
            samples = values.to_numpy()[draws].mean(1)
            point = values.mean()
            if metric.endswith("_rms"):
                point = np.sqrt(max(0, point))
                samples = np.sqrt(np.maximum(0, samples))
            rows.append([model, metric, point, *np.quantile(samples, [.025, .975])])
    summary = pd.DataFrame(rows, columns=["model", "metric", "mean", "low", "high"])
    main = summary.metric.isin(["B2_rms", "S2_rms", "H2_rms", "mse",
                                "off_diagonal_bias2", "variance"])
    summary[main].to_csv(OUT / "replay.csv", index=False)
    summary[~main].to_csv(OUT / "visits.csv", index=False)
