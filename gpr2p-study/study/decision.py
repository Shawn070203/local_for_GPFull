"""Compare action-value fit with the quality of the highest-ranked action."""
import numpy as np
import pandas as pd
from . import DATA, OUT, stratified_draws, gp


def metrics(pred, reference):
    error = (pred - reference).var(axis=-1)
    ties = pred == pred.max(axis=-1, keepdims=True)
    chosen = (reference * ties).sum(axis=-1) / ties.sum(axis=-1)
    return error, reference.max(axis=-1) - chosen


def evaluate(data, model, trees, optimize):
    grid = data["action"]
    roots = data[f"root_{trees}"]
    truth = data[f"reference_{trees}"]
    params = data[f"params_{trees}"]
    initial, direct = np.empty_like(truth), np.empty_like(truth)
    for i in np.ndindex(truth.shape[:2]):
        x, y, n = roots[i].T
        if model == "rbf":
            keep = n >= 5
            x, y, n = x[keep], y[keep], n[keep]
        initial[i] = gp.predict(x, y, n, grid, model)
        point = gp.refit(x, y, n, grid, model, truth[i]) if optimize else params[i]
        direct[i] = gp.predict(x, y, n, grid, model, point)
    if model == "matern" and trees == 8:
        k = (data["seed"].tolist().index(7010), data["phase"].tolist().index("middle"))
        pd.DataFrame(dict(action=grid, reference=truth[k], deployed=initial[k],
                          refit=direct[k])).to_csv(OUT / "example.csv", index=False)
    return metrics(initial, truth), metrics(direct, truth)


def run(optimize=False):
    draws = stratified_draws(2026121605)
    rows = []
    for model in ("rbf", "matern"):
        with np.load(DATA / f"{model}.npz", allow_pickle=False) as data:
            for t in (1, 2, 4, 8, 16, 32, 64):
                before, after = evaluate(data, model, t, optimize)
                for name, (mse, regret) in zip(("initial", "direct"), [before, after]):
                    change = (regret - before[1]).mean(axis=1)
                    low, high = np.quantile(change[draws].mean(1), [.025, .975])
                    rows.append(dict(model=model, trees=t, method=name,
                                     centered_rmse=np.sqrt(mse.mean()), regret=regret.mean(),
                                     change=change.mean(), low=low, high=high))
    pd.DataFrame(rows).to_csv(OUT / "decision.csv", index=False)
