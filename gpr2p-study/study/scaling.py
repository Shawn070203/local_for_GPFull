"""Fixed budget per tree. All contrasts pair complete episodes by seed."""
import numpy as np
import pandas as pd
from . import DATA, OUT


def run():
    df = pd.read_csv(DATA / "scaling.csv", float_precision="round_trip")
    draws = np.random.default_rng(20261212).integers(40, size=(50000, 40))
    widths, contrasts = [], []
    for env, group in df.groupby("env"):
        table = group.pivot(index="seed", columns=["method", "t"], values="reward")
        if len(table) != 40 or table.isna().any().any():
            raise ValueError("Incomplete paired episodes")
        budget, = group.b.unique()
        for (method, t), column in table.sort_index(axis=1).items():
            scores = column.to_numpy()
            lo, hi = np.quantile(scores[draws].mean(1), [.025, .975])
            widths.append(dict(env=env, method=method, t=t, b=budget, n=len(scores),
                               mean=scores.mean(), lo=lo, hi=hi))
        gp, merge = table["gp"], table["merge"]
        growth = gp[64] - gp[8]
        tests = dict(absolute=gp[64] - merge[64], growth=growth,
                     relative=growth - (merge[64] - merge[8]))
        for test, delta in tests.items():
            draws_mean = delta.to_numpy()[draws].mean(1)
            lo, hi, lo6, hi6 = np.quantile(draws_mean, [.025, .975, .025/6, 1-.025/6])
            contrasts.append(dict(env=env, test=test, mean=delta.mean(), sd=delta.std(),
                                  n=len(delta), lo=lo, hi=hi, lo6=lo6, hi6=hi6))
    pd.DataFrame(widths).to_csv(OUT / "width.csv", index=False)
    pd.DataFrame(contrasts).to_csv(OUT / "contrasts.csv", index=False)
    fixed = pd.read_csv(DATA / "fixed_forests.csv")
    fixed.groupby(["env", "setting"], sort=False)[["mse", "top", "abs_shift"]].mean().to_csv(
        OUT / "row_count.csv")
