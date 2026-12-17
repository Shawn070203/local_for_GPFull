"""Extract the offline analysis inputs from a local experiment archive."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from study import DATA


def episodes(source):
    rows = []
    for stage in ("e3", "e4", "wide128", "wide256"):
        with (source / stage / "summary.json").open() as stream:
            for row in json.load(stream):
                method = row["label"].split("_")[0]
                if method in ("gp", "merge"):
                    rows.append(dict(env=row["env"], method=method, t=row["trees"],
                                     b=row["trials"], seed=row["seed"], reward=row["G"]))
    pd.DataFrame(rows).to_csv(DATA / "scaling.csv", index=False)
    diagnostics = pd.read_csv(source / "tables/diagnostic_seeds.csv")
    fixed = diagnostics.query("method == 'gp' and case == 'row_count'")
    cols = ["env", "setting", "seed", "mse", "top", "abs_shift"]
    fixed[cols].to_csv(DATA / "fixed_forests.csv", index=False)


def replays(source):
    states = []
    for seed in range(36100, 36132):
        for j in range(2):
            with np.load(source / f"three_questions/formal/{seed}-{j}.npz") as z:
                states.append(dict(seed=seed, state_index=j, action=z["keys"].ravel(),
                                   counts=z["n"][0].reshape(32, 48),
                                   labels=z["q"].reshape(3, 32, 48),
                                   rollout=z["f"].reshape(48, 2, 64).mean(-1).T,
                                   order=z["order"][0].astype("uint8"),
                                   replay_returns=z["returns"][1:].mean(0)))
    arrays = {key: np.stack([x[key] for x in states]) for key in states[0]}
    np.savez_compressed(DATA / "replay.npz", **arrays)


def decisions(source):
    source = source / "mc_gap_centered"
    fits = pd.read_csv(source / "endpoints.csv", float_precision="round_trip")
    for model in ("matern", "rbf"):
        arrays = {}
        for t in (1, 2, 4, 8, 16, 32, 64):
            with np.load(source / f"{model}_{t}.npz") as z:
                arrays.update(seed=z["seed"], action=z["action"], phase=z["phase"])
                for field in ("root", "reference"):
                    arrays[f"{field}_{t}"] = z[field]
                rows = fits.query("model == @model and trees == @t and method == 'direct'")
                order = pd.MultiIndex.from_product([z["seed"], z["phase"]])
                params = rows.set_index(["seed", "phase"]).loc[order, ["h", "r"]]
                arrays[f"params_{t}"] = params.to_numpy().reshape(72, 3, 2)
        np.savez_compressed(DATA / f"{model}.npz", **arrays)


def subtrees(source):
    source = source / "mc_gap_depth"
    episodes = pd.read_csv(source / "episodes.csv")
    held_out = episodes.query("model == 'matern' and t == 8 and method in ['keep','full']")
    cols = ["seed", "start", "b", "method", "reward", "success", "cost"]
    held_out[cols].to_csv(DATA / "control.csv", index=False)
    weights = {}
    for name in ("root", "full"):
        with np.load(source / f"fits/{name}.npz") as z:
            for key in ("nodes", "offset"):
                weights[f"{name}_{key}"] = z[key]
    np.savez_compressed(DATA / "residuals.npz", **weights)
    for b in (60, 120, 240, 480, 960):
        with np.load(source / f"raw/test_matern_{b}.npz") as z:
            table, events = z["table"], z["events"]
            # Each tree has two blocks. The second block repeats the visit counts.
            slots = events[..., 0].reshape(-1, 2, b)[:, 1].astype(int)
            returns = events[..., 1].reshape(-1, 2, b)[:, 1]
            index = (slots + np.arange(len(slots))[:, None] * table.shape[2]).ravel()
            n = table[..., 2]
            np.testing.assert_array_equal(np.bincount(index).reshape(n.shape), n)
            future = np.bincount(index, returns.ravel()).reshape(n.shape) / n
            prefix = table[..., :23].transpose(3, 0, 1, 2).copy()
            np.savez_compressed(DATA / f"edges_{b}.npz", seed=z["seed"], state=z["state"],
                                remaining=z["h"], prefix=prefix, future=future)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Root of the original experiment archive")
    args = parser.parse_args()
    if not (args.archive / "e3/summary.json").is_file():
        parser.error("The original archive is required. See INPUTS.md.")
    DATA.mkdir(exist_ok=True)
    for stage in (episodes, replays, decisions, subtrees):
        print(f"Preparing {stage.__name__}", flush=True)
        stage(args.archive)
