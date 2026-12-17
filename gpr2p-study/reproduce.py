"""Rebuild the report's figures, paired comparisons and subtree table."""
import argparse
import os

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from study import DATA, OUT, decision, figures, replay, scaling, subtree


def check():
    """Compare with selected rounded numbers in the report."""
    r = pd.read_csv(OUT / "replay.csv").set_index(["model", "metric"])
    shifts = r.loc["frozen", "mean"].loc[["B2_rms", "S2_rms", "H2_rms"]]
    table = pd.read_csv(OUT / "subtree.csv").set_index("b")
    cols = ["keep_rmse", "root_rmse", "full_rmse", "keep_reward", "full_reward"]
    np.testing.assert_allclose(shifts, [1.622, .877, 4.004], atol=.0005)
    np.testing.assert_allclose(table.loc[960, cols],
                               [13.843, 9.862, 9.831, 95.791, 95.332], atol=.0005)
    widths = pd.read_csv(OUT / "width.csv")
    assert len(widths) == 20 and widths.n.sum() == 800
    comparisons = pd.read_csv(OUT / "decision.csv")
    assert len(comparisons) == 28 and comparisons.notna().all().all()
    print(table.loc[[60, 240, 960], cols].round(3).to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refit", action="store_true",
                        help="Optimize the diagnostic GP parameters again at all 3,024 roots.")
    args = parser.parse_args()
    required = ["control.csv", "scaling.csv", "fixed_forests.csv", "replay.npz",
                "rbf.npz", "matern.npz", "residuals.npz"]
    required += [f"edges_{b}.npz" for b in (60, 120, 240, 480, 960)]
    missing = [file for file in required if not (DATA / file).is_file()]
    if missing:
        parser.error("Full analysis requires local data (see INPUTS.md). Missing "
                     + ", ".join(missing) + ". Run python -m unittest -v for data-free checks.")
    OUT.mkdir(exist_ok=True)
    with threadpool_limits(limits=1):
        print("[1/4] Parallel trees and fixed forests", flush=True)
        scaling.run()
        print("[2/4] Controlled replay and GP projections", flush=True)
        replay.run()
        print("[3/4] Centered RMSE and simple regret", flush=True)
        decision.run(args.refit)
        print("[4/4] Subtree forecasts and cumulative reward", flush=True)
        subtree.run()
        check()
        figures.draw()
    print("Checks passed. See results/ for tables and results/figures/ for PDFs.")


if __name__ == "__main__":
    main()
