# Numerical inputs

The full analysis expects the following local files under `data/`. This folder contains code only. Experimental records and trained parameters are excluded. The NPZ files contain NumPy arrays readable with `np.load(path, allow_pickle=False)`. All intervals resample whole seeds, preserving the pairing between methods. The decision and subtree analyses stratify draws by starting condition.

If the original experiment archive is available locally, run `python prepare.py /path/to/archive` from this folder to extract these inputs. The archive root must contain the scaling runs, the diagnostic tables, `three_questions/formal`, `mc_gap_centered` and `mc_gap_depth`. Extraction writes to the ignored `data/` directory. The original files are only read.

| File | Observation unit and contents |
| --- | --- |
| `scaling.csv` | 800 complete episodes. Each method and tree count has 40 paired seeds. `t` is tree count, `b` is simulations per tree and `reward` is undiscounted cumulative reward. |
| `fixed_forests.csv` | Four seed-level summaries per task and row count. Each summary already averages the corresponding state and permutation measurements. The independent forest supplies the prediction targets. |
| `replay.npz` | Two states from each of 32 trajectories. Each state has 48 root actions and 32 searches. The label axis orders the observed means and two controlled replays. The two rollout estimates use disjoint groups of 64 simulations. The visit order and replay returns allow separate estimates for visits 2–9 and 10 onward. |
| `rbf.npz`, `matern.npz` | For each tree count T, `root_T` holds action, mean return and visit count at three stages of 72 trajectories. `reference_T` contains 129 approximate action values. `params_T` stores half-correlation distance and noise ratio for the offline refit. Each configuration uses its own trajectories. |
| `edges_B.npz` | Held-out Mountain Car prefixes at B simulations per tree. The first axis of `prefix` holds action, mean, visits and 20 history/subtree statistics in the order defined in [features.py](study/features.py). Each state supplies two eight-tree groups. `future` holds the next block mean for each edge and is used only for scoring. |
| `residuals.npz` | Two fitted gradient-boosted regressors. Each stores a scalar intercept and numerical trees with feature index, threshold, left child, right child and node value. |
| `control.csv` | Paired episode rewards, success indicators and action costs on 72 fresh seeds at each budget. `keep` uses unchanged GP labels and `full` uses the subtree correction. |

## Estimators

The replay output uses `paper` for RBF with the five-visit gate, `paper_all` for RBF with all observations, and `frozen` for the fixed Matérn configuration. The columns labelled `B2_rms`, `S2_rms` and `H2_rms` refer to smoothing, adaptive selection and subtree growth. The gated fit has an additional filtering contrast in `visits.csv`.

For the decision comparison, `initial` uses the deployed parameters and `direct` uses the offline reference fit. The script averages squared centered errors across roots before taking the square root. Ties receive the mean reference value of the tied actions. Positive regret changes indicate worse recommendations.

For the residual study, an edge with N visits receives another N forced visits in the offline test. Averaging the two block means gives the continued estimate. Root-only and full predictors estimate the next block relative to a local, visit-weighted mean. Both use the same held-out edges. The saved numerical models suffice for inference. The optional training function in [subtree.py](study/subtree.py) uses scikit-learn 1.7.0 and expects a separate feature matrix and next-block means.
