# Gaussian Process Aggregation in Root-Parallel Monte Carlo Tree Search

**Junlin Xiao** · Companion code for the research report

This study asks how finite search affects the action values learned by a Gaussian process (GP), and when a better estimate leads to a better action. It builds on [GPR2P](https://rlj.org/papers/xiao2026gaussian) and examines scaling, controlled replay, action selection and subtree-based corrections.

## Environment and code availability

The Mountain Car and Pendulum experiments used the Markov decision process (MDP) implementation from my earlier GPR2P work, built on RAPPORT at the Oxford Robotics Institute (ORI), University of Oxford. The RAPPORT code and the ORI-specific MDP implementation belong to ORI. I do not have permission to redistribute them, so this folder excludes both.

This folder contains the additional analysis code for the report. The experimental data, trained models and generated figures are excluded. The report PDF is submitted separately. The numerical tests run without RAPPORT or any experimental files. Reproducing the reported values requires the original saved observations and model parameters.

## Run the self-contained checks

Tested with Python 3.10 on CPU. From this folder, use a fresh virtual environment and run the following.

```sh
python -m pip install -r requirements.txt
python -m unittest -v
```

The tests use synthetic inputs to check GP regression, the replay decomposition, reference-based refitting, action selection and the subtree update. They do not reproduce the paper’s numerical results.

## Report analyses

| Report analysis | Implementation | Main outputs |
| --- | --- | --- |
| 3.1 / 4.1 · Parallel trees and training set size | [scaling.py](study/scaling.py) | `scaling.pdf`, `width.csv`, `contrasts.csv`, `row_count.csv` |
| 3.2 / 4.2 · Search effects relative to fixed rollout | [replay.py](study/replay.py) | `replay.pdf`, `replay.csv`, `visits.csv` |
| 3.3 / 4.3 · Action-value accuracy and simple regret | [gp.py](study/gp.py), [decision.py](study/decision.py) | `decision.pdf`, `example.pdf`, `decision.csv`, `example.csv` |
| 3.4 / 4.4 · Subtree residuals and cumulative reward | [features.py](study/features.py), [subtree.py](study/subtree.py) | `subtree.csv` |

With the local inputs described in [INPUTS.md](INPUTS.md), run `python reproduce.py` to rebuild the figures, tables and paired bootstrap intervals. The script checks selected numbers against the report and writes CSV files under `results/` and PDFs under `results/figures/`.

The default run evaluates both GP configurations from root observations using saved hyperparameters for the diagnostic refit. To repeat the numerical optimization at all 3,024 roots, run `python reproduce.py --refit`. This takes longer and overwrites the same output files. Small numerical changes can affect the maximizer of a nearly flat curve.

## Reading the results

- **Scaling.** Each tree receives a fixed simulation budget, so total work grows with the tree count. The separate fixed-forest comparison measures agreement with another search at the same state.
- **Replay.** The reference is a fixed rollout policy. The three RMS shifts measure smoothing, adaptive selection and subtree growth. Their magnitudes cannot be added because the signed shifts can cancel.
- **Decision quality.** The diagnostic refit uses a dynamic programming reference unavailable to the online planner. The reference is the best feasible return found on the specified action grid. Optimality is unverified. Centered RMSE measures the shape of the value curve, while simple regret measures the reference value lost by the chosen action.
- **Subtrees.** With eight trees and 960 simulations per tree, adding subtree features reduced forecast RMSE by 0.312% relative to root features alone. The full update reduced mean episode reward by 0.458 relative to the unchanged GP. The two comparisons use different baselines.
