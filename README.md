# Gaussian Process Aggregation for Root-Parallel Monte Carlo Tree Search with Continuous Actions

> **Course project**
>
> The code for this course is in [`gpr2p-study/`](./gpr2p-study/). Start with the [study README](./gpr2p-study/README.md) for a guide to the experiments in the report and instructions for running the tests.

## Original GPR2P project

This project contains the code used for the experiments in my paper. It is mainly used to run parallel MCTS-related algorithms on continuous-action and continuous-state environments in RAPPORT. The corresponding environment background and algorithm design are described in the paper: https://arxiv.org/abs/2512.09727

## Directory Overview

- `lunar_lander/`: Lunar Lander environment.
- `mountain_car/`: Mountain Car environment.
- `pendulum/`: Pendulum environment.
- `backup/`: Backup code copied from RAPPORT and modified for this project.
- `results/`: Stores all experiment results, including data files, comparison plots, and outputs under different experiment settings.
- `src/`: Source code for the algorithms, including root parallel, leaf parallel, UCT-PW, Gaussian Process-related methods, parameter tuning, and plotting scripts.

## Environments

`lunar_lander`, `mountain_car`, `pendulum`, and `noisy_teleporter` are the environments used in the experiments. For the environments ported from Gymnasium, I implemented RAPPORT-compatible interfaces.

When using these environments in RAPPORT, use the environment names directly:

- `lunar_lander`
- `mountain_car`
- `pendulum`
- `noisy_teleporter`

## Algorithm Code

The main algorithm implementations are under `src/`, including:

- `src/root_parallel.py`: root parallel implementation.
- `src/leaf_parallel/`: leaf parallel implementations and comparison experiment code.
- `src/uctpw/`: UCT-PW implementations.
- `src/GP.py`, `src/GP_1d.py`, `src/GP_xy.py`, `src/SKIGP.py`: Gaussian Process-related implementations.
- `src/parameter_tuning/`: parameter tuning code.

## Backup Code

The `backup/` directory contains files copied from the original RAPPORT codebase with necessary modifications:

- `backup/noisy_teleporter.py`: Noisy Teleporter is an environment originally designed in RAPPORT. I copied it here and added small modifications so that it can be adapted into the wide corridor and narrow corridor environments.
- `backup/uct.py`: Copied from RAPPORT's UCT file and extended with details required for parallel execution, such as resetting environment settings.

## Experiment Results

All experiment outputs are stored in `results/`. The directory organizes data and figures by algorithm, environment, and experiment type, making it easier to reproduce experiments and compare different methods.
