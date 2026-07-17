# Gamma Parameter Optimization for Similarity Merge

This toolkit automatically searches for the best `gamma` parameter for the `similarity_merge` algorithm.

## File Descriptions

### 1. `gamma_optimization.py` - Full Optimization Tool
- **Grid Search**: Uniformly samples gamma values within a specified range.
- **Bayesian Optimization**: Uses an intelligent sampling strategy.
- **Detailed result analysis and visualization**.

### 2. `quick_gamma_test.py` - Quick Testing Tool
- **Easy to use**: Quickly tests multiple gamma values.
- **Interactive interface**: Choose the test range and parameters.
- **Result visualization**: Automatically generates plots and CSV files.

## Usage

### Quick Test (Recommended)

```bash
cd /root/continuous-MCTS-aggregate-methods/para_conti_algorithms/src
python quick_gamma_test.py
```

**Interactive options:**
1. Choose a gamma range: small, medium, large, or custom.
2. Set the number of trials for each gamma value.
3. Automatically run the tests and generate results.

### Full Optimization

```bash
cd /root/continuous-MCTS-aggregate-methods/para_conti_algorithms/src
python gamma_optimization.py
```

**Optimization methods:**
1. **Grid Search**: Useful for quickly finding an approximate best value.
2. **Bayesian Optimization**: Useful for more precise optimization, but it takes more time.

## Parameters

### Role of the Gamma Parameter
- **Small gamma values (0.1-1.0)**: Looser similarity calculation, allowing more diverse actions.
- **Medium gamma values (1.0-10.0)**: Balances similarity and diversity.
- **Large gamma values (10.0+)**: Stricter similarity calculation, tending to select more similar actions.

### Evaluation Metrics
- **Score**: Main metric. Returns the number of steps on success and adds a 1000-step penalty on failure.
- **Success Rate**: Percentage of successful trials.
- **Mean Steps**: Average number of steps for successful trials.
- **Inference Time**: Time spent on inference.

## Output Files

### 1. Result Files
- `gamma_test_results_YYYYMMDD_HHMMSS.csv`: Detailed result data.
- `gamma_optimization_results_YYYYMMDD_HHMMSS.json`: Full optimization results.

### 2. Visualization Files
- `gamma_quick_test_YYYYMMDD_HHMMSS.png`: Quick-test result plot.
- `gamma_optimization_plot_YYYYMMDD_HHMMSS.png`: Full-optimization result plot.

## Recommendations

### 1. Quick Start
```python
# Run a quick test with the default settings.
python quick_gamma_test.py
# Choose option 2, the medium range, and use 5 trials.
```

### 2. Precise Optimization
```python
# First run the quick test to find an approximate range.
python quick_gamma_test.py

# Then optimize around the best value.
# Edit the gamma_values list in quick_gamma_test.py.
```

### 3. Batch Testing
```python
# Edit the parameters in quick_gamma_test.py.
gamma_values = [1.0, 2.0, 3.0, 4.0, 5.0]  # Custom range.
num_trials = 10  # Increase the number of trials for better accuracy.
```

## Example Results

```
Testing 11 gamma values with 5 trials each
Gamma values: [0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 50.0]

Testing gamma=0.1 (1/11)
  Mean score: 45.20 +/- 12.34
  Success rate: 80.00%
  Mean steps (successful): 45.2

Testing gamma=5.0 (5/11)
  Mean score: 38.60 +/- 8.92
  Success rate: 100.00%
  Mean steps (successful): 38.6
  *** New best gamma: 5.0 with score 38.60

SUMMARY
Best Gamma: 5.0000
Best Score: 38.60
```

## Notes

1. **Computation time**: Each gamma value requires multiple trials. Total time is approximately number of gamma values x number of trials x single-trial time.
2. **Randomness**: Different random seeds may produce different results. Run multiple times and average the results when possible.
3. **Environment setup**: Make sure the `noisy_teleporter_RP` environment parameters are configured correctly.
4. **Memory usage**: Large numbers of trials may consume significant memory. Adjust parameters as needed.

## Troubleshooting

### Common Errors
1. **ImportError**: Make sure you are running from the correct directory and that all dependencies are installed.
2. **Memory Error**: Reduce the number of trials or gamma values.
3. **Timeout**: Increase the time limit or reduce trial complexity.

### Performance Optimization
1. Use fewer trials for preliminary testing.
2. Narrow the search range after finding an approximate best value.
3. Use parallel processing with the `jobs` parameter to speed up computation.
