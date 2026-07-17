# Quick Start - Gamma Parameter Optimization

## Easiest Usage

```bash
cd /root/continuous-MCTS-aggregate-methods/para_conti_algorithms/src
python run_gamma_optimization.py
```

Then choose option **1** (Quick Test).

## Run the Quick Test Manually

```bash
cd /root/continuous-MCTS-aggregate-methods/para_conti_algorithms/src
python quick_gamma_test.py
```

## Expected Output Example

```
Quick Gamma Parameter Test for Similarity Merge
==================================================
Choose gamma range:
1. Small range (0.1 - 10)
2. Medium range (0.1 - 50)  
3. Large range (0.1 - 100)
4. Custom range
Enter choice (1-4): 2

Enter number of trials per gamma (default 5): 5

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

...

SUMMARY
Best Gamma: 5.0000
Best Score: 38.60
```

## How to Use the Best Gamma Value

In your code, update the `similarity_merge` method call as follows:

```python
# Original call.
result = rp.similarity_merge(best_actions, all_root_stats)

# Use the best gamma value, assuming the best value found is 5.0.
result = rp.similarity_merge(best_actions, all_root_stats, gamma=5.0)
```

## File Descriptions

- `run_gamma_optimization.py` - Main runner script, recommended.
- `quick_gamma_test.py` - Quick testing tool.
- `gamma_optimization.py` - Full optimization tool.
- `example_gamma_usage.py` - Usage examples.
- `README_gamma_optimization.md` - Detailed documentation.

## FAQ

**Q: How long does it take?**
A: A quick test usually takes 5-15 minutes, depending on the number of trials and gamma values.

**Q: How should I choose the number of trials?**
A: Start with 5 trials for a quick test. After finding an approximate best value, use 10-20 trials for more precise optimization.

**Q: What should I do if the results are inaccurate?**
A: Increase the number of trials, or run the test multiple times and average the results.
