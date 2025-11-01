# 快速开始 - Gamma参数优化

## 最简单的使用方法

```bash
cd /root/continuous-MCTS-aggregate-methods/para_conti_algorithms/src
python run_gamma_optimization.py
```

然后选择选项 **1** (Quick Test)

## 手动运行快速测试

```bash
cd /root/continuous-MCTS-aggregate-methods/para_conti_algorithms/src
python quick_gamma_test.py
```

## 预期输出示例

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
  Mean score: 45.20 ± 12.34
  Success rate: 80.00%
  Mean steps (successful): 45.2

Testing gamma=5.0 (5/11)
  Mean score: 38.60 ± 8.92
  Success rate: 100.00%
  Mean steps (successful): 38.6
  *** New best gamma: 5.0 with score 38.60

...

SUMMARY
Best Gamma: 5.0000
Best Score: 38.60
```

## 如何使用找到的最优gamma值

在您的代码中，将 `similarity_merge` 方法的调用修改为：

```python
# 原来的调用
result = rp.similarity_merge(best_actions, all_root_stats)

# 使用最优gamma值 (假设找到的最优值是5.0)
result = rp.similarity_merge(best_actions, all_root_stats, gamma=5.0)
```

## 文件说明

- `run_gamma_optimization.py` - 主运行脚本 (推荐)
- `quick_gamma_test.py` - 快速测试工具
- `gamma_optimization.py` - 完整优化工具
- `example_gamma_usage.py` - 使用示例
- `README_gamma_optimization.md` - 详细文档

## 常见问题

**Q: 需要多长时间？**
A: 快速测试通常需要5-15分钟，取决于试验次数和gamma值数量。

**Q: 如何选择试验次数？**
A: 建议先用5次试验快速测试，找到大致最优值后再用10-20次试验精确优化。

**Q: 结果不准确怎么办？**
A: 增加试验次数，或者多次运行取平均结果。
