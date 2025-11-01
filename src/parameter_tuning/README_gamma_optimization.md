# Gamma Parameter Optimization for Similarity Merge

这个工具包用于自动寻找 `similarity_merge` 算法中最优的 `gamma` 参数。

## 文件说明

### 1. `gamma_optimization.py` - 完整优化工具
- **网格搜索 (Grid Search)**: 在指定范围内均匀采样gamma值
- **贝叶斯优化 (Bayesian Optimization)**: 使用智能采样策略
- **详细的结果分析和可视化**

### 2. `quick_gamma_test.py` - 快速测试工具
- **简单易用**: 快速测试多个gamma值
- **交互式界面**: 选择测试范围和参数
- **结果可视化**: 自动生成图表和CSV文件

## 使用方法

### 快速测试 (推荐)

```bash
cd /root/continuous-MCTS-aggregate-methods/para_conti_algorithms/src
python quick_gamma_test.py
```

**交互式选项:**
1. 选择gamma范围 (小/中/大/自定义)
2. 设置每个gamma值的试验次数
3. 自动运行测试并生成结果

### 完整优化

```bash
cd /root/continuous-MCTS-aggregate-methods/para_conti_algorithms/src
python gamma_optimization.py
```

**优化方法:**
1. **网格搜索**: 适合快速找到大致最优值
2. **贝叶斯优化**: 适合精确优化，但需要更多时间

## 参数说明

### Gamma参数的作用
- **小gamma值 (0.1-1.0)**: 相似性计算更宽松，允许更多样化的动作
- **中等gamma值 (1.0-10.0)**: 平衡相似性和多样性
- **大gamma值 (10.0+)**: 相似性计算更严格，倾向于选择相似的动作

### 评估指标
- **Score**: 主要指标，成功时返回步数，失败时加1000惩罚
- **Success Rate**: 成功率
- **Mean Steps**: 成功试验的平均步数
- **Inference Time**: 推理时间

## 输出文件

### 1. 结果文件
- `gamma_test_results_YYYYMMDD_HHMMSS.csv`: 详细结果数据
- `gamma_optimization_results_YYYYMMDD_HHMMSS.json`: 完整优化结果

### 2. 可视化文件
- `gamma_quick_test_YYYYMMDD_HHMMSS.png`: 快速测试结果图
- `gamma_optimization_plot_YYYYMMDD_HHMMSS.png`: 完整优化结果图

## 使用建议

### 1. 快速开始
```python
# 使用默认设置快速测试
python quick_gamma_test.py
# 选择选项2 (中等范围)，试验次数5
```

### 2. 精确优化
```python
# 先运行快速测试找到大致范围
python quick_gamma_test.py

# 然后在最优值附近进行精确优化
# 修改 quick_gamma_test.py 中的 gamma_values 列表
```

### 3. 批量测试
```python
# 修改 quick_gamma_test.py 中的参数
gamma_values = [1.0, 2.0, 3.0, 4.0, 5.0]  # 自定义范围
num_trials = 10  # 增加试验次数提高准确性
```

## 示例结果

```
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

SUMMARY
Best Gamma: 5.0000
Best Score: 38.60
```

## 注意事项

1. **计算时间**: 每个gamma值需要运行多个试验，总时间 = gamma数量 × 试验次数 × 单次试验时间
2. **随机性**: 使用不同随机种子可能得到不同结果，建议多次运行取平均
3. **环境设置**: 确保 `noisy_teleporter_RP` 的环境参数设置正确
4. **内存使用**: 大量试验可能消耗较多内存，建议适当调整参数

## 故障排除

### 常见错误
1. **ImportError**: 确保在正确的目录下运行，并且所有依赖已安装
2. **Memory Error**: 减少试验次数或gamma值数量
3. **Timeout**: 增加时间限制或减少试验复杂度

### 性能优化
1. 使用更少的试验次数进行初步测试
2. 在找到大致最优值后，缩小搜索范围
3. 使用并行处理 (jobs参数) 加速计算
