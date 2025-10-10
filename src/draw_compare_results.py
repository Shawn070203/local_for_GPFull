# import pandas as pd
# import numpy as np
# import matplotlib.pyplot as plt
# import seaborn as sns

# # 读取 CSV 数据
# data = '''seed,episode,success_rate
# 63,100,0.0
# 63,200,0.01
# 63,500,0.08
# 63,1000,0.295
# 63,2000,0.587
# 63,4000,0.76475
# 23,100,0.0
# 23,200,0.0
# 23,500,0.02
# 23,1000,0.12
# 23,2000,0.4015
# 23,4000,0.68125
# 13,100,0.0
# 13,200,0.0
# 13,500,0.006
# 13,1000,0.014
# 13,2000,0.28
# 13,4000,0.62275
# 7,100,0.01
# 7,200,0.02
# 7,500,0.13
# 7,1000,0.274
# 7,2000,0.489
# 7,4000,0.70175
# 10,100,0.0
# 10,200,0.0
# 10,500,0.082
# 10,1000,0.229
# 10,2000,0.469
# 10,4000,0.6925'''

# from io import StringIO
# df = pd.read_csv(StringIO(data))

# # 计算不同 episode 下 success_rate 的均值和标准误
# summary = df.groupby("episode")["success_rate"].agg(["mean", "std"]).reset_index()
# summary.rename(columns={"mean": "avg_success_rate", "std": "std_success_rate"}, inplace=True)

# # 计算置信区间 (95% 置信区间)
# n = df["seed"].nunique()
# summary["ci"] = 1.96 * summary["std_success_rate"] / np.sqrt(n)

# # 绘图
# plt.figure(figsize=(8, 5))
# sns.lineplot(x="episode", y="avg_success_rate", data=summary, marker='o', label='Average Success Rate')
# plt.fill_between(summary["episode"], 
#                  summary["avg_success_rate"] - summary["ci"], 
#                  summary["avg_success_rate"] + summary["ci"], 
#                  alpha=0.3)

# plt.xlabel("Episode")
# plt.ylabel("Success Rate")
# plt.title("Success Rate vs Episode with 95% CI")
# plt.legend()
# plt.grid()
# plt.savefig("success_rate_plot.png", dpi=300)
# plt.close()

# import pandas as pd
# import numpy as np
# import matplotlib.pyplot as plt
# import seaborn as sns

# # 读取 CSV 数据
# data = '''r,trial,algorithm,score,results
# 20,5,Similarity Vote,0.0,"[100, 100, 100, 100, 100]"
# 20,5,Similarity Merge,0.0,"[100, 100, 100, 100, 100]"
# 20,5,Max,0.0,"[100, 100, 100, 100, 100]"
# 20,6,Similarity Vote,0.3,"[100, 80, 100, 100, 100, 100, 100, 86, 77, 100]"
# 20,6,Similarity Merge,0.2,"[100, 100, 76, 86, 100, 100, 100, 100, 100, 100]"
# 20,6,Max,0.5,"[100, 100, 100, 77, 100, 100, 83, 78, 76, 88]"
# 20,7,Similarity Vote,0.8,"[100, 100, 87, 94, 78, 77, 79, 82, 71, 90]"
# 20,7,Similarity Merge,0.8,"[72, 86, 86, 89, 83, 75, 100, 86, 75, 100]"
# 20,7,Max,0.8,"[100, 87, 100, 87, 80, 90, 78, 81, 70, 88]"
# 20,15,Similarity Vote,1.0,"[76, 91, 92, 79, 79]"
# 20,15,Similarity Merge,1.0,"[73, 92, 86, 81, 87]"
# 20,15,Max,1.0,"[78, 94, 87, 88, 85]"
# 20,10,Similarity Vote,0.8,"[75, 100, 84, 99, 85]"
# 20,10,Similarity Merge,1.0,"[77, 96, 81, 84, 75]"
# 20,10,Max,1.0,"[75, 94, 90, 87, 79]"
# 20,8,Similarity Vote,0.8,"[75, 100, 81, 87, 77]"
# 20,8,Similarity Merge,0.6,"[72, 100, 84, 100, 72]"
# 20,8,Max,0.6,"[67, 100, 75, 92, 100]"
# 20,12,Similarity Vote,1.0,"[86, 83, 85, 83, 87]"
# 20,12,Similarity Merge,1.0,"[78, 83, 82, 92, 81]"
# 20,12,Max,0.8,"[79, 100, 99, 85, 83]"


# '''

# from io import StringIO
# df = pd.read_csv(StringIO(data))

# # 设置颜色调色板
# theme_colors = sns.color_palette("Set2", n_colors=df["algorithm"].nunique())

# # 绘制不同 algorithm 的 success_rate 曲线
# plt.figure(figsize=(8, 5))
# sns.lineplot(x="trial", y="score", hue="algorithm", data=df, marker='o', palette=theme_colors)

# plt.xlabel("Trials")
# plt.ylabel("Success Rate")
# plt.title("Success Rate vs Trials for Different Algorithms")
# plt.legend(title="Algorithm")
# plt.grid()

# # 保存图像
# plt.savefig("success_rate_vs_trials__random_rapport(Combination).png", dpi=300)
# plt.close()

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import ast

# 读取数据
data = '''
r,trial,algorithm,success_rate,results
15,90,Similarity Merge,1.0,"[11, 13, 13, 13, 12, 14, 14, 12, 12, 11, 11, 11, 12, 14, 17, 13, 12, 14, 16, 13, 13, 16, 12, 13, 12, 14, 14, 15, 14, 13, 13, 12, 13, 12, 14, 14, 16, 17, 15, 12, 12, 12, 12, 14, 12, 14, 14, 13, 13, 15]"
15,90,Max,1.0,"[12, 13, 14, 13, 12, 13, 14, 12, 13, 12, 15, 13, 12, 13, 12, 14, 15, 13, 12, 13, 13, 15, 11, 13, 13, 13, 13, 13, 16, 16, 13, 13, 13, 15, 14, 13, 15, 13, 13, 13, 13, 13, 14, 14, 13, 13, 12, 12, 15, 13]"
15,90,GP Full,1.0,"[12, 12, 13, 12, 13, 12, 14, 13, 13, 12, 12, 12, 13, 12, 13, 13, 12, 12, 12, 12, 13, 12, 12, 12, 13, 13, 12, 11, 12, 12, 13, 13, 12, 13, 13, 13, 12, 13, 12, 13, 11, 13, 13, 13, 11, 14, 12, 14, 12, 13]"
15,90,Similarity Vote,1.0,"[11, 13, 13, 11, 13, 15, 12, 13, 13, 12, 12, 12, 13, 13, 12, 12, 12, 14, 14, 14, 14, 14, 13, 14, 12, 11, 15, 13, 12, 13, 13, 14, 13, 12, 11, 12, 12, 13, 13, 14, 13, 15, 14, 14, 13, 14, 14, 12, 13, 13]"
15,60,Similarity Vote,1.0,"[15, 15, 12, 14, 12, 13, 14, 13, 12, 13, 14, 12, 14, 13, 15, 13, 14, 12, 15, 13, 14, 15, 12, 15, 14, 13, 14, 14, 12, 17, 14, 16, 13, 12, 15, 13, 14, 12, 15, 14, 12, 12, 12, 14, 14, 13, 12, 14, 13, 13]"
15,60,Similarity Merge,1.0,"[13, 11, 14, 12, 14, 15, 15, 13, 13, 13, 13, 13, 16, 13, 13, 15, 13, 11, 14, 15, 13, 14, 14, 14, 14, 14, 13, 14, 14, 12, 10, 14, 13, 12, 11, 14, 14, 12, 15, 14, 14, 13, 12, 11, 14, 11, 12, 12, 14, 15]"
15,60,Max,1.0,"[16, 16, 17, 16, 12, 13, 13, 12, 13, 12, 12, 16, 16, 13, 15, 17, 14, 13, 14, 15, 13, 13, 17, 13, 16, 14, 14, 13, 14, 14, 16, 16, 14, 14, 14, 12, 14, 14, 16, 14, 15, 12, 13, 12, 14, 12, 14, 16, 12, 15]"
15,60,GP Full,1.0,"[12, 12, 12, 12, 12, 12, 13, 13, 12, 13, 13, 12, 13, 12, 13, 12, 12, 12, 13, 12, 13, 12, 12, 13, 11, 13, 12, 14, 12, 13, 14, 14, 14, 12, 13, 12, 12, 13, 14, 12, 13, 12, 12, 12, 12, 12, 12, 14, 12, 14]"
15,30,Similarity Vote,1.0,"[15, 14, 18, 13, 15, 14, 13, 13, 13, 14, 16, 14, 16, 15, 14, 19, 17, 14, 15, 17, 13, 14, 15, 13, 14, 21, 14, 13, 16, 16, 17, 14, 14, 14, 14, 13, 15, 20, 14, 13, 15, 14, 14, 13, 15, 20, 12, 20, 13, 18]"
15,30,Similarity Merge,1.0,"[15, 16, 16, 12, 14, 13, 19, 12, 13, 16, 12, 13, 16, 16, 15, 14, 12, 11, 12, 17, 17, 16, 11, 15, 16, 14, 15, 16, 13, 20, 13, 13, 14, 13, 17, 17, 12, 13, 15, 14, 16, 12, 13, 15, 14, 18, 13, 12, 14, 14]"
15,30,Max,1.0,"[16, 20, 20, 14, 15, 16, 17, 12, 18, 12, 16, 15, 13, 12, 13, 13, 21, 13, 24, 19, 17, 23, 18, 21, 16, 16, 11, 21, 18, 21, 14, 15, 17, 17, 14, 16, 16, 16, 13, 14, 15, 14, 19, 15, 13, 14, 13, 21, 15, 15]"
15,30,GP Full,1.0,"[12, 12, 12, 13, 15, 13, 15, 15, 13, 14, 13, 14, 14, 12, 14, 14, 13, 12, 13, 14, 13, 13, 13, 13, 14, 11, 13, 14, 12, 13, 13, 13, 13, 14, 14, 13, 13, 13, 15, 13, 14, 13, 14, 12, 15, 15, 12, 12, 13, 12]"
15,15,Similarity Vote,1.0,"[15, 19, 16, 13, 29, 15, 23, 19, 19, 23, 17, 15, 16, 12, 14, 12, 19, 20, 18, 20, 24, 13, 15, 25, 19, 23, 19, 14, 17, 17, 16, 23, 15, 15, 17, 18, 19, 15, 16, 24, 15, 19, 14, 20, 13, 22, 24, 28, 15, 15]"
15,15,Similarity Merge,1.0,"[15, 14, 13, 19, 21, 17, 25, 13, 24, 16, 15, 28, 21, 14, 28, 17, 18, 18, 18, 16, 16, 15, 15, 14, 15, 16, 17, 15, 14, 18, 18, 15, 19, 17, 13, 14, 19, 16, 14, 12, 14, 14, 17, 13, 17, 15, 16, 14, 15, 20]"
15,15,Max,1.0,"[18, 26, 14, 14, 29, 26, 22, 14, 16, 16, 20, 27, 17, 17, 19, 16, 27, 21, 17, 16, 18, 12, 23, 28, 17, 25, 14, 19, 14, 14, 23, 24, 14, 18, 18, 24, 24, 22, 22, 19, 25, 14, 13, 26, 16, 22, 21, 27, 24, 37]"
15,15,GP Full,1.0,"[12, 14, 14, 13, 12, 14, 12, 14, 13, 11, 13, 13, 16, 14, 13, 15, 11, 11, 13, 12, 15, 12, 13, 13, 12, 13, 14, 12, 14, 12, 12, 15, 12, 13, 12, 14, 14, 13, 12, 15, 12, 13, 12, 14, 15, 14, 12, 13, 13, 12]"
15,10,Similarity Vote,1.0,"[18, 20, 15, 20, 19, 14, 14, 17, 15, 22, 20, 13, 30, 23, 19, 33, 14, 31, 19, 32, 18, 33, 23, 20, 21, 17, 17, 20, 20, 30, 13, 13, 27, 12, 43, 20, 17, 15, 18, 15, 28, 31, 21, 23, 32, 16, 36, 27, 28, 32]"
15,10,Similarity Merge,1.0,"[18, 14, 18, 16, 19, 16, 19, 26, 16, 26, 29, 20, 16, 23, 13, 16, 16, 21, 24, 16, 22, 16, 13, 19, 14, 13, 21, 19, 17, 19, 17, 20, 17, 18, 25, 13, 23, 20, 17, 14, 18, 13, 18, 22, 22, 19, 17, 19, 20, 19]"
15,10,Max,1.0,"[15, 16, 19, 19, 16, 18, 15, 17, 20, 13, 14, 22, 20, 14, 15, 22, 19, 17, 22, 15, 25, 24, 17, 18, 23, 15, 17, 16, 17, 24, 13, 19, 31, 15, 23, 17, 14, 19, 19, 19, 25, 19, 17, 16, 19, 23, 20, 18, 16, 18]"
15,10,GP Full,1.0,"[13, 13, 13, 16, 12, 18, 17, 18, 13, 13, 18, 13, 12, 16, 15, 15, 13, 15, 17, 16, 15, 13, 20, 14, 13, 14, 13, 17, 13, 14, 18, 17, 13, 17, 15, 20, 19, 16, 13, 16, 13, 18, 13, 13, 19, 16, 11, 14, 14, 13]"
15,120,Similarity Vote,1.0,"[13, 12, 14, 12, 13, 12, 12, 13, 12, 13, 12, 15, 15, 12, 12, 13, 13, 12, 12, 12, 14, 12, 13, 12, 12, 13, 13, 13, 13, 15, 13, 11, 14, 12, 14, 12, 13, 12, 14, 14, 12, 12, 12, 12, 12, 14, 13, 12, 13, 13]"
15,120,Similarity Merge,1.0,"[12, 12, 12, 13, 13, 13, 13, 14, 11, 13, 13, 13, 13, 14, 15, 13, 11, 12, 14, 12, 12, 12, 14, 14, 12, 11, 14, 14, 14, 13, 13, 14, 14, 15, 12, 11, 13, 14, 14, 13, 10, 12, 13, 13, 13, 14, 14, 10, 11, 13]"
15,120,Max,1.0,"[13, 13, 12, 15, 14, 13, 12, 13, 13, 13, 14, 12, 14, 11, 14, 12, 15, 14, 13, 13, 15, 16, 13, 12, 11, 12, 13, 14, 14, 13, 13, 13, 12, 14, 14, 13, 13, 12, 12, 13, 14, 12, 14, 13, 12, 14, 12, 13, 12, 13]"
15,120,GP Full,1.0,"[12, 11, 12, 13, 12, 12, 12, 12, 12, 12, 13, 12, 13, 12, 14, 13, 13, 12, 12, 12, 13, 15, 13, 13, 13, 12, 13, 14, 13, 12, 12, 12, 13, 12, 12, 12, 13, 13, 14, 12, 12, 12, 12, 12, 12, 13, 15, 12, 12, 13]"
'''
from io import StringIO
df = pd.read_csv(StringIO(data))

# 将字符串列表转换为列表
df["results"] = df["results"].apply(ast.literal_eval)

# 展开所有 results 分数（保留100）
expanded_rows = []

for _, row in df.iterrows():
    for res in row["results"]:
        expanded_rows.append({
            "trials": row["trial"],
            "algorithm": row["algorithm"],
            "result": 100-res,
            "success_rate": row["success_rate"]
        })

df_expanded = pd.DataFrame(expanded_rows)

# 设置颜色调色板 - 使用适合论文的颜色
theme_colors = sns.color_palette("colorblind", n_colors=df_expanded["algorithm"].nunique())

# 绘图 - 使用 seaborn 样式和更大字体
sns.set()  # 设置 seaborn 默认样式
sns.set_style("whitegrid")
sns.set_context("paper", font_scale=3)  # 显著增加字体大小

plt.figure(figsize=(10, 7))  # 增大图像尺寸以配合更大字体

# 每个算法设置不同 marker
markers = {"Similarity Merge": "o", "Max": "s", "GP Full": "^", "Similarity Vote": "D", "Most Visited": ">"}  # 圆圈/方块/三角
palette = theme_colors  # 颜色保持之前定义

for alg in df_expanded['algorithm'].unique():
    alg_df = df_expanded[df_expanded['algorithm'] == alg]
    # 画线 - 使用更粗的线条和更大的标记点
    sns.lineplot(
        x="trials", y="result",
        # x="trials", y="success_rate",
        data=alg_df,
        label=alg,
        marker=markers[alg],
        color=palette[df_expanded['algorithm'].unique().tolist().index(alg)],
        ci=95, 
        linewidth=3,  # 增加线条粗细
        markersize=10,  # 增加标记点大小
        markeredgewidth=2  # 增加标记点边缘粗细
    )

plt.xlabel("Trials", fontsize=20)
plt.ylabel("100-steps", fontsize=20)
# plt.title("performance vs Trials", fontsize=24)
plt.legend(title="Algorithm", title_fontsize=18, fontsize=16, frameon=True, fancybox=True, shadow=True)
plt.grid(True, alpha=0.3, linewidth=1)
plt.tight_layout()
plt.savefig("performance_vs_trials_(USED).png", dpi=300, bbox_inches='tight')
plt.close()