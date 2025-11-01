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
r,trial,algorithm,success_rate,results,average_inference_time,average_trial_time
15,15,Similarity Merge,1.0,"[37, 38, 39, 40, 37, 37, 37, 40, 39, 39, 38, 39, 34, 36, 37, 42, 36, 37, 42, 43]",0.02870481219906651,7.452363525400051
15,15,Max,1.0,"[40, 41, 41, 42, 38, 41, 43, 44, 41, 43, 41, 42, 43, 42, 43, 43, 40, 40, 42, 47]",0.0028329426996606343,8.213707222499988
15,15,Most Visited,1.0,"[54, 59, 61, 61, 52, 48, 52, 56, 55, 61, 58, 61, 59, 64, 60, 60, 55, 54, 55, 64]",0.004933295299815654,11.139471370650062
15,15,GP Full,1.0,"[31, 30, 29, 30, 29, 30, 30, 31, 30, 32, 29, 30, 29, 32, 33, 35, 29, 30, 32, 33]",1.545640235549763,10.826715069550165
15,15,Single MCTS,1.0,"[55, 59, 62, 75, 57, 62, 64, 64, 59, 65, 64, 59, 59, 59, 62, 61, 62, 59, 75, 65]",0.0018186012490787108,11.950599826600001
15,30,Similarity Merge,1.0,"[32, 33, 35, 37, 33, 35, 36, 35, 33, 35, 36, 33, 36, 33, 37, 38, 34, 37, 37, 38]",0.02457028519999227,7.742271481449999
15,30,Max,1.0,"[37, 38, 39, 40, 41, 42, 41, 41, 40, 40, 41, 41, 38, 37, 39, 45, 39, 37, 37, 43]",0.002649144250023028,8.363641471300005
15,30,Most Visited,1.0,"[46, 49, 49, 50, 45, 49, 51, 51, 49, 51, 49, 55, 47, 45, 54, 48, 44, 46, 46, 54]",0.004354134100023543,10.207077348000002
15,30,GP Full,1.0,"[28, 29, 30, 29, 29, 29, 31, 29, 28, 28, 29, 31, 31, 30, 29, 31, 29, 29, 30, 30]",2.6929097594499822,13.080303367849996
15,30,Single MCTS,1.0,"[51, 56, 56, 63, 53, 55, 57, 58, 56, 52, 58, 56, 51, 55, 60, 65, 56, 56, 55, 55]",0.0015593336499989618,11.847957318849993
15,60,Similarity Merge,1.0,"[31, 33, 34, 36, 34, 34, 35, 34, 34, 36, 34, 36, 33, 34, 34, 33, 33, 36, 34, 34]",0.02928328650002925,8.207664120899997
15,60,Max,1.0,"[33, 36, 38, 38, 36, 35, 36, 37, 38, 38, 37, 38, 37, 36, 36, 37, 35, 36, 36, 37]",0.0024358095000138746,8.593960862800008
15,60,Most Visited,1.0,"[42, 43, 43, 46, 42, 43, 44, 44, 39, 46, 45, 46, 42, 41, 44, 45, 41, 43, 41, 41]",0.004371619699961115,10.366620563600003
15,60,GP Full,1.0,"[29, 29, 30, 29, 28, 29, 29, 30, 30, 29, 30, 30, 30, 29, 30, 30, 29, 29, 28, 29]",7.624294192400089,20.2428902017
15,60,Single MCTS,1.0,"[47, 48, 49, 52, 44, 46, 49, 56, 49, 50, 60, 49, 46, 55, 51, 53, 48, 52, 46, 50]",0.0014456291497879192,11.806001956249991
15,120,Similarity Merge,1.0,"[31, 33, 33, 34, 32, 34, 35, 35, 33, 33, 34, 33, 34, 32, 33, 34, 34, 33, 33, 34]",0.034507999950005794,9.612579999799994
15,120,Max,1.0,"[33, 33, 34, 36, 33, 35, 34, 36, 34, 34, 34, 38, 32, 36, 35, 34, 33, 32, 35, 35]",0.0023051539499874705,9.841496728149997
15,120,Most Visited,1.0,"[39, 39, 41, 42, 38, 38, 40, 41, 38, 41, 41, 42, 39, 40, 39, 42, 39, 39, 40, 40]",0.004536433500044268,11.30326889200001
15,120,GP Full,1.0,"[29, 30, 30, 31, 32, 29, 29, 31, 29, 30, 32, 30, 31, 31, 30, 31, 31, 29, 31, 30]",12.804313150349998,29.3327968639
15,120,Single MCTS,1.0,"[43, 43, 44, 47, 42, 43, 48, 46, 43, 48, 43, 45, 46, 45, 46, 54, 44, 46, 47, 45]",0.0013570004503435484,13.376964732550016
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
sns.set_style("ticks")
# sns.set_context("paper", font_scale=2)  # 显著增加字体大小

plt.figure(figsize=(10, 7))  # 增大图像尺寸以配合更大字体

# 每个算法设置不同 marker
markers = {"Similarity Merge": "o", "Max": "s", "GP Full": "^", "Similarity Vote": "D", "Most Visited": ">", "Single MCTS": "v"}  # 圆圈/方块/三角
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
        linewidth=2,  # 增加线条粗细
        markersize=10,  # 增加标记点大小
        markeredgewidth=0,  # 增加标记点边缘粗细
        linestyle='--',
    )

plt.xlabel("Trials", fontsize=20)
# plt.xlabel("Trials(according to GP Full)", fontsize=20)
plt.ylabel("100-steps", fontsize=20)
# plt.title("performance vs Trials", fontsize=24)
plt.legend(title="Algorithm", title_fontsize=18, fontsize=16, frameon=True, fancybox=True, shadow=True)
plt.grid(True, alpha=0.3, linewidth=1)
plt.tight_layout()
plt.savefig("performance_vs_trials_narrow_corridor(10.29).png", dpi=300, bbox_inches='tight')
# plt.savefig("GP_Full_vs_Single_MCTS(same running time).png", dpi=300, bbox_inches='tight')
plt.close()