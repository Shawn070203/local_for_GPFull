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