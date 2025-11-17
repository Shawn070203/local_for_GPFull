import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import ast

# 读取数据
data = '''
threshold,trial,algorithm,success_rate,results,average_inference_time,average_trial_time
1,15,GP All Variation,0.9333333333333333,"[100, 102, 109, 116, 98, 106, 104, 96, 104, 105, 111, 113, 101, 95, 102, 99, 100, 106, 105, 100, 108, 107, 99, 104, 105, 100, 106, 114]",2.583208484666147,49.3005868581
1,30,GP All Variation,0.9666666666666667,"[99, 108, 112, 114, 96, 99, 107, 115, 98, 105, 107, 99, 100, 107, 102, 104, 107, 106, 107, 96, 110, 105, 114, 105, 95, 94, 109, 104, 112]",2.5762366881001677,55.459547943899985
1,60,GP All Variation,0.9666666666666667,"[104, 107, 109, 112, 97, 105, 108, 106, 102, 95, 106, 109, 91, 99, 113, 107, 101, 104, 112, 110, 106, 109, 112, 111, 96, 108, 99, 111, 95]",3.358120511233892,67.35775015356664
1,120,GP All Variation,1.0,"[98, 103, 110, 114, 104, 102, 108, 116, 101, 105, 94, 108, 96, 100, 110, 100, 104, 107, 111, 111, 102, 106, 110, 103, 110, 95, 103, 109, 106, 95]",4.317451093033484,90.71129084623335

2,15,GP All Variation,0.9333333333333333,"[99, 104, 104, 112, 99, 100, 104, 112, 106, 113, 103, 110, 98, 102, 109, 120, 104, 115, 113, 108, 116, 108, 110, 106, 114, 109, 106, 114]",0.5688534376669849,38.11330072540004
2,30,GP All Variation,0.9666666666666667,"[98, 103, 106, 108, 95, 98, 105, 112, 104, 103, 106, 101, 103, 106, 101, 111, 108, 107, 108, 102, 106, 108, 109, 102, 95, 94, 107, 104, 106]",2.1655020273382735,52.97480586279998
2,60,GP All Variation,0.9666666666666667,"[104, 108, 110, 111, 100, 97, 103, 108, 97, 107, 109, 108, 97, 101, 103, 109, 100, 101, 100, 106, 107, 107, 109, 109, 98, 96, 108, 113, 95]",2.3635795265012955,62.21953475073327
2,120,GP All Variation,1.0,"[97, 105, 105, 109, 95, 108, 103, 106, 108, 104, 99, 110, 93, 101, 106, 106, 98, 103, 103, 107, 105, 104, 110, 109, 109, 95, 108, 107, 105, 99]",3.025404669632068,85.3484213090332

3,30,GP All Variation,0.9666666666666667,"[102, 100, 104, 110, 96, 101, 104, 109, 51, 98, 103, 110, 104, 108, 106, 99, 106, 108, 110, 112, 109, 102, 111, 109, 106, 105, 111, 103, 115, 105]",1.8825891320018855,51.29159000703318
3,60,GP All Variation,0.9666666666666667,"[103, 106, 106, 110, 100, 100, 103, 107, 104, 99, 109, 111, 96, 98, 107, 104, 102, 102, 103, 105, 107, 106, 112, 111, 98, 106, 98, 112, 99]",2.328994131836104,62.43582834129981
3,120,GP All Variation,1.0,"[97, 104, 106, 109, 95, 106, 103, 101, 96, 103, 104, 109, 93, 105, 101, 104, 97, 101, 108, 103, 101, 102, 105, 108, 108, 96, 104, 105, 103, 96]",2.2779476656008533,80.00276337833336

5,60,GP All Variation,1.0,"[97, 102, 105, 112, 105, 105, 107, 105, 96, 94, 106, 112, 97, 105, 109, 100, 100, 102, 107, 109, 97, 108, 103, 101, 114, 99, 101, 106, 97, 100]",2.1374135287622873,60.009327750233446
5,120,GP All Variation,1.0,"[96, 103, 107, 106, 96, 106, 104, 105, 108, 102, 103, 102, 95, 100, 106, 103, 98, 102, 103, 106, 104, 102, 105, 109, 109, 95, 104, 109, 98, 104]",1.9646829689319323,77.24721058303281
7,120,GP All Variation,1.0,"[91, 95, 103, 103, 94, 105, 103, 105, 98, 97, 103, 105, 104, 95, 103, 102, 97, 100, 101, 108, 101, 105, 105, 108, 104, 97, 97, 102, 97, 103]",1.8079703267088916,74.79331339689985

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
            "result": 200-res,
            "success_rate": row["success_rate"],
            "threshold": row["threshold"],
        })

df_expanded = pd.DataFrame(expanded_rows)

# 设置颜色调色板 - 使用适合论文的颜色
theme_colors = sns.color_palette("colorblind", n_colors=df_expanded["threshold"].nunique())

# 绘图 - 使用 seaborn 样式和更大字体
sns.set()  # 设置 seaborn 默认样式
sns.set_style("ticks")
# sns.set_context("paper", font_scale=2)  # 显著增加字体大小

plt.figure(figsize=(10, 7))  # 增大图像尺寸以配合更大字体

# 每个算法设置不同 marker
markers = {"1": "o", "2": "s", "3": "^", "5": "D", "7": ">",}  # 圆圈/方块/三角
palette = theme_colors  # 颜色保持之前定义

# 让基础线条更“淡”一些
for thr in df_expanded['threshold'].unique():
    alg_df = df_expanded[df_expanded['threshold'] == thr]
    # 画线 - 使用更粗的线条和更大的标记点
    sns.lineplot(
        x="trials", y="result",
        # x="trials", y="success_rate",
        data=alg_df,
        label=thr,
        marker=markers[str(thr)],
        color=palette[df_expanded['threshold'].unique().tolist().index(thr)],
        ci=95,
        linewidth=1.5,
        markersize=6,
        markeredgewidth=0,
        linestyle='--',
        alpha=0.25,  # 基础线条淡化
    )

# 计算每个 trial 下（跨 threshold）的“平均值最高点”，并突出显示
trial_values = sorted(df_expanded["trials"].unique())
# 先对 (trial, threshold) 聚合求平均
mean_by_tt = (
    df_expanded
    .groupby(["trials", "threshold"], as_index=False)["result"]
    .mean()
    .rename(columns={"result": "mean_result"})
)
# 对每个 trial 选取平均值最高的 threshold 的均值
max_mean_points_y = []
selected_thresholds = []
for t in trial_values:
    sub_mean = mean_by_tt[mean_by_tt["trials"] == t]
    # 找到该 trial 下 mean_result 的最大 threshold
    best_row = sub_mean.loc[sub_mean["mean_result"].idxmax()]
    max_mean_points_y.append(best_row["mean_result"])
    selected_thresholds.append(int(best_row["threshold"]))

# 突出显示这些点和连线
# 使用柔和的红色作为突出线颜色（非艳红）
highlight_color = "#b23a48"
plt.plot(trial_values, max_mean_points_y, color=highlight_color, linewidth=3.0, marker="o",
         markersize=8, markerfacecolor="white", markeredgecolor=highlight_color,
         markeredgewidth=1.2, alpha=0.9, label="Max Mean per Trial")
plt.scatter(trial_values, max_mean_points_y, color=highlight_color, s=80, zorder=5,
            edgecolors="white", linewidth=0.9)

# 在每个点旁标注来源的 threshold
label_color = "#b23a48"  # 柔和的红色，较不刺眼
for x, y, thr in zip(trial_values, max_mean_points_y, selected_thresholds):
    plt.annotate(
        f"{thr}",
        (x, y),
        textcoords="offset points",
        xytext=(6, 6),
        ha="left",
        va="bottom",
        fontsize=16,
        fontweight="bold",
        color=label_color,
        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.65)
    )

plt.xlabel("Trials", fontsize=20)
plt.ylabel("200-steps", fontsize=20)
# 将图例放大并包含“Max per Trial”
plt.legend(title="Threshold", title_fontsize=18, fontsize=16, frameon=True, fancybox=True, shadow=True)
plt.grid(True, alpha=0.3, linewidth=1)
plt.tight_layout()
plt.savefig("sensitivity_Mountain_Car(11.16).png", dpi=300, bbox_inches='tight')
plt.close()