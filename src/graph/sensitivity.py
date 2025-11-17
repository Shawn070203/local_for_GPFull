import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import ast

# 读取数据
data = '''
threshold,r,trial,algorithm,success_rate,results,average_inference_time,average_trial_time
1,25,15,GP All Variation,1.0,"[25, 26, 26, 27, 25, 25, 26, 27, 25, 26, 26, 25, 26, 26, 25, 26, 25, 26, 26, 25]",0.22948578849609474,5.885635391200049
1,25,30,GP All Variation,1.0,"[25, 25, 25, 25, 24, 25, 26, 25, 25, 24, 25, 25, 25, 26, 25, 25, 25, 24, 25, 25]",0.8522305252939987,9.152562205051073
1,25,60,GP All Variation,1.0,"[24, 24, 24, 25, 24, 24, 25, 25, 24, 24, 24, 25, 24, 25, 24, 25, 24, 24, 25, 26]",1.0344172946985055,9.839464087202213
1,25,120,GP All Variation,1.0,"[24, 24, 24, 25, 24, 24, 25, 24, 24, 24, 24, 25, 24, 24, 25, 25, 24, 24, 25, 24]",1.1656512007619313,11.23743311924918
 
2,25.0,15,GP All Variation,1.0,"[25, 26, 26, 26, 25, 25, 26, 27, 25, 25, 27, 26, 25, 25, 26, 25, 26, 26, 25, 27]",0.22571093920851126,9.402269694649295
2,25.0,30,GP All Variation,1.0,"[24, 24, 25, 25, 24, 25, 25, 25, 24, 24, 25, 25, 24, 25, 25, 24, 24, 24, 25, 25]",0.20089580059575382,9.009719549900547
2,25.0,60,GP All Variation,1.0,"[24, 24, 24, 24, 24, 24, 25, 25, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24]",0.19509147514909272,9.309488081449308
2,25.0,120,GP All Variation,1.0,"[23, 24, 24, 25, 23, 24, 24, 23, 23, 24, 24, 24, 23, 24, 24, 24, 24, 24, 24, 24]",0.2184806357472553,10.280544701700274

3,25.0,15,GP All Variation,1.0,"[25, 26, 26, 27, 25, 26, 26, 28, 28, 26, 28, 27, 25, 26, 26, 27, 26, 28, 25, 27]",0.2372327936020156,9.638653197750319
3,25.0,30,GP All Variation,1.0,"[24, 24, 25, 25, 25, 25, 26, 27, 24, 25, 26, 26, 25, 25, 25, 24, 25, 24, 24, 25]",0.21709537939823348,9.475316634549745
3,25.0,60,GP All Variation,1.0,"[24, 24, 24, 24, 24, 24, 25, 25, 23, 24, 24, 24, 24, 24, 24, 24, 24, 23, 24, 24]",0.20413265684874204,9.560075346551093
3,25.0,120,GP All Variation,1.0,"[23, 23, 24, 24, 23, 24, 24, 24, 23, 23, 24, 24, 24, 23, 24, 24, 24, 24, 24, 24]",0.20820928800276306,10.797252780399504

5,25.0,15,GP All Variation,1.0,"[27, 27, 28, 32, 28, 30, 31, 28, 27, 28, 27, 31, 27, 26, 27, 27, 27, 25, 27, 28]",0.261279622643633,10.425872663148038
5,25.0,30,GP All Variation,1.0,"[24, 25, 25, 25, 25, 25, 25, 25, 25, 26, 25, 27, 25, 26, 26, 26, 24, 24, 26, 26]",0.22540008830510488,9.68397838779929
5,25.0,60,GP All Variation,1.0,"[24, 24, 24, 25, 24, 24, 24, 25, 24, 24, 23, 24, 23, 24, 24, 24, 23, 23, 23, 25]",0.21087192095583304,9.731289083649608
5,25.0,120,GP All Variation,1.0,"[23, 23, 23, 23, 24, 24, 24, 25, 23, 24, 24, 24, 23, 23, 24, 24, 23, 24, 24, 24]",0.21343188865066623,10.622400187599851
8,25.0,60,GP All Variation,1.0,"[24, 24, 25, 29, 24, 26, 27, 24, 24, 25, 26, 25, 24, 24, 24, 24, 23, 23, 25, 27]",0.2242281730457762,9.98473532315038
8,25.0,120,GP All Variation,1.0,"[23, 23, 24, 24, 24, 24, 24, 24, 23, 24, 24, 25, 23, 23, 24, 24, 24, 23, 23, 25]",0.21815501464625414,10.806755967450226
'''
from io import StringIO
df = pd.read_csv(StringIO(data))

# 将字符串列表转换为列表
# df["results"] = df["results"].apply(ast.literal_eval)
df["results"] = df["results"].apply(ast.literal_eval)

# 展开所有 results，为每个 result 创建一行数据
expanded_rows = []

for _, row in df.iterrows():
    for res in row["results"]:
        expanded_rows.append({
            "trials": row["trial"],
            "algorithm": row["algorithm"],
            "result": 100-res,  # 注释掉：之前用于 result 绘图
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
markers = {"1": "o", "2": "s", "3": "^", "5": "D", "8": ">",}  # 圆圈/方块/三角
palette = theme_colors  # 颜色保持之前定义

# 让基础线条更“淡”一些
for thr in df_expanded['threshold'].unique():
    alg_df = df_expanded[df_expanded['threshold'] == thr]
    # 画线 - 使用更粗的线条和更大的标记点
    sns.lineplot(
        x="trials", y="result",  # 注释掉：之前用于 result 绘图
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
# 注释掉：之前用于 result 绘图
mean_by_tt = (
    df_expanded
    .groupby(["trials", "threshold"], as_index=False)["result"]
    .mean()
    .rename(columns={"result": "mean_result"})
)
# mean_by_tt = (
#     df_expanded
#     .groupby(["trials", "threshold"], as_index=False)["success_rate"]
#     .mean()
#     .rename(columns={"success_rate": "mean_success_rate"})
# )
# 对每个 trial 选取平均值最高的 threshold 的均值
max_mean_points_y = []
selected_thresholds = []
for t in trial_values:
    sub_mean = mean_by_tt[mean_by_tt["trials"] == t]
    # 注释掉：之前用于 result 绘图
    best_row = sub_mean.loc[sub_mean["mean_result"].idxmax()]
    max_mean_points_y.append(best_row["mean_result"])
    # 找到该 trial 下 mean_success_rate 的最大 threshold
    # best_row = sub_mean.loc[sub_mean["mean_success_rate"].idxmax()]
    # max_mean_points_y.append(best_row["mean_success_rate"])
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
plt.ylabel("100-steps", fontsize=20)  # 注释掉：之前用于 result 绘图
# plt.ylabel("Success Rate", fontsize=20)
# 将图例放大并包含“Max per Trial”
plt.legend(title="Threshold", title_fontsize=18, fontsize=16, frameon=True, fancybox=True, shadow=True)
plt.grid(True, alpha=0.3, linewidth=1)
plt.tight_layout()
plt.savefig("sensitivity_Random_Teleporter(11.16).png", dpi=300, bbox_inches='tight')
plt.close()