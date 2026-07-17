import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import ast

# 读取数据
data = '''
threshold,r,trial,algorithm,success_rate,results,average_inference_time,average_trial_time
1,15,15,GP All Variation,1.0,"[29, 30, 30, 32, 30, 30, 32, 32, 30, 31, 32, 30, 32, 33, 32, 32, 29, 32, 32, 34]",0.28004718004813184,7.108792101700965
1,15,30,GP All Variation,1.0,"[30, 29, 31, 30, 29, 30, 29, 32, 30, 30, 30, 30, 30, 31, 32, 28, 30, 30, 30, 28]",1.0670160653498897,11.117699535800057
1,15,60,GP All Variation,1.0,"[28, 29, 29, 30, 28, 29, 29, 29, 29, 29, 29, 31, 29, 28, 29, 30, 29, 29, 30, 28]",1.330283895501634,12.2948973685503
1,15,120,GP All Variation,1.0,"[28, 28, 29, 29, 27, 28, 28, 28, 29, 28, 29, 29, 29, 28, 28, 28, 28, 28, 29, 28]",1.1947552112957056,13.528228838999349

2,15.0,15,GP All Variation,1.0,"[31, 32, 32, 32, 31, 33, 33, 36, 31, 31, 35, 33, 33, 32, 33, 36, 33, 34, 32, 34]",0.2684182461502814,11.266537147549979
2,15.0,30,GP All Variation,1.0,"[29, 29, 30, 32, 29, 31, 31, 31, 31, 30, 30, 31, 30, 29, 30, 30, 28, 31, 31, 31]",0.23357454795004742,10.660255414099993
2,15.0,60,GP All Variation,1.0,"[28, 29, 29, 29, 28, 28, 28, 28, 27, 27, 28, 30, 28, 29, 28, 29, 28, 28, 28, 29]",0.21750482730005843,10.577423004700062
2,15.0,120,GP All Variation,1.0,"[27, 28, 27, 28, 28, 29, 28, 30, 28, 28, 28, 28, 28, 28, 28, 28, 27, 28, 28, 29]",0.3153400761502098,12.340127887049926

3,15.0,15,GP All Variation,1.0,"[33, 33, 33, 34, 32, 34, 35, 35, 30, 32, 35, 39, 35, 33, 32, 37, 34, 34, 34, 36]",0.2829335226495232,11.598821560849979
3,15.0,30,GP All Variation,1.0,"[29, 29, 31, 33, 30, 31, 32, 30, 30, 31, 31, 32, 30, 30, 29, 32, 28, 31, 31, 30]",0.23901875805006512,10.773573626300049
3,15.0,60,GP All Variation,1.0,"[28, 28, 28, 29, 28, 29, 28, 31, 29, 28, 30, 31, 28, 28, 28, 29, 28, 28, 29, 29]",0.21301430800012894,10.71665289699995
3,15.0,120,GP All Variation,1.0,"[27, 27, 27, 28, 28, 28, 27, 28, 28, 28, 28, 29, 28, 28, 28, 28, 27, 28, 28, 29]",0.21087450710015218,11.748233078149974

5,15.0,30,GP All Variation,1.0,"[31, 32, 32, 34, 31, 30, 31, 31, 30, 32, 32, 37, 31, 30, 33, 31, 33, 34, 32, 30]",0.25937200484995626,11.232544078550017
5,15.0,60,GP All Variation,1.0,"[28, 30, 29, 29, 27, 29, 28, 30, 28, 29, 29, 30, 29, 28, 29, 29, 28, 28, 30, 29]",0.23194293694978113,11.00677444284995
5,15.0,120,GP All Variation,1.0,"[27, 28, 28, 28, 28, 27, 28, 28, 28, 29, 28, 29, 28, 27, 28, 28, 28, 29, 28, 28]",0.22054048685017733,12.240206547449953

8,15.0,60,GP All Variation,1.0,"[29, 30, 31, 31, 30, 29, 31, 32, 31, 29, 32, 29, 28, 29, 30, 29, 29, 28, 30, 31]",0.2408857057000205,11.15273148000001
8,15.0,120,GP All Variation,1.0,"[28, 28, 29, 30, 29, 28, 30, 28, 28, 28, 28, 30, 28, 28, 29, 30, 28, 28, 29, 28]",0.23605973525000082,12.084613096699991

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
plt.savefig("sensitivity_Narrow_Corridor(11.17).png", dpi=300, bbox_inches='tight')
plt.close()