import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import ast

# GPR2P-EA, GPR2P, Single Thread, Single Thread (8x)
# Read data.
data = '''
r,trial,algorithm,success_rate,results,average_inference_time,average_trial_time
15,15,Similarity Vote,1.0,"[41, 43, 43, 46, 41, 43, 42, 50, 46, 46, 44, 46, 43, 41, 43, 43, 41, 41, 41, 48]",0.01328162239442463,14.264200143999187
15,15,Similarity Merge,1.0,"[37, 38, 39, 40, 37, 37, 37, 40, 39, 39, 38, 39, 34, 36, 37, 42, 36, 37, 42, 43]",0.02870481219906651,7.452363525400051
15,15,Max,1.0,"[40, 41, 41, 42, 38, 41, 43, 44, 41, 43, 41, 42, 43, 42, 43, 43, 40, 40, 42, 47]",0.0028329426996606343,8.213707222499988
15,15,Most Visited,1.0,"[54, 59, 61, 61, 52, 48, 52, 56, 55, 61, 58, 61, 59, 64, 60, 60, 55, 54, 55, 64]",0.004933295299815654,11.139471370650062
15,15,Single Thread,1.0,"[55, 59, 62, 75, 57, 62, 64, 64, 59, 65, 64, 59, 59, 59, 62, 61, 62, 59, 75, 65]",0.0018186012490787108,11.950599826600001
15,15,Single Thread (8x),1.0,"[43, 43, 44, 47, 42, 43, 48, 46, 43, 48, 43, 45, 46, 45, 46, 54, 44, 46, 47, 45]",0.0013570004503435484,13.376964732550016
15,15,GPR2P,1.0,"[29, 30, 30, 32, 30, 30, 32, 32, 30, 31, 32, 30, 32, 33, 32, 32, 29, 32, 32, 34]",0.28004718004813184,7.108792101700965
15,15,GPR2P-EA,1.0,"[33, 34, 34, 35, 35, 35, 36, 39, 33, 35, 37, 35, 34, 35, 36, 38, 35, 37, 36, 39]",0.2909907473507246,12.137844289750092

15,30,Similarity Merge,1.0,"[32, 33, 35, 37, 33, 35, 36, 35, 33, 35, 36, 33, 36, 33, 37, 38, 34, 37, 37, 38]",0.02457028519999227,7.742271481449999
15,30,Max,1.0,"[37, 38, 39, 40, 41, 42, 41, 41, 40, 40, 41, 41, 38, 37, 39, 45, 39, 37, 37, 43]",0.002649144250023028,8.363641471300005
15,30,Most Visited,1.0,"[46, 49, 49, 50, 45, 49, 51, 51, 49, 51, 49, 55, 47, 45, 54, 48, 44, 46, 46, 54]",0.004354134100023543,10.207077348000002
15,30,Single Thread,1.0,"[51, 56, 56, 63, 53, 55, 57, 58, 56, 52, 58, 56, 51, 55, 60, 65, 56, 56, 55, 55]",0.0015593336499989618,11.847957318849993
15,30,GPR2P,1.0,"[30, 29, 31, 30, 29, 30, 29, 32, 30, 30, 30, 30, 30, 31, 32, 28, 30, 30, 30, 28]",1.0670160653498897,11.117699535800057
15,30,Similarity Vote,1.0,"[37, 38, 41, 41, 39, 40, 39, 42, 41, 42, 39, 41, 37, 37, 42, 41, 37, 42, 37, 43]",0.010761267253110418,13.476141956998617
15,30,Single Thread (8x),1.0,"[37, 41, 46, 47, 40, 41, 41, 44, 42, 41, 37, 44, 41, 45, 45, 40, 46, 39, 44, 43]",0.0009480042992890958,7.543803239099861
15,30,GPR2P-EA,1.0,"[32, 32, 33, 34, 32, 33, 32, 37, 34, 34, 35, 33, 33, 31, 31, 34, 33, 34, 36, 35]",1.2535730224503367,17.11134877330005

15,60,Similarity Merge,1.0,"[31, 33, 34, 36, 34, 34, 35, 34, 34, 36, 34, 36, 33, 34, 34, 33, 33, 36, 34, 34]",0.02928328650002925,8.207664120899997
15,60,Max,1.0,"[33, 36, 38, 38, 36, 35, 36, 37, 38, 38, 37, 38, 37, 36, 36, 37, 35, 36, 36, 37]",0.0024358095000138746,8.593960862800008
15,60,Most Visited,1.0,"[42, 43, 43, 46, 42, 43, 44, 44, 39, 46, 45, 46, 42, 41, 44, 45, 41, 43, 41, 41]",0.004371619699961115,10.366620563600003
15,60,Single Thread,1.0,"[47, 48, 49, 52, 44, 46, 49, 56, 49, 50, 60, 49, 46, 55, 51, 53, 48, 52, 46, 50]",0.0014456291497879192,11.806001956249991
15,60,GPR2P,1.0,"[28, 29, 29, 30, 28, 29, 29, 29, 29, 29, 29, 31, 29, 28, 29, 30, 29, 29, 30, 28]",1.330283895501634,12.2948973685503
15,60,Similarity Vote,1.0,"[36, 36, 37, 39, 34, 37, 38, 37, 37, 37, 37, 39, 37, 37, 37, 38, 36, 37, 39, 38]",0.0089995840076881,10.397671688801347
15,60,Single Thread (8x),1.0,"[40, 41, 40, 45, 37, 39, 41, 42, 39, 41, 41, 40, 39, 40, 44, 42, 39, 37, 40, 44]",0.0009054521998677955,10.396609927600093
15,60,GPR2P-EA,1.0,"[30, 31, 31, 33, 31, 32, 34, 32, 31, 32, 32, 32, 30, 31, 34, 32, 32, 30, 32, 31]",1.1878848601498249,16.297060871799886

15,120,Similarity Merge,1.0,"[31, 33, 33, 34, 32, 34, 35, 35, 33, 33, 34, 33, 34, 32, 33, 34, 34, 33, 33, 34]",0.034507999950005794,9.612579999799994
15,120,Max,1.0,"[33, 33, 34, 36, 33, 35, 34, 36, 34, 34, 34, 38, 32, 36, 35, 34, 33, 32, 35, 35]",0.0023051539499874705,9.841496728149997
15,120,Most Visited,1.0,"[39, 39, 41, 42, 38, 38, 40, 41, 38, 41, 41, 42, 39, 40, 39, 42, 39, 39, 40, 40]",0.004536433500044268,11.30326889200001
15,120,Single Thread,1.0,"[43, 43, 44, 47, 42, 43, 48, 46, 43, 48, 43, 45, 46, 45, 46, 54, 44, 46, 47, 45]",0.0013570004503435484,13.376964732550016
15,120,GPR2P,1.0,"[28, 28, 29, 29, 27, 28, 28, 28, 29, 28, 29, 29, 29, 28, 28, 28, 28, 28, 29, 28]",1.1947552112957056,13.528228838999349
15,120,Similarity Vote,1.0,"[34, 35, 35, 36, 34, 35, 35, 37, 34, 34, 35, 36, 34, 35, 37, 36, 35, 35, 38, 35]",0.007893627742305398,10.519364913299068
15,120,Single Thread (8x),1.0,"[38, 38, 40, 40, 37, 38, 41, 43, 39, 39, 37, 40, 36, 39, 41, 40, 42, 38, 40, 42]",0.0008605215504303487,17.223888486399936
15,120,GPR2P-EA,1.0,"[29, 30, 31, 31, 31, 30, 31, 32, 30, 32, 33, 32, 31, 29, 30, 30, 30, 31, 31, 32]",1.279955115498933,17.653020006399903

'''
from io import StringIO
df = pd.read_csv(StringIO(data))

# Convert stringified lists to lists.
df["results"] = df["results"].apply(ast.literal_eval)

# Expand all result scores, keeping 100.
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

# Set a color palette suitable for papers.
theme_colors = sns.color_palette("colorblind", n_colors=df_expanded["algorithm"].nunique())

# Plot with seaborn style and larger fonts.
sns.set()  # Set the default seaborn style.
sns.set_style("ticks")
# sns.set_context("paper", font_scale=2)  # Significantly increase font size.

plt.figure(figsize=(10, 7))  # Increase figure size to match the larger fonts.


# Set a different marker for each algorithm, including GPR2P-EA, GPR2P, and Single Thread.
markers = {"Similarity Merge": "o", "Max": "s", "GPR2P": "^", "Similarity Vote": "D", "Most Visited": ">", "Single Thread": "v", "Single Thread (8x)" : "<",  "GPR2P-EA" : "p"}  # Circle, square, triangle, etc.
# markers = {"GPR2P": "^", "Similarity Merge (same running time)": "o"}  # Circle, square, triangle, etc.
palette = theme_colors  # Keep the colors defined above.

for alg in df_expanded['algorithm'].unique():
    alg_df = df_expanded[df_expanded['algorithm'] == alg]
    # Draw lines with thicker strokes and larger markers.
    sns.lineplot(
        x="trials", y="result",
        # x="trials", y="success_rate",
        data=alg_df,
        label=alg,
        marker=markers[alg],
        color=palette[df_expanded['algorithm'].unique().tolist().index(alg)],
        ci=95, 
        linewidth=2,  # Increase line width.
        markersize=10,  # Increase marker size.
        markeredgewidth=0,  # Increase marker edge width.
        linestyle='--',
    )

plt.xlabel("Trials", fontsize=20)
# plt.xlabel("Trials(according to GP Full)", fontsize=20)
plt.ylabel("100-steps", fontsize=20)
# plt.ylabel("Success Rate", fontsize=20)
# plt.title("performance vs Trials", fontsize=24)
plt.legend(title="Algorithm", title_fontsize=18, fontsize=16, frameon=True, fancybox=True, shadow=True)
plt.grid(True, alpha=0.3, linewidth=1)
plt.tight_layout()
plt.savefig("performance_vs_trials_Narrow_Corridor(3.3).png", dpi=300, bbox_inches='tight')
# plt.savefig("GPR2P_vs_Similarity_Merge_Narrow_Corridor(same running time 12.7).png", dpi=300, bbox_inches='tight')
plt.close()
