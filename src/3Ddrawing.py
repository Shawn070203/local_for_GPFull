import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import numpy as np
from matplotlib.lines import Line2D

actions = [[ 4.83203804,  1.06634014]
,[ 2.93392829 , 3.75006596]
, [ 1.7916509 ,  2.93214213]
, [ 2.08476568,  1.92355183]
 ,[-1.00910555 , 4.16314685]
 ,[ 2.04416692 , 0.17211503]
 ,[ 2.42042756 , 3.9925127 ]
, [ 1.96117992 , 0.95147325]]
actions = np.array(actions)

values = [np.float64(1232.3348542376439), np.float64(1261.4902579174131), np.float64(1229.0683065655319), np.float64(1238.0460511737765), np.float64(1228.8981411645018), np.float64(1221.9435547968424), np.float64(1240.7302863264933), np.float64(1238.8867727124834)]
values = np.array(values)
print(f"values: {values}")

visit_counts =[3, 3, 3, 4, 3, 4, 3, 4]
visit_counts = np.array(visit_counts)

gamma_vote = 14
gamma_merge = 1.05

K_vote = np.exp(-gamma_vote * np.linalg.norm(actions[:, np.newaxis] - actions, axis=2) ** 2)
# print(f"K: {K}")
Kv = K_vote @ np.array(values)
print(f"Kv: {Kv}")

K_merge = np.exp(-gamma_merge * np.linalg.norm(actions[:, np.newaxis] - actions, axis=2) ** 2)
N_sim = visit_counts + np.sum(K_merge * visit_counts, axis=1) - np.diag(K_merge) * visit_counts
weighted_q = visit_counts * values + np.sum(K_merge * (visit_counts * values), axis=1) - np.diag(K_merge) * (visit_counts * values)
Q_sim = weighted_q / N_sim
print(f"Q_sim: {Q_sim}")



# 数据点
x_vals = actions[:, 0]
y_vals = actions[:, 1]
z_vals = (values-1200)/10
z_vals_vote = (Kv-1200)/10
z_vals_merge = (Q_sim - 1200)/10

# 创建三维图形
fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection='3d')

# 绘制散点图
ax.scatter(x_vals, y_vals, z_vals, c='red', marker='o', s=50)
ax.scatter(x_vals, y_vals, z_vals_vote, c='green', marker='^', s=50)
ax.scatter(x_vals, y_vals, z_vals_merge, c='blue', marker='s', s=50)

# 添加每个点的垂线投影到 z=0
for xi, yi, zi_list in zip(x_vals, y_vals, zip(z_vals,z_vals_vote,  z_vals_merge)):
    for zi in zi_list:
        ax.plot([xi, xi], [yi, yi], [0, zi], c='gray', linestyle='dashed', linewidth=0.5)

# ✅ 突出显示三个 z 数组中的最大值点
max_idx_z_vals = np.argmax(z_vals)
max_idx_z_vote = np.argmax(z_vals_vote)
max_idx_z_merge = np.argmax(z_vals_merge)

# z_vals 最大值点（红圈）
ax.scatter(x_vals[max_idx_z_vals], y_vals[max_idx_z_vals], z_vals[max_idx_z_vals],
           s=120, c='red', edgecolors='black', linewidths=2, marker='o', label='Max z_vals')

# z_vals_vote 最大值点（绿三角）-- 如果你打开那一组
ax.scatter(x_vals[max_idx_z_vote], y_vals[max_idx_z_vote], z_vals_vote[max_idx_z_vote],
           s=120, c='green', edgecolors='black', linewidths=2, marker='^', label='Max z_vals_vote')

# z_vals_merge 最大值点（蓝框方块）
ax.scatter(x_vals[max_idx_z_merge], y_vals[max_idx_z_merge], z_vals_merge[max_idx_z_merge],
           s=120, c='blue', edgecolors='black', linewidths=2, marker='s', label='Max z_vals_merge')

# 设置标签
ax.set_xlabel('X')
ax.set_ylabel('Y')
ax.set_zlabel('Values')


legend_elements = [
    Line2D([0], [0], marker='o', color='w', label='Max', markerfacecolor='red', markersize=8),
    Line2D([0], [0], marker='^', color='w', label='Similarity vote', markerfacecolor='green', markersize=8),
    Line2D([0], [0], marker='s', color='w', label='Similarity merge', markerfacecolor='blue', markersize=8)
]
ax.legend(handles=legend_elements)

# 设置坐标轴范围
ax.set_xlim([0, 6])
ax.set_ylim([0, 6])
ax.set_zlim([0, 10])

# 设置坐标轴标签
ax.set_xlabel('X', labelpad=10)
ax.set_ylabel('Y', labelpad=10)
ax.set_zlabel('Z', labelpad=10)

# 绘制坐标轴线
ax.quiver(0, 0, 0, 3, 0, 0, color='r', arrow_length_ratio=0.1)  # X轴（红）
ax.quiver(0, 0, 0, 0, 3, 0, color='g', arrow_length_ratio=0.1)  # Y轴（绿）
ax.quiver(0, 0, 0, 0, 0, 6, color='b', arrow_length_ratio=0.05)  # Z轴（蓝）

ax.set_title("Value Distribution of Three Algorithms (with Max Points)", pad=20, fontsize=14)

plt.savefig("3d_points_with_xy_plane_merge.png", dpi=300)
plt.close()
